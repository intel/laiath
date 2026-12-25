// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: TLS listener behaviour is
// server-configuration level (no workload coupling). `canonical-workload-strategy.md` §P1 exemption.

//! HTTPS serving tests (CT-57 / SDL 301): start-up rule, BKM protocol and suite
//! restrictions, handshake-failure resilience, SSE and graceful shutdown over
//! TLS. In-process against `tls::serve_tls` with a plain axum router (no
//! engine, no GPU). Test clients trust the rcgen certificate through a
//! test-only root store; production code has no such path.

#[cfg(feature = "http")]
mod inner {
    use std::convert::Infallible;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use axum::response::sse::{Event, Sse};
    use axum::routing::{get, post};
    use axum::Router;
    use rustls::crypto::ring::cipher_suite as cs;
    use rustls::pki_types::{CertificateDer, ServerName};
    use rustls::{ClientConfig, CipherSuite, RootCertStore};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::Notify;
    use tokio_rustls::TlsConnector;

    use laiath_api::tls;
    use laiath_api::tls::MinTlsVersion::V12;

    // Serializes the tests that emit `TLS handshake failed` / `timed out` so the thread-scoped log
    // capture is not raced by other tests hitting the same callsites.
    static LOG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct Server {
        port: u16,
        root: CertificateDer<'static>,
        shutdown: Arc<Notify>,
        handle: tokio::task::JoinHandle<std::io::Result<()>>,
        _dir: tempfile::TempDir,
    }

    fn write_cert(dir: &Path) -> (PathBuf, PathBuf, CertificateDer<'static>) {
        let c = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let (cp, kp) = (dir.join("cert.pem"), dir.join("key.pem"));
        std::fs::write(&cp, c.cert.pem()).unwrap();
        std::fs::write(&kp, c.key_pair.serialize_pem()).unwrap();
        #[cfg(unix)]
        {
            // the server refuses a group/other-readable private key
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&kp, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        (cp, kp, c.cert.der().clone())
    }

    fn app(shutdown: Arc<Notify>) -> Router {
        let sse = || async {
            let events = (0..3).map(|i| Ok::<_, Infallible>(Event::default().data(format!("chunk-{i}"))));
            Sse::new(futures_util::stream::iter(events))
        };
        Router::new()
            .route("/ping", get(|| async { "pong" }))
            .route("/sse", get(sse))
            .route(
                "/shutdown",
                post(move || {
                    let n = shutdown.clone();
                    async move {
                        n.notify_one();
                        "bye"
                    }
                }),
            )
    }

    async fn start() -> Server {
        start_min(tls::MinTlsVersion::V12).await
    }

    async fn start_min(min: tls::MinTlsVersion) -> Server {
        let dir = tempfile::tempdir().unwrap();
        let (cp, kp, root) = write_cert(dir.path());
        let cfg = tls::prepare("127.0.0.1", Some(&cp), Some(&kp), min).unwrap().expect("https");
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let shutdown = Arc::new(Notify::new());
        let sd = shutdown.clone();
        let handle = tokio::spawn(tls::serve_tls(listener, app(shutdown.clone()), cfg, async move {
            sd.notified().await
        }));
        Server { port, root, shutdown, handle, _dir: dir }
    }

    fn client_cfg(root: &CertificateDer<'static>, provider: Arc<rustls::crypto::CryptoProvider>, versions: &[&'static rustls::SupportedProtocolVersion]) -> ClientConfig {
        let mut store = RootCertStore::empty();
        store.add(root.clone()).unwrap();
        ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(versions)
            .unwrap()
            .with_root_certificates(store)
            .with_no_client_auth()
    }

    type Tls = tokio_rustls::client::TlsStream<TcpStream>;

    async fn connect(port: u16, cfg: ClientConfig) -> std::io::Result<Tls> {
        let tcp = TcpStream::connect(("127.0.0.1", port)).await?;
        TlsConnector::from(Arc::new(cfg))
            .connect(ServerName::try_from("localhost").unwrap(), tcp)
            .await
    }

    /// Send one HTTP/1.1 request (Connection: close) and return the raw response.
    async fn roundtrip(mut tls: Tls, method: &str, path: &str) -> String {
        let req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        tls.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        // A peer close without close_notify is an Err here; the bytes read so far stay in `buf`.
        let _ = tokio::time::timeout(Duration::from_secs(10), tls.read_to_end(&mut buf)).await;
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// Capture tracing output of the current thread (current-thread test runtime) into a buffer.
    fn capture_logs() -> (tracing::subscriber::DefaultGuard, Arc<std::sync::Mutex<Vec<u8>>>) {
        struct W(Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for W {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Arc::new(std::sync::Mutex::new(Vec::new()));
        let b2 = buf.clone();
        let sub = tracing_subscriber::fmt()
            .with_writer(move || W(b2.clone()))
            .with_ansi(false)
            .finish();
        (tracing::subscriber::set_default(sub), buf)
    }

    fn default_client(root: &CertificateDer<'static>) -> ClientConfig {
        client_cfg(root, tls::bkm_provider(), &[&rustls::version::TLS13, &rustls::version::TLS12])
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn startup_rule_loopback_plain_nonloopback_refused_half_pair_refused() {
        assert!(tls::prepare("127.0.0.1", None, None, V12).unwrap().is_none());
        assert!(tls::prepare("localhost", None, None, V12).unwrap().is_none());
        let e = tls::prepare("0.0.0.0", None, None, V12).expect_err("must refuse");
        assert!(e.contains("--tls-cert") && e.contains("--tls-key"), "{e}");
        let e = tls::prepare("127.0.0.1", Some(Path::new("c.pem")), None, V12).expect_err("half pair");
        assert!(e.contains("together"), "{e}");
        let e = tls::prepare("127.0.0.1", None, Some(Path::new("k.pem")), V12).expect_err("half pair");
        assert!(e.contains("together"), "{e}");
        // Non-loopback with a valid pair is HTTPS.
        let dir = tempfile::tempdir().unwrap();
        let (cp, kp, _) = write_cert(dir.path());
        assert!(tls::prepare("0.0.0.0", Some(&cp), Some(&kp), V12).unwrap().is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn https_tls13_default_negotiates_aes256_and_serves() {
        let s = start().await;
        let tls = connect(s.port, default_client(&s.root)).await.unwrap();
        assert_eq!(tls.get_ref().1.negotiated_cipher_suite().unwrap().suite(), CipherSuite::TLS13_AES_256_GCM_SHA384);
        let resp = roundtrip(tls, "GET", "/ping").await;
        assert!(resp.starts_with("HTTP/1.1 200") && resp.ends_with("pong"), "{resp}");
        s.shutdown.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), s.handle).await;
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn tls_min_version_13_refuses_tls12_only_client() {
        let _l = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let s = start_min(tls::MinTlsVersion::V13).await;
        let r = connect(s.port, client_cfg(&s.root, tls::bkm_provider(), &[&rustls::version::TLS12])).await;
        assert!(r.is_err(), "TLS 1.2-only client must be refused by a --tls-min-version 1.3 server");
        let tls = connect(s.port, default_client(&s.root)).await.unwrap();
        assert_eq!(tls.get_ref().1.protocol_version(), Some(rustls::ProtocolVersion::TLSv1_3));
        s.shutdown.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), s.handle).await;
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn https_tls12_only_client_ok_and_chacha12_only_client_refused() {
        let _l = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let s = start().await;
        let tls = connect(s.port, client_cfg(&s.root, tls::bkm_provider(), &[&rustls::version::TLS12])).await.unwrap();
        assert_eq!(tls.get_ref().1.protocol_version(), Some(rustls::ProtocolVersion::TLSv1_2));
        let resp = roundtrip(tls, "GET", "/ping").await;
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");

        // A TLS 1.2 client offering only CHACHA20 suites (not in BKM Table 29) must fail.
        let chacha = Arc::new(rustls::crypto::CryptoProvider {
            cipher_suites: vec![
                cs::TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256,
                cs::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256,
            ],
            ..(*tls::bkm_provider()).clone()
        });
        let r = connect(s.port, client_cfg(&s.root, chacha, &[&rustls::version::TLS12])).await;
        assert!(r.is_err(), "chacha-only TLS1.2 client must be refused");

        // The server still serves afterwards.
        let tls = connect(s.port, default_client(&s.root)).await.unwrap();
        assert!(roundtrip(tls, "GET", "/ping").await.starts_with("HTTP/1.1 200"));
        s.shutdown.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), s.handle).await;
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn plain_http_to_tls_port_fails_handshake_and_next_request_succeeds() {
        let _l = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (_guard, logs) = capture_logs();
        let s = start().await;
        let mut raw = TcpStream::connect(("127.0.0.1", s.port)).await.unwrap();
        raw.write_all(b"GET /ping HTTP/1.1\r\nHost: localhost\r\n\r\n").await.unwrap();
        let mut buf = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(10), raw.read_to_end(&mut buf)).await;
        assert!(!String::from_utf8_lossy(&buf).contains("pong"), "plain HTTP must not be served");
        let tls = connect(s.port, default_client(&s.root)).await.unwrap();
        assert!(roundtrip(tls, "GET", "/ping").await.ends_with("pong"));
        s.shutdown.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), s.handle).await;
        let text = String::from_utf8_lossy(&logs.lock().unwrap()).into_owned();
        assert!(text.contains("TLS handshake failed"), "handshake failure not logged: {text}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn pending_handshake_does_not_block_shutdown() {
        let _l = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let s = start().await;
        // Open TCP and never send a ClientHello.
        let _raw = TcpStream::connect(("127.0.0.1", s.port)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        s.shutdown.notify_one();
        let bound = tls::TLS_HANDSHAKE_TIMEOUT + Duration::from_secs(5);
        let done = tokio::time::timeout(bound, s.handle).await;
        assert!(done.is_ok(), "serve_tls blocked on a pending handshake");
        assert!(TcpStream::connect(("127.0.0.1", s.port)).await.is_err(), "listener must be closed");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn sse_streams_over_tls_and_shutdown_endpoint_stops_server() {
        let s = start().await;
        let tls = connect(s.port, default_client(&s.root)).await.unwrap();
        let resp = roundtrip(tls, "GET", "/sse").await;
        for i in 0..3 {
            assert!(resp.contains(&format!("data: chunk-{i}")), "{resp}");
        }
        assert!(resp.to_ascii_lowercase().contains("text/event-stream"), "{resp}");

        let tls = connect(s.port, default_client(&s.root)).await.unwrap();
        let resp = roundtrip(tls, "POST", "/shutdown").await;
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
        let done = tokio::time::timeout(Duration::from_secs(10), s.handle).await;
        assert!(done.is_ok(), "serve_tls did not stop after /shutdown");
        assert!(TcpStream::connect(("127.0.0.1", s.port)).await.is_err(), "listener must be closed");
    }
}

#[cfg(not(feature = "http"))]
#[test]
fn tls_serve_test_requires_http() {
    // No-op placeholder so `cargo test` still sees a test file.
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
