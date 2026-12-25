// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! TLS configuration for `laiath-api` (CT-57 / SDL 301, Intel TLS BKM CT-35/CT-46).
//!
//! * `server_config` - inbound HTTPS (`--tls-cert` / `--tls-key`).
//! * `client_config` - outbound remote `image_url` / document fetch.
//! * `listen_mode` - the start-up rule: a non-loopback bind requires TLS.
//!
//! Both configs use one ring provider restricted to BKM Table 29 (suite order)
//! and the key-exchange groups P-384, X25519, P-256, TLS 1.3 + 1.2 only.
//! No `danger_*` API and no custom certificate verifier is used here.
//!
//! `server_config` also vets the server certificate/key at start-up
//! ([`check_leaf_cert`]: validity window, key size, signature algorithm, key
//! file permissions); `--tls-min-version 1.3` drops TLS 1.2 on the server and
//! `--tls-ca-bundle` adds extra trust anchors to the outbound client.

use std::path::Path;
use std::sync::Arc;

use rustls::crypto::ring::{cipher_suite as cs, kx_group};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ClientConfig, RootCertStore, ServerConfig};

use crate::request_guard::is_loopback_host;

/// How `serve` listens, decided by [`listen_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListenMode {
    Http,
    Https,
}

/// Start-up rule: loopback without TLS -> plain HTTP; any host with TLS ->
/// HTTPS; non-loopback without TLS -> error (refuse to start).
pub fn listen_mode(host: &str, tls_configured: bool) -> Result<ListenMode, String> {
    if tls_configured {
        Ok(ListenMode::Https)
    } else if is_loopback_host(host) {
        Ok(ListenMode::Http)
    } else {
        Err(format!(
            "refusing to serve plain HTTP on non-loopback host '{host}': \
             pass --tls-cert and --tls-key, or bind a loopback address"
        ))
    }
}

/// ring provider limited to BKM Table 29 (preference order) and groups
/// P-384, X25519, P-256.
pub fn bkm_provider() -> Arc<CryptoProvider> {
    Arc::new(CryptoProvider {
        cipher_suites: vec![
            cs::TLS13_AES_256_GCM_SHA384,
            cs::TLS13_AES_128_GCM_SHA256,
            cs::TLS13_CHACHA20_POLY1305_SHA256,
            cs::TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
            cs::TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
            cs::TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
            cs::TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
        ],
        kx_groups: vec![kx_group::SECP384R1, kx_group::X25519, kx_group::SECP256R1],
        ..rustls::crypto::ring::default_provider()
    })
}

fn path_err(what: &str, path: &Path, e: impl std::fmt::Display) -> String {
    // Names the path and the parser error only; key bytes are never included.
    format!("cannot read TLS {what} '{}': {e}", path.display())
}

/// Load a PEM certificate chain (leaf first). Errors on an empty file.
pub fn load_certs(path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let iter = CertificateDer::pem_file_iter(path).map_err(|e| path_err("certificate", path, e))?;
    let certs = iter
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| path_err("certificate", path, e))?;
    if certs.is_empty() {
        return Err(path_err("certificate", path, "no certificate found in PEM file"));
    }
    Ok(certs)
}

/// Load a PEM private key (PKCS#8, SEC1 or PKCS#1).
pub fn load_key(path: &Path) -> Result<PrivateKeyDer<'static>, String> {
    PrivateKeyDer::from_pem_file(path).map_err(|e| path_err("private key", path, e))
}

/// Minimum TLS version of the inbound listener (`--tls-min-version`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MinTlsVersion {
    /// TLS 1.3 and 1.2 (default).
    #[default]
    V12,
    /// TLS 1.3 only.
    V13,
}

impl std::str::FromStr for MinTlsVersion {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "1.2" => Ok(Self::V12),
            "1.3" => Ok(Self::V13),
            other => Err(format!("invalid TLS minimum version '{other}': expected 1.2 or 1.3")),
        }
    }
}

/// Signature-algorithm OIDs that are SHA-1, MD5 or MD2 based (refused).
fn is_weak_sig_oid(oid: &str) -> bool {
    matches!(
        oid,
        "1.2.840.113549.1.1.5"   // sha1WithRSAEncryption
            | "1.2.840.113549.1.1.4" // md5WithRSAEncryption
            | "1.2.840.113549.1.1.2" // md2WithRSAEncryption
            | "1.2.840.10045.4.1"    // ecdsa-with-SHA1
            | "1.2.840.10040.4.3"    // dsa-with-sha1
            | "1.3.14.3.2.29" // sha1WithRSASignature (OIW)
            | "1.3.14.3.2.3"  // md5WithRSA (OIW)
            | "1.3.14.3.2.27" // dsaWithSHA1 (OIW)
            | "2.16.840.1.101.3.4.3.1" // dsa-with-sha224
            | "2.16.840.1.101.3.4.3.2" // dsa-with-sha256
    )
}

/// Reason a signature algorithm is refused, or `None`. Beyond the OID list this
/// refuses RSASSA-PSS with a SHA-1 hash parameter (absent parameters default to
/// SHA-1, RFC 4055; unparsable ones are refused too).
fn weak_signature_reason(alg: &x509_parser::x509::AlgorithmIdentifier<'_>) -> Option<String> {
    use x509_parser::signature_algorithm::SignatureAlgorithm;
    let oid = alg.algorithm.to_id_string();
    if is_weak_sig_oid(&oid) {
        return Some(format!(
            "certificate uses a weak signature algorithm (OID {oid}); SHA-256 or stronger required"
        ));
    }
    if oid == "1.2.840.113549.1.1.10" {
        let weak = match SignatureAlgorithm::try_from(alg) {
            Ok(SignatureAlgorithm::RSASSA_PSS(p)) => p.hash_algorithm_oid().to_id_string() == "1.3.14.3.2.26",
            _ => true,
        };
        if weak {
            return Some(
                "certificate uses RSASSA-PSS with SHA-1 (or absent/unparsable hash parameters); SHA-256 or stronger required"
                    .to_string(),
            );
        }
    }
    None
}

/// Key-size policy: RSA >= 2048 (2048 allowed with a warning), EC >= 256.
/// `Ok(Some(msg))` is a warning.
fn check_key_bits(is_rsa: bool, bits: usize) -> Result<Option<&'static str>, String> {
    if is_rsa {
        if bits < 2048 {
            return Err(format!("RSA key is {bits} bits; at least 2048 required"));
        }
        if bits == 2048 {
            return Ok(Some("RSA 2048 key is allowed but not recommended; use 3072 or larger"));
        }
    } else if bits < 256 {
        return Err(format!("EC key is {bits} bits; at least 256 required"));
    }
    Ok(None)
}

/// Validity window and expiry warning (every served certificate, a root included).
fn check_window(cert: &x509_parser::certificate::X509Certificate<'_>, now: i64) -> Result<Vec<String>, String> {
    let mut warnings = Vec::new();
    let v = cert.validity();
    if now < v.not_before.timestamp() {
        return Err("certificate is not yet valid (not-before is in the future)".to_string());
    }
    if now > v.not_after.timestamp() {
        return Err("certificate has expired (not-after is in the past)".to_string());
    }
    let left = v.not_after.timestamp() - now;
    if left < 30 * 86_400 {
        warnings.push(format!("certificate expires in {} day(s)", left / 86_400));
    }
    Ok(warnings)
}

/// Window plus signature-algorithm check (the leaf and non-root chain certificates).
fn check_window_and_sig(
    cert: &x509_parser::certificate::X509Certificate<'_>,
    now: i64,
    weak: fn(&x509_parser::x509::AlgorithmIdentifier<'_>) -> Option<String>,
) -> Result<Vec<String>, String> {
    let warnings = check_window(cert, now)?;
    if let Some(reason) = weak(&cert.signature_algorithm) {
        return Err(reason);
    }
    Ok(warnings)
}

/// Vet a non-leaf certificate of the served chain: validity window and weak
/// signature only (no key-size rule). `Err` names the reason. A self-signed
/// certificate (subject == issuer, raw DER, and its signature verifies with its
/// own public key) is a trust anchor the deployer appended: clients never check
/// its self-signature (RFC 5280 6.1), so only the window is checked and a warning
/// notes that the root is ignored by clients. A self-issued certificate signed by
/// another key (key rollover) is a path certificate and gets the full check.
pub fn check_chain_cert(der: &[u8], now: i64) -> Result<Vec<String>, String> {
    check_chain_cert_with(der, now, weak_signature_reason)
}

fn check_chain_cert_with(
    der: &[u8],
    now: i64,
    weak: fn(&x509_parser::x509::AlgorithmIdentifier<'_>) -> Option<String>,
) -> Result<Vec<String>, String> {
    let (_, cert) = x509_parser::parse_x509_certificate(der)
        .map_err(|e| format!("not a valid X.509 certificate: {e}"))?;
    let self_issued = cert.subject().as_raw() == cert.issuer().as_raw();
    if self_issued && cert.verify_signature(None).is_ok() {
        let mut warnings = check_window(&cert, now)?;
        warnings.push(
            "a self-signed root is included in the served chain; clients ignore it (they trust their own anchors)"
                .to_string(),
        );
        return Ok(warnings);
    }
    check_window_and_sig(&cert, now, weak).map_err(|e| {
        if self_issued {
            format!(
                "{e}; it names itself as issuer but its signature does not verify with its own key, so it is checked as a CA-signed certificate (a trust-anchor root does not belong in the served chain file; remove it)"
            )
        } else {
            e
        }
    })
}

/// Vet the leaf certificate `der` at time `now` (unix seconds). `Err` names the
/// reason (the caller adds the path); `Ok` carries warnings to log.
pub fn check_leaf_cert(der: &[u8], now: i64) -> Result<Vec<String>, String> {
    use x509_parser::public_key::PublicKey;
    let (_, cert) = x509_parser::parse_x509_certificate(der)
        .map_err(|e| format!("not a valid X.509 certificate: {e}"))?;
    let mut warnings = check_window_and_sig(&cert, now, weak_signature_reason)?;
    let key = cert
        .public_key()
        .parsed()
        .map_err(|e| format!("cannot parse the certificate public key: {e}"))?;
    let strength = match &key {
        PublicKey::RSA(r) => Some(check_key_bits(true, r.key_size())?),
        PublicKey::EC(p) => Some(check_key_bits(false, p.key_size())?),
        PublicKey::DSA(_) => return Err("DSA keys are not allowed".to_string()),
        _ => None, // Ed25519 etc.: no size rule
    };
    if let Some(Some(w)) = strength {
        warnings.push(w.to_string());
    }
    Ok(warnings)
}

/// Unix only: a private key readable by group or others is refused.
#[cfg(unix)]
fn check_key_permissions(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(path)
        .map_err(|e| path_err("private key", path, e))?
        .permissions()
        .mode();
    if mode & 0o077 != 0 {
        return Err(format!(
            "TLS private key '{}' is accessible by group or others (mode {:o}); run: chmod 600 '{}'",
            path.display(),
            mode & 0o777,
            path.display()
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_key_permissions(_path: &Path) -> Result<(), String> {
    Ok(()) // no ACL logic on Windows
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Server config: TLS 1.3 + 1.2 (`min` = 1.3: TLS 1.3 only), no client auth,
/// server picks the suite per Table 29 (`ignore_client_order`), 0-RTT off.
/// `alpn` is what the HTTP layer serves (e.g. `h2`, `http/1.1`). The
/// certificate and key are vetted first (see [`check_leaf_cert`]).
pub fn server_config(
    cert: &Path,
    key: &Path,
    alpn: Vec<Vec<u8>>,
    min: MinTlsVersion,
) -> Result<ServerConfig, String> {
    let certs = load_certs(cert)?;
    check_key_permissions(key)?;
    let now = now_unix();
    let mut warnings = check_leaf_cert(certs[0].as_ref(), now)
        .map_err(|e| format!("TLS certificate '{}' refused: certificate #0: {e}", cert.display()))?;
    for (i, c) in certs.iter().enumerate().skip(1) {
        warnings.extend(
            check_chain_cert(c.as_ref(), now)
                .map_err(|e| format!("TLS certificate '{}' refused: certificate #{i}: {e}", cert.display()))?,
        );
    }
    for w in warnings {
        tracing::warn!(cert = %cert.display(), "{w}");
    }
    let key = load_key(key)?;
    let versions: &[&'static rustls::SupportedProtocolVersion] = match min {
        MinTlsVersion::V12 => &[&rustls::version::TLS13, &rustls::version::TLS12],
        MinTlsVersion::V13 => &[&rustls::version::TLS13],
    };
    let mut cfg = ServerConfig::builder_with_provider(bkm_provider())
        .with_protocol_versions(versions)
        .map_err(|e| format!("TLS protocol versions: {e}"))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| format!("TLS certificate/key rejected: {e}"))?;
    cfg.ignore_client_order = true;
    cfg.max_early_data_size = 0;
    cfg.alpn_protocols = alpn;
    Ok(cfg)
}

/// Outbound client config: BKM suites and groups, TLS 1.3 + 1.2, webpki-roots
/// trust store plus the optional PEM bundle `extra_ca` (`--tls-ca-bundle`),
/// default WebPKI certificate verification. An unreadable or empty bundle is
/// an error.
pub fn client_config(extra_ca: Option<&Path>) -> Result<ClientConfig, String> {
    let mut roots = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    if let Some(path) = extra_ca {
        let certs = CertificateDer::pem_file_iter(path)
            .map_err(|e| path_err("CA bundle", path, e))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| path_err("CA bundle", path, e))?;
        if certs.is_empty() {
            return Err(path_err("CA bundle", path, "no certificate found in PEM file"));
        }
        for c in certs {
            roots
                .add(c)
                .map_err(|e| path_err("CA bundle", path, format!("invalid CA certificate: {e}")))?;
        }
    }
    Ok(ClientConfig::builder_with_provider(bkm_provider())
        .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
        .map_err(|e| format!("TLS protocol versions: {e}"))?
        .with_root_certificates(roots)
        .with_no_client_auth())
}

/// Start-up decision for `serve`, run BEFORE binding: validates the flag
/// pair, applies [`listen_mode`] and loads the server config for HTTPS.
/// `Ok(None)` = plain HTTP (loopback only).
pub fn prepare(
    host: &str,
    cert: Option<&Path>,
    key: Option<&Path>,
    min: MinTlsVersion,
) -> Result<Option<Arc<ServerConfig>>, String> {
    let pair = match (cert, key) {
        (Some(c), Some(k)) => Some((c, k)),
        (None, None) => None,
        _ => return Err("--tls-cert and --tls-key must be given together".to_string()),
    };
    match listen_mode(host, pair.is_some())? {
        ListenMode::Http => Ok(None),
        ListenMode::Https => {
            let (c, k) = pair.expect("Https implies a cert/key pair");
            let alpn = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
            Ok(Some(Arc::new(server_config(c, k, alpn, min)?)))
        }
    }
}

/// Upper bound for a TLS handshake; graceful shutdown waits at most this long
/// for connections still in the handshake.
pub const TLS_HANDSHAKE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// HTTPS accept loop: TLS handshake per connection in its own task (a failed
/// handshake is logged and never stops the loop), hyper-util auto (h1 + h2)
/// connections, graceful shutdown when `shutdown` resolves.
pub async fn serve_tls(
    listener: tokio::net::TcpListener,
    app: axum::Router,
    cfg: Arc<ServerConfig>,
    shutdown: impl std::future::Future<Output = ()>,
) -> std::io::Result<()> {
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use hyper_util::server::conn::auto::Builder;
    use hyper_util::server::graceful::GracefulShutdown;
    use hyper_util::service::TowerToHyperService;

    let acceptor = tokio_rustls::TlsAcceptor::from(cfg);
    let graceful = GracefulShutdown::new();
    tokio::pin!(shutdown);
    loop {
        let (tcp, peer) = tokio::select! {
            _ = &mut shutdown => break,
            r = listener.accept() => match r {
                Ok(x) => x,
                Err(e) => {
                    tracing::warn!(error = %e, "TCP accept failed");
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    continue;
                }
            },
        };
        let acceptor = acceptor.clone();
        let app = app.clone();
        let watcher = graceful.watcher();
        tokio::spawn(async move {
            let tls = match tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(tcp)).await
            {
                Ok(Ok(t)) => t,
                Ok(Err(e)) => {
                    tracing::warn!(peer = %peer, error = %e, "TLS handshake failed");
                    return;
                }
                Err(_) => {
                    tracing::warn!(peer = %peer, "TLS handshake timed out");
                    return;
                }
            };
            let builder = Builder::new(TokioExecutor::new());
            let conn = builder
                .serve_connection_with_upgrades(TokioIo::new(tls), TowerToHyperService::new(app));
            if let Err(e) = watcher.watch(conn).await {
                tracing::debug!(peer = %peer, error = %e, "HTTPS connection ended with error");
            }
        });
    }
    drop(listener);
    graceful.shutdown().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::CipherSuite as C;
    use rustls::NamedGroup as G;

    fn expected_suites() -> Vec<C> {
        vec![
            C::TLS13_AES_256_GCM_SHA384,
            C::TLS13_AES_128_GCM_SHA256,
            C::TLS13_CHACHA20_POLY1305_SHA256,
            C::TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
            C::TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
            C::TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
            C::TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
        ]
    }

    fn suites_of(p: &CryptoProvider) -> Vec<C> {
        p.cipher_suites.iter().map(|s| s.suite()).collect()
    }

    fn groups_of(p: &CryptoProvider) -> Vec<G> {
        p.kx_groups.iter().map(|g| g.name()).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_config_matches_bkm_lists() {
        let cfg = client_config(None).unwrap();
        let p = cfg.crypto_provider();
        assert_eq!(suites_of(p), expected_suites());
        assert_eq!(groups_of(p), vec![G::secp384r1, G::X25519, G::secp256r1]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bkm_provider_matches_bkm_lists() {
        let p = bkm_provider();
        assert_eq!(suites_of(&p), expected_suites());
        assert_eq!(groups_of(&p), vec![G::secp384r1, G::X25519, G::secp256r1]);
        // The two TLS 1.2 CHACHA20 suites of the rustls default are absent.
        assert!(!suites_of(&p).contains(&C::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256));
        assert!(!suites_of(&p).contains(&C::TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn server_config_matches_bkm_lists_and_flags() {
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let (cp, kp) = (dir.path().join("c.pem"), dir.path().join("k.pem"));
        std::fs::write(&cp, cert.cert.pem()).unwrap();
        std::fs::write(&kp, cert.key_pair.serialize_pem()).unwrap();
        let cfg = server_config(&cp, &kp, vec![b"http/1.1".to_vec()], MinTlsVersion::V12).unwrap();
        let p = cfg.crypto_provider();
        assert_eq!(suites_of(p), expected_suites());
        assert_eq!(groups_of(p), vec![G::secp384r1, G::X25519, G::secp256r1]);
        assert!(cfg.ignore_client_order);
        assert_eq!(cfg.max_early_data_size, 0);
        assert_eq!(cfg.alpn_protocols, vec![b"http/1.1".to_vec()]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn listen_mode_rule_table() {
        for h in ["127.0.0.1", "::1", "localhost"] {
            assert_eq!(listen_mode(h, false), Ok(ListenMode::Http), "{h}");
            assert_eq!(listen_mode(h, true), Ok(ListenMode::Https), "{h}");
        }
        for h in ["0.0.0.0", "192.168.1.5", "example.com", "::"] {
            assert_eq!(listen_mode(h, true), Ok(ListenMode::Https), "{h}");
            let e = listen_mode(h, false).unwrap_err();
            assert!(e.contains("--tls-cert") && e.contains("--tls-key"), "{e}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pem_load_errors_name_path_only() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.pem");
        let e = load_certs(&missing).unwrap_err();
        assert!(e.contains("missing.pem"), "{e}");
        let e = load_key(&missing).unwrap_err();
        assert!(e.contains("missing.pem"), "{e}");

        let empty = dir.path().join("empty.pem");
        std::fs::write(&empty, "not pem at all").unwrap();
        assert!(load_certs(&empty).unwrap_err().contains("empty.pem"));
        let e = load_key(&empty).unwrap_err();
        assert!(e.contains("empty.pem") && !e.contains("not pem at all"), "{e}");
    }

    /// Self-signed cert valid from `from_year` to `to_year`, written to `dir`.
    fn write_cert(
        dir: &Path,
        from_year: i32,
        to_year: i32,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let kp = rcgen::KeyPair::generate().unwrap();
        let mut params = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        params.not_before = rcgen::date_time_ymd(from_year, 1, 1);
        params.not_after = rcgen::date_time_ymd(to_year, 1, 1);
        let cert = params.self_signed(&kp).unwrap();
        let (cp, kpath) = (dir.join("c.pem"), dir.join("k.pem"));
        std::fs::write(&cp, cert.pem()).unwrap();
        std::fs::write(&kpath, kp.serialize_pem()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&kpath, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        (cp, kpath)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn server_config_refuses_expired_and_not_yet_valid_certs() {
        let dir = tempfile::tempdir().unwrap();
        let alpn = vec![b"http/1.1".to_vec()];
        let (cp, kp) = write_cert(dir.path(), 2000, 2001);
        let e = server_config(&cp, &kp, alpn.clone(), MinTlsVersion::V12).unwrap_err();
        assert!(e.contains("c.pem") && e.contains("expired"), "{e}");
        let (cp, kp) = write_cert(dir.path(), 4000, 4001);
        let e = server_config(&cp, &kp, alpn.clone(), MinTlsVersion::V12).unwrap_err();
        assert!(e.contains("c.pem") && e.contains("not yet valid"), "{e}");
        assert!(!e.contains("PRIVATE KEY"), "{e}");
        let (cp, kp) = write_cert(dir.path(), 2000, 4000);
        assert!(server_config(&cp, &kp, alpn, MinTlsVersion::V12).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn check_leaf_cert_window_and_expiry_warning() {
        let dir = tempfile::tempdir().unwrap();
        let (cp, _) = write_cert(dir.path(), 2000, 2030);
        let der = load_certs(&cp).unwrap().remove(0);
        let not_after = 1_893_456_000; // 2030-01-01T00:00:00Z
        assert!(check_leaf_cert(der.as_ref(), not_after - 400 * 86_400).unwrap().is_empty());
        let w = check_leaf_cert(der.as_ref(), not_after - 10 * 86_400).unwrap();
        assert!(w.iter().any(|m| m.contains("expires in")), "{w:?}");
        assert!(check_leaf_cert(der.as_ref(), not_after + 1).unwrap_err().contains("expired"));
        assert!(check_leaf_cert(b"garbage", 0).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn weak_signature_oids_and_key_sizes_are_refused() {
        // SHA-1 / MD5 / MD2 based signatures
        for oid in [
            "1.2.840.113549.1.1.5",
            "1.2.840.113549.1.1.4",
            "1.2.840.113549.1.1.2",
            "1.2.840.10045.4.1",
            "1.2.840.10040.4.3",
            "2.16.840.1.101.3.4.3.1",
            "2.16.840.1.101.3.4.3.2",
            "1.3.14.3.2.27",
            "1.3.14.3.2.3",
        ] {
            assert!(is_weak_sig_oid(oid), "{oid}");
        }
        // sha256WithRSA, ecdsa-with-SHA256, ecdsa-with-SHA384, Ed25519
        for oid in ["1.2.840.113549.1.1.11", "1.2.840.10045.4.3.2", "1.2.840.10045.4.3.3", "1.3.101.112"] {
            assert!(!is_weak_sig_oid(oid), "{oid}");
        }
        assert!(check_key_bits(true, 1024).unwrap_err().contains("2048"));
        assert!(check_key_bits(true, 2048).unwrap().is_some(), "2048 warns");
        assert_eq!(check_key_bits(true, 3072).unwrap(), None);
        assert!(check_key_bits(false, 224).unwrap_err().contains("256"));
        assert_eq!(check_key_bits(false, 256).unwrap(), None);
        // the generated P-256 test cert passes through the full checker
        let dir = tempfile::tempdir().unwrap();
        let (cp, _) = write_cert(dir.path(), 2000, 4000);
        let der = load_certs(&cp).unwrap().remove(0);
        assert!(check_leaf_cert(der.as_ref(), now_unix()).unwrap().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rsassa_pss_sha1_and_absent_params_are_refused() {
        use x509_parser::asn1_rs::{Any, FromDer, Oid};
        use x509_parser::x509::AlgorithmIdentifier;
        let pss = Oid::from(&[1, 2, 840, 113549, 1, 1, 10]).unwrap();
        // RSASSA-PSS-params { hashAlgorithm [0] AlgorithmIdentifier { sha256 | sha1, NULL } }
        let sha256: &'static [u8] = &[
            0x30, 0x11, 0xa0, 0x0f, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01,
            0x05, 0x00,
        ];
        let sha1: &'static [u8] = &[0x30, 0x0d, 0xa0, 0x0b, 0x30, 0x09, 0x06, 0x05, 0x2b, 0x0e, 0x03, 0x02, 0x1a, 0x05, 0x00];
        let alg = |der: &'static [u8]| AlgorithmIdentifier::new(pss.clone(), Some(Any::from_der(der).unwrap().1));
        let a = alg(sha256);
        assert!(weak_signature_reason(&a).is_none(), "PSS with SHA-256 is accepted");
        let a = alg(sha1);
        assert!(weak_signature_reason(&a).unwrap().contains("SHA-1"));
        let none = AlgorithmIdentifier::new(pss.clone(), None);
        assert!(weak_signature_reason(&none).is_some(), "absent PSS params default to SHA-1");
        // plain OIDs through the same entry point: ECDSA SHA-256 and Ed25519 stay accepted, DSA refused
        let ec = AlgorithmIdentifier::new(Oid::from(&[1, 2, 840, 10045, 4, 3, 2]).unwrap(), None);
        assert!(weak_signature_reason(&ec).is_none());
        let ed = AlgorithmIdentifier::new(Oid::from(&[1, 3, 101, 112]).unwrap(), None);
        assert!(weak_signature_reason(&ed).is_none());
        let dsa = AlgorithmIdentifier::new(Oid::from(&[2, 16, 840, 1, 101, 3, 4, 3, 2]).unwrap(), None);
        assert!(weak_signature_reason(&dsa).is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn server_config_vets_every_chain_certificate() {
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let alpn = vec![b"http/1.1".to_vec()];
        let (cp, kp) = write_cert(dir.path(), 2000, 4000);
        let (expired, _) = write_cert(other.path(), 2000, 2001);
        let chain = format!(
            "{}{}",
            std::fs::read_to_string(&cp).unwrap(),
            std::fs::read_to_string(&expired).unwrap()
        );
        let chain_path = dir.path().join("chain.pem");
        std::fs::write(&chain_path, chain).unwrap();
        let e = server_config(&chain_path, &kp, alpn.clone(), MinTlsVersion::V12).unwrap_err();
        assert!(e.contains("certificate #1") && e.contains("chain.pem") && e.contains("expired"), "{e}");
        assert!(!e.contains("PRIVATE KEY"), "{e}");
        // a valid 2-cert chain is accepted
        let (good, _) = write_cert(other.path(), 2000, 4000);
        let chain = format!(
            "{}{}",
            std::fs::read_to_string(&cp).unwrap(),
            std::fs::read_to_string(&good).unwrap()
        );
        std::fs::write(&chain_path, chain).unwrap();
        assert!(server_config(&chain_path, &kp, alpn, MinTlsVersion::V12).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chain_self_signed_root_skips_signature_check_self_issued_does_not() {
        // rcgen cannot sign with SHA-1, so the weak-signature predicate is stubbed:
        // it flags every signature (ECDSA-SHA256 included) as weak.
        fn all_weak(_: &x509_parser::x509::AlgorithmIdentifier<'_>) -> Option<String> {
            Some("stub: weak signature".to_string())
        }
        let dir = tempfile::tempdir().unwrap();
        let (d_root, d_old, d_exp) =
            (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let now = now_unix();
        // self-signed root: accepted despite the "weak" self-signature, with a warning
        let (root, _) = write_cert(d_root.path(), 2000, 4000);
        let root_der = load_certs(&root).unwrap().remove(0);
        let w = check_chain_cert_with(root_der.as_ref(), now, all_weak).expect("root accepted");
        assert!(w.iter().any(|m| m.contains("root")), "{w:?}");
        // an expired self-signed root is still refused
        let (old, _) = write_cert(d_old.path(), 2000, 2001);
        let old_der = load_certs(&old).unwrap().remove(0);
        assert!(check_chain_cert_with(old_der.as_ref(), now, all_weak).unwrap_err().contains("expired"));
        // a CA-signed (non-self-signed) intermediate with a weak signature is refused
        let ca_kp = rcgen::KeyPair::generate().unwrap();
        let mut ca_params = rcgen::CertificateParams::new(vec!["ca.test".to_string()]).unwrap();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        ca_params.distinguished_name.push(rcgen::DnType::CommonName, "test ca");
        let ca = ca_params.self_signed(&ca_kp).unwrap();
        let inter_kp = rcgen::KeyPair::generate().unwrap();
        let mut inter_params = rcgen::CertificateParams::new(vec!["inter.test".to_string()]).unwrap();
        inter_params.distinguished_name.push(rcgen::DnType::CommonName, "test intermediate");
        let inter = inter_params.signed_by(&inter_kp, &ca, &ca_kp).unwrap();
        let inter_der = inter.der().to_vec();
        let e = check_chain_cert_with(&inter_der, now, all_weak).unwrap_err();
        assert!(e.contains("weak signature"), "{e}");
        assert!(check_chain_cert(&inter_der, now).is_ok(), "SHA-256 intermediate passes the real check");
        // a self-ISSUED certificate (same DN as its issuer) signed by ANOTHER key is a path
        // certificate (key rollover): its weak signature is refused, and it is not called a root
        let a_kp = rcgen::KeyPair::generate().unwrap();
        let mut a_params = rcgen::CertificateParams::new(vec!["same.test".to_string()]).unwrap();
        a_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        a_params.distinguished_name.push(rcgen::DnType::CommonName, "same name");
        let a_ca = a_params.self_signed(&a_kp).unwrap();
        let b_kp = rcgen::KeyPair::generate().unwrap();
        let mut x_params = rcgen::CertificateParams::new(vec!["same.test".to_string()]).unwrap();
        x_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        x_params.distinguished_name.push(rcgen::DnType::CommonName, "same name");
        let x = x_params.signed_by(&b_kp, &a_ca, &a_kp).unwrap();
        let x_der = x.der().to_vec();
        {
            let (_, parsed) = x509_parser::parse_x509_certificate(&x_der).unwrap();
            assert_eq!(parsed.subject().as_raw(), parsed.issuer().as_raw(), "precondition: self-issued");
        }
        let e = check_chain_cert_with(&x_der, now, all_weak).unwrap_err();
        assert!(e.contains("stub: weak signature") && e.contains("own key"), "{e}");
        let w = check_chain_cert(&x_der, now).expect("real ECDSA-SHA256 is not weak");
        assert!(w.iter().all(|m| !m.contains("root")), "{w:?}");
        // through server_config: leaf + intermediate + self-signed root is accepted; error text names the path once
        let (cp, kp) = write_cert(dir.path(), 2000, 4000);
        let chain = format!(
            "{}{}{}",
            std::fs::read_to_string(&cp).unwrap(),
            inter.pem(),
            std::fs::read_to_string(&root).unwrap()
        );
        let chain_path = dir.path().join("chain3.pem");
        std::fs::write(&chain_path, chain).unwrap();
        assert!(server_config(&chain_path, &kp, vec![], MinTlsVersion::V12).is_ok());
        let (expired, _) = write_cert(d_exp.path(), 2000, 2001);
        let chain = format!(
            "{}{}",
            std::fs::read_to_string(&cp).unwrap(),
            std::fs::read_to_string(&expired).unwrap()
        );
        std::fs::write(&chain_path, chain).unwrap();
        let e = server_config(&chain_path, &kp, vec![], MinTlsVersion::V12).unwrap_err();
        assert_eq!(e.matches("chain3.pem").count(), 1, "{e}");
    }

    #[cfg(unix)]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn server_config_refuses_group_readable_key() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (cp, kp) = write_cert(dir.path(), 2000, 4000);
        std::fs::set_permissions(&kp, std::fs::Permissions::from_mode(0o644)).unwrap();
        let e = server_config(&cp, &kp, vec![], MinTlsVersion::V12).unwrap_err();
        assert!(e.contains("k.pem") && e.contains("chmod 600"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn min_tls_version_13_config_has_only_tls13() {
        let dir = tempfile::tempdir().unwrap();
        let (cp, kp) = write_cert(dir.path(), 2000, 4000);
        // the TLS 1.3-only config builds; the wire behaviour (a TLS 1.2-only
        // client is refused) is proved in tests/tls_serve_test.rs
        assert!(server_config(&cp, &kp, vec![], MinTlsVersion::V13).is_ok());
        assert_eq!("1.3".parse::<MinTlsVersion>(), Ok(MinTlsVersion::V13));
        assert_eq!("1.2".parse::<MinTlsVersion>(), Ok(MinTlsVersion::V12));
        assert!("1.1".parse::<MinTlsVersion>().is_err());
        assert_eq!(MinTlsVersion::default(), MinTlsVersion::V12);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_config_extra_ca_bundle_added_and_empty_refused() {
        let dir = tempfile::tempdir().unwrap();
        let base = client_config(None).unwrap();
        let ca = rcgen::generate_simple_self_signed(vec!["ca.test".to_string()]).unwrap();
        let good = dir.path().join("ca.pem");
        std::fs::write(&good, ca.cert.pem()).unwrap();
        assert!(client_config(Some(&good)).is_ok());
        let _ = base;
        let empty = dir.path().join("empty.pem");
        std::fs::write(&empty, "").unwrap();
        let e = client_config(Some(&empty)).expect_err("empty bundle refused");
        assert!(e.contains("empty.pem") && e.contains("CA bundle"), "{e}");
        let e = client_config(Some(&dir.path().join("missing.pem"))).expect_err("missing refused");
        assert!(e.contains("missing.pem"), "{e}");
    }
}
