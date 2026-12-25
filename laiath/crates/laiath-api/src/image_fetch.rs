// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Remote `https://` image fetch for vision chat-completions requests
//! (issue #1037), shared by both the OpenAI and Anthropic protocol
//! handlers. Fetch is default-on (no feature flag / config gate).
//!
//! Every request runs the following mandatory checks, regardless of mode
//! (see below for what "mode" means):
//!
//!   * scheme allowlist: `https` only (`http://` is rejected with a 400).
//!   * TLS: TLS 1.3 + 1.2, Intel TLS BKM Table 29 suites, groups P-384 /
//!     X25519 / P-256, webpki-roots trust store (see `tls::client_config`).
//!     Connect/TLS failures are logged with host and error only.
//!   * automatic redirect following is disabled; a redirect response is
//!     treated as a fetch failure (simplest safe option — we do not
//!     manually re-validate and follow it).
//!   * 5 second total timeout.
//!   * 10 MiB response cap, enforced both via `Content-Length` (if
//!     present) and by capping bytes actually read from the streamed
//!     body.
//!   * response `Content-Type` must be `image/*`; that header's value
//!     becomes the `mime` on the resulting `ContentPart::Image`.
//!
//! ## Two-mode SSRF guard: direct vs. proxied
//!
//! In addition to the checks above, when there is **no** outbound proxy
//! configured for the target (`proxy_applies_to`: the hyper-util env matcher --
//! `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`; a CGI `REQUEST_METHOD` disables
//! proxies), we connect directly and run our own DNS-resolve + IP-range
//! SSRF guard:
//!
//!   * every resolved IP address for the host is checked against
//!     loopback / link-local (incl. the 169.254.169.254 cloud metadata
//!     address) / private / unspecified / multicast ranges — ANY match
//!     rejects the fetch.
//!
//! When an outbound proxy **is** configured for the target (see
//! [`proxy_applies_to`]; `proxy_configured_for` is only the unparsable-URL
//! fallback), we deliberately build the client WITHOUT
//! `.no_proxy()` (letting it route through the environment-configured
//! proxy as normal) and we SKIP the IP-range guard entirely for that
//! request. This is intentional, not an oversight:
//!
//!   * With an HTTP `CONNECT` tunnel (or plain proxying) through a
//!     corporate/egress proxy, the client's actual TCP peer is the proxy
//!     itself — we never see, and cannot resolve-and-validate, the real
//!     destination IP the proxy ultimately connects to. Performing our
//!     own IP-range check in this mode would at best check nothing
//!     meaningful, and at worst give a false sense of security.
//!   * Some real deployments (including this one) only have outbound
//!     internet access through such a forward proxy — direct connections
//!     are firewalled and hang until timeout. Forcing `.no_proxy()`
//!     unconditionally breaks image fetch entirely in that topology.
//!   * **The documented security boundary in proxied mode is the
//!     deployment's outbound proxy / corporate firewall itself** — it is
//!     expected to be the thing preventing SSRF-style access to internal
//!     / metadata endpoints. This is an accepted trade-off (see task
//!     brief for issue #1037 follow-up), not a gap to "fix" by re-adding
//!     the IP check here — doing so would just be a no-op wrapped in the
//!     appearance of a check, since we can't see the real destination.
//!
//! DNS-rebinding note (direct mode only): `reqwest` (via the OS resolver /
//! hyper) does not expose a clean "connect to this exact validated IP"
//! override without reaching for lower-level connector plumbing. We
//! mitigate the TOCTOU window by resolving and validating the host
//! immediately before constructing the request (see `resolve_and_guard`),
//! minimizing but not eliminating the gap between validation and
//! connection. This residual risk is accepted per the finalized design
//! (see task brief).
//!
//! All failure modes here are surfaced as a 400-class `ApiError::BadRequest`
//! by the caller — never a 500.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, ToSocketAddrs};
use std::time::Duration;

use crate::error::ApiError;

const FETCH_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_BODY_BYTES: u64 = 10 * 1024 * 1024; // 10 MiB

/// Result of a successful remote image fetch: the validated `Content-Type`
/// and the (size-capped) response body bytes.
#[derive(Debug)]
pub struct FetchedImage {
    pub mime: String,
    pub data: Vec<u8>,
}

/// What kind of remote content a fetch is expected to return, and the
/// `Content-Type` check that enforces it. Shared by [`fetch_remote_image`]
/// (Anthropic/OpenAI `image` blocks) and [`fetch_remote_document`]
/// (Anthropic `document` blocks, issue #1100 gap #5) so both go through
/// the exact same SSRF guard / timeout / size-cap machinery below —
/// only the accepted `Content-Type` differs.
#[derive(Clone, Copy)]
enum ExpectedContent {
    /// `Content-Type` must start with `image/`.
    Image,
    /// `Content-Type` must be exactly `application/pdf`. Note this
    /// validates against the FETCHED response's own `Content-Type`
    /// header, the same convention `Image` already uses — the request
    /// never trusts a caller-supplied `media_type` for a `url` source.
    Pdf,
}

impl ExpectedContent {
    fn matches(self, mime: &str) -> bool {
        match self {
            ExpectedContent::Image => mime.starts_with("image/"),
            ExpectedContent::Pdf => mime == "application/pdf",
        }
    }

    fn field_name(self) -> &'static str {
        match self {
            ExpectedContent::Image => "image_url",
            ExpectedContent::Pdf => "document.source",
        }
    }

    fn description(self) -> &'static str {
        match self {
            ExpectedContent::Image => "an image type",
            ExpectedContent::Pdf => "`application/pdf`",
        }
    }
}

/// Fetch `url` (must be `https://`) applying the full SSRF
/// guard + size/timeout/content-type checks described above. Returns a
/// client-facing `ApiError::BadRequest` on any failure.
pub async fn fetch_remote_image(url: &str) -> Result<FetchedImage, ApiError> {
    fetch_remote_resource(url, ExpectedContent::Image).await
}

/// Fetch `url` (must be `https://`) for an Anthropic
/// `document` block's `source.type: "url"` (issue #1100 gap #5), applying
/// the exact same SSRF guard / timeout / size-cap machinery as
/// [`fetch_remote_image`]. The response's `Content-Type` must be exactly
/// `application/pdf` -- this crate does not attempt to sniff/dispatch on
/// arbitrary fetched content, matching the same "trust the server's
/// declared Content-Type, not a caller-supplied hint" convention
/// `fetch_remote_image` already uses. Returns a client-facing
/// `ApiError::BadRequest` on any failure (including a non-PDF
/// Content-Type).
pub async fn fetch_remote_document(url: &str) -> Result<FetchedImage, ApiError> {
    fetch_remote_resource(url, ExpectedContent::Pdf).await
}

async fn fetch_remote_resource(
    url: &str,
    expected: ExpectedContent,
) -> Result<FetchedImage, ApiError> {
    let field = expected.field_name();
    let parsed = reqwest::Url::parse(url)
        .map_err(|e| ApiError::bad_request(format!("{field}.url is not a valid URL: {e}")))?;

    match parsed.scheme() {
        "https" => {}
        "http" => {
            return Err(ApiError::bad_request(format!(
                "{field}.url scheme `http` is not supported; only https is allowed"
            )));
        }
        other => {
            return Err(ApiError::bad_request(format!(
                "{field}.url scheme `{other}` is not supported; only `https` is allowed"
            )));
        }
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| ApiError::bad_request(format!("{field}.url is missing a host")))?;

    // Proxied mode: the client's TCP peer is the proxy, not the real
    // destination, so our own DNS-resolve + IP-range guard is skipped (see
    // module doc). Direct mode: resolve + SSRF-guard immediately before
    // issuing the request -- a re-validation right before connect (rather
    // than a single earlier check) to minimize the TOCTOU window.
    let proxy_scheme = proxy_applies_to(&parsed);
    let proxied = proxy_scheme.is_some();
    if let Some(scheme) = proxy_scheme {
        if let Some(msg) = proxy_scheme_error(&scheme) {
            static WARN_ONCE: std::sync::Once = std::sync::Once::new();
            WARN_ONCE.call_once(|| tracing::warn!("{msg}"));
            return Err(ApiError::bad_request(format!("{field}.url cannot be fetched: {msg}")));
        }
    } else {
        guard_host_addrs(host, parsed.port_or_known_default().unwrap_or(443))?;
    }

    fetch_and_validate(parsed, proxied, expected).await
}

/// Fallback only, used by [`proxy_applies_to`] when the target URL cannot be
/// parsed as a `Uri`: `true` if `HTTPS_PROXY`/`https_proxy` is set. The real
/// proxied/direct decision is `proxy_applies_to`.
fn proxy_configured_for() -> bool {
    ["HTTPS_PROXY", "https_proxy"]
        .iter()
        .any(|name| std::env::var(name).is_ok())
}

/// The proxy decision for a fetch of `target`: `Some(scheme)` when reqwest will
/// route it through a proxy (the scheme of the proxy URL the matcher chose),
/// `None` for a direct fetch. Uses the same environment matcher reqwest uses
/// (hyper-util: `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`; a CGI `REQUEST_METHOD`
/// disables proxies), so a `NO_PROXY` host is direct and gets the SSRF guard,
/// and the scheme checked is the one the client will actually use. A scheme-less
/// proxy value is reported by the matcher as `http`.
fn proxy_applies_to(target: &reqwest::Url) -> Option<String> {
    use hyper_util::client::proxy::matcher::Matcher;
    match target.as_str().parse::<axum::http::Uri>() {
        Ok(uri) => Matcher::from_env()
            .intercept(&uri)
            .map(|i| i.uri().scheme_str().unwrap_or("").to_ascii_lowercase()),
        // an unparsable target: be strict (proxied mode with an empty scheme, which
        // the scheme refusal rejects; the fetch itself then fails on the URL)
        Err(_) => proxy_configured_for().then(String::new),
    }
}

/// `Some(reason)` when the proxy the matcher chose (`scheme`) is not `https`: a
/// plaintext hop to the proxy is refused (CT-35), unless `LAIATH_ALLOW_HTTP_PROXY=1`
/// opts in to an `http` proxy (CONNECT tunnel; the tunnelled TLS session is still
/// verified end to end). Any other scheme (socks, empty) is refused. The text
/// names the variable family, never the proxy URL (it may carry userinfo).
fn proxy_scheme_error(scheme: &str) -> Option<String> {
    let name = "HTTPS_PROXY/ALL_PROXY";
    if scheme == "https" {
        return None;
    }
    if scheme == "http" && std::env::var("LAIATH_ALLOW_HTTP_PROXY").is_ok_and(|v| v == "1") {
        static OPT_IN_WARN_ONCE: std::sync::Once = std::sync::Once::new();
        OPT_IN_WARN_ONCE.call_once(|| {
            tracing::warn!(
                "LAIATH_ALLOW_HTTP_PROXY=1: the hop to the http:// outbound proxy is plaintext; \
                 the tunnelled TLS session to the image host is still verified end to end"
            )
        });
        return None;
    }
    Some(format!(
        "{name} must be an https:// proxy URL; a plaintext (http:// or scheme-less) proxy is refused \
         (set LAIATH_ALLOW_HTTP_PROXY=1 to accept an http:// proxy for the CONNECT tunnel)"
    ))
}

/// Extra CA bundle for the outbound client (`--tls-ca-bundle`), set once at start-up.
static EXTRA_CA_BUNDLE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Register the extra CA bundle used by [`client_tls_config`]. Call before the
/// first fetch; a later call is ignored (one global config).
pub fn set_extra_ca_bundle(path: std::path::PathBuf) {
    let _ = EXTRA_CA_BUNDLE.set(path);
}

/// Outbound TLS config (BKM suites/groups, TLS 1.3 + 1.2, webpki-roots plus the
/// optional extra CA bundle), built once.
fn client_tls_config() -> Result<rustls::ClientConfig, String> {
    static CFG: std::sync::OnceLock<Result<rustls::ClientConfig, String>> =
        std::sync::OnceLock::new();
    CFG.get_or_init(|| crate::tls::client_config(EXTRA_CA_BUNDLE.get().map(|p| p.as_path())))
        .clone()
}

/// The actual HTTP fetch + timeout/redirect/content-type/size validation,
/// factored out of [`fetch_remote_image`] so it can be exercised in tests
/// against a local mock server without tripping the SSRF guard above (which
/// correctly rejects loopback addresses in production and is covered
/// independently by `ssrf_guard_table`). Every real call path goes through
/// `fetch_remote_image`, which always decides `proxied` and runs the guard
/// (in direct mode) first.
async fn fetch_and_validate(
    parsed: reqwest::Url,
    proxied: bool,
    expected: ExpectedContent,
) -> Result<FetchedImage, ApiError> {
    let tls = client_tls_config()
        .map_err(|e| ApiError::bad_request(format!("failed to build TLS config: {e}")))?;
    fetch_and_validate_with(parsed, proxied, expected, tls).await
}

/// [`fetch_and_validate`] with an explicit TLS client config (tests inject a
/// config trusting a test root; production always passes [`client_tls_config`]).
async fn fetch_and_validate_with(
    parsed: reqwest::Url,
    proxied: bool,
    expected: ExpectedContent,
    tls: rustls::ClientConfig,
) -> Result<FetchedImage, ApiError> {
    let mut builder = reqwest::Client::builder()
        .use_preconfigured_tls(tls)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(FETCH_TIMEOUT)
        // Some image hosts (e.g. Wikimedia) reject requests with no
        // `User-Agent` header, which `reqwest` sends none of by default.
        .user_agent(concat!("laiath-api/", env!("CARGO_PKG_VERSION")));
    if !proxied {
        // Direct mode: force a direct connection so the DNS-resolve +
        // IP-range guard we already ran actually reflects the IP we
        // connect to. See module doc for why this is skipped in proxied
        // mode (we'd just be forcing a direct connection nobody asked for
        // and breaking proxy-only deployments).
        builder = builder.no_proxy();
    }
    let client = builder
        .build()
        .map_err(|e| ApiError::bad_request(format!("failed to build HTTP client: {e}")))?;

    let log_host = parsed.host_str().unwrap_or("").to_string();
    let resp = tokio::time::timeout(FETCH_TIMEOUT, client.get(parsed.clone()).send())
        .await
        .map_err(|_| {
            tracing::warn!(host = %log_host, "remote fetch timed out");
            ApiError::bad_request("image_url fetch timed out".to_string())
        })?
        .map_err(|e| {
            if e.is_redirect() {
                ApiError::bad_request(
                    "image_url fetch encountered a redirect; redirects are not followed"
                        .to_string(),
                )
            } else if e.is_timeout() {
                tracing::warn!(host = %log_host, "remote fetch timed out");
                ApiError::bad_request("image_url fetch timed out".to_string())
            } else {
                // Host, error kind and innermost cause only: never the URL
                // (signed URLs carry tokens in path/query).
                let e_nourl = e.without_url();
                let mut cause = e_nourl.to_string();
                let mut src = std::error::Error::source(&e_nourl);
                while let Some(s) = src {
                    cause = s.to_string();
                    src = s.source();
                }
                tracing::warn!(host = %log_host, error = %e_nourl, cause = %cause, "remote fetch failed");
                ApiError::bad_request(format!("image_url fetch failed: {e_nourl}"))
            }
        })?;

    let status = resp.status();
    if status.is_redirection() {
        return Err(ApiError::bad_request(
            "image_url fetch encountered a redirect; redirects are not followed".to_string(),
        ));
    }
    if !status.is_success() {
        return Err(ApiError::bad_request(format!(
            "image_url fetch returned non-2xx status: {status}"
        )));
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .ok_or_else(|| {
            ApiError::bad_request(
                "image_url fetch response is missing a Content-Type header".to_string(),
            )
        })?;
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or(&content_type)
        .trim()
        .to_string();
    if !expected.matches(&mime) {
        return Err(ApiError::bad_request(format!(
            "{} fetch response Content-Type `{mime}` is not {}",
            expected.field_name(),
            expected.description()
        )));
    }

    if let Some(len) = resp.content_length() {
        if len > MAX_BODY_BYTES {
            return Err(ApiError::bad_request(format!(
                "image_url fetch response too large: {len} bytes exceeds the {MAX_BODY_BYTES} byte cap"
            )));
        }
    }

    let mut data: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    use futures_util::StreamExt as _;
    loop {
        let next = tokio::time::timeout(FETCH_TIMEOUT, stream.next())
            .await
            .map_err(|_| {
                tracing::warn!(host = %log_host, "remote fetch timed out");
                ApiError::bad_request("image_url fetch timed out".to_string())
            })?;
        let Some(chunk) = next else { break };
        let chunk =
            chunk.map_err(|e| ApiError::bad_request(format!("image_url fetch failed: {e}")))?;
        if data.len() as u64 + chunk.len() as u64 > MAX_BODY_BYTES {
            return Err(ApiError::bad_request(format!(
                "image_url fetch response exceeds the {MAX_BODY_BYTES} byte cap"
            )));
        }
        data.extend_from_slice(&chunk);
    }

    Ok(FetchedImage { mime, data })
}

/// Resolve `host:port` and reject if ANY resolved address is loopback,
/// link-local (incl. cloud-metadata 169.254.169.254 / fe80::/10), private,
/// unspecified, or multicast.
fn guard_host_addrs(host: &str, port: u16) -> Result<(), ApiError> {
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| ApiError::bad_request(format!("image_url.url host could not be resolved: {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(ApiError::bad_request(
            "image_url.url host resolved to no addresses".to_string(),
        ));
    }
    for addr in &addrs {
        if let Err(reason) = check_ip_allowed(addr.ip()) {
            return Err(ApiError::bad_request(format!(
                "image_url.url host `{host}` resolves to a disallowed address {}: {reason}",
                addr.ip()
            )));
        }
    }
    Ok(())
}

/// Returns `Err(reason)` if `ip` falls in a range that must never be
/// fetched (SSRF guard). Exposed (crate-visible) for direct unit testing.
pub(crate) fn check_ip_allowed(ip: IpAddr) -> Result<(), &'static str> {
    match ip {
        IpAddr::V4(v4) => {
            if v4.is_loopback() {
                return Err("loopback");
            }
            if v4.is_unspecified() {
                return Err("unspecified");
            }
            if v4.is_private() {
                return Err("private");
            }
            if v4.is_link_local() {
                // Covers 169.254.0.0/16, including the 169.254.169.254
                // cloud-metadata address.
                return Err("link-local");
            }
            if v4.is_multicast() {
                return Err("multicast");
            }
            // Carrier-grade NAT (100.64.0.0/10) is not covered by any
            // `std` helper; treat it as private-equivalent since it is
            // never publicly routable to arbitrary destinations.
            if is_cgnat(v4) {
                return Err("carrier-grade-nat");
            }
            Ok(())
        }
        IpAddr::V6(v6) => {
            if v6.is_loopback() {
                return Err("loopback");
            }
            if v6.is_unspecified() {
                return Err("unspecified");
            }
            if v6.is_multicast() {
                return Err("multicast");
            }
            // fc00::/7 (unique local addresses -- IPv6's private range).
            let segments = v6.segments();
            if (segments[0] & 0xfe00) == 0xfc00 {
                return Err("private (unique-local)");
            }
            // fe80::/10 (link-local).
            if (segments[0] & 0xffc0) == 0xfe80 {
                return Err("link-local");
            }
            // IPv4-mapped IPv6 addresses (::ffff:a.b.c.d) must be checked
            // against the same IPv4 rules, otherwise `::ffff:169.254.169.254`
            // would bypass the guard above.
            if let Some(v4) = v6.to_ipv4_mapped() {
                return check_ip_allowed(IpAddr::V4(v4));
            }
            Ok(())
        }
    }
}

/// 100.64.0.0/10 (RFC 6598 carrier-grade NAT).
fn is_cgnat(v4: Ipv4Addr) -> bool {
    let octets = v4.octets();
    octets[0] == 100 && (octets[1] & 0xc0) == 64
}

// ---------------------------------------------------------------------------
// Protocol-level resolution steps (#1037)
// ---------------------------------------------------------------------------
//
// These run in the async handler stage, AFTER model/profile resolution and
// BEFORE the request is translated into an `EngineRequest`. They are the
// only place `ContentPart::ImageUrl` / Anthropic `source.type: "url"` are
// ever turned into real bytes -- by the time `build_engine_request` runs,
// every `ImageUrl` must already be resolved or the request already
// rejected.

/// OpenAI surface: walk every message's content-part list and resolve each
/// `ContentPart::ImageUrl` into `ContentPart::Image` in place. Returns the
/// first fetch error encountered (400-class), if any.
pub async fn resolve_image_urls(
    messages: &mut [crate::protocol::openai::schema::Message],
) -> Result<(), ApiError> {
    use crate::protocol::openai::schema::ContentPart;
    for message in messages.iter_mut() {
        let Some(parts) = message.content_parts.as_mut() else {
            continue;
        };
        for part in parts.iter_mut() {
            if let ContentPart::ImageUrl { url } = part {
                let fetched = fetch_remote_image(url).await?;
                *part = ContentPart::Image {
                    data: fetched.data,
                    mime: fetched.mime,
                };
            }
        }
    }
    Ok(())
}

/// Anthropic surface: walk every message's raw JSON content blocks and
/// rewrite any `{"type":"image","source":{"type":"url","url":"..."}}`
/// block in place into the equivalent
/// `{"type":"image","source":{"type":"base64","media_type":..,"data":..}}`
/// shape, so the existing `parse_anthropic_image_block` base64 path (which
/// runs later, during `EngineRequest` translation) handles it unchanged.
/// Returns the first fetch error encountered (400-class), if any.
pub async fn resolve_anthropic_image_urls(
    messages: &mut [crate::protocol::anthropic::schema::AnthropicMessage],
) -> Result<(), ApiError> {
    use crate::protocol::anthropic::schema::MessageContent;
    for message in messages.iter_mut() {
        let MessageContent::Blocks(blocks) = &mut message.content else {
            continue;
        };
        for block in blocks.iter_mut() {
            if block.block_type() != Some("image") {
                continue;
            }
            let is_url_source = block
                .0
                .get("source")
                .and_then(|s| s.get("type"))
                .and_then(|t| t.as_str())
                == Some("url");
            if !is_url_source {
                continue;
            }
            let url = block
                .0
                .get("source")
                .and_then(|s| s.get("url"))
                .and_then(|u| u.as_str())
                .ok_or_else(|| {
                    ApiError::bad_request("image.source missing `url` string".to_string())
                })?
                .to_string();
            let fetched = fetch_remote_image(&url).await?;
            use base64::Engine as _;
            let data_b64 = base64::engine::general_purpose::STANDARD.encode(&fetched.data);
            block.0 = serde_json::json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": fetched.mime,
                    "data": data_b64,
                }
            });
        }
    }
    Ok(())
}

/// Anthropic surface: walk every message's raw JSON content blocks and
/// rewrite any `{"type":"document","source":{"type":"url","url":"..."}}`
/// block in place into the equivalent
/// `{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":..}}`
/// shape (issue #1100 gap #5), so the existing
/// `parse_anthropic_document_block` base64 path (which runs later, during
/// `EngineRequest` translation) renders it unchanged. The fetch's
/// `Content-Type` must be exactly `application/pdf` -- see
/// `fetch_remote_document` -- so `media_type` on the rewritten block is
/// always `application/pdf`, never the fetched `Content-Type` value
/// verbatim (unlike `resolve_anthropic_image_urls`, where any `image/*`
/// subtype is valid). Returns the first fetch error encountered
/// (400-class), if any.
pub async fn resolve_anthropic_document_urls(
    messages: &mut [crate::protocol::anthropic::schema::AnthropicMessage],
) -> Result<(), ApiError> {
    use crate::protocol::anthropic::schema::MessageContent;
    for message in messages.iter_mut() {
        let MessageContent::Blocks(blocks) = &mut message.content else {
            continue;
        };
        for block in blocks.iter_mut() {
            if block.block_type() != Some("document") {
                continue;
            }
            let is_url_source = block
                .0
                .get("source")
                .and_then(|s| s.get("type"))
                .and_then(|t| t.as_str())
                == Some("url");
            if !is_url_source {
                continue;
            }
            let url = block
                .0
                .get("source")
                .and_then(|s| s.get("url"))
                .and_then(|u| u.as_str())
                .ok_or_else(|| {
                    ApiError::bad_request("document.source missing `url` string".to_string())
                })?
                .to_string();
            let fetched = fetch_remote_document(&url).await?;
            use base64::Engine as _;
            let data_b64 = base64::engine::general_purpose::STANDARD.encode(&fetched.data);
            block.0 = serde_json::json!({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": fetched.mime,
                    "data": data_b64,
                }
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ssrf_guard_table() {
        let cases: &[(&str, bool)] = &[
            ("169.254.169.254", false), // cloud metadata
            ("127.0.0.1", false),       // loopback
            ("10.0.0.5", false),        // private
            ("172.16.0.1", false),      // private
            ("192.168.1.1", false),     // private
            ("100.64.0.1", false),      // CGNAT
            ("0.0.0.0", false),         // unspecified
            ("224.0.0.1", false),       // multicast
            ("::1", false),             // loopback v6
            ("fc00::1", false),         // unique-local v6
            ("fe80::1", false),         // link-local v6
            ("::ffff:169.254.169.254", false), // mapped metadata
            ("8.8.8.8", true),          // public
            ("1.1.1.1", true),          // public
        ];
        for (ip_str, expect_allowed) in cases {
            let ip: IpAddr = ip_str.parse().expect("valid ip literal in test table");
            let result = check_ip_allowed(ip);
            assert_eq!(
                result.is_ok(),
                *expect_allowed,
                "check_ip_allowed({ip_str}) = {result:?}, expected allowed={expect_allowed}"
            );
        }
    }

    // -----------------------------------------------------------------
    // Handler-level integration tests (issue #1037), via a minimal
    // hand-rolled TCP listener that speaks just enough raw HTTP/1.1 to
    // exercise `fetch_and_validate` -- no `wiremock`/`mockito` dev-dep
    // exists in this crate (checked), so this avoids adding one. These
    // deliberately call `fetch_and_validate` directly (not
    // `fetch_remote_image`) since the SSRF guard correctly rejects
    // loopback addresses in production; the guard itself is already
    // covered by `ssrf_guard_table` above.
    // -----------------------------------------------------------------

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Spawn a one-shot raw-HTTP server on `127.0.0.1:0` that reads (and
    /// discards) one request, then writes back `raw_response` verbatim.
    /// Returns the bound `http://127.0.0.1:<port>/` URL.
    async fn spawn_one_shot_server(raw_response: &'static [u8]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                // Best-effort read of the request; ignore errors/timeouts.
                let _ = socket.read(&mut buf).await;
                let _ = socket.write_all(raw_response).await;
                let _ = socket.shutdown().await;
            }
        });
        format!("http://{addr}/")
    }

    /// Like [`spawn_one_shot_server`], but sleeps before responding, to
    /// exercise the fetch timeout path.
    async fn spawn_slow_server(delay: Duration, raw_response: &'static [u8]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                let _ = socket.read(&mut buf).await;
                tokio::time::sleep(delay).await;
                let _ = socket.write_all(raw_response).await;
                let _ = socket.shutdown().await;
            }
        });
        format!("http://{addr}/")
    }

    // A minimal 1x1 valid PNG (67 bytes), well under the 10 MiB cap.
    const TINY_PNG: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x08, 0xd7, 0x63, 0xf8,
        0xcf, 0xc0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn fetch_valid_png_reaches_image_bytes() {
        let mut body = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            TINY_PNG.len()
        )
        .into_bytes();
        body.extend_from_slice(TINY_PNG);
        let response: &'static [u8] = Box::leak(body.into_boxed_slice());
        let url = spawn_one_shot_server(response).await;

        let parsed = reqwest::Url::parse(&url).unwrap();
        let fetched = fetch_and_validate(parsed, false, ExpectedContent::Image)
            .await
            .expect("valid PNG fetch should succeed");
        assert_eq!(fetched.mime, "image/png");
        assert_eq!(fetched.data, TINY_PNG);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn fetch_oversized_body_rejected() {
        let raw_response: &'static [u8] =
            b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 99999999\r\nConnection: close\r\n\r\n";
        let url = spawn_one_shot_server(raw_response).await;

        let parsed = reqwest::Url::parse(&url).unwrap();
        let err = fetch_and_validate(parsed, false, ExpectedContent::Image)
            .await
            .expect_err("oversized Content-Length should be rejected");
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(format!("{err}").contains("too large"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn fetch_non_image_content_type_rejected() {
        let raw_response: &'static [u8] =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 13\r\nConnection: close\r\n\r\n<html></html>";
        let url = spawn_one_shot_server(raw_response).await;

        let parsed = reqwest::Url::parse(&url).unwrap();
        let err = fetch_and_validate(parsed, false, ExpectedContent::Image)
            .await
            .expect_err("non-image Content-Type should be rejected");
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(format!("{err}").contains("Content-Type"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn fetch_slow_response_times_out() {
        let raw_response: &'static [u8] =
            b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 3\r\nConnection: close\r\n\r\nabc";
        // Longer than FETCH_TIMEOUT (5s) so the client's own timeout fires
        // first; the test itself doesn't wait out the full delay because
        // the client aborts at the 5s mark.
        let url = spawn_slow_server(Duration::from_secs(7), raw_response).await;

        let parsed = reqwest::Url::parse(&url).unwrap();
        let err = fetch_and_validate(parsed, false, ExpectedContent::Image)
            .await
            .expect_err("slow response should time out");
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(format!("{err}").contains("timed out"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn fetch_redirect_rejected() {
        let raw_response: &'static [u8] =
            b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/evil\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let url = spawn_one_shot_server(raw_response).await;

        let parsed = reqwest::Url::parse(&url).unwrap();
        let err = fetch_and_validate(parsed, false, ExpectedContent::Image)
            .await
            .expect_err("redirect response should be rejected, not followed");
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(format!("{err}").contains("redirect"));
    }

    // -----------------------------------------------------------------
    // Proxy-mode detection (follow-up to #1037): when `HTTP_PROXY` /
    // `HTTPS_PROXY` are set, `proxy_configured_for` must report proxied
    // mode for the matching scheme so the SSRF IP-range guard is skipped
    // and `.no_proxy()` is not applied; see module doc for why. This
    // mutates process-global env vars, mirroring the existing precedent
    // in `laiath-cache`'s `radix_deprecated_env_noop_test.rs`. No other
    // test in this module reads `*_PROXY` env vars, and this is the only
    // test doing so here, so we don't need extra cross-test locking --
    // but we do save/restore the vars so this test doesn't leak state
    // into whatever real proxy env the CI/dev machine may have.
    // -----------------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn proxy_configured_for_detects_env_vars() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const VARS: &[&str] = &["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"];
        let saved: Vec<(&str, Option<String>)> =
            VARS.iter().map(|v| (*v, std::env::var(*v).ok())).collect();

        // Start from a clean slate regardless of the ambient environment.
        for v in VARS {
            unsafe { std::env::remove_var(v) };
        }

        assert!(!proxy_configured_for(), "no proxy configured -> direct mode");

        unsafe { std::env::set_var("HTTP_PROXY", "http://proxy.example.com:8080") };
        assert!(
            !proxy_configured_for(),
            "HTTP_PROXY alone must not affect https-only fetch"
        );
        unsafe { std::env::remove_var("HTTP_PROXY") };

        unsafe { std::env::set_var("https_proxy", "http://proxy.example.com:8080") };
        assert!(proxy_configured_for(), "lowercase https_proxy must also be honored");
        unsafe { std::env::remove_var("https_proxy") };

        unsafe { std::env::set_var("HTTPS_PROXY", "http://proxy.example.com:8080") };
        assert!(proxy_configured_for(), "HTTPS_PROXY must be honored");
        unsafe { std::env::remove_var("HTTPS_PROXY") };

        assert!(!proxy_configured_for(), "vars removed -> back to direct mode");

        // Restore whatever was there before (real proxy env or unset).
        for (v, val) in saved {
            match val {
                Some(val) => unsafe { std::env::set_var(v, val) },
                None => unsafe { std::env::remove_var(v) },
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plaintext_proxy_refused_https_proxy_accepted() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = clear_proxy_env();
        let target = reqwest::Url::parse("https://img.example.com/a.png").unwrap();
        let decide = || proxy_applies_to(&target).and_then(|s| proxy_scheme_error(&s));
        let none = proxy_applies_to(&target);
        unsafe { std::env::set_var("HTTPS_PROXY", "http://proxy.example.com:8080") };
        let http = decide();
        unsafe { std::env::set_var("HTTPS_PROXY", "proxy.example.com:8080") };
        let bare = decide();
        unsafe { std::env::set_var("HTTPS_PROXY", "HTTPS://proxy.example.com:8443") };
        let https = decide();
        unsafe { std::env::remove_var("HTTPS_PROXY") };
        unsafe { std::env::set_var("https_proxy", "http://proxy.example.com:8080") };
        let lower = decide();
        unsafe { std::env::remove_var("https_proxy") };
        // the matcher's own result decides: an unparsable HTTPS_PROXY falls back to
        // ALL_PROXY=http:// (plaintext, refused); an empty HTTPS_PROXY falls back to
        // ALL_PROXY=https:// (accepted)
        unsafe { std::env::set_var("HTTPS_PROXY", "https://bad host") };
        unsafe { std::env::set_var("ALL_PROXY", "http://127.0.0.1:1") };
        let bad_then_all_http = decide();
        unsafe { std::env::set_var("HTTPS_PROXY", "") };
        unsafe { std::env::set_var("ALL_PROXY", "https://127.0.0.1:1") };
        let empty_then_all_https = decide();
        restore_env(saved);
        assert!(none.is_none(), "no proxy -> direct");
        let e = http.expect("http:// proxy must be refused");
        assert!(e.contains("HTTPS_PROXY") && e.contains("https://"), "{e}");
        assert!(bare.is_some(), "scheme-less proxy is http and must be refused");
        assert!(https.is_none(), "https:// proxy must be accepted");
        assert!(lower.is_some(), "lowercase https_proxy http:// must be refused");
        assert!(bad_then_all_http.is_some(), "unparsable HTTPS_PROXY + ALL_PROXY=http:// must be refused");
        assert!(empty_then_all_https.is_none(), "empty HTTPS_PROXY + ALL_PROXY=https:// must not be refused");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn http_proxy_opt_in_laiath_allow_http_proxy() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = clear_proxy_env();
        let target = reqwest::Url::parse("https://img.example.com/a.png").unwrap();
        let decide = || proxy_applies_to(&target).and_then(|s| proxy_scheme_error(&s));
        unsafe { std::env::set_var("HTTPS_PROXY", "http://proxy.example.com:8080") };
        let unset = decide();
        unsafe { std::env::set_var("LAIATH_ALLOW_HTTP_PROXY", "1") };
        let on = decide();
        unsafe { std::env::set_var("LAIATH_ALLOW_HTTP_PROXY", "0") };
        let zero = decide();
        unsafe { std::env::set_var("LAIATH_ALLOW_HTTP_PROXY", "") };
        let empty = decide();
        unsafe { std::env::set_var("LAIATH_ALLOW_HTTP_PROXY", "1") };
        unsafe { std::env::set_var("HTTPS_PROXY", "socks5://proxy.example.com:1080") };
        let socks = decide();
        restore_env(saved);
        let e = unset.expect("http:// proxy refused without the opt-in");
        assert!(e.contains("LAIATH_ALLOW_HTTP_PROXY"), "{e}");
        assert!(on.is_none(), "LAIATH_ALLOW_HTTP_PROXY=1 accepts an http:// proxy");
        assert!(zero.is_some(), "value 0 must refuse");
        assert!(empty.is_some(), "empty value must refuse");
        assert!(socks.is_some(), "a non-http(s) proxy scheme is refused even with the opt-in");
    }

    const PROXY_VARS: &[&str] = &[
        "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy",
        "LAIATH_ALLOW_HTTP_PROXY",
    ];

    /// Save then clear every proxy-related variable the decision reads.
    fn clear_proxy_env() -> Vec<(&'static str, Option<String>)> {
        let saved = PROXY_VARS.iter().map(|v| (*v, std::env::var(*v).ok())).collect();
        for v in PROXY_VARS {
            unsafe { std::env::remove_var(v) };
        }
        saved
    }

    fn restore_env(saved: Vec<(&'static str, Option<String>)>) {
        for (v, val) in saved {
            match val {
                Some(val) => unsafe { std::env::set_var(v, val) },
                None => unsafe { std::env::remove_var(v) },
            }
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::protocol::anthropic::schema::{AnthropicMessage, ContentBlock, MessageContent};
    use crate::protocol::openai::schema::{ContentPart, Message};

    fn msg_with(parts: Option<Vec<ContentPart>>) -> Message {
        Message {
            role: "user".to_string(),
            content: None,
            content_parts: parts,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }

    fn ablock(v: serde_json::Value) -> AnthropicMessage {
        AnthropicMessage {
            role: "user".to_string(),
            content: MessageContent::Blocks(vec![ContentBlock(v)]),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn data_url_and_limits() {
        // Scheme rejection (data:, file:, ftp:) for image and document, before any DNS or network I/O.
        let e = fetch_remote_image("data:image/png;base64,AAAA").await.unwrap_err().to_string();
        assert!(e.contains("image_url.url scheme `data` is not supported"), "{e}");
        let e = fetch_remote_document("file:///etc/passwd").await.unwrap_err().to_string();
        assert!(e.contains("document.source.url scheme `file` is not supported"), "{e}");
        let e = fetch_remote_image("ftp://example.invalid/x.png").await.unwrap_err().to_string();
        assert!(e.contains("scheme `ftp`"), "{e}");
        // Invalid URL.
        let e = fetch_remote_image("not a url").await.unwrap_err().to_string();
        assert!(e.contains("image_url.url is not a valid URL"), "{e}");
        let e = fetch_remote_document("").await.unwrap_err().to_string();
        assert!(e.contains("document.source.url is not a valid URL"), "{e}");
        // http scheme with an empty host is rejected as an invalid URL by the parser.
        assert!(fetch_remote_image("http://").await.is_err());

        // IP allow table: public v4/v6 pass, mapped and CGNAT edges.
        assert_eq!(check_ip_allowed("8.8.8.8".parse().unwrap()), Ok(()));
        assert_eq!(check_ip_allowed("2606:4700:4700::1111".parse().unwrap()), Ok(()));
        assert_eq!(check_ip_allowed("100.127.255.255".parse().unwrap()), Err("carrier-grade-nat"));
        assert_eq!(check_ip_allowed("100.128.0.1".parse().unwrap()), Ok(()));
        assert_eq!(check_ip_allowed("224.0.0.1".parse().unwrap()), Err("multicast"));
        assert_eq!(check_ip_allowed("::".parse().unwrap()), Err("unspecified"));
        assert_eq!(check_ip_allowed("::1".parse().unwrap()), Err("loopback"));
        assert_eq!(check_ip_allowed("fd00::1".parse().unwrap()), Err("private (unique-local)"));
        assert_eq!(check_ip_allowed("fe80::1".parse().unwrap()), Err("link-local"));
        assert_eq!(check_ip_allowed("ff02::1".parse().unwrap()), Err("multicast"));
        assert_eq!(check_ip_allowed("::ffff:169.254.169.254".parse().unwrap()), Err("link-local"));
        assert_eq!(check_ip_allowed("::ffff:8.8.8.8".parse().unwrap()), Ok(()));
        assert!(is_cgnat(Ipv4Addr::new(100, 64, 0, 0)));
        assert!(!is_cgnat(Ipv4Addr::new(100, 63, 255, 255)));

        // OpenAI resolve: messages without parts and text parts pass through; a data: image part is rejected.
        let mut msgs = vec![
            msg_with(None),
            msg_with(Some(vec![ContentPart::Text("hi".to_string())])),
        ];
        resolve_image_urls(&mut msgs).await.expect("no url parts");
        assert!(matches!(&msgs[1].content_parts.as_ref().unwrap()[0], ContentPart::Text(t) if t == "hi"));
        msgs.push(msg_with(Some(vec![ContentPart::ImageUrl { url: "data:image/png;base64,AAAA".to_string() }])));
        let e = resolve_image_urls(&mut msgs).await.unwrap_err().to_string();
        assert!(e.contains("scheme `data`"), "{e}");

        // Anthropic resolve: text content, non-image/non-url blocks are untouched; missing url and data: urls error.
        let mut msgs = vec![
            AnthropicMessage { role: "user".to_string(), content: MessageContent::Text("hello".to_string()) },
            ablock(serde_json::json!({"type": "text", "text": "t"})),
            ablock(serde_json::json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}})),
            ablock(serde_json::json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AAAA"}})),
        ];
        resolve_anthropic_image_urls(&mut msgs).await.expect("nothing to fetch");
        resolve_anthropic_document_urls(&mut msgs).await.expect("nothing to fetch");
        if let MessageContent::Blocks(b) = &msgs[2].content {
            assert_eq!(b[0].0["source"]["type"], "base64");
        } else {
            panic!("blocks expected");
        }
        let mut bad = vec![ablock(serde_json::json!({"type": "image", "source": {"type": "url"}}))];
        let e = resolve_anthropic_image_urls(&mut bad).await.unwrap_err().to_string();
        assert!(e.contains("image.source missing `url` string"), "{e}");
        let mut bad = vec![ablock(serde_json::json!({"type": "document", "source": {"type": "url"}}))];
        let e = resolve_anthropic_document_urls(&mut bad).await.unwrap_err().to_string();
        assert!(e.contains("document.source missing `url` string"), "{e}");
        let mut bad = vec![ablock(serde_json::json!({"type": "image", "source": {"type": "url", "url": "data:image/png;base64,AAAA"}}))];
        let e = resolve_anthropic_image_urls(&mut bad).await.unwrap_err().to_string();
        assert!(e.contains("scheme `data`"), "{e}");
        let mut bad = vec![ablock(serde_json::json!({"type": "document", "source": {"type": "url", "url": "data:application/pdf;base64,AAAA"}}))];
        let e = resolve_anthropic_document_urls(&mut bad).await.unwrap_err().to_string();
        assert!(e.contains("document.source.url scheme `data`"), "{e}");
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // Same raw one-shot TCP server shape as `tests::spawn_one_shot_server`
    // (a sibling private module, so it is re-declared here).
    async fn wp24d1_server(raw_response: &'static [u8]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                let _ = socket.read(&mut buf).await;
                let _ = socket.write_all(raw_response).await;
                let _ = socket.shutdown().await;
            }
        });
        format!("http://{addr}/")
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24d1_guard_host_addrs_rejects_loopback_and_unresolvable() {
        // IP literal: no DNS involved; loopback is refused by check_ip_allowed.
        let e = guard_host_addrs("127.0.0.1", 80).unwrap_err().to_string();
        assert!(e.contains("resolves to a disallowed address 127.0.0.1"), "{e}");
        assert!(e.contains("loopback"), "{e}");
        // Public literal passes.
        assert!(guard_host_addrs("8.8.8.8", 443).is_ok());
        // A host name with spaces never resolves (getaddrinfo EAI_NONAME).
        let e = guard_host_addrs("invalid host name", 80).unwrap_err().to_string();
        assert!(e.contains("host could not be resolved"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp24d1_fetch_missing_content_type_rejected() {
        let url = wp24d1_server(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        let parsed = reqwest::Url::parse(&url).unwrap();
        let err = fetch_and_validate(parsed, false, ExpectedContent::Image)
            .await
            .expect_err("missing Content-Type must be rejected");
        assert!(format!("{err}").contains("missing a Content-Type header"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp24d1_fetch_truncated_body_fails() {
        // Content-Length promises 100 bytes, the server closes after 3: the body stream errors.
        let url = wp24d1_server(
            b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 100\r\nConnection: close\r\n\r\nabc",
        )
        .await;
        let parsed = reqwest::Url::parse(&url).unwrap();
        let err = fetch_and_validate(parsed, false, ExpectedContent::Image)
            .await
            .expect_err("truncated body must fail");
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(format!("{err}").contains("image_url fetch failed"), "{err}");
    }
}

// Serializes the tests that reach the `remote fetch failed` warn callsite: a thread-scoped capture
// subscriber must not race with other tests hitting the same callsite on subscriber-less threads.
#[cfg(test)]
static FETCH_LOG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod cov_tests_w3 {
    // wp28m1 wave 3 (t188): fetch_and_validate / fetch_remote_resource / resolve_* arms that the earlier modules left cold.
    use super::*;
    use crate::protocol::anthropic::schema::{AnthropicMessage, ContentBlock, MessageContent};
    use crate::protocol::openai::schema::{ContentPart, Message};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // Answers at most `max_conns` connections with `raw` (bounded accept loop), returns its `http://` base URL.
    async fn wp28m1_server(raw: Vec<u8>, max_conns: usize) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            for _ in 0..max_conns {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                let raw = raw.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = socket.read(&mut buf).await;
                    let _ = socket.write_all(&raw).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        format!("http://{addr}/")
    }

    fn wp28m1_response(content_type: &str, body: &[u8]) -> Vec<u8> {
        let mut r = format!("HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).into_bytes();
        r.extend_from_slice(body);
        r
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn wp28m1_fetch_and_validate_error_arms_and_pdf_success() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // non-2xx status
        let url = wp28m1_server(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(), 1).await;
        let e = fetch_and_validate(reqwest::Url::parse(&url).unwrap(), false, ExpectedContent::Image).await.unwrap_err().to_string();
        assert!(e.contains("non-2xx status") && e.contains("404"), "{e}");

        // connection refused: bind then drop the listener so nothing accepts on the port
        let l = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let dead = format!("http://{}/", l.local_addr().expect("addr"));
        drop(l);
        let e = fetch_and_validate(reqwest::Url::parse(&dead).unwrap(), false, ExpectedContent::Image).await.unwrap_err().to_string();
        assert!(e.contains("image_url fetch failed"), "{e}");

        // chunked body with no Content-Length that passes the cap: 11 MiB sent in 1 MiB chunks (bounded loop)
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let Ok((mut s, _)) = listener.accept().await else { return };
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf).await;
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").await;
            let chunk = vec![0u8; 1 << 20];
            for _ in 0..12 {
                if s.write_all(b"100000\r\n").await.is_err()
                    || s.write_all(&chunk).await.is_err()
                    || s.write_all(b"\r\n").await.is_err()
                {
                    break;
                }
            }
        });
        let url = format!("http://{addr}/");
        let e = fetch_and_validate(reqwest::Url::parse(&url).unwrap(), false, ExpectedContent::Image).await.unwrap_err().to_string();
        assert!(e.contains("response exceeds the") && e.contains("byte cap"), "{e}");

        // a PDF fetch: image/png is refused, application/pdf (with a parameter) is returned with its bytes
        let url = wp28m1_server(wp28m1_response("image/png", b"x"), 1).await;
        let e = fetch_and_validate(reqwest::Url::parse(&url).unwrap(), false, ExpectedContent::Pdf).await.unwrap_err().to_string();
        assert!(e.contains("Content-Type `image/png`"), "{e}");
        let url = wp28m1_server(wp28m1_response("application/pdf; charset=binary", b"%PDF-1.4"), 1).await;
        let got = fetch_and_validate(reqwest::Url::parse(&url).unwrap(), false, ExpectedContent::Pdf).await.expect("pdf fetch");
        assert_eq!((got.mime.as_str(), got.data.as_slice()), ("application/pdf", &b"%PDF-1.4"[..]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn wp28m1_resolve_through_a_local_proxy_and_direct_guard() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const VARS: &[&str] = &["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy", "LAIATH_ALLOW_HTTP_PROXY"];
        let saved: Vec<(&str, Option<String>)> = VARS.iter().map(|v| (*v, std::env::var(*v).ok())).collect();
        // SAFETY: tests run with --test-threads=1; every variable is restored below, before any assert.
        for v in VARS {
            unsafe { std::env::remove_var(v) };
        }

        // direct mode: a loopback target is stopped by the SSRF guard before any connection
        let direct = fetch_remote_image("https://127.0.0.1:9/x.png").await.unwrap_err().to_string();

        // proxied mode: the "proxy" is a local server (answers every CONNECT with 502), the SSRF guard is
        // skipped and the destination host never resolves; the fetch still fails, but not in the guard.
        let proxy = wp28m1_server(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(), 4).await;
        // SAFETY: --test-threads=1, restored below.
        unsafe { std::env::set_var("HTTPS_PROXY", proxy.trim_end_matches('/')) };
        // the fake proxy is plaintext: opt in to an http:// proxy (restored below)
        unsafe { std::env::set_var("LAIATH_ALLOW_HTTP_PROXY", "1") };
        let one = fetch_remote_image("https://wp28m1-dest.invalid/a.png").await;
        let mut openai = vec![Message {
            role: "user".to_string(),
            content: None,
            content_parts: Some(vec![ContentPart::ImageUrl { url: "http://wp28m1-dest.invalid/b.png".to_string() }]),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }];
        let r_openai = resolve_image_urls(&mut openai).await;
        let mut anth = vec![AnthropicMessage {
            role: "user".to_string(),
            content: MessageContent::Blocks(vec![ContentBlock(
                serde_json::json!({"type": "image", "source": {"type": "url", "url": "http://wp28m1-dest.invalid/c.png"}}),
            )]),
        }];
        let r_anth = resolve_anthropic_image_urls(&mut anth).await;
        let mut doc = vec![AnthropicMessage {
            role: "user".to_string(),
            content: MessageContent::Blocks(vec![ContentBlock(
                serde_json::json!({"type": "document", "source": {"type": "url", "url": "http://wp28m1-dest.invalid/d.pdf"}}),
            )]),
        }];
        let r_doc = resolve_anthropic_document_urls(&mut doc).await;

        for (v, val) in saved {
            match val {
                // SAFETY: --test-threads=1, restoring the value seen at entry.
                Some(val) => unsafe { std::env::set_var(v, val) },
                None => unsafe { std::env::remove_var(v) },
            }
        }

        assert!(direct.contains("resolves to a disallowed address 127.0.0.1") && direct.contains("loopback"), "{direct}");
        // proxied: the guard did not run (no "disallowed address"); the CONNECT to the fake proxy failed
        let one = one.unwrap_err().to_string();
        assert!(one.contains("image_url fetch failed") && !one.contains("disallowed address"), "{one}");
        // an `http://` URL is a 400 on the OpenAI image, Anthropic image and Anthropic document paths
        for r in [r_openai, r_anth, r_doc] {
            let e = r.expect_err("http:// must be rejected").to_string();
            assert!(e.contains("only https is allowed"), "{e}");
        }
        // the unresolved http:// part is left as is (nothing was fetched)
        assert!(matches!(&openai[0].content_parts.as_ref().unwrap()[0], ContentPart::ImageUrl { .. }));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn no_proxy_target_is_direct_and_runs_the_ssrf_guard() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const VARS: &[&str] = &[
            "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy",
            "NO_PROXY", "no_proxy", "LAIATH_ALLOW_HTTP_PROXY",
        ];
        let saved: Vec<(&str, Option<String>)> = VARS.iter().map(|v| (*v, std::env::var(*v).ok())).collect();
        // SAFETY: FETCH_LOG_LOCK is held; every variable is restored below, before any assert.
        for v in VARS {
            unsafe { std::env::remove_var(v) };
        }
        // a plaintext proxy that is NOT opted in: a proxied fetch would be refused by the scheme check
        unsafe { std::env::set_var("HTTPS_PROXY", "http://127.0.0.1:1") };
        let proxied_err = fetch_remote_image("https://127.0.0.1:9/x.png").await.unwrap_err().to_string();
        unsafe { std::env::set_var("NO_PROXY", "127.0.0.1") };
        let direct_err = fetch_remote_image("https://127.0.0.1:9/x.png").await.unwrap_err().to_string();
        for (v, val) in saved {
            match val {
                Some(val) => unsafe { std::env::set_var(v, val) },
                None => unsafe { std::env::remove_var(v) },
            }
        }
        assert!(proxied_err.contains("HTTPS_PROXY") && proxied_err.contains("https://"), "{proxied_err}");
        // NO_PROXY target: direct, no proxy-scheme refusal, the SSRF guard answers
        assert!(!direct_err.contains("HTTPS_PROXY"), "{direct_err}");
        assert!(direct_err.contains("disallowed address") && direct_err.contains("loopback"), "{direct_err}");
    }
}

#[cfg(test)]
mod tls_fetch_tests {
    // CT-57 G2: https-only scheme, BKM client TLS config, certificate verification. The only test root
    // lives in `test_client_config` (cfg(test)); production uses `client_tls_config()` (webpki-roots).
    use super::*;
    use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn test_client_config(root: CertificateDer<'static>) -> rustls::ClientConfig {
        let mut roots = rustls::RootCertStore::empty();
        roots.add(root).expect("add test root");
        rustls::ClientConfig::builder_with_provider(crate::tls::bkm_provider())
            .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
            .expect("versions")
            .with_root_certificates(roots)
            .with_no_client_auth()
    }

    /// TLS server on 127.0.0.1:0 answering at most `max_conns` connections (bounded loop) with a 200
    /// `image/png`; returns the port. The certificate is valid for `localhost` only.
    async fn spawn_tls_server(cert: &rcgen::CertifiedKey, max_conns: usize) -> u16 {
        let key = PrivatePkcs8KeyDer::from(cert.key_pair.serialize_der());
        let cfg = rustls::ServerConfig::builder_with_provider(crate::tls::bkm_provider())
            .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
            .expect("versions")
            .with_no_client_auth()
            .with_single_cert(vec![cert.cert.der().clone()], key.into())
            .expect("server cert");
        let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(cfg));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        tokio::spawn(async move {
            for _ in 0..max_conns {
                let Ok((tcp, _)) = listener.accept().await else { break };
                let acceptor = acceptor.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(tcp).await else { return };
                    let mut buf = [0u8; 4096];
                    let _ = tls.read(&mut buf).await;
                    let _ = tls
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 3\r\nConnection: close\r\n\r\npng")
                        .await;
                    let _ = tls.shutdown().await;
                });
            }
        });
        port
    }

    fn url(host: &str, port: u16) -> reqwest::Url {
        reqwest::Url::parse(&format!("https://{host}:{port}/x.png")).unwrap()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn http_scheme_is_rejected_with_400() {
        let e = fetch_remote_image("http://example.invalid/a.png").await.unwrap_err();
        assert!(e.to_string().contains("only https is allowed"), "{e}");
        let e = fetch_remote_document("http://example.invalid/a.pdf").await.unwrap_err();
        assert!(e.to_string().contains("only https is allowed"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn preconfigured_client_fetches_from_trusted_tls_server() {
        // Proves the built reqwest client really uses our rustls ClientConfig (version match) and completes a TLS request.
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let port = spawn_tls_server(&cert, 1).await;
        let tls = test_client_config(cert.cert.der().clone());
        let got = fetch_and_validate_with(url("localhost", port), false, ExpectedContent::Image, tls)
            .await
            .expect("fetch over TLS with trusted test root");
        assert_eq!((got.mime.as_str(), got.data.as_slice()), ("image/png", &b"png"[..]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn self_signed_certificate_is_rejected() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Production config (webpki-roots): the self-signed test server is untrusted.
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let port = spawn_tls_server(&cert, 1).await;
        let e = fetch_and_validate(url("localhost", port), false, ExpectedContent::Image)
            .await
            .unwrap_err()
            .to_string();
        assert!(e.contains("image_url fetch failed"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn fetch_failure_log_has_host_not_path_or_query() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::sync::{Arc, Mutex};
        struct W(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for W {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Arc::new(Mutex::new(Vec::new()));
        let b2 = buf.clone();
        let sub = tracing_subscriber::fmt()
            .with_writer(move || W(b2.clone()))
            .with_ansi(false)
            .finish();
        let _guard = tracing::subscriber::set_default(sub);

        // Reserve a port, then close it so the connect is refused.
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        drop(l);
        let u = reqwest::Url::parse(&format!("https://localhost:{port}/secret/p.png?sig=TOKEN")).unwrap();
        let tls = test_client_config(
            rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap().cert.der().clone(),
        );
        let e = fetch_and_validate_with(u, false, ExpectedContent::Image, tls).await.unwrap_err().to_string();
        assert!(!e.contains("sig=TOKEN"), "client error leaks the query: {e}");
        let text = String::from_utf8_lossy(&buf.lock().unwrap()).into_owned();
        assert!(text.contains("localhost") && text.contains("remote fetch failed"), "{text}");
        assert!(!text.contains("sig=TOKEN") && !text.contains("/secret/"), "log leaks the URL: {text}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn wrong_host_certificate_is_rejected() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The root is trusted but the certificate is for `localhost`; connecting by IP must fail name verification.
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let port = spawn_tls_server(&cert, 1).await;
        let tls = test_client_config(cert.cert.der().clone());
        let e = fetch_and_validate_with(url("127.0.0.1", port), false, ExpectedContent::Image, tls)
            .await
            .unwrap_err()
            .to_string();
        assert!(e.contains("image_url fetch failed"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn expired_certificate_is_rejected() {
        let _l = super::FETCH_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Same trusted-root setup as `preconfigured_client_fetches_from_trusted_tls_server` (which passes),
        // but the certificate's validity window ended in the past: only expiry can fail verification.
        let mut params = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        params.not_before = rcgen::date_time_ymd(2000, 1, 1);
        params.not_after = rcgen::date_time_ymd(2001, 1, 1);
        let key_pair = rcgen::KeyPair::generate().unwrap();
        let cert = rcgen::CertifiedKey { cert: params.self_signed(&key_pair).unwrap(), key_pair };
        let port = spawn_tls_server(&cert, 1).await;
        let tls = test_client_config(cert.cert.der().clone());
        let e = fetch_and_validate_with(url("localhost", port), false, ExpectedContent::Image, tls)
            .await
            .unwrap_err()
            .to_string();
        assert!(e.contains("image_url fetch failed"), "{e}");
    }
}
