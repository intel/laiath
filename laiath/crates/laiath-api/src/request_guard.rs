// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Request guard: `Host` and `Origin` checks for the HTTP API.
//!
//! Why: a server bound to loopback is still reachable by any web page the
//! user opens, through DNS rebinding (a foreign name resolving to 127.0.0.1)
//! and through body-less cross-site POSTs (a plain HTML form or `fetch` with
//! `no-cors` needs no preflight). The server has no authentication, so the
//! browser's same-origin policy is the only barrier; this module closes the
//! two gaps by rejecting requests whose `Host` or `Origin` header does not
//! belong to the deployment.
//!
//! Which requests stay allowed: a request with no `Origin` header (the
//! OpenAI/Anthropic SDKs, curl and CI drivers send none; browsers always send
//! one on cross-site writes) and a request with no `Host` header (HTTP/1.0
//! and in-process `oneshot` tests). Loopback origins are always allowed.
//!
//! Wildcard-bind rule: when the server binds `0.0.0.0` or `::` (or a
//! non-`localhost` hostname) the legitimate `Host` values are not knowable,
//! so the `Host` check is off unless extra names are configured; the
//! `Origin` check still applies. [`network_exposure_warning`] tells the
//! operator that such a bind has no authentication.
//!
//! Pure functions carry the rules so they are unit-testable; the two axum
//! middlewares only read headers and call them. This module does not use
//! `AppState`, so it builds with the `http` feature alone.

use std::net::IpAddr;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

/// Strip IPv6 brackets and lowercase; IP literals are re-printed in canonical form.
fn normalize_host(host: &str) -> String {
    let h = host.trim();
    let h = h.strip_prefix('[').and_then(|s| s.strip_suffix(']')).unwrap_or(h);
    match h.parse::<IpAddr>() {
        Ok(ip) => ip.to_string(),
        Err(_) => h.to_ascii_lowercase(),
    }
}

/// True for `localhost` (case-insensitive), any IPv4 in 127.0.0.0/8, `::1` and `[::1]`.
pub fn is_loopback_host(host: &str) -> bool {
    let h = normalize_host(host);
    if h == "localhost" {
        return true;
    }
    match h.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback() && (ip.is_ipv4() || ip == IpAddr::from([0, 0, 0, 0, 0, 0, 0, 1])),
        Err(_) => false,
    }
}

/// Split a `Host` header value into its host part (no port, no brackets).
fn host_without_port(value: &str) -> &str {
    let v = value.trim();
    if let Some(rest) = v.strip_prefix('[') {
        return match rest.find(']') {
            Some(i) => &rest[..i],
            None => v,
        };
    }
    // A bare IPv6 literal has several colons and no port.
    if v.matches(':').count() > 1 {
        return v;
    }
    match v.rfind(':') {
        Some(i) => &v[..i],
        None => v,
    }
}

/// Which `Host` header values are accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostCheck {
    /// Every `Host` is accepted (wildcard bind with no extra names).
    Off,
    /// Only these names (normalized) are accepted; loopback names always are.
    AllowList(Vec<String>),
}

impl HostCheck {
    /// Build the check for a bind address plus extra allowed names.
    pub fn for_bind(bind_host: &str, extra: &[String]) -> HostCheck {
        let mut list: Vec<String> =
            vec!["localhost".into(), "127.0.0.1".into(), "::1".into()];
        let bind = normalize_host(bind_host);
        let wildcard = bind == "0.0.0.0" || bind == "::";
        let is_ip = bind.parse::<IpAddr>().is_ok();
        if !is_loopback_host(&bind) {
            if wildcard || !is_ip {
                if extra.is_empty() {
                    return HostCheck::Off;
                }
            } else {
                list.push(bind);
            }
        }
        for e in extra {
            let n = normalize_host(e);
            if !n.is_empty() && !list.contains(&n) {
                list.push(n);
            }
        }
        HostCheck::AllowList(list)
    }

    /// Check a `Host` header value (port and brackets are handled).
    pub fn allows(&self, host_header: &str) -> bool {
        match self {
            HostCheck::Off => true,
            HostCheck::AllowList(list) => {
                let h = normalize_host(host_without_port(host_header));
                is_loopback_host(&h) || list.contains(&h)
            }
        }
    }
}

/// Which foreign `Origin` values are accepted besides loopback ones.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OriginPolicy {
    /// `--cors-origin off`: loopback origins only.
    Off,
    /// `--cors-origin *`: any origin, for read methods only.
    Any,
    /// `--cors-origin <origin>`: that origin (any method) plus loopback.
    Specific(String),
}

impl OriginPolicy {
    /// Map the `--cors-origin` value.
    pub fn from_cors(cors_origin: &str) -> OriginPolicy {
        match cors_origin {
            "off" => OriginPolicy::Off,
            "*" => OriginPolicy::Any,
            o => OriginPolicy::Specific(o.to_string()),
        }
    }
}

/// `(scheme lowercase, host lowercase, port)` of `scheme://host[:port]`.
fn parse_origin(origin: &str) -> Option<(String, String, Option<u16>)> {
    let (scheme, rest) = origin.trim().split_once("://")?;
    let rest = rest.trim_end_matches('/');
    if rest.is_empty() || rest.contains('/') {
        return None;
    }
    let (host, port_str) = if let Some(r) = rest.strip_prefix('[') {
        let i = r.find(']')?;
        (&r[..i], &r[i + 1..])
    } else {
        match rest.rfind(':') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        }
    };
    let port = match port_str.strip_prefix(':') {
        Some(p) => Some(p.parse::<u16>().ok()?),
        None if port_str.is_empty() => None,
        None => return None,
    };
    Some((scheme.to_ascii_lowercase(), normalize_host(host), port))
}

/// Decide whether an `Origin` header value is accepted.
pub fn origin_allowed(policy: &OriginPolicy, origin: &str, read_method: bool) -> bool {
    let Some((scheme, host, port)) = parse_origin(origin) else {
        return false;
    };
    if (scheme == "http" || scheme == "https") && is_loopback_host(&host) {
        return true;
    }
    match policy {
        OriginPolicy::Off => false,
        OriginPolicy::Any => read_method,
        OriginPolicy::Specific(o) => parse_origin(o)
            .map(|p| p == (scheme, host, port))
            .unwrap_or(false),
    }
}

/// Configuration shared with the middleware.
#[derive(Clone)]
pub struct GuardConfig {
    pub host_check: HostCheck,
    pub origin_policy: OriginPolicy,
}

fn forbidden(msg: String) -> Response {
    (
        StatusCode::FORBIDDEN,
        [(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; charset=utf-8"))],
        msg,
    )
        .into_response()
}

fn header_str<'a>(req: &'a Request, name: header::HeaderName) -> Option<std::borrow::Cow<'a, str>> {
    req.headers()
        .get(name)
        .map(|v| String::from_utf8_lossy(v.as_bytes()))
}

/// Middleware: reject a disallowed `Host`, then a disallowed `Origin`.
pub async fn request_guard(
    State(cfg): State<Arc<GuardConfig>>,
    req: Request,
    next: Next,
) -> Response {
    // HTTP/2 carries the authority in the URI (`:authority`), not a Host header.
    let host = header_str(&req, header::HOST)
        .or_else(|| req.uri().authority().map(|a| std::borrow::Cow::Owned(a.as_str().to_string())));
    if let Some(host) = host {
        if !cfg.host_check.allows(&host) {
            tracing::warn!(method = %req.method(), path = %req.uri().path(), host = %host, "request rejected: Host not allowed");
            return forbidden(format!("forbidden: Host {host} not allowed\n"));
        }
    }
    if let Some(origin) = header_str(&req, header::ORIGIN) {
        let read_method = matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
        if !origin_allowed(&cfg.origin_policy, &origin, read_method) {
            tracing::warn!(method = %req.method(), path = %req.uri().path(), origin = %origin, "request rejected: Origin not allowed");
            return forbidden(format!("forbidden: Origin {origin} not allowed\n"));
        }
    }
    next.run(req).await
}

/// Middleware for admin routes: browsers have no use for them, so any `Origin` is rejected.
pub async fn admin_origin_guard(req: Request, next: Next) -> Response {
    if let Some(origin) = header_str(&req, header::ORIGIN) {
        tracing::warn!(method = %req.method(), path = %req.uri().path(), origin = %origin, "admin request rejected: Origin present");
        return forbidden("forbidden: admin routes do not accept browser requests\n".to_string());
    }
    next.run(req).await
}

/// Startup warning for a non-loopback bind; `None` for loopback.
pub fn network_exposure_warning(host: &str, port: u16, enable_admin: bool) -> Option<String> {
    if is_loopback_host(host) {
        return None;
    }
    let mut msg = format!(
        "laiath-api listens on {host}:{port}, which is reachable from the network. \
The server has no authentication: anyone who can reach this address can use the API."
    );
    if enable_admin {
        msg.push_str(
            " The admin routes (--enable-admin: /shutdown, /v1/admin/*) are reachable too.",
        );
    }
    Some(msg)
}
