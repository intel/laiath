// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! PDFium-backed page rendering for Anthropic `document` content blocks
//! (`source.type: "base64"`, `media_type: "application/pdf"` — issue #1100
//! gap #5). Always compiled in, mirroring `schema.rs`'s "anthropic is
//! always-on" philosophy — there is no feature flag gating this module.
//!
//! **Build-time vs. runtime**: the `pdfium-render` dependency is configured
//! with `default-features = false` and only `pdfium_latest` / `image_latest`
//! / `thread_safe` selected (see `Cargo.toml`) — neither `static` nor
//! `bindings` is enabled, so `cargo build` never requires the native PDFium
//! shared library or a `bindgen`/libclang toolchain. The native library is
//! only ever touched dynamically (`Pdfium::bind_to_system_library()`, i.e.
//! `dlopen` / `LoadLibrary`) at RUNTIME, lazily, on the first actual
//! base64-PDF document block a request contains. If that dynamic bind
//! fails (library not installed/loadable), [`render_pdf_pages_to_png`]
//! returns a plain `Err(String)` — never panics — and the bind failure is
//! cached (see [`pdfium`]) so subsequent requests don't repeat a doomed
//! `dlopen` attempt.

use std::io::Cursor;
use std::sync::OnceLock;

use pdfium_render::prelude::*;

/// Hard cap on the number of pages rendered from a single PDF document
/// block. This is a soft implementation choice (not an Anthropic spec
/// requirement, and there's no existing page-count cap elsewhere in this
/// crate to mirror the exact number from — `image_fetch::MAX_BODY_BYTES`
/// is the nearest analogous sanity cap, just byte- rather than
/// page-count-flavored) — keeps a pathological multi-thousand-page PDF
/// from generating an unbounded number of `ContentPart::Image` entries.
/// Additional pages beyond this cap are silently dropped rather than
/// rejecting the whole block.
const MAX_PDF_PAGES: usize = 100;

/// Target width/height (pixels) used for every rendered page. A fixed
/// square bound rather than native-resolution rendering — same rationale
/// as `image_fetch`'s size cap: keeps memory/bandwidth bounded regardless
/// of the source PDF's page size. Soft implementation choice.
const RENDER_TARGET_PX: Pixels = 1536;

/// Wrapper making the cached [`Pdfium`] handle usable from a `static
/// OnceLock`. `Pdfium` itself does not auto-derive `Send`/`Sync` (it
/// carries an `Option<*mut FPDF_SYSFONTINFO>` field for a custom
/// platform-default font provider, which we never set). Every actual
/// Pdfium FFI call funnels through the crate's own internal global
/// bindings registry instead of through `self` state — a
/// `once_cell::sync::OnceCell<Box<dyn PdfiumLibraryBindings>>` that the
/// `thread_safe` feature (enabled in `Cargo.toml`) requires to be
/// `Send + Sync`. Our `Pdfium` value is therefore just a stateless handle
/// onto that already-thread-safe global registry; sharing it across
/// threads is safe as long as the font-provider field is never touched
/// concurrently, which we never touch at all.
struct PdfiumHandle(Pdfium);
unsafe impl Send for PdfiumHandle {}
unsafe impl Sync for PdfiumHandle {}

/// Dynamically binds to the system PDFium shared library exactly once per
/// process, caching either the bound handle or the failure reason (per the
/// existing `std::sync::OnceLock` idiom already used by `state.rs` /
/// `server.rs` for other one-time-init resources) so repeated document
/// blocks — across many requests — don't re-attempt a failed
/// `dlopen`/`LoadLibrary` every time.
fn pdfium() -> Result<&'static Pdfium, String> {
    static BOUND: OnceLock<Result<PdfiumHandle, String>> = OnceLock::new();
    BOUND
        .get_or_init(|| {
            Pdfium::bind_to_system_library()
                .map(Pdfium::new)
                .map(PdfiumHandle)
                .map_err(|e| {
                    format!(
                        "PDFium native library could not be loaded (looked for the platform \
                         default, e.g. `pdfium.dll`/`libpdfium.so`, on the system library \
                         search path): {e}"
                    )
                })
        })
        .as_ref()
        .map(|handle| &handle.0)
        .map_err(Clone::clone)
}

/// Renders every page of `pdf_bytes` (a raw, undecoded PDF file) to a PNG
/// image, in page order, capped at [`MAX_PDF_PAGES`]. Returns
/// `(png_bytes, mime)` pairs — `mime` is always `"image/png"`, returned
/// per-page so callers can build `ContentPart::Image { data, mime }`
/// directly without a separate constant lookup.
///
/// Never panics: a missing/unloadable native PDFium library, a corrupt
/// PDF, or a page-render/encode failure all surface as `Err(String)`.
pub fn render_pdf_pages_to_png(pdf_bytes: &[u8]) -> Result<Vec<(Vec<u8>, String)>, String> {
    let pdfium = pdfium()?;
    let document = pdfium
        .load_pdf_from_byte_slice(pdf_bytes, None)
        .map_err(|e| format!("failed to load PDF document: {e}"))?;

    let render_config = PdfRenderConfig::new().set_target_size(RENDER_TARGET_PX, RENDER_TARGET_PX);

    let mut pages: Vec<(Vec<u8>, String)> = Vec::new();
    for page in document.pages().iter().take(MAX_PDF_PAGES) {
        let bitmap = page
            .render_with_config(&render_config)
            .map_err(|e| format!("failed to render PDF page: {e}"))?;
        let image = bitmap
            .as_image()
            .map_err(|e| format!("failed to convert rendered PDF page to an image: {e}"))?;
        let mut png_bytes: Vec<u8> = Vec::new();
        image
            .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .map_err(|e| format!("failed to encode PDF page as PNG: {e}"))?;
        pages.push((png_bytes, "image/png".to_string()));
    }
    Ok(pages)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// This sandbox does not have the PDFium native library installed
    /// (verified: the task's build-time constraint is exactly that this
    /// environment lacks it). This test exercises the graceful-degradation
    /// path — no native PDFium, no panic, a clean `Err(String)` — rather
    /// than actual page rendering, which would require the real library.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_pdf_pages_without_native_library_fails_cleanly() {
        // Not a real PDF — if PDFium somehow WAS bound (unexpected on this
        // sandbox), loading these bytes as a document would fail anyway,
        // so this assertion holds either way: no panic, and an `Err`.
        let result = render_pdf_pages_to_png(b"not a real pdf");
        assert!(result.is_err(), "expected a clean Err, got {result:?}");
    }
}
