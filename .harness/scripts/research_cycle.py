#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Research cycle: harvest new-feature signal from vLLM, SGLang, arXiv, and HF
Daily Papers, then drop anything already tracked in this repo.

Mechanical half of the "rolling feature pool" workflow. This script does NOT
score or prioritize candidates -- that step needs an agent reading each
abstract/PR body, not a regex. It emits the surviving candidates as JSON; a
human or agent takes it from there and writes the ranked table into
docs/features/feature-pool.md.

Sources (last N days, default 14):
  - vLLM merged PRs      (gh api search/issues, GitHub CLI must be authenticated)
  - SGLang merged PRs    (gh api search/issues)
  - arXiv                (export.arxiv.org/api/query, targeted keyword search)
  - hf-mirror weights    (hf-mirror.com/api/models: new speculative-decoding
                          drafters / LoRA adapters / quantized builds for each
                          base model in docs/models/supported-models.yaml,
                          tagged with `quant_fit` vs the quants LAIATH serves)
  - HF Daily Papers      (hf-mirror.com/api/daily_papers -- huggingface.co itself
                          can fail behind a TLS-inspecting proxy;
                          hf-mirror.com is a public third-party mirror of this endpoint)

Dedup against:
  - docs/features/feature-registry.yaml  (every feature_id/feature_name LAIATH
    already tracks, regardless of claimed_delivery_level -- "proposed" still
    counts as already-known, not a fresh gap)
  - docs/features/feature-pool.md        (its YAML frontmatter `seen_keys`
    list: arXiv ids / PR urls already evaluated in a prior cycle, accepted or
    rejected, so we never re-litigate the same item)

Exit codes:
    0 -- ran to completion (individual source failures are reported inline,
         not fatal -- a proxy hiccup on one source shouldn't kill the run).
    2 -- required Python module missing, or repo layout doesn't match
         (feature-registry.yaml not found at the expected path).

CLI:
    python research_cycle.py                    # JSON to stdout
    python research_cycle.py --days 14           # override window
    python research_cycle.py --out FILE          # also write JSON to a file
    python research_cycle.py --skip-github       # skip vLLM/SGLang (proxy down)

Project root is detected as `Path(__file__).resolve().parents[2]`
(script lives at `.harness/scripts/`).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_REGISTRY = REPO_ROOT / "docs" / "features" / "feature-registry.yaml"
FEATURE_POOL_MD = REPO_ROOT / "docs" / "features" / "feature-pool.md"

ATOM_NS = {"a": "http://www.w3.org/2005/Atom"}


def _die(msg: str, code: int = 2) -> None:
    print(f"research_cycle: {msg}", file=sys.stderr)
    sys.exit(code)


def _import_yaml() -> Any:
    try:
        import yaml  # type: ignore
    except ImportError:
        _die("pyyaml is required. Install with: pip install pyyaml")
    return yaml


# ---------------------------------------------------------------------------
# Filters (validated interactively before this script existed -- see the
# LAIATH-2026-09 research-cycle session notes for the false-positive/negative
# tuning that produced these patterns)
# ---------------------------------------------------------------------------

PR_NOISE = re.compile(r"\b(fix|fixed|fixing|bugfix|bugifx|docs?|cookbook|test|ci)\b", re.IGNORECASE)
PR_SIGNAL = re.compile(
    r"speculative|spec.decode|\bMTP\b|LoRA|quantiz|disaggregat|KV.?cache|KV.?[Oo]ffload|"
    r"linear attention|gated delta|\bGDN\b|MoE|expert parallel|paged attention|"
    r"prefix cache|chunked prefill|structured output|guided decod|scheduler|batching|"
    r"throughput|attention kernel|flashinfer|flash.?attn",
    re.IGNORECASE,
)

PAPER_STRONG = re.compile(
    r"\bLoRA\b|low-rank adaptation|speculative decoding|draft model|\bMoE\b|"
    r"mixture[- ]of[- ]experts|KV[- ]cache|quantiz|GGUF|disaggregat(?:ed|ion)|"
    r"linear attention|gated delta|\bGDN\b|paged attention|expert parallel|"
    r"tensor parallel|inference (?:serving|engine)|attention kernel",
    re.IGNORECASE,
)
PAPER_TRAINING_SIDE = re.compile(
    r"fine-tun|federated|decentralized|post-training|alignment|architecture search|"
    r"reinforcement|supervised",
    re.IGNORECASE,
)

ARXIV_QUERY_TERMS = [
    "speculative decoding", "LoRA", "mixture-of-experts", "KV cache",
    "quantization", "linear attention", "inference serving", "disaggregated",
]
ARXIV_CATEGORIES = ["cs.DC", "cs.LG", "cs.AR", "cs.PF"]

def _proxy_url() -> str:
    """Proxy for outbound requests: LAIATH_RESEARCH_PROXY, else the standard
    HTTPS_PROXY / HTTP_PROXY variables, else empty (direct connection)."""
    import os
    for name in ("LAIATH_RESEARCH_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


HTTP_PROXY = _proxy_url()


def _urlopen(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    """GET a URL through the configured proxy (none by default) with retry -- TLS handshakes to
    both api.github.com and hf-mirror.com were observed to time out on the
    first attempt in interactive testing, succeeding on retry."""
    proxies = {"http": HTTP_PROXY, "https": HTTP_PROXY} if HTTP_PROXY else {}
    proxy_handler = urllib.request.ProxyHandler(proxies)
    opener = urllib.request.build_opener(proxy_handler)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with opener.open(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:  # noqa: BLE001 -- proxy failures are heterogeneous
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed after {retries} attempts: {url}: {last_err}")


def _gh_api(query: str, retries: int = 3) -> list[dict]:
    """Call `gh api search/issues` via subprocess (reuses the user's existing
    gh auth) with retry -- same proxy flakiness as _urlopen."""
    import os
    env = dict(**{**__import__("os").environ})
    if HTTP_PROXY:
        env["HTTP_PROXY"] = HTTP_PROXY
        env["HTTPS_PROXY"] = HTTP_PROXY
    last_err = None
    for attempt in range(retries):
        try:
            proc = subprocess.run(
                ["gh", "api", f"search/issues?q={query}&sort=updated&order=desc&per_page=100"],
                capture_output=True, text=True, timeout=30, env=env,
                encoding="utf-8", errors="replace",
            )
            if proc.returncode != 0:
                last_err = proc.stderr.strip()
                time.sleep(1.5 * (attempt + 1))
                continue
            data = json.loads(proc.stdout)
            return data.get("items", [])
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"gh api failed after {retries} attempts: {last_err}")


def fetch_repo_prs(repo: str, since: str) -> tuple[list[dict], str | None]:
    query = f"repo:{repo}+is:pr+is:merged+merged:%3E{since}"
    try:
        items = _gh_api(query)
    except Exception as e:  # noqa: BLE001
        return [], str(e)
    out = []
    for it in items:
        title = it.get("title", "")
        if PR_NOISE.search(title) or not PR_SIGNAL.search(title):
            continue
        out.append({
            "source": repo,
            "title": title,
            "url": it.get("html_url"),
            "date": (it.get("closed_at") or it.get("updated_at") or "")[:10],
            "summary": "",
            "dedup_key": it.get("html_url"),
        })
    return out, None


def fetch_arxiv(since_dt: datetime) -> tuple[list[dict], str | None]:
    cats = "+OR+".join(f"cat:{c}" for c in ARXIV_CATEGORIES)
    terms = "+OR+".join(f'abs:%22{t.replace(" ", "+")}%22' for t in ARXIV_QUERY_TERMS)
    query = f"({cats})+AND+({terms})"
    url = (
        "https://export.arxiv.org/api/query"
        f"?search_query={query}&sortBy=submittedDate&sortOrder=descending&max_results=100"
    )
    try:
        raw = _urlopen(url)
    except Exception as e:  # noqa: BLE001
        return [], str(e)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        return [], f"arxiv response not parseable: {e}"

    out = []
    for entry in root.findall("a:entry", ATOM_NS):
        title = entry.find("a:title", ATOM_NS).text.strip().replace("\n", " ")
        summary = entry.find("a:summary", ATOM_NS).text.strip().replace("\n", " ")
        published = entry.find("a:published", ATOM_NS).text[:10]
        pub_dt = datetime.strptime(published, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if pub_dt < since_dt:
            continue
        arxiv_id = entry.find("a:id", ATOM_NS).text.rsplit("/abs/", 1)[-1]
        if PAPER_TRAINING_SIDE.search(title):
            continue
        if not PAPER_STRONG.search(title + " " + summary):
            continue
        out.append({
            "source": "arxiv",
            "title": title,
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "date": published,
            "summary": summary[:600],
            "dedup_key": arxiv_id,
        })
    return out, None


def fetch_hf_daily_papers(since_dt: datetime) -> tuple[list[dict], str | None]:
    """Loop hf-mirror.com/api/daily_papers over each day in the window.
    huggingface.co itself can fail the TLS handshake behind a TLS-inspecting proxy;
    hf-mirror.com is a public third-party mirror of this endpoint. Weekends
    legitimately return an empty list -- not an error."""
    out: list[dict] = []
    seen_ids: set[str] = set()
    today = datetime.now(timezone.utc).date()
    day = since_dt.date()
    errors = []
    while day <= today:
        url = f"https://hf-mirror.com/api/daily_papers?date={day.isoformat()}"
        try:
            raw = _urlopen(url)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{day}: {e}")
            day += timedelta(days=1)
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = []
        for d in data:
            p = d.get("paper", {})
            pid = p.get("id")
            if not pid or pid in seen_ids:
                continue
            seen_ids.add(pid)
            title = p.get("title", "")
            summary = p.get("summary", "") or ""
            if PAPER_TRAINING_SIDE.search(title):
                continue
            if not PAPER_STRONG.search(title + " " + summary):
                continue
            out.append({
                "source": "hf-daily-papers",
                "title": title,
                "url": f"https://huggingface.co/papers/{pid}",
                "date": day.isoformat(),
                "summary": summary[:600],
                "upvotes": p.get("upvotes", 0),
                "dedup_key": pid,
            })
        day += timedelta(days=1)
    err = "; ".join(errors) if errors else None
    return out, err


# ---------------------------------------------------------------------------
# hf-mirror weights for LAIATH's supported base models
# ---------------------------------------------------------------------------

SUPPORTED_MODELS = REPO_ROOT / "docs" / "models" / "supported-models.yaml"
HF_MIRROR = "https://hf-mirror.com"  # public third-party mirror, default endpoint

W_SPEC = re.compile(r"dflash|eagle|medusa|\bmtp\b|draft|speculat|spec[-_ ]?dec|ddtree", re.IGNORECASE)
W_LORA = re.compile(r"lora|adapter|peft", re.IGNORECASE)
# GGUF quant names (Q4_K_M, Q8_0, IQ4_XS, UD-Q4_K_XL ...)
W_GGUF_QUANT = re.compile(r"\b(?:UD-)?(I?Q\d(?:_[A-Z0-9]+)*)\b", re.IGNORECASE)
W_FULL_PREC = re.compile(r"bf16|fp16|\bf16\b|float16|bfloat16", re.IGNORECASE)
W_OTHER_QUANT = re.compile(r"fp8|nvfp4|mxfp4|awq|gptq|int4|int8|w4a16|w8a8|bnb|4bit|8bit", re.IGNORECASE)


def classify_weight(repo_id: str, tags: list[str], supported_quants: list[str]) -> dict:
    """Classify an hf-mirror repo: what it is, the precision it was built for,
    and how well that precision matches the quants LAIATH serves the base in.

    quant_fit is an ESTIMATE input for the agent's scoring, not a gate:
      exact              GGUF in a quant LAIATH serves (best fit, direct load)
      gguf-other-quant   GGUF, different quant (loads; acceptance may drift)
      full-precision     bf16/fp16 weights (typical for drafters/LoRA trained
                         on the unquantized base; usually transfers, needs
                         conversion/loader work, small acceptance-rate risk)
      other-quant        FP8/AWQ/GPTQ/... (different quant noise + format)
      unknown            precision not stated in name/tags
    Rows the base's quant is the *target* of (e.g. a drafter trained against
    Q4 target logits) are only detectable from the model card -- the agent
    must read it; this field only reflects name/tag evidence.
    """
    blob = " ".join([repo_id] + tags)
    kind = "spec-decode" if W_SPEC.search(blob) else "lora" if (
        W_LORA.search(blob) or any(t.startswith("base_model:adapter:") for t in tags)
    ) else "quant" if any(t.startswith("base_model:quantized:") for t in tags) or "gguf" in blob.lower() else "other"
    is_gguf = "gguf" in blob.lower()
    m = W_GGUF_QUANT.search(repo_id)
    trained = (m.group(1).upper() if m else None)
    if W_FULL_PREC.search(blob):
        trained = trained or "bf16/fp16"
        fit = "full-precision"
    elif W_OTHER_QUANT.search(blob):
        trained = W_OTHER_QUANT.search(blob).group(0).lower()
        fit = "other-quant"
    elif is_gguf and trained:
        # UD- (unsloth dynamic) prefix is stripped on both sides: same nominal quant
        served = {q.upper().removeprefix("UD-") for q in supported_quants}
        fit = "exact" if trained.upper() in served else "gguf-other-quant"
    elif is_gguf:
        fit = "gguf-other-quant"
    else:
        fit = "unknown"
    return {"kind": kind, "is_gguf": is_gguf, "trained_precision": trained, "quant_fit": fit}


def fetch_hf_weights(since_dt: datetime, yaml_mod: Any) -> tuple[list[dict], str | None]:
    """For each supported base model, list new hf-mirror repos that are related
    weights: via the HF `base_model:{finetune,adapter,quantized}:<repo>` tag
    relation, plus name searches for drafters that do not link base_model."""
    from urllib.parse import quote
    if not SUPPORTED_MODELS.exists():
        return [], f"{SUPPORTED_MODELS} not found"
    cfg = yaml_mod.safe_load(SUPPORTED_MODELS.read_text(encoding="utf-8")) or {}
    out: dict[str, dict] = {}
    errors: list[str] = []
    consecutive_fail = 0
    for model in cfg.get("models", []):
        if consecutive_fail >= 4:
            break
        repo = model["hf_repo"]
        quants = model.get("quants") or []
        urls = [
            f"{HF_MIRROR}/api/models?filter={quote(f'base_model:{rel}:{repo}')}"
            f"&sort=createdAt&direction=-1&limit=100"
            for rel in ("finetune", "adapter", "quantized")
        ] if repo else []  # empty hf_repo: name search only
        urls += [
            f"{HF_MIRROR}/api/models?search={quote(f'{term} {kw}')}&sort=createdAt&direction=-1&limit=50"
            for term in model.get("search", [])
            for kw in ("dflash", "eagle", "draft", "mtp", "speculator", "lora")
        ]
        for url in urls:
            if consecutive_fail >= 4:  # mirror is throttling list/search queries: stop, don't burn minutes
                break
            try:
                items = json.loads(_urlopen(url, timeout=20, retries=2))
                consecutive_fail = 0
            except Exception as e:  # noqa: BLE001
                consecutive_fail += 1
                errors.append(f"{model['name']}: {url.split('?', 1)[1][:60]}: {e}")
                if consecutive_fail >= 4:
                    errors.append("aborted after 4 consecutive failures (hf-mirror list/search API throttled?); rerun later")
                continue
            for it in items:
                rid = it.get("id") or it.get("modelId")
                created = (it.get("createdAt") or it.get("lastModified") or "")[:10]
                if not rid or rid in out or not created:
                    continue
                if datetime.strptime(created, "%Y-%m-%d").replace(tzinfo=timezone.utc) < since_dt:
                    continue
                info = classify_weight(rid, it.get("tags") or [], quants)
                if info["kind"] == "other":  # plain finetune: not a feature signal
                    continue
                out[rid] = {
                    "source": "hf-mirror-weights",
                    "title": f"{rid} ({info['kind']} for {model['name']})",
                    "url": f"{HF_MIRROR}/{rid}",
                    "date": created,
                    "summary": f"downloads={it.get('downloads', 0)} likes={it.get('likes', 0)}",
                    "base_model": model["name"],
                    "base_supported_quants": quants,
                    "base_already_have": model.get("have") or [],
                    "dedup_key": f"hfw:{rid}",
                    **info,
                }
    return list(out.values()), ("; ".join(errors) if errors else None)


# ---------------------------------------------------------------------------
# Dedup against repo state
# ---------------------------------------------------------------------------

def _normalize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    stop = {"a", "an", "the", "of", "for", "in", "on", "with", "and", "to", "via"}
    return {w for w in words if w not in stop and len(w) > 2}


def load_registry_terms(yaml_mod: Any) -> list[set[str]]:
    if not FEATURE_REGISTRY.exists():
        _die(f"feature registry not found at {FEATURE_REGISTRY}")
    data = yaml_mod.safe_load(FEATURE_REGISTRY.read_text(encoding="utf-8"))
    terms = []
    for row in data.get("features", []):
        blob = " ".join(filter(None, [
            row.get("feature_id", ""),
            row.get("feature_name", ""),
            " ".join(row.get("known_gaps") or []),
        ]))
        terms.append(_normalize(blob))
    return terms


def load_pool_seen_keys(yaml_mod: Any) -> set[str]:
    if not FEATURE_POOL_MD.exists():
        return set()
    text = FEATURE_POOL_MD.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return set()
    end = text.find("\n---", 3)
    if end == -1:
        return set()
    frontmatter = yaml_mod.safe_load(text[3:end])
    return set((frontmatter or {}).get("seen_keys") or [])


def fuzzy_match(candidate_title: str, registry_terms: list[set[str]], threshold: float = 0.5) -> bool:
    cand_terms = _normalize(candidate_title)
    if not cand_terms:
        return False
    for terms in registry_terms:
        if not terms:
            continue
        overlap = len(cand_terms & terms) / min(len(cand_terms), len(terms))
        if overlap >= threshold:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skip-github", action="store_true", help="skip vLLM/SGLang fetch")
    args = parser.parse_args()

    yaml_mod = _import_yaml()
    since_dt = datetime.now(timezone.utc) - timedelta(days=args.days)
    since_str = since_dt.strftime("%Y-%m-%d")

    all_candidates: list[dict] = []
    source_errors: dict[str, str] = {}

    if not args.skip_github:
        for repo in ("vllm-project/vllm", "sgl-project/sglang"):
            items, err = fetch_repo_prs(repo, since_str)
            all_candidates.extend(items)
            if err:
                source_errors[repo] = err
    else:
        source_errors["vllm-project/vllm"] = "skipped (--skip-github)"
        source_errors["sgl-project/sglang"] = "skipped (--skip-github)"

    arxiv_items, arxiv_err = fetch_arxiv(since_dt)
    all_candidates.extend(arxiv_items)
    if arxiv_err:
        source_errors["arxiv"] = arxiv_err

    hf_items, hf_err = fetch_hf_daily_papers(since_dt)
    all_candidates.extend(hf_items)
    if hf_err:
        source_errors["hf-daily-papers"] = hf_err

    w_items, w_err = fetch_hf_weights(since_dt, yaml_mod)
    all_candidates.extend(w_items)
    if w_err:
        source_errors["hf-mirror-weights"] = w_err

    registry_terms = load_registry_terms(yaml_mod)
    seen_keys = load_pool_seen_keys(yaml_mod)

    survivors = []
    dropped_registry = 0
    dropped_seen = 0
    for c in all_candidates:
        if c.get("dedup_key") in seen_keys:
            dropped_seen += 1
            continue
        # Weights skip the fuzzy registry match: "DFlash" is already a tracked
        # feature, but a NEW DFlash drafter for a supported model is exactly
        # the signal wanted. Fit-Check Step 0 judges it instead.
        if c["source"] != "hf-mirror-weights" and fuzzy_match(c["title"], registry_terms):
            dropped_registry += 1
            continue
        survivors.append(c)

    result = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "window_days": args.days,
        "since": since_str,
        "fetched_total": len(all_candidates),
        "dropped_already_in_registry": dropped_registry,
        "dropped_already_in_pool": dropped_seen,
        "source_errors": source_errors,
        "candidates": survivors,
    }

    out_json = json.dumps(result, indent=2)
    print(out_json)
    if args.out:
        args.out.write_text(out_json, encoding="utf-8")


if __name__ == "__main__":
    main()
