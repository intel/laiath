# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V05: gguf_guard axes enumeration, GGUF-vs-HF diff, applicability, registry row (synthetic GGUF, no GPU)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / ".laiath" / "scripts", ROOT / ".laiath" / "scripts" / "tests", ROOT / "tools" / "tok-conformance"):
    sys.path.insert(0, str(p))
import gguf_fixture as gf  # noqa: E402
import gguf_guard  # noqa: E402

TOKENS = ["<s>", "<|eos|>", "<pad>", "a", "b", "c", "<think>", "</think>", "<tool_call>", "d"]
TYPES = [3, 3, 3, 1, 1, 1, 4, 4, 4, 1]
TEMPLATE = ("{%- if tools %}{{ tools }}<tool_call>{%- endif %}\n{% for m in messages %}{{ m.content }}\n{% endfor %}"
            "{% if enable_thinking %}<think>{% endif %}{% if add_generation_prompt %}A{% endif %}\n")


def build(tmp, template=TEMPLATE, hf_template=None, tokens=TOKENS, types=TYPES, bos=0, eos=1, pad=2,
          add_bos=False, add_eos=False, pre="qwen35", hf_added=None, with_hf=True):
    meta = gf.tokenizer_meta(tokens, types, bos, eos, pad, None, add_bos, add_eos, pre, template)
    meta["general.architecture"] = "synthetic"
    g = gf.write_gguf(tmp / "m.gguf", meta, ["token_embd.weight"])
    reg = tmp / "models.json"
    reg.write_text(json.dumps({"schema": "laiath.guard-models/v1", "pre_family": ["qwen35"], "models": {}}))
    hf = None
    if with_hf:
        hf = tmp / "hf"
        hf.mkdir()
        added = hf_added if hf_added is not None else [
            {"id": i, "content": TOKENS[i], "special": TYPES[i] == 3} for i in (0, 1, 2, 6, 7, 8)]
        (hf / "tokenizer.json").write_text(json.dumps(
            {"model": {"vocab": {t: i for i, t in enumerate(TOKENS)}}, "added_tokens": added}))
        (hf / "tokenizer_config.json").write_text(json.dumps(
            {"bos_token": "<s>", "eos_token": "<|eos|>", "pad_token": "<pad>",
             "add_bos_token": False, "add_eos_token": False}))
        (hf / "generation_config.json").write_text(json.dumps({"eos_token_id": 1}))
        t = template if hf_template is None else hf_template
        (hf / "chat_template.jinja").write_bytes(t.replace("\n", "\r\n").encode())  # CRLF twin
    return g, hf, reg


def run(capsys, g, hf, reg, *extra):
    args = [str(g), "--registry", str(reg), *extra]
    if hf is not None:
        args += ["--hf-dir", str(hf)]
    rc = gguf_guard.main(args)
    return rc, capsys.readouterr().out


def test_axes_enumerated_from_gguf(tmp_path, capsys):
    g, hf, reg = build(tmp_path)
    rc, out = run(capsys, g, hf, reg)
    assert rc == 0, out
    m = re.search(r"AXES count=(\d+)", out)
    assert m and int(m.group(1)) >= 6
    for axis in ("A1.template_vars", "A2.bos_id", "A2.eos_ids", "A2.pad_id", "A2.add_bos", "A2.add_eos",
                 "A2.control_tokens", "A3.pre", "A6.template_sha256"):
        assert axis in out, axis
    rep = gguf_guard.analyse(g, None, reg)[0]["axes"]
    assert {"enable_thinking", "tools", "messages", "add_generation_prompt"} <= set(rep["A1.template_vars"])
    assert rep["A2.control_tokens"] == ["<pad>", "<s>", "<|eos|>"]
    assert (rep["A2.bos_id"], rep["A2.eos_ids"], rep["A2.pad_id"], rep["A3.pre"]) == (0, [1], 2, "qwen35")
    assert len(rep["A6.template_sha256"]) == 64
    print(f"AXES count={m.group(1)}")


def test_eos_like_ids_enumerated(tmp_path, capsys):
    tokens = ["<s>", "<|im_end|>", "<pad>", "a", "b", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "<unlisted>"]
    g, hf, reg = build(tmp_path, tokens=tokens, with_hf=False)
    rc0, out0 = run(capsys, g, hf, reg)
    reg.write_text(json.dumps({"schema": "laiath.guard-models/v1", "pre_family": ["qwen35"], "models": {},
                               "eos_like_texts": ["<|im_end|>", "<|endoftext|>", "<eos>"]}))
    rc, out = run(capsys, g, hf, reg)
    assert rc == rc0
    rep = gguf_guard.analyse(g, None, reg)[0]["axes"]
    assert rep["A2.eos_like_ids"] == [[1, "<|im_end|>"], [5, "<|endoftext|>"]]
    assert "A2.eos_like_ids [enumerated]" in out
    assert "<unlisted>" not in rep["A2.eos_like_ids"].__repr__()
    assert gguf_guard.analyse(g, None, tmp_path / "missing.json")[0]["axes"]["A2.eos_like_ids"] == []
    print(f"EOS-LIKE {rep['A2.eos_like_ids']}")


def test_match_exit0(tmp_path, capsys):
    g, hf, reg = build(tmp_path)  # HF template is the CRLF twin
    rc, out = run(capsys, g, hf, reg)
    assert rc == 0 and "template_vs_hf: ok" in out, out


def _mutations():
    swapped = list(TOKENS)
    swapped[6], swapped[7] = swapped[7], swapped[6]
    return {
        "A1.template_vars": dict(hf_template=TEMPLATE + "{{ extra_var }}"),
        "A6.template_sha256": dict(hf_template=TEMPLATE.replace("A{% endif", "B{% endif")),
        "A2.bos_id": dict(bos=3),
        "A2.eos_ids": dict(eos=4),
        "A2.pad_id": dict(pad=5),
        "A2.add_bos": dict(add_bos=True),
        "A2.add_eos": dict(add_eos=True),
        "A2.control_tokens": dict(types=[3, 3, 1, 1, 1, 1, 4, 4, 4, 1]),
        "A2.added_token_ids": dict(tokens=swapped),
        "A3.pre": dict(pre="unlisted-family"),
    }


def test_mutate_each_axis_exit1(tmp_path, capsys):
    (tmp_path / "base").mkdir()
    base_g, base_hf, base_reg = build(tmp_path / "base")
    axes = [k for k in gguf_guard.analyse(base_g, base_hf, base_reg)[0]["axes"] if k not in gguf_guard.ENUMERATE_ONLY]
    muts = _mutations()
    assert set(axes) == set(muts), set(axes) ^ set(muts)
    for axis, kw in muts.items():
        d = tmp_path / axis.replace(".", "_")
        d.mkdir()
        g, hf, reg = build(d, **kw)
        rc, out = run(capsys, g, hf, reg)
        assert rc == 1, (axis, out)
        assert f"DIFF {axis}:" in out, (axis, out)


def test_unknown_pre_family_fails_closed(tmp_path, capsys):
    g, hf, reg = build(tmp_path, pre="brand-new-pre", with_hf=False)
    rc, out = run(capsys, g, hf, reg)
    assert rc == 1 and "DIFF A3.pre" in out, out
    (tmp_path / "x").mkdir()
    g, hf, reg = build(tmp_path / "x")
    reg.write_text(json.dumps({"schema": "x", "pre_family": [], "models": {}}))  # empty list: still fails closed
    assert run(capsys, g, hf, reg)[0] == 1


def test_applicability_derived(tmp_path):
    g, _, reg = build(tmp_path, template="{% for m in messages %}{{ m.content }}{% endfor %}",
                      tokens=["<s>", "<|eos|>", "<pad>", "a"], types=[3, 3, 3, 1], with_hf=False)
    ap = gguf_guard.analyse(g, None, reg)[0]["applicability"]
    assert ap["tools"]["applicable"] is False and ap["tools"]["reason"]
    assert ap["thinking"]["applicable"] is False and ap["thinking"]["reason"]
    d = tmp_path / "t"
    d.mkdir()
    g, _, reg = build(d, with_hf=False)  # template and vocabulary carry <think> and tool_call
    ap = gguf_guard.analyse(g, None, reg)[0]["applicability"]
    assert ap["thinking"]["applicable"] is True and ap["tools"]["applicable"] is True
    # an HF side that disagrees on applicability exits 1
    d2 = tmp_path / "u"
    d2.mkdir()
    plain = "{% for m in messages %}{{ m.content }}{% endfor %}"
    g, hf, reg = build(d2, template=plain, tokens=["<s>", "<|eos|>", "<pad>", "a"], types=[3, 3, 3, 1])
    (hf / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"<s>": 0, "<|eos|>": 1, "<pad>": 2, "a": 3}}}))
    (hf / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")  # HF template has tool_call and <think>
    rep, rc, _, _ = gguf_guard.analyse(g, hf, reg)
    assert rc == 1 and {"tools.applicable", "thinking.applicable"} <= {x["axis"] for x in rep["diffs"]}


def test_registry_row_written_no_abs_paths(tmp_path, capsys):
    g, hf, reg = build(tmp_path)
    rc, _ = run(capsys, g, hf, reg, "--key", "synth")
    assert rc == 0
    row = json.loads(reg.read_text())["models"]["synth"]
    assert len(row["gguf_sha256"]) == 64 and len(row["template_sha256"]) == 64
    assert row["special"]["bos"] == 0 and row["special"]["stop_ids"] == [1] and row["pre"] == "qwen35"

    def walk(o):
        if isinstance(o, str):
            yield o
        elif isinstance(o, dict):
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
    for s in walk(row):
        assert not re.match(r"^([A-Za-z]:|/|\\)", s), s
    with pytest.raises(ValueError):
        gguf_guard.assert_no_abs({"template_jinja": "C:\\x\\y.jinja"})


def test_no_hf_dir_reports_unchecked(tmp_path, capsys):
    g, _, reg = build(tmp_path, with_hf=False)
    rc, out = run(capsys, g, None, reg)
    assert rc == 0 and "template_vs_hf: unchecked" in out, out


def test_probe_out_written(tmp_path, capsys):
    g, hf, reg = build(tmp_path)
    out = tmp_path / "probe.json"
    assert run(capsys, g, hf, reg, "--probe-out", str(out))[0] == 0
    s = json.loads(out.read_text(encoding="utf-8"))
    assert "<s>" in s and "<s><|eos|>" in s and any("你好" in x for x in s)


def test_unreadable_gguf_exit2(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"nope")
    assert gguf_guard.main([str(bad)]) == 2


ACC_PAD = {"gguf": 5, "hf": 2, "reason": "pad is not a stop id"}
ACC_BOS = {"gguf": True, "hf": False, "reason": "engine default is no-BOS"}
ACC_BASE = {"A2.pad_id": ACC_PAD, "A2.add_bos": ACC_BOS}


def _acc_case(tmp, accepted, **kw):
    """Synthetic pair with two real diffs (pad 5 vs 2, add_bos True vs False) and a registry row `synth`."""
    tmp.mkdir()
    kw = {"pad": 5, "add_bos": True, **kw}
    g, hf, reg = build(tmp, **kw)
    r = json.loads(reg.read_text())
    r["models"]["synth"] = {"accepted_diffs": accepted}
    reg.write_text(json.dumps(r))
    return g, hf, reg


def test_accepted_diffs_exact_match_exit0(tmp_path, capsys):
    g, hf, reg = _acc_case(tmp_path / "p", ACC_BASE)
    rc, out = run(capsys, g, hf, reg, "--key", "synth")
    assert rc == 0, out
    assert "template_vs_hf: accepted" in out and "DIFF " not in out, out
    lines = [ln for ln in out.splitlines() if ln.startswith("ACCEPTED ")]
    assert sorted(lines) == ["ACCEPTED A2.add_bos: engine default is no-BOS",
                             "ACCEPTED A2.pad_id: pad is not a stop id"], out
    for ln in lines:
        print(ln)
    assert json.loads(reg.read_text())["models"]["synth"]["accepted_diffs"] == ACC_BASE  # preserved by write_row
    rep = gguf_guard.analyse(g, hf, reg, "synth")[0]
    assert {x["axis"] for x in rep["accepted"]} == set(ACC_BASE) and rep["template_vs_hf"] == "accepted"


def test_accepted_diffs_mutants(tmp_path, capsys):
    muts = {  # name: (axis the output must name, build kwargs, accepted records, extra argv)
        "m_gguf_value": ("A2.pad_id", {}, {**ACC_BASE, "A2.pad_id": {**ACC_PAD, "gguf": 6}}, ["--key", "synth"]),
        "m_hf_value": ("A2.pad_id", {}, {**ACC_BASE, "A2.pad_id": {**ACC_PAD, "hf": 3}}, ["--key", "synth"]),
        "m_type_swap": ("A2.pad_id", {}, {**ACC_BASE, "A2.pad_id": {**ACC_PAD, "gguf": [5]}}, ["--key", "synth"]),
        "m_empty_reason": ("A2.pad_id", {}, {**ACC_BASE, "A2.pad_id": {**ACC_PAD, "reason": "  "}}, ["--key", "synth"]),
        "m_missing_reason": ("A2.pad_id", {}, {**ACC_BASE, "A2.pad_id": {"gguf": 5, "hf": 2}}, ["--key", "synth"]),
        "m_a3_pre": ("A3.pre", {"pre": "unlisted-family"},
                     {**ACC_BASE, "A3.pre": {"gguf": "unlisted-family", "hf": "x", "reason": "r"}}, ["--key", "synth"]),
        "m_wildcard": ("A2.*", {}, {**ACC_BASE, "A2.*": {"gguf": 1, "hf": 2, "reason": "r"}}, ["--key", "synth"]),
        "m_unknown_axis": ("A9.nope", {}, {**ACC_BASE, "A9.nope": {"gguf": 1, "hf": 2, "reason": "r"}}, ["--key", "synth"]),
        "m_stale_no_diff": ("A2.bos_id", {}, {**ACC_BASE, "A2.bos_id": {"gguf": 0, "hf": 1, "reason": "r"}}, ["--key", "synth"]),
        "m_actual_changed": ("A2.pad_id", {"pad": 6}, ACC_BASE, ["--key", "synth"]),
        "m_no_key": ("A2.pad_id", {}, ACC_BASE, []),
        "m_second_axis": ("A2.add_eos", {"add_eos": True}, ACC_BASE, ["--key", "synth"]),
    }
    # the base itself must be green, so each mutant's red is due to its one change
    g, hf, reg = _acc_case(tmp_path / "base", ACC_BASE)
    assert run(capsys, g, hf, reg, "--key", "synth")[0] == 0
    caught = 0
    for name, (axis, kw, accepted, extra) in muts.items():
        g, hf, reg = _acc_case(tmp_path / name, accepted, **kw)
        rc, out = run(capsys, g, hf, reg, *extra)
        assert rc == 1, (name, out)
        assert axis in out, (name, out)
        print(f"MUTANT-CAUGHT {name}")
        caught += 1
    print(f"MUTANTS enumerated={len(muts)} caught={caught}")
    assert caught == len(muts)


def _absent_case(tmp, row, **kw):
    tmp.mkdir()
    g, hf, reg = build(tmp, pre=kw.pop("pre", None), with_hf=False)
    r = json.loads(reg.read_text())
    r["models"]["synth"] = row
    reg.write_text(json.dumps(r))
    return g, hf, reg


def test_pre_absent_four_states(tmp_path, capsys):
    reason = "sentencepiece path selected by arch; engine never reads pre"
    # no field: red
    g, hf, reg = _absent_case(tmp_path / "nofield", {})
    rc, out = run(capsys, g, hf, reg, "--key", "synth")
    assert rc == 1 and "DIFF A3.pre" in out, out
    # with the field and --key: green, ACCEPTED line
    g, hf, reg = _absent_case(tmp_path / "ok", {"pre_absent_ok": reason})
    rc, out = run(capsys, g, hf, reg, "--key", "synth")
    assert rc == 0 and f"ACCEPTED A3.pre-absent: {reason}" in out, out
    assert json.loads(reg.read_text())["models"]["synth"]["pre_absent_ok"] == reason  # preserved by write_row
    # empty and whitespace reason: red
    for i, bad in enumerate(["", "  	 "]):
        g, hf, reg = _absent_case(tmp_path / f"bad{i}", {"pre_absent_ok": bad})
        rc, out = run(capsys, g, hf, reg, "--key", "synth")
        assert rc == 1 and "DIFF A3.pre" in out, (bad, out)
    # field present but no --key: red
    g, hf, reg = _absent_case(tmp_path / "nokey", {"pre_absent_ok": reason})
    rc, out = run(capsys, g, hf, reg)
    assert rc == 1 and "DIFF A3.pre" in out, out
    # present-but-unknown pre with the field: still red
    g, hf, reg = _absent_case(tmp_path / "unknown", {"pre_absent_ok": reason}, pre="brand-new-pre")
    rc, out = run(capsys, g, hf, reg, "--key", "synth")
    assert rc == 1 and "DIFF A3.pre" in out, out


def test_template_vars_ignores_set_locals_in_if_branches():
    # regression: Unsloth-style `{% set first %}` in an if-branch, read in a nested branch, was reported free
    lines = [
        "{%- if messages[0].role == 'system' %}",
        "{%- set first = messages[0].content %}",
        "{%- if messages|length > 1 %}",
        "{%- set merged = first + 'x' %}",
        "{%- else %}",
        "{%- set merged = first %}",
        "{%- endif %}",
        "{%- endif %}",
        "{{ merged }}{{ early }}",
        "{%- set early = 1 %}",
        "{{ enable_thinking }}",
    ]
    assert gguf_guard.template_vars(chr(10).join(lines)) == ["early", "enable_thinking", "messages"]
