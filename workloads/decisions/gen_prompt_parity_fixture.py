# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate / check the decisions prompt byte-parity fixture (prompt_parity.json).

Renders every golden row (set.json + hard.json) with MS1 `sld.prompt` and the HF chat template
(add_generation_prompt=True, enable_thinking=False) for the 4B and 0.8B Instant models. The Rust test
`decisions_prompt_parity.rs` renders the same OpenAI questions with the GGUF template through LAIATH.

usage: python gen_prompt_parity_fixture.py [--check]
  env: SLD_DIR      MS1 checkout containing the `sld` package and data/
       SLD_GGUF_4B  GGUF path of the 4B Instant decision model
       SLD_HF_4B    BF16 HF dir of the 4B Instant decision model
       SLD_GGUF_08  GGUF path of the 0.8B Instant decision model
       SLD_HF_08    BF16 HF dir of the 0.8B Instant decision model
  --check: regenerate in memory; exit 1 on any diff vs the committed fixture, or if a GGUF template
           differs from its HF tokenizer_config.json template.
"""
import hashlib, json, os, struct, sys

SLD_DIR = os.environ["SLD_DIR"]  # MS1 checkout containing the `sld` package and data/
sys.path.insert(0, SLD_DIR)
from sld import prompt as P  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "prompt_parity.json")
MODELS = {
    "4b": (os.environ["SLD_GGUF_4B"], os.environ["SLD_HF_4B"]),
    "08": (os.environ["SLD_GGUF_08"], os.environ["SLD_HF_08"]),
}
DATA = [SLD_DIR + "/data/set.json", SLD_DIR + "/data/hard.json"]


def gguf_chat_template(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
    assert f.read(4) == b"GGUF"
    rd("I")
    _nt, nkv = rd("QQ")
    sz = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def s():
        n, = rd("Q")
        return f.read(n).decode("utf-8")

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, = rd("I")
            n, = rd("Q")
            return [val(et) for _ in range(n)]
        return rd(sz[t])[0]

    for _ in range(nkv):
        k = s()
        t, = rd("I")
        v = val(t)
        if k == "tokenizer.chat_template":
            return v
    raise SystemExit(f"no tokenizer.chat_template in {path}")


def to_question(row):
    # exactly run_decisions_golden.py::to_question
    t, opts = row["type"], row["options"]
    if t == "noul":
        return {"type": "predicate", "name": "q", "instructions": row["instructions"]}
    if t == "choice":
        return {"type": "choice", "name": "q", "instructions": row["instructions"],
                "choices": [{"value": o["id"], **({"description": o["criterion"]} if o["criterion"] else {})} for o in opts]}
    return {"type": "score", "name": "q", "instructions": row["instructions"],
            "levels": [{"label": o["criterion"] or o["id"]} for o in opts]}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def build():
    templates, rows, match = {}, [], []
    items = [it for p in DATA for it in json.load(open(p))]
    for name, (gguf, hf) in MODELS.items():
        tpl = gguf_chat_template(gguf)
        hf_tpl = json.load(open(hf + "/tokenizer_config.json"))["chat_template"]
        ok = tpl == hf_tpl
        match.append(ok)
        if not ok:
            print(f"TEMPLATE_MISMATCH {name} gguf={sha(tpl)} hf={sha(hf_tpl)}", file=sys.stderr)
        templates[name] = tpl
        tok = AutoTokenizer.from_pretrained(hf)
        for it in items:
            row = it["row"]
            text = tok.apply_chat_template(P.messages(row), tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            rows.append({"model": name, "input": row["state"], "question": to_question(row), "text": text})
    return {"templates": templates, "rows": rows}, match


def main():
    fx, match = build()
    new = json.dumps(fx, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    if "--check" not in sys.argv:
        open(FIXTURE, "w", encoding="utf-8").write(new)
        print(f"WROTE {FIXTURE} rows={len(fx['rows'])}")
        return
    old = open(FIXTURE, encoding="utf-8").read() if os.path.exists(FIXTURE) else ""
    oldj = json.loads(old) if old else {"templates": {}, "rows": []}
    diffs = sum(a != b for a, b in zip(oldj["rows"], fx["rows"])) + abs(len(oldj["rows"]) - len(fx["rows"]))
    diffs += sum(oldj["templates"].get(k) != v for k, v in fx["templates"].items())
    print(f"FIXTURE_CHECK rows={len(fx['rows'])} diffs={diffs} template_match={','.join(str(m).lower() for m in match)}")
    sys.exit(0 if diffs == 0 and all(match) else 1)


main()
