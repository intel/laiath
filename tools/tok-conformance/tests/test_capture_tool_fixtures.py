# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""U1 (WP19, WP9a): capture writer emits the loader's required fields and rejects an off-prompt parse (mocked HTTP, offline)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "tok-conformance"))
import capture_tool_fixtures as cap  # noqa: E402

TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}{% if tools %}T{% endif %}A"
GOOD = {
    "single_typed": '<tool_call>\n<function=f_all>\n<parameter=city>\nBerlin\n</parameter>\n<parameter=days>\n3\n</parameter>\n'
                    '<parameter=metric>\ntrue\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n'
                    '<parameter=tags>\n["a","b"]\n</parameter>\n</function>\n</tool_call>',
    "parallel": '<tool_call>\n<function=f_add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n40\n</parameter>\n</function>\n</tool_call>\n'
                '<tool_call>\n<function=f_str>\n<parameter=p>\nsecond\n</parameter>\n</function>\n</tool_call>',
}
BAD = GOOD["parallel"].replace("40", "41")


def setup(tmp_path, parser=None):
    (tmp_path / "t.jinja").write_text(TEMPLATE)
    (tmp_path / "m.gguf").write_bytes(b"gguf-bytes")
    reg = {"models": {"k": {"template_jinja": str(tmp_path / "t.jinja"), "gguf_sha256": None,
                            "tools": {"applicable": True, "fixtures": None,
                                      **({"parser": parser} if parser else {})}}}}
    (tmp_path / "reg.json").write_text(json.dumps(reg))
    return ["--key", "k", "--gguf", str(tmp_path / "m.gguf"), "--url", "http://x", "--engine-commit", "abc",
            "--registry", str(tmp_path / "reg.json"), "--out-dir", str(tmp_path / "out"), "--update-registry"]


def fake(texts):
    calls = []

    def post(url, body):
        calls.append(body)
        return {"choices": [{"text": texts(body) + "\ntrailing"}]}
    return post, calls


def test_good_capture_writes_loader_fields(tmp_path, monkeypatch):
    argv = setup(tmp_path)
    # the stub template prints the user text; the parallel prompt names f_add
    post, calls = fake(lambda b: GOOD["parallel"] if "f_add" in b["prompt"] else GOOD["single_typed"])
    monkeypatch.setattr(cap, "http_post", post)
    assert cap.main(argv) == 0
    for scn in cap.SCENARIOS:
        fx = json.loads((tmp_path / "out" / f"captured_k_{scn}.json").read_text())
        for k in ("model_sha256", "captured_at", "raw_output"):
            assert fx[k]
        assert fx["expected_calls"] == cap.SCENARIOS[scn]["pinned_expected"]
        assert fx["raw_output"].endswith("</tool_call>") and fx["raw_full"].endswith("trailing")
        assert fx["tools"] and fx["attempts"] == 1
        assert fx["request_path"] == "/v1/completions" and fx["prompt_note"] == cap.PROMPT_NOTE
        assert "re-applied the chat template" in fx["prompt_note"]
        assert "raw text" not in cap.__doc__
    reg = json.loads((tmp_path / "reg.json").read_text())["models"]["k"]
    assert len(reg["tools"]["fixtures"]) == 2 and reg["gguf_sha256"] and "waived" not in reg["tools"]
    assert calls[0]["temperature"] == 0 and calls[0]["stream"] is False


def test_off_prompt_parse_rejected(tmp_path, monkeypatch):
    argv = setup(tmp_path)
    post, calls = fake(lambda b: BAD)
    monkeypatch.setattr(cap, "http_post", post)
    assert cap.main(argv) == 3
    assert [c["temperature"] for c in calls] == [0, 0.2, 0.2]
    assert not list((tmp_path / "out").glob("captured_*"))


def test_sha_mismatch_exit4(tmp_path):
    argv = setup(tmp_path)
    p = tmp_path / "reg.json"
    r = json.loads(p.read_text())
    r["models"]["k"]["gguf_sha256"] = "0" * 64
    p.write_text(json.dumps(r))
    assert cap.main(argv) == 4


# ---- WP9a: minicpm5 call form `<function name="N"><param name="K">V</param></function>`
MC_TEMPLATE = TEMPLATE + '{# <function name="x"><param name="y">z</param></function> #}'
MC_TOOLS = [cap.tool_def("f_all", {"city": {"type": "string"}, "days": {"type": "integer"},
                                   "metric": {"type": "boolean"}, "tags": {"type": "array"},
                                   "code": {"type": "string"}}, ["city"])]
MC_GOOD = {
    "single_typed": '<function name="f_all"><param name="city">Berlin</param><param name="days">3</param>'
                    '<param name="metric">true</param><param name="unit">celsius</param>'
                    "<param name=\"tags\">['a', 'b']</param></function>",
    "parallel": '<function name="f_add"><param name="a">2</param><param name="b">40</param></function>\n'
                '<function name="f_str"><param name="p">second</param></function>',
}


def test_minicpm5_one_and_two_calls_and_typed():
    got = cap.parse_native(MC_GOOD["single_typed"], MC_TOOLS, "minicpm5_xml")
    assert got == [{"name": "f_all", "arguments": {"city": "Berlin", "days": 3, "metric": True,
                                                    "unit": "celsius", "tags": ["a", "b"]}}]
    scn = cap.SCENARIOS["parallel"]
    assert cap.parse_native(MC_GOOD["parallel"], scn["tools"], "minicpm5_xml") == scn["pinned_expected"]


def test_minicpm5_cdata_value_with_lt_and_newline():
    text = '<function name="f_all"><param name="code"><![CDATA[if a < b {\n  x();\n}]]></param></function>'
    got = cap.parse_native(text, MC_TOOLS, "minicpm5_xml")
    assert got == [{"name": "f_all", "arguments": {"code": "if a < b {\n  x();\n}"}}]


def test_coerce_python_repr_list_falls_back_to_literal_eval():
    assert cap.coerce_minicpm5("['a', 'b']", {"type": "array"}) == ["a", "b"]
    assert cap.coerce_minicpm5('["a","b"]', {"type": "array"}) == ["a", "b"]
    assert cap.coerce_minicpm5("{'a': None}", {"type": "object"}) == {"a": None}
    assert cap.coerce_minicpm5("not a list", {"type": "array"}) == "not a list"
    # valid JSON is taken before the fallback (engine parity: qwen_xml.rs coerce_argument_value array arm)
    assert cap.coerce_minicpm5("5", {"type": "array"}) == 5
    # a non-container Python literal from the fallback stays the raw string
    assert cap.coerce_minicpm5("'5'", {"type": "array"}) == "'5'"
    assert cap.coerce_minicpm5("(1, 2)", {"type": "array"}) == [1, 2]  # tuple literal -> list


def test_coerce_deeply_nested_array_returns_raw_string():
    # json.loads raises RecursionError (not ValueError) on a 100000-deep array; coerce keeps the raw string
    deep = "[" * 100000 + "]" * 100000
    assert cap.coerce_minicpm5(deep, {"type": "array"}) == deep


def test_update_registry_merges_existing_fixtures(tmp_path, monkeypatch):
    argv = setup(tmp_path, "minicpm5_xml")
    (tmp_path / "t.jinja").write_text(MC_TEMPLATE)
    golden = "tools/tok-conformance/tool_fixtures/golden_k.json"
    reg = json.loads((tmp_path / "reg.json").read_text())
    reg["models"]["k"]["tools"]["fixtures"] = [golden]
    (tmp_path / "reg.json").write_text(json.dumps(reg))
    post, _ = fake(lambda b: MC_GOOD["parallel"])
    monkeypatch.setattr(cap, "http_post", post)
    for _ in range(2):
        assert cap.main(argv + ["--scenario", "parallel"]) == 0
    got = json.loads((tmp_path / "reg.json").read_text())["models"]["k"]["tools"]["fixtures"]
    assert got == [golden, "tools/tok-conformance/tool_fixtures/captured_k_parallel.json"]


def test_cut_after_last_call_function_closer():
    t = MC_GOOD["parallel"] + "\ntrailing"
    assert cap.cut_after_last_call(t, "minicpm5_xml").endswith("</function>")
    assert "trailing" not in cap.cut_after_last_call(t, "minicpm5_xml")
    assert cap.cut_after_last_call("no call", "minicpm5_xml") == "no call"


def test_http_post_sends_explicit_user_agent(monkeypatch):
    seen = {}

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    class O:
        def open(self, req, timeout=None):
            seen["ua"] = req.get_header("User-agent")
            return R()
    monkeypatch.setattr(cap, "_opener", lambda: O())
    cap.http_post("http://x/v1/completions", {})
    assert seen["ua"] and seen["ua"] != "Python-urllib/3"


def test_http_post_ignores_proxy_env(monkeypatch):
    """A box proxy (HTTP_PROXY, no no_proxy) answered 127.0.0.1 with 403 (WP6d); the opener must not use it."""
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:913")
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:913")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    def proxied(opener):
        return [h.proxies for h in opener.handlers if getattr(h, "proxies", None)]
    assert proxied(cap.urllib.request.build_opener())  # negative control: a default opener takes the env proxy
    assert proxied(cap._opener()) == []


def _tiny_gguf(path, tokens, bos_id):
    """GGUF v3 with no tensors and two KVs: tokenizer.ggml.tokens (string array) and bos_token_id (u32)."""
    import struct

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    body = s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(s(t) for t in tokens)
    body += s("tokenizer.ggml.bos_token_id") + struct.pack("<II", 4, bos_id)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + body)


def test_gguf_bos_text_reads_metadata(tmp_path):
    p = tmp_path / "t.gguf"
    _tiny_gguf(p, ["<s>", "</s>", "x"], 0)
    assert cap.gguf_bos_text(p) == "<s>"
    _tiny_gguf(p, ["<s>", "</s>", "x"], 1)
    assert cap.gguf_bos_text(p) == "</s>"


def test_llama_capture_prompt_starts_with_bos(tmp_path, monkeypatch):
    # PR #181 review: the served chat path prepends BOS for arch llama, so the raw capture prompt does too.
    argv = setup(tmp_path, "minicpm5_xml")
    (tmp_path / "t.jinja").write_text("{{- bos_token }}" + MC_TEMPLATE)
    monkeypatch.setattr(cap, "gguf_bos_text", lambda g: "<s>")
    post, calls = fake(lambda b: MC_GOOD["parallel"])
    monkeypatch.setattr(cap, "http_post", post)
    reg = json.loads((tmp_path / "reg.json").read_text())
    reg["models"]["k"]["arch"] = "llama"
    (tmp_path / "reg.json").write_text(json.dumps(reg))
    assert cap.main(argv + ["--scenario", "parallel"]) == 0
    assert calls[0]["prompt"].startswith("<s>") and calls[0]["raw_prompt"] is True
    fx = json.loads((tmp_path / "out" / "captured_k_parallel.json").read_text())
    assert fx["prompt"] == calls[0]["prompt"]
    # Positive control: a non-llama row renders no BOS (bos_token undefined).
    reg["models"]["k"]["arch"] = "minicpm5"
    (tmp_path / "reg.json").write_text(json.dumps(reg))
    calls.clear()
    assert cap.main(argv + ["--scenario", "parallel"]) == 0
    assert not calls[0]["prompt"].startswith("<s>")


def test_qwen_row_capture_raw_prompt_opt_in(tmp_path, monkeypatch):
    """WP6d: a qwen_xml row with tools.capture_raw_prompt sends raw_prompt and records the raw note; without it, not."""
    argv = setup(tmp_path)
    post, calls = fake(lambda b: GOOD["single_typed"])
    monkeypatch.setattr(cap, "http_post", post)
    assert cap.main(argv + ["--scenario", "single_typed"]) == 0
    assert "raw_prompt" not in calls[0]
    reg = json.loads((tmp_path / "reg.json").read_text())
    reg["models"]["k"]["tools"]["capture_raw_prompt"] = True
    (tmp_path / "reg.json").write_text(json.dumps(reg))
    calls.clear()
    assert cap.main(argv + ["--scenario", "single_typed"]) == 0
    assert calls[0]["raw_prompt"] is True
    fx = json.loads((tmp_path / "out" / "captured_k_single_typed.json").read_text())
    assert fx["prompt_note"].startswith("raw_prompt:") and fx["prompt"] == calls[0]["prompt"]


def test_minicpm5_main_single_scenario(tmp_path, monkeypatch):
    argv = setup(tmp_path, "minicpm5_xml")
    (tmp_path / "t.jinja").write_text(MC_TEMPLATE)
    post, calls = fake(lambda b: MC_GOOD["parallel"])
    monkeypatch.setattr(cap, "http_post", post)
    assert cap.main(argv + ["--scenario", "parallel"]) == 0
    assert [p.name for p in (tmp_path / "out").glob("captured_*")] == ["captured_k_parallel.json"]
    fx = json.loads((tmp_path / "out" / "captured_k_parallel.json").read_text())
    assert fx["raw_output"].endswith("</function>") and fx["expected_calls"] == cap.SCENARIOS["parallel"]["pinned_expected"]
    # a wrong parse is still rejected in the minicpm5 form
    post, _ = fake(lambda b: MC_GOOD["parallel"].replace("40", "41"))
    monkeypatch.setattr(cap, "http_post", post)
    assert cap.main(argv + ["--scenario", "parallel"]) == 3


# ---- WP-TOOLCAP: invoke_tool_json call form
IT = "<|content_invoke_tool_json|>"
IT_END = "<|end_message|>"
IT_ARGS = {"city": "Berlin", "days": 3, "metric": True, "unit": "celsius", "tags": ["a", "b"]}


def _it(name, args, header=True):
    body = json.dumps({"name": name, "args": args}, separators=(",", ":"))
    return (f"<|message_model|>{name}" if header else "") + IT + body + IT_END


def test_parse_invoke_tool_json_forms():
    p = cap.parse_invoke_tool_json
    assert p(_it("f_all", IT_ARGS)) == [{"name": "f_all", "arguments": IT_ARGS}]
    two = _it("f_add", {"a": 2, "b": 40}) + _it("f_str", {"p": "second"})
    assert p(two) == cap.SCENARIOS["parallel"]["pinned_expected"]
    # header-name fallback: the body has no `name`, or an empty one
    assert p('<|message_model|>f_x' + IT + '{"args":{"k":1}}' + IT_END) == [{"name": "f_x", "arguments": {"k": 1}}]
    assert p('f_y' + IT + '{"name":"","args":{}}' + IT_END) == [{"name": "f_y", "arguments": {}}]
    # leading whitespace after the marker; a thinking block before the first marker is ignored
    think = "<|content_thinking|>I should call f_all " + IT_END
    assert p(think + "<|message_model|>f_all" + IT + '\n {"name":"f_all","args":{"a":1}}' + IT_END) == [
        {"name": "f_all", "arguments": {"a": 1}}]
    # bad JSON after the second marker -> the first call only
    bad = _it("f_add", {"a": 2, "b": 40}) + "<|message_model|>f_str" + IT + '{"name":"f_str","args":{'
    assert p(bad) == [{"name": "f_add", "arguments": {"a": 2, "b": 40}}]
    # args not a dict -> no call; no marker -> no call
    assert p("f_all" + IT + '{"name":"f_all","args":[1]}' + IT_END) == []
    assert p("plain prose") == []
    # cut: keeps the last <|end_message|>, drops trailing text; unchanged without marker or closer
    cut = cap.cut_after_last_call(two + "trailing", "invoke_tool_json")
    assert cut == two and cut.endswith(IT_END)
    assert cap.cut_after_last_call("no call", "invoke_tool_json") == "no call"
    open_call = "f" + IT + '{"name":"f","args":{}}'
    assert cap.cut_after_last_call(open_call, "invoke_tool_json") == open_call
    # positive control: the qwen cut leaves this text untouched (no </tool_call>), so the new cut is not vacuous
    assert cap.cut_after_last_call(two + "trailing", "qwen_xml") == two + "trailing"


def test_main_invoke_tool_json_raw_prompt_effort_none(tmp_path, monkeypatch):
    argv = setup(tmp_path, "invoke_tool_json")
    (tmp_path / "t.jinja").write_text(
        "{{ messages[0].content }}{% if tools %}T{% endif %}E={{ reasoning_effort | default(0.9) }}<|message_model|>")
    out = {"single_typed": _it("f_all", IT_ARGS),
           "parallel": _it("f_add", {"a": 2, "b": 40}) + _it("f_str", {"p": "second"})}
    post, calls = fake(lambda b: out["parallel" if "f_add" in b["prompt"] else "single_typed"])
    monkeypatch.setattr(cap, "http_post", post)
    monkeypatch.setattr(cap, "file_sha256", lambda p: "ab" * 32)
    assert cap.main(argv) == 0
    assert len(calls) == 2
    for body in calls:
        assert body["raw_prompt"] is True
        assert body["prompt"].endswith("<|message_model|>")
        assert "E=none" in body["prompt"] and "0.9" not in body["prompt"]
    for scn in cap.SCENARIOS:
        fx = json.loads((tmp_path / "out" / f"captured_k_{scn}.json").read_text())
        assert cap.parse_invoke_tool_json(fx["raw_output"]) == fx["expected_calls"] == cap.SCENARIOS[scn]["pinned_expected"]
        assert fx["raw_output"].endswith(IT_END) and fx["raw_full"].endswith("trailing")
        assert "invoke_tool_json parser" in fx["expected_source"] and fx["prompt_note"].startswith("raw_prompt:")
    # positive control: another parser keeps the render context unchanged (no effort, no raw_prompt)
    tpl = (tmp_path / "t.jinja").read_text()
    argv2 = setup(tmp_path)
    (tmp_path / "t.jinja").write_text(tpl)
    post2, calls2 = fake(lambda b: GOOD["single_typed"])
    monkeypatch.setattr(cap, "http_post", post2)
    assert cap.main(argv2 + ["--scenario", "single_typed"]) == 0
    assert "raw_prompt" not in calls2[0] and "E=0.9" in calls2[0]["prompt"]


def test_oracle_tojson_honours_sort_keys_and_separators():
    # HF's tojson honours sort_keys/separators; the Inkling-2 tool_declare (template line 36) uses both, so a
    # spaced, unsorted render is not the model's input (CAPTURE-REJECT zero calls, d-s1q-toolcap-raw-prompt).
    from gen_render_goldens import build_environment, render_one
    src = (cap.REPO / "laiath/crates/laiath-model/src/testdata/inkling2_mini_chat_template.jinja").read_text(encoding="utf-8")
    scn = cap.SCENARIOS["single_typed"]
    p = render_one(build_environment(src), {"messages": [{"role": "user", "content": scn["user"]}],
                                            "tools": scn["tools"], "add_generation_prompt": True,
                                            "reasoning_effort": "none"})
    decl = p.split("tool_declare<|content_xml|>", 1)[1].split("<|end_message|>", 1)[0]
    assert decl == json.dumps([{"description": "", "name": "f_all", "parameters": scn["tools"][0]["function"]["parameters"],
                                "type": "function"}], sort_keys=True, separators=(",", ":"))
    assert '"properties":{"city"' in decl and ", " not in decl
    # positive control: no arguments keeps the Python json.dumps default (spaced, insertion order)
    assert build_environment("{{ x | tojson }}").render(x={"b": 1, "a": [1, 2]}) == '{"b": 1, "a": [1, 2]}'
# ---- muse-glimmer: parser recipient_header, `to=NAME<|message|><atem:function_calls>..<|eom|>`
RH_SINGLE = (' to=self<|message|>The user wants f_all.<|eom|><|start|>assistant to=f_all<|message|>'
             '<atem:function_calls>\n<atem:invoke name="f_all">\n<atem:parameter name="city">Berlin</atem:parameter>\n'
             '<atem:parameter name="days">3</atem:parameter>\n<atem:parameter name="metric">true</atem:parameter>\n'
             '<atem:parameter name="unit">celsius</atem:parameter>\n<atem:parameter name="tags">["a", "b"]</atem:parameter>\n'
             '</atem:invoke>\n</atem:function_calls><|eot|>')
RH_PARALLEL = ('<|start|>assistant to=functions.f_add<|message|>{"a": 2, "b": 40}<|eom|>'
               '<|start|>assistant to=f_str<|message|><atem:function_calls>\n<atem:invoke name="f_str">\n'
               '<atem:parameter name="p">second</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>')


def test_recipient_header_atem_and_json_bodies():
    for name, text in (("single_typed", RH_SINGLE), ("parallel", RH_PARALLEL)):
        scn = cap.SCENARIOS[name]
        assert cap.parse_recipient_header(text, scn["tools"]) == scn["pinned_expected"]
    # self / commentary / user messages are not calls; a prose body stops the parse
    assert cap.parse_recipient_header(" to=commentary<|message|>working<|eom|>", cap.SCENARIOS["parallel"]["tools"]) == []
    assert cap.parse_recipient_header(" to=f_add<|message|>sure, here it is<|eot|>", cap.SCENARIOS["parallel"]["tools"]) == []
    # negative control: an off-prompt value parses but differs from the pinned call
    bad = RH_SINGLE.replace(">3<", ">4<")
    assert cap.parse_recipient_header(bad, cap.SCENARIOS["single_typed"]["tools"]) != cap.SCENARIOS["single_typed"]["pinned_expected"]


def test_recipient_header_cut_keeps_end_marker():
    assert cap.cut_after_last_call(RH_SINGLE + "<|start|>assistant<|message|>done<|eot|>", "recipient_header") == RH_SINGLE
    assert cap.cut_after_last_call(RH_PARALLEL, "recipient_header") == RH_PARALLEL
    assert cap.cut_after_last_call("no call", "recipient_header") == "no call"


def test_recipient_header_parses_the_real_template_render():
    # the muse-glimmer template's own assistant tool-call render, parsed back to the calls it was given
    from gen_render_goldens import build_environment, render_one
    src = (cap.REPO / "laiath/crates/laiath-model/src/testdata/muse_glimmer_30b_chat_template.jinja").read_text(encoding="utf-8")
    scn = cap.SCENARIOS["parallel"]
    tcs = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in scn["pinned_expected"]]
    p = render_one(build_environment(src), {"messages": [{"role": "user", "content": scn["user"]},
                                                         {"role": "assistant", "content": "", "tool_calls": tcs}],
                                            "tools": scn["tools"], "add_generation_prompt": False})
    turn = p.rsplit("<|start|>user<|message|>", 1)[1]
    assert cap.parse_recipient_header(turn, scn["tools"]) == scn["pinned_expected"]
    st = cap.SCENARIOS["single_typed"]
    tcs = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in st["pinned_expected"]]
    p = render_one(build_environment(src), {"messages": [{"role": "user", "content": st["user"]},
                                                         {"role": "assistant", "content": "", "tool_calls": tcs}],
                                            "tools": st["tools"], "add_generation_prompt": False})
    assert cap.parse_recipient_header(p.rsplit("<|start|>user<|message|>", 1)[1], st["tools"]) == st["pinned_expected"]


def test_recipient_header_main_sends_raw_prompt_low_effort_and_bos(tmp_path, monkeypatch):
    argv = setup(tmp_path, "recipient_header")
    (tmp_path / "t.jinja").write_text("{{ bos_token }}E={{ reasoning_effort }}" + TEMPLATE)
    reg = json.loads((tmp_path / "reg.json").read_text())
    reg["models"]["k"]["render_bos_token"] = "<|begin_of_text|>"
    (tmp_path / "reg.json").write_text(json.dumps(reg))
    post, calls = fake(lambda b: RH_PARALLEL if "f_add" in b["prompt"] else RH_SINGLE)
    monkeypatch.setattr(cap, "http_post", post)
    assert cap.main(argv) == 0
    assert all(c["raw_prompt"] is True and c["prompt"].startswith("<|begin_of_text|>E=low") for c in calls)
    fx = json.loads((tmp_path / "out" / "captured_k_parallel.json").read_text())
    assert fx["raw_output"] == RH_PARALLEL and fx["expected_source"].endswith("recipient_header parser")
