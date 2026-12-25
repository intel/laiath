# Reference text-tolerant HTTP client helper (generic, anonymized; no engine detail)
import json
import urllib.error
import urllib.request

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def decode_body(raw):
    # /health answers plain text "ok"; every other route is JSON.
    try:
        js = json.loads(raw or "{}")
    except ValueError:
        return {"_raw": raw}
    return js if isinstance(js, dict) else {"_raw": js}


def http(method, url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, decode_body(r.read().decode(errors="replace"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        js = decode_body(raw)
        return e.code, (js if "_raw" not in js else {"error": raw})
