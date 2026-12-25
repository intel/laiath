# RECONSTRUCTED pre-fix G03 driver (newtest7 / #1490): defect hunk recovered from the debug
# transcript Edit old_string `c = Client(a.base_url, a.model)`; rest minimal.
import argparse, os

class Client:
    def __init__(self, base, model):
        self.base, self.model = base, model

    def body(self, prompt):
        return {"model": self.model, "messages": [{"role": "user", "content": prompt}]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url")
    ap.add_argument("--model", default=os.environ.get("LAIATH_MODEL", "auto"))
    a = ap.parse_args()
    c = Client(a.base_url, a.model)
    print(c.body("hi"))

main()
