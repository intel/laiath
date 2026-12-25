# ANONYMIZED from agent-ac484355806fd9fb9.jsonl:46 (newtest8 r0 driver scenario_a_live.py, launch lines only)
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]


def launch(gguf, port, cfg, env):
    exe = os.environ.get("LAIATH_API_EXE") or str(REPO_ROOT / "laiath" / "target" / "release" / "laiath-api")
    argv = [exe, "--gguf", gguf, "--host", "127.0.0.1", "--port", str(port)] + cfg["argv"]
    return subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
