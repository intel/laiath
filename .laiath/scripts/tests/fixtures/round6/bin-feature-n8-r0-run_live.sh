# ANONYMIZED from agent-ac484355806fd9fb9.jsonl:53 (newtest8 r0 driver run_live.sh)
#!/usr/bin/env bash
# Usage: run_live.sh <canary|scaled1|scaled2|full>
# The engine cdylib must be rebuilt too (-p laiath-api alone does not).
set -euo pipefail
(cd laiath && cargo build --release -p laiath-api -p laiath-engine --features sycl)
exec python3 .laiath/tasks/task-a/scenarios/scenario_a_live.py --phase "$1"
