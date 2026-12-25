# ULT Default-Gate Regression Tests

Standing proof that the golden ULT's **default** tolerance policy behaves
exactly as designed, with zero hand-written C++ gate logic: the driver
compiles against the `ult_compare.h` that `workflow/tools/gen_ult_config.py`
**actually generates** for a no-tolerance contract.

## The default policy (`DEFAULT_TOLERANCE_GATES` in gen_ult_config.py)

When an Input Contract states no tolerance, the golden ULT gates on:

1. **Per-element ABS-or-REL**: each element passes if
   `|cand - ref| <= 0.01` (small-magnitude outputs) **or**
   `|cand - ref| / max(|ref|, 1e-4) <= 0.01` (large-magnitude outputs).
   No single metric can cover both regimes: absolute error exceeds any sane
   bar on large outputs even for a bit-correct bf16 kernel (1 rounding unit
   at value ~3 is already ~1e-2), while relative error explodes on
   near-zero outputs.
2. **<= 3% outlier allowance, capped** (`DEFAULT_TOLERANCE_MAX_FAIL_FRAC`):
   the buffer passes iff at most `ceil(3% x n)` elements fail the pair
   **and** every failing element is within 10x the budgets
   (`DEFAULT_TOLERANCE_OUTLIER_CAP`). A handful of legitimate extreme
   points (large-magnitude outputs whose benign drift breaches the 1%
   relative bar) never false-fails a correct kernel, but arbitrary-
   magnitude corruption (a bug wrecking even 2% of elements by 500x) still
   fails. `ULT_GATE_WARN` reports tolerated failures.
3. **MANDATORY, not tunable**: no NaN/Inf anywhere in candidate **or**
   reference (non-finite candidate = broken kernel; non-finite reference =
   corrupt golden bin). Verified with `std::isfinite` before any gate math.

An upstream user who states a tolerance still gets exactly theirs (metric →
matching comparator, all gates must pass, no allowance); the default only
fills the "not stated" gap. The framework's `ULT_CORRECTNESS` PASS/FAIL line
always comes from the gate's returned bool (never re-derived from `worst <=
tol`, because a tolerated outlier legitimately prints `worst > tol`).

## The 9 cases

| # | case | expect | what it proves |
|---|------|--------|----------------|
| 1 | identical | PASS | base case, bit-identical |
| 2 | large-only-rel | PASS | drift within rel bar on magnitude ~8; abs bar would fail |
| 3 | tiny-only-abs | PASS | drift within abs bar on ~1e-6; rel bar would explode |
| 4 | anti-parallel | FAIL | every element fails both bars (sign-inverted garbage) |
| 5 | 2%-within-allowance | PASS | 80/4096 = 2.0% extreme points (g=4) tolerated |
| 6 | 5%-over-allowance | FAIL | 210/4096 = 5.1% extreme points rejected |
| 7 | NaN candidate | FAIL | MANDATORY finite gate |
| 8 | Inf candidate | FAIL | MANDATORY finite gate |
| 9 | NaN reference | FAIL | corrupt golden bin refused |
| 10 | outlier-over-cap | FAIL | 2.0% corrupted at 500x budget (g=500 > 10x cap) rejected |

Cases 4-6 plus 10 pin the allowance's exact envelope: count-bound and
magnitude-cap both enforced; a healthy kernel (0 failing elements on 8
real-workload replays) never approaches either limit.

## Run

```bat
:: oneAPI icx + MSVC libs on LIB are auto-detected (see run_gate_tests.py)
python run_gate_tests.py
```

Exit code 0 iff all 9 verdicts match. The orchestrator: runs
`gen_ult_config.py` (default contract) -> generates the 9 bins -> compiles
`test_gate.cpp` against the generated `ult_compare.h` -> asserts every case.