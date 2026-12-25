# Fix plan: <session id>

Shape from the W50 fix plan (ND session `20261207-minicpm5-transcript-9550`, `02-proposals/02-fix-plan.md`). Policies: [fix-plan-policies](../references/fix-plan-policies.md). Stage: [05-fix](../references/05-fix.md).

Inputs: <finding catalog path>, <ledger path>. Evidence grade: <how many findings were checked against raw rows>.

## 1. Origin rules

| Rule | Statement | Groups | State |
| :-- | :-- | :-- | :-- |
| R1 | <the one rule whose repair stops the class> | <G..> | <open / partly fixed / fixed> |

## 2. Gaps

| Gap | Observed | Origin fix | Test |
| :-- | :-- | :-- | :-- |
| GAP-<id> | <raw row or `path:line`> | <rule repair> | <test file and case> |

## 3. Policy gates (names only; text in fix-plan-policies)

- [ ] P-IMPL
- [ ] P-ADMIT
- [ ] P-ZERO-FP
- [ ] P-ALIGN

## 4. Commit order

One commit per origin rule, rule first, instances second:

1. <rule> - <files> - <tests>
