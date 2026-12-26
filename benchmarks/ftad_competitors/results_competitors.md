# Non-AI Symbolic Competitor Benchmark Summary (Verified)

- Windows logical processors: 32
- WSL2 logical processors: 32
- SMT encoding: SMT-LIB 2.6 UFDT with native algebraic datatypes Nat/ListNat and define-fun-rec (add, mul, prod, in_list, prime_list, noninc)

## Suite A: Cold Direct FTA Milestones (30 s / problem)

| Solver | Cores | Proved | Total | Errors | Proved Time (s) | Total Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| vampire | 32 | 2 | 8 | 0 | 0.40 | 181.55 |
| cvc5 | 1 | 2 | 8 | 0 | 0.13 | 211.79 |
| z3 | 1 | 1 | 8 | 0 | 0.05 | 210.71 |
| eprover | 32 | 2 | 8 | 0 | 0.40 | 181.75 |

## Suite B: Dependency-Ordered Mode-1 FTA Ladder (25 steps, 30 s / step)

| Solver | Cores | Proved | Total | Errors | Proved Time (s) | Total Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| vampire | 32 | 16 | 25 | 0 | 26.61 | 303.17 |
| cvc5 | 1 | 18 | 25 | 0 | 1.58 | 244.00 |
| z3 | 1 | 9 | 25 | 0 | 0.42 | 482.11 |
| eprover | 32 | 14 | 25 | 0 | 12.04 | 344.13 |

## Suite C: Symbolic Theory Exploration & Lemma Discovery on Layer 1 Peano (60 s cap, single-core)

- **thesy_nat:** `{"seconds": 60.228, "state": "finished", "exit_code": 0, "discovered_count": 20}`
- **thesy_peano_gl:** `{"seconds": 60.169, "state": "finished", "exit_code": 0, "discovered_count": 23}`
- **cclemma_add:** `{"seconds": 0.241, "state": "finished", "exit_code": 0, "valid_count": 6, "other_count": 0}`
- **cclemma_mtp:** `{"seconds": 0.244, "state": "finished", "exit_code": 0, "valid_count": 1, "other_count": 0}`
- **cclemma_peano_gl:** `{"seconds": 0.212, "state": "finished", "exit_code": 0, "valid_count": 9, "other_count": 0}`
