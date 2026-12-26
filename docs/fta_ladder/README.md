<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# FTA ladder — rung index

> Rung-by-rung record of the path to the Fundamental Theorem of Arithmetic, which GL has proved since v0.13.0. Each rung is a self-contained subfolder with an append-only `current_proof_state.md` that records the GL prover's progress against that rung, and usually a human-notation proof (`proof_NN_<slug>.md` or `human_proof.md`). When a rung's directed conjectures all closed, the rung was marked **closed** here and its subfolder froze; prover work moved to the next rung.



The ladder existed because FTA was too large a step from Peano + Gauss in a single jump. Each rung exercised one new piece of OR / case-split / induction machinery, validated it on a smaller theorem, and left the infrastructure available for the next rung. The ladder reached FTA in v0.13.0: one FTA batch proved both halves of the theorem from the 103 FTA conjectures of [`fta_conjectures.md`](fta_conjectures.md), which GL was given as goals without hints for their proofs. Since v0.15.0 run `main` proves the theorem twice. The batch FTA1 is given 45 goals, the conjectures file `files/definitions/fta.conjectures`, both halves among them and again without hints for their proofs. The batch FTAD is given no goal for the theorem: it generates its conjectures itself, both halves among them, within a configuration that was developed with the earlier proof in view, and proves them. To each of the two batches the pipeline adds the commutative laws of + and · by itself. The batch FTA2, which follows FTA1, proves 51 further goals (`fta2.conjectures`) that the number-theory and hardware batches build on.

---

## Same-run or-headed theorems ARE minted and broadcast in-run

**A case split over an or built from the batch's own proved implications is available while the grid runs.** `proof/or_theorem_builder.cpp` → `constructOrTheoremsInRun` builds the or rows at the in-run theorem-drain seam (the single-threaded phase-4 barrier window) and broadcasts them like any proved theorem; the mint sequence follows `globalTheoremList` append order, so it is a deterministic function of the proof history. `run_modes.cpp` → `constructOrTheoremsFromPairs` remains the post-run export seam only.

So all three split sources are live: corpus or rules loaded at start (the predecessor splits), ors minted in-run from proved implications with a negated premise, and negated AND-bodied premises through the runtime De-Morgan door (which case-splits the negated compound itself — how A16 closed). A16's stall diagnosis, which recorded the in-run route as missing, predates that mechanism; the C8 trace shows both `or0[…]` and `or10[…]` rules registered inside a live premise LB.

---

## The unfair-advantage move — helper lemmas instead of machinery

**When a shortlist proof stalls, the first candidate repair is a new TRUE pool lemma, not a machinery or config change.** The shortcut campaign controls the conjecture list, and that is a legitimate, standing advantage: a missing fact-producer or an over-budget inference chain can usually be packaged as a helper lemma that GL proves itself, in the same run, with the existing machinery. Precedent (A17 forward, `A17/current_proof_state.md`):

- **A17a** `a < b → (a + k = b → k ≠ 0)` — a flat producer for a fact (`witness ≠ 0`) that no corpus row could derive; its product triggered the already-emitted K rule, so the parked case split resolved by disjunctive syllogism without any cohort machinery.
- **A17b** `a + w = s(b) ∧ w = s(m) → a + m = b` — a k-witness arithmetic chain whose direct firing would exceed the secondary-variable budget (`maxNumberSecondaryVariables`, D-210) is proved as a lemma **over bound variables** (cap-free in its own grid); the consuming grid then fires it as ONE rule binding few witnesses, under the cap.

Three reusable shapes: (1) *fact-producer lemmas* that flatly derive a trigger the standing rules wait for; (2) *chain-collapse lemmas* that fold a multi-witness derivation into a single transport row; (3) *pre-split lemmas* — when a lemma's bound input parameter must be case-split and the in-prover split cannot open (no consumer passes the demand gates), state the guard variants as separate pool rows (`… ∧ 1≤b ⟹ G` and `… ∧ b=0 ⟹ G`), prove each flat, and recover the unguarded theorem by the or-elimination merge: a construction step licensed by the proved anchor-conditioned or theorem over the two guards (design: [`docs/agentic_swdd/or_elimination_plan.md`](../agentic_swdd/or_elimination_plan.md); first target C13). All three keep the explosion guards intact and leave zero hot-path machinery deltas to regress. Try these moves before proposing prover changes; escalate to machinery only when the stall diagnosis shows no true lemma can express the missing step (e.g. the constructed-or gap above).

---

## Status table

| Rung | Theorem (human) | Forward direction | Reverse direction | Folder |
|---|---|---|---|---|
| 1 | `{0, 1} = [0, 1]` (set-equality of enumerated and interval forms) | ✓ closed (D-34) | open — not proved in current runs | [`rung1/`](rung1/) |
| 2 | `{0, 1, 2} = [0, 2]` (three-way set equality) | ✓ closed — flat atomic `_ordis_` | ✓ closed 2026-07-25 — `_orint_`-scoped secondary budget | [`rung2/`](rung2/) |
| 2.1 | `{0, 1, 2} ≠ [0, 1]` (disproof of the false cross-pair) | ✓ closed (v0.10.0) — reductio | — (single negation theorem) | [`rung2_1/`](rung2_1/) |

Counts: rungs **2** and **2.1 closed**; rung **1** closed in its forward direction, its reverse direction open. The later steps were rows of the FTA shortlist: the folders `A15_pre`, `A16`, `A17`, `A20`, `B3`, `B8`, `B10`, `C6`, `C8`, `D1` and `D2` hold the records of those that needed one, and [`fta_shortlist.md`](fta_shortlist.md) and [`fta_conjectures.md`](fta_conjectures.md) cover the rest. FTA reached in v0.13.0.

---

## Rung 1 — `{0, 1} = [0, 1]`

### Human formulation

Working inside a Peano structure `(N, 0, 1, s, +)` where
- `N` is the set of natural numbers,
- `0 ∈ N`, `1:= s(0) ∈ N`,
- `s: N → N` is the successor,
- `+: N × N → N` is the addition induced by `s`,

with the order defined additively as `a ≤ b:⇔ ∃ k ∈ N. a + k = b`, the two-element enumerated set and the closed interval coincide:

```
{0, 1}  =  [0, 1]
```

where:

- **Left (enumerated set)** `{0, 1}:= { x ∈ N: x = 0 ∨ x = 1 }`
- **Right (closed interval)** `[0, 1]:= { p ∈ N: 0 ≤ p ≤ 1 }`

The two sides denote the same subset of `N`. Full human-notation proof in [`rung1/proof_01_set_eq_interval.md`](rung1/proof_01_set_eq_interval.md).

### MPL formulation

GL stores the set equality as two **directed** conjectures — set equality decomposes into two implications, each proved separately. In the formulation of the rung's closure (May 2026), with the then 14-argument `AnchorIncubator` binding (positions: `1=N, 2=0, 3=s, 4=+, 5=*, 6=1, 7=2, 8=id, 9=Z, 10=…, 11=…, 12=…, 13=…, 14=…`), the two conjectures were:

**Forward — `EnumerationSet2 ⟹ interval` ✓ (proved under D-34):**

```text
(>[1,2,4,6](AnchorIncubator[1,2,3,4,5,6,7,8,9,10,11,12,13,14])
   (>[15](EnumerationSet2[2,6,15])(interval[1,4,2,6,15])))
```

Reading: *"For any `N`, `0`, `+`, `1` (slots 1, 2, 4, 6 of AnchorIncubator), and any set `15` (= `M`), if `M` is the enumerated `{0, 1}` then `M` is the interval `[0, 1]`."*

**Reverse — `interval ⟹ EnumerationSet2` (open):**

```text
(>[1,2,4,6](AnchorIncubator[1,2,3,4,5,6,7,8,9,10,11,12,13,14])
   (>[15](interval[1,4,2,6,15])(EnumerationSet2[2,6,15])))
```

Reading: *"…if `M` is the interval `[0, 1]` then `M` is the enumerated `{0, 1}`."*

The 14-argument `AnchorIncubator` has since been retired. The incubator now states the forward direction with `AnchorIncubator8`, which names the numbers 0 to 8, as `(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14](AnchorIncubator8[1,2,3,4,5,6,7,8,9,10,11,12,13,14])(>[15](EnumerationSet2[2,6,15])(interval[1,4,2,6,15])))` and proves it in every full run (a branch's incubator theorem list, `files/runs/main/proof_graphs/<tip>/incubator/theorems/theorems.txt`); the reverse direction is not proved in current runs.

### State

- **Forward direction closed** — proved by the incubator in every full run. End-to-end closure required D-29 (disintegration gate), D-30 (OR-integration emit scope), D-32 (sharper OR-disint admission), D-33 (bidirectional eq-class application + single-channel discharge), and D-34 (kernel-level `ordisMerge` + mailOut main-only gate). See [`rung1/current_proof_state.md`](rung1/current_proof_state.md) Steps 1–10 for the layered investigation trail.

---

## Rung 2 — `{0, 1, 2} = [0, 2]`

### Human formulation

The second rung extends the enumerated set by one successor and requires one
additional predecessor split in the reverse proof:

```text
{0, 1, 2}  =  [0, 2]
```

The full proof is in
[`rung2/proof_02_set_eq_interval.md`](rung2/proof_02_set_eq_interval.md).

### MPL formulation

With `AnchorIncubator8` binding
`1=N, 2=0, 3=s, 4=+, 5=*, 6=1, 7=2, 8=id, 9=3, …, 14=8`, the positive
conjecture, proved in every full run, is:

```text
(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14]
  (AnchorIncubator8[1,2,3,4,5,6,7,8,9,10,11,12,13,14])
  (>[15](EnumerationSet3[2,6,7,15])(interval[1,4,2,7,15])))
```

### State

- **CLOSED 2026-07-25** — the theorem proved end-to-end (both containments
 of the set equality ride the one `interval` conjecture). The forward
 clauses close through flat atomic `_ordis_` cohorts; the reverse clause
 closes through flat `_orint_` integration, the restored predecessor OR
 theorem, the injectivity contrapositive, K mutual-exclusion implications
 emitted at every OR depth, and the `_orint_`-scoped distinct-secondary
 budget (`maxNumberSecondaryVariablesOrint`). Verifier airtight
 (133,523 checks, zero failures), runtime under the pre-campaign baseline.

The complete chronological evidence is in
[`rung2/current_proof_state.md`](rung2/current_proof_state.md).

---

## Rung 2.1 — `{0, 1, 2} ≠ [0, 1]`

### Human formulation

The disproof rung split out of rung 2 at its closure: the IncubatorGauss3
batch's last unsettled conjecture was the false cross-pair asserting that
the three-element enumerated set equals the two-element interval. GL proves
the negation by reductio: assuming the interval description forces
`2 ≤ 1`, and two rounds of successor-addition descent turn the witnessed
sum `2 + k = 1` into a successor with value `0`. Full disproof in
[`rung2_1/proof_02_1_es3_not_interval_0_1.md`](rung2_1/proof_02_1_es3_not_interval_0_1.md).

### MPL formulation

With the `AnchorIncubator8` binding `1=N, 2=0, 3=s, 4=+, 5=*, 6=1, 7=2,
8=id, 9=3, …, 14=8`, the negation theorem, proved in every full run, is:

```text
(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14]
  (AnchorIncubator8[1,2,3,4,5,6,7,8,9,10,11,12,13,14])
  (>[15](EnumerationSet3[2,6,7,15])!(interval[1,4,2,6,15])))
```

### State

- **CLOSED in v0.10.0 (2026-07-31)** — GL disproves the cross-pair by
 reductio. The closure needed new capabilities, among them retiring a case
 branch whose assumed case is refuted and governing vacuous truth (see the
 v0.10.0 release notes). The investigation trail is in
 [`rung2_1/current_proof_state.md`](rung2_1/current_proof_state.md).

---

## How rungs are added

Rung folders were made this way until September 2026; the later lemmas are recorded in [`fta_shortlist.md`](fta_shortlist.md) and [`fta_conjectures.md`](fta_conjectures.md). When the maintainer planned the next rung:

1. Create `rung<N>/` subfolder.
2. Drop `proof_<NN>_<slug>.md` with the human-notation proof (Theorem statement, Background facts, §-numbered proof, Conclusion, Structure of the proof GL needs to reconstruct).
3. Drop `current_proof_state.md` with the analysis-guide skeleton (Reading convention, Compiled-name glossary, then Steps appended as the prover progresses).
4. Add a row to the Status table above with the human + MPL formulation.

When all directed conjectures of a rung close:

1. Update its row to **closed**.
2. Optionally rename `current_proof_state.md` → `<theorem>_theorem_proof.md` per the lifecycle note in that file's header — preserves the diagnostic trail without contaminating the next rung's analysis.

---

## See also

- [`fta_conjectures.md`](fta_conjectures.md) — the 160 conjectures, each in common notation and in GL's input form, the Fundamental Theorem of Arithmetic rested on in GL's input of 2026-10-26, in proof order: the 103 FTA rows the FTA batch was given as goals (the existence and uniqueness halves, I4 and I5, with every lemma they rest on, plus two that no proof cites but GL's search depends on) and 57 Peano and Gauss rows, which GL conjectured itself except one lemma then supplied to the Peano batch. The Peano axioms and GL's definitions are the only other input.
- [`fta_discovery_full_list.md`](fta_discovery_full_list.md) and [`fta_discovery_not_conjectured.md`](fta_discovery_not_conjectured.md) — the 101 lemmas of the supplied file of 2026-11-03, simple to difficult, and which of them GL conjectured or did not need when the step-by-step campaign in the batch FTA1 ended ([playbook](../agentic_swdd/_meta/fta_discovery_playbook.md)). The batch FTAD, which is supplied none of them, completes the discovery.
- [`docs/agentic_swdd/40_decisions.md`](../agentic_swdd/40_decisions.md) — D-22 onward documents the architectural decisions that the FTA ladder forced.
- [`docs/agentic_swdd/20_core_concepts/07_or_branching.md`](../agentic_swdd/20_core_concepts/07_or_branching.md) — OR-branching machinery exercises every rung.
- [`docs/agentic_swdd/30_invariants.md`](../agentic_swdd/30_invariants.md) — load-bearing invariants the rungs validate.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
