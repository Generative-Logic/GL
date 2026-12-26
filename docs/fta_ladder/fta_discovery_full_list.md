<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# FTA discovery — full list of the lemmas FTA needs

> **Status (v0.15.0):** the discovery is complete. The batch FTAD of run `main`
> is supplied no lemma: it conjectures existence and uniqueness of the prime
> factorization (I4 and I5) and what their proofs need, and proves them. This
> list is the record of the step-by-step campaign in the batch FTA1 up to
> 15 December 2026; it is not continued, so a `no` in its last column means
> that FTA1 had not conjectured the row by then.

GL proved the Fundamental Theorem of Arithmetic from 101 lemmas, the supplied file of 2026-11-03. Each must be among the conjectures of the FTA batches: produced by FTA1's conjecturer, or supplied to FTA2 in `files/definitions/fta.conjectures` (which also holds the two anchor bridges, rows 1 and 2), unless a discovery step shows that FTA proves I4 and I5 without it. The discovery campaign makes FTA1's conjecturer produce them one step at a time, simple to difficult, following the [discovery playbook](../agentic_swdd/_meta/fta_discovery_playbook.md); a lemma leaves the supplied file in its step. A step is named after its shortlist entry: the branch of step 1 is. The lemmas FTA1's conjecturer does not produce yet are listed in [`fta_discovery_not_conjectured.md`](fta_discovery_not_conjectured.md); its first entry is the next step.

The order follows the parts of the [FTA shortlist](fta_shortlist.md): A (zero, successor and order), B (multiplication and order), C (divisibility), D (division with remainder), E (primes), F (sequences and products), G (Euclid's lemma), H (order on positions), I (least divisor, existence and uniqueness of the factorization). Inside a part the rows follow the shortlist's entry numbers. A row that serves an entry without being one (a helper) stands right before or after that entry. The supplied file of 2026-11-03 groups its rows by these parts, except five rows: row 31 (A21) stands after part B, row 38 (`v₁ ≤ v₁ + v₂`) inside part C, row 45 (an order helper) after D1, and rows 100 and 101 (F3) after I4. Inside a part its order differs from the shortlist's in places.

Columns:

- **Shortlist**: the entry of the shortlist the row proves or serves.
- **Row**: the row's position in the supplied file of 2026-11-03, before any lemma left it (the anchor bridges are rows 1 and 2).
- **Statement**: the row in common notation, as in [`fta_conjectures.md`](fta_conjectures.md); v₁, v₂, … are numbers, V₁, V₂, … sets, sequences or relations.
- **Atoms**: premises plus head, the anchor not counted; the number of simple expressions the conjecturer must combine.
- **Shape**: `yes` when the row's shape is one the conjecturer builds once the batch's configuration allows its expressions and size: an atom as head, negated only when its MPL may be a negated conclusion (run setting "May be a negated conclusion", `allow_negated_conclusion`), and atoms or negated atoms as premises. Otherwise the reason: the conjecturer builds no existence, conjunction or disjunction (OR) head or premise. State of 2026-11-04, with the configuration (not the code) deciding where a typing premise `in[v,N]` may stand.
- **Facts missing**: the expressions of the row for which no incubator proves ground facts today, so the counterexample filter cannot refute a false conjecture through them; the playbook's incubator step adds them. Today's incubators cover `in`, `=`, `in2`, `in3`, `inSequence`, and `preorder`, `strictOrder` and `fold` over + only.
- **Conjectured**: the step in which FTA1's conjecturer produced the row and the counterexample filter kept it; `no` while the row is supplied; `not needed` with the step when the row left the supplied file and a full run still proved I4 and I5 without it. Step 13's A18 helper is the same statement as the Peano lemma `s(x) = y, s(z) = t, a + y = t ⇒ a + x = z`, which the Peano batch is supplied and proves (row 1 of `peano.conjectures`), so FTA reaches it through the bridge. The eight F and H rows booked `not needed (FTAD_A18h_A18_A19)` (steps 50, 53, 55, 59, 64, 67, 68, 91) left the supplied file together: a full run without all eight proved I4 and I5 (run `ftad_u12_03`), and the human maintainer accepted that result; step 15's run confirmed it on its merged tree. They were never tested one by one.

| Step | Shortlist | Row | Statement | Atoms | Shape | Facts missing | Conjectured |
|---|---|---|---|---|---|---|---|
| 1 | A1 | 3 | from v₁ ∈ ℕ follows 0 ≤ v₁ | 2 | yes | — | FTAD_A1 |
| 2 | A2 | 4 | from v₁ ∈ ℕ, v₁ = v₂ follows v₁ ≤ v₂ | 3 | yes | — | FTAD_A2 |
| 3 | A3, sum form | 38 | v₁ ≤ v₁ + v₂ | 2 | yes | — | FTAD_A2_A3 |
| 4 | A7 helper | 45 | from v₁ ≤ v₂, v₃ ≰ v₂ follows v₁ ≠ v₃ | 3 | yes | — | FTAD_A2_A3_A7 |
| 5 | A9 | 5 | from v₁ ≤ v₂ follows v₁ + v₃ ≤ v₂ + v₃ | 4 | yes | — | FTAD_A9 |
| 6 | A12 | 6 | from s(v₁) ≤ v₃ follows v₁ ≤ v₃ | 3 | yes | — | FTAD_A12 |
| 7 | A13 | 7 | from s(v₁) ≤ v₃ follows v₁ ≠ v₃ | 3 | yes | — | FTA_A12_A13 |
| 8 | A14 | 8 | from v₁ ≤ v₂, v₁ ≠ v₂ follows v₁ < v₂ | 3 | yes | — | FTAD_A14 |
| 9 | A15 | 9 | from v₁ ∈ ℕ, v₂ ∈ ℕ, v₁ ≰ v₂ follows v₂ ≤ v₁ | 4 | yes | — | FTAD_A14_A15 |
| 10 | A16 | 10 | from v₁ ∈ ℕ, v₂ ∈ ℕ, v₁ ≮ v₂, v₁ ≠ v₂ follows v₂ < v₁ | 5 | yes | — | FTAD_A16 |
| 11 | A17 | 11 | from v₃ < s(v₁) follows v₃ ≤ v₁ | 3 | yes | — | FTAD_A14_A15 |
| 12 | A17 | 12 | from v₃ ≤ v₁ follows v₃ < s(v₁) | 3 | yes | — | FTAD_A14_A15 |
| 13 | A18 helper | 14 | from v₃ + s(v₅) = s(v₁) follows v₃ + v₅ = v₁ | 4 | yes | — | not needed (FTAD_A18h) |
| 14 | A18 | 16 | from s(v₁) ≤ s(v₃) follows v₁ ≤ v₃ | 4 | yes | — | not needed (FTAD_A18h_A18) |
| 15 | A19 | 15 | from v₁ < v₃ follows v₃ ≮ s(v₁) | 3 | yes | — | not needed (FTAD_A18h_A18_A19) |
| 16 | A20 | 17 | from v₁ ∈ ℕ, 0 ≠ v₁ follows 1 ≤ v₁ | 3 | yes | — | not needed (FTAD_A18h_A18_A19_A20r17) |
| 17 | A20 | 18 | from 1 ≤ v₁ follows 0 ≠ v₁ | 2 | yes | — | not needed (FTAD_A18h_A18_A19_A20r17_A20r18) |
| 18 | A20 | 19 | from v₁ ∈ ℕ, 0 ≠ v₁, 1 ≠ v₁ follows 2 ≤ v₁ | 4 | yes | — | not needed (FTAD_A18h_A18_A19_A20r17_A20r18_A20r19; FTA1 conjectures its case split as two lemmas: from v₁ ∈ ℕ, 0 ≠ v₁ follows 1 ≤ v₁ and from 1 ≤ v₁, 1 ≠ v₁ follows 2 ≤ v₁) |
| 19 | A20 | 20 | from 2 ≤ v₁ follows 0 ≠ v₁ | 2 | yes | — | not needed (FTAD_A20r20) |
| 20 | A20 | 21 | from 2 ≤ v₁ follows 1 ≠ v₁ | 2 | yes | — | not needed (FTAD_A20r20_A20r21) |
| 21 | A21 | 31 | from v₁ = v₂ follows v₁ ≮ v₂ | 2 | yes | — | not needed (FTAD_B8_B9_conj_intermittent_nob9_trim) |
| 22 | A21 helper | 13 | from v₁ < v₁ + v₃ follows 0 ≠ v₃ | 3 | yes | — | FTAD_A16 (inputs of + exchanged: from v₃ + v₁ = v₂, v₁ < v₂ follows 0 ≠ v₃) |
| 23 | A22 | 22 | from v₁ < v₂ follows v₂ ≮ v₁ | 2 | yes | — | FTAD_A20r20_A20r21_A22 (the conjecturer's asymmetry addon for strict relations; FTA1's configuration unchanged) |
| 24 | B2 | 23 | from 1 ≤ v₁, 1 ≤ v₂ follows 1 ≤ v₁ · v₂ | 4 | yes | — | not needed (FTAD_B2r23) |
| 25 | B2, 2 ≤ form | 24 | from 2 ≤ v₁, 1 ≤ v₂ follows 2 ≤ v₁ · v₂ | 4 | yes | — | not needed (FTAD_B2r23_B2r24) |
| 26 | B5 | 26 | from v₁ < v₂, 1 ≤ v₃ follows v₁ · v₃ < v₂ · v₃ | 5 | yes | — | not needed (FTAD_B2r23_B2r24_B6_B5) |
| 27 | B6 | 25 | from 1 ≤ v₁ follows v₂ ≤ v₂ · v₁ | 3 | yes | — | not needed (FTAD_B2r23_B2r24_B6) |
| 28 | B7 | 27 | from 1 ≤ v₁, 2 ≤ v₂ follows v₁ < v₁ · v₂ | 4 | yes | — | FTAD_B2r23_B2r24_B6_B5_B7 (after five cuts of FTA1's conjectures; FTA1 proves it, then the compressor removes it) |
| 29 | B8 | 28 | from 1 ≤ v₁, v₄ · v₁ = v₂ · v₁ follows v₂ = v₄ | 4 | yes | — | not needed (FTAD_B8) |
| 30 | B9 | 29 | from 1 ≤ v₁, v₂ · v₁ ≤ v₄ · v₁ follows v₂ ≤ v₄ | 5 | yes | — | not needed (FTAD_B8_B9_conj_intermittent_nob9) |
| 31 | B10 | 30 | from v₁ · v₂ < v₄ · v₂ follows v₁ < v₄ | 4 | yes | — | not needed (FTAD_B10; FTA1 proves it in other spellings: from v₄ · v₂ ≰ v₁ · v₂ follows v₁ < v₄, then the compressor removes it, and the or theorem v₄ · v₂ ≤ v₁ · v₂ ∨ v₁ < v₄) |
| 32 | C1 | 32 | from v₁ ∈ ℕ follows 1 ∣ v₁ | 2 | yes | preorder over · | FTAD_B10 |
| 33 | C2 helper | 33 | from v₁ ∈ ℕ, v₁ = v₂ follows 1 · v₁ = v₂ | 3 | yes | — | not needed (FTAD_B8_B9_conj_intermittent_nob9_trim) |
| 34 | C2 | 34 | from v₁ ∈ ℕ, v₁ = v₂ follows v₁ ∣ v₂ | 3 | yes | preorder over · | not needed (FTAD_B8_B9_conj_intermittent_nob9_trim) |
| 35 | C5 | 35 | from v₁ ∣ v₂, v₂ ∣ v₃ follows v₁ ∣ v₃ | 3 | yes | preorder over · | FTAD_C5 (the transitivity shape; Peano conjectures and proves it; FTA does not need the supplied row) |
| 36 | C7 | 36 | from v₁ ∣ v₂ follows v₁ ∣ v₂ · v₃ | 3 | yes | preorder over · | not needed (FTAD_C5_C7) |
| 37 | C8 helper | 39 | from v₁ · (v₂ + v₇) = v₁ · v₂ + v₄ follows v₁ · v₇ = v₄ | 5 | yes | — | no |
| 38 | C8 | 37 | from v₁ ∣ v₂, v₁ ∣ v₂ + v₃ follows v₁ ∣ v₃ | 4 | yes | preorder over · | no |
| 39 | C9 | 40 | from v₁ ∣ v₂, 1 ≤ v₂ follows v₁ ≤ v₂ | 3 | yes | preorder over · | no |
| 40 | C10 | 41 | from v₁ ∣ v₂, 1 ≤ v₂ follows 1 ≤ v₁ | 3 | yes | preorder over · | no |
| 41 | C11 | 42 | v₂ ∣ v₁ · v₂ | 2 | yes | preorder over · | not needed (FTAD_B10) |
| 42 | C12 | 43 | from 2 ≤ v₁, 1 ≤ v₁ · v₂ follows v₂ < v₁ · v₂ | 4 | yes | — | no |
| 43 | D1 | 44 | from v₁ ∈ ℕ, 1 ≤ v₂ follows ∃ y₁ ∈ ℕ: v₁ mod v₂ = y₁ | 3 | no: existence head | remainder | no |
| 44 | E3 | 46 | from v₁ is prime, v₂ ∣ v₁, 2 ≤ v₂ follows v₂ = v₁ | 4 | yes | preorder over ·, prime | no |
| 45 | E5 | 47 | from v₁ is prime, v₁ ∤ v₂, v₃ ∣ v₁, v₃ ∣ v₂ follows v₃ = 1 | 5 | yes | preorder over ·, prime | no |
| 46 | F1 | 48 | from V₁ = {0} follows V₁ = [0, 0] | 2 | yes | — | FTAD_rows_row4 (FTA1 configures EnumerationSet1 and interval; combinable-only `(1)` repetition filter and enumerated set simple facts) |
| 47 | F1 | 49 | from v₁ ∈ ℕ, V₁ = {0 ↦ v₁} follows V₁: [0, 0] → ℕ | 3 | yes | — | FTAD_rows_row5 (FTA1 configures EnumerationRelationSet1 and sequence with never-fired covering relations and anchor-typing subsumption; IncubatorFTA2 covers all nine single-pair relations on 0..2) |
| 48 | F1 | 62 | from V₁ = {0 ↦ v₁}, V₁(v₂) = v₃ follows v₃ = v₁ | 3 | yes | EnumerationRelationSet1 | not needed (FTAD_B8_B9_conj_intermittent_nob9_trim) |
| 49 | F2 | 50 | from v₁ ∈ ℕ, V₁ = {0 ↦ v₁} follows ∏(i=0..0) V₁(i) = v₁ | 3 | yes | — | FTAD_rows_row6 (FTA1 configures fold with combinable f and fixed N/s/+/op/n beside EnumerationRelationSet1 and IncubatorFTA2 fold ground facts; combinable-slot producer input tracking, mirror head-restriction checks, and bounded-comprehension non-number countermodel in untyped conclusion filtering) |
| 50 | F3 | 51 | from V₁: [0, s(v₁)] → ℕ follows (∏(i=0..v₁) V₁(i)) · V₁(s(v₁)) = ∏(i=0..s(v₁)) V₁(i) | 6 | yes | fold over ·, sequence | not needed (FTAD_A18h_A18_A19) |
| 51 | F3 | 56 | from V₁: [0, s(v₁)] → ℕ follows ∏(i=0..s(v₁)) V₁(i) = (∏(i=0..v₁) V₁(i)) · V₁(s(v₁)) | 6 | yes | fold over ·, sequence | no |
| 52 | F3 | 100 | from V₁: [0, v₁] → ℕ, V₂ = V₁ ∪ {s(v₁) ↦ v₃} follows (∏(i=0..v₁) V₁(i)) · v₃ = ∏(i=0..s(v₁)) V₂(i) | 6 | yes | appendToSequence, fold over ·, sequence | no |
| 53 | F3 | 101 | from V₁: [0, v₁] → ℕ, v₃ ∈ ℕ, V₂ = V₁ ∪ {s(v₁) ↦ v₃} follows ∏(i=0..s(v₁)) V₂(i) = (∏(i=0..v₁) V₁(i)) · v₃ | 7 | yes | appendToSequence, fold over ·, sequence | not needed (FTAD_A18h_A18_A19) |
| 54 | F4 | 58 | from V₁: [0, s(v₁)] → ℕ, V₂ = V₁\|≤ v₁ follows V₁ = V₂ ∪ {s(v₁) ↦ V₁(s(v₁))} | 5 | yes | appendToSequence, limitSequence, sequence | FTAD_rows2_row9 (FTA1 opens limitSequence/appendToSequence with DAG operator sharing, prohibit-mixing filters, and single-pass R=34 IncubatorFTA2 with uniqueness simple-fact completion) |
| 55 | F4 | 59 | from V₁: [0, s(v₁)] → ℕ follows ∃ Y₁: (Y₁: [0, v₁] → ℕ) ∧ V₁ = Y₁ ∪ {s(v₁) ↦ V₁(s(v₁))} | 4 | no: existence head | appendToSequence, sequence | not needed (FTAD_A18h_A18_A19) |
| 56 | F5 | 52 | from V₁ = [0, v₁], V₂ = V₁ ∪ {s(v₁)} follows V₂ = [0, s(v₁)] | 4 | yes | — | FTAD_rows_row7 (FTA1 configures addToSet with interval count 2 and restated interval exclusion; IncubatorFTA2 enables empty and python/incubator_to_simple_facts.py emits set_empty finite-model facts) |
| 57 | F5 | 53 | from V₁: [0, v₁] → ℕ, v₃ ∈ ℕ, V₂ = V₁ ∪ {s(v₁) ↦ v₃} follows V₂: [0, s(v₁)] → ℕ | 5 | yes | — | FTAD_rows_row8 (FTA1 opens size-5 sequence/appendToSequence with restated sequence exclusion; IncubatorFTA2 enables emptyRelation/rel_0_0_0_1 with canonical finite-enumeration deduplication and IncubatorFTA4 covers gapped {0, 2} relations) |
| 58 | F5 | 70 | from V₂ = V₁ ∪ {v₁ ↦ v₂} follows V₂(v₁) = v₂ | 2 | yes | appendToSequence | no |
| 59 | F5 | 55 | from V₁: [0, v₁] → ℕ, V₂ = V₁ ∪ {s(v₁) ↦ v₃}, V₃ = V₂\|≤ v₁ follows V₃ = V₁ | 5 | yes | appendToSequence, limitSequence, sequence | not needed (FTAD_A18h_A18_A19) |
| 60 | F6 | 63 | from V₁ = {0 ↦ v₁}, v₁ = v₂ follows v₂ is a value of V₁ | 3 | no: existence head | EnumerationRelationSet1 | no |
| 61 | F6 | 61 | from V₁: [0, v₁] → ℕ, V₂ = V₁ ∪ {s(v₁) ↦ v₃}, V₁(v₄) = v₅ follows v₅ is a value of V₂ | 5 | no: existence head | appendToSequence, sequence | not needed (FTAD_A18h_A18_A19) |
| 62 | F6 | 64 | from V₁: [0, v₁] → ℕ follows V₁(v₁) is a value of V₁ | 3 | no: existence head | sequence | no |
| 63 | F7 | 65 | from v₁ is prime, V₁ = {0 ↦ v₁} follows all values of V₁ are prime | 3 | yes | EnumerationRelationSet1, prime, primeseq | no |
| 64 | F7 | 66 | from V₂ = V₁ ∪ {v₁ ↦ v₂}, all values of V₂ are prime follows all values of V₁ are prime | 3 | yes | appendToSequence, primeseq | not needed (FTAD_A18h_A18_A19) |
| 65 | F7 | 67 | from all values of V₁ are prime, v₁ is prime, V₂ = V₁ ∪ {v₂ ↦ v₁} follows all values of V₂ are prime | 4 | yes | appendToSequence, prime, primeseq | no |
| 66 | F8 | 68 | from V₁: [0, v₁] → ℕ, v₃ is a value of V₁ follows v₃ ∣ ∏(i=0..v₁) V₁(i) | 4 | yes | fold over ·, preorder over ·, sequence | FTAD_rows2_row10 (FTA1 enables inSequence and size-4 fold beside sequence and preorder with max_values_for_uncomb_def_sets["P(1)"]=4, separates sequence-index slots from preorder via a second disjoint_slot_groups rule, keeps EnumerationRelationSet1 apart from preorder, and extends single-pass IncubatorFTA2 EnumerationRelationSet1.b to i0..i3 for i3 counterexample refutation) |
| 67 | F9 | 69 | from V₁: [0, v₁] → ℕ, all values of V₁ are prime follows 2 ≤ ∏(i=0..v₁) V₁(i) | 4 | yes | fold over ·, primeseq, sequence | not needed (FTAD_A18h_A18_A19) |
| 68 | F10 | 71 | from V₁: [0, v₁] → ℕ, V₂ = V₁ ∪ {s(v₁) ↦ v₃} follows ∏(i=0..v₁) V₁(i) = ∏(i=0..v₁) V₂(i) | 5 | yes | appendToSequence, fold over ·, sequence | not needed (FTAD_A18h_A18_A19) |
| 69 | F10 | 57 | from V₂ = V₁\|≤ v₁ follows ∏(i=0..v₁) V₂(i) = ∏(i=0..v₁) V₁(i) | 3 | yes | fold over ·, limitSequence | no |
| 70 | F13 | 60 | from V₁: [0, v₁] → ℕ, V₁(v₂) = v₃, V₁(v₄) = v₅, v₃ ≠ v₅ follows v₂ ≠ v₄ | 5 | yes | sequence | no |
| 71 | F13 | 54 | from V₁ = [0, v₁], V₂ = [0, v₁] follows V₁ = V₂ | 3 | yes | interval | no |
| 72 | F13 | 72 | from V₁ = {0 ↦ v₁}, V₂ = {0 ↦ v₁} follows V₁ = V₂ | 3 | yes | EnumerationRelationSet1 | no |
| 73 | F13 | 73 | from V₂ = V₁ ∪ {v₁ ↦ v₂}, V₃ = V₁ ∪ {v₁ ↦ v₂} follows V₂ = V₃ | 3 | yes | appendToSequence | no |
| 74 | F13 | 74 | from V₁: [0, v₁] → ℕ, V₁: [0, v₂] → ℕ follows v₁ = v₂ | 3 | yes | sequence | no |
| 75 | F13 | 75 | from V₁: V₂ → ℕ, V₁: V₃ → ℕ follows V₂ = V₃ | 3 | yes | fXY | no |
| 76 | F13 | 76 | from V₁ = [0, v₁], V₁ = [0, v₂] follows v₁ = v₂ | 3 | yes | interval | no |
| 77 | F14 | 77 | from 0 < v₁, V₁: [0, v₁] → ℕ, all values of V₁ are prime follows V₁(v₁) < ∏(i=0..v₁) V₁(i) | 6 | yes | fold over ·, primeseq, sequence | no |
| 78 | G1 | 78 | from gcd(v₃ · v₂ + v₅, v₂) = 1 follows gcd(v₂, v₅) = 1 | 4 | yes | coprime | no |
| 79 | G2 | 81 | from v₄ · v₆ = v₁ · v₇ + 1 follows ∃ Y₁: v₂ · v₆ + v₇ = Y₁ ∧ (v₁ · v₂ + v₄) · v₆ = v₁ · Y₁ + 1 | 5 | no: existence head | bezEq | no |
| 80 | G2 | 80 | from v₁ · v₆ = v₄ · v₇ + 1 follows ∃ Y₁: v₆ + v₂ · v₇ = Y₁ ∧ v₁ · Y₁ = (v₁ · v₂ + v₄) · v₇ + 1 | 5 | no: existence head | bezEq | no |
| 81 | G2 | 79 | from v₁ ∣ v₂, (∃ m, n ∈ ℕ: v₁ · m = v₃ · n ± 1) follows ∃ m, n ∈ ℕ: (v₂ + v₃) · m = v₁ · n ± 1 | 4 | yes | bez1, preorder over · | no |
| 82 | G3 | 87 | from v₁ ∈ ℕ, v₂ ∈ ℕ, gcd(v₁, v₂) = 1 follows ∃ m, n ∈ ℕ: v₁ · m = v₂ · n ± 1 | 4 | yes | bez1, coprime | no |
| 83 | G4 helper | 82 | from v₁ is prime, v₁ ∤ v₂ follows gcd(v₁, v₂) = 1 | 3 | yes | coprime, preorder over ·, prime | no |
| 84 | G4 helper | 86 | v₃ · (v₁ + 1) = v₃ · v₁ + v₃ | 4 | yes | — | no |
| 85 | G4 helper | 85 | from v₅ ∣ v₁ + 1, v₅ ∣ v₃ · v₁ follows v₅ ∣ v₃ | 5 | yes | preorder over · | no |
| 86 | G4 helper | 84 | from v₅ ∣ v₁, v₅ ∣ v₃ · (v₁ + 1) follows v₅ ∣ v₃ | 5 | yes | preorder over · | no |
| 87 | G4 | 83 | from (∃ m, n ∈ ℕ: v₁ · m = v₂ · n ± 1), v₁ ∣ v₂ · v₃ follows v₁ ∣ v₃ | 4 | yes | bez1, preorder over · | no |
| 88 | G4 | 88 | from v₁ is prime, v₁ ∣ v₂ · v₃, v₁ ∤ v₂ follows v₁ ∣ v₃ | 5 | yes | preorder over ·, prime | no |
| 89 | G6 | 89 | from V₁: [0, v₁] → ℕ, all values of V₁ are prime, v₃ is prime, v₃ ∣ ∏(i=0..v₁) V₁(i) follows v₃ is a value of V₁ | 6 | yes | fold over ·, preorder over ·, prime, primeseq, sequence | no |
| 90 | H1 | 90 | from v₁ ∈ ℕ, V₁ = {0 ↦ v₁} follows V₁ is non-increasing | 3 | yes | EnumerationRelationSet1, ordered | no |
| 91 | H2 | 91 | from V₂ = V₁ ∪ {v₁ ↦ v₂}, V₂ is non-increasing follows V₁ is non-increasing | 3 | yes | appendToSequence, ordered | not needed (FTAD_A18h_A18_A19) |
| 92 | H3 | 92 | from V₁: [0, v₁] → ℕ, V₁ is non-increasing, v₃ is a value of V₁ follows V₁(v₁) ≤ v₃ | 5 | yes | ordered, sequence | no |
| 93 | H4 helper | 94 | from V₁: [0, v₁] → ℕ, V₁ is non-increasing, v₃ ≤ V₁(v₁), V₁(v₄) = v₅ ∨ (v₄ = v₆ ∧ v₅ = v₃) follows v₃ ≤ v₅ | 6 | no: compound premise | ordered, sequence | no |
| 94 | H4 | 93 | from V₁: [0, v₁] → ℕ, V₁ is non-increasing, v₄ ≤ V₁(v₁), V₂ = V₁ ∪ {s(v₁) ↦ v₄} follows V₂ is non-increasing | 7 | yes | appendToSequence, ordered, sequence | no |
| 95 | I1 | 95 | from v₁ ∈ ℕ, V₁ ⊆ ℕ, V₁ has no minimum, v₂ ∈ V₁ follows v₂ ≰ v₁ | 5 | yes | hasMinimum, subset | no |
| 96 | I1 | 96 | from V₁ = {d ∈ ℕ: 2 ≤ d ≤ v₁, d ∣ v₁} follows V₁ ⊆ ℕ | 2 | yes | divisorSet, subset | no |
| 97 | I1 | 97 | from 2 ≤ v₁, V₁ = {d ∈ ℕ: 2 ≤ d ≤ v₁, d ∣ v₁} follows V₁ has a minimum | 3 | yes | divisorSet, hasMinimum | no |
| 98 | I3 | 98 | from 2 ≤ v₁, V₁ = {d ∈ ℕ: 2 ≤ d ≤ v₁, d ∣ v₁}, v₂ = min V₁ follows v₂ is prime | 4 | yes | divisorSet, minimum, prime | no |
| 99 | I4 | 99 | from 2 ≤ v₁ follows ∃ primes p₀ ≥ p₁ ≥ … ≥ pₖ: v₁ = ∏(i=0..k) pᵢ | 2 | yes | hasPrimeFactorization | no |
| 100 | I5 helper | 102 | from v₂ = ∏(i=0..v₁) V₁(i) with primes V₁(0) ≥ V₁(1) ≥ … ≥ V₁(v₁), V₂ = {d ∈ ℕ: 2 ≤ d ≤ v₃ · v₂, d ∣ v₃ · v₂}, v₃ = min V₂ follows v₃ ≤ V₁(v₁) | 6 | yes | divisorSet, minimum, primeFactorSeq | no |
| 101 | I5 | 103 | from v₂ = ∏(i=0..v₁) V₁(i) with primes V₁(0) ≥ V₁(1) ≥ … ≥ V₁(v₁), v₂ = ∏(i=0..v₃) V₂(i) with primes V₂(0) ≥ V₂(1) ≥ … ≥ V₂(v₃) follows V₁ = V₂ | 3 | yes | primeFactorSeq | no |

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
