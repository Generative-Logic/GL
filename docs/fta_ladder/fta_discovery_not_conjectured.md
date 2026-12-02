<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# FTA discovery — lemmas not conjectured yet

The lemmas of the [full list](fta_discovery_full_list.md) that FTA1's conjecturer does not produce yet, in the same order, simple to difficult. The first entry is the next discovery step ([playbook](../agentic_swdd/_meta/fta_discovery_playbook.md)). A lemma leaves this list when FTA1's conjecturer produces its row and the counterexample filter keeps it, or when a full run without it still proves I4 and I5; the full list then names the step (`not needed` in the second case). Step, shortlist entry and row are those of the full list.

| Step | Shortlist | Row | Statement |
|---|---|---|---|
| 35 | C5 | 35 | from v₁ ∣ v₂, v₂ ∣ v₃ follows v₁ ∣ v₃ |
| 36 | C7 | 36 | from v₁ ∣ v₂ follows v₁ ∣ v₂ · v₃ |
| 37 | C8 helper | 39 | from v₁ · (v₂ + v₇) = v₁ · v₂ + v₄ follows v₁ · v₇ = v₄ |
| 38 | C8 | 37 | from v₁ ∣ v₂, v₁ ∣ v₂ + v₃ follows v₁ ∣ v₃ |
| 39 | C9 | 40 | from v₁ ∣ v₂, 1 ≤ v₂ follows v₁ ≤ v₂ |
| 40 | C10 | 41 | from v₁ ∣ v₂, 1 ≤ v₂ follows 1 ≤ v₁ |
| 42 | C12 | 43 | from 2 ≤ v₁, 1 ≤ v₁ · v₂ follows v₂ < v₁ · v₂ |
| 43 | D1 | 44 | from v₁ ∈ ℕ, 1 ≤ v₂ follows ∃ y₁ ∈ ℕ: v₁ mod v₂ = y₁ |
| 44 | E3 | 46 | from v₁ is prime, v₂ ∣ v₁, 2 ≤ v₂ follows v₂ = v₁ |
| 45 | E5 | 47 | from v₁ is prime, v₁ ∤ v₂, v₃ ∣ v₁, v₃ ∣ v₂ follows v₃ = 1 |
| 46 | F1 | 48 | from V₁ = {0} follows V₁ = [0, 0] |
| 47 | F1 | 49 | from v₁ ∈ ℕ, V₁ = {0 ↦ v₁} follows V₁: [0, 0] → ℕ |
| 49 | F2 | 50 | from v₁ ∈ ℕ, V₁ = {0 ↦ v₁} follows ∏(i=0..0) V₁(i) = v₁ |
| 51 | F3 | 56 | from V₁: [0, s(v₁)] → ℕ follows ∏(i=0..s(v₁)) V₁(i) = (∏(i=0..v₁) V₁(i)) · V₁(s(v₁)) |
| 52 | F3 | 100 | from V₁: [0, v₁] → ℕ, V₂ = V₁ ∪ {s(v₁) ↦ v₃} follows (∏(i=0..v₁) V₁(i)) · v₃ = ∏(i=0..s(v₁)) V₂(i) |
| 54 | F4 | 58 | from V₁: [0, s(v₁)] → ℕ, V₂ = V₁\|≤ v₁ follows V₁ = V₂ ∪ {s(v₁) ↦ V₁(s(v₁))} |
| 56 | F5 | 52 | from V₁ = [0, v₁], V₂ = V₁ ∪ {s(v₁)} follows V₂ = [0, s(v₁)] |
| 57 | F5 | 53 | from V₁: [0, v₁] → ℕ, v₃ ∈ ℕ, V₂ = V₁ ∪ {s(v₁) ↦ v₃} follows V₂: [0, s(v₁)] → ℕ |
| 58 | F5 | 70 | from V₂ = V₁ ∪ {v₁ ↦ v₂} follows V₂(v₁) = v₂ |
| 60 | F6 | 63 | from V₁ = {0 ↦ v₁}, v₁ = v₂ follows v₂ is a value of V₁ |
| 62 | F6 | 64 | from V₁: [0, v₁] → ℕ follows V₁(v₁) is a value of V₁ |
| 63 | F7 | 65 | from v₁ is prime, V₁ = {0 ↦ v₁} follows all values of V₁ are prime |
| 65 | F7 | 67 | from all values of V₁ are prime, v₁ is prime, V₂ = V₁ ∪ {v₂ ↦ v₁} follows all values of V₂ are prime |
| 66 | F8 | 68 | from V₁: [0, v₁] → ℕ, v₃ is a value of V₁ follows v₃ ∣ ∏(i=0..v₁) V₁(i) |
| 69 | F10 | 57 | from V₂ = V₁\|≤ v₁ follows ∏(i=0..v₁) V₂(i) = ∏(i=0..v₁) V₁(i) |
| 70 | F13 | 60 | from V₁: [0, v₁] → ℕ, V₁(v₂) = v₃, V₁(v₄) = v₅, v₃ ≠ v₅ follows v₂ ≠ v₄ |
| 71 | F13 | 54 | from V₁ = [0, v₁], V₂ = [0, v₁] follows V₁ = V₂ |
| 72 | F13 | 72 | from V₁ = {0 ↦ v₁}, V₂ = {0 ↦ v₁} follows V₁ = V₂ |
| 73 | F13 | 73 | from V₂ = V₁ ∪ {v₁ ↦ v₂}, V₃ = V₁ ∪ {v₁ ↦ v₂} follows V₂ = V₃ |
| 74 | F13 | 74 | from V₁: [0, v₁] → ℕ, V₁: [0, v₂] → ℕ follows v₁ = v₂ |
| 75 | F13 | 75 | from V₁: V₂ → ℕ, V₁: V₃ → ℕ follows V₂ = V₃ |
| 76 | F13 | 76 | from V₁ = [0, v₁], V₁ = [0, v₂] follows v₁ = v₂ |
| 77 | F14 | 77 | from 0 < v₁, V₁: [0, v₁] → ℕ, all values of V₁ are prime follows V₁(v₁) < ∏(i=0..v₁) V₁(i) |
| 78 | G1 | 78 | from gcd(v₃ · v₂ + v₅, v₂) = 1 follows gcd(v₂, v₅) = 1 |
| 79 | G2 | 81 | from v₄ · v₆ = v₁ · v₇ + 1 follows ∃ Y₁: v₂ · v₆ + v₇ = Y₁ ∧ (v₁ · v₂ + v₄) · v₆ = v₁ · Y₁ + 1 |
| 80 | G2 | 80 | from v₁ · v₆ = v₄ · v₇ + 1 follows ∃ Y₁: v₆ + v₂ · v₇ = Y₁ ∧ v₁ · Y₁ = (v₁ · v₂ + v₄) · v₇ + 1 |
| 81 | G2 | 79 | from v₁ ∣ v₂, (∃ m, n ∈ ℕ: v₁ · m = v₃ · n ± 1) follows ∃ m, n ∈ ℕ: (v₂ + v₃) · m = v₁ · n ± 1 |
| 82 | G3 | 87 | from v₁ ∈ ℕ, v₂ ∈ ℕ, gcd(v₁, v₂) = 1 follows ∃ m, n ∈ ℕ: v₁ · m = v₂ · n ± 1 |
| 83 | G4 helper | 82 | from v₁ is prime, v₁ ∤ v₂ follows gcd(v₁, v₂) = 1 |
| 84 | G4 helper | 86 | v₃ · (v₁ + 1) = v₃ · v₁ + v₃ |
| 85 | G4 helper | 85 | from v₅ ∣ v₁ + 1, v₅ ∣ v₃ · v₁ follows v₅ ∣ v₃ |
| 86 | G4 helper | 84 | from v₅ ∣ v₁, v₅ ∣ v₃ · (v₁ + 1) follows v₅ ∣ v₃ |
| 87 | G4 | 83 | from (∃ m, n ∈ ℕ: v₁ · m = v₂ · n ± 1), v₁ ∣ v₂ · v₃ follows v₁ ∣ v₃ |
| 88 | G4 | 88 | from v₁ is prime, v₁ ∣ v₂ · v₃, v₁ ∤ v₂ follows v₁ ∣ v₃ |
| 89 | G6 | 89 | from V₁: [0, v₁] → ℕ, all values of V₁ are prime, v₃ is prime, v₃ ∣ ∏(i=0..v₁) V₁(i) follows v₃ is a value of V₁ |
| 90 | H1 | 90 | from v₁ ∈ ℕ, V₁ = {0 ↦ v₁} follows V₁ is non-increasing |
| 92 | H3 | 92 | from V₁: [0, v₁] → ℕ, V₁ is non-increasing, v₃ is a value of V₁ follows V₁(v₁) ≤ v₃ |
| 93 | H4 helper | 94 | from V₁: [0, v₁] → ℕ, V₁ is non-increasing, v₃ ≤ V₁(v₁), V₁(v₄) = v₅ ∨ (v₄ = v₆ ∧ v₅ = v₃) follows v₃ ≤ v₅ |
| 94 | H4 | 93 | from V₁: [0, v₁] → ℕ, V₁ is non-increasing, v₄ ≤ V₁(v₁), V₂ = V₁ ∪ {s(v₁) ↦ v₄} follows V₂ is non-increasing |
| 95 | I1 | 95 | from v₁ ∈ ℕ, V₁ ⊆ ℕ, V₁ has no minimum, v₂ ∈ V₁ follows v₂ ≰ v₁ |
| 96 | I1 | 96 | from V₁ = {d ∈ ℕ: 2 ≤ d ≤ v₁, d ∣ v₁} follows V₁ ⊆ ℕ |
| 97 | I1 | 97 | from 2 ≤ v₁, V₁ = {d ∈ ℕ: 2 ≤ d ≤ v₁, d ∣ v₁} follows V₁ has a minimum |
| 98 | I3 | 98 | from 2 ≤ v₁, V₁ = {d ∈ ℕ: 2 ≤ d ≤ v₁, d ∣ v₁}, v₂ = min V₁ follows v₂ is prime |
| 99 | I4 | 99 | from 2 ≤ v₁ follows ∃ primes p₀ ≥ p₁ ≥ … ≥ pₖ: v₁ = ∏(i=0..k) pᵢ |
| 100 | I5 helper | 102 | from v₂ = ∏(i=0..v₁) V₁(i) with primes V₁(0) ≥ V₁(1) ≥ … ≥ V₁(v₁), V₂ = {d ∈ ℕ: 2 ≤ d ≤ v₃ · v₂, d ∣ v₃ · v₂}, v₃ = min V₂ follows v₃ ≤ V₁(v₁) |
| 101 | I5 | 103 | from v₂ = ∏(i=0..v₁) V₁(i) with primes V₁(0) ≥ V₁(1) ≥ … ≥ V₁(v₁), v₂ = ∏(i=0..v₃) V₂(i) with primes V₂(0) ≥ V₂(1) ≥ … ≥ V₂(v₃) follows V₁ = V₂ |

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
