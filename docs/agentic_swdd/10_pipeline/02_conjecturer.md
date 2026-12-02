<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Pipeline · Stage 1 — Conjecturer `[DRAFT]`

> **Input:** compiled `CoreExpressionConfig` map (built during `gl_quick.exe` startup; definition compilation is no longer a separate stage), `Config<Tag>.json`.
> **Output:** `files/runs/main/theorems/conjectures.txt` (and auxiliary output files depending on flags).
> **Owner:** `conjecturer.cpp` / `conjecturer.hpp`.
> **Entry:** `Conjecturer::run` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp). Invoked via `gl_quick.exe --conjecture <tag>`.

---

## What this stage does

The full run proves Peano, Gauss, then FTA. The incubator and Gauss batches
generate conjectures and have empty external inputs. Peano generates conjectures
and also receives five supplied lemmas (the successor cancellation, the
zero-product lemma and three divisibility helpers for the FTA incubator), the
`external_conjectures_file` of
`ConfigPeano.json` (`files/runs/main/configs/ConjecturesPeano.txt`, compiled from the
conjectures file `peano.conjectures` of the MPL folder,
[`04_configs.md`](../04_configs.md#runs-mpl-folders-and-the-run-configurator)). FTA
generates conjectures (the FTA discovery campaign opens its counts lemma by
lemma, [playbook](../_meta/fta_discovery_playbook.md)) and also receives the
`external_conjectures_file` configured for the supplied goals. In this experiment these roles are separated: FTA1 generates, and FTA2 reads `fta.conjectures` with generation disabled; both retain the standard automatic commutativity obligations. FTA2's goals are its supplied rows only: a conjecture FTA1 generates and keeps but does not prove stays unproved and is not handed on ([D-679](../40_decisions.md#d-679)).
`run_modes.py` / `_prepare_batch_conjectures` appends the supplied rows to the
generated ones as proof obligations; a batch that disables generation must
supply a nonempty file and gets empty mirror metadata.
Before it writes, `Conjecturer::run` empties the batch's theorems folder except
what `conj::keptByTheoremsFolderCleanup` keeps: the run-cumulative files
`theorems.txt`, its compiled root index `compiled_theorems.txt`,
`compressed_out_theorems.txt` (every theorem a compression of the run removed,
still proved for a later batch's lookup of earlier lemmas,
[D-770](../40_decisions.md#d-770)),
`externally_provided_theorems.txt`, `compressed_external_theorems.txt` and
`vacuous_theorems.txt`, and the earlier batches' kept lists
`conjectures_<tag>.txt` / `filtered_conjectures_<tag>.txt`, which
`run_modes._keep_batch_lists` copies after each generating batch's native run
(the batches sharing a folder name rewrite the plain lists; each batch keeps
its own lists in its subfolder, and the finalization's view joins them,
`run_tree.replay`; [D-676](../40_decisions.md#d-676)). Each
supplied row is one conjecture: split an AND conclusion into separate rows
before loading, as described in the [MPL cookbook](../03b_mpl_cookbook.md).
The proved theorem pool, composed for each batch from the batches before it
(`run_tree.compose_pool`), passes Peano and Gauss results into FTA. The
uncompressed full FTA writer appends every retained result to both the theorem
pool and its compiled root index, preserving their line pairing so graph
pruning retains FTA and its proof dependencies. The
development shortcut runs its batches again in their own subfolders, from the
subfolders the batches before them left, so each receives exactly the input the
full run gave it; it does not use the historical independent external snapshot
as proof fuel. Changed inputs of the batches before the shortcut require a new
full run; the configs and supplied goals of the batches the shortcut runs may
change; connected Lean certification belongs to the full run. See the prover
chapter's [batch subfolders and the shortcut](04_prover.md#batch-subfolders-the-view-and-the-shortcut).

The conjecturer enumerates candidate theorems by combinatorial assembly. Given the compiled expressions + per-batch config, it:

1. For each "number of simple expressions" (`nse`) in `[min_nse, max_nse]`, combines predicates into candidate bodies.
2. Attaches an anchor at the outermost position (`AnchorPeano[...]`, `AnchorGauss[...]`, …).
3. Applies a cascade of structural filters (type-set consistency, complexity limits, tautology detection, operator-placement rules, forbidden patterns).
4. Reshuffles arguments to canonical form.
5. Generates the reverse-direction mirror of each conjecture and folds it into the prove pool (`conjectures.txt`) so it is proved for real — see step 10.
6. Folds in the template addon — for every single-input single-output operator usable in the batch (and only when `=` is usable too), an injectivity-contrapositive stump is coupled to the anchor through the standard machinery and added to the pool. See the [dedicated section](#template-addon--injectivity-contrapositive-stumps) and [D-215](../40_decisions.md#d-215).
7. Outside incubator mode, adds the typed second conjectures: a pool conjecture whose only premise is a negated property of one number `n` also yields the conjecture with `in[n,N]` as first premise and that negated property as last premise; the original stays. See the [dedicated section](#typed-second-conjectures). The conjecturer writes no OR conjectures: the prover builds or theorems in the run from proved rows whose last premise is negated ([`07_or_branching.md`](../20_core_concepts/07_or_branching.md)).
8. Outside incubator mode, drops every conjecture whose positive conclusion is false, at one of its variables, for an object no relation names, while every premise that mentions that variable is true for such an object (a negated `preorder`, for example): nothing says the variable is a number, so the conjecture is false or vacuous, and the counterexample filter, whose facts name numbers only, cannot refute it. Which argument positions of an expression behave so is worked out per argument from the definitions. See [Untyped conclusion variables](#untyped-conclusion-variables).
9. In a batch that declares commutative operators, keeps one conjecture per statement: spellings that differ only by swapped inputs of such an operator, or by contraposition, count once. See [Fold of equal statements](#fold-of-equal-statements).
10. Writes the survivors to `files/runs/main/theorems/conjectures.txt`.

The prover then picks up `conjectures.txt` (via the CE filter, stage 3→4) and tries to prove or refute each entry.

---

## The raw output — what `conjectures.txt` looks like

A representative line, **pre-unification** (sparse anchor binder — see the binder-rule change below; this exact byte form no longer ships):

```text
(>[1,2,3,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(=[2,7])(>[](in[6,1])!(>[8](in[8,1])!(in2[8,7,3])))))
```

Decoded:

- Anchor: `AnchorPeano[1,2,3,4,5,6]` — the 6 Peano slots are pinned to bound-variable indices `1..6`. Slot 1 is `N` (the set), slot 2 is `i0` (zero), slot 3 is `s` (successor), slot 4 is `+`, slot 5 is `*`, slot 6 is `i1` (one).
- Inner quantifier: `>[7]` — a fresh bound variable, index 7.
- Body: `!(=[2,7])` AND `(>[](in[6,1])!(>[8](in[8,1])!(in2[8,7,3])))` — read as "if `6 ∈ 1` (a.k.a. `i1 ∈ N`), then NOT "there exists 8 in 1 such that NOT `in2[8,7,3]`" (a.k.a. "for every 8 ∈ N, `in2[8,7,3]` holds"). Combined: given `i0 ≠ 7` and `i1 ∈ N`, for every natural 8, `s(8) = 7`.

This is a negative conjecture — a claim the prover will try to refute.

**Outer anchor binder — unified rule ([I-4](../30_invariants.md#i-4), [I-11](../30_invariants.md#i-11) inverted, [D-75](../40_decisions.md#d-75)).** The outer `>[...]` binds **every** anchor-atom argument in occurrence order, not only the slots the body references. The pre-unification line above bound `>[1,2,3,6]` (slots 4/5 omitted because the conjecture does not mention `+`/`*`); under the unified rule it binds every anchor slot. Verbatim post-unification line (first row of `files/runs/main/theorems/conjectures.txt`, Gauss batch):

```text
(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])(>[12,13](fold[1,3,4,4,8,2,12,13])(>[](in2[9,12,3])(in3[10,13,11,4])))))
```

The outer `>[1,2,3,4,5,6,7,8]` binds all eight `AnchorGauss` slots in anchor-atom order (= occurrence order, since the anchor is the first premise); the inner `>[9,10,11]` / `>[12,13]` / `>[]` quantifiers are unaffected. The equivalent Peano shape is `(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]…))`. Implemented in the anchor-attach binder of `connectExpressions` / `connectExpressionsInt` (both lanes, gated on `connectToAnchor`); the removable-arg / negation-variant / def-set logic is unchanged — only the emitted binder widens, and `reshuffle`'s `orderByPattern` re-derives the same occurrence order for the reshuffled artefacts.

**Numbered-variable form.** In raw `conjectures.txt`, bound variables are bare integers `1`, `2`, … — no `v1` yet. The renaming from integers to `v1`, `v2`, … happens in `process_proof_graphs.py` after the prover runs. See [I-10](../30_invariants.md#i-10).

**Reshuffled form.** After conjecturer emission, `reshuffled_conjectures.txt` holds the argument-normalised canonical forms. Pre-unification representative line:

```text
(>[1,2,3,4](AnchorPeano[1,2,3,6,7,4])(>[]!(=[2,4])!(>[5](in[5,1])!(in2[5,2,3]))))
```

Pre-unification this bound only the body-referenced slots. Under the unified rule every anchor slot is in the canonical outer `>[...]` in occurrence order; the anchor stays pinned at permutation position 0 so the anchor-atom argument IDs are unchanged — only the binder list widens. Verbatim post-unification line (a compact row of `files/runs/main/theorems/reshuffled_conjectures.txt`, Gauss batch):

```text
(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(>[9](interval[1,4,2,6,9])(in[6,9])))
```

---

## Config switches that shape the output

These live in the top-level `Config<Tag>.json` (not per-expression):

| Field | Default / typical | Effect |
|---|---|---|
| `min_number_simple_expressions` | `2` (Peano/Gauss), `1` (some incubator variants) | When set to `1`, enables a preliminary pass that connects individual expressions directly to the anchor, producing `(>[...](Anchor[...])(single_head))` conjectures. Peano/Gauss default skips this. |
| `max_number_simple_expressions` | `3`–`5` typically | Controls growth — whether combined expressions re-enter `growing_theorems`. When `< 2`, the main combination loop is skipped entirely and only `nse=1` output is produced. |
| `max_values_for_def_sets` | per type, `1`–`3` | The finished chain's open variables in combinable slots that the anchor sets; only the listed types size the anchor table (see [`04_configs.md`](../04_configs.md#parameters-conjecturer-parameters)). |
| `max_values_for_uncomb_def_sets` | per type, `0`–`5` | The chain's fixed (non-combinable) slots, each counted. With the previous row it sizes the anchor table of `createMapAnchor` (see [OPEN-8](#open-questions)). |

And per-expression (inside `"in"`, `"=`", `"in2"`, `"in3"`, …):

| Field | Effect |
|---|---|
| `max_count_per_conjecture` | Cap on copies of this predicate in one conjecture. |
| `allow_negation` | May a premise of this predicate appear as `!(...)`? Default no (Peano's `=` and `inSequence`, FTA's `preorder` say yes). From each *surviving* positive row the conjecturer derives one variant per negatable premise (`generateNegatedPremiseVariants`, premises never negated together). |
| `allow_positive_premise` | May a premise of this predicate stand positive? Default yes. With no (FTA1's `=`), the positive row is still built and gives its negated variant, then `dropBarredPositivePremises` removes every pool conjecture with a positive premise of the predicate, right after the relation rules; conclusions are not affected ([D-709](../40_decisions.md#d-709)). |
| `allow_negated_conclusion` | May the conclusion of this predicate appear as `!(...)`? Default no (FTA's `=` says yes). From each surviving positive row whose conclusion is of this predicate, and from each of its negated-premise variants, the conjecturer derives the negated-conclusion form (`generateNegatedConclusionVariants`, [D-647](../40_decisions.md#d-647)), so a premise and the conclusion are negated together where both switches allow it. A negated conclusion exists only for a predicate the batch admits as a conclusion. Both kinds of variant are built AFTER the filter cascade and then checked against `patterns_to_exclude` at the call site; a pattern with a leading `!` (the run configurator's *Never when negated* slot rule) bars a negated atom only (relation rule 2, [D-705](../40_decisions.md#d-705); [G-62](../50_gotchas.md) retired). |

---

## Code-level flow

The entry is `Conjecturer::run` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp). Pseudo-flow:

1. **Configuration load** — `loadConfiguration(anchorId)` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp). Reads `Config<Tag>.json`, resolves the compiled expression map.
2. **Core-expr-map adapter build** — `buildCoreExprMapAdapter` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp). Imports stage-1 compilation output.
3. **Int encoding** — `buildIntExprConfigs` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp). Converts string-keyed expression maps to int-keyed for the hot-path.
4. **Seed `growing_theorems`** with initial expressions.
5. **For each nse from `min_nse` to `max_nse`:**
 - If `nse == 1` and `min_nse == 1`: run `singleExprAnchorConnection` / `singleExprAnchorConnectionInt` (skips combination-filter subset).
 - Else: for each existing conjecture in `growing_theorems`, combine with each expression via `connectExpressionsInt` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)) and `makeAllConnectionMapsInt` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)). A worker returns only the connections that grow further (`qualifiesAsGrowingTheorem`: fewer simple expressions than `max_number_simple_expressions` and a numeric argument) with their encodings (`GrowingCandidate`); the main loop keeps the first arrival of each as a growing theorem ([D-525](../40_decisions.md#d-525)).
6. **Anchor attachment.** The worker couples each connected chain to the anchor by every connection map that sends its open arguments to type-matching anchor slots the batch's slot rules admit (`createMapAnchor`, `anchorSlotDomainsInt`, `makeAllConnectionMapsInt`, `connectExpressionsInt`; see [Slot rules at the anchor step](#slot-rules-at-the-anchor-step)). A map may leave one argument unmapped when `openPremiseArgumentQualifies` holds; `bindOpenPremiseArgument` then binds it at its premise. See [One open premise argument](#one-open-premise-argument).
7. **Per-combination filter cascade.** Every new candidate passes through:
 - `checkDefSetsInt` / `checkDefSetsPriorInt` — type-set consistency.
 - `checkComplexityLevelInt` / `checkComplexityPerOpInt` — complexity budget.
 - `numbersGoodInt` — bound-variable numbering sanity.
 - `repetitionsExistInt` — de-dup.
 - `prohibitedHeadsGoodInt` / `onlyInHeadGoodInt` — operator-placement rules.
 - `exprGood2Int` — final structural approval.
8. **String-path filters** (for survivors escalated from int-path or directly constructed in string-path):
 - `checkInputVariablesOrder` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)) — input-variable-ordering invariant.
 - `checkInputVariablesTheoremOperatorHead` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)) — operator-head-specific invariant (nse≥2).
 - `evaluateOperatorExprs2` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)) — operator-expression structural check (nse≥2). Its end-operator dichotomy block (≥2 unconsumed operator outputs) demands every relation argument be classifiable from operator/property/anchor membership; a relation argument found in none of those (possible once a relation's count cap admits two relation atoms sharing an argument, e.g. `=` at cap 2) carries no input/output evidence and the candidate is rejected — this replaced a precondition assert whose one-relation-atom-per-conjecture universe assumption the Peano `=` cap raise invalidated. With exactly two end operators (two terms side by side, such as two products sharing a factor), the pairing step asks of every relation between two entries (the leaf inputs of the terms, `findEntryArgs2`) that an entry of the first term is compared with an entry of the second; a relation with an anchor argument — a bound such as `1 ≤ x` on an entry — compares an entry with a constant, not the two terms, and is not judged there ([D-759](../40_decisions.md#d-759); B9, `1 ≤ x, p · x = c, q · x = e, c ≤ e ⇒ p ≤ q`, was refused by this step only). With the anchor attached, the function first asks that the operator atoms form one term structure (`Conjecturer::operatorTermsConnected`): two atoms are joined when they share a node, an input or output argument (variables and constants alike, the operation slot excluded; two arguments a positive equality premise identifies count as one); a conjecture whose terms fall into two groups — `x + y = z`, `u + v = w`, joined only through comparisons of their parts — is refused ([D-760](../40_decisions.md#d-760)). The negated-premise variants built later from a passing row are not judged again.
 - `patternInConjecture` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)) — forbidden-pattern rejection.
 - `controlEquality` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)) — equality-related guards, including [I-8](../30_invariants.md#i-8).
 - `passesInPremiseFilter` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)) — rejects a premise the anchor itself states (`i0 ∈ N`); see the [dedicated section](#passesinpremisefilter).
9. **Reshuffle** — `reshuffle(expr, deep)` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp). See [Reshuffle pipeline](#reshuffle-pipeline) below for the canonicalisation stages on the `rt_conjecturer` / `rt_conjecturer2` branches (flat-walk rename, contiguous-arg renumber, anchor position-0 pin). The worker's first reshuffle — of the connected chain, before the anchor attachment — runs on the integer form, `reshuffleInt`, with byte-identical results ([D-526](../40_decisions.md#d-526)).
10. **Mirror generation** — `createReshuffledMirrored(expr, anchorFirst)` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp) computes the reverse direction (head swapped with the premise sharing its output variable); a mirror whose new premise would carry a variable no other atom of the mirror holds is not built, so an open premise argument never moves into the head. `mergeMirrorConjecturesIntoPool` then folds those mirrors into `conjectures.txt` (de-duplicated), so each reverse direction passes through the CE filter and is **genuinely proved** by the prover. The prover no longer fabricates an unproved `mirrored statement` row (D-112). Additionally, `run` captures each admitted `(source, mirror)` couple at the three pool-admission sites (preliminary pass, main-loop merge, template addon), where both strings are byte-identical to their future `conjectures.txt` lines, and writes the operator-only subset (`consistsOnlyOfOperators` gate, `buildMirrorPairRows`) to `mirror_pairs.txt` — the CE filter's mirror-refutation input ([D-229](../40_decisions.md#d-229)).
11. **Template addon** — `generateTemplateConjectures` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp) routes each qualifying operator's injectivity-contrapositive stump through `singleExprAnchorConnection`; the survivors fold into the result sets before sorting with the preliminary-pass dedup. See the [dedicated section](#template-addon--injectivity-contrapositive-stumps).
12. **Relation rules** — `dropRelationRuleViolations` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), outside incubator mode, right after the mirror merge, so mirrors are judged and the addon rows of steps 13 and 14 are not (`Relation rules: N conjectures removed (a premise the definition settles through an operator atom), M removed (four atoms, more comparisons between two variables than operator atoms)`). See [Relation rules](#relation-rules).
12b. **Settled shapes** — `dropSettledShapes` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), outside incubator mode, right after the relation rules, when the batch declares a unit or a zero of an operator (`operator_units`, `operator_zeros`) (`Settled shapes: N conjectures removed (a conclusion that holds for every number, beside other premises), M removed (a premise that holds for every number), K removed (a conclusion a premise settles through the definition, beside other premises)`). See [Settled shapes](#settled-shapes).
12a. **Premises only when negated** — `dropBarredPositivePremises` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), right after the settled shapes (12b; the code runs 12, 12b, 12a in this order), when an expression of the batch has `allow_positive_premise = false` (`Positive premises: N conjectures removed (a positive premise of an expression that is a premise only when negated)`). The negated variants are in the pool by then; the addon rows of steps 13 and 14 are not judged.
13. **Typed second conjectures** — `qualifiesForTypedSecondConjecture` / `buildTypedSecondConjecture` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), outside incubator mode, over the sorted pool; the new rows, de-duplicated against the pool, join it before the final sort (`Typed addon: N typed second conjectures added to conjectures.txt`).
14. **Typed totality** — `generateTotalityConjectures` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), outside incubator mode, right after the typed second conjectures; the rows, de-duplicated against the pool, join it before the final sort (`Totality addon: N typed totality conjectures added to conjectures.txt`). See [Typed totality of non-symmetric relations](#typed-totality-of-non-symmetric-relations).
15. **Untyped conclusions** — `dropUntypedConclusions` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), outside incubator mode, right after the typed totality (`Untyped conclusions: N conjectures removed`); `mirror_pairs.txt` keeps only pairs whose two rows survive. See [Untyped conclusion variables](#untyped-conclusion-variables).
16. **Fold of equal statements** — `foldEquivalentConjectures` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), in a batch that declares commutative operators, over the final pool (`Fold: N conjectures removed`); `mirror_pairs.txt` then keeps only pairs whose two rows survive. See [Fold of equal statements](#fold-of-equal-statements).
17. **Write output** — `conjectures.txt` (now including the mirror conjectures from step 10), `reshuffled_conjectures.txt` (the canonical forms of the pool before the relation rules; no later step prunes it: FTA1 writes about 57,000 such rows beside its 3,805 conjectures), the archival `reshuffled_mirrored_conjectures.txt` (the same mirror strings, retained for inspection only), and `mirror_pairs.txt` (one `source<TAB>mirror` row per operator-only conjecture whose mirror entered the pool; written unconditionally — empty in incubator mode, where `reformulateOperatorHead` rewrites every pool line after capture and the CE filter is skipped anyway).
18. **Equivalence candidates** — `writeEquivalenceCandidates` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), when the batch's `equivalence_round` is on, outside incubator mode, after the write: the literal classes of the final pool on the fact table and their lemmas go to `equivalence_candidates.txt` and `equivalence_round_conjectures.txt` (`Equivalence candidates: S literal shapes, C classes, L lemmas (E proved by an earlier batch, R for the round)`). The pipeline then proves the lemmas in a round of the batch's prover and merges the pool (`--merge-conjectures <Tag>`). See [Equivalent literals](#equivalent-literals-candidates-round-and-merge).

Two execution lanes exist:

- **Int-path** — functions with `Int` suffix. Hot-path for combinatorial enumeration. Uses `IntConjBuf`, `IntDefSetMap`, `IntConnMap` — integer-encoded forms with no string allocations inside inner loops.
- **String-path** — the older lane. Used for final-stage structural checks where the string form is unavoidable (pattern matching, mirror generation).

Both lanes apply equivalent filters; the int-path is strictly faster. Historically the project had only the string lane; the int lane was added as part of the "100x acceleration" campaign. A second wave of int-story work landed on `rt_conjecturer_session_24042026` (merged): Path B reshuffle permutation loop, thread_local disintegrate cache, and an iterative `disintegrateImplication` walker replacing the `parseExpr`/TreeNode1 tree. The campaign reduced Peano conjecturer wall-time ≈30.5 s → ≈24 s (−20 %) while preserving byte-for-byte output identity on both Peano and Gauss. Full campaign rationale + measurements in [`40_decisions.md#d-20`](../40_decisions.md).

---

## Operator head vs relation head

Expression definitions split into two categories for the conjecturer:

- **Operator.** `output_args` non-empty. Examples: `in2` (output in slot `2`), `in3` (slot `3`), `fold` (slot `8`), counting slots from one. The output variable needs a companion expression to define it. In the `nse ≥ 2` path, the operator-head-validity checks (`checkInputVariablesTheoremOperatorHead`, `evaluateOperatorExprs2`) ensure the output is properly connected.

- **Relation.** `output_args` empty. Examples: `=`, `in`. No output binding; any placement is valid. A relation with one input argument is a **property** (`properties_`), for example `inSequence[N,p,P]` (`p` is a value of `P`).

The `nse = 1` path (`singleExprAnchorConnection`) skips the operator-head checks entirely — because with only one expression besides the anchor, there is nothing to connect the operator's output to. This used to produce malformed conjectures; the current code gates the operator-head checks on `nse ≥ 2`, but only operators with `output_args.size > 0` need this gating and the list is implicit in the config — see [Weaknesses](#weaknesses) below.

---

## Template addon — injectivity-contrapositive stumps

The first case of a template-conjecture technique intended to grow ([D-215](../40_decisions.md#d-215)). The main enumeration can never assemble `op(a)=b and op(c)=d and b!=d implies a!=c` — the 4-atom shape exceeds `=`'s `max_size_expression_finished` cap of 3, and at D-215 time the `=` per-conjecture count cap of 1 also barred any two-`=` chain — so the addon builds it directly and hands it to the standard anchor-coupling machinery. (Peano main has since raised the `=` count cap to 2 for the rung-2.1 cancellation family; the addon remains necessary for this 4-atom shape regardless.)

- **Gate** — `templateQualifyingOperators` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp): operators with exactly one input argument, one output argument, and `max_count_per_conjecture > 0`, emitted only when `=` also has `max_count_per_conjecture > 0` in the batch config (its negated equalities would otherwise cite an expression the batch does not use). No new config fields. Peano main, IncubatorPeano1/2 and FTA qualify with `in2`; every Gauss batch is disabled by its `=` count cap of 0. The addon does not read the batch's forbidden pairs: a batch that keeps `=` and the operator apart still gets the stump.
- **Stump** — `buildTemplateStump`: digit variables, element variables bound inside the stump, one fresh shared variable per remaining operator slot left free. For `in2`: `(>[1,2](in2[1,2,5])(>[3,4](in2[3,4,5])(>[]!(=[2,4])!(=[1,3]))))`. Because the stump binds `1..4` itself, `findArgMap` returns only the operator slot (`5`, type `P(x(1)(1))`), which is exactly what the coupling enumeration needs.
- **Coupling** — `generateTemplateConjectures` passes the stump to `singleExprAnchorConnection`, the same string-path worker the `nse = 1` preliminary pass uses: every coupling of the free slots to type-matching anchor slots via `makeAllConnectionMaps` / `connectExpressions`, the standard filter tail, reshuffle, and the mirror lane (which stays empty — the head `!(=[..])` is not an operator). The **string** path is mandatory: `encodeExpr` parses only positive leaf chains and cannot represent `!(` premises, so the stump must never reach the int lane.
- **Fold-in** — `run` inserts the survivors into the result sets immediately before sorting with the preliminary-pass dedup (`exprGood` + `controlSet`), and prints `Template addon: N conjectures`. Peano emission after coupling (`5 → 3`, the successor slot):

```text
(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9,10](in2[9,10,3])(>[]!(=[8,10])!(=[7,9])))))
```

Motivation: rung 2's reverse interval clause needs a *derived* variable-level negated equality (`q!=0`) for its second predecessor split; the contrapositive of successor injectivity, proved in Peano main, propagates to later batches as an external and supplies it.

---

## One open premise argument

The anchor step maps every open argument of a connected chain to an anchor slot of its type. One argument may stay unmapped instead ([D-626](../40_decisions.md#d-626)) when `openPremiseArgumentQualifies` holds: its definition set is `(1)`; it occurs in exactly one atom of the chain; that atom is a premise, not the head; the atom is an operator (input and output arguments, Peano's `in2` and `in3`); and the argument is an input of that operator, never its output: an open output only states that the inputs are numbers ([D-659](../40_decisions.md#d-659)). In a batch that declares commutative operators, the operator atom must also have two inputs, one output and an operation argument the anchor step maps onto a declared operator, so the open input can trade places with the other input and the fold below merges the two spellings; an open `in2` input is then rejected, since `inSequence` states it without an open variable. At this step every atom is positive, and operators carry no `allow_negation`, so the premise stays positive in every variant. `bindOpenPremiseArgument` adds the argument to the bound variables of its premise, in the atom's first-mention order, and the candidate runs the ordinary filter tail. The argument is one of the chain's open combinable variables before the anchor step, so `max_values_for_def_sets` counts it. A mirror that would make its premise the head is dropped (`createReshuffledMirrored`), so the head never carries an open variable.

Peano example (`in` count 0): `∀x: x + y = 0 ⇒ y = 0` with `y` the anchor's zero bound at its premise reads `(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in3[7,8,2,4])(=[2,8])))` — `7` is open, bound where `in3` introduces it. This replaces the typing premise `in[x,N]` the conjecturer needed to neutralize such a variable.

## Slot rules at the anchor step

The run configurator's slot rules say which anchor arguments a slot of an MPL may take ("never", "only") and which slots hold the same object in every atom of the MPL ("same in every atom"). They compile to exclusion patterns that check every finished conjecture, and, beside them, to the compiled config keys `slot_values` and `uniform_slots` ([`04_configs.md`](../04_configs.md#top-level-schema)) ([D-755](../40_decisions.md#d-755)).

The anchor step is where a chain's open arguments receive anchor values, so it applies the rules there:

- `anchorSlotDomainsInt` gives every open argument of the chain the anchor arguments of its definition set that every slot holding it admits, and lets it stay a variable only when its definition set is `(1)` and no slot holding it is under an "only" rule. A chain with a bound variable in an "only" slot, or with an argument that can neither take an admissible value nor stay open, yields no candidate.
- `makeAllConnectionMapsInt` (anchor step, with these domains) drops every per-type block entry that assigns a barred value or leaves an argument open where it may not stay open, before it forms the cartesian product. The surviving maps keep the order of the unrestricted enumeration.
- `uniformSlotsAgreeInt` refuses a map that puts two atoms of a uniform slot on different objects.
- A candidate whose anchor map makes two atoms equal (two copies of a fixed slot mapped to one anchor argument: a premise twice, a premise and its negation, the conclusion equal to a premise) is dropped right after the anchor connection (`repetitionsExistInt`); the main loop's `exprGood` dropped it and its variants anyway.

Every candidate these steps drop was refused before by an exclusion pattern compiled from the same rule (or by `exprGood`), without side effects, and the survivors reach the main loop in the same order: the output does not change. Before, the anchor step built every assignment and decoded each that left at most one argument open to text for `checkInputVariablesOrder` and the patterns; on FTA1 opened for B9 (five atoms) about 24,000 maps per chain were built and 99.99 percent of the decoded candidates refused there, 96 percent of the pattern refusals by the `in3` rule "slots 1 to 3 never 0, 1, 2" (`ledger/ftad_b8_b9_conj_ledger.md`).

## Fold of equal statements

A batch may declare commutative operators: the conjecturer parameter `commutative_operators` names anchor arguments (FTA: `+`, `*`; run page *Symmetry → Commutative operators*) ([D-659](../40_decisions.md#d-659)). `resolveCommutativeOperators` turns the names into anchor positions. Three things follow:

1. **The laws are supplied and checked.** The run compile appends each law `(>[1..n](Anchor[1..n])(>[a,b,c](in3[a,b,c,op])(in3[b,a,c,op])))` to the `Conjectures<Tag>.txt` of the first batch of the run that declares the operator under that anchor; a later batch with the same anchor holds it as that batch's theorem ([`configurator/compiler.py`](../../../python/configurator/compiler.py), `batch_laws`, `run_laws`, [D-735](../40_decisions.md#d-735); [`commutative_laws.py`](../../../python/commutative_laws.py), `commutative_laws`). After the batch, `run_modes._run_batch` and `run_modes.shortcut_run` assert that every law is in the batch's `theorems.txt` (a law of an earlier batch is there when the batches share their theorems folder) or, removed by the compressor as derivable from the kept theorems, in `compressed_out_theorems.txt` (`commutative_laws.assert_laws_proved`, [I-369](../30_invariants.md#i-369)): the fold rests only on laws the batch proved. A supplied conjecture that restates a theorem the batch loaded as proved from an earlier batch, a law included, is not proved again: it opens no goal block, and the loaded line stays ([D-809](../40_decisions.md#d-809)).
2. **One conjecture per statement.** `foldEquivalentConjectures` groups the final pool by `equivalenceKey` and keeps the smallest text of each group. The key of a chain of atoms under the anchor is its smallest spelling over every premise order and every input order of the `in3` atoms over a declared operator, with the non-anchor variables renamed in first-occurrence order. A conjecture whose last premise is negated and whose head is not has its contrapositive (that premise's atom as head, the negated head as last premise) as one more spelling; one proved direction licenses the or theorem (`OrTheoremBuilder::constructOrTheoremsFromPairs`). A conjecture that is not such a chain keeps itself as key.
3. **Open premise arguments** follow the stricter rule of the previous section.

The open-output ban applies in every batch; the input condition and the fold only where operators are declared. FTA example (run `ftad_a9_full_02`, before the fold): A9 came in two spellings, `a + c = d, b + c = e, a ≤ b ⇒ d ≤ e` and `c + a = d, c + b = e, a ≤ b ⇒ d ≤ e`; the 296 new survivors were 101 statements under the input swaps and the open-output ban, 76 with contraposition.

## Equivalent literals: candidates, round and merge

A batch whose conjecturer parameter `equivalence_round` is on (run page *Symmetry → Merge equivalent literals*; run main: FTA1) proves the equivalences of its own literals in a round of its prover and keeps one conjecture per statement up to them ([D-763](../40_decisions.md#d-763), [I-390](../30_invariants.md#i-390)). FTA1 writes, for example, both `a + b = c, ¬(0 = b) ⇒ a < c` and `a + b = c, 1 ≤ b ⇒ a < c`: two spellings of one statement on the numbers.

**Candidates** (`writeEquivalenceCandidates`, step 18 above). Every premise and conclusion of the final pool's chains of atoms has a shape: its text with the anchor arguments kept and its variables renamed `x0`, `x1`,... (`literalShape`). The addon rows (typed second conjectures, typed totality, trichotomy and asymmetry; recorded where `run` adds them) take no part: their negated literals are their content. A shape whose variables all stand at slots of definition set `(1)` (`numberShape`) gets a truth table on the batch's fact table (`readFactTable`: the counterexample filter's `simple_facts_<anchor>_<n>.txt` files, `gl::simpleFactsFilesIn`; `parseFactTable` writes every number as its value, so `i4` and `j4` are both 4): one cell per assignment of 0 to the bound to its variables, `T`, `F`, or `?` where the table has no row (an `in3` atom whose result lies beyond the bound) (`truthTable`). A shape with only one known value never takes part: `x ∈ ℕ`, `0 ≤ x` and `1 ∣ x` hold for every number, and merging them would make C1, `x ∈ ℕ ⇒ 1 ∣ x`, the empty `x ∈ ℕ ⇒ x ∈ ℕ`. Two shapes with the same number of variables are linked when one correspondence of their variables makes their tables equal; a class is a connected group (`literalClasses`). Its representative is the positive shape first, then the one with fewer numbers of the anchor (`numberConstantCount`), then an equality, then the smaller text. For each other member the round gets two lemma rows, representative ⇒ member and member ⇒ representative (`lemmaRow`), with a typing premise `x ∈ ℕ` first for every variable the premise does not show to be a number (`numberTypedVariables`): a negated literal is true for an object no relation names (see [Untyped conclusion variables](#untyped-conclusion-variables)), so `¬(0 = x) ⇒ 1 ≤ x` is false and `x ∈ ℕ, ¬(0 = x) ⇒ 1 ≤ x` is the lemma. A lemma an earlier batch proved is marked `earlier` and not proved again (`earlierTheoremKeys`, `onBatchAnchor`, reading `theorems.txt` and `compressed_out_theorems.txt`, so a lemma an earlier batch proved and compressed out counts): a theorem of the batch's own anchor, or of an anchor that a proved connection row maps slot by slot onto the batch's (`(>[1,…,n](AnchorB[1,…,n])(AnchorE[1,…,k]))`), written over the batch's anchor slot by slot. An anchor that merely has fewer slots does not count: a run may hold unrelated theories, whose connection conjecture fails. In run main nothing is marked: FTA1 itself proves its connections to Peano and Gauss, so their theorems serve the round through the appended connections instead. `equivalence_candidates.txt` lists the addon rows and the members with their correspondence and lemmas; `equivalence_round_conjectures.txt` the lemmas for the round.

**The round** (`run_modes._equivalence_round`). The pipeline appends the anchor connections to earlier batches to the round's list and runs the batch's prover on it (`gl_quick.exe <Tag> --conjectures-file <list> --equivalence-round`, [`04_prover.md`](04_prover.md#the-equivalence-round)): the full machinery, counterexample filter and induction included, without the supplied conjectures and without compression. Its proved rows are saved to `theorems.txt` as an uncompressed batch saves them, so the batch's main run loads them as earlier theorems (the conjecture filter's pass-1 rules among them); the or construction joins a proved row and its head switch into one or theorem, whose parents leave the file (in run main `x ∈ ℕ, ¬(0 = x) ⇒ 1 ≤ x` and its head switch become one or theorem). `equivalence_round_theorems.txt` lists the proved rows before the or construction, the parents included. Then the registry migration and the shared-registry merge follow, as after a main run. A batch whose list holds no lemma skips the prover and writes the theorems file empty.

**The merge** (`gl_quick.exe --merge-conjectures <Tag>`, `Conjecturer::mergeEquivalentConjectures`), before the supplied conjectures join the list, so a supplied row is never merged. A member whose two lemmas are proved, by an earlier batch or by a round row with the lemma's `equivalenceKey` (its head-switched spelling counts), is a merge rule (`provedMergeRules`). Each chain of atoms has its spellings: as written and, for a negated last premise and a positive conclusion, its contrapositive. In a spelling, a literal whose variables its premises show to be numbers becomes its class's representative (`mapLiteral`) and a premise the mapping repeats is kept once. The mapped form is the spelling's statement only while its own premises still show every variable a rule bound to be a number: then the rules' lemmas apply in both directions and the spelling and its mapped form imply each other. The spelling's key is the `smallestSpelling` of the mapped form then, of the spelling as written otherwise (`mergeSpellings`): a representative that shows fewer numbers than its member, as `x = y` does for `0 + x = y`, would otherwise let `s(c) = d, 0 + a = b ⇒ a ≤ d` stand for `c + 1 = d, a = b ⇒ a ≤ d`, which it does not imply, a and b being no numbers there. Rows that share a key state the same, every key being a spelling equivalent to its row; the union over all keys forms the groups (a single smallest key per row would part `a + b = c, ¬b ≤ a ⇒ ¬(0 = c)` from its twin with the contrapositive). Each group keeps the row with the fewest premises, then the most literals already in representative spelling, then the smallest text; the others drop as `twin` (`mergeEquivalentRows`). A row whose mapped conclusion equals a mapped premise drops as `lemma`: the round's lemma states it (`a + b = c, c ≰ b ⇒ b < c`). No row is rewritten: a kept row is a row the conjecturer wrote and every one of its filters passed. Addon rows and rows that are no chain of atoms take no part. `conjectures.txt` and `mirror_pairs.txt` are rewritten; every dropped row writes `[CONJ-MERGE] batch=<tag> reason=<twin kept=<row> | lemma class=<representative>|<member>> <row>` to the run diagnostics log, and the run log gets one line per member (forward and backward proved or not) and the counts.

**Bridges** ([D-770](../40_decisions.md#d-770), [I-391](../30_invariants.md#i-391)). Every lemma direction of a member that is no merge rule and that neither the round nor an earlier batch proved is handed to the batch's main run as a bridge (`bridgeRows`): the pool row with its `equivalenceKey` when there is one (its contrapositive spelling counts), otherwise the lemma row, appended to `conjectures.txt`. `equivalence_bridges.txt` lists them and `equivalence_added_bridges.txt` the appended ones (each empty when there is none), each with a `[CONJ-BRIDGE] batch=<tag> bridge <conjectured | added> <row>` line; the run log gets `Equivalence bridges: N for the main run (A added only as bridges, K already conjectures).` A lemma added only as a bridge is no goal of the batch: the main run proves it without broadcast, for the merge alone, and so its head-switched mirror ([`03_ce_filter.md`](03_ce_filter.md#protected-conjectures-bridges)); a bridge that is also a conjecture is proved and broadcast as usual. The main run protects them until their proof ([`03_ce_filter.md`](03_ce_filter.md#protected-conjectures-bridges)) and merges again after every burst whose proofs complete a class (`mergeRuleMembers` names the rules, `sessionMerge` the rows to retire; both through `run_modes::equivalenceMergeSteps` and `Prover::runIntermittentEquivalenceMerge`): when a rule is new, the open conjectures, neither protected nor supplied, that need it to share a key with another row form groups as above (a row the merge cannot read, such as one with a compiled name, takes no part); a group with a proved member retires whole, citing it; otherwise its kept row stays and the others retire; a row stating the new rule's lemma retires as `lemma`. Rows retire between bursts (`TheoremPublisher::retireUselessConjecture`), not from the files. In run main the round leaves `x ∈ ℕ, y ∈ ℕ, ¬(y ≤ x) ⇒ x < y` to FTA1's main run, which proves totality.

## Typed second conjectures

A conjecture whose only premise is a negated property of one number, such as `¬inSequence(n) ⇒ n = 0`, also yields a typed form with `in[n,N]` first and the negated property last ([D-625](../40_decisions.md#d-625)):

```text
(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(inSequence[1,7,3])(=[2,7])))
(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(>[]!(inSequence[1,7,3])(=[2,7]))))
```

`qualifiesForTypedSecondConjecture` requires the anchor plus exactly one premise; the premise negated; its expression a property (`properties_`) whose definition is an existence or an implication (`full_mpl` begins `!(>[` or `(>[`); and exactly one non-anchor argument `n`. `buildTypedSecondConjecture` binds `n` at `in[n,N]`, `N` being the anchor's one `P(1)` slot. The original stays in the pool: when the property's definition already contains `in[n,N]`, the original can be the provable one. The typed form is the one the prover's head switch turns into an or theorem: `headSwitchOne`, after moving the negated premises behind the others, swaps the last premise, when negated and binding nothing, with the negated head, so the proved typed row `n ∈ N, ¬inSequence(n) ⇒ n = 0` yields `or1` (`n = 0 ∨ inSequence(n)`) and its twin `n ∈ N, n ≠ 0 ⇒ inSequence(n)` ([`07_or_branching.md`](../20_core_concepts/07_or_branching.md)).

Peano uses `inSequence` with count 1, negatable, never a conclusion and at most 2 atoms while building and when finished, so its main enumeration produces `¬inSequence(n) ⇒ n = 0` from the positive chain `inSequence(n) ⇒ n = 0` and the typed addon types it; the addon runs after the size caps, so the 3-atom typed form is not capped. The untyped original then leaves the pool through the next step: its conclusion names `n`, which only the negated existence mentions.

## Typed totality of non-symmetric relations

The core search writes no `in[x,N]` premise, so it never states that a relation is total. For every relation of the batch (two inputs, no output) whose config states `symmetric: false`, the totality addon formulates the typed totality `a ∈ N, b ∈ N, ¬R(a, b) ⇒ R(b, a)` ([D-677](../40_decisions.md#d-677)). FTA1, `preorder` over `+` (discovery step A15):

```text
(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in[10,1])(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))
```

`totalityQualifyingRelations` names the relations: every relation stating `symmetric: false`, and no other condition — the batch's count, negation, head, combination and slot rules for the relation do not apply. A non-symmetric relation compares two numbers (asserted). `generateTotalityConjectures` fills the relation's other slots with every anchor argument of the slot's type, in odometer order over the slots, numbers `a` and `b` after the anchor's arguments and binds both at `in[x,N]`, `N` being the anchor's one `P(1)` slot. The conjecturer reads `symmetric` from the batch config (`ExpressionDescription::symmetric`; every relation states it, asserted at load).

**Trichotomy of a strict relation** ([D-682](../40_decisions.md#d-682)). `isStrictPartOfRelation` names a relation R whose definition is an AND of two parts: a positive, explicit usage of another relation stating `symmetric: false` over R's two inputs, and the negated equality of R's two inputs (parts and arguments in either order; a definition that writes the other relation's body out does not count). Such an R never relates a number to itself, so its plain totality fails at `a = b`; the addon keeps the plain row and writes right after it, per filling, the trichotomy `a ∈ N, b ∈ N, ¬R(a, b), a ≠ b ⇒ R(b, a)`. FTA's `strictOrder[N,+,n,m]` is `(preorder[N,+,n,m])` and `!(=[n,m])`; its trichotomy over `+` is discovery step A16.

**Asymmetry of a strict relation** ([D-692](../40_decisions.md#d-692)). Right after a strict relation's trichotomy, per filling, the addon writes its asymmetry `R(a, b) ⇒ ¬R(b, a)`: `(>[anchor](Anchor)(>[a,b](R[..a..b..])!(R[..b..a..])))`. The relation's own atom binds both numbers, so the row has no `in[x,N]` premise. The core search cannot write it in FTA1 without opening `strictOrder` to two atoms and a negated conclusion (measured in discovery step A22: 503 more generated rows). `strictOrder`'s asymmetry over `+` is discovery step A22.

On run `main` the addon reaches the generating batches outside the incubators: Peano and Gauss (`preorder` over `+` and over `*`) and FTA1 (`preorder` and `strictOrder`, each over `+` and over `*`, and `strictOrder`'s trichotomy and asymmetry over both: 8 rows); FTA2 receives only supplied conjectures and runs no conjecturer. Only the totality of `preorder` over `+`, the trichotomy of `strictOrder` over `+` and the asymmetry of `strictOrder` over both are true; divisibility (`preorder` over `*`) is not total (2 and 3), the totality of `strictOrder` fails at `a = b`, and its trichotomy over `*` fails at 2 and 3. The counterexample filter and the prover decide, as for every conjecture.

## Untyped conclusion variables

The counterexample filter's facts name numbers only, so it keeps a conjecture that is true of every number even when nothing in the conjecture makes a variable a number ([D-667](../40_decisions.md#d-667)).

**Per argument, from the definitions.** At construction `computeUnrelatedArguments` works out, for every expression of the batch and every argument position, whether the expression is false, true, or neither when that argument is an object no relation names (`UnrelatedObjectArguments`, `analyzeUnrelatedArguments`). An atomic expression (its definition is the bare atom: `=`, `in`, `in2`, `in3`) is false for such an object in every argument. A defined expression is analysed from its body (`unrelatedVariables` over `ce::parseExpr`), after every expression the body names: a positive atom contributes the arguments its expression marks; a conjunction is false when a part is and true when both are; an implication `P → Q` is false when `P` is true and `Q` false, true when `P` is false or `Q` true; a quantifier removes its bound variables; a negation swaps false and true. The analysis trusts the definition sets (a bound number variable ranges over numbers; a set, relation or function argument holds numbers). Results on the FTA folder: `preorder`, `strictOrder`, `inSequence`, `quotient`, `remainder` are false for such an object in every argument; `fold[N,s,+,op,f,n,m,p]` in `N`, `n`, `m`, `p` but not in its function `f`, which the body mentions only in premises of implications; `prime` in `N`, `+`, `i2`, `p`; `coprime`, `subset`, `ordered`, `empty` are true for such an object in their element or set arguments (vacuous universals).

**The judgement.** `conclusionNamesUntypedVariable` judges a chain of atoms under the anchor with a positive conclusion. A conclusion variable (not an anchor argument) at a position where the conclusion is false for an unrelated object is untyped when every premise that mentions it is true for such an object there: a negated premise whose expression is false at that position, or a positive premise whose expression is true there. Such an object then satisfies every premise that mentions it and fails the conclusion: the conjecture is false, or vacuous when its other premises cannot hold together, and the prover cannot prove it. `dropUntypedConclusions` removes those conjectures from the pool.

Not judged: a negated conclusion (an object no relation names is unequal to every number, `¬(c ≤ b) ⇒ c ≠ a` can hold); a conclusion position that is not false for an unrelated object (`coprime` holds vacuously of such an object, so the supplied G4 helper `p prime, p ∤ n ⇒ coprime(p, n)` is a true theorem); a conjecture with a premise that is not an atom or a negated atom. A negated premise at a position its expression is not false for (the negation of `coprime`, of `fold` at `f`) says something about the variable and keeps the conjecture. For the generator's conjectures (at most one negated premise, every variable of a relation in two atoms) a conjecture and its contrapositive spelling get the same verdict, so the fold below does not depend on it.

FTA examples (run `ftad_a12_full_01`, before the rule): `s(a) = b, ¬(b ≤ c) ⇒ c ≤ a` and `s(a) = b, ¬(c ≤ b) ⇒ a ≤ c` passed the filter and were not proved; with `c ∈ ℕ` as a premise each is a different, provable conjecture, which the configuration admits or refuses through its `in` count and pairs. The typed second conjectures run first, so the typed form of `¬inSequence(n) ⇒ n = 0` stays.

---

## Relation rules

Three rules the maintainer approved for FTA discovery step 28 ([D-705](../40_decisions.md#d-705)); each is generic over the definitions.

**Rule 1: a premise the definition settles.** At construction `computeDefinitionWitnesses` finds every relation whose definition says that some typed bound names make one membership atom with an output true: a negated implication whose premises type the bound names over a parameter (`in[w,P]`) and whose head is one negated atom of a bare membership expression with an output (`in2`, `in3`) that names every bound name and has a parameter in its function slot (`DefinitionWitness`). On FTA these are `preorder[N,+,n,m]:=!(>[p](in[p,N])!(in3[n,p,m,+]))` and `inSequence[N,p,P]:=!(>[i](in[i,N])!(in2[i,p,P]))`. `premiseSettledByDefinition` then calls a premise of such a relation, positive or negated, settled when a positive premise atom of the same conjecture is its witness atom with the premise's arguments for the parameters and any values for the bound names (inputs exchanged over a declared commutative operator, `commutativeInputSlots`), the premise gives an anchor argument to the function slot, and it gives the anchor's number set (its one `P(1)` argument, `anchorNumberSet_`) to every typing set. The anchor defines its functions over that set (`NaturalNumbers`, `identity`), so the bound values meet the typings: beside `a + p = c` the premise `a ≤ c` is redundant and `¬(a ≤ c)` contradicts it; `a · p = c` settles `a | c` the same way. Not settled: the conclusion (`a + b = c ⇒ a ≤ c` is a lemma), other arguments (`c ≤ a`), a negated operator atom, another function, and `inSequence[N,p,P]` beside `P(i) = p` for a sequence variable `P`, since nothing puts `i` in `N`.

**Rule 2: a negated constant bound.** The run configurator's slot-rule row *Never when negated* (`never_negated` in the run file) compiles to an exclusion pattern with a leading `!` (`filters.py::compile_negated_slot_rules`), which matches the negated atom only. The negated-premise and negated-conclusion variants are built after the filter cascade; the variant loop of `singleThreadCalculationInt` checks each of them against `patterns_to_exclude` too ([G-62](../50_gotchas.md) retired). FTA1 bars `¬(0 ≤ x)`, `¬(1 ≤ x)` and `¬(2 ≤ x)` this way: `preorder`, slot `n`, never 0, 1, 2 when negated. The slot rule does not tell the orders apart: over `·` it would bar `¬(0 | x)`, `¬(1 | x)` and `¬(2 | x)` too; FTA1 only admits `preorder` over `+`.

**Rule 3: comparisons between two variables.** `comparisonsOutnumberOperators` judges a conjecture with exactly four atoms besides the anchor (premises and conclusion, either sign). It counts the comparisons between two variables (atoms of a relation with two inputs, no output and `symmetric: false` whose two inputs are not anchor arguments) and the operator atoms (atoms of an expression with an output argument) and drops the conjecture when the comparisons are more. A comparison relates terms that operators build; more comparisons than operators only chain free variables by order. Rule 3 is a heuristic, not a soundness argument.

Rules 1 and 3 judge chains of atoms and negated atoms under the anchor (`chainOfAtoms`); any other conjecture is kept.

## Settled shapes

Three shapes of conjectures that say nothing a smaller conjecture does not say ([D-764](../40_decisions.md#d-764)). They act in a batch that declares the unit or the zero of an operator (`operator_units`, `operator_zeros`, entries `op=c`; FTA1: `+=i0`, `*=i1` and `*=i0`); `resolveOperatorConstants` resolves the entries to anchor positions at construction.

- **An atom that holds for every number.** `holdsForEveryNumber` takes a relation whose `DefinitionWitness` (rule 1) is an operator atom with two inputs and one output, the witness in one input: `R(n,m)` holds when `n op p = m` for some number `p` (`preorder` over `+` is ≤, over `*` is ∣). With the operator's unit `e` and zero `z` such an atom holds for every number when `n` is `e`, when `n` and `m` are one argument, or when `m` is `z`: `1 ∣ x`, `0 ≤ x`, `x ∣ x`, `x ≤ x`, `x ∣ 0`. The typing conditions are rule 1's.
- **Universal conclusion.** A positive conclusion that holds for every number, beside any premise other than a typing `in[x,S]` over the anchor's number set: the conclusion follows from the typing alone (`a · b = c, 1 ≤ d ⇒ 1 ∣ d`; `d ∈ ℕ ⇒ 1 ∣ d` stays).
- **Universal premise.** A premise of either sign that holds for every number: a positive one can be dropped (`a + b = c, 1 ∣ c ⇒ a ≤ c`), a negated one never holds and makes the conjecture vacuous.
- **Witnessed conclusion.** A positive conclusion that a premise settles through the definition (`settlingPremise`, rule 1's test asked of the conclusion), beside a further premise other than a typing: the settling premise alone gives the conclusion (`a · b = c, b ≤ a ⇒ a ∣ c`; `a · b = c ⇒ a ∣ c` stays).

`settledShape` returns the first shape in this order; `dropSettledShapes` removes the conjectures of any shape and counts each. Like the relation rules they judge chains of atoms under the anchor and run after the mirror merge, before the addon rows.

---

## Filter cascade — details

### `checkDefSets` / `checkDefSetsInt`

Counts distinct argument variables per definition-set type, separately for combinable and uncombinable arguments, and checks the corresponding configuration budgets. Type compatibility when joining arguments is checked by the connection routines.

*Seen:* [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp) (string) and [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp) (int).

### `checkInputVariablesOrder`

Enforces that bound variables appear left-to-right in input-argument positions across the expression. Used to reduce the permutation surface — otherwise trivially-rearranged variants would all pass filtering.

*Seen:* [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp).

### `countArgumentsFilter`

Checks repetitions separately within each atom, considering only slots whose configured definition set is `(1)`. This is a type test, not `findDigitArgs`: numeric anchor constants and produced outputs are included in ordinary mode. Set and operation parameters may repeat, so the same anchor addition can fill both operation slots of `fold[N,s,+,+,f,n,m,p]`. Incubator mode retains repeated digit values for ground arithmetic; equality still rejects identical operands in both modes. This filter does not implement `max_number_args_expr`, which is the worker's pre-anchor combinable-argument budget.

### `controlEquality`

Rejects identical equality operands through `countArgumentsFilter` in each inspected atom, including the trivial heads prohibited by [I-8](../30_invariants.md#i-8). The distinct-operand orientation check below is separate from digit-slot repetition.

**Canonicalisation rule.** Rejects descending-ordered equality `(=[a, b])` with `std::stoi(a) > std::stoi(b)` — `=` is symmetric, so keeping only the ascending form eliminates redundant mirror-conjectures at every `nse`. The pair-combination enumeration in `connectExpressionsInt` produces both orderings; dropping the descending one is lossless at conjecture-set level because the ascending sibling is always reached. The cancellation theorem's head shape `=[i0, b]` (e.g. `=[2, 8]` — anchor-slot value first, bound-var second, ascending) survives as the canonical form; its symmetric duplicate `=[8, 2]` is correctly rejected.

**History.** Between [D-21](../40_decisions.md#d-21) (2026-04-24) and [D-23](../40_decisions.md#d-23) (2026-04-28), the function carried an `nse <= 3` exception that admitted descending forms too. The exception was authored when the post-anchor-pinning enumeration was thought to land bound-var IDs in arg-1 (descending) without producing the ascending mirror. Empirical inspection at D-23 time showed the ascending mirror IS produced independently, so the exception was reverted. See D-23 for the trade-off check.

*Seen:* [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp).

### `patternInConjecture`

Rejects candidates matching known-unproductive patterns. This is the easy-to-extend hook for "this shape has never produced a theorem, don't bother". It screens the negated-premise and negated-conclusion variants too; a pattern with a leading `!` matches a negated atom only ([Relation rules](#relation-rules), rule 2).

*Seen:* [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp).

### `prohibitedHeadsGood`

Rejects candidates whose head is on an ad-hoc block list. Configurable per batch.

*Seen:* [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp).

### `passesComplexityFinished`

(Named `passesComplexityAfterExistence` until 2026-11-11, after the existence step that D-624 retired; its companion `passesMaxSizeFinished` was `passesMaxSizeAfterExistence`.)

Per-def-set cap on post-anchor chain length when a chain arg is pinned to an anchor slot of that type. Defined in `parameters.max_complexity_if_anchor_parameter_connected_finished` per config — a 2-tuple `[complexity_cap, arity_sum_cap]` per def-set type (with legacy single-int values auto-promoted to `[int, 100]` by the loader). Peano's setting: `(1) → [2, 8]`, `P(x(1)(x(1)(1))) → [10, 100]`, others `[10, 100]` (arity dimension off, complexity cap effectively off).

**Rejection criterion (post-D-23).** A conjecture is rejected when, for some capped type T, **all three** of the following hold:

1. `complexityLevel > complexity_cap_T`
2. `arity_sum > arity_sum_cap_T` (sum of arities across non-anchor leaves)
3. some anchor slot of type T has its value present in non-anchor leaves

If EITHER cap is not exceeded, the conjecture survives via that dimension. Cancellation theorem (`(in[a,N])(in3[a,b,i0,+]) -> (=[b,i0])`) has complexityLevel = 3 AND pins `in3`'s c-arg to anchor slot 2 (i0), so dimension 1 and dimension 3 fire — but `arity_sum = 4 + 2 + 2 = 8 ≤ 8`, so dimension 2 doesn't fire and the conjecture survives. Three-`in3` explosion shapes (e.g. `(>[4,5,6](AnchorPeano…)(in3[…6…])(in3[…6…])(in3[…6…]))` with slot 6 used 3×) have arity_sum = 4 + 4 + 4 = 12 > 8 and are correctly rejected.

**No hard-coded complexity bands.** Every threshold is the config value; the function consults nothing else. (Pre-[D-23](../40_decisions.md#d-23) the function had `if (complexityLevel <= 2) return true;` and a 73-line `if (complexityLevel == 3) { … }` carve-out; both were authored at [D-21](../40_decisions.md#d-21) before the arity-sum dimension existed and were reverted at D-23 because the arity-sum dimension subsumes their job. The two relaxations short-circuited before the per-type cap loop and prevented it from running at small `complexityLevel`. With the relaxations removed, the loop runs uniformly for every conjecture.)

*Seen:* [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp).

### `passesInPremiseFilter`

Rejects a conjecture with a chain premise that the anchor itself states: an `(in[v, X])` premise (or its negation) where BOTH `v` AND `X` are anchor-slot values ([D-23](../40_decisions.md#d-23)). Such a premise is one of the anchor's own axioms — e.g. `(in[2, 1])` reads "i0 ∈ N", which is already entailed by `AnchorPeano`. As a premise it adds no constraint, so the whole conjecture is vacuous in the same sense as a `(=[x, x])` head. Single-anchor-arg shapes like `(in[7, 1])` (bound-var v, anchor-slot N) are genuine typing premises and pass.

Where a typing premise may stand is decided by the batch's configuration, not by this filter ([D-645](../40_decisions.md#d-645)): its count of `in`, its forbidden pairs and its never-a-conclusion list. The function used to accept `in[…]` premises only in two shapes — exactly two premises with one negated, or two premises whose typed variable also appears in the other premise or the head ([D-21](../40_decisions.md#d-21)'s neutralisation rule) — and rejected a lone typing premise and three or more premises; the shape rules and the dead config flag `apply_in_premise_filter` were removed so that FTA discovery can conjecture `v ∈ ℕ ⇒ 0 ≤ v` (shortlist A1). Peano conjectures without `in`; Gauss forbids `in` beside every MPL except `interval`.

*Seen:* [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp).

### `passesMaxDistinctAnchorValuesPerType`

Config-gated post-anchor-attachment filter. For every def-set type `T` listed in `parameters.max_distinct_anchor_values_per_type`, walks the conjecture's non-anchor leaves (descending into nested `!(>[…]…)` existence heads) and counts how many distinct anchor-slot values of type `T` participate. Rejects when the count exceeds the per-type cap. Empty map disables the filter (legacy behaviour preserved).

Applied at three `connExpr2`-producing sites in the cascade:

- [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp) — int-path inside `singleThreadCalculationInt`.
- [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp) — `singleExprAnchorConnectionInt`.
- The string-path `singleExprAnchorConnection` (line varies; same gate).

Orthogonal to `passesComplexityFinished` ([see field reference](../04_configs.md#prover_parameters-prover-parameters)): the complexity gate is a binary "type T present at high complexity" check that bypasses existence-head conjectures, while this filter applies uniformly and gates on *count* rather than complexity. Both filters coexist.

Per-tag config rationale captured body: caps were chosen to match per-type maxes observed in `theorems.txt`, so no baseline-proved shape is dropped. Observed effects on the immediate run after introduction:

- Peano: 501 → 501 conjectures (no shapes dropped at the chosen caps).
- Gauss: 395 → 123 conjectures (drops triple-digit `(1)=3` shapes and double-operator `P(x(1)(1))=2` shapes; all 9 proved Gauss theorems preserved).

---

## Reshuffle pipeline (branches `rt_conjecturer` / `rt_conjecturer2`)

`reshuffle(expr, deep)` at `conjecturer.cpp` canonicalises a survived conjecture into its `conjectures.txt` / `reshuffled_conjectures.txt` form. On the `rt_conjecturer` lineage the pipeline is:

1. **Flat-walk rename** (commit, replaces the older `renameVariablesInExpr`). Walks the expression block-by-block (bvs-then-atom-args), emitting new arg-IDs in first-occurrence order. Produces a deterministic numbering independent of recursive tree shape — bv-vs-atom-arg order is what determines final IDs, not depth.

2. **Contiguous-arg renumber post-connect** (commit, inside `connectExpressionsInt`). After a `connectExpressionsInt` merge via `subMap`, surviving arg-IDs may have holes in the shifted range. A renumber pass collects arg-IDs from atom args in block order, builds a `renumber` map (`oldID → contiguousID` starting at 1), then applies it across the expression. Downstream consumers (`conjectures.txt`, anchor-connect inputs) see a contiguous `1..N` arg-ID space rather than a sparse one.

3. **Anchor position-0 pin**. The anchor call is fixed at permutation position 0 — anchor args are never permuted across reshuffle variants. Ensures the anchor's arg-ID assignments stay stable so that `AnchorGauss[1,2,3,4,5,6,7,8]` reads identically across all conjectures regardless of how the body was walked.

**Cascade order.** Flat-walk → connect-with-subMap-and-renumber → anchor-pin. (An existence-head pinning stage went with the existence reformulation, [D-623](../40_decisions.md#d-623).) Each stage's output feeds the next's input. Skipping any stage produces drift in the canonical form vs the `_mirrored` companion.

**Integer first reshuffle.** `singleThreadCalculationInt` reshuffles each connected chain with `reshuffleInt` ([`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp)) on its block encoding. The chain has no negation and no existence head, so the steps that matter are the permutation table, the anchor pin, the bound-variable placement, the first-occurrence renaming and the byte comparison of the rendered candidates; `reshuffleInt` performs them on stack arrays, keeps the winner's text, and builds its block encoding and its definition-set map (the `findArgMap` map of the input, re-keyed by the winner's renaming, in decimal-text key order) directly. The parity tests `reshuffle_int_matches_string_reshuffle_*` compare it with `reshuffle(decodeExpr(chain), true)` on generated chains ([D-526](../40_decisions.md#d-526)).

**Disintegrate-cache optimization (`rt_conjecturer_session_24042026`, commit ).** `compiler.hpp::disintegrateImplication` carries a thread_local single-slot cache keyed by the input expression string. At the hot conjecturer call site (`singleThreadCalculationInt`), a single candidate passes through ~10 successive filters that each re-disintegrate the same string; without the cache, that's 10× redundant `parseExpr` + TreeNode1 tree builds per candidate. With the cache, each new candidate misses once and every subsequent filter call on the same string hits (vector copy, no tree build). Cache invariants: keyed by `std::string` content (not pointer), no explicit invalidation — staleness is detected by inequality on the next call. thread_local gives zero-contention per-worker reuse. Measured impact on Peano: `disintegrateImplication` self-time 198 s → 75 s (-62 %), wall 27.2 s → 23.8 s (-12.5 %). The cache also helps the prover's reshuffle-mirror sites in `prover.cpp` via the same shared `compiler.hpp` function, though the prover's access pattern is less dense. Cache ChainT typedef must be kept in sync with the function's output shape — see [G-34](../50_gotchas.md#g-34).

**Iterative disintegrate walker (`rt_conjecturer_session_24042026`, commit ).** The cache-miss path itself was subsequently ported from the `parseExpr` + TreeNode1 tree + `treeToExpr` + `node->arguments` recursive-build pipeline to a direct string walker. The walker peels `(>[bvs]...)` layers one at a time, extracts each premise as a substring (handling both `(prem)` and `!(prem)` shapes), and computes `leftArgs` by walking the premise's `[...]` lists minus bvs declared in any nested `>[bvs]` inside it. This preserves parseExpr's recursive `node->arguments = union(children) - this-level-bvs` semantics for the MPL shapes the conjecturer emits (atoms, `!atom`, `&`, `!&`, `>`, `!>`). Measured impact: disintegrate self-time 75 s → 32 s (-57 %, cache-miss path dominated by tree-allocation cost), per-call avg 4.3 µs → 1.9 µs. Wall was noise-bound at this level (Windows 10-run spread ±3 s), so this commit banks thread-time rather than a measurable wall delta on a single run. Both `parseExpr` and the tree machinery are still used by other `compiler.hpp` functions — only `disintegrateImplication`'s dependency on them was severed.

**Permutation-loop implementation (`rt_conjecturer_session_24042026`, commit ).** The inner loop that evaluates each candidate permutation used to do, per permutation, a full `std::string` rebuild followed by a blanket `replaceKeysInString` pass over the rebuilt string — a sequence of allocator-heavy operations dominated by char-by-char mutation. The current implementation pre-parses each chainEntry + head into an `EntryTemplate` that pinpoints every `[...]`-token byte position with an `isAtom` flag (the flag mirrors OLD's `collectAll` skip-rule for `>[bvs]`). Per permutation: (1) walk atom token positions in permuted byte order to build the first-occurrence rename map into a thread_local `int[]` indexed by dense token id; (2) render the rebuilt string directly into a thread_local `char`-vector with inline rename substitution (no `std::string` temporaries, no `replaceKeysInString`); (3) winner selection uses `memcmp` on the rendered buffer, which is byte-for-byte equivalent to the OLD `std::string::operator<` on renamed rebuilt strings. The external contract (returned rebuilt string + rename map) is preserved identically — byte-for-byte match verified on both Peano and Gauss `conjectures.txt` / `reshuffled_conjectures.txt` / `reshuffled_mirrored_conjectures.txt`. Measured effect: `reshuffle` self-time halved (218 s → 111 s thread-time summed across 32 workers), `reshuffle` per-perm cost 8.4 µs → 3.4 µs, wall 30.2 s → 27.2 s for Peano. See for the allocation pitfalls this avoids.

**Downstream consequence.** `conjectures.txt` / `reshuffled_conjectures.txt` on `rt_conjecturer*` use this pipeline — a conjecture's exact arg-ID layout differs from branches that pre-date these commits (,, etc.). Merging work between branches therefore shifts which specific raw-form string identifies "the same" theorem; use `grep -F` on semantic content + `extractExpression`, not raw-string match. See `reshuffled_conjectures.txt` for byte-accurate examples.

**Verifier view.** The verifier consumes the processed proof graph, not `reshuffled_conjectures.txt`, so the reshuffle pipeline is opaque to it — theorems prove/fail on semantic content, not on arg-ID arrangement.

---

## `createMapAnchor` — the memory sensitive step

Precomputes anchor-to-expression argument permutation tables. `leftMax = determineLeftSideBoundary` is the largest number of anchor slots sharing one definition-set type; for `AnchorIncubator3` (`[N,i0,s,+,*,i1,i2,id,i3]`, whose four `(1)`-typed slots `i0,i1,i2,i3` are the largest same-type group) `leftMax = 4`. The `rightMax` parameter = `determineRightSideBoundary` = max over def-sets of `(uncomb + comb)` values.

**Critical invariant (observational, not code-enforced):** `rightMax > 3` causes RAM explosion — millions of permutation dicts are materialised. Controlled by `max_values_for_uncomb_def_sets + max_values_for_def_sets` in the config.

*Seen:* `createMapAnchor` at [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp).

---

## Weaknesses

### Known & tracked



- **`createMapAnchor` RAM explosion.** Mentioned in the project conventions "Key conjecture generator internals". Fix path: keep `max_values_*` config fields small (≤ 3 per arg). Not protected by an assert.
- **Operator-head check gating is `nse`-based.** `checkInputVariablesTheoremOperatorHead` and `evaluateOperatorExprs2` assume `nse ≥ 2` and are skipped on the `nse = 1` path. This is correct for the current operator set (`in2`, `in3`, `fold`, `residual`, `interval` — `preorder` is a relation, not an operator: empty `output_args`), but adding a new operator that *also* behaves well as a single-expression head would require revisiting — the skip is structural, not operator-specific.

### Suspected fragility

- **The commutative fold reads every two-input operation, not only `in3`.** `Conjecturer::commutativeInputSlots` (the fold of [D-659](../40_decisions.md#d-659) through `equivalenceKey`, and the relation rules through `premiseSettledByDefinition`) treats the two inputs of any atom with two inputs, one output and one operation slot (`ce::twoInputOperationSlot`) whose operation is a declared commutative operator as exchangeable. The batch's commutative law covers `in3` only (`a op b = c ⇒ b op a = c`). FTA1's `residual[n,m,p,+]`, defined as p + m = n, has the same shape, but n and m do not trade places, so two of its spellings would fold into one row as if equal. Not changed; reported to the maintainer. The conjecture filter's fewer-premise test exchanges the inputs of `in3` atoms only ([D-766](../40_decisions.md#d-766)).
- **The equivalence merge removes head switches.** A dropped twin with a negated last premise (`a + b = c, ¬(0 = b) ⇒ a < c`, kept as `a + b = c, 1 ≤ b ⇒ a < c`) takes its head switch and its or theorem (`a + b = c ⇒ 0 = b ∨ a < c`) with it: the kept positive spelling has no negated premise ([D-763](../40_decisions.md#d-763); run `c1conj_bridges_full_03`: the Lean export holds 143 or theorems against the baseline's 180). A later batch that needs such an or theorem loses it.
- **A kept twin may stay unproved where its dropped twin was proved.** The merge keeps the representative spelling, which the prover may not reach in the batch's bursts. Not measured in run `c1conj_bridges_full_03`: of the 53 merged rows the baseline handed its prover, every one the baseline proved has its kept twin proved.
- **A class whose representative equates a variable with a number cannot merge.** The representative order prefers an equality, and `0 = x ⇒ 0 ∣ x` (class `0 = x` / `0 ∣ x` in FTA1) is a lemma whose premise forces its variable to an anchor value while its head does not equate them: the round's conjecture filter drops it as `forced` ([`03_ce_filter.md`](03_ce_filter.md)), so the class never becomes a merge rule. Its ground form (`0 ∣ 0`) would prove the direction; the merge does not read ground forms.
- **The anchor connections are proved twice.** The round appends them to its list, and the batch's main run appends them again; FTA1's compression removes the copies, a batch without compression would keep both rows in `theorems.txt`.
- **Typing trusts the definition sets.** `numberTypedVariables` reads the unrelated-object analysis, which counts an atomic `in`, `in2` or `in3` as false for such an object in every argument; a merge is as sound as that reading of the definition sets.
- **The round moves the first compression seam.** The round's rows are earlier theorems of the main run, so the seam threshold `max(2 · received, minimum)` grows with them.
- **Truth tables on a bounded table.** Two shapes with equal tables on 0 to the bound need not be equivalent; the round's proofs decide, and a pair proved in one direction only merges nothing.
- **Int-path / string-path drift.** Every filter has an int and a string version. If a new filter is added on one lane only, it silently diverges. There is no test asserting int and string produce the same filtered set on a given input. Worth adding.
- **Typing premises need the configuration.** A lemma that types a variable for induction (`in[x,N]` before a head that uses `x`) is produced only when the batch counts `in` and its forbidden pairs and never-a-conclusion list admit the shape; the conjecturer adds no typing premise of its own except in the typed second conjecture.

### Not exercised by tests

- **The preliminary-pass code path** (`min_nse = 1`). Peano and Gauss default to `min_nse = 2`, so this code only runs for specific incubator configs. A regression inside the preliminary-pass specifically would go unnoticed on the main batches.
- **Filter-cascade regression tests — partial coverage.** [`test_conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/tests/test_conjecturer.cpp) (~373 tests in 13 categories — `helper_*` / `ctor_*` / `intpath_*` / `mappings_*` / `filter_*` / `inputorder_*` / `reshuffle_*` / `reform_*` / `worker_*` / `legacy_*` / `open_*` / `typed_*` / `invariant_*`) covers most filters with positive + negative cases, but two are positive-only at the unit level:
 - **Filters with both positive and negative coverage:** `controlEquality` (ascending vs descending; I-8 via `countArgumentsFilter`-forwarding rejecting `(=[x, x])`); `numbersGood` (substring count cap); `prohibitedHeadsGood` (Peano puts `in` on the prohibited list — `in`-headed chains rejected, others pass); `exprGood` / `exprGood2` (rejecting bare-atom inputs); `qualifiedForEquality` (rejecting bare equality); `checkInputVariablesTheoremOperatorHead` (relation passes, operator-headed chain without binding rejected); `passesMaxSizeFinished` (rejects on `leafCount=100`); `passesMaxDistinctAnchorValuesPerType` (rejects when one leaf carries TWO `(1)`-typed anchor slot values like `(in3[7,2,6,4])`, accepts when slots are spread one-per-leaf); `passesInPremiseFilter` — D-23 anchor-membership-axiom REJECTING fixtures using NESTED-quantifier shape `(>[](Anchor)(>[](in[2,1])(=[3,4])))` (plus negated form and beside a genuine typing premise), and accepting fixtures for a lone typing premise (A1's shape, and before an existence head), two unshared typing premises and three typing premises — shapes the removed shape rules rejected; head-only-in passes (D-23 only inspects chain premises). Plus the int-path twins (`numbersGoodInt`, `repetitionsExistInt`, etc.).
 - **Smoke-only (positive cases only) — known gap:** `passesComplexityFinished` (the post-D-23 3-condition rule — `complexity > T-cap AND arity_sum > T-cap AND a T-typed anchor slot in non-anchor leaves` — could not be triggered from hand-synthesised inputs in the unit suite; the rejection path is exercised by integration through `main.py` runs where real conjectures from `conjectures.txt` hit the rule). Filter cascade interactions involving the `singleThreadCalculation*` worker drivers also stay smoke at the unit level (the drivers return all-empty `WorkerResult` on hand-built inputs because the cascade-filter caps reject before merge succeeds).
 - **Test infrastructure:** `friend class conj::testing::Friend;` in `Conjecturer`'s private section grants the unit suite access to private methods. Harness chapter: [`_meta/testing.md`](../_meta/testing.md).
- **Int-path / string-path lane drift on real candidates.** The `worker_*` suite runs both lanes on simple inputs but the int-vs-string identity check on a representative production candidate (the highest-leverage drift detector) requires a deeper input fixture and is the obvious next gap to close.

---

## Open questions

- **OPEN-8 — OPEN again (the bound is contradicted).** No assertion of the form `rightMax ≤ 3` exists in [`conjecturer.cpp`](../../../GL_Quick_VS/GL_Quick/src/conjecturer.cpp), and the earlier recommendation to add one does not fit the shipped configs: `determineRightSideBoundary` gives `rightMax` 5 for Peano (operations 0 + 5) and 4 for Gauss (operations 0 + 4), and both batches run normally. Whether a larger `rightMax` still risks a memory explosion in `createMapAnchor` is not measured.
- **OPEN-9 — RESOLVED (flag removed).** The dead config flag `apply_in_premise_filter` went with the shape rules of `passesInPremiseFilter` ([D-645](../40_decisions.md#d-645)); the configuration decides where a typing premise may stand.
- **Template addon name (open, 2026-10-27).** The addon, its code comments and its decision record call the stump an injectivity contrapositive. The stump `(>[1,2](in2[1,2,5])(>[3,4](in2[3,4,5])(>[]!(=[2,4])!(=[1,3]))))` states `op(a)≠op(c) ⇒ a≠c`, which is the contrapositive of functionality (`a=c ⇒ op(a)=op(c)`); the contrapositive of injectivity is `a≠c ⇒ op(a)≠op(c)`. The behaviour is not in question, only the name; renaming it in the code, tests and documentation is the maintainer's decision.

---

## See also

- [`10_pipeline/03_ce_filter.md`](03_ce_filter.md) — downstream consumer of `conjectures.txt`.
- [`10_pipeline/01_mpl_definitions.md`](01_mpl_definitions.md) — upstream producer of the compiled configs.
- [I-8](../30_invariants.md#i-8) — trivial equality forbidden in head.
- [I-9](../30_invariants.md#i-9) — equality mirror guarded by distinctness.
- [I-11](../30_invariants.md#i-11) — (inverted) anchor slots ARE bound in a theorem's `>[...]`; [I-4](../30_invariants.md#i-4) — one binder rule; [D-75](../40_decisions.md#d-75).
- — history of the int-path acceleration.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
