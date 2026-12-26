<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Pipeline · Incubator `[DRAFT]`

> **Input:** `files/runs/main/configs/ConfigIncubator<Tag>.json` + MPL definitions.
> **Output:** each incubator batch's own rows of `incubator/theorems/theorems.txt` and its chapters in `incubator/raw_proof_graph/`, in its subfolder `files/runs/<run>/<batch>/`; the next incubator batch receives the pool the incubators before it composed (`run_tree.compose_pool`), and the finalization's view joins every incubator batch's folders (`run_tree.replay`). Downstream consumers use the output to (re)populate the `simple_facts/*.txt` tables (written by a group's first main batch into its own subfolder, `run_modes._convert_incubator_facts`).
> **Owner:** `run_modes.py` → `full_run` / `_run_batch`; shares prover and conjecturer code with the main pipeline.

---

## What the incubator is

A pipeline that runs the same machinery as the main pipeline with a finite vocabulary of named numeral parameters. The wide `AnchorIncubator15` has 21 arguments, sixteen of which name the constants `0..15` ([D-860](../40_decisions.md#d-860); it replaced the 17-argument `AnchorIncubator11`, [D-859](../40_decisions.md#d-859)):

```text
(AnchorIncubator15[N,i0,s,+,*,i1,i2,id,i3,i4,i5,i6,i7,i8,i9,i10,i11,i12,i13,i14,i15])
```

The underlying natural-number carrier is not asserted finite: the anchor retains `NaturalNumbers` and adds named successors. The incubator enumerates a bounded family of ground-level arithmetic and set-characterization conjectures over that vocabulary, proving them from the anchor or disproving them by contradiction. The narrow `AnchorIncubator3` names only `0..3`; `IncubatorGauss3` includes the two- and three-element enumeration-set/interval theorems.

The incubator's output then becomes the CE filter's input (`simple_facts/simple_facts_peano_<n>.txt` below each later batch's output root) — the incubator is the producer of the fact tables the main pipeline consumes.

Historical status for an earlier incubator configuration (not a current acceptance count):

- 345 / 483 conjectures proved/disproved (71%).
- 47 positives, 298 negatives.
- 0 missing positives.
- 138 missing negatives — all require intermediate values outside the model range; fix is to expand the anchor with more constants.

---

## How the incubator differs from the main pipeline

Same `gl_quick.exe` binary, same prover, but with these flag changes via `ConfigIncubator<Tag>.json`:

| Parameter | Incubator (default) | IncubatorGauss3 (rung-1, AI3 — was IncubatorGauss1 before the anchor split) | Main |
|---|---|---|---|
| `incubator_mode` | `true` | `true` | `false` |
| `try_contradiction` | `true` | `true` | `false` |
| `skip_ce_filter` | `true` (incubator *produces* the facts — it does not consume them) | `true` | `false` |
| `ban_disintegration` | `true` (no Pass B — ground-level facts don't need it; the back-reformulation of operator heads still runs whenever `cfg->incubatorEqualityHead` and `cfg->incubatorBackReformulation` are both enabled, `TheoremPublisher::tryBackReformulateOperatorHead` checking `incubator_mode`, `cfg->incubatorEqualityHead`, `cfg->incubatorBackReformulation`, positive operator premise, and outer-argument closure per [D-1065](../40_decisions.md#d-1065)) | `false` (needs Pass B for ES2 / interval body disintegration) | `false` |
| `allow_multiplication` | *retired* (`D-1267`; asserted false if an external config supplies `true`) | *retired* | *retired* |
| `theorems_folder` | `incubator/theorems` in the batch's folder (required: the run's start and the run page's compile refuse another, `batch_folders.folder_problems`; the same holds for `raw_proof_graph_folder`, `incubator/raw_proof_graph`) | `incubator/theorems` (one folder name for every incubator batch: each receives the pool of the incubators before it) | `theorems`, or a folder of its own that is no incubator folder |
| `background_theorems_folder` | refused (not supported: no proof book reads it; the main theorems arrive through the externals seed) | same | refused |
| `compressor` | skipped (output is intentionally huge — every harvested fact is needed downstream by the main batch's CE filter; compression would lose information) | skipped | runs after prover (see [`05_compressor.md`](05_compressor.md)) |

Defined in [`parameters.hpp`](../../../GL_Quick_VS/GL_Quick/src/parameters.hpp) (`ProverParameters`):

```cpp
bool try_contradiction = false;
bool skip_ce_filter = false;
bool incubator_mode = false;
```

### `try_contradiction`

Enables contradiction-attempt LBs for negative conjectures. For each conjecture, the prover additionally spawns a contradiction-seeking LB that tries to derive `!conclusion` — if it succeeds, the conjecture is marked false.

This is how the incubator proves **negative** statements. On the main pipeline, negative statements come out of the proof-by-contradiction path only if the conjecturer emits them in that shape; the incubator routinely enumerates both signs and proves whichever holds.

The seed's existence is disintegrated with a `force_` witness although the incubator bans disintegration (status-0 deposit, forced branch of `DisintegrationProcessor::disintegrateExpr2`).

### `skip_ce_filter`

Set to `true` for incubator batches because the incubator is the facts' producer, not consumer. The CE-filtering pass is bypassed entirely.

### `incubator_mode`

Used to be the master flag. As of 2026-04-29 it no longer gates Pass B (that's `!ban_disintegration` — see [I-7](../30_invariants.md#i-7)); `multiplyImplication` / `allow_multiplication` were subsequently retired in `D-1267`. It selects the inference engine: an incubator batch matches rules by the join engine on the processor, every other batch by the hash engine (`ProverParameters::inference_engine`, derived at the parameter load; [D-862](../40_decisions.md#d-862)), and phases 1 and 3 follow the engine: canonical forms only, no variable, anchor or rule copies ([D-863](../40_decisions.md#d-863)). An incubator batch that bans disintegration installs no admission-marker or demand variants: it never admits a witness, so their requests would be lost ([D-867](../40_decisions.md#d-867)). What it further governs: the `head-in-wholeExpressions` check path inside `addTheoremToMemory`, the compressor skip in `run_modes::fullRun`, the operator-head reformulation in integration ([`proof/proof_grid_builder.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/proof_grid_builder.cpp)), the relaxed-tempArgs assert at [`memory_infra/lb_arena.hpp`](../../../GL_Quick_VS/GL_Quick/src/memory_infra/lb_arena.hpp), and several conjecturer behaviors (repeat-arg uniqueness, op-head reformulation, OR-generation suppression, and the removal of conjectures an earlier batch proved or disproved, `Conjecturer::dropEarlierSettled`, [D-912](../40_decisions.md#d-912): several incubator batches share an anchor, each loads the earlier ones' theorems, and a repeated lemma could only be settled by citing itself).

An incubator batch registers every lemma it proves or disproves and broadcasts it unless its MPL sets `incubator_broadcast = false` ([D-1067](../40_decisions.md#d-1067)): in `incubator_mode` the two discharge sites (`GoalProcessor::dischargeToBeProved`, `GoalProcessor::dischargeContradiction`) seal the registering verdict whatever premise levels the proof used, so no incubator lemma is a `proved not broadcast` row ([D-915](../40_decisions.md#d-915)). An incubator lemma is a ground fact for the counterexample filter and for later batches; a premise its proof did not read does not make it less true. At cross-batch load time, `CompiledDefinitionRegistry::allowsIncubatorBroadcast` also traverses compiler-generated numbered compound heads (`isNumberedCompilationName`: `existence<N>`, `implication<N>`, `and<N>`, `or<N>`) iteratively — even when `StructuralCompiler::extendCoreExpressionMap` or `OrRuleCompiler::findOrMintOrOperator` added a synthetic default `coreExpressionMap` entry — while keeping public/named MPLs as non-traversed boundaries, so pre-existing `existenceNNN` reformulations referencing an excluded MPL are filtered out too ([D-1187](../40_decisions.md#d-1187)).

`ban_disintegration` now governs every disintegration-shaped path in the prover: Pass B at [`prover.cpp`](../../../GL_Quick_VS/GL_Quick/src/prover.cpp), theorem reformulation at [`proof/theorem_publisher.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/theorem_publisher.cpp) (`reformulateTheorem`; the incubator's back-reformulation of operator heads, `tryBackReformulateOperatorHead`, is gated by `incubator_mode` and per-operator `cfg->incubatorEqualityHead`), hypothetical disintegration at [`prover.cpp`](../../../GL_Quick_VS/GL_Quick/src/prover.cpp), and necessity-for-equality-hypo at [`prover.cpp`](../../../GL_Quick_VS/GL_Quick/src/prover.cpp). The collapse from a brief two-flag split (`ban_disintegration` + `allow_disintegration`) is documented in [D-28](../40_decisions.md#d-28).

### Mail topology — incubator-derived rules reach only the anchor LB

Every incubator conjecture starts with the anchor premise, so the root sentinel has one child — the anchor LB `(AnchorIncubatorN[…])`, which holds every conjecture goal — and every other LB (premise LBs of nested conjectures, contradiction twins) hangs below it. Ordinary single-premise rules are `anchor → fact`: the anchor LB fires them and mails the heads down through its per-step delta, avoiding redundant rule installation below it. Positive anchor-to-anchor bridges are different: copied source anchors are created only in descendant LBs, so their bridge rules must also reach those consumers.

Under [D-332](../40_decisions.md#d-332) / [I-220](../30_invariants.md#i-220) an LB strictly below the anchor LB registers its mail ancestors only up to the anchor LB (`collectMailAncestors`), never the root sentinel. The root's log — the in-run compacts of the deferred-compaction drain, the `updateGlobalSingleChapter` / `updateGlobal` theorem-origin rows, and the load-time batch of theorems proved by earlier incubator batches — therefore has one reader, the anchor LB, at the unchanged two-cycle / burst-1 timing.

**Anchor bridges and nested incubator-derived rules go below the anchor too.** `anchorOnlyRule` keeps at the anchor LB single-premise theorems whose head is not a positive anchor, and the two-premise "evaluation facts" (operator second premise, equality head connecting the operator's output to an anchor slot value — the operator premise is derivable at the anchor; a theorem loaded from an earlier incubator batch keeps that batch's anchor as its first premise). A positive `Anchor* → Anchor*` bridge and any other nested shape (`anchor → (EnumerationSet3[…] → interval[…])` and the like) are stored in the anchor LB's log — at load via `broadcastTheorems`'s `nestedStore`, in-run via the compaction drain's second `mailOut` deposit — so the premise LBs below the anchor receive them. The bridge fires normally on the copied batch anchor and records an `implication` origin for the copied external anchor. The existing `axed_anchor_exception` controls admission of that positive head; routing neither synthesizes a copy nor bypasses that gate.

**The externals are not narrowed.** The externally provided theorems (the earlier main batches' proved theorems, seeded as externals: fold, sequence, the ES2 / ES3 rules) are multi-premise and fire in the premise LBs below the anchor with those LBs' own premises; the ES2 / ES3 LBs compute their results from them. `broadcastTheorems` therefore stores the externals batch in the anchor LB's log (`incubatorAnchorLb`, `store` parameter) and self-injects the anchor LB, so the anchor LB and every LB below it receive the externals exactly as before. The D-29 gate's clause (2) keeps filtering the disintegration of those external-rule firings by a local premise.

**A contradiction block's own work is opened.** In an incubator batch that disintegrates, the D-29 gate lets a non-anchor block disintegrate a fired head when a matched premise is local or the rule is one of the block's own ([D-916](../40_decisions.md#d-916)). Disintegrating an existence still needs an admission demand that names its witness, and a block primed for contradiction has no goal, so its own assumption's existences used to park. Such a block now forces open a positive existence its own disintegrating rule fires: the firing record carries `FiringRecord::forceExistence` (`HashRuleEvaluator::fireRuleRecord`), the head rides the internal mail with the forced flag (`HashRuleEvaluator::applyFiringRecords`), and the absorb opens it like a premise with `force_` witnesses. The OR exclusion follows the same principle: its remaining disjunct disintegrates outside the anchor block when the block's own OR or one of its own refuting facts produced it (`OrImplicationProcessor::materializeOrImplication`). See [D-917](../40_decisions.md#d-917) and [I-408](../30_invariants.md#i-408).

**The history still reaches every LB.** A chapter below the anchor (a contradiction twin's, typically) walks theorem → `expansion` → compact → `compilation`, and the compacts' `compilation` rows and the `theorem` rows ride only the root's log. The anchor LB therefore relays every origin row of its status-3 absorb into its own `mailOut.exprOriginMap` (`relaysAbsorbedHistory`, the routing-mail origin merge in `standardProcessing`): its descendants receive one cycle later exactly the rows the root's log used to deliver — process documentation only (Rule 16 / I-44), never a statement.
### Shared anchor facts — a batch that bans disintegration

In an incubator batch that bans disintegration (`ProverParameters::shared_anchor_facts`, derived at the parameter load; `IncubatorGauss3` and `IncubatorFTA2`, which disintegrate, are the exceptions) the anchor LB no longer mails its facts to every LB below it ([D-868](../40_decisions.md#d-868), [I-402](../30_invariants.md#i-402)).

- **Store.** At the anchor LB's commit seams `commitAnchorMailThroughStore` splits its outgoing mail (`SharedFactStore::divert`, [`logical_block/shared_fact_store.hpp`](../../GL_Quick_VS/GL_Quick/src/logical_block/shared_fact_store.hpp)). Rule carriers and positive equalities stay mail. Every other statement becomes a fact of the process-wide `sharedFactStore`: its join row in the shared name space of the mail string table, and one detached blob in the mail log with the statement, its levels, its relay flag and one derivation, plus `(sharedPred, negation)` presence bits (`hasFactPredNeg`) and non-flat polarity flags rebuilt on change. At serial kernel seams (`Prover::proveKernel`), `SharedFactStore::prepareStoreRuleIndex` builds a frozen, predicate-indexed, pre-translated rule index (`SharedStoreRuleIndex`) per resident theorem-store block (keyed against `JoinRuleStore::mutationVersion`, rule count, interner count, and store rebuild version).
- **Intake.** Every LB below the anchor (`Memory::readsSharedFacts`) runs `SharedFactIntake::run` in phase 1 between the mail pull and the absorb ([`logical_block/shared_fact_intake.cpp`](../../GL_Quick_VS/GL_Quick/src/logical_block/shared_fact_intake.cpp)). It caches `names -> mailInterner` translations per block call, checks local-row membership via scratch array/binary search and builds a sorted `(predicate, negation)` set of the block's join rows while carrying per-statement `knownFlag` status to Step 3 and preserving `seenKeys` verbatim across unchanged runs (`copyRunTo`/`appendRun`). It skips flat-atom negation probes absent from `hasFactPredNeg`, duplicate `originalId`s, and non-flat facts, compares an O(1) `JoinRuleStore::existingStateChangeEpoch` (stored in `Memory::sharedOwnRulesHash`) rather than hashing rules, and joins only predicate-indexed candidate rules from an I-117 arena-backed `OwnJoinRuleIndex` ([`memory_infra/own_join_rule_index.hpp`](../../GL_Quick_VS/GL_Quick/src/memory_infra/own_join_rule_index.hpp)) and `SharedStoreRuleIndex` whose non-fact premises hold in the block (`nonFactPremiseMask`), binary-searching `newFactSeeds` when `newFactCount * 16 < factTable.rowCount`. It delivers into the LB's inbox the facts that negate one of its statements, the facts that are its goals, the facts that refute a leaf of an active canonical OR source in `body.orImplications` ([D-948](../40_decisions.md#d-948)), and the facts of every complete binding of a rule it reads that holds a local row of the LB (a local rule needs none). A fact naming a member of one of the LB's classes is read in canonical form, as a row of the LB's own. The unchanged absorb registers what was delivered.
- **Wake.** The quiescent-skip predicate of `proveKernel` sweeps such an LB while the store holds more facts than at its last intake. An LB whose last burst changed nothing and that pulled no mail takes the zero-delta short-circuit inside `SharedFactIntake::run` when no new facts arrived.
- **Only what is new.** A block keeps the keys of the rows its last rule search read (`LbMemory::sharedIntakeRowKeys`). While none of its classes rewrites a name, the next search seeds each older rule only on the block's new rows and on the facts the store took in since; a new rule is joined on every seed row ([D-869](../40_decisions.md#d-869)).
- **Observation.** One `[shared-facts]` line per batch in : facts, statements that stayed mail, facts taken in, whole searches and new-fact intakes, the searches run on what is new (`unseen_row_intakes`) and the whole searches by reason (`whole_for_no_rows`, `whole_for_classes`).

IncubatorPeano1 over 0..15 (9,144 LBs): 4,968 facts, 68 statements stay mail, 136 facts taken in per LB, 3.35 million expressions at its largest instead of 26.6 million.

### Mail-history mode

A batch with shared anchor facts keeps its full mail history whatever the dormant scan says: the facts' blobs live in the mail log (`ProofGridBuilder::prepareBatch`). The rest of this section holds for the other incubator batches.

The current canonical incubator grids have no LBs born dormant. A telemetry-only seven-batch Windows run on 2026-07-10 counted `dormant_lbs=0` at completed-grid inspection for `IncubatorPeano1`, `IncubatorPeano2`, `IncubatorGauss1`, `IncubatorGauss2`, and `IncubatorGauss3`. They therefore select rolling `MailLog` history: after every phase-3 join the already-delivered blob/ref window is released before the next commit barrier, while routing, cumulative head counts, and cursors remain resident. The companion main `Peano` and `Gauss` batches counted 246 and 127 dormant induction LBs and retain full history. This is a measured property of the current grids, not an `incubator_mode` special case; the policy is always the one-time completed-grid dormant scan ([D-204](../40_decisions.md#d-204), [I-161](../30_invariants.md#i-161)).

---

## AnchorIncubator15 — the 21-slot anchor

Defined at [`files/definitions/AnchorIncubator15.mpl`](../../files/definitions/AnchorIncubator15.mpl), written in the MPL editor. Shape:

```text
(&
    (NaturalNumbers[N,i0,s,+,*])
    (&
        (in2[i0,i1,s])
        (&
            (in2[i1,i2,s])
            ...
            (in2[i14,i15,s])
        )
    )
)
```

The 21 arguments: `[N, i0, s, +, *, i1, i2, id, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15]`. The first 5 are the standard Peano slots; `i1..i15` pin the constants `1..15`; `id` is the identity function (used by Gauss-style incubator variants).

Of the 21 arguments, 16 are `(1)`-typed (the constants `i0..i15`), 1 is `P(1)` (`N`), 2 are `P(x(1)(1))` (`s`, `id`), 2 are `P(x(1)(x(1)(1)))` (`+`, `*`).

The `(1)`-typed args are the largest same-type group of the anchor (formerly also the Bell-partition candidates of `multiplyImplication`, retired in `D-1267`). With 16 such args, `leftMax = 16` for `createMapAnchor`, whose table holds `(p + 1)^q` maps per pair up to `right = max_values_for_uncomb_def_sets + max_values_for_def_sets`. The anchor step builds its maps from the slot domains and reads no table; `run` builds the table only in a batch whose template addon has a qualifying operator (IncubatorPeano1 and IncubatorPeano2 among the incubators of run `main`) ([D-911](../40_decisions.md#d-911)); see [Conjecturer](#conjecturer-config-differences) below.

---

## ConfigIncubatorPeano1/2.json — config differences

IncubatorPeano1 uses `AnchorIncubator15` (numbers 0..15), IncubatorPeano2 `AnchorIncubator3` (0..3). Each enumerates single atoms over its anchor with `in`, `=`, `fXY`, `inSequence` (count 1 each), `in2` (2) and `in3` (5); every other MPL has count 0. A slot rule keeps `id` out of the function slot of `in2` and of `inSequence` (compiled to the `patterns_to_exclude` rows `\(in2\[\d+,\d+,8\]\)` and `\(inSequence\[\d+,\d+,8\]\)`).

**`inSequence` facts ([D-623](../40_decisions.md#d-623)).** The single-expression path applies no definition-set caps, so `inSequence[N,iK,s]` is conjectured for every number `iK` of the anchor: proved for K ≥ 1 (the witness is i(K−1)), disproved for K = 0. Like every single-chapter incubator result, the disproof `!(inSequence[N,i0,s])` (0 is not a successor) enters the Peano fact tables, where the counterexample filter uses it against Peano conjectures that need 0 to be a successor. It replaces the universal rows `(>[x](in[x,N])!(in2[x,0,s]))` that `incubator_to_simple_facts.py` used to write by hand.

Key fields for the conjecturer:

- `min_number_simple_expressions = 1` — enables the preliminary nse=1 pass (the main pipeline uses `2`). This is how the incubator produces `(>[...](Anchor[...])(single_head))` conjectures that the main pipeline would skip.
- `max_values_for_uncomb_def_sets` + `max_values_for_def_sets` — the anchor table's right bound: the `nse = 1` guard, and the `createMapAnchor` memory footprint in a batch with a template operator (the anchor step reads no table).

---

## Conjecturer config differences

The incubator triggers the conjecturer's nse=1 path (`singleExprAnchorConnection`) — which:

- Skips the pre-combination filters (`check_def_sets`, `max_number_args_expr`).
- Skips the operator-head checks (`check_input_variables_theorem_operator_head`, `evaluate_operator_exprs2`) that assume nse ≥ 2.
- Keeps `check_input_variables_order`, `pattern_in_conjecture`, `control_equality`.
- When an operator carries `allow_special_shapes`, `Conjecturer::generateIncubatorOperatorExistenceConjectures` emits ground numbered existence queries over admissible anchor constants (wrapping repeated inputs in `(>[w](=[w,k])...)` binders so diagonal and off-diagonal tuples share one `existence<N>` compact; `python/incubator_to_simple_facts.py` peels those equality wrappers when writing `simple_facts`), and `Conjecturer::reformulateOperatorHead` leaves the operator unchanged. `IncubatorFTA1` enables `remainder.special_shapes=yes` with `weak_induction=off` so diagonal queries settle without step-win interference ([D-1010](../40_decisions.md#d-1010)).
- When a proved incubator theorem begins with one or more single-variable `EnumerationSet<k>`, `EnumerationRelationSet<k>`, or `empty` (`(>[var](empty[var])inner)`) binders whose trailing set or relation variable is bound, `python/incubator_to_simple_facts.py` (`_extract_enumerated_fact`, `_canonical_enum_object`, `_enumerated_object_defining_facts`, `convert_incubator_theorems`) canonicalizes the bound objects into `set_*` (with `'set_empty'` and empty element content `frozenset` for `empty`) or `rel_*` tokens, extracts both signed atomic facts and positive operator-equality heads, and emits finite-model defining facts over the observed set/relation domains within each `simple_facts_parameters` bound (`!(in[...])`, `!(EnumerationSet*[...])`, and when equality is declared `=` / `!=` over `'set_empty'` unconditionally whenever `'set_empty'` is observed, while `(empty[set_empty])` and `!(empty[...])` are gated on `main_config.get('empty') is not None`; [D-1089](../40_decisions.md#d-1089), [D-1095](../40_decisions.md#d-1095)).

This produces direct `Anchor → head` conjectures over the configured numeral vocabulary. The proof search is bounded; the natural-number carrier is not a finite model and unresolved conjectures need not be false.

---

## Positive vs negative proofs

### Positive

A conjecture is proved by the standard hash-burst derivation. The `head-in-wholeExpressions` check inside `addTheoremToMemory` catches facts that become derivable from anchor disintegration alone — the incubator's anchor, which enumerates every fact about `0..15` directly, typically makes most ground-level positives derivable in a single layer.

### Negative

A conjecture is disproved by `try_contradiction`:

- A separate LB is spawned with the conjecture's negation as its goal.
- This LB runs the prover with `primedForContradiction = true` — which keeps the LB alive in `deactivateRecursively` even when it has no `toBeProved` entries.
- If the LB derives a contradiction (both `X` and `!X` for some `X`), the original conjecture is marked false; the contradiction LB broadcasts via direct `updateGlobalSingleChapter`.
- Tagged `contradiction` in the proof graph.

For primed contradiction blocks in `IncubatorFTA1` (`ban_disintegration: true`, `shared_anchor_facts: true`, `try_contradiction_negated_head: true`), `EquivalenceProcessor::deriveEqualityContrapositions` derives `!(=[a,b])` from 1-arg-diff opposite-polarity simple atoms (supported by `SharedFactIntake::run` Step 3b; [D-941](../40_decisions.md#d-941)), `EquivalenceProcessor::deriveUnaryRuleContrapositions` derives negated premise atoms from 1-fixed-parameter-diff live unary rules whose negated head is known ([D-942](../40_decisions.md#d-942)), `OrImplicationProcessor::materializeOrImplication` forces single-survivor positive compiled `existence` heads into forced disintegration ([D-944](../40_decisions.md#d-944)), `HashRuleEvaluator::fireRuleRecord` forces negated compiled `implication` heads fired by the block's own rules into forced disintegration ([D-946](../40_decisions.md#d-946)), forced disintegration opens multi-witness negative-implication counterexamples whose head locals are premise-bound ([D-947](../40_decisions.md#d-947)), and `SharedFactIntake::run` Step 4b delivers anchor facts matching leaves of active canonical `body.orImplications` sources ([D-948](../40_decisions.md#d-948)).

Negative detection requires the intermediate values stay within the model range. For a conjecture involving `4 + 3 = 7` in a `{0..5}` model, the computation `4 + 3` is *not in range* — the contradiction chain breaks because intermediate facts do not exist. Fix: expand anchor with more elements (memory file ).

---

## Storage isolation

The incubator has its own theorem storage:

```
files/runs/main/incubator/theorems/
    conjectures.txt
    conjectures_<tag>.txt
    mirror_pairs.txt
    reshuffled_conjectures.txt
    reshuffled_mirrored_conjectures.txt
    theorems.txt
    compiled_theorems.txt
    vacuous_theorems.txt
    externally_provided_theorems.txt
    compressed_external_theorems.txt
```

`compiled_theorems.txt` stays empty: the run's set-up writes it empty in every theorems folder
(`run_modes._setup_theorem_folder`), and the incubator batches skip compression and append no compiled
rows (`run_modes.cpp` `fullRun` appends them for `AnchorFTA` batches only), so the incubator book keeps
every chapter, as when the file was absent (`process_proof_graphs._prune_proof_graph`). The conjecturer's
folder cleanup keeps `compressed_out_theorems.txt`, the run's record that a batch's input composes from its
precursors' own lists (`keptByTheoremsFolderCleanup`, `run_tree.materialize`, [D-770](../40_decisions.md#d-770)); a batch's kept list is
`conjectures_<tag>.txt`.

The main batches' `theorems/` folders are never written by the incubator. This is enforced via the config's `theorems_folder` path override.

### Cross-batch externals seed

When the orchestrator iterates `tags = ["Peano", "Gauss"]` and reaches the second tag's incubator stage, `run_modes.py` seeds the next-tag incubator's `externally_provided_theorems.txt` from the prior main batches' compiled proved-sets. Source: the `compiled_theorems.txt` of every theorems folder the main batches run before the stage name (every main batch, not only the first of each group: the `incubator_externals` step's `mains`, `earlier_mains` in `run_modes._pipeline_steps`; the anchor connections keep the first main batch of each group), each once in run order (`run_modes._theorems_folders`; the run's `theorems/compiled_theorems.txt` alone for every shipped run), joined (compact form, keeps `existence2` / `or0` heads — see [D-40](../40_decisions.md#d-40)). The C++ `--mirror-externals` step (`run_modes.py:_rebuild_compressed_externals`) then runs over that seed to produce `compressed_external_theorems.txt`, which `process_proof_graphs.py` writes out as the verifier registry's `external_theorems.txt`. The compact-form rules cited by chapter rows match this registry by alpha-canonical lookup.

The expanded-form file (`theorems.txt`, written by `compiler/definition_expansion.cpp`'s `expandToBaseForm`) is kept for any cross-batch consumer that needs operator-dictionary-free input. Compact-form propagation is supported because `GL_binary_shared.json` (`run_modes.py:_seed_per_batch_binary` + `_merge_into_shared`) carries the spontaneous-category compact dictionary across batches. Non-spontaneous compact heads (anchor / atomic) are not in the shared binary; if a future stage proves theorems whose compact heads fall outside `_SPONTANEOUS_CATEGORIES` and need cross-batch propagation, the shared binary's coverage must expand or the seed source must revert.

### Cross-batch state propagation — what crosses, what doesn't

The orchestrator (`run_modes.py:full_run`) iterates batches sequentially and propagates a small, explicit set of artifacts from one batch to the next. The full inventory:

| Artifact | Direction | Mechanism | Form / filter |
|---|---|---|---|
| Compact-name dictionary (spontaneous categories) | every batch ↔ shared binary | `_seed_per_batch_binary` (start) + `_merge_into_shared` (end) at `run_modes.py` | Categories in `_SPONTANEOUS_CATEGORIES = {"implication", "existence", "or", "and"}` only. Anchor and atomic entries DO NOT cross. |
| Compact-name dictionary (anchor / atomic) | within a batch only | `GL_binary_<tag>.json` per-batch file | Stays in the per-batch file; never enters shared. |
| Proved theorems (expanded form) | depends on consumer | `theorems.txt` (per-batch trunc, `prover.cpp`) | Inter-batch parser-input fallback. Expanded form is operator-dictionary-free. |
| Proved theorems (compact form) | next-tag incubator only | `compiled_theorems.txt` → seeded into next-tag's incubator `externally_provided_theorems.txt` ([D-40](../40_decisions.md#d-40)) | Compact form. Safe because spontaneous-category dictionary is shared. |
| External theorem registry | cross-batch | `compressed_external_theorems.txt` (per-batch, derived from seed via `--mirror-externals`) | Whatever form the seed is in; mirror variants added. |
| Proof graph chapters | per-batch only | the view's `processed_proof_graph/` (main) or `incubator/processed_proof_graph/` (incubator), `files/runs/<run>/proof_graphs/<tip>/` | Compact form (chapters cite rules with `existence2` / `or0` etc.). |
| Verifier registry | per-batch only | `external_theorems.txt` (in the same processed_proof_graph dir) | Compact form (after D-40). |

The "what doesn't cross" half is as load-bearing as the "what does":

- **Anchor compact names are batch-local.** `AnchorPeano`, `AnchorGauss`, `AnchorIncubator` are NOT in `GL_binary_shared.json`. If a downstream batch's prover or verifier tries to interpret a sender batch's anchor name without re-loading the per-batch binary, it will fail. The cross-batch externals seed avoids this by only carrying theorems whose compact heads are spontaneous-category — anchor names are referenced as MPL atoms, not as compact-dictionary lookups.
- **Atomic operator names are batch-local.** Per-batch atoms (operators introduced by the conjecturer) stay in `GL_binary_<tag>.json` and do not propagate.
- **`raw_proof_graph` is wiped per batch.** `empty_raw_proof_graph` runs at the start of each clean run on the run's `raw_proof_graph`, every main batch's own raw folder and `incubator/raw_proof_graph`, and removes only their theorem lists and numbered chapters (a folder holding anything else asserts); per-batch `raw_proof_graph` content is consumed by `create_processed_proof_graph` and not retained.

The minimal interface between batches is therefore:
1. The shared compact-name dictionary (spontaneous categories).
2. The earlier main batches' compiled proved-sets (compact form), seeded into the next-tag incubator's externals.

Everything else stays local. This keeps batches independently auditable while enabling the small set of cross-batch citations the proof graph requires.

### Back-reformulation

Incubator-only transformation controlled explicitly per predicate by `incubator_back_reformulation` (`CoreExpressionConfig::incubatorBackReformulation`, default `true`) alongside `incubator_equality_head` ([D-1065](../40_decisions.md#d-1065); `python/configurator/compiler.py::expression_entry` forbids `incubator_back_reformulation = true` when `incubator_equality_head = false` while allowing `incubator_equality_head = true` with `incubator_back_reformulation = false`). An operator-equality theorem of the form `anchor ->... -> (op[..., x] -> [!]=[x, a])` with a positive operator premise, outer-argument closure for `op[..., a]` (`I-4`), and arbitrary non-empty leading enumeration premises (`TheoremPublisher::tryBackReformulateOperatorHead`, `tempChain.size >= 2`) is rewritten into the direct operator conclusion `[!]op[..., a]`. Tagged `incubator back reformulation` (see [verifier.py](../../verifier.py)).

---

## IncubatorFTA2 — set and relation lemmas

`IncubatorFTA2` (run `main`, `AnchorIncubator8`, directly between `IncubatorFTA1` and `FTA1`) settles ground primality (`prime(2)`/`prime(3)` via `incubator_negated_head_contradiction = true`, [D-1064](../40_decisions.md#d-1064)) and lemmas about small sets and relations (including `empty` with count 1 and `emptyRelation` with count 2, alongside `EnumerationRelationSet3` with count 2, and all twelve relation predicates kept apart from `empty`, plus `emptyRelation` kept apart from unrelated set predicates, populating `set_empty` and `rel_empty` domain facts in `simple_facts_fta_*.txt`). Its multi-element enumerations (`EnumerationSet2`, `EnumerationSet3`, `EnumerationRelationSet2`, `EnumerationRelationSet3`) are deduplicated against degenerate repetitions and tuple permutations by `Conjecturer::dropNonCanonicalEnumerations` ([D-1084](../40_decisions.md#d-1084)), while `slot_tuples` and `allowed_producer_pairs` keep `IncubatorFTA2` single-pass across `39` steered relations (`1` `emptyRelation`, `12` `EnumerationRelationSet1` over `{0..2} × {0..3}`, `18` `EnumerationRelationSet2` tuples covering `{0, 1}`, `(2, 3)` (`[i0,i2,i1,i3]`), `{3, 3}`->`{(3,0),(3,1)}` (`[i3,i0,i3,i1]`), gapped `{0, 2}` pairs, and non-functions, plus `8` `EnumerationRelationSet3` tuples and `limitSequence` pairs for `3` `appendToSequence` + `6` `limitSequence` producer combinations; `fold.slot_tuples` includes `["i2", "i8"]` for index-2 falsification with `fold` setting `incubator_equality_head = true` and `incubator_back_reformulation = true`; `primeFactorSeq.k` covers `["i0", "i1", "i2"]` with `incubator_equality_head = false`, `incubator_back_reformulation = false`, and `incubator_broadcast = false`; `appendToSequence` sets `incubator_equality_head = false` and `incubator_broadcast = false`; negative cross-object `limitSequence` and `primeFactorSeq` facts are completed directly from `uniquely_definable` by `_uniquely_definable_object_negations` in `python/incubator_to_simple_facts.py`, [D-1068](../40_decisions.md#d-1068), [D-1069](../40_decisions.md#d-1069), [D-1063](../40_decisions.md#d-1063), [D-1065](../40_decisions.md#d-1065)). Terminal predicates (`appendToSequence`, `limitSequence`, `addToSet`, `limitSet`, `subset`, `inSequence`, `divisorSet`, `hasMinimum`, `primeFactorSeq`) set `incubator_broadcast = false` ([D-1067](../40_decisions.md#d-1067)) so their direct proofs feed `theorems.txt` / `simple_facts` without broadcasting rules or `existenceNNN` helper lemmas across leaf blocks. A lemma has the anchor, optionally one enumeration, `empty`, or `emptyRelation` premise per set or relation its head names, and one head (`min_number_simple_expressions = 1` for 1-atom `prime`):

| Head | Meaning | Premises |
|---|---|---|
| `prime[N,+,*,i1,i2,p]` | p is prime | 1-atom conclusion under anchor (`p in {2, 3}`, `incubator_negated_head_contradiction = true`) |
| `interval[N,+,n,m,M]` | M = [n,m] | one of `empty` or `EnumerationSet1/2/3` (the sets ∅, {0}, {1}, {2}, {0,1}, {0,2}, {1,2}, {0,1,2}) |
| `limitSet[N,+,M,n,L]` | L = {x ∈ M: x ≤ n} | two of them (at most one `empty`) |
| `sequence[N,+,n,m,F]` | F is a function on [n,m] | one of `emptyRelation` or `EnumerationRelationSet1/2/3` (empty relation, all twelve single pairs in `{0..2} × {0..3}`, `18` steered `EnumerationRelationSet2` tuples — `8` functions on `{0,1}` including distinct-prime `[i0,i2,i1,i3]`, `{3}` non-function `[i3,i0,i3,i1]`, `7` gapped `{0,2}` pairs, and `2` non-functions at `0` — plus `8` steered `EnumerationRelationSet3` tuples including `4` functions on `{0,1,2}`, `2` non-functions at `0`, and `2` with two values at `1`) |
| `limitSequence[N,+,n,F,G]` | G = {(i,p) ∈ F: i ≤ n} | two of them (steered by `allowed_producer_pairs.limitSequence` with `allow_same = true` across `6` downward producer pairs, `EnumerationRelationSet3` count `2`) |
| `addToSet[M,a,L]` | L = M ∪ {a} | two set premises (`empty` or `EnumerationSet1/2/3`, at most one `empty`), a in 0..2 |
| `appendToSequence[n,a,F,G]` | G = F ∪ {(n,a)} | two relation premises (steered by `allowed_producer_pairs.appendToSequence` with `allow_same = true` across `3` producer pairs), n in `{0,1,2}` and a in `{0,1,2}` |
| `fXY[F,I,N]` | F is a function from I to N | one relation enumeration and one set enumeration |
| `fold[N,s,+,*,F,i0,m,p]` | fold of * over F from 0 to m equals p | `emptyRelation` or one-pair / two-pair function enumeration (`EnumerationRelationSet1` or `EnumerationRelationSet2`), `(m, p)` pairs in `{(0,0),(0,1),(0,2),(0,3),(0,4),(1,0),(1,1),(1,2),(1,4)}` |
| `primeseq[N,+,*,i1,i2,P]` | every value x of pairs (i,x) in P is prime | `emptyRelation` or one relation enumeration (`EnumerationRelationSet1/2/3`) |
| `inSequence[N,p,P]` | p is a value of relation P at some i ∈ N | `emptyRelation` or one relation enumeration (`EnumerationRelationSet1/2/3`), p in 0..4 |
| `ordered[N,+,P]` | P is non-increasing (`(i,x),(j,y) ∈ P ∧ i ≤ j ⇒ y ≤ x`) | `emptyRelation` or one relation enumeration (`EnumerationRelationSet1/2/3`) |
| `subset[X,Y]` | X ⊆ Y | two set premises (`empty` or `EnumerationSet1/2/3`, at most one `empty`), or one set premise with `Y = N` (`min_size = 2`, proving `(subset[set_..., N])` across all eight small sets) |
| `hasMinimum[N,+,M]` | M has a minimum in N | one set premise (`empty` or `EnumerationSet1/2/3`) |
| `divisorSet[N,+,*,i2,k,D]` | D = {d ∈ N: 2 ≤ d ≤ k ∧ d \| k} | one set premise (`empty` or `EnumerationSet1/2/3`), k in 0..2 |
| `minimum[N,+,M,m]` | m = min M | one set premise (`empty` or `EnumerationSet1/2/3`), m in 0..2 |
| `primeFactorSeq[N,s,+,*,i0,i1,i2,k,P,n]` | P is a non-increasing prime sequence on [0,k] with product n | `emptyRelation` or one relation enumeration (`EnumerationRelationSet1/2/3`), k in {0,1,2}, n in 0..2 |

`appendToSequence` is an operator (its output is `G`). The conjecturer accepts it as a head because the enumeration premise of `G` is a second producer of its output ([D-910](../40_decisions.md#d-910)). When an operator leaves `incubator_equality_head` and `incubator_back_reformulation` at their defaults (`true`), `Conjecturer::reformulateOperatorHead` writes the lemma in its equality form (the operator as the last premise with a new result variable `H`, and `H = G` as the conclusion) and `TheoremPublisher::tryBackReformulateOperatorHead` rewrites proved equality theorems back to the direct `[!]op` conclusion; `fold` sets both explicitly to `true`, whereas `appendToSequence` disables `incubator_equality_head = false` ([D-1074](../40_decisions.md#d-1074)) and `primeFactorSeq` disables both `incubator_equality_head = false` and `incubator_back_reformulation = false` ([D-1065](../40_decisions.md#d-1065)) so both settle directly without `=[...]` wrapping while `_uniquely_definable_object_negations` fills cross-object negative facts in `simple_facts`. `fold` and `primeFactorSeq` are operators whose outputs (`p` and `n`) are anchor constants; in `incubator_mode`, the operator-head validity checks accept anchor-constant outputs without a second chain producer ([D-940](../40_decisions.md#d-940)). `addToSet`'s definition holds an OR one of whose disjuncts is a membership; its lemmas need the gate that prepares no OR inside one of its own integration cases ([D-918](../40_decisions.md#d-918)).

The lemmas are steered by the config alone: the enumerations, `empty`, and `emptyRelation` are never conclusions, the sixteen set/relation heads only conclusions (`prime` has `max_size_finished = 1`), slot rules name the numbers, and pair rules keep `prime` apart from all other predicates, set enumerations away from relation heads (except `fXY`), relation enumerations away from set heads (so that only `fXY` takes a relation enumeration and a set enumeration), `empty` apart from all twelve relation predicates including `fXY`, and `emptyRelation` apart from unrelated set predicates. The conjecturer leaves out what earlier incubator batches on the same anchor settled (`Conjecturer::dropEarlierSettled`): the four `IncubatorGauss3` lemmas.

`fXY` is the part of `sequence` that needs no witness: `sequence[N,+,n,m,F]` says there is a set I with `interval[N,+,n,m,I]` and `fXY[F,I,N]`, and the batch has no existence fact for a set. With the `fXY` and the `interval` lemmas proved, the true `sequence` lemmas of one-pair relations close too. A proof of `fXY` ends on a uniqueness goal `y1 = y2` whose two sides fall into one class; a join batch writes that equality for the goal ([D-919](../40_decisions.md#d-919)).

The pairs of a relation enumeration, `(in2[a,b,X])` for `EnumerationRelationSet2[a,b,c,d,X]`, follow from the definition's rule "((x = a and y = b) or (x = c and y = d)) implies (x,y) in X". Its OR premise has one equality introduction per disjunct, which is built on demand ([D-815](../40_decisions.md#d-815)); the batch writes no variable copies, so a block that newly holds such an introduction requests its reflexive instance, `or<N>[a,a,b,b,c,d]`, whose equalities hold by reflexivity, and the installed rule then states the pair at the block's scope ([D-920](../40_decisions.md#d-920)). Without it the pairs of a two-pair relation were stated only inside case scopes, and about 240 false relation lemmas stayed open. `IncubatorFTA2` also now closes all four two-pair `fXY` and `sequence` lemmas on `{0, 1}` (`{(0,0),(1,0)}`, `{(0,0),(1,1)}`, `{(0,1),(1,0)}`, `{(0,1),(1,1)}`).

`.scripts/incubator_set_lemmas.py --run main --batch IncubatorFTA2` lists every lemma the config allows, computes its truth over the natural numbers and reads GL's verdict from the theorem rows; it reports the lemmas not formulated, the true ones not proved and the false ones not disproved, and exits 1 on a wrong verdict.



### Consolidation of gapped `{0, 2}` relations (`IncubatorFTA4` retired)

`IncubatorFTA4` (`ConfigIncubatorFTA4.json`) was introduced to isolate gapped `{0, 2}` two-pair relations (`EnumerationRelationSet2.c` at `i2`, `appendToSequence.n` at `i2`, feeding `rel_0_0_2_1`, `appendToSequence(2, 1, rel_0_0, rel_0_0_2_1)`, and `!(sequence(0, 2, rel_0_0_2_1))` for Row 8) from `IncubatorFTA2`. Adding `incubator_broadcast = false` on the nine terminal predicates eliminated leaf-block rule and `existenceNNN` helper broadcast flood, allowing `EnumerationRelationSet2.c = {i0, i1, i2}` and `appendToSequence.n = {i0, i1, i2}` to live directly inside `IncubatorFTA2` with `IncubatorFTA4` removed from run `main` ([D-1067](../40_decisions.md#d-1067)).

### Post-`FTA1` incubator stage (`IncubatorFTA3`) and reachable-anchor filtering

Multi-stage incubator groups in `python/run_modes.py` (`batch_schedule` and `_pipeline_steps`, [D-950](../40_decisions.md#d-950)) allow a group's later incubator stage to sit between earlier and later main batches. `IncubatorFTA3` (`ConfigIncubatorFTA3.json`, `AnchorIncubator15`, parent `FTA1`, child `FTA2`) covers `bez1[N,+,*,i1,a,b]` over `a, b in 0..6` (`49` lemmas) because its composite false pairs require `FTA1`'s order and divisibility theorems, then feeds `FTA2`'s `simple_facts` without modifying `FTA1`. At load time in `incubator_mode`, `BlockMailProcessor::filterReachableIncubatorProvedTheorems` (`Prover::analyzeExpressions`, [D-951](../40_decisions.md#d-951)) keeps only proved theorems whose leading anchor premise is reachable from the current batch anchor across bridges in loaded theorems, conjectures, and externals (avoiding foreign-anchor broadcasts such as `AnchorIncubator3` rules on an `AnchorIncubator15` grid).

## History off in run `main`

The eight incubator configs of run `main` have the prover parameter `trackHistory` off (run page: *Keep history*; [D-884](../40_decisions.md#d-884)). An incubator batch then proves the same theorems and writes its theorem rows, from which `incubator_to_simple_facts.py` builds the fact tables of the counterexample filter; it stores no history, so the run writes no incubator proof graph: no raw proof chapters, no processed graph, no incubator book and no incubator verifier pass (`run_modes.family_tracks_history`; the run prints one line that says so). The batches of one graph family must agree on the setting (asserted), so it is switched for all eight incubators together. Ticking *Keep history* in the eight configs brings the history, the book and the verifier pass back; every passage of this chapter about the incubator's proof graph, book and verification describes such a run.

---

## Pipeline position

The main pipeline's `main.py` calls `run_modes.py` / `full_run`, which orchestrates each configured incubator group before its corresponding main batch through `_run_batch`. There is no separate `incubator_run` entry point.

After each incubator group, `full_run` writes only the incubator's processed theorem list (`process_proof_graphs.create_processed_theorem_list`), which `convert_incubator_theorems` turns into the simple-fact files of the following main batch. The incubator book itself (chapters, arrangement) is processed once, in finalization, by a child process beside the main processing ([D-537](../40_decisions.md#d-537)).

---

## Weaknesses

### Known & tracked

- **Missing 138 negatives** — all require out-of-range intermediate values. Fixed by anchor expansion. Actively tracked in memory.
- **Anchor-expansion sizing tension.** Larger anchors mean more conjectures fit in range, but `createMapAnchor` memory cost grows multiplicatively with typed-arg count. 17 slots (12 typed) is the current balance ([D-859](../40_decisions.md#d-859)): the incubators' prover time grew from about 37 to 113 s against 14 slots (9 typed); 20+ won't work without config-level knobs tightening, and the record caps an expression at 17 arguments (`MAX_ARITY`).
- **An external's installed spelling differs from its given spelling.** `BlockMailProcessor::broadcastTheorems` compiles each external to a compact; the compile registers a normalized premise order and reuses the first-seen entry of an equivalent body (an earlier batch's own conjecture), and the theorem store installs that entry's rule. A fired store rule is cited by the installed text (the shared record half of `HashRuleEvaluator`, in both engines). `broadcastTheorems` returns every installed spelling and the executable adds those that differ from the precompiled twins to `precompiled_external_theorems.txt` (`ExpressionAnalyzer::precompiledExternals`), so the processed book's `external_theorems.txt` holds every spelling a chapter can cite. Found 2026-11-28 on the join (two Peano lemmas, 27 chapters of IncubatorGauss1–3 and IncubatorFTA1 unresolved); latent in the hash engine, whose runs never cite these lemmas in an incubator. Theorems proved by earlier batches (`provedTheorems`) take the same compile path; their installed spellings are not exported.
- **Pipeline isolation suspect.** A Gauss incubator config change affected Peano CE — see. Root cause not yet isolated.

### Suspected fragility

- **`incubator_mode` / `ban_disintegration` / `compressor_mode` interplay.** `allow_multiplication` and `multiplyImplication` were retired in `D-1267`. `ban_disintegration` is the single gate for every disintegration-shaped prover path; every new incubator-side config should explicitly state `ban_disintegration`.
- **`head-in-wholeExpressions` short-circuit.** The path where `addTheoremToMemory` admits a head already known from anchor disintegration is incubator-specific. A refactor that changes the anchor-disintegration timing could silently break this.
- **Incubator results' propagation to CE.** The pipeline from incubator proved_theorems → the `simple_facts/*.txt` tables goes through `python/incubator_to_simple_facts.py`. That script's j-copy logic is documented only in the script; any change in anchor layout requires coordinated updates to both.

### Not exercised by tests

- **Anchor 4** (older anchor variant). 45 regressions exist for Anchor 4 relative to earlier runs (per ). Not prioritised for fix, but worth noting as "once-worked, now doesn't".
- **Batch sequencing.** The Incubator → Peano → Gauss sequence is the canonical run. Re-ordering (e.g. Gauss → Incubator) is not tested; the inter-batch external-theorem loading may depend on order.

---

## Open questions

- **OPEN-19 — RESOLVED (corrected 2026-10-31).** The name-copy strategy in [`incubator_to_simple_facts.py`](../../../python/incubator_to_simple_facts.py) (`_expand_with_copies`): every value position of every fact takes every letter of `fact_variable_kinds` (Peano `i`, `j`; Gauss `i`, `j`, `k`), not only facts with repeated values; an operator row must contain an `i` and carry pairwise distinct names (an operator row the letters cannot name distinctly, such as 0+0=0 with two letters, is kept in its all-i form), and no letter other than `i` may occur more than `max_j` = 2 times. Two anchor lines are written: the `j` form (`_make_anchor_with_copies`) and the `i` form that the CE rule's renamed anchor premise matches. **Status (2026-11-25).** Run `main` sets the one letter `i`: every number has one name, one anchor line is written, and the filter copies the conjecture's rule instead (D-853; [`03_ce_filter.md`](03_ce_filter.md#one-name-per-number)). The name copies remain for tables with several letters.
- **OPEN-20 — RESOLVED (corrected 2026-11-05).** `compressed_out_theorems.txt` holds every theorem a compressing batch removed: the compressor's removed pool rows, the **eliminated external theorems** (theorems from `compressed_external_theorems.txt` that the compressor determined were redundant) and the OR-consumed parents. Written at [`compressor.cpp`](../../../GL_Quick_VS/GL_Quick/src/compressor.cpp); appended to at [`run_modes.cpp`](../../../GL_Quick_VS/GL_Quick/src/run_modes.cpp) via *"Append eliminated externals to compressed_out_theorems.txt"*. Purpose: audit trail — "what did the compressor remove?" Referenced by [`run_modes.py`](../../run_modes.py) (Python orchestrator). Main pipeline has no equivalent because its `compressed_external_theorems.txt` is rebuilt each run rather than accumulated.

---

## See also

- [`10_pipeline/03_ce_filter.md`](03_ce_filter.md) — downstream consumer of the `simple_facts/*.txt` tables.
- [`10_pipeline/04_prover.md`](04_prover.md) — shared prover engine.
- [I-7](../30_invariants.md#i-7) — Pass B gate in incubator mode.
-,.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
