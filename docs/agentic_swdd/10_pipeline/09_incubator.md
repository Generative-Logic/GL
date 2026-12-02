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
| `ban_disintegration` | `true` (no Pass B — ground-level facts don't need it; the back-reformulation of operator heads still runs, since `TheoremPublisher::tryBackReformulateOperatorHead` checks only `incubator_mode`) | `false` (needs Pass B for ES2 / interval body disintegration) | `false` |
| `allow_multiplication` | `false` (required: an incubator batch matches rules by the join engine, which reads every rule as written; the parameter load asserts it, `ProverInitialization::initialize`) | `false` (§4.1 must not multiply) | `false` (multiplyImpl off in plain main) |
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

Used to be the master flag. As of 2026-04-29 it no longer gates Pass B (that's `!ban_disintegration` — see [I-7](../30_invariants.md#i-7)) and no longer gates `multiplyImplication` (that's `allow_multiplication`). It selects the inference engine: an incubator batch matches rules by the join engine on the processor, every other batch by the hash engine (`ProverParameters::inference_engine`, derived at the parameter load; [D-862](../40_decisions.md#d-862)), and phases 1 and 3 follow the engine: canonical forms only, no variable, anchor or rule copies ([D-863](../40_decisions.md#d-863)). An incubator batch that bans disintegration installs no admission-marker or demand variants: it never admits a witness, so their requests would be lost ([D-867](../40_decisions.md#d-867)). What it further governs: the `head-in-wholeExpressions` check path inside `addTheoremToMemory`, the compressor skip in `run_modes::fullRun`, the operator-head reformulation in integration ([`proof/proof_grid_builder.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/proof_grid_builder.cpp)), the relaxed-tempArgs assert at [`memory_infra/lb_arena.hpp`](../../../GL_Quick_VS/GL_Quick/src/memory_infra/lb_arena.hpp), and several conjecturer behaviors (repeat-arg uniqueness, op-head reformulation, OR-generation suppression).

`ban_disintegration` now governs every disintegration-shaped path in the prover: Pass B at [`prover.cpp`](../../../GL_Quick_VS/GL_Quick/src/prover.cpp), theorem reformulation at [`proof/theorem_publisher.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/theorem_publisher.cpp) (`reformulateTheorem`; the incubator's back-reformulation of operator heads, `tryBackReformulateOperatorHead`, is gated by `incubator_mode` alone), hypothetical disintegration at [`prover.cpp`](../../../GL_Quick_VS/GL_Quick/src/prover.cpp), and necessity-for-equality-hypo at [`prover.cpp`](../../../GL_Quick_VS/GL_Quick/src/prover.cpp). The collapse from a brief two-flag split (`ban_disintegration` + `allow_disintegration`) is documented in [D-28](../40_decisions.md#d-28).

### Mail topology — incubator-derived rules reach only the anchor LB

Every incubator conjecture starts with the anchor premise, so the root sentinel has one child — the anchor LB `(AnchorIncubatorN[…])`, which holds every conjecture goal — and every other LB (premise LBs of nested conjectures, contradiction twins) hangs below it. Ordinary single-premise rules are `anchor → fact`: the anchor LB fires them and mails the heads down through its per-step delta, avoiding redundant rule installation below it. Positive anchor-to-anchor bridges are different: copied source anchors are created only in descendant LBs, so their bridge rules must also reach those consumers.

Under [D-332](../40_decisions.md#d-332) / [I-220](../30_invariants.md#i-220) an LB strictly below the anchor LB registers its mail ancestors only up to the anchor LB (`collectMailAncestors`), never the root sentinel. The root's log — the in-run compacts of the deferred-compaction drain, the `updateGlobalSingleChapter` / `updateGlobal` theorem-origin rows, and the load-time batch of theorems proved by earlier incubator batches — therefore has one reader, the anchor LB, at the unchanged two-cycle / burst-1 timing.

**Anchor bridges and nested incubator-derived rules go below the anchor too.** `anchorOnlyRule` keeps at the anchor LB single-premise theorems whose head is not a positive anchor, and the two-premise "evaluation facts" (operator second premise, equality head connecting the operator's output to an anchor slot value — the operator premise is derivable at the anchor; a theorem loaded from an earlier incubator batch keeps that batch's anchor as its first premise). A positive `Anchor* → Anchor*` bridge and any other nested shape (`anchor → (EnumerationSet3[…] → interval[…])` and the like) are stored in the anchor LB's log — at load via `broadcastTheorems`'s `nestedStore`, in-run via the compaction drain's second `mailOut` deposit — so the premise LBs below the anchor receive them. The bridge fires normally on the copied batch anchor and records an `implication` origin for the copied external anchor. The existing `axed_anchor_exception` controls admission of that positive head; routing neither synthesizes a copy nor bypasses that gate.

**The externals are not narrowed.** The externally provided theorems (the hand-written pool lemmas: fold, sequence, the ES2 / ES3 rules) are multi-premise and fire in the premise LBs below the anchor with those LBs' own premises; the ES2 / ES3 LBs compute their results from them. `broadcastTheorems` therefore stores the externals batch in the anchor LB's log (`incubatorAnchorLb`, `store` parameter) and self-injects the anchor LB, so the anchor LB and every LB below it receive the externals exactly as before. The D-29 gate's clause (2) keeps filtering the disintegration of those external-rule firings by a local premise.

**The history still reaches every LB.** A chapter below the anchor (a contradiction twin's, typically) walks theorem → `expansion` → compact → `compilation`, and the compacts' `compilation` rows and the `theorem` rows ride only the root's log. The anchor LB therefore relays every origin row of its status-3 absorb into its own `mailOut.exprOriginMap` (`relaysAbsorbedHistory`, the routing-mail origin merge in `standardProcessing`): its descendants receive one cycle later exactly the rows the root's log used to deliver — process documentation only (Rule 16 / I-44), never a statement.
### Shared anchor facts — a batch that bans disintegration

In an incubator batch that bans disintegration (`ProverParameters::shared_anchor_facts`, derived at the parameter load; IncubatorGauss3, which disintegrates, is the exception) the anchor LB no longer mails its facts to every LB below it ([D-868](../40_decisions.md#d-868), [I-402](../30_invariants.md#i-402)).

- **Store.** At the anchor LB's commit seams `commitAnchorMailThroughStore` splits its outgoing mail (`SharedFactStore::divert`, [`logical_block/shared_fact_store.hpp`](../../GL_Quick_VS/GL_Quick/src/logical_block/shared_fact_store.hpp)). Rule carriers and positive equalities stay mail. Every other statement becomes a fact of the process-wide `sharedFactStore`: its join row in the shared name space of the mail string table, and one detached blob in the mail log with the statement, its levels, its relay flag and one derivation.
- **Intake.** Every LB below the anchor (`Memory::readsSharedFacts`) runs `SharedFactIntake::run` in phase 1 between the mail pull and the absorb ([`logical_block/shared_fact_intake.cpp`](../../GL_Quick_VS/GL_Quick/src/logical_block/shared_fact_intake.cpp)). It delivers into the LB's inbox the facts that negate one of its statements, the facts that are its goals, and the facts of every complete binding of a rule it reads that holds a local row of the LB (a local rule needs none). A fact naming a member of one of the LB's classes is read in canonical form, as a row of the LB's own. The unchanged absorb registers what was delivered.
- **Wake.** The quiescent-skip predicate of `proveKernel` sweeps such an LB while the store holds more facts than at its last intake. An LB whose last burst changed nothing and that pulled no mail reads only the newer facts (`SharedFactIntake::newFactsOnly`).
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

The `(1)`-typed args are the ones `multiplyImplication` considers for Bell partitions, and the ones `createMapAnchor` computes permutation tables for. With 16 such args, the `leftMax = 16` in `createMapAnchor`, and the memory footprint is governed by `right = max_values_for_uncomb_def_sets + max_values_for_def_sets`. **`right > 3` causes RAM explosion** — see [Conjecturer](#conjecturer-config-differences) below.

---

## ConfigIncubatorPeano1/2.json — config differences

IncubatorPeano1 uses `AnchorIncubator15` (numbers 0..15), IncubatorPeano2 `AnchorIncubator3` (0..3). Each enumerates single atoms over its anchor with `in`, `=`, `fXY`, `inSequence` (count 1 each), `in2` (2) and `in3` (5); every other MPL has count 0. A slot rule keeps `id` out of the function slot of `in2` and of `inSequence` (compiled to the `patterns_to_exclude` rows `\(in2\[\d+,\d+,8\]\)` and `\(inSequence\[\d+,\d+,8\]\)`).

**`inSequence` facts ([D-623](../40_decisions.md#d-623)).** The single-expression path applies no definition-set caps, so `inSequence[N,iK,s]` is conjectured for every number `iK` of the anchor: proved for K ≥ 1 (the witness is i(K−1)), disproved for K = 0. Like every single-chapter incubator result, the disproof `!(inSequence[N,i0,s])` (0 is not a successor) enters the Peano fact tables, where the counterexample filter uses it against Peano conjectures that need 0 to be a successor. It replaces the universal rows `(>[x](in[x,N])!(in2[x,0,s]))` that `incubator_to_simple_facts.py` used to write by hand.

Key fields for the conjecturer:

- `min_number_simple_expressions = 1` — enables the preliminary nse=1 pass (the main pipeline uses `2`). This is how the incubator produces `(>[...](Anchor[...])(single_head))` conjectures that the main pipeline would skip.
- `max_values_for_uncomb_def_sets` + `max_values_for_def_sets` — controls the `createMapAnchor` memory footprint. Both typically small (≤ 3).

---

## Conjecturer config differences

The incubator triggers the conjecturer's nse=1 path (`singleExprAnchorConnection`) — which:

- Skips the pre-combination filters (`check_def_sets`, `max_number_args_expr`).
- Skips the operator-head checks (`check_input_variables_theorem_operator_head`, `evaluate_operator_exprs2`) that assume nse ≥ 2.
- Keeps `check_input_variables_order`, `pattern_in_conjecture`, `control_equality`.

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

Incubator-only transformation. An operator-equality theorem of the form `(=[+[a,b], c])` is rewritten into the direct operator form `(in3[a,b,c,+])`. Tagged `incubator back reformulation` (see [verifier.py](../../verifier.py)).

---

## History off in run `main`

The six incubator configs of run `main` have the prover parameter `trackHistory` off (run page: *Keep history*; [D-884](../40_decisions.md#d-884)). An incubator batch then proves the same theorems and writes its theorem rows, from which `incubator_to_simple_facts.py` builds the fact tables of the counterexample filter; it stores no history, so the run writes no incubator proof graph: no raw proof chapters, no processed graph, no incubator book and no incubator verifier pass (`run_modes.family_tracks_history`; the run prints one line that says so). The batches of one graph family must agree on the setting (asserted), so it is switched for all six incubators together. Ticking *Keep history* in the six configs brings the history, the book and the verifier pass back; every passage of this chapter about the incubator's proof graph, book and verification describes such a run.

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

- **`allow_multiplication` / `incubator_mode` / `ban_disintegration` / `compressor_mode` interplay.** Four flags now, after the brief introduction-and-collapse of `allow_disintegration` on 2026-04-29 (see [D-27](../40_decisions.md#d-27), [D-28](../40_decisions.md#d-28)). `ban_disintegration` is the single gate for every disintegration-shaped prover path; `allow_multiplication` is a separate gate for `multiplyImplication`. Risk reduced but not gone: a misconfiguration that sets `ban_disintegration=false` while `incubator_mode=true` (e.g. `ConfigIncubatorGauss1.json`) is now intentional rather than accidental, but the orthogonal flags multiply the test-matrix surface — every new incubator-side config should explicitly state `ban_disintegration` and `allow_multiplication` (which an incubator batch must have off; the parameter load asserts it).
- **`head-in-wholeExpressions` short-circuit.** The path where `addTheoremToMemory` admits a head already known from anchor disintegration is incubator-specific. A refactor that changes the anchor-disintegration timing could silently break this.
- **Incubator results' propagation to CE.** The pipeline from incubator proved_theorems → the `simple_facts/*.txt` tables goes through `incubator_to_simple_facts.py` (441 lines). That script's j-copy logic is documented only in the script; any change in anchor layout requires coordinated updates to both.

### Not exercised by tests

- **Anchor 4** (older anchor variant). 45 regressions exist for Anchor 4 relative to earlier runs (per ). Not prioritised for fix, but worth noting as "once-worked, now doesn't".
- **Batch sequencing.** The Incubator → Peano → Gauss sequence is the canonical run. Re-ordering (e.g. Gauss → Incubator) is not tested; the inter-batch external-theorem loading may depend on order.

---

## Open questions

- **OPEN-19 — RESOLVED (corrected 2026-10-31).** The name-copy strategy in [`incubator_to_simple_facts.py`](../../incubator_to_simple_facts.py) (`_expand_with_copies`): every value position of every fact takes every letter of `fact_variable_kinds` (Peano `i`, `j`; Gauss `i`, `j`, `k`), not only facts with repeated values; an operator row must contain an `i` and carry pairwise distinct names (an operator row the letters cannot name distinctly, such as 0+0=0 with two letters, is kept in its all-i form), and no letter other than `i` may occur more than `max_j` = 2 times. Two anchor lines are written: the `j` form (`_make_anchor_with_copies`) and the `i` form that the CE rule's renamed anchor premise matches. **Status (2026-11-25).** Run `main` sets the one letter `i`: every number has one name, one anchor line is written, and the filter copies the conjecture's rule instead (D-853; [`03_ce_filter.md`](03_ce_filter.md#one-name-per-number)). The name copies remain for tables with several letters.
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
