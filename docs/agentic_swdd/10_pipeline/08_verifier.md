<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Pipeline · Stage 8 — Verifier `[DRAFT]`

> **Input:** a processed graph's `*.txt` (chapters + `global_theorem_list.txt` + `external_theorems.txt`; in the pipeline the view's `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/`) + the `GL_binaries/GL_binary_<Tag>.json` of the nearest folder above the graph that holds `GL_binaries` (the view's) + the run's `ConfigVisu.json` (the config folder named by `GL_CONFIG_DIR`; on its own, the nearest `configs` above the graph, the run's, `_run_folder_of`).
> **Output:** stdout — a ~41-line tally of per-tag success/failure counts + a final "airtight" or "FAILED" line.
> **Owner:** `verifier.py` (over 9,000 lines).
> **Entry:** `main` at [`verifier.py`](../../../python/verifier.py), which parses CLI arguments (positional `base_dir`, repeatable `--include-globals PATH`), calls `run_verifier(base_dir, extra_global_lists)` at [`verifier.py`](../../../python/verifier.py), then `print_report(state)` at [`verifier.py`](../../../python/verifier.py).
>
> **CLI surface (D-35).**
> - `python python/verifier.py files/runs/main/proof_graphs/ENT2/processed_proof_graph` — verify the main pipeline output of run main's branch ENT2 (`proof_graphs/HWD1/` holds branch HWD1's). Without an argument the verifier reads its historical default `files/runs/main/processed_proof_graph/`, a folder of the earlier shared layout that runs no longer write (see *Weaknesses*).
> - `python python/verifier.py files/runs/main/proof_graphs/ENT2/incubator/processed_proof_graph --include-globals files/runs/main/proof_graphs/ENT2/processed_proof_graph/global_theorem_list.txt` — verify the incubator output, unioning the main pipeline's global theorem registry into the incubator's so cross-batch theorem citations resolve.
> - `--include-globals` is repeatable; entries are unioned in order with local-batch entries taking precedence on key collisions.

---

## What this stage does

The verifier is the external proof checker. It consumes the same data the customer-facing HTML export consumes (the *processed* proof graph), and for each chapter, re-checks every proof step against the claim of its tag.

**Core principle: independence.** The verifier has its own copies of the algorithms it needs — disintegration, normalisation, reformulation checks, digit-arg/immutable-arg computation. It does **not** import from `expression_utils.py` or from any prover code. It does import a few helpers from `proof_export`, the Lean exporter's package: the MPL parser `mpl.parse_mpl`, `or_introduction.match_or_introduction`, a `conjunction_refutation` routine and `contraposition.validate_auxiliary_scopes`; a bug there can affect the verifier and the Lean export together. This separation is the entire point: if the prover and the verifier share a bug, they can't catch each other.

Invariant [I-16](../30_invariants.md#i-16) is absolute: never weaken a verifier check to "pass a test". A failure is a real bug, not a false positive.

---


**Batches without history.** A graph family (main or incubator) whose batches prove with the prover parameter `trackHistory` off writes its theorem list but no chapter; `run_modes.full_run` then skips this stage for that family (`family_tracks_history`, [D-656](../40_decisions.md#d-656)). The incubator batches of run `main` are such batches ([D-884](../40_decisions.md#d-884)): a run of `main` does not verify an incubator graph.

## Output — per-tag and meta-check tallies

`print_report(state)` at [`verifier.py`](../../../python/verifier.py) emits a fixed-format report:

```
theorem goal reached                         success N, failure M
implication                                  success N, failure M
expansion                                    success N, failure M
...
(33 TAG_CHECKERS tags + the meta counters that recorded at least one event)
...
(final summary line — one of:)
   N checks, 0 failures — airtight.
   Verifier: N checks, M FAILED.
```

Column width: `W = 44`. The tag name is left-justified to 44 chars, followed by `success <count>, failure <count>`.

Row composition on a typical run: 1 (`theorem goal reached`) + 34 (TAG_CHECKERS in dispatch order) + ~9 meta counters that were hit (`self-reference`, `anchor handling trace`, `contradiction trace`, `vacuous truth trace`, `origin`, `definition set consistency`, `bound variable uniqueness`, `origin chain termination`, `operator registry consistency`, `theorem usage termination`, `chapter coverage`) + 1 headline ≈ 45 rows. Meta counters not hit on a given run are omitted, so the row count drifts with chapter shape.

The command line exits with status 1 when any row reports a failure and 0 when the headline says airtight, so scripts and CI can rely on the status as well as on the headline ([D-455](../40_decisions.md#d-455)). It refuses to start under `python -O` or `PYTHONOPTIMIZE` (status 2), which would remove the assert statements several checks rely on ([D-454](../40_decisions.md#d-454)).

**On a clean release run, every row reports `failure 0`.** In-flight FTA-ladder branches (e.g. ) regularly have non-zero failures — these indicate the rung currently being worked on, not regressions against the release baseline. for the reference clean counts.

---

## TAG_CHECKERS — the registry

At [`verifier.py`](../../../python/verifier.py), `TAG_CHECKERS` maps 39 distinct tags to 38 checker functions. `implication grouping` and `contraposition` share their strict auxiliary checker. The historical `equalize variable` alias is retired; `multiplied from` remains active.

| Tag | Checker | File |
|---|---|---|
| `zoom in` | `check_zoom_in` | [`verifier.py`](../../../python/verifier.py) |
| `implication` | `check_implication` | [`verifier.py`](../../../python/verifier.py) |
| `implication composition` | `check_implication_composition` | [`verifier.py`](../../../python/verifier.py) |
| `implication grouping` | `check_contraposition_auxiliary` | [`verifier.py`](../../../python/verifier.py) |
| `contraposition` | `check_contraposition_auxiliary` | [`verifier.py`](../../../python/verifier.py) |
| `expansion` | `check_expansion` | [`verifier.py`](../../../python/verifier.py) |
| `helper formulation` | `check_helper_formulation` | [`verifier.py`](../../../python/verifier.py) |
| `compilation` | `check_compilation` | [`verifier.py`](../../../python/verifier.py) |
| `disintegration` | `check_disintegration` | [`verifier.py`](../../../python/verifier.py) |
| `definition projection` | `check_definition_projection` | [`verifier.py`](../../../python/verifier.py) |
| `task formulation` | `check_task_formulation` | [`verifier.py`](../../../python/verifier.py) |
| `equality1` | `check_equality1` | [`verifier.py`](../../../python/verifier.py) |
| `equality2` | `check_equality2` | [`verifier.py`](../../../python/verifier.py) |
| `symmetry of equality` | `check_symmetry_of_equality` | [`verifier.py`](../../../python/verifier.py) |
| `symmetry of inequality` | `check_symmetry_of_inequality` | [`verifier.py`](../../../python/verifier.py) |
| `equality contraposition` | `check_equality_contraposition` | [`verifier.py`](../../../python/verifier.py) |
| `recursion` | `check_recursion` | [`verifier.py`](../../../python/verifier.py) |
| `theorem` | `check_theorem_tag` | [`verifier.py`](../../../python/verifier.py) |
| `reformulation for integration and` | `check_reformulation_for_integration_and` | [`verifier.py`](../../../python/verifier.py) |
| `reformulation for integration >[bound]` | `check_reformulation_for_integration_bound` | [`verifier.py`](../../../python/verifier.py) |
| `reformulation for integration >[]` | `check_reformulation_for_integration_empty` | [`verifier.py`](../../../python/verifier.py) |
| `reformulation for integration flattened` | `check_reformulation_for_integration_flattened` | [`verifier.py`](../../../python/verifier.py) |
| `expansion for integration` | `check_expansion_for_integration` | [`verifier.py`](../../../python/verifier.py) |
| `premise element` | `check_premise_element` | [`verifier.py`](../../../python/verifier.py) |
| `validity name` | `check_validity_name` | [`verifier.py`](../../../python/verifier.py) |
| `anchor handling` | `check_anchor_handling` | [`verifier.py`](../../../python/verifier.py) |
| `reformulated from` | `check_reformulated_from` | [`verifier.py`](../../../python/verifier.py) |
| `variable copy` | `check_variable_copy` | [`verifier.py`](../../../python/verifier.py) |
| `externally provided theorem` | `check_externally_provided_theorem` | [`verifier.py`](../../../python/verifier.py) |
| `incubator back reformulation` | `check_incubator_back_reformulation` | [`verifier.py`](../../../python/verifier.py) |
| `multiplied from` | `check_equalize_variable` | [`verifier.py`](../../../python/verifier.py) |
| `contradiction` | `check_contradiction` | [`verifier.py`](../../../python/verifier.py) |
| `or disintegration` | `check_or_disintegration` | [`verifier.py`](../../../python/verifier.py) |
| `or convergence` | `check_or_convergence` | [`verifier.py`](../../../python/verifier.py) |
| `or branch proven` | `check_or_branch_proven` | [`verifier.py`](../../../python/verifier.py) |
| `or branch assumption` | `check_or_branch_assumption` | [`verifier.py`](../../../python/verifier.py) |
| `vacuous truth` | `check_vacuous_truth` | [`verifier.py`](../../../python/verifier.py) |
| `or theorem` | `check_or_theorem` | [`verifier.py`](../../../python/verifier.py) |
| `or elimination` | `check_or_elimination` | [`verifier.py`](../../../python/verifier.py) |

`definition projection` is an additional processed-only rule with one actual source in exactly the same namespace. Positive conjunction definitions and product projections are its complete grammar. The checker shares a structural planner with certificate construction; Lean independently checks the emitted direct proof term. No origin exemption, witness generation or scope widening is added. See the [rule contract](../20_core_concepts/08_proof_tags.md#definition-projection).

### Contradiction-scope assumptions

`check_task_formulation` accepts a row below `main` only at a contradiction scope, the namespace whose last `_boundary_`-delimited payload is `contradiction_<P>`, and only when the row's expression is the negation of the product `P`, a double negation cancelled: `S` for a negated product `P = !S` (negated-compound integration), `!P` for a positive product `P` (the existence head of an induction step block, [D-1014](../40_decisions.md#d-1014), [I-413](../30_invariants.md#i-413); I-16-consented). Any other row there, the product itself included, fails, as does a row below `main` at any other scope. The other checks needed no change for the positive product: the four-field `check_contradiction` compares the row's expression with the payload's product verbatim, the `contradiction trace` computes the seed with the same rule, `contradiction` is exempt from `origin`, and `bound variable uniqueness` reads cells only. Tests: `tests/test_verifier_contradiction.py` (both polarities, their rejected twins, a nested negated-compound scope inside a positive one, and a chapter that passes every scope check).

### Goal-carrying subproof namespaces

**Compact-first integration rows ([D-503](../40_decisions.md#d-503), I-16-consented).** An integration rule's row may state its compact `(implication<N>[…])`: `_integration_rule_line` replaces it by the compact's expansion (`_expand_implication_compact`: the signature formals take the actual arguments positionally, every bound placeholder a fresh `__b<k>`) before the `reformulation for integration` checkers run, and `check_expansion` accepts an introduction compact citing the compact of the rule it serves (the introduction's premise is one disjunct of the rule's OR premise). `check_reformulation_for_integration_flattened` accepts head binders standing at argument positions of the goal template (`_flat_template_renaming`, the disjunct rules of [D-508](../40_decisions.md#d-508)); witness matching runs on the remaining binders. Tests: `tests/test_verifier_integration_compacts.py`.

**Or-element polarity awareness ([I-175](../30_invariants.md#i-175), I-16-consented).** Or-compact elements carry each disjunct's true sign, so the helper `_negate_expr` (double-negation cancellation, the Python twin of `negateScratch`) backs every element negation: `_build_or_from_elements` and `_build_or_subimpls_from_elements` build conjuncts/premises through it, `_check_or_disintegration_implication` computes its expected exclusion premises through it (lockstep with the producer's `negateScratch`), and `check_or_branch_assumption` recovers the disjunct as `_negate_expr(line.expression)` — a NEGATED disjunct's assumption row is its bare positive core, so the former leading-`!` requirement is gone and the branch-namespace payload parser accepts a `!`-headed asserted leaf.

**Disintegration compound at an ancestor scope (`D-341`, I-16-consented).** `check_disintegration` accepts `rest[1]` (the compound's scope) equal to `line.namespace` OR a strict `_boundary_`-aware ancestor of it (`_ns_matches_or_strict_prefix`), and `_check_existence_disintegration` collects the sibling rows at `line.namespace` (with `rest[0]`/`rest[1]` naming the same compound and scope). The expansion row is still located at the compound's scope. The producer is the ancestor-park release (a `main`-scope park released into an or branch with its `main` provenance copied); a sibling or descendant compound scope is still rejected. Tests: `tests/test_verifier_structural.py::test_disintegration_compound_at_ancestor_scope_accepted` / `…_existence_siblings_at_product_scope` / `…_sibling_scope_compound_rejected`; the descendant-compound rejection test stays.

`check_premise_element` accepts a namespace whose LAST `_boundary_`-delimited payload is either the bare compact `cleanSig` (legacy / statement-driven subproof scopes) or the goal-carrying `<goal>_subproof_<cleanSig>` form ([I-170](../30_invariants.md#i-170)), parsed by `verifier.py::_split_subproof_payload` — the Python twin of the prover's `splitSubproofPayload`. The bare half must equal `cleanSig` EXACTLY; the goal half is validated structurally (optionally-negated balanced group + the exact separator) but deliberately NOT matched against the chapter's rows: a subproof's compact statement at main is shared, so a chapter proving a DIFFERENT goal may legitimately cite machinery owned by another goal. `check_validity_name` needs no change — the scoped-goal closure deposits the STRIPPED bare compact. The three OR-family checkers (`or disintegration` / `or branch proven` / `or branch assumption`) still reconstruct bare `orint_`/`ordis_` namespaces: a goal-carrying orint scope on MAIN cannot occur in the current pipeline (OR branches spawn at subproof scopes), and if a future batch mints one into a chapter these checkers fail LOUDLY — the deliberate I-16 posture until a real case exists to extend them against.

**Validity name accepts any expansion of its compact in its namespace ([D-1053](../40_decisions.md#d-1053), I-16-consented).** A `validity name` row states a compact (`line.expression`) and the head it expands to (`rest[0]`). `check_validity_name` looks at every `expansion for integration` row in the row's own namespace whose `rest[0]`, with the `_integration_goal` postfix stripped, is that compact, takes the head of each one's stripped left side (`disintegrate_implication_head`), and passes when one of these heads equals `rest[0]`. It fails when `rest` is empty, when the row's namespace has no expansion row of the compact, and when no such expansion row has that head; an expansion of the compact in another namespace is no candidate. A chapter can hold two expansions of one compact goal with different bound names: the base chapter of an induction holds the parent block's expansion (`repl_lev_3_*`) and the base block's (`repl_lev_4_*`), and the validity-name row cites the head of the one its proof closed.

### Validity matching on dep cells

Each checker that compares a row's dep validity to a stored validity uses **exact `==`** equality where possible. Per `D-56`, `buildStack` emits every chapter cell (`row[1]` and every dep cell) at the **closest-to-`main` ancestor of the requested validity for which an origin entry exists in the emitting LB's `exprOriginMap`**, so a row's `row[1]` and each cited dep's recorded validity are already at the same lifted scope by construction. The `_ns_matches_or_strict_prefix` helper at `verifier.py` is consumed by **four checkers**: `check_implication` (the validity-stack deposit pair-check), `check_disintegration`, `check_equality1`, and `check_equality2` — the latter two because the source/target validity relationship is on the *expression* side of an equivalence-class rewrite, not the rule-application side. The helper requires `tgt_ns == src_ns` or `tgt_ns == src_ns + "_boundary_" + …` (separator-aware ancestor); a bare byte-prefix that does not respect the `_boundary_` separator is rejected.

**Earlier generic ancestor-history copy (superseded by zoom in).** The recorder copies every stored origin row with dependencies left at their original scopes. This repair makes no verifier changes: same-scope-only and tag-specific checks remain active, and any resulting failures are retained for individual maintainer review. The chapter walker also preserves the deepest OR-branch boundary when lifting origins; it cannot be assumed to lift every copied row back to the parent.

**Zoom in.** `check_zoom_in` validates an unchanged expression, exactly one source pair, strict ancestor scope, and the presence of that exact pair as a chapter row. It does not exempt the row from ordinary origin/type/cycle checks. This is a new tag-specific check; existing derivation-tag scope rules remain unchanged.

**Per-tag structural contracts.** The exact `rest`-field shape each checker expects is documented in [`20_core_concepts/08_proof_tags.md`](../20_core_concepts/08_proof_tags.md). Key examples to watch when authoring new origins:

- `equality1` — `rest[0]=source_expr`, `rest[1]=source_ns`, interleaved `(eq, ns)` pairs thereafter. Minimum `len(rest)=4`, even length. The source and each equality may be in the row's namespace or a strict ancestor scope. Every cited equality must be exactly a positive equality `(=[a,b])`, and source and result must be simple atoms (atom, negated atom, equality or negated equality) of the same polarity, operator and arity (`_simple_atom`, `_equality_args`); `equality2` and the two symmetry tags likewise require exact (negated) equalities. See [`08_proof_tags.md#equality1`](../20_core_concepts/08_proof_tags.md#equality1).
- `equality contraposition` — `line.expression` is `!(=[a,b])` with `a!= b` (`_equality_args(..., negated=True)`) and `rest` holds `[pos_expr, pos_ns, neg_expr, neg_ns]` (`len(rest)==4`), where `pos_expr` and `neg_expr` are simple atoms (`_simple_atom`) of opposite polarity, identical non-`=`, non-`Anchor*` core and arity, agreeing at all argument slots except one where `(pos_arg, neg_arg) == (a, b)`. Both source scopes must equal or strictly `_boundary_`-prefix `line.namespace`. Verified by `check_equality_contraposition`.
- Every tag's `rest` alternates `(expr, ns)` — odd-length `rest` is silent-reject by the length check in every checker. See the [row-shape recap](../20_core_concepts/08_proof_tags.md#row-shape-recap).
- An unknown origin tag (not in `TAG_CHECKERS`) is treated as 1 failure per occurrence — `<unknown:tag>` row in the verifier summary. Reusing an existing tag whose structural contract fits is safer than adding a new tag (which requires `verifier.py` modification — see [I-16](../30_invariants.md#i-16)).

**Non-checker (meta) categories** tracked and validated outside the `TAG_CHECKERS` dispatch:

- `self-reference` — error counter; increments when a chapter cites its own theorem as a justification (a `theorem`-tagged row whose expression equals the chapter's target).
- `anchor handling trace` — per-step chain of `_copy` variable rewrites produced by `anchor handling`. Every user row that mentions a `_copy` var in its rest sources must trace back to an `anchor handling` row. A chapter may legitimately carry SEVERAL handling rows — the producer guarantees one copied-anchor variant per LB, and a chapter aggregates rows fired at several LB depths, each citing its own variant; copy variables are collected from the union of all handling rows' args, and the walk's same-variable follow restriction makes each chain terminate only at a root that mints the variable. (The former `anchor handling uniqueness` counter — at most one handling row per chapter — is retired, D-263.)
- `contradiction trace` — chapter-local origin-chain walk; at least one of the two contradicting ingredients in a `contradiction` row must trace back to the row's seed. For the legacy six-field LB shape the seed target is a `task formulation` row whose expression is the cited `cleanOp`. For the scope-carrying four-field reductio shape (sequenced-ordis campaign) the target is the child scope's OWN seed row: a `contradiction_<P>` payload traces to the scope's `task formulation` of the negation of the product `P` (the positive `S` for `P = !S`, `!P` for a positive `P`); an `ordis_<sig>_(<disjunct>)` payload traces to the branch's `or disintegration` row for the disjunct.
- `vacuous truth trace` — chapter-local origin-chain walk added by commit. At least one contradicting ingredient in a `vacuous truth` row must trace back to the recursion-hypothesis cited in `rest[4..5]`. Counter reports success/failure separately from `vacuous truth` itself; a failing trace means the LB's vacuous-truth claim is unsound even if the `check_vacuous_truth` structural check passes. Pairs with the prover-side `mb.level`-in-ingredients gate to prevent induction-step LBs from collapsing on anchor-only contradictions. See [`08_proof_tags.md#vacuous-truth`](../20_core_concepts/08_proof_tags.md#vacuous-truth).
- `origin` — every dependency cited in a row's `rest` (at even indices) must resolve: either to a chapter-local left-side expression, an `_integration_goal`-postfixed placeholder, a positive equality of one name with itself (reflexivity), an exempt tag, or (for `implication` / `multiplied from` / `reformulated from` at `rest[0]`) the global theorem registry / external theorems. Full algorithm: [`origin` meta-check](#origin-meta-check).
- `definition set consistency` — D-41 per-row variable-port type-consistency check. Every expression in every row is parsed; shared variable names across child sub-trees must agree on type label. See [`definition set consistency` meta-check](#definition-set-consistency-meta-check).
- `bound variable uniqueness` — per-row check (`check_bound_variable_uniqueness`): every expression cell (the derived expression and each `rest[i]` at even indices) binds each name at most once along each chain of nested implications; sibling implications bind independently. A rebinding, an unterminated binder list or unbalanced parentheses fails. [I-290](../30_invariants.md#i-290).
- `origin chain termination` — chapter-local cycle detection on the origin graph via iterative WHITE/GRAY/BLACK depth-first search. Every (expression, namespace) node on a back-edge is recorded as a failure.
- `operator registry consistency` — I-23: every spontaneous compact-operator name (`implication<N>`, `existence<N>`, `or<N>`, `and<N>`) must encode the same operator across every binary that carries it. See [Operator-registry consistency (I-23)](#operator-registry-consistency-i-23).
- `theorem usage termination` — global (cross-chapter) cycle detection on the theorem-usage graph: edge A → B when the chapter of theorem A cites theorem B. One record per chapter-owning theorem; a failure means the theorem's proof is transitively grounded in itself while every per-chapter check passes. See [`theorem usage termination` meta-check](#theorem-usage-termination-meta-check).

---

## Key helper algorithms

Independent copies of algorithms the verifier needs. These must stay in sync with the C++ side *semantically*, but are not allowed to *call* any C++ code or share implementation.

| Function | File | Role |
|---|---|---|
| `disintegrate_implication_head` | [`verifier.py`](../../../python/verifier.py) | Peel all `(>[vars](premise)(body))` layers; return innermost conclusion as-is (no renaming). |
| `disintegrate_implication_full` | [`verifier.py`](../../../python/verifier.py) | Peel all layers; return `(premises_list, head)`. |
| `_normalize_expr_list` | [`verifier.py`](../../../python/verifier.py) | α-rename every variable name (`_is_variable_name`; anchors' slot names stay) across a list of expressions by order of first appearance in arguments. |
| `_alpha_canonicalize_bound_vars` | [`verifier.py`](../../../python/verifier.py) | Canonicalize every name introduced inside a `>[...]` binder to `b1, b2, …` in declaration order. Used by the origin check (D-35) to compare a chapter's `rest[0]` rule against the global theorem registry across batches when bound variables were renamed differently by `process_proof_graphs.py` (e.g. incubator chapter has `>[i2]` where Peano global has `>[v1]`). Stronger than `_normalize_expr_list`, which renames `[vV]\d+` (lowercase v digits + uppercase V sets, both case-folded into the same canonical sequence — sandbox `var_typing` 2026-05-04). |
| `_check_reformulation` | [`verifier.py`](../../../python/verifier.py) | Verify `target` is a valid reformulation — expand existence head via GL binary into left+right elements, check `definedSet`, permute non-anchor premises, normalise, compare. |
| `_find_digit_args` | [`verifier.py`](../../../python/verifier.py) | Replicates the C++ `ScopeTypeResolver::findDigitArgs`: types the whole chain once (`_DefsetGroups` + `_process_leaf` over `state.current_resolved_defsets`), collects the `inputIndices`-arg positions typed `(1)` (an ordinary input by its slot, D-413; an `=` argument by the chain's typing, I-267) plus qualifying combinable free `(1)` parameter slots on higher-order carriers (`_is_free_numeric_param_slot`, excluding `no_induction_indices` from `load_no_induction_indices`, using `output_indices` and `definition_sets` from `ConfigVisu.json`, [D-1078](../40_decisions.md#d-1078)), and subtracts anchor args and every arg at a non-input, non-free-parameter position of a configured expression (`load_configured_cores`: every `ConfigVisu.json` entry with a signature), the always-input rule ([D-580](../40_decisions.md#d-580)). Input, output, combinable `(1)` parameter, and `no_induction` slots come from `ConfigVisu.json`, not the batch config; its `fold`, `sequence`, `split` and `interval` slots equal every batch config's. `appendToSequence[n,a,f,g]` defines `"input_args": ["n", "a", "f"]` (`n` and `a` typed `(1)`, `f` typed `P(x(1)(1))`) and `"output_args": ["g"]` ([D-569](../40_decisions.md#d-569)), while `inSequence[N,p,P]` is a configured named MPL definition (`"full_mpl": "inSequence.mpl"`) with `"input_args": ["p"]` and `"output_args": []`. |
| `_find_immutable_args` | [`verifier.py`](../../../python/verifier.py) | Mirrors the C++ `findImmutableArgs` ([D-1012](../40_decisions.md#d-1012), [D-1145](../40_decisions.md#d-1145)): the varying args start as the induction variable and the free digits and grow through the outputs of premises with a varying driving slot; the fixed args are the digit args that do not vary, propagated forward through operator premises whose driving slots are fixed (premises only, excluding the conclusion head, matching `ProofGridBuilder::findImmutableArgs`), never to a varying output; a premise whose driving slots are all fixed (immutable or anchor arguments) and whose output varies makes its non-anchor driving slots vary, and the computation repeats. `check_recursion` passes the theorem's premises, the anchor args and the induction variable's twin partner as a free digit (and leaves the partner out of the digit args). `check_recursion` then rebuilds the weak hypothesis as the prover does (`ImplicationBuilder::reconstructImplicationFullBind`): every name that is not fixed is bound at the first premise that holds it, also a name that one premise alone holds ([D-1054](../40_decisions.md#d-1054)). |
| `_twin_induction_partner` | [`verifier.py`](../../../python/verifier.py) | Replicates the C++ `twinInductionPartners` for one induction variable: the twin premises (the only two premises of one predicate, the theorem unchanged by exchanging them after first-occurrence renumbering, an equality head unordered) and the digit the second twin holds at the variable's slot ([I-338](../30_invariants.md#i-338)). |
| `_replace_arg_safe` | [`verifier.py`](../../../python/verifier.py) | Argument-level replacement with lookaround regex — prevents `v1` from matching inside `v10`. |
| `_extract_args` | [`verifier.py`](../../../python/verifier.py) | Extract args from the **outermost** `[…]` group of an expression (e.g. `(in3[a,b,c,+])` → `[a,b,c,+]`). Caller-side default — used by 30+ checkers that operate on atomic expression arguments. Misses nested `[…]` content by design; for compound source expressions (negated implications etc.) where args may be buried inside an outer binder list, use `_extract_all_args` instead. |
| `_extract_all_args` | [`verifier.py`](../../../python/verifier.py) | Recursive variant — flattens **every** `[…]` group via `re.findall` and splits each by comma. Used only by `check_variable_copy`'s trace-back filter so the walker can follow citation edges through compound sources like `!(>[v6](in[v6,N])!(in2[v6,i1_copy,s]))` (where `_extract_args` would return only `[v6]` and the nested `i1_copy` would be invisible). Added by commit to fix a chapter-85 trace-back failure. |

---

## Top-level flow

Function: `run_verifier(base_dir)` at [`verifier.py`](../../../python/verifier.py). Steps (in order):

1. **Load global theorem list.** `load_global_theorem_list(base_dir)` populates `state.global_theorems` + `state.global_theorem_list`. Each row is `(expression, method, reference)`. A missing primary `global_theorem_list.txt` is a `chapter coverage` failure: without the manifest no chapter can be tied to a theorem.
2. **Load GL binaries.** `load_gl_binaries(binaries_dir)` — looks first in `os.path.dirname(base_dir)/GL_binaries`, falls back to `files/runs/main/GL_binaries`. Silently uses fallback — no warning. Since [D-54](../40_decisions.md#d-54) the incubator-side fallback is the only path taken on disk: the duplicate `files/runs/main/incubator/GL_binaries/` was removed and all per-batch dictionaries — incubator and main alike — live in `files/runs/main/GL_binaries/`.
3. **Load external theorems.** Read `external_theorems.txt`. Each line becomes an entry in `state.external_theorems` (a set).
4. **Enumerate chapter files.** Glob all `.txt` files except `global_theorem_list.txt` and `external_theorems.txt`. Sort via `chapter_sort_key` ([`verifier.py`](../../../python/verifier.py)) which extracts the leading numeric prefix.
5. **Build chapter → theorem mapping and check coverage.** `build_chapter_theorem_map` at [`verifier.py`](../../../python/verifier.py) maps each present chapter whose filename is the one the primary manifest calls for (`expected_chapter_files`) to its theorem tuple; `check_chapter_coverage` records one `chapter coverage` check per expected chapter and a failure per present chapter the manifest does not call for. See [Chapter-file naming](#chapter-file-naming-and-coverage).
6. **Iterate chapters.** For each chapter file `cf`:
 - Parse lines into `ProofLine` records via `parse_chapter_file(filepath)` at [`verifier.py`](../../../python/verifier.py).
 - Extract `chapter_type` from filename.
 - Fetch theorem via `chapter_thm_map.get(cf)`.
 - Call `verify_chapter(cf, lines, chapter_type, state, chapter_thm)` at [`verifier.py`](../../../python/verifier.py).
 - Accumulate the chapter's used-theorem set (`collect_theorem_usage_citations`) into the cross-chapter usage graph, keyed by the chapter's theorem (induction triads merge three files into one node).
7. **Check the usage graph.** `check_theorem_usage_termination` runs the global acyclicity check over the accumulated graph → `state.counter_for("theorem usage termination")`. See [`theorem usage termination` meta-check](#theorem-usage-termination-meta-check).
8. **Emit report** via `print_report(state)` at [`verifier.py`](../../../python/verifier.py).

### `verify_chapter` — per-chapter pipeline

Stages (in order within a single chapter, all inside `verify_chapter` at [`verifier.py`](../../../python/verifier.py)):

1. `check_theorem_goal_reached` → `state.goal_reached`.
2. Set transient chapter context (`current_chapter_thm`, `current_chapter_type`, `current_gl_binary`, `current_resolved_defsets`) via the **premise-anchor binary resolution** described below.
3. Self-reference check → `state.counter_for("self-reference")`.
4. Anchor-handling trace → `state.counter_for("anchor handling trace")`.
5. Contradiction trace → `state.counter_for("contradiction trace")`.
6. Vacuous-truth trace → `state.counter_for("vacuous truth trace")`.
7. **Dispatch each row to its tag checker** via `TAG_CHECKERS[row.tag](line, lines, state)`. Unknown tags record under `state.counter_for("<unknown:{tag}>")`.
8. General `origin` meta-check → `state.counter_for("origin")`.
9. `definition set consistency` meta-check (D-41) → `state.counter_for("definition set consistency")`.
10. `bound variable uniqueness` meta-check → `state.counter_for("bound variable uniqueness")`.
11. `origin chain termination` cycle detection → `state.counter_for("origin chain termination")`.

---

## Self-reference detection

Inside `verify_chapter` at [`verifier.py`](../../../python/verifier.py). After loading `chapter_thm`:

```python
if chapter_thm is not None:
    thm_expr = chapter_thm[0]
    for line in lines:
        if line.tag == "theorem" and line.expression == thm_expr:
            state.counter_for("self-reference").record(False)
```

Rationale: a theorem cannot be its own justification. An emitted `theorem`-tagged row whose expression matches the chapter's target is axiomatic self-reference — and therefore a failure.

---

## External theorems — handling

Loaded inside `run_verifier` at [`verifier.py`](../../../python/verifier.py) into `state.external_theorems` (set).

The `check_externally_provided_theorem` checker at [`verifier.py`](../../../python/verifier.py) requires:

- `line.namespace == "main"`;
- `line.expression` is a direct member of `state.external_theorems` (raw or pre-renamed form), optionally after a `w → v` revert on theorem-anchor citations.

Failure → False recorded.

External theorems are also consulted as valid sources during origin validation (in the `i == 0` branch of the `origin` meta-check inside `verify_chapter`) — for tags like `implication`, `multiplied from`, `reformulated from` that cite a source theorem.

**External theorems are not blanket-axiomatic.** They must pass the same structural checks (reformulation shape) as internal theorems. They are "external" only in the sense that their own proof graphs are not included in the verifier's scope.

---

## Chapter-file naming and coverage

The filename pattern is:

```
<N>_<type>.txt
```

where `<N>` numbers the chapters from 0 in manifest order and `<type>` follows from the theorem's proof method, exactly as the producer writes it (`process_proof_graphs.py`, `_build_fname_list`, mirrored in the verifier's `_CHAPTER_SUFFIXES`): `induction` and `strong induction` own three chapters (`induction_typing`, `check_zero`, `check_induction_condition`, in that order); `single chapter proof`, `reformulated statement`, `incubator back reformulation` (`back_reformulated_statement`), `or theorem`, `or elimination`, `proved not broadcast` and `debug` own one each.

`expected_chapter_files` lists the chapters the primary manifest calls for, and `build_chapter_theorem_map` maps chapters by that exact filename, so a missing chapter never shifts later chapters onto the wrong theorem. `check_chapter_coverage` records under `chapter coverage`:

- one check per expected chapter, failing when the file is absent or the proof method is unknown (a method without a checker cannot be verified);
- one failure per present chapter the manifest does not call for (stray or misnumbered).

A graph with missing chapters therefore fails verification instead of reporting success over the chapters that happen to be present (external review, 2026-10-02: a manifest with no chapter used to report 2,680 checks, 0 failures). Sibling manifests passed with `--include-globals` only add citable theorems; their chapters live elsewhere and are not covered here.

---

## Loading GL binaries

```python
binaries_dir = find_gl_binaries(base_dir)   # tries os.path.dirname(base_dir)/GL_binaries, falls back to files/runs/main/GL_binaries
state.gl_binaries = load_gl_binaries(binaries_dir)
```

Since [D-54](../40_decisions.md#d-54) the auto-detect for the incubator-side `base_dir` (`files/runs/main/incubator/processed_proof_graph`) always falls back to `files/runs/main/GL_binaries/` — the previously sibling `files/runs/main/incubator/GL_binaries/` directory was removed when the C++ writer was redirected to a single canonical path.

`load_gl_binaries` walks `sorted(os.listdir(binaries_dir))` rather than raw `os.listdir`, so the resulting `state.gl_binaries` insertion order (and therefore every downstream first-match-wins iteration over it) is the same on NTFS, ext4-with-dir_index, ext4-without, tmpfs, overlayfs and APFS. Without the sort, the chapter-context filter described below was load-bearing on filesystems that happened to return entries alphabetically, but degenerate on filesystems that did not — same input bytes, different verdict, contradicting the "deterministic computer architecture" claim the project rests on. The sort makes the load order a function of the filename set alone.

The `state.gl_binaries` map is consulted by:

- `check_expansion` — to expand a named expression into its compiled-structure form. Its `_try_expand` core accepts, per category: the reconstructed AND / implication / existence / De-Morgan-or forms; for `or`, additionally the K per-branch sub-implication forms (D-52); and for `implication`, additionally the per-leaf OR-INTRO forms `(>[bv](D_k)(orPremise))` for each premise element that is a compiled OR (D-237 — the producer's `disintegrateExprCore2` implication branch emits one intro implication per flattened disjunct alongside the main rule; the acceptance resolves the premise's compiled OR entry (an `or<N>` or a category-`or` name, [D-825](../40_decisions.md#d-825)) through the supplied binaries and admits exactly the compiled leaves). A cited full implication chain (the flattened rule of a root integration goal) admits exactly the OR introductions `match_or_introduction` derives from an OR premise of its chain ([D-492](../40_decisions.md#d-492)). Negated sources (`rest[0]` starting `!`) take dedicated branches before `_try_expand`: negated existence (the two FullBind implications; a row whose expression is a compact `(implication<N>[…])` — the existence-implication product statement, [D-310](../40_decisions.md#d-310) — is first expanded through its implication binary entry via `_expand_implication_compact`) and negated AND (the prover's De-Morgan door — expected form is the negation of the substituted, left-nested binary conjunction from `_build_and_from_elements`, with at least two constituents and each sign preserved; a one-element definition is an alias of its element, so its negation is that element's complement with double negation cancelled, [D-786](../40_decisions.md#d-786)); `check_disintegration` symmetrically dispatches a negated-AND expansion source to the shared `_check_or_disintegration_against` tail with the disjuncts derived as the entry's negated conjuncts (double negation cancelled).
- `_check_reformulation` — to expand an existence head via the binary into left+right elements.

The verifier selects the correct binary per chapter via the **premise anchor** — the `Anchor<Tag>` substring inside the LEFT side of the chapter's outer-implication theorem, which is the world the proof's *assumptions* live in. Implemented inside `verify_chapter`:

```python
premises, _head = disintegrate_implication_full(thm_expr)
premise_expr = premises[0] if premises else thm_expr  # naked-anchor fallback
m = re.search(r'Anchor([A-Za-z0-9_]+)', premise_expr)
if m is not None:
    tag = m.group(1)
    state.current_gl_binary = state.gl_binaries.get(tag)
```

Premise-anchor extraction makes the binding a pure function of the theorem expression. No iteration over `gl_binaries`. No first-match-wins. No filesystem-order dependence. For a cross-anchor connection theorem like chapter 103's

```text
(>[N,i0,s,+,*,i1,i2,id](AnchorGauss[N,i0,s,+,*,i1,i2,id])(AnchorPeano[N,i0,s,+,*,i1]))
```

the premise (`(AnchorGauss[...])`) deterministically resolves to `tag == "Gauss"`, regardless of which order `gl_binaries.items` happens to yield. Silent fallback to `None` survives for the rare naked-anchor case (no implication structure, no premise to extract from) — checkers that require a GL binary then fail with messages that do not always make the root cause obvious.

### Cross-anchor binding: premise wins

Before the premise-anchor rewrite (, 2026-05-12) `verify_chapter` iterated `state.gl_binaries.items` and broke on the first tag whose `Anchor<Tag>` substring appeared anywhere in the theorem expression. For single-anchor chapters this was harmless. For **cross-anchor connection theorems** like chapter 103's

```text
(>[N,i0,s,+,*,i1](AnchorGauss[N,i0,s,+,*,i1,i2,id])(AnchorPeano[N,i0,s,+,*,i1]))
```

both `AnchorGauss` and `AnchorPeano` appear, and the iteration race decided which one won. The race was masked by NTFS alphabetical listdir order on the developer's box (`Gauss` < `Peano`, so Gauss won), but a Linux container with non-alphabetical directory-entry order (claude.ai sandbox, 2026-05-12) put `Peano` ahead of `Gauss` and produced 3 verifier failures (`expansion`: 1, `disintegration`: 2) on the *same* input bytes — Peano was bound as `current_gl_binary` on a chapter whose AND-compound expansion cited `AnchorGauss`, the Peano binary had no `AnchorGauss` entry, lookups failed.

Premise-anchor extraction collapses this entire failure mode: the premise of chapter 103's theorem is `(AnchorGauss[...])`, so `tag == "Gauss"` independent of dict iteration order. The previous `AnchorIncubator`-substring filter (D-54 era, restricted iteration to `Incubator`-prefixed tags when `"AnchorIncubator" in thm_expr`) is now redundant in `verify_chapter` — premise-anchor extraction picks the right binary directly — and is retained only in `binaries_for_chapter`'s fallback path as defense-in-depth.

### `binaries_for_chapter` fallback

Two ancillary sites still iterate `state.gl_binaries.items` for operator lookups in cases where `current_gl_binary` is `None` (rare — only when premise extraction fails on a naked-anchor or otherwise unbound chapter). They both retain the historical `AnchorIncubator` substring filter:

1. `binaries_for_chapter` — returns `[current_gl_binary]` when set (the common path now), otherwise iterates with the Incubator filter applied.
2. `_check_reformulation`'s D-35 fallback — same Incubator-prefix scan for the `tag == "Incubator"` existence-head case.

```python
def binaries_for_chapter(self) -> list:
    if self.current_gl_binary is not None:
        return [self.current_gl_binary]
    thm = self.current_chapter_thm
    if thm is not None and "AnchorIncubator" in thm[0]:
        return [b for tag, b in self.gl_binaries.items()
                if tag.startswith("Incubator")]
    return list(self.gl_binaries.values())
```

Combined with `load_gl_binaries`'s `sorted(os.listdir(...))` (also 2026-05-12), these residual fallback paths are deterministic on every supported filesystem.

### Operator-registry consistency (I-23)

After loading every `GL_binary_<Tag>.json`, `run_verifier` calls `check_operator_registry_consistency(state)` (, 2026-05-12). It enforces I-23 — *spontaneous compact operator names are stable across batches* — by walking the closure of cross-binary name presence:

1. Bucket every spontaneous-compact entry (categories `implication` / `existence` / `or` / `and`; atomic and anchor entries skipped) across all loaded binaries: `by_name[name] = {tag: entry}`.
2. For each name appearing in ≥ 2 binaries, recursively verify the definition closure on the common tag set:
 - **Surface match:** `(category, signature, arity, elements)` byte-identical across every entry.
 - **Closure:** every spontaneous-compact name CITED inside `elements` (extracted via `re.findall(r'\(([A-Za-z_]\w*)\[', elem)`) is checked recursively on the same tag set. Memoised on `(name, frozenset(tags))` so shared subgraphs cost once and citation cycles terminate.
3. Records one increment per top-level name into `state.tag_counters["operator registry consistency"]` (`success` on transitive consistency, `failure` with a stderr report otherwise).

**Failure mode this catches.** On a clean-room run (`CLEAN_RUN=True` wipes `files/runs/main/GL_binaries/`), IncubatorPeano runs first with an empty shared registry → `existenceCounter = 0` → allocates `existence0..2` for its own splitNKs. `_merge_into_shared` skips Incubator tags by design (D-54), so the shared registry stays empty when Peano main starts. Peano also begins cold → allocates its own `existence0..2` against *different* splitNKs. Disk-side, `GL_binary_IncubatorPeano.json` carries `existence2[u_1..u_8]` and `GL_binary_Peano.json` carries `existence2[u_1..u_3]` — same name, two semantically different operators. The trap inside `compiler/compilation_reuse.cpp::excludeRepetitions` (captured 2026-05-12) recorded both allocation events with `existence2 NOT in compiledExpressions before this event` on both sides, confirming the cold-start mechanism.

Per I-16 / [I-19](../30_invariants.md#i-19) the check is sacred: failures here are real bugs that point at the C++ allocator (or its Python orchestration), and the right remediation is to make name allocation deterministic across batches — for example, seed every batch's spontaneous counters from a shared registry that incubator batches also contribute to — not to soften the verifier check.

---

## `origin` meta-check

In addition to the per-tag checkers in `TAG_CHECKERS`, the verifier runs a single chapter-level meta-check that ensures every dependency cited by a chapter row is actually derivable. This is the `origin` tag in the per-tag tally — it is a *check name*, not a producer-side proof tag. No row in any chapter is ever emitted with `tag == "origin"`; the check counts go up purely from this meta-pass.

### What it checks

[`verifier.py`](../../../python/verifier.py). After all per-tag checkers have run on a chapter:

```python
_ORIGIN_EXEMPT_TAGS = {
    "incubator back reformulation",
    "contradiction",
    "or disintegration",
    "or convergence",
    "or branch proven",
    "or branch assumption",
    "or theorem",
}
derived_at = {}                                      # expression -> scopes of its rows in this chapter
for line in lines:
    derived_at.setdefault(line.expression, set()).add(line.namespace)
for line in lines:
    if line.tag in _ORIGIN_EXEMPT_TAGS:
        continue
    for i in range(0, len(line.rest), 2):            # rest is alternating expr/validity pairs
        dep = line.rest[i]
        dep_ns = line.rest[i + 1] if i + 1 < len(line.rest) else None
        if dep_ns is not None and any(_ns_matches_or_strict_prefix(ns, dep_ns)
                                      for ns in derived_at.get(dep, ())):
            continue                                 # derived at the cited scope or an enclosing one
        if dep.endswith("_integration_goal"):
            continue
        if _is_reflexive_equality(dep):
            continue                                 # (=[a,a]): the reflexivity axiom
        # Special i==0 path for implication-style rules
        if i == 0 and line.tag in ("implication", "multiplied from", "reformulated from"):
            norm_dep = _normalize_expr_list([dep])
            alpha_dep = _alpha_canonicalize_bound_vars(dep)
            # w/W -> v/V revert for cited theorem-anchor implications.
            # Pass 3 in process_proof_graphs.py renames non-anchor inner
            # bvars from v/V to w/W in cells at column >= 3 (citation
            # form). The registry stores v/V; reverting before the
            # membership check keeps the fast exact-string path intact.
            dep_v = (_revert_w_to_v_in_theorem_citation(dep)
                     if _is_theorem_anchor_impl_local(dep) else dep)
            registry = state.global_theorems.keys() | state.external_theorems
            found = (
                dep in state.global_theorems
                or dep in state.external_theorems
                or dep_v in state.global_theorems            # citation-form fast path
                or dep_v in state.external_theorems          # citation-form fast path
                or any(_normalize_expr_list([gt]) == norm_dep for gt in registry)
                or any(_alpha_canonicalize_bound_vars(gt) == alpha_dep for gt in registry)
            )
            state.counter_for("origin").record(found)
            continue
        # Generic origin failure: dep neither in chapter nor in registry, not _integration_goal, not i==0 implication-style
        state.counter_for("origin").record(False)
```

For every row's `rest[]` field iterated at even indices (the expression component of each `(expr, validity)` pair), the check asks: **is this dependency derivable?**

- **In-chapter derivation.** If `dep` is the left-hand side of a row in this chapter whose scope is the cited scope `rest[i+1]` or an enclosing one, pass — the chapter justifies it locally. A fact derived only inside a nested subproof (or a sibling branch) is not available outside it; before the external review of 2026-10-02 the lookup ignored scopes, and a row at `main` could cite an assumption of a nested contradiction subproof.
- **Integration-goal placeholder.** If `dep` ends with `_integration_goal`, pass — these are placeholders inserted by `reformulation for integration` flow, deliberately underived.
- **Reflexivity.** If `dep` is a positive equality of one name with itself (`(=[a,a])`, `_is_reflexive_equality`), pass — the axiom of equality. The join engine binds both sides of an equality premise to one name and cites the premise without a deriving row, and a join batch stores no `x = x` ([D-864](../40_decisions.md#d-864); verifier change with the maintainer's consent under [I-16](../30_invariants.md#i-16), 2026-11-28). `!(=[a,a])` and `(=[a,b])` with `a!= b` still need their rows.
- **Cross-chapter rule citation (the `i==0` path).** When the row's tag is `implication` / `multiplied from` / `reformulated from` and we're looking at `rest[0]`, the dep is the *rule* applied. Rules can be globally proved, externally provided, or alpha-canonical equivalents of either. Pass if any of those four match. Fail otherwise.
- **All other unmatched deps.** Fail — record `False` for the `origin` counter.

### What alpha-canonicalisation does (and doesn't)

`_alpha_canonicalize_bound_vars(expr)` ([`verifier.py`](../../../python/verifier.py)) renames every `>[a,b,…]` bound variable in declaration order to a canonical sequence (`v_1`, `v_2`, …). This makes the rule `(>[N,i0,s](AnchorPeano[N,i0,s,…])(>[v1](in[v1,N])(=[v1,i0])))` and its alpha-equivalent `(>[a,b,c](AnchorPeano[a,b,c,…])(>[d](in[d,a])(=[d,b])))` produce the same canonical string.

What it does **not** do:

- It does **not** rewrite compiled structural operators (`existence2[1,7,3]` stays `existence2[1,7,3]`; never expanded to `!(>[8](in[8,1])!(in2[8,7,3]))` or vice versa).
- It does **not** consult `state.gl_binaries` to perform compact↔expanded conversion.
- It does **not** normalise free variables (only bound).

This was the substrate of the [D-40](../40_decisions.md#d-40) bug. Chapter rows cite rules in compact form (with `existence2`); the externals seed used to come from `theorems.txt` (expanded form, no `existence2`); alpha-canon couldn't bridge the form gap. The fix was to switch the seed source to `compiled_theorems.txt` (compact form), so registry entries are now in the same form chapter rows cite. The `origin` check itself is unchanged.

### `w → v` revert for cited theorem-anchor implications

`process_proof_graphs.py` Pass 3 (see [`06_process_proof_graph.md`](06_process_proof_graph.md#pass-3-vw-rename-of-cited-theorem-anchor-implications)) renames non-anchor inner bvars in cited theorem-anchor implications from `v / V` to `w / W` (case-preserving letter swap, digit preserved). The registry (`state.global_theorems`, `state.external_theorems`) stores the `v / V` form. To keep the fast-path exact-string membership test intact:

- `_is_theorem_anchor_impl_local(expr)` in [`verifier.py`](../../../python/verifier.py) detects whether a citation has the theorem-anchor shape `(>[…]( Anchor<Tag>[…])body)`.
- `_revert_w_to_v_in_theorem_citation(expr)` applies the symmetric inverse swap (`w<N> → v<N>`, `W<N> → V<N>`) on every `[wW]\d+` argument-position token, and removes the bound mark (U+0303) a processor naming variables by their slots' letters puts on a cited theorem's variables (`ã₁ → a₁`), which gives the theorem list's spelling.

The revert is invoked at three sites:

1. The origin meta-check (above), at `rest[0]` for `implication` / `multiplied from` / `reformulated from` rows.
2. `check_theorem_tag` — defensive only; HEAD column is never `v→w`-swapped by the processor, but the revert path catches a future regression.
3. `check_externally_provided_theorem` — same defensive shape against `state.external_theorems`.

`_normalize_expr_list` (every variable name, see *Variable names* below) provides a slower fallback that also matches; the explicit revert preserves the fast path and documents the round-trip invariant `processor: v→w` ⇄ `verifier: w→v`. `check_implication` itself needs no revert: it runs one substitution-based path for every implication (theorem-anchor rules included); the former anchor-only branch and its `_normalize_all_vars_in_list` helper were removed by [D-75](../40_decisions.md#d-75) — see the single-path note immediately below.

### Variable names

The processed graph names a variable by the letter its MPL slot gives it, the bound mark (combining tilde U+0303) when it is bound inside its cell, and an index in subscript digits (`a`, `ã`, `a₁`, `ã₁`; [D-669](../40_decisions.md#d-669)). A graph of an older processor names them `v`/`V`/`w`/`W` with ASCII digits, the form the verifier's own canonical and fresh names (`v1`, `b1`) keep, so no fresh name meets a graph name. One test decides what a variable is (`_is_variable_name`): either shape, and not a slot name of an anchor (`load_anchor_names`: the arguments of every `Anchor…` entry's `short_mpl` in `ConfigVisu.json`, set by `run_verifier` from its config folder): `N` and `s` are constants. Every site that tells variables from constants uses it: the fold `_normalize_expr_list` (`_VARIABLE_SUB_RE`: a letter name only as a whole argument or binder token, a `_copy` suffix following its base), the or-elimination walk `_or_elim_align` (whose tokens keep the bound mark and the subscript digits, `_OR_ELIM_TOKEN_RE`), the or-elimination side-premise cover (`_variable_names_in`, `_name_occurs`: a name occurs only whole, so `a` is not found in `ã` or `a₁`), and the citation revert above. Folding a constant would make different statements equal (`(in2[a,b,s])` and `(in2[a,b,f])`), so the anchors' names never fold. The binder-based helpers (`_alpha_canonicalize_bound_vars`, `_collect_bound_vars`, `_extract_bound_vars`) read binder lists, not name shapes, and need no test. The fresh-name scans of `_check_reformulation` and `_strong_induction_hypothesis` mint `v<N>` past every `v`/`w` index: no graph name holds an ASCII digit, so these stay fresh. Tests: `tests/test_verifier_names.py`.

### `check_implication` single substitution path

Pre-[D-75](../40_decisions.md#d-75) `check_implication` had two branches: a theorem-level branch (first premise an `(Anchor…` ⇒ treat every variable as changeable, compare via the now-removed `_normalize_all_vars_in_list`) and a general substitution branch. They were unified into one path. For every implication it computes `unchangeables = _collect_all_expr_vars(impl) − _collect_bound_vars(impl)` (every name bound in any `>[...]` is changeable; the rest must match literally), then searches a premise permutation under which core names align position-wise and a consistent `changeable_map` exists. Under the unified binder rule a definition rule's only unchangeables are its `u_` formal parameters; a raw theorem has none (every non-`u_` variable is now bound), so `unchangeables` is empty and the path accepts exactly what the removed normalize-all branch accepted — theorem handling is thereby equalized to non-theorem handling. Benign asymmetry: `changeable_map` permits a non-injective map, so the unified path is at most marginally more permissive than the old anchor branch's first-appearance bijection — it can only turn a former reject into an accept, never newly reject a previously-accepted theorem-anchor row.

### Why some tags are exempted

| Exempt tag | Reason |
|---|---|
| `incubator back reformulation` | The row's rewrite step (witness elimination) is verified structurally by `check_incubator_back_reformulation`; the origin meta-check still skips the citation because the cited source uses a back-reformulated form that may not exactly match a registry entry (the source's own proof is an incubator-side verification target). |
| `contradiction` | Reductio dependencies include the assumption being negated, which by construction does not appear as a derived row in the same chapter (the chapter proves its negation). The contradiction-trace check (separate tag) handles the actual chain integrity. |
| `or disintegration`, `or convergence`, `or branch proven`, `or branch assumption`, `or theorem` | OR-flow rows have validity-aware dependency chains that the bare `dep in originated` check cannot represent; their dedicated `or *` checkers cover them. |

### Failure modes

A non-zero `origin` count typically means one of:

1. **Compact-vs-expanded form mismatch in the registry.** Registry has expanded form; chapter cites compact. Fix at producer: ensure the seed source carries compact-form rules. (Resolved by D-40 for the cross-batch externals seed.)
2. **A genuinely missing rule.** A chapter cites a rule that was never proved nor externally provided. Indicates a producer-side bug (the rule firing wasn't recorded as a global theorem, or the rule itself was elided by the compressor but the chapter row still uses it).
3. **An exempt-tag-row whose dependency went through a non-exempt path.** E.g. an OR-flow row whose `rest[0]` somehow falls through the i==0 implication-style branch. Indicates a tag-misclassification at the producer.

Diagnostic recipe: run a small inspector that mirrors the loop above and prints the failing `(chapter, line, tag, dep)` tuple. The  script (used during D-40 localisation) is one example.

---

## `definition set consistency` meta-check

A second chapter-level meta-check (added by [D-41](../40_decisions.md#d-41)). Like `origin`, it is a check-name in the tally rather than a producer-side proof tag. It enforces [I-29](../30_invariants.md#i-29): variable-port type consistency across every expression in every chapter row.

### What it checks

`check_defset_consistency` at [`verifier.py`](../../../python/verifier.py). For every row in a chapter, every expression in `[line.expression] + line.rest[::2]` is parsed independently with `_parse_subtree`, which records every leaf's type constraints in one union-find, `_DefsetGroups`. A bound variable is keyed per `>[…]` quantifier, so its name can be reused at outer or sibling scopes without collision; a free variable is keyed by its name. An operator slot fixes its argument's group to the slot's type label, and `=` joins its two arguments' groups without fixing them ([I-267](../30_invariants.md#i-267): `=` is typed by its arguments, `(1)` when nothing else types them). `_DefsetGroups` is the mismatch detector — a group that receives two different labels raises `_DefsetMismatch`, which `check_defset_consistency` catches and records as a row failure. `_try_derive_from_elements` applies the same `=` rule when it types a composite's signature from its elements.

### Faithful translation of the C++ compiler's algorithm

The Python implementation translates `compiler.hpp` (`ArgumentAnalyzer`) symbol-for-symbol:

| Python | C++ |
|---|---|
| `_DefsetGroups` | `ArgumentAnalyzer::mergeMaps` (extended: `=` joins its two arguments instead of fixing both to `(1)`) |
| `_process_leaf` | `RecursiveParser::processLeaf` |
| `_parse_subtree` | `RecursiveParser::parseSubtree` (implication / conjunction / leaf, with negated counterparts) |
| `check_defset_consistency` | `ArgumentAnalyzer::checkDefinitionConsistency`, called from `compileCoreExpressionMap` in [`compiler/argument_analyzer.hpp`](../../../GL_Quick_VS/GL_Quick/src/compiler/argument_analyzer.hpp) |

The intent: any verifier-side failure points squarely at a producer-side bug, because the verifier and producer enforce the same algorithm. One difference is deliberate: the verifier types `=` per occurrence, while the compile-time `ArgumentAnalyzer` still reads `=`'s config slots as `(1)`. It sees definitions only, and no definition has a set-typed `=` (listed under the prover's Weaknesses).

### Per-batch resolution

The compiler's analyzer is constructed `ArgumentAnalyzer(this->coreExpressionMap)` inside `prover.hpp` — per-batch by construction. Compact operator names (e.g. `implication26`) are allocated per-batch with potentially different shapes; the analyzer naturally sees only its own batch's allocations.

The verifier mirrors this with **per-tag resolved-defset indices**: `state.resolved_defsets_per_tag` maps tag → resolved defsets. Each tag's map is the union of:

1. Atomic operators from `state.definition_sets` (ConfigVisu.json baseline).
2. Composites from `gl_binaries['shared']` (cross-batch fallback for spontaneous-category compact names — `_SPONTANEOUS_CATEGORIES` in `run_modes.py`).
3. Composites from `gl_binaries[tag]` — overriding shared on collision (per-batch is authoritative for its own chapters).

Per chapter, `verify_chapter` selects the right tag's map alongside `current_gl_binary` (anchor-substring match on the chapter's theorem expression). For chapters whose theorem doesn't disclose an anchor, `state.resolved_defsets_atomic_only` is the fallback (atomic seeds without composites — composite-using rows then have unknown-op skip behaviour).

`build_resolved_defsets_per_tag` runs once at `run_verifier` startup — fixed-point iteration over each tag's merged binary against atomic seeds. Per-row check is then a flat dict lookup tree-walk, no per-row recursion into `gl_binaries.elements`.

### Failure modes

A non-zero `definition set consistency` count means one of:

1. **ConfigVisu drift from per-batch configs.** Since MPL folders the run's `ConfigVisu.json` is compiled from the same interfaces as its batch configs, so a slot type cannot drift; a run compiled before a change of its MPL folder is refused by `check_compiled`.  still compares them.
2. **Genuine producer-side type contention in a chapter row.** A row's expression has a variable wired through ports of incompatible types. The compiler's `ArgumentAnalyzer` would have asserted at compile time if the *rule itself* were ill-typed — so a chapter-row failure points at a *runtime* misuse: a rule application substituting an arg with the wrong type. Investigate the row's tag and the producer site that emitted it.
3. **Inter-batch compact-name collision unreachable via current resolution.** A composite operator allocated in two batches with different shapes, neither inheriting from `shared`. The per-tag selection at `verify_chapter` picks based on anchor-substring match; if the chapter doesn't disclose the right tag, the wrong batch's allocation may apply. Surfaces only when a batch is added without anchor disclosure in chapters.

Diagnostic recipe:  — a localizer that calls `check_defset_consistency` per row and prints the offending expression.

### Synthetic-corruption sanity

 constructs ProofLine instances with hand-crafted type-mismatched expressions (e.g. `(in[v,v])` — `v` as element AND set; `(&(in[a,N])(=[N,b]))` — `N` as set then element) and confirms the check returns `False`; well-typed cases (including bound-var rebinding `(>[v](in[v,N])(=[v,a]))`) return `True`. Eight cases pass. Used as a regression guard if the parser is ever modified.

---

## `theorem usage termination` meta-check

The global cross-chapter acyclicity check ([I-190](../30_invariants.md#i-190), [D-276](../40_decisions.md#d-276)). Chapters connect to each other only through proven-theorem citations (a `theorem` row is a foundation leaf of its chapter), so the per-chapter `origin chain termination` check cannot see a cycle routed through two or more chapters: each chapter of a mutually-grounded pair passes every per-chapter check while the pair justifies only itself.

### What it checks

The directed theorem-usage graph — node = chapter-owning theorem (distinct expressions of `global_theorem_list.txt`; induction triads collapse to one node), edge A → B = "the chapter of A cites B" — contains no cycle.

### Edge extraction — `collect_theorem_usage_citations`

Per chapter, two citation channels produce edges:

1. **`theorem` rows** — the row's expression is the citation (empty `rest` by construction).
2. **Citation cells** — dependency cells NOT locally originated (no chapter row derives that exact expression) in the sanctioned citation positions: `rest[0]` of `implication` / `multiplied from` / `reformulated from` rows, and any cell of `_ORIGIN_EXEMPT_TAGS` rows (`or theorem` sources, `incubator back reformulation` sources, `compilation` antecedents). Locally-originated cells are internal derivation edges owned by `origin chain termination`; non-citation cells that fail to originate locally are `origin`-check failures, not usage edges.

`externally provided theorem` rows contribute nothing — external theorems own no chapter and cannot close a cycle.

Citations resolve to registry entries via `build_theorem_citation_resolver`, which precomputes lookup maps and applies the `origin` meta-check's fallback ladder: exact → w/W revert (`_revert_w_to_v_in_theorem_citation`) → `_normalize_expr_list` → `_alpha_canonicalize_bound_vars`. Unresolvable citations create no edge (the `theorem` tag checker already fails unresolvable theorem rows).

### Algorithm and reporting — `check_theorem_usage_termination`

The same iterative WHITE/GRAY/BLACK depth-first search as the chapter-local check, over theorem nodes; children visited in sorted order (deterministic under hash randomization). Cited theorems without a local chapter (cross-batch citations merged via `--include-globals`) have no out-edges — foundations by construction. One record per chapter-owning theorem into `theorem usage termination`: success iff the theorem lies on no usage cycle. Cycle *membership* is flagged, not reachability — an acyclic theorem citing into a cycle still passes (its own row already fails through the cycle members' records).

A failure is a producer bug in the chapter exporter's origin choice (`buildStack` picked a circular `theorem` origin), per I-16 never a false positive. First live catch: the mirrored Peano inequality pair (processed chapters 58/59), each proved solely by one application of the other.

---

### Negative conjunction expansion

`verifier.py` / `check_expansion` substitutes the named conjunction's actual arguments into its definition, requires at least two constituents, and negates the left-nested binary body produced by `_build_and_from_elements`. This matches `logical_block/disintegration_processor.cpp` / `expandSignature` without importing producer code. Existing source-presence, exact-scope, category, signature-arity and variable-normalization checks still apply. The grouping is checked for every constituent count; a flat conjunction with three or more children is not the canonical binary form. Mixed signs remain literal, and missing, duplicated or changed constituents fail comparison. Direct regressions include the five-leaf `interval` expansion.

## Weaknesses

Negative OR expansion/disintegration is checked by `verifier.py` / `_negated_or_children`: instantiate the exact signature arguments, complement each disjunct with double-negation cancellation, and require the same left-nested conjunction and literal child. No witness renaming or scope widening is introduced. Positive OR exclusion checks remain unchanged.

The approved one-witness negative-implication extension uses `verifier.py` / `_counterexample_children` in both `check_expansion` and `check_disintegration`. It substitutes free parameters literally, checks exactly one binder across the full reconstructed chain, and validates each projected fact against that same concrete witness. Zero/multiple binders, changed head polarity, changed free arguments and independently renamed sibling witnesses are rejected. The existing namespace rule still requires the cited expansion at the same or a strict ancestor scope; other category checks remain unchanged.

### Known & tracked

- **OR decoding by spelling — corrected** ([D-825](../40_decisions.md#d-825)). `_or_disjuncts_from_compiled` (its inner `decode`) accepted a compiled OR only when it was spelled `(or<N>[…])`, while the producer opens, excludes and converges ORs by category ([I-245](../30_invariants.md#i-245), [D-817](../40_decisions.md#d-817)). The public-name ORs of the HWD gates (`andGate`, `orGate`, `xorGate`) therefore failed `or disintegration` (through `_case_split_disjuncts`), `or convergence`, and the `expansion` and `disintegration` rows of their compacts (through `check_expansion`'s general case and `_check_or_disintegration_implication`): 45 failures in HWD1's four chapters. The decode now reads an application as an OR when its name is an `or<N>` or a loaded binary lists it with category `or`; every other application stays a leaf, and at the root it is no OR. Consent under [I-16](../30_invariants.md#i-16) came from the HWD ladder 1 manager, to whom the maintainer handed the decision.
- **No CI per-row failure gate.** The verifier emits its tally, but no CI step fails the build on non-zero failure counts. A silent regression in a single checker persists across commits until a maintainer notices.
- **AnchorFTA chapters check no compact operator's port types.** No GL binary is named after `AnchorFTA` (its batches are FTA1, FTA2, ENT1, ENT2, HWD1, HWD2, HWD3, and FTAD, and no alias registry is made, [D-249](../40_decisions.md#d-249)), so for every `AnchorFTA` chapter the anchor-substring match finds no binary: `binaries_for_chapter` consults all loaded registries and the definition-set index falls back to `resolved_defsets_atomic_only`. The variable-port type check (`check_defset_consistency`, [I-29](../30_invariants.md#i-29)) then treats every compact operator of these chapters as unknown and skips its ports; atomic predicates and configured definitions are still checked. Closing the gap means selecting the anchor's last batch per chapter, a verifier change that needs the maintainer's consent ([I-16](../30_invariants.md#i-16)); none is made.
- **`ConfigVisu.json` `combinable` flag assumption for free numeric parameter induction.** `_is_free_numeric_param_slot` and `_find_immutable_args` trust the per-slot `[label, combinable]` pairs compiled into `ConfigVisu.json` to classify combinable higher-order free `(1)` parameter slots (`D-1078`). Because the prover reads per-batch configs rather than `ConfigVisu.json`, any manual edit or partial compile leaving a batch config's `definition_sets` `combinable` flag out of sync with `ConfigVisu.json` would silently diverge between C++ induction scheduling and Python recursion checking without raising an explicit error.

### Suspected fragility

- **Hardcoded `"main"` namespace.** Many locations check `line.namespace == "main"` as a gate. If the proof graph ever introduces alternative namespaces outside the already-enumerated cases, those checkers silently reject valid lines as failures.
- **Chapter filename regex assumption.** `chapter_type = base.split("_", 1)[1]` assumes a numeric prefix + underscore. A filename without underscore raises `IndexError`; a filename with a non-numeric prefix corrupts the sort order (falls back to the `999999` sentinel in `chapter_sort_key`).
- **Induction triad `AssertionError`.** A malformed triad (missing one chapter, wrong order) does not report a verification failure — it crashes. The user sees a Python stack trace instead of a tag-row failure.
- **Anchor-prefix hardcoding.** Anchor names must match the `Anchor<Tag>` pattern. A typo or non-standard name causes silent `current_gl_binary = None` and cascading checker failures.
- **Variable suffix conventions.** `_copy` suffix and `_integration_goal` suffix are hardcoded at several call sites across `check_anchor_handling`, `check_variable_copy`, `check_or_branch_assumption`, `check_premise_element`, `check_expansion_for_integration`, `_strip_integration_goal`. `check_variable_copy` also accepts the one fixed alias `rec2` (`_TWIN_PREDECESSOR_ALIAS`, the twin partner's predecessor, [D-581](../40_decisions.md#d-581)), declared for one source per chapter. A rename upstream (prover or processor) would silently break verification.
- **Regex-based argument boundaries.** `_replace_arg_safe` uses lookaround on `[\[,]` and `[\],]`. Malformed expressions with unbalanced brackets could produce incorrect argument boundaries with no validation.
- **GL binary directory fallback is silent.** No log output indicates the verifier is using the fallback path. If the fallback is empty or out of date, checkers that need the binary fail with unclear messages.
- **The command line's default graph and the fallback folders are the earlier shared layout's.** Run without an argument, the verifier reads `files/runs/main/processed_proof_graph/`, and its last-resort registry and config folders are `files/runs/main/GL_binaries` and `files/runs/main/configs` (`main`, `_run_folder_of`). Since every batch writes into its own subfolder and the finalization's view `files/runs/<run>/proof_graphs/<tip>/` holds the processed graphs and the registries ([D-799](../40_decisions.md#d-799)), the default graph and the registry fallback no longer exist after a run, so the graph must be named on the command line; its registries and configs are then found by walking up from it. The docstrings of `_run_folder_of` and `main` still describe the shared layout and the former `shortcut/` folder. Changing them changes `verifier.py`, which needs the maintainer's consent ([I-16](../30_invariants.md#i-16)); the pipeline passes the graph explicitly and is unaffected.
- **Multiple anchors in one theorem (premise side).** The premise-anchor extraction returns the *first* `Anchor<Tag>` substring inside the theorem's outer-implication premise. For cross-anchor theorems this is correct by the premise-wins rule (*Cross-anchor binding: premise wins* above), but a malformed theorem with two `Anchor<Tag>` substrings *in the premise* would bind only the first with no warning.
- **`_check_reformulation` early-rejects `< 2` premises.** A single-premise source theorem cannot be checked as a reformulation source. This is correct semantically but masks producer-side regressions where a single-premise rule is accidentally cited via the wrong tag.

### Documented stub-accepts

These checkers structurally pass any row meeting trivial gates. Soundness of the matching tag is therefore *not* enforced by the verifier; the structural witness lives upstream.

- *(none at present.)* **`check_or_theorem`** was listed here until [D-690](../40_decisions.md#d-690) (maintainer, 2026-11-11: "fill verifier or check with life"): it now checks that the or theorem is the disjunction its proved source theorem states, its negated premises moved behind its other premises as the prover moves them, and that the companion states the same disjunction (see [`or theorem`](../20_core_concepts/08_proof_tags.md#or-theorem)). Like the sibling construction tag `or elimination`, which shipped with a FULL structural checker from day one (`check_or_elimination` — citation resolution, one-premise-difference on canonically renamed chains, or-license disjunct alignment with literal polarity, side-premise cover by shared premises, stated typings or typings implied through the definitions, [D-684](../40_decisions.md#d-684)), it is not in this stub list.

(`check_incubator_back_reformulation` was formerly listed here; it now performs a real structural check — see [`incubator back reformulation`](../20_core_concepts/08_proof_tags.md#incubator-back-reformulation).)

### Tightening that deliberately fails on current production

- **Case-split sources.** `check_or_disintegration` and `check_or_convergence` decode the cases of `rest[0]` through `_case_split_disjuncts`: a compiled OR (an `or<N>`, or any name a loaded binary lists with category `or`, such as the HWD gates, [D-825](../40_decisions.md#d-825)) yields its flattened leaves; a negated conjunction `!(name[…])` of category `and`, which the prover splits only as an integration premise, yields its conjuncts complemented with double-negation cancellation, matching the producer's branch payloads ([D-460](../40_decisions.md#d-460)).
- **`check_or_convergence`** — validates the D-36 row layout, extended for dead-branch retirement ([D-238](../40_decisions.md#d-238)): each of the K entries is either a survivor's branch derivation of the conclusion or a retired branch's reductio ingredient (the disjunct's negation at a parent-visible scope), with exactly-once disjunct coverage and per-entry chapter evidence. Producer (`ordisMerge`) and checker emit/accept the same contract; baseline runs pass with zero `or convergence` failures.

### Parsing tolerance for malformed rows

- `parse_chapter_file` synthesises `tag = "<malformed>"` when the row has fewer than three tab-separated columns. The dispatcher then routes such rows to `state.counter_for("<unknown:<malformed>>")` so the report flags them without crashing. The fallback is mute about *which* row is malformed — a future enhancement could include the row number in the synthesised tag.

### Not exercised by tests

- **Some checkers lack positive (`assert_pass`) coverage.** `test_verifier_positive.py` exists specifically as a rig-sanity guard against fixtures that mangle inputs into trivially-failing rows. A handful of TAG_CHECKERS entries currently have failure-only test coverage; see the open question below.
- **Large-chapter performance.** The verifier loads chapter files line-by-line into memory. No streaming mode. Very large FTA-era chapters could hit memory issues; not measured.
- **Multiple external theorems with same shape.** If `external_theorems.txt` contains two rows with identical MPL (should not happen by construction, but not enforced), `state.external_theorems` silently deduplicates — a checker looking for a specific provenance would have no way to distinguish.

---

## Open questions

- **OPEN-2 — RESOLVED (correction).** Previous framing as "non-checker" was overstated. The `origin` path inside `verify_chapter` *is* a real check: it actively validates whether every dependency citation resolves to a real source (global theorem, external theorem, or earlier chapter row), recording into `state.counter_for("origin")`. What *is* true: `origin` is not in the `TAG_CHECKERS` dispatch table — it is a direct call from `verify_chapter`, not a per-tag-row checker. So: counted + validated, but outside the `TAG_CHECKERS` mechanism.
- **OPEN-18.** Induction-typing checker (when it lands per [I-18](../30_invariants.md#i-18)) — name and behaviour. Planned in [`induction_typing_plan.md`](../induction_typing_plan.md) stage 3: a new `"induction typing"` key added to `TAG_CHECKERS`; handler walks every `method == "induction"` row in `global_theorem_list.txt`, locates the typing chapter by naming convention (`<N>_induction_typing.txt` paired with `<N+1>_check_zero.txt` / `<N+2>_check_induction_condition.txt`), asserts its existence, and verifies the chapter's task-formulation claims the typing head `(in[ind_var, N_arg])`. See plan file stage 3 for the full specification.
- **OPEN-or-theorem-stub — closed** by [D-690](../40_decisions.md#d-690): `check_or_theorem` decodes the or head through the GL binaries and checks it against the disjunction its cited source theorem states (way (a) of this entry).

---

## See also

- [`10_pipeline/06_process_proof_graph.md`](06_process_proof_graph.md) — producer of the data the verifier consumes.
- [`10_pipeline/07_html_export.md`](07_html_export.md) — parallel consumer.
- [`20_core_concepts/08_proof_tags.md`](../20_core_concepts/08_proof_tags.md) — tag vocabulary.
- [I-16](../30_invariants.md#i-16) — verifier is sacred.
- — the "don't modify verifier.py without consent" rule.

## Unary implication composition

`check_implication_composition` accepts exactly two source implications with one premise each (the consumer), the producer chain being complete. The result may list the producer premises in any order: each producer premise pairs with one result premise of the same sign, operator and arity, pairings tried in lexicographic order with the identity first ([D-509](../40_decisions.md#d-509)). It checks a bijection of both complete source binder sets through the intermediate expression onto the complete result binder; bound-to-fixed specialization, collapsed binders and unmatched binders fail. Fixed parameters, polarity and repeated arguments remain unchanged, and the result requires the exact deeper comparable scope. The tag has no origin exemption. Each source must originate locally or resolve as a main-scope theorem citation, using the existing registry matching rules. Both source positions contribute edges to theorem-usage cycle checking. `python/proof_export/implication_composition.py` supplies the independent Python check and explicit certificate substitutions; the native C++ matcher is separate. Lean replays the two cited implications by direct application. The admission-demand gate controls rule construction and adds no premise to the logical proof.

## Grouping, contraposition, and counterexample checks

`verifier.py`, `check_contraposition_auxiliary`, dispatches `implication grouping` and `contraposition` to separate strict contracts in `python/proof_export/contraposition.py`. Grouping requires all and only the cited heads under one completely matched premise; contraposition reverses the exact cited source and complements both ends. Both preserve complete binders, fixed parameters, repeated arguments and the exact compatible source-scope join. Neither tag is origin-exempt. For negative-implication `counterexample` expansions, `_counterexample_children` verifies one or more distinct premise-bound witnesses (rejecting head-only locals, duplicates, inconsistent swaps, and parameter capture; [D-947](../40_decisions.md#d-947)).

The mandatory `tests/test_harness.py` suite imports `tests/test_verifier_definition_projection.py`: direct positive projections and malformed sources, namespaces, polarity, fixed ports, opaque logical forms, binder capture and invalid definitions are exercised before every pipeline run. The tag remains subject to origin checks.

## Exact runtime reuse

`build_resolved_defsets_per_tag` resolves `shared` once via `_resolve_defset_composites`, copies it for matching tags, seeds from it when no `shared` entry is overridden, and resolves fresh from `atomic_seeds` on override. `VerifierState.merged_definitions_for_chapter` returns a read-only `ChainMap` for `check_contraposition_auxiliary`, `check_definition_projection`, and `check_table_join`. `run_verifier` and `verify_chapter` populate transient caches (`_defset_expr_cache`, `_chapter_exprs`, `_chapter_expansions`, `_origin_norm_set`, `_origin_alpha_set`, with both run-local and chapter-local caches cleared in `finally`) alongside bounded `_has_no_rebound_variables` caching and precompiled `_ARG_TOKEN_RE` substitution in `_replace_arg_safe_multi`. When HTML generation is enabled, `run_modes._finish_full_graphs` runs `run_modes._verify_main_worker` concurrently with `_write_main_book`. See [D-1261](../40_decisions.md#d-1261).

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
