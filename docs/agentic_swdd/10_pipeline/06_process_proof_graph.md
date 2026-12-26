<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Pipeline · Stage 6 — Process proof graph `[DRAFT]`

> **Input:** `raw_proof_graph/*.txt` of the finalization's view `files/runs/<run>/proof_graphs/<tip>/` (prover output from stage 5: every batch's chapters, joined in run order and renumbered by `run_tree.replay`, which writes beside each raw theorem list `global_theorem_batches.json`: which batch of the path added which rows, with its build-record id), joined with the raw folders of main batches that name folders of their own (see *Pruning*).
> **Output:** `processed_proof_graph/*.txt` of the view (tab-separated chapters + `global_theorem_list.txt` + `external_theorems.txt`) and `processed_proof_graph/batch_sections.json` (the books' sections, see *Batch sections*); the view is the output root while the finalization runs (`run_modes._finalize_path`).
> **Owner:** `process_proof_graphs.py` and `create_processed_proof_graph`.
> **Entry:** `create_processed_proof_graph(config, …)` at [`process_proof_graphs.py`](../../../python/process_proof_graphs.py): `_prepare_processed_graph` (load, prune, rename, externals), then the book arrangement and the writes. Between the incubator and main batches, `create_processed_theorem_list` writes only the incubator's theorem list ([D-537](../40_decisions.md#d-537)).

---

## What this stage does

The prover's raw per-theorem chapters are full of internal names — `x<N>` x-prefixed anchor-slot variables, `repl_lev_*_*` substitution-chain placeholders, `_copy` suffixes mixed in, and raw integer bound-variable indices from the conjecturer. Raw chapters are not intended to be read by either the verifier or the HTML generator — they need to be:

1. Pruned — remove chapters for theorems that did not survive the compressor.
2. Renamed — translate internal names to a stable intermediate scheme: `v1`, `V1` for the variables of a proof or a theorem, `w1`, `W1` for a variable bound inside one expression, the anchor names `N`, `i0`, `s`, `+`, `*`, `i1`, …, and `<N>_copy`.
3. Citation-normalised — rewrite theorem references into their global naming forms.
4. Scope-ordered for the main book — place every local producer before its consumer in reader order, independently inside each existing scope; keep the first goal row and all namespace positions.
5. Compacted for the main book — shorten checked equality derivations and remove unused ordinary main-proof leaves without merging subproofs.
6. Grouped and book-ordered — minimize the frozen layout objective, place cited theorems before consumers, preserve canonical proof identity, keep each batch's theorems together in path order (the batch's section), and renumber complete induction bundles together. Repeat the accepted main-book transformations until the whole book is unchanged; Incubator uses one bounded arrangement pass.
7. Hierarchically placed for main and incubator books — after compaction stabilizes, permute complete rows into reverse expanded order, keeping each subproof contiguous and recursively inside its parent.
8. Tag-extended — associate each chapter with its theorem entry in `global_theorem_list.txt` so the verifier can match chapters to rows.
9. Named — as the last step, every variable takes its book name from the letters of its MPL slots (`name_book`; see *Book names* below). No intermediate name is written.

Stage 6 performs this processing. Output artefacts:

- `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/<N>_single_chapter_proof.txt` — one per single-chapter theorem.
- `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/<N>_induction_typing.txt` + `<N+1>_check_zero.txt` + `<N+2>_check_induction_condition.txt` — per induction theorem (complete induction bundle; see [I-18](../30_invariants.md#i-18)).
- `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/<N>_reformulated_statement.txt` — per reformulation.
- `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/<N>_back_reformulated_statement.txt` — per back-reformulation (incubator).
- `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/<N>_or_theorem.txt` — per OR theorem.
- `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/global_theorem_list.txt` — the processed proof registry (one row per reader chapter), derived from the retained theorem set.
- `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/batch_sections.json` — the graph's sections: per batch of the path, in path order, its build-record id and its run of processed rows (`first`, `count`); a batch whose theorems the pruning removed has an empty section. Read by the books (`tree_books`); the verifier and the Lean export do not read it. See *Batch sections*.
- `files/runs/<run>/proof_graphs/<tip>/processed_proof_graph/external_theorems.txt` — three shapes per external (raw, the named form of the theorem list, the citation form with the tilde on every variable). The verifier's direct-string + reverted-string + fuzzy-fold lookup paths all hit cleanly. See *External-theorem citation renaming* and *Book names* below.

---


**Batches without history.** A graph family (main or incubator) whose batches prove with the prover parameter `trackHistory` off writes its theorem list but no chapter; `run_modes.full_run` then skips this stage for that family (`family_tracks_history`, [D-656](../40_decisions.md#d-656)).

## The four-priority renaming scheme

This is the load-bearing algorithm of stage 6. Every raw variable in a chapter needs to be translated to its processed form deterministically. The four priorities run in order — each fills in `repl_map` entries without overwriting earlier ones.

### Priority 1 — anchor mapping from the theorem expression

For each chapter, look up the theorem it proves. Call `get_anchor_mapping_from_expr(theorem, config)` to pre-populate the repl-map with anchor-slot names: e.g. raw `1 → N`, `2 → i0`, `3 → s`, `4 → +`, `5 → *`, `6 → i1`.

Anchor variables have fixed, config-dictated names; they must never be renumbered.

*Seen:* [`process_proof_graphs.py`](../../../python/process_proof_graphs.py).

### Priority 2 — the theorem's variables as the theorem list names them

Priorities 1 and 2 are one call: the chapter's map starts as `theorem_rename_map(theorem, config)`, the map that names the theorem's entry in `global_theorem_list.txt` (anchor slots by the anchor's configured names, every other token in order of first appearance as `v<digit_counter>` for a position whose defset is `(1)` and `V<set_counter>` for `P(...)`, the type read from the theorem expression alone by `classify_args_by_defset`). The chapter's counters continue after the theorem's `v` and `V` names.

**This is the seeding step that matters.** A chapter names its theorem's variables exactly as the theorem list does, so the final naming (*Book names*) gives them the theorem's names, and the verifier's theorem-match and task-formulation checks compare equal texts. See [I-10](../30_invariants.md#i-10). Seeding by a scan with the chapter's own classification broke this when the theorem typed a variable in no configured slot (only inside a compiled name) and a chapter cell typed it as a set: the chapter wrote `V1` where the list wrote `v1`.

The chapter's own variables (Priority 3) are typed once per chapter from the theorem expression and every chapter cell. The first concrete classification wins; an unknown classification can be replaced by a concrete one. Conflicting uses across implication scopes do not assert in this intermediate naming.

*Seen:* `_prepare_processed_graph` and `theorem_rename_map` in [`process_proof_graphs.py`](../../../python/process_proof_graphs.py).

### Priority 2.5 — anchor-handling x-prefixed vars

Anchor-handling rows emit `x<N>`-prefixed variables — the raw-form names the prover uses for anchor-slot copies before they are resolved. Priority 2.5 scans chapter rows tagged `anchor handling`, matches the anchor line against the config's `short_mpl_raw`, and where a `t_arg` is `x`-prefixed and its corresponding `c_arg` is `i<digit>`, assign:

```python
repl_map[t_arg] = f"{digit}_copy"
```

That is: raw `x<k>` mapped to config slot `i<digit>` becomes processed `<digit>_copy`.

*Seen:* [`process_proof_graphs.py`](../../../python/process_proof_graphs.py).

### Priority 3 — iterate over chapter lines

Walk every row in the stack, every cell in each row (skipping tag-name cells and `"main"` namespace cells). For any argument not already in `repl_map`, mint via `_mint_typed_var` ([`process_proof_graphs.py`](../../../python/process_proof_graphs.py)) using the SAME `digit_counter` / `set_counter` pair started in Priority 2 — the pair is shared so the v/V numbering grows monotonically across both priorities.

**Skip theorem implications** that are cited as justifications — these get replaced wholesale later with the globally-renamed form from `global_theorem_list.txt`, so their bound vars don't participate in chapter v-numbering.

*Seen:* [`process_proof_graphs.py`](../../../python/process_proof_graphs.py).

### Priority 4 — `_copy` derivation

Any raw variable ending in `_copy` must be renamed by appending `_copy` to the renamed base:

```python
for a in list(repl_map.keys()):
    if a.endswith("_copy"):
        base = a[:-5]
        if base in repl_map:
            repl_map[a] = repl_map[base] + "_copy"
```

So raw `repl_lev_3_2_copy` → if raw `repl_lev_3_2` was renamed to `v11`, the `_copy` form becomes `v11_copy`. Not `v12_copy`, not `v11_c1`, not anything else. This determinism is what lets the verifier's `_copy`-aware variable-substitution logic (`_replace_arg_safe` + the `_copy` suffix handling in `check_anchor_handling`) line up.

*Seen:* [`process_proof_graphs.py`](../../../python/process_proof_graphs.py).

---

## Pass 2 — w/W rename of bound vars whose raw form is `\d+`

After the four-priority Pass-1 v/V rename, an additional pass runs over every chapter cell whose raw form contains `(>[`. For each non-anchor `(>[bvars]…)` the bvars are partitioned by the SHAPE of their RAW name (looked up by walking the RAW cell and the current cell in parallel through their `(>[` brackets, position-by-position):

- raw shape matches `^\d+$` (the prover's freshly-minted bound-var indices) → renamed to `w<N>` (digit) / `W<N>` (set), with a counter that **starts at 1 per cell** and grows monotonically by unique name within the cell.
- any other raw shape (`repl_lev_*`, `it_0_lev_*`, `_copy`, …) → keeps the Pass-1 v/V name with the chapter-global counter.

Free variables and anchor-implication bvars are not touched. Theorem-anchor-implications stay skipped here too — they get replaced wholesale in the global-theorem step below.

**Why the partition.** The prover's raw `\d+` bound-var indices have no chapter-global meaning — they're locally fresh per implication and exist only to disambiguate the bvar slot from anything outside the implication. Renaming them per cell with a fresh w-counter is faithful and makes them visually distinct from chapter-global v/V free-var slots in the rendered proof.

The other raw bvar shapes — especially the `repl_lev_*` family used in integration scopes — are not freely chosen. The prover deliberately gives them the same v-name (after Pass 1) as the boundary-scope free variable they bind to, so that `premise element` and `validity name` checks can match by exact-string equality. Renaming those would break the pinning.

**Why per-cell monotonic-by-unique-name.** When the prover reuses the same raw `\d+` across nested `>[…]` of the same cell (intentional shadow encoding variable identification — `multiplied from` rule cells), the same raw name maps to the same w-name. Shadow is preserved; the verifier's `check_equalize_variable` walk-pairs-and-build-mapping logic still satisfies.

**Why per-cell restart at 1.** Counter is local to one implication tree (one cell call). Different cells start fresh, so each rule reads as `w1, w2, …` from its own `>[…]` outward. Co-derived alpha-equivalent cells (e.g. two `disintegration` siblings of the same existence form) stay distinct because their raw `\d+` bvars sit inside structurally distinct contexts — the partition pulls them apart at the raw layer, not the renamed layer.

**Verifier counterpart.** `verifier.py`'s normalizing helpers (`_normalize_expr_list`, `_normalize_implication`, the fresh-index scanner in `_substitute_signature`, `_reconstruct_implication`'s candidate filter) widen their regex from `[vV]\d+` to `[vVwW]\d+` so a chapter cell rendered with w-bvars canonicalises to the same form as a v-form reconstruction built from the theorem. `_alpha_canonicalize_bound_vars` was already alpha-blind (it collects every name that appears inside any `>[…]` regardless of letter prefix) and needs no change.

*Seen:* `w_rename_impl_local` and `_collect_non_anchor_bvar_lists` in [`process_proof_graphs.py`](../../../python/process_proof_graphs.py); ITERATION 4½ in `create_processed_proof_graph`.

---

## Pass 3 — `v→w` rename of cited theorem-anchor implications

After ITERATION 4 wholesale-replaces theorem-anchor implication cells with their `global_theorem_list.txt` form (v/V), a follow-on pass (ITERATION 5) applies a case-preserving `v→w / V→W` swap to every `[vV]\d+` token in those cells — but only when:

- the cell is at column index ≥ 3 (the rest fields, i.e. cited dependencies — never the chapter's own HEAD claim at column 0), or it is the head (column 0) of a `multiplied from` row other than the chapter's goal row, and
- the cell is a theorem-anchor implication (passes `is_theorem_anchor_implication`).

**Multiplied copies** ([D-719](../40_decisions.md#d-719)). A `multiplied from` row produces an instance of the theorem it cites, and the rows that use the instance cite it — in citation form. Its head therefore takes the citation form too, so a citation stays the exact text of the row it cites: the ordering pass (`proof_processing.ordered_scope_indices`), the nested placement (`proof_hierarchy`), the Lean certificate (`proof_export.certificate`) and the verifier's origin check all resolve a local source by exact text, and an instance is in no theorem list. A copy that keeps no non-anchor bound variable reads the same in both forms. The chapter's goal row keeps the theorem spelling even when it is a `multiplied from` row: it states the chapter's own theorem.

`zoom in` rows are exempt (`_prepare_processed_graph`, ITERATION 5): their dependency names the exact parent row, so it keeps the theorem spelling of that row. No other tag is exempt. An `expansion` row needs its source as an exact row of the chapter, so it must never cite a theorem-anchor implication; the guarded helper that did is now a dependency-free [`helper formulation`](../20_core_concepts/08_proof_tags.md#helper-formulation).

**Helper formulations restated with the chapter's anchor.** Right after ITERATION 5, `specialize_helper_formulations` restates every applied helper formulation. The compiler knows no anchor, so a helper binds even the set and the operation it reads through (`(>[W1,W2,w1,w2]!(preorder[W1,W2,w1,w2])(>[]!(=[w1,w2])!(strictOrder[W1,W2,w1,w2])))`), and an order notation, which reads by its operation, has no reading for `W2`. Each `implication` row that applies the helper fixes its binders: the helper's conclusion matched against the row's conclusion gives the values. A binder whose value is an argument of the chapter's anchor (the arguments of its `Anchor…` atoms) is replaced by it and leaves its binder list; the other binders stay bound. The applying row cites the restated helper (`(>[w1,w2]!(preorder[N,+,w1,w2])(>[]!(=[w1,w2])!(strictOrder[N,+,w1,w2])))`, read in the books ¬(ñ ≤ m̃) ∧ ñ ≠ m̃ ⇒ ¬(ñ < m̃)), which replaces the general row once per distinct restatement; the general row stays only while a row of another tag cites it. The restated row is still a guarded refutation of the conjunction's definition, with fixed arguments, so the verifier and Lean check it unchanged.

Anchor variables (`N`, `i0`, `s`, `+`, `*`, `i1`, `i2`, `id`,...) are never `[vV]\d+`, so the swap leaves them untouched. The lookarounds `(?<=[\[,])` / `(?=[\],])` confine matches to argument positions, so operator names never mis-match. `<digit>_copy` forms (e.g. `v1_copy`) are excluded because the lookahead requires `,` or `]` immediately after the digits.

**Why.** Cited foreign-theorem inner bvars used to render with the same `v / V` letter as chapter-global free variables, making it ambiguous whether `v3` in a chapter line was a chapter-local free variable or a bound variable scoped inside an applied theorem. Reserving `w / W` for the citation case removes that ambiguity at sight.

**Why this asymmetry between the chapter HEAD and rest cells.** The HEAD column of reformulation / OR-theorem chapters *is* a theorem-anchor implication — it is the theorem this chapter "owns" and proves. Rendering the HEAD in the same `v / V` form as `global_theorem_list.txt` keeps title/registry parity. The rest cells are *citations of foreign theorems* and get the `w / W` decoration, as does a multiplied copy's head, an instance of a cited theorem.

**Theorem implications outside the theorem list.** ITERATION 4 substitutes a theorem-anchor implication cell only on an exact text hit in the raw theorem list (or the external renames). Every other one — an or theorem's source implication, or a compact implication's canonical reconstruction of a proved theorem in a different variable numbering (`implication<N>[]` expansion and compilation rows; I-52) — binds all its variables and is renamed on its own ([D-489](../40_decisions.md#d-489)) by `theorem_rename_map`, the same map that names the global theorem list (anchor slots by the anchor's configured names, other tokens by first appearance via `_mint_typed_var`). Alpha-variants of one theorem therefore get one display form. It is never renamed with the chapter's map: that map only covers the chapter's own variables, so tokens beyond them stayed raw numbers (F14's chapter cited row 110 with binders `13` and `14`, which the Lean export cannot type), and the names it did assign belong to unrelated chapter variables.

**Verifier counterpart.** `verifier.py` defines a symmetric inverse `_revert_w_to_v_in_theorem_citation`. At every site that performs an exact-string membership test against `state.global_theorems` / `state.external_theorems` (`check_theorem_tag`, `check_externally_provided_theorem`, the origin meta-check at `rest[0]` for `implication` / `multiplied from` / `reformulated from` rows), the verifier reverts `w → v` on theorem-anchor citations before the lookup. The fold-based fallback (`_normalize_expr_list`, `_alpha_canonicalize_bound_vars`) — already widened to `[vVwW]\d+` — provides a safety net.

`check_implication` needs no change: its anchor branch uses `_normalize_all_vars_in_list`, which folds *every* argument token to `v1, v2,...` order-wise — so `w` and `v` collapse identically. Its non-anchor branch only ever sees non-anchor implications, which never carry the citation `w / W` (those are products of disintegration, handled by Pass 2).

**No renumbering — pure letter swap.** `v3 → w3`, `V5 → W5`. The digit is preserved, so a chapter row's cited theorem and its registry counterpart share the same numbering. The verifier's revert is the symmetric inverse.

*Seen:* `_v_to_w_in_theorem_citation` and ITERATION 5 in `create_processed_proof_graph` ([`process_proof_graphs.py`](../../../python/process_proof_graphs.py)); `_revert_w_to_v_in_theorem_citation` and `_is_theorem_anchor_impl_local` in [`verifier.py`](../../../python/verifier.py).

---

## External-theorem citation renaming

Until commit, externally-provided theorems (theorems imported from a sibling pipeline's `compressed_external_theorems.txt`, e.g. main-pipeline citing incubator output or vice versa) fell through to the chapter-local `repl_map`'s anchor-slot-style minting. This produced "penniless orphan" rendering: an incubator chapter citing a Peano-anchor external theorem would show that theorem with raw `i2`/`i3` slot names instead of the v/V → w/W convention used for internal theorems.

The fix introduces `rename_external_theorem(raw_expr, config)` (`process_proof_graphs.py`):

- Identifies the external's anchor by walking its outermost `(>[...]` for `(Anchor<Tag>[...])`.
- Filters via `config.external_anchors` (a top-level list in `ConfigVisu.json` — see [`04_configs.md`](../04_configs.md#configvisujson-the-runs-config-after-the-prover)). Currently `["AnchorPeano", "AnchorGauss"]`. Anchors not in the list fall through unchanged — the historical "rename via chapter-local repl_map" behaviour is preserved for unrecognised externals.
- For declared externals: maps raw anchor args to the anchor's canonical slot names from `config[anchor_name].short_mpl_raw` (e.g. for `AnchorPeano`: `1→N, 2→i0, 3→s, 4→+, 5→*, 6→i1`).
- Mints typed v/V names for non-anchor bound variables via `classify_args_by_defset` + `_mint_typed_var` — the same machinery used by Pass 1 / Pass 2, so external citations land in the same numbering scheme as internal ones.
- Returns the renamed expression. ITERATION 5 (Pass 3) then applies the same `v→w / V→W` swap to the citation form, yielding the w/W convention end-to-end.

Pipeline integration in `create_processed_proof_graph`:

- Loads the externals once before ITERATION 4 into `raw_external_set`: `compressed_external_theorems.txt` and the exe's compiled twins `precompiled_external_theorems.txt` (each external's precompiled form, plus its installed spelling where that differs: the rule of the compact it compiled to, which a chapter cites, `BlockMailProcessor::broadcastTheorems`) of every theorems folder of the graph's batches, less what another of those folders lists as compiled (`_graph_externals`; see *Pruning* for the folders).
- Builds `external_renames = {raw: v/V_form}` for each external whose anchor is recognised.
- ITERATION 4 chapter-cell substitution gets a new branch: if `orig_cell ∈ external_renames`, use the v/V form. Otherwise the cell is renamed on its own by `theorem_rename_map` (below).
- The post-iteration external-theorem collection emits `external_theorems.txt` carrying all three shapes (raw, v/V, w/W) — the verifier's three lookup paths each find a hit.

**Visual confirmation** on `1209_single_chapter_proof.txt` (incubator chapter heavily citing Peano externals):

```text
before: (>[N,i0,s](AnchorPeano[..])(>[i2](in[i2,N])(>[]!(=[i2,i0])(existence2[N,i2,s]))))
after:  (>[N,i0,s](AnchorPeano[..])(>[w1](in[w1,N])(>[]!(=[w1,i0])(existence2[N,w1,s]))))
```

`i2` (a chapter-local mint slot) → `w1` (the w/W citation form for non-anchor bound variables in cited theorems).

*Seen:* `rename_external_theorem` and the `external_renames` plumbing in `create_processed_proof_graph` ([`process_proof_graphs.py`](../../../python/process_proof_graphs.py)).

---

## Global theorem list renaming

Each row of `global_theorem_list.txt` — `(expression, method, reference)` — is renamed independently using Priorities 1–2 only (no chapter lines involved at this stage):

```python
thm_repl_map = get_anchor_mapping_from_expr(raw_thm_expr, config)
thm_arg_type = classify_args_by_defset(raw_thm_expr, config)
thm_counters = {"digit": 1, "set": 1}
for a in get_all_args(raw_thm_expr):
    if a not in thm_repl_map:
        thm_repl_map[a] = _mint_typed_var(a, thm_arg_type, thm_counters)
renamed_theorems[i][0] = replace_keys_in_string(raw_thm_expr, thm_repl_map)

# Induction variable (col 3) renamed with the same map
if method == "induction":
    renamed_theorems[i][2] = thm_repl_map.get(raw_ind_var, raw_ind_var)
```

The chapter's Priority 2 is this same map, so the chapter and the theorem list name the theorem's variables alike. This is the *shared seed* that keeps chapter and theorem list in sync — part of [I-10](../30_invariants.md#i-10).

---

## Book names

The last step before the files are written, `name_book` ([`process_proof_graphs.py`](../../../python/process_proof_graphs.py)), replaces every intermediate name by its book name ([D-669](../40_decisions.md#d-669), [I-373](../30_invariants.md#i-373)). The names come from `preferred_names.Namer` ([`preferred_names.py`](../../../python/preferred_names.py)):

- **Letters.** Every slot of an MPL may give a list of letters in order of preference (`preferred_names` in `ConfigVisu.json`, set in the MPL editor; [`04_configs.md`](../04_configs.md)). The atoms of an expression are read premises first, then the conclusion; the premises by layers of their dataflow: first those whose input variables no other remaining premise outputs, in order of appearance, then the next layer; a cycle takes the first remaining premise. A variable takes the list of its first slot in that order that gives one; the slots of `in` and `=` count only when no other slot names the variable (`LAST_RESORT`), so a typing premise, which comes first, does not take the letters of the slots that say what the variable is. A compiled name's slot gives the list of the first slot holding its parameter in the name's definition (the shared GL binary registry), `in` and `=` last, found the same way through further compiled names (`inherited_letters`); an anchor gives none. Of its list a variable takes the first letter no name in use holds, then the list again with index 1 (`a₁`, `b₁`, …), then index 2. There is no default letter: a variable no slot names keeps its intermediate name, and `name_book` stops, naming the variable's slots, so the MPL editor can give one of them letters.
- **Theorems.** A theorem names its variables in that order, the anchor names being taken (`a + b = c`, `b + a = d`). The theorem list holds these names, the induction variable included; the raw source of a reformulated or or-theorem row stays raw.
- **Chapters.** A chapter keeps its theorem's names (it names the theorem's variables as the list does, Priority 2). Every other proof variable is new: row by row, cell by cell (the tag excepted, namespaces included), it takes the first free letter of its slot's list (`e` after the theorem's `a`, `b`, `c`, `d`).
- **Bound variables.** The `w`/`W` variables of a cell are named inside that cell the same way and carry the tilde (`ã`, `b̃`, `ã₁`).
- **Theorem cells.** A theorem cell takes the theorem's names; a citation (`w`/`W` variables, column 3 on, and a multiplied copy's head) carries the tilde on every variable, so removing the tildes gives the theorem list's entry. A cell with both kinds asserts.
- **Externals.** `external_theorems.txt` is written again with the same names: raw forms stay, the `v`/`V` forms take the theorem names, the `w`/`W` forms the citation names.

An integration goal's marker (`<goal>_integration_goal`, a row or a dependency) is named as its goal. A cell's names depend on its text and the chapter's names only, so a dependency stays the text of the row it cites; the names are a renaming of the intermediate ones, one to one within each cell, so no check that compares texts or structures sees a difference. A name is a letter, the optional tilde and an optional index in subscript digits: it holds no ASCII digit, so it meets neither an anchor numeral (`i0`) nor a name the verifier mints (`v1`, `b1`). No `[vVwW][0-9]+` token is left in a written cell (asserted, naming the slots of each unnamed variable); the books' readers check it again (`generate_full_proof_graph.read_stack`, `read_theorem_list`). The incubator's theorem list written between batches (`create_processed_theorem_list`), which the simple-fact conversion reads, keeps the intermediate names.

*Seen:* `name_book`, `_name_chapter` in [`process_proof_graphs.py`](../../../python/process_proof_graphs.py); `Namer`, `inherited_letters`, `processing_names`, `rename` in [`preferred_names.py`](../../../python/preferred_names.py); tests in `tests/test_preferred_names.py`.

---

## Anchored implications are replaced wholesale

Implications cited as `theorem` justifications — e.g. chapter row 2 of `0_single_chapter_proof.txt`:

```text
(>[s,+,i1](AnchorPeano[N,i0,s,+,*,i1])(>[v1,v2](in2[v1,v2,s])(in3[v1,i1,v2,+])))	main	theorem
```

are NOT renamed via the chapter's repl_map. They are replaced verbatim with the globally-renamed form from the theorem list. This keeps chapter citations aligned with the authoritative theorem registry regardless of each chapter's local v-numbering.

`is_theorem_anchor_implication(expr)` at [`process_proof_graphs.py`](../../../python/process_proof_graphs.py) detects these implications (outer `(>[...]` carrying an `(Anchor<Tag>[...])` premise).

---

## Pruning

`_prune_proof_graph(raw_theorems, raw_stacks, theorems_dirs, required)` at [`process_proof_graphs.py`](../../../python/process_proof_graphs.py) is the pruning step: drop chapters for theorems that did not survive the compressor. The survivors are the theorems the compiled theorem lists (`compiled_theorems.txt`, the compressor's pool in compact form) of the graph's theorems folders name; a breadth-first walk keeps every raw theorem their chapters cite, and the graph's externals leave it as imported. When no compiled list names a raw theorem, the graph stays whole. The folders are the graph's batches' own: `run_modes._finish_full_graphs` hands the main graph the main batches' theorems folders and raw proof-graph folders, each once in run order (`run_modes._theorems_folders`, `run_modes._raw_folders`, below the output root; the run's `theorems` and `raw_proof_graph` alone for every shipped run). `_load_raw_graph` joins several raw folders in the order of each folder's first batch: their theorem lists follow one another, and every chapter takes the name its theorem's position in the joined list gives (a chapter file no theorem of its folder names asserts). A folder shared by batches that are not neighbours in the run joins once, at its first batch, with all its rows. These run folders must hold their compiled list and externals, which the run's set-up writes (`_folder_lines` asserts the files), and every run raw folder its `global_theorem_list.txt`, which every batch writes (`_load_raw_graph` asserts it). The externals (`_graph_externals`) are each folder's `compressed_external_theorems.txt`, less the theorems another folder lists as compiled: a theorem one main batch proves stays a theorem of the book when another batch's folder was given it as external; two folders that each list a theorem the other compiles as external assert. The same externals, with the compiled twins, give the external tags and citation renaming. A single folder keeps all its externals. The shortcut's main graph reads the main batches' folders below the shortcut's own output root, as the full run's does; the incubator graph reads its raw folder and the theorems folder beside it (`raw_dir.parent / "theorems"`), where a missing list is no error; [D-722](../40_decisions.md#d-722). Chapters for non-survivors are removed before renaming.

---

## Anchor-implication normalisation

`normalize_anchor_implications(raw_theorems, raw_stacks)` at [`process_proof_graphs.py`](../../../python/process_proof_graphs.py) is a no-op: anchored theorem implications keep their original `>[...]` binder lists, anchor slots included ([I-11](../30_invariants.md#i-11), inverted by [D-75](../40_decisions.md#d-75)).

---

## Induction-scope deletion

`strip_induction_scopes(stack)` at [`process_proof_graphs.py`](../../../python/process_proof_graphs.py) runs on every raw chapter right after the anchor step, before any renaming reads a scope cell ([D-519](../40_decisions.md#d-519)). The prover's induction scopes (`_boundary_is_<chain>_<names>` segments) int scopes (`_boundary_int_scope_<premise>_<witness>` segments, [D-578](../40_decisions.md#d-578)) and `_if_` scopes (`_boundary_if_<premises>` segments, the head of one induction hypothesis firing, [D-723](../40_decisions.md#d-723)) carry no assumption, so readers see their rows at the enclosing scope:

1. Every validity name, the row's own and each dependency's, loses its `_boundary_is_…`, `_boundary_int_scope_…` and `_boundary_if_…` segments (`strip_induction_scope_segments`); an OR branch or subproof opened inside such a scope moves up with it.
2. Non-canonical duplicate raw rows (later rows sharing an earlier row's raw statement and scope) are dropped upfront. A row that now cites itself — the `induction scope` row depositing a goal at the root, the `int scope` row promoting a statement to the parent, or a `zoom in` of a source into either kind of scope — is replaced in place by the row it cited (following such rows against the pre-mutation identity snapshot to the first non-identity derivation), which leaves its own place. If any row along the chain sits earlier than the current index or the resolved source is already removed, the current row is dropped instead of moving an earlier row, so the goal row is never displaced and always stays first.
3. Of rows sharing one key (expression, scope) after the merge, the one whose resolved raw source finishes earliest in bottom-up citation postorder (`_postorder_citation_ranks`) stays — guaranteeing acyclicity for any closed acyclic raw chapter while keeping the goal row first ([D-1186](../40_decisions.md#d-1186)); rows that were reached from the goal row before and are not reached any more are dropped. Sibling int scopes of one group merge this way.
4. Asserted: no stripped segment and no `induction scope` or `int scope` row remains, one row per key, and the removal creates no citation cycle. A chapter without either kind of scope is returned unchanged.

The verifier, the Lean export and the HTML read only the processed graph, so none of them needs to know induction scopes or int scopes.

---

## Induction-triad detection

The verifier expects induction theorems to produce three consecutive chapter files in strict order:

```
<N>_induction_typing.txt
<N+1>_check_zero.txt
<N+2>_check_induction_condition.txt
```

The processor emits these chapters with consecutive numbers by design. The induction-typing chapter is new on the current branch — part of the fix in [`docs/agentic_swdd/induction_typing_plan.md`](../induction_typing_plan.md). On older branches, only the zero + condition pair exists (two consecutive chapters). The verifier's `build_chapter_theorem_map` asserts the triad by filename pattern — a mismatch raises `AssertionError`.

---

## Output format — row structure

Each chapter file is tab-separated. Each non-empty line:

```text
expression \t namespace \t tag \t [rest fields...]
```

The rest fields alternate `expression \t namespace \t expression \t namespace \t...`, citing dependencies and arguments specific to the tag.

Example row (from `0_single_chapter_proof.txt`):

```text
(in3[i0,i1,v1,+])	main	implication	(>[s,+,i1](AnchorPeano[N,i0,s,+,*,i1])(>[v1,v2](in2[v1,v2,s])(in3[v1,i1,v2,+])))	main	(AnchorPeano[N,0_copy,s,+,*,i1])	main	(in2[i0,v1,s])	main
```

Decoded:

- Head: `(in3[i0,i1,v1,+])` — what this row asserts.
- Namespace: `main`.
- Tag: `implication` — fired an inference rule.
- Rest fields — alternating `(expr, ns)` pairs:
 - `(>[s,+,i1](AnchorPeano[…])(>[v1,v2](in2[…])(in3[…])))` in `main` — the rule that fired.
 - `(AnchorPeano[N,0_copy,s,+,*,i1])` in `main` — the anchor premise that matched.
 - `(in2[i0,v1,s])` in `main` — the other premise that matched.

Note the `0_copy` — that is the Priority 2.5 rewrite of a raw `x`-prefixed anchor variable.

---

## `global_theorem_list.txt` — the theorem registry

Three columns:

```
theorem_expression \t method \t reference
```

Methods include `single chapter proof`, `induction`, `reformulated statement`, `incubator back reformulation`, `or theorem`, `or elimination`, and `proved not broadcast` (plus debug-only `debug`). Reference is `-1` for a single-chapter proof, the induction variable for induction, and the source-theorem expression for derived chapter kinds.

Historical rows illustrating the three-column layout. The first two predate complete anchor binding: their free anchor variables violate the current I-4 contract, so these rows must not be copied as fresh inputs.

```text
(>[i0,s,+,i1](AnchorPeano[N,i0,s,+,*,i1])(>[v1](in2[i0,v1,s])(in3[i0,i1,v1,+])))	single chapter proof	-1
(>[i0,s,+,i1](AnchorPeano[N,i0,s,+,*,i1])(>[v1](in2[v1,i0,s])(in3[i1,v1,i0,+])))	induction	v1
(>[N,i0,s,+](AnchorGauss[N,i0,s,+,*,i1,i2,id])(>[v1,v2](in2[v1,v2,s])(>[v3](interval[N,+,i0,v2,v3])(existence4[N,+,v3,v1,i0]))))	reformulated statement	(>[1,2,3,4](AnchorGauss[1,2,3,4,5,6,7,8])(>[9,10,11](limitSet[1,4,9,10,11])(>[12](in2[10,12,3])(>[](interval[1,4,2,12,9])(interval[1,4,2,10,11])))))
```

The `reformulated statement` reference field uses the *raw integer-indexed* form of the source theorem — this is what the verifier's reformulation checker uses to match shapes.

---

## Weaknesses

### Known & tracked

- **Induction triad ordering is asserted, not defended.** The verifier raises `AssertionError` on malformed numbering. Stage 6 is the single producer of these processed filenames, so the invariant holds by construction — but a regression in the filename numbering would take down the verifier rather than degrade gracefully.

### Suspected fragility

- **The book's last chapter is the deepest, not a declared goal.** Each batch's section ends with its deepest uncited theorem ([D-592](../40_decisions.md#d-592), [D-818](../40_decisions.md#d-818)). A section whose intended final result rests on fewer theorems than another uncited theorem ends with the deeper one.
- **Regex-based anchor parsing.** `get_anchor_mapping_from_expr` uses regex against the theorem expression to identify the anchor name and slot mapping. A theorem that contains the substring `Anchor` in a non-anchor position (unlikely in current codebase, but not ruled out) would confuse it.
- **`x`-prefixed anchor-var detection.** Priority 2.5 assumes anchor-handling rows use `x<N>` names. A rename of that convention upstream would silently break `_copy` derivation — the Priority-4 step then generates incorrect `_copy` names.
- **`replace_keys_in_string`'s safety.** Priority 2 replaces `raw_name → v<k>`. The replacement is done via regex with lookarounds (similar to verifier's `_replace_arg_safe`), but the implementation differs. A raw name that is a substring of another raw name (e.g. `v1` vs `v10`) would break without proper lookarounds. Current code uses argument-boundary lookarounds, but adding a new chapter format that could alter boundaries would need re-validation.

### Not exercised by tests

- **Cross-chapter repl-map consistency.** No test asserts that two chapters' `repl_map`s are *consistent* with the same theorem when they both reference it. Practically: the Priority-2 seeding means they should be, but a regression in seeding would only show up as a verifier failure on the affected chapters.

---

## Open questions

- **OPEN-14 — RESOLVED.** The x-prefix originates in `ProofGridBuilder::prehandleAnchor` in [`proof/proof_grid_builder.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/proof_grid_builder.cpp). The grid-wide pre-pass handles anchor-slot copies under its mode and recursion-subtree conditions; see [I-188](../30_invariants.md#i-188). Stage 6's Priority 2.5 translates these names to the configured copy spelling. Changes to the source convention require coordinated processing changes.
- **OPEN-15 — RESOLVED.** A chapter-less survivor would appear in `global_theorem_list.txt` but have no chapter file referring to it. The chapter iteration in `process_proof_graphs.py` constructs `fname_to_raw_thm` by mapping expected filenames (per theorem method) to theorem expressions — so the map covers every survivor, but if the file does not exist on disk, no chapter-processing call visits it. Downstream, the HTML generator and verifier likewise visit only existing files. The theorem is effectively invisible to chapter-level audit. Detection: run the verifier and check whether the theorem's rendered chapter appears in its expected row count; if a `method = induction` theorem has no accompanying `induction_typing/check_zero/check_induction_condition` triad, `build_chapter_theorem_map` raises loudly, while `method = single chapter proof` and reformulation chapters need the general correspondence cross-check.

---

## See also

- [`10_pipeline/07_html_export.md`](07_html_export.md) — downstream consumer.
- [`10_pipeline/08_verifier.md`](08_verifier.md) — downstream consumer + chapter-format enforcer.
- [I-10](../30_invariants.md#i-10), [I-11](../30_invariants.md#i-11) — renaming invariants.
- [`20_core_concepts/08_proof_tags.md`](../20_core_concepts/08_proof_tags.md) — tag vocabulary.

## Repeated expression processing

`process_proof_graphs.py` and `create_processed_proof_graph` memoize argument
extraction, type classification, theorem-shape recognition, and binder/citation
renaming within one call. The configuration is fixed for that call and the caches
are released on return. Chapter-specific replacement maps and variable counters
remain separate and retain their existing visitation order. Mutable chapter rows
are copied independently; immutable string cells are shared until replacement.

## A case cites its own fact, not the convergence it feeds

Before arranging the book, `create_processed_proof_graph` lets every chapter pass through `proof_hierarchy.cite_case_facts_locally`. An `or convergence` row derives a fact at the scope of a case split from the same fact in every case. A row inside one of those cases may cite the converged fact (the prover's history recorded the parent's statement, which the case sees, and the export keeps a dependency recorded at `main`, [I-39](../30_invariants.md#i-39)); through the convergence it then cites its own case, and the reader, which shows each case as one intact card, cannot place the card both before and after the convergence. The citation is re-pointed to the case's own row of the fact, the row the convergence cites: the same expression at the case's scope, which the citing row sees, derived without the citing row. Nothing else changes; chapters without the pattern stay byte-identical (run main after the HWD rung 1 main sync: none of its files; run hwd: one citation, HWD1 row 1.1a). See [D-819](../40_decisions.md#d-819).

Then `proof_hierarchy.localize_case_derivations` handles the longer form of the same pattern: a row inside a case cites a parent-scope row that the parent derived from convergences the case feeds (HWD1 row 1.1b: `main` derives the product witness of a·b from the converged a ∈ ℕ and b ∈ ℕ, and the case a = 1, b = c rewrites it). The parent-scope chain from those convergences to the cited row is copied into the case, each copy citing the case's own rows and the other copies; the case's rows cite the copies; rows left without consumers are removed, never the goal. Chapters without the pattern come back unchanged. See [D-895](../40_decisions.md#d-895).

## Dependency-first order inside existing proof scopes

[`proof_processing.py`](../../../python/proof_processing.py), `order_main_scope_rows`, orders main and incubator rows after all renaming and external-tag resolution. Each exact namespace is an independent arrangement graph; recorded cross-scope references remain interfaces rather than local ordering edges.

`ordered_scope_indices` resolves exact local facts first, then bound-name-equivalent theorem-import rows. It recognizes registered theorem citations, integration-goal templates and the existing optional second OR license. An unresolved ordinary local citation or a cycle asserts. It does not infer a proof, change a tag, or remove a dependency.

The renderer reverses rows inside each scope, so the processor stores a dependency-first order backwards. `order_scope_rows` fills only that namespace's original positions, retaining the first chapter goal, every namespace position and the exact row multiset. This local pass preserves its input scope positions and the goal-row checker contract. The final hierarchical pass below determines the positions of nested cards. See [I-305](../30_invariants.md#i-305).

### Given rows open each chapter part

Every chapter part's main scope opens with what it is given ([D-686](../40_decisions.md#d-686), [I-376](../30_invariants.md#i-376)). `order_main_scope_rows` reads the theorem's premises, anchor first, and its negated conclusion (`proof_processing.py`, `theorem_givens`) and passes them to `ordered_scope_indices` for the main scope only. `given_prefix` puts the given anchor row first, directly followed by the transparent chain of its disintegration (`proof_reader.py`, `disintegration_chain_source`, the same chain the reader's disintegration block groups), then the theorem's other premises in the theorem's order, the induction assumptions (`recursion` rows: case equality, seed, hypothesis) in their current order, and last the negated conclusion a proof by contradiction at main assumes. Every `task formulation` row at main is one of these three kinds (scan of both 11-09 books: 2,032 anchors, 741 premises, 1,116 negated conclusions); any other asserts. The chapter goal stays last even when it is given (a typing part whose goal `n ∈ ℕ` is a premise), and a disintegration that proves the goal itself (an incubator theorem `0 ∈ ℕ`) keeps its chain as the end of the proof. None of these rows has a source outside the prefix, so the order stays dependency-first; the private-helper, frontier and search passes keep the prefix in front as hard precedences. The intermediate reorders of rewrite placement run without the givens; the following scope passes restore the prefix.

## Main book dependency order
`proof_processing.py`, `order_main_book`, orders the chapters in three steps ([D-592](../40_decisions.md#d-592)):

1. **Citation sort.** The independent certificate citation contract supplies the theorem dependencies. A stable topological order chooses the lowest incoming ready index; the registry arrives in the prover's order, batch by batch, so a chapter moves later only when it cites a theorem listed after it. Extra precedence keeps the original canonical proof before equivalent copies.
2. **Compaction inside batch stretches.** `arrange_stretches` cuts that order into stretches, maximal runs of consecutive chapters with one key, and runs the private-helper, frontier and insertion-search passes below inside each stretch, scoring only the stretch's own citations, with the stretch's deepest theorem (step 3) fixed as the last chapter. The key is the batch that proved the chapter (`order_main_book` with the rows' `sections`, [D-818](../40_decisions.md#d-818)): the registry arrives as one run per batch in path order, no batch cites a theorem of a later batch (asserted, naming both theorems), so the citation sort keeps every batch together and each batch is one stretch, the book's section of that batch (asserted: the batch of every position is unchanged). No chapter leaves its stretch, so the stretches keep their order and no citation points forward. Run main's main book has five sections on each branch (Peano, Gauss, FTA1, FTA2 and the tip ENT1 or HWD1), the incubator book six (IncubatorPeano1 … IncubatorFTA1). Peano and Gauss have one batch per anchor and keep the order the anchor stretches gave them. A graph processed outside a run has no batches: its stretches are its anchors.
3. **Deepest theorem last.** Each stretch ends with its deepest theorem that no other chapter of the stretch cites or must precede: the most distinct theorems it rests on through citations, across the whole book, ties to the larger theorem text. It is chosen before the passes of step 2, independent of the order, and placed last; every pass receives it as its terminal and keeps it there. A pass changes the layout only for a strict cost gain, and from the second round on the theorem is already last on the input, so a round either keeps the order or lowers its cost and the repeated processing rounds settle. Two earlier forms cycled: a tie broken by position, and passes run with the deepest theorem free and moved last afterwards ([D-592](../40_decisions.md#d-592)).

The registry and all chapter filenames are permuted together; row bodies, subproof sections and induction bundles remain unchanged. Incubator uses the same ordering path with its insertion search bounded to distance 512. Live Lean selections use exact index lists with complete-anchor coverage, as described in the external proof export chapter.

## Direct equality-chain fusion
After scope ordering, `proof_processing.py`, `compact_main_equalities` and `fuse_equality_chains`, shorten same-namespace equality1 chains under the existing rule. The two original rows must explicitly cite every oriented source-to-final argument equality. Transitive paths or reverse equalities alone do not qualify. Delete the intermediate only when it has one explicit consumer and is not the first physical row of any namespace. This preserves the goal and subproof discovery order, never removes assumptions or witness/definition/boundary rows, and strictly decreases total rows. Iterate to a fixed point while preserving the remaining row order: each new citation was already a proof ancestor of the consumer. Then order the book. Incubator is unchanged. The existing GL checker and independent Lean terms validate the final artifact.

## Primitive disintegration retained
The main fixed-point pipeline preserves the original `expansion` and `disintegration` rows. It no longer calls `compact_main_definitions`; the positive-projection implementation and both checker rules remain available for historical compact artifacts and focused tests. Main graphs are regenerated from raw input, not expanded from a guessed compressed derivation. Reader-only disintegration blocks expose their source and externally consumed products while retaining all primitive rows.

## Private-helper layout candidates
`proof_layout.py`, `private_helper_order`, schedules each scope and each batch stretch of the book backwards, choosing a ready private producer immediately before its sole consumer where precedence allows. `layout_score` uses the frozen equally weighted distance, private gaps, live frontier and crossing-arc objective with an exact integer common denominator. `improve_private_helpers` accepts only strict improvements, preserving the existing legal order on a tie or loss. Canonical equivalent-proof precedence and main goal-last constraints are required but excluded from cost. Scope grouping runs after compaction, so it changes only row positions within existing namespace slots. Book grouping works inside one anchor stretch and retains complete theorem bundles and exact index selections.

### Conservative main-scope slicing
`proof_goal_slice.py`, `slice_unused_main_rows`, removes only uncited ordinary main-scope leaves to a fixed point. Every subproof row and all assumption, witness, boundary, import and definition tags are retained. Alpha-equivalent scoped citations count as uses; cross-scope interfaces are unchanged. The resulting actual graphs require both verifier and connected Lean acceptance.
## Earlier equality support and unaffected properties
`proof_shortcuts.py`, `shorten_equality_paths`, runs after private grouping. It can replace two equality1 rewrites by one using directly oriented equality facts already earlier in that namespace. It can also bypass an equality rewrite of a named conjunction when the exact desired property is already a positive projection of the pre-rewrite source. Only the single-consumer equality1 intermediate is removed, outside each namespace's first row; all involved references stay in the same namespace. Both rules already exist and remain unchanged. `shortcut_main_equalities` requires the exact anchor registry and leaves incubator untouched. For a run that splits an anchor across batches, `run_modes._finish_full_graphs` passes the actual last batch for each anchor into `create_processed_proof_graph`, `process_to_fixed_point` and the equality pass. The pass opens exactly that registry; it never substitutes a different registry if the selected file is missing. The connected Lean exporter receives the same mapping and selects the corresponding batch config and registry. Canonical unsuffixed names remain the defined default for standalone callers.
## Frontier scheduling candidates
After private grouping, `proof_layout.py`, `frontier_order`, selects a ready vertex that leaves the fewest live producers, breaking ties by closed producers and existing rank. `improve_frontier` accepts only a strict improvement under the unchanged full layout cost, so a frontier-only gain cannot override a worse combined score. Each scope remains in its namespace slots; the main goal and canonical proof precedence remain fixed. Book scheduling works inside one batch stretch and keeps induction bundles and exact source-index selections.

## Equality rewrite placement
`proof_rewrite_placement.py`, `place_conclusion_rewrite`, may replace multiple private equality1 premise rewrites with one explicit implication application on their original facts and one equality1 on its conclusion. Pure structural matching and exact oriented equality support must accept the candidate; the processor never calls the verifier. The completed graph still requires independent GL and Lean acceptance. Earlier exact intermediate conclusions may be reused; otherwise the new implication row is counted explicitly. Only same-scope single-consumer premise rows outside namespace-first positions can be removed, and each accepted move strictly reduces rows. Full verifier and connected Lean remain mandatory.

A newly needed implication result occupies one removed premise row's existing namespace slot. `place_conclusion_rewrite` then restores dependency order only inside the surviving namespace slots. The new namespace sequence is therefore a subsequence of the input sequence even when main and child rows interleave; registered theorem keys remain available to the strict ordering resolver.

Rewrite placement first checks the unchanged conclusion against the original premises. If that ordinary implication is valid, it removes the private premise substitutions without adding any new row. Only otherwise does it construct a mapped atomic conclusion and a final equality step. Every selected equality premise has its exact structural and oriented support checked before rewriting.
## Exact and bounded arrangement search
`proof_layout_search.py`, `search_layout`, exhaustively minimizes the frozen cost for up to eight vertices. Stretch ordering and scope-local search on larger graphs first reach an adjacent-swap local fixed point and explore two deterministic insertion sweeps with displacement at most six. A second strict-improvement search starts from that result, explores every legal insertion distance (at most the vertex count minus one) in two further sweeps, and ends at another adjacent fixed point. `LayoutState.adjacent` computes exact integer cost changes using fixed degree balances, neighbor-position bitsets and a histogram of frontier cuts. An adjacent exchange updates only the moved vertices' neighbors and one frontier cut; repeated evaluation of the same candidate reuses its result until the next applied exchange. The independent full-score oracle checks the incremental state. Hard proof/canonical precedence and terminal goals remain mandatory; scopes retain their slots and book induction bundles stay intact. The larger-graph result is a bounded local search, not a global minimum.

The separate reporting tool `.scripts/proof_processing_bounds.py`, `structural_lower_bound`, tightens the existing optimum interval using mandatory path lengths, distinct incident spans and forced crossing pairs. It leaves the frozen cost and all acceptance comparisons unchanged. Both baseline and final graphs receive the same report; large-graph intervals remain bounds rather than a claimed exact optimum.


## Processing to a fixed point
`proof_convergence.py`, `process_to_fixed_point`, repeats the accepted main-book stage-six pass order until its complete theorem registry and every physical row/position are unchanged. Recompute filename bundles after each book permutation using the existing naming callback. Every round preserves goals and namespace discovery and cannot grow a physical chapter before book renumbering. A repeated nonterminal state asserts instead of returning a capped partial result. Incubator dispatches to `process_incubator_book`: one combined dependency/private-helper/frontier/search scope pass and one book ordering whose search inside each batch stretch uses insertion distance at most 512. It does not run semantic row reduction or repeat layout to a fixed point. Main retains the complete accepted transformation family and exact convergence. This is a fixed point of the stated rewrite and layout family, not a universal shortest proof or global layout optimum.


## Final recursive subproof placement

`proof_hierarchy.py`, `order_main_hierarchies`, runs after `process_to_fixed_point` in `process_proof_graphs.py`, `create_processed_proof_graph`, and once more on the named chapters after `name_book`: the reader plan orders independent operations by their spelling (`producers_first`), naming can swap two spellings, and the HTML plans the named rows, so the stored order must come from them (names keep the first arrangement's reading order). It is a pure, idempotent row permutation: the accepted mathematical rows are unchanged by this final pass, every row and its namespace remain verbatim, the book registry and induction bundles retain their order, and the main goal remains the first stored row. Earlier scope-local passes retain namespace positions; this final layout pass may change positions and discovery order while preserving the entire scope tree and membership.

`resolved_dependencies` replays the certificate's exact-scoped/alpha-theorem resolution precedence, including cross-scope edges and the existing template, compilation and optional OR-companion contracts. `proof_reader.py`, `reader_plan`, contracts intact scopes and semantic operation blocks into units, then `schedule_nodes` topologically orders those units; at main it opens with the given units (`given_units`: the anchor row, the block of its disintegration flagged `axioms`, the other given rows in stored order), which keeps the processing prefix above. Disintegration groups one source's transparent expansion chain; the anchor's chain is the axioms block, which never joins an integration or firing block (`private_support`, `firing_part`). Integration groups a recorded construction application and its private support, including whole subproofs; shared support remains outside. A firing of the induction hypothesis groups the steps from the introduction of the values the hypothesis is applied to up to the firing, per scope on its way from main ([`07_html_export.md`](07_html_export.md#firing-of-the-induction-hypothesis)); the prover's induction and int scopes, deleted above, play no part in it. A scope's OR cards (`_ordis_`, `_orint_`) are one consecutive scheduling cohort without an extra counted wrapper when that contraction leaves the scope's units acyclic (`contracts_acyclically` on the graph of `unit_requirements`). When a card needs another card's result through a unit of the scope outside the cards, as two interleaved case analyses do (a refuted case's receipt reduces its OR at the parent, and a case of the other OR uses the reduced OR; row 1.1c of HWD1), each card is a unit of its own, still one intact scope, placed after its prerequisites ([D-820](../40_decisions.md#d-820)). `nested_order` remains the scope-only permutation helper. A cycle among the scheduled units asserts; there is no scope splitting or flattening fallback. `hierarchical_scope_items` checks that reverse storage expands into contiguous nested blocks and supplies the renderer's exact sequence.

The complete expanded proof, including hidden theorem-import rows and cross-scope dependencies, is the ordering measurement unit. A reader chapter aggregates all its induction sections. A collapsed card changes visibility, never proof-step count or dependency obligations. Whole-proof layout costs must be compared under the same definition on baseline and result; the older independent-scope costs are not interchangeable. A perfect attainable layout can have unavoidable crossings. See I-306 and D-510.

## Exact runtime reuse

`proof_convergence.py`, `process_to_fixed_point`, owns separate call-local scope-order and layout-search caches via `_ensure_main_scope_order_cache` and `_ensure_layout_search_cache` (preserving cache isolation on standalone calls). Scope-order keys include every row cell, the complete registered theorem-key set, every layout option and the theorem's givens; within a scope-order cache, `_scope_dag_and_prefix` separates invariant dependency/prefix construction from `_apply_scope_layout` (`group_private`, `group_frontier`, `group_search`) so consecutive layout passes on unchanged chapters reuse the topological base. Across fixed-point rounds, `process_to_fixed_point` reuses one loaded anchor-registry dictionary in `shortcut_main_equalities` (`proof_shortcuts.py`) and tracks settled `(theorem, rows)` pairs (`settled_chapters`) so converged chapters are skipped cleanly on subsequent rounds via `active_files`.

Across a multi-branch tree finalization, `run_modes._finalize_tips` wraps sequential branch finalizations in `layout_search_cache` and `proof_processing.finalization_chapter_cache` (released on exit of `_finalize_tips`). Both `order_main_scope_rows` and `proof_hierarchy.order_main_hierarchies` key their shared entries by exact rows plus the subset of registered theorem keys relevant to that chapter's non-local / compilation / hierarchy citations (`_relevant_scope_known` and cited alpha keys), giving exact reuse on upstream batches shared across branches (`ENT2`, `HWD1`).

`proof_layout.py`, `layout_score`, counts crossing arcs by a producer-grouped endpoint prefix tree over dense integer positions; `improve_private_helpers` and `improve_frontier` skip scoring when a candidate equals the input order and reuse active `_SEARCH_CACHE` results. `proof_layout_search.py`, `LayoutState`, indexes vertices to dense `0..n-1` integers with precomputed position bitmasks and fast-exits blocked step-0 insertions before computing consumer arrays; tiny scopes (`n <= 8`) enumerate only legal topological orders in ascending rank lexicographical order scored inline by `_score_dense_order`.

`order_main_book` scans chapter implication citations directly via `_chapter_theorem_citations` and cached `_implication_alpha_key` instead of constructing intermediate graph dataclass objects. Module-level bounded LRU caches (`citation_key`, `theorem_givens`, `proof_hierarchy._expr_info`, `preferred_names._processing_names_cached`), single-pass `expression_utils.replace_keys_in_string` token substitution, and precompiled argument/anchor regexes avoid repeated parsing across chapters without persisting per-run state.

`proof_layout.py`, `frontier_order`, keeps remaining consumer counts and ready-vertex prerequisite counts. Closing producers are exactly the incoming producers with one consumer left; the common current-frontier term cancels from all candidate comparisons. The candidate score and original-rank tie break are unchanged and are checked against an independent full-remaining-graph implementation.

`proof_layout_search.py` additionally checks hard precedences via `_req_out_sets`, uses degree-1 and degree-2 integer position comparisons in `_crossing_balance_ids` and `_improve_insertion_id` (keeping the bitset path for higher degrees), runs single-evaluation adjacent swaps in `LayoutState._adjacent_descent`, and checks `_search_layout`'s final score via `_score_dense_order`. `proof_layout.py` skips copying `edges` when already a `set` or `frozenset`. `proof_hierarchy.resolved_citations` replaces its pending-row scan with an event-driven max-index heap woken by emitted exact and theorem-alias keys while re-resolving on pop to preserve exact precedence and error contracts. See [D-1261](../40_decisions.md#d-1261).

Main-book selection uses the shared `python/proof_export/corpora.py` registry. `python/proof_export/rule_matching.py` owns pure implication matching for processing and captions; `visu_helpers.py` retains the established helper names as imported compatibility exports. The external verifier remains independent and receives the full completed chapter and real verifier state.

## Shared citation resolution policy

`python/proof_export/citation_policy.py`, `resolve_citation_source`, owns the precedence used by scope ordering, nested placement and certificate emission. Compilation prefers a registered theorem; otherwise exact local sources precede theorem-row aliases, and `zoom in` requires exact local identity. An unavailable exact producer blocks external fallback. Only an absent producer may resolve as a registered theorem, integration-goal template or permitted OR companion; a positive equality of one name with itself (`is_reflexive_equality_text`) without a source resolves as `reflexivity`, the axiom of equality, which a join batch cites without a deriving row ([D-864](../40_decisions.md#d-864)). Pending is a scheduling state; a graph with no ready row asserts.

Scope ordering supplies its complete same-namespace producer index to build prerequisites and keeps the main goal last. Nested placement and certificate emission supply only already emitted local sources and schedule by reverse source priority. The shared policy preserves each caller's namespace/proof-scope keys, scheduling obligations and existing OR-companion restriction. Focused tests cover precedence, source index zero, pending producers and scope isolation; full artifact audits compare the resulting edges with certified dependencies.


## Collapsed main-row KPI

`proof_reader.py`, `reader_metrics`, counts ordinary visible root rows plus one per collapsed root block. Hidden theorem imports do not contribute to reader rows. The total proof-step count still includes every formal row in every scope. Both counts sum all physical induction parts into one reader chapter. Semantic blocks are limited to scope boundaries, recorded integration/disintegration operations and recorded firings of the induction hypothesis (an implication applying the `recursion` row); arbitrary wrappers cannot manufacture a better count. Every operation preserves all formal rows, and its expanded sequence is written into the actual processed graph. HTML rebuilds the plan and asserts that its expansion matches that graph exactly.

## Incubator reshuffling

The maintainer extends chapter, scope and reader-block reshuffling to the incubator book. `python/proof_export/corpora.py`, `ORDERED_BOOK_ANCHORS`, shares selection between `proof_processing.py`, `order_main_scope_rows` / `order_main_book`, and `proof_hierarchy.py`, `is_reader_theorem` / `order_main_hierarchies`. Incubator uses one combined dependency/private-helper/frontier/search scope pass, followed by the book ordering of the main book (citation sort, search inside each batch stretch with insertion distance at most 512, deepest theorem last). It retains exact search for tiny stretches, and uses the existing strict-improvement objective for larger graphs. Main retains its existing repeated full search. The bounded Incubator pass does not claim a layout fixed point or global optimum. Main and incubator remain separate books; mixing them still asserts. Complete theorem bundles and every incubator row, goal, namespace and citation are retained. The final recursive operation order is written into processed files and independently consumed by HTML and the GL verifier. Semantic proof shortening remains restricted by MAIN_ANCHORS; the incubator extension is a permutation, not a new inference or Lean export.

## Bounded Incubator arrangement

The Incubator path performs no semantic proof shortening. `proof_convergence.py`, `process_incubator_book`, therefore arranges each scope once with combined private-helper, frontier and local-search candidates, then calls `proof_processing.py`, `order_main_book`, with insertion distance 512 inside each batch stretch. Every accepted search move still improves the unchanged four-component cost. The final reader hierarchy retains complete nested scopes, checks every dependency and writes the exact expanded order. Theorem and per-theorem row multisets, goals, namespace membership and citations remain intact. The measured acceptance budget is at most five percent regression in both chapter cost and whole-proof weighted cost against the same-input baseline, not a changed objective or a universal approximation guarantee.

`order_main_book` and `proof_reader.py`, `schedule_nodes`, maintain prerequisite counts and a priority queue instead of rescanning all pending units; `schedule_nodes` reads its units' graph from `unit_requirements`, the graph `contracts_acyclically` tests before an OR cohort is kept. They preserve their original ready-unit tie order; a cycle still asserts. `proof_hierarchy.py`, `order_main_hierarchies`, computes one immutable set of theorem alpha keys for the complete call and supplies it to each citation resolver. The set is not retained after the call and never changes resolution precedence. See D-515.


### Exact layout work reuse

`proof_layout_search.py`, `LayoutState.improve_insertion`, records the exact adjacent deltas, replacement frontier cuts and peaks along each legal insertion trajectory. Applying the chosen prefix supplies those already-scored candidates to `LayoutState.adjacent`; all graph-index updates and the final score assertion remain active. Sorted last-consumer positions provide the same closed-producer count by binary search. Search range, candidate order, strict improvement and tie handling are unchanged.

`proof_layout.py`, `private_helper_order` and `frontier_order`, use prerequisite counts and priority queues with their original preference keys. Private producers are indexed by their sole consumer. A producer reaching one remaining consumer changes only that consumer's frontier preference. Stale heap entries are superseded by the current ready set and preference. The same legal layouts are selected without repeated full scans; these implementation changes apply to both books.

## Batch sections

A section of a proof book is a batch: the theorems it proved that the processed graph keeps ([D-818](../40_decisions.md#d-818), [I-397](../30_invariants.md#i-397)). The view knows which batch added which raw rows: `run_tree.replay` writes `global_theorem_batches.json` beside every raw theorem list (`run_tree.write_raw_batches`: per batch of the path whose raw folder it is, its name, its build-record id, its position in the path and its row count). `process_proof_graphs._load_raw_graph` reads it, gives every theorem row its batch and joins several raw folders row by row in path order, so each batch's rows follow its precursors'; a run's folder without it asserts, a graph processed outside a run has none and keeps its anchor stretches. The pruning keeps whole rows, so the attribution follows it (`_prepare_processed_graph`). The arrangement keeps the batch of every position (`order_main_book`), and `create_processed_proof_graph` writes the sections beside the theorem list (`write_batch_sections`: per batch in path order its id, `first` row and `count`; `batch_sections` asserts that the rows form one run per batch). The verifier and the Lean export read the theorem list and chapters unchanged; the new information lives in its own file. Unit tests: `tests/test_batch_sections.py`, `tests/test_book_processing.py` (`BatchSectionTests`), `tests/test_run_tree.py`.

Measured on the views of the run of 2026-11-21 (): branch ENT1 Peano 69, Gauss 39, FTA1 233, FTA2 89, ENT1 38 chapters; branch HWD1 the same common sections, byte-identical rows, and HWD1 6; the incubator graph IncubatorPeano1 1,045, IncubatorPeano2 162, IncubatorGauss1 212, IncubatorGauss2 52, IncubatorGauss3 8, IncubatorFTA1 224. Peano and Gauss keep the order of the anchor-stretch processing; the theorem set of every graph is unchanged.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
