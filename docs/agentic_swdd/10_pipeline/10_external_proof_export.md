<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# External proof export `[DRAFT]`

## Purpose

[`proof_export`](../../../python/proof_export) translates selected processed GL proof
chapters into a backend-neutral typed certificate and then renders that
certificate for Lean 4. It is downstream of processed-proof-graph generation
and independent of [`verifier.py`](../../../python/verifier.py): neither imports the
other, and the export command never runs GL.

The one-chapter theorem method is `single chapter proof`; its processed source
file and certificate role are `single_chapter_proof`. Lean manifests preserve
that role and the `<N>_single_chapter_proof.txt` source filename. The final
HTML's **Direct Proof** versus **Contradiction Proof** depiction is deliberately
downstream-only and does not split the certificate role.

The full run exports all selected Peano, Gauss, and FTA source rows from its
single processed theorem list, with no silently excluded source. FTA is the
third main batch and consumes the nonempty external conjecture file as goals.
Its certificate depends on the actual same-run Peano and Gauss certificates,
and its Lean module calls their proved theorems. Counts follow the run.

Every public context requires induction for its fixed structure. A fully bound
anchor implication explicitly carries its own induction premise inside that
binder. This convention also applies to its compiled definition and expansion;
it does not assert that a bare anchor implies induction. `python/proof_export/nat.py`
/ `write_nat_model` proves all three anchors on Lean's Nat, supplies induction
from Nat.rec, and creates a concrete instance of every public theorem. The
single default Lake target includes all those instances.

The shortcut remains for development. It runs the run's last batches again in
their own subfolders, from the subfolders the batches before them left, and
finishes the run's books from the view of the run's path. It produces no Lean export;
`python/proof_export/live.py` / `skip_export` removes stale generated certification
before its HTML pages are rendered. Historical external-snapshot certificates
remain renderer fixtures only. Their explicit theorem parameters now include
the induction requirement for the quantified structure and cannot be accepted
by the connected natural-number writer.


**Batches without history.** A graph family (main or incubator) whose batches prove with the prover parameter `trackHistory` off writes its theorem list but no chapter; `run_modes.full_run` then skips this stage for that family (`family_tracks_history`, [D-656](../40_decisions.md#d-656)).

## Data flow

```text
processed proof graph + config + tracked GL binary + selection
                              │
                              ▼
                 typed neutral certificate
                 expressions, steps, dependencies,
                 source hashes, row actions
                              │
                              ▼
                       Lean 4 renderer
              ordinary definitions + named row facts
                              │
                              ▼
       certificate/renderer tests + one connected `lake build`
                    including all concrete Nat instances
```

[`python/proof_export/certificate.py`](../../../python/proof_export/certificate.py) owns
certificate schemas 2 and 3. It resolves the theorem registry, assigns stable step
identities, topologically orders rows, records typed expressions and proof
scope, rejects missing self-contained dependencies, and emits portable source
labels plus SHA-256 hashes. Prior-theorem rows name the selected certificate
theorem identifier and source index. The complete selected theorem-dependency
graph is alpha-resolved and asserted acyclic before action emission. Schema 3
also hashes its dependency certificate, validates integration-scope boundaries,
and proves from the compiled definition closure that each reformulated output
has a non-recursive constructive witness. A schema-2 (Peano) chapter with a row
outside `main` records the same scope contexts and scope fields through the
schema-3 scope pass; a schema-2 chapter at `main` only records none (section
*Scopes in a schema-2 chapter*).

FTA extends the same schema with an explicit external theorem-list scope. A raw
source index is resolved only inside its declared theorem list, so shortcut
indices cannot collide with Peano or Gauss indices. The certificate validates
every declared head alias by arity, category, and exact compiled elements, then
matches source and target theorems under a bijective variable renaming and a
permutation of universal Horn premises. It also validates OR branch scopes,
contradiction-assumption scopes, OR convergence, inequality symmetry, and the
single compilation action before emitting their neutral actions.

[`python/proof_export/lean.py`](../../../python/proof_export/lean.py) owns Lean syntax. It
generates the exact typed GL-binary definition closure, one named Lean fact for
every certificate row, theorem-specific induction helpers, public theorems, and
the manifests (`lean_manifest.json`, `lean_gauss_manifest.json`,
`lean_fta_manifest.json`) in the run's export folder. Manifest generation
asserts that every corpus row has one `status = emitted` disposition. The root
`GLExport.lean` of an export imports the theories generated into it.
Inequality-symmetry rows are rendered as the direct term
`fun equality => cited_inequality (Eq.symm equality)`; a scoped row first enters
its recorded scope and specializes that same cited fact. Scoped task-formulation
rows are the identity proof of their recorded scope premise and return that
premise directly: the innermost layer of their context, after the layers of
the scopes that enclose it. Every `equality2` row applies `Eq.trans` to its two cited
equalities in certificate order. A contradiction row either applies its cited
negation to the cited positive fact and eliminates `False`, or introduces the
recorded child-scope premise and applies the cited complementary facts there.
Non-main evidence may come from that child and its ancestors: the renderer
checks namespace ancestry and identical ordered binder/premise prefixes, then
applies each fact only to its own prefix. The child must add exactly the one
unbound assumption, the negation of the concluded product (a positive product
is concluded by `Classical.byContradiction`); sibling evidence is rejected. Every `premise element` row asserts that
its cited implication is the recorded scope template (cited at `main`, or, for
a subproof opened below `main`, its own template cited at the scope that opened
it), introduces that template, and returns the uniquely matching
`scope_premise_N`. Every
`implication` row applies its cited rule and supplies the cited premises in the
rule's own order. A scoped implication first specializes each same-scope
citation to the recorded scope; a scope-local witness projection supplies the
exact matching component of its recorded witness bundle. Every empty-bound
integration reformulation applies the reverse direction of its cited
definitional equivalence and refutes the universal counterexample with the
selected output and the two introduced premises. Every vacuous-truth row finds
the unique distinct complementary pair in its citation and eliminates the
resulting `False`; a repeated citation does not create a second logical pair.
Every bounded integration reformulation has the same direct equivalence proof:
after entering any recorded scope, its concrete bound output and introduced
premises refute the cited universal counterexample. Every OR-disintegration row
enters its licensed branch scope and returns the selected branch assumption
directly; the exported row is the exact identity implication recorded by that
scope. Every constructed-OR theorem unfolds the compiled left-associated Lean
disjunction, performs an explicit case split on each construction disjunct
except the last, injects each case at its stored position, and applies its first
cited parent to the accumulated negations to construct the last construction
disjunct. The parent is applied in its own premise order: a folded premise may
stand before a shared premise that binds variables it does not use
(`certificate.py`, `_or_construction_disjuncts`, records `or_parent_order`;
`lean.py`, `_or_parent_arguments`, applies it). The prover folds after moving
the parent's negated premises behind its other premises
([D-690](../40_decisions.md#d-690)),
so the alignment reads the parent in that order (`certificate.py`,
`_negated_premises_last`); a negated premise that binds a variable the theorem
binds at a later layer is applied with that variable first: the order names the
layer's binders one by one (`["binder", [k, i]]`) and its premise alone
(`["proof", k]`). GL keeps one OR operator per canonical body
([D-556](../40_decisions.md#d-556)),
so an OR theorem may list its disjuncts in another order than its operator
stores them: `certificate.py`, `_or_disjunct_positions`, gives each `or theorem`
step the stored position of every construction disjunct. The second parent, when recorded, is an alternate licensed
direction rather than a premise needed by that proof. It need not be a
registered theorem — a companion proved after its in-run OR theorem is withheld
([D-463](../40_decisions.md#d-463))
— so the chapter builder and, for schema 1 and 2,
`_ordered_selected_theorems` drop an unresolvable second-parent citation, while
an unresolvable first parent still asserts. Several constructed-OR
theorems may share one compact head with their own bound-variable names:
`certificate.py`, `binary_entries_with_overrides`, keeps one operator
definition per head and requires every reconstruction to agree on everything
except its head arguments (an operator the batch's binary or the run's shared
binary `GL_binary_shared.json` beside it holds keeps GL's stored elements and
signature, `_constructed_or_definition`: the walk covers every `or theorem` of
the graph, so the Peano certificate meets FTA's OR heads, which only the shared
binary holds; an operator no binary holds — a shortcut-local head, a fixture
folder without a shared binary — is defined by its theorem in construction
order), and `_chapter_certificate` gives each `or theorem`
step the head arguments of its own conclusion. OR convergence unfolds
only the cited compact OR, splits every branch using the definition's
left-associated grouping, and applies the matching cited branch result.
The convergence parent can be `main` or an established scope. The certificate
metadata in `certificate.py`, `_schema3_action_metadata`, requires the cited OR
at that exact parent and every child result under that same compact OR and
parent. Lean replay retains the parent's quantified variables, premises and
witness guards before supplying each branch assumption. A parent-bound variable
appearing in the child compact is not quantified a second time. A refuted case
may instead cite its complement from the parent or an established ancestor: the
negation of the case, or, for a negative case `¬X`, the positive fact `X`
(`lean.py`, `_refutes_case`; the case `¬(y ∈ N)` of a negated conjunction
refuted by `y ∈ N` is one). `_case_refutation` closes the case with
`False.elim (fact branch_compact)` or `False.elim (branch_compact (fact))`.
Exactly one dependency is required per definition case; missing, extra,
duplicated or mismatched case evidence is rejected. When a branch is a compact existence proposition, the proof
keeps that compact assumption, decodes its witness through the shared
negated-universal proof-support theorem, and passes the exact recorded
witness-bundle component to the scoped result.
The `or branch assumption` and `or branch proven` rows describe OR integration.
Their certificate actions, `or_integration_assume` and `or_introduce`, retain
the selected disjunct, exact parent and branch namespace, and the complements
of every other disjunct. The OR integration goal is a template, never an
assumed fact. The child context carries the parent layers followed by those
peer complements; an assumption row returns its matching peer premise. Lean
introduction supposes the compact OR false, extracts the negation of each
disjunct, applies the recorded child proof to the peer complements, and
contradicts the selected disjunct's negation. A negative peer is complemented
using classical double-negation elimination. Branch-local witnesses cannot
escape the discharge: the exporter obtains each such witness from its exact
recorded projector under the branch assumptions, then supplies its bundle to
the guarded branch result. This handles both main and nested parents without
adding any proof search.
The branch is named `<parent>_boundary_orint_<or>_(<disjunct>)`; a goal-driven
integration on `main` writes the `toBeProved` goal it serves before that payload:
`main_boundary_<goal>_subproof_orint_<or>_(<disjunct>)`
([D-239](../40_decisions.md#d-239), [I-170](../30_invariants.md#i-170)). The goal
links the branch to the disproof cleanup and makes the preparation gate per goal;
it adds no assumption. `certificate.py`, `_split_subproof_payload`, splits it off
(the prover's and the verifier's grammar); `build_or_context` asserts that such a
branch opens on `main` and that its goal is one MPL expression, then checks the
remaining payload exactly as the bare family's and builds the same context
([D-906](../40_decisions.md#d-906)).
Theorem reformulation constructs the checked set or binary-relation output,
proves its actual defining membership clauses, and then applies the single cited
source theorem in its premise order to that output and the recorded remaining
premises. The anchor is taken from the theorem, so Gauss and FTA use the same
constructive replay, including an existence with no remaining premise.
Two membership directions can name distinct compiled connective aliases.
`certificate.py`, `_membership_body_key`, compares their instantiated `and`/`or`
bodies while preserving connective grouping, argument positions, order and
polarity. `_defined_output_totality` and `lean.py`, `_defined_output_proof_term`,
both check that structure. Exact aliases use definition unfolding. When the
reverse body differs by positive binary conjunction swaps,
`membership_transport.py`, `membership_transport_plan`, records a transport
tree in `reverse_membership_transport`. Ordered OR cases retain their positions;
each conjunction projects both source children once and rebuilds them in target
order. Grouping, signs, fixed/repeated arguments and opaque binder expressions
remain exact. Negation and implication are not traversed for transport.
`lean.py`, `_membership_transport_term`, renders explicit projections,
constructors and OR elimination after the renderer recomputes and compares the
plan. The witness still uses the forward body. This covers exact aliases in
`addToSet` and the endpoint-conjunction swap in `appendToSequence`; it changes
neither the native prover nor Lean's kernel rules. See
[D-398](../40_decisions.md#d-398).
The theorem-level FTA OR elimination obtains the domain membership needed by its
OR parent from the recorded multiplicative preorder witness and AnchorFTA's
multiplication output closure, splits the resulting compact OR, and applies the
two cited branch theorems directly.
That renderer covers antisymmetry, the or over a positive `=` and a positive `preorder`;
`lean.py`, `_or_case_heads`, which marks a negated leaf's head with `!`, sends every other two-leaf or
elimination, an or such as `preorder[...] ∨!(=[...])` included, to
`_or_elimination_case_split` (the totality splits `b ≤ c ∨ c ≤ b` behind the
FTA's generated addition lemmas, e.g. `a + b = c ⇒ a ≤ c`). It aligns each
cited guard variant's shared premises and head with the merged theorem's (whose
premises past the shared ones are the typings `in[x,X]` it states in the dropped
guard's place, [D-684](../40_decisions.md#d-684)), instantiates the or theorem so
that its leaves are the two guards (in either order), proves each or premise
by a merged premise (a stated typing among them) or, for a typing `in[x,N]`, from a function premise through
the anchor's `NaturalNumbers`, the operator's structure and its slot rule:
`in3[x,y,z,f]` through `fXYZ` and `in3[1,2,3,f] ⇒ in[k,N]`, or the successor's
`in2[x,y,s]` through `fXY` and `in2[1,2,s] ⇒ in[k,N]` (A13's
`s(a) = b ⇒ a ≠ b`), splits the compact or and closes each case with the
variant whose guard it is. Definitions are read off the corpus' compiled
definitions; a variant, leaf or or premise outside this shape asserts.
Equality1 rows name the cited source and each cited equality, eliminate those
equalities in certificate order with Lean's equality recursor, and return the
rewritten source. The exporter first asserts that source and target normalize to
the same MPL expression under exactly those equality classes.
When a cited row projects a scoped witness, equality replay selects that exact
conjunct from the shared witness guard. It never treats the existential statement
as the cited atomic fact or chooses a second witness. At `validity name`, a
guarded scoped result is discharged by obtaining its witnesses from the recorded
projectors in prerequisite order and applying the result to those same bundles;
below `main`, a witness of the scope that opened the subproof is taken from the
discharge row's own guard instead.
An already bound witness cannot be replaced with a newly chosen one. The compact
implication therefore retains no unproved witness premises.
Disintegration follows one of three visible certificate shapes: a named
conjunction projection, a witness decoded once from GL's negated-universal
existence encoding and shared by its component rows, or a direct implication
constructed from the cited negated conjunction. Scoped forms first instantiate
the cited compound under the recorded scope prefix and use the same operations.
For a compact implication, the projection reconstructs every premise of its
instantiated chain without simplifying them: a reflexive equality must remain
that equality when constructing the cited conjunction, rather than become `True`.
`python/proof_export/lean.py` / `_negated_conjunction_projection` also replays the
flat exclusion chains of named conjunctions with more than two members. It
introduces every recorded premise and reconstructs the exact binary source
tree with one counterexample in the excluded position. Each premise must match
one source component literally, with its original polarity; missing or extra
premises and local binders assert. It does not search for a different proof.

One-witness negated implication expansions use the same shared-witness projection mechanism. `python/proof_export/lean.py` / `_counterexample_witness_data` collects the full implication chain, including a binder introduced after an earlier premise, and forms one conjunction of its premises and negated head. The renderer explicitly proves the witness exists by denying that conjunction, reconstructing the cited universal and contradicting its negation. All projections reuse that one witness; multiple quantified witnesses assert rather than being translated independently.

Negative OR expansions unfold the cited compact and explicitly rewrite `not_or` and `Classical.not_not` to obtain the conjunction of complemented disjuncts. The following disintegration rows use ordinary literal conjunction projections. The renderer uses only the cited fact, including when its proposition carries a scope prefix.

FTA shares the full run's definition registry with Peano and Gauss. Its module
imports Gauss, which imports Peano. Every same-list dependency is resolved by
its exact source index and certificate hash. Supplied conjectures do not become
Lean parameters; only their proved graph rows enter the exported theorem corpus.

## Ordinary-type boundary

The exported GL object theory has one carrier `α`. `GLSet α` is `α → Prop`, a
binary relation is `α → α → Prop`, and a ternary relation is
`α → α → α → Prop`. Every compiled definition and theorem is polymorphic over
that carrier. No GL term indexes a Lean type, and no GL value is represented by
a Lean type family.

Lean's kernel is itself based on dependent type theory; using Lean cannot change
that foundation. The architectural constraint here concerns the encoded GL
theory, which stays in an ordinary many-sorted predicate fragment.

`=` is typed per occurrence (`load_type_environment`, `infer_expression_variables`,
`_definition_variable_types`): it joins its two arguments, and a class only `=`
joins is an element (I-267). Lean's `Eq` works at every
type, so a set equality renders as `A = B` over `GLSet α`. A set- or
relation-typed `=` integration goal expands to its two subset implications by
extensionality, not by definition: the expansion row closes with
`GLExport.setEqIffSubsets` (or the binary / ternary relation lemma), the
`reformulation for integration and` row concludes with its `.mpr`, and the
certificate never turns an `=` expansion into a compiled override of `=`.
The three lemmas in `ProofSupport.lean` use `funext` and `propext`.

A chapter's `variable_types` is one name-to-type map for the whole chapter, and
the certificate leaves expressions alpha-equal to a proved theorem out of it.
A binder of an implication is local to that implication, so chapter and
theorem rendering (`_render_chapter_steps`, `_render_scoped_proposition`,
`_render_certificate_helper`, `_render_induction_theorem` and the theorem
renderers that call them) pass the certificate signatures to
`render_expression` ([D-489](../40_decisions.md#d-489)): each binder that occurs in its implication takes the type
`infer_expression_variables` gives it from that implication's atoms, with the
known types of the implication's free tokens (enclosing binders first, then
the chapter map) fixed. A cited closed theorem therefore never borrows the type
of an unrelated chapter variable with the same name (F14's chapter: row 110's
relation `V2` against the chapter's interval `V2`). A binder that occurs in no
atom of its implication — a scope parameter carried into a wrapper — keeps the
type its name has in the map, as every binder does in renders without
signatures (a theorem's own map, a definition's map). On the run that
introduced it, the Peano and Gauss modules rendered byte-identically to the
name-map rendering.

**Variable names.** Lean states the theorems with the names the proof books
show ([D-669](../40_decisions.md#d-669)):
`lean_name` keeps a variable's spelling, and `a₁` is a Lean identifier as it
is, since subscript digits belong to identifiers. A name with the bound mark,
a combining tilde, is written escaped (`«ã»`, `«b̃₁»`), because the mark
belongs to no Lean identifier. These names map one to one, so no two
variables share a Lean name. A token that holds the mark or a subscript digit
and has no book-name shape asserts. One letter names one type in an MPL folder,
so the chapter map gives every name one type. The anchors' slots keep their
fixed Lean names (`CONTEXT_NAMES`: `zero`, `succ`, `add`, …).

## Row replay and induction

Definition expansion and conjunction projection use explicit generated terms.
The 136 schema-3 Gauss and FTA integration-goal expansions introduce any
proposition-level binders explicitly and close their definitionally identical
unfolded sides with `Iff.rfl`; no generated Lean line ends in an unrestricted
`simp` tactic.
Implication application is structural in every corpus: the row applies the cited
rule and discharges each premise with the cited row, in the order
`_ordered_implication_dependencies` derives from the rule's own premise order.
No search stands between a GL rule firing and its Lean counterpart.

Gauss integration boundaries become ordinary universally quantified
implications. Free integration parameters are closed at the boundary. A scoped
row's proof enters its own scope through `_scope_entry_and_specializations`,
which introduces the prefix the scope template renders and then instantiates
every cited same-scope fact at that prefix. Each cited fact is instantiated at
**its own** prefix, not the consuming row's: a main-scope witness projection
binds one more integration parameter partway through a chapter, so two rows in
one namespace can carry different prefixes. A scoped row's prefix also holds
every name the row states that is neither a binder of the scope nor a scope
witness established so far (section *Scopes opened inside an OR case*).

A scope-local existence witness is one variable GL's rows share. The projecting
row states it existentially; every other row about that witness is universally
quantified over it and guarded by the witness bundle. A consumer obtains the
witness once from the projecting row and applies each guarded row to exactly
that witness. Quantifying every row's witness separately would drop the sharing
and leave a step underivable from its complete citation — see
[D-293](../40_decisions.md#d-293). The bundle lists the projected conjuncts in
the order of the witness row's own conjunction, which is the existence's
definition order, whatever order the chapter projects them in
([`python/proof_export/lean.py`](../../../python/proof_export/lean.py),
`_existence_projection_sources`): an OR case whose assumption supplies the
witness extracts the bundle from that definition (`case_witness_extraction`);
repeated extractions from the same case assumption in one branch receive
distinct bundle names (`or_witness_bundle_<branch>`,
`or_witness_bundle_<branch>_2`,...) so later `obtain` lines never shadow
earlier witness bundles.
A projection can itself be guarded: its witness is quantified over another scope
witness. When a row cites such a projection before the projection that
establishes the witness its guard names, the scope entry obtains that other
projection first (`_order_scope_projections`, called by
`_scope_entry_with_guards`); every other projection keeps its cited place, the
first cited projection of a witness establishes it, and projections whose guards
form a cycle assert. The guard numbering (`witness_guard_N`) follows the obtain
order: the entry's guards, the row's own witnesses, then each obtained witness.
`_scope_entry_with_guards` returns that witness-to-guard map, and a row that
applies a projected bundle by its guard name (an implication application, an
equality substitution) reads it from there instead of numbering the citation
again.

Every row and every composition helper now uses an explicit Lean proof term;
the renderer and the tracked Peano, Gauss, and FTA modules contain no `grind`.
Equality substitution eliminates the named equalities in certificate order,
witness projection follows the named conjunction path (for both positive and
negated atom projections, supporting direct, negated-tail existence, and
negated-OR definition expansions; [D-1006](../40_decisions.md#d-1006)), and scoped facts are
specialized at their recorded prefixes. Induction typing and zero helpers apply
their cited rules directly; successor assumptions are returned by name;
induction-hypothesis steps apply `induction_hypothesis` and discharge only the
introduced premises, matched with backtracking across all goals
(`solve_by_elim* only [<premises>]`): the specialized assumption may list them
in another order, and two premises can share a predicate, where a greedy
`assumption` binds a hypothesis variable to the wrong one (ENT2's E3, two power
facts). The search spends one level of its depth on every goal it closes, so
Lean's default depth of 6 serves at most five premises; for a hypothesis with
more, `_hypothesis_premise_search` writes the depth out
(`solve_by_elim* (maxDepth:= <premises + 6>) only [<premises>]`), and
`ProofSupport.lean` imports `Lean.Meta.Tactic.SolveByElim` for the
configuration type (first met in HWD2's row 2.9, six premises). The public
result applies `inductionProperty` explicitly.
The result is stricter than context restriction around search: the generated
term itself records the route from each GL citation to its row.

Every result is assigned the stable source-row fact name recorded in the
manifest. Prior-theorem references point only backward in the combined acyclic
order.

FTA OR namespaces are ordinary implications from the selected disjunct to the
branch result. OR convergence unfolds the checked compiled OR definition and
eliminates those branch implications. A branch result that depends on witnesses
the branch itself minted from its own existence rows, rather than from an
existence case assumption, obtains each of them in dependency order from the
row that establishes it before the branch implication is applied (FTA row 121:
a replayed product existence, then a rule's existence built on that witness;
[D-492](../40_decisions.md#d-492)). A branch can mix both kinds: when its
existence case assumption is opened inside the branch (a forced case opening,
whose rows expand the case and project its witness), that witness is still
obtained from the case assumption itself with `existsAndOfNotForallImpNot`, and
every other branch witness from its establishing row, all in dependency order
(FTA row 125: the case witness of `bezEq`, the witness nested in it, and a
product existence replayed from the parent). An establishing row can need a
witness the branch result does not carry: the branch's rows obtained that
witness from its own row on the way (line 20's weak step: the result carries
v15, whose row needs V11 as well). Such a witness is obtained first, from its
own establishing row, before the witness that needs it
(`obtain_branch_witness`, local to `_render_chapter_steps`;
`tests/test_lean_scoped_or.py` kernel-checks the shape). Contradiction namespaces likewise become
ordinary assumption implications; their main-scope contradiction row derives
the recorded negation. Compilation compaction unfolds the checked compact definition around its cited
theorem, or around the expansion row it cites when that expansion was proved earlier in the same
chapter (a `local_step` dependency, no theorem reference; first met in F3's proof, where an
implication grouping is folded into `implication110`): `simpa only [<compact definition>] using
row_<n>`. A fully quantified anchor introduces both its structure and that
structure's `RelationalInduction` and `StrongRelationalInduction` premises, then
applies the cited theorem using those inputs. A citation resolved as reflexivity (a cited `(=[a,a])` without a deriving row, which a join batch writes, [D-864](../40_decisions.md#d-864)) becomes a dependency of source kind `reflexivity` without a step; `lean.py`, `_dependency_fact`, renders it as `rfl`, which Lean checks against the rule's premise `a = a` it is applied to (`tests/test_lean_reflexivity.py` kernel-checks an implication applied with one reflexive premise). The caller's induction proof is never generalized to unrelated
operations or domains. This applies to nullary selected-theorem carriers in
Peano, Gauss and FTA alike; they cannot use a reference already specialized to
the caller's structure. The structure is the cited theorem's own anchor, so a
theorem of a preceding certificate takes the same route: a Peano theorem
compiled into a zero-argument compact inside a Gauss or FTA proof (common once
GL keys definitions by their canonical body,
[D-523](../40_decisions.md#d-523))
introduces a Peano structure and applies the Peano theorem to it
(`lean.py`, `_render_chapter_steps`, `definition_compact`). The certificate kind
must match the theorem's anchor, and an adapted dependency reference is
rejected on this route; a shortcut external keeps its specialized fact.
`tests/test_lean_nested_scopes.py`, `NullaryTheoremCompactionTests`, covers
the local, preceding-certificate, mismatch and adaptation cases.

The eight Gauss `reformulated statement` rows use GL's well-defined-output
contract constructively rather than adding an existence axiom. For `limitSet`,
the renderer supplies the set comprehension
`fun x => V x ∧ preorder N add x n`; for `limitSequence`, it supplies the
validated binary-relation lambda. It unfolds the non-recursive compiled
definition, proves the defining predicate, applies the cited source theorem to
that concrete output, and folds the two facts into the recorded GL existence
compact. These witnesses are ordinary predicate values, never dependent types.

FTA singleton reformulation follows the same contract. `EnumerationSet1`
supplies `fun x => x = zero`; the existing binary-relation route supports
characterizations such as `fun x y => x = zero ∧ y = a`. The renderer's
`_defined_output_proof_term` rechecks the certified forward and reverse
membership clauses, emits exact projections and conjunction constructors, and
preserves the compiled definition's first-use binder order and left-associated
outer conjunction. `_render_reformulated_theorem` matches each remaining
premise and the constructed definition to exactly one source premise, then
applies that cited theorem. Zero, one or several remaining premises use the
same checked route; source and result anchors must agree. No corpus-specific
existence axiom or theorem-specific proof search is introduced.

The existence body is GL's own whenever the binary holds the head:
`certificate.py`, `binary_entries_with_overrides`, reconstructs a
reformulation existence from its row (`_definition_from_expansion`) only for a
head the binary lacks. GL keys every definition by its canonical body
([D-523](../40_decisions.md#d-523)),
so several reformulated statements can share one existence while their cited
sources state its output equality either way round. The renderer first reads
the source in the definition's orientation; only when that admits no logical
ordering does it read the reversed equality, apply the source to it
(`source_result`) and close the output property with `Eq.symm`. A symmetric
uniqueness source (`P V1 → P V2 → V1 = V2`) fits the stated orientation by
instantiating its two bound variables the other way round and never takes the
symmetry step. The existence's first element must be the defined output's
predicate, the second its property; anything else asserts.
`tests/test_lean_reformulation.py` covers the reversed, stated, symmetric and
unmatched sources, the binary-first rule and kernel-checks the symmetry step.

Each induction theorem's typing, zero, and induction-condition chapters become
three private helper theorems. The public theorem states its induction predicate
explicitly and composes those helpers through the ordinary proposition premise
`relationalInduction`. A `strong induction` theorem composes them through the
second context premise `strongRelationalInduction` (`StrongRelationalInduction`
in `ProofSupport.lean`): its step receives the property at every value `j`
below the step value `m` (`add j x m`, `¬ j = m`), which the step helper's
hypothesis row consumes through `apply induction_hypothesis` exactly like the
weak one ([D-500](../40_decisions.md#d-500)), and at every `j` with
`mul x j m` and `¬ j = m`, the multiplication catcher
([D-566](../40_decisions.md#d-566)), which a catcher row consumes through
`apply induction_product_hypothesis`. The natural-number model proves both
(`NatModel.strongInduction`).
A helper's parameters are the free variables of its rows (`_helper_free_tokens`);
the open witness slots of a cited integration-goal marker are bound by the rule
read from it and never become parameters, and a variable copy counts as its
source, so a copy of an existence witness is no parameter either.
All three corpora use the same two fixed-structure premises. The complete
project discharges both on Nat (`NatModel.induction` by `Nat.rec`,
`NatModel.strongInduction` by `Nat.strongRecOn`); abstract replay alone is
insufficient acceptance.

A zero or successor helper may record the exact opposite of its terminal
property conclusion as a main-scope contradiction assumption. The induction
wrapper introduces that assumption only for the helper that requires it,
passes it explicitly, and discharges the contradiction. Positive conclusions
use `Classical.byContradiction`; negative conclusions introduce their positive
counterpart directly. An existing property premise takes precedence, and any
other unstated assumption still asserts. `python/proof_export/lean.py` /
`_render_induction_theorem` implements this composition; the regression cases
in `tests/test_lean_induction_reductio.py` cover both polarities, independent
base/successor requirements, existing premises, and rejected extra assumptions.

### Nested cases and shared witnesses

A case split may be inside a contradiction scope. Its template retains every
ancestor implication layer before its own branch premise. Facts from an
ancestor are applied only to that ancestor's prefix. Witness bundles are shared
across the child scope; a witness already bound by the context is not bound or
passed a second time. Contradiction discharge removes only the immediate child
assumption and obtains child-local witnesses inside that assumption. It never
exports a child witness or drops an ancestor premise.

Binary disjunction expansions use their actual compiled definitions and the
explicit equivalence with a negated conjunction. Both projection directions
and both conclusion polarities are supported. OR elimination validates the
disjunct structure instead of relying on a registry number such as `or3`.

Statement-only imports that match several equivalent proved copies pin the
lowest prior source index. Certificate validation then resolves the citation
against exactly the declared imports and selected local proofs; unselected
sources and multiple authorized matches still assert. Both original public
proof declarations remain in the preceding corpus.

Live selections also record `citation_source_indices`: one selected source per
alpha-equivalent proposition, chosen by lowest source index within the selection. Book processing preserves the original canonical proof ahead of equivalent copies.
`certificate.py` / `_citation_source_indices` validates uniqueness, membership
and complete proposition coverage. Every selected proof is still exported;
only citation resolution uses this explicit subset. Without the field, all
selected sources remain authorized and duplicate matches still assert.
`_ordered_selected_theorems` includes selected-theorem dependencies of
`compilation` rows before chapter emission, including schemas 1 and 2. Local
compilations without a selected theorem match retain local producer resolution.
Dependency cycles and ambiguous authorized imports remain errors.

## Trust and verification gates

- The renderer rejects `sorry`, `admit`, `axiom`, `opaque`, and `unsafe` in its
 generated source.
- The full-corpus writer asserts the corpus's recorded coverage (theorem
 count, exclusion list) against what it emitted. The renderer tests pin the
 historical excluded-pair era through the frozen fixture
 `tests/fixtures/lean_certificates/lean_full_65.json` (65 theorems,
 exclusions 24 and 25).
- The Gauss writer asserts the Peano dependency hash, a combined acyclic
 theorem graph, and its recorded theorem and row totals (fixture
 `lean_gauss_main_29.json`: 29 theorems, 1,511 rows).
- The FTA writer asserts its actual full-run theorem and row totals, complete
 same-list dependency closure, and isolated definition heads. Its live tests
 check the Peano/Gauss certificate hashes and actual cited proof declarations,
 and reject assumed external theorem parameters in the connected module.
- `ExplicitRowReplayTests` scans all three generated theories of the single full
 export (skipped when no export is on disk) and rejects
 any remaining `grind`. Its per-action tests require the explicit proof shape;
 the inequality-symmetry test, for example, requires every such row to use
 `Eq.symm` directly. The corpus render tests also require explicit induction
 typing, zero, successor, hypothesis, and final-composition applications.
 `ScopeEntryTests` covers scope entry, per-dependency prefixes,
 and witness sharing directly, including the negative case where a cited
 guarded fact names a witness no cited projection establishes, and a
 projection cited before the projection its guard needs (ENT1 rung 1.24's
 coprime subproof). `ProjectionOrderTests` covers that order directly,
 including a transitive chain and projections whose guards form a cycle;
 `tests.test_lean_projection_order` renders and kernel-checks an implication
 row and an equality row that cite a guarded projection first.
- `tests.test_proof_export_lean` checks the ordinary-type encoding,
 deterministic definition and theorem rendering, all corpus counts, schema-3
 scope metadata, constructive output totality, FTA external-theorem adaptations,
 OR and contradiction scopes, row-total manifests, explicit cycle exclusions,
 and trust-shortcut rejection.
- One `lake build` checks the connected Peano, Gauss, and FTA modules and every
 generated Nat instance. The Nat writer rejects external theorem-list
 dependencies. A regression proves that double successor does not satisfy the
 induction principle, and the model uses only Lean's ordinary trusted axioms.
- Adding a proof action requires a neutral certificate contract, renderer path,
 direct negative and positive test coverage, manifest coverage, and a successful
 kernel build when the module belongs to the default Lean target.

## Live export inside the run

`run_modes.py` / `_finish_full_graphs` invokes `write_main_export` after all
three batches' processed graph is ready and before main HTML rendering, starts the
kernel check in the background (`start_kernel_check`), renders main HTML and
verifies main, and then waits for the check (`finish_kernel_check`;
[D-540](../40_decisions.md#d-540)). `export_main_graph` writes and waits in one
call for the development scripts. The export folder is rewritten every run except
Lake's build folder `.lake/`, so the build recompiles only changed modules;
`main.py --fresh-lean` removes it too ([D-541](../40_decisions.md#d-541)).
Selections, certificates and manifests are compact JSON
([D-542](../40_decisions.md#d-542)).
`theorem_anchor_indices` identifies exact Peano, Gauss, and FTA source-index lists, including interleaved anchors. `selected_source_indices` accepts either a sorted unique explicit list or the legacy inclusive range, never both. Live selections require complete-anchor coverage with no exclusions; missing, wrong-anchor, duplicate or out-of-range indices assert. The shortcut retains the range-only `theorem_list_blocks` helper.
`imports_outside_sources` finds the precise cross-selection citations and pins a canonical
prior proof for repeated equivalent statements; each later certificate hashes
its earlier dependencies. `canonical_sources` records the corresponding
explicit choices within each selection without excluding any public proof.
`write_lean` renders the modules,
then `write_nat_model` emits `NatModel.lean` and `NatResults.lean` and includes
the latter in the Lake root. The kernel check runs the one full build with an
explicit child ELAN_HOME (`_lake_environment`) and records its exit status; a
non-zero status raises `RuntimeError` explicitly, so `python -O` cannot remove
the gate.

The output is `files/runs/main/books/<tip>/lean_export/`: three selections,
certificates under `certificates/<kind>/`, generated modules and manifests,
concrete model and result modules, and `kernel_check.log`. The declaration
counts are derived from this run; all public results must receive concrete
instances. The development shortcut calls `skip_export` instead. The exporter tests read
this one full project; they do not require a shortcut export. Tests that
kernel-check generated Lean files take `lean` from `tests/lean_toolchain.py`
(beside the Lake that `find_lake` returns, run inside the tracked `lean_export/`
project for its toolchain pin) and skip without a toolchain; their scratch
files go to the system temporary directory. A test-only
`GL_TEST_LEAN_EXPORT` override supports captured complete graphs during repair.

**Writer case added by the live export (2026-09-04).** The current Peano
generation records an `expansion` row whose source is a negated existence
compact and whose conclusion is one of its implication compacts (I-209): the
negation of `¬ ∀ x, left → ¬ right` yields the positive universal, and the
compact states it as `left → ¬ right` or `right → ¬ left`.
`lean._existence_implication_direction` recognizes the shape from the two
compiled definitions, decides the orientation by alpha-comparing the
instantiated bound implications, and the row replays as: unfold the compact,
introduce the witnesses and the two hypotheses, unfold the negated existence at
the source fact, `apply` its double negation, introduce the positive universal,
and apply it to the hypotheses in the decided order (a scoped row enters its
scope first and instantiates the cited fact there). Regression:
`tests/test_lean_existence_compacts.py`.

**Additional explicit replay shapes.** The FTA corpus exercises:
a `compound_project` whose source row is guarded by a witness the projected
conjunct never mentions (the projection now inherits every guard of its
source, in dependency order); a contradiction row with both contradictory
facts inside the contradiction scope (the row enters the scope once and
instantiates every scoped fact there); a `compound_project` from a De Morgan
disjunction `¬(¬A ∧ ¬B)` whose conclusion is the implication compact
`implication<N>[…]` = `¬A → B` (the compact is unfolded first); an induction
step whose helper assumes the current value's membership (derived from the
successor edge through the anchor's `fXY` closure, `induction_m_member`); and
the pre-split-merge (or elimination) theorem, whose anchor projection paths,
closure compact name and disjunct order are now read off the corpus'
compiled definitions (`_left_associated_projection`) instead of being
assumed from one registry generation. The typing premise of its license (`in[m,N]` for the or variable m) comes from a merged `in2` or `in3` premise holding the variable or, when none holds it, from such an atom inside a merged existence premise (a `preorder`: ∃p ∈ N with `in3[n,p,m,+]`), whose witness the proof obtains first (`_or_elimination_case_split`, `typing_fact`).

## Release and snapshot protocol

Nothing about the Lean export is tracked beyond the exporter, the renderer
tests, two frozen fixture certificates under `tests/fixtures/lean_certificates/`,
and the Lake skeleton in `lean_export/` (`lakefile.lean`, `lean-toolchain`,
`lake-manifest.json`, `GLExport/ProofSupport.lean`) that `python/proof_export/live.py`
copies into the connected export. The release package is the connected export
of every branch of run main, in its own main book: `files/runs/main/books/<tip>/lean_export/`
(`tree_books.lean_folder`;
`release_public.py` / `lean_export_result_paths` reads the branches from the run file),
each including its Nat model and instances.

`release_public.py` / `check_live_lean_exports` requires, for every branch's export,
the connected modules, a green `kernel_check.log`, and a root that imports NatResults,
and refuses an export folder of no branch of the run (it would ship unchecked). It
reruns each branch's build and the contract tests; the release then publishes the
packages in the repository part and in its proof archive (`copy_proofs_into_tree`,
`build_proofs_zip`) and checks that the archive carries every result file of every
branch's export byte for byte, that each certificate's configuration hash matches the
shipped configuration (`proof_input_issues`), and that the tree holds the archive's
bytes (`lean_export_zip_issues`, `proof_tree_issues`; [D-456](../40_decisions.md#d-456),
[D-606](../40_decisions.md#d-606)). Old
shortcut Lean artifacts are excluded even if present on disk. The private
snapshot copies every file of `files/` and overlays and byte-checks the first branch's
package (`snapshot_project.py`, `LEAN_EXPORT_RESULT_PATHS`). Neither package includes
the host-local `.lake/` cache.

### Flat integration construction

`reformulation for integration flattened` maps to `definition_construct`. The certificate validates the one same-scope integration-goal template, recursively enumerates permitted definition unfoldings, and records an exact match to the row's premises with distinct bound witnesses; a leaf the unfolding reaches twice (an existence's binder premise that is also the first conjunct of the bundle it binds) reuses the premise of its first occurrence, because the prover names that premise once. `python/proof_export/flat_integration.py` and `render_flat_integration_term` supply explicit conjunction/existence constructors using only those recorded premises. `python/proof_export/lean.py` enters the recorded scope and introduces the row's binders and premises before applying that term. No proof search, additional theorem premise or admission shortcut is used. A disjunct's flat rule binds the disjunct's open arguments at argument positions of its head; the plan accepts the head equal to the template up to that renaming and builds the head itself.

### Compact-first integration rows

An integration row that states its compact implication ([D-503](../40_decisions.md#d-503)) becomes two certificate steps. `python/proof_export/integration_compact.py`, `compact_rule_rows`, derives the rule the compact stands for through its binary entry (locals `cr<line>_<k>`, bound at their first premise). The derived step `chapter_<n>_line_<l>_rule` (flag `derived_rule`) proves that rule with the row's own action, citations and schema-3 metadata; an introduction compact's derived step is `structural_or_introduce`, matched against the cited rule compact. The row's own step, action `integration_compact`, folds the rule into the compact: `lean.py` replays it as `simpa only [<compact>] using row_<l>_rule`. Derived steps carry no manifest disposition; coverage rows and `source_row_count` count source rows only. `binary_entries_with_overrides` skips an introduction compact row, which is no expansion of the compact it cites. It also skips an occupied integration expansion (`is_occupied_integration_expansion`): once a marker replay has fixed an existence's witness, GL integrates through the occupied compact of [D-503](../40_decisions.md#d-503), and the `expansion for integration` row names that witness under an empty binder (`(>[](in3[y,d,t,*])(in3[e,t,f,+]))` for the goal `mac[+,*,e,y,d,f]`), so it is no expansion of the compact's definition; the definition stays GL's own.


### Scoped conjunction construction

`reformulation for integration and` maps to `integration_conjoin`. In
`python/proof_export/lean.py`, `_render_chapter_steps` first enters the complete
recorded scope (its variables and assumptions), then introduces the local
conjunction premises. Only those local premises build the conjunction or
its typed-extensionality equality. Scope assumptions cannot stand in for
constructor arguments. `tests/test_lean_integration_conjoin.py` checks both
main-scope and quantified membership-scope replay in the Lean kernel.
The action reads the conjunction's definition from the step's
`reformulation_definition`, which `certificate.py`,
`_integration_conjoin_metadata`, records in both certificate schemas: through
`_schema3_action_metadata` for Gauss and FTA, and through `_chapter_certificate`
for the schema-2 Peano corpus, which meets the action only in the proof of a
supplied AND conclusion (run `main`'s Peano chapters hold none)
([D-907](../40_decisions.md#d-907)).
`tests/test_lean_peano_integration_conjoin.py` builds such a Peano chapter's
certificate and kernel-checks its rendering.

### Scopes in a schema-2 chapter

The Peano corpus is schema 2, and run `main`'s Peano chapters stand at `main`
only. A supplied conclusion can open a scope there: Peano proves the OR
conclusion `s(a) = b ⇒ (b ∈ N ∧ b ≠ 0) ∨ a = b` (release 16's scratch run) by
goal-driven OR integration of its own goal, an OR case inside the branch and a
contradiction there. `certificate.py`, `_chapter_certificate`, records the
scope contexts and scope fields of such a chapter through
`_schema2_scope_metadata`: it runs the schema-3 scope pass
`_schema3_action_metadata`, which checks every scope of the chapter, and keeps
only the scope fields (`SCOPE_METADATA_KEYS`: `scope_namespace`,
`scope_context`, `or_definition_head`, `branch_namespace`, `selected_case`,
`or_equality_plan`); reformulation definitions, totality evidence and flat
integration plans stay schema 3. `_chapter_opens_scope` decides: a row or a
citation outside `main`. A chapter at `main` only takes no field and no
`scope_contexts`, so run `main`'s Peano certificate keeps its bytes. The
renderer is the one Gauss and FTA use; it enters each scope through its context.
`tests/test_lean_peano_or_goal_integration.py` builds the chapter's certificate
from its rows (`tests/fixtures/peano_or_goal/`) and kernel-checks it with its
six cited theorems as hypotheses
([D-906](../40_decisions.md#d-906)).

### Binary OR expansion polarity

Binary OR definition expansion uses only the named definition, `GLExport.orIffNotAndNot`, and `Classical.not_not`. The last equivalence cancels the doubled negation introduced when a disjunct is already negative, matching the recorded MPL De Morgan expansion in all four polarity combinations. It is an explicit logical equivalence, not proof search or an extra theorem premise. The generated-row kernel regression covers positive/positive, positive/negative, negative/positive and negative/negative leaves.

### OR definitions read from expansion rows

`certificate.py`, `binary_entries_with_overrides`, rebuilds the definition of every compact head that a selected expansion, compilation or reformulation row cites with distinct arguments (`_definition_from_expansion`) and lets it override the binary entry. An OR expansion is the negated conjunction of the complemented disjuncts, nested to the left from the third disjunct on: `!(&C1 C2)`, `!(&(&C1 C2)C3)`, `!(&(&(&C1 C2)C3)C4)` (the prover's `expandSignature` and the verifier's `_build_or_from_elements`, [`07_or_branching.md`](../20_core_concepts/07_or_branching.md)). `certificate.py`, `or_disjuncts_from_de_morgan`, reads the disjuncts back in their order for any number of disjuncts: a complement that is a negation gives its inner expression, any other complement is an application and gives its negation, because an OR element carries its true polarity ([I-175](../30_invariants.md#i-175)). A negated conjunction therefore always reads as an OR, a negated implication as an existence. The truth-table ORs of the hardware gates, four disjuncts each, take this path. `tests/test_or_definition_from_expansion.py` covers two to four disjuncts, both polarities, the flat form and the shapes that assert.

## Weaknesses

- **Constructive reformulation coverage.** The checked definition must have one set or binary-relation output, an acyclic definition closure, matching forward membership clauses and exactly one reverse clause. Remaining source premises must match the recorded facts uniquely; malformed, missing or ambiguous matches assert. Ternary-relation outputs are outside the current totality contract.
- **Suspected fragility: an OR theorem over a public-name OR.** `certificate.py`, `_or_construction_disjuncts`, asserts that the conclusion of an OR theorem is an application whose name starts with `or`. GL keeps one OR operator per canonical body ([D-556](../40_decisions.md#d-556)), so an OR theorem whose disjunction has the body of a configured OR such as `andGate` or `xorGate` would carry that name and assert. HWD1's run constructs no such theorem, so the case is untested.


### Known & tracked

- **Bug, closed: the Lean export asserted on a Peano chapter of a supplied conjunction and disjunction** (found 2026-11-11, deferred by the maintainer). Two causes were known; both are repaired.
 - *Closed (2026-12-01): an AND conclusion built at `main`.* A Peano chapter whose `reformulation for integration and` row builds the conclusion (action `integration_conjoin`) had no `reformulation_definition`: the Peano certificate is schema 2, and only `_schema3_action_metadata` wrote the field. `lean.py`, `_render_chapter_steps`, asserted `"reformulation_definition" in step`. Release 16's scratch run `r16and` (Peano supplied `x + y = z and x·y = w imply y + x = z and y·x = w`) met it in chapter 120. `_integration_conjoin_metadata` now records the field in both schemas (section *Scoped conjunction construction*, [D-907](../40_decisions.md#d-907)).
 - *Closed (2026-12-01): a Peano row outside `main`.* The 2026-11-11 report: run `main`'s batches with Peano's supplied conjectures replaced by `(>[a,b](in2[a,b,s])(&(in[b,N])!(=[b,i0])))` and `(>[a,b](in2[a,b,s])!(&!(&(in[b,N])!(=[b,i0]))!(=[a,b])))` (after the Peano anchor): every batch proves, and `lean.py`, `_render_chapter_steps`, asserted `namespace in scope_contexts` while rendering a Peano theorem. Traced 2026-12-01 with those two rows (the AND row stayed unproved; the OR row was proved): the assert was on the OR row's chapter, at its `or branch assumption` row, namespace `main_boundary_(or1[y,N,i0,x])_subproof_orint_(or1[y,N,i0,x])_((=[x,y]))`, the goal-driven OR integration of the theorem's own OR goal at `main`, with one OR case nested in it. Three gaps stood behind it, now bridged ([D-906](../40_decisions.md#d-906)): the schema-2 chapter had no scope contexts (section *Scopes in a schema-2 chapter*); `build_or_context` accepted only the bare family `<parent>_boundary_orint_…` (it now accepts the goal-driven family on `main`, section *Data flow*, OR integration); and `or_eliminate` matched a refuted case only when the cited fact was the case's negation, while this proof refutes the case `!(in[y,N])` of a negated conjunction with the positive fact `(in[y,N])` (both forms of the action now take the complement in either polarity). Run `main`'s export is byte-identical: it has no Peano chapter with a scope and no goal-driven OR branch. **Untested:** no Gauss or FTA proof of this shape has run; their schema-3 certificates share the scope pass and the renderer, so the goal-driven branch and the mirrored refutation are expected to export there too. 
- **Open, not traced: the verifier rejects two rows of a supplied OR conclusion's Peano proof by goal-driven OR integration at `main`.** Release 16's scratch run `r16scope` (branch ENT2, 2026-12-01): the Lean export of that proof (chapter 118, `or1[y,N,i0,x]`) passes the kernel check, and the verifier, first run on this view, reports 2 failures of 101,546 checks: one `or branch proven` row and one `or branch assumption` row (every other category 0 failures), so the run exits 1. The run log names no row; the view's only rows of these two tags in the goal-driven family `main_boundary_<goal>_subproof_orint_…` are chapter 118's rows 1 and 33, while `verifier.py`, `check_or_branch_proven` and `check_or_branch_assumption`, name only the bare family `<parent>_boundary_orint_…`. Cause not traced; by maintainer decision nothing is changed for it (`verifier.py` is sacred, [I-16](../30_invariants.md#i-16)). 
- **Two-disjunct-only OR definition reading — corrected.** `_definition_from_expansion` read an OR only when every part of its negated conjunction was a negation. The left-nested expansion of three or more disjuncts, and a two-disjunct OR with a negative disjunct, fell into the existence branch and asserted (`assert isinstance(cursor, Negation)`). Run `main`'s books never met such a row; the expansion rows of HWD1's gates did, in the Lean export of run `hwd`. The OR branch now reads every width and polarity (section *OR definitions read from expansion rows*); every row the former reading accepted gives the same definition. 
- **Binary-only OR convergence — corrected.** `lean.py` /
 `_render_chapter_steps` replays every definition case with a left-associated
 case pattern and exactly one matching dependency per case. Direct renderer
 and kernel tests cover two through five cases, and malformed coverage is
 rejected. 

- **Every export input is a gitignored run artifact.** Both
 the view's `files/runs/main/proof_graphs/<tip>/processed_proof_graph/` and every batch
 subfolder match `.gitignore`'s `/files/runs/*/*/`, and so do the exports
 themselves. A certificate is reproducible only on a host whose matching
 pipeline run is still on disk; the recorded `theorem_list_sha256` makes that
 dependence loud instead of silent. Nothing tracked pins a graph generation
 any more: each run derives its own selection and the release publishes the
 run's export in its proof archive.
- **Abstract induction requires a model witness.** Passing row replay alone
 does not establish consistency of the hypotheses. Every connected public
 result must compile at Nat, with all anchor and induction inputs supplied.
- **Historical external snapshots are conditional fixtures.** They cannot
 replace same-run proved dependencies or enter the connected Nat export.
- **No corpus refresh step exists.** Source indices move with every prover
 generation; the live selection is derived per run, so nothing is remapped by
 hand and no re-pin follows a verified full run.
- **`lean_full_65` is a frozen fixture.**
 `tests/fixtures/lean_certificates/lean_full_65.json` records the excluded-pair
 era for the renderer tests and can never be rebuilt from a live graph;
 `lean_gauss_main_29.json` is the schema-3 fixture next to it.

See
[D-294](../40_decisions.md#d-294),
[D-275](../40_decisions.md#d-275),
and
[I-189](../30_invariants.md#i-189).

### Explicit scope inheritance

The `zoom in` tag becomes a `scope_inherit` action. `_chapter_certificate` requires one exact local parent step with identical expression and a strict ancestor scope. `_scope_inheritance_proof` introduces the child context and applies the cited parent fact to its own parameters, assumptions, and witness guards; existential bundles are retained. There is no source-origin copying, new axiom, or proof search. Both endpoint scopes remain explicit in the processed graph and typed certificate.

`lean.py`, `_render_chapter_steps`, retains free parameters from the complete
recorded ancestor chain even when a child goal no longer mentions a parameter
of the parent goal. Parent-scoped facts still consume those binders. Local
variable-copy reflexivity introduces the row's ordinary binders, scope premises
and witness guards before `rfl`; variable-copy certification is unchanged. A
variable-copy row records a `variable_alias` step whose alias is `<source>_copy`
or `rec2` (`certificate.py`, `TWIN_PREDECESSOR_ALIAS`, the twin partner's
predecessor, [D-581](../40_decisions.md#d-581));
`_chapter_replacements` renders either alias with its source's identifier, and
`_chapter_copy_sources` lets witness guards and helper parameters read the alias
as its source. A copy of a copy (`a_copy_copy`) renders with the identifier of
the token its chain ends in; the chain is followed through all of the
chapter's identities (`_identity_root`), because the certificate may list the
copy of the copy before the copy (ENT1's base case of a `bezGcd` induction did,
and the copy of the copy was rendered as an unbound name).

## Immutable expression caches and export session reuse

`python/proof_export/mpl.py` shares immutable AST trees through bounded caches on
`parse_mpl`, `to_mpl`, and `alpha_key`, precomputes structural hashes on `Atom`,
`Conjunction`, `Implication`, and `Negation`, and builds `expression_json`
bottom-up without re-serializing subtrees. In `python/proof_export/lean.py`,
`lean_name`, `lean_constant`, and `_free_tokens` cache pure token/AST queries,
and `_render_chapter_steps` maintains live-variable Lean spellings
incrementally. Misses and evictions recompute the same strict functions;
parsing and typing assertions still fail identically.

Within a finalization run (`run_modes._finalize_tips`) or a single
`write_main_export` invocation, `lean_export_cache` (`python/proof_export/graph.py`)
reuses content-addressed parsed chapter rows (keyed by exact UTF-8 SHA-256 in
`_load_chapter`) and immutable decoded configuration/binary JSON documents
(`load_json_cached`) across Peano, Gauss, FTA, and multi-branch exports; callers
mutating a loaded binary table take a shallow copy first. `write_main_export`
also shares one registry, theorem-list digest, parsed-theorem cache
(`parsed_cache`), and written dependency certificates with their SHA-256 digests
(`preloaded_certificates`) across consecutive corpus builds while preserving
every hash, ambiguity, and dependency check.
Source spellings, free-variable identities, certificate bytes, manifests, and
emitted Lean declarations remain byte-identical.

## Implication-chain composition

Structural OR introductions retain the `expansion` tag and use the certificate action `structural_or_introduce`. `python/proof_export/or_introduction.py`, `match_or_introduction`, checks the cited compact implication's actual OR premise, complete ordered conjuncts, fixed arguments and scoped binders. The cited rule may also be a full implication chain, the flattened rule of a root integration goal ([D-492](../40_decisions.md#d-492)): its chain premises are then the candidates and its free names the fixed arguments. `_render_chapter_steps` constructs the checked conjunction tree and follows the exact OR injection path. Ordinary expansion remains a separate action; an introduction must not override the compact implication's definition.

An `implication composition` row becomes the certificate action `implication_compose`. Its two dependencies retain exact source expressions and scopes. `build_implication_composition_plan` verifies a bijection of both complete source binder sets through the intermediate expression onto the result binder, rejects bound-to-fixed specialization and collapsed binders, and returns ordered source argument lists and the binder group at each premise. The result lists the producer's complete premise list under the checked renaming, in the producer's order or in a permutation of it; the plan's `premise_order` names, for each producer premise, the result premise it pairs with ([D-509](../40_decisions.md#d-509)). The consumer has exactly one premise. `_render_chapter_steps` enters the recorded scope, specializes each cited proof at its own visible context, introduces every composed binder group and premise in the result's order, then applies every producer premise (each to its paired hypothesis) followed by the unary consumer. No proof search or additional assumption is used; admission demand controls construction eligibility rather than supplying a logical proof premise.

## Grouping and contraposition certificates

`python/proof_export/contraposition.py`, `build_grouping_plan` and `build_contraposition_plan`, validate the exact cited unary sources, complete binder substitutions, fixed parameters, signs and scope joins. The `implication_group` certificate action carries a checked conjunction-construction tree; `implication_contrapose` carries the original source's argument substitution. The Lean renderer revalidates these plans and emits explicit source application, conjunction construction and contradiction. Both tags retain ordinary dependency closure and origin checking.

### Equality-supported OR convergence

The `or_eliminate` action optionally carries `or_equality_plan`, produced by `match_equality_convergence`. Each case identifies its actual source and equality dependencies, or its retired-case refutation. The renderer recomputes the plan, introduces the parent binders and case assumption in order, specializes each cited fact at its true scope, and eliminates the equalities inside that case. It never assumes a noncanonical target fact or promotes a branch equality to the parent. The default exact-expression action is unchanged. A retired case is the case's complement in either polarity (the plan compares with the complemented case); `_case_refutation` closes it, so a negative case retired on its positive fact applies the case to the fact.

A case's cited facts can rest on witnesses established inside the case ([D-826](../40_decisions.md#d-826)). When the case assumption is an existence and the facts rest on one such witness that no row inside the case establishes from another existence, the renderer obtains it from the case assumption itself (`existsAndOfNotForallImpNot branch_compact`). A single witness that a row inside the case establishes from another existence (in the strong step of ENT2's row "no odd factor but 1 ⇒ power of 2" the case "the half is even" never opens its own existence; its one witness is the exponent of the fired hypothesis's head) is obtained from that row, like the witnesses of the general form. Otherwise, for example an existence unpacked inside a case that is a conjunction of equalities (HWD1's xor case split), it obtains each witness the way a convergence without equalities does: the case assumption's own witness from the case, every other from the row that projects it, applied to the case context and to the guards of the witnesses that row needs, and then applies the cited facts to the obtained witnesses and guards. `lean.py`, `_render_chapter_steps`: both forms of a case share the nested helpers `case_witness_extraction`, `is_case_witness` and `obtain_branch_witness`.

### Negated-conjunction case splits

A case split may be rooted at a negated conjunction that is the premise of an implication being integrated ([D-460](../40_decisions.md#d-460)). `python/proof_export/or_convergence.py`, `case_split_cases`, instantiates the cases of either source: a compiled disjunction yields its definition elements, a negated conjunction its conjuncts complemented with double-negation cancellation. The certificate's `or disintegration` and `or convergence` metadata, `convergence_cases` and the `or_eliminate` renderer all use it. For a negated conjunction, `or_eliminate` unfolds the premise with `simp only [gl_andK, notAndIffNotOrNot, notNotIff]`; since GL conjunctions render left-associated, this yields the left-associated disjunction of complemented conjuncts that the case pattern expects. `notAndIffNotOrNot` and `notNotIff` are classical lemmas in `GLExport/ProofSupport.lean`.


### A case that is a repeated disjunct

A case-split source whose arguments coincide can hold one disjunct more than once. `xnorGate[i0,i1,b,b,c]`, the gate with both inputs one name, is the example: the rows (0,1,0) and (1,0,0) of its truth table are one conjunction there. GL opens one case scope for that disjunct. `certificate.py`, `_schema3_action_metadata` (its nested `build_or_context`), therefore requires only that the case of an `or disintegration` row is a disjunct of its source, not that it occurs once; the scope's context assumes the disjunct and uses no position. The first proof of this kind is HWD2's row "an XNOR gate with equal inputs has output 1": it refutes the repeated case in its scope and gets the remaining case from the gate's implication form. The Lean kernel checks the exported proof. An `or integration` row still needs its selected case exactly once.

**Not served yet: a convergence over such a split.** An `or convergence` row cites one dependency per case of the definition; a split with a repeated disjunct has one case scope fewer than cases, so `_schema3_action_metadata` asserts on the dependency count (or the `or_eliminate` renderer on its matches). No proof of run `main` converges over a repeated disjunct; the first that does stops the export at that assert.

### Two expansions of one goal in one scope

A subproof scope proves one compact goal: its `premise element` rows cite the goal's `expansion for integration` row and its `validity name` row cites that expansion's head. The base chapter of an induction can hold two expansions of one goal, the parent block's and the base block's, which are the same formula with different bound names, and its subproof can use premise elements of both (HWD2, the row "`shifter`, k = j + 1, r ≤ n give `shlInv` at r"; the verifier accepts it since [D-1053](../40_decisions.md#d-1053)). The scope pass, `certificate.py`, `_schema3_action_metadata`, builds one context per scope from one premise template and asserts it. So `_chapter_certificate` first calls `_merge_repeated_goal_expansions`: in each scope whose premise elements cite several expansions, the canonical one is the expansion whose head the scope's `validity name` row cites; every other expansion must equal it up to a renaming of its bound names in binder order (equal `alpha_key`), and its bound names are mapped, in that order, onto the canonical expansion's. The map is applied only inside the subproof: to the free occurrences of the mapped names in the conclusions of the rows whose namespace is the subproof namespace or lies below it, in the dependencies that point there, and in the argument names of the namespace part below the subproof namespace; a name bound inside such an expression keeps its binder, and an assertion checks that no mapped name lands under a binder of its target. Every citation of the other expansion becomes the canonical expansion, so the other expansion row equals the canonical one. Rows outside the subproof keep every name: a theorem row at `main` binds its own names, which can be spelled like the mapped ones, and a row inside the subproof that cites it cites it unchanged, so the citation still resolves by expression and namespace while the citing row's own conclusion is instantiated; a row that becomes identical to an earlier row is dropped, because citations resolve by expression and scope and the scope pass requires one expansion row per goal and scope. A chapter with at most one expansion per goal and scope is returned as the same object, and the rest of the certificate code runs unchanged.

**Why it is sound.** The proof shows "for all v3, v4: P(v3) and P(v4) give H(v4)"; instantiating v3:= v4 gives the goal. The substitution maps fresh bound names of one expansion onto fresh bound names of another expansion of the same goal in the same scope, so every row derived under assumptions about the first stays derivable about the second. The Lean kernel checks the result.

**Limit.** When no `validity name` row of the scope cites the head of one of the expansions, when an expansion differs from the canonical one by more than its bound names, when the map would send a name onto a name that it maps itself, or when one such subproof lies inside another, the chapter is left as it is and the scope pass's assertion of one premise template per scope stops the export.


## Contradiction evidence from nested scopes

`python/proof_export/lean.py`, `_render_chapter_steps`, selects the deepest cited non-main context and requires every other cited context to be either that context or an ancestor with an identical binder/premise prefix. Namespace ancestry and structural prefix equality are both required; identical templates in sibling scopes do not license combining their facts. The deepest context must extend the conclusion's context by exactly one binder-free assumption, equal to the negation of the concluded product with a double negation cancelled. Each dependency and shared-witness projector still receives its own original context arguments. Only the child assumption is discharged; parent assumptions and witness guards remain in scope.

`tests/test_lean_nested_contradiction.py` covers both source polarities, dependency orders, direct and deeper ancestors, same-scope evidence, and Lean kernel replay. Negative cases retain rejection of siblings, incompatible prefixes, the wrong discharge premise, skipped layers and bound child assumptions. Native inference, provenance and certificate scope records are unchanged.

## Contradiction scopes with a positive product

A contradiction scope `contradiction_<P>` assumes the negation of its product `P`, a double negation cancelled: `S` for `P = !S`, `!P` for a positive `P` ([D-1014](../40_decisions.md#d-1014), [I-413](../30_invariants.md#i-413)). The positive form is the existence head of an induction step block, refuted in `main_boundary_contradiction_(H[..])` and written at `main`. `certificate.py`, `_schema3_action_metadata`, pairs each contradiction scope's `task formulation` row with the one `contradiction` row that closes it at the scope's parent and asserts that rule ("contradiction scope does not assume the negated product"); the scope's context (`contradiction_assumption`, template `S → S` under the parent's layers) is the same for both polarities. `lean.py`, `_render_chapter_steps`: the scoped contradiction row checks that the child scope's last layer is that negation; a negated product introduces it (`intro contradiction_assumption`, as before), a positive product first applies `Classical.byContradiction` and then introduces the assumption `¬ P`. The two cited opposing facts then yield `False` exactly as in the section above. A negated-compound scope nested inside a positive one closes at the outer scope and may cite the outer assumption: the outer fact receives `scope_premise_1`, the inner one `scope_premise_1 contradiction_assumption`. The negated form renders byte for byte as before. `tests/test_lean_positive_contradiction.py` covers the certificate contexts of a positive scope and of a nested negated-compound scope inside one, their wrong-polarity rejections, the rendering of both and of the negated form, a rejected positive product whose scope assumes it, and a Lean kernel replay of all three.

## Scopes opened inside a contradiction scope

The contradiction-scope demand ([D-560](../40_decisions.md#d-560)) opens an implication subproof and the reductio beside it inside a contradiction scope S. The subproof closes into S ([D-562](../40_decisions.md#d-562)), and the reductio's `contradiction` row lands at S. `certificate.py`, `_schema3_action_metadata`, builds the subproof and contradiction-assumption contexts parents first, by namespace depth: a context opened below `main` states its parent's layers before its own and records `parent_namespace`; a context opened at `main` keeps its record unchanged. A `validity name` row sits at the direct parent of its subproof scope, the subproof's template is cited at that same scope, and a contradiction scope's closing row sits at its parent; any other placement asserts.

`lean.py`, `_render_chapter_steps`: a scoped assumption returns its innermost premise; a `premise element` cited at the parent strips the parent's layers before comparing the template and numbers its premise after them; an `integration_discharge` at a parent below `main` enters that scope and applies the subproof's fact to the parent's binders and premises before unfolding the compact. A guarded (witness-carrying) discharge below `main` takes the parent's witnesses from the guards it introduced on entering the parent (section *Scopes opened inside an OR case*). The contradiction replay of the section above needs no change: R's context extends S's by exactly the one assumption it refutes. `tests/test_lean_scopes_inside_contradiction.py` covers the metadata, its three rejections, the rendering and a kernel replay. See [D-563](../40_decisions.md#d-563).

## Scopes opened inside an OR case

A twin weak step block opens an implication subproof inside the successor case of its case experiment ([D-588](../40_decisions.md#d-588)). `_schema3_action_metadata` builds every scope context through one worklist: subproofs and contradiction scopes in depth order, then OR cases and OR integrations by name length, each only once the context of the scope that opened it exists; a context whose parent is not built yet waits for a later round, and a round without progress asserts ("parent scope is not established"). A chapter without such nesting is built in the former order in one round, so its contexts are unchanged. A subproof inside an OR case states the case's layer before its own. Rendering (`lean.py`, `_render_chapter_steps`): a local definition compaction (`definition_compact` from a step of the chapter, tag `compilation`) inside a scope folds a row of that same scope: the proof enters the scope and instantiates the cited row at the scope's prefix (`_scope_entry_and_specializations`, `_scoped_dependency`), as the scoped projections do, then unfolds the compact's definition; at `main` it keeps its former rendering. `tests/test_lean_subproof_inside_or_case.py` covers the context order, its rejection, and the scoped compaction's rendering and rejection.

The successor case's subproofs are guarded by witnesses of the case (line 20's weak step: V8 and V12, projected in the case), and their discharge into the case is guarded by the same witnesses, since a row inherits the guards of the fact it cites. The discharge enters the case with its own guards, unfolds the compact, introduces only the subproof's own binders and premise (numbered after the case's layers), and applies the subproof's fact to the guards already introduced: `_scope_entry_and_specializations` with `entered_namespace` (layers already entered) and `entered_guards` (`witness_guard_1`, … in the row's guard order). A witness made inside the subproof is obtained from the subproof's existence row, as at `main`; a witness made anywhere else asserts.

The case's witness q also has the copy `rec2` (the twin partner's predecessor). The rendering writes `rec2` under q's name, and the witness bookkeeping reads it the same way: `_chapter_copy_sources` maps every copy to its source, and the free names of a row or of a guard bundle pass through that map before they meet the witness sets. A row naming `rec2` is therefore guarded by q, q's guard comes before those of witnesses whose bundles name `rec2` (V8, V11, V12, V15 in line 20's weak step), and `_helper_free_tokens` gives the chapter helper no parameter for a copy of an excluded witness. Copies whose source is no witness (`<source>_copy` of a theorem variable or context token) keep their rendering. `tests/test_lean_witness_copy_in_or_case.py` kernel-checks a miniature: a copy of a case witness, a second witness whose bundle names the copy, and a guarded subproof discharged into the case.

Integration goals appear without a derivation, so a goal row and the rule reformulated from it can name a witness that a later row of the chapter projects (line 20's weak step: `implication125[V12,…,v15,…]` in rows 109 to 111 before V12 is projected in row 106 and v15 in row 45; rows are replayed from the last line up). Such a name is neither a guard nor a binder of the scope there, so a scoped row's prefix (`scoped_prefix`) holds, besides the scope's own free names, every name the row states that is neither a binder of the scope's layers nor a witness established so far. The rule is a definitional reformulation and holds for every value of that name; a later row applies it to the witness it holds. The empty-bound reformulation (`classical_reformulate_empty`, tag `reformulation for integration >[]`) inside a scope enters the scope with the row's prefix and witness guards (`_scope_entry_and_specializations`) before it introduces the rule's premises; at `main` it keeps its former proof. The same test file kernel-checks a case whose integration rule names a witness the case projects afterwards.

## Direct positive definition projections
`certificate.py`, `_chapter_certificate`, records a `definition_project` action with one same-namespace local source and an explicit path from `definition_projection.py`, `build_definition_projection_plan`. The path lists the named definition or binary conjunction at each hop, the constituent index and the primitive product projections. Instantiation avoids binder capture. `lean.py`, `_render_chapter_steps`, rechecks the path against its typed definitions and emits a direct `.1`/`.2` proof term; transparent definition reduction is checked by Lean. This rule adds no axiom and does not replay discarded graph rows. The same compacted rows feed the GL verifier and HTML; step counts include all scopes, with expanded projection work reported separately.

## Local definition folds and main-variable prefixes
`python/proof_export/lean.py`, `_render_chapter_steps`, applies each local definition-fold source to its own recorded `main_prefix`, after introducing the target row's unbound variables. A source proved before a shared witness is introduced remains universally quantified; a later consumer must apply it to that witness explicitly. Folding a definition never changes the source quantification or chooses a new witness. Missing source-prefix metadata asserts.

Integration discharge follows the same rule with `scoped_prefix`: introduce the target's main prefix, then apply the earlier child-scope fact at its recorded free parameters. Logical binders and premises remain inside the folded definition. A guarded-witness discharge enters only those remaining logical scope binders; it does not introduce the source's free prefix twice.


## Repeated premise occurrences
`lean.py`, `_ordered_implication_dependencies`, assigns every fact occurrence to a logical premise; its search, `_implication_dependency_orderings`, lists the orderings found (at most two, none when the step conclusion does not unify with the rule's). Identical dependency dictionaries at the same search depth represent one choice, while their multiplicity is retained for later premises, so swapping two references to the exact same proved fact does not create a distinct ordering. Different source identities or fact assignments remain distinct in `_implication_dependency_orderings`, preserving the unique-ordering assertion in `_render_reformulated_theorem`. For `implication_apply` steps, `_ordered_implication_dependencies` requires at least one complete ordering and deterministically returns the first match in certificate dependency order when symmetric premises (for example, `coprime[N,i0,s,*,b,b]` applied to two distinct factorizations of `b`, as in `FTAD` chapter 972 line 6) or duplicate proofs of the same fact admit multiple valid bijections; Lean's kernel validates every applied fact against the rule's type. `tests/test_lean_repeated_premises.py` covers multiplicity, symmetric distinct facts, deterministic selection, missing or mismatched facts, and direct kernel replay.


Ordinary `definition_expand` in `_render_chapter_steps` uses the same exact-prefix principle: introduce the target main/scoped free prefix, apply the same-namespace source with its recorded free prefix, then unfold the named definition. Scope premises and witness guards remain inside the proposition. Repeated layout may move a universally proved source before a later shared witness; expansion must specialize it at that witness explicitly. `tests/test_lean_definition_expansion_prefix.py` kernel-checks main/scoped generalized, ambient and before/after-witness cases. When the source is the projecting row of a scope witness (stated existentially), the expansion speaks about that witness, so it is quantified over it and guarded by its bundle: the proof enters the scope with the row's own witness guards and unfolds the guard's conjunct for the source (`witness_guard_k` plus its conjunction path), never the existential row. A forced case opening (an existence opened inside a case branch) produces this shape. `tests/test_lean_scoped_witness_expansion.py` kernel-checks one-projection and two-projection bundles.

## Shared citation policy and source selection

`certificate.py`, `_chapter_certificate`, uses `citation_policy.py`, `resolve_citation_source`, for readiness and emitted source dispositions. The same policy drives scope ordering and nested placement. Certificate-specific theorem ambiguity, inference metadata and scope checks remain independent obligations.

`live.py`, `canonical_citation_sources` and `same_list_imports`, serve the live exact-index selections through `canonical_sources` and `imports_outside_sources`. Their existing contiguous-range interfaces remain supported; exact selections preserve whole-list canonical source identity even when anchor families interleave. There is one implementation per selection operation.


## Integration witnesses already present in the chapter

`python/proof_export/lean.py`, `_render_chapter_steps`, records the ordered witness variables of every integration-template definition equivalence. Empty-bound classical reformulation applies that exact list even when an earlier disintegration already introduced the same variable in the chapter. The universal parameter prefix records which variables still need introduction; it is not the definition's witness list. Missing source equivalences and empty construction witness lists assert. `tests/test_lean_integration_available_witness.py` kernel-checks both available and freshly generalized cases.

## Equality substitution rows

An `equality1` row is rendered by `python/proof_export/lean.py` (action `equality_substitute`) as an elimination on fresh copies of the equated names: the source and the cited equalities are reverted into the goal, every name the equalities equate is generalized in that goal (`generalize a = equality_name_k`), and `cases` then substitutes each equality in turn before the source closes the goal. The substitutions touch a variable that no earlier row of the chapter mentions. Running `cases` on the row's own names instead substitutes in every row of the chapter that mentions them, once per equality; the full-adder chapter of run `hwd` (920 rows, 337 equality eliminations) then exceeded Lean's elaboration budget, while the kernel accepts the same proofs in the generalized form. `tests/test_lean_equality1_main_prefix.py` holds the exact text and replays it in the kernel.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
