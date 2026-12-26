<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# MPL — Mathematical Programming Language `[DRAFT]`

> MPL is the one language the entire GL pipeline speaks. Every definition file, every theorem, every row of the processed proof graph, every row of a `simple_facts` table, every rule installed in an LB's hash memory — all of it is MPL strings. This chapter is a dedicated reference for MPL: the formal grammar, the variable-naming conventions, the type-label vocabulary, the shape patterns that recur across the codebase, and the common reading exercises.

Before writing MPL, read the [MPL cookbook](03b_mpl_cookbook.md). Its first rule: past its batch's anchor a supplied conjecture may take any form Compile accepts; an AND conclusion is one goal, so a result needed from each part is supplied as its own conjecture with the same premises.

---

## Chapter map

- [Design goals](#design-goals)
- [Formal grammar](#formal-grammar) (with the [interface line](#interface-line) of definition files)
- [Core primitives](#core-primitives)
- [Variable conventions](#variable-conventions)
- [Type-label vocabulary](#type-label-vocabulary)
- [Recurring shape patterns](#recurring-shape-patterns)
- [Pretty-printing](#pretty-printing)
- [Reading exercises](#reading-exercises)
- [Common mistakes](#common-mistakes)
- [Extending MPL](#extending-mpl)
- [Weaknesses](#weaknesses)
- [Open questions](#open-questions)

---

## Design goals

MPL exists to make these claims operationally trivial:

1. **Canonical form.** Two expressions that mean the same thing must have the same bytes. If they don't, the hash engine cannot match them. The grammar is deliberately rigid — no syntactic variation is permitted where none is semantically warranted.
2. **Hashable without parsing.** Every expression's top-level shape is visible in the first three characters (`(<head>[...]`, `(&...`, `(>[...]...`, `(=[...]`, `!...`). Fast dispatch without a full parse.
3. **Single-byte delimiters.** `(`, `)`, `[`, `]`, `,` are the only structural characters. No whitespace, no string-literals-with-escapes, no variable-width separators.
4. **Human-readable enough.** GL developers read MPL directly when inspecting chapters, debug dumps, or theorem files. The grammar is not encrypted.

The result is a notation that looks like S-expressions superficially — but with a strict argument-list shape (`[...]` with commas) and explicit implication/quantifier markers (`>` with its bound-variable list).

---

## Formal grammar

```
expression    := atomic
              |  conjunction
              |  implication
              |  equality
              |  negation

atomic        := "(" name "[" args "]" ")"
conjunction   := "(" "&" expression expression ")"
implication   := "(" ">" "[" bound-vars "]" expression expression ")"
equality      := "(" "=" "[" arg "," arg "]" ")"
negation      := "!" expression

name          := identifier                       -- operator / predicate / compound-expression name
args          := /empty/ | arg ("," arg)*
arg           := identifier | numeric-name | "+" | "*"  -- common argument tokens
bound-vars    := /empty/ | arg ("," arg)*
numeric-name  := digit+                          -- a variable name, not a numeral value

identifier    := [A-Za-z_][A-Za-z0-9_]*           -- including prefix conventions below
```

No whitespace is permitted **anywhere** inside an expression. `(in3[a, b, c, +])` is invalid — `(in3[a,b,c,+])` is the only acceptable form. Whitespace in definition source files (visible as indentation in `NaturalNumbers.mpl` for example) is stripped by the compiler before parsing and carries zero semantic weight.

The grammar is context-free enough to parse left-to-right with a small state machine. `compiler.hpp` implements the parse; `process_proof_graphs.py` and `verifier.py` each have their own independent parse (the verifier by design — see [I-16](30_invariants.md#i-16)).

### Interface line

Every definition file `files/definitions/<Name>.mpl` starts with its interface line, in the form of the paper:

```
(fold[N,s,+,op,f,n,m,p]) :=
!(>[M]
	(interval[N,+,n,m,M])
	...
```

The line names the MPL and its slots in order, so the file defines its own signature: `(<Name>[<args>]):=` on the first line, `<Name>` equal to the file name, the arguments free of brackets and parentheses; whitespace is ignored as in the body. The body follows on the next lines and is parsed as before. Both readers check and strip the line: `isMplInterfaceLine` / `stripMplInterfaceLine` in [`compiler.hpp`](../../GL_Quick_VS/GL_Quick/src/compiler.hpp) (used by `readTreeFromFile`) and `configuration_reader.split_mpl_definition`; a missing or foreign interface line asserts. The MPL folder's `interfaces.json` attaches each slot's type (computed from the body: the atomic MPLs fix the types of their slots), combinable flag and role to these names, and optionally marks a slot as never inducted on (`"induction": false`, the editor's Induction column; a variable at such a slot anywhere in a conjecture is no induction variable, [D-795](40_decisions.md#d-795)) (the MPL editor keeps it in step with the interface lines, and its Compile, `python/configurator/mpl_check.py`, checks the line and the grammar below for every MPL of the folder) — its compiler asserts that an interface names exactly the slots of the line and builds the configs' `short_mpl` from them ([`04_configs.md`](04_configs.md#runs-mpl-folders-and-the-run-configurator)). The atomic MPLs (`in`, `=`, `in2`, `in3`) have no file; their interfaces are fixed.

---

## Core primitives

### Atomic — `(name[args])`

The leaf expression shape. `name` is an operator or predicate; `args` are its arguments (comma-separated). The interpretation depends on whether `name` is defined with `category: atomic` in the GL binary (then it's a ground predicate) or with a compound category (then it expands).

Examples:

```text
(in[i0,N])          -- i0 is in N
(=[a,b])            -- a equals b
(in2[x,y,f])        -- f(x) = y (single-input operator applied)
(in3[a,b,c,+])      -- a + b = c (two-input operator applied)
(fXY[s,N,N])        -- s is a function from N to N
(AnchorPeano[N,i0,s,+,*,i1])  -- the Peano anchor, pinning the 6 slots
```

### Conjunction — `(&expr1 expr2)`

Binary conjunction. Each node has exactly two sub-expressions, with no comma separator. Larger conjunctions nest binary nodes, as in the definition bodies. Both `ce::parseExpr` in [`compiler.cpp`](../../GL_Quick_VS/GL_Quick/src/compiler.cpp) and `parse_expr` in [`expression_utils.py`](../../python/expression_utils.py) read one left child and one right child. `ExpressionParser::parseSubtree` (behind `ce::parseExpr`) asserts it: a conjunction with one or with three children aborts. A longer conjunction may nest either way; the or compile collects the conjuncts of either nesting into one or ([D-504](40_decisions.md#d-504)).

```text
(&
    (in[i0,N])
    (fXY[s,N,N])
)
```

Empty and unary conjunctions are outside this authoring contract; do not assume a malformed form will be compiled away. A conjunction may occur in a definition; as a conjecture's conclusion it is one goal, so when each part is a result you need, each is supplied as its own conjecture: see the [first cookbook rule](03b_mpl_cookbook.md#1-any-form-past-the-anchor-one-conjecture-per-result-you-need).

### Implication — `(>[bound-vars](premise)(body))`

Universally-quantified implication. `bound-vars` is the list of identifiers universally quantified over the body (may be empty `>[]`). `premise` is the antecedent; `body` is the consequent.

Schematic examples (the predicate letters stand for declared predicates): `(>[x](in[x,N])(P[x]))` means "for every x in N, P(x)" within an outer context binding N. `(>[](Q[x])(R[x]))` adds a conditional with x already bound. `(>[a,b,c](P1[a,b,c])(>[d](P2[c,d])(P3[a,d])))` nests two premises.

The nested form is how multi-premise rules are encoded: each `>` takes exactly one premise + one body, so three premises mean three nested `>`s.

Implication with an empty bound-list `>[]` is distinct from omitting the `>` — it marks the expression as a *conditional* with no additional quantification. Used when both sides already contain their variables from an outer scope.

### Equality — `(=[a,b])`

Ground equality of two arguments. Special-cased throughout the prover: equivalence-class registration, automatic mirror emission `(=[b,a])` (guarded by `a!= b` — see [I-9](30_invariants.md#i-9)), dedicated verifier tags.

### Negation — `!expr`

Prefix negation on any expression. Not parenthesised — `!` directly precedes the expression it negates:

```text
!(=[a,b])                       -- a ≠ b
!(in2[x,y,f])                   -- f(x) ≠ y (or: (x,y) is not in the f relation)
!(&(P1)(P2))                    -- not (P1 and P2)
!(>[x](P)(Q))                   -- there exists x such that P but not Q
```

Negation composes arbitrarily. Double negation `!!X` is grammatical but not produced by the conjecturer (redundant); the prover, verifier, and compiler handle it if encountered.

The `!(&...)` and `!(>...)` forms are **structural operators** — shape-patterns that the compiler rewrites into named compiled expressions (`or<N>` / `existence<N>`) during `precompileStructuralOperators`. See [I-1](30_invariants.md#i-1).

---

## Variable conventions

MPL variable names follow prefix conventions that encode their role. The prefix alone carries information about how the variable will be handled downstream.

### Raw numeric indices — conjecturer output

The conjecturer emits bound variables as bare integers `1`, `2`, `3`, …:

Schematic fully bound form: `(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in2[2,7,3])(in3[2,6,7,4])))`.

Raw form. Each integer is a fresh bound variable within the theorem's scope. Anchor slots are also given integer placeholders — the outer `(AnchorPeano[1,2,3,4,5,6])` pins them to indices, which the renamer later translates.

Supplied conjectures are written with named variables instead, in a conjectures file `<name>.conjectures` of the MPL folder — the schematic form above as `(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[b](in2[i0,b,s])(in3[i0,i1,b,+])))`, laid out as the definition files are ([Pretty-printing](#pretty-printing)) — and the run's compile numbers them the same way: 1, 2, 3, … in the order the conjecture binds them ([`04_configs.md`](04_configs.md#runs-mpl-folders-and-the-run-configurator), *Supplied conjectures*).

### `v<k>` — renamed bound variables

After `process_proof_graphs.py` runs its four-priority renaming scheme (see [`10_pipeline/06_process_proof_graph.md`](10_pipeline/06_process_proof_graph.md)), non-anchor bound variables become `v1`, `v2`, `v3`, …:

Schematic fully bound form: `(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[v1](in2[i0,v1,s])(in3[i0,i1,v1,+])))`.

The `v<k>` numbering is seeded from the theorem expression's left-to-right scan, so chapters and `global_theorem_list.txt` share a v-numbering (see [I-10](30_invariants.md#i-10)).

### Anchor-slot names — `N`, `i0`, `s`, `+`, `*`, `i1`, `i2`, `id`, `i3`..`i11`

Canonical names for anchor slots. Set by the anchor's definition and preserved through renaming. The digit-indexed `i<k>` naming denotes the natural number `k` (`i0 = 0`, `i1 = 1`, etc.). Symbolic names (`N`, `s`, `+`, `*`, `id`) denote sets / functions.

### `u_<k>` — formal parameters in GL-binary definitions

Inside a compiled expression's body, the formal parameters are `u_0`, `u_1`, … These are the slots an instantiation fills. They must remain *free* (not quantified) when a definition is instantiated. `reconstructImplicationFullBind` ([I-4](30_invariants.md#i-4)) uses the `u_` prefix as the gate — it binds every non-`u_` variable universally.

### `x<k>` — prover-internal anchor-slot copies

During anchor handling, the prover mints fresh copies of anchor-slot `(1)`-typed variables to keep them distinct from their originals. The minted names are `x` + the original slot name. See [`proof/proof_grid_builder.hpp`](../../GL_Quick_VS/GL_Quick/src/proof/proof_grid_builder.hpp), `ProofGridBuilder::prehandleAnchor`. Priority 2.5 of the processor renaming (see [`10_pipeline/06_process_proof_graph.md`](10_pipeline/06_process_proof_graph.md)) rewrites these `x<N>` to `<digit>_copy` in the processed proof graph.

### `it_<k>` — Pass B iteration variables

Freshly-minted inside `disintegrateExpr2` (Pass B). Subject to the admission-map gate + the single-input-operator fallback. See [I-6](30_invariants.md#i-6).

### `int_<k>` — integration variables

Integration-side mirror of `it_<k>`. Uses only map-based admission — the single-input fallback does not apply.

### `repl_lev_<N>_<M>` — substitution-chain placeholders

Minted during anchor-handling and integration rewrites. The numbers encode the rewrite level and position. Internal names; rarely seen in final output but visible in debug dumps.

### `<base>_copy` — duplicated variables

A variable with `_copy` appended is a fresh duplicate of `<base>`, introduced during hypothesis handling or OR branching to keep the hypothesis variable distinct from its surrounding scope. See the `variable copy` tag in [`20_core_concepts/08_proof_tags.md`](20_core_concepts/08_proof_tags.md).

---

## Type-label vocabulary

Every argument position in a config's `definition_sets` carries a type label — a compact string describing the set the argument ranges over. These labels drive the conjecturer's type-consistent combination logic and the compiler's anchor-slot typing.

| Label | Meaning | Example slot |
|---|---|---|
| `(1)` | An element of the universe the definitions range over; `N` is a subset of it (the universe can be, for example, the real numbers) | `i0`, `i1`, `v1` |
| `P(1)` | A subset of the universe (a set) | `N`, `M` |
| `P(x(1)(1))` | A relation on pairs of universe elements — used as a function (on `N` for `s`) | `s` (successor), `id` (identity) |
| `P(x(1)(x(1)(1)))` | A relation on triples of universe elements — used as a binary function (on `N` for `+`, `*`) | `+`, `*` |

The syntax reads recursively: `P(X)` is "power set of X" (i.e. subsets of X), and `x(A)(B)` is "Cartesian product of A and B". So:

- `P(1)` = subsets of the universe = sets.
- `x(1)(1)` = `1 × 1` = pairs of universe elements.
- `P(x(1)(1))` = subsets of pairs = relations.
- `x(1)(x(1)(1))` = `1 × (1 × 1)` = triples.
- `P(x(1)(x(1)(1)))` = subsets of triples = ternary relations (binary functions).

New type labels can be written with the same operators. `P(x(x(1)(1))(1))` would be "a relation between pairs and single elements" — grammatically valid but not supported: the conjecturer's `parseDefSet` accepts no `P` nested in `P`, the compiler ties membership to `in` / `in2` / `in3` (`ArgumentAnalyzer::isMembershipClause`), and the Lean export's `TYPE_LABELS` (`python/proof_export/types.py`) holds exactly the four labels above. A set of sets, `P(P(1))`, therefore needs these sites extended, not only the prover.

The `[<label>, <combinable>]` pair in `definition_sets` has the label first and a boolean second. The boolean decides whether the argument can participate in conjecturer combination (some arguments are "fixed" and should not be generalised). The prover reads it too: a `(1)` slot with the flag off is a fixed element parameter (`CoreExpressionConfig::fixedElementIndices`), and the class closure leaves it unchanged while it holds one of the anchor's own variables (D-774). A wrong flag therefore changes proof search as well as conjecturing.

### `=` is typed by its arguments

`=` is the only equality and relates values of any type. Its configured `(1),(1)` is the starting point of type inference, not a constraint ([I-267](30_invariants.md#i-267), [D-407](40_decisions.md#d-407)):
- a slot of any other operator fixes its argument's label;
- `(=[a,b])` only joins `a` and `b`;
- a group that nothing fixes is `(1)`.

A `(1)` label places a variable in the universe, not in `N`: no slot labelled `(1)`, `=` included, makes its argument a natural number (maintainer, 2026-11-10: "= is not typing anything. it is general and defined over (1). (1) can be real numbers and N is a subset of it"). Membership in `N` is a statement, `in[x,N]`, or follows from a slot of an operator on `N` (`in3[x,y,z,+]` through the operator's `fXYZ` structure).

In `(>[..](AnchorFTA[..])(>[9,10](interval[1,4,2,9,10])(>[11](interval[1,4,2,9,11])(=[10,11]))))`, `interval`'s fifth slot types 10 and 11 as `P(1)`, so this `=` is an equality of sets. A digit equality types `(1)` exactly as before. Joining a set with a number is a type error and asserts.

---

## Recurring shape patterns

MPL expressions fall into a handful of shape patterns that recur across the codebase. Recognising them speeds up reading.

### Universal quantifier — `(>[x](typing)(body))`

*"For all x in T, body(x)."* Typing is usually `(in[x,T])` restricting `x` to a set.

Schematic form within an outer context binding N: `(>[v1](in[v1,N])(P[v1]))`.

### Existential quantifier via double negation — `!(>[x](typing)!(body))`

*"There exists x in T such that body(x)."*

Schematic form within an outer context binding N: `!(>[v1](in[v1,N])!(P[v1]))`.

Rationale: MPL has no native existential quantifier. The double-negated universal encodes it cleanly, and the compiler rewrites it to `existence<N>` compiled names during `precompileStructuralOperators`.

### Sequence-value membership

The public FTA predicate `inSequence[N,p,P]` means that the value `p` occurs in relation `P` at some natural-number index. [`inSequence.mpl`](../../files/definitions/inSequence.mpl) constrains and binds that index internally:

```text
!(>[i]
    (in[i,N])
    !(in2[i,p,P])
)
```

It does not assert that `P` is a sequence or that `p` is natural by itself. A separate `sequence` premise supplies the graph's domain, totality and range. F8 combines this membership predicate, a nonempty sequence on `[zero,n]` and an existing multiplication Fold value; its conclusion is multiplicative `preorder`, meaning divisibility. The index is absent from the theorem's external arguments.

### Iff in a definition — conjunction of two implications

*"P iff Q."*

Schematic definition form: `(&(>[x](P[x])(Q[x]))(>[x](Q[x])(P[x])))`. If the equivalence is a conjecture to prove, supply the two directions as separate conjectures, each under the required anchor and typing context.

Seen throughout definition files whenever a set is defined by a characteristic predicate — `fXY`, `interval`, `limitSet`, etc.

The FTA singleton constructors follow this pattern. [`EnumerationSet1.mpl`](../../files/definitions/EnumerationSet1.mpl) defines `EnumerationSet1[a,M]` by `x in M iff x=a`; [`EnumerationRelationSet1.mpl`](../../files/definitions/EnumerationRelationSet1.mpl) defines `EnumerationRelationSet1[a,b,X]` by `in2[x,y,X] iff x=a and y=b`. Their configured object types are `P(1)` and `P(x(1)(1))`, respectively. Under `AnchorFTA`, the supplied singleton-to-interval and singleton-relation-to-sequence implications use the actual zero anchor slot and equal zero endpoints. Set-definition reformulation supplies the existence variants, as described in the [MPL cookbook](03b_mpl_cookbook.md#set-definition-implications-can-produce-existence-statements).

FTA sequence notation uses nonempty domains `0,...,m`, whose length is `m+1`; `sequence[N,+,zero,m,X]` retains the existing five-argument signature. The singleton has `m=zero`, and its product uses `fold[N,s,+,*,X,zero,zero,a]`. No empty sequence or scalar equality between relation objects is introduced.

The extension definitions retain the same nonrecursive membership-characterization shape. [`addToSet.mpl`](../../files/definitions/addToSet.mpl) defines `addToSet[M,a,L]` by `x in L iff x in M or x=a`; [`appendToSequence.mpl`](../../files/definitions/appendToSequence.mpl) defines `appendToSequence[n,a,f,g]` by `in2[i,p,g] iff in2[i,p,f] or (i=n and p=a)`. Both use explicit OR, spelled as a negated binary conjunction of the complemented alternatives. Their defined objects are L and g, respectively; neither appears in its defining body.

The sequence definition adjoins one pair to a graph; its name does not assume that the result is a function. The construction conjecture supplies `n=s(m)`, a source sequence on `[zero,m]`, and a natural new value. Its conclusion is a sequence on `[zero,n]`. The set companion adjoins `s(m)` to an interval `[zero,m]` and concludes `[zero,s(m)]`. The supplied implications put the graph/set definition last so the new object occurs only there and in the head. Once proved, existing set-definition reformulation supplies one witness satisfying both the definition and the conclusion; the definitions themselves are not proof certificates.

### Function typing — `(fXY[f,X,Y])`

*"f is a total function from X to Y."*

The body of `fXY` unpacks to three clauses: typing (the graph of f is contained in X × Y), totality (every x in X has *some* y in Y), and functionality (every x in X has *at most one* y). See [`files/definitions/fXY.mpl`](../../files/definitions/fXY.mpl).

### Anchor application — `(Anchor<Tag>[slot1,slot2,...])`

Every theorem's outermost atomic expression. Pins the axiomatic context. See [`20_core_concepts/06_anchors_and_scopes.md`](20_core_concepts/06_anchors_and_scopes.md).

### Multi-premise implication — nested `>`

*"For all x,y: P1(x,y) ∧ P2(x,y) ⇒ R(x,y)"* becomes:

Schematic MPL: `(>[x,y](P1[x,y])(>[](P2[x,y])(R[x,y])))`.

The outer `>` carries the quantifier. Each inner `>[]` (with empty bound-list) adds one more premise. Final body is the conclusion.

### Implication without additional quantifiers — `(>[](P[x])(R[x]))`

Schematic "P(x) implies R(x)" without any additional quantifier. Used when x is already bound by an outer scope. An empty binder does not make the implication vacuous.

### Operator equality (negated) — `!(in3[a,b,c,+])`

*"a + b ≠ c."* Negated atomics of `in2` / `in3` encode disequalities between function applications.

---

## Pretty-printing

Source definition files are indented for readability (e.g. [`files/definitions/NaturalNumbers.mpl`](../../files/definitions/NaturalNumbers.mpl)). The compiler strips whitespace before parsing, so the indentation serves maintainers only.

Generated HTML chapter pages (stage 7, [`10_pipeline/07_html_export.md`](10_pipeline/07_html_export.md)) apply their own pretty-printing via the `processText` JavaScript function embedded in every page: click an expression to expand it to indented form.

Canonical indentation convention (as seen in definition files):

- Each new level of nesting indents by one tab.
- `&` opens on its own line; sub-expressions follow one per line.
- `(>[...]` opens a line with its bound variables; its premise and its conclusion follow on lines of their own, one tab deeper.
- The `)` that closes a conjunction or an implication stands on a line of its own, at the indentation of the line that opened it; an atom, negated or not, stays on one line (a short compound occasionally does too).

Supplied conjectures files follow the same convention (`fta.conjectures`, `fta2.conjectures`; former `peano.conjectures` is retired). The MPL editor's Lay out lays a definition or conjectures file out so (`mpl_check.lay_out`, `mpl_check.layout_lines`), and `.scripts/gui_mpl_editor.py --conjectures … --lay-out` types a text in that layout key by key into the editor, whose Enter indents by the open brackets.

---

## Reading exercises

Four real MPL expressions decoded step-by-step.

### Exercise 1 — a simple anchor application

```text
(AnchorPeano[N,0_copy,s,+,*,i1])
```

Read right-to-left through slots:

- Slot 6 = `i1` (the successor of zero).
- Slot 5 = `*` (multiplication).
- Slot 4 = `+` (addition).
- Slot 3 = `s` (successor function).
- Slot 2 = `0_copy` (a fresh copy of `i0` — post-anchor-handling). Originally `i0`.
- Slot 1 = `N` (the natural numbers, a subset of the universe `(1)`).

Semantic: the Peano anchor with the zero slot duplicated into a `_copy` variable. Produced by the anchor-handling step of some chapter.

### Exercise 2 — a typing predicate

```text
(>[v2,v3](in2[v2,v3,s])(in[v2,N]))
```

Parse:

- Outer: `(>[v2,v3](A)(B))` — for all `v2, v3`: A implies B.
- A = `(in2[v2,v3,s])` — `s(v2) = v3`, i.e. v3 is the successor of v2.
- B = `(in[v2,N])` — v2 is in N.

Reading: "For all v2, v3: if s(v2) = v3, then v2 ∈ N." This is a consequence of `s: N → N` — every element that has a successor is itself in N. It appears as the cited rule in `11_induction_typing.txt` on the current branch.

### Exercise 3 — Peano's successor injectivity

```text
(>[m](in[m,N])(>[n1,n2](&(in2[n1,m,s])(in2[n2,m,s]))(=[n1,n2])))
```

Parse:

- Outer: `(>[m](A)(B))` — for all m: A implies B.
- A = `(in[m,N])` — m ∈ N.
- B = `(>[n1,n2](C)(D))` — for all n1, n2: C implies D.
- C = `(&(in2[n1,m,s])(in2[n2,m,s]))` — s(n1) = m AND s(n2) = m.
- D = `(=[n1,n2])` — n1 = n2.

Reading: "For all m ∈ N, for all n1 and n2: if s(n1) = m and s(n2) = m, then n1 = n2." This is the standard statement that `s` is injective on its fibres — one of the Peano axioms, part of `NaturalNumbers`.

### Exercise 4 — a Gauss reformulated statement

```text
(>[N,i0,s,+,*,i1,i2,id](AnchorGauss[N,i0,s,+,*,i1,i2,id])(>[v1,v2](in2[v1,v2,s])(>[V1](interval[N,+,i0,v2,V1])(existence8[N,+,V1,v1,i0]))))
```

All eight anchor parameters are universally bound. Under the Gauss anchor,
`in2[v1,v2,s]` says that `v2` is the successor of `v1`, and
`interval[N,+,i0,v2,V1]` supplies the interval from zero through `v2`.
In the matching Gauss registry, the head expands to an existing set `V2`
satisfying both `limitSet[N,+,V1,v1,V2]` and `interval[N,+,i0,v1,V2]`.
It constructs the interval restricted to the smaller endpoint; it is not a
Fold statement. The compact number is snapshot-specific.

The [MPL cookbook](03b_mpl_cookbook.md#set-definition-implications-can-produce-existence-statements)
shows the proved source implication, its generated existence result, the
corresponding sequence example, and the exact set-definition reformulation
gates in `ArgumentAnalyzer::isSetDefinition` and `TheoremPublisher::reformulateTheorem`.

---

## Common mistakes

- **Expecting an AND head to report its parts.** An AND or OR conclusion is valid input, but the batch proves the conjunction as one goal and the supplied-input loader does not split the row; supply one conjecture per part when each part is a result you need. See the [MPL cookbook](03b_mpl_cookbook.md), rule 1.
- **Inserting spaces after commas.** `(in3[a, b, c, +])` — invalid. Use `(in3[a,b,c,+])`. Parser rejects.
- **Omitting the `!` for structural operators.** `(&...` is a conjunction; `!(&...)` is "not (conjunction)" which the compiler rewrites to `or<N>`. Omitting the `!` silently changes the semantics.
- **Anchor-slot names in `>[...]`.** No longer forbidden — [I-11](30_invariants.md#i-11) was inverted by [D-75](40_decisions.md#d-75). Every theorem now binds every anchor slot it references in its outer `>[...]` (a theorem has no `u_` formal parameters; one binder rule everywhere — [I-4](30_invariants.md#i-4)). The anchor atom still pins the slots positionally.
- **Using `(=[x,x])` in a head.** Trivial equality is forbidden as a conclusion but allowed as a premise ([I-8](30_invariants.md#i-8)). Conjecturer filters for this.
- **Miscounting parentheses.** Each opening `(` must match a closing `)`. No auto-closing. When a MPL string gets corrupted, it's usually because a `)` was lost during manual editing. `verifier.py`'s `_find_matching_paren` at [`verifier.py`](../../python/verifier.py) is the reference parenthesis-matcher; use it as a mental model.
- **Forgetting that `!` is a prefix, not a wrap.** `!(P)` is correct; `(!(P))` is not a valid MPL expression (the extra parens surround the negation itself, turning it into a malformed expression).

---

## Extending MPL

Adding a new operator or predicate:

1. Add a definition file `files/definitions/<Name>.mpl` that starts with its [interface line](#interface-line).
2. Give it an interface and use it in the batches through the run configurator, which compiles the per-expression entries of every `Config<Tag>.json` — see [`04_configs.md`](04_configs.md#adding-a-new-config).
3. If the operator has `output_args`, it joins the `CompiledDefinitionRegistry::operatorNames` set at [`compiler/compiled_definition_registry.cpp`](../../GL_Quick_VS/GL_Quick/src/compiler/compiled_definition_registry.cpp), `CompiledDefinitionRegistry::configure`, automatically (the set is recomputed from `coreExpressionMap` every run).
4. Ensure the GL binary's `category` is correctly inferred — `atomic` for leaves, `and` / `existence` / `implication` / `or` for compound. See `compiler.cpp` loading logic.
5. Verify that `process_proof_graphs.py`'s anchor-mapping and HTML-export's `rename_expr_peano` / `rename_expr_gauss` handle the new name (they may default-through, which is OK for auxiliary operators).

Adding a new structural operator (a new shape like `@`, `|`,...):

- Touch the grammar itself — not recommended without discussion. The current grammar is deliberately minimal. New shapes would require parallel updates to every MPL parser (C++ compiler, C++ conjecturer, `process_proof_graphs.py`, `verifier.py`) without introducing divergence.

---

## Weaknesses

### Known & tracked

- **Grammar not formally specified.** The BNF above is my reconstruction, not an authoritative reference. A drift between what the C++ parser accepts and what `verifier.py` accepts would be hard to spot. A published formal grammar (possibly ANTLR-compatible) is on the long-term list.
- **Short compounds inline.** A few definition files keep short compounds on one line; the MPL editor's Lay out (`mpl_check.lay_out`) gives them the full layout when pressed, file by file.

### Suspected fragility

- **Three independent MPL parsers.** C++ compiler, C++ conjecturer, Python processor, Python verifier — that's actually four. A bug in one that the others don't have creates silent divergence. The verifier's independence is a feature (see [I-16](30_invariants.md#i-16)) but any update to MPL's shape must update all four lock-step.
- **Whitespace handling.** The C++ compiler strips whitespace before parsing; the conjecturer never emits whitespace; the verifier assumes zero whitespace. A chapter row with inadvertent whitespace (from a hand edit) would confuse the verifier but not the generator's output — asymmetric failure mode.
- **Structural-operator detection is string-level.** `precompileStructuralOperators` finds `!(&` and `!(>` by substring search. A pathological expression where `!(&` appears inside a string literal (there are no string literals in MPL currently, but a future extension) would break the rewrite silently.

### Not exercised by tests

- **Full grammar coverage.** No test suite enumerates every valid MPL shape + every invalid shape with expected error. Adding this would require the formal grammar first.
- **Round-trip parse/serialise.** No test asserts `serialise(parse(s)) == s` for representative expressions. The de-facto invariant holds because the parse is destructive-free, but no regression catches a break.

---

## Open questions

- **OPEN-MPL-1 — RESOLVED (partial normalisation).** Double-negation `!!X` is cancelled at specific expansion sites, not globally. Explicit cancellation, all in [`compiler/definition_expansion.cpp`](../../GL_Quick_VS/GL_Quick/src/compiler/definition_expansion.cpp):
 - `DefinitionExpansion::expandToBaseForm` — a negated structural operator `!(name[...])` whose expansion starts with `!` loses that `!` (`!(or0[...])` with `or0` expanding to `!(&!a!b)` gives `(&!a!b)`); a negated existence head and the conjuncts of a negated conjunction are negated with the same cancellation.
 - `DefinitionExpansion::expandSignature` — the span-based existence form negates its head with the same cancellation.
 - `DefinitionExpansion::negate` — the shared toggle of one leading `!`.
 
 There is **no universal normaliser** that scans an arbitrary expression and collapses every `!!X` to `X`. The conjecturer does not emit `!!` by construction; the verifier does not specifically test for it. A manually-authored external theorem containing raw `!!X` would be passed through unchanged in most paths and would hash distinctly from `X` — potentially preventing hash-matches that should succeed. Hardening: either canonicalise at the load boundary (precompile phase) or forbid `!!` in external theorems.
- **OPEN-MPL-2.** `(>[])` with no sub-expressions — parser behaviour not tested. It is not emitted by the conjecturer and appears in no checked-in definition file. Low priority — if the shape never enters the pipeline, behaviour is moot. (`(&X)`, a single-element conjunction, is closed: the C++ parser asserts two children, [D-504](40_decisions.md#d-504).)

---

## See also

- [`03b_mpl_cookbook.md`](03b_mpl_cookbook.md) — required authoring rules and the D2 worked example.
- [`02_glossary.md`](02_glossary.md) — every term used in MPL.
- [`04_configs.md`](04_configs.md) — config files that describe MPL-expression metadata.
- [`10_pipeline/01_mpl_definitions.md`](10_pipeline/01_mpl_definitions.md) — how definition files are compiled.
- [`20_core_concepts/06_anchors_and_scopes.md`](20_core_concepts/06_anchors_and_scopes.md) — anchor applications.
- [I-1](30_invariants.md#i-1), [I-8](30_invariants.md#i-8), [I-9](30_invariants.md#i-9), [I-11](30_invariants.md#i-11) — MPL-shape invariants.
-.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
