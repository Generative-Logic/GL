# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Dependency-first placement of intact, recursively nested proof scopes."""
from proof_export.corpora import ORDERED_BOOK_ANCHORS
from proof_export.citation_policy import is_reflexive_equality_text, resolve_citation_source
import heapq
from collections import Counter, defaultdict
from functools import lru_cache
from proof_export.graph import INTEGRATION_GOAL_SCOPE, parse_scoped_expression
from proof_export.mpl import Atom, Implication, alpha_key, parse_mpl, to_mpl


def is_reader_theorem(theorem):
    """
    @brief Select main and incubator anchors for the shared reader hierarchy.

    @details Other theorem anchors retain their existing layout.
    This predicate is shared by processing and presentation.

    @param theorem Complete theorem MPL from the processed registry.
    @return Whether its outer premise is a supported proof-book anchor.
    """
    expression = parse_mpl(theorem)
    return (
        isinstance(expression, Implication)
        and isinstance(expression.premise, Atom)
        and expression.premise.head in ORDERED_BOOK_ANCHORS
    )


def theorem_alpha_keys(theorems):
    """
    @brief Compute the alpha-equivalence keys of a theorem registry once.

    @details Citation resolution matches a cited expression against registered
    theorems up to renaming of bound variables. A caller that resolves many
    chapters against one registry computes these keys once and passes them as
    `known_theorem_keys`; `resolved_citations` computes the same keys itself
    when it receives none.

    @param theorems Iterable of registered theorem MPL strings, optionally scoped.
    @return Immutable set holding the alpha key of every theorem.
    @see resolved_citations
    """
    return frozenset(alpha_key(parse_scoped_expression(t).expression) for t in theorems)


def resolved_dependencies(rows, known_theorems, known_theorem_keys=None):
    """
    @brief Resolve every local citation, including cross-scope proof edges.

    @details Replay the certificate's reverse-priority readiness rule: exact
    scoped facts precede theorem aliases, compilation may cite an imported
    theorem, and absent integration templates are not derived facts. The
    optional unproved companion of an OR license and an equality of one name
    with itself without a producing row (reflexivity) have no local proof edge.
    Every ordinary unresolved citation or dependency cycle asserts.

    @param rows Complete nonempty processed chapter rows.
    @param known_theorems Registered theorem MPL strings, including externals.
    @param known_theorem_keys Optional immutable alpha keys for that exact registry.
    @return Set of producer-to-consumer row-index pairs.
    @invariant Expressions, proof-scope markers and namespaces stay distinct.
    @see proof_export.certificate._chapter_certificate
    """
    sources = resolved_citations(rows, known_theorems, known_theorem_keys)
    return {(source, consumer) for consumer, citations in sources.items()
            for kind, source in citations if kind == "local"}


@lru_cache(maxsize=65536)
def _expr_info(text: str):
    """
    @brief Cache canonical MPL, alpha key, proof scope, and reflexivity for one cell text.

    @details Module-level bounded LRU cache so cross-chapter and repeated
    ordering passes avoid recomputing `parse_scoped_expression`, `to_mpl`,
    `alpha_key`, and reflexivity checks for identical processed cell strings.

    @param text Scoped expression string from a proof row.
    @return Tuple `(canonical_mpl, alpha_key_tuple, proof_scope, is_reflexive)`.
    """
    sc = parse_scoped_expression(text)
    return (
        to_mpl(sc.expression),
        alpha_key(sc.expression),
        sc.proof_scope,
        is_reflexive_equality_text(text),
    )


def resolved_citations(rows, known_theorems, known_theorem_keys=None):
    """
    @brief Resolve each citation with the shared scoped proof policy.

    @details The dependency graph and HTML navigation consume the same ordered
    local, theorem, template or optional dispositions. No display-only resolver
    may select an equal expression from another namespace.

    @param rows Complete reverse-stored formal chapter.
    @param known_theorems Registered theorem statements including externals.
    @param known_theorem_keys Optional immutable alpha keys for that exact registry.
    @return Row-index to ordered citation disposition/source pairs.
    @invariant Every required citation resolves before its consumer is emitted.
    """
    assert rows and all(len(r) >= 3 and (len(r) - 3) % 2 == 0 for r in rows)
    expr_info = _expr_info

    known = (theorem_alpha_keys(known_theorems)
             if known_theorem_keys is None else known_theorem_keys)
    assert isinstance(known, frozenset)
    row_keys = []
    row_aliases = []
    row_cites = []
    for row in rows:
        head_mpl, head_alpha, head_scope, _ = expr_info(row[0])
        ns = row[1]
        row_keys.append((head_mpl, ns, head_scope))
        row_aliases.append((head_alpha, ns, head_scope))
        cites = []
        for j in range(3, len(row), 2):
            c_mpl, c_alpha, c_scope, is_refl = expr_info(row[j])
            c_ns = row[j + 1]
            cites.append((
                (c_mpl, c_ns, c_scope),
                (c_alpha, c_ns, c_scope),
                c_alpha in known,
                c_scope == INTEGRATION_GOAL_SCOPE,
                is_refl,
            ))
        row_cites.append(tuple(cites))
    produced = set(row_keys)
    theorem_row_aliases = {
        row_aliases[i] for i, row in enumerate(rows) if row[2] == "theorem"
    }
    available, theorem_available, resolved = {}, {}, {}
    n_rows = len(rows)
    unmet = [0] * n_rows
    cit_done = [[True] * len(row_cites[i]) for i in range(n_rows)]
    waiters_exact = defaultdict(list)
    waiters_alias = defaultdict(list)
    for i in range(n_rows):
        row = rows[i]
        tag = row[2]
        is_or_theorem = tag == "or theorem"
        allow_alias = tag != "zoom in"
        for k, (exact, alias_tok, imported, is_goal, is_refl) in enumerate(row_cites[i]):
            kind, _ = resolve_citation_source(
                tag,
                exact,
                alias_tok,
                available,
                theorem_available,
                produced,
                imported,
                is_goal,
                optional_companion=is_or_theorem,
                reflexive=is_refl,
            )
            if kind == "pending":
                unmet[i] += 1
                cit_done[i][k] = False
                if exact in produced:
                    waiters_exact[exact].append((i, k))
                if allow_alias and alias_tok in theorem_row_aliases:
                    waiters_alias[alias_tok].append((i, k))
    ready_heap = [-i for i in range(n_rows) if unmet[i] == 0]
    heapq.heapify(ready_heap)
    while ready_heap:
        chosen = -heapq.heappop(ready_heap)
        row = rows[chosen]
        tag = row[2]
        is_or_theorem = tag == "or theorem"
        chosen_sources = []
        for exact, alias_tok, imported, is_goal, is_refl in row_cites[chosen]:
            kind, source = resolve_citation_source(
                tag,
                exact,
                alias_tok,
                available,
                theorem_available,
                produced,
                imported,
                is_goal,
                optional_companion=is_or_theorem,
                reflexive=is_refl,
            )
            assert kind != "pending", f"unresolved citation at ready row {chosen}"
            chosen_sources.append((kind, source))
        resolved[chosen] = chosen_sources
        exact_key = row_keys[chosen]
        available[exact_key] = chosen
        for waiter_row, waiter_cit in waiters_exact.pop(exact_key, ()):
            if not cit_done[waiter_row][waiter_cit]:
                cit_done[waiter_row][waiter_cit] = True
                unmet[waiter_row] -= 1
                if unmet[waiter_row] == 0:
                    heapq.heappush(ready_heap, -waiter_row)
        if tag == "theorem":
            token = row_aliases[chosen]
            assert (
                token not in theorem_available
            ), "duplicate alpha-equivalent theorem import"
            theorem_available[token] = chosen
            for waiter_row, waiter_cit in waiters_alias.pop(token, ()):
                if not cit_done[waiter_row][waiter_cit]:
                    cit_done[waiter_row][waiter_cit] = True
                    unmet[waiter_row] -= 1
                    if unmet[waiter_row] == 0:
                        heapq.heappush(ready_heap, -waiter_row)
    assert len(resolved) == n_rows, (
        f"unresolved citation or cyclic proof rows: {[i for i in range(n_rows - 1, -1, -1) if i not in resolved]}"
    )
    return resolved


OR_CONVERGENCE_TAG = "or convergence"
SCOPE_SEPARATOR = "_boundary_"


def cite_case_facts_locally(rows):
    """
    @brief Let a row inside an OR case cite the case's own row of a fact, not the convergence the case feeds.

    @details An `or convergence` row derives a fact at the scope of a case
    split from the same fact in every case, citing each case's row. A row
    inside one of those cases may cite the converged fact (the prover's history
    recorded the parent's statement, which the case sees). Through the
    convergence it then cites its own case, and the reader, which shows each
    case as one intact card (`proof_reader.schedule_nodes`), cannot place the
    card both before the convergence and after it ("cyclic reader block
    contraction"). The case holds the fact itself, the row the convergence
    cites for it, so the citation names that row instead: the same expression,
    at the case's scope, which the citing row sees, derived without the citing
    row (the citing row rests on the convergence, which rests on that row).
    Every other citation, and every row, scope and position, stays as it was.

    @param rows Complete processed chapter: expression, namespace, tag, then citation pairs of expression and namespace.
    @return New rows (lists) with those citations pointing at the case's row; the input stays as it was.
    @invariant A citing row lies in at most one case of a convergence, and the case row the convergence cites
               exists in the chapter (both asserted).
    """
    by_key = {(row[0], row[1]): index for index, row in enumerate(rows)}
    result = [list(row) for row in rows]
    for index, row in enumerate(rows):
        for k in range(3, len(row), 2):
            expression, namespace = row[k], row[k + 1]
            source = by_key.get((expression, namespace))
            # A citation of no chapter row (an imported theorem, a template) or of another row stays.
            if source is None or rows[source][2] != OR_CONVERGENCE_TAG:
                continue
            convergence = rows[source]
            cases = [convergence[j + 1] for j in range(3, len(convergence), 2)
                     if convergence[j] == expression and convergence[j + 1].startswith(namespace + SCOPE_SEPARATOR)]
            own = [case for case in cases if row[1] == case or row[1].startswith(case + SCOPE_SEPARATOR)]
            assert len(own) <= 1, "a row lies in two cases of one convergence"
            if own:
                assert (expression, own[0]) in by_key, "a convergence cites a case row its chapter lacks"
                result[index][k + 1] = own[0]
    return result


def localize_case_derivations(rows):
    """
    @brief Let an OR case derive for itself a parent-scope fact that rests on the convergences the case feeds.

    @details An `or convergence` row derives a fact at the scope of a case
    split from the same fact in every case, citing each case's row. The parent
    scope may derive further from converged facts (an implication, then the
    expansion and disintegration of the existence it gives, for example), and
    a row inside one of the cases may cite such a parent-scope row. The reader
    shows each case as one intact card (`proof_reader.schedule_nodes`): that
    card would have to stand before the convergences it feeds and after the
    parent row it cites, which rests on them ("cyclic reader block
    contraction"). The case holds every converged fact itself (the rows the
    convergences cite for it), so the parent-scope rows on the way from those
    convergences to the cited row are derived inside the case instead: each
    is copied to the case's scope, its citations of the convergences pointing
    at the case's own rows and its citations of other copied rows at their
    copies, and the rows inside the case cite the copies. A row the case
    already holds with the same expression is cited instead of being copied.
    Rows that had consumers and have none after this are removed, repeatedly,
    the chapter goal (row 0) excepted; every other row, citation and position
    stays as it was. A copy is placed where its original stood. A chapter
    without such a case comes back unchanged, so only chapters whose reader
    plan would assert change.

    @param rows Complete processed chapter: expression, namespace, tag, then citation pairs of expression and namespace;
        the citations of a case row of a convergence already point at the case's own rows (`cite_case_facts_locally`).
    @return New rows (lists); the input stays as it was.
    @invariant Scoped proof identities stay unique, every citation that named a chapter row names one in the result, and
               a convergence's case row exists (all asserted).
    @see cite_case_facts_locally, proof_reader.schedule_nodes
    """
    by_key = {(row[0], row[1]): index for index, row in enumerate(rows)}
    assert len(by_key) == len(rows), "ambiguous scoped proof identity"

    def producers(index):
        row = rows[index]
        return [by_key[(row[k], row[k + 1])] for k in range(3, len(row), 2) if (row[k], row[k + 1]) in by_key]

    fed = {}
    for index, row in enumerate(rows):
        if row[2] != OR_CONVERGENCE_TAG:
            continue
        fed[index] = set()
        for k in range(3, len(row), 2):
            if row[k] == row[0] and row[k + 1].startswith(row[1] + SCOPE_SEPARATOR):
                assert (row[k], row[k + 1]) in by_key, "a convergence cites a case row its chapter lacks"
                fed[index].add(row[k + 1])

    copies = {}
    redirected = {}
    for case in sorted({case for cases in fed.values() for case in cases}):
        parent = case.rsplit(SCOPE_SEPARATOR, 1)[0]
        rests = {}

        def rests_on_case(index):
            # Whether a parent-scope row is a convergence the case feeds or derives from one within the parent scope.
            if index not in rests:
                rests[index] = None
                rests[index] = (case in fed.get(index, ())
                                or any(rows[p][1] == parent and rests_on_case(p) for p in producers(index)))
            assert rests[index] is not None, "cyclic proof rows"
            return rests[index]

        inside = [i for i, row in enumerate(rows) if row[1] == case or row[1].startswith(case + SCOPE_SEPARATOR)]
        pending = sorted({p for i in inside for p in producers(i)
                          if rows[p][1] == parent and p not in fed and rests_on_case(p)})
        needed = set()
        while pending:
            index = pending.pop()
            if index in needed:
                continue
            needed.add(index)
            if (rows[index][0], case) in by_key:
                continue
            pending.extend(p for p in producers(index) if rows[p][1] == parent and p not in fed and rests_on_case(p))
        for index in sorted(needed):
            if (rows[index][0], case) in by_key:
                continue
            row = rows[index]
            copy = [row[0], case, row[2]]
            for k in range(3, len(row), 2):
                source = by_key.get((row[k], row[k + 1]))
                local = source is not None and (source in needed or case in fed.get(source, ()))
                copy += [row[k], case if local else row[k + 1]]
            copies.setdefault(index, []).append(copy)
        for i in inside:
            row = rows[i]
            for k in range(3, len(row), 2):
                if by_key.get((row[k], row[k + 1])) in needed:
                    redirected[(i, k)] = case

    if not redirected:
        return [list(row) for row in rows]
    # Entries pair each row with its origin: the index of the original row, or ("copy", index) for a copy of it.
    entries = []
    for index, row in enumerate(rows):
        entries += [(("copy", index), list(copy)) for copy in copies.get(index, ())]
        new = list(row)
        for k in range(3, len(row), 2):
            if (index, k) in redirected:
                new[k + 1] = redirected[(index, k)]
        entries.append((index, new))
    had_consumers = {(rows[p][0], rows[p][1]) for i in range(len(rows)) for p in producers(i)}
    while True:
        keys = {(row[0], row[1]) for _, row in entries}
        used = {(row[k], row[k + 1]) for _, row in entries for k in range(3, len(row), 2) if (row[k], row[k + 1]) in keys}
        dead = {position for position, (origin, row) in enumerate(entries)
                if isinstance(origin, int) and origin != 0
                and (row[0], row[1]) in had_consumers and (row[0], row[1]) not in used}
        if not dead:
            break
        entries = [entry for position, entry in enumerate(entries) if position not in dead]
    result = [row for _, row in entries]
    keys = {(row[0], row[1]) for row in result}
    assert len(keys) == len(result), "ambiguous scoped proof identity"
    for origin, row in entries:
        source = rows[origin if isinstance(origin, int) else origin[1]]
        for k in range(3, len(row), 2):
            if (source[k], source[k + 1]) in by_key:
                assert (row[k], row[k + 1]) in keys, "a localized citation names no row of the chapter"
    return result


def nested_order(rows, edges):
    """
    @brief Place each intact child subproof between its inputs and its users.

    @details Project each edge to immediate items at its lowest common scope.
    Topologically place ordinary rows and child blocks, preferring the existing
    reverse-stored order whenever legal. Expand recursively and store backwards.
    A child-block contraction cycle asserts instead of splitting a scope.

    @param rows Complete chapter rows with the main goal first.
    @param edges Actual local dependency pairs, including cross-scope edges.
    @return Verbatim rows in reverse expanded hierarchical order.
    @invariant Every row occurs once, every scope is contiguous, goal stays first.
    """
    assert rows and rows[0][1] == "main"
    paths, parents = {}, {"main": None}
    for row in rows:
        parts = row[1].split("_boundary_")
        assert parts[0] == "main", f"unknown scope root: {row[1]}"
        path = ["_boundary_".join(parts[:i]) for i in range(1, len(parts) + 1)]
        paths[row[1]] = path
        for a, b in zip(path, path[1:]):
            parents[b] = a
    graphs = {ns: {} for ns in parents}
    priority = {}
    for ns, parent in parents.items():
        if parent is not None:
            item = ("scope", ns)
            graphs[parent][item] = set()
            priority[item] = min(i for i, r in enumerate(rows) if ns in paths[r[1]])
    for i, row in enumerate(rows):
        item = ("row", i)
        graphs[row[1]][item] = set()
        priority[item] = i
    for a, b in edges:
        assert 0 <= a < len(rows) and 0 <= b < len(rows) and a != b
        pa, pb = paths[rows[a][1]], paths[rows[b][1]]
        common = 0
        while common < min(len(pa), len(pb)) and pa[common] == pb[common]:
            common += 1
        ns = pa[common - 1]
        x = ("row", a) if common == len(pa) else ("scope", pa[common])
        y = ("row", b) if common == len(pb) else ("scope", pb[common])
        assert x != y
        graphs[ns][y].add(x)
    graphs["main"][("row", 0)].update(
        item for item in graphs["main"] if item != ("row", 0)
    )
    orders = {}
    for ns, graph in graphs.items():
        outgoing = {item: set() for item in graph}
        for item, required in graph.items():
            for source in required:
                outgoing[source].add(item)
        pending = set(graph)
        reverse = []
        while pending:
            ready = [
                item for item in pending if not outgoing[item].intersection(pending)
            ]
            assert (
                ready
            ), f"cyclic nested subproof placement at {ns}: {sorted(pending, key=repr)}"
            item = min(ready, key=lambda x: (priority[x], repr(x)))
            reverse.append(item)
            pending.remove(item)
        orders[ns] = list(reversed(reverse))

    def expand(ns):
        """
        @brief Expand one scheduled scope into its original row indices.

        @details Child items recursively contribute their complete intervals;
        ordinary items contribute exactly one row of the owning scope.

        @param ns Exact namespace whose ordered items are expanded.
        @return Original row indices in dependency-first reader order.
        @invariant Every scheduled item contributes once to the expansion.
        """
        return [
            i
            for kind, value in orders[ns]
            for i in ([value] if kind == "row" else expand(value))
        ]

    order = expand("main")
    assert sorted(order) == list(range(len(rows))) and order[-1] == 0
    positions = {v: i for i, v in enumerate(order)}
    assert all(positions[a] < positions[b] for a, b in edges)
    result = [list(rows[i]) for i in reversed(order)]
    assert (
        Counter(map(tuple, result)) == Counter(map(tuple, rows))
        and result[0] == rows[0]
    )
    hierarchical_scope_items(result)
    return result


def hierarchical_scope_items(rows):
    """
    @brief Decode reverse storage into rows and nested cards at each scope.

    @details Each row item carries its reader index within its own scope;
    each scope item names one immediate child. Re-entering a closed scope
    asserts, so the HTML cannot hide a noncontiguous proof behind one card.

    @param rows Nonempty, reverse-stored hierarchical processed proof.
    @return Namespace-to-item lists in expanded reader order.
    @invariant Card expansion reproduces exactly the stored row sequence.
    """
    assert rows and rows[0][1] == "main"
    items, counts, closed, active = {"main": []}, {"main": 0}, set(), ["main"]
    for row in reversed(rows):
        parts = row[1].split("_boundary_")
        assert parts[0] == "main"
        path = ["_boundary_".join(parts[:i]) for i in range(1, len(parts) + 1)]
        common = 0
        while common < min(len(path), len(active)) and path[common] == active[common]:
            common += 1
        closed.update(active[common:])
        for ns in path[common:]:
            assert ns not in closed, f"noncontiguous subproof: {ns}"
            parent = "_boundary_".join(ns.split("_boundary_")[:-1])
            assert ns not in items
            items[parent].append(("scope", ns))
            items[ns], counts[ns] = [], 0
        active = path
        ns = row[1]
        items[ns].append(("row", counts[ns]))
        counts[ns] += 1
    assert sum(counts.values()) == len(rows)
    return items


def order_main_hierarchies(theorems, stacks, filename_groups, external_theorems):
    """
    @brief Finish main or incubator processing with an idempotent nested permutation.

    @details Mathematical compaction has already reached its fixed point.
    This final pass retains all inference rows and induction-section roles;
    all row contents and the book's theorem order remain unchanged.

    @param theorems Complete processed theorem registry.
    @param stacks Mapping of physical proof filenames to row lists.
    @param filename_groups Complete ordered theorem-to-file bundles.
    @param external_theorems Registered external theorem spellings.
    @return Mapping with supported proof rows hierarchically permuted.
    @invariant No proof step is added, removed or rewritten.
    """
    assert len(theorems) == len(filename_groups)
    from proof_processing import _FINALIZATION_CACHE
    from proof_reader import reader_plan, expanded_rows
    known = [r[0] for r in theorems] + list(external_theorems)
    known_keys = theorem_alpha_keys(known)
    fin_cache = _FINALIZATION_CACHE.get()
    result = dict(stacks)
    for theorem, names in zip(theorems, filename_groups):
        if is_reader_theorem(theorem[0]):
            for name in names:
                assert name in stacks, f"missing processed chapter {name}"
                rows = stacks[name]
                fin_key = None
                if fin_cache is not None and rows and all(
                    len(r) >= 3 and (len(r) - 3) % 2 == 0 for r in rows
                ):
                    rows_key = tuple(map(tuple, rows))
                    relevant_keys = frozenset(
                        _expr_info(r[j])[1]
                        for r in rows
                        for j in range(3, len(r), 2)
                        if _expr_info(r[j])[1] in known_keys
                    )
                    fin_key = ("hierarchy", rows_key, relevant_keys)
                    cached_rows = fin_cache.get(fin_key)
                    if cached_rows is not None:
                        result[name] = [list(r) for r in cached_rows]
                        continue
                edges = resolved_dependencies(rows, known, known_keys)
                plan = reader_plan(rows, edges)
                ordered_rows = [list(rows[i]) for i in reversed(expanded_rows(plan))]
                hierarchical_scope_items(ordered_rows)
                if fin_key is not None:
                    fin_cache[fin_key] = tuple(map(tuple, ordered_rows))
                result[name] = ordered_rows
    return result
