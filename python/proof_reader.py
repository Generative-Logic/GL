# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Reader-only operation blocks over the complete, checked proof graph."""
import heapq
from collections import defaultdict
from functools import lru_cache
from common_proof_view import anchor_given
from proof_export.citation_policy import is_reflexive_equality_text
from proof_export.graph import parse_scoped_expression
from proof_export.mpl import Atom, Conjunction, Implication, Negation

DISINTEGRATION_TAGS = frozenset({"expansion", "disintegration"})
INTEGRATION_PREFIX = "reformulation for integration"
BOUNDARY_TAGS = frozenset(
    {
        "task formulation",
        "recursion",
        "premise element",
        "or disintegration",
        "or branch assumption",
        "zoom in",
        "theorem",
        "externally provided theorem",
        "anchor handling",
    }
)
# The tag of the induction hypothesis and of the successor premise in an
# induction step; an implication applying a row of this tag fires the hypothesis.
HYPOTHESIS_TAG = "recursion"
# Rows stating an assumption of a scope: their free names are given in that
# scope, never values the induction hypothesis is applied to.
ASSUMPTION_TAGS = frozenset(
    {
        "task formulation",
        "recursion",
        "premise element",
        "or disintegration",
        "or branch assumption",
        "anchor handling",
    }
)
# Rows a chapter states as given at main: the theorem's premises (the anchor
# first), the negated conclusion of a proof by contradiction and the induction
# assumptions. The reader meets them before any derivation.
GIVEN_TAGS = frozenset({"task formulation", HYPOTHESIS_TAG})


def row_node(index):
    """
    @brief Construct one formal row leaf.

    @details Row indices address the unchanged input graph, including imports.

    @param index Index of the formal row.
    @return Leaf record with exactly one member.
    """
    return {"kind": "row", "members": frozenset({index}), "index": index}


def block_node(kind, children, **metadata):
    """
    @brief Construct a block without replacing any formal proof row.

    @details Children must be disjoint and collectively own the block's rows.
    Metadata supplies the scope, original source or goal shown in its header.

    @param kind Semantic block kind.
    @param children Nonempty sequence of row or block records.
    @param metadata Header information independent of proof inference.
    @return Block containing every child row exactly once.
    @invariant Reader headers never enter the formal row collection.
    """
    assert children, "empty reader block"
    members = frozenset(i for child in children for i in child["members"])
    assert len(members) == sum(len(child["members"]) for child in children)
    return {"kind": kind, "children": list(children), "members": members, **metadata}


def expanded_rows(node):
    """
    @brief Expand a reader tree to the original formal row indices.

    @details Expansion retains imports and all nested proof scopes.

    @param node Root, block or row record.
    @return Indices in reader order.
    """
    if node["kind"] == "row":
        return [node["index"]]
    return [i for child in node["children"] for i in expanded_rows(child)]


def repeated_rows(rows, order, read, read_application=None, achieved=frozenset()):
    """
    @brief Find the rows whose common notation repeats a row shown before them.

    @details Two rows mean the same to the reader when their expressions read
    identically in common notation, for example a numbered compiled name and its
    unfolding, or a fact restated in a nested scope. A row repeats when an earlier
    row in reader order, in its own scope or an enclosing one, reads the same; the
    reader shows only that earlier row, and every citation of the repeat names it.
    Imports (`theorem` rows) are never shown, and an integration target
    (`_integration_goal`) is a goal, not an established fact, so neither repeats
    nor is repeated. A row that reaches a goal (@p achieved) concludes its scope
    and is always shown: it neither repeats nor is repeated. It can read like an
    earlier row when it is the equality rewrite of that row into the goal's
    spelling and the rewritten argument is one common notation does not show,
    such as the zero slot of an anchor argument list in an induction base case.

    @param rows Complete processed proof section.
    @param order Every row index once, in reader order (`expanded_rows`).
    @param read Common-notation reading of one expression.
    @param read_application Optional reading of an entire implication row, whose
           result can use the algebraic form of its applied rule.
    @param achieved Indices of the rows that reach a goal of the section.
    @return Mapping from each repeating row index to the index of the earlier row
            shown in its place.
    @invariant A mapped-to row repeats nothing, precedes its repeat in reader order
               and lies in the repeat's scope or an enclosing one; no achieved row
               is a key or a value of the mapping.
    """
    assert sorted(order) == list(range(len(rows))), "reader order must hold every row once"
    assert set(achieved) <= set(order), "an achieved row is a row of the section"
    shown = defaultdict(list)
    repeats = {}
    for index in order:
        row = rows[index]
        if row[2] == "theorem" or row[0].endswith("_integration_goal") or index in achieved:
            continue
        reading = (read_application(row) if read_application is not None and row[2] == "implication"
                   else read(row[0]))
        earlier = next(
            (
                first
                for first in shown[reading]
                if row[1] == rows[first][1]
                or row[1].startswith(rows[first][1] + "_boundary_")
            ),
            None,
        )
        if earlier is None:
            shown[reading].append(index)
        else:
            repeats[index] = earlier
    return repeats


def displayed(node, rows, repeats):
    """
    @brief Whether a reader node shows at least one formal row.

    @details Imports (`theorem` rows) are cited, never shown, and a repeat
    (`repeated_rows`) is shown through the earlier row it repeats. A block all of
    whose rows are of these kinds shows nothing and is not drawn.

    @param node Root, block or row record of a reader plan.
    @param rows Complete processed proof section.
    @param repeats Mapping from repeating row indices to the rows shown in their
           place (`repeated_rows`).
    @return True when some member row is shown.
    """
    return any(rows[i][2] != "theorem" and i not in repeats for i in node["members"])


def unit_requirements(nodes, edges, terminal=None, first=()):
    """
    @brief List, for every reader unit of one schedule, the units it must follow.

    @details Formal producer-to-consumer edges are projected onto the units
    holding their rows; an edge inside one unit adds nothing. The unit holding
    the terminal row follows every other unit. The units named in `first`
    open the schedule in their given order: each follows the opening units
    before it, and every other unit follows the last opening unit. This is the
    one graph that `schedule_nodes` orders and `contracts_acyclically` tests.

    @param nodes Disjoint row or block units.
    @param edges Formal producer-to-consumer row-index pairs.
    @param terminal Optional formal goal row that must be last in the expansion.
    @param first Units of `nodes` that open the schedule, in this order.
    @return Mapping from each unit's index in `nodes` to the set of unit indices
            it must follow.
    @invariant Units are disjoint (asserted); a unit opens the schedule at most
               once and depends only on opening units listed before it (asserted).
    @see schedule_nodes, contracts_acyclically
    """
    owner = {row: j for j, node in enumerate(nodes) for row in node["members"]}
    assert len(owner) == sum(len(n["members"]) for n in nodes)
    required = {j: set() for j in range(len(nodes))}
    for a, b in edges:
        if a in owner and b in owner and owner[a] != owner[b]:
            required[owner[b]].add(owner[a])
    if terminal in owner:
        required[owner[terminal]].update(j for j in required if j != owner[terminal])
    opening = [next(j for j, node in enumerate(nodes) if node is unit) for unit in first]
    assert len(set(opening)) == len(opening), "a unit opens the schedule twice"
    for k, j in enumerate(opening):
        assert required[j] <= set(opening[:k]), "an opening unit depends on a later unit"
        required[j].update(opening[:k])
    for j in required:
        if j not in opening and opening:
            required[j].add(opening[-1])
    return required


def contracts_acyclically(nodes, edges, terminal=None, first=()):
    """
    @brief Decide whether reader units can be ordered with every dependency before its use.

    @details Builds the units' graph exactly as `schedule_nodes` does
    (`unit_requirements`) and removes units without remaining prerequisites
    until none is left (true) or every remaining unit waits for another one
    (false, a cycle). `schedule_nodes` asks this of the contraction that puts a
    scope's OR cards into one cohort: the cohort stays consecutive only when
    this holds. Both answers are defined results, not failures.

    @param nodes Disjoint row or block units, a cohort among them.
    @param edges Formal producer-to-consumer row-index pairs.
    @param terminal Optional formal goal row that must be last in the expansion.
    @param first Units of `nodes` that open the schedule, in this order.
    @return True when the units' graph has no cycle.
    @invariant The graph is `unit_requirements`'s; its assertions apply.
    @see schedule_nodes, unit_requirements
    """
    required = unit_requirements(nodes, edges, terminal, first)
    following = {j: set() for j in required}
    for j, sources in required.items():
        for source in sources:
            following[source].add(j)
    counts = {j: len(sources) for j, sources in required.items()}
    ready = [j for j, count in counts.items() if count == 0]
    scheduled = 0
    while ready:
        chosen = ready.pop()
        scheduled += 1
        for consumer in following[chosen]:
            counts[consumer] -= 1
            if counts[consumer] == 0:
                ready.append(consumer)
    return scheduled == len(nodes)


def schedule_nodes(nodes, edges, terminal=None, group_or=True, first=()):
    """
    @brief Schedule whole reader units with all dependencies before consumers.

    @details Project formal edges onto units (`unit_requirements`). A scope's
    OR cards form one consecutive scheduling cohort, without adding a counted
    wrapper header, when that contraction leaves the units acyclic
    (`contracts_acyclically`). When a card needs another card's result through
    a unit of the scope outside the cards, as two interleaved case analyses do
    (a refuted case's receipt reduces its OR, and a case of the other OR uses
    the reduced OR), every card is a unit of its own, still one intact scope,
    placed after its prerequisites (D-820).
    Stable input order breaks ties; OR cards additionally use namespace order.
    The units named in `first` open the schedule in their given order, before
    every other unit; each of them may depend only on units listed before it.

    @param nodes Disjoint row or block units.
    @param edges Formal producer-to-consumer row-index pairs.
    @param terminal Optional formal goal that must be last in the expansion.
    @param group_or Whether sibling OR cards try to form a consecutive cohort.
    @param first Units of `nodes` that open the schedule, in this order.
    @return Dependency-first units with no introduced proof rows.
    @invariant A cycle among the units scheduled asserts rather than hiding a
               forward use; so does a unit in `first` that depends on a unit after it.
    """
    if not nodes:
        return []
    or_nodes = [n for n in nodes if n["kind"] in ("orint", "ordis")]
    if group_or and len(or_nodes) > 1:
        other = [n for n in nodes if n["kind"] not in ("orint", "ordis")]
        cohort = block_node("cohort", schedule_nodes(or_nodes, edges, group_or=False))
        if contracts_acyclically(other + [cohort], edges, terminal, first):
            ordered = schedule_nodes(other + [cohort], edges, terminal, False, first)
            return [
                part
                for node in ordered
                for part in (node["children"] if node["kind"] == "cohort" else [node])
            ]
    required = unit_requirements(nodes, edges, terminal, first)
    following = {j: set() for j in required}
    for j, sources in required.items():
        for source in sources:
            following[source].add(j)
    pending = set(required)
    counts = {j: len(sources) for j, sources in required.items()}
    priority = {j: (-max(node["members"]), node.get("namespace", ""), j)
                for j, node in enumerate(nodes)}
    ready = [priority[j] for j, count in counts.items() if count == 0]
    heapq.heapify(ready)
    result = []
    while pending:
        assert (
            ready
        ), f"cyclic reader block contraction: {[nodes[j]['kind'] for j in pending]}"
        chosen = heapq.heappop(ready)[2]
        result.append(nodes[chosen])
        pending.remove(chosen)
        for consumer in following[chosen]:
            counts[consumer] -= 1
            if counts[consumer] == 0:
                heapq.heappush(ready, priority[consumer])
    return result


@lru_cache(maxsize=65536)
def free_names(expression):
    """
    @brief Collect the free argument names of one processed expression.

    @details An argument is free when no enclosing implication binds it;
    predicate names are not arguments. An integration-goal template spelling
    is read without its proof-scope suffix. The walk keeps its own frame stack.

    @param expression Processed proof-graph expression spelling.
    @return Immutable set of the free argument names.
    @invariant Pure: the result depends on the spelling only.
    """
    names = set()
    pending = [(parse_scoped_expression(expression).expression, frozenset())]
    while pending:
        node, bound = pending.pop()
        if isinstance(node, Atom):
            names.update(name for name in node.arguments if name not in bound)
        elif isinstance(node, Conjunction):
            pending.extend((part, bound) for part in node.parts)
        elif isinstance(node, Implication):
            inner = bound | frozenset(node.bound_variables)
            pending.extend(((node.premise, inner), (node.conclusion, inner)))
        else:
            assert isinstance(node, Negation)
            pending.append((node.inner, bound))
    return frozenset(names)


def reachable(start, adjacency):
    """
    @brief Collect everything reachable from a start set along an adjacency.

    @details The start elements belong to the result. The walk keeps its own
    stack, so long proof chains need no recursion.

    @param start Iterable of start elements.
    @param adjacency Mapping from an element to the elements it leads to.
    @return Set of the start elements and every element reachable from them.
    """
    seen, pending = set(), list(start)
    while pending:
        element = pending.pop()
        if element in seen:
            continue
        seen.add(element)
        pending.extend(adjacency[element])
    return seen


def hypothesis_firings(rows, incoming, outgoing, by_key=None):
    """
    @brief Find each firing of the induction hypothesis and the steps leading to it.

    @details A firing is an implication row whose applied rule, its first
    citation, is a `recursion` row: the induction hypothesis. Its instance
    values are the free names of its premises and conclusion that neither the
    hypothesis nor an assumption on its scope path (the scope itself or an
    enclosing one) contains: the values the hypothesis is applied to. A
    non-boundary row introduces an instance value when the value is free in
    it and in none of the rows it cites. The path rows are the firing and every
    row on a dependency path from an introducing row to the firing; a firing
    without instance values has the firing as its only path row.

    @param rows Complete processed chapter.
    @param incoming Row index to the set of the row indices it cites.
    @param outgoing Row index to the set of the row indices citing it.
    @param by_key Optional prebuilt `(expression, namespace) -> row index` map.
    @return Firing row index to the pair (path rows, every row the firing
            depends on, the firing included), both frozen sets.
    @invariant Every path row is the firing or a row the firing depends on.
    @see reader_plan
    """
    if not any(row[2] == HYPOTHESIS_TAG for row in rows):
        return {}
    if by_key is None:
        by_key = {(row[0], row[1]): i for i, row in enumerate(rows)}
    firings = {}
    for firing, row in enumerate(rows):
        if row[2] != "implication" or len(row) < 5:
            continue
        rule = by_key.get((row[3], row[4]))
        if rule is None or rows[rule][2] != HYPOTHESIS_TAG:
            continue
        scope = row[1]
        given = set(free_names(rows[rule][0]))
        for other in rows:
            if other[2] in ASSUMPTION_TAGS and (
                scope == other[1] or scope.startswith(other[1] + "_boundary_")
            ):
                given |= free_names(other[0])
        values = set(free_names(row[0])).union(
            *(free_names(row[j]) for j in range(5, len(row), 2))
        ) - given
        ancestors = reachable([firing], incoming)
        introductions = [
            i
            for i in ancestors
            if rows[i][2] not in BOUNDARY_TAGS
            and (free_names(rows[i][0]) & values).difference(
                *(free_names(rows[d][0]) for d in incoming[i])
            )
        ]
        path = (reachable(introductions, outgoing) & ancestors) | {firing}
        firings[firing] = (frozenset(path), frozenset(ancestors))
    return firings


def integration_application(rows, goal, by_key, incoming):
    """
    @brief Decide whether a row applies a recorded construction rule.

    @details The row must be an implication whose applied rule, followed back
    through expansion, grouping and compilation rows, reaches an integration
    reformulation. Compiled carriers followed by an ordinary expansion count.

    @param rows Complete processed chapter.
    @param goal Index of the candidate row.
    @param by_key Exact (expression, namespace) to row index map of the chapter.
    @param incoming Row index to the set of the row indices it cites.
    @return Whether the row is the goal of an integration block.
    """
    row = rows[goal]
    if row[2] != "implication" or len(row) < 5:
        return False
    rule = by_key.get((row[3], row[4]))
    if rule is None:
        return False
    templates, todo = set(), [rule]
    while todo:
        index = todo.pop()
        if index in templates:
            continue
        tag = rows[index][2]
        if (
            tag.startswith(INTEGRATION_PREFIX)
            or tag in ("expansion for integration", "expansion")
            or tag in ("implication grouping", "compilation")
        ):
            templates.add(index)
            todo.extend(incoming[index])
    return any(rows[i][2].startswith(INTEGRATION_PREFIX) for i in templates)


def producers_first(operations, rows, incoming):
    """
    @brief Order operation rows so that every producer precedes its consumers.

    @details An operation precedes another when the other depends on it,
    directly or through other rows. Independent operations follow their
    (namespace, expression) spelling, never their row position, so processing
    and the HTML, which see the same rows in different positions, group alike.
    The spelling must be the same too: processing arranges the named rows last
    (`process_proof_graphs.create_processed_proof_graph`), since book naming
    can reorder two spellings.

    @param operations Row indices of integration applications and firings.
    @param rows Complete processed chapter.
    @param incoming Row index to the set of the row indices it cites.
    @return The operations in one dependency-respecting, content-defined order.
    @invariant A dependency cycle among operations asserts.
    """
    if len(operations) <= 1:
        return list(operations)
    pending = set(operations)
    before = {
        op: reachable(incoming[op], incoming) & pending for op in operations
    }
    order = []
    while pending:
        ready = [op for op in pending if not before[op] & pending]
        assert ready, "cyclic operation dependencies"
        chosen = min(ready, key=lambda op: (rows[op][1], rows[op][0]))
        order.append(chosen)
        pending.remove(chosen)
    return order


def private_support(nodes, selected, rows, outgoing, served=frozenset()):
    """
    @brief Grow a selection of reader units by the units serving only it.

    @details A unit joins when every row citing one of its rows lies in the
    selection or among the extra served rows, and at least one such citing
    row exists. Boundary rows (assumptions, the hypothesis, imports, scope
    inheritance) never join, nor does the disintegration of the chapter's
    anchor, which opens the proof. Repeated to a fixed point.

    @param nodes Disjoint reader units of one scope.
    @param selected Indices into nodes already selected.
    @param rows Complete processed chapter.
    @param outgoing Row index to the set of the row indices citing it.
    @param served Further rows, outside the units, whose use counts as serving
           the selection.
    @return The grown set of unit indices.
    """
    selected = set(selected)
    changed = True
    while changed:
        changed = False
        members = {i for j in selected for i in nodes[j]["members"]} | served
        for j, node in enumerate(nodes):
            if j in selected or node.get("axioms"):
                continue
            if node["kind"] == "row" and rows[node["index"]][2] in BOUNDARY_TAGS:
                continue
            consumers = set().union(*(outgoing[i] for i in node["members"]))
            consumers -= node["members"]
            if consumers and consumers <= members:
                selected.add(j)
                changed = True
    return selected


def firing_part(nodes, firing, path, ancestors, rows, outgoing):
    """
    @brief Select the units of one scope that belong to a firing of the hypothesis.

    @details The firing is either a row of this scope or lies in one child
    card (its endpoint here). The selection starts with the units holding a
    path row (boundary rows and the anchor's disintegration excepted) and the
    firing row itself, then alternates
    two closures to a fixed point: units lying between selected units, so the
    block stays contiguous, and units whose results serve only the selection;
    inside the endpoint card, rows the firing depends on count as served.

    @param nodes Disjoint reader units of one scope.
    @param firing Row index of the firing.
    @param path Path rows of the firing (`hypothesis_firings`).
    @param ancestors Every row the firing depends on, the firing included.
    @param rows Complete processed chapter.
    @param outgoing Row index to the set of the row indices citing it.
    @return Indices into nodes of the selected units; empty when this scope
            holds no step leading to the firing.
    @invariant The endpoint card is never selected.
    """
    owner = {i: j for j, node in enumerate(nodes) for i in node["members"]}
    endpoint = owner[firing]
    fired_here = nodes[endpoint]["kind"] == "row"
    following, preceding = defaultdict(set), defaultdict(set)
    for j, node in enumerate(nodes):
        for i in node["members"]:
            for consumer in outgoing[i]:
                if consumer in owner and owner[consumer] != j:
                    following[j].add(owner[consumer])
                    preceding[owner[consumer]].add(j)
    selected = {
        j
        for j, node in enumerate(nodes)
        if j != endpoint
        and node["members"] & path
        and not node.get("axioms")
        and not (node["kind"] == "row" and rows[node["index"]][2] in BOUNDARY_TAGS)
    }
    if fired_here:
        selected.add(endpoint)
    served = frozenset() if fired_here else nodes[endpoint]["members"] & ancestors
    while True:
        size = len(selected)
        selected |= reachable(selected, following) & reachable(selected, preceding)
        selected = private_support(nodes, selected, rows, outgoing, served)
        if len(selected) == size:
            break
    assert fired_here or endpoint not in selected, "a firing block holds its own case"
    return selected


def firing_premises(rows, firing, by_key):
    """
    @brief List the premises a firing of the induction hypothesis cites, in order.

    @details A firing is an implication row: its first citation is the applied
    hypothesis, the following ones are its premises in the order of the rule.
    The numbering of the premises in reader headers follows this order.

    @param rows Complete processed chapter.
    @param firing Row index of the firing.
    @param by_key Scoped proof identity to row index.
    @return Row indices in citation order. A reflexivity axiom without a row carries its scoped expression pair.
    @invariant Every other premise resolves to a chapter row.
    """
    row = rows[firing]
    premises = []
    for j in range(5, len(row), 2):
        key = (row[j], row[j + 1])
        if key in by_key:
            premises.append(by_key[key])
        else:
            assert is_reflexive_equality_text(key[0]), f"a premise of a hypothesis firing is no row of the chapter: {key}"
            premises.append(key)
    return premises


def prepared_parts(rows, firing, members, by_key, incoming, outgoing):
    """
    @brief Name the parts of a hypothesis firing that one preparation block prepares.

    @details A preparation block holds steps leading to a firing of the
    induction hypothesis, in its own scope or an enclosing one. Each premise of the firing,
    in the order the firing cites it (`firing_premises`), is either finished
    inside the block, or only started there: completed outside the block from
    facts the block hands on, rows of the block cited by a row outside the
    block on which the premise rests, the premise itself included. A row may
    serve several premises, and a finished premise may serve another one. The
    result reads the recorded citations only and adds no inference.

    @param rows Complete processed chapter.
    @param firing Row index of the firing.
    @param members Row indices of the preparation block.
    @param by_key Scoped proof identity to row index.
    @param incoming Row index to the set of the row indices it cites.
    @param outgoing Row index to the set of the row indices citing it.
    @return Dictionary with `premises` (the firing's premise rows in citation
            order), `established` (those finished inside the block, in the same
            order) and `contributions` (pairs of a premise started in the block
            and completed outside it, and the facts the block hands on to it,
            each a pair of a block row and the sorted tuple of the rows outside
            the block citing it toward that premise), in premise order, facts by
            descending row index.
    """
    premises = firing_premises(rows, firing, by_key)
    established = [premise for premise in premises if premise in members]
    contributions = []
    for premise in premises:
        if isinstance(premise, tuple) or premise in members:
            continue
        rests_on = reachable([premise], incoming)
        facts = []
        for member in sorted(members, reverse=True):
            users = tuple(sorted(
                user for user in outgoing[member] if user not in members and user in rests_on))
            if users:
                facts.append((member, users))
        if facts:
            contributions.append((premise, facts))
    return {"premises": premises, "established": established, "contributions": contributions}


def disintegration_chain_source(rows, index, by_key):
    """
    @brief Follow a transparent disintegration chain back to the statement it unfolds.

    @details A chain row is an `expansion` or `disintegration` row citing
    exactly one row. From such a row, the citation is followed through further
    chain rows of the same scope; the first cited statement that is no chain
    row of that scope is the chain's source, the statement a disintegration
    block names after From.

    @param rows Complete processed chapter.
    @param index Index of a chain row.
    @param by_key Scoped proof identity (expression, namespace) to row index.
    @return The source's (expression, namespace) pair; it need not be a row of
            the chapter (an imported statement).
    @invariant A row that is no chain row, or a cyclic chain, asserts.
    """
    row = rows[index]
    assert row[2] in DISINTEGRATION_TAGS and len(row) == 5, "not a disintegration chain row"
    source = (row[3], row[4])
    seen = {index}
    while source in by_key:
        parent = by_key[source]
        assert parent not in seen, "cyclic disintegration chain"
        seen.add(parent)
        previous = rows[parent]
        if previous[1] != row[1] or previous[2] not in DISINTEGRATION_TAGS or len(previous) != 5:
            break
        source = (previous[3], previous[4])
    return source


def given_units(nodes, rows, anchor):
    """
    @brief The reader units a chapter's main scope opens with, in reading order.

    @details The given anchor row comes first, directly followed by its
    disintegration block, the axioms the proof uses. The other given rows
    (`GIVEN_TAGS`: the theorem's premises, the negated conclusion of a proof by
    contradiction, the induction assumptions) follow in their stored order,
    the reading order processing gave them (descending row index): premises
    in the theorem's order, induction assumptions, the negated conclusion.
    The chapter goal (row 0) stays last even when it is a given row.

    @param nodes Disjoint reader units of the main scope.
    @param rows Complete processed chapter.
    @param anchor Index of the given anchor row (`anchor_given`), or None.
    @return Units of `nodes` in opening order.
    @invariant Every returned unit depends on no unit outside the returned ones.
    """
    units = [n for n in nodes if n["kind"] == "row" and n["index"] == anchor]
    units += [n for n in nodes if n.get("axioms")]
    units += sorted(
        (n for n in nodes
         if n["kind"] == "row" and n["index"] not in (anchor, 0) and rows[n["index"]][1] == "main"
         and rows[n["index"]][2] in GIVEN_TAGS),
        key=lambda n: -n["index"],
    )
    return units


def reader_plan(rows, edges):
    """
    @brief Build nested scope, integration, disintegration and firing reader blocks.

    @details Disintegration groups the transparent expansion chain of a single
    source. Integration groups a recorded construction application with its
    private support, including complete child scopes. A firing of the induction
    hypothesis groups the steps from the introduction of the values the
    hypothesis is applied to up to the firing (`hypothesis_firings`,
    `firing_part`); in an enclosing scope the steps leading to it form a
    preparation block (kind `preparation`) recording which premises of the
    firing it finishes and which it only starts (`prepared_parts`). The firing
    block nests its own preceding steps in a preparation too, followed by the
    firing row; this wrapper preserves the scheduled row order. Integration
    and firing blocks of one scope form in one
    producer-first pass, so either nests inside the other where it serves it.
    Shared premises stay outside. Every outgoing product and each scope goal is
    recorded for headers.

    @param rows Complete reverse-stored processed chapter, main goal first.
    @param edges Resolved local proof dependencies from the shared citation policy.
    @return Root tree with exactly the original rows, in dependency-first order.
    @invariant No scope is split, no row is dropped, and no header is an inference.
    """
    assert rows and rows[0][1] == "main"
    assert all(0 <= a < len(rows) and 0 <= b < len(rows) and a != b for a, b in edges)
    by_key = {(r[0], r[1]): i for i, r in enumerate(rows)}
    assert len(by_key) == len(rows), "ambiguous scoped proof identity"
    incoming, outgoing = defaultdict(set), defaultdict(set)
    for a, b in edges:
        incoming[b].add(a)
        outgoing[a].add(b)
    firings = hypothesis_firings(rows, incoming, outgoing, by_key=by_key)
    scopes = {"main": []}
    parents = {}
    for i, row in enumerate(rows):
        path = row[1].split("_boundary_")
        assert path[0] == "main"
        for length in range(2, len(path) + 1):
            child = "_boundary_".join(path[:length])
            parents[child] = "_boundary_".join(path[: length - 1])
            scopes.setdefault(child, [])
        scopes[row[1]].append(i)
    chain_sources = {}

    def _chain_source(idx):
        res = chain_sources.get(idx)
        if res is None:
            res = disintegration_chain_source(rows, idx, by_key)
            chain_sources[idx] = res
        return res

    integration_cache = {}
    built = {}
    for namespace in sorted(scopes, key=lambda s: (-s.count("_boundary_"), s)):
        nodes = [row_node(i) for i in scopes[namespace]]
        nodes += [
            built[child] for child, parent in parents.items() if parent == namespace
        ]
        chains = defaultdict(set)
        for i in scopes[namespace]:
            row = rows[i]
            if row[2] not in DISINTEGRATION_TAGS or len(row) != 5:
                continue
            chains[_chain_source(i)].add(i)
        anchor = anchor_given(rows, scopes[namespace]) if namespace == "main" else None
        for source, members in sorted(chains.items()):
            if not any(rows[i][2] == "disintegration" for i in members):
                continue
            children = [n for n in nodes if n["members"] <= members]
            assert frozenset(i for n in children for i in n["members"]) == members
            exports = sorted(
                (
                    i
                    for i in members
                    if not outgoing[i] <= members or i == min(scopes[namespace])
                ),
                reverse=True,
            )
            # The anchor's disintegration is the axioms the proof uses, unless
            # it proves the chapter goal itself (then it closes the proof).
            axioms = ({"axioms": True} if anchor is not None and by_key.get(source) == anchor and 0 not in members
                      else {})
            block = block_node(
                "disintegration",
                schedule_nodes(children, edges, 0 if 0 in members else None),
                source=source,
                outputs=exports,
                namespace=namespace,
                **axioms,
            )
            nodes = [n for n in nodes if n["members"].isdisjoint(members)] + [block]
        operations = []
        for i in scopes[namespace]:
            if i in firings:
                operations.append(i)
                continue
            row = rows[i]
            if row[2] != "implication" or len(row) < 5:
                continue
            rule = by_key.get((row[3], row[4]))
            if rule is None:
                continue
            is_integ = integration_cache.get(rule)
            if is_integ is None:
                is_integ = integration_application(rows, i, by_key, incoming)
                integration_cache[rule] = is_integ
            if is_integ:
                operations.append(i)
        for goal in producers_first(operations, rows, incoming):
            owner = {i: j for j, n in enumerate(nodes) for i in n["members"]}
            assert nodes[owner[goal]]["kind"] == "row", "an operation is grouped before its users"
            if goal in firings:
                path, ancestors = firings[goal]
                selected = firing_part(nodes, goal, path, ancestors, rows, outgoing)
                kind, metadata = "firing", {"firing": goal}
            else:
                selected = private_support(nodes, {owner[goal]}, rows, outgoing)
                kind, metadata = "integration", {}
            children = [n for j, n in enumerate(nodes) if j in selected]
            ordered_children = schedule_nodes(children, edges, goal)
            if kind == "firing" and len(ordered_children) > 1:
                assert ordered_children[-1]["kind"] == "row" and ordered_children[-1]["index"] == goal
                preparation_children = ordered_children[:-1]
                members = frozenset(i for child in preparation_children for i in child["members"])
                parts = prepared_parts(rows, goal, members, by_key, incoming, outgoing)
                preparation = block_node(
                    "preparation", preparation_children, firing=goal,
                    outputs=sorted(parts["established"], reverse=True),
                    namespace=namespace, parts=parts,
                )
                ordered_children = [preparation, ordered_children[-1]]
            block = block_node(
                kind,
                ordered_children,
                goal=goal,
                outputs=[goal],
                namespace=namespace,
                **metadata,
            )
            nodes = [n for j, n in enumerate(nodes) if j not in selected] + [block]
        deeper = [f for f in firings if rows[f][1].startswith(namespace + "_boundary_")]
        for firing in producers_first(deeper, rows, incoming):
            path, ancestors = firings[firing]
            selected = firing_part(nodes, firing, path, ancestors, rows, outgoing)
            if not selected:
                continue
            children = [n for j, n in enumerate(nodes) if j in selected]
            members = frozenset(i for child in children for i in child["members"])
            parts = prepared_parts(rows, firing, members, by_key, incoming, outgoing)
            block = block_node(
                "preparation",
                schedule_nodes(children, edges),
                firing=firing,
                outputs=sorted(parts["established"], reverse=True),
                namespace=namespace,
                parts=parts,
            )
            nodes = [n for j, n in enumerate(nodes) if j not in selected] + [block]
        terminal = 0 if namespace == "main" else None
        first = given_units(nodes, rows, anchor) if namespace == "main" else ()
        ordered = schedule_nodes(nodes, edges, terminal, first=first)
        payload = namespace.rsplit("_boundary_", 1)[-1]
        kind = (
            "root"
            if namespace == "main"
            else (
                "orint"
                if payload.startswith("orint_")
                else "ordis" if payload.startswith("ordis_") else "subproof"
            )
        )
        own_goal = min(scopes[namespace]) if scopes[namespace] else None
        built[namespace] = block_node(kind, ordered, namespace=namespace, goal=own_goal)
    root = built["main"]
    order = expanded_rows(root)
    assert sorted(order) == list(range(len(rows))), "reader row coverage changed"
    positions = {i: j for j, i in enumerate(order)}
    assert all(
        positions[a] < positions[b] for a, b in edges
    ), "reader forward dependency"
    assert order[-1] == 0, "reader main goal must close the proof"
    return root


def reader_metrics(root, rows, repeats):
    """
    @brief Count visible main rows and all formal steps independently.

    @details A top-level closed semantic block counts once. Imports and repeats
    (`repeated_rows`) stay part of the formal count but are not displayed; a
    block showing no row is neither drawn nor counted. Nested blocks are counted
    by kind as diagnostics, never as additional top-level rows.

    @param root Complete reader plan.
    @param rows Original formal proof rows.
    @param repeats Mapping from repeating row indices to the rows shown in their
           place (`repeated_rows`).
    @return Counts suitable for summing across all parts of a reader chapter.
    """
    counts = defaultdict(int)
    pending = [root]
    while pending:
        node = pending.pop()
        if node["kind"] != "row" and displayed(node, rows, repeats):
            counts[node["kind"]] += 1
            pending.extend(node["children"])
    main_rows = sum(displayed(n, rows, repeats) for n in root["children"])
    return {"main_rows": main_rows, "proof_steps": len(rows), "blocks": dict(counts)}
