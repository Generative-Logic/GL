# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A narrow, capture-safe positive definition-and-conjunction projection rule."""
from collections import deque
from .mpl import Atom, Conjunction, Implication, Negation, iter_atoms, parse_mpl


def projection_alpha_equal(left, right):
    """
    @brief Compare formulas by lexical binders while keeping free tokens exact.

    @details Bound references carry tagged lexical identities, never printable
    variable names. A free token cannot collide with a normalized binder name.

    @param left First expression tree.
    @param right Second expression tree.
    @return Whether the trees differ only in bound-variable spelling.
    """

    def visit(a, b, left_bound, right_bound, depth):
        """
        @brief Compare one pair of nodes under their lexical binder environments.
        @details Each implication extends copied environments for its own scope.
        @param a Left node.
        @param b Right node.
        @param left_bound Left bound-token identities.
        @param right_bound Right bound-token identities.
        @param depth Lexical nesting depth.
        @return Exact structural and binding agreement.
        """
        if type(a) is not type(b):
            return False
        if isinstance(a, Atom):
            return (
                a.head == b.head
                and len(a.arguments) == len(b.arguments)
                and all(
                    left_bound.get(x, ("free", x)) == right_bound.get(y, ("free", y))
                    for x, y in zip(a.arguments, b.arguments)
                )
            )
        if isinstance(a, Conjunction):
            return len(a.parts) == len(b.parts) and all(
                visit(x, y, left_bound, right_bound, depth)
                for x, y in zip(a.parts, b.parts)
            )
        if isinstance(a, Negation):
            return visit(a.inner, b.inner, left_bound, right_bound, depth)
        assert isinstance(a, Implication)
        if len(a.bound_variables) != len(b.bound_variables):
            return False
        assert len(set(a.bound_variables)) == len(a.bound_variables)
        assert len(set(b.bound_variables)) == len(b.bound_variables)
        next_left, next_right = dict(left_bound), dict(right_bound)
        for index, (x, y) in enumerate(zip(a.bound_variables, b.bound_variables)):
            next_left[x] = next_right[y] = ("bound", depth, index)
        return visit(a.premise, b.premise, next_left, next_right, depth + 1) and visit(
            a.conclusion, b.conclusion, next_left, next_right, depth + 1
        )

    return visit(left, right, {}, {}, 0)


def instantiate_projection_part(expression, parameters):
    """
    @brief Instantiate a definition constituent without capturing a free argument.

    @details Freshen every local binder before replacing free formal parameters.
    Binder shadowing remains lexical. Free tokens outside the formal signature
    are invalid for a positive conjunction definition and assert.

    @param expression Constituent in formal definition vocabulary.
    @param parameters Formal-to-actual argument mapping.
    @return Capture-free instantiated expression.
    """
    occupied = {
        argument for atom in iter_atoms(expression) for argument in atom.arguments
    }
    occupied.update(parameters)
    occupied.update(parameters.values())
    next_index = 0

    def visit(node, bound):
        """
        @brief Instantiate one lexical expression node.
        @details A copied binder map separates local names from formal ports.
        @param node Current expression tree.
        @param bound Original-to-fresh bound-name mapping.
        @return Rebuilt instantiated node.
        """
        nonlocal next_index
        if isinstance(node, Atom):
            assert all(
                x in bound or x in parameters for x in node.arguments
            ), "unbound definition port"
            return Atom(
                node.head,
                tuple(
                    bound[x] if x in bound else parameters[x] for x in node.arguments
                ),
            )
        if isinstance(node, Conjunction):
            return Conjunction(tuple(visit(part, bound) for part in node.parts))
        if isinstance(node, Negation):
            return Negation(visit(node.inner, bound))
        assert isinstance(node, Implication)
        assert len(set(node.bound_variables)) == len(node.bound_variables)
        nested = dict(bound)
        names = []
        for old in node.bound_variables:
            while True:
                next_index += 1
                name = f"projection_bound_{next_index}"
                if name not in occupied:
                    break
            occupied.add(name)
            nested[old] = name
            names.append(name)
        return Implication(
            tuple(names), visit(node.premise, nested), visit(node.conclusion, nested)
        )

    return visit(expression, {})


def projection_children(source, definitions):
    """
    @brief Enumerate the only legal one-hop positive projection transitions.

    @details Binary conjunctions expose their two parts. A named and-definition
    exposes its instantiated constituents with the writer's left-associated
    product paths. Every other expression is an opaque leaf with zero children;
    implication, negation, disjunction and existence elimination are excluded.

    @param source Current expression on the projection path.
    @param definitions Exact raw or neutral compiled-definition registry.
    @return List of child expressions paired with explicit projection metadata.
    """
    if isinstance(source, Conjunction):
        assert len(source.parts) == 2, "projection requires a binary conjunction tree"
        return [
            (
                part,
                {
                    "kind": "conjunction",
                    "element": index,
                    "count": 2,
                    "directions": [index + 1],
                },
            )
            for index, part in enumerate(source.parts)
        ]
    if not isinstance(source, Atom) or source.head not in definitions:
        return []
    definition = definitions[source.head]
    if definition["category"] != "and":
        return []
    signature = definition["signature"]
    if isinstance(signature, str):
        formal = parse_mpl(signature)
        assert isinstance(formal, Atom) and formal.head == source.head
        names = formal.arguments
    else:
        assert isinstance(signature, list)
        names = tuple(f"u_{index+1}" for index in range(int(definition["arity"])))
    assert (
        len(names)
        == len(set(names))
        == len(source.arguments)
        == int(definition["arity"])
    )
    parts = definition["elements"]
    assert isinstance(parts, list) and parts
    parameters = dict(zip(names, source.arguments))
    count = len(parts)
    return [
        (
            instantiate_projection_part(parse_mpl(text), parameters),
            {
                "kind": "definition",
                "head": source.head,
                "element": index,
                "count": count,
                "directions": [1] * (count - 1 - index) + ([2] if index > 0 else []),
            },
        )
        for index, text in enumerate(parts)
    ]


def find_definition_projection(target, source, definitions):
    """
    @brief Find a shortest legal positive projection path, if the rule applies.

    @details Breadth-first search counts explicit definition/conjunction hops.
    Opaque leaves and absent targets are ordinary non-applicable candidates.
    Recursive positive definitions assert instead of yielding an incomplete path.
    The rule requires at least one hop; it never serves as an identity alias.

    @param target Claimed conclusion with exact free arguments.
    @param source Explicit existing source fact in the same namespace.
    @param definitions Matching compiled-definition registry.
    @return Checked path/count dictionary, or None when outside this rule.
    """
    pending = deque([(source, [], frozenset())])
    while pending:
        current, path, unfolded = pending.popleft()
        if path and projection_alpha_equal(current, target):
            return {
                "path": path,
                "definition_unfolds": sum(hop["kind"] == "definition" for hop in path),
                "conjunction_projections": sum(len(hop["directions"]) for hop in path),
            }
        children = projection_children(current, definitions)
        if children and isinstance(current, Atom):
            assert current.head not in unfolded, "recursive conjunction definition"
            unfolded = unfolded | {current.head}
        for child, hop in children:
            pending.append((child, path + [hop], unfolded))
    return None


def build_definition_projection_plan(target, source, definitions):
    """
    @brief Require a fully justified direct definition-projection proof plan.

    @details Certificate construction and the verifier reject unsupported
    conclusions; no unproved target or fallback proof action is returned.

    @param target Claimed conclusion.
    @param source Explicit source fact.
    @param definitions Matching compiled-definition registry.
    @return Complete positive projection path and expanded-work counts.
    """
    plan = find_definition_projection(target, source, definitions)
    assert plan is not None, "conclusion is not a positive definition projection"
    return plan
def build_table_join_plan(target, sources, distinct, definitions):
    """@brief Prove a joined table from finite tables that share arguments.

    @details A finite table is a positive named disjunction whose rows are
    positive equalities between its parameters or positive named conjunctions
    of such equalities. Every combination of one row per cited table is
    walked. The member equalities of the chosen rows are the edges of an
    undirected graph over the actual names. A combination in which a cited
    pair of different names is connected is impossible: the plan records the
    inequality and the path of equalities that contradicts it. Every other
    combination must prove one row of the joined table: for that row every
    member equality has a path. A combination that is neither impossible nor
    proves a row of the joined table is rejected by an assertion, as is a
    source or target outside the table grammar.

    @param target The joined table occurrence.
    @param sources The cited table occurrences, in citation order.
    @param distinct The cited pairs of different names, in citation order.
    @param definitions Compiled definitions for this chapter; a signature may be
        the formal atom text or a list of slot types (formals ``u_1`` .. ``u_n``).
    @return The row structure of the sources and the target, and per
        combination of source rows either the refuting inequality with its
        path or the proved target row with one path per member equality. A
        path lists ``[table, member, reversed]`` steps (zero-based table,
        one-based member of the chosen row).
    """
    assert isinstance(target, Atom) and len(sources) >= 2
    assert all(isinstance(source, Atom) for source in sources)

    def parts(atom, category):
        """@brief Instantiate the constituents of an exact named connective.

        @details All slots must be bound by the signature and every constituent is atomic.

        @param atom The occurrence with actual parameters.
        @param category The required connective category.
        @return Instantiated direct constituent atoms in definition order.
        """
        entry = definitions[atom.head]
        assert entry["category"] == category and len(entry["elements"]) >= 2
        signature = entry["signature"]
        if isinstance(signature, str):
            formal = parse_mpl(signature)
            assert isinstance(formal, Atom) and formal.head == atom.head
            names = formal.arguments
        else:
            assert isinstance(signature, list)
            names = tuple(f"u_{index + 1}" for index in range(len(signature)))
        assert len(set(names)) == len(names) == len(atom.arguments) == int(entry["arity"])
        parameters = dict(zip(names, atom.arguments))
        result = []
        for text in entry["elements"]:
            element = parse_mpl(text)
            assert isinstance(element, Atom) and all(name in parameters for name in element.arguments)
            result.append(Atom(element.head, tuple(parameters[name] for name in element.arguments)))
        return result

    def rows_of(table):
        """@brief Read a table occurrence's rows as lists of equalities.

        @details A row is an equality or a named conjunction of equalities.

        @param table The table occurrence.
        @return Per row its head and its member equalities as name pairs.
        """
        rows = []
        for row in parts(table, "or"):
            members = [row] if row.head == "=" else parts(row, "and")
            assert all(member.head == "=" and len(member.arguments) == 2 for member in members)
            rows.append({"predicate": row.head, "members": [list(member.arguments) for member in members]})
        return rows

    source_rows = [rows_of(source) for source in sources]
    target_rows = rows_of(target)
    names = {name for source in sources for name in source.arguments}
    assert set(target.arguments) <= names
    assert all(left != right and left in names and right in names for left, right in distinct)

    combinations = []
    choice = [0] * len(sources)
    while True:
        adjacent = {}
        for table, row in enumerate(choice):
            for member, (left, right) in enumerate(source_rows[table][row]["members"], 1):
                adjacent.setdefault(left, []).append((right, [table, member, False]))
                adjacent.setdefault(right, []).append((left, [table, member, True]))

        def path(start, end):
            """@brief Find a chain of chosen member equalities from one name to another.

            @details Breadth-first search over the chosen rows' equalities.

            @param start The chain's first name.
            @param end The chain's last name.
            @return The steps of the chain, or None when the names stay apart.
            """
            paths = {start: []}
            waiting = deque([start])
            while waiting and end not in paths:
                current = waiting.popleft()
                for following, step in adjacent.get(current, ()):
                    if following not in paths:
                        paths[following] = [*paths[current], step]
                        waiting.append(following)
            return paths.get(end)

        entry = {"rows": list(choice)}
        for number, (left, right) in enumerate(distinct):
            contradiction = path(left, right)
            if contradiction is not None:
                entry["clash"] = {"inequality": number, "path": contradiction}
                break
        if "clash" not in entry:
            for number, row in enumerate(target_rows):
                proofs = [path(left, right) for left, right in row["members"]]
                if all(proof is not None for proof in proofs):
                    entry["row"] = number
                    entry["paths"] = proofs
                    break
            assert "row" in entry, "a row combination proves no row of the joined table"
        combinations.append(entry)
        position = 0
        while position < len(choice):
            choice[position] += 1
            if choice[position] < len(source_rows[position]):
                break
            choice[position] = 0
            position += 1
        if position == len(choice):
            break

    def shape(rows):
        """@brief Reduce rows to their heads and member counts.

        @details The Lean step projects a member out of a left-nested conjunction by its count.

        @param rows Rows as `rows_of` returns them.
        @return Per row its head and its number of member equalities.
        """
        return [{"predicate": row["predicate"], "conjuncts": len(row["members"])} for row in rows]

    return {
        "sources": [{"predicate": source.head, "rows": shape(rows)}
                    for source, rows in zip(sources, source_rows)],
        "target": {"predicate": target.head, "rows": shape(target_rows)},
        "combinations": combinations,
    }
