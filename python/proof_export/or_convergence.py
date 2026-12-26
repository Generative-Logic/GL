# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Checked branch-local equality support for a fixed OR conclusion."""

from .mpl import Atom, Expression, Negation, map_arguments, parse_mpl, to_mpl


def case_split_cases(compact: Expression, definitions: dict) -> tuple[Atom, list[Expression]]:
    """@brief Instantiate the immediate cases of one case-split source.
    @details A compiled disjunction yields its definition elements. A negated
    conjunction, which GL splits only as the premise of an implication being
    integrated (D-460), yields its conjuncts
    complemented with double-negation cancellation: the De Morgan disjunction
    it denotes. Positional ``u_<i>`` parameters take the source arguments.
    @param compact The cited case-split source.
    @param definitions Matching raw or typed compiled definitions.
    @return The definition atom and its ordered immediate cases.
    @invariant A negated source has category ``and``; any other source has
    category ``or``; both have at least two cases.
    """
    negated = isinstance(compact, Negation)
    atom = compact.inner if negated else compact
    assert isinstance(atom, Atom) and atom.head in definitions, (
        "case-split source must be a compiled definition")
    definition = definitions[atom.head]
    assert definition.get('category') == ('and' if negated else 'or'), (
        "a negated case-split source is a conjunction; a positive one a disjunction")
    parameters = {f'u_{index + 1}': argument for index, argument in enumerate(atom.arguments)}
    cases = [map_arguments(parse_mpl(str(element)), lambda name: parameters.get(name, name))
             for element in definition['elements']]
    if negated:
        cases = [case.inner if isinstance(case, Negation) else Negation(case) for case in cases]
    assert len(cases) >= 2, "a case split has at least two cases"
    return atom, cases


def convergence_cases(compact: Expression, parent: str, definitions: dict) -> list[tuple[Expression, str]]:
    """@brief Instantiate the exact ordered cases of a case-split source.
    @details Positive nested OR definitions flatten recursively. Signed leaves
    retain their polarity and the outer compact supplies every case scope. A
    negated conjunction source yields its complemented conjuncts without
    further flattening (``case_split_cases``).
    @param compact The cited outer disjunction or negated conjunction.
    @param parent Its exact parent scope.
    @param definitions Matching raw or typed compiled definitions.
    @return Ordered leaf expressions and their exact case scopes.
    @invariant No intermediate case or fresh binder is introduced.
    """
    if isinstance(compact, Negation):
        _, cases = case_split_cases(compact, definitions)
        return [(case, parent + '_boundary_ordis_' + to_mpl(compact) + '_(' + to_mpl(case) + ')')
                for case in cases]
    result = []

    def visit(expression: Expression, ancestry: tuple[str, ...]) -> None:
        """@brief Append the non-OR leaves of one instantiated expression.
        @details Recursion follows only positive category-or definitions.
        @param expression Current expression.
        @param ancestry Definition heads on the current recursion path.
        @return Nothing; appends exact leaves to the enclosing result.
        """
        if not isinstance(expression, Atom) or definitions.get(expression.head, {}).get('category') != 'or':
            result.append((expression, parent + '_boundary_ordis_' + to_mpl(compact) + '_(' + to_mpl(expression) + ')'))
            return
        assert expression.head not in ancestry, 'cyclic OR definition'
        definition = definitions[expression.head]
        signature = definition.get('signature')
        formals = (parse_mpl(signature).arguments if isinstance(signature, str)
                   else tuple(f'u_{i+1}' for i in range(len(expression.arguments))))
        assert len(formals) == len(expression.arguments)
        substitution = dict(zip(formals, expression.arguments, strict=True))
        assert len(definition['elements']) >= 2
        for element in definition['elements']:
            visit(map_arguments(parse_mpl(element), lambda name: substitution.get(name, name)),
                  (*ancestry, expression.head))

    assert definitions.get(compact.head, {}).get('category') == 'or'
    visit(compact, ())
    assert len(result) >= 2
    return result


def match_equality_convergence(target: Expression, parent: str,
                               cases: list[tuple[Expression, str]],
                               dependencies: list[tuple[Expression, str]]) -> list[dict] | None:
    """@brief Check every case against one fixed conclusion using cited equalities.
    @details Each case uses a source at that case or its ancestors, and only
    positive equalities visible there. Flat signed predicate arguments must
    agree positionally modulo those equality edges. The returned plan cites
    exact dependency indexes; all supplied dependencies must participate.
    @param target The fixed parent conclusion.
    @param parent The exact cohort parent.
    @param cases Ordered disjunct expressions with their case scopes.
    @param dependencies Cited actual facts and equalities, excluding the OR.
    @return Per-case source and equality indexes, or None for an incompatible row.
    @invariant Sibling equalities, binder substitution and uncited facts cannot contribute.
    """
    def visible(source: str, scope: str) -> bool:
        """@brief Test exact scope ancestry.
        @details Boundary-delimited ancestry excludes siblings and descendants.
        @param source Cited source scope.
        @param scope The case using that source.
        @return Whether the source is inherited by this case.
        """
        return source == scope or scope.startswith(source + '_boundary_')

    def signed_atom(expression: Expression) -> tuple[bool, Atom] | None:
        """@brief Classify a flat signed predicate.
        @details Compound binder-bearing expressions are outside this contract.
        @param expression Claimed source or conclusion.
        @return Sign and atom, or None for a compound expression.
        """
        negative = isinstance(expression, Negation)
        atom = expression.inner if negative else expression
        return (negative, atom) if isinstance(atom, Atom) else None

    goal = signed_atom(target)
    if goal is None or len(cases) < 2 or len(set(dependencies)) != len(dependencies):
        return None
    case_candidates: list[list[tuple[dict, frozenset[int], bool]]] = []
    for disjunct, branch in cases:
        if not branch.startswith(parent + '_boundary_ordis_'):
            return None
        ordered_indices = sorted(
            range(len(dependencies)),
            key=lambda idx: (dependencies[idx][1] != branch, idx),
        )
        # Retired cases keep the existing explicit refutation contract.
        negated = disjunct.inner if isinstance(disjunct, Negation) else Negation(disjunct)
        retired_indices = [i for i in ordered_indices
                           if dependencies[i][0] == negated
                           and (visible(dependencies[i][1], parent) or dependencies[i][1] == branch)]
        if retired_indices:
            case_candidates.append([
                ({'source': i, 'equalities': [], 'retired': True}, frozenset((i,)), False)
                for i in retired_indices
            ])
            continue
        equalities = [(i, dependencies[i][0]) for i in ordered_indices
                      if visible(dependencies[i][1], branch)
                      and isinstance(dependencies[i][0], Atom)
                      and dependencies[i][0].head == '='
                      and len(dependencies[i][0].arguments) == 2]
        candidates: list[tuple[dict, frozenset[int], bool]] = []
        for i in ordered_indices:
            expression, scope = dependencies[i]
            source = signed_atom(expression)
            if not visible(scope, branch) or source is None:
                continue
            if source[0] != goal[0] or source[1].head != goal[1].head or len(source[1].arguments) != len(goal[1].arguments):
                continue
            edges = set()
            compatible = True
            for left, right in zip(source[1].arguments, goal[1].arguments, strict=True):
                reached = {left: []}
                pending = [left]
                for value in pending:
                    for index, equality in equalities:
                        a, b = equality.arguments
                        if value != a and value != b:
                            continue
                        peer = b if value == a else a
                        if peer not in reached:
                            reached[peer] = [*reached[value], index]
                            pending.append(peer)
                if right not in reached:
                    compatible = False
                    break
                edges.update(reached[right])
            if compatible:
                used_set = frozenset((i, *edges))
                candidates.append((
                    {'source': i, 'equalities': sorted(edges), 'retired': False},
                    used_set,
                    expression != target,
                ))
        if not candidates:
            return None
        case_candidates.append(candidates)

    all_deps = frozenset(range(len(dependencies)))
    greedy_plans = [cands[0][0] for cands in case_candidates]
    greedy_used = frozenset().union(*(cands[0][1] for cands in case_candidates))
    greedy_changed = any(cands[0][2] for cands in case_candidates)
    if greedy_changed and greedy_used == all_deps:
        return greedy_plans

    # Greedy matching can reuse a parent-scope source and leave another case's
    # cited source or equality unused (e.g. when a branch-local copy of the same
    # fact also appears). Search for a valid cover that uses every dependency.
    suffix_union: list[frozenset[int]] = [frozenset()] * (len(case_candidates) + 1)
    for idx in range(len(case_candidates) - 1, -1, -1):
        suffix_union[idx] = suffix_union[idx + 1].union(*(cand[1] for cand in case_candidates[idx]))
    if suffix_union[0] != all_deps:
        return None

    chosen: list[dict] = []
    dead: set[tuple[int, frozenset[int], bool]] = set()

    def search(case_idx: int, used: frozenset[int], changed: bool) -> bool:
        """@brief Backtrack across cases until all cited dependencies participate.
        @details Prunes states whose remaining suffix union cannot cover missing
        dependencies and memoizes unsatisfiable ``(case_idx, used, changed)`` states.
        @param case_idx Current case index.
        @param used Dependency indexes covered by earlier cases.
        @param changed Whether some earlier case rewrote its source via equality.
        @return True once ``chosen`` covers every dependency with ``changed == True``.
        """
        if case_idx == len(case_candidates):
            return changed and used == all_deps
        if (used | suffix_union[case_idx]) != all_deps:
            return False
        state = (case_idx, used, changed)
        if state in dead:
            return False
        for plan_entry, cand_used, cand_changed in case_candidates[case_idx]:
            chosen.append(plan_entry)
            if search(case_idx + 1, used | cand_used, changed or cand_changed):
                return True
            chosen.pop()
        dead.add(state)
        return False

    return chosen if search(0, frozenset(), False) else None
