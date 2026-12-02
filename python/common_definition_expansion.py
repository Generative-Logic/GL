# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Capture-free expansion of compact applications for common notation."""

from proof_export.mpl import Atom, Conjunction, Implication, Negation, map_arguments
from visu_helpers import _Caption, _TEXT, _instantiate, _names_in


def expanded_definition(atom, readable, taken=frozenset()):
    """
    @brief Substitute one compact application's arguments in its full definition.

    @details Bound digits receive fresh preferred slot names, disjoint from the
    actual arguments. The result is MPL syntax, so the ordinary common renderer
    applies its existing algebraic and quantified notation to the definition.

    @param atom Positive compact application with an available definition.
    @param readable The book's notation, definitions and preferred names.
    @param taken Additional names used by the enclosing algebraic substitutions.
    @return One capture-free expanded MPL expression tree.
    @invariant Every parameter is supplied and every bound name has preferred letters.
    """
    assert isinstance(atom, Atom) and atom.head in readable.definitions
    caption = _Caption(readable.definitions, _TEXT, _names_in(atom) | set(taken))
    category, parts, anchor_names, names = _instantiate(
        readable.definitions[atom.head], atom, lambda _digit: caption.fresh(), readable.anchor_signatures)
    readable._prefer_letters(parts, names, caption)
    for name in names:
        caption.token(name)
    parts = [map_arguments(part, lambda name: caption.display_names.get(name, name)) for part in parts]
    names = [caption.display_names[name] for name in names]
    if category == 'existence':
        assert len(parts) == 2 and names
        opposite = parts[1].inner if isinstance(parts[1], Negation) else Negation(parts[1])
        return Negation(Implication(tuple(names), parts[0], opposite))
    if category == 'implication':
        assert len(parts) >= 2
        node = parts[-1]
        for premise in reversed(parts[1 if anchor_names else 0:-1]):
            node = Implication((), premise, node)
        if names:
            assert isinstance(node, Implication)
            node = Implication(tuple(names), node.premise, node.conclusion)
        if anchor_names:
            node = Implication(tuple(anchor_names), parts[0], node)
        return node
    assert not names and not anchor_names, 'Only quantified definitions bind variables'
    if len(parts) == 1:
        return parts[0]
    assert len(parts) >= 2
    if category == 'and':
        return Conjunction(tuple(parts))
    assert category == 'or'
    return Negation(Conjunction(tuple(part.inner if isinstance(part, Negation) else Negation(part) for part in parts)))

