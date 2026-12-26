# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Shared citation priority for processing, nested placement and certificates."""

from .mpl import Atom


def is_reflexive_equality_expression(expression):
    """
    @brief Whether a parsed cited expression is a positive reflexivity equality.

    @details Equivalent to ``is_reflexive_equality_text(to_mpl(expression))`` without
    serializing the AST to MPL text first: checks that @p expression is an ``Atom``
    with head ``=`` and two identical non-empty arguments containing neither ``[``
    nor ``(``.

    @param expression Parsed cited MPL expression.
    @return True when the expression is ``(=[a,a])`` for one argument ``a``.
    """
    if not isinstance(expression, Atom) or expression.head != "=" or len(expression.arguments) != 2:
        return False
    left, right = expression.arguments
    return (
        left == right
        and left != ""
        and "[" not in left
        and "(" not in left
        and "," not in left
        and "]" not in left
    )


def is_reflexive_equality_text(text):
    """
    @brief Whether a cited expression is a positive equality of one name with itself.

    @details ``(=[a,a])`` holds by reflexivity, the axiom of equality. The
    prover's join engine cites it as a premise without a deriving row
    (D-864). Only a positive flat equality whose two
    arguments are the same token qualifies.

    @param text The cited expression's MPL text.
    @return True when the text is ``(=[a,a])`` for one argument ``a``.
    """
    if not text.startswith("(=[") or not text.endswith("])"):
        return False
    inner = text[3:-2]
    if "[" in inner or "(" in inner:
        return False
    sides = inner.split(",")
    return len(sides) == 2 and sides[0] == sides[1] and sides[0] != ""


def resolve_citation_source(
    tag,
    exact_key,
    alias_key,
    exact_sources,
    theorem_sources,
    produced_exact,
    registered,
    integration_template,
    optional_companion=False,
    reflexive=False,
):
    """
    @brief Classify one citation under the shared exact-source priority policy.

    @details Compilation prefers a registered theorem. Other rows prefer an
    exact local source, then an alpha-equivalent theorem source except for
    zoom-in edges. A not-yet-available exact producer blocks external fallback.
    Otherwise registered theorems, goal templates and optional OR companions
    have their explicit nonlocal dispositions; a positive equality of one name
    with itself without a source holds by reflexivity. Pending is a normal readiness
    result; the complete graph scheduler asserts if no pending row can advance.
    Callers own the key's namespace and proof-scope identity and determine
    whether their source maps cover an entire scope or already emitted rows.

    @param tag Proof tag of the citing row.
    @param exact_key Exact expression and scope identity in the caller's index.
    @param alias_key Bound-name-normalized identity in the theorem index.
    @param exact_sources Exact local identities mapped to source tokens.
    @param theorem_sources Theorem-import identities mapped to source tokens.
    @param produced_exact All exact local identities, including pending rows.
    @param registered Whether an explicit theorem registry resolves the citation.
    @param integration_template Whether the citation is a goal template.
    @param optional_companion Whether this OR citation may be absent.
    @param reflexive Whether the citation is ``(=[a,a])``
        (``is_reflexive_equality_text``), the reflexivity axiom.
    @return Disposition and a local source token, or None for a nonlocal result.
    @invariant Exact scope identities never acquire an unrelated theorem alias.
    """
    assert not optional_companion or tag == "or theorem"
    if tag == "compilation" and registered:
        return "theorem", None
    source = exact_sources.get(exact_key)
    if source is None and tag != "zoom in":
        source = theorem_sources.get(alias_key)
    if source is not None:
        return "local", source
    if exact_key in produced_exact:
        return "pending", None
    if registered:
        return "theorem", None
    if integration_template:
        return "template", None
    if optional_companion:
        return "optional", None
    if reflexive:
        return "reflexivity", None
    return "pending", None
