# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Common-only visibility and citations; formal proof identities remain intact."""
import html
from proof_export.mpl import Atom, parse_mpl

SYMMETRY_TAGS = frozenset({"symmetry of equality", "symmetry of inequality"})


def is_anchor_expression(expression):
    """
    @brief Recognize a positive anchor application by its MPL name.

    @details Integration-target suffixes belong to the proof display, not the
    predicate. Negated anchors and implications mentioning anchors are not
    anchor applications.

    @param expression Canonical MPL expression, optionally an integration target.
    @return Whether the expression is an Atom whose name begins with Anchor.
    """
    node = parse_mpl(expression.removesuffix("_integration_goal"))
    return isinstance(node, Atom) and node.head.startswith("Anchor")


def anchor_given(rows, scope):
    """
    @brief Find the given anchor row of a chapter's main scope.

    @details A theorem's first premise is its anchor; its proof states it at
    main as a `task formulation` row unless the proof never uses it. Its
    disintegration is the axioms the proof uses.

    @param rows Complete processed chapter.
    @param scope Row indices to search; rows outside the main scope are skipped.
    @return Index of the anchor row, or None when the proof states no anchor.
    @invariant Two anchor rows at main assert.
    """
    anchors = [
        i for i in scope
        if rows[i][1] == "main" and rows[i][2] == "task formulation" and is_anchor_expression(rows[i][0])
    ]
    assert len(anchors) <= 1, "a chapter states two anchors at main"
    return anchors[0] if anchors else None


def common_view_plan(rows, root, citation_sources):
    """
    @brief Plan common-only omissions and source redirects without rewriting rows.

    @details Anchor constructions and their private support disappear in the
    common view. Their result citations disappear too. The anchor itself is not
    mentioned: the given anchor row and its argument copies (`anchor handling`)
    at main disappear with their citations. The anchor's disintegration (the
    reader block flagged `axioms`) gives way to the axioms card: its rows
    disappear, and a citation of a product it exports resolves to that
    product's card item (disposition `axiom`). A disintegration that proves the
    chapter goal itself stays a block. Equality and negated-equality symmetry
    rows point to their recorded source. Copy spelling and copy-identity
    omission are scoped to each namespace.

    @param rows Complete processed section in its stored order.
    @param root Existing reader tree, including its original member indices.
    @param citation_sources Scoped citation dispositions from resolved_citations.
    @return Dictionary of hidden indices, omitted citations, source aliases and scoped copy names.
    @invariant Mixed rows, expressions, scopes and citation identities are untouched.
    """
    assert len(rows) == len(citation_sources)
    hidden, omitted, aliases = set(), set(), {}
    copies = scoped_copy_names(rows)
    pending = [root]
    while pending:
        node = pending.pop()
        pending.extend(node.get("children", []))
        if node["kind"] == "integration" and is_anchor_expression(rows[node["goal"]][0]):
            hidden.update(node["members"])
            omitted.add(node["goal"])
        if node.get("axioms"):
            hidden.update(node["members"])
            aliases.update((index, ("axiom", index)) for index in node["outputs"])
    for index, row in enumerate(rows):
        if row[1] == "main" and row[2] in ("task formulation", "anchor handling") and is_anchor_expression(row[0]):
            hidden.add(index)
            omitted.add(index)
    for index, row in enumerate(rows):
        if row[2] == "variable copy" or is_copy_identity(row[0], copies[row[1]]):
            hidden.add(index)
            omitted.add(index)
        if row[2] in SYMMETRY_TAGS:
            assert len(row) == 5 and len(citation_sources[index]) == 1, "Symmetry requires its single recorded source"
            kind, producer = citation_sources[index][0]
            assert kind in ("local", "theorem"), "Symmetry requires an established source"
            aliases[index] = (kind, producer if kind == "local" else row[3])
            hidden.add(index)
    return {"hidden": frozenset(hidden), "omitted": frozenset(omitted), "aliases": aliases, "copies": copies}


def common_source(index, view, repeats):
    """
    @brief Resolve an actual source through common-only aliases and repeated rows.

    @details Follow recorded symmetry sources transitively. Anchor construction
    results and the anchor itself have no common citation. A product of the
    anchor's disintegration resolves to its axioms-card item. A retained source
    stays local; an imported theorem keeps its explicit external target.
    Other disintegration facts stay local.

    @param index Actual cited row index, before display-repeat aliases.
    @param view The section's common_view_plan result.
    @param repeats Existing mapping from hidden duplicates to retained rows.
    @return Pair of disposition and local index, theorem expression, axiom
            product index or None.
    @invariant Alias cycles and unexpected references to private hidden work assert.
    """
    seen = set()
    while True:
        assert index not in seen, "Cyclic common-notation source alias"
        seen.add(index)
        if index in view["omitted"]:
            return "omitted", None
        if index in view["aliases"]:
            kind, target = view["aliases"][index]
            if kind == "local":
                index = target
                continue
            assert kind in ("theorem", "axiom")
            return kind, target
        if index in repeats:
            index = repeats[index]
            continue
        assert index not in view["hidden"], "Retained common text cites hidden private construction work"
        return "local", index


def mode_link_attributes(mixed_url, common_url, common_label=None):
    """
    @brief Encode a link's common-only destination without replacing its mixed URL.

    @details An empty common destination intentionally hides that citation in
    common-only mode. Formula links retain their content; numbered links may
    supply the corresponding common-view label. The mode script restores the
    original URL and label on return to mixed mode.

    @param mixed_url Original destination, or None for an unlinked source.
    @param common_url Common-only destination, or None for an omitted citation.
    @param common_label Optional complete text for a common numbered citation.
    @return Escaped HTML attributes for an anchor element.
    """
    attrs = ''
    if common_url != mixed_url or common_label is not None:
        attrs = f' data-mixed-href="{html.escape(mixed_url or "", quote=True)}" data-common-href="{html.escape(common_url or "", quote=True)}"'
        if common_label is not None:
            attrs += f' data-common-label="{html.escape(common_label, quote=True)}"'
    return attrs


def original_copy_name(name, aliases):
    """
    @brief Follow recorded copy names and the explicit copy suffix to their original.

    @details Alias lookup is scope-specific. Suffix copies have a spelling-defined
    original even when their introduction lies outside the displayed section.

    @param name Free argument token.
    @param aliases Effective recorded copy-to-original names in this scope.
    @return Original free argument token.
    @invariant Copy cycles assert rather than choosing an arbitrary representative.
    """
    seen = set()
    while name in aliases or name.endswith('_copy'):
        assert name not in seen, 'Cyclic variable copy aliases'
        seen.add(name)
        name = aliases[name] if name in aliases else name[:-5]
        assert name, 'A copy requires an original variable'
    return name


def scoped_copy_names(rows):
    """
    @brief Resolve copy spellings separately for each proof namespace.

    @details A variable-copy row records original on the left and copy on the
    right. Descendants inherit their ancestors' copies, while sibling cases do
    not share aliases. This includes named copies such as the twin predecessor.

    @param rows Complete processed proof section.
    @return Namespace to its transitive copy-to-original mapping.
    @invariant Conflicting introductions in one scope and alias cycles assert.
    """
    local = {}
    for row in rows:
        if row[2] != 'variable copy':
            continue
        node = parse_mpl(row[0])
        assert isinstance(node, Atom) and node.head == '=' and len(node.arguments) == 2 and len(row) == 3
        original, copied = node.arguments
        assert original != copied
        aliases = local.setdefault(row[1], {})
        assert copied not in aliases or aliases[copied] == original, 'Conflicting copy introductions'
        aliases[copied] = original
    result = {}
    namespaces = set()
    for row in rows:
        parts = row[1].split('_boundary_')
        namespaces.update('_boundary_'.join(parts[:end]) for end in range(1, len(parts) + 1))
    for namespace in namespaces:
        aliases = {}
        parts = namespace.split('_boundary_')
        for end in range(1, len(parts) + 1):
            aliases.update(local.get('_boundary_'.join(parts[:end]), {}))
        result[namespace] = {name: original_copy_name(name, aliases) for name in aliases}
    return result


def is_copy_identity(expression, aliases):
    """
    @brief Identify a positive equality expressing only a copy's identity.

    @details Ordinary equalities and negated equalities remain visible. An
    equality vanishes only when copy substitution alone makes its two distinct
    stored arguments identical; no mathematical equality reasoning is performed.

    @param expression Stored MPL statement, optionally an integration target.
    @param aliases Effective copy map in the statement's namespace.
    @return Whether the equality conveys only copy identity.
    """
    node = parse_mpl(expression.removesuffix('_integration_goal'))
    return (isinstance(node, Atom) and node.head == '=' and len(node.arguments) == 2
            and node.arguments[0] != node.arguments[1]
            and original_copy_name(node.arguments[0], aliases) == original_copy_name(node.arguments[1], aliases))
