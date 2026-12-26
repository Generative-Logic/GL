# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""
Counterexample fact tables from the incubator's proved theorems.

The letters of `fact_variable_kinds` name the numbers. With the one letter `i`
(every incubator of run main) each number has one name, every fact is written
once, the anchor's fact once, and x = x once per number: the counterexample
filter gives two variables of a conjecture one value through copies of the
conjecture's rule (`ImplicationMultiplier::multiplyImplication` in
counterexample mode), and installs the conjecture without its anchor premise.
A one-name table takes no anchor letter (asserted).

With several letters the table carries name copies, the earlier way to give two
variables one value. The counterexample filter's request generator matches a
request only when its
normalized key equals a rule key exactly, so two different rule variables can
never bind one name and a fact row enters a request at most once. Each number
then appears under several names (i, j; i, j, k), and every fact is written in
every letter
combination of its value positions. Operator rows must contain an `i` name and
carry pairwise distinct names; an operator row whose repeated value cannot get
distinct names from the available letters (one number at three positions with
two letters) is kept in its all-i form, which the merged copies of the
conjecture rule match. An operator row whose number positions all hold one
number keeps its all-i form beside its distinct-name copies, for the merged
copies and the all-equal instances of the conjecture rules (every number
variable one number the anchor names). A batch whose configuration defines `=` also gets x = x
for every number, written under every pair of names: the names of one number
are equal. Every filter rule holds the anchor premise, whose fact takes one name
of each number the anchor names; with the incubator setting
`anchor_fact_letter` those numbers take one letter more than the others.
"""

import re
import os
import itertools
from pathlib import Path
from assertion_guard import require_assertions
from configuration_reader import batch_config_path, configuration_reader, output_folder
import expression_utils

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get_operator_names(config):
    ops = set()
    for name in config:
        try:
            if config[name].output_args and config[name].input_args:
                ops.add(name)
        except (AttributeError, TypeError):
            pass
    return frozenset(ops)


def _get_operator_output_indices(config, incubator_configs=()):
    """@brief Map single-output operators using equality-head reformulation to their 0-based output argument index.

    @details
    Inspects every declared definition in @p config and collects entries whose
    `input_args` is non-empty, whose `indices_output_args` has length 1, whose
    `allow_special_shapes` flag is false, and whose `incubator_equality_head`
    and `incubator_back_reformulation` flags are both true. Then checks each
    precursor configuration in @p incubator_configs and excludes any operator
    whose entry there enables `allow_special_shapes` or disables
    `incubator_equality_head` or `incubator_back_reformulation`. Special-shape
    operators (whose back-reformulation from `op[..., Z] -> Z = r` is unsound
    on undefined inputs), operators that settle directly without equality heads
    or disable back-reformulation, and predicates without a unique configured
    output slot are excluded so enumerated operator-equality extraction rewrites
    only active back-reformulating equality-head operators.

    @param config Parsed main batch configuration object mapping predicate names to entries.
    @param incubator_configs Iterable of parsed precursor incubator configuration
           objects whose per-operator incubator flags override equality-head
           extraction when disabled or marked special-shape.
    @return Dict mapping operator names to their 0-based integer output slot index.
    """
    ops = {}
    for name in config:
        try:
            entry = config[name]
            out_indices = entry.indices_output_args
            if (
                entry.input_args
                and len(out_indices) == 1
                and not getattr(entry, 'allow_special_shapes', False)
                and getattr(entry, 'incubator_equality_head', True)
                and getattr(entry, 'incubator_back_reformulation', True)
            ):
                ops[name] = out_indices[0]
        except (AttributeError, TypeError):
            pass
    for inc_cfg in incubator_configs:
        for name in list(ops):
            if name not in inc_cfg:
                continue
            try:
                inc_entry = inc_cfg[name]
                if (
                    getattr(inc_entry, 'allow_special_shapes', False)
                    or not getattr(inc_entry, 'incubator_equality_head', True)
                    or not getattr(inc_entry, 'incubator_back_reformulation', True)
                ):
                    del ops[name]
            except (AttributeError, TypeError):
                pass
    return ops


def _get_anchor_arg_map(config):
    anchor_name = expression_utils.get_anchor_name(config)
    short_mpl = config[anchor_name].short_mpl_raw
    args = expression_utils.get_args(short_mpl)
    return {str(i + 1): arg for i, arg in enumerate(args)}


def _get_value_names(config):
    anchor_name = expression_utils.get_anchor_name(config)
    short_mpl = config[anchor_name].short_mpl_raw
    args = expression_utils.get_args(short_mpl)
    return {a for a in args if re.match(r'i\d+$', a)}


def _get_non_natural_names(config):
    """@brief Collect explicit non-natural witness parameter names from a config's anchor.

    @details
    Scans the ordered argument list of @p config's anchor `short_mpl_raw` for
    symbols matching `nm<k>` (`k >= 1`, e.g. `nm1`) — witness constants outside
    the natural numbers `N` that satisfy `!(in[nm<k>,N])` in incubator anchors.

    @param config Parsed batch configuration object exposing `short_mpl_raw` on
           its anchor definition.
    @return Set of matching non-natural witness argument strings (possibly empty).
    @invariant Anchor name resolves in @p config (`expression_utils.get_anchor_name`).
    @see _get_value_names, convert_incubator_theorems.
    """
    anchor_name = expression_utils.get_anchor_name(config)
    short_mpl = config[anchor_name].short_mpl_raw
    args = expression_utils.get_args(short_mpl)
    return {a for a in args if re.fullmatch(r'nm[1-9]\d*', a)}


def _parse_element_token(tok):
    """@brief Parse a ground set/relation element token into its signed integer code.

    @details
    Natural-number tokens `i<N>` map to non-negative integers `N >= 0`, while
    explicit non-natural witness tokens `nm<K>` (`K >= 1`) map to negative
    integers `-K < 0`. Any other token violates the enumerated-object ground
    element contract and fails with an assertion.

    @param tok Element token string (e.g. `'i0'`, `'i12'`, `'nm1'`).
    @return Signed integer code (`>= 0` for `i<N>`, `< 0` for `nm<K>`).
    @invariant Non-conforming tokens assert rather than returning a sentinel.
    @see _format_element_token, _format_element_slug, _canonical_enum_object.
    """
    clean = tok.strip()
    m_nat = re.fullmatch(r'i(\d+)', clean)
    if m_nat:
        return int(m_nat.group(1))
    m_neg = re.fullmatch(r'nm([1-9]\d*)', clean)
    if m_neg:
        return -int(m_neg.group(1))
    assert False, f"element is not a ground i<N> or nm<K> token: {tok!r}"


def _format_element_token(val):
    """@brief Format a signed element integer code as its ground fact token.

    @details
    Converts `val >= 0` back to `i<val>` and `val < 0` back to `nm<-val>` for
    fact emission inside `_enumerated_object_defining_facts`.

    @param val Signed integer code produced by `_parse_element_token`.
    @return Ground element token string (`'i0'`, `'nm1'`, ...).
    @invariant Inverse of `_parse_element_token` on canonical element codes.
    @see _parse_element_token, _format_element_slug.
    """
    return f'i{val}' if val >= 0 else f'nm{-val}'


def _format_element_slug(val):
    """@brief Format a signed element integer code for canonical object names.

    @details
    Produces compact slug segments used in `set_<...>` and `rel_<...>` object
    identifiers: unsigned decimal digits for `val >= 0` and `'nm<K>'` for
    `val = -K < 0`.

    @param val Signed integer code produced by `_parse_element_token`.
    @return Canonical slug segment (`'0'`, `'2'`, `'nm1'`, ...).
    @invariant Segments contain only ASCII alphanumerics so underscore joining is
               unambiguous.
    @see _canonical_enum_object, _max_element_in_fact, _format_element_token.
    """
    return str(val) if val >= 0 else f'nm{-val}'


def _peel_equality_wrappers(rest):
    """@brief Peel leading single-variable equality binders around an atomic head.

    @details
    Incubator diagonal ground queries wrap colliding input arguments in leading
    equality binders `(>[w](=[w,k])...)` so every tuple compiles to the same
    arity `existenceNNN` predicate. When @p rest starts with one or more such
    equality wrappers around an atomic body `(pred[...])` or `!(pred[...])`,
    this helper removes those wrappers and transitively substitutes each bound
    variable `w` with its equal argument `k`. Non-atomic inner expressions (such
    as further `(>` or `(&` heads) are returned untouched as @p rest so
    downstream filtering skips them safely.

    @param rest Implication tail immediately following the anchor atom.
    @return Atomic expression with equality bindings substituted, or @p rest if
        no wrappers applied or the inner expression is not atomic.
    @invariant Bound equality chains are acyclic (asserted).
    """
    current = rest
    subst = {}
    while current.endswith(')'):
        m = re.match(r'^\(>\[([^\[\],\s]+)\]\(=\[([^\[\],\s]+),([^\[\],\s]+)\]\)(.+)\)$', current)
        if not m:
            break
        var, lhs, rhs, inner = m.group(1), m.group(2), m.group(3), m.group(4)
        if lhs == var and rhs != var:
            target = rhs
        elif rhs == var and lhs != var:
            target = lhs
        else:
            break
        assert var not in subst, f"duplicate equality binder variable {var} in {rest}"
        subst[var] = target
        current = inner

    if not subst:
        return rest

    neg_prefix = '!' if current.startswith('!') else ''
    body = current[1:] if neg_prefix else current
    atom = re.fullmatch(r'\(([^\[\]()]+)\[([^\[\]]*)\]\)', body)
    if not atom:
        return rest

    pred_name, args_text = atom.group(1), atom.group(2)

    def resolve(tok):
        seen = set()
        cur = tok.strip()
        while cur in subst:
            assert cur not in seen, f"cyclic equality substitution on {tok} in {rest}"
            seen.add(cur)
            cur = subst[cur]
        return cur

    rewritten_args = [resolve(a) for a in args_text.split(',')] if args_text else []
    return f"{neg_prefix}({pred_name}[{','.join(rewritten_args)}])"


def _extract_anchor_and_head(theorem_str):
    """@brief Extract `(anchor_name, head, is_neg)` from an incubator theorem string.

    @details
    Matches the leading anchor application `(Anchor<Name>[...])` in
    @p theorem_str, strips the anchor prefix and outer trailing parenthesis,
    peels any leading single-variable diagonal equality wrappers via
    `_peel_equality_wrappers`, and records a leading `!` negation polarity.

    @param theorem_str Proved incubator theorem string from `global_theorem_list.txt`.
    @return Tuple `(anchor_name, head, is_neg)`, or `(None, None, False)` when
            @p theorem_str carries no recognizable `Anchor*` prefix.
    @invariant Preserves `_extract_head` extraction and polarity behavior verbatim.
    @see _extract_head, _peel_equality_wrappers.
    """
    # Anchor name may carry a trailing digit/witness suffix after the AI3/AI8
    # split (`AnchorIncubator3`, `AnchorIncubator8`, `AnchorIncubator8M1`) —
    # accept any word suffix after the first alphabetic character.
    m = re.search(r'\((Anchor[A-Za-z]\w*)\[[^\]]*\]\)', theorem_str)
    if not m:
        return None, None, False
    anchor_name = m.group(1)
    rest = _peel_equality_wrappers(theorem_str[m.end():-1])
    is_neg = rest.startswith('!')
    if is_neg:
        rest = rest[1:]
    return anchor_name, rest, is_neg


def _extract_head(theorem_str):
    """@brief Extract `(head, is_neg)` from an incubator theorem string.

    @details
    Thin wrapper over `_extract_anchor_and_head` preserving the two-tuple return
    shape expected by existing tests and callers.

    @param theorem_str Proved incubator theorem string.
    @return Tuple `(head, is_neg)`, or `(None, False)` when no anchor matches.
    @see _extract_anchor_and_head.
    """
    _, head, is_neg = _extract_anchor_and_head(theorem_str)
    return head, is_neg


def _replace_args(expr, arg_map):
    def replacer(match):
        content = match.group(1)
        args = content.split(',')
        new_args = [arg_map.get(a.strip(), a.strip()) for a in args]
        return '[' + ','.join(new_args) + ']'
    return re.sub(r'\[([^\]]+)\]', replacer, expr)


def _max_element_in_fact(fact):
    """@brief Return the largest natural-number index referenced in a simple fact.

    @details
    Scans every argument of the atomic or negated atomic @p fact, extracting
    numeric indices from number tokens (`i<N>`) as well as canonical enumerated
    set/relation object tokens (`set_<N1>_...` and `rel_<A1>_<B1>_...`).

    @param fact Atomic or negated atomic fact string.
    @return Largest referenced integer index, or `-1` when no numeric token appears.
    """
    expr = fact[1:] if fact.startswith('!') else fact
    match = re.match(r'\(([^\[]+)\[([^\]]+)\]\)', expr)
    if not match:
        return -1
    max_val = -1
    for arg in match.group(2).split(','):
        m = re.match(r'i(\d+)$', arg)
        if m:
            max_val = max(max_val, int(m.group(1)))
            continue
        if re.fullmatch(r'nm[1-9]\d*', arg):
            max_val = max(max_val, -1)
            continue
        enum_m = re.match(r'(?:set|rel)_((?:nm)?\d+(?:_(?:nm)?\d+)*)$', arg)
        if enum_m:
            seg_vals = [
                -int(seg[2:]) if seg.startswith('nm') else int(seg)
                for seg in enum_m.group(1).split('_')
            ]
            max_val = max(max_val, *seg_vals)
    return max_val


def _opposite_fact(fact):
    """@brief Return the logical negation opposite of an atomic or negated fact.

    @details
    Strips a leading `!` from a negated fact or prepends `!` to a positive fact
    so contradiction checks match `parseFactTable`'s exact truth-value keys.

    @param fact Atomic or negated atomic fact string.
    @return Opposite-polarity fact string.
    """
    return fact[1:] if fact.startswith('!') else '!' + fact


def _canonical_enum_object(pred_name, mapped_elements):
    """@brief Canonicalize an enumerated set or relation binder into a ground object name.

    @details
    Accepts `EnumerationSet<k>` (`k` elements) and `EnumerationRelationSet<k>`
    (`2*k` pair coordinates) whose elements have already been mapped into `i<N>`
    or non-natural `nm<K>` number names. Elements or pairs are deduplicated and sorted canonically so
    equivalent enumerations share one deterministic token (`set_<elems>` or
    `rel_<pairs>`).

    @param pred_name Enumerated predicate name (`EnumerationSet<k>` or
           `EnumerationRelationSet<k>`).
    @param mapped_elements Sequence of element strings mapped through the anchor
           argument map.
    @return Tuple `(canonical_name, kind, content)` where `kind` is `'set'` or
            `'rel'` and `content` is a `frozenset` of ints or `(int, int)` pairs.
    @invariant Predicate name, element count (`k` or `2*k`), and `i<N>` or
               `nm<K>` element syntax are strictly asserted.
    """
    m = re.fullmatch(r'Enumeration(Relation)?Set(\d+)', pred_name)
    assert m, f"unexpected enumeration predicate: {pred_name}"
    is_rel = m.group(1) is not None
    k = int(m.group(2))
    assert k >= 1, f"enumeration cardinality must be positive: {pred_name}"

    expected_len = 2 * k if is_rel else k
    assert len(mapped_elements) == expected_len, (
        f"{pred_name} expected {expected_len} element arguments, got {len(mapped_elements)}: {mapped_elements}"
    )

    int_vals = [_parse_element_token(elem) for elem in mapped_elements]

    if is_rel:
        pairs = frozenset((int_vals[2 * idx], int_vals[2 * idx + 1]) for idx in range(k))
        flat = '_'.join(f'{_format_element_slug(a)}_{_format_element_slug(b)}' for a, b in sorted(pairs))
        return f'rel_{flat}', 'rel', pairs

    elems = frozenset(int_vals)
    flat = '_'.join(_format_element_slug(x) for x in sorted(elems))
    return f'set_{flat}', 'set', elems


def _extract_enumerated_fact(head, arg_map, operator_output_indices=None):
    """@brief Extract a ground fact over canonical set/relation objects from an implication head.

    @details
    Peels one or more leading single-variable binders of the form
    `(>[var](Enumeration[Relation]Set<k>[...,var])inner)` where the bound
    variable sits in the trailing set/relation slot (canonicalizing each binder
    to `set_*` or `rel_*`), `(>[var](empty[var])inner)` (canonicalizing `var`
    to `'set_empty'` with empty element content `frozenset()`), or
    `(>[var](emptyRelation[var])inner)` (canonicalizing `var` to `'rel_empty'`
    with empty pair content `frozenset()`). When the stripped body is an atomic
    or negated atomic predicate, or a positive operator-equality clause
    `(>[Z](op[...,Z,...])(=[Z,target]))` (either equality orientation) for a
    single-output non-special-shape operator with `incubator_equality_head`
    enabled whose configured output position
    `out_idx` in @p operator_output_indices holds the unique occurrence of `Z`,
    substitutes local bound variables before anchor slots and returns the
    instantiated atom. Non-enumerated implications and unvalidated tails
    return `None`.

    @param head Positive implication tail stripped of the outer anchor binder.
    @param arg_map Mapping from anchor positional index strings to symbolic names.
    @param operator_output_indices Mapping from single-output non-special-shape
           operators with `incubator_equality_head` enabled to their 0-based
           output slot index, or `None`.
    @return `(symbolic_fact, objects)` where `objects` lists `(canon_name, kind, content)`,
            or `None` when @p head is not an extractable enumerated fact.
    @invariant Bound variable names across peeled binders are unique (asserted).
    """
    current = head
    var_map = {}
    objects = []

    while current.endswith(')'):
        empty_m = re.match(
            r'^\(>\[([^\[\],\s]+)\]\((empty|emptyRelation)\[([^\[\],\s]+)\]\)(.+)\)$',
            current,
        )
        if empty_m:
            var, empty_pred, empty_arg, inner = (
                empty_m.group(1),
                empty_m.group(2),
                empty_m.group(3),
                empty_m.group(4),
            )
            if empty_arg != var:
                break
            assert var not in var_map, f"duplicate enumerated binder variable {var} in {head}"
            if empty_pred == 'empty':
                canon_name, kind = 'set_empty', 'set'
            else:
                canon_name, kind = 'rel_empty', 'rel'
            var_map[var] = canon_name
            objects.append((canon_name, kind, frozenset()))
            current = inner
            continue
        m = re.match(
            r'^\(>\[([^\[\],\s]+)\]\((Enumeration(?:Relation)?Set\d+)\[([^\[\]]*)\]\)(.+)\)$',
            current,
        )
        if not m:
            break
        var, enum_pred, args_str, inner = m.group(1), m.group(2), m.group(3), m.group(4)
        args = [a.strip() for a in args_str.split(',')] if args_str.strip() else []
        if not args or args[-1] != var:
            break
        assert var not in var_map, f"duplicate enumerated binder variable {var} in {head}"
        mapped_elems = [arg_map.get(a, a) for a in args[:-1]]
        canon_name, kind, content = _canonical_enum_object(enum_pred, mapped_elems)
        var_map[var] = canon_name
        objects.append((canon_name, kind, content))
        current = inner

    if not var_map:
        return None

    def resolve_token(tok):
        clean = tok.strip()
        if clean in var_map:
            return var_map[clean]
        return arg_map.get(clean, clean)

    neg_prefix = '!' if current.startswith('!') else ''
    body = current[1:] if neg_prefix else current
    atom = re.fullmatch(r'\(([^\[\]()]+)\[([^\[\]]*)\]\)', body)
    if atom:
        pred_name, args_text = atom.group(1), atom.group(2)
        resolved = [resolve_token(a) for a in args_text.split(',')] if args_text.strip() else []
        return f"{neg_prefix}({pred_name}[{','.join(resolved)}])", objects

    op_eq = re.fullmatch(
        r'\(>\[([^\[\],\s]+)\]\(([^\[\]()]+)\[([^\[\]]*)\]\)\(=\[([^\[\],\s]+),([^\[\],\s]+)\]\)\)',
        current,
    )
    if op_eq and operator_output_indices:
        z_var, op_name, op_args_str, eq_lhs, eq_rhs = (
            op_eq.group(1),
            op_eq.group(2),
            op_eq.group(3),
            op_eq.group(4),
            op_eq.group(5),
        )
        out_idx = operator_output_indices.get(op_name)
        op_args = [a.strip() for a in op_args_str.split(',')] if op_args_str.strip() else []
        if (
            out_idx is not None
            and 0 <= out_idx < len(op_args)
            and z_var not in var_map
            and op_args[out_idx] == z_var
            and op_args.count(z_var) == 1
        ):
            if eq_lhs == z_var and eq_rhs != z_var:
                target = eq_rhs
            elif eq_rhs == z_var and eq_lhs != z_var:
                target = eq_lhs
            else:
                return None
            resolved_target = resolve_token(target)
            resolved_op_args = [
                resolved_target if idx == out_idx else resolve_token(a)
                for idx, a in enumerate(op_args)
            ]
            return f"({op_name}[{','.join(resolved_op_args)}])", objects

    return None


def _enumerated_object_defining_facts(
    observed_sets,
    observed_rels,
    defines_equality,
    defines_empty=False,
    defines_empty_relation=False,
    defines_subset=False,
):
    """@brief Generate complete defining facts for observed canonical set and relation objects.

    @details
    Emits exact finite-model facts for every canonical set (`in`, `EnumerationSet1`,
    plus `EnumerationSet2`/`EnumerationSet3` when sets of cardinality >= 2/3 appear,
    `subset`/`!subset` across all ordered pairs of observed sets when @p defines_subset
    is enabled, and `empty`/`!empty` when @p defines_empty is enabled) and relation
    (`in2`, `EnumerationRelationSet1`, plus positive `EnumerationRelationSet2`/
    `EnumerationRelationSet3` rows, and `emptyRelation`/`!emptyRelation` when
    @p defines_empty_relation is enabled) over the active numeric domain of each
    object category. The empty canonical tokens `'set_empty'` and `'rel_empty'`
    carry empty content `frozenset()`: `!(in[...])`, `!(EnumerationSet*[...])`,
    `!(in2[...])`, `!(EnumerationRelationSet1[...])`, and (when @p defines_equality
    is true) reflexive `=` / pairwise `!=` are emitted unconditionally whenever
    the empty token appears in @p observed_sets or @p observed_rels, while
    `(empty[set_empty])`/`!(empty[...])` are gated on @p defines_empty,
    `(emptyRelation[rel_empty])`/`!(emptyRelation[...])` are gated on
    @p defines_empty_relation, and `(subset[...])`/`!(subset[...])` over
    @p observed_sets are gated on @p defines_subset. Returns an empty list when
    neither dictionary is populated.

    @param observed_sets Mapping `canon_name -> frozenset[int]` within the table bound.
    @param observed_rels Mapping `canon_name -> frozenset[tuple[int, int]]` within the table bound.
    @param defines_equality Whether the main batch declares `=`.
    @param defines_empty Whether the main batch declares `empty`.
    @param defines_empty_relation Whether the main batch declares `emptyRelation`.
    @param defines_subset Whether the main batch declares `subset`.
    @return Deterministic list of positive and negated defining facts.
    @invariant `'set_empty'` has zero elements and every other observed set has
               cardinality >= 1; `'rel_empty'` has zero pairs and every other
               observed relation has cardinality >= 1 (all asserted).
    """
    facts = []

    if observed_sets:
        for name, elems in observed_sets.items():
            if name == 'set_empty':
                assert len(elems) == 0, f"set_empty must have empty content, got {elems}"
            else:
                assert len(elems) >= 1, f"empty observed set {name}"
        set_domain = sorted({e for elems in observed_sets.values() for e in elems})
        has_size2 = any(len(elems) >= 2 for elems in observed_sets.values())
        has_size3 = any(len(elems) >= 3 for elems in observed_sets.values())
        sorted_set_names = sorted(observed_sets)

        for name in sorted_set_names:
            elems = observed_sets[name]
            if defines_empty:
                prefix = '' if len(elems) == 0 else '!'
                facts.append(f"{prefix}(empty[{name}])")
            for x in set_domain:
                prefix = '' if x in elems else '!'
                facts.append(f"{prefix}(in[{_format_element_token(x)},{name}])")
            for a in set_domain:
                prefix = '' if elems == {a} else '!'
                facts.append(f"{prefix}(EnumerationSet1[{_format_element_token(a)},{name}])")
            if has_size2:
                for a, b in itertools.product(set_domain, repeat=2):
                    prefix = '' if elems == {a, b} else '!'
                    facts.append(f"{prefix}(EnumerationSet2[{_format_element_token(a)},{_format_element_token(b)},{name}])")
            if has_size3:
                for a, b, c in itertools.product(set_domain, repeat=3):
                    prefix = '' if elems == {a, b, c} else '!'
                    facts.append(f"{prefix}(EnumerationSet3[{_format_element_token(a)},{_format_element_token(b)},{_format_element_token(c)},{name}])")

        if defines_subset:
            for n1 in sorted_set_names:
                elems1 = observed_sets[n1]
                for n2 in sorted_set_names:
                    prefix = '' if elems1 <= observed_sets[n2] else '!'
                    facts.append(f"{prefix}(subset[{n1},{n2}])")

        if defines_equality:
            for name in sorted_set_names:
                facts.append(f"(=[{name},{name}])")
            for idx, n1 in enumerate(sorted_set_names):
                for n2 in sorted_set_names[idx + 1:]:
                    facts.append(f"!(=[{n1},{n2}])")

    if observed_rels:
        for name, pairs in observed_rels.items():
            if name == 'rel_empty':
                assert len(pairs) == 0, f"rel_empty must have empty content, got {pairs}"
            else:
                assert len(pairs) >= 1, f"empty observed relation {name}"
        rel_domain = sorted({v for pairs in observed_rels.values() for pair in pairs for v in pair})
        sorted_rel_names = sorted(observed_rels)

        for name in sorted_rel_names:
            pairs = observed_rels[name]
            if defines_empty_relation:
                prefix = '' if len(pairs) == 0 else '!'
                facts.append(f"{prefix}(emptyRelation[{name}])")
            for x, y in itertools.product(rel_domain, repeat=2):
                prefix = '' if (x, y) in pairs else '!'
                facts.append(f"{prefix}(in2[{_format_element_token(x)},{_format_element_token(y)},{name}])")
            for a, b in itertools.product(rel_domain, repeat=2):
                prefix = '' if pairs == {(a, b)} else '!'
                facts.append(f"{prefix}(EnumerationRelationSet1[{_format_element_token(a)},{_format_element_token(b)},{name}])")
            if len(pairs) in (2, 3):
                k = len(pairs)
                flat = ','.join(f'{_format_element_token(a)},{_format_element_token(b)}' for a, b in sorted(pairs))
                facts.append(f"(EnumerationRelationSet{k}[{flat},{name}])")

        if defines_equality:
            for name in sorted_rel_names:
                facts.append(f"(=[{name},{name}])")
            for idx, n1 in enumerate(sorted_rel_names):
                for n2 in sorted_rel_names[idx + 1:]:
                    facts.append(f"!(=[{n1},{n2}])")

    return facts


def _uniquely_definable_object_negations(filtered_facts, main_config, observed_sets, observed_rels):
    """@brief Complete negative facts for uniquely definable set/relation outputs.

    @details
    Inspects every predicate in @p main_config declaring a single
    `uniquely_definable` argument whose definition set is enumerated set
    (`"P(1)"`) or binary relation (`"P(x(1)(1))"`). For each proved positive
    fact `(pred[a_0,...,a_{k-1}])` in @p filtered_facts whose unique-output
    argument sits in the sort's observed object domain (`sorted(observed_sets)`
    or `sorted(observed_rels)`), emits `!(pred[...other...])` for every other
    observed object of that sort (`other != a_{ud_idx}`). Multi-valued numeric
    slots (definition set `"(1)"`) and predicates with zero or multiple
    `uniquely_definable` arguments are skipped.

    @param filtered_facts Sequence of ground facts collected for one table bound.
    @param main_config Parsed main batch configuration object supplying
           `uniquely_definable` and `definition_sets`.
    @param observed_sets Mapping of canonical observed set names (`set_*`) for
           the active bound.
    @param observed_rels Mapping of canonical observed relation names (`rel_*`)
           for the active bound.
    @return Deterministic list of negated facts derived by output uniqueness.
    @invariant Does not emit contradictions silently; downstream insertion
               asserts no opposite positive fact exists.
    """
    domain_by_def_set = {
        "P(1)": sorted(observed_sets),
        "P(x(1)(1))": sorted(observed_rels),
    }
    ud_specs = {}
    for name in main_config:
        entry = main_config[name]
        ud_indices = getattr(entry, "indices_uniquely_definable", ())
        def_sets = getattr(entry, "definition_sets", None)
        if len(ud_indices) != 1 or not isinstance(def_sets, dict):
            continue
        ud_idx = ud_indices[0]
        ds_entry = def_sets.get(str(ud_idx + 1))
        if ds_entry is None:
            continue
        domain = domain_by_def_set.get(ds_entry[0])
        if not domain:
            continue
        ud_specs[name] = (ud_idx, domain, set(domain), entry.arity)

    if not ud_specs:
        return []

    negated = []
    for fact in filtered_facts:
        if fact.startswith("!"):
            continue
        match = re.fullmatch(r"\(([^\[\]()]+)\[([^\[\]]*)\]\)", fact)
        if not match:
            continue
        pred, args_str = match.group(1), match.group(2)
        spec = ud_specs.get(pred)
        if spec is None:
            continue
        ud_idx, domain, domain_set, expected_arity = spec
        args = args_str.split(",") if args_str else []
        assert len(args) == expected_arity, (
            f"{pred}: expected {expected_arity} arguments in {fact}, got {len(args)}"
        )
        cur_out = args[ud_idx]
        if cur_out not in domain_set:
            continue
        for other in domain:
            if other == cur_out:
                continue
            other_args = list(args)
            other_args[ud_idx] = other
            negated.append(f"!({pred}[{','.join(other_args)}])")
    return negated


def _reflexive_equalities(value_names, n):
    """
    @brief The equality x = x for every number of one fact table.

    @details
    The incubator's conjecturer skips x = x as a tautology, so its theorem list
    holds no positive equality. For a batch whose configuration defines `=`,
    the converter adds one raw row `(=[iK,iK])` per number K of the table;
    `_expand_with_copies` then writes it under every pair of names, so
    `(=[i2,j2])` joins `(=[i2,i2])`: different names of one number are equal.

    @param value_names The anchor's number names (`i0`, `i1`, ...).
    @param n Largest number of the table, or None for every number.
    @return The raw rows in increasing number order.
    """
    numbers = sorted(int(name[1:]) for name in value_names)
    return [f'(=[i{k},i{k}])' for k in numbers if n is None or k <= n]


def _make_anchor_with_copies(anchor_expr, value_names):
    val_to_num = {}
    for v in value_names:
        mt = re.match(r'i(\d+)$', v)
        if mt:
            val_to_num[v] = int(mt.group(1))

    def replacer(match):
        content = match.group(1)
        args = content.split(',')
        new_args = []
        for a in args:
            if a in val_to_num:
                new_args.append(f'j{val_to_num[a]}')
            else:
                new_args.append(a)
        return '[' + ','.join(new_args) + ']'

    return re.sub(r'\[([^\]]+)\]', replacer, anchor_expr)


def _anchor_numbers(anchor_expr):
    """
    @brief The numbers a main anchor names.

    @details
    The anchor writes its number arguments as `i<k>`: `(AnchorFTA[N,i0,s,+,*,i1,i2,id])`
    names 0, 1 and 2. Every counterexample-filter rule holds the anchor premise,
    and the anchor's fact binds one name of each of these numbers, so a
    conjecture's own variables have one name fewer of them than of the others.

    @param anchor_expr The main anchor's short MPL with its number names.
    @return The set of numbers the anchor names.
    @invariant An anchor that names no number asserts.
    """
    numbers = {int(m) for m in re.findall(r'\bi(\d+)\b', anchor_expr)}
    assert numbers, f"the main anchor {anchor_expr} names no number"
    return numbers


def _anchor_copy_letter(letters):
    """
    @brief The extra copy letter of the anchor's numbers.

    @details
    The letter after the last letter of the batch's copy letters: `l` after
    `i, j, k`, `k` after `i, j`. Only the numbers the main anchor names take it
    (`_expand_with_copies`), so their names match a conjecture's own variables
    as often as the names of any other number do.

    @param letters The batch's copy letters (`fact_variable_kinds`, or i, j, k when empty).
    @return The extra letter.
    @invariant A letter beyond `z`, or one the batch already uses, asserts.
    """
    letter = chr(ord(max(letters)) + 1)
    assert 'a' <= letter <= 'z' and letter not in letters, \
        f"no free copy letter after {sorted(letters)} for the anchor's numbers"
    return letter


def _expand_with_copies(raw_facts, value_names, operator_names, max_j,
                        variable_kinds=None, anchor_numbers=None, anchor_letter=None):
    """
    @brief Write every fact in every letter combination of its value positions.

    @details
    Non-operator rows take every combination. Operator rows take only the
    combinations that contain an `i` name and give pairwise distinct names;
    when none qualifies (a number at three positions with two letters, e.g.
    0+0=0), the row is kept in its all-i form. An operator row whose number
    positions all hold one number (0+0=0, 0*0=0, 1*1=1, s(x)!=x) also keeps its
    all-i form beside its distinct-name copies: a conjecture rule copy that
    names that number once at every position matches only that form. No
    letter other than `i` may occur more than `max_j` times in one row. With
    `anchor_numbers` and
    `anchor_letter`, a value position holding one of the anchor's numbers may
    also take `anchor_letter`: the anchor's fact takes one name of each anchor
    number in every filter rule, so those numbers get one copy more.

    @param raw_facts Fact rows with `i<k>` number names.
    @param value_names The anchor's number names (`i0`, `i1`, ...).
    @param operator_names MPL names with input and output arguments.
    @param max_j Most occurrences of one letter other than `i` in a row.
    @param variable_kinds The copy letters; None means i, j, k.
    @param anchor_numbers Numbers that also take `anchor_letter`, or None.
    @param anchor_letter The extra letter (`_anchor_copy_letter`), or None.
    @return The written rows in first-written order, without duplicates.
    @invariant `anchor_numbers` and `anchor_letter` are both given or both None.
    """
    assert (anchor_numbers is None) == (anchor_letter is None),         "the anchor's numbers and their extra letter come together"
    val_to_num = {}
    for v in value_names:
        mt = re.match(r'i(\d+)$', v)
        if mt:
            val_to_num[v] = int(mt.group(1))

    expanded = []
    seen = set()

    def add(atom):
        if atom not in seen:
            seen.add(atom)
            expanded.append(atom)

    for fact in raw_facts:
        is_neg = fact.startswith('!')
        expr = fact[1:] if is_neg else fact

        match = re.match(r'\(([^\[]+)\[([^\]]+)\]\)', expr)
        if not match:
            add(fact)
            continue

        name = match.group(1)
        args = match.group(2).split(',')
        is_operator = name in operator_names

        # Find value positions
        value_positions = []
        for i, arg in enumerate(args):
            if arg in val_to_num:
                value_positions.append((i, val_to_num[arg]))

        if not value_positions:
            add(fact)
            continue

        # Check if any value nums repeat
        value_nums = [vnum for _, vnum in value_positions]
        has_repeat = len(set(value_nums)) < len(value_nums)

        # Determine which positions need j-copies
        # If no repeat: only generate j-copies for elements that are in the
        # main anchor (j0, j1) — needed for anchor matching variety
        # If repeat: all elements can get j-copies to break repetition
        # All elements get j-copies — needed for cross-fact variable sharing
        # in generateEncodedRequests (j2 in P1 must match j2 in P2)
        kinds = variable_kinds if variable_kinds else ['i', 'j', 'k']
        kinds_per_pos = [kinds + [anchor_letter]
                         if anchor_numbers is not None and vnum in anchor_numbers else kinds
                         for _, vnum in value_positions]

        emitted = False
        for combo in itertools.product(*kinds_per_pos):
            new_args = list(args)
            for idx, (pos, vnum) in enumerate(value_positions):
                new_args[pos] = f'{combo[idx]}{vnum}'

            kinds_list = list(combo)

            # At least one 'i' for operators
            if is_operator and 'i' not in kinds_list:
                continue
            # Max copy count per non-i kind
            skip = False
            for k in set(kinds_list):
                if k != 'i' and kinds_list.count(k) > max_j:
                    skip = True
                    break
            if skip:
                continue

            # Distinct check: all value arg names must be unique (operators)
            if is_operator:
                value_vars = [new_args[pos] for pos, _ in value_positions]
                if len(set(value_vars)) != len(value_vars):
                    continue

            atom = f'({name}[{",".join(new_args)}])'
            if is_neg:
                atom = '!' + atom
            add(atom)
            emitted = True

        # The letters cannot give this operator row pairwise distinct names:
        # keep the true fact in its all-i form instead of dropping it. An
        # operator row whose number positions all hold one number keeps its
        # all-i form beside the distinct-name copies: a conjecture rule copy
        # that names that number once at every position (a merged copy, or an
        # all-equal instance) matches only it.
        one_number = is_operator and len(value_nums) > 1 and len(set(value_nums)) == 1
        if not emitted or one_number:
            assert is_operator, f"non-operator row {fact} produced no copy"
            add(fact)

    return expanded


def convert_incubator_theorems(tag, config_path=None, theorems_dir=None,
                                out_dir=None, main_tag=None, processed_dir=None,
                                incubator_config_paths=None):
    """@brief Convert a family's incubator proofs into counterexample facts.

    @details
    Read the actual first main batch's anchor and operator declarations, plus
    any precursor incubator configurations so per-incubator operator flags
    (`incubator_equality_head`, `allow_special_shapes`) govern equality-head
    extraction. A numbered first batch keeps the family's fact filenames and
    incubator configuration, so splitting a batch does not change its fact
    conversion.

    @param tag Incubator family base, without a numeric batch suffix.
    @param config_path Incubator configuration, or the family's first config.
    @param theorems_dir Incubator theorem directory retained by the interface.
    @param out_dir Destination for the family's counterexample fact files;
           the run's ``simple_facts`` when omitted.
    @param main_tag Actual first main batch, or the unsuffixed family base.
    @param processed_dir The incubator's processed graph, whose
           ``global_theorem_list.txt`` names the proved facts; the run's
           ``incubator/processed_proof_graph`` when omitted.
    @param incubator_config_paths Optional sequence of precursor incubator
           configuration paths whose operator flags override equality-head
           extraction; defaults to ``[config_path]``.
    @return Paths of the generated counterexample fact files.
    @invariant The selected main batch belongs to the incubator family.
    """
    main_tag = tag if main_tag is None else main_tag
    assert tag and main_tag.startswith(tag), (tag, main_tag)
    if config_path is None:
        # Each tag has its big incubator batch `ConfigIncubator<tag>1.json`
        # (anchor AnchorIncubator8, AnchorIncubator11 or AnchorIncubator15) and may have an AI3
        # mirror at suffix 2 plus a rung-1 batch at suffix 3 (Gauss). The big
        # batch is loaded here because its anchor argument list (N, i0, s, +,
        # *, i1, i2, id, i3, ... up to i8 or i11) is a strict superset of the
        # AI3 9-slot list, so its arg-index -> slot-name map covers theorems
        # from every incubator batch of the tag — AI3 theorems only ever
        # reference indices 1..9 and those agree with the big mapping by
        # construction.
        config_path = batch_config_path(f"Incubator{tag}1")
    if theorems_dir is None:
        theorems_dir = output_folder("incubator/theorems")
    if out_dir is None:
        out_dir = output_folder("simple_facts")
    if processed_dir is None:
        processed_dir = output_folder("incubator/processed_proof_graph")

    config = configuration_reader(config_path)
    if incubator_config_paths is None:
        incubator_configs = [config]
    else:
        base_resolved = Path(config_path).resolve()
        incubator_configs = [
            config if Path(path).resolve() == base_resolved else configuration_reader(path)
            for path in incubator_config_paths
        ]
    arg_map = _get_anchor_arg_map(config)
    arg_maps_by_anchor = {
        expression_utils.get_anchor_name(inc_cfg): _get_anchor_arg_map(inc_cfg)
        for inc_cfg in incubator_configs
    }
    non_natural_names = sorted({
        tok for inc_cfg in incubator_configs for tok in _get_non_natural_names(inc_cfg)
    })
    value_names = _get_value_names(config)

    # Read from global theorem list (has method column) instead of theorems.txt
    # Only use 'direct' and 'incubator back reformulation' methods
    _ALLOWED_METHODS = {"single chapter proof", "incubator back reformulation"}
    gtl_path = Path(processed_dir) / "global_theorem_list.txt"
    if not gtl_path.exists():
        print(f"Warning: {gtl_path} not found.")
        return []

    main_config_path = batch_config_path(main_tag)
    main_config = configuration_reader(main_config_path)
    operator_names = _get_operator_names(main_config)
    operator_output_indices = _get_operator_output_indices(main_config, incubator_configs)
    defines_equality = main_config.get('=') is not None
    defines_empty = main_config.get('empty') is not None
    defines_empty_relation = main_config.get('emptyRelation') is not None
    defines_subset = main_config.get('subset') is not None
    main_anchor_name = expression_utils.get_anchor_name(main_config)

    raw_facts = []
    raw_seen = set()
    observed_sets = {}
    observed_rels = {}
    with open(gtl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            method = parts[1]
            if method not in _ALLOWED_METHODS:
                continue
            theorem = parts[0]
            thm_anchor, head, is_neg = _extract_anchor_and_head(theorem)
            if head is None:
                continue
            assert thm_anchor in arg_maps_by_anchor, (
                f"unconfigured incubator anchor {thm_anchor!r} in theorem list"
            )
            line_arg_map = arg_maps_by_anchor[thm_anchor]
            # CE-filter consumes atomic-head facts plus ground set/relation facts
            # instantiated from leading enumeration binders. Drop all other
            # implications, negated implications, and conjunctions.
            if head.startswith('(&'):
                continue
            if head.startswith('(>'):
                if is_neg:
                    continue
                extracted = _extract_enumerated_fact(head, line_arg_map, operator_output_indices)
                if extracted is None:
                    continue
                symbolic, objects = extracted
                for canon_name, kind, content in objects:
                    target_dict = observed_sets if kind == 'set' else observed_rels
                    if canon_name in target_dict:
                        assert target_dict[canon_name] == content, (
                            f"mismatched content for {canon_name}: {target_dict[canon_name]} vs {content}"
                        )
                    else:
                        target_dict[canon_name] = content
            else:
                symbolic = _replace_args(head, line_arg_map)
                if is_neg:
                    symbolic = '!' + symbolic
            assert _opposite_fact(symbolic) not in raw_seen, (
                f"contradictory fact extracted: {symbolic}"
            )
            if symbolic not in raw_seen:
                raw_seen.add(symbolic)
                raw_facts.append(symbolic)

    max_j = 2
    variable_kinds = config.parameters.fact_variable_kinds or None

    main_anchor_expr = main_config[main_anchor_name].short_mpl_raw
    anchor_numbers = None
    anchor_letter = None
    if config.parameters.anchor_fact_letter:
        anchor_numbers = _anchor_numbers(main_anchor_expr)
        anchor_letter = _anchor_copy_letter(variable_kinds or ['i', 'j', 'k'])
    # A table with the one letter i names every number once: the anchor's
    # fact keeps its own names and is written once, without a copy row. The
    # counterexample filter then installs every conjecture under its anchor
    # with complete rule copies, and no fact needs a second name.
    one_name = variable_kinds == ['i']
    assert not (one_name and config.parameters.anchor_fact_letter), \
        "a one-name fact table gives the anchor's numbers no extra letter"
    anchor_with_copies = main_anchor_expr if one_name \
        else _make_anchor_with_copies(main_anchor_expr, value_names)
    # The i-version (no j-rewrite) is written alongside the j-version: the
    # counterexample filter fixes a conjecture's anchor slots to the i names
    # (slot 2 -> "i0", slot 6 -> "i1" etc.; `ceReadJoinRule` in
    # `inference/ce_fact_join.hpp`); in those names the anchor fact reads
    # (AnchorPeano[N,i0,s,+,*,i1]). See peano_filter_design_decisions.md D-rtf-2.
    anchor_i_version = main_anchor_expr

    sfp = config.parameters.simple_facts_parameters
    if not sfp:
        sfp = [None]

    os.makedirs(out_dir, exist_ok=True)
    out_paths = []

    for n in sfp:
        if n is not None:
            filtered = [f for f in raw_facts if _max_element_in_fact(f) <= n]
        else:
            filtered = list(raw_facts)
        if defines_equality:
            filtered = filtered + _reflexive_equalities(value_names, n)
        if non_natural_names:
            assert len(non_natural_names) <= 1, (
                f"pairwise distinctness across multiple non-natural witnesses requires proved theorem support: {non_natural_names}"
            )
            anchor_set_name = arg_map['1']
            nat_numbers = sorted(int(name[1:]) for name in value_names)
            nat_in_bound = [f'i{k}' for k in nat_numbers if n is None or k <= n]
            extra_witness_facts = []
            for nm in non_natural_names:
                extra_witness_facts.append(f"!(in[{nm},{anchor_set_name}])")
                if defines_equality:
                    extra_witness_facts.append(f"(=[{nm},{nm}])")
                    for nat in nat_in_bound:
                        extra_witness_facts.append(f"!(=[{nm},{nat}])")
            if defines_equality:
                for idx, nm1 in enumerate(non_natural_names):
                    for nm2 in non_natural_names[idx + 1:]:
                        extra_witness_facts.append(f"!(=[{nm1},{nm2}])")
            existing = set(filtered)
            for fact in extra_witness_facts:
                assert _opposite_fact(fact) not in existing, (
                    f"contradictory non-natural witness fact for bound {n}: {fact}"
                )
                if fact not in existing:
                    existing.add(fact)
                    filtered.append(fact)
        if n is not None:
            n_sets = {name: elems for name, elems in observed_sets.items() if not elems or max(elems) <= n}
            n_rels = {
                name: pairs
                for name, pairs in observed_rels.items()
                if not pairs or max(max(a, b) for a, b in pairs) <= n
            }
        else:
            n_sets = observed_sets
            n_rels = observed_rels
        defining = _enumerated_object_defining_facts(
            n_sets,
            n_rels,
            defines_equality,
            defines_empty=defines_empty,
            defines_empty_relation=defines_empty_relation,
            defines_subset=defines_subset,
        )
        filtered_seen = set(filtered)
        for fact in defining:
            assert _opposite_fact(fact) not in filtered_seen, (
                f"contradictory defining fact for bound {n}: {fact}"
            )
            if fact not in filtered_seen:
                filtered_seen.add(fact)
                filtered.append(fact)

        uniqueness_negated = _uniquely_definable_object_negations(
            filtered,
            main_config,
            n_sets,
            n_rels,
        )
        for fact in uniqueness_negated:
            assert _opposite_fact(fact) not in filtered_seen, (
                f"contradictory uniqueness fact for bound {n}: {fact}"
            )
            if fact not in filtered_seen:
                filtered_seen.add(fact)
                filtered.append(fact)

        expanded = _expand_with_copies(filtered, value_names, operator_names, max_j,
                                       variable_kinds=variable_kinds,
                                       anchor_numbers=anchor_numbers, anchor_letter=anchor_letter)

        # Equality-mirror expansion. The CE filter's contradiction check at
        # `prover.cpp::addExprToMemoryBlock` is string-direction-sensitive
        # for `(=[a, b])` — it only matches the negation against the exact
        # text in the LB's `intKnownStatements`. The incubator's conjecturer
        # enumerates only the canonical direction (e.g. `!(=[i0, i1])` but
        # not `!(=[i1, i0])`), and `_expand_with_copies` does not treat `=`
        # as an "operator" (no `output_args` for `=` in main config) so it
        # never adds the symmetric copy. Result: survivors whose head is
        # `(=[i1, i_k])` (constant on the LEFT, bound on the RIGHT) cannot
        # be refuted because `!(=[i1, i_k])` is missing from the LB.
        # This block computes the symmetric closure over `=` and `!=` facts
        # in the expanded set — adds `(=[b, a])` whenever `(=[a, b])` is
        # present and similarly for the negated form. Soundness: `=` is
        # symmetric in standard logic, so the mirror is a logical
        # consequence of the original — no new information, just the same
        # information in the form the CE-filter probe needs.
        # See peano_filter_design_decisions.md D-rtf-3.
        seen_mirror = set(expanded)
        mirrors = []
        for fact in expanded:
            m = re.match(r"^(!?)\(=\[([^,\]]+),([^,\]]+)\]\)$", fact)
            if not m:
                continue
            neg, a, b = m.group(1), m.group(2), m.group(3)
            if a == b:
                continue  # `(=[x, x])` is trivially equal to itself; no mirror needed
            mirror = f"{neg}(=[{b},{a}])"
            if mirror not in seen_mirror:
                seen_mirror.add(mirror)
                mirrors.append(mirror)
        expanded = expanded + mirrors

        suffix = f"_{n}" if n is not None else ""
        out_path = os.path.join(out_dir, f"simple_facts_{tag.lower()}{suffix}.txt")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(anchor_with_copies + "\n")
            if anchor_i_version != anchor_with_copies:
                f.write(anchor_i_version + "\n")
            for fact in expanded:
                f.write(fact + "\n")

        print(f"Facts multiplier applied.")
        out_paths.append(out_path)

    return out_paths


if __name__ == "__main__":
    require_assertions("incubator_to_simple_facts.py")
    convert_incubator_theorems("Peano")
