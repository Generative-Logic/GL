# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Direct unit tests for the counterexample fact-table name copies."""

import dataclasses
import sys
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "python"))

import incubator_to_simple_facts as generator  # noqa: E402

VALUES = {f'i{k}' for k in range(9)}
OPERATORS = frozenset({'in2', 'in3'})


def expand(row, kinds):
    return generator._expand_with_copies([row], VALUES, OPERATORS, 2, variable_kinds=kinds)


class ExpandWithCopiesTests(unittest.TestCase):
    def test_triple_repeat_operator_row_keeps_its_all_i_form_with_two_letters(self):
        self.assertEqual(expand('(in3[i0,i0,i0,+])', ['i', 'j']), ['(in3[i0,i0,i0,+])'])
        self.assertEqual(expand('(in3[i1,i1,i1,*])', ['i', 'j']), ['(in3[i1,i1,i1,*])'])
        self.assertEqual(expand('!(in3[i2,i2,i2,+])', ['i', 'j']), ['!(in3[i2,i2,i2,+])'])

    def test_one_number_operator_row_keeps_its_all_i_form_beside_three_letter_copies(self):
        rows = expand('(in3[i0,i0,i0,+])', ['i', 'j', 'k'])
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[-1], '(in3[i0,i0,i0,+])')
        self.assertIn('(in3[i0,j0,k0,+])', rows)
        successor = expand('!(in2[i3,i3,s])', ['i', 'j', 'k'])
        self.assertEqual(sorted(successor), ['!(in2[i3,i3,s])', '!(in2[i3,j3,s])', '!(in2[i3,k3,s])',
                                             '!(in2[j3,i3,s])', '!(in2[k3,i3,s])'])

    def test_distinct_and_pair_repeat_operator_rows_are_unchanged(self):
        self.assertEqual(len(expand('(in3[i2,i1,i3,+])', ['i', 'j'])), 7)
        rows = expand('(in3[i2,i1,i2,*])', ['i', 'j'])
        self.assertEqual(len(rows), 4)
        self.assertNotIn('(in3[i2,i1,i2,*])', rows)

    def test_reflexive_equalities_cover_every_number_of_the_table(self):
        self.assertEqual(generator._reflexive_equalities({'i0', 'i2', 'i1', 'i10'}, 2),
                         ['(=[i0,i0])', '(=[i1,i1])', '(=[i2,i2])'])
        self.assertEqual(len(generator._reflexive_equalities(VALUES, None)), 9)

    def test_reflexive_equality_takes_every_pair_of_names(self):
        self.assertEqual(sorted(expand('(=[i2,i2])', ['i', 'j'])),
                         ['(=[i2,i2])', '(=[i2,j2])', '(=[j2,i2])', '(=[j2,j2])'])
        self.assertEqual(len(expand('(=[i2,i2])', ['i', 'j', 'k'])), 9)

    def test_non_operator_rows_take_every_letter_combination(self):
        self.assertEqual(len(expand('!(=[i4,i5])', ['i', 'j'])), 4)
        self.assertIn('(preorder[N,+,i4,i4])', expand('(preorder[N,+,i4,i4])', ['i', 'j']))


class AnchorLetterTests(unittest.TestCase):
    @staticmethod
    def anchored(row, max_j=2, kinds=('i', 'j', 'k'), letter='l'):
        return generator._expand_with_copies([row], VALUES, OPERATORS, max_j, variable_kinds=list(kinds),
                                             anchor_numbers={0, 1, 2}, anchor_letter=letter)

    def test_anchor_numbers_take_one_letter_more(self):
        zero = self.anchored('(in3[i0,i0,i0,+])')
        self.assertIn('(in3[i0,k0,l0,+])', zero)
        self.assertIn('(in3[i0,i0,i0,+])', zero)
        self.assertEqual(len(zero), 19)
        self.assertEqual(sorted(self.anchored('(in3[i3,i4,i7,+])')),
                         sorted(expand('(in3[i3,i4,i7,+])', ['i', 'j', 'k'])))
        self.assertIn('(preorder[N,+,l1,i4])', self.anchored('(preorder[N,+,i1,i4])'))
        self.assertNotIn('(preorder[N,+,i1,l4])', self.anchored('(preorder[N,+,i1,i4])'))

    def test_extra_letter_obeys_the_copy_cap(self):
        rows = self.anchored('!(=[i1,i1])', max_j=1, kinds=('i', 'j'), letter='k')
        self.assertEqual(len(rows), 7)
        self.assertNotIn('!(=[k1,k1])', rows)
        self.assertIn('!(=[j1,k1])', rows)

    def test_anchor_numbers_and_letter(self):
        self.assertEqual(generator._anchor_numbers('(AnchorFTA[N,i0,s,+,*,i1,i2,id])'), {0, 1, 2})
        self.assertEqual(generator._anchor_numbers('(AnchorPeano[N,i0,s,+,*,i1])'), {0, 1})
        self.assertEqual(generator._anchor_copy_letter(['i', 'j', 'k']), 'l')
        self.assertEqual(generator._anchor_copy_letter(['i', 'j']), 'k')

    def test_anchor_without_numbers_or_free_letter_asserts(self):
        with self.assertRaises(AssertionError):
            generator._anchor_numbers('(AnchorX[N,s,+])')
        with self.assertRaises(AssertionError):
            generator._anchor_copy_letter(['i', 'j', 'z'])
        with self.assertRaises(AssertionError):
            generator._expand_with_copies(['(in3[i0,i0,i0,+])'], VALUES, OPERATORS, 2,
                                          anchor_numbers={0}, anchor_letter=None)


class ExtractHeadEqualityWrapperTests(unittest.TestCase):
    def test_extracts_direct_and_diagonal_equality_wrapped_existence_heads(self):
        anchor = "(>[1,2,3,4,5,6](AnchorIncubator15[1,2,3,4,5,6])"
        self.assertEqual(
            generator._extract_head(anchor + "(existence12[1,4,5,2,6]))"),
            ("(existence12[1,4,5,2,6])", False),
        )
        self.assertEqual(
            generator._extract_head(anchor + "!(existence12[1,4,5,2,6]))"),
            ("(existence12[1,4,5,2,6])", True),
        )
        # Diagonal wrapper with lhs == w and rhs == k, plus end-to-end arg replacement.
        wrapped = anchor + "(>[12](=[12,2])!(existence12[1,4,5,2,12])))"
        head, is_neg = generator._extract_head(wrapped)
        self.assertEqual((head, is_neg), ("(existence12[1,4,5,2,2])", True))
        arg_map = {'1': 'N', '2': 'i0', '4': '+', '5': '*'}
        self.assertEqual("!" + generator._replace_args(head, arg_map), "!(existence12[N,+,*,i0,i0])")
        # Flipped equality argument order (= [k, w]) and chained wrappers.
        self.assertEqual(
            generator._extract_head(anchor + "(>[12](=[2,12])(>[13](=[13,12])(existence12[1,4,5,12,13]))))"),
            ("(existence12[1,4,5,2,2])", False),
        )
        # Readable symbol names produced by global_theorem_list.txt (positive, negative, and nested).
        readable_anchor = "(>[N,i0,s,+,*,i1,i2,id,i3,i4,i5,i6,i7,i8,i9,i10,i11,i12,i13,i14,i15](AnchorIncubator15[N,i0,s,+,*,i1,i2,id,i3,i4,i5,i6,i7,i8,i9,i10,i11,i12,i13,i14,i15])"
        self.assertEqual(
            generator._extract_head(readable_anchor + "(>[v1](=[v1,i4])(existence16[N,+,*,i4,v1])))"),
            ("(existence16[N,+,*,i4,i4])", False),
        )
        self.assertEqual(
            generator._extract_head(readable_anchor + "(>[v1](=[v1,i0])!(existence16[N,+,*,i0,v1])))"),
            ("(existence16[N,+,*,i0,i0])", True),
        )
        self.assertEqual(
            generator._extract_head(readable_anchor + "(>[v1](=[v1,i2])(>[v2](=[v2,v1])(existence16[N,+,*,v1,v2]))))"),
            ("(existence16[N,+,*,i2,i2])", False),
        )

    def test_non_atomic_or_non_equality_implications_remain_skipped(self):
        anchor = "(>[1,2,3,4,5,6](AnchorIncubator15[1,2,3,4,5,6])"
        # Ordinary implication head is still returned starting with `(>` and skipped downstream.
        head, _ = generator._extract_head(anchor + "(>[12](in[12,1])!(existence12[1,4,5,2,12])))")
        self.assertTrue(head.startswith("(>"))
        # Equality wrapper around a compound implication is not peeled to an atom.
        nested, _ = generator._extract_head(anchor + "(>[12](=[12,2])(>[13](in[13,1])(P[12,13]))))")
        self.assertTrue(nested.startswith("(>"))
        # Missing anchor returns None.
        self.assertEqual(generator._extract_head("(existence12[1,2])"), (None, False))

    def test_peel_equality_wrappers_direct_positive_reflexive_and_negative_cases(self):
        # Single & chained positive/negative equality wrappers.
        self.assertEqual(
            generator._peel_equality_wrappers("(>[w](=[w,i3])(remainder[N,+,*,w,i3,w]))"),
            "(remainder[N,+,*,i3,i3,i3])",
        )
        self.assertEqual(
            generator._peel_equality_wrappers("(>[w1](=[i2,w1])(>[w2](=[w2,w1])!(existence16[N,+,*,w1,w2])))"),
            "!(existence16[N,+,*,i2,i2])",
        )
        # Reflexive equality binder (= [v1, v1]) is not a diagonal wrapper and passes through unchanged.
        reflexive = "(>[v1](=[v1,v1])(P[v1]))"
        self.assertEqual(generator._peel_equality_wrappers(reflexive), reflexive)
        # Non-atomic inner expression is returned unchanged.
        compound = "(>[v1](=[v1,i2])(>[v2](P[v1])(Q[v2])))"
        self.assertEqual(generator._peel_equality_wrappers(compound), compound)
        # Negative cases: duplicate equality binder variable and cyclic equality chain assert.
        with self.assertRaises(AssertionError):
            generator._peel_equality_wrappers("(>[v1](=[v1,i2])(>[v1](=[v1,i3])(P[v1])))")
        with self.assertRaises(AssertionError):
            generator._peel_equality_wrappers("(>[v1](=[v1,v2])(>[v2](=[v2,v1])(P[v1])))")

    def test_setting_gives_the_anchor_numbers_the_letter_after_the_batch_letters(self):
        real_reader = generator.configuration_reader

        def reader(path, on):
            config = real_reader(path)
            if Path(path).name.startswith('ConfigIncubator'):
                # The anchor letter belongs to tables with several letters.
                config.parameters = dataclasses.replace(config.parameters, fact_variable_kinds=['i', 'j'],
                                                        anchor_fact_letter=on)
            return config

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            theorem_list = root / 'files/incubator/processed_proof_graph/global_theorem_list.txt'
            theorem_list.parent.mkdir(parents=True)
            theorem_list.write_text('', encoding='utf-8')
            written = {}
            for on in (False, True):
                with patch.object(generator, 'PROJECT_ROOT', root), \
                        patch.object(generator, 'configuration_reader', side_effect=lambda p, on=on: reader(p, on)):
                    paths = generator.convert_incubator_theorems('Peano', out_dir=root / str(on),
                                                                 processed_dir=theorem_list.parent)
                written[on] = Path(paths[-1]).read_text(encoding='utf-8').split()
        self.assertNotIn('(=[i0,k0])', written[False])
        self.assertIn('(=[i0,k0])', written[True])
        self.assertIn('(=[k1,j1])', written[True])
        self.assertFalse(any('k2' in row for row in written[True]))

    def test_one_letter_table_names_every_number_once(self):
        real_reader = generator.configuration_reader

        def reader(path, kinds, letter):
            config = real_reader(path)
            if Path(path).name.startswith('ConfigIncubator'):
                config.parameters = dataclasses.replace(config.parameters, fact_variable_kinds=kinds,
                                                        anchor_fact_letter=letter)
            return config

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            theorem_list = root / 'files/incubator/processed_proof_graph/global_theorem_list.txt'
            theorem_list.parent.mkdir(parents=True)
            theorem_list.write_text('', encoding='utf-8')
            with patch.object(generator, 'PROJECT_ROOT', root), \
                    patch.object(generator, 'configuration_reader',
                                 side_effect=lambda p: reader(p, ['i'], False)):
                paths = generator.convert_incubator_theorems('Peano', out_dir=root / 'one',
                                                             processed_dir=theorem_list.parent)
            rows = Path(paths[-1]).read_text(encoding='utf-8').split()
            # The anchor's fact once, in its own names; x = x once per number; no copy name.
            self.assertEqual(sum(1 for row in rows if row.startswith('(AnchorPeano[')), 1)
            self.assertIn('(=[i2,i2])', rows)
            self.assertFalse(any(name in row for row in rows for name in ('j0', 'j1', 'j2', 'k0')))
            with patch.object(generator, 'PROJECT_ROOT', root), \
                    patch.object(generator, 'configuration_reader',
                                 side_effect=lambda p: reader(p, ['i'], True)):
                with self.assertRaises(AssertionError):
                    generator.convert_incubator_theorems('Peano', out_dir=root / 'bad',
                                                         processed_dir=theorem_list.parent)


class NumberedMainBatchTests(unittest.TestCase):
    def test_numbered_main_reads_its_config_and_preserves_family_facts(self):
        real_path = generator.batch_config_path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            theorem_list = root / 'files/incubator/processed_proof_graph/global_theorem_list.txt'
            theorem_list.parent.mkdir(parents=True)
            theorem_list.write_text('', encoding='utf-8')
            with patch.object(generator, 'PROJECT_ROOT', root):
                baseline = generator.convert_incubator_theorems('Peano', out_dir=root / 'baseline',
                                                                processed_dir=theorem_list.parent)
                with patch.object(generator, 'batch_config_path',
                                  side_effect=lambda tag: real_path('Peano' if tag == 'Peano1' else tag)) as paths:
                    numbered = generator.convert_incubator_theorems('Peano', main_tag='Peano1',
                                                                     out_dir=root / 'numbered',
                                                                     processed_dir=theorem_list.parent)
                self.assertIn(unittest.mock.call('Peano1'), paths.call_args_list)
                with patch.object(generator, 'batch_config_path',
                                  side_effect=lambda tag: real_path('Peano' if tag == 'PeanoD' else tag)) as dpaths:
                    suffixed = generator.convert_incubator_theorems('Peano', main_tag='PeanoD',
                                                                     out_dir=root / 'suffixed',
                                                                     processed_dir=theorem_list.parent)
                self.assertIn(unittest.mock.call('PeanoD'), dpaths.call_args_list)
            self.assertTrue(baseline)
            self.assertEqual([Path(p).name for p in baseline], [Path(p).name for p in numbered])
            self.assertEqual([Path(p).read_bytes() for p in baseline], [Path(p).read_bytes() for p in numbered])
            self.assertEqual([Path(p).name for p in baseline], [Path(p).name for p in suffixed])
            self.assertEqual([Path(p).read_bytes() for p in baseline], [Path(p).read_bytes() for p in suffixed])

    def test_another_family_is_rejected_before_reading(self):
        with patch.object(generator, 'configuration_reader') as reader:
            for bad_tag, bad_main in (('FTA', 'Gauss1'), ('', 'FTA1')):
                with self.assertRaises(AssertionError):
                    generator.convert_incubator_theorems(bad_tag, main_tag=bad_main)
            reader.assert_not_called()


class TestEnumeratedSetRelationFacts(unittest.TestCase):
    def test_get_operator_output_indices(self):
        class Entry:
            def __init__(
                self,
                input_args,
                indices_output_args,
                allow_special_shapes=False,
                incubator_equality_head=True,
                incubator_back_reformulation=True,
            ):
                self.input_args = input_args
                self.indices_output_args = indices_output_args
                self.allow_special_shapes = allow_special_shapes
                self.incubator_equality_head = incubator_equality_head
                self.incubator_back_reformulation = incubator_back_reformulation

        cfg = {
            'anchor_name': 'AnchorFTA',
            'in2': Entry(['a', 'P'], [1]),
            'appendToSequence': Entry(['b', 'c', 'P'], [3], incubator_equality_head=False),
            'backOff': Entry(['b', 'c', 'P'], [3], incubator_back_reformulation=False),
            'interval': Entry(['n', 'm'], []),
            'noInputs': Entry([], [0]),
            'multiOut': Entry(['a'], [1, 2]),
            'remainder': Entry(['N', 's', '+', 'a', 'b'], [5], allow_special_shapes=True),
        }
        self.assertEqual(
            generator._get_operator_output_indices(cfg),
            {'in2': 1},
        )

    def test_canonical_enum_object_positive_and_negative(self):
        self.assertEqual(
            generator._canonical_enum_object('EnumerationSet2', ['i1', 'i0']),
            ('set_0_1', 'set', frozenset({0, 1})),
        )
        self.assertEqual(
            generator._canonical_enum_object('EnumerationSet2', ['i0', 'i0']),
            ('set_0', 'set', frozenset({0})),
        )
        self.assertEqual(
            generator._canonical_enum_object(
                'EnumerationRelationSet2', ['i1', 'i0', 'i0', 'i0']
            ),
            ('rel_0_0_1_0', 'rel', frozenset({(0, 0), (1, 0)})),
        )
        with self.assertRaises(AssertionError):
            generator._canonical_enum_object('NotAnEnumSet1', ['i0'])
        with self.assertRaises(AssertionError):
            generator._canonical_enum_object('EnumerationSet0', [])
        with self.assertRaises(AssertionError):
            generator._canonical_enum_object('EnumerationSet2', ['i0'])
        with self.assertRaises(AssertionError):
            generator._canonical_enum_object('EnumerationRelationSet1', ['i0'])
        with self.assertRaises(AssertionError):
            generator._canonical_enum_object('EnumerationSet1', ['x'])

    def test_extract_enumerated_fact_positive_and_negative(self):
        arg_map = {'1': 'N', '2': 'i0', '4': '+', '6': 'i1', '7': 'i2'}
        op_indices = {'appendToSequence': 3, 'in2': 1}

        res1 = generator._extract_enumerated_fact(
            '(>[10](EnumerationSet1[2,10])(interval[1,4,2,2,10]))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res1,
            ('(interval[N,+,i0,i0,set_0])', [('set_0', 'set', frozenset({0}))]),
        )

        res2 = generator._extract_enumerated_fact(
            '(>[10](EnumerationRelationSet1[2,2,10])!(sequence[1,4,2,6,10]))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res2,
            ('!(sequence[N,+,i0,i1,rel_0_0])', [('rel_0_0', 'rel', frozenset({(0, 0)}))]),
        )

        res3 = generator._extract_enumerated_fact(
            '(>[10](EnumerationSet1[i0,10])(>[11](EnumerationSet2[i0,i1,11])(addToSet[10,i1,11])))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res3,
            (
                '(addToSet[set_0,i1,set_0_1])',
                [('set_0', 'set', frozenset({0})), ('set_0_1', 'set', frozenset({0, 1}))],
            ),
        )

        res4_z_left = generator._extract_enumerated_fact(
            '(>[10](EnumerationRelationSet1[2,2,10])(>[11](EnumerationRelationSet1[2,2,11])(>[12](appendToSequence[2,2,10,12])(=[12,11]))))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res4_z_left,
            (
                '(appendToSequence[i0,i0,rel_0_0,rel_0_0])',
                [('rel_0_0', 'rel', frozenset({(0, 0)})), ('rel_0_0', 'rel', frozenset({(0, 0)}))],
            ),
        )

        res4_z_right = generator._extract_enumerated_fact(
            '(>[10](EnumerationRelationSet1[2,2,10])(>[11](EnumerationRelationSet2[2,2,6,2,11])(>[12](appendToSequence[6,2,10,12])(=[11,12]))))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res4_z_right,
            (
                '(appendToSequence[i1,i0,rel_0_0,rel_0_0_1_0])',
                [
                    ('rel_0_0', 'rel', frozenset({(0, 0)})),
                    ('rel_0_0_1_0', 'rel', frozenset({(0, 0), (1, 0)})),
                ],
            ),
        )

        # Non-trailing output slot (`in2` output index 1).
        res_non_trailing = generator._extract_enumerated_fact(
            '(>[10](EnumerationSet1[2,10])(>[11](in2[2,11,10])(=[11,6])))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res_non_trailing,
            ('(in2[i0,i1,set_0])', [('set_0', 'set', frozenset({0}))]),
        )

        # Direct positive/negative operator facts extract without equality-head wrapping,
        # while equality-wrapped appendToSequence is ignored when excluded from op_indices.
        direct_pos = generator._extract_enumerated_fact(
            '(>[10](EnumerationRelationSet1[2,2,10])(>[11](EnumerationRelationSet1[2,2,11])(appendToSequence[2,2,10,11])))',
            arg_map,
            {'in2': 1},
        )
        self.assertEqual(
            direct_pos,
            (
                '(appendToSequence[i0,i0,rel_0_0,rel_0_0])',
                [('rel_0_0', 'rel', frozenset({(0, 0)})), ('rel_0_0', 'rel', frozenset({(0, 0)}))],
            ),
        )
        direct_neg = generator._extract_enumerated_fact(
            '(>[10](EnumerationRelationSet1[2,2,10])(>[11](EnumerationRelationSet1[2,2,11])!(appendToSequence[2,6,10,11])))',
            arg_map,
            {'in2': 1},
        )
        self.assertEqual(
            direct_neg,
            (
                '!(appendToSequence[i0,i1,rel_0_0,rel_0_0])',
                [('rel_0_0', 'rel', frozenset({(0, 0)})), ('rel_0_0', 'rel', frozenset({(0, 0)}))],
            ),
        )
        self.assertIsNone(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationRelationSet1[2,2,10])(>[11](EnumerationRelationSet1[2,2,11])(>[12](appendToSequence[2,2,10,12])(=[12,11]))))',
                arg_map,
                {'in2': 1},
            )
        )

        # Non-operator / special-shape omitted operator.
        self.assertIsNone(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationRelationSet1[2,2,10])(>[11](EnumerationRelationSet1[2,2,11])(>[12](appendToSequence[2,2,10,12])(=[12,11]))))',
                arg_map,
                None,
            )
        )
        self.assertIsNone(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationSet1[2,10])(>[12](interval[1,4,2,2,12])(=[12,10])))',
                arg_map,
                op_indices,
            )
        )
        self.assertIsNone(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationSet1[2,10])(>[12](remainder[1,4,5,2,6,12])(=[12,7])))',
                arg_map,
                op_indices,
            )
        )
        # Wrong slot, duplicate z_var, z_var in var_map, reflexive equality.
        self.assertIsNone(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationSet1[2,10])(>[12](in2[2,6,12])(=[12,10])))',
                arg_map,
                op_indices,
            )
        )
        self.assertIsNone(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationRelationSet1[2,2,10])(>[11](EnumerationRelationSet1[2,2,11])(>[12](appendToSequence[12,2,10,12])(=[12,11]))))',
                arg_map,
                op_indices,
            )
        )
        self.assertIsNone(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationRelationSet1[2,2,10])(>[10](appendToSequence[2,2,10,10])(=[10,6])))',
                arg_map,
                op_indices,
            )
        )
        self.assertIsNone(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationRelationSet1[2,2,10])(>[12](appendToSequence[2,2,10,12])(=[12,12])))',
                arg_map,
                op_indices,
            )
        )

        self.assertIsNone(
            generator._extract_enumerated_fact('(>[v1](in2[i4,v1,s])(=[v1,i5]))', arg_map, op_indices)
        )
        self.assertIsNone(
            generator._extract_enumerated_fact('(>[10](EnumerationSet1[2,10])(&!(foo[10])!(bar[10])))', arg_map, op_indices)
        )
        self.assertIsNone(
            generator._extract_enumerated_fact('(>[10](empty[99])!(interval[1,4,2,2,10]))', arg_map, op_indices)
        )
        res_empty = generator._extract_enumerated_fact(
            '(>[10](empty[10])!(interval[1,4,2,2,10]))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res_empty,
            ('!(interval[N,+,i0,i0,set_empty])', [('set_empty', 'set', frozenset())]),
        )

        res_empty_add = generator._extract_enumerated_fact(
            '(>[10](empty[10])(>[11](EnumerationSet1[2,11])(addToSet[10,2,11])))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res_empty_add,
            (
                '(addToSet[set_empty,i0,set_0])',
                [('set_empty', 'set', frozenset()), ('set_0', 'set', frozenset({0}))],
            ),
        )

        res_empty_after_enum = generator._extract_enumerated_fact(
            '(>[10](EnumerationSet1[2,10])(>[11](empty[11])!(addToSet[10,2,11])))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res_empty_after_enum,
            (
                '!(addToSet[set_0,i0,set_empty])',
                [('set_0', 'set', frozenset({0})), ('set_empty', 'set', frozenset())],
            ),
        )

        res_two_empty = generator._extract_enumerated_fact(
            '(>[10](empty[10])(>[11](empty[11])(subset[10,11])))',
            arg_map,
            op_indices,
        )
        self.assertEqual(
            res_two_empty,
            (
                '(subset[set_empty,set_empty])',
                [('set_empty', 'set', frozenset()), ('set_empty', 'set', frozenset())],
            ),
        )

        with self.assertRaises(AssertionError):
            generator._extract_enumerated_fact(
                '(>[10](empty[10])(>[10](EnumerationSet1[2,10])(addToSet[10,2,10])))',
                arg_map,
                op_indices,
            )

        with self.assertRaises(AssertionError):
            generator._extract_enumerated_fact(
                '(>[10](EnumerationSet1[2,10])(>[10](empty[10])(addToSet[10,2,10])))',
                arg_map,
                op_indices,
            )

        with self.assertRaises(AssertionError):
            generator._extract_enumerated_fact(
                '(>[10](EnumerationSet1[2,10])(>[10](EnumerationSet1[6,10])(interval[1,4,2,2,10])))',
                arg_map,
                op_indices,
            )

        # emptyRelation cases: single binder, operator-equality head, both mixed orders, double binder, mismatch, duplicate asserts.
        self.assertIsNone(
            generator._extract_enumerated_fact('(>[10](emptyRelation[99])!(sequence[1,4,2,2,10]))', arg_map, op_indices)
        )
        self.assertEqual(
            generator._extract_enumerated_fact('(>[10](emptyRelation[10])!(sequence[1,4,2,2,10]))', arg_map, op_indices),
            ('!(sequence[N,+,i0,i0,rel_empty])', [('rel_empty', 'rel', frozenset())]),
        )
        self.assertEqual(
            generator._extract_enumerated_fact(
                '(>[10](emptyRelation[10])(>[11](EnumerationRelationSet1[2,6,11])(>[12](appendToSequence[2,6,10,12])(=[12,11]))))',
                arg_map,
                op_indices,
            ),
            (
                '(appendToSequence[i0,i1,rel_empty,rel_0_1])',
                [('rel_empty', 'rel', frozenset()), ('rel_0_1', 'rel', frozenset({(0, 1)}))],
            ),
        )
        self.assertEqual(
            generator._extract_enumerated_fact(
                '(>[10](EnumerationRelationSet1[2,6,10])(>[11](emptyRelation[11])!(appendToSequence[2,6,11,10])))',
                arg_map,
                op_indices,
            ),
            (
                '!(appendToSequence[i0,i1,rel_empty,rel_0_1])',
                [('rel_0_1', 'rel', frozenset({(0, 1)})), ('rel_empty', 'rel', frozenset())],
            ),
        )
        self.assertEqual(
            generator._extract_enumerated_fact(
                '(>[10](emptyRelation[10])(>[11](emptyRelation[11])(subset[10,11])))',
                arg_map,
                op_indices,
            ),
            (
                '(subset[rel_empty,rel_empty])',
                [('rel_empty', 'rel', frozenset()), ('rel_empty', 'rel', frozenset())],
            ),
        )
        with self.assertRaises(AssertionError):
            generator._extract_enumerated_fact(
                '(>[10](emptyRelation[10])(>[10](EnumerationRelationSet1[2,2,10])(sequence[1,4,2,2,10])))',
                arg_map,
                op_indices,
            )
        with self.assertRaises(AssertionError):
            generator._extract_enumerated_fact(
                '(>[10](EnumerationRelationSet1[2,2,10])(>[10](emptyRelation[10])(sequence[1,4,2,2,10])))',
                arg_map,
                op_indices,
            )

    def test_max_element_and_opposite_fact(self):
        self.assertEqual(generator._max_element_in_fact('(interval[N,+,i0,i0,set_0])'), 0)
        self.assertEqual(generator._max_element_in_fact('!(interval[N,+,i1,i2,set_0_3])'), 3)
        self.assertEqual(generator._max_element_in_fact('(sequence[N,+,i0,i4,rel_0_0_1_2])'), 4)
        self.assertEqual(generator._max_element_in_fact('(in[i2,set_1])'), 2)
        self.assertEqual(generator._max_element_in_fact('(empty[set_empty])'), -1)
        self.assertEqual(generator._max_element_in_fact('(addToSet[set_empty,i0,set_0])'), 0)
        self.assertEqual(generator._max_element_in_fact('(emptyRelation[rel_empty])'), -1)
        self.assertEqual(generator._max_element_in_fact('(appendToSequence[i0,i1,rel_empty,rel_0_1])'), 1)
        self.assertEqual(generator._opposite_fact('(in[i0,set_0])'), '!(in[i0,set_0])')
        self.assertEqual(generator._opposite_fact('!(in[i0,set_0])'), '(in[i0,set_0])')

    def test_enumerated_object_defining_facts(self):
        self.assertEqual(generator._enumerated_object_defining_facts({}, {}, True), [])
        facts = generator._enumerated_object_defining_facts(
            {
                'set_0': frozenset({0}),
                'set_0_1': frozenset({0, 1}),
                'set_0_1_2': frozenset({0, 1, 2}),
            },
            {
                'rel_0_0': frozenset({(0, 0)}),
                'rel_0_0_1_2': frozenset({(0, 0), (1, 2)}),
                'rel_0_0_1_1_2_0': frozenset({(0, 0), (1, 1), (2, 0)}),
            },
            True,
        )
        self.assertIn('(in[i0,set_0])', facts)
        self.assertIn('!(in[i1,set_0])', facts)
        self.assertIn('(EnumerationSet1[i0,set_0])', facts)
        self.assertIn('!(EnumerationSet1[i1,set_0])', facts)
        self.assertIn('(EnumerationSet2[i0,i1,set_0_1])', facts)
        self.assertIn('!(EnumerationSet2[i0,i0,set_0_1])', facts)
        self.assertIn('(EnumerationSet3[i0,i1,i2,set_0_1_2])', facts)
        self.assertIn('!(EnumerationSet3[i0,i0,i1,set_0_1_2])', facts)
        self.assertIn('(=[set_0,set_0])', facts)
        self.assertIn('!(=[set_0,set_0_1])', facts)
        self.assertIn('(in2[i0,i0,rel_0_0])', facts)
        self.assertIn('!(in2[i0,i1,rel_0_0])', facts)
        self.assertIn('(EnumerationRelationSet1[i0,i0,rel_0_0])', facts)
        self.assertIn('!(EnumerationRelationSet1[i0,i1,rel_0_0])', facts)
        self.assertIn('(EnumerationRelationSet2[i0,i0,i1,i2,rel_0_0_1_2])', facts)
        self.assertIn('(EnumerationRelationSet3[i0,i0,i1,i1,i2,i0,rel_0_0_1_1_2_0])', facts)
        self.assertIn('(=[rel_0_0,rel_0_0])', facts)
        self.assertIn('!(=[rel_0_0,rel_0_0_1_2])', facts)

        no_eq_facts = generator._enumerated_object_defining_facts(
            {'set_0': frozenset({0})},
            {'rel_0_0': frozenset({(0, 0)})},
            False,
        )
        self.assertFalse(any('=' in f for f in no_eq_facts))

        empty_facts = generator._enumerated_object_defining_facts(
            {'set_empty': frozenset(), 'set_0': frozenset({0})},
            {},
            True,
            defines_empty=True,
        )
        self.assertIn('(empty[set_empty])', empty_facts)
        self.assertIn('!(empty[set_0])', empty_facts)
        self.assertIn('!(in[i0,set_empty])', empty_facts)
        self.assertIn('!(EnumerationSet1[i0,set_empty])', empty_facts)
        self.assertIn('(=[set_empty,set_empty])', empty_facts)
        self.assertIn('!(=[set_0,set_empty])', empty_facts)

        no_empty_flag = generator._enumerated_object_defining_facts(
            {'set_empty': frozenset(), 'set_0': frozenset({0})},
            {},
            True,
            defines_empty=False,
        )
        self.assertFalse(any('(empty[' in f for f in no_empty_flag))
        self.assertIn('!(in[i0,set_empty])', no_empty_flag)

        only_empty_facts = generator._enumerated_object_defining_facts(
            {'set_empty': frozenset()},
            {},
            True,
            defines_empty=True,
        )
        self.assertEqual(only_empty_facts, ['(empty[set_empty])', '(=[set_empty,set_empty])'])

        only_empty_no_flag = generator._enumerated_object_defining_facts(
            {'set_empty': frozenset()},
            {},
            True,
            defines_empty=False,
        )
        self.assertEqual(only_empty_no_flag, ['(=[set_empty,set_empty])'])

        empty_rel_facts = generator._enumerated_object_defining_facts(
            {},
            {'rel_empty': frozenset(), 'rel_0_0': frozenset({(0, 0)})},
            True,
            defines_empty_relation=True,
        )
        self.assertIn('(emptyRelation[rel_empty])', empty_rel_facts)
        self.assertIn('!(emptyRelation[rel_0_0])', empty_rel_facts)
        self.assertIn('!(in2[i0,i0,rel_empty])', empty_rel_facts)
        self.assertIn('!(EnumerationRelationSet1[i0,i0,rel_empty])', empty_rel_facts)
        self.assertIn('(=[rel_empty,rel_empty])', empty_rel_facts)
        self.assertIn('!(=[rel_0_0,rel_empty])', empty_rel_facts)

        no_empty_rel_flag = generator._enumerated_object_defining_facts(
            {},
            {'rel_empty': frozenset(), 'rel_0_0': frozenset({(0, 0)})},
            True,
            defines_empty_relation=False,
        )
        self.assertFalse(any('(emptyRelation[' in f for f in no_empty_rel_flag))
        self.assertIn('!(in2[i0,i0,rel_empty])', no_empty_rel_flag)
        self.assertIn('!(EnumerationRelationSet1[i0,i0,rel_empty])', no_empty_rel_flag)

        only_empty_rel = generator._enumerated_object_defining_facts(
            {},
            {'rel_empty': frozenset()},
            True,
            defines_empty_relation=True,
        )
        self.assertEqual(only_empty_rel, ['(emptyRelation[rel_empty])', '(=[rel_empty,rel_empty])'])

        only_empty_rel_no_flag = generator._enumerated_object_defining_facts(
            {},
            {'rel_empty': frozenset()},
            True,
            defines_empty_relation=False,
        )
        self.assertEqual(only_empty_rel_no_flag, ['(=[rel_empty,rel_empty])'])

        with self.assertRaises(AssertionError):
            generator._enumerated_object_defining_facts({'set_bad': frozenset()}, {}, True)
        with self.assertRaises(AssertionError):
            generator._enumerated_object_defining_facts({'set_empty': frozenset({0})}, {}, True)
        with self.assertRaises(AssertionError):
            generator._enumerated_object_defining_facts({}, {'rel_bad': frozenset()}, True)
        with self.assertRaises(AssertionError):
            generator._enumerated_object_defining_facts({}, {'rel_empty': frozenset({(0, 0)})}, True)

    def test_convert_incubator_theorems_end_to_end(self):
        import os
        import tempfile

        class Cfg(dict):
            def __getattr__(self, key):
                try:
                    return self[key]
                except KeyError as exc:
                    raise AttributeError(key) from exc

        inc_cfg = Cfg({
            'anchor_name': 'AnchorIncubator1',
            'AnchorIncubator1': Cfg({'short_mpl_raw': '(AnchorIncubator1[N,i0,s,+,*,i1,i2])'}),
            'parameters': Cfg({
                'fact_variable_kinds': ['i'],
                'anchor_fact_letter': False,
                'simple_facts_parameters': [1],
            }),
        })
        inc_cfg['data'] = inc_cfg
        main_cfg = Cfg({
            'anchor_name': 'AnchorFTA',
            'AnchorFTA': Cfg({
                'short_mpl_raw': '(AnchorFTA[N,i0,s,+,*,i1])',
                'input_args': [],
                'output_args': [],
                'indices_output_args': [],
                'allow_special_shapes': False,
            }),
            '=': Cfg({'input_args': [], 'output_args': [], 'indices_output_args': [], 'allow_special_shapes': False}),
            'empty': Cfg({'input_args': [], 'output_args': [], 'indices_output_args': [], 'allow_special_shapes': False}),
            'emptyRelation': Cfg({'input_args': [], 'output_args': [], 'indices_output_args': [], 'allow_special_shapes': False}),
            'addToSet': Cfg({'input_args': ['A', 'a'], 'output_args': ['B'], 'indices_output_args': [2], 'allow_special_shapes': False}),
            'appendToSequence': Cfg({'input_args': ['b', 'c', 'P'], 'output_args': ['Q'], 'indices_output_args': [3], 'allow_special_shapes': False}),
        })
        main_cfg['data'] = main_cfg

        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = os.path.join(tmp, 'proc')
            out_dir = os.path.join(tmp, 'out')
            os.makedirs(proc_dir, exist_ok=True)
            with open(os.path.join(proc_dir, 'global_theorem_list.txt'), 'w', encoding='utf-8') as f:
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](empty[10])!(interval[1,4,2,2,10])))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](empty[10])(>[11](EnumerationSet1[2,11])(addToSet[10,2,11]))))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](emptyRelation[10])!(sequence[1,4,2,2,10])))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](emptyRelation[10])(>[11](EnumerationRelationSet1[2,2,11])(>[12](appendToSequence[2,2,10,12])(=[12,11])))))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](EnumerationSet1[2,10])(interval[1,4,2,2,10])))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](EnumerationSet1[6,10])(interval[1,4,6,6,10])))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](EnumerationSet1[7,10])(interval[1,4,7,7,10])))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](EnumerationRelationSet1[2,2,10])(>[11](EnumerationRelationSet1[2,2,11])(>[12](appendToSequence[2,2,10,12])(=[12,11])))))\tsingle chapter proof\t-1\n')
            with patch.object(generator, 'configuration_reader', side_effect=[inc_cfg, main_cfg]), \
                 patch.object(generator, 'batch_config_path', side_effect=lambda name: name):
                paths = generator.convert_incubator_theorems(
                    'FTA', config_path='Inc', main_tag='FTA', processed_dir=proc_dir, out_dir=out_dir
                )
            self.assertEqual(len(paths), 1)
            with open(paths[0], 'r', encoding='utf-8') as f:
                lines = f.read().splitlines()
            self.assertIn('!(interval[N,+,i0,i0,set_empty])', lines)
            self.assertIn('(addToSet[set_empty,i0,set_0])', lines)
            self.assertIn('(empty[set_empty])', lines)
            self.assertIn('!(empty[set_0])', lines)
            self.assertIn('!(in[i0,set_empty])', lines)
            self.assertIn('!(sequence[N,+,i0,i0,rel_empty])', lines)
            self.assertIn('(appendToSequence[i0,i0,rel_empty,rel_0_0])', lines)
            self.assertIn('(emptyRelation[rel_empty])', lines)
            self.assertIn('!(emptyRelation[rel_0_0])', lines)
            self.assertIn('!(in2[i0,i0,rel_empty])', lines)
            self.assertIn('(=[rel_empty,rel_empty])', lines)
            self.assertIn('!(=[rel_0_0,rel_empty])', lines)
            self.assertIn('(interval[N,+,i0,i0,set_0])', lines)
            self.assertIn('(interval[N,+,i1,i1,set_1])', lines)
            self.assertIn('(appendToSequence[i0,i0,rel_0_0,rel_0_0])', lines)
            self.assertNotIn('(interval[N,+,i2,i2,set_2])', lines)
            self.assertFalse(any('set_2' in line for line in lines))
            self.assertIn('(in[i0,set_0])', lines)
            self.assertIn('!(in[i1,set_0])', lines)
            self.assertIn('!(=[set_0,set_1])', lines)
            self.assertIn('!(=[set_1,set_0])', lines)

            # Verify emptyRelation defining facts are omitted when main config does not declare emptyRelation.
            main_no_empty_rel = Cfg({k: v for k, v in main_cfg.items() if k != 'emptyRelation'})
            main_no_empty_rel['data'] = main_no_empty_rel
            out_dir_no_er = os.path.join(tmp, 'out_no_er')
            with patch.object(generator, 'configuration_reader', side_effect=[inc_cfg, main_no_empty_rel]), \
                 patch.object(generator, 'batch_config_path', side_effect=lambda name: name):
                paths_no_er = generator.convert_incubator_theorems(
                    'FTA', config_path='Inc', main_tag='FTA', processed_dir=proc_dir, out_dir=out_dir_no_er
                )
            lines_no_er = Path(paths_no_er[0]).read_text(encoding='utf-8').splitlines()
            self.assertFalse(any('(emptyRelation[' in line for line in lines_no_er))
            self.assertIn('!(in2[i0,i0,rel_empty])', lines_no_er)
            self.assertIn('!(=[rel_0_0,rel_empty])', lines_no_er)

        # Negative: contradictory extracted facts assert.
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = os.path.join(tmp, 'proc')
            out_dir = os.path.join(tmp, 'out')
            os.makedirs(proc_dir, exist_ok=True)
            with open(os.path.join(proc_dir, 'global_theorem_list.txt'), 'w', encoding='utf-8') as f:
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](EnumerationSet1[2,10])(interval[1,4,2,2,10])))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](EnumerationSet1[2,10])!(interval[1,4,2,2,10])))\tsingle chapter proof\t-1\n')
            with patch.object(generator, 'configuration_reader', side_effect=[inc_cfg, main_cfg]), \
                 patch.object(generator, 'batch_config_path', side_effect=lambda name: name):
                with self.assertRaises(AssertionError):
                    generator.convert_incubator_theorems(
                        'FTA', config_path='Inc', main_tag='FTA', processed_dir=proc_dir, out_dir=out_dir
                    )

        # Negative: extracted fact contradicting generated defining fact asserts.
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = os.path.join(tmp, 'proc')
            out_dir = os.path.join(tmp, 'out')
            os.makedirs(proc_dir, exist_ok=True)
            with open(os.path.join(proc_dir, 'global_theorem_list.txt'), 'w', encoding='utf-8') as f:
                f.write('(>[1,2,3,4,5,6,7](AnchorIncubator1[1,2,3,4,5,6,7])(>[10](EnumerationSet1[2,10])!(in[2,10])))\tsingle chapter proof\t-1\n')
            with patch.object(generator, 'configuration_reader', side_effect=[inc_cfg, main_cfg]), \
                 patch.object(generator, 'batch_config_path', side_effect=lambda name: name):
                with self.assertRaises(AssertionError):
                    generator.convert_incubator_theorems(
                        'FTA', config_path='Inc', main_tag='FTA', processed_dir=proc_dir, out_dir=out_dir
                    )

        peano_inc = Cfg({
            'anchor_name': 'AnchorIncubator1',
            'AnchorIncubator1': Cfg({'short_mpl_raw': '(AnchorIncubator1[N,i0,s,+,*,i1])'}),
            'parameters': Cfg({
                'fact_variable_kinds': ['i'],
                'anchor_fact_letter': False,
                'simple_facts_parameters': [1],
            }),
        })
        peano_inc['data'] = peano_inc
        peano_main = Cfg({
            'anchor_name': 'AnchorPeano',
            'AnchorPeano': Cfg({
                'short_mpl_raw': '(AnchorPeano[N,i0,s,+,*,i1])',
                'input_args': [],
                'output_args': [],
                'indices_output_args': [],
                'allow_special_shapes': False,
            }),
            '=': Cfg({'input_args': [], 'output_args': [], 'indices_output_args': [], 'allow_special_shapes': False}),
        })
        peano_main['data'] = peano_main
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = os.path.join(tmp, 'proc')
            out_dir = os.path.join(tmp, 'out')
            os.makedirs(proc_dir, exist_ok=True)
            with open(os.path.join(proc_dir, 'global_theorem_list.txt'), 'w', encoding='utf-8') as f:
                f.write('(>[1,2,3,4,5,6](AnchorIncubator1[1,2,3,4,5,6])(>[22](in2[10,22,3])(=[22,11])))\tsingle chapter proof\t-1\n')
                f.write('(>[1,2,3,4,5,6](AnchorIncubator1[1,2,3,4,5,6])!(=[2,6]))\tsingle chapter proof\t-1\n')
            with patch.object(generator, 'configuration_reader', side_effect=[peano_inc, peano_main]), \
                 patch.object(generator, 'batch_config_path', side_effect=lambda name: name):
                paths = generator.convert_incubator_theorems(
                    'Peano', config_path='Inc', main_tag='Peano', processed_dir=proc_dir, out_dir=out_dir
                )
            with open(paths[0], 'r', encoding='utf-8') as f:
                text = f.read()
            self.assertNotIn('set_', text)
            self.assertNotIn('rel_', text)
            self.assertIn('!(=[i0,i1])', text)
            self.assertIn('!(=[i1,i0])', text)

    def test_precursor_incubator_configs_override_operator_equality_head_and_special_shapes(self):
        import json

        class Cfg(dict):
            def __getattr__(self, item):
                return self[item]

        main_cfg = Cfg({
            'appendToSequence': Cfg({
                'input_args': ['n', 'a', 'f'],
                'indices_output_args': [3],
                'allow_special_shapes': False,
                'incubator_equality_head': True,
                'incubator_back_reformulation': True,
            }),
            'fold': Cfg({
                'input_args': ['f', 'n', 'm'],
                'indices_output_args': [3],
                'allow_special_shapes': False,
                'incubator_equality_head': True,
                'incubator_back_reformulation': True,
            }),
            'remainder': Cfg({
                'input_args': ['a', 'b'],
                'indices_output_args': [2],
                'allow_special_shapes': False,
                'incubator_equality_head': True,
                'incubator_back_reformulation': True,
            }),
        })
        inc_cfg = Cfg({
            'appendToSequence': Cfg({
                'input_args': ['n', 'a', 'f'],
                'indices_output_args': [3],
                'allow_special_shapes': False,
                'incubator_equality_head': False,
                'incubator_back_reformulation': True,
            }),
            'fold': Cfg({
                'input_args': ['f', 'n', 'm'],
                'indices_output_args': [3],
                'allow_special_shapes': False,
                'incubator_equality_head': True,
                'incubator_back_reformulation': False,
            }),
            'remainder': Cfg({
                'input_args': ['a', 'b'],
                'indices_output_args': [2],
                'allow_special_shapes': True,
                'incubator_equality_head': True,
                'incubator_back_reformulation': True,
            }),
        })
        self.assertEqual(generator._get_operator_output_indices(main_cfg), {
            'appendToSequence': 3,
            'fold': 3,
            'remainder': 2,
        })
        self.assertEqual(generator._get_operator_output_indices(main_cfg, [inc_cfg]), {})

        # End-to-end convert_incubator_theorems: ConfigFTA1 leaves appendToSequence.incubator_equality_head
        # at default true, while an incubator precursor config sets it to false.
        base_fta2 = json.loads((REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA2.json').read_text(encoding='utf-8'))
        eq_wrapped = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15](AnchorIncubator15[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](EnumerationRelationSet1[2,2,16])"
            "(>[17](EnumerationRelationSet1[6,2,17])"
            "(>[18](appendToSequence[6,2,16,18])(=[18,17])))))"
        )
        direct_pos = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15](AnchorIncubator15[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](EnumerationRelationSet1[2,2,16])"
            "(>[17](EnumerationRelationSet1[6,6,17])"
            "(appendToSequence[6,6,16,17]))))"
        )
        direct_neg = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15](AnchorIncubator15[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](EnumerationRelationSet1[2,2,16])"
            "(>[17](EnumerationRelationSet1[6,2,17])"
            "!(appendToSequence[2,2,16,17]))))"
        )
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / 'proc'
            proc_dir.mkdir(parents=True, exist_ok=True)
            (proc_dir / 'global_theorem_list.txt').write_text(
                f"{eq_wrapped}\tsingle chapter proof\t-1\n"
                f"{direct_pos}\tsingle chapter proof\t-1\n"
                f"{direct_neg}\tsingle chapter proof\t-1\n",
                encoding='utf-8',
            )
            inc_disabled_path = Path(tmp) / 'ConfigIncubatorFTA2_disabled.json'
            inc_enabled_path = Path(tmp) / 'ConfigIncubatorFTA2_enabled.json'
            disabled_obj = json.loads(json.dumps(base_fta2))
            disabled_obj['appendToSequence']['incubator_equality_head'] = False
            enabled_obj = json.loads(json.dumps(base_fta2))
            enabled_obj['appendToSequence']['incubator_equality_head'] = True
            inc_disabled_path.write_text(json.dumps(disabled_obj), encoding='utf-8')
            inc_enabled_path.write_text(json.dumps(enabled_obj), encoding='utf-8')

            out_disabled = Path(tmp) / 'out_disabled'
            paths_disabled = generator.convert_incubator_theorems(
                'FTA',
                config_path=REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json',
                main_tag='FTA1',
                processed_dir=proc_dir,
                out_dir=out_disabled,
                incubator_config_paths=[
                    REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json',
                    inc_disabled_path,
                ],
            )
            lines_disabled = Path(paths_disabled[0]).read_text(encoding='utf-8').splitlines()
            self.assertNotIn('(appendToSequence[i1,i0,rel_0_0,rel_1_0])', lines_disabled)
            self.assertIn('(appendToSequence[i1,i1,rel_0_0,rel_1_1])', lines_disabled)
            self.assertIn('!(appendToSequence[i0,i0,rel_0_0,rel_1_0])', lines_disabled)

            out_enabled = Path(tmp) / 'out_enabled'
            paths_enabled = generator.convert_incubator_theorems(
                'FTA',
                config_path=REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json',
                main_tag='FTA1',
                processed_dir=proc_dir,
                out_dir=out_enabled,
                incubator_config_paths=[
                    REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json',
                    inc_enabled_path,
                ],
            )
            lines_enabled = Path(paths_enabled[0]).read_text(encoding='utf-8').splitlines()
            self.assertIn('(appendToSequence[i1,i0,rel_0_0,rel_1_0])', lines_enabled)

    def test_uniquely_definable_object_negations_positive_and_negative(self):
        main_cfg = generator.configuration_reader(REPO_ROOT / 'files/runs/main/configs/ConfigFTA1.json')
        observed_sets = {
            'set_empty': frozenset(),
            'set_0': frozenset({0}),
            'set_0_1': frozenset({0, 1}),
        }
        observed_rels = {
            'rel_empty': frozenset(),
            'rel_0_0': frozenset({(0, 0)}),
            'rel_0_0_1_0': frozenset({(0, 0), (1, 0)}),
        }
        facts = [
            '(appendToSequence[i1,i0,rel_0_0,rel_0_0_1_0])',
            '(limitSequence[N,+,i0,rel_0_0_1_0,rel_0_0])',
            '(addToSet[set_0,i1,set_0_1])',
            '(in2[i0,i0,rel_0_0])',
            '(in2[i0,i0,rel_0_0_1_0])',
        ]
        completed = generator._uniquely_definable_object_negations(
            facts, main_cfg, observed_sets, observed_rels
        )
        completed_set = set(completed)
        self.assertIn('!(appendToSequence[i1,i0,rel_0_0,rel_empty])', completed_set)
        self.assertIn('!(appendToSequence[i1,i0,rel_0_0,rel_0_0])', completed_set)
        self.assertNotIn('!(appendToSequence[i1,i0,rel_0_0,rel_0_0_1_0])', completed_set)

        self.assertIn('!(limitSequence[N,+,i0,rel_0_0_1_0,rel_empty])', completed_set)
        self.assertIn('!(limitSequence[N,+,i0,rel_0_0_1_0,rel_0_0_1_0])', completed_set)
        self.assertNotIn('!(limitSequence[N,+,i0,rel_0_0_1_0,rel_0_0])', completed_set)

        self.assertIn('!(addToSet[set_0,i1,set_empty])', completed_set)
        self.assertIn('!(addToSet[set_0,i1,set_0])', completed_set)
        self.assertNotIn('!(addToSet[set_0,i1,set_0_1])', completed_set)

        # Numeric `(1)` uniquely_definable slots like `in2` must NOT be completed.
        self.assertFalse(any(row.startswith('!(in2[') for row in completed_set))

        # Conflicting positive facts for the same inputs fail loudly during convert_incubator_theorems.
        direct_a = (
            "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])"
            "(>[10](EnumerationRelationSet1[2,2,10])"
            "(>[11](emptyRelation[11])"
            "(appendToSequence[2,2,10,11]))))"
        )
        direct_b = (
            "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])"
            "(>[10](EnumerationRelationSet1[2,2,10])"
            "(appendToSequence[2,2,10,10])))"
        )
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / 'proc'
            proc_dir.mkdir(parents=True, exist_ok=True)
            (proc_dir / 'global_theorem_list.txt').write_text(
                f"{direct_a}\tsingle chapter proof\t-1\n"
                f"{direct_b}\tsingle chapter proof\t-1\n",
                encoding='utf-8',
            )
            with self.assertRaises(AssertionError):
                generator.convert_incubator_theorems(
                    'FTA',
                    config_path=REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json',
                    main_tag='FTA1',
                    processed_dir=proc_dir,
                    out_dir=Path(tmp) / 'out',
                    incubator_config_paths=[REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json'],
                )

    def test_enumerated_object_subset_defining_facts_and_end_to_end(self):
        import tempfile

        observed = {
            'set_empty': frozenset(),
            'set_0': frozenset({0}),
            'set_0_1': frozenset({0, 1}),
        }
        no_subset = generator._enumerated_object_defining_facts(
            observed, {}, True, defines_subset=False
        )
        self.assertFalse(any('(subset[' in fact for fact in no_subset))

        with_subset = generator._enumerated_object_defining_facts(
            observed, {}, True, defines_subset=True
        )
        expected_subset = {
            '(subset[set_empty,set_empty])',
            '(subset[set_empty,set_0])',
            '(subset[set_empty,set_0_1])',
            '!(subset[set_0,set_empty])',
            '(subset[set_0,set_0])',
            '(subset[set_0,set_0_1])',
            '!(subset[set_0_1,set_empty])',
            '!(subset[set_0_1,set_0])',
            '(subset[set_0_1,set_0_1])',
        }
        self.assertEqual({f for f in with_subset if 'subset[' in f}, expected_subset)

        # End-to-end with ConfigFTA1 (which declares `subset`): a single empty-set
        # mention (e.g. `!(hasMinimum[N,+,set_empty])`) still emits `(subset[set_empty,set_empty])`.
        empty_not_has_min = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15](AnchorIncubator15[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](empty[16])!(hasMinimum[1,4,16])))"
        )
        single_set = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15](AnchorIncubator15[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](EnumerationSet1[2,16])(hasMinimum[1,4,16])))"
        )
        contradicting_subset = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15](AnchorIncubator15[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](empty[16])!(subset[16,16])))"
        )
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / 'proc'
            proc_dir.mkdir(parents=True, exist_ok=True)
            (proc_dir / 'global_theorem_list.txt').write_text(
                f"{empty_not_has_min}\tsingle chapter proof\t-1\n"
                f"{single_set}\tsingle chapter proof\t-1\n",
                encoding='utf-8',
            )
            out_paths = generator.convert_incubator_theorems(
                'FTA',
                config_path=REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json',
                main_tag='FTA1',
                processed_dir=proc_dir,
                out_dir=Path(tmp) / 'out',
                incubator_config_paths=[REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json'],
            )
            lines = Path(out_paths[0]).read_text(encoding='utf-8').splitlines()
            self.assertIn('(subset[set_empty,set_empty])', lines)
            self.assertIn('(subset[set_empty,set_0])', lines)
            self.assertIn('!(subset[set_0,set_empty])', lines)
            self.assertIn('(subset[set_0,set_0])', lines)

            (proc_dir / 'global_theorem_list.txt').write_text(
                f"{empty_not_has_min}\tsingle chapter proof\t-1\n"
                f"{contradicting_subset}\tsingle chapter proof\t-1\n",
                encoding='utf-8',
            )
            with self.assertRaises(AssertionError):
                generator.convert_incubator_theorems(
                    'FTA',
                    config_path=REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json',
                    main_tag='FTA1',
                    processed_dir=proc_dir,
                    out_dir=Path(tmp) / 'out_bad',
                    incubator_config_paths=[REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA1.json'],
                )


class TestNonNaturalWitnessHelpers(unittest.TestCase):
    def test_parse_and_format_element_token_and_slug(self):
        self.assertEqual(generator._parse_element_token('i0'), 0)
        self.assertEqual(generator._parse_element_token(' i12 '), 12)
        self.assertEqual(generator._parse_element_token('nm1'), -1)
        self.assertEqual(generator._format_element_token(0), 'i0')
        self.assertEqual(generator._format_element_token(2), 'i2')
        self.assertEqual(generator._format_element_token(-1), 'nm1')
        self.assertEqual(generator._format_element_slug(0), '0')
        self.assertEqual(generator._format_element_slug(-1), 'nm1')
        for bad in ('m1', 'N', 'nm0', 'x'):
            with self.assertRaises(AssertionError):
                generator._parse_element_token(bad)

    def test_extract_anchor_and_head_and_non_natural_names(self):
        cfg = generator.configuration_reader(
            REPO_ROOT / 'files/runs/main/configs/ConfigIncubatorFTA2.json'
        )
        self.assertEqual(generator._get_non_natural_names(cfg), set())

        FakeAnchor = type('FakeAnchor', (), {
            'short_mpl_raw': '(AnchorIncubator8M1[N,i0,s,+,*,i1,i2,id,i3,i4,i5,i6,i7,i8,nm1])',
        })
        anchor_entry = FakeAnchor()
        cfg_m1 = type('FakeConfig', (), {
            'anchor_name': 'AnchorIncubator8M1',
            'data': {'AnchorIncubator8M1': anchor_entry},
            '__getitem__': lambda self, k: self.data[k],
        })()
        self.assertEqual(generator._get_non_natural_names(cfg_m1), {'nm1'})

        thm = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]"
            "(AnchorIncubator8M1[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "!(in[15,1]))"
        )
        self.assertEqual(
            generator._extract_anchor_and_head(thm),
            ('AnchorIncubator8M1', '(in[15,1])', True),
        )
        self.assertEqual(
            generator._extract_anchor_and_head('(p[1])'),
            (None, None, False),
        )

    def test_canonical_enum_max_element_and_defining_facts_with_nm1(self):
        self.assertEqual(
            generator._canonical_enum_object('EnumerationSet1', ['nm1']),
            ('set_nm1', 'set', frozenset({-1})),
        )
        self.assertEqual(
            generator._canonical_enum_object('EnumerationSet2', ['i0', 'nm1']),
            ('set_nm1_0', 'set', frozenset({-1, 0})),
        )
        self.assertEqual(
            generator._canonical_enum_object('EnumerationSet2', ['i2', 'nm1']),
            ('set_nm1_2', 'set', frozenset({-1, 2})),
        )
        self.assertEqual(generator._max_element_in_fact('!(in[nm1,N])'), -1)
        self.assertEqual(generator._max_element_in_fact('!(hasMinimum[N,+,set_nm1])'), -1)
        self.assertEqual(generator._max_element_in_fact('!(hasMinimum[N,+,set_nm1_2])'), 2)

        observed = {
            'set_empty': frozenset(),
            'set_0': frozenset({0}),
            'set_nm1': frozenset({-1}),
            'set_nm1_0': frozenset({-1, 0}),
        }
        facts = generator._enumerated_object_defining_facts(
            observed, {}, defines_equality=True, defines_empty=True, defines_subset=True
        )
        self.assertIn('(in[nm1,set_nm1])', facts)
        self.assertIn('!(in[nm1,set_0])', facts)
        self.assertIn('!(in[nm1,set_empty])', facts)
        self.assertIn('(EnumerationSet1[nm1,set_nm1])', facts)
        self.assertIn('(EnumerationSet2[nm1,i0,set_nm1_0])', facts)
        self.assertIn('(subset[set_0,set_nm1_0])', facts)
        self.assertIn('!(subset[set_nm1_0,set_0])', facts)

    def test_convert_mixed_anchors_with_nm1_witness_end_to_end(self):
        real_reader = generator.configuration_reader
        FakeAnchor = type('FakeAnchor', (), {
            'short_mpl_raw': '(AnchorIncubator8M1[N,i0,s,+,*,i1,i2,id,i3,i4,i5,i6,i7,i8,nm1])',
        })
        inc1_path = REPO_ROOT / 'files/runs/ftad_ablation/configs/ConfigIncubatorFTA1.json'
        inc2_path = REPO_ROOT / 'files/runs/ftad_ablation/configs/ConfigIncubatorFTA2.json'
        ftad_path = REPO_ROOT / 'files/runs/ftad_ablation/configs/ConfigFTAD.json'

        def fake_reader(path):
            cfg = real_reader(path)
            if Path(path).resolve() == inc2_path.resolve():
                cfg.anchor_name = 'AnchorIncubator8M1'
                cfg.data['AnchorIncubator8M1'] = FakeAnchor()
            return cfg

        def fake_batch_path(tag):
            if tag == 'IncubatorFTA1':
                return inc1_path
            if tag == 'IncubatorFTA2':
                return inc2_path
            if tag == 'FTAD':
                return ftad_path
            return REPO_ROOT / 'files/runs/ftad_ablation/configs' / f'Config{tag}.json'

        thm_inc1_i9 = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21]"
            "(AnchorIncubator15[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21])"
            "(in[15,1]))"
        )
        thm_inc2_nm1_empty = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]"
            "(AnchorIncubator8M1[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](empty[16])!(hasMinimum[1,4,16])))"
        )
        thm_inc2_nm1_sing = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]"
            "(AnchorIncubator8M1[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](EnumerationSet1[15,16])!(hasMinimum[1,4,16])))"
        )
        thm_inc2_nm1_pair = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]"
            "(AnchorIncubator8M1[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](EnumerationSet2[2,15,16])!(subset[16,1])))"
        )
        thm_inc2_nat_pair = (
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]"
            "(AnchorIncubator8M1[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])"
            "(>[16](EnumerationSet1[2,16])(hasMinimum[1,4,16])))"
        )
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / 'proc'
            proc_dir.mkdir(parents=True, exist_ok=True)
            (proc_dir / 'global_theorem_list.txt').write_text(
                "\n".join([
                    f"{thm_inc1_i9}\tsingle chapter proof\t-1",
                    f"{thm_inc2_nm1_empty}\tsingle chapter proof\t-1",
                    f"{thm_inc2_nm1_sing}\tsingle chapter proof\t-1",
                    f"{thm_inc2_nm1_pair}\tsingle chapter proof\t-1",
                    f"{thm_inc2_nat_pair}\tsingle chapter proof\t-1",
                ]) + "\n",
                encoding='utf-8',
            )
            with patch.object(generator, 'configuration_reader', side_effect=fake_reader), \
                 patch.object(generator, 'batch_config_path', side_effect=fake_batch_path):
                out_paths = generator.convert_incubator_theorems(
                    'FTA',
                    config_path=inc1_path,
                    main_tag='FTAD',
                    processed_dir=proc_dir,
                    out_dir=Path(tmp) / 'out',
                    incubator_config_paths=[inc1_path, inc2_path],
                )
            lines = Path(out_paths[0]).read_text(encoding='utf-8').splitlines()
            self.assertIn('(in[i9,N])', lines)
            self.assertIn('!(in[nm1,N])', lines)
            self.assertIn('(=[nm1,nm1])', lines)
            self.assertIn('!(=[nm1,i0])', lines)
            self.assertIn('!(=[i0,nm1])', lines)
            self.assertIn('!(hasMinimum[N,+,set_nm1])', lines)
            self.assertIn('!(subset[set_nm1_0,N])', facts := lines)
            self.assertIn('(hasMinimum[N,+,set_0])', facts)
            self.assertIn('(in[nm1,set_nm1])', facts)
            self.assertIn('!(in[nm1,set_empty])', facts)
            self.assertIn('(subset[set_0,set_nm1_0])', facts)
            self.assertIn('!(subset[set_nm1_0,set_0])', facts)

            # Unconfigured incubator anchor in global_theorem_list must fail fast (Rule 19).
            (proc_dir / 'global_theorem_list.txt').write_text(
                f"{thm_inc2_nm1_empty}\tsingle chapter proof\t-1\n",
                encoding='utf-8',
            )
            with patch.object(generator, 'configuration_reader', side_effect=fake_reader), \
                 patch.object(generator, 'batch_config_path', side_effect=fake_batch_path):
                with self.assertRaises(AssertionError):
                    generator.convert_incubator_theorems(
                        'FTA',
                        config_path=inc1_path,
                        main_tag='FTAD',
                        processed_dir=proc_dir,
                        out_dir=Path(tmp) / 'out_bad',
                        incubator_config_paths=[inc1_path],
                    )


if __name__ == '__main__':
    unittest.main()
