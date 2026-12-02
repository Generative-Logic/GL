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
            self.assertTrue(baseline)
            self.assertEqual([Path(p).name for p in baseline], [Path(p).name for p in numbered])
            self.assertEqual([Path(p).read_bytes() for p in baseline], [Path(p).read_bytes() for p in numbered])

    def test_another_family_is_rejected_before_reading(self):
        with patch.object(generator, 'configuration_reader') as reader:
            with self.assertRaises(AssertionError):
                generator.convert_incubator_theorems('FTA', main_tag='Gauss1')
            reader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
