# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A premise that holds by reflexivity is proved by rfl in the Lean export."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from proof_export.lean import _dependency_fact, _dependency_facts, _ordered_implication_dependencies, _render_chapter_steps
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable

RULE = '(>[x](in[x,I])(>[y](=[x,y])(in[y,J])))'
FACT = '(in[w,I])'


def local(expression, number):
    return {'step': f'chapter_1_line_{number}', 'source_kind': 'local_step', 'namespace': 'main',
            'expression': {'mpl': expression}}


def reflexive(expression):
    return {'source_kind': 'reflexivity', 'namespace': 'main', 'expression': {'mpl': expression}}


def application():
    return {'id': 'chapter_1_line_1', 'source_line': 1, 'source_tag': 'implication', 'action': 'implication_apply',
            'namespace': 'main', 'conclusion': {'mpl': '(in[w,J])'},
            'dependencies': [local(RULE, 3), local(FACT, 2), reflexive('(=[w,w])')]}


class ReflexivityTests(unittest.TestCase):
    def test_a_reflexive_dependency_is_rfl_and_a_local_one_its_row(self):
        self.assertEqual(_dependency_fact(reflexive('(=[w,w])')), 'rfl')
        self.assertEqual(_dependency_fact(local(FACT, 2)), 'row_2')
        self.assertEqual(_dependency_facts([local(FACT, 2), reflexive('(=[w,w])')]), ['row_2', 'rfl'])

    def test_a_dependency_without_step_or_a_reflexive_one_with_a_step_asserts(self):
        with self.assertRaisesRegex(AssertionError, 'no local step'):
            _dependency_fact({'source_kind': 'local_step', 'namespace': 'main', 'expression': {'mpl': FACT}})
        with self.assertRaisesRegex(AssertionError, 'reflexive dependency names a step'):
            _dependency_fact({**reflexive('(=[w,w])'), 'step': 'chapter_1_line_4'})

    def test_the_reflexive_premise_takes_the_equality_of_the_rule(self):
        ordered = _ordered_implication_dependencies(application())
        self.assertEqual([d['expression']['mpl'] for d in ordered], [FACT, '(=[w,w])'])

    def test_kernel_accepts_rfl_for_the_reflexive_premise(self):
        data = {'variable_types': {'w': 'element', 'I': 'set', 'J': 'set', 'x': 'element', 'y': 'element'}, 'steps': [
            {'id': 'chapter_1_line_3', 'source_line': 3, 'source_tag': 'task formulation', 'action': 'assume',
             'namespace': 'main', 'conclusion': {'mpl': RULE}, 'dependencies': []},
            {'id': 'chapter_1_line_2', 'source_line': 2, 'source_tag': 'task formulation', 'action': 'assume',
             'namespace': 'main', 'conclusion': {'mpl': FACT}, 'dependencies': []},
            application()]}
        lines, manifest = _render_chapter_steps(data, 'reflexivity', {RULE: 'h', FACT: 'hp'}, {},
                                                ambient_variables={'w', 'I', 'J'})
        self.assertEqual(len(manifest), 3)
        self.assertTrue(any(line.strip() == 'exact rfl' for line in lines), lines)
        support = (Path(__file__).resolve().parents[1] / 'lean_export/GLExport/ProofSupport.lean').read_text(encoding='utf-8')
        source = (support + '\nopen GLExport\nexample {α : Type} (I J : GLSet α) (w : α) '
                  '(h : ∀ x, I x → ∀ y, x = y → J y) (hp : I w) : J w := by\n' + '\n'.join(lines) + '\n  exact row_1\n')
        with tempfile.TemporaryDirectory(prefix='reflexivity_') as directory:
            path = Path(directory) / 'Reflexivity.lean'
            path.write_text(source, encoding='utf-8')
            result = subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT, env=lean_environment(), text=True,
                                    encoding='utf-8', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == '__main__':
    unittest.main()
