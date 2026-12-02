# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A negated one-element definition unfolds to its element's complement.

A definition whose body is one expression is an alias of it; the prover
records the negation's product as an ``expansion`` row
(D-786), which the certificate carries as
``definition_expand``. The generic unfold proves it in Lean; no exclusion
implication, and so no negated-conjunction projection, is involved.
"""

import subprocess
import tempfile
import unittest
from pathlib import Path

from proof_export.certificate import _definition_from_expansion
from proof_export.graph import Dependency, ProofRow, parse_scoped_expression
from proof_export.lean import _render_chapter_steps
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable

SOURCE = '!(alias[x,y])'


def dependency(expression, number):
    """@brief One local dependency on chapter line ``number`` at ``main``."""
    return {'step': f'chapter_1_line_{number}', 'source_kind': 'local_step',
            'namespace': 'main', 'expression': {'mpl': expression}}


def row(number, action, conclusion, dependencies=()):
    """@brief One certificate step at ``main``."""
    return {'id': f'chapter_1_line_{number}', 'source_line': number, 'source_tag': action,
            'action': action, 'namespace': 'main', 'conclusion': {'mpl': conclusion},
            'dependencies': list(dependencies)}


class OneElementDefinitionTests(unittest.TestCase):
    def test_kernel_checks_the_negated_one_element_definition_unfold(self):
        data = {'steps': [row(2, 'assume', SOURCE),
                          row(1, 'definition_expand', '!(=[x,y])', [dependency(SOURCE, 2)])],
                'variable_types': {'x': 'element', 'y': 'element'}}
        lines, manifest = _render_chapter_steps(
            data, 'one_element', {SOURCE: 'source_assumption'}, {},
            ambient_variables={'x', 'y'}, binary_definitions={'alias': {'category': 'and'}})
        self.assertEqual(len(manifest), 2)
        support = (Path(__file__).resolve().parents[1] / 'lean_export/GLExport/ProofSupport.lean'
                   ).read_text(encoding='utf-8')
        source = (support + '\nopen GLExport\n'
                  + 'def gl_alias {α : Type} (x y : α) : Prop := x = y\n'
                  + 'example {α : Type} (x y : α) (source_assumption : ¬ gl_alias x y) : ¬ x = y := by\n'
                  + '\n'.join(lines) + '\n  exact row_1\n')
        with tempfile.TemporaryDirectory(prefix='one_element_definition_') as directory:
            path = Path(directory) / 'OneElement.lean'
            path.write_text(source, encoding='utf-8')
            result = subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT,
                                    env=lean_environment(), text=True, encoding='utf-8',
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + '\n' + '\n'.join(lines))

    def test_certificate_reconstructs_a_one_element_definition_from_its_unfold(self):
        expansion = ProofRow(1, parse_scoped_expression('(in3[11,10,9,4])'), 'main', 'expansion',
                             (Dependency(parse_scoped_expression('(residual[9,10,11,4])'), 'main'),))
        definition = _definition_from_expansion(expansion)
        self.assertEqual(definition['category'], 'and')
        self.assertEqual(definition['elements'], ['(in3[u_3,u_2,u_1,u_4])'])
        self.assertEqual(definition['signature'], '(residual[u_1,u_2,u_3,u_4])')
        self.assertEqual(definition['definition_source'], 'expansion_action')

    def test_certificate_keeps_a_two_element_definition_a_conjunction(self):
        expansion = ProofRow(1, parse_scoped_expression('(&(in[9,1])(in[10,1]))'), 'main', 'expansion',
                             (Dependency(parse_scoped_expression('(both[9,10,1])'), 'main'),))
        definition = _definition_from_expansion(expansion)
        self.assertEqual(definition['category'], 'and')
        self.assertEqual(definition['elements'], ['(in[u_1,u_3])', '(in[u_2,u_3])'])


if __name__ == '__main__':
    unittest.main()
