# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

import unittest
from common_definition_expansion import expanded_definition
from proof_export.mpl import Atom, Negation, Implication, alpha_key, parse_mpl, to_mpl
from visu_helpers import ReadableForm, reading_notations
from tests.project_notations import NOTATIONS, SLOT_LETTERS


class CommonDefinitionExpansionTests(unittest.TestCase):
    def reader(self):
        definitions = {
            'AnchorTest': {'category':'and','signature':'(AnchorTest[u_1,u_2])','elements':['(in[u_2,u_1])','(implication0[u_1])']},
            'implication0': {'category':'implication','signature':'(implication0[u_1])','elements':['(in[0,u_1])','(=[0,0])']},
            'existence0': {'category':'existence','signature':'(existence0[u_1])','elements':['(in[0,u_1])','!(=[0,u_1])']},
            'or0': {'category':'or','signature':'(or0[u_1,u_2])','elements':['(in[u_1,u_2])','!(=[u_1,u_2])']},
        }
        notations = dict(NOTATIONS)
        notations.update(reading_notations([('AnchorTest',('N','a'), {'reads':r'\text{Test anchor } {N}, {a}'})]))
        return ReadableForm(definitions, {'AnchorTest':('N','a')}, notations, True, SLOT_LETTERS)

    def test_expansion_avoids_actual_argument_capture_and_preserves_polarity(self):
        reader = self.reader()
        rule = expanded_definition(Atom('implication0',('x̃',)),reader)
        self.assertIsInstance(rule,Implication)
        self.assertNotIn('x̃',rule.bound_variables)
        self.assertEqual(rule.premise.arguments[1],'x̃')
        existence = expanded_definition(Atom('existence0',('N',)),reader)
        self.assertIsInstance(existence,Negation)
        self.assertIsInstance(existence.inner.conclusion,Atom)
        self.assertEqual(existence.inner.conclusion.head,'=')
        disjunction = to_mpl(expanded_definition(Atom('or0',('a','N')),reader))
        self.assertEqual(disjunction,'!(&!(in[a,N])(=[a,N]))')
        with self.assertRaises(AssertionError):
            expanded_definition(Atom('unknown',('a',)),reader)
        with self.assertRaisesRegex(AssertionError,'wrong arity'):
            expanded_definition(Atom('or0',('a',)),reader)

    def test_anchor_definition_keeps_actual_arguments(self):
        node = expanded_definition(Atom('AnchorTest', ('M', 'p')), self.reader())
        self.assertEqual(to_mpl(node), '(&(in[p,M])(implication0[M]))')

    def test_bound_spelling_preserves_the_instantiated_rule(self):
        node = expanded_definition(Atom('implication0', ('M',)), self.reader())
        self.assertEqual(alpha_key(node), alpha_key(parse_mpl('(>[q](in[q,M])(=[q,q]))')))

    def test_enclosing_substitution_names_are_reserved(self):
        taken = {'x̃', 'ñ', 'ã'}
        node = expanded_definition(Atom('implication0', ('N',)), self.reader(), taken)
        self.assertTrue(taken.isdisjoint(node.bound_variables))
