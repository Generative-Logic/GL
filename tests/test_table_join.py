# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Table join: the plan over row combinations and the verifier's `table join` checker."""
import unittest

from proof_export.definition_projection import build_table_join_plan
from proof_export.mpl import parse_mpl


def definitions():
    """Two gates over the same inputs with their joined table, and two tables whose join needs an inequality.

    Gates: the arguments are the constants z and o, the inputs a and b, and
    the outputs c (AND gate) and t (XOR gate). Guarded tables: `first` fixes a
    to z (d is z or o), `second` lets a be z with c = q or o with c = r; their
    join `guarded` has the two rows with a = z and c = q. `eq2`, `eq3` and
    `eq4` are the row conjunctions of two, three and four equalities.
    """
    value = lambda bit: 'u_2' if bit else 'u_1'

    def gate(name, outputs):
        return {'category': 'or', 'signature': f'({name}[u_1,u_2,u_3,u_4,u_5])', 'arity': 5,
                'elements': [f'(eq3[u_3,{value(a)},u_4,{value(b)},u_5,{value(outputs[2 * a + b])}])'
                             for a in (0, 1) for b in (0, 1)]}
    return {
        'eq2': {'category': 'and', 'signature': '(eq2[u_1,u_2,u_3,u_4])', 'arity': 4,
                'elements': ['(=[u_1,u_2])', '(=[u_3,u_4])']},
        'eq3': {'category': 'and', 'signature': '(eq3[u_1,u_2,u_3,u_4,u_5,u_6])', 'arity': 6,
                'elements': ['(=[u_1,u_2])', '(=[u_3,u_4])', '(=[u_5,u_6])']},
        'eq4': {'category': 'and', 'signature': '(eq4[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])', 'arity': 8,
                'elements': ['(=[u_1,u_2])', '(=[u_3,u_4])', '(=[u_5,u_6])', '(=[u_7,u_8])']},
        'andg': gate('andg', [0, 0, 0, 1]),
        'xorg': gate('xorg', [0, 1, 1, 0]),
        'joined': {'category': 'or', 'signature': '(joined[u_1,u_2,u_3,u_4,u_5,u_6])', 'arity': 6,
                   'elements': [f'(eq4[u_3,{value(a)},u_4,{value(b)},u_5,{value(a & b)},u_6,{value(a ^ b)}])'
                                for a in (0, 1) for b in (0, 1)]},
        'first': {'category': 'or', 'signature': '(first[u_1,u_2,u_3,u_4])', 'arity': 4,
                  'elements': ['(eq2[u_3,u_1,u_4,u_1])', '(eq2[u_3,u_1,u_4,u_2])']},
        'second': {'category': 'or', 'signature': '(second[u_1,u_2,u_3,u_4,u_5,u_6])', 'arity': 6,
                   'elements': ['(eq2[u_3,u_1,u_4,u_5])', '(eq2[u_3,u_2,u_4,u_6])']},
        'guarded': {'category': 'or', 'signature': '(guarded[u_1,u_2,u_3,u_4,u_5,u_6])', 'arity': 6,
                    'elements': ['(eq3[u_3,u_1,u_4,u_1,u_5,u_6])', '(eq3[u_3,u_1,u_4,u_2,u_5,u_6])']},
    }


AND_GATE = '(andg[z,o,a,b,c])'
XOR_GATE = '(xorg[z,o,a,b,t])'
JOINED = '(joined[z,o,a,b,c,t])'
FIRST = '(first[z,o,a,d])'
SECOND = '(second[z,o,a,c,q,r])'
GUARDED = '(guarded[z,o,a,d,c,q])'
DISTINCT = '!(=[z,o])'


class TableJoinPlanTests(unittest.TestCase):
    def plan(self, target=JOINED, sources=(AND_GATE, XOR_GATE), distinct=(('z', 'o'),), registry=None):
        return build_table_join_plan(parse_mpl(target), [parse_mpl(source) for source in sources],
                                     list(distinct), definitions() if registry is None else registry)

    def test_every_row_combination_is_refuted_or_proves_a_joined_row(self):
        plan = self.plan()
        self.assertEqual(len(plan['combinations']), 16)
        proved = [case for case in plan['combinations'] if 'row' in case]
        self.assertEqual(sorted(case['row'] for case in proved), [0, 1, 2, 3])
        self.assertTrue(all(case['rows'][0] == case['rows'][1] for case in proved))
        self.assertTrue(all(len(case['paths']) == 4 for case in proved))
        refuted = [case for case in plan['combinations'] if 'clash' in case]
        self.assertEqual(len(refuted), 12)
        self.assertTrue(all(case['clash']['inequality'] == 0 and case['clash']['path'] for case in refuted))
        self.assertEqual([row['conjuncts'] for row in plan['target']['rows']], [4, 4, 4, 4])
        self.assertEqual([source['predicate'] for source in plan['sources']], ['andg', 'xorg'])

    def test_gates_join_without_an_inequality(self):
        # A mixed combination gives an input both constants; that makes every
        # equality of some joined row true, so nothing has to be refuted.
        plan = self.plan(distinct=())
        self.assertEqual(len(plan['combinations']), 16)
        self.assertTrue(all('row' in case and len(case['paths']) == 4 for case in plan['combinations']))

    def test_a_combination_that_proves_no_row_needs_the_inequality(self):
        with self.assertRaises(AssertionError):
            self.plan(GUARDED, (FIRST, SECOND), ())
        plan = self.plan(GUARDED, (FIRST, SECOND))
        self.assertEqual(sorted('clash' in case for case in plan['combinations']), [False, False, True, True])

    def test_a_joined_table_that_lacks_a_row_is_rejected(self):
        registry = definitions()
        registry['joined']['elements'] = registry['joined']['elements'][:3]
        with self.assertRaises(AssertionError):
            self.plan(registry=registry)

    def test_a_source_that_is_no_table_is_rejected(self):
        registry = definitions()
        registry['andg']['elements'][0] = '(in[u_3,u_1])'
        with self.assertRaises((AssertionError, KeyError)):
            self.plan(registry=registry)


class TableJoinVerifierTests(unittest.TestCase):
    def setUp(self):
        from tests.test_harness import make_proof_line, make_state_minimal
        self.line = make_proof_line
        self.state = make_state_minimal()
        self.state.current_gl_binary = definitions()
        self.facts = [make_proof_line(text, 'main', 'task formulation')
                      for text in (AND_GATE, XOR_GATE, FIRST, SECOND, DISTINCT)]

    def check(self, row):
        from verifier import check_table_join
        return check_table_join(row, [*self.facts, row], self.state)

    def test_a_join_of_gates_passes_with_and_without_the_inequality(self):
        self.assertTrue(self.check(self.line(JOINED, 'main', 'table join', AND_GATE, 'main', XOR_GATE, 'main')))
        cited = self.line(JOINED, 'main', 'table join', AND_GATE, 'main', XOR_GATE, 'main', DISTINCT, 'main')
        self.assertTrue(self.check(cited))
        scoped = self.line(JOINED, 'main_boundary_case', 'table join', AND_GATE, 'main', XOR_GATE, 'main')
        self.assertTrue(self.check(scoped))

    def test_a_join_that_needs_the_inequality_fails_without_it(self):
        self.assertFalse(self.check(self.line(GUARDED, 'main', 'table join', FIRST, 'main', SECOND, 'main')))
        cited = self.line(GUARDED, 'main', 'table join', FIRST, 'main', SECOND, 'main', DISTINCT, 'main')
        self.assertTrue(self.check(cited))

    def test_a_cited_statement_must_be_a_row_of_the_chapter(self):
        row = self.line(GUARDED, 'main', 'table join', FIRST, 'main', SECOND, 'main', '!(=[o,z])', 'main')
        self.assertFalse(self.check(row))

    def test_a_citation_outside_the_scope_chain_fails(self):
        row = self.line(JOINED, 'main', 'table join', AND_GATE, 'main_boundary_case', XOR_GATE, 'main')
        self.assertFalse(self.check(row))

    def test_one_table_is_no_join(self):
        self.assertFalse(self.check(self.line(JOINED, 'main', 'table join', AND_GATE, 'main', DISTINCT, 'main')))

    def test_a_wrong_joined_table_fails(self):
        self.assertFalse(self.check(self.line(JOINED, 'main', 'table join', FIRST, 'main', SECOND, 'main')))


if __name__ == '__main__':
    unittest.main()
