# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Disintegration columns preserve literal forms and exact existential descriptions."""
import unittest
from html.parser import HTMLParser
from proof_reader_html import (disintegration_product_columns,
                               disintegration_witness_details, disintegration_witness_table)


class Products(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.kind = None
        self.groups = {'fact': [], 'rule': []}
        self.feed(markup)
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'data-product-kind' in attrs:
            self.kind = attrs['data-product-kind']
        if 'data-product-expression' in attrs:
            self.groups[self.kind].append(attrs['data-product-expression'])


class DisintegrationColumnsTests(unittest.TestCase):
    def test_only_literal_outer_positive_implications_are_rules(self):
        rule = '(>[x](in[x,N])(in[x,S]))'
        expressions = ['(implication9[N,S])', rule, '!' + rule, '(&(in[a,N])' + rule + ')', '(in[a,N])']
        columns = disintegration_product_columns(expressions, ['same arrow reading'] * len(expressions))
        self.assertEqual(Products(columns).groups, {'fact': [expressions[i] for i in (0, 2, 3, 4)], 'rule': [rule]})
        self.assertEqual(columns.count('same arrow reading'), 5)

    def test_empty_category_is_explicit_and_mismatched_readings_assert(self):
        columns = disintegration_product_columns(['(in[a,N])'], ['a ∈ N'])
        self.assertEqual(columns.count('>None<'), 1)
        self.assertIn('>Facts<', columns)
        self.assertIn('>Rules<', columns)
        with self.assertRaisesRegex(AssertionError, 'one reading'):
            disintegration_product_columns(['(in[a,N])'], [])

    def details(self, source, result='(in[x,N])'):
        rows = [[result, 'main', 'disintegration', source, 'main']]
        block = dict(kind='disintegration', namespace='main', members={0})
        return disintegration_witness_details(rows, block)

    def test_witness_has_both_halves_with_double_negation_removed(self):
        source = '!(>[x](in[x,N])!(in[x,S]))'
        self.assertEqual(self.details(source), [dict(name='x', source=source, first='(in[x,N])', second='(in[x,S])')])

    def test_positive_conclusion_is_negated_in_the_witness_description(self):
        source = '!(>[x](in[x,N])(in[x,S]))'
        self.assertEqual(self.details(source)[0]['second'], '!(in[x,S])')

    def test_nested_witness_uses_its_own_binder_halves(self):
        source = '!(>[x](in[x,N])(>[y](in[y,S])!(=[x,y])))'
        details = self.details(source, '(&(in[x,N])(in[y,S]))')
        self.assertEqual([entry['name'] for entry in details], ['x', 'y'])
        self.assertEqual(details[0]['second'], '!(>[y](in[y,S])!(=[x,y]))')
        self.assertEqual(details[1], dict(name='y', source='!(>[y](in[y,S])!(=[x,y]))', first='(in[y,S])', second='(=[x,y])'))

    def test_unused_rebound_and_positive_universal_names_are_not_witnesses(self):
        source = '!(>[x,y](in[x,N])!(in[y,S]))'
        self.assertEqual([entry['name'] for entry in self.details(source)], ['x'])
        self.assertEqual(self.details(source, '(>[x,y](in[x,N])(in[y,S]))'), [])
        self.assertEqual(self.details('(>[x](in[x,N])(in[x,S]))'), [])

    def test_details_reject_wrong_block_scope_and_missing_source(self):
        row = ['(in[x,N])', 'main', 'disintegration', '!(>[x](in[x,N])!(in[x,S]))', 'main']
        for block in (dict(kind='integration', namespace='main', members={0}),
                      dict(kind='disintegration', namespace='other', members={0})):
            with self.assertRaises(AssertionError):
                disintegration_witness_details([row], block)
        with self.assertRaises(AssertionError):
            disintegration_witness_details([row[:3]], dict(kind='disintegration', namespace='main', members={0}))

    def test_table_keeps_one_name_and_two_halves_per_witness(self):
        details = self.details('!(>[x](in[x,N])!(in[x,S]))')
        table = disintegration_witness_table(details, str, lambda expression: 'reading:' + expression)
        self.assertEqual(table.count('class="witness-name"'), 1)
        self.assertEqual(table.count('class="witness-half"'), 2)
        self.assertIn('<strong class="witness-symbol">x</strong> →', table)
        for expression in ('(in[x,N])', '(in[x,S])'):
            self.assertIn('reading:' + expression, table)

    def test_table_rejects_absent_witnesses_or_halves(self):
        with self.assertRaises(AssertionError):
            disintegration_witness_table([], str, str)
        details = self.details('!(>[x](in[x,N])!(in[x,S]))')
        details[0]['second'] = ''
        with self.assertRaisesRegex(AssertionError, 'both existence halves'):
            disintegration_witness_table(details, str, str)
