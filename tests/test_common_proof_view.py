# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Common-only presentation keeps exact source identities and original mixed links."""
import unittest
from unittest.mock import patch
from html.parser import HTMLParser
import generate_full_proof_graph as generator
import visu_helpers
from common_proof_view import (is_anchor_expression, common_view_plan, common_source, mode_link_attributes)
from proof_reader_html import render_reader_proof, complete_caption
from proof_export.mpl import alpha_key, parse_mpl
from tests.project_notations import NOTATIONS


class CommonProofViewTests(unittest.TestCase):
    def test_anchor_detection_requires_a_positive_outer_application(self):
        self.assertTrue(is_anchor_expression('(AnchorPeano[N,i0,s,+,*,i1])_integration_goal'))
        for expression in ('!(AnchorPeano[N,i0,s,+,*,i1])', '(>[](AnchorPeano[N,i0,s,+,*,i1])(in[a,N]))', '(in[a,N])'):
            self.assertFalse(is_anchor_expression(expression))

    def test_anchor_construction_and_private_support_are_hidden(self):
        rows = [['(AnchorTest[N])','main','implication'], ['(in[a,N])','main','task formulation']]
        root = dict(kind='root', children=[dict(kind='integration', goal=0, members={0,1})])
        view = common_view_plan(rows, root, [[], []])
        self.assertEqual(view['hidden'], {0,1})
        self.assertEqual(common_source(0, view, {}), ('omitted',None))
        with self.assertRaisesRegex(AssertionError, 'hidden private'):
            common_source(1, view, {})

    def test_symmetry_sources_are_followed_transitively(self):
        rows = [['(=[a,b])','main','symmetry of equality','(=[b,a])','main'],
                ['(=[b,a])','main','symmetry of equality','(=[a,b])','main'],
                ['(=[a,b])','main','task formulation']]
        view = common_view_plan(rows, dict(kind='root'), [[('local',1)],[('local',2)],[]])
        self.assertEqual(view['hidden'], {0,1})
        self.assertEqual(common_source(0, view, {}), ('local',2))
        self.assertEqual(rows[0][3], '(=[b,a])')

    def test_negative_symmetry_and_external_sources(self):
        rows = [['!(=[b,a])','main','symmetry of inequality','!(=[a,b])','main']]
        view = common_view_plan(rows, dict(kind='root'), [[('theorem',None)]])
        self.assertEqual(common_source(0, view, {}), ('theorem','!(=[a,b])'))
        with self.assertRaisesRegex(AssertionError, 'established source'):
            common_view_plan(rows, dict(kind='root'), [[('optional',None)]])

    def test_anchor_disintegrations_keep_their_original_local_sources(self):
        for source in ('(AnchorTest[N,i0])', '(AnchorTest[N,i0_copy])', '(AnchorTest[M,i0])'):
            rows = [['(in[i0,N])', 'main', 'disintegration', source, 'main']]
            block = dict(kind='disintegration', source=(source,'main'), members={0})
            view = common_view_plan(rows, block, [[('theorem', None)]])
            self.assertFalse(view['hidden'])
            self.assertFalse(view['aliases'])
            self.assertEqual(common_source(0, view, {}), ('local', 0))

    def test_source_resolution_handles_repeats_and_rejects_cycles(self):
        view = dict(hidden=set(), omitted=set(), aliases={})
        self.assertEqual(common_source(0, view, {0:1}), ('local',1))
        with self.assertRaisesRegex(AssertionError, 'Cyclic'):
            common_source(0, view, {0:1,1:0})

    def test_mode_link_attributes_preserve_mixed_and_escape_values(self):
        self.assertEqual(mode_link_attributes('#a','#a'), '')
        self.assertIn('data-common-href=""', mode_link_attributes('#a',None))
        attributes = mode_link_attributes('#a','page.html?a=1&b=2','A "title"')
        self.assertIn('data-mixed-href="#a"', attributes)
        self.assertIn('&amp;', attributes)
        self.assertIn('&quot;title&quot;', attributes)

    def test_renderer_keeps_symmetry_in_mixed_and_redirects_its_common_citation(self):
        rows = [['(in[b,N])','main','equality1','(in[a,N])','main','(=[b,a])','main'],
                ['(=[b,a])','main','symmetry of equality','(=[a,b])','main'],
                ['(=[a,b])','main','task formulation'], ['(in[a,N])','main','task formulation']]
        reader = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        with patch.object(generator,'_readable_form_for_render',reader):
            rendered = render_reader_proof(rows,'c9s0',generator,[])
        self.assertIn('id="c9s0-entry1"', rendered)
        self.assertIn('data-common-target="#c9s0-entry2"', rendered)
        self.assertIn('data-mixed-href="#c9s0-entry1" data-common-href="#c9s0-entry2" data-common-label="(2)"', rendered)
        self.assertIn('symmetry of equality', rendered)

    def test_inline_formula_links_keep_separate_mode_destinations(self):
        reader = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        row = ['(=[a,a])','main','implication','(>[x](in[x,N])(=[x,x]))','main','(in[a,N])','main']
        html = complete_caption(row, reader, citation_urls=('#rule','#premise'), common_citation_urls=('anchor.html#rule',None))
        self.assertIn('data-mixed-href="#rule" data-common-href="anchor.html#rule"', html)
        self.assertIn('data-mixed-href="#premise" data-common-href=""', html)
        with self.assertRaisesRegex(AssertionError, 'must match'):
            complete_caption(row, reader, citation_urls=('#rule','#premise'), common_citation_urls=('#only',))
