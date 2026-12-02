# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Unfolding captions identify their actual source before the expanded result."""
import unittest
from proof_reader_html import complete_caption
from visu_helpers import ReadableForm
from tests.project_notations import NOTATIONS


class UnfoldingCaptionTests(unittest.TestCase):
    def setUp(self):
        self.readable = ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        self.source = "(preorder[N,+,rec,k])"
        self.expanded = "(&(in[rec,N])(in[k,N]))"
        self.row = [self.expanded, "main", "expansion", self.source, "main"]

    def test_source_uses_the_actual_variables_before_the_expanded_result(self):
        for tag in ("expansion", "expansion for integration"):
            with self.subTest(tag=tag):
                self.row[2] = tag
                caption = complete_caption(self.row, self.readable)
                source = self.readable.formula(self.source)
                result = self.readable.formula(self.expanded)
                self.assertIn('UNFOLDING:', caption)
                self.assertIn(source, caption)
                self.assertIn(result, caption)
                self.assertLess(caption.index(source), caption.index(result))
                self.assertIn('data-source-expression="(preorder[N,+,rec,k])"', caption)
                self.assertNotIn('expansion-source-link', caption)

    def test_source_links_to_the_supplied_scoped_destination(self):
        self.row[4] = 'main_boundary_case'
        caption = complete_caption(self.row, self.readable, citation_urls=('#c247s2-entry8',))
        self.assertIn('class="common-source-link expansion-source-link"', caption)
        self.assertIn('href="#c247s2-entry8"', caption)
        self.assertIn('data-source-namespace="main_boundary_case"', caption)

    def test_source_without_a_page_still_has_an_explicit_reading(self):
        caption = complete_caption(self.row, self.readable, citation_urls=(None,))
        self.assertIn(self.readable.formula(self.source), caption)
        self.assertNotIn('expansion-source-link', caption)

    def test_missing_source_or_wrong_citation_count_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, 'exactly one recorded source'):
            complete_caption(self.row[:3], self.readable)
        with self.assertRaisesRegex(AssertionError, 'one citation destination'):
            complete_caption(self.row, self.readable, citation_urls=())

    def test_integration_target_keeps_its_target_label(self):
        row = [self.expanded + '_integration_goal', 'main', 'expansion for integration', self.source, 'main']
        caption = complete_caption(row, self.readable)
        self.assertIn('TO PROVE:', caption)
        self.assertNotIn('UNFOLDING:', caption)
