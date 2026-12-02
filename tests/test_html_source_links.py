"""Rule links survive repeated theorem entries; disintegration inputs link to their sources."""
import unittest
from html.parser import HTMLParser
from unittest.mock import patch
import generate_full_proof_graph as generator
import visu_helpers
from proof_reader import reader_plan, expanded_rows
from proof_hierarchy import resolved_dependencies
from proof_reader_html import render_reader_proof
from tests.project_notations import NOTATIONS, SLOT_LETTERS
from tests.test_proof_reader import AND9, disintegration_rows


class SourceLinks(HTMLParser):
    def __init__(self, text):
        super().__init__(); self.sources=[]; self.feed(text)
    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        if tag=='a' and 'disintegration-source-link' in attrs.get('class','').split():
            self.sources.append(attrs)


class ProofSourceLinkTests(unittest.TestCase):
    def test_repeated_identical_theorem_has_one_renamed_target(self):
        theorem='(>[p](in[p,N])(or1[N,p,s,i0]))'
        renamed='(>[p̃](in[p̃,N])(or1[N,p̃,s,i0]))'
        targets=dict([(theorem,'chapter60.html'),(theorem,'chapter61.html')])
        shapes=generator._theorem_shape_targets(targets)
        with patch.dict(generator.theorem_to_file,targets,clear=True), patch.dict(generator.theorem_shape_to_file,shapes,clear=True):
            self.assertEqual(generator._resolve_theorem_target(theorem),'chapter61.html')
            self.assertEqual(generator._resolve_theorem_target(renamed),'chapter61.html')

    def test_distinct_statements_with_an_ambiguous_shape_stay_unresolved(self):
        first='(>[x](in[x,A])(=[x,x]))'
        second='(>[x](in[x,B])(=[x,x]))'
        self.assertEqual(generator._theorem_shape_targets({first:'chapter1.html',second:'chapter2.html'}),{})
        with self.assertRaisesRegex(AssertionError,'missing theorem'):
            generator._theorem_shape_targets({'':'chapter1.html'})

    def render(self, imported=False, destination=None, sibling=None):
        rows=disintegration_rows()
        if imported: rows[-1][2]='theorem'
        tree=reader_plan(rows,resolved_dependencies(rows,[]))
        rows=[rows[i] for i in reversed(expanded_rows(tree))]
        reader=visu_helpers.ReadableForm(AND9,{},NOTATIONS,structured_implications=True,slot_letters=SLOT_LETTERS)
        targets={'(and9[a,b,N])':destination} if destination else {}
        with patch.object(generator,'_readable_form_for_render',reader), patch.dict(generator.theorem_to_file,targets,clear=True), patch.dict(generator.theorem_shape_to_file,{},clear=True), patch.dict(generator.sibling_theorem_to_file,{'(and9[a,b,N])':sibling} if sibling else {},clear=True), patch.dict(generator.sibling_theorem_shape_to_file,{},clear=True):
            return rows,SourceLinks(render_reader_proof(rows,'c9s0',generator,[])).sources

    def test_from_links_to_the_retained_scoped_source_in_both_notations(self):
        rows,links=self.render()
        index=next(i for i,row in enumerate(rows) if row[0]=='(and9[a,b,N])')
        self.assertEqual([link['href'] for link in links],[f'#c9s0-entry{index}']*2)
        self.assertTrue(all(link['data-source-namespace']=='main' for link in links))
        self.assertIn('common-source-link',links[1]['class'])

    def test_imported_source_uses_its_real_chapter(self):
        _,links=self.render(imported=True,destination='chapter9.html')
        self.assertEqual([link['href'] for link in links],['chapter9.html']*2)

    def test_import_without_a_proof_page_does_not_get_a_fabricated_link(self):
        _,links=self.render(imported=True)
        self.assertEqual(links,[])

    def test_sibling_source_uses_the_peer_books_chapter(self):
        _,links=self.render(imported=True,sibling='../../full_proof_graph/chapter9.html')
        self.assertEqual([link['href'] for link in links],['../../full_proof_graph/chapter9.html']*2)
