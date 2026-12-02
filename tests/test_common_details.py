# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

import html,json,re,unittest
from common_proof_view import original_copy_name, scoped_copy_names, is_copy_identity, common_view_plan, common_source
from common_definition_popup import embed_common_definitions
from visu_helpers import ReadableForm, _HTML, _Caption, _Leaf, _flatten_chain, _Existence
from proof_export.mpl import Atom, parse_mpl
from tests.project_notations import NOTATIONS,SLOT_LETTERS


class CommonDetailTests(unittest.TestCase):
    def reader(self):
        definitions={'interval':{'category':'and','signature':'(interval[u_1,u_2,u_3,u_4,u_5])',
                                 'elements':['(in[u_3,u_1])','(in[u_4,u_1])']},
                     'implication0':{'category':'implication','signature':'(implication0[u_1])',
                                     'elements':['(in[0,u_1])','(=[0,0])']}}
        definitions['and0']={'category':'and','signature':'(and0[u_1,u_2,u_3])','elements':['(in[u_2,u_1])','(in[u_3,u_1])']}
        return ReadableForm(definitions,{},NOTATIONS,True,SLOT_LETTERS)

    def test_original_copy_names_are_transitive_and_scope_local(self):
        rows=[['(=[a,b_copy])','main','variable copy'],
              ['(=[b_copy,rec2])','main_boundary_left','variable copy'],
              ['(=[z,rec2])','main_boundary_right','variable copy'],
              ['(in[rec2,N])','main_boundary_left_boundary_nested','task formulation']]
        maps=scoped_copy_names(rows)
        self.assertEqual(maps['main_boundary_left']['rec2'],'a')
        self.assertEqual(maps['main_boundary_left_boundary_nested']['rec2'],'a')
        self.assertEqual(maps['main_boundary_right']['rec2'],'z')
        self.assertNotIn('rec2',maps['main'])
        self.assertEqual(original_copy_name('i0_copy_copy',{}),'i0')
        with self.assertRaisesRegex(AssertionError,'Cyclic'):
            original_copy_name('a',{'a':'b','b':'a'})
        with self.assertRaisesRegex(AssertionError,'Conflicting'):
            scoped_copy_names(rows+[['(=[z,b_copy])','main','variable copy']])

    def test_copy_equalities_and_their_citations_are_omitted_only_in_common(self):
        aliases={'rec2':'k'}
        self.assertTrue(is_copy_identity('(=[rec2,k])',aliases))
        for value in ('!(=[rec2,k])','(=[rec2,m])','(in[rec2,N])','(=[k,k])'):
            self.assertFalse(is_copy_identity(value,aliases))
        rows=[['(=[rec2,k])','main','symmetry of equality','(=[k,rec2])','main'],
              ['(=[k,rec2])','main','variable copy']]
        before=[row[:] for row in rows]
        view=common_view_plan(rows,{'kind':'root'},[[('local',1)],[]])
        self.assertEqual(view['hidden'],{0,1})
        self.assertEqual(common_source(0,view,{}),('omitted',None))
        self.assertEqual(rows,before)

    def test_caption_preserves_formal_usage_and_protects_bound_names(self):
        base=self.reader()
        reader=base.presentation(copy_aliases={'rec2':'k'},collapse_copies=True)
        self.assertIs(reader.presentation_base,base)
        caption=reader._caption(_HTML)
        text=caption.token('rec2')
        self.assertIn('copy-mixed',text)
        self.assertIn('copy-common">k',text)
        self.assertEqual(caption.used_tokens,{'rec2'})
        self.assertNotIn('copy-common',caption.token('rec2',bound=True))
        chain=_flatten_chain(parse_mpl('(>[rec2](in[rec2,N])(=[rec2,rec2]))'))
        text=reader._chain(chain,caption,True,True)[0]
        self.assertNotIn('copy-common',text)
        self.assertEqual(caption.protected,set())
        node=_Existence(('rec2',),(Atom('in',('rec2','N')),Atom('=',('rec2','rec2'))))
        self.assertNotIn('copy-common',reader._existence(node,False,{},caption)[0])
        self.assertIn('copy-common',reader.formula('(in[rec2,N])'))
        self.assertNotIn('copy-common',base.formula('(in[rec2,N])'))

    def test_common_popup_substitutes_actual_arguments_without_changing_usage(self):
        reader=self.reader().presentation(annotate_compacts=True)
        atom=Atom('interval',('N','+','a','b','M'))
        state=reader._caption(_HTML,set(atom.arguments),binding={'a':'p','b':'q'})
        from unittest.mock import patch
        with patch.object(reader, '_formula', wraps=reader._formula) as formula:
            text,strength=reader._atom(atom,False,{},state)
        self.assertTrue(formula.call_args_list)
        for call in formula.call_args_list:
            popup_state = call.args[2]
            self.assertIs(popup_state.definitions,reader.definitions)
            self.assertIsNot(popup_state,state)
            self.assertIsNot(popup_state.used_tokens,state.used_tokens)
        key=re.search(r'data-common-definition="([a-f0-9]+)"',text).group(1)
        payload=reader.common_popups[key]
        self.assertIn('p',payload['body'])
        self.assertIn('q',payload['body'])
        self.assertNotIn('u_1',payload['body'])
        self.assertNotIn('data-common-definition',payload['body'])
        reference=self.reader()._atom(atom,False,{},_Caption(reader.definitions,_HTML,set(atom.arguments),{'a':'p','b':'q'}))
        self.assertIn(reference[0],text)
        self.assertNotIn('data-common-definition',reader._atom(Atom('in',('a','N')),False,{},state)[0])
        negative=reader._atom(atom,True,{},state)[0]
        self.assertNotEqual(text,negative)
        reader.definitions.pop('interval')
        with self.assertRaisesRegex(AssertionError, 'no popup definition'):
            reader._atom(atom,False,{},state)

    def test_popup_payload_is_page_local_and_script_safe(self):
        definitions={'aa':{'title':'A','body':'</script><span>safe</span>'},'bb':{'title':'B','body':'unused'}}
        page='<html><body><span data-common-definition="aa">A</span></body></html>'
        result=embed_common_definitions(page,definitions)
        self.assertIn('\\u003c/script\\u003e',result)
        self.assertNotIn('unused',result)
        self.assertEqual(embed_common_definitions('plain',definitions),'plain')
        with self.assertRaisesRegex(AssertionError,'missing'):
            embed_common_definitions(page,{})

    def test_popup_wrapper_keeps_existing_parentheses(self):
        reader=self.reader().presentation(annotate_compacts=True)
        formula=reader.formula('(and0[N,a,b])')
        formula='<span class="common-compact" data-common-definition="aa">'+formula+'</span>'
        enclosed=_HTML.parentheses(formula)
        self.assertEqual(_HTML.parentheses(enclosed),enclosed)
