# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

import html,re,unittest
from proof_reader_html import witness_mpl_html,disintegration_witness_table
from common_definition_expansion import expanded_definition
from proof_export.mpl import Atom
from visu_helpers import ReadableForm,_Caption,_HTML
from tests.project_notations import NOTATIONS,SLOT_LETTERS


class WitnessPopupTests(unittest.TestCase):
    def reader(self):
        definitions={
            'sequence':{'category':'existence','signature':'(sequence[u_1,u_2,u_3,u_4,u_5])','elements':['(interval[u_1,u_2,u_3,u_4,1])','(fXY[u_5,1,u_1])']},
            'and0':{'category':'and','signature':'(and0[u_1,u_2])','elements':['(in[u_1,u_2])','(=[u_1,u_1])']},
            'and1':{'category':'and','signature':'(and1[u_1,u_2,u_3,u_4,u_5])','elements':['(sequence[u_1,u_2,u_3,u_4,u_5])','(in[u_4,u_1])']},
        }
        return ReadableForm(definitions,{},NOTATIONS,True,SLOT_LETTERS)

    def test_mpl_emphasizes_only_complete_free_witness_tokens(self):
        expression='(&(in[h₁,N])(>[h₁](in[h₁,N])(in[h₁,M]))(in[h₁₂,N])!(=[h₁,a]))'
        shown=witness_mpl_html(expression,'h₁')
        self.assertEqual(shown.count('class="witness-symbol"'),2)
        self.assertEqual(html.unescape(re.sub('<[^>]+>','',shown)),expression)
        self.assertNotIn('>h₁₂</strong>',shown)
        with self.assertRaisesRegex(AssertionError,'name is required'):
            witness_mpl_html(expression,'')

    def test_common_emphasis_covers_function_names_without_leaking_or_rebinding(self):
        base=self.reader()
        reader=base.presentation(emphasized_tokens={'h₁'})
        expression='(&(in[h₁,N])(in2[a,b,h₁])(in[h₁₂,N]))'
        self.assertEqual(reader.formula(expression).count('class="witness-symbol"'),2)
        self.assertNotIn('witness-symbol',base.formula(expression))
        self.assertNotIn('witness-symbol',reader.formula('(>[h₁](in[h₁,N])(=[h₁,h₁]))'))

    def test_table_emphasizes_the_current_witness_in_both_halves(self):
        details=[dict(name='h₁',source='!(>[h](in[h,N])!(in[h,M]))',first='(in[h₁,N])',second='(in[h₁,M])')]
        table=disintegration_witness_table(details,str,html.escape,witness_mpl_html)
        self.assertEqual(table.count('class="witness-symbol"'),3)
        self.assertIn('<strong class="witness-symbol">h₁</strong> →',table)

    def test_expanded_forms_have_no_popup_but_named_children_still_do(self):
        reader=self.reader().presentation(annotate_compacts=True)
        self.assertNotIn('data-common-definition',reader.formula('(and0[a,N])'))
        self.assertNotIn('data-common-definition',reader.formula('(>[](in[a,N])(=[a,a]))'))
        nested=reader.formula('(and1[N,+,i0,x̃,g̃])')
        self.assertEqual(nested.count('data-common-definition'),1)
        self.assertIn('data-mpl-name="sequence"',nested)
        self.assertNotIn('data-mpl-name="and1"',nested)

    def test_fresh_internal_names_skip_supplied_internal_tokens(self):
        caption=_Caption({},_HTML,{'§1','§3'})
        self.assertEqual(caption.fresh(),'§2')
        self.assertEqual(caption.fresh(),'§4')

    def test_popup_preserves_supplied_function_while_introducing_the_interval(self):
        reader=self.reader().presentation(annotate_compacts=True)
        caption=reader._caption(_HTML,{'N','+','i0','x̃'})
        function=caption.fresh()
        caption.prefer(function,('g',))
        atom=Atom('sequence',('N','+','i0','x̃',function))
        expanded=expanded_definition(atom,reader)
        self.assertEqual(expanded.inner.conclusion.inner.arguments[0],function)
        text,_=reader._atom(atom,False,{},caption)
        key=re.search(r'data-common-definition="([a-f0-9]+)"',text).group(1)
        body=html.unescape(re.sub('<[^>]+>','',reader.common_popups[key]['body']))
        body=' '.join(body.split())
        self.assertRegex(body,r'ĝ:\s*M̂\s*→\s*ℕ')
        self.assertNotRegex(body,r'M̂:\s*M̂\s*→')
        self.assertEqual(caption.minted,1)
        self.assertEqual(set(caption.fresh_letters),{function})
