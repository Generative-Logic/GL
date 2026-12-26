"""Nested placement retains all scope boundaries and checks every dependency."""
from collections import Counter
from html.parser import HTMLParser
import random
import re
import unittest
from unittest.mock import patch
from proof_hierarchy import (is_reader_theorem, resolved_citations, resolved_dependencies, nested_order,
                             cite_case_facts_locally, localize_case_derivations,
                             hierarchical_scope_items, order_main_hierarchies)
import generate_full_proof_graph as html
import visu_helpers
from tests.project_notations import NOTATIONS

CHILD='main_boundary_subproof_(Q[x])'
NESTED=CHILD+'_boundary_subproof_(B[x])'
THEOREM='(>[N,x](AnchorPeano[N])(>[](A[x])(>[](P[x])(G[x]))))'

def fixture():
    return [['(G[x])','main','implication','(Q[x])',CHILD,'(P[x])','main'],
            ['(Q[x])',CHILD,'implication','(B[x])',NESTED,'(A[x])','main'],
            ['(B[x])',NESTED,'implication','(X[x])',CHILD],
            ['(P[x])','main','task formulation'],
            ['(X[x])',CHILD,'task formulation'],
            ['(A[x])','main','task formulation']]

class Elements(HTMLParser):
    def __init__(self,text):
        super().__init__();self.ids=[];self.links=[];self.feed(text)
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        if tag=='a' and 'href' in a:self.links.append(a['href'])

class HierarchyTests(unittest.TestCase):
    def setUp(self):
        # Captions read through the render-time ReadableForm, which the books create for each graph.
        patcher = patch.object(html, "_readable_form_for_render", visu_helpers.ReadableForm({}, {}, NOTATIONS))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_supported_anchor_selection_and_unknown_book_identity(self):
        self.assertTrue(is_reader_theorem(THEOREM))
        other=THEOREM.replace('AnchorPeano','AnchorIncubator')
        self.assertFalse(is_reader_theorem(other));self.assertFalse(is_reader_theorem('(G[x])'))
        rows=fixture();ts=[[THEOREM,'single chapter proof','-1'],[other,'single chapter proof','-1']]
        result=order_main_hierarchies(ts,{'a':rows,'b':rows},[['a'],['b']],set())
        self.assertIs(result['b'],rows)
        self.assertEqual(Counter(map(tuple,result['a'])),Counter(map(tuple,rows)))
        with self.assertRaisesRegex(AssertionError,'missing processed'):
            order_main_hierarchies(ts,{},[['a'],['b']],set())

    def test_recursive_order_is_complete_goal_last_and_idempotent(self):
        rows=fixture();edges=resolved_dependencies(rows,set())
        self.assertEqual(edges,{(1,0),(3,0),(2,1),(5,1),(4,2)})
        result=nested_order(rows,edges)
        self.assertEqual(result[0],rows[0]);self.assertEqual(Counter(map(tuple,result)),Counter(map(tuple,rows)))
        self.assertEqual(nested_order(result,resolved_dependencies(result,set())),result)
        positions={tuple(r):i for i,r in enumerate(reversed(result))}
        self.assertTrue(all(positions[tuple(rows[a])]<positions[tuple(rows[b])] for a,b in edges))
        items=hierarchical_scope_items(result)
        self.assertEqual(sum(kind=='row' for seq in items.values() for kind,_ in seq),len(rows))
        self.assertIn(('scope',NESTED),items[CHILD])
        self.assertIn(('scope',CHILD),items['main'])

    def test_parent_rows_must_move_when_insertion_alone_cannot_work(self):
        rows=[['(G[x])','main','implication','(Q[x])',CHILD],
              ['(A[x])','main','task formulation'],
              ['(Q[x])',CHILD,'implication','(A[x])','main']]
        result=nested_order(rows,resolved_dependencies(rows,set()))
        self.assertEqual([r[0] for r in reversed(result)],['(A[x])','(Q[x])','(G[x])'])

    def test_contraction_cycle_is_rejected_without_flattening(self):
        rows=[['(G[x])','main','implication','(Q[x])',CHILD],
              ['(Q[x])',CHILD,'implication','(A[x])','main'],
              ['(A[x])','main','implication','(P[x])',CHILD],
              ['(P[x])',CHILD,'task formulation']]
        edges=resolved_dependencies(rows,set())
        with self.assertRaisesRegex(AssertionError,'cyclic nested'):
            nested_order(rows,edges)

    def test_unresolved_cycles_invalid_shapes_and_goal_consumers_assert(self):
        with self.assertRaisesRegex(AssertionError,'unresolved citation'):
            resolved_dependencies([['(G[x])','main','implication','(A[x])','main']],set())
        with self.assertRaises(AssertionError):resolved_dependencies([],set())
        with self.assertRaises(AssertionError):resolved_dependencies([['(G[x])','main','implication','bad']],set())
        rows=[['(G[x])','main','task formulation'],['(A[x])','main','implication','(G[x])','main']]
        with self.assertRaisesRegex(AssertionError,'cyclic nested'):nested_order(rows,{(0,1)})
        with self.assertRaises(AssertionError):nested_order([['(G[x])','other','task formulation']],set())

    def test_exact_alias_template_compilation_and_or_companion_resolution(self):
        theorem='(>[x](P[x])(Q[x]))';alias='(>[y](P[y])(Q[y]))'
        rows=[['(Q[a])','main','implication',alias,'main'],[theorem,'main','theorem']]
        self.assertEqual(resolved_dependencies(rows,{theorem}),{(1,0)})
        self.assertEqual(resolved_dependencies([['(Q[a])','main','compilation',alias,'main']],{theorem}),set())
        self.assertEqual(resolved_dependencies([['(Q[a])','main','premise element','(P[a])_integration_goal',CHILD]],set()),set())
        self.assertEqual(resolved_dependencies([['(or0[a])','main','or theorem',theorem,'main','(U[a])','main']],{theorem}),set())
        exact=[['(Q[a])','main','zoom in',alias,'main'],[theorem,'main','theorem']]
        with self.assertRaisesRegex(AssertionError,'unresolved citation'):resolved_dependencies(exact,set())
        with self.assertRaisesRegex(AssertionError,'duplicate alpha-equivalent'):
            resolved_dependencies([[theorem,'main','theorem'],[alias,'main','theorem']],set())

    def test_reflexive_equality_resolves_without_a_row_and_prefers_one(self):
        rule='(>[y](=[y,y])(Q[y]))'
        rows=[['(Q[a])','main','implication',rule,'main','(=[a,a])','main'],[rule,'main','task formulation']]
        self.assertEqual(resolved_dependencies(rows,set()),{(1,0)})
        rows.append(['(=[a,a])','main','task formulation'])
        self.assertEqual(resolved_dependencies(rows,set()),{(1,0),(2,0)})
        with self.assertRaisesRegex(AssertionError,'unresolved citation'):
            resolved_dependencies([['(Q[a])','main','implication','(=[a,b])','main']],set())

    def test_noncontiguous_scope_cannot_be_rendered_as_one_card(self):
        rows=[['(G[x])','main','task formulation'],['(Q[x])',CHILD,'task formulation'],
              ['(A[x])','main','task formulation'],['(B[x])',CHILD,'task formulation']]
        with self.assertRaisesRegex(AssertionError,'noncontiguous'):
            hierarchical_scope_items(rows)
        with self.assertRaises(AssertionError):hierarchical_scope_items([])

    @patch('visu_helpers.ReadableForm.rule_application', side_effect=lambda derived, *args, **options: derived)
    @patch('proof_reader_html.complete_caption', return_value='')
    @patch.object(html, '_row_caption_html', return_value='')
    def test_inline_html_has_nested_cards_correct_anchors_and_continuous_numbers(self, caption, common_caption, application):
        original=fixture()
        for row in original:
            for i,cell in enumerate(row):
                for letter in 'GQBPXA':cell=cell.replace(f'({letter}[x])',f'(in[x,{letter}])')
                row[i]=cell
        rows=nested_order(original,resolved_dependencies(original,set()))
        text=html.render_stack_with_subproofs(rows,prefix='c1s0',hierarchical=True)
        parsed=Elements(text)
        self.assertEqual(len(parsed.ids),len(set(parsed.ids)))
        self.assertIn('c1s0-block-1-1-1-1',parsed.ids)
        self.assertLess(parsed.ids.index('c1s0-block-1-1-1'),parsed.ids.index('c1s0-entry0'))
        child_goal=next(i for i,r in enumerate(rows) if r[0]=='(in[x,Q])' and r[1].count('_boundary_')==1)
        self.assertLess(parsed.ids.index('c1s0-block-1-1-1-1'),parsed.ids.index(f'c1s0-entry{child_goal}'))
        self.assertEqual(re.findall(r'class="step-badge">\((\d+)/6\)',text),[str(i) for i in range(1,7)])
        self.assertTrue(all(link[1:] in parsed.ids for link in parsed.links if link.startswith('#')))
        self.assertNotIn("proof-section-title'>Subproofs",text)
        self.assertIn('Expand all',text);self.assertEqual(text.count('subproof-card collapsed'),2)
        legacy=html.render_stack_with_subproofs(original)
        self.assertIn("proof-section-title'>Subproofs",legacy)

    def test_scope_fragment_direct_call_and_invalid_child_reference(self):
        row=['(in[x,N])','main','task formulation']
        result=html._render_scope_contents([row],[],'main','m',1,
            {'main':[('row',0)]},{},[0],1,{}, {})
        self.assertIn('m-entry0',Elements(result).ids)
        with self.assertRaises(AssertionError):
            html._render_scope_contents([row],[],'main','m',1,
                {'main':[('scope','main_boundary_missing')]},{},[0],1,{}, {})

    def test_implicit_intermediate_scope_is_an_intact_card(self):
        rows=[['(G[x])','main','implication','(B[x])',NESTED],
              ['(B[x])',NESTED,'task formulation']]
        result=nested_order(rows,resolved_dependencies(rows,set()))
        items=hierarchical_scope_items(result)
        self.assertEqual(items[CHILD],[('scope',NESTED)])
        self.assertEqual(nested_order(result,resolved_dependencies(result,set())),result)

    def test_fragment_formatter_keeps_indices_and_highlight_selection(self):
        text=html.format_stack_entries([['(in[x,N])','main','task formulation']],prefix='p',
            reverse_entries=False,entry_indices=[7],highlight_position=-1,global_counter=[3],global_total=9)
        self.assertIn('p-entry7',Elements(text).ids);self.assertIn('(4/9)',text)
        with self.assertRaises(AssertionError):
            html.format_stack_entries([['(P[x])','main','task formulation']],entry_indices=[])


class CaseCitationTests(unittest.TestCase):
    """A row inside an OR case cites the case's own fact, never the convergence that case feeds."""

    CASE1 = "main_boundary_ordis_(g[a,b])_((p[a]))"
    CASE2 = "main_boundary_ordis_(g[a,b])_((q[b]))"

    def chapter(self):
        return [
            ["(goal[a])", "main", "or convergence", "(g[a,b])", "main", "(goal[a])", self.CASE1, "(goal[a])", self.CASE2],
            ["(h[a])", "main", "or convergence", "(g[a,b])", "main", "(h[a])", self.CASE1, "(h[a])", self.CASE2],
            ["(goal[a])", self.CASE2, "implication", "(T)", "main", "(h[a])", "main"],
            ["(h[a])", self.CASE2, "implication", "(U)", "main", "(q[b])", self.CASE2],
            ["(h[a])", self.CASE1, "implication", "(U)", "main", "(p[a])", self.CASE1],
            ["(goal[a])", self.CASE1, "implication", "(T)", "main", "(h[a])", self.CASE1],
        ]

    def test_a_case_row_citing_the_convergence_of_its_case_cites_the_case_row(self):
        rows = self.chapter()
        result = cite_case_facts_locally(rows)
        self.assertEqual(result[2], ["(goal[a])", self.CASE2, "implication", "(T)", "main", "(h[a])", self.CASE2])
        self.assertEqual([r for i, r in enumerate(result) if i != 2], [r for i, r in enumerate(rows) if i != 2])
        self.assertEqual(rows[2][-1], "main")   # the input stays as it was
        self.assertEqual(cite_case_facts_locally(result), result)

    def test_a_row_deeper_inside_the_case_cites_the_case_row_too(self):
        nested = self.CASE2 + "_boundary_(r[a])"
        rows = self.chapter()
        rows[2][1] = nested
        self.assertEqual(cite_case_facts_locally(rows)[2][-1], self.CASE2)

    def test_rows_outside_the_cases_and_other_citations_stay(self):
        rows = self.chapter()
        rows[2][1] = "main_boundary_other"   # a scope below main that is no case of the convergence
        self.assertEqual(cite_case_facts_locally(rows), rows)
        plain = [["(h[a])", "main", "implication", "(U)", "main"],
                 ["(k[a])", self.CASE1, "implication", "(h[a])", "main"]]
        self.assertEqual(cite_case_facts_locally(plain), plain)   # the cited row is no convergence

    def test_a_convergence_without_the_case_row_asserts(self):
        rows = self.chapter()
        del rows[3]   # the convergence cites the second case's (h[a]), which the chapter no longer holds
        with self.assertRaisesRegex(AssertionError, "case row its chapter lacks"):
            cite_case_facts_locally(rows)

    def test_a_row_in_two_cases_of_one_convergence_asserts(self):
        inner = self.CASE1 + "_boundary_(z)"
        rows = [["(h[a])", "main", "or convergence", "(g[a,b])", "main", "(h[a])", self.CASE1, "(h[a])", inner],
                ["(h[a])", self.CASE1, "implication", "(U)", "main"],
                ["(h[a])", inner, "implication", "(U)", "main"],
                ["(k[a])", inner, "implication", "(h[a])", "main"]]
        with self.assertRaisesRegex(AssertionError, "two cases of one convergence"):
            cite_case_facts_locally(rows)


class CaseDerivationTests(unittest.TestCase):
    """An OR case derives for itself a parent-scope fact that rests on the convergences it feeds."""

    C1 = 'main_boundary_ordis_(andGate[i0,i1,v1,v2,v3])_((and30[v1,i0,v2,v3]))'
    C2 = 'main_boundary_ordis_(andGate[i0,i1,v1,v2,v3])_((and30[v1,i1,v2,v3]))'
    C3 = 'main_boundary_ordis_(andGate[i0,i1,v1,v2,v3])_((and31[v1,i0,v2,i1,v3]))'
    C4 = 'main_boundary_ordis_(andGate[i0,i1,v1,v2,v3])_((and31[v2,i0,v1,i1,v3]))'
    RULE = '(>[w1](in[w1,N])(>[w2](in[w2,N])(existence1[N,w1,w2,*])))'
    EXPANSION = '!(>[v6](in[v6,N])!(in3[v1,v2,v6,*]))'

    def cut(self):
        """Twenty rows of HWD1's chapter 541 (row 1.1b, a·b = c from the and gate), citations trimmed to the cut.

        Case C2 (a = 1, b = c) closes the goal from main's product witness v6 (rows 5, 6, 7), which rests on the
        convergences a ∈ ℕ and b ∈ ℕ (rows 8, 9) that every case feeds: the card C2 would stand on both sides of them.
        """
        C1, C2, C3, C4 = self.C1, self.C2, self.C3, self.C4
        return [
            ['(in3[v1,v2,v3,*])', 'main', 'or convergence', '(andGate[i0,i1,v1,v2,v3])', 'main', '(in3[v1,v2,v3,*])', C1,
             '(in3[v1,v2,v3,*])', C2, '(in3[v1,v2,v3,*])', C4, '(in3[v1,v2,v3,*])', C3],
            ['(in3[v1,v2,v3,*])', C1, 'equality1'],
            ['(in3[v1,v2,v6,*])', 'main', 'disintegration', self.EXPANSION, 'main'],
            [self.EXPANSION, 'main', 'expansion', '(existence1[N,v1,v2,*])', 'main'],
            ['(existence1[N,v1,v2,*])', 'main', 'implication', self.RULE, 'main', '(in[v2,N])', 'main', '(in[v1,N])', 'main'],
            ['(in[v2,N])', 'main', 'or convergence', '(andGate[i0,i1,v1,v2,v3])', 'main', '(in[v2,N])', C1,
             '(in[v2,N])', C2, '(in[v2,N])', C4, '(in[v2,N])', C3],
            ['(in[v1,N])', 'main', 'or convergence', '(andGate[i0,i1,v1,v2,v3])', 'main', '(in[v1,N])', C1,
             '(in[v1,N])', C2, '(in[v1,N])', C4, '(in[v1,N])', C3],
            ['(in[v2,N])', C1, 'equality1'],
            ['(in[v1,N])', C1, 'equality1'],
            ['(in[v2,N])', C2, 'equality1'],
            ['(andGate[i0,i1,v1,v2,v3])', 'main', 'task formulation'],
            [self.RULE, 'main', 'expansion'],
            ['(in3[v1,v2,v3,*])', C2, 'equality1', '(in3[v1,v2,v6,*])', 'main'],
            ['(in3[v1,v2,v3,*])', C4, 'equality1'],
            ['(in[v2,N])', C4, 'equality1'],
            ['(in3[v1,v2,v3,*])', C3, 'implication'],
            ['(in[v2,N])', C3, 'equality1'],
            ['(in[v1,N])', C4, 'equality1'],
            ['(in[v1,N])', C3, 'equality1'],
            ['(in[v1,N])', C2, 'equality1'],
        ]

    def test_the_case_of_chapter_541_derives_the_product_witness_itself_and_the_reader_reads_the_chapter(self):
        from proof_reader import expanded_rows, reader_plan
        rows = self.cut()
        with self.assertRaisesRegex(AssertionError, "cyclic reader block contraction"):
            reader_plan(rows, resolved_dependencies(rows, []))
        result = localize_case_derivations(rows)
        C2 = self.C2
        # The copies stand where main's rows 5, 6 and 7 stood; main's chain and convergences lost their consumers,
        # and so did the case rows that only fed the convergences; the case's goal cites its own product witness.
        self.assertEqual(result, [
            rows[0], rows[1],
            ['(in3[v1,v2,v6,*])', C2, 'disintegration', self.EXPANSION, C2],
            [self.EXPANSION, C2, 'expansion', '(existence1[N,v1,v2,*])', C2],
            ['(existence1[N,v1,v2,*])', C2, 'implication', self.RULE, 'main', '(in[v2,N])', C2, '(in[v1,N])', C2],
            rows[9], rows[10], rows[11],
            ['(in3[v1,v2,v3,*])', C2, 'equality1', '(in3[v1,v2,v6,*])', C2],
            rows[13], rows[15], rows[19],
        ])
        plan = reader_plan(result, resolved_dependencies(result, []))
        self.assertEqual(sorted(expanded_rows(plan)), list(range(len(result))))
        self.assertEqual(localize_case_derivations(result), result)
        self.assertEqual(rows, self.cut())   # the input stays as it was

    def test_a_chapter_without_such_a_case_comes_back_unchanged(self):
        chapter = CaseCitationTests().chapter()
        local = cite_case_facts_locally(chapter)
        self.assertEqual(localize_case_derivations(local), local)
        rows = self.cut()
        rows[12][3:] = [self.RULE, 'main']   # the case cites a parent row resting on nothing it feeds
        self.assertEqual(localize_case_derivations(rows), rows)

    def test_a_case_holding_the_fact_itself_cites_its_own_row(self):
        rows = self.cut()
        own = ['(existence1[N,v1,v2,*])', self.C2, 'implication', self.RULE, 'main', '(in[v2,N])', self.C2,
               '(in[v1,N])', self.C2]
        rows.append(own)
        result = localize_case_derivations(rows)
        self.assertEqual([r for r in result if r[0] == '(existence1[N,v1,v2,*])'], [own])
        self.assertIn([self.EXPANSION, self.C2, 'expansion', '(existence1[N,v1,v2,*])', self.C2], result)

    def test_a_convergence_without_the_case_row_asserts(self):
        rows = [r for r in self.cut() if r[:2] != ['(in[v2,N])', self.C2]]
        with self.assertRaisesRegex(AssertionError, "case row its chapter lacks"):
            localize_case_derivations(rows)

    def test_expr_info_and_finalization_hierarchy_cache(self):
        import proof_hierarchy as ph
        import proof_processing as pp
        info_ordinary = ph._expr_info("(>[x](P[x])(Q[x]))")
        info_goal = ph._expr_info("(P[a])_integration_goal")
        info_refl = ph._expr_info("(=[v1,v1])")
        self.assertEqual(info_ordinary[0], "(>[x](P[x])(Q[x]))")
        self.assertNotEqual(info_goal[2], info_ordinary[2])
        self.assertTrue(info_refl[3])
        with self.assertRaises(AssertionError):
            ph._expr_info("(P[x])trailing")
        rows = fixture()
        t1 = "(>[N,x](AnchorPeano[N])(>[](A[x])(G[x])))"
        t2 = "(>[N,y](AnchorPeano[N])(>[](B[y])(H[y])))"
        with patch.object(ph, "resolved_dependencies", wraps=ph.resolved_dependencies) as dep_fn:
            with pp.finalization_chapter_cache():
                res1 = ph.order_main_hierarchies([[t1]], {"a": rows}, [["a"]], set())
                res2 = ph.order_main_hierarchies([[t1], [t2]], {"a": rows, "b": [["(H[y])", "main", "task formulation"]]}, [["a"], ["b"]], set())
                self.assertEqual(res1["a"], res2["a"])
                self.assertEqual(dep_fn.call_count, 2)

    def test_resolved_citations_matches_naive_scan_and_error_contracts(self):
        from proof_export.citation_policy import is_reflexive_equality_text, resolve_citation_source
        from proof_export.graph import INTEGRATION_GOAL_SCOPE, parse_scoped_expression
        from proof_export.mpl import alpha_key, to_mpl

        def naive_resolved_citations(rows, known_theorems):
            known = frozenset(alpha_key(parse_scoped_expression(t).expression) for t in known_theorems)
            row_keys = []
            row_aliases = []
            row_cites = []
            for row in rows:
                sc = parse_scoped_expression(row[0])
                row_keys.append((to_mpl(sc.expression), row[1], sc.proof_scope))
                row_aliases.append((alpha_key(sc.expression), row[1], sc.proof_scope))
                cites = []
                for j in range(3, len(row), 2):
                    csc = parse_scoped_expression(row[j])
                    ckey = (to_mpl(csc.expression), row[j + 1], csc.proof_scope)
                    calias = (alpha_key(csc.expression), row[j + 1], csc.proof_scope)
                    cites.append((
                        ckey, calias, calias[0] in known,
                        csc.proof_scope == INTEGRATION_GOAL_SCOPE,
                        is_reflexive_equality_text(row[j]),
                    ))
                row_cites.append(tuple(cites))
            produced = set(row_keys)
            available, theorem_available, resolved = {}, {}, {}
            pending = set(range(len(rows)))
            while pending:
                chosen = None
                chosen_sources = None
                for i in sorted(pending, reverse=True):
                    tag = rows[i][2]
                    sources = []
                    ready = True
                    for exact, alias_tok, imported, is_goal, is_refl in row_cites[i]:
                        kind, source = resolve_citation_source(
                            tag, exact, alias_tok, available, theorem_available, produced,
                            imported, is_goal, optional_companion=(tag == "or theorem"), reflexive=is_refl,
                        )
                        if kind == "pending":
                            ready = False
                            break
                        sources.append((kind, source))
                    if ready:
                        chosen = i
                        chosen_sources = sources
                        break
                assert chosen is not None, (
                    f"unresolved citation or cyclic proof rows: {sorted(pending, reverse=True)}"
                )
                pending.remove(chosen)
                resolved[chosen] = chosen_sources
                available[row_keys[chosen]] = chosen
                if rows[chosen][2] == "theorem":
                    tok = row_aliases[chosen]
                    assert tok not in theorem_available, "duplicate alpha-equivalent theorem import"
                    theorem_available[tok] = chosen
            return resolved

        thm_a = "(>[x](P[x])(Q[x]))"
        thm_a_alias = "(>[y](P[y])(Q[y]))"
        thm_b = "(>[x](R[x])(S[x]))"
        thm_b_alias = "(>[z](R[z])(S[z]))"
        # Exercise exact-and-alias dual waiter waking, duplicate exact producers,
        # zoom in blocking alias fallback, compilation preferring theorem,
        # optional or-theorem companion, integration goal template, and reflexivity.
        hand_rows = [
            ["(G[a])", "main", "implication", thm_a_alias, "main", "(=[a,a])", "main",
             "(P[a])_integration_goal", CHILD],
            ["(Z[a])", "main", "zoom in", thm_a, "main"],
            ["(C[a])", "main", "compilation", thm_b_alias, "main", thm_a_alias, "main"],
            ["(or0[a])", "main", "or theorem", thm_b, "main", "(U[a])", "main"],
            [thm_a, "main", "implication", "(T[a])", "main"],
            [thm_a, "main", "theorem"],
            ["(=[a,a])", "main", "task formulation"],
            ["(T[a])", "main", "task formulation"],
        ]
        self.assertEqual(
            resolved_citations(hand_rows, {thm_b}),
            naive_resolved_citations(hand_rows, {thm_b}),
        )

        # Duplicate alpha-equivalent theorem imports must assert identically.
        dup_rows = [[thm_a, "main", "theorem"], [thm_a_alias, "main", "theorem"]]
        with self.assertRaisesRegex(AssertionError, "duplicate alpha-equivalent theorem import"):
            resolved_citations(dup_rows, set())

        # Unresolved and cyclic rows must report the exact reverse-ordered pending indices.
        cyc_rows = [
            ["(G[a])", "main", "implication", "(A[a])", "main"],
            ["(A[a])", "main", "implication", "(B[a])", "main"],
            ["(B[a])", "main", "implication", "(A[a])", "main"],
            ["(Leaf[a])", "main", "task formulation"],
        ]
        with self.assertRaisesRegex(AssertionError, r"\[2, 1, 0\]"):
            resolved_citations(cyc_rows, set())

        # Randomized parity across 60 acyclic multi-scope chapters with mixed tags and aliases.
        rng = random.Random(20261223)
        namespaces = ["main", CHILD, NESTED]
        vars_pool = ["x", "y", "z"]
        for _ in range(60):
            n = rng.randint(4, 18)
            known = set()
            if rng.random() < 0.7:
                known.add(thm_b)
            rows = []
            # Build in forward topological order first, then shuffle indices.
            built = []
            seen_thm_aliases = set()
            for idx in range(n):
                ns = rng.choice(namespaces)
                v = rng.choice(vars_pool)
                if idx < 3 or rng.random() < 0.25:
                    if rng.random() < 0.35:
                        head = f"(>[{v}](P{idx % 3}[{v}])(Q{idx % 3}[{v}]))"
                        alias = ("thm", idx % 3, ns)
                        if alias not in seen_thm_aliases:
                            seen_thm_aliases.add(alias)
                            built.append([head, ns, "theorem"])
                            continue
                    head = "(=[a,a])" if rng.random() < 0.2 else f"(F{idx}[a])"
                    built.append([head, ns, "task formulation"])
                    continue
                tag = rng.choice(["implication", "implication", "compilation", "zoom in", "or theorem"])
                head = f"(F{idx}[a])"
                row = [head, ns, tag]
                n_cites = rng.randint(1, 3)
                for _c in range(n_cites):
                    choice = rng.random()
                    if choice < 0.12:
                        row += ["(=[a,a])", rng.choice(namespaces)]
                    elif choice < 0.22:
                        row += [f"(P{idx}[a])_integration_goal", CHILD]
                    elif choice < 0.32 and tag == "or theorem":
                        row += [f"(Opt{idx}[a])", ns]
                    elif choice < 0.45 and known:
                        row += [thm_b_alias if tag != "zoom in" else thm_b, ns]
                    else:
                        src = rng.choice(built)
                        src_expr, src_ns, src_tag = src[0], src[1], src[2]
                        if src_tag == "theorem" and tag != "zoom in" and rng.random() < 0.6:
                            nv = rng.choice(vars_pool)
                            old_v = src_expr[3]
                            src_expr = src_expr.replace(f"[{old_v}]", f"[{nv}]")
                        row += [src_expr, src_ns]
                built.append(row)
            rng.shuffle(built)
            rows = built
            self.assertEqual(
                resolved_citations(rows, known),
                naive_resolved_citations(rows, known),
            )

if __name__=='__main__':unittest.main()

