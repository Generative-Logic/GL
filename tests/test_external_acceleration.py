# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Output and lifetime regressions for external pipeline acceleration."""

import random
import re
import sys
import tempfile
import unittest
import json
import contextlib
import io
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import generate_full_proof_graph as html
import preferred_names
import process_proof_graphs as processed
from configuration_reader import configuration_reader
from proof_export import mpl
from dataclasses import FrozenInstanceError
import run_modes


class ReverseCitationTests(unittest.TestCase):
    def test_index_preserves_first_nonself_match_and_missing_sources(self):
        rng = random.Random(419)
        records = [(f'theorem{i}', 'direct', '-1') for i in range(36)]
        leading = [3*i for i in range(len(records))]
        paths = {name: [name] for name, _, _ in records}
        stacks = {name: [[f'theorem{rng.randrange(40)}', 'main', 'theorem']
                         for _ in range(14)] + [[], ['short'], [name, 'main', 'origin']]
                  for name, _, _ in records}
        # Different source names can have an equal display identity. First
        # source order and exclusion of the citing record must both survive.
        rename = lambda name: 'same' if name in ('theorem0', 'theorem1') else name
        stacks['theorem0'] += [['theorem0', 'main', 'theorem']]
        expected = {}
        for i, (name, _, _) in enumerate(records):
            for row in stacks[name]:
                if len(row) < 3 or row[2] != 'theorem':
                    continue
                for j, (source, _, _) in enumerate(records):
                    if i != j and rename(source) == rename(row[0]):
                        expected.setdefault(leading[j], set()).add(leading[i])
                        break
        with mock.patch.object(html.os.path, 'exists', return_value=True), \
             mock.patch.object(html, 'read_stack', side_effect=lambda path, _: stacks[path]), \
             mock.patch.object(html, 'rename_theorem', side_effect=rename) as renamed:
            self.assertEqual(html._build_used_by(records, paths, leading), expected)
            self.assertLess(renamed.call_count, 600)

    def test_empty_and_absent_chapters(self):
        self.assertEqual(html._build_used_by([], {}, []), {})
        with mock.patch.object(html.os.path, 'exists', return_value=False):
            self.assertEqual(html._build_used_by([('x', '', '')], {'x': ['absent']}, [0]), {})

    def test_misaligned_chapter_numbers_assert(self):
        with self.assertRaises(AssertionError):
            html._build_used_by([('x', '', '')], {}, [])


class RenderCacheTests(unittest.TestCase):
    def test_cache_scopes_restore_after_success_and_failure(self):
        def render(*_):
            self.assertIsNotNone(html._RENDER_CACHE.get())
            with mock.patch.object(html, '_resolve_theorem_target', return_value='one.html') as resolve:
                first = html.wrap_clickable('(p[x])')
                self.assertEqual(first, html.wrap_clickable('(p[x])'))
                self.assertEqual(resolve.call_count, 1)
            return first
        with mock.patch.object(html, '_generate_proof_graph_pages', side_effect=render):
            self.assertIn('one.html', html.generate_proof_graph_pages(None))
            self.assertIsNone(html._RENDER_CACHE.get())
        with mock.patch.object(html, '_generate_proof_graph_pages', side_effect=ValueError('expected')):
            with self.assertRaisesRegex(ValueError, 'expected'):
                html.generate_proof_graph_pages(None)
        self.assertIsNone(html._RENDER_CACHE.get())
        with mock.patch.object(html, '_resolve_theorem_target', return_value='two.html'):
            self.assertIn('two.html', html.wrap_clickable('(p[x])'))

    def test_chapter_cache_returns_independent_rows_and_expires(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'chapter.txt'
            path.write_text('(p[x])\tmain\torigin\n\n', encoding='utf-8')
            def render(*_):
                first = html.read_stack(path, None)
                first[0][0] = 'changed'
                first[1].append('changed')
                self.assertEqual(html.read_stack(path, None), [['(p[x])','main','origin'],[]])
            with mock.patch.object(html, '_generate_proof_graph_pages', side_effect=render):
                html.generate_proof_graph_pages(None)
            path.write_text('(q[x])\tmain\torigin\n', encoding='utf-8')
            self.assertEqual(html.read_stack(path, None)[0][0], '(q[x])')

    def test_actual_cached_and_uncached_render_match(self):
        config = configuration_reader(Path(__file__).resolve().parent.parent/'files/runs/main/configs/ConfigVisu.json')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'processed_proof_graph'
            source.mkdir()
            (source/'global_theorem_list.txt').write_text(
                '(in[x,N])\tsingle chapter proof\t-1\n'
                '(in[y,N])\tproved not broadcast\t-1\n',
                encoding='utf-8',
            )
            (source/'0_single_chapter_proof.txt').write_text('(in[x,N])\tmain\torigin\n', encoding='utf-8')
            (source/'1_proved_not_broadcast.txt').write_text('(in[y,N])\tmain\torigin\n', encoding='utf-8')
            with mock.patch.object(html, 'build_gl_binary_map', return_value={}):
                html._generate_proof_graph_pages(config, source, root/'oracle')
                html.generate_proof_graph_pages(config, source, root/'cached')
            expected = {p.name:p.read_bytes() for p in (root/'oracle').iterdir() if p.is_file()}
            self.assertEqual(expected, {p.name:p.read_bytes() for p in (root/'cached').iterdir() if p.is_file()})


class FinalizationTests(unittest.TestCase):
    def _finalize(self, failing):
        """Run _finish_full_graphs with recorded fakes; `failing` names the step that raises."""
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as patches:
            root = Path(directory)
            (root/'.debug').mkdir()
            calls = []
            def start(command, **kwargs):
                if '_process_incubator_worker' in command[2]:
                    name = 'processing'
                elif '_verify_main_worker' in command[2]:
                    name = 'main_verifier'
                    Path(command[3]).write_text(json.dumps({'success':10,'failure':0}), encoding='utf-8')
                else:
                    name = 'rendering'
                    Path(command[3]).write_text(json.dumps({'success':20,'failure':0}), encoding='utf-8')
                calls.append(f'spawn {name}')
                return mock.Mock(wait=mock.Mock(side_effect=lambda: calls.append(f'join {name}') or 0))
            def step(name, result=None):
                def run(*_, **keywords):
                    calls.append(name if 'lean_kernel_check_running' not in keywords
                                 else (name, keywords['lean_kernel_check_running']))
                    if failing == name:
                        raise RuntimeError(f'{name} failure')
                    return result
                return run
            patches.enter_context(mock.patch.object(run_modes, 'PROJECT_ROOT', root))
            patches.enter_context(mock.patch.object(run_modes.process_proof_graphs, 'create_processed_proof_graph', side_effect=step('process')))
            patches.enter_context(mock.patch.object(run_modes.subprocess, 'Popen', side_effect=start))
            patches.enter_context(mock.patch.object(run_modes.lean_live, 'write_main_export', side_effect=step('lean', root/'lean_export')))
            patches.enter_context(mock.patch.object(run_modes.lean_live, 'find_lake', return_value=root/'lake'))
            patches.enter_context(mock.patch.object(run_modes.lean_live, 'start_kernel_check', side_effect=step('start kernel', 'check')))
            patches.enter_context(mock.patch.object(run_modes.lean_live, 'finish_kernel_check', side_effect=step('finish kernel')))
            patches.enter_context(mock.patch.object(run_modes, '_write_main_book', side_effect=lambda config, tree, running, family: (
                calls.append(('html', running)), failing == 'html' and (_ for _ in ()).throw(RuntimeError('html failure')))))
            patches.enter_context(mock.patch.object(run_modes.verifier, 'run_verifier', side_effect=step('verify')))
            patches.enter_context(mock.patch.object(run_modes.verifier, 'print_report'))
            patches.enter_context(mock.patch.object(run_modes.verifier, 'get_totals', return_value=(10,0)))
            patches.enter_context(contextlib.redirect_stdout(io.StringIO()))
            tree = {'run_dir': str(root), 'batches': [], 'tip': 'T', 'families': ['main', 'incubator']}
            if failing is None:
                self.assertEqual(run_modes._finish_full_graphs(None, True, True, html=True, tree=tree), (30,0))
            else:
                with self.assertRaisesRegex(RuntimeError, f'{failing} failure'):
                    run_modes._finish_full_graphs(None, True, True, html=True, tree=tree)
            return calls

    def test_dependencies_counts_and_background_kernel_check(self):
        self.assertEqual(self._finalize(None), [
            'spawn processing', 'process', 'join processing', 'spawn rendering', 'lean',
            'start kernel', 'spawn main_verifier', ('html', True), 'join main_verifier',
            'finish kernel', 'join rendering'])

    def test_failures_still_join_every_child_and_the_kernel_check(self):
        self.assertEqual(self._finalize('lean'), [
            'spawn processing', 'process', 'join processing', 'spawn rendering', 'lean', 'join rendering'])
        self.assertEqual(self._finalize('process'), ['spawn processing', 'process', 'join processing'])
        self.assertEqual(self._finalize('html'), [
            'spawn processing', 'process', 'join processing', 'spawn rendering', 'lean',
            'start kernel', 'spawn main_verifier', ('html', True), 'finish kernel',
            'join main_verifier', 'join rendering'])
        self.assertEqual(self._finalize('finish kernel'), [
            'spawn processing', 'process', 'join processing', 'spawn rendering', 'lean',
            'start kernel', 'spawn main_verifier', ('html', True), 'join main_verifier',
            'finish kernel', 'join rendering'])

    def test_main_verifier_worker_and_html_false_in_process_path(self):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory)/'main_verifier.json'
            with mock.patch.object(run_modes.verifier, 'run_verifier', return_value='state') as verify, \
                 mock.patch.object(run_modes.verifier, 'print_report') as report, \
                 mock.patch.object(run_modes.verifier, 'get_totals', return_value=(12, 1)), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                run_modes._verify_main_worker(str(result), str(Path(directory)/'proc'), True)
            self.assertEqual(json.loads(result.read_text(encoding='utf-8')), {'success': 12, 'failure': 1})
            verify.assert_called_once_with(str(Path(directory)/'proc'))
            report.assert_called_once_with('state')
            self.assertIn('Running Shortcut Proof Graph Verifier', out.getvalue())

            root = Path(directory)
            (root/'.debug').mkdir()
            with mock.patch.object(run_modes, 'PROJECT_ROOT', root), \
                 mock.patch.object(run_modes.process_proof_graphs, 'create_processed_proof_graph'), \
                 mock.patch.object(run_modes.lean_live, 'write_main_export', return_value=None), \
                 mock.patch.object(run_modes.subprocess, 'Popen', side_effect=AssertionError('must stay in-process')), \
                 mock.patch.object(run_modes.verifier, 'run_verifier', return_value='state') as inproc_verify, \
                 mock.patch.object(run_modes.verifier, 'print_report'), \
                 mock.patch.object(run_modes.verifier, 'get_totals', return_value=(7, 0)), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_modes._finish_full_graphs(None, True, False, html=False), (7, 0))
            inproc_verify.assert_called_once()

            failing = mock.Mock(wait=mock.Mock(return_value=5))
            log_path = root/'.debug'/'mv.log'
            log_path.write_text('boom\n', encoding='utf-8')
            log_handle = log_path.open('r', encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(AssertionError, 'Main verifier finalization failed'):
                    run_modes._join_finalization_worker((failing, log_handle, result), label='Main verifier finalization')

    def test_double_failure_still_joins_rendering_and_preserves_primary_exception(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as patches:
            root = Path(directory)
            (root/'.debug').mkdir()
            calls = []

            def start(command, **kwargs):
                if '_process_incubator_worker' in command[2]:
                    name, code = 'processing', 0
                elif '_verify_main_worker' in command[2]:
                    name, code = 'main_verifier', 5
                else:
                    name, code = 'rendering', 0
                calls.append(f'spawn {name}')
                return mock.Mock(wait=mock.Mock(side_effect=lambda: calls.append(f'join {name}') or code))

            def finish_kernel(_check):
                calls.append('finish kernel')
                raise RuntimeError('kernel failure')

            def fail_html(_config, _tree, _running, _family):
                calls.append('html')
                raise RuntimeError('html failure')

            patches.enter_context(mock.patch.object(run_modes, 'PROJECT_ROOT', root))
            patches.enter_context(mock.patch.object(run_modes.process_proof_graphs, 'create_processed_proof_graph'))
            patches.enter_context(mock.patch.object(run_modes.subprocess, 'Popen', side_effect=start))
            patches.enter_context(mock.patch.object(run_modes.lean_live, 'write_main_export', return_value=root/'lean_export'))
            patches.enter_context(mock.patch.object(run_modes.lean_live, 'find_lake', return_value=root/'lake'))
            patches.enter_context(mock.patch.object(run_modes.lean_live, 'start_kernel_check', return_value='check'))
            patches.enter_context(mock.patch.object(run_modes.lean_live, 'finish_kernel_check', side_effect=finish_kernel))
            patches.enter_context(mock.patch.object(run_modes, '_write_main_book', side_effect=fail_html))
            patches.enter_context(contextlib.redirect_stdout(io.StringIO()))
            tree = {'run_dir': str(root), 'batches': [], 'tip': 'T', 'families': ['main', 'incubator']}
            with self.assertRaisesRegex(RuntimeError, 'html failure'):
                run_modes._finish_full_graphs(None, True, True, html=True, tree=tree)
            self.assertIn('finish kernel', calls)
            self.assertIn('join main_verifier', calls)
            self.assertIn('join rendering', calls)

    def test_workers_run_their_statement_and_require_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'.debug').mkdir()
            with mock.patch.object(run_modes, 'PROJECT_ROOT', root), contextlib.redirect_stdout(io.StringIO()) as out:
                worker = run_modes._start_finalization_worker(
                    'probe_', "import sys, pathlib; print('probe ran'); pathlib.Path(sys.argv[1]).write_text(sys.argv[2])", ['payload'])
                run_modes._join_finalization_worker(worker)
                self.assertEqual(worker[2].read_text(), 'payload')
                self.assertEqual(worker[2].parent, root/'.debug')
                failing = run_modes._start_finalization_worker('probe_', 'raise SystemExit(3)', [])
                with self.assertRaisesRegex(AssertionError, 'Incubator finalization failed'):
                    run_modes._join_finalization_worker(failing)
            self.assertIn('probe ran', out.getvalue())

    def test_incubator_processing_worker_arranges_the_incubator_book(self):
        with mock.patch.object(run_modes, 'configuration_reader', return_value='config'), \
             mock.patch.object(run_modes.process_proof_graphs, 'create_processed_proof_graph') as process:
            run_modes._process_incubator_worker()
        incubator = run_modes.output_folder('incubator')
        process.assert_called_once_with('config', raw_dir=incubator / 'raw_proof_graph',
                                        proc_dir=incubator / 'processed_proof_graph',
                                        theorems_dir=incubator / 'theorems')

    def test_failed_child_asserts_and_disabled_graphs_do_no_work(self):
        self.assertEqual(run_modes._finish_full_graphs(None, False, False), (0,0))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'.debug').mkdir()
            with mock.patch.object(run_modes,'PROJECT_ROOT',root), \
                 mock.patch.object(run_modes.subprocess,'Popen',return_value=mock.Mock(wait=mock.Mock(return_value=7))), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(AssertionError, 'Incubator finalization failed'):
                    run_modes._finish_full_graphs(None, False, True)

    def test_worker_returns_real_verification_counts_and_keeps_sibling_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory)/'result.json'
            with mock.patch.object(run_modes,'configuration_reader',return_value=None), \
                 mock.patch.object(run_modes.tree_books,'write_books',
                                   return_value={'chapters':3,'books':{'I':{'chapters':3,'sections':[('I',3)]}},
                                                 'left_out':{}}) as book, \
                 mock.patch.object(run_modes.verifier,'run_verifier',return_value='state') as verify, \
                 mock.patch.object(run_modes.verifier,'print_report'), \
                 mock.patch.object(run_modes.verifier,'get_totals',return_value=(15,2)), \
                 contextlib.redirect_stdout(io.StringIO()):
                tree = Path(directory)/'tree.json'
                tree.write_text(json.dumps({'run_dir': str(Path(directory)/'run'), 'batches': [{'name': 'I', 'config': 'I'}]}))
                run_modes._finalize_incubator_worker(str(result), True, False, str(tree))
                self.assertEqual(json.loads(result.read_text()), {'success':15,'failure':2})
                # The incubator book comes from the run's views; the verifier reads the view's own graph.
                self.assertEqual(book.call_args.args[1:], (Path(directory)/'run', [{'name': 'I', 'config': 'I'}], 'incubator'))
                self.assertEqual(verify.call_args.args[0], str(run_modes.PROJECT_ROOT/'files/runs/main/incubator/processed_proof_graph'))
                # A finalization without an incubator graph of its own writes the book and verifies nothing.
                run_modes._finalize_incubator_worker(str(result), False, False, str(tree))
                self.assertEqual(json.loads(result.read_text()), {'success':0,'failure':0})
                self.assertEqual(verify.call_count, 1)
                # One that writes no book only verifies.
                run_modes._finalize_incubator_worker(str(result), True, False, str(Path(directory)/'absent.json'), False)
                self.assertEqual(book.call_count, 2)


class MplCacheTests(unittest.TestCase):
    def test_immutable_parse_and_alpha_results_match_uncached_functions(self):
        source = '(>[x](p[x,y])(>[z](q[x,z])(r[z,y])))'
        tree = mpl.parse_mpl(source)
        self.assertEqual(tree, mpl.parse_mpl.__wrapped__(source))
        self.assertIs(tree, mpl.parse_mpl(source))
        with self.assertRaises(FrozenInstanceError):
            tree.bound_variables = ('changed',)
        self.assertEqual(mpl.alpha_key(tree), mpl.alpha_key.__wrapped__(tree))
        renamed = mpl.parse_mpl('(>[a](p[a,y])(>[b](q[a,b])(r[b,y])))')
        self.assertEqual(mpl.alpha_key(tree), mpl.alpha_key(renamed))
        different_free = mpl.parse_mpl(source.replace(',y', ',other'))
        self.assertNotEqual(mpl.alpha_key(tree), mpl.alpha_key(different_free))

    def test_invalid_input_remains_an_error_on_repeated_calls(self):
        for _ in range(2):
            with self.assertRaises(AssertionError):
                mpl.parse_mpl('(p[x])trailing')


class ProcessedCacheTests(unittest.TestCase):
    def test_cached_and_uncached_runs_match_and_do_not_retain_configuration(self):
        config = configuration_reader(Path(__file__).resolve().parent.parent /
                                      'files/runs/main/configs/ConfigVisu.json')
        theorem = '(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(in[7,1])))'
        # Deliberately duplicate/scaffolded rows exercise renaming, not proof passes.
        # The case localization is a proof pass over chapters the fixed point has
        # made unique in scoped identity, so it is replaced like the fixed point.
        with mock.patch.object(processed, 'process_to_fixed_point', side_effect=lambda ts,ss,*_,anchor_batches=None,sections=None: (ts,ss)), \
             mock.patch.object(processed, 'order_main_hierarchies', side_effect=lambda ts,ss,*_: ss), \
             mock.patch.object(processed, 'localize_case_derivations', side_effect=lambda rows: rows), \
             tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'raw_proof_graph'
            raw.mkdir()
            (root / 'theorems').mkdir()
            (raw / 'global_theorem_list.txt').write_text(theorem+'\tsingle chapter proof\t-1\n', encoding='utf-8')
            cell = '(>[8](in[8,1])(in[8,1]))'
            rows = [f'{theorem}\tmain\ttask formulation',
                    f'{cell}\tmain\tdisintegration\t{theorem}\tmain',
                    f'{cell}\tmain\tequality1\t{cell}\tmain',
                    f'{theorem}\tmain_child\tzoom in\t{theorem}\tmain']
            (raw / '0_single_chapter_proof.txt').write_text('\n'.join(rows)+'\n', encoding='utf-8')
            with mock.patch.object(processed, 'cache', side_effect=lambda function: function):
                processed.create_processed_proof_graph(config, raw, root/'oracle')
            with mock.patch.object(processed, 'classify_args_by_defset',
                                   wraps=processed.classify_args_by_defset) as classify:
                processed.create_processed_proof_graph(config, raw, root/'cached')
                calls = classify.call_count
                processed.create_processed_proof_graph(config, raw, root/'again')
                self.assertEqual(classify.call_count, 2*calls)
            oracle = {p.name: p.read_bytes() for p in (root/'oracle').iterdir()}
            for label in ('cached', 'again'):
                self.assertEqual(oracle, {p.name:p.read_bytes() for p in (root/label).iterdir()})


class IncubatorTheoremListTests(unittest.TestCase):
    ANCHOR = '(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])'

    def _raw(self, root, theorems):
        raw = root / 'raw_proof_graph'
        raw.mkdir()
        (root / 'theorems').mkdir()
        (raw / 'global_theorem_list.txt').write_text(
            ''.join(f'{theorem}\tsingle chapter proof\t-1\n' for theorem in theorems), encoding='utf-8')
        for index, theorem in enumerate(theorems):
            (raw / f'{index}_single_chapter_proof.txt').write_text(f'{theorem}\tmain\ttask formulation\n', encoding='utf-8')
        return raw

    def test_list_holds_the_arranged_lines_in_prover_order_without_chapters(self):
        config = configuration_reader(Path(__file__).resolve().parent.parent / 'files/runs/main/configs/ConfigVisu.json')
        theorems = [self.ANCHOR + '(>[10](in[10,1])(in[10,1])))', self.ANCHOR + '(>[10](in[10,2])(in[10,2])))']
        # The arrangement is replaced by a reversal: the book reorders, the list does not.
        with mock.patch.object(processed, 'process_to_fixed_point', side_effect=lambda ts, ss, *_, anchor_batches=None, sections=None: (ts[::-1], ss)), \
             mock.patch.object(processed, 'order_main_hierarchies', side_effect=lambda ts, ss, *_: ss), \
             tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            raw = self._raw(root, theorems)
            processed.create_processed_proof_graph(config, raw, root / 'book', root / 'theorems')
            processed.create_processed_theorem_list(config, raw, root / 'list', root / 'theorems')
            book = (root / 'book' / 'global_theorem_list.txt').read_text(encoding='utf-8').splitlines()
            listed = (root / 'list' / 'global_theorem_list.txt').read_text(encoding='utf-8').splitlines()
            # The book gives the variables their book names; the list keeps the processing names the
            # simple-fact conversion reads.
            namer = preferred_names.Namer(config.data, {})
            named = ['	'.join([preferred_names.rename(expression, namer.theorem_names(expression)), *rest])
                     for expression, *rest in (line.split('	') for line in listed)]
            self.assertEqual(named, book[::-1])
            self.assertEqual({p.name for p in (root / 'list').iterdir()},
                             {'global_theorem_list.txt', 'external_theorems.txt'})
            prepared, stacks, externals, folder, attribution = processed._prepare_processed_graph(
                config, raw, root / 'list', root / 'theorems')
            self.assertEqual(['\t'.join(row) for row in prepared], listed)
            self.assertEqual(sorted(stacks), ['0_single_chapter_proof.txt', '1_single_chapter_proof.txt'])
            self.assertEqual((externals, folder, attribution), (set(), root / 'list', None))
            self.assertEqual({p.name for p in folder.iterdir()}, {'external_theorems.txt'})

    def test_main_book_theorems_are_refused(self):
        config = configuration_reader(Path(__file__).resolve().parent.parent / 'files/runs/main/configs/ConfigVisu.json')
        theorem = '(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(in[7,1])))'
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            raw = self._raw(root, [theorem])
            with self.assertRaisesRegex(AssertionError, 'incubator book only'):
                processed.create_processed_theorem_list(config, raw, root / 'list', root / 'theorems')

    def test_theorem_list_writer_keeps_rows_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            processed._write_theorem_list(folder, [['(b[x])', 'induction', 'x'], ['(a[y])', 'single chapter proof', '-1']])
            self.assertEqual((folder / 'global_theorem_list.txt').read_text(encoding='utf-8'),
                             '(b[x])\tinduction\tx\n(a[y])\tsingle chapter proof\t-1\n')


class TheoremRenameTests(unittest.TestCase):
    def test_theorem_takes_its_own_names_in_any_numbering(self):
        config = configuration_reader(Path(__file__).resolve().parent.parent /
                                      'files/runs/main/configs/ConfigVisu.json')
        # Supplied FTA row 110 and a compact implication's reconstruction of
        # it in first-appearance numbering: one theorem, one display form.
        anchor = '(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])'
        registered = anchor + ('(>[9,11](sequence[1,4,2,9,11])(>[10,12,13](appendToSequence[10,12,11,13])'
                               '(>[14](fold[1,3,4,5,13,2,9,14])(fold[1,3,4,5,11,2,9,14])))))')
        reconstructed = anchor + ('(>[9,10](sequence[1,4,2,9,10])(>[11,12,13](appendToSequence[11,12,10,13])'
                                  '(>[14](fold[1,3,4,5,13,2,9,14])(fold[1,3,4,5,10,2,9,14])))))')
        expected = ('(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])'
                    '(>[v1,V1](sequence[N,+,i0,v1,V1])(>[v2,v3,V2](appendToSequence[v2,v3,V1,V2])'
                    '(>[v4](fold[N,s,+,*,V2,i0,v1,v4])(fold[N,s,+,*,V1,i0,v1,v4])))))')
        for raw in (registered, reconstructed):
            renamed = processed.replace_keys_in_string(
                raw, processed.theorem_rename_map(raw, config))
            self.assertEqual(renamed, expected)
            self.assertIsNone(re.search(r'(?<=[\[,])\d+(?=[\],])', renamed))


if __name__ == '__main__':
    unittest.main()
