# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.


"""Independent scheduling and full-state oracles for exact layout acceleration."""
import itertools
import random
import unittest
from proof_layout import private_helper_order, frontier_order
from proof_layout_search import LayoutState


class ExactLayoutRuntimeTests(unittest.TestCase):
    def test_schedulers_match_full_scan_with_generic_vertices_and_terminals(self):
        randomizer = random.Random(83951)
        for size in (1, 4, 9, 31):
            for trial in range(16):
                order = [None] + [("vertex", index) for index in range(1, size)]
                randomizer.shuffle(order)
                rank = {vertex: index for index, vertex in enumerate(order)}
                possible = list(itertools.combinations(order, 2))
                edges = {edge for edge in possible if randomizer.random() < .2}
                precedence = {edge for edge in possible if randomizer.random() < .08}
                terminal = order[-1] if trial % 2 else None
                outgoing = {vertex: {b for a, b in edges if a == vertex} for vertex in order}
                remaining, reverse = set(order), []
                while remaining:
                    ready = [vertex for vertex in remaining if not any(
                        a == vertex and b in remaining for a, b in edges | precedence)]
                    if not reverse and terminal is not None:
                        chosen = terminal
                    else:
                        helpers = [vertex for vertex in ready
                                   if reverse and outgoing[vertex] == {reverse[-1]}]
                        chosen = max(helpers or ready, key=rank.__getitem__)
                    reverse.append(chosen)
                    remaining.remove(chosen)
                self.assertEqual(private_helper_order(order, edges, precedence, terminal),
                                 list(reversed(reverse)))
                remaining, live, expected = set(order), set(), []
                while remaining:
                    ready = [vertex for vertex in remaining if not any(
                        b == vertex and a in remaining for a, b in edges | precedence)
                        and (terminal is None or vertex != terminal or len(remaining) == 1)]
                    candidates = []
                    for vertex in ready:
                        rest = remaining - {vertex}
                        closed = {parent for parent in live if not outgoing[parent] & rest}
                        cost = int(bool(outgoing[vertex] & rest)) - len(closed)
                        candidates.append(((cost, -len(closed), rank[vertex]), vertex, closed))
                    _, chosen, closed = min(candidates, key=lambda item: item[0])
                    remaining.remove(chosen)
                    live -= closed
                    if outgoing[chosen] & remaining:
                        live.add(chosen)
                    expected.append(chosen)
                self.assertEqual(frontier_order(order, edges, precedence, terminal), expected)

    def test_insertion_sequences_retain_the_complete_exact_state(self):
        randomizer = random.Random(40383)
        for size in (9, 23, 53):
            for trial in range(5):
                order = list(range(size))
                randomizer.shuffle(order)
                edges = {edge for edge in itertools.combinations(order, 2)
                         if randomizer.random() < .15}
                precedence = {(order[0], order[-1])}
                state = LayoutState(order, edges, precedence, order[-1])
                for step in range(45):
                    # Leave a cached neighboring proposal before the insertion.
                    state.adjacent(randomizer.randrange(size - 1))
                    state.improve_insertion(randomizer.choice(order),
                                            randomizer.choice((-1, 1)),
                                            randomizer.choice((1, 6, size)))
                    fresh = LayoutState(state.order, edges, precedence, order[-1])
                    for attribute in ("positions", "score", "peak", "frontier", "frontier_counts",
                                      "incoming_bits", "outgoing_bits"):
                        self.assertEqual(getattr(state, attribute), getattr(fresh, attribute),
                                         (size, trial, step, attribute))

    def test_adjacent_descent_and_small_degree_crossing_match_bitset_oracle(self):
        randomizer = random.Random(91427)
        for size in (6, 12, 24, 40):
            for _ in range(8):
                order = list(range(size))
                randomizer.shuffle(order)
                edges = {edge for edge in itertools.combinations(order, 2)
                         if randomizer.random() < .14}
                precedence = {(order[0], order[-1])}
                state_fast = LayoutState(order, edges, precedence, order[-1])
                state_ref = LayoutState(order, edges, precedence, order[-1])

                # Cross-check _crossing_balance_ids against bitset math across degree 0/1/2/3+.
                for x in range(size):
                    for y in range(size):
                        if x == y:
                            continue
                        ix, iy = state_fast._id_of[x], state_fast._id_of[y]
                        if ((state_fast._out_id_bits[ix] >> iy) & 1) or ((state_fast._out_id_bits[iy] >> ix) & 1):
                            continue
                        expected_cross = (
                            state_ref._in_len[ix] * state_ref._out_len[iy]
                            - state_ref._out_len[ix] * state_ref._in_len[iy]
                        )
                        if state_ref._in_len[ix] and state_ref._in_len[iy]:
                            c = sum(
                                ((state_ref._in_bits[iy] & state_ref._pos_mask[u]).bit_count() << 1)
                                + (1 if state_ref._in_bits[iy] & state_ref._pos_bit[u] else 0)
                                for u in state_ref._in[ix]
                            )
                            expected_cross += c - state_ref._in_len[ix] * state_ref._in_len[iy]
                        if state_ref._out_len[ix] and state_ref._out_len[iy]:
                            c = sum(
                                ((state_ref._out_bits[iy] & state_ref._pos_mask[u]).bit_count() << 1)
                                + (1 if state_ref._out_bits[iy] & state_ref._pos_bit[u] else 0)
                                for u in state_ref._out[ix]
                            )
                            expected_cross += c - state_ref._out_len[ix] * state_ref._out_len[iy]
                        self.assertEqual(state_fast._crossing_balance_ids(ix, iy), expected_cross)

                # _adjacent_descent must match repeated adjacent() fixed-point descent exactly.
                state_fast._adjacent_descent()
                while True:
                    changed = False
                    for index in range(size - 1):
                        delta = state_ref.adjacent(index)
                        if delta is not None and delta < 0:
                            state_ref.adjacent(index, True)
                            changed = True
                    if not changed:
                        break
                self.assertEqual(state_fast.order, state_ref.order)
                self.assertEqual(state_fast.score, state_ref.score)
                self.assertEqual(state_fast.peak, state_ref.peak)
                self.assertEqual(state_fast.frontier, state_ref.frontier)
                self.assertEqual(state_fast.frontier_counts, state_ref.frontier_counts)

    def test_score_dense_order_rejects_reversed_edge(self):
        from proof_layout_search import _score_dense_order
        with self.assertRaises(AssertionError):
            _score_dense_order([1, 0], 2, [(1,), ()], [1, 0], (1, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
