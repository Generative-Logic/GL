# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Deterministic local search under the frozen proof arrangement objective."""
import math
from bisect import bisect_right
from contextlib import contextmanager
from proof_layout import _SEARCH_CACHE


@contextmanager
def layout_search_cache():
    """
    @brief Bound pure layout-result reuse to one complete processing call.

    @details Every invocation owns a fresh dictionary. Nested calls restore
    the outer dictionary on exit, including exceptions; no proof or registry
    survives the processing call through this cache.

    @return Context manager providing an isolated immutable-result cache.
    @invariant A cache hit requires the complete graph and all search options.
    """
    token = _SEARCH_CACHE.set({})
    try:
        yield
    finally:
        _SEARCH_CACHE.reset(token)


@contextmanager
def _ensure_layout_search_cache():
    """
    @brief Reuse an active layout cache if present, else open a fresh bounded cache.

    @details Processing rounds inside an outer tree finalization share one cache
    so later branches reuse layout search results from earlier shared chapters
    without weakening isolation when `process_to_fixed_point` runs standalone.

    @return Context manager guaranteeing an active `_SEARCH_CACHE` dictionary.
    @invariant Never creates nested cache shadowing when `_SEARCH_CACHE` is active.
    """
    if _SEARCH_CACHE.get() is not None:
        yield
        return
    with layout_search_cache():
        yield


def _score_dense_order(order_ids, n, out_adj, out_len, weights):
    """
    @brief Score one legal dense-integer vertex permutation under fixed weights.

    @details Evaluates exact distance, private-helper gap, maximum frontier peak,
    and Fenwick-tree arc crossings in dense integer space `0..n-1`, matching
    `layout_score` for the same underlying graph and weights.

    @param order_ids Complete legal order as dense integer vertex IDs.
    @param n Vertex count.
    @param out_adj Dense outgoing adjacency tuples indexed by vertex ID.
    @param out_len Outgoing degree list indexed by vertex ID.
    @param weights Exact normalized four-component integer weights.
    @return Exact unscaled integer score (`4 * lcm`-normalized modulo `common`).
    """
    pos = [0] * n
    for idx, u in enumerate(order_ids):
        pos[u] = idx
    distance = 0
    gaps = 0
    changes = [0] * n
    endpoint_counts = [0] * (n + 1)
    crossings = 0
    ep_len = n + 1
    for a, u in enumerate(order_ids):
        if out_len[u] == 0:
            continue
        children = out_adj[u]
        is_priv = out_len[u] == 1
        max_pb = -1
        for v in children:
            pb = pos[v]
            assert pb > a
            if pb > max_pb:
                max_pb = pb
            d = pb - a
            distance += d
            if is_priv:
                gaps += d - 1
            cur = pb
            while cur:
                crossings += endpoint_counts[cur]
                cur -= cur & -cur
            cur = a + 1
            while cur:
                crossings -= endpoint_counts[cur]
                cur -= cur & -cur
        for v in children:
            cur = pos[v] + 1
            while cur < ep_len:
                endpoint_counts[cur] += 1
                cur += cur & -cur
        changes[a] += 1
        changes[max_pb] -= 1
    frontier = 0
    peak = 0
    for ch in changes:
        frontier += ch
        if frontier > peak:
            peak = frontier
    return (
        distance * weights[0]
        + gaps * weights[1]
        + peak * weights[2]
        + crossings * weights[3]
    )


class LayoutState:
    """Exact adjacent-move state; all vertices remain in the same proof graph."""

    def __init__(self, order, edges, precedence=(), terminal=None):
        """
        @brief Construct the measured state of one legal graph layout.

        @details Maps vertices to dense integer IDs `0..n-1` matching the initial
        order and stores exact integer weights, per-cut producer counts, and
        neighbor-position bitsets. The bitsets represent the current order;
        they do not change which proof edges or precedences are present.

        @param order Unique vertices in dependency order.
        @param edges Actual proof edges.
        @param precedence Additional unscored ordering constraints.
        @param terminal Optional final goal vertex.
        @return Initialized exact search state.
        """
        n = len(order)
        id_of = {v: i for i, v in enumerate(order)}
        assert order and len(id_of) == n
        assert terminal is None or order[-1] == terminal
        edges_set = set(edges)
        required_set = edges_set | set(precedence)
        out_sets = [set() for _ in range(n)]
        in_sets = [set() for _ in range(n)]
        req_out_bits = [0] * n
        req_in_bits = [0] * n
        req_out_sets = [set() for _ in range(n)]
        in_id_bits = [0] * n
        out_id_bits = [0] * n
        for a, b in required_set:
            ia = id_of.get(a)
            ib = id_of.get(b)
            assert ia is not None and ib is not None and ia < ib
            req_out_bits[ia] |= 1 << ib
            req_in_bits[ib] |= 1 << ia
            req_out_sets[ia].add(ib)
        for a, b in edges_set:
            ia = id_of[a]
            ib = id_of[b]
            out_sets[ia].add(ib)
            in_sets[ib].add(ia)
            out_id_bits[ia] |= 1 << ib
            in_id_bits[ib] |= 1 << ia

        self._n = n
        self._label = list(order)
        self._id_of = id_of
        self.edges = edges_set
        self.required = required_set
        self.terminal = terminal
        self._terminal_id = -1 if terminal is None else n - 1
        self._order = list(range(n))
        self._pos = list(range(n))
        self._pos_bit = [1 << i for i in range(n)]
        self._pos_mask = [(1 << i) - 1 for i in range(n)]
        self._out = [tuple(s) for s in out_sets]
        self._in = [tuple(s) for s in in_sets]
        self._out_len = [len(s) for s in self._out]
        self._in_len = [len(s) for s in self._in]
        self._in_bits = in_id_bits.copy()
        self._out_bits = out_id_bits.copy()
        self._in_id_bits = in_id_bits
        self._out_id_bits = out_id_bits
        self._req_out_bits = req_out_bits
        self._req_in_bits = req_in_bits
        self._req_out_sets = req_out_sets

        private_count = 0
        for u in range(n):
            if self._out_len[u] == 1:
                private_count += 1
        self.private = {
            (a, b) for a, b in edges_set if self._out_len[id_of[a]] == 1
        }
        m = len(edges_set)
        denominators = (
            max(1, m * (n - 1)),
            max(1, private_count * max(0, n - 2)),
            max(1, n - 1),
            max(1, m * (m - 1) // 2),
        )
        common = math.lcm(*denominators)
        weights = tuple(common // d for d in denominators)
        self.weights = weights
        w0, w1, _, _ = weights
        out_len = self._out_len
        self._lin_bal = [
            (self._in_len[u] - out_len[u]) * w0
            + (
                sum(out_len[p] == 1 for p in self._in[u])
                - (out_len[u] == 1)
            )
            * w1
            for u in range(n)
        ]

        frontier = [0] * n
        for u in range(n):
            if out_len[u]:
                last = out_id_bits[u].bit_length() - 1
                for i in range(u, last):
                    frontier[i] += 1
        self.frontier = frontier
        frontier_counts = [0] * (n + 1)
        for count in frontier:
            frontier_counts[count] += 1
        self.frontier_counts = frontier_counts
        self.peak = max(frontier)
        self.score = (
            0
            if m == 0
            else _score_dense_order(
                self._order, n, self._out, out_len, weights
            )
        )
        self.candidate = None

    @property
    def order(self):
        """
        @brief Return current vertex layout in external caller labels.
        @details Decodes the internal dense vertex ordering back to caller labels.
        @return Fresh list of external vertex labels in layout order.
        """
        label = self._label
        return [label[u] for u in self._order]

    @property
    def positions(self):
        """
        @brief Return current vertex-to-position dictionary in external labels.
        @details Builds an independent dictionary mapping each external label to its zero-based slot.
        @return Dictionary mapping each caller vertex to its integer position.
        """
        label = self._label
        pos = self._pos
        return {label[u]: pos[u] for u in range(self._n)}

    @property
    def incoming(self):
        """
        @brief Return incoming neighbor sets keyed by external labels.
        @details Reconstructs immutable topology adjacency sets for inspection and tests.
        @return Dictionary mapping each vertex to its set of incoming parent vertices.
        """
        label = self._label
        return {label[u]: {label[p] for p in self._in[u]} for u in range(self._n)}

    @property
    def outgoing(self):
        """
        @brief Return outgoing neighbor sets keyed by external labels.
        @details Reconstructs immutable topology adjacency sets for inspection and tests.
        @return Dictionary mapping each vertex to its set of outgoing consumer vertices.
        """
        label = self._label
        return {label[u]: {label[c] for c in self._out[u]} for u in range(self._n)}

    @property
    def incoming_bits(self):
        """
        @brief Return incoming position bitmasks keyed by external labels.
        @details Exposes current bitsets `(1 << pos[parent])` per vertex.
        @return Dictionary mapping each vertex to its incoming position bitmask.
        """
        label = self._label
        bits = self._in_bits
        return {label[u]: bits[u] for u in range(self._n)}

    @property
    def outgoing_bits(self):
        """
        @brief Return outgoing position bitmasks keyed by external labels.
        @details Exposes current bitsets `(1 << pos[child])` per vertex.
        @return Dictionary mapping each vertex to its outgoing position bitmask.
        """
        label = self._label
        bits = self._out_bits
        return {label[u]: bits[u] for u in range(self._n)}

    @property
    def linear_balance(self):
        """
        @brief Return per-vertex linear distance and private-gap balance.
        @details Exposes exact precomputed span/gap weights per external label.
        @return Dictionary mapping each vertex to its integer linear balance.
        """
        label = self._label
        bal = self._lin_bal
        return {label[u]: bal[u] for u in range(self._n)}

    def _crossing_balance_ids(self, x, y):
        """
        @brief Count crossing delta on dense vertex IDs `x`, `y` when `x` passes `y`.

        @details Operates directly on dense lists and bitsets without dict/set
        hashing. Unrolls incoming and outgoing contributions and skips empty sets.

        @param x Dense ID of left independent vertex.
        @param y Dense ID of right independent vertex.
        @return Exact signed integer change in crossing count.
        """
        in_len = self._in_len
        out_len = self._out_len
        in_x_len = in_len[x]
        out_y_len = out_len[y]
        out_x_len = out_len[x]
        in_y_len = in_len[y]
        crossing = in_x_len * out_y_len - out_x_len * in_y_len

        pos_bit = self._pos_bit
        pos_mask = self._pos_mask
        pos = self._pos
        if in_x_len and in_y_len:
            if in_x_len == 1 and in_y_len == 1:
                px = pos[self._in[x][0]]
                py = pos[self._in[y][0]]
                crossing += 1 if py < px else (-1 if py > px else 0)
            elif in_x_len <= 2 and in_y_len <= 2:
                in_x = self._in[x]
                in_y = self._in[y]
                c = 0
                for u in in_x:
                    pu = pos[u]
                    for w in in_y:
                        pw = pos[w]
                        c += (pw < pu) + (pw <= pu)
                crossing += c - in_x_len * in_y_len
            elif in_x_len <= in_y_len:
                left = self._in[x]
                mask = self._in_bits[y]
                c = 0
                for u in left:
                    pb = pos_bit[u]
                    c += ((mask & pos_mask[u]).bit_count() << 1) + (1 if mask & pb else 0)
                crossing += c - in_x_len * in_y_len
            else:
                left = self._in[y]
                mask = self._in_bits[x]
                c = 0
                for u in left:
                    pb = pos_bit[u]
                    c += ((mask & pos_mask[u]).bit_count() << 1) + (1 if mask & pb else 0)
                crossing -= c - in_x_len * in_y_len

        if out_x_len and out_y_len:
            if out_x_len == 1 and out_y_len == 1:
                px = pos[self._out[x][0]]
                py = pos[self._out[y][0]]
                crossing += 1 if py < px else (-1 if py > px else 0)
            elif out_x_len <= 2 and out_y_len <= 2:
                out_x = self._out[x]
                out_y = self._out[y]
                c = 0
                for u in out_x:
                    pu = pos[u]
                    for w in out_y:
                        pw = pos[w]
                        c += (pw < pu) + (pw <= pu)
                crossing += c - out_x_len * out_y_len
            elif out_x_len <= out_y_len:
                left = self._out[x]
                mask = self._out_bits[y]
                c = 0
                for u in left:
                    pb = pos_bit[u]
                    c += ((mask & pos_mask[u]).bit_count() << 1) + (1 if mask & pb else 0)
                crossing += c - out_x_len * out_y_len
            else:
                left = self._out[y]
                mask = self._out_bits[x]
                c = 0
                for u in left:
                    pb = pos_bit[u]
                    c += ((mask & pos_mask[u]).bit_count() << 1) + (1 if mask & pb else 0)
                crossing -= c - out_x_len * out_y_len

        return crossing

    def crossing_balance(self, x, y):
        """
        @brief Count the crossing change when independent x passes y to the right.

        @details Only the relative orders of their neighbors matter. The same
        balance applies throughout an insertion trajectory because all vertices
        other than the moving one keep their relative order, and no crossed
        vertex is its neighbor. Shared endpoints contribute zero.

        @param x Left vertex of the exchange, independent of y.
        @param y Right vertex of the exchange, independent of x.
        @return Exact change in crossing count for that adjacent exchange.
        """
        assert x != y
        ix = self._id_of[x]
        iy = self._id_of[y]
        assert not ((self._out_id_bits[ix] >> iy) & 1) and not ((self._out_id_bits[iy] >> ix) & 1)
        return self._crossing_balance_ids(ix, iy)

    def _apply_adjacent_id(self, index, delta, new_frontier, peak):
        """
        @brief Commit a precomputed adjacent exchange on dense IDs in O(deg) time.

        @details Flips neighbor position bitsets via XOR masks over symmetric
        neighbor differences, updates positions, position bit, frontier counts,
        peak, and total score without allocating intermediate sets.

        @param index Cut index whose adjacent pair `(index, index + 1)` swaps.
        @param delta Exact precomputed score delta for this exchange.
        @param new_frontier New frontier count at cut `index`.
        @param peak New global peak frontier after committing the swap.
        @return None.
        """
        order_arr = self._order
        x = order_arr[index]
        y = order_arr[index + 1]
        exchanged = (1 << index) | (1 << (index + 1))

        in_bits = self._in_bits
        diff_out = self._out_id_bits[x] ^ self._out_id_bits[y]
        while diff_out:
            lsb = diff_out & -diff_out
            in_bits[lsb.bit_length() - 1] ^= exchanged
            diff_out ^= lsb

        out_bits = self._out_bits
        diff_in = self._in_id_bits[x] ^ self._in_id_bits[y]
        while diff_in:
            lsb = diff_in & -diff_in
            out_bits[lsb.bit_length() - 1] ^= exchanged
            diff_in ^= lsb

        order_arr[index] = y
        order_arr[index + 1] = x
        pos = self._pos
        pos[x] = index + 1
        pos[y] = index
        pos_bit = self._pos_bit
        pos_mask = self._pos_mask
        px = 1 << (index + 1)
        py = 1 << index
        pos_bit[x] = px
        pos_bit[y] = py
        pos_mask[x] = px - 1
        pos_mask[y] = py - 1

        frontier_arr = self.frontier
        f_counts = self.frontier_counts
        f_counts[frontier_arr[index]] -= 1
        f_counts[new_frontier] += 1
        frontier_arr[index] = new_frontier
        self.peak = peak
        self.score += delta
        self.candidate = None

    def _improve_insertion_id(self, v, direction, window):
        """
        @brief Internal dense-ID insertion trajectory search for vertex `v`.

        @details Exits before touching `frontier_counts` or `other_last_consumers`
        when the very first move is out of bounds or blocked by constraints.
        Reversibly updates `frontier_counts` in-place during scoring instead of
        copying the histogram on every call.

        @param v Dense vertex ID in `0..n-1`.
        @param direction `-1` for left, `+1` for right.
        @param window Maximum displacement to consider (`>= 1`).
        @return None.
        """
        order_arr = self._order
        n = self._n
        start = self._pos[v]
        index0 = start - 1 if direction < 0 else start
        if not 0 <= index0 < n - 1:
            return
        if direction < 0:
            x0, y0 = order_arr[index0], v
        else:
            x0, y0 = v, order_arr[index0 + 1]
        req_out_sets = self._req_out_sets
        terminal_id = self._terminal_id
        if y0 in req_out_sets[x0] or y0 == terminal_id:
            return

        v_in = self._in[v]
        in_deg = self._in_len[v]
        out_bits = self._out_bits
        start_mask = ~self._pos_bit[v]
        if in_deg == 0:
            olc_kind = 0
        elif in_deg == 1:
            olc0 = (out_bits[v_in[0]] & start_mask).bit_length()
            olc_kind = 1
        elif in_deg == 2:
            olc0 = (out_bits[v_in[0]] & start_mask).bit_length()
            olc1 = (out_bits[v_in[1]] & start_mask).bit_length()
            olc_kind = 2
        else:
            olc_list = sorted(
                (out_bits[p] & start_mask).bit_length() for p in v_in
            )
            olc_kind = 3

        has_outgoing = 1 if self._out_len[v] else 0
        frontier_arr = self.frontier
        counts = self.frontier_counts
        lin_bal = self._lin_bal
        w2 = self.weights[2]
        w3 = self.weights[3]
        peak = self.peak
        score = best_score = self.score
        best_count = 0
        moves = []
        max_idx = n - 1

        in_adj = self._in
        out_adj = self._out
        in_len = self._in_len
        out_len = self._out_len
        in_bits = self._in_bits
        pos = self._pos
        pos_bit = self._pos_bit
        pos_mask = self._pos_mask

        v_out = out_adj[v]
        v_in_len = in_deg
        v_out_len = out_len[v]
        v_in_bits = in_bits[v]
        v_out_bits = out_bits[v]
        v_in_pairs = tuple((pos_bit[u], pos_mask[u]) for u in v_in) if v_in_len else ()
        v_out_pairs = tuple((pos_bit[u], pos_mask[u]) for u in v_out) if v_out_len else ()
        v_in_p0 = pos[v_in[0]] if v_in_len else 0
        v_in_p1 = pos[v_in[1]] if v_in_len == 2 else 0
        v_out_p0 = pos[v_out[0]] if v_out_len else 0
        v_out_p1 = pos[v_out[1]] if v_out_len == 2 else 0
        dir_sign = 1 if direction > 0 else -1

        for offset in range(window):
            index = start - offset - 1 if direction < 0 else start + offset
            if not 0 <= index < max_idx:
                break
            if direction < 0:
                other = order_arr[index]
                x, y = other, v
            else:
                other = order_arr[index + 1]
                x, y = v, other
            if y in req_out_sets[x] or y == terminal_id:
                break
            if direction > 0:
                bound = index + 2
                base_f = frontier_arr[index + 1] - has_outgoing
                if olc_kind == 0:
                    add_c = 0
                elif olc_kind == 1:
                    add_c = 1 if olc0 <= bound else 0
                elif olc_kind == 2:
                    add_c = (olc0 <= bound) + (olc1 <= bound)
                else:
                    add_c = bisect_right(olc_list, bound)
                frontier = base_f + add_c
            else:
                base_f = (frontier_arr[index - 1] if index else 0) + has_outgoing
                if olc_kind == 0:
                    sub_c = 0
                elif olc_kind == 1:
                    sub_c = 1 if olc0 <= index else 0
                elif olc_kind == 2:
                    sub_c = (olc0 <= index) + (olc1 <= index)
                else:
                    sub_c = bisect_right(olc_list, index)
                frontier = base_f - sub_c
            assert frontier >= 0
            counts[frontier_arr[index]] -= 1
            counts[frontier] += 1
            new_peak = peak if peak >= frontier else frontier
            while counts[new_peak] == 0:
                new_peak -= 1

            o_in_len = in_len[other]
            o_out_len = out_len[other]
            cross = v_in_len * o_out_len - v_out_len * o_in_len
            if v_in_len and o_in_len:
                if v_in_len == 1 and o_in_len == 1:
                    op = pos[in_adj[other][0]]
                    cross += 1 if op < v_in_p0 else (-1 if op > v_in_p0 else 0)
                elif v_in_len <= 2 and o_in_len <= 2:
                    c = 0
                    if v_in_len == 1:
                        for w in in_adj[other]:
                            op = pos[w]
                            c += (op < v_in_p0) + (op <= v_in_p0)
                    else:
                        for w in in_adj[other]:
                            op = pos[w]
                            c += (op < v_in_p0) + (op <= v_in_p0) + (op < v_in_p1) + (op <= v_in_p1)
                    cross += c - v_in_len * o_in_len
                elif v_in_len <= o_in_len:
                    mask = in_bits[other]
                    c = 0
                    for pb, pm in v_in_pairs:
                        c += ((mask & pm).bit_count() << 1) + (1 if mask & pb else 0)
                    cross += c - v_in_len * o_in_len
                else:
                    c = 0
                    for u in in_adj[other]:
                        pb = pos_bit[u]
                        c += ((v_in_bits & pos_mask[u]).bit_count() << 1) + (1 if v_in_bits & pb else 0)
                    cross -= c - v_in_len * o_in_len
            if v_out_len and o_out_len:
                if v_out_len == 1 and o_out_len == 1:
                    op = pos[out_adj[other][0]]
                    cross += 1 if op < v_out_p0 else (-1 if op > v_out_p0 else 0)
                elif v_out_len <= 2 and o_out_len <= 2:
                    c = 0
                    if v_out_len == 1:
                        for w in out_adj[other]:
                            op = pos[w]
                            c += (op < v_out_p0) + (op <= v_out_p0)
                    else:
                        for w in out_adj[other]:
                            op = pos[w]
                            c += (op < v_out_p0) + (op <= v_out_p0) + (op < v_out_p1) + (op <= v_out_p1)
                    cross += c - v_out_len * o_out_len
                elif v_out_len <= o_out_len:
                    mask = out_bits[other]
                    c = 0
                    for pb, pm in v_out_pairs:
                        c += ((mask & pm).bit_count() << 1) + (1 if mask & pb else 0)
                    cross += c - v_out_len * o_out_len
                else:
                    c = 0
                    for u in out_adj[other]:
                        pb = pos_bit[u]
                        c += ((v_out_bits & pos_mask[u]).bit_count() << 1) + (1 if v_out_bits & pb else 0)
                    cross -= c - v_out_len * o_out_len

            delta = (
                lin_bal[x]
                - lin_bal[y]
                + dir_sign * cross * w3
                + (new_peak - peak) * w2
            )
            score += delta
            moves.append((index, delta, frontier, new_peak))
            peak = new_peak
            if score < best_score:
                best_score = score
                best_count = offset + 1

        for idx, _, f_val, _ in moves:
            counts[frontier_arr[idx]] += 1
            counts[f_val] -= 1

        if best_count:
            for idx, delta, f_val, new_peak in moves[:best_count]:
                self._apply_adjacent_id(idx, delta, f_val, new_peak)
        assert self.score == best_score

    def improve_insertion(self, vertex, direction, window):
        """
        @brief Score a complete legal insertion trajectory without trial moves.

        @details Moving right replaces a prefix by its original successor
        prefix minus the moving vertex. Moving left adds that vertex to each
        earlier prefix. These sets determine the exact replacement frontier
        cuts. Neighbor order gives each crossing change without changing any
        graph index. Only the first strictly best prefix is finally applied,
        preserving the candidate order and tie policy of adjacent trial moves.
        Sorted last-consumer positions give exact closed-producer counts.
        Each saved delta and frontier belongs to the preceding trajectory
        prefix, so applying that prefix reuses its score without recomputation.

        @param vertex Existing vertex to move.
        @param direction Negative one for left, positive one for right.
        @param window Maximum legal displacement to consider.
        @return None; applies only a strictly lower-cost insertion if present.
        @invariant Every candidate has the same exact score as full recomputation.
        """
        assert vertex in self._id_of and direction in (-1, 1)
        assert isinstance(window, int) and window >= 1
        self._improve_insertion_id(self._id_of[vertex], direction, window)

    def adjacent(self, index, apply=False):
        """
        @brief Evaluate or apply one legal adjacent exchange exactly.

        @details An exchange changes degree-weighted spans, crossings between
        the two vertices' incident edges, and one frontier cut. Position
        bitsets count neighbor pairs without a quadratic pair walk. Only
        neighbors of the moved vertices need bit updates. A cached candidate
        belongs to this exact state and is invalidated by every applied move.
        None denotes a forbidden move, not a failed computation.

        @param index Position of the left vertex, before the last position.
        @param apply Whether to commit this legal move to this search state.
        @return Exact score difference, or None for an inadmissible move.
        @invariant Every applied move preserves all hard precedences.
        """
        assert 0 <= index < self._n - 1
        x = self._order[index]
        y = self._order[index + 1]
        if y in self._req_out_sets[x] or y == self._terminal_id:
            return None
        cand = self.candidate
        if cand is not None and cand[0] == index:
            _, delta, new_frontier, peak = cand
        else:
            crossing = self._crossing_balance_ids(x, y)
            in_x_mask = self._in_id_bits[x]
            out_bits = self._out_bits
            closed = 0
            target_len = index + 2
            for p in self._in[y]:
                if not ((in_x_mask >> p) & 1) and out_bits[p].bit_length() == target_len:
                    closed += 1
            new_frontier = (
                (self.frontier[index - 1] if index else 0)
                - closed
                + (1 if self._out_len[y] else 0)
            )
            assert new_frontier >= 0
            peak = self.peak
            f_counts = self.frontier_counts
            if self.frontier[index] == peak and f_counts[peak] == 1:
                peak -= 1
                while peak >= 0 and f_counts[peak] == 0:
                    peak -= 1
            if new_frontier > peak:
                peak = new_frontier
            weights = self.weights
            delta = (
                self._lin_bal[x]
                - self._lin_bal[y]
                + (peak - self.peak) * weights[2]
                + crossing * weights[3]
            )
            self.candidate = (index, delta, new_frontier, peak)
        if apply:
            self._apply_adjacent_id(index, delta, new_frontier, peak)
        return delta

    def _adjacent_descent(self):
        """
        @brief Run adjacent-exchange descent to a local fixed point on dense IDs.

        @details Evaluates each legal adjacent pair ``(index, index + 1)`` once
        per pass and commits every strictly improving move directly via
        ``_apply_adjacent_id`` without re-evaluating the candidate or populating
        ``self.candidate``.

        @return None; mutates this state in place until no improving adjacent swap exists.
        @invariant Preserves all hard precedences, terminal placement, and exact score.
        """
        order_arr = self._order
        req_out_sets = self._req_out_sets
        terminal_id = self._terminal_id
        in_adj = self._in
        in_id_bits = self._in_id_bits
        out_bits = self._out_bits
        out_len = self._out_len
        frontier_arr = self.frontier
        f_counts = self.frontier_counts
        lin_bal = self._lin_bal
        w2 = self.weights[2]
        w3 = self.weights[3]
        max_idx = self._n - 1
        cross_fn = self._crossing_balance_ids
        apply_fn = self._apply_adjacent_id
        while True:
            changed = False
            for index in range(max_idx):
                x = order_arr[index]
                y = order_arr[index + 1]
                if y in req_out_sets[x] or y == terminal_id:
                    continue
                crossing = cross_fn(x, y)
                in_x_mask = in_id_bits[x]
                closed = 0
                target_len = index + 2
                for p in in_adj[y]:
                    if not ((in_x_mask >> p) & 1) and out_bits[p].bit_length() == target_len:
                        closed += 1
                new_frontier = (
                    (frontier_arr[index - 1] if index else 0)
                    - closed
                    + (1 if out_len[y] else 0)
                )
                assert new_frontier >= 0
                cur_peak = self.peak
                peak = cur_peak
                if frontier_arr[index] == peak and f_counts[peak] == 1:
                    peak -= 1
                    while peak >= 0 and f_counts[peak] == 0:
                        peak -= 1
                if new_frontier > peak:
                    peak = new_frontier
                delta = (
                    lin_bal[x]
                    - lin_bal[y]
                    + (peak - cur_peak) * w2
                    + crossing * w3
                )
                if delta < 0:
                    apply_fn(index, delta, new_frontier, peak)
                    changed = True
            if not changed:
                break


def search_layout(order, edges, precedence=(), terminal=None, window=6):
    """
    @brief Reuse an exact search only for the same complete arrangement problem.

    @details Vertex labels are replaced by their input-order ranks. Search
    decisions depend on that order, edges, hard precedences, terminal and
    displacement range, all of which form the immutable cache key. Results
    are copied back to the caller's labels; caller mutation cannot enter the
    cache. Without an active processing context, run the search directly.

    @param order Existing legal layout with unique hashable vertices.
    @param edges Actual proof edges.
    @param precedence Required unscored format precedence.
    @param terminal Optional final goal vertex.
    @param window Maximum displacement considered for an insertion.
    @return Independent list containing the exact deterministic search result.
    @invariant Reuse never changes search depth, order, objective or convergence.
    """
    results = _SEARCH_CACHE.get()
    if results is None:
        return _search_layout(order, edges, precedence, terminal, window)
    order = tuple(order)
    edges, precedence = frozenset(edges), frozenset(precedence)
    assert isinstance(window, int) and window >= 1
    rank = {vertex: index for index, vertex in enumerate(order)}
    assert order and len(rank) == len(order)
    assert all(
        a in rank and b in rank and rank[a] < rank[b] for a, b in edges | precedence
    )
    assert terminal is None or order[-1] == terminal
    key = (
        len(order),
        frozenset((rank[a], rank[b]) for a, b in edges),
        frozenset((rank[a], rank[b]) for a, b in precedence),
        None if terminal is None else rank[terminal],
        window,
    )
    if key not in results:
        result = _search_layout(order, edges, precedence, terminal, window)
        results[key] = tuple(rank[vertex] for vertex in result)
    return [order[index] for index in results[key]]


def _search_layout(order, edges, precedence=(), terminal=None, window=6):
    """
    @brief Minimize the fixed layout cost with exact tiny and bounded large search.

    @details At most eight vertices are exhaustively searched via legal
    topological backtracking in input-order lexicographical order. Larger graphs
    use adjacent descent to a fixed point and two deterministic insertion
    sweeps of up to window adjacent legal moves. Temporary losses are allowed
    only in a candidate trajectory; commit the best strict improvement.
    Final adjacent descent returns a local fixed point, not a global optimum.

    @param order Existing legal layout.
    @param edges Actual proof edges.
    @param precedence Required unscored format precedence.
    @param terminal Optional final goal vertex.
    @param window Maximum displacement considered for an insertion.
    @return Legal layout whose frozen cost does not increase.
    @invariant No proof vertex, edge or scope is changed.
    """
    assert isinstance(window, int) and window >= 1
    edges, precedence = set(edges), set(precedence)
    state = LayoutState(order, edges, precedence, terminal)
    if not edges:
        return list(order)
    initial_score = state.score
    n = state._n
    if n <= 8:
        k = n - 1 if terminal is not None else n
        req_in_bits = state._req_in_bits
        out_adj = state._out
        out_len = state._out_len
        weights = state.weights
        best_ids = list(range(n))
        best_score = initial_score
        cand = [0] * n
        if terminal is not None:
            cand[k] = k

        def _dfs(depth, placed):
            nonlocal best_score, best_ids
            if depth == k:
                val = _score_dense_order(cand, n, out_adj, out_len, weights)
                if val < best_score:
                    best_score = val
                    best_ids = cand.copy()
                return
            for u in range(k):
                if not ((placed >> u) & 1) and (req_in_bits[u] & placed) == req_in_bits[u]:
                    cand[depth] = u
                    _dfs(depth + 1, placed | (1 << u))

        _dfs(0, 0)
        label = state._label
        return [label[u] for u in best_ids]

    descent_fn = state._adjacent_descent
    ins_fn = state._improve_insertion_id
    for sweep in range(3):
        descent_fn()
        if sweep == 2:
            break
        for direction in (-1, 1):
            for u in state._order.copy():
                ins_fn(u, direction, window)
    result = state.order
    assert state.score == _score_dense_order(
        state._order, n, state._out, state._out_len, state.weights
    )
    assert state.score <= initial_score
    return result
