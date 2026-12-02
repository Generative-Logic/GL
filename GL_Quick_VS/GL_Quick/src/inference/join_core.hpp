/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../parameters.hpp"
#include "../infra/rt_tracker.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <utility>

namespace gl {

    /// @brief One atom of a rule as the join reads it: a premise or a head,
    ///        `(name[args])` or its negation.
    ///
    /// @details
    /// Every argument is either a variable of the rule or a fixed name.
    /// `variable[k]` is the variable's number, counted from 0, or -1 for a
    /// fixed name; `fixedId[k]` is then the name's id in the rows' name map,
    /// 0 when the rows' name map does not hold the name (no row carries id 0,
    /// so such an atom matches no row).
    struct JoinAtom {
        NameId nameId{ 0 };
        int32_t negation{ 0 };
        int32_t arity{ 0 };
        int32_t variable[ExecutionParameters::MAX_ARITY]{};
        NameId fixedId[ExecutionParameters::MAX_ARITY]{};
    };

    /// @brief One row of a joined table: predicate, negation, arity, argument
    ///        name ids and the caller's index of the row's origin.
    ///
    /// @details
    /// `source` is the position of the row's statement in the caller's own
    /// list (the counterexample filter sets it to 0). It breaks ties between
    /// rows of equal content, so a sort by `JoinRowTable::rowLess` is a total
    /// order whenever the sources are distinct.
    struct JoinRow {
        NameId nameId{ 0 };
        int32_t negation{ 0 };
        int32_t arity{ 0 };
        NameId arg[ExecutionParameters::MAX_ARITY]{};
        int32_t source{ 0 };
    };

    /// @brief One more sort order of a table's rows: by predicate, negation,
    ///        arity and one argument.
    ///
    /// @details
    /// `index` lists the row numbers of the table's `rows`, sorted by
    /// predicate, negation, arity, the argument at `position`, then the row
    /// number. An atom whose argument at `position` is known finds its
    /// candidates there by binary search, whatever its leading arguments are
    /// (`JoinRowTable::bestCandidates`). A row whose arity does not reach
    /// `position` sorts with argument 0 and matches no atom that reads the
    /// position, since the arity is compared first. `buildJoinRowOrder`
    /// builds the index.
    ///
    /// `index` points to caller-owned memory of one entry per row. A
    /// prebuilt order (`built` true, the default) holds its sorted row
    /// numbers already; the shared anchor facts build theirs when they
    /// rebuild their rows and never write them afterwards, so any number of
    /// threads may read them. A prepared order (`built` false, set by
    /// `JoinFiring::prepareOrders`) owns the memory but not yet the sort:
    /// the first `JoinRowTable::bestCandidates` call that reads the order
    /// sorts it in place and sets `built`. Such an order belongs to one
    /// block's join table, which only one `JoinFiring::fireBlock` call reads,
    /// so the write needs no lock (D-902).
    struct JoinRowOrder {
        int32_t position = 0;
        int32_t* index = nullptr;
        mutable bool built = true;
    };

    /// @brief Build one further sort order of a table's rows: by predicate,
    ///        negation, arity and the argument at one position.
    ///
    /// @details
    /// Fills @p index with the row numbers 0 to `rowCount - 1`, sorted by
    /// predicate (`nameId`), negation, arity, the argument at @p position,
    /// then the row number. This is the order `JoinRowTable::bestCandidates`
    /// binary-searches in a `JoinRowOrder` of that position. A row whose
    /// arity does not reach @p position sorts with its zero-initialised
    /// argument there (`JoinRow::arg`); the arity is compared first, so such
    /// a row never stands among the candidates of an atom that reads the
    /// position. The row number makes the order total, so the result is the
    /// same in every run. Sorts in place on the caller's array; allocates
    /// nothing (D-902).
    ///
    /// @param rows     The table's rows (read only; nullptr allowed when
    ///                 @p rowCount is 0).
    /// @param rowCount How many rows there are (`>= 0`, asserted).
    /// @param position The argument position the order reads (0 to
    ///                 `MAX_ARITY - 1`, asserted).
    /// @param index    Receives the sorted row numbers; room for
    ///                 @p rowCount entries.
    /// @return Nothing.
    /// @invariant Writes @p index only.
    /// @see JoinRowOrder, JoinRowTable::bestCandidates.
    inline void buildJoinRowOrder(const JoinRow* rows, int32_t rowCount, int32_t position, int32_t* index) {
        assert(rowCount >= 0 && "buildJoinRowOrder: the row count is a count");
        assert(position >= 0 && position < ExecutionParameters::MAX_ARITY
            && "buildJoinRowOrder: the position is an argument position");
        for (int32_t r = 0; r < rowCount; ++r) index[r] = r;
        std::sort(index, index + rowCount, [rows, position](int32_t left, int32_t right) {
            const JoinRow& a = rows[left];
            const JoinRow& b = rows[right];
            if (a.nameId != b.nameId) return a.nameId < b.nameId;
            if (a.negation != b.negation) return a.negation < b.negation;
            if (a.arity != b.arity) return a.arity < b.arity;
            if (a.arg[position] != b.arg[position]) return a.arg[position] < b.arg[position];
            return left < right;
        });
    }

    /// @brief The candidate rows of one atom in one table: a range of row
    ///        numbers, or a range of an order's index.
    ///
    /// @details
    /// With `index` nullptr the candidates are the rows `first` to
    /// `last - 1`; otherwise the rows `index[first]` to `index[last - 1]`.
    struct JoinCandidates {
        const int32_t* index = nullptr;
        int32_t first = 0;
        int32_t last = 0;

        /// @brief How many candidates there are.
        /// @return The count.
        int32_t size() const { return last - first; }

        /// @brief The row number of one candidate.
        /// @param i A position from `first` to `last - 1`.
        /// @return The row's number in the table's `rows`.
        int32_t row(int32_t i) const { return index != nullptr ? index[i] : i; }
    };

    /// @brief A sorted array of rows that a join reads.
    ///
    /// @details
    /// The rows are sorted by `rowLess`: predicate, negation, arity, the
    /// arguments, then the source. The candidates of an atom whose leading
    /// arguments are known (fixed names or variables already bound) are then
    /// one index range, found by binary search (`rowsLike`). The table does
    /// not own the rows; the caller keeps them alive and sorted while the
    /// table is used. Reading is allocation-free. It is thread-safe when
    /// every further order is prebuilt; a table with prepared orders sorts
    /// them as it reads and is read by one thread (`JoinRowOrder`).
    struct JoinRowTable {
        const JoinRow* rows = nullptr;
        int32_t rowCount = 0;
        /// The predicate whose positive two-argument atoms hold by
        /// reflexivity when both arguments take one name (the prover's `=`,
        /// D-864); 0 for a table without reflexive
        /// atoms, such as the counterexample filter's fact rows.
        NameId reflexiveNameId = 0;
        /// The next table of a chain, nullptr for the last one. A join over a
        /// chain (`joinDescend`) reads the rows of every table of it as one
        /// row set; each table stays sorted by itself. The block join and the
        /// counterexample filter read one table; the shared-fact intake chains
        /// a block's own rows with the shared anchor facts
        /// (D-868).
        const JoinRowTable* next = nullptr;
        /// The index the visitor of `joinDescend` receives for this table's
        /// first row: a row `r` of this table is reported as `base + r`. The
        /// caller numbers the tables of a chain without overlap.
        int32_t base = 0;
        /// Further sort orders of the rows (`JoinRowOrder`), nullptr for a
        /// table read through its own order alone. A large table whose atoms
        /// often know a later argument but not the first, such as the shared
        /// anchor facts or a block's join rows (`JoinFiring::prepareOrders`),
        /// brings one order per such argument position.
        const JoinRowOrder* orders = nullptr;
        int32_t orderCount = 0;
        /// The largest candidate range of the table's own order that
        /// `bestCandidates` reads as it is, without consulting a further
        /// order. 1 reads every larger range through the orders; a block's
        /// join table, whose orders are sorted when first read, takes
        /// `JoinFiring::kJoinOrderSkipRange`.
        int32_t orderSkipRange = 1;

        /// @brief Compare a row with a probe over predicate, negation, arity
        ///        and the probe's first arguments.
        ///
        /// @details
        /// The source is not compared: a probe describes content only.
        ///
        /// @param row    A row of the table.
        /// @param probe  The values compared with.
        /// @param prefix How many leading arguments of @p probe count.
        /// @return Negative, zero or positive as @p row sorts before, within
        ///         or after the rows that begin like @p probe.
        static int comparePrefix(const JoinRow& row, const JoinRow& probe, int32_t prefix) {
            if (row.nameId != probe.nameId) return row.nameId < probe.nameId ? -1 : 1;
            if (row.negation != probe.negation) return row.negation < probe.negation ? -1 : 1;
            if (row.arity != probe.arity) return row.arity < probe.arity ? -1 : 1;
            for (int32_t k = 0; k < prefix; ++k)
                if (row.arg[k] != probe.arg[k]) return row.arg[k] < probe.arg[k] ? -1 : 1;
            return 0;
        }

        /// @brief Strict weak order of rows: content, then source.
        ///
        /// @details
        /// Content is predicate, negation, arity and every argument; two rows
        /// of equal content are ordered by their source.
        ///
        /// @param left  First row.
        /// @param right Second row.
        /// @return True when @p left sorts before @p right.
        static bool rowLess(const JoinRow& left, const JoinRow& right) {
            const int order = comparePrefix(left, right, right.arity);
            if (order != 0) return order < 0;
            return left.source < right.source;
        }

        /// @brief Whether two rows have equal content (sources not compared).
        ///
        /// @param left  First row.
        /// @param right Second row.
        /// @return True when predicate, negation, arity and arguments agree.
        static bool sameContent(const JoinRow& left, const JoinRow& right) {
            return left.arity == right.arity && comparePrefix(left, right, right.arity) == 0;
        }

        /// @brief The rows that begin like a probe.
        ///
        /// @param probe  Predicate, negation, arity and leading arguments.
        /// @param prefix How many leading arguments of @p probe count; 0 for
        ///               every row of the predicate, negation and arity.
        /// @return The half-open index range of those rows in `rows`.
        std::pair<int32_t, int32_t> rowsLike(const JoinRow& probe, int32_t prefix) const {
            int32_t low = 0, high = rowCount;
            while (low < high) {
                const int32_t mid = low + (high - low) / 2;
                if (comparePrefix(rows[mid], probe, prefix) < 0) low = mid + 1;
                else high = mid;
            }
            const int32_t first = low;
            high = rowCount;
            while (low < high) {
                const int32_t mid = low + (high - low) / 2;
                if (comparePrefix(rows[mid], probe, prefix) <= 0) low = mid + 1;
                else high = mid;
            }
            return { first, low };
        }

        /// @brief Whether the table holds a row of the given content.
        ///
        /// @param row The content to look for (its source is ignored).
        /// @return True when some row has that content.
        bool holds(const JoinRow& row) const {
            const std::pair<int32_t, int32_t> range = rowsLike(row, row.arity);
            return range.first < range.second;
        }

        /// @brief The candidate rows of an atom under the bindings so far.
        ///
        /// @details
        /// The atom's leading arguments that are fixed names or bound
        /// variables narrow the rows of its predicate to one range; the first
        /// unbound variable ends the known prefix. A fixed name the rows' name
        /// map does not hold has id 0, below every row's id, so the range is
        /// then empty, as it must be.
        ///
        /// @param atom    The atom.
        /// @param binding The variables' values so far (0: not bound).
        /// @return The half-open index range of the candidates.
        std::pair<int32_t, int32_t> candidates(const JoinAtom& atom, const NameId* binding) const {
            JoinRow probe;
            probe.nameId = atom.nameId;
            probe.negation = atom.negation;
            probe.arity = atom.arity;
            int32_t prefix = 0;
            for (; prefix < atom.arity; ++prefix) {
                const int32_t variable = atom.variable[prefix];
                const NameId value = variable >= 0 ? binding[variable] : atom.fixedId[prefix];
                if (variable >= 0 && value == 0) break;
                probe.arg[prefix] = value;
            }
            return rowsLike(probe, prefix);
        }

        /// @brief The fewest candidate rows of an atom under the bindings so
        ///        far, over the table's own order and its further orders.
        ///
        /// @details
        /// The table's own order narrows by the atom's leading known
        /// arguments (`candidates`). Each further order whose position is a
        /// known argument behind that prefix narrows by that one argument.
        /// The smallest of these candidate sets is returned; every one of
        /// them holds all rows that fit the atom, so the join finds the same
        /// bindings whichever it reads. An own range of at most
        /// `orderSkipRange` rows is returned as it is, without a look at the
        /// further orders.
        ///
        /// A prepared order (`JoinRowOrder::built` false) is sorted here, by
        /// the first call that reads it (`buildJoinRowOrder`), and stays
        /// sorted for the rest of the table's life. Whether an order is read
        /// depends only on the table, the atom and the binding, never on
        /// which orders are already sorted: the parts of a split block walk
        /// different steps and so sort their orders at different moments,
        /// yet every part must read the same candidates in the same sequence
        /// for the same premise and binding, so that the parts' records
        /// together are the unsplit block's
        /// (I-406, D-902).
        ///
        /// @param atom    The atom.
        /// @param binding The variables' values so far (0: not bound).
        /// @return The candidates.
        /// @invariant Reads the table and the binding; writes only the index
        ///            and the `built` flag of a prepared order it reads.
        /// @see JoinRowOrder, joinChainCandidates.
        JoinCandidates bestCandidates(const JoinAtom& atom, const NameId* binding) const {
            const std::pair<int32_t, int32_t> own = candidates(atom, binding);
            JoinCandidates best;
            best.first = own.first;
            best.last = own.second;
            if (orderCount == 0 || best.size() <= orderSkipRange) return best;
            int32_t prefix = 0;
            for (; prefix < atom.arity; ++prefix)
                if (atom.variable[prefix] >= 0 && binding[atom.variable[prefix]] == 0) break;
            for (int32_t o = 0; o < orderCount; ++o) {
                const JoinRowOrder& order = orders[o];
                if (order.position < prefix || order.position >= atom.arity) continue;
                const int32_t variable = atom.variable[order.position];
                const NameId value = variable >= 0 ? binding[variable] : atom.fixedId[order.position];
                if (variable >= 0 && value == 0) continue;
                if (!order.built) {
                    RT_SCOPE_HERE("JOIN_SORT_ORDER");
                    buildJoinRowOrder(rows, rowCount, order.position, order.index);
                    order.built = true;
                }
                // Negative, zero or positive as the indexed row sorts
                // before, within or after the rows with the atom's
                // predicate, negation, arity and this argument.
                const auto compare = [&](int32_t at) {
                    const JoinRow& r = rows[order.index[at]];
                    if (r.nameId != atom.nameId) return r.nameId < atom.nameId ? -1 : 1;
                    if (r.negation != atom.negation) return r.negation < atom.negation ? -1 : 1;
                    if (r.arity != atom.arity) return r.arity < atom.arity ? -1 : 1;
                    const NameId argument = r.arg[order.position];
                    if (argument != value) return argument < value ? -1 : 1;
                    return 0;
                };
                int32_t low = 0, high = rowCount;
                while (low < high) {
                    const int32_t mid = low + (high - low) / 2;
                    if (compare(mid) < 0) low = mid + 1;
                    else high = mid;
                }
                const int32_t first = low;
                high = rowCount;
                while (low < high) {
                    const int32_t mid = low + (high - low) / 2;
                    if (compare(mid) <= 0) low = mid + 1;
                    else high = mid;
                }
                if (low - first < best.size()) {
                    best.index = order.index;
                    best.first = first;
                    best.last = low;
                }
            }
            return best;
        }
    };

    /// @brief The most tables one chain of `JoinRowTable` may hold.
    constexpr int32_t kMaxJoinTables = 3;

    /// @brief The candidate rows of one atom in every table of a chain.
    ///
    /// @details
    /// `range[k]` holds the candidates in the chain's k-th table
    /// (`JoinRowTable::bestCandidates`), empty for a table the chain does not
    /// have; `size` is the number of candidates over the whole chain.
    struct JoinChainCandidates {
        JoinCandidates range[kMaxJoinTables];
        int32_t size = 0;
    };

    /// @brief The candidate rows of an atom under the bindings so far, in
    ///        every table of a chain.
    ///
    /// @details
    /// Asks each table of the chain that starts at @p table for its fewest
    /// candidates (`JoinRowTable::bestCandidates`). A chain holds at most
    /// `kMaxJoinTables` tables (asserted).
    ///
    /// @param table   The first table of the chain.
    /// @param atom    The atom.
    /// @param binding The variables' values so far (0: not bound).
    /// @return The ranges per table and their total size.
    /// @invariant Pure; reads the tables and the binding only.
    /// @see JoinRowTable::bestCandidates, joinDescend.
    inline JoinChainCandidates joinChainCandidates(const JoinRowTable& table, const JoinAtom& atom,
                                                   const NameId* binding) {
        JoinChainCandidates out;
        int32_t k = 0;
        for (const JoinRowTable* t = &table; t != nullptr; t = t->next, ++k) {
            assert(k < kMaxJoinTables && "joinChainCandidates: a chain holds at most kMaxJoinTables tables");
            out.range[k] = t->bestCandidates(atom, binding);
            out.size += out.range[k].size();
        }
        return out;
    }

    /// @brief The mark of a predicate that some seed row carries positively.
    constexpr uint8_t kJoinSeedPositive = 1;
    /// @brief The mark of a predicate that some seed row carries negated.
    constexpr uint8_t kJoinSeedNegated = 2;

    /// @brief Mark the predicates of a batch's seed rows in a rule store's
    ///        name space.
    ///
    /// @details
    /// A seeded join binds one premise of a rule to a seed row, so a rule
    /// whose premises carry no predicate of any seed row, with that row's
    /// negation, has no binding in the batch. The marks let the caller skip
    /// such a rule before it reads it (`joinPremiseSeeded`). @p translate maps
    /// a seed row's predicate id to its id in the rule store's name space and
    /// answers 0 for a predicate that name space does not hold. The seed rows
    /// are sorted, so a run of one predicate and negation is translated once.
    ///
    /// @tparam Translate Callable `NameId(NameId)`.
    /// @param seeds     The seed rows, sorted by `JoinRowTable::rowLess`.
    /// @param seedCount How many seed rows there are.
    /// @param translate Maps a seed predicate into the rule store's names.
    /// @param marks     One byte per name id of the rule store, zeroed by the
    ///                  caller; receives `kJoinSeedPositive` and
    ///                  `kJoinSeedNegated`. Marks of several seed sets may be
    ///                  gathered in one array.
    /// @param markCount The length of @p marks; every translated id is below
    ///                  it (asserted).
    /// @return Nothing.
    /// @invariant Writes @p marks only.
    /// @see joinPremiseSeeded.
    template <class Translate>
    void joinMarkSeedPredicates(const JoinRow* seeds, int32_t seedCount, Translate&& translate,
                                uint8_t* marks, int32_t markCount) {
        for (int32_t r = 0; r < seedCount; ++r) {
            if (r > 0 && seeds[r].nameId == seeds[r - 1].nameId
                && seeds[r].negation == seeds[r - 1].negation) continue;
            const NameId target = translate(seeds[r].nameId);
            if (target == 0) continue;
            assert(target > 0 && target < markCount
                && "joinMarkSeedPredicates: a translated predicate id outside the marks");
            marks[target] = static_cast<uint8_t>(
                marks[target] | (seeds[r].negation != 0 ? kJoinSeedNegated : kJoinSeedPositive));
        }
    }

    /// @brief Whether some seed row carries a premise's predicate and
    ///        negation.
    ///
    /// @param premise   A premise in the name space of the marks.
    /// @param marks     The marks of `joinMarkSeedPredicates`.
    /// @param markCount The length of @p marks (the premise's predicate id is
    ///                  below it, asserted).
    /// @return True when a seeded join may bind the premise to a seed row.
    /// @invariant Pure.
    /// @see joinMarkSeedPredicates.
    inline bool joinPremiseSeeded(const JoinAtom& premise, const uint8_t* marks, int32_t markCount) {
        assert(premise.nameId >= 0 && premise.nameId < markCount
            && "joinPremiseSeeded: a premise predicate id outside the marks");
        (void)markCount;
        return (marks[premise.nameId] & (premise.negation != 0 ? kJoinSeedNegated : kJoinSeedPositive)) != 0;
    }

    /// @brief The distinct-values rule of a restricted join, for one rule.
    ///
    /// @details
    /// A join that binds distinct values gives every variable of a rule a
    /// value that no other variable of the rule holds and that is none of the
    /// fixed names of the rule's premises, and gives no row to two premises.
    /// These are the bindings a request key of the hash engine can meet: the
    /// key numbers the names of a request by first appearance, so two
    /// variables never take one name and a variable never takes a name the
    /// rule fixes. `fixedNames` are the fixed names of the rule's premises in
    /// the rows' names (an id 0, a name the rows do not hold, equals no
    /// value); `variableCount` is how many variables the rule's premises
    /// number. A null pointer where a `JoinDistinct` is taken means the free
    /// join: two variables may take one value, a variable may take any name
    /// and one row may fill two premises.
    struct JoinDistinct {
        const NameId* fixedNames = nullptr;
        int32_t fixedCount = 0;
        int32_t variableCount = 0;
    };

    /// @brief Whether a value is new for a rule under the distinct-values
    ///        rule.
    ///
    /// @details
    /// A value is new when no variable of the rule holds it and it is none
    /// of the fixed names of the rule's premises. The variables read are the
    /// rule's own, numbers 0 to `variableCount` - 1; an unbound variable
    /// holds 0, which is no value.
    ///
    /// @param distinct The rule's fixed names and variable count.
    /// @param binding  The variables' values (0: not bound).
    /// @param value    The value a variable is about to take (nonzero,
    ///                 asserted).
    /// @return True when a variable of the rule may take the value.
    /// @invariant Pure; reads the binding and the fixed names only.
    /// @see JoinDistinct, joinBindAtom.
    inline bool joinValueIsNew(const JoinDistinct& distinct, const NameId* binding, NameId value) {
        assert(value != 0 && "joinValueIsNew: a row argument is a name");
        for (int32_t f = 0; f < distinct.fixedCount; ++f)
            if (distinct.fixedNames[f] == value) return false;
        for (int32_t v = 0; v < distinct.variableCount; ++v)
            if (binding[v] == value) return false;
        return true;
    }

    /// @brief Whether another matched premise already holds a row.
    ///
    /// @details
    /// Under the distinct-values rule no row fills two premises. The premise
    /// being matched is left out: its own entry of @p rowOf is not yet valid.
    ///
    /// @param premiseCount How many premises the rule has.
    /// @param matched      Per premise, whether it is matched.
    /// @param rowOf        Per premise, the index of its row; valid for the
    ///                     matched premises.
    /// @param self         The premise being matched.
    /// @param row          The row offered to it.
    /// @return True when a matched premise other than @p self holds @p row.
    /// @invariant Pure.
    /// @see JoinDistinct, joinDescend.
    inline bool joinRowTaken(int32_t premiseCount, const bool* matched, const int32_t* rowOf,
                             int32_t self, int32_t row) {
        for (int32_t q = 0; q < premiseCount; ++q)
            if (q != self && matched[q] && rowOf[q] == row) return true;
        return false;
    }

    /// @brief Bind one atom to one row, if the row fits it.
    ///
    /// @details
    /// A row fits when every fixed name of the atom equals the row's argument
    /// at its slot and every bound variable's value equals the row's argument.
    /// The row's arguments at the atom's unbound variables are bound. In the
    /// free join (@p distinct null) two variables may take one value, and a
    /// variable may take any name. Under the distinct-values rule a row that
    /// would give a variable a value another variable of the rule holds, or
    /// a fixed name of the rule's premises, does not fit (`joinValueIsNew`).
    /// The variables bound here are listed in @p bound so that the caller can
    /// unbind them. On a mismatch everything bound so far is unbound again.
    /// The row's predicate, negation and arity are not compared: the caller
    /// takes the row from the atom's own range.
    ///
    /// @param atom       The atom.
    /// @param row        The row.
    /// @param binding    The variables' values (0: not bound); updated.
    /// @param bound      Receives the variables bound by this call.
    /// @param boundCount Receives how many variables were bound.
    /// @param distinct   The rule's distinct-values rule; null for the free
    ///                   join.
    /// @return True when the row fits; @p binding then holds its values.
    inline bool joinBindAtom(const JoinAtom& atom, const JoinRow& row, NameId* binding,
                             int32_t* bound, int32_t& boundCount,
                             const JoinDistinct* distinct = nullptr) {
        boundCount = 0;
        for (int32_t a = 0; a < atom.arity; ++a) {
            const int32_t variable = atom.variable[a];
            if (variable < 0) {
                if (atom.fixedId[a] != row.arg[a]) {
                    for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
                    boundCount = 0;
                    return false;
                }
            } else if (binding[variable] == 0) {
                if (distinct != nullptr && !joinValueIsNew(*distinct, binding, row.arg[a])) {
                    for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
                    boundCount = 0;
                    return false;
                }
                binding[variable] = row.arg[a];
                bound[boundCount++] = variable;
            } else if (binding[variable] != row.arg[a]) {
                for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
                boundCount = 0;
                return false;
            }
        }
        return true;
    }

    /// @brief The row an atom names under a binding.
    ///
    /// @details
    /// The row carries the atom's predicate, negation and arity. Each
    /// argument is the atom's fixed name there, or the value its variable
    /// holds in @p binding. An argument without a value, an unbound variable
    /// or a fixed name the rows' name map does not hold, is 0; no row carries
    /// id 0, so a table holds no row that has such an argument
    /// (`JoinRowTable::holds`). The row's `source` is 0. A caller asks with
    /// it whether a rule's head under a complete binding is a row, or, with
    /// the negation turned, whether its opposite is.
    ///
    /// @param atom    The atom.
    /// @param binding The variables' values (0: not bound); every variable
    ///                number of @p atom indexes it.
    /// @return The atom's row under the binding.
    /// @invariant Pure; reads the atom and the binding only.
    /// @see joinBindAtom, JoinRowTable::holds.
    inline JoinRow joinAtomRow(const JoinAtom& atom, const NameId* binding) {
        JoinRow row;
        row.nameId = atom.nameId;
        row.negation = atom.negation;
        row.arity = atom.arity;
        for (int32_t a = 0; a < atom.arity; ++a)
            row.arg[a] = atom.variable[a] >= 0 ? binding[atom.variable[a]] : atom.fixedId[a];
        return row;
    }

    /// @brief The row index that stands for a premise holding by reflexivity.
    ///
    /// @details
    /// `joinDescend` hands it to the visitor in place of a row index when a
    /// positive equality premise holds because both its arguments take one
    /// name (`joinReflexiveValue`); no row of the table carries it.
    constexpr int32_t kJoinReflexiveRow = -2;

    /// @brief Whether an atom can hold by reflexivity under the bindings, and
    ///        the name its two arguments then take.
    ///
    /// @details
    /// Only a positive two-argument atom of the table's reflexive predicate
    /// (`JoinRowTable::reflexiveNameId`) qualifies. Its arguments are read as
    /// a fixed name or a variable's value. Both known and equal: the atom
    /// holds at that name. One known: the other side, an unbound variable,
    /// takes the known name. Both unbound, both known but different, or a
    /// fixed name the rows' name map does not hold (id 0): no reflexive
    /// candidate. A table whose reflexive predicate is 0 has none.
    ///
    /// @param table   The rows (only `reflexiveNameId` is read).
    /// @param atom    The premise.
    /// @param binding The variables' values (0: not bound).
    /// @param value   Receives the name both arguments take.
    /// @return True when the atom has the reflexive candidate.
    /// @invariant Pure; reads the binding only.
    inline bool joinReflexiveValue(const JoinRowTable& table, const JoinAtom& atom,
                                   const NameId* binding, NameId& value) {
        if (table.reflexiveNameId == 0 || atom.nameId != table.reflexiveNameId
            || atom.negation != 0 || atom.arity != 2) return false;
        NameId side[2] = { 0, 0 };
        for (int32_t a = 0; a < 2; ++a) {
            if (atom.variable[a] < 0) {
                if (atom.fixedId[a] == 0) return false;
                side[a] = atom.fixedId[a];
            } else {
                side[a] = binding[atom.variable[a]];
            }
        }
        if (side[0] != 0 && side[1] != 0) {
            if (side[0] != side[1]) return false;
            value = side[0];
            return true;
        }
        if (side[0] == 0 && side[1] == 0) return false;
        value = side[0] != 0 ? side[0] : side[1];
        return true;
    }

    /// @brief Whether an atom may still hold by reflexivity once one of its
    ///        sides is bound.
    ///
    /// @details
    /// A positive two-argument atom of the table's reflexive predicate whose
    /// two arguments are unbound variables is open: no reflexive candidate
    /// exists yet (`joinReflexiveValue`), but one appears as soon as another
    /// premise binds one of its variables. `joinDescend` matches an open
    /// premise only when every unmatched premise is open, so that no
    /// reflexive binding is lost. A table whose reflexive predicate is 0 has
    /// no open atom.
    ///
    /// @param table   The rows (only `reflexiveNameId` is read).
    /// @param atom    The premise.
    /// @param binding The variables' values (0: not bound).
    /// @return True when the atom is open.
    /// @invariant Pure; reads the binding only.
    /// @see joinReflexiveValue, joinDescend.
    inline bool joinReflexiveOpen(const JoinRowTable& table, const JoinAtom& atom, const NameId* binding) {
        if (table.reflexiveNameId == 0 || atom.nameId != table.reflexiveNameId
            || atom.negation != 0 || atom.arity != 2) return false;
        return atom.variable[0] >= 0 && atom.variable[1] >= 0
            && binding[atom.variable[0]] == 0 && binding[atom.variable[1]] == 0;
    }

    /// @brief Extend the bindings over the premises not yet matched, depth
    ///        first.
    ///
    /// @details
    /// At every step the unmatched premise with the fewest candidate rows is
    /// taken; a premise without any candidate ends the branch. For every
    /// candidate that fits (`joinBindAtom`), the visitor is asked whether the
    /// row may stand there (`accept`), and the walk goes one step deeper.
    /// When every premise is matched, the visitor receives the complete
    /// binding (`complete`). The walk stops at once when either visitor call
    /// returns false. In the free join (@p distinct null) one row may fill two
    /// premises. Under the distinct-values rule (`JoinDistinct`) no row fills
    /// two premises, no two variables of the rule take one value and no
    /// variable takes a fixed name of the rule's premises; the table then
    /// has no reflexive predicate (asserted).
    ///
    /// A positive equality premise of the table's reflexive predicate has one
    /// candidate more when one of its sides is known (`joinReflexiveValue`):
    /// it holds by reflexivity, its unbound side takes the known name, and
    /// the visitor receives `kJoinReflexiveRow` in place of a row index. The
    /// count of that candidate takes part in choosing the premise with the
    /// fewest candidates. Such a premise with both sides unbound is open
    /// (`joinReflexiveOpen`): it waits, whatever its count, until every
    /// unmatched premise is open, and then is matched by its rows only; an
    /// open premise without rows does not end the branch while another
    /// premise may still bind one of its sides.
    ///
    /// The visitor provides
    /// `bool accept(int32_t premise, int32_t row, int32_t depth)`, called
    /// with the premise's index, the row's index in the table and how many
    /// premises were matched before it (it keeps its own state per depth),
    /// and `bool complete(const NameId* binding, const int32_t* rowOf)`,
    /// called with the variables' values and, per premise, the index of its
    /// row. `accept` returning false skips the row; `complete` returning
    /// false stops the walk.
    ///
    /// The table may be the first of a chain (`JoinRowTable::next`): every
    /// premise then takes its candidates from every table of the chain, and
    /// the visitor receives a row of a later table as that table's `base`
    /// plus the row's index in it. The reflexive predicate is the first
    /// table's.
    ///
    /// Read-only on the table and allocation-free: the bindings, the matched
    /// flags and the row per premise are the caller's arrays, and the
    /// recursion is as deep as the premises.
    ///
    /// @tparam Visitor The visitor type.
    /// @param table        The rows.
    /// @param premises     The premises.
    /// @param premiseCount How many premises there are.
    /// @param done         How many premises are matched.
    /// @param matched      Per premise, whether it is matched; restored on
    ///                     return.
    /// @param binding      The variables' values (0: not bound); restored on
    ///                     return.
    /// @param rowOf        Per premise, the index of its row; valid for the
    ///                     matched premises.
    /// @param visitor      Receives the accept questions and the complete
    ///                     bindings.
    /// @param distinct     The rule's distinct-values rule; null for the free
    ///                     join.
    /// @return False when the visitor stopped the walk, true otherwise.
    template <class Visitor>
    bool joinDescend(const JoinRowTable& table, const JoinAtom* premises, int32_t premiseCount,
                     int32_t done, bool* matched, NameId* binding, int32_t* rowOf, Visitor& visitor,
                     const JoinDistinct* distinct = nullptr) {
        assert((distinct == nullptr || table.reflexiveNameId == 0)
            && "joinDescend: the distinct-values rule reads x = x from its rows, never by reflexivity");
        if (done == premiseCount) return visitor.complete(binding, rowOf);
        int32_t chosen = -1;
        JoinChainCandidates range;
        int32_t chosenSize = 0;
        bool chosenReflexive = false;
        bool chosenOpen = false;
        NameId chosenValue = 0;
        for (int32_t k = 0; k < premiseCount; ++k) {
            if (matched[k]) continue;
            const JoinChainCandidates own = joinChainCandidates(table, premises[k], binding);
            NameId value = 0;
            const bool reflexive = joinReflexiveValue(table, premises[k], binding, value);
            const bool open = joinReflexiveOpen(table, premises[k], binding);
            const int32_t size = own.size + (reflexive ? 1 : 0);
            if (size == 0 && !open) return true;
            if (chosen < 0 || (chosenOpen && !open) || (chosenOpen == open && size < chosenSize)) {
                chosen = k;
                range = own;
                chosenSize = size;
                chosenReflexive = reflexive;
                chosenOpen = open;
                chosenValue = value;
            }
        }
        assert(chosen >= 0 && "joinDescend: no unmatched premise below the premise count");
        const JoinAtom& atom = premises[chosen];
        matched[chosen] = true;
        bool goOn = true;
        int32_t tableIndex = 0;
        for (const JoinRowTable* part = &table; part != nullptr && goOn; part = part->next, ++tableIndex) {
            const JoinCandidates rows = range.range[tableIndex];
            for (int32_t at = rows.first; at < rows.last && goOn; ++at) {
                const int32_t r = rows.row(at);
                int32_t bound[ExecutionParameters::MAX_ARITY];
                int32_t boundCount = 0;
                if (distinct != nullptr
                    && joinRowTaken(premiseCount, matched, rowOf, chosen, part->base + r)) continue;
                if (!joinBindAtom(atom, part->rows[r], binding, bound, boundCount, distinct)) continue;
                if (visitor.accept(chosen, part->base + r, done)) {
                    rowOf[chosen] = part->base + r;
                    goOn = joinDescend(table, premises, premiseCount, done + 1, matched, binding, rowOf,
                                       visitor, distinct);
                }
                for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
            }
        }
        if (chosenReflexive && goOn) {
            int32_t bound[2];
            int32_t boundCount = 0;
            for (int32_t a = 0; a < 2; ++a) {
                const int32_t variable = atom.variable[a];
                if (variable >= 0 && binding[variable] == 0) {
                    binding[variable] = chosenValue;
                    bound[boundCount++] = variable;
                }
            }
            if (visitor.accept(chosen, kJoinReflexiveRow, done)) {
                rowOf[chosen] = kJoinReflexiveRow;
                goOn = joinDescend(table, premises, premiseCount, done + 1, matched, binding, rowOf,
                                   visitor, distinct);
            }
            for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
        }
        matched[chosen] = false;
        return goOn;
    }
}
