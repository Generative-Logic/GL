/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

// The shared join core: sorted rows, candidate ranges, binding one atom, and
// the depth-first binder with its visitor.

#include "test_harness.hpp"

#include "../inference/join_core.hpp"

#include <algorithm>
#include <initializer_list>
#include <utility>
#include <vector>

namespace {

    // Predicate ids and name ids of the small tables below (any positive ids).
    constexpr gl::NameId kP = 10;
    constexpr gl::NameId kQ = 11;
    constexpr gl::NameId kE = 12;
    constexpr gl::NameId kA = 1;
    constexpr gl::NameId kB = 2;
    constexpr gl::NameId kC = 3;

    gl::JoinRow row(gl::NameId name, int32_t negation, std::initializer_list<gl::NameId> args, int32_t source) {
        gl::JoinRow r;
        r.nameId = name;
        r.negation = negation;
        r.arity = static_cast<int32_t>(args.size());
        int32_t k = 0;
        for (gl::NameId a : args) r.arg[k++] = a;
        r.source = source;
        return r;
    }

    // An atom over variables (numbers >= 0) and fixed names (negative entries
    // stand for the fixed name -entry).
    gl::JoinAtom atom(gl::NameId name, int32_t negation, std::initializer_list<int32_t> slots) {
        gl::JoinAtom a;
        a.nameId = name;
        a.negation = negation;
        a.arity = static_cast<int32_t>(slots.size());
        int32_t k = 0;
        for (int32_t s : slots) {
            if (s >= 0) {
                a.variable[k] = s;
            } else {
                a.variable[k] = -1;
                a.fixedId[k] = -s;
            }
            ++k;
        }
        return a;
    }

    gl::JoinRowTable tableOf(std::vector<gl::JoinRow>& rows) {
        std::sort(rows.begin(), rows.end(), gl::JoinRowTable::rowLess);
        gl::JoinRowTable table;
        table.rows = rows.data();
        table.rowCount = static_cast<int32_t>(rows.size());
        return table;
    }

    // Collects every complete binding; accepts every row unless a filter is set.
    struct Collect {
        int32_t variableCount = 0;
        int32_t premiseCount = 0;
        std::vector<std::vector<gl::NameId>> bindings;
        std::vector<std::vector<int32_t>> rowsOf;
        int32_t stopAfter = -1;
        int32_t rejectRow = -1;
        std::vector<std::pair<int32_t, int32_t>> accepted;

        bool accept(int32_t premise, int32_t r, int32_t depth) {
            (void)depth;
            if (r == rejectRow) return false;
            accepted.emplace_back(premise, r);
            return true;
        }
        bool complete(const gl::NameId* binding, const int32_t* rowOf) {
            bindings.emplace_back(binding, binding + variableCount);
            rowsOf.emplace_back(rowOf, rowOf + premiseCount);
            return stopAfter < 0 || static_cast<int32_t>(bindings.size()) < stopAfter;
        }
    };

    // Runs the binder over all premises from scratch.
    void runJoin(const gl::JoinRowTable& table, const std::vector<gl::JoinAtom>& premises,
                 int32_t variableCount, Collect& collect, const gl::JoinDistinct* distinct = nullptr) {
        collect.variableCount = variableCount;
        collect.premiseCount = static_cast<int32_t>(premises.size());
        std::vector<gl::NameId> binding(static_cast<std::size_t>(variableCount) + 1, 0);
        bool matched[8] = {};
        int32_t rowOf[8] = {};
        gl::joinDescend(table, premises.data(), collect.premiseCount, 0, matched,
                        binding.data(), rowOf, collect, distinct);
    }
}

TEST(join_core, compare_prefix_and_row_order_sort_content_then_source) {
    const gl::JoinRow first = row(kP, 0, { kA, kB }, 5);
    const gl::JoinRow second = row(kP, 0, { kA, kC }, 1);
    const gl::JoinRow twin = row(kP, 0, { kA, kB }, 2);
    ASSERT_TRUE(gl::JoinRowTable::comparePrefix(first, second, 1) == 0);
    ASSERT_TRUE(gl::JoinRowTable::comparePrefix(first, second, 2) < 0);
    ASSERT_TRUE(gl::JoinRowTable::rowLess(first, second));
    ASSERT_FALSE(gl::JoinRowTable::rowLess(second, first));
    // Equal content: the source decides, and sameContent ignores it.
    ASSERT_TRUE(gl::JoinRowTable::rowLess(twin, first));
    ASSERT_TRUE(gl::JoinRowTable::sameContent(twin, first));
    ASSERT_FALSE(gl::JoinRowTable::sameContent(first, second));
    // The sign and the predicate come before the arguments.
    ASSERT_TRUE(gl::JoinRowTable::rowLess(row(kP, 0, { kC, kC }, 0), row(kP, 1, { kA, kA }, 0)));
    ASSERT_TRUE(gl::JoinRowTable::rowLess(row(kP, 1, { kC, kC }, 0), row(kQ, 0, { kA, kA }, 0)));
}

TEST(join_core, rows_like_holds_and_candidates_narrow_by_known_leading_arguments) {
    std::vector<gl::JoinRow> rows = {
        row(kP, 0, { kA, kB }, 0), row(kP, 0, { kA, kC }, 1), row(kP, 0, { kB, kC }, 2),
        row(kP, 1, { kA, kA }, 3), row(kQ, 0, { kC }, 4),
    };
    const gl::JoinRowTable table = tableOf(rows);
    gl::JoinRow probe = row(kP, 0, { kA, 0 }, 0);
    std::pair<int32_t, int32_t> range = table.rowsLike(probe, 0);
    ASSERT_EQ(range.second - range.first, 3);
    range = table.rowsLike(probe, 1);
    ASSERT_EQ(range.second - range.first, 2);
    ASSERT_TRUE(table.holds(row(kP, 0, { kB, kC }, 99)));
    ASSERT_FALSE(table.holds(row(kP, 0, { kC, kB }, 0)));
    ASSERT_TRUE(table.holds(row(kP, 1, { kA, kA }, 0)));
    // Candidates: a bound first variable narrows; an unbound one does not.
    gl::NameId binding[4] = { 0, 0, 0, 0 };
    const gl::JoinAtom premise = atom(kP, 0, { 0, 1 });
    range = table.candidates(premise, binding);
    ASSERT_EQ(range.second - range.first, 3);
    binding[0] = kB;
    range = table.candidates(premise, binding);
    ASSERT_EQ(range.second - range.first, 1);
    // A fixed name narrows too; a fixed name the table does not hold (id 0)
    // gives no candidate.
    range = table.candidates(atom(kP, 0, { -kA, 1 }), binding);
    ASSERT_EQ(range.second - range.first, 2);
    gl::JoinAtom unknown = atom(kP, 0, { 0, 1 });
    unknown.variable[0] = -1;
    unknown.fixedId[0] = 0;
    range = table.candidates(unknown, binding);
    ASSERT_EQ(range.first, range.second);
}

TEST(join_core, bind_atom_binds_free_variables_and_unbinds_on_a_mismatch) {
    gl::NameId binding[4] = { 0, 0, 0, 0 };
    int32_t bound[gl::ExecutionParameters::MAX_ARITY];
    int32_t boundCount = 0;
    // Two variables may take one value.
    ASSERT_TRUE(gl::joinBindAtom(atom(kP, 0, { 0, 1 }), row(kP, 0, { kA, kA }, 0), binding, bound, boundCount));
    ASSERT_EQ(boundCount, 2);
    ASSERT_EQ(binding[0], kA);
    ASSERT_EQ(binding[1], kA);
    binding[0] = binding[1] = 0;
    // A repeated variable needs equal arguments; the first binding is undone.
    ASSERT_FALSE(gl::joinBindAtom(atom(kP, 0, { 2, 2 }), row(kP, 0, { kA, kB }, 0), binding, bound, boundCount));
    ASSERT_EQ(boundCount, 0);
    ASSERT_EQ(binding[2], 0);
    // A fixed name matches its own slot only.
    ASSERT_FALSE(gl::joinBindAtom(atom(kP, 0, { 0, -kC }), row(kP, 0, { kA, kB }, 0), binding, bound, boundCount));
    ASSERT_EQ(binding[0], 0);
    ASSERT_TRUE(gl::joinBindAtom(atom(kP, 0, { 0, -kB }), row(kP, 0, { kA, kB }, 0), binding, bound, boundCount));
    ASSERT_EQ(boundCount, 1);
    // A bound variable must agree.
    binding[0] = kC;
    ASSERT_FALSE(gl::joinBindAtom(atom(kP, 0, { 0, 1 }), row(kP, 0, { kA, kB }, 0), binding, bound, boundCount));
    ASSERT_EQ(binding[1], 0);
}

// The row an atom names under a binding: its predicate, negation and arity,
// the fixed names and the variables' values; an argument without a value is
// 0, which no row carries.
TEST(join_core, atom_row_is_the_atom_under_the_binding) {
    std::vector<gl::JoinRow> rows = {
        row(kP, 0, { kA, kB, kC }, 4), row(kP, 1, { kA, kB, kC }, 5),
    };
    const gl::JoinRowTable table = tableOf(rows);
    // P(a, x, y): a fixed name, then the variables 0 and 1.
    gl::JoinAtom premise = atom(kP, 0, { -kA, 0, 1 });
    gl::NameId binding[2] = { kB, kC };
    gl::JoinRow named = gl::joinAtomRow(premise, binding);
    ASSERT_EQ(named.nameId, kP);
    ASSERT_EQ(named.negation, 0);
    ASSERT_EQ(named.arity, 3);
    ASSERT_EQ(named.arg[0], kA);
    ASSERT_EQ(named.arg[1], kB);
    ASSERT_EQ(named.arg[2], kC);
    ASSERT_EQ(named.source, 0);
    ASSERT_TRUE(table.holds(named));
    // The negation is the atom's.
    premise.negation = 1;
    named = gl::joinAtomRow(premise, binding);
    ASSERT_EQ(named.negation, 1);
    ASSERT_TRUE(table.holds(named));
    // An unbound variable gives 0, and so does a fixed name the rows' name
    // map does not hold: the table holds no such row.
    premise.negation = 0;
    binding[1] = 0;
    named = gl::joinAtomRow(premise, binding);
    ASSERT_EQ(named.arg[2], 0);
    ASSERT_FALSE(table.holds(named));
    binding[1] = kC;
    premise.fixedId[0] = 0;
    named = gl::joinAtomRow(premise, binding);
    ASSERT_EQ(named.arg[0], 0);
    ASSERT_FALSE(table.holds(named));
    // Binding the atom to the row it names gives every variable its value.
    premise.fixedId[0] = kA;
    gl::NameId fresh[2] = { 0, 0 };
    int32_t bound[gl::ExecutionParameters::MAX_ARITY];
    int32_t boundCount = 0;
    ASSERT_TRUE(gl::joinBindAtom(premise, gl::joinAtomRow(premise, binding), fresh, bound, boundCount));
    ASSERT_EQ(fresh[0], kB);
    ASSERT_EQ(fresh[1], kC);
}

TEST(join_core, descend_finds_every_binding_with_shared_values_and_one_row_for_two_premises) {
    // P(x,y) and P(y,x): the symmetric pairs, and P(a,a) filling both premises.
    std::vector<gl::JoinRow> rows = {
        row(kP, 0, { kA, kB }, 0), row(kP, 0, { kB, kA }, 1), row(kP, 0, { kC, kC }, 2),
        row(kP, 0, { kA, kC }, 3),
    };
    const gl::JoinRowTable table = tableOf(rows);
    Collect collect;
    runJoin(table, { atom(kP, 0, { 0, 1 }), atom(kP, 0, { 1, 0 }) }, 2, collect);
    ASSERT_EQ(static_cast<int32_t>(collect.bindings.size()), 3);
    bool sawShared = false;
    for (std::size_t i = 0; i < collect.bindings.size(); ++i) {
        if (collect.bindings[i][0] == kC && collect.bindings[i][1] == kC) {
            sawShared = true;
            ASSERT_EQ(collect.rowsOf[i][0], collect.rowsOf[i][1]);
        }
    }
    ASSERT_TRUE(sawShared);
}

TEST(join_core, descend_takes_the_fewest_candidates_first_and_obeys_the_visitor) {
    // Q(x) has one row, P(x,y) four: Q is matched first.
    std::vector<gl::JoinRow> rows = {
        row(kP, 0, { kA, kB }, 0), row(kP, 0, { kB, kA }, 1), row(kP, 0, { kC, kA }, 2),
        row(kP, 0, { kC, kB }, 3), row(kQ, 0, { kC }, 4),
    };
    const gl::JoinRowTable table = tableOf(rows);
    Collect collect;
    runJoin(table, { atom(kP, 0, { 0, 1 }), atom(kQ, 0, { 0 }) }, 2, collect);
    ASSERT_EQ(static_cast<int32_t>(collect.bindings.size()), 2);
    ASSERT_TRUE(!collect.accepted.empty());
    ASSERT_EQ(collect.accepted.front().first, 1);
    // A rejected row is skipped.
    Collect rejecting;
    rejecting.rejectRow = collect.rowsOf[0][0];
    runJoin(table, { atom(kP, 0, { 0, 1 }), atom(kQ, 0, { 0 }) }, 2, rejecting);
    ASSERT_EQ(static_cast<int32_t>(rejecting.bindings.size()), 1);
    // complete returning false stops the walk.
    Collect stopping;
    stopping.stopAfter = 1;
    runJoin(table, { atom(kP, 0, { 0, 1 }), atom(kQ, 0, { 0 }) }, 2, stopping);
    ASSERT_EQ(static_cast<int32_t>(stopping.bindings.size()), 1);
    // A premise without any candidate ends the walk without a binding.
    Collect none;
    runJoin(table, { atom(kP, 0, { 0, 1 }), atom(kQ, 1, { 0 }) }, 2, none);
    ASSERT_TRUE(none.bindings.empty());
}

// A positive equality of the table's reflexive predicate holds by
// reflexivity when one of its sides is known: the other side takes that name
// (D-864).
TEST(join_core, reflexive_value_needs_a_positive_equality_with_a_known_side) {
    std::vector<gl::JoinRow> rows = { row(kQ, 0, { kA }, 0) };
    gl::JoinRowTable table = tableOf(rows);
    gl::NameId binding[4] = { kA, 0, kB, 0 };
    gl::NameId value = 0;
    // No reflexive predicate: no candidate.
    ASSERT_FALSE(gl::joinReflexiveValue(table, atom(kE, 0, { 0, 1 }), binding, value));
    table.reflexiveNameId = kE;
    ASSERT_TRUE(gl::joinReflexiveValue(table, atom(kE, 0, { 0, 1 }), binding, value));
    ASSERT_EQ(value, kA);
    value = 0;
    ASSERT_TRUE(gl::joinReflexiveValue(table, atom(kE, 0, { 1, 0 }), binding, value));
    ASSERT_EQ(value, kA);
    ASSERT_TRUE(gl::joinReflexiveValue(table, atom(kE, 0, { 0, 0 }), binding, value));
    ASSERT_TRUE(gl::joinReflexiveValue(table, atom(kE, 0, { 1, -kC }), binding, value));
    ASSERT_EQ(value, kC);
    // Both known and different, both unbound, a negation, another predicate,
    // another arity, a fixed name the rows' names do not hold: none.
    ASSERT_FALSE(gl::joinReflexiveValue(table, atom(kE, 0, { 0, 2 }), binding, value));
    ASSERT_FALSE(gl::joinReflexiveValue(table, atom(kE, 0, { 1, 3 }), binding, value));
    ASSERT_FALSE(gl::joinReflexiveValue(table, atom(kE, 1, { 0, 1 }), binding, value));
    ASSERT_FALSE(gl::joinReflexiveValue(table, atom(kP, 0, { 0, 1 }), binding, value));
    ASSERT_FALSE(gl::joinReflexiveValue(table, atom(kE, 0, { 0, 1, 3 }), binding, value));
    gl::JoinAtom unknown = atom(kE, 0, { 1, 0 });
    unknown.variable[0] = -1;
    unknown.fixedId[0] = 0;
    ASSERT_FALSE(gl::joinReflexiveValue(table, unknown, binding, value));
}

// The binder offers the reflexive candidate after the rows: an equality
// premise holds without a row, the visitor sees kJoinReflexiveRow, and the
// candidate counts when the premise with the fewest candidates is chosen.
TEST(join_core, descend_lets_an_equality_hold_by_reflexivity) {
    // Q(x), E(x,y): the row E(a,b), and E(a,a), E(b,b) by reflexivity.
    std::vector<gl::JoinRow> rows = {
        row(kQ, 0, { kA }, 0), row(kQ, 0, { kB }, 1), row(kE, 0, { kA, kB }, 2),
    };
    gl::JoinRowTable table = tableOf(rows);
    const std::vector<gl::JoinAtom> premises = { atom(kQ, 0, { 0 }), atom(kE, 0, { 0, 1 }) };
    Collect plain;
    runJoin(table, premises, 2, plain);
    ASSERT_EQ(static_cast<int32_t>(plain.bindings.size()), 1);
    table.reflexiveNameId = kE;
    Collect collect;
    runJoin(table, premises, 2, collect);
    ASSERT_EQ(static_cast<int32_t>(collect.bindings.size()), 3);
    int32_t reflexive = 0;
    for (std::size_t i = 0; i < collect.bindings.size(); ++i) {
        if (collect.rowsOf[i][1] != gl::kJoinReflexiveRow) continue;
        ++reflexive;
        ASSERT_EQ(collect.bindings[i][0], collect.bindings[i][1]);
    }
    ASSERT_EQ(reflexive, 2);
    // The visitor may refuse the reflexive candidate like a row.
    Collect refusing;
    refusing.rejectRow = gl::kJoinReflexiveRow;
    runJoin(table, premises, 2, refusing);
    ASSERT_EQ(static_cast<int32_t>(refusing.bindings.size()), 1);
    // E(x,y) has fewer rows than Q but is open: it waits for Q, or the two
    // reflexive bindings would be lost.
    ASSERT_EQ(collect.accepted.front().first, 0);
    // E(y,c) with c fixed has no row but the reflexive candidate: one
    // candidate against Q's three rows, so it is matched first and y takes c.
    std::vector<gl::JoinRow> three = { row(kQ, 0, { kA }, 0), row(kQ, 0, { kB }, 1), row(kQ, 0, { kC }, 2) };
    gl::JoinRowTable fixedTable = tableOf(three);
    fixedTable.reflexiveNameId = kE;
    Collect fixed;
    runJoin(fixedTable, { atom(kQ, 0, { 0 }), atom(kE, 0, { 1, -kC }) }, 2, fixed);
    ASSERT_EQ(static_cast<int32_t>(fixed.bindings.size()), 3);
    ASSERT_EQ(fixed.accepted.front().first, 1);
    ASSERT_EQ(fixed.accepted.front().second, gl::kJoinReflexiveRow);
    for (const std::vector<gl::NameId>& binding : fixed.bindings) ASSERT_EQ(binding[1], kC);
    // An open equality without rows does not end the branch while Q can
    // still bind its side; one whose variables nothing else binds is matched
    // by its rows only, and without rows gives no binding.
    Collect waiting;
    runJoin(fixedTable, { atom(kE, 0, { 0, 1 }), atom(kQ, 0, { 0 }) }, 2, waiting);
    ASSERT_EQ(static_cast<int32_t>(waiting.bindings.size()), 3);
    Collect alone;
    runJoin(fixedTable, { atom(kQ, 0, { 0 }), atom(kE, 0, { 1, 2 }) }, 3, alone);
    ASSERT_TRUE(alone.bindings.empty());
}

// An equality of the reflexive predicate is open while both its sides are
// unbound variables.
TEST(join_core, reflexive_open_is_an_equality_with_both_sides_unbound) {
    std::vector<gl::JoinRow> rows = { row(kQ, 0, { kA }, 0) };
    gl::JoinRowTable table = tableOf(rows);
    gl::NameId binding[4] = { 0, 0, kB, 0 };
    ASSERT_FALSE(gl::joinReflexiveOpen(table, atom(kE, 0, { 0, 1 }), binding));
    table.reflexiveNameId = kE;
    ASSERT_TRUE(gl::joinReflexiveOpen(table, atom(kE, 0, { 0, 1 }), binding));
    ASSERT_TRUE(gl::joinReflexiveOpen(table, atom(kE, 0, { 0, 0 }), binding));
    ASSERT_FALSE(gl::joinReflexiveOpen(table, atom(kE, 0, { 0, 2 }), binding));
    ASSERT_FALSE(gl::joinReflexiveOpen(table, atom(kE, 0, { 0, -kC }), binding));
    ASSERT_FALSE(gl::joinReflexiveOpen(table, atom(kE, 1, { 0, 1 }), binding));
    ASSERT_FALSE(gl::joinReflexiveOpen(table, atom(kP, 0, { 0, 1 }), binding));
    ASSERT_FALSE(gl::joinReflexiveOpen(table, atom(kE, 0, { 0, 1, 3 }), binding));
}

// The distinct-values rule: a value is new for a rule when no variable of the
// rule holds it and it is none of the fixed names of the rule's premises.
TEST(join_core, value_is_new_reads_the_rule_variables_and_the_fixed_names) {
    const gl::NameId fixed[2] = { kC, 0 };
    const gl::JoinDistinct distinct{ fixed, 2, 3 };
    gl::NameId binding[4] = { kA, 0, 0, kB };   // variable 3 lies beyond the rule's three
    ASSERT_FALSE(gl::joinValueIsNew(distinct, binding, kA));   // variable 0 holds it
    ASSERT_FALSE(gl::joinValueIsNew(distinct, binding, kC));   // a fixed name
    ASSERT_TRUE(gl::joinValueIsNew(distinct, binding, kB));    // held only outside the rule's variables
    binding[2] = kB;
    ASSERT_FALSE(gl::joinValueIsNew(distinct, binding, kB));
    const gl::JoinDistinct none{ nullptr, 0, 0 };
    ASSERT_TRUE(gl::joinValueIsNew(none, binding, kA));
}

// A row is taken when another matched premise holds it; the premise being
// matched and the unmatched premises do not count.
TEST(join_core, row_taken_reads_the_other_matched_premises) {
    const bool matched[3] = { true, true, false };
    const int32_t rowOf[3] = { 5, 7, 5 };
    ASSERT_TRUE(gl::joinRowTaken(3, matched, rowOf, 1, 5));    // premise 0 holds row 5
    ASSERT_FALSE(gl::joinRowTaken(3, matched, rowOf, 0, 5));   // its own row
    ASSERT_FALSE(gl::joinRowTaken(3, matched, rowOf, 2, 9));
    ASSERT_TRUE(gl::joinRowTaken(3, matched, rowOf, 2, 7));
    ASSERT_FALSE(gl::joinRowTaken(3, matched, rowOf, 1, 9));
}

// Under the distinct-values rule a row that would give two variables one
// value, or a variable a fixed name of the rule, does not fit and leaves
// nothing bound; a repeated variable still takes its one value twice.
TEST(join_core, bind_atom_distinct_refuses_a_shared_value_and_a_fixed_name) {
    gl::NameId binding[4] = { 0, 0, 0, 0 };
    int32_t bound[gl::ExecutionParameters::MAX_ARITY];
    int32_t boundCount = 0;
    const gl::NameId fixed[1] = { kC };
    const gl::JoinDistinct distinct{ fixed, 1, 3 };
    ASSERT_FALSE(gl::joinBindAtom(atom(kP, 0, { 0, 1 }), row(kP, 0, { kA, kA }, 0), binding, bound, boundCount,
                                  &distinct));
    ASSERT_EQ(boundCount, 0);
    ASSERT_EQ(binding[0], 0);
    ASSERT_EQ(binding[1], 0);
    ASSERT_FALSE(gl::joinBindAtom(atom(kP, 0, { 0, 1 }), row(kP, 0, { kA, kC }, 0), binding, bound, boundCount,
                                  &distinct));
    ASSERT_EQ(binding[0], 0);
    ASSERT_TRUE(gl::joinBindAtom(atom(kP, 0, { 2, 2 }), row(kP, 0, { kA, kA }, 0), binding, bound, boundCount,
                                 &distinct));
    ASSERT_EQ(boundCount, 1);
    ASSERT_EQ(binding[2], kA);
    // A value an earlier premise bound is taken as well.
    ASSERT_FALSE(gl::joinBindAtom(atom(kP, 0, { 0, 1 }), row(kP, 0, { kB, kA }, 0), binding, bound, boundCount,
                                  &distinct));
    ASSERT_EQ(binding[0], 0);
    ASSERT_TRUE(gl::joinBindAtom(atom(kP, 0, { 0, -kC }), row(kP, 0, { kB, kC }, 0), binding, bound, boundCount,
                                 &distinct));
    ASSERT_EQ(binding[0], kB);
}

// The distinct join over P(x,y) and P(y,x): the symmetric pair gives its two
// bindings and P(c,c) none (two variables, one value; one row twice). Two
// premises of one pattern take two rows of one content, never one row twice.
TEST(join_core, descend_distinct_shares_no_value_and_no_row) {
    std::vector<gl::JoinRow> rows = {
        row(kP, 0, { kA, kB }, 0), row(kP, 0, { kB, kA }, 1), row(kP, 0, { kC, kC }, 2),
        row(kP, 0, { kA, kC }, 3),
    };
    const gl::JoinRowTable table = tableOf(rows);
    Collect collect;
    const gl::JoinDistinct two{ nullptr, 0, 2 };
    runJoin(table, { atom(kP, 0, { 0, 1 }), atom(kP, 0, { 1, 0 }) }, 2, collect, &two);
    ASSERT_EQ(static_cast<int32_t>(collect.bindings.size()), 2);
    for (std::size_t i = 0; i < collect.bindings.size(); ++i) {
        ASSERT_TRUE(collect.bindings[i][0] != collect.bindings[i][1]);
        ASSERT_TRUE(collect.rowsOf[i][0] != collect.rowsOf[i][1]);
    }
    std::vector<gl::JoinRow> twins = { row(kQ, 0, { kA }, 0), row(kQ, 0, { kA }, 1) };
    const gl::JoinRowTable twinTable = tableOf(twins);
    Collect twinCollect;
    const gl::JoinDistinct one{ nullptr, 0, 1 };
    runJoin(twinTable, { atom(kQ, 0, { 0 }), atom(kQ, 0, { 0 }) }, 1, twinCollect, &one);
    ASSERT_EQ(static_cast<int32_t>(twinCollect.bindings.size()), 2);
    for (std::size_t i = 0; i < twinCollect.rowsOf.size(); ++i)
        ASSERT_TRUE(twinCollect.rowsOf[i][0] != twinCollect.rowsOf[i][1]);
    Collect freeCollect;
    runJoin(twinTable, { atom(kQ, 0, { 0 }), atom(kQ, 0, { 0 }) }, 1, freeCollect);
    ASSERT_EQ(static_cast<int32_t>(freeCollect.bindings.size()), 4);
}

// A further sort order lists every row number, sorted by predicate,
// negation, arity, the argument at its position, then the row number; a row
// whose arity does not reach the position sorts with argument 0 there.
TEST(join_core, build_row_order_sorts_by_predicate_negation_arity_and_one_argument) {
    const gl::JoinRow rows[8] = {
        row(kP, 0, { kA, kC }, 0),          // 0
        row(kQ, 0, { kB }, 1),              // 1: arity 1, no argument at position 1
        row(kP, 0, { kB, kA }, 2),          // 2
        row(kP, 1, { kA, kA }, 3),          // 3: negated
        row(kP, 0, { kC, kA }, 4),          // 4
        row(kQ, 0, { kA }, 5),              // 5: arity 1, no argument at position 1
        row(kP, 0, { kA, kB, kC }, 6),      // 6: arity 3
        row(kP, 0, { kC, kB }, 7),          // 7
    };
    int32_t index[8] = {};
    gl::buildJoinRowOrder(rows, 8, 1, index);
    // P positive arity 2 by the second argument (rows 2 and 4 tie on it and
    // keep their row numbers' order), P positive arity 3, P negated, then
    // the two Q rows, tied on argument 0 at position 1.
    const int32_t bySecond[8] = { 2, 4, 7, 0, 6, 3, 1, 5 };
    for (int32_t i = 0; i < 8; ++i) ASSERT_EQ(index[i], bySecond[i]);
    gl::buildJoinRowOrder(rows, 8, 0, index);
    const int32_t byFirst[8] = { 0, 2, 4, 7, 6, 3, 5, 1 };
    for (int32_t i = 0; i < 8; ++i) ASSERT_EQ(index[i], byFirst[i]);
    // No rows: nothing to write.
    gl::buildJoinRowOrder(nullptr, 0, 1, index);
}

// A table with further sort orders narrows an atom that knows a later
// argument but not its first by that argument, and keeps its own order when
// that is as narrow; a join over it finds exactly the bindings of a join
// over the same table without orders.
TEST(join_core, row_orders_narrow_a_later_argument_and_keep_every_binding) {
    constexpr gl::NameId kMiddle[3] = { 21, 22, 23 };
    std::vector<gl::JoinRow> rows;
    int32_t source = 0;
    for (int32_t i = 0; i < 12; ++i)
        rows.push_back(row(kP, 0, { 100 + i, kMiddle[i % 3], 200 + i }, source++));
    rows.push_back(row(kQ, 0, { 50, kMiddle[0] }, source++));
    rows.push_back(row(kQ, 0, { 51, kMiddle[1] }, source++));
    rows.push_back(row(kQ, 0, { 52, 99 }, source++));
    const gl::JoinRowTable bare = tableOf(rows);
    std::vector<int32_t> bySecond(rows.size());
    std::vector<int32_t> byThird(rows.size());
    gl::buildJoinRowOrder(bare.rows, bare.rowCount, 1, bySecond.data());
    gl::buildJoinRowOrder(bare.rows, bare.rowCount, 2, byThird.data());
    const gl::JoinRowOrder orders[2] = { { 1, bySecond.data() }, { 2, byThird.data() } };
    gl::JoinRowTable ordered = bare;
    ordered.orders = orders;
    ordered.orderCount = 2;

    // P(z, y, w) with y bound: every P row by its own order, the rows with
    // that second argument by the order of position 1.
    gl::NameId binding[4] = { 0, 0, 0, 0 };
    binding[1] = kMiddle[0];
    const gl::JoinAtom later = atom(kP, 0, { 2, 1, 3 });
    const gl::JoinCandidates wide = bare.bestCandidates(later, binding);
    ASSERT_TRUE(wide.index == nullptr);
    ASSERT_EQ(wide.size(), 12);
    const gl::JoinCandidates narrow = ordered.bestCandidates(later, binding);
    ASSERT_TRUE(narrow.index == bySecond.data());
    ASSERT_EQ(narrow.size(), 4);
    for (int32_t i = narrow.first; i < narrow.last; ++i)
        ASSERT_EQ(ordered.rows[narrow.row(i)].arg[1], kMiddle[0]);
    // A fixed third argument narrows by the order of position 2.
    const gl::JoinCandidates third = ordered.bestCandidates(atom(kP, 0, { 2, 3, -205 }), binding);
    ASSERT_TRUE(third.index == byThird.data());
    ASSERT_EQ(third.size(), 1);
    ASSERT_EQ(ordered.rows[third.row(third.first)].arg[0], 105);
    // A known first argument keeps the table's own order when it is narrower.
    const gl::JoinCandidates leading = ordered.bestCandidates(atom(kP, 0, { -103, 1, 3 }), binding);
    ASSERT_TRUE(leading.index == nullptr);
    ASSERT_EQ(leading.size(), 1);

    // Q(x, y) and P(z, y, w): Q binds y, then P knows only its second
    // argument. Both tables give the same bindings with the same rows.
    const std::vector<gl::JoinAtom> premises = { atom(kQ, 0, { 0, 1 }), atom(kP, 0, { 2, 1, 3 }) };
    Collect plain;
    runJoin(bare, premises, 4, plain);
    Collect fast;
    runJoin(ordered, premises, 4, fast);
    ASSERT_EQ(static_cast<int32_t>(plain.bindings.size()), 8);
    std::vector<std::vector<int32_t>> plainFound;
    std::vector<std::vector<int32_t>> fastFound;
    for (std::size_t i = 0; i < plain.bindings.size(); ++i) {
        std::vector<int32_t> found(plain.bindings[i].begin(), plain.bindings[i].end());
        found.insert(found.end(), plain.rowsOf[i].begin(), plain.rowsOf[i].end());
        plainFound.push_back(found);
    }
    for (std::size_t i = 0; i < fast.bindings.size(); ++i) {
        std::vector<int32_t> found(fast.bindings[i].begin(), fast.bindings[i].end());
        found.insert(found.end(), fast.rowsOf[i].begin(), fast.rowsOf[i].end());
        fastFound.push_back(found);
    }
    std::sort(plainFound.begin(), plainFound.end());
    std::sort(fastFound.begin(), fastFound.end());
    ASSERT_TRUE(plainFound == fastFound);
}

namespace {

    // Twelve P rows P(100 + i, 21 + i mod 3, 300 + i mod 4) and three Q rows
    // Q(50, 21), Q(51, 22), Q(52, 99), sorted.
    std::vector<gl::JoinRow> orderedRowsForTests() {
        std::vector<gl::JoinRow> rows;
        int32_t source = 0;
        for (int32_t i = 0; i < 12; ++i)
            rows.push_back(row(kP, 0, { 100 + i, 21 + i % 3, 300 + i % 4 }, source++));
        rows.push_back(row(kQ, 0, { 50, 21 }, source++));
        rows.push_back(row(kQ, 0, { 51, 22 }, source++));
        rows.push_back(row(kQ, 0, { 52, 99 }, source++));
        std::sort(rows.begin(), rows.end(), gl::JoinRowTable::rowLess);
        return rows;
    }

    // Two prepared orders, by positions 1 and 2, over a table's rows: index
    // memory of one entry per row (filled with -1), not built.
    struct PreparedOrders {
        std::vector<int32_t> second;
        std::vector<int32_t> third;
        gl::JoinRowOrder orders[2];

        explicit PreparedOrders(int32_t rowCount)
            : second(static_cast<std::size_t>(rowCount), -1), third(static_cast<std::size_t>(rowCount), -1) {
            orders[0] = gl::JoinRowOrder{ 1, second.data(), false };
            orders[1] = gl::JoinRowOrder{ 2, third.data(), false };
        }
    };

    // The candidates' row numbers in the sequence a join reads them.
    std::vector<int32_t> candidateRows(const gl::JoinCandidates& c) {
        std::vector<int32_t> out;
        for (int32_t i = c.first; i < c.last; ++i) out.push_back(c.row(i));
        return out;
    }
}

// A prepared order is sorted by the first bestCandidates call that reads it
// and then gives the candidates of a prebuilt order; an order no call reads
// stays unsorted.
TEST(join_core, a_prepared_order_is_sorted_by_the_first_read_and_matches_a_prebuilt_one) {
    std::vector<gl::JoinRow> rows = orderedRowsForTests();
    const int32_t rowCount = static_cast<int32_t>(rows.size());
    std::vector<int32_t> bySecond(rows.size());
    std::vector<int32_t> byThird(rows.size());
    gl::buildJoinRowOrder(rows.data(), rowCount, 1, bySecond.data());
    gl::buildJoinRowOrder(rows.data(), rowCount, 2, byThird.data());
    const gl::JoinRowOrder prebuiltOrders[2] = { { 1, bySecond.data() }, { 2, byThird.data() } };
    ASSERT_TRUE(prebuiltOrders[0].built && prebuiltOrders[1].built);
    gl::JoinRowTable prebuilt;
    prebuilt.rows = rows.data();
    prebuilt.rowCount = rowCount;
    prebuilt.orders = prebuiltOrders;
    prebuilt.orderCount = 2;
    PreparedOrders prepared(rowCount);
    gl::JoinRowTable lazy = prebuilt;
    lazy.orders = prepared.orders;

    // P(z, y, w) with y bound reads the order of position 1 only.
    gl::NameId binding[4] = { 0, 0, 0, 0 };
    binding[1] = 21;
    const gl::JoinAtom later = atom(kP, 0, { 2, 1, 3 });
    const gl::JoinCandidates fromLazy = lazy.bestCandidates(later, binding);
    ASSERT_TRUE(prepared.orders[0].built);
    ASSERT_FALSE(prepared.orders[1].built);
    ASSERT_TRUE(prepared.second == bySecond);
    ASSERT_TRUE(fromLazy.index == prepared.second.data());
    ASSERT_EQ(fromLazy.size(), 4);
    ASSERT_TRUE(candidateRows(fromLazy) == candidateRows(prebuilt.bestCandidates(later, binding)));
    // A second read finds the order sorted and reads it as it is.
    ASSERT_TRUE(candidateRows(lazy.bestCandidates(later, binding)) == candidateRows(fromLazy));
    // A fixed third argument sorts the order of position 2.
    const gl::JoinAtom third = atom(kP, 0, { 2, 3, -301 });
    const gl::JoinCandidates thirdLazy = lazy.bestCandidates(third, binding);
    ASSERT_TRUE(prepared.orders[1].built);
    ASSERT_TRUE(prepared.third == byThird);
    ASSERT_EQ(thirdLazy.size(), 3);
    ASSERT_TRUE(candidateRows(thirdLazy) == candidateRows(prebuilt.bestCandidates(third, binding)));
}

// An own candidate range of at most orderSkipRange rows is returned as it
// is: no further order is read, and a prepared order stays unsorted.
TEST(join_core, a_small_own_range_is_read_as_it_is_and_leaves_the_orders_unsorted) {
    std::vector<gl::JoinRow> rows = orderedRowsForTests();
    const int32_t rowCount = static_cast<int32_t>(rows.size());
    PreparedOrders prepared(rowCount);
    gl::JoinRowTable table;
    table.rows = rows.data();
    table.rowCount = rowCount;
    table.orders = prepared.orders;
    table.orderCount = 2;
    table.orderSkipRange = 12;
    gl::NameId binding[4] = { 0, 0, 0, 0 };
    binding[1] = 21;
    // Q(x, y) with y bound: its own range is the three Q rows.
    const gl::JoinCandidates q = table.bestCandidates(atom(kQ, 0, { 0, 1 }), binding);
    ASSERT_TRUE(q.index == nullptr);
    ASSERT_EQ(q.size(), 3);
    // P(z, y, w) with y bound: the twelve P rows, at the skip range.
    const gl::JoinAtom later = atom(kP, 0, { 2, 1, 3 });
    const gl::JoinCandidates wide = table.bestCandidates(later, binding);
    ASSERT_TRUE(wide.index == nullptr);
    ASSERT_EQ(wide.size(), 12);
    ASSERT_FALSE(prepared.orders[0].built);
    ASSERT_FALSE(prepared.orders[1].built);
    // One row more than the skip range: the order of position 1 is read.
    table.orderSkipRange = 11;
    const gl::JoinCandidates narrow = table.bestCandidates(later, binding);
    ASSERT_TRUE(prepared.orders[0].built);
    ASSERT_FALSE(prepared.orders[1].built);
    ASSERT_EQ(narrow.size(), 4);
}

// Whether an order is read depends on the table, the atom and the binding
// only, never on which orders are already sorted: two tables over the same
// rows, one of which sorted an order for another premise before, give the
// same candidates in the same sequence and a join over them finds the same
// bindings in the same sequence.
TEST(join_core, the_candidates_do_not_depend_on_which_orders_are_already_sorted) {
    std::vector<gl::JoinRow> rows = orderedRowsForTests();
    const int32_t rowCount = static_cast<int32_t>(rows.size());
    PreparedOrders preparedA(rowCount);
    PreparedOrders preparedB(rowCount);
    gl::JoinRowTable tableA;
    tableA.rows = rows.data();
    tableA.rowCount = rowCount;
    tableA.orders = preparedA.orders;
    tableA.orderCount = 2;
    gl::JoinRowTable tableB = tableA;
    tableB.orders = preparedB.orders;
    // Table A reads a premise that knows only its third argument first.
    gl::NameId none[4] = { 0, 0, 0, 0 };
    ASSERT_EQ(tableA.bestCandidates(atom(kP, 0, { 2, 3, -300 }), none).size(), 3);
    ASSERT_FALSE(preparedA.orders[0].built);
    ASSERT_TRUE(preparedA.orders[1].built);
    ASSERT_FALSE(preparedB.orders[0].built);
    ASSERT_FALSE(preparedB.orders[1].built);
    // P(z, y, w) with y = 21 (four rows) and w = 300 (three rows).
    gl::NameId binding[4] = { 0, 0, 0, 0 };
    binding[1] = 21;
    binding[3] = 300;
    const gl::JoinAtom both = atom(kP, 0, { 2, 1, 3 });
    const gl::JoinCandidates fromA = tableA.bestCandidates(both, binding);
    const gl::JoinCandidates fromB = tableB.bestCandidates(both, binding);
    ASSERT_EQ(fromA.size(), 3);
    ASSERT_TRUE(candidateRows(fromA) == candidateRows(fromB));
    // A join: Q(x, y), then P(z, y, w) knows only its second argument.
    PreparedOrders preparedC(rowCount);
    PreparedOrders preparedD(rowCount);
    gl::JoinRowTable tableC = tableA;
    tableC.orders = preparedC.orders;
    gl::JoinRowTable tableD = tableA;
    tableD.orders = preparedD.orders;
    tableC.bestCandidates(atom(kP, 0, { 2, 3, -302 }), none);
    tableC.bestCandidates(atom(kP, 0, { 2, -22, 3 }), none);
    ASSERT_TRUE(preparedC.orders[0].built && preparedC.orders[1].built);
    const std::vector<gl::JoinAtom> premises = { atom(kQ, 0, { 0, 1 }), atom(kP, 0, { 2, 1, 3 }) };
    Collect afterReads;
    runJoin(tableC, premises, 4, afterReads);
    Collect fresh;
    runJoin(tableD, premises, 4, fresh);
    ASSERT_EQ(static_cast<int32_t>(fresh.bindings.size()), 8);
    ASSERT_TRUE(afterReads.bindings == fresh.bindings);
    ASSERT_TRUE(afterReads.rowsOf == fresh.rowsOf);
}
