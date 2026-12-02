/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "../memory_infra/cold_string_table.hpp"
#include "join_core.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace gl {

    /// @brief A counterexample conjecture as the fact join reads it: its
    ///        premises after the anchor and its conclusion.
    ///
    /// @details
    /// Fixed-size, so a worker reads and judges a conjecture without
    /// allocating: a rule has at most `MAX_ADMISSION_KEY_ELEMENTS` premises,
    /// and its variables are numbered by their first appearance in a premise
    /// or the conclusion, so there are at most as many as argument positions.
    /// `ceReadJoinRule` fills it from the conjecture's text.
    ///
    /// The premises and the conclusion are atoms of the shared join core
    /// (`JoinAtom`), `(name[args])` or its negation. Every argument is either
    /// a variable of the conjecture or a fixed name (an anchor slot, in the
    /// fact table's name for it). `variable[k]` is the variable's number,
    /// counted from 0 by first appearance in the conjecture's atoms, or -1
    /// for a fixed name; `fixedId[k]` is then the name's id in the join's
    /// name table (`CeFactJoin::names`), 0 when no fact names it (no fact row
    /// carries id 0, so such an atom matches no row).
    struct CeJoinRule {
        static constexpr int32_t kMaxPremises = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
        static constexpr int32_t kMaxVariables = (kMaxPremises + 1) * ExecutionParameters::MAX_ARITY;
        JoinAtom premises[kMaxPremises];
        int32_t premiseCount{ 0 };
        JoinAtom head;
        int32_t variableCount{ 0 };
    };

    /// @brief What the fact join found for one conjecture.
    ///
    /// @details
    /// `refuted`: some assignment of the conjecture's variables makes every
    /// premise a fact row and the negation of the conclusion a fact row.
    /// `firings`: the assignments visited that make every premise a fact row;
    /// zero exactly when no assignment does. The join stops at the first
    /// counterexample, and at the first firing of a conjecture no assignment
    /// can refute, so the count is the number visited up to there.
    struct CeJoinVerdict {
        bool refuted{ false };
        int64_t firings{ 0 };
    };

    /// @brief The visitor of `joinDescend` with which the fact join judges
    ///        one conjecture.
    ///
    /// @details
    /// `CeFactJoin::judge` binds the conjecture's premises over the fact
    /// rows with the shared join core: every row that fits a premise may
    /// stand there (`accept`), and each complete binding is one firing
    /// (`complete`). A firing refutes the conjecture when the table holds
    /// the conclusion under the binding with the opposite sign. The walk
    /// stops at the first refutation, and at the first firing when
    /// `firstFiringEnds` is set: for a conjecture no assignment can refute
    /// (`CeFactJoin::refutable`), the pass needs only whether it fired.
    ///
    /// One visitor judges one conjecture on one thread. It reads the table
    /// and the conclusion and writes only its own verdict.
    struct CeJoinVisitor {
        /// The pass's fact rows.
        const JoinRowTable& table;
        /// The conjecture's conclusion.
        const JoinAtom& head;
        /// True when the walk ends at the first firing.
        bool firstFiringEnds;
        /// The firings counted so far and whether one refuted the conjecture.
        CeJoinVerdict verdict;

        /// @brief Whether a row that fits a premise may stand there.
        ///
        /// @details
        /// Every fitting row may: the fact join is the free join over one
        /// table, in which two variables may take one value and one row may
        /// fill two premises.
        ///
        /// @param premise The premise's index (not read).
        /// @param row     The row's index in the table (not read).
        /// @param depth   How many premises were matched before it (not read).
        /// @return True.
        bool accept(int32_t premise, int32_t row, int32_t depth) const {
            (void)premise;
            (void)row;
            (void)depth;
            return true;
        }

        /// @brief Count one firing and test the conclusion under it.
        ///
        /// @details
        /// Counts the firing, then asks whether the table holds the
        /// conclusion's row under @p binding with the opposite sign
        /// (`joinAtomRow`); when it does, the conjecture is refuted. A
        /// conclusion argument without a value (a variable no premise binds,
        /// or a fixed name no fact uses) is 0, which no row carries, so such
        /// a firing refutes nothing.
        ///
        /// @param binding The variables' values; every premise is matched.
        /// @param rowOf   Per premise, the index of its row (not read).
        /// @return False when the walk ends, because the conjecture is
        ///         refuted or because the first firing ends the walk; true
        ///         otherwise.
        bool complete(const NameId* binding, const int32_t* rowOf) {
            (void)rowOf;
            ++verdict.firings;
            JoinRow opposite = joinAtomRow(head, binding);
            opposite.negation = 1 - opposite.negation;
            if (table.holds(opposite)) verdict.refuted = true;
            return !verdict.refuted && !firstFiringEnds;
        }
    };

    /// @brief What a worker of a join round found for one conjecture.
    ///
    /// @details
    /// `read`: the join read the conjecture (`ceReadJoinRule`). `refuted` and
    /// `firings`: the verdict of `CeFactJoin::judge`. A conjecture that was not read has all
    /// fields zero. Trivially copyable: a round keeps one per conjecture in
    /// scratch memory.
    struct CeJoinOutcome {
        int64_t firings;
        uint8_t read;
        uint8_t refuted;
    };

    /// @brief The balanced expression that starts at a position of a text.
    ///
    /// @details
    /// An expression is `(...)` or `!(...)` with balanced parentheses.
    ///
    /// @param text  The text.
    /// @param start The position of the expression's first character.
    /// @return The expression's length; 0 when no balanced expression starts
    ///         there.
    inline int32_t ceBalancedExpressionLength(const StrSpan& text, int32_t start) {
        int32_t open = start;
        if (open < text.len && text.ptr[open] == '!') ++open;
        if (open >= text.len || text.ptr[open] != '(') return 0;
        int32_t depth = 0;
        for (int32_t k = open; k < text.len; ++k) {
            if (text.ptr[k] == '(') ++depth;
            else if (text.ptr[k] == ')' && --depth == 0) return k + 1 - start;
        }
        return 0;
    }

    /// @brief Read a conjecture that is a chain of atoms as the fact join
    ///        takes it.
    ///
    /// @details
    /// The conjecture is `(>[slots](Anchor[slots])BODY)`, where BODY is the
    /// conclusion or `(>[variables](premise)BODY)`. Every premise and the
    /// conclusion must be an atom, `(name[args])` or `!(name[args])` with no
    /// expression inside; then the conjecture is read into @p rule. An
    /// argument that a `>[...]` after the anchor binds is a variable, numbered
    /// by its first appearance in an atom; an argument that is one of the
    /// anchor premise's arguments is fixed to the fact tables' name of that
    /// slot (`N`, `i0`, `s`, `+`, `*`, `i1`, `i2`, `id`, in slot order). Names
    /// are looked up in @p names without minting, so workers read conjectures
    /// at the same time.
    ///
    /// Allocates nothing: spans into @p conjecture and stack arrays.
    ///
    /// @param conjecture The conjecture's text.
    /// @param names The fact rows' name table (`CeFactJoin::names`).
    /// @param rule Receives the premises, the conclusion and the variable count.
    /// @return True when the conjecture was read. False when it is no chain
    ///         of atoms over variables and anchor slots within the rule's
    ///         bounds (a nested expression, an argument that is neither, an
    ///         anchor of more than eight slots, more premises than a rule
    ///         holds); @p rule is then unspecified, and the pass keeps the
    ///         conjecture unjudged (`Prover::runCeFactJoinRound`).
    /// @see CeFactJoin::judge, Prover::filterConjecturesWithCE.
    inline bool ceReadJoinRule(const StrSpan& conjecture, const ColdStringTable& names, CeJoinRule& rule) {
        static const char* const kAnchorFactNames[8] = { "N", "i0", "s", "+", "*", "i1", "i2", "id" };
        static const int32_t kAnchorFactNameLength[8] = { 1, 2, 1, 1, 1, 2, 2, 2 };
        const char* const text = conjecture.ptr;
        const int32_t length = conjecture.len;
        // "(>[slots]" then the anchor premise.
        if (length < 4 || text[0] != '(' || text[1] != '>' || text[2] != '[') return false;
        int32_t position = 3;
        while (position < length && text[position] != ']') ++position;
        if (position >= length) return false;
        ++position;
        const int32_t anchorLength = ceBalancedExpressionLength(conjecture, position);
        if (anchorLength == 0) return false;
        const StrSpan anchor(text + position, anchorLength);
        StrSpan anchorArguments[ExecutionParameters::MAX_ARITY];
        const int32_t anchorSlots = getArgsSpans(anchor, anchorArguments, ExecutionParameters::MAX_ARITY);
        if (anchorSlots < 1 || anchorSlots > 8) return false;
        position += anchorLength;

        // The atoms: every premise after the anchor, then the conclusion.
        StrSpan atoms[CeJoinRule::kMaxPremises + 1];
        int32_t atomCount = 0;
        // The variables bound after the anchor, as spans into the text.
        StrSpan bound[CeJoinRule::kMaxVariables];
        int32_t boundCount = 0;
        // One closing parenthesis of the conjecture belongs to each implication read.
        int32_t end = length - 1;
        if (end < position || text[end] != ')') return false;
        while (position + 2 < end && text[position] == '(' && text[position + 1] == '>'
               && text[position + 2] == '[') {
            int32_t close = position + 3;
            int32_t first = close;
            for (; close < end && text[close] != ']'; ++close) {
                if (text[close] != ',') continue;
                if (close > first) {
                    if (boundCount == CeJoinRule::kMaxVariables) return false;
                    bound[boundCount++] = StrSpan(text + first, close - first);
                }
                first = close + 1;
            }
            if (close >= end) return false;
            if (close > first) {
                if (boundCount == CeJoinRule::kMaxVariables) return false;
                bound[boundCount++] = StrSpan(text + first, close - first);
            }
            position = close + 1;
            const int32_t premiseLength = ceBalancedExpressionLength(conjecture, position);
            if (premiseLength == 0 || atomCount == CeJoinRule::kMaxPremises) return false;
            atoms[atomCount++] = StrSpan(text + position, premiseLength);
            position += premiseLength;
            --end;
            if (end < position || text[end] != ')') return false;
        }
        if (ceBalancedExpressionLength(conjecture, position) != end - position) return false;
        atoms[atomCount++] = StrSpan(text + position, end - position);

        StrSpan numbered[CeJoinRule::kMaxVariables];   // the variables by first appearance in an atom
        int32_t numberedCount = 0;
        rule.premiseCount = atomCount - 1;
        for (int32_t n = 0; n < atomCount; ++n) {
            const StrSpan& expression = atoms[n];
            JoinAtom& atom = n + 1 < atomCount ? rule.premises[n] : rule.head;
            atom = JoinAtom{};
            const int32_t open = expression.ptr[0] == '!' ? 1 : 0;
            atom.negation = open;
            // An atom has no expression inside it.
            for (int32_t k = open + 1; k < expression.len; ++k)
                if (expression.ptr[k] == '(') return false;
            const StrSpan name = extractExpressionSpan(expression);
            if (name.len <= 0) return false;
            atom.nameId = names.lookup(name);
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            atom.arity = getArgsSpans(expression, arguments, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < atom.arity; ++a) {
                int32_t variable = 0;
                while (variable < boundCount && !equalSpans(bound[variable], arguments[a])) ++variable;
                if (variable < boundCount) {
                    int32_t number = 0;
                    while (number < numberedCount && !equalSpans(numbered[number], arguments[a])) ++number;
                    if (number == numberedCount) numbered[numberedCount++] = arguments[a];
                    atom.variable[a] = number;
                    continue;
                }
                int32_t slot = 0;
                while (slot < anchorSlots && !equalSpans(anchorArguments[slot], arguments[a])) ++slot;
                if (slot == anchorSlots) return false;
                atom.variable[a] = -1;
                atom.fixedId[a] = names.lookup(StrSpan(kAnchorFactNames[slot], kAnchorFactNameLength[slot]));
            }
        }
        rule.variableCount = numberedCount;
        return true;
    }

    /// @brief The fact rows of one counterexample pass, sorted for a join.
    ///
    /// @details
    /// `Prover::filterConjecturesWithCE` builds the rows from the lines of
    /// the pass's fact table before the conjectures are judged and resets
    /// them after the pass. `judge` joins one conjecture's premises over
    /// them with the shared join core (`joinDescend`, `CeJoinVisitor`): at
    /// every step it takes, of the premises not yet matched, the one with
    /// the fewest candidate rows, goes through those rows, keeps a row whose
    /// arguments agree with the fixed names and with the variables bound so
    /// far, binds the row's other arguments, and goes on. Two variables may
    /// take one value, so no copy of the conjecture is needed, and a row may
    /// serve two premises. The fact table names every number once (D-853),
    /// so a value is a name id.
    ///
    /// The rows are the core's (`JoinRow`, `source` 0) in one table
    /// (`JoinRowTable`) with no reflexive predicate, no chain and no further
    /// order: the fact table lists `x = x` as rows. They are sorted by
    /// predicate, negation, arity and arguments (`JoinRowTable::rowLess`),
    /// so the candidates of a premise whose leading arguments are known
    /// (fixed, or variables already bound) are one range found by binary
    /// search (`JoinRowTable::candidates`).
    ///
    /// `judge` is read-only and allocates nothing (stack bindings, a
    /// recursion as deep as the premises): a table without further orders
    /// is never written while it is read, so workers judge different
    /// conjectures at the same time.
    struct CeFactJoin {
        // The rows are one contiguous allocation on the join's own transient
        // arena, sorted by `JoinRowTable::rowLess` and without repeats;
        // `table` reads them (`table.rows`, `table.rowCount`) and keeps the
        // core's defaults otherwise. The names of the predicates and
        // arguments are the page-tier name table on the same arena, declared
        // after it so it is destroyed first. `reset` releases both.
        LbArena arena;
        bool arenaBound = false;
        DirtyState namesDirty = DirtyState::Clean;
        ColdStringTable names{ &arena, &namesDirty };
        JoinRowTable table;
        bool active = false;

        /// @brief Read the fact rows of a counterexample pass from the lines
        ///        of its fact table and sort them for the join.
        ///
        /// @details
        /// Every line is one fact: an atom `(name[args])` or `!(name[args])`
        /// with no expression inside (asserted). Its predicate and then its
        /// arguments, left to right, are interned in `names`, so a name's id
        /// is the order of its first appearance in the table. The fact table
        /// names every number once (D-853), so a value is
        /// one name id; a positive equality between two different names
        /// would break that and asserts.
        ///
        /// The rows are one byte-bump allocation on the join's arena (bound
        /// to the main pool on first use), each a `JoinRow` with `source` 0,
        /// sorted in place by `JoinRowTable::rowLess`, repeats dropped
        /// (`JoinRowTable::sameContent`); `table` then reads them. No heap:
        /// spans into @p facts, stack arrays and the arena. Marks the join
        /// active.
        ///
        /// @param facts The lines of one fact table
        ///              (`CounterexampleFilter::readSimpleFacts`).
        /// @return Nothing.
        /// @invariant The join is not active and holds no names (asserted):
        ///            `reset` ends a pass.
        void build(const std::vector<std::string>& facts) {
            assert(!active && "CeFactJoin::build inside a counterexample pass");
            assert(names.count() == 0 && "CeFactJoin::build: the names of an earlier pass are still held");
            if (!arenaBound) {
                arena.bind(&staticMemory());
                arenaBound = true;
            }
            assert(facts.size() <= static_cast<std::size_t>(INT32_MAX / static_cast<int32_t>(sizeof(JoinRow)))
                && "CeFactJoin::build: the fact rows exceed one allocation");
            const int32_t count = static_cast<int32_t>(facts.size());
            table = JoinRowTable{};
            if (count > 0) {
                const ArenaOffset at = arena.alloc(count * static_cast<int32_t>(sizeof(JoinRow)),
                                                   static_cast<int32_t>(alignof(JoinRow)));
                JoinRow* const out = reinterpret_cast<JoinRow*>(arena.resolve(at));
                for (int32_t i = 0; i < count; ++i) {
                    const std::string& line = facts[static_cast<std::size_t>(i)];
                    const StrSpan fact(line);
                    const int32_t open = fact.len > 0 && fact.ptr[0] == '!' ? 1 : 0;
                    assert(fact.len > open + 1 && ceBalancedExpressionLength(fact, 0) == fact.len
                        && "CeFactJoin::build: a fact line is one expression");
                    for (int32_t k = open + 1; k < fact.len; ++k)
                        assert(fact.ptr[k] != '(' && "CeFactJoin::build: a fact is an atom");
                    const StrSpan name = extractExpressionSpan(fact);
                    assert(name.len > 0 && "CeFactJoin::build: a fact names its predicate");
                    JoinRow row;
                    row.nameId = names.intern(name);
                    row.negation = open;
                    StrSpan arguments[ExecutionParameters::MAX_ARITY];
                    row.arity = getArgsSpans(fact, arguments, ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < row.arity; ++a) row.arg[a] = names.intern(arguments[a]);
                    assert(!(open == 0 && row.arity == 2 && name.len == 1 && name.ptr[0] == '='
                             && row.arg[0] != row.arg[1])
                        && "CeFactJoin::build: the fact table names every value once");
                    out[i] = row;
                }
                std::sort(out, out + count, JoinRowTable::rowLess);
                JoinRow* const last = std::unique(out, out + count, JoinRowTable::sameContent);
                table.rows = out;
                table.rowCount = static_cast<int32_t>(last - out);
            }
            active = true;
        }

        /// @brief Release the rows and the names and deactivate the join
        ///        after the pass.
        ///
        /// @details
        /// The name table returns its pages before the arena returns its
        /// blocks; the next `build` interns from id 1 again.
        ///
        /// @return Nothing.
        void reset() {
            names.release();
            if (arenaBound) arena.releaseAll();
            table = JoinRowTable{};
            active = false;
        }

        /// @brief Judge one conjecture by joining its premises over the rows.
        ///
        /// @details
        /// Binds the premises over `table` with the shared join core
        /// (`joinDescend`, the free join) and tests each complete binding
        /// with a `CeJoinVisitor`. Read-only and allocation-free: the
        /// bindings, the matched flags and the row per premise are stack
        /// arrays. Stops at the first counterexample. A conjecture no
        /// assignment can refute (`refutable` false) stops at its first
        /// firing: the pass needs only whether it fired.
        ///
        /// @param rule The conjecture (`ceReadJoinRule`).
        /// @return Whether a counterexample exists, and the firings visited.
        /// @invariant The join is active, and `table` has no reflexive
        ///            predicate, no chain and no further order, so no read
        ///            writes it (asserted).
        CeJoinVerdict judge(const CeJoinRule& rule) const {
            assert(active && "CeFactJoin::judge outside a counterexample pass");
            assert(rule.premiseCount >= 0 && rule.premiseCount <= CeJoinRule::kMaxPremises);
            assert(rule.variableCount >= 0 && rule.variableCount <= CeJoinRule::kMaxVariables);
            assert(table.reflexiveNameId == 0 && table.next == nullptr && table.orderCount == 0
                && "CeFactJoin::judge: the fact rows are one table without reflexivity or further orders");
            NameId binding[CeJoinRule::kMaxVariables];   // 0: not bound
            for (int32_t v = 0; v < rule.variableCount; ++v) binding[v] = 0;
            bool matched[CeJoinRule::kMaxPremises];
            for (int32_t k = 0; k < rule.premiseCount; ++k) matched[k] = false;
            int32_t rowOf[CeJoinRule::kMaxPremises];
            CeJoinVisitor visitor{ table, rule.head, !refutable(rule, binding), CeJoinVerdict{} };
            joinDescend(table, rule.premises, rule.premiseCount, 0, matched, binding, rowOf, visitor);
            return visitor.verdict;
        }

        /// @brief Whether some assignment could refute a conjecture.
        ///
        /// @details
        /// A necessary condition, read without a join: every variable of the
        /// conclusion appears in a premise, and the fact table holds a row of
        /// the conclusion's predicate with the opposite sign, the same arity
        /// and the conclusion's leading fixed names. When it fails, no
        /// assignment's negated conclusion is a fact row. The rows are the
        /// candidates of the conclusion with the opposite sign while no
        /// variable is bound (`JoinRowTable::candidates`): its fixed names up
        /// to its first variable narrow them.
        ///
        /// @param rule    The conjecture (`ceReadJoinRule`).
        /// @param unbound The conjecture's variables, none bound (every
        ///                conclusion variable's entry is 0, asserted);
        ///                `judge` passes its bindings before the join.
        /// @return False when no assignment can refute the conjecture.
        bool refutable(const CeJoinRule& rule, const NameId* unbound) const {
            for (int32_t a = 0; a < rule.head.arity; ++a) {
                const int32_t variable = rule.head.variable[a];
                if (variable < 0) continue;
                assert(unbound[variable] == 0 && "CeFactJoin::refutable: a conclusion variable is bound");
                bool inPremise = false;
                for (int32_t k = 0; k < rule.premiseCount && !inPremise; ++k)
                    for (int32_t b = 0; b < rule.premises[k].arity && !inPremise; ++b)
                        inPremise = rule.premises[k].variable[b] == variable;
                if (!inPremise) return false;
            }
            JoinAtom opposite = rule.head;
            opposite.negation = 1 - opposite.negation;
            const std::pair<int32_t, int32_t> range = table.candidates(opposite, unbound);
            return range.first < range.second;
        }
    };
}
