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
        static constexpr int32_t kMaxExPremises = 4;
        static constexpr int32_t kMaxVariables = (kMaxPremises + kMaxExPremises + 1) * ExecutionParameters::MAX_ARITY;
        JoinAtom premises[kMaxPremises];
        int32_t premiseCount{ 0 };
        JoinAtom exPremises[kMaxExPremises];
        int32_t exPremiseCount{ 0 };
        JoinAtom head;
        int32_t variableCount{ 0 };
        int32_t exVariableStart{ 0 };
        bool hasUnboundOuterHeadVar{ false };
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

    /// @brief Inner `joinDescend` visitor evaluating existential domain tuples
    ///        for one outer firing of a conjecture with an existential head.
    ///
    /// @details
    /// Given a conjecture conclusion `!(>[v_1](D_1)...(>[v_r](D_r) L))` (which
    /// asserts that some domain tuple `(v_1..v_r)` satisfies `D_1..D_r` and
    /// `head`, where `head` is `!L`), every complete binding over
    /// `exPremises` marks `sawDomain = true`. If `head` holds in `table`, the
    /// existential is witnessed (`sawPositive = true`, stop early). Otherwise,
    /// its explicit negation must hold (`table.holds(!head)`); if absent, the
    /// domain tuple is unknown (`allNegated = false`, stop early).
    ///
    /// @see CeJoinVisitor, CeFactJoin::judge.
    struct CeExistentialInnerVisitor {
        /// The pass's fact rows.
        const JoinRowTable& table;
        /// Positive existential goal atom (`!L` for inner literal `L`).
        const JoinAtom& head;
        /// True once at least one domain tuple matched `exPremises`.
        bool sawDomain{ false };
        /// True if any matching domain tuple witnessed `head`.
        bool sawPositive{ false };
        /// True while every matching domain tuple carried explicit `!head`.
        bool allNegated{ true };

        /// @brief Accept every fitting domain row in the inner existential join.
        ///
        /// @details
        /// The existential join tests every domain tuple matching `exPremises`
        /// over the shared fact table.
        ///
        /// @param premise The inner premise index (unused).
        /// @param row     The candidate row index (unused).
        /// @param depth   The recursion depth (unused).
        /// @return True.
        bool accept(int32_t premise, int32_t row, int32_t depth) const {
            (void)premise;
            (void)row;
            (void)depth;
            return true;
        }

        /// @brief Check one matching domain tuple for witness or explicit negation.
        ///
        /// @details
        /// Marks `sawDomain`, stops early on positive `head` (`sawPositive = true`),
        /// and stops early on missing explicit `!head` (`allNegated = false`).
        ///
        /// @param binding Variable bindings covering outer and existential variables.
        /// @param rowOf   Matched row indices for `exPremises` (unused).
        /// @return True to continue scanning domain tuples; false once decided.
        bool complete(const NameId* binding, const int32_t* rowOf) {
            (void)rowOf;
            sawDomain = true;
            const JoinRow witness = joinAtomRow(head, binding);
            if (table.holds(witness)) {
                sawPositive = true;
                return false;
            }
            JoinRow opposite = witness;
            opposite.negation = 1 - opposite.negation;
            if (!table.holds(opposite)) {
                allNegated = false;
                return false;
            }
            return true;
        }
    };

    /// @brief The visitor of `joinDescend` with which the fact join judges
    ///        one conjecture.
    ///
    /// @details
    /// `CeFactJoin::judge` binds the conjecture's premises over the fact
    /// rows with the shared join core: every row that fits a premise may
    /// stand there (`accept`), and each complete binding is one firing
    /// (`complete`). For a flat head (`exPremiseCount == 0`), a firing refutes
    /// the conjecture when the table holds the conclusion under the binding with
    /// the opposite sign. For a nested existential head (`exPremiseCount > 0`),
    /// it runs an inner `joinDescend` over `exPremises` and refutes the
    /// conjecture when at least one domain tuple matches, none witnesses `head`,
    /// and every matching tuple carries explicit `!head`. The walk stops at the
    /// first refutation, and at the first firing when `firstFiringEnds` is set.
    ///
    /// One visitor judges one conjecture on one thread. It reads the table
    /// and the conclusion and writes only its own verdict.
    struct CeJoinVisitor {
        /// The pass's fact rows.
        const JoinRowTable& table;
        /// The conjecture's conclusion (or positive existential goal atom).
        const JoinAtom& head;
        /// True when the walk ends at the first firing.
        bool firstFiringEnds;
        /// The firings counted so far and whether one refuted the conjecture.
        CeJoinVerdict verdict;
        /// Optional existential domain premises (`nullptr` for flat heads).
        const JoinAtom* exPremises{ nullptr };
        /// Number of existential domain premises (`0` for flat heads).
        int32_t exPremiseCount{ 0 };
        /// Total bound variables (`<= CeJoinRule::kMaxVariables`).
        int32_t variableCount{ 0 };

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
        /// Counts the firing. Stops at the first firing if `firstFiringEnds` is
        /// set. For existential heads (`exPremiseCount > 0`), joins
        /// `exPremises` via `CeExistentialInnerVisitor`; for flat heads, asks
        /// whether `table` holds `!head` under @p binding.
        ///
        /// @param binding The variables' values; every outer premise is matched.
        /// @param rowOf   Per premise, the index of its row (not read).
        /// @return False when the walk ends, because the conjecture is
        ///         refuted or because the first firing ends the walk; true
        ///         otherwise.
        bool complete(const NameId* binding, const int32_t* rowOf) {
            (void)rowOf;
            ++verdict.firings;
            if (firstFiringEnds) return false;
            if (exPremiseCount > 0) {
                NameId exBinding[CeJoinRule::kMaxVariables];
                for (int32_t v = 0; v < variableCount; ++v) exBinding[v] = binding[v];
                bool exMatched[CeJoinRule::kMaxExPremises];
                for (int32_t k = 0; k < exPremiseCount; ++k) exMatched[k] = false;
                int32_t exRowOf[CeJoinRule::kMaxExPremises];
                CeExistentialInnerVisitor inner{ table, head };
                joinDescend(table, exPremises, exPremiseCount, 0, exMatched, exBinding, exRowOf, inner);
                if (inner.sawDomain && !inner.sawPositive && inner.allNegated)
                    verdict.refuted = true;
                return !verdict.refuted;
            }
            JoinRow opposite = joinAtomRow(head, binding);
            opposite.negation = 1 - opposite.negation;
            if (table.holds(opposite)) verdict.refuted = true;
            return !verdict.refuted;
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

    /// @brief Parse comma-separated bound variable spans from a `(>[...]` binder
    ///        and advance past `]`.
    ///
    /// @details
    /// Reads every non-empty token between `position + 3` (`[`) and `]` up to
    /// @p end, appending spans into @p bound and returning false if `[` lacks a
    /// matching `]` before @p end or if @p boundCount would exceed `kMaxVariables`.
    ///
    /// @param text       Source character buffer.
    /// @param end        Exclusive upper bound within @p text.
    /// @param position   Current index at `(>[`; updated to index past `]`.
    /// @param bound      Array receiving bound variable spans.
    /// @param boundCount Current number of spans in @p bound; updated in place.
    /// @return True on valid binder syntax within capacity; false otherwise.
    inline bool ceReadBoundVariables(
        const char* text,
        int32_t end,
        int32_t& position,
        StrSpan* bound,
        int32_t& boundCount)
    {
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
        return true;
    }

    /// @brief Parse a single atom span `(name[args])` or `!(name[args])` into a
    ///        `JoinAtom` for `ceReadJoinRule`.
    ///
    /// @details
    /// Rejects compound expressions containing inner `(`. Resolves each argument
    /// first against outer variables (`bound[0..outerBoundCount-1]`), then if
    /// @p allowExBound against existential variables (`bound[outerBoundCount..boundCount-1]`),
    /// and finally against the anchor slots. When an outer variable has not yet
    /// been numbered during outer-premise parsing, @p missingOuterVar is set if
    /// we are inside an existential conclusion so `refutable` skips refutation.
    ///
    /// @param expression      Balanced atom span.
    /// @param names           Fact-table string table for predicate/fixed-id lookup.
    /// @param bound           Bound variable spans (outer first, then existential).
    /// @param outerBoundCount Number of outer variable spans in @p bound.
    /// @param boundCount      Total bound variable spans in @p bound.
    /// @param anchorArguments Anchor slot argument spans.
    /// @param anchorSlots     Number of anchor slots (`1..8`).
    /// @param numbered        Variable spans already assigned rule indices.
    /// @param numberedCount   Count of assigned variables; updated in place.
    /// @param allowExBound    Whether existential variables may appear in this atom.
    /// @param freezeOuterVars If true, unnumbered outer variables flag @p missingOuterVar
    ///                        instead of stealing existential variable slots.
    /// @param atom            Output `JoinAtom`.
    /// @param missingOuterVar Set true if an outer variable unrepresented in outer
    ///                        premises appears under @p freezeOuterVars.
    /// @return True when @p expression is a valid atom over known variables/slots.
    inline bool ceParseJoinAtom(
        const StrSpan& expression,
        const ColdStringTable& names,
        const StrSpan* bound,
        int32_t outerBoundCount,
        int32_t boundCount,
        const StrSpan* anchorArguments,
        int32_t anchorSlots,
        StrSpan* numbered,
        int32_t& numberedCount,
        bool allowExBound,
        bool freezeOuterVars,
        JoinAtom& atom,
        bool& missingOuterVar)
    {
        static const char* const kAnchorFactNames[8] = { "N", "i0", "s", "+", "*", "i1", "i2", "id" };
        static const int32_t kAnchorFactNameLength[8] = { 1, 2, 1, 1, 1, 2, 2, 2 };
        atom = JoinAtom{};
        const int32_t open = expression.ptr[0] == '!' ? 1 : 0;
        atom.negation = open;
        for (int32_t k = open + 1; k < expression.len; ++k)
            if (expression.ptr[k] == '(') return false;
        const StrSpan name = extractExpressionSpan(expression);
        if (name.len <= 0) return false;
        atom.nameId = names.lookup(name);
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        atom.arity = getArgsSpans(expression, arguments, ExecutionParameters::MAX_ARITY);
        const int32_t varLimit = allowExBound ? boundCount : outerBoundCount;
        for (int32_t a = 0; a < atom.arity; ++a) {
            int32_t variable = 0;
            while (variable < varLimit && !equalSpans(bound[variable], arguments[a])) ++variable;
            if (variable < varLimit) {
                int32_t number = 0;
                while (number < numberedCount && !equalSpans(numbered[number], arguments[a])) ++number;
                if (number == numberedCount) {
                    if (variable < outerBoundCount && freezeOuterVars) {
                        missingOuterVar = true;
                        atom.variable[a] = -1;
                        atom.fixedId[a] = 0;
                        continue;
                    }
                    if (numberedCount == CeJoinRule::kMaxVariables) return false;
                    numbered[numberedCount++] = arguments[a];
                }
                atom.variable[a] = number;
                continue;
            }
            int32_t slot = 0;
            while (slot < anchorSlots && !equalSpans(anchorArguments[slot], arguments[a])) ++slot;
            if (slot == anchorSlots) return false;
            atom.variable[a] = -1;
            atom.fixedId[a] = names.lookup(StrSpan(kAnchorFactNames[slot], kAnchorFactNameLength[slot]));
        }
        return true;
    }

    /// @brief Read a conjecture that is a chain of atoms (plus an optional
    ///        nested existential conclusion) as the fact join takes it.
    ///
    /// @details
    /// The conjecture is `(>[slots](Anchor[slots])BODY)`, where BODY is a
    /// premise chain ending either in a flat atom conclusion or in a multi-binder
    /// nested existential `!(>[v_1](D_1)...(>[v_r](D_r) L))` (`2 <= r <= kMaxExPremises`,
    /// where `D_1..D_r` and `L` are atoms; single-binder existentials resolve via
    /// `StructuralCompiler::tryResolveExistenceHeadForCe` or remain held out). For
    /// a multi-binder existential conclusion, the positive goal atom `rule.head`
    /// is `!L` (flipping `L`'s negation). Names are looked up in @p names without
    /// minting, so workers read conjectures concurrently.
    ///
    /// Allocates nothing: spans into @p conjecture and stack arrays.
    ///
    /// @param conjecture The conjecture's text.
    /// @param names The fact rows' name table (`CeFactJoin::names`).
    /// @param rule Receives premises, optional existential premises, conclusion,
    ///             and variable counts.
    /// @return True when the conjecture was read; false if unsupported syntax or
    ///         bounds exceeded (kept unjudged by `Prover::runCeFactJoinRound`).
    /// @see CeFactJoin::judge, Prover::filterConjecturesWithCE.
    inline bool ceReadJoinRule(const StrSpan& conjecture, const ColdStringTable& names, CeJoinRule& rule) {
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

        // Outer premises and final head expression (flat atom or `!(>[...]...)`).
        StrSpan atoms[CeJoinRule::kMaxPremises + 1];
        int32_t atomCount = 0;
        StrSpan bound[CeJoinRule::kMaxVariables];
        int32_t boundCount = 0;
        int32_t end = length - 1;
        if (end < position || text[end] != ')') return false;
        while (position + 2 < end && text[position] == '(' && text[position + 1] == '>'
               && text[position + 2] == '[') {
            if (!ceReadBoundVariables(text, end, position, bound, boundCount)) return false;
            const int32_t premiseLength = ceBalancedExpressionLength(conjecture, position);
            if (premiseLength == 0 || atomCount == CeJoinRule::kMaxPremises) return false;
            atoms[atomCount++] = StrSpan(text + position, premiseLength);
            position += premiseLength;
            --end;
            if (end < position || text[end] != ')') return false;
        }
        if (ceBalancedExpressionLength(conjecture, position) != end - position) return false;
        const StrSpan finalSpan(text + position, end - position);
        const int32_t outerBoundCount = boundCount;

        StrSpan numbered[CeJoinRule::kMaxVariables];   // variables by first appearance
        int32_t numberedCount = 0;
        bool dummyMissing = false;
        rule.premiseCount = atomCount;
        rule.exPremiseCount = 0;
        rule.hasUnboundOuterHeadVar = false;
        for (int32_t n = 0; n < atomCount; ++n) {
            if (!ceParseJoinAtom(atoms[n], names, bound, outerBoundCount, boundCount,
                                 anchorArguments, anchorSlots, numbered, numberedCount,
                                 false, false, rule.premises[n], dummyMissing))
                return false;
        }
        rule.exVariableStart = numberedCount;

        const bool isNestedEx = finalSpan.len >= 4 && finalSpan.ptr[0] == '!'
            && finalSpan.ptr[1] == '(' && finalSpan.ptr[2] == '>'
            && finalSpan.ptr[3] == '[';
        if (!isNestedEx) {
            if (!ceParseJoinAtom(finalSpan, names, bound, outerBoundCount, boundCount,
                                 anchorArguments, anchorSlots, numbered, numberedCount,
                                 false, false, rule.head, dummyMissing))
                return false;
            rule.variableCount = numberedCount;
            return true;
        }

        // Unwrap `!(>[v_1](D_1)...(>[v_r](D_r) L))` inside outer `!`.
        const char* const exText = finalSpan.ptr;
        int32_t exPos = 1;
        int32_t exEnd = finalSpan.len;
        StrSpan exAtoms[CeJoinRule::kMaxExPremises];
        int32_t exCount = 0;
        while (exPos + 2 < exEnd && exText[exPos] == '(' && exText[exPos + 1] == '>'
               && exText[exPos + 2] == '[') {
            const int32_t prevBoundCount = boundCount;
            if (!ceReadBoundVariables(exText, exEnd, exPos, bound, boundCount)) return false;
            for (int32_t i = prevBoundCount; i < boundCount; ++i)
                for (int32_t j = 0; j < prevBoundCount; ++j)
                    if (equalSpans(bound[i], bound[j])) return false;
            const int32_t dLen = ceBalancedExpressionLength(finalSpan, exPos);
            if (dLen == 0 || exCount == CeJoinRule::kMaxExPremises) return false;
            exAtoms[exCount++] = StrSpan(exText + exPos, dLen);
            exPos += dLen;
            --exEnd;
            if (exEnd < exPos || exText[exEnd] != ')') return false;
        }
        if (exCount < 2 || ceBalancedExpressionLength(finalSpan, exPos) != exEnd - exPos) return false;
        const StrSpan innerHeadSpan(exText + exPos, exEnd - exPos);

        rule.exPremiseCount = exCount;
        for (int32_t k = 0; k < exCount; ++k) {
            if (!ceParseJoinAtom(exAtoms[k], names, bound, outerBoundCount, boundCount,
                                 anchorArguments, anchorSlots, numbered, numberedCount,
                                 true, true, rule.exPremises[k], rule.hasUnboundOuterHeadVar))
                return false;
        }
        if (!ceParseJoinAtom(innerHeadSpan, names, bound, outerBoundCount, boundCount,
                             anchorArguments, anchorSlots, numbered, numberedCount,
                             true, true, rule.head, rule.hasUnboundOuterHeadVar))
            return false;
        // `!(∀ v. D ⇒ L)` asserts `∃ v. D ∧ ¬L`: positive goal atom flips `L`'s sign.
        rule.head.negation = 1 - rule.head.negation;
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
            assert(rule.exPremiseCount >= 0 && rule.exPremiseCount <= CeJoinRule::kMaxExPremises);
            NameId binding[CeJoinRule::kMaxVariables];   // 0: not bound
            for (int32_t v = 0; v < rule.variableCount; ++v) binding[v] = 0;
            bool matched[CeJoinRule::kMaxPremises];
            for (int32_t k = 0; k < rule.premiseCount; ++k) matched[k] = false;
            int32_t rowOf[CeJoinRule::kMaxPremises];
            CeJoinVisitor visitor{
                table,
                rule.head,
                !refutable(rule, binding),
                CeJoinVerdict{},
                rule.exPremiseCount > 0 ? rule.exPremises : nullptr,
                rule.exPremiseCount,
                rule.variableCount
            };
            joinDescend(table, rule.premises, rule.premiseCount, 0, matched, binding, rowOf, visitor);
            return visitor.verdict;
        }

        /// @brief Whether some assignment could refute a conjecture.
        ///
        /// @details
        /// A necessary condition, read without a join: every variable of the
        /// conclusion appears in a premise (outer premise for outer variables,
        /// existential domain premise for existential variables), and the fact
        /// table holds a row of `rule.head` with the opposite sign, the same
        /// arity and its leading fixed names.
        ///
        /// @param rule    The conjecture (`ceReadJoinRule`).
        /// @param unbound The conjecture's variables, none bound (every
        ///                conclusion variable's entry is 0, asserted);
        ///                `judge` passes its bindings before the join.
        /// @return False when no assignment can refute the conjecture.
        bool refutable(const CeJoinRule& rule, const NameId* unbound) const {
            if (rule.hasUnboundOuterHeadVar) return false;
            const auto inOuterPremises = [&rule](int32_t variable) {
                for (int32_t k = 0; k < rule.premiseCount; ++k)
                    for (int32_t b = 0; b < rule.premises[k].arity; ++b)
                        if (rule.premises[k].variable[b] == variable) return true;
                return false;
            };
            const auto inExPremises = [&rule](int32_t variable) {
                for (int32_t k = 0; k < rule.exPremiseCount; ++k)
                    for (int32_t b = 0; b < rule.exPremises[k].arity; ++b)
                        if (rule.exPremises[k].variable[b] == variable) return true;
                return false;
            };
            for (int32_t a = 0; a < rule.head.arity; ++a) {
                const int32_t variable = rule.head.variable[a];
                if (variable < 0) continue;
                assert(unbound[variable] == 0 && "CeFactJoin::refutable: a conclusion variable is bound");
                if (variable < rule.exVariableStart) {
                    if (!inOuterPremises(variable)) return false;
                } else {
                    if (!inExPremises(variable)) return false;
                }
            }
            JoinAtom opposite = rule.head;
            opposite.negation = 1 - opposite.negation;
            const std::pair<int32_t, int32_t> range = table.candidates(opposite, unbound);
            return range.first < range.second;
        }
    };
}
