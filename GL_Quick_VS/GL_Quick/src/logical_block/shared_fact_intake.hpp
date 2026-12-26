/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "../mail_log.hpp"
#include "../inference/join_firing.hpp"
#include "shared_fact_store.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>

namespace gl {

    class Canonicalizer;
    namespace tests { struct SharedFactIntakeFixture; }

    /// @brief Phase 1 of a block below the incubator's anchor block in a
    ///        batch with shared anchor facts: decide which anchor facts the
    ///        block needs and deliver exactly those into its mail inbox.
    ///
    /// @details
    /// The anchor's facts are not mailed (`SharedFactStore`). A block needs
    /// a fact as a row of its own in four cases, and takes it in only then:
    /// 1. the fact is the negation of a statement the block knows (the
    ///    block's contradiction is read from two rows of its registry);
    /// 2. the fact is one of the block's goals;
    /// 3. a rule the block reads has a complete binding that holds the fact
    ///    and, for a rule that is not the block's own, one of the block's
    ///    local rows (the join's novelty conditions fire no other binding in
    ///    a block: a binding of anchor facts alone is the anchor's firing);
    /// 4. the fact matches the complementary refuter of a leaf of an active
    ///    on-demand OR source in `body.orImplications` (exact text, mirrored
    ///    negated equality, or canonical match under the block's classes).
    /// A taken fact arrives like a mailed statement: its detached blob is
    /// decoded into the block's inbox (`MailLog::readBlobInto`) and the
    /// ordinary absorb registers it, canonical under the block's classes,
    /// with its history. Phase 2 then joins the block's own rows as before.
    ///
    /// The search for case 3 is a join over the block's rows chained with the
    /// store's rows, in the shared name space (`joinDescend` over a chain).
    /// A block whose classes rewrite a name reads every fact that names it in
    /// canonical form (a third table of rewritten rows) and none in its
    /// stated form, as its registry would hold it.
    ///
    /// Reads the block and the frozen store, writes the block's inbox and its
    /// `sharedFactsSeen`; scratch rides the worker's gen-scratch arena and is
    /// reclaimed at the end of the call.
    class SharedFactIntake {
        friend struct tests::SharedFactIntakeFixture;
    public:
        /// @brief Bind the intake to the batch's parameters, canonicalizer
        ///        and mail log.
        ///
        /// @param parameters    The prover parameters (the iteration cap of
        ///                      the rows).
        /// @param canonicalizer The door's representative rule, read for the
        ///                      block's classes.
        /// @param mailLog       The batch's mail log, which holds the facts'
        ///                      blobs.
        SharedFactIntake(const ProverParameters& parameters, const Canonicalizer& canonicalizer,
                         MailLog& mailLog);

        /// @brief Deliver the anchor facts one block needs into its inbox.
        ///
        /// @details
        /// Called in phase 1 after the mail pull and before the absorb, under
        /// the block's worker claim. Marks the facts of the three cases,
        /// leaves out every fact the block already knows (by its text, or by
        /// its canonical row among the block's rows) and decodes the blob of
        /// each remaining one into `body.mailIn`. Sets
        /// `body.sharedFactsSeen` to the store's fact count.
        ///
        /// A block that is as its last intake saw it (@p unchanged: its last
        /// burst changed nothing and it pulled no mail) with no newer facts or
        /// store rules short-circuits with zero deliveries.
        ///
        /// @param body      The block (`readsSharedFacts`, asserted).
        /// @param coreId    The worker's scratch slot.
        /// @param unchanged Whether the block is as its last intake saw it.
        /// @return How many facts were delivered.
        /// @invariant The store is not written during the call (parallel
        ///            phase); only this block's inbox is.
        /// @see SharedFactStore, joinDescend.
        int32_t run(Memory& body, unsigned coreId, bool unchanged = false);

    private:
        /// @brief Pack a signed predicate identifier and negation flag in primary table order.
        ///
        /// @details Preserves `JoinRowTable::rowLess` primary key ordering for binary search
        ///          over sorted `(predicate, negation)` pairs.
        ///
        /// @param predicateId Predicate identifier (positive shared identifier or negative block identifier).
        /// @param negation    Negation flag (zero for positive, non-zero for negated).
        /// @return Monotonic packed key matching `JoinRowTable::rowLess` primary ordering.
        /// @invariant Pure; allocates and mints nothing.
        static GL_FORCEINLINE int64_t packPredNegKey(NameId predicateId, int32_t negation) {
            return static_cast<int64_t>(predicateId) * 2 + (negation != 0 ? 1 : 0);
        }

        /// @brief Decode either a shared mail-interner identifier or a negated block-local identifier.
        ///
        /// @details Positive identifiers index @p sharedNames; negative identifiers index
        ///          @p blockNames at `-encodedId`. Zero is invalid by contract.
        ///
        /// @param encodedId   Non-zero encoded identifier (negative for block-local, positive for shared).
        /// @param sharedNames Process-wide mail interner string table.
        /// @param blockNames  Owning logic block name map.
        /// @return Borrowed span naming @p encodedId.
        /// @invariant Asserts `encodedId != 0`; allocates and mints nothing.
        static GL_FORCEINLINE StrSpan decodeSharedOrBlockName(NameId encodedId,
                const ColdStringTable& sharedNames, const NameMap& blockNames) {
            assert(encodedId != 0 && "SharedFactIntake::decodeSharedOrBlockName: encodedId must be non-zero");
            return encodedId < 0 ? blockNames.decodeView(-encodedId) : sharedNames.view(encodedId);
        }

        /// @brief Format `!(=[leftArg,rightArg])` onto a caller-framed scratch arena.
        ///
        /// @details Allocates exactly `4 + leftArg.len + 1 + rightArg.len + 2` bytes on @p arena
        ///          and writes the negated equality text verbatim. The caller owns arena rewinding.
        ///
        /// @param arena    General-tier scratch arena receiving the formatted bytes.
        /// @param leftArg  Non-empty left-hand argument span.
        /// @param rightArg Non-empty right-hand argument span.
        /// @return Span covering the formatted negated equality text on @p arena.
        /// @invariant Asserts both argument spans are non-empty and exact fill length matches; zero heap.
        static GL_FORCEINLINE StrSpan formatNegatedEqualityScratch(ScratchArena& arena,
                StrSpan leftArg, StrSpan rightArg) {
            assert(leftArg.len > 0 && rightArg.len > 0
                && "SharedFactIntake::formatNegatedEqualityScratch: arguments must be non-empty");
            const int32_t formattedLength = 4 + leftArg.len + 1 + rightArg.len + 2;
            char* buffer = arena.resolve(arena.alloc(formattedLength, 1));
            int32_t writeIndex = 0;
            buffer[writeIndex++] = '!';
            buffer[writeIndex++] = '(';
            buffer[writeIndex++] = '=';
            buffer[writeIndex++] = '[';
            std::memcpy(buffer + writeIndex, leftArg.ptr, static_cast<std::size_t>(leftArg.len));
            writeIndex += leftArg.len;
            buffer[writeIndex++] = ',';
            std::memcpy(buffer + writeIndex, rightArg.ptr, static_cast<std::size_t>(rightArg.len));
            writeIndex += rightArg.len;
            buffer[writeIndex++] = ']';
            buffer[writeIndex++] = ')';
            assert(writeIndex == formattedLength
                && "SharedFactIntake::formatNegatedEqualityScratch: formatted length mismatch");
            return StrSpan(buffer, formattedLength);
        }

        /// @brief Look up the logical negation of @p statementText without mutating persistent tables.
        ///
        /// @details Strips a leading `'!'` directly when present. Otherwise prepends `'!'` in an
        ///          uninitialized 256-byte stack buffer for short statements, or on @p arena (rewound
        ///          immediately after lookup) for longer statements, then invokes @p lookupFn.
        ///
        /// @tparam LookupFn Callable accepting `StrSpan` and returning the lookup result by value.
        /// @param statementText Non-empty statement text whose complement is probed.
        /// @param arena         Scratch arena used only when `statementText.len + 1 > 256`.
        /// @param lookupFn      Probe callback receiving the negated text span.
        /// @return Result returned by @p lookupFn.
        /// @invariant Asserts `statementText.len > 0`; restores @p arena cursor on long statements; zero heap.
        template <typename LookupFn>
        static GL_FORCEINLINE auto lookupComplementText(StrSpan statementText, ScratchArena& arena,
                LookupFn&& lookupFn) {
            assert(statementText.len > 0
                && "SharedFactIntake::lookupComplementText: statement text must be non-empty");
            if (statementText.ptr[0] == '!') {
                return lookupFn(StrSpan(statementText.ptr + 1, statementText.len - 1));
            }
            const int32_t negatedLength = statementText.len + 1;
            if (negatedLength <= 256) {
                char stackBuffer[256];
                stackBuffer[0] = '!';
                std::memcpy(stackBuffer + 1, statementText.ptr, static_cast<std::size_t>(statementText.len));
                return lookupFn(StrSpan(stackBuffer, negatedLength));
            }
            const ArenaOffset textMark = arena.cursor();
            char* buffer = arena.resolve(arena.alloc(negatedLength, 1));
            buffer[0] = '!';
            std::memcpy(buffer + 1, statementText.ptr, static_cast<std::size_t>(statementText.len));
            const auto lookupResult = lookupFn(StrSpan(buffer, negatedLength));
            arena.popTo(textMark);
            return lookupResult;
        }

        /// @brief Check whether @p statementText is known at the `main` scope of @p body.
        ///
        /// @details Performs a non-minting `nameMap` lookup and checks `intKnownStatements`
        ///          at `NameMap::MAIN_ID`.
        ///
        /// @param body          Owning logic block inspected.
        /// @param statementText Statement text to probe.
        /// @return True when @p statementText is minted and known at `main`.
        /// @invariant Pure read; allocates and mints nothing.
        static GL_FORCEINLINE bool knownStatementAtMain(const Memory& body, StrSpan statementText) {
            const NameId knownIdentifier = body.nameMap.lookup(statementText);
            return knownIdentifier != 0
                && body.intKnownStatements.find(StatementKey{ knownIdentifier, NameMap::MAIN_ID }) != nullptr;
        }

        /// @brief Check whether @p scopeId lies at or below a frozen OR branch of @p body.
        ///
        /// @details Fast-returns `false` when `body.frozenOrBranches` is empty; otherwise walks
        ///          `body.nameMap.parentOf` upward from @p scopeId checking `frozenOrBranches`.
        ///
        /// @param body    Reader block whose frozen OR branches are checked.
        /// @param scopeId Scope identifier to inspect (`0` returns `false`).
        /// @return True when @p scopeId or any ancestor scope is frozen.
        /// @invariant Pure read; allocates and mints nothing.
        static GL_FORCEINLINE bool isScopeFrozenInBlock(const Memory& body, NameId scopeId) {
            if (body.frozenOrBranches.empty()) return false;
            for (NameId cursor = scopeId; cursor != 0; cursor = body.nameMap.parentOf(cursor)) {
                if (body.frozenOrBranches.lookup(cursor) != 0) return true;
            }
            return false;
        }

        /// @brief Test whether OR-implication source @p sourceIndex is active, not ignored, and not frozen.
        ///
        /// @details Reads source metadata at one-based index @p sourceIndex, skips inactive sources,
        ///          Phase-3-ignored scopes, and scopes at or below a frozen OR branch
        ///          (`isScopeFrozenInBlock`), and populates @p outSource only when live.
        ///
        /// @param body        Reader block owning `orImplications`.
        /// @param sourceIndex One-based source index within `body.orImplications.sources`.
        /// @param outSource   Output metadata populated when the function returns `true`.
        /// @return True when source @p sourceIndex is active and live; false otherwise.
        /// @invariant Asserts @p sourceIndex is within `[1, sources.count()]`; allocates and mints nothing.
        static GL_FORCEINLINE bool isLiveActiveOrSource(const Memory& body, int32_t sourceIndex,
                OrImplicationSource& outSource) {
            assert(sourceIndex >= 1 && sourceIndex <= body.orImplications.sources.count()
                && "SharedFactIntake::isLiveActiveOrSource: source index out of bounds");
            const OrImplicationSource candidateSource = body.orImplications.sources.valueAt(sourceIndex);
            if ((candidateSource.flags & OrImplications::Active) == 0) return false;
            const NameId sourceScope = static_cast<NameId>(uint64_t(body.orImplications.sources.keyAt(sourceIndex)));
            if (body.phase3IgnoresScope(sourceScope) || isScopeFrozenInBlock(body, sourceScope)) return false;
            outSource = candidateSource;
            return true;
        }

        /// @brief Deduplicate consecutive packed `(predicate, negation)` keys from sorted @p rows.
        ///
        /// @details Iterates @p rows in order and appends `packPredNegKey(row.nameId, row.negation)`
        ///          into @p outKeys whenever it differs from the previous emitted key.
        ///
        /// @param rows     Sorted row array (may be null when @p rowCount is zero).
        /// @param rowCount Non-negative number of rows to inspect.
        /// @param outKeys  Destination array holding at least @p rowCount packed keys.
        /// @return Number of unique consecutive keys written to @p outKeys.
        /// @invariant Asserts valid count and non-null pointers when `rowCount > 0`; zero heap.
        static GL_FORCEINLINE int32_t collectUniquePredNegKeys(const JoinRow* rows, int32_t rowCount,
                int64_t* outKeys) {
            assert(rowCount >= 0 && (rowCount == 0 || (rows != nullptr && outKeys != nullptr))
                && "SharedFactIntake::collectUniquePredNegKeys: invalid row slice");
            int32_t uniqueCount = 0;
            for (int32_t rowIndex = 0; rowIndex < rowCount; ++rowIndex) {
                const int64_t packedKey = packPredNegKey(rows[rowIndex].nameId, rows[rowIndex].negation);
                if (uniqueCount == 0 || outKeys[uniqueCount - 1] != packedKey) {
                    outKeys[uniqueCount++] = packedKey;
                }
            }
            return uniqueCount;
        }

        /// @brief Translate every fixed argument slot of @p atom into the shared intake name space.
        ///
        /// @details For each position where `atom.variable[position] < 0`, translates non-zero
        ///          `atom.fixedId[position]` via @p translateName; maps zero or `kNoName` to
        ///          `SharedFactStore::kNoName` and returns `false` immediately.
        ///
        /// @tparam TranslateFn Callable mapping `NameId` to `NameId` (`SharedFactStore::kNoName` when unmapped).
        /// @param atom          Join atom updated in place.
        /// @param translateName Name-space translator for fixed argument identifiers.
        /// @return True when every fixed argument mapped to a valid identifier; false otherwise.
        /// @invariant Asserts atom arity is within `[0, ExecutionParameters::MAX_ARITY]`; zero heap.
        template <typename TranslateFn>
        static GL_FORCEINLINE bool translateAtomFixedArgs(JoinAtom& atom, TranslateFn&& translateName) {
            assert(atom.arity >= 0 && atom.arity <= ExecutionParameters::MAX_ARITY
                && "SharedFactIntake::translateAtomFixedArgs: atom arity out of bounds");
            for (int32_t argIndex = 0; argIndex < atom.arity; ++argIndex) {
                if (atom.variable[argIndex] < 0) {
                    const NameId translatedId = atom.fixedId[argIndex] != 0
                        ? translateName(atom.fixedId[argIndex])
                        : SharedFactStore::kNoName;
                    atom.fixedId[argIndex] = translatedId;
                    if (translatedId == SharedFactStore::kNoName) return false;
                }
            }
            return true;
        }

        /// @brief Resolve the active non-shadow theorem-store block read by @p body.
        ///
        /// @details Queries `body.theoremStore->cumulativeSide(body)` when a theorem store is
        ///          attached and returns the underlying store block only when the cumulative side
        ///          is active and not in shadow mode. Asserts the store block exists and reads
        ///          `JoinRuleStore::kPoolAll`.
        ///
        /// @param body Reader logic block whose theorem-store attachment is inspected.
        /// @return Resident theorem-store block pointer, or `nullptr` when inactive or shadowed.
        /// @invariant Asserts active non-shadow sides resolve to a non-null `kPoolAll` store block.
        static const Memory* resolveActiveStoreBlock(const Memory& body);

        /// @brief Format a flat atom row in the shared name space onto @p arena.
        ///
        /// @details Produces `(name[a1,...,an])` (with leading `'!'` when negated). Positive
        ///          identifiers resolve from @p sharedNames; negative identifiers resolve from
        ///          @p names at `-id`.
        ///
        /// @param row         Flat atom row (arity at least 1).
        /// @param sharedNames Mail string table for shared identifiers.
        /// @param names       Owning block name map for block-local identifiers.
        /// @param arena       Scratch arena receiving the formatted text.
        /// @return Formatted span residing on @p arena.
        /// @invariant Asserts formatted output fits the allocated buffer; zero heap.
        static StrSpan rowText(const JoinRow& row, const ColdStringTable& sharedNames,
                               const NameMap& names, ScratchArena& arena);

        /// @brief Probe @p store for a complementary OR-leaf refuter or its mirrored negated equality.
        ///
        /// @details Checks exact text lookup first, then formats and probes `!(=[b,a])` on
        ///          @p genArena (rewound) when @p complement is `!(=[a,b])` with distinct sides.
        ///
        /// @param store      Frozen shared fact store.
        /// @param complement Complementary refuter statement text.
        /// @param genArena   Worker general-tier scratch arena for mirrored negated equalities.
        /// @return Matching fact index, or `-1` when absent.
        /// @invariant Restores @p genArena cursor on mirrored lookup; zero heap.
        static int32_t lookupOrComplementFact(const SharedFactStore& store,
                                              const StrSpan& complement, ScratchArena& genArena);

        const ProverParameters& parameters;
        const Canonicalizer& canonicalizer;
        MailLog& mailLog;
    };

} // namespace gl
