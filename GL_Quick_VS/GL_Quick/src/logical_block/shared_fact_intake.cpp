/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "shared_fact_intake.hpp"

#include "canonicalizer.hpp"
#include "theorem_store.hpp"
#include "../infra/rt_tracker.hpp"

#include <algorithm>
#include <cstring>

namespace gl {

namespace {

    /// @brief An array of @p count cells on a scratch arena.
    ///
    /// @tparam T The trivially copyable cell type.
    /// @param arena The scratch arena.
    /// @param count How many cells (one more is reserved, so 0 is legal).
    /// @return The first cell; the caller initializes the cells.
    template <class T>
    T* scratchCells(ScratchArena& arena, int32_t count) {
        return reinterpret_cast<T*>(arena.resolve(arena.alloc(
            (count + 1) * static_cast<int32_t>(sizeof(T)), static_cast<int32_t>(alignof(T)))));
    }

    /// @brief One name a block's classes rewrite, in the shared name space.
    struct NameRewrite {
        NameId member;
        NameId representative;
    };

    /// @brief Rewrite the arguments of a row by a block's class rewrites.
    ///
    /// @param row      The row; its arguments are replaced in place.
    /// @param rewrites The rewrites.
    /// @param count    How many rewrites there are.
    /// @return Nothing.
    void canonicalRow(JoinRow& row, const NameRewrite* rewrites, int32_t count) {
        for (int32_t a = 0; a < row.arity; ++a)
            for (int32_t i = 0; i < count; ++i)
                if (row.arg[a] == rewrites[i].member) { row.arg[a] = rewrites[i].representative; break; }
    }

    /// @brief The text of a flat atom row in the shared name space.
    ///
    /// @details
    /// `(name[a1,...,an])`, with a leading `!` for a negated row: the text
    /// the deposit door registers for the statement. A positive id is read
    /// from the mail string table, a negative one is the negative of a name
    /// id of the block.
    ///
    /// @param row         The row (arity at least 1).
    /// @param sharedNames The mail string table.
    /// @param names       The block's name map.
    /// @param arena       Receives the text.
    /// @return The text, on @p arena.
    StrSpan rowText(const JoinRow& row, const ColdStringTable& sharedNames, const NameMap& names,
                    ScratchArena& arena) {
        const auto nameOf = [&](NameId id) -> StrSpan {
            return id < 0 ? names.decodeView(-id) : sharedNames.view(id);
        };
        int32_t length = nameOf(row.nameId).len + row.arity + 4;
        for (int32_t a = 0; a < row.arity; ++a) length += nameOf(row.arg[a]).len;
        char* text = arena.resolve(arena.alloc(length, 1));
        int32_t at = 0;
        const auto put = [&](const StrSpan& part) {
            std::memcpy(text + at, part.ptr, static_cast<std::size_t>(part.len));
            at += part.len;
        };
        if (row.negation != 0) text[at++] = '!';
        text[at++] = '(';
        put(nameOf(row.nameId));
        text[at++] = '[';
        for (int32_t a = 0; a < row.arity; ++a) {
            if (a > 0) text[at++] = ',';
            put(nameOf(row.arg[a]));
        }
        text[at++] = ']';
        text[at++] = ')';
        assert(at <= length && "rowText: the text outgrew its buffer");
        return StrSpan(text, at);
    }

    /// @brief Flag of a row the block's last intake did not read (beside
    ///        `JoinFiring::kRowLocal` in the intake's row flags).
    constexpr uint8_t kRowUnseen = 0x40;

    /// @brief The visitor of the intake's join: marks the facts of every
    ///        complete binding.
    ///
    /// @details
    /// The chain is the block's own rows (indices below `ownCount`), the
    /// store's rows (the next `factCount` indices) and the rewritten rows.
    /// The seed rows are the block's local rows and the rewritten rows: the
    /// canonical form of a fact under the block's classes is a row of the
    /// block's own (I-217). `accept` keeps the premises before the seed
    /// premise off the seed rows, so a binding is found once, at its first
    /// premise on a seed row, and refuses a store row whose fact the block
    /// reads in canonical form (`replaced`): that fact stands in the
    /// rewritten rows. `complete` marks the fact of every premise that is no
    /// own row.
    ///
    /// A search on what the last intake did not read seeds each premise on
    /// the block's unseen rows (`seedFlag` is `kRowUnseen`; the premises
    /// before the seed premise stay off the unseen rows) and then on the
    /// store's newer facts (`seedOnNewFacts`, the facts from `newFactFrom`).
    /// For a rule that is not local (`needLocal`) it counts a binding only
    /// when one of its own rows is a local row: those are the bindings the
    /// whole search finds that hold an unseen row or a newer fact.
    struct IntakeJoin {
        const uint8_t* ownFlags = nullptr;
        int32_t ownCount = 0;
        const JoinRow* factRows = nullptr;
        int32_t factCount = 0;
        const JoinRow* rewrittenRows = nullptr;
        const uint8_t* replaced = nullptr;   ///< per fact: read in canonical form only (nullptr: none)
        uint8_t* wanted = nullptr;
        int32_t premiseCount = 0;
        int32_t seedPremise = -1;
        uint8_t seedFlag = JoinFiring::kRowLocal;   ///< the flag of the seed rows
        bool needLocal = false;                     ///< count only a binding with a local own row
        bool seedOnNewFacts = false;                ///< the seed rows are the store's newer facts
        int32_t newFactFrom = 0;                    ///< the first fact the last intake had not read

        bool accept(int32_t premise, int32_t row, int32_t) const {
            if (row == kJoinReflexiveRow) return true;
            if (row < ownCount)
                return premise > seedPremise || seedOnNewFacts || (ownFlags[row] & seedFlag) == 0;
            if (row < ownCount + factCount) {
                // Seeded on the newer facts: the premises before the seed
                // premise stay off them, so a binding is found once per pass.
                if (seedOnNewFacts && premise < seedPremise
                    && factRows[row - ownCount].source >= newFactFrom) return false;
                return replaced == nullptr || replaced[factRows[row - ownCount].source] == 0;
            }
            return premise > seedPremise;
        }

        bool complete(const NameId*, const int32_t* rowOf) {
            if (needLocal) {
                bool local = false;
                for (int32_t q = 0; q < premiseCount && !local; ++q) {
                    const int32_t row = rowOf[q];
                    local = row != kJoinReflexiveRow && row < ownCount
                        && (ownFlags[row] & JoinFiring::kRowLocal) != 0;
                }
                if (!local) return true;
            }
            for (int32_t q = 0; q < premiseCount; ++q) {
                const int32_t row = rowOf[q];
                if (row == kJoinReflexiveRow || row < ownCount) continue;
                const int32_t fact = row < ownCount + factCount
                    ? factRows[row - ownCount].source
                    : rewrittenRows[row - ownCount - factCount].source;
                wanted[fact] = 1;
            }
            return true;
        }
    };

} // namespace

/// @brief Bind the intake to the batch's parameters, canonicalizer and mail
///        log.
///
/// @details
/// The intake keeps no state of its own between blocks.
///
/// @param parameters    The prover parameters (iteration cap of the rows).
/// @param canonicalizer The door's representative rule, read for the block's
///                      classes.
/// @param mailLog       The batch's mail log, which holds the facts' blobs.
SharedFactIntake::SharedFactIntake(const ProverParameters& parameters,
                                   const Canonicalizer& canonicalizer, MailLog& mailLog)
    : parameters(parameters), canonicalizer(canonicalizer), mailLog(mailLog) {}

/// @brief The intake of a block that is as its last intake saw it: read only
///        the newer facts and the newer store rules.
///
/// @details
/// See the declaration. The class test reads the block's positive equalities
/// at `main` with the door's representative rule. Predicates are compared in
/// the name space of the rule store read (the block's for its own rules, the
/// store block's for the theorem store), one text lookup per run of equal
/// predicates.
///
/// @param body         The block.
/// @param coreId       The worker's scratch slot.
/// @param factsBefore  The store's fact count at the last intake.
/// @param rulesBefore  The theorem store's rule count at the last intake.
/// @param delivered    Receives how many facts were delivered.
/// @return True when the newer facts were handled; false when the whole
///         search has to run (nothing was delivered).
/// @invariant Reads the block and the frozen stores; writes the block's inbox
///            only.
/// @see run.
bool SharedFactIntake::newFactsOnly(Memory& body, unsigned coreId, int32_t factsBefore,
                                    int32_t rulesBefore, int32_t& delivered) {
    RT_SCOPE_HERE("INTAKE_NEW_FACTS");
    delivered = 0;
    SharedFactStore& store = sharedFactStore();
    const int32_t factTotal = store.count();
    const NameMap& names = body.nameMap;
    const ColdStringTable& sharedNames = mailInterner();
    ScratchArena& genArena = genScratchArenas().forSlot(coreId);
    const ArenaOffset mark = genArena.cursor();

    // A block whose classes rewrite a name reads the facts in canonical form.
    const NameId equalityId = names.lookup(StrSpan("=", 1));
    if (equalityId != 0) {
        const int32_t statementCount = body.intEncodedStatements.size();
        for (int32_t i = 0; i < statementCount; ++i) {
            const IntEncodedExpr& s = body.intEncodedStatements[i];
            if (s.nameId != equalityId || s.negation != 0 || s.arity != 2
                || s.validityId != NameMap::MAIN_ID) continue;
            if (body.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) == nullptr) continue;
            for (int32_t a = 0; a < 2; ++a) {
                const NameId representative =
                    canonicalizer.representativeAt(body, s.argFullId[a], NameMap::MAIN_ID, genArena);
                if (representative != 0 && representative != s.argFullId[a]) {
                    genArena.popTo(mark);
                    return false;
                }
            }
        }
    }

    const JoinRuleStore& ownRules = body.joinRules;
    const StoreSide side = body.theoremStore != nullptr ? body.theoremStore->cumulativeSide(body)
                                                        : StoreSide{};
    const Memory* const storeBlock = side.active() && !side.shadow
        ? body.theoremStore->storeBlock(*body.theoremStoreStream) : nullptr;
    assert((storeBlock != nullptr || !side.active() || side.shadow)
        && "SharedFactIntake::newFactsOnly: an active store side has a store block");

    // The newer store rules: one that can bind a row of the block needs the
    // whole search. Meanwhile note whether the store holds a rule of two or
    // more premises at all.
    bool storeJoinsRows = false;
    if (storeBlock != nullptr) {
        const JoinRuleStore& storeRules = storeBlock->joinRules;
        const NameMap& storeNames = storeBlock->nameMap;
        NameId lastStorePredicate = 0;
        NameId lastBlockPredicate = 0;
        for (int32_t i = 0; i < storeRules.rules.size(); ++i) {
            const JoinRuleRecord record = storeRules.rules[i];
            // An owner-only record (`JoinRuleStore::appendOwnerOnly`) is in
            // no pool.
            if (!storeRules.inPool(record, side.pool)) continue;
            assert(record.premiseCount > 0
                && "SharedFactIntake::newFactsOnly: a record in a pool has premises");
            if (record.premiseCount >= 2) {
                storeJoinsRows = true;
                if (i >= rulesBefore) { genArena.popTo(mark); return false; }
                continue;
            }
            if (i < rulesBefore) continue;
            const JoinAtom& atom = storeRules.atoms[record.firstAtom];
            if (atom.nameId != lastStorePredicate) {
                lastStorePredicate = atom.nameId;
                lastBlockPredicate = names.lookup(storeNames.decodeView(atom.nameId));
            }
            if (lastBlockPredicate == 0) continue;
            for (int32_t j = 0; j < body.intLocalEncodedStatements.size(); ++j) {
                const IntEncodedExpr& local = body.intLocalEncodedStatements[j];
                if (local.nameId == lastBlockPredicate && local.negation == atom.negation) {
                    genArena.popTo(mark);
                    return false;
                }
            }
        }
    }

    // Whether a rule the block reads can bind a fact of a predicate, with
    // its negation, together with a row of the block.
    const auto ruleBinds = [&](NameId sharedPredicate, int32_t negation) -> bool {
        const StrSpan text = sharedNames.view(sharedPredicate);
        const NameId blockPredicate = names.lookup(text);
        if (blockPredicate != 0) {
            for (int32_t i = 0; i < ownRules.rules.size(); ++i) {
                const JoinRuleRecord record = ownRules.rules[i];
                if (!ownRules.alive(record)) continue;
                assert(record.premiseCount > 0
                    && "SharedFactIntake::newFactsOnly: a record in a pool has premises");
                const bool local = ownRules.inPool(record, JoinRuleStore::kPoolLocal)
                    || ownRules.inPool(record, JoinRuleStore::kPoolNewLocal);
                if (!local && record.premiseCount < 2) continue;
                for (int32_t p = 0; p < record.premiseCount; ++p) {
                    const JoinAtom& atom = ownRules.atoms[record.firstAtom + p];
                    if (atom.nameId == blockPredicate && atom.negation == negation) return true;
                }
            }
        }
        if (storeJoinsRows) {
            const JoinRuleStore& storeRules = storeBlock->joinRules;
            const NameId storePredicate = storeBlock->nameMap.lookup(text);
            if (storePredicate != 0) {
                for (int32_t i = 0; i < storeRules.rules.size(); ++i) {
                    const JoinRuleRecord record = storeRules.rules[i];
                    if (!storeRules.inPool(record, side.pool)) continue;
                    assert(record.premiseCount > 0
                        && "SharedFactIntake::newFactsOnly: a record in a pool has premises");
                    if (record.premiseCount < 2) continue;
                    for (int32_t p = 0; p < record.premiseCount; ++p) {
                        const JoinAtom& atom = storeRules.atoms[record.firstAtom + p];
                        if (atom.nameId == storePredicate && atom.negation == negation) return true;
                    }
                }
            }
        }
        return false;
    };

    // The newer facts: one a rule can bind needs the whole search; one whose
    // negation the block names is wanted.
    const int32_t newCount = factTotal - factsBefore;
    uint8_t* wanted = scratchCells<uint8_t>(genArena, newCount);
    std::memset(wanted, 0, static_cast<std::size_t>(newCount) + 1);
    NameId lastPredicate = 0;
    int32_t lastNegation = -1;
    for (int32_t f = factsBefore; f < factTotal; ++f) {
        const SharedFact& fact = store.fact(f);
        if (fact.row.nameId != 0
            && (fact.row.nameId != lastPredicate || fact.row.negation != lastNegation)) {
            lastPredicate = fact.row.nameId;
            lastNegation = fact.row.negation;
            if (ruleBinds(lastPredicate, lastNegation)) {
                genArena.popTo(mark);
                return false;
            }
        }
        const StrSpan text = sharedNames.view(fact.textId);
        assert(text.len > 0 && "SharedFactIntake::newFactsOnly: a fact has a text");
        NameId opposite = 0;
        if (text.ptr[0] == '!') {
            opposite = names.lookup(StrSpan(text.ptr + 1, text.len - 1));
        } else {
            const ArenaOffset textMark = genArena.cursor();
            char* bytes = genArena.resolve(genArena.alloc(text.len + 1, 1));
            bytes[0] = '!';
            std::memcpy(bytes + 1, text.ptr, static_cast<std::size_t>(text.len));
            opposite = names.lookup(StrSpan(bytes, text.len + 1));
            genArena.popTo(textMark);
        }
        if (opposite != 0) wanted[f - factsBefore] = 1;
    }
    // The newer facts that are goals of the block.
    for (int32_t g = 1; g <= body.intToBeProved.count(); ++g) {
        const int32_t goal = store.factOfText(names.decodeView(body.intToBeProved.decodeKey(g).orig));
        if (goal >= factsBefore) wanted[goal - factsBefore] = 1;
    }

    for (int32_t f = factsBefore; f < factTotal; ++f) {
        if (wanted[f - factsBefore] == 0) continue;
        const SharedFact& fact = store.fact(f);
        const NameId known = names.lookup(sharedNames.view(fact.textId));
        if (known != 0
            && body.intKnownStatements.find(StatementKey{ known, NameMap::MAIN_ID }) != nullptr) continue;
        body.mailIn.ensureArena();
        mailLog.readBlobInto(fact.blobStart, fact.blobLen, body.mailIn);
        ++delivered;
    }
    RT_NOTE_ITERATIONS_HERE(newCount);
    if (delivered > 0) store.intakes.fetch_add(delivered, std::memory_order_relaxed);
    genArena.popTo(mark);
    return true;
}

/// @brief Deliver the anchor facts one block needs into its inbox.
///
/// @details
/// Called in phase 1 after the mail pull and before the absorb, under the
/// block's worker claim. In order:
/// 1. the block's rows as the join reads them (known, within the iteration
///    cap, outside frozen OR branches, used as a premise, no `(=[x,x])`),
///    translated into the shared name space (a name the mail string table
///    does not hold becomes the negative of its block id) and sorted;
/// 2. the names the block's classes at `main` rewrite, read from its positive
///    equalities with the door's representative rule, and the rewritten rows
///    of every plain fact naming one of them (`SharedFact::kind`): the block
///    reads such a fact in canonical form only, as the deposit door would
///    store it. A negated equality whose two sides the classes make one name
///    is taken in: it contradicts the class. An anchor row is read as stated;
/// 3. the facts that negate a known statement, by text and by canonical row,
///    and every pair of facts that negate each other in the block's
///    canonical forms;
/// 4. the facts that are goals of the block;
/// 5. the facts of every complete binding of a rule the block reads: its own
///    rules and the theorem store's cumulative rules. A local rule is joined
///    unseeded, every other rule once per premise with that premise on a seed
///    row: a local row of the block or a rewritten row, which the block holds
///    as a row of its own (I-217). A rule none of whose premises carries a
///    predicate of a seed row is not read (`joinMarkSeedPredicates`);
/// 6. the delivery: every marked fact the block does not know yet is decoded
///    from its blob into `body.mailIn`. A fact is known by its text at
///    `main` or by its row among the block's rows; a fact the block reads in
///    canonical form by that form's row or text.
/// Sets `body.sharedFactsSeen` to the store's fact count and
/// `body.sharedStoreRulesSeen` to the theorem store's rule count. A block
/// that is as its last intake saw it (@p unchanged) first reads only what
/// came since (`newFactsOnly`); the steps above run when that call asks for
/// them.
///
/// @param body      The block (`readsSharedFacts`, asserted).
/// @param coreId    The worker's scratch slot.
/// @param unchanged Whether the block is as its last intake saw it.
/// @return How many facts were delivered.
/// @invariant The store is not written during the call (parallel phase);
///            only this block's inbox is.
/// @see SharedFactStore, joinDescend.
int32_t SharedFactIntake::run(Memory& body, unsigned coreId, bool unchanged) {
    assert(body.readsSharedFacts && "SharedFactIntake::run: the block does not read shared anchor facts");
    SharedFactStore& store = sharedFactStore();
    const int32_t factTotal = store.count();
    const int32_t factsBefore = body.sharedFactsSeen;
    const int32_t rulesBefore = body.sharedStoreRulesSeen;
    const Memory* const ruleStoreBlock = body.theoremStore != nullptr
        ? body.theoremStore->storeBlock(*body.theoremStoreStream) : nullptr;
    const int32_t storeRuleCount = ruleStoreBlock != nullptr ? ruleStoreBlock->joinRules.rules.size() : 0;
    body.sharedFactsSeen = factTotal;
    body.sharedStoreRulesSeen = storeRuleCount;
    if (factTotal == 0) return 0;
    if (unchanged && storeRuleCount >= rulesBefore) {
        int32_t delivered = 0;
        if (newFactsOnly(body, coreId, factsBefore, rulesBefore, delivered)) {
            store.newFactIntakes.fetch_add(1, std::memory_order_relaxed);
            return delivered;
        }
    }
    store.fullIntakes.fetch_add(1, std::memory_order_relaxed);

    ScratchArena& genArena = genScratchArenas().forSlot(coreId);
    const ArenaOffset mark = genArena.cursor();
    const NameMap& names = body.nameMap;
    const ColdStringTable& sharedNames = mailInterner();
    const auto sharedName = [&](NameId id) -> NameId {
        const int32_t shared = sharedNames.lookup(names.decodeView(id));
        return shared != 0 ? static_cast<NameId>(shared) : -id;
    };

    // 1. The block's rows, in the shared name space.
    RT_SCOPE_HERE("INTAKE_SEARCH");
    const int32_t statementCount = body.intEncodedStatements.size();
    JoinRow* translated = scratchCells<JoinRow>(genArena, statementCount);
    uint8_t* translatedFlags = scratchCells<uint8_t>(genArena, statementCount);
    int32_t ownCount = 0;
    const NameId equalityId = names.lookup(StrSpan("=", 1));
    {
        DirtyState localDirty = DirtyState::Clean;
        ColdHashSet<PodKeyStore<int64_t>> localKeys(&genArena, &localDirty);
        for (int32_t j = 0; j < body.intLocalEncodedStatements.size(); ++j)
            localKeys.mint(packStatementKey(body.intLocalEncodedStatements[j].originalId,
                                            body.intLocalEncodedStatements[j].validityId));
        const bool anyFrozen = !body.frozenOrBranches.empty();
        for (int32_t i = 0; i < statementCount; ++i) {
            const IntEncodedExpr& s = body.intEncodedStatements[i];
            if (s.maxIteration > parameters.maxIterationNumberVariable) continue;
            if (anyFrozen) {
                bool frozen = false;
                for (NameId scope = s.validityId; scope != 0 && !frozen; scope = names.parentOf(scope))
                    frozen = body.frozenOrBranches.lookup(scope) != 0;
                if (frozen) continue;
            }
            if (body.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) == nullptr) continue;
            if (!usedAsPremise(body, s)) continue;
            assert(s.arity >= 0 && s.arity <= ExecutionParameters::MAX_ARITY);
            if (equalityId != 0 && s.nameId == equalityId && s.negation == 0 && s.arity == 2
                && s.argFullId[0] == s.argFullId[1]) continue;
            JoinRow row;
            row.nameId = sharedName(s.nameId);
            row.negation = s.negation;
            row.arity = s.arity;
            for (int32_t k = 0; k < s.arity; ++k) row.arg[k] = sharedName(s.argFullId[k]);
            row.source = i;
            translatedFlags[ownCount] =
                localKeys.lookup(packStatementKey(s.originalId, s.validityId)) != 0
                    ? JoinFiring::kRowLocal : static_cast<uint8_t>(0);
            translated[ownCount++] = row;
        }
    }
    int32_t* order = scratchCells<int32_t>(genArena, ownCount);
    for (int32_t r = 0; r < ownCount; ++r) order[r] = r;
    std::sort(order, order + ownCount, [&](int32_t a, int32_t b) {
        return JoinRowTable::rowLess(translated[a], translated[b]);
    });
    JoinRow* own = scratchCells<JoinRow>(genArena, ownCount);
    uint8_t* ownFlags = scratchCells<uint8_t>(genArena, ownCount);
    for (int32_t r = 0; r < ownCount; ++r) {
        own[r] = translated[order[r]];
        ownFlags[r] = translatedFlags[order[r]];
    }

    // 2. The names the block's classes at main rewrite, and the rewritten
    // rows of the facts that name one of them.
    NameRewrite* rewrites = scratchCells<NameRewrite>(genArena, 2 * ownCount);
    int32_t rewriteCount = 0;
    if (equalityId != 0) {
        for (int32_t r = 0; r < ownCount; ++r) {
            const IntEncodedExpr& s = body.intEncodedStatements[own[r].source];
            if (s.nameId != equalityId || s.negation != 0 || s.arity != 2
                || s.validityId != NameMap::MAIN_ID) continue;
            for (int32_t a = 0; a < 2; ++a) {
                const NameId member = s.argFullId[a];
                const NameId representative =
                    canonicalizer.representativeAt(body, member, NameMap::MAIN_ID, genArena);
                if (representative == 0 || representative == member) continue;
                const NameId sharedMember = sharedName(member);
                bool listed = false;
                for (int32_t i = 0; i < rewriteCount; ++i)
                    listed = listed || rewrites[i].member == sharedMember;
                if (!listed) rewrites[rewriteCount++] = NameRewrite{ sharedMember, sharedName(representative) };
            }
        }
    }
    uint8_t* wanted = scratchCells<uint8_t>(genArena, factTotal);
    std::memset(wanted, 0, static_cast<std::size_t>(factTotal));
    JoinRow* rewritten = nullptr;
    int32_t rewrittenCount = 0;
    uint8_t* replaced = nullptr;
    if (rewriteCount > 0) {
        uint8_t* named = scratchCells<uint8_t>(genArena, factTotal);
        std::memset(named, 0, static_cast<std::size_t>(factTotal));
        int32_t namedCount = 0;
        for (int32_t i = 0; i < rewriteCount; ++i) {
            int32_t listCount = 0;
            const int32_t* list = store.factsNaming(rewrites[i].member, listCount);
            for (int32_t j = 0; j < listCount; ++j)
                if (named[list[j]] == 0) { named[list[j]] = 1; ++namedCount; }
        }
        rewritten = scratchCells<JoinRow>(genArena, namedCount);
        replaced = named;
        for (int32_t f = 0; f < factTotal; ++f) {
            if (named[f] == 0) continue;
            const SharedFact& fact = store.fact(f);
            named[f] = 0;
            if (fact.kind == SharedFact::kStated) continue;
            JoinRow row = fact.row;
            canonicalRow(row, rewrites, rewriteCount);
            row.source = f;
            if (fact.kind == SharedFact::kDisequality) {
                // The door leaves a negated equality as stated; one whose
                // sides the block's classes make one name contradicts them.
                assert(row.arity == 2 && "SharedFactIntake::run: a negated equality has two sides");
                if (row.arg[0] == row.arg[1]) wanted[f] = 1;
                continue;
            }
            named[f] = 1;
            rewritten[rewrittenCount++] = row;
        }
        std::sort(rewritten, rewritten + rewrittenCount, JoinRowTable::rowLess);
    }

    // The rows the last intake did not read. The block keeps the keys of the
    // rows its last rule search read; while no class of the block rewrites a
    // name, a binding is new only when it holds a row that search did not
    // read or a fact the store took in since (D-869).
    PagedVector<int64_t>& seenKeys = body.lbMemory.sharedIntakeRowKeys;
    const bool unseenOnly = body.sharedIntakeRowsKept && rewriteCount == 0;
    if (!body.sharedIntakeRowsKept) store.wholeForNoRows.fetch_add(1, std::memory_order_relaxed);
    else if (rewriteCount != 0) store.wholeForClasses.fetch_add(1, std::memory_order_relaxed);
    int64_t* rowKeys = scratchCells<int64_t>(genArena, ownCount);
    int32_t unseenCount = 0;
    for (int32_t r = 0; r < ownCount; ++r) {
        const IntEncodedExpr& s = body.intEncodedStatements[own[r].source];
        rowKeys[r] = packStatementKey(s.originalId, s.validityId);
        if (!unseenOnly) continue;
        int32_t low = 0;
        int32_t high = seenKeys.size();
        while (low < high) {
            const int32_t middle = low + (high - low) / 2;
            if (seenKeys[middle] < rowKeys[r]) low = middle + 1;
            else high = middle;
        }
        if (low == seenKeys.size() || seenKeys[low] != rowKeys[r]) {
            ownFlags[r] |= kRowUnseen;
            ++unseenCount;
        }
    }
    std::sort(rowKeys, rowKeys + ownCount);
    seenKeys.clear();
    for (int32_t r = 0; r < ownCount; ++r) seenKeys.push_back(rowKeys[r]);
    body.sharedIntakeRowsKept = rewriteCount == 0;

    JoinRowTable ownTable;
    ownTable.rows = own;
    ownTable.rowCount = ownCount;
    ownTable.reflexiveNameId = equalityId != 0 ? sharedName(equalityId) : 0;
    JoinRowTable factTable;
    factTable.rows = store.sortedRows();
    factTable.rowCount = store.sortedCount();
    factTable.base = ownCount;
    factTable.orders = store.orders();
    factTable.orderCount = SharedFactStore::kOrderCount;
    JoinRowTable rewrittenTable;
    rewrittenTable.rows = rewritten;
    rewrittenTable.rowCount = rewrittenCount;
    rewrittenTable.base = ownCount + factTable.rowCount;
    ownTable.next = &factTable;
    if (rewrittenCount > 0) factTable.next = &rewrittenTable;

    // 3. The facts that negate a known statement of the block.
    RT_NOTE_ITERATIONS_HERE(ownCount + rewrittenCount);
    for (int32_t i = 0; i < statementCount; ++i) {
        const IntEncodedExpr& s = body.intEncodedStatements[i];
        if (body.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) == nullptr) continue;
        const StrSpan text = names.decodeView(s.originalId);
        if (text.len == 0) continue;
        const ArenaOffset textMark = genArena.cursor();
        StrSpan opposite;
        if (text.ptr[0] == '!') {
            opposite = StrSpan(text.ptr + 1, text.len - 1);
        } else {
            char* bytes = genArena.resolve(genArena.alloc(text.len + 1, 1));
            bytes[0] = '!';
            std::memcpy(bytes + 1, text.ptr, static_cast<std::size_t>(text.len));
            opposite = StrSpan(bytes, text.len + 1);
        }
        const int32_t direct = store.factOfText(opposite);
        if (direct >= 0) wanted[direct] = 1;
        genArena.popTo(textMark);
        if (rewrittenCount > 0 && s.arity > 0) {
            JoinRow probe;
            probe.nameId = sharedName(s.nameId);
            probe.negation = s.negation != 0 ? 0 : 1;
            probe.arity = s.arity;
            for (int32_t k = 0; k < s.arity; ++k) probe.arg[k] = sharedName(s.argFullId[k]);
            canonicalRow(probe, rewrites, rewriteCount);
            const std::pair<int32_t, int32_t> range = rewrittenTable.rowsLike(probe, probe.arity);
            for (int32_t r = range.first; r < range.second; ++r) wanted[rewritten[r].source] = 1;
        }
    }
    // Two facts that negate each other once the block's classes rewrite one
    // of them: the block held both, one as a row of its own.
    for (int32_t r = 0; r < rewrittenCount; ++r) {
        JoinRow probe = rewritten[r];
        probe.negation = probe.negation != 0 ? 0 : 1;
        const std::pair<int32_t, int32_t> plain = factTable.rowsLike(probe, probe.arity);
        for (int32_t i = plain.first; i < plain.second; ++i) {
            const int32_t other = factTable.rows[i].source;
            if (replaced[other] != 0) continue;
            wanted[other] = 1;
            wanted[rewritten[r].source] = 1;
        }
        const std::pair<int32_t, int32_t> twin = rewrittenTable.rowsLike(probe, probe.arity);
        for (int32_t i = twin.first; i < twin.second; ++i) {
            wanted[rewritten[i].source] = 1;
            wanted[rewritten[r].source] = 1;
        }
    }

    // 4. The facts that are goals of the block.
    for (int32_t g = 1; g <= body.intToBeProved.count(); ++g) {
        const int32_t goal = store.factOfText(names.decodeView(body.intToBeProved.decodeKey(g).orig));
        if (goal >= 0) wanted[goal] = 1;
    }

    // 5. The facts of every complete binding of a rule the block reads.
    JoinBlockRows ownRows;
    ownRows.rows = own;
    ownRows.count = ownCount;
    ownRows.flags = ownFlags;
    int32_t seedCount = 0;
    const JoinRow* seeds = JoinFiring::seedRows(ownRows, JoinFiring::kRowLocal, genArena, seedCount);
    JoinRowTable seedTable;
    seedTable.rows = seeds;
    seedTable.rowCount = seedCount;
    // The rows the last intake did not read, as a seed table of their own.
    int32_t unseenSeedCount = 0;
    const JoinRow* unseenSeeds = unseenOnly
        ? JoinFiring::seedRows(ownRows, kRowUnseen, genArena, unseenSeedCount) : nullptr;
    assert(unseenSeedCount == unseenCount && "SharedFactIntake::run: the unseen rows and their seed table differ");
    JoinRowTable unseenTable;
    unseenTable.rows = unseenSeeds;
    unseenTable.rowCount = unseenSeedCount;
    // The facts the store took in since the last intake, as seed rows in the
    // store's row order; a seed row's `source` is its index in the chain.
    int32_t newFactSeedCount = 0;
    JoinRow* newFactSeeds = nullptr;
    if (unseenOnly && factTotal > factsBefore) {
        newFactSeeds = scratchCells<JoinRow>(genArena, factTotal - factsBefore);
        for (int32_t i = 0; i < factTable.rowCount; ++i) {
            if (factTable.rows[i].source < factsBefore) continue;
            assert(newFactSeedCount < factTotal - factsBefore
                && "SharedFactIntake::run: more newer rows than newer facts");
            newFactSeeds[newFactSeedCount] = factTable.rows[i];
            newFactSeeds[newFactSeedCount].source = factTable.base + i;
            ++newFactSeedCount;
        }
    }
    JoinRowTable newFactTable;
    newFactTable.rows = newFactSeeds;
    newFactTable.rowCount = newFactSeedCount;
    const bool anyNewSeed = unseenSeedCount > 0 || newFactSeedCount > 0;

    IntakeJoin join;
    join.ownFlags = ownFlags;
    join.ownCount = ownCount;
    join.factRows = factTable.rows;
    join.factCount = factTable.rowCount;
    join.rewrittenRows = rewritten;
    join.replaced = replaced;
    join.wanted = wanted;
    join.newFactFrom = factsBefore;
    // Join one rule. `unseeded`: a local rule, whose bindings need no seed
    // row. `onUnseen`: a rule the last intake read, in a block none of whose
    // classes rewrites a name; only its bindings with an unseen row or a
    // newer fact are searched.
    const auto joinRule = [&](const JoinAtom* premises, int32_t premiseCount, bool unseeded, bool onUnseen) {
        NameId binding[ExecutionParameters::MAX_KEY_SLOTS];
        std::memset(binding, 0, sizeof(binding));
        bool matched[FiringPremises::kMaxPremises] = {};
        int32_t rowOf[FiringPremises::kMaxPremises];
        join.premiseCount = premiseCount;
        join.seedFlag = onUnseen ? kRowUnseen : JoinFiring::kRowLocal;
        join.needLocal = onUnseen && !unseeded;
        if (unseeded && !onUnseen) {
            join.seedPremise = -1;
            joinDescend(ownTable, premises, premiseCount, 0, matched, binding, rowOf, join);
            return;
        }
        // One pass per premise and seed set: the block's local rows (a seed
        // row's `source` is its index among the own rows), then the
        // rewritten rows (their index in the chain); on unseen rows, those.
        const auto seedFrom = [&](int32_t p, const JoinRowTable& table, bool ownSeeds) {
            const std::pair<int32_t, int32_t> range = table.candidates(premises[p], binding);
            for (int32_t r = range.first; r < range.second; ++r) {
                int32_t bound[ExecutionParameters::MAX_ARITY];
                int32_t boundCount = 0;
                if (!joinBindAtom(premises[p], table.rows[r], binding, bound, boundCount)) continue;
                matched[p] = true;
                rowOf[p] = ownSeeds ? table.rows[r].source : table.base + r;
                joinDescend(ownTable, premises, premiseCount, 1, matched, binding, rowOf, join);
                matched[p] = false;
                for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
            }
        };
        for (int32_t p = 0; p < premiseCount; ++p) {
            join.seedPremise = p;
            if (onUnseen) {
                seedFrom(p, unseenTable, true);
                if (newFactSeedCount > 0) {
                    join.seedOnNewFacts = true;
                    seedFrom(p, newFactTable, true);
                    join.seedOnNewFacts = false;
                }
                continue;
            }
            seedFrom(p, seedTable, true);
            if (rewrittenCount > 0) seedFrom(p, rewrittenTable, false);
        }
    };
    const bool anySeed = seedCount > 0 || rewrittenCount > 0;
    // The predicates of a set of seed rows in a rule store's name space: a
    // rule none of whose premises carries one has no binding on such a row. A
    // seed row's predicate is a shared id, or the negative of a block id.
    const auto seedMarks = [&](const NameMap& ruleNames, bool blockNames, bool ofUnseen, int32_t& markCount) {
        markCount = ruleNames.nameCount() + 2;
        uint8_t* marks = scratchCells<uint8_t>(genArena, markCount);
        std::memset(marks, 0, static_cast<std::size_t>(markCount));
        const auto translate = [&](NameId predicate) -> NameId {
            if (predicate < 0) return blockNames ? -predicate : ruleNames.lookup(names.decodeView(-predicate));
            return ruleNames.lookup(sharedNames.view(predicate));
        };
        if (ofUnseen) {
            joinMarkSeedPredicates(unseenSeeds, unseenSeedCount, translate, marks, markCount);
            joinMarkSeedPredicates(newFactSeeds, newFactSeedCount, translate, marks, markCount);
            return marks;
        }
        joinMarkSeedPredicates(seeds, seedCount, translate, marks, markCount);
        joinMarkSeedPredicates(rewritten, rewrittenCount, translate, marks, markCount);
        return marks;
    };

    RT_SCOPE_HERE("INTAKE_RULES");
    int64_t rulesRead = 0;
    JoinAtom premises[FiringPremises::kMaxPremises];
    const JoinRuleStore& ownRules = body.joinRules;
    // Which own rules are alive and which are local, hashed over the rules
    // the last intake read and over all of them: an older rule is joined on
    // unseen rows only while none of the older rules changed its state. An
    // owner-only record (`JoinRuleStore::appendOwnerOnly`) is never alive:
    // its state stays 0 and the loops below pass it over.
    const int32_t ownRulesBefore = body.sharedOwnRulesSeen;
    uint64_t olderRulesHash = 1469598103934665603ull;
    uint64_t allRulesHash = 1469598103934665603ull;
    for (int32_t i = 0; i < ownRules.rules.size(); ++i) {
        const JoinRuleRecord record = ownRules.rules[i];
        const uint64_t state = !ownRules.alive(record) ? 0u
            : (ownRules.inPool(record, JoinRuleStore::kPoolLocal)
               || ownRules.inPool(record, JoinRuleStore::kPoolNewLocal)) ? 2u : 1u;
        allRulesHash = (allRulesHash ^ state) * 1099511628211ull;
        if (i < ownRulesBefore) olderRulesHash = allRulesHash;
    }
    const bool olderOwnRulesOnUnseen = unseenOnly && ownRules.rules.size() >= ownRulesBefore
        && olderRulesHash == body.sharedOwnRulesHash;
    body.sharedOwnRulesSeen = ownRules.rules.size();
    body.sharedOwnRulesHash = allRulesHash;
    if (unseenOnly) store.unseenRowIntakes.fetch_add(1, std::memory_order_relaxed);

    const bool ownOnUnseen = olderOwnRulesOnUnseen;
    int32_t ownMarkCount = 0;
    const uint8_t* const ownMarks =
        ownRules.rules.size() > 0 && anySeed ? seedMarks(names, true, false, ownMarkCount) : nullptr;
    int32_t ownUnseenMarkCount = 0;
    const uint8_t* const ownUnseenMarks =
        ownOnUnseen && anyNewSeed ? seedMarks(names, true, true, ownUnseenMarkCount) : nullptr;
    for (int32_t i = 0; i < ownRules.rules.size(); ++i) {
        const JoinRuleRecord record = ownRules.rules[i];
        if (!ownRules.alive(record)) continue;
        assert(record.premiseCount >= 1 && record.premiseCount <= FiringPremises::kMaxPremises
            && "SharedFactIntake::run: premise count outside the firing bounds");
        const bool local = ownRules.inPool(record, JoinRuleStore::kPoolLocal)
            || ownRules.inPool(record, JoinRuleStore::kPoolNewLocal);
        const bool onUnseen = ownOnUnseen && i < ownRulesBefore;
        if (onUnseen) {
            // Every binding of an older rule without an unseen row was found
            // by the last intake.
            if (ownUnseenMarks == nullptr
                || !ownRules.anyPremiseSeeded(record, ownUnseenMarks, ownUnseenMarkCount)) continue;
        } else if (!local && (ownMarks == nullptr
                              || !ownRules.anyPremiseSeeded(record, ownMarks, ownMarkCount))) {
            continue;
        }
        ++rulesRead;
        ownRules.copyPremises(record, premises);
        for (int32_t p = 0; p < record.premiseCount; ++p) {
            JoinAtom& atom = premises[p];
            atom.nameId = sharedName(atom.nameId);
            for (int32_t a = 0; a < atom.arity; ++a)
                if (atom.variable[a] < 0)
                    atom.fixedId[a] = atom.fixedId[a] != 0 ? sharedName(atom.fixedId[a])
                                                            : SharedFactStore::kNoName;
        }
        joinRule(premises, record.premiseCount, local, onUnseen);
    }
    if (body.theoremStore != nullptr && (anySeed || anyNewSeed)) {
        const StoreSide side = body.theoremStore->cumulativeSide(body);
        const Memory* storeBlock = side.active() && !side.shadow
            ? body.theoremStore->storeBlock(*body.theoremStoreStream) : nullptr;
        assert((storeBlock != nullptr || !side.active() || side.shadow)
            && "SharedFactIntake::run: an active store side has a store block");
        if (storeBlock != nullptr && storeBlock->joinRules.rules.size() > 0) {
            const JoinRuleStore& storeRules = storeBlock->joinRules;
            const NameMap& storeNames = storeBlock->nameMap;
            // A store rule the last intake read is joined on unseen rows only.
            const bool olderStoreRulesOnUnseen = unseenOnly && storeRuleCount >= rulesBefore;
            int32_t storeMarkCount = 0;
            const uint8_t* const storeMarks = anySeed ? seedMarks(storeNames, false, false, storeMarkCount) : nullptr;
            int32_t storeUnseenMarkCount = 0;
            const uint8_t* const storeUnseenMarks = olderStoreRulesOnUnseen && anyNewSeed
                ? seedMarks(storeNames, false, true, storeUnseenMarkCount) : nullptr;
            const auto storeName = [&](NameId id) -> NameId {
                const StrSpan text = storeNames.decodeView(id);
                const int32_t shared = sharedNames.lookup(text);
                if (shared != 0) return static_cast<NameId>(shared);
                const NameId ownId = names.lookup(text);
                return ownId != 0 ? -ownId : SharedFactStore::kNoName;
            };
            for (int32_t i = 0; i < storeRules.rules.size(); ++i) {
                const JoinRuleRecord record = storeRules.rules[i];
                if (!storeRules.inPool(record, side.pool)) continue;
                const bool onUnseen = olderStoreRulesOnUnseen && i < rulesBefore;
                if (onUnseen) {
                    if (storeUnseenMarks == nullptr
                        || !storeRules.anyPremiseSeeded(record, storeUnseenMarks, storeUnseenMarkCount)) continue;
                } else if (storeMarks == nullptr
                           || !storeRules.anyPremiseSeeded(record, storeMarks, storeMarkCount)) {
                    continue;
                }
                ++rulesRead;
                assert(record.premiseCount >= 1 && record.premiseCount <= FiringPremises::kMaxPremises
                    && "SharedFactIntake::run: premise count outside the firing bounds");
                storeRules.copyPremises(record, premises);
                for (int32_t p = 0; p < record.premiseCount; ++p) {
                    JoinAtom& atom = premises[p];
                    atom.nameId = storeName(atom.nameId);
                    for (int32_t a = 0; a < atom.arity; ++a)
                        if (atom.variable[a] < 0)
                            atom.fixedId[a] = atom.fixedId[a] != 0 ? storeName(atom.fixedId[a])
                                                                    : SharedFactStore::kNoName;
                }
                joinRule(premises, record.premiseCount, false, onUnseen);
            }
        }
    }
    // Whether the block does not know a fact yet: not by its text at main, not
    // by its row among the block's rows, and for a fact read in canonical
    // form not by that form's row or text.
    const auto unknownToBlock = [&](int32_t f) -> bool {
        const SharedFact& fact = store.fact(f);
        const NameId known = names.lookup(sharedNames.view(fact.textId));
        if (known != 0
            && body.intKnownStatements.find(StatementKey{ known, NameMap::MAIN_ID }) != nullptr) return false;
        if (fact.row.nameId != 0) {
            JoinRow row = fact.row;
            const bool canonicalForm = replaced != nullptr && replaced[f] != 0;
            if (canonicalForm) canonicalRow(row, rewrites, rewriteCount);
            if (ownTable.holds(row)) return false;
            if (canonicalForm) {
                const ArenaOffset textMark = genArena.cursor();
                const NameId canonical = names.lookup(rowText(row, sharedNames, names, genArena));
                genArena.popTo(textMark);
                if (canonical != 0
                    && body.intKnownStatements.find(StatementKey{ canonical, NameMap::MAIN_ID }) != nullptr)
                    return false;
            }
        }
        return true;
    };

    // 6. Deliver every marked fact the block does not know yet.
    RT_NOTE_ITERATIONS_HERE(rulesRead);
    RT_SCOPE_HERE("INTAKE_DELIVER");
    int32_t delivered = 0;
    for (int32_t f = 0; f < factTotal; ++f) {
        if (wanted[f] == 0) continue;
        if (!unknownToBlock(f)) continue;
        const SharedFact& fact = store.fact(f);
        body.mailIn.ensureArena();
        mailLog.readBlobInto(fact.blobStart, fact.blobLen, body.mailIn);
        ++delivered;
    }
    RT_NOTE_ITERATIONS_HERE(delivered);
    if (delivered > 0) store.intakes.fetch_add(delivered, std::memory_order_relaxed);
    genArena.popTo(mark);
    return delivered;
}

} // namespace gl
