/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "scope_syntax.hpp"
#include "contradiction_demand.hpp"
#include "canonical_template_matcher.hpp"
#include "integration_processor.hpp"
#include "implication_subproofs.hpp"
#include "../infra/rt_tracker.hpp"
#include "../memory_infra/witness_names.hpp"
#include "theorem_store.hpp"

namespace gl {
namespace {
/// @brief Return the block's active theorem-store source block when theorem-store mode is enabled, else null.
/// @details Checks `theoremStoreMode() == 1 && mb.theoremStore != nullptr` and resolves the stream's store block.
/// @param mb Owning logical block.
/// @return Borrowed read-only store block pointer, or `nullptr` when inactive.
/// @invariant Pure read; allocates and mints nothing.
const Memory* resolveStoreBlock(const Memory& mb) {
    return (theoremStoreMode() == 1 && mb.theoremStore != nullptr)
        ? mb.theoremStore->storeBlock(*mb.theoremStoreStream) : nullptr;
}
} // namespace

/// @brief Bind inputs for the contradiction-scope demand.
/// @details Construction stores explicit references; block storage and all
/// invocation lifetimes remain with their owners.
/// @param definitions Read-only compiled definitions (operator configs).
/// @param parameters Borrowed ProverParameters; must outlive this component.
/// @param integrationProcessor The shared head match and the integration
///        door; must outlive this component.
/// @param implicationSubproofs The candidate verdict and the park machinery;
///        must outlive this component.
/// @return None; construction binds the supplied references.
ContradictionDemand::ContradictionDemand(const CompiledDefinitionRegistry& definitions,
        const ProverParameters& parameters, IntegrationProcessor& integrationProcessor,
        ImplicationSubproofs& implicationSubproofs)
    : definitions(definitions), parameters(parameters),
      integrationProcessor(integrationProcessor), implicationSubproofs(implicationSubproofs) {}

/// @brief Whether a registered contradiction scope takes part in a drain.
///
/// @details
/// A scope under a Phase-3-ignored OR root, a numbered implication reductio
/// scope (`contradiction_!(implication<digits>...)`) or any scope below one
/// (D-1161), and a scope filtered for the
/// end-of-burst wipe or below a filtered scope (a discharged scope and its
/// subtree) do not participate: they are neither served nor bootstrapped, and a
/// demand staged for them is not run.
///
/// @param mb      Owning block.
/// @param scopeId A registered contradiction scope.
/// @return True iff the scope is not Phase-3 ignored, is not at or below a
///         numbered implication reductio scope, and neither it nor an ancestor
///         is filtered.
/// @invariant Pure.
/// @see drainContradictionDemands,
///      ScopeSyntax::atOrBelowNumberedImplicationContradictionScope.
bool ContradictionDemand::participates(const Memory& mb, NameId scopeId) const {
    if (mb.phase3IgnoresScope(scopeId)) return false;
    if (gl::ScopeSyntax::atOrBelowNumberedImplicationContradictionScope(mb.nameMap, scopeId)) return false;
    for (NameId v = scopeId; v != 0; v = mb.nameMap.parentOf(v))
        if (mb.lbMemory.intValidityNamesToFilter.lookup(v) != 0) return false;
    return true;
}

/// @brief The head-match input of a fact: its negation with every argument
///        `u_`-prefixed, on the string-scratch arena.
///
/// @param fact    Clean fact text.
/// @param strings String-scratch arena; the caller's frame keeps the result.
/// @return The input text.
/// @invariant Zero heap; mints nothing.
StrSpan ContradictionDemand::negatedInput(StrSpan fact, ScratchArena& strings) {
    return StrSpan(gl::DefinitionExpansion::prefixArgumentsWithUScratch(
        strings, gl::DefinitionExpansion::negateScratch(strings, fact)));
}

/// @brief File one known fact in the fact index under every key of
///        `forEachFactKey`; a fact already filed is a defined repeat.
///
/// @param mb   Owning block.
/// @param fact Packed `(original, scope)` key of a known statement.
/// @return Nothing.
/// @invariant Mints only into the derived index.
/// @see forEachFactKey, ContradictionFactIndex.
void ContradictionDemand::fileFact(Memory& mb, int64_t fact) {
    ContradictionFactIndex& index = mb.lbMemory.contradictionFacts;
    if (!index.addFact(fact)) return;
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    const StrSpan view = mb.nameMap.decodeView(Codec<StatementKey>::decode(fact).orig);
    const ScratchString text = ScratchString::copyFrom(strings, view.ptr, view.len);
    forEachFactKey(StrSpan(text), strings, [&](StrSpan key) { index.fileUnder(key, fact); });
}

/// @brief Match one fact against the rule chains of an id range for one
///        contradiction scope and decide every candidate.
///
/// @details
/// The fact's negation with every argument `u_`-prefixed is the head-match
/// input; the chains whose head matches it (`collectHeadMatchChains`,
/// ascending) are decided in turn (`decideCandidate`). Whether a candidate
/// passes the filters before the deferral does not depend on the scope, so
/// the answer holds for every scope matching the same fact against the same
/// ranges, and for every sub-range of them.
///
/// @param mb         Owning block; its head index is built.
/// @param scopeId    The contradiction scope; it sees the fact.
/// @param fact       Packed `(original, scope)` key of a known statement.
/// @param firstChain Smallest chain id to match; at least 1.
/// @param lastChain  Largest chain id to match; below @p firstChain the range
///                   is empty.
/// @param firstStoreChain Smallest chain id of the block's theorem store to
///                   match; at least 1 (D-663).
/// @param lastStoreChain  Largest store chain id to match; below
///                   @p firstStoreChain, or in the private-index test oracle, the
///                   store range is empty. The store's candidates are decided
///                   after the block's.
/// @return True iff some candidate reached the deferral (`decideCandidate`
///         returned true); false when no chain in the ranges can make the
///         fact demand anything at any scope.
/// @invariant Zero heap.
/// @see IntegrationProcessor::collectHeadMatchChains, decideCandidate.
bool ContradictionDemand::matchFact(Memory& mb, NameId scopeId, int64_t fact,
                                    int32_t firstChain, int32_t lastChain,
                                    int32_t firstStoreChain, int32_t lastStoreChain) {
    assert(firstChain >= 1 && "matchFact: chain ids start at 1");
    assert(firstStoreChain >= 1 && "matchFact: store chain ids start at 1");
    const Memory* storeBlock = resolveStoreBlock(mb);
    if (storeBlock == nullptr) lastStoreChain = 0;
    if (lastChain < firstChain && lastStoreChain < firstStoreChain) return false;
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    // copyFrom (I-3): a candidate's park mints between the decisions.
    const StrSpan view = mb.nameMap.decodeView(Codec<StatementKey>::decode(fact).orig);
    const ScratchString text = ScratchString::copyFrom(strings, view.ptr, view.len);
    const StrSpan input = negatedInput(StrSpan(text), strings);
    StrSpan inputArgs[ExecutionParameters::MAX_ARITY];
    const int32_t inputArgN = getArgsSpans(input, inputArgs, ExecutionParameters::MAX_ARITY);
    if (!integrationProcessor.headMatchPossible(extractExpressionSpan(input), inputArgN)) return false;
    ScratchArena& gen = workerGenScratch();
    const ArenaOffset mark = gen.cursor();
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int32_t> chains(&gen, &dirty);
    bool candidate = false;
    const auto scanSource = [&](const Memory& src, int32_t first, int32_t last) {
        if (last < first) return;
        const int32_t n = integrationProcessor.collectHeadMatchChains(input, src, first, last, gen, chains);
        for (int32_t c = 0; c < n; ++c)
            if (decideCandidate(mb, src, scopeId, chains[c], input)) candidate = true;
        chains.clear();
    };
    scanSource(mb, firstChain, lastChain);
    // The theorem store's chains the block has received, after its own (D-663).
    if (storeBlock != nullptr) scanSource(*storeBlock, firstStoreChain, lastStoreChain);
    gen.popTo(mark);
    return candidate;
}

/// @brief Decide one (scope, chain, fact) candidate.
///
/// @details
/// A chain without a demandable compound premise can never demand and is
/// left at once. Otherwise each head constant is replaced by the input's
/// argument at its slot (`headMatchConstantSlots`); a premise that keeps a
/// bound argument, as CNFE's premise loop (D-534), or that reads
/// `!(=[Y,Y])` and can never hold (D-535), leaves the candidate out of
/// scope. The clean premises go to `deferContradictionDemand`, and a ready
/// compound is staged. Every test before the deferral reads only the block,
/// the chain and the input, never the scope.
///
/// @param mb      Owning block.
/// @param src     The chain's rule source: @p mb, or the block's theorem
///                store block, whose chain and rule ids are its own
///                (D-663).
/// @param scopeId The contradiction scope.
/// @param chainId A chain of @p src whose head matches @p input.
/// @param input   The fact's negation with every argument `u_`-prefixed.
/// @return True iff the candidate reached `deferContradictionDemand`; false
///         when it was left before (a store chain the block does not own, no
///         demandable compound premise, an unbound or impossible premise).
///         The answer is the same for every scope.
/// @invariant Zero heap; a park mints its key and record.
/// @see ImplicationSubproofs::deferContradictionDemand.
bool ContradictionDemand::decideCandidate(Memory& mb, const Memory& src, NameId scopeId,
                                          int32_t chainId, StrSpan input) {
    if (&src != &mb) {
        assert(mb.theoremStore != nullptr);
        if (!mb.theoremStore->cumulativeSide(mb).allowsOwners(
                src.overallHashMemory.originals, chainId)) return false;
    }
    StrSpan elems[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
    const int32_t count = IntegrationProcessor::decodeOriginalChain(
        src, chainId, elems, ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS);
    assert(count >= 1 && "decideCandidate: a matched chain has a head");
    // Only a demandable compound premise can ever be demanded.
    bool demandable = false;
    for (int32_t k = 0; k + 1 < count && !demandable; ++k)
        demandable = implicationSubproofs.isDemandableCompound(elems[k]);
    if (!demandable) return false;

    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    const StrSpan inputName = extractExpressionSpan(input);
    StrSpan inputArgs[ExecutionParameters::MAX_ARITY];
    const int32_t inputArgN = getArgsSpans(input, inputArgs, ExecutionParameters::MAX_ARITY);
    const bool negated = input.len > 0 && input.ptr[0] == '!';
    // The decoded element spans remain valid up to the verdict below: nothing
    // before it mints rules.
    const StrSpan headView = elems[count - 1];
    int32_t constantSlots[2] = { -1, -1 };
    const int32_t constantCount = integrationProcessor.headMatchConstantSlots(headView, inputName,
        negated, inputArgs, inputArgN, constantSlots);
    StrSpan headArgs[ExecutionParameters::MAX_ARITY];
    const int32_t headArgN = getArgsSpans(headView, headArgs, ExecutionParameters::MAX_ARITY);
    assert(headArgN == inputArgN && "decideCandidate: the matched head has another arity");
    (void)headArgN;
    StrReplacement binding[2] = {};
    for (int32_t t = 0; t < constantCount; ++t)
        binding[t] = { headArgs[constantSlots[t]], inputArgs[constantSlots[t]] };

    StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    int32_t premiseN = 0;
    for (int32_t k = 0; k + 1 < count; ++k) {
        const ScratchString instantiated = replaceKeysScratch(strings, elems[k], binding, constantCount);
        const StrSpan premise(instantiated);
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY);
        // A premise the head leaves unbound names an object the fact does not
        // determine (D-534).
        if (!IntegrationProcessor::allSpansPrefixedWithU(args, argN)) return false;
        // A premise reading `!(=[Y,Y])` can never hold (D-535).
        if (startsWithSpan(premise, "!(=[", 4) && argN == 2 && equalSpans(args[0], args[1])) return false;
        premises[premiseN++] = StrSpan(gl::DefinitionExpansion::removeUPrefixScratch(strings, premise));
    }
    int32_t ready = -1;
    if (implicationSubproofs.deferContradictionDemand(premises, premiseN, mb, scopeId, ready)
            == ImplicationSubproofs::ContradictionDemandVerdict::Ready)
        ImplicationSubproofs::stageContradictionDemand(mb, premises[ready], scopeId);
    return true;
}

/// @brief Serve every registered contradiction scope of a block: decide the
///        new (scope, chain, fact) triples and integrate the ready demands.
///
/// @details
/// Runs in step 4b of `standardProcessing`, after the implication-gate drain
/// (whose revival of parked candidates stages ready demands) and the trial
/// drain; single-threaded block work. With no registered scope it only
/// empties its arrival queue and frees the fact index; under
/// `ban_disintegration` (the compressor) it empties both queues and does
/// nothing, like CNFE. Otherwise, over the participating scopes (registered,
/// not Phase-3 ignored, not filtered for wiping) in decoded order:
/// 1. The fact index is rebuilt when unbuilt: every known statement some
///    participating scope sees is filed under its sign-flipped masked keys.
/// 2. Each newly registered scope matches every fact it sees against the
///    chains `1..count` and becomes bootstrapped.
/// 3. Each staged arrival still known is filed and matched against the
///    chains `1..mark` for every earlier bootstrapped scope that sees it.
/// 4. Each chain above the mark is matched, through its masked key, against
///    the filed facts every earlier bootstrapped scope sees.
/// 5. The mark becomes the chain count at entry, and the staged ready
///    demands are integrated in decoded (compound, scope) order, each once.
/// Work the integrations cause (facts, chains, scopes) waits for the next
/// drain. Whether a candidate passes the filters before the deferral does not
/// depend on the scope (`decideCandidate`): a fact without a candidate in
/// steps 2 and 3, and a (chain, fact) pair without one in step 4, is left
/// after its first scope (D-785).
///
/// @param mb Owning block.
/// @return Nothing.
/// @invariant Consumes `pendingContradictionArrivals` and
///            `pendingContradictionDemands`; opens scopes only through
///            `prepareIntegration`; zero heap.
/// @see ImplicationSubproofs::deferContradictionDemand,
///      ImplicationSubproofs::drainSubproofArrivals, ContradictionFactIndex.
void ContradictionDemand::drainContradictionDemands(Memory& mb) {
    auto& scopes = mb.lbMemory.contradictionScopes;
    auto& arrivals = mb.pendingContradictionArrivals;
    auto& demands = mb.pendingContradictionDemands;
    ContradictionFactIndex& index = mb.lbMemory.contradictionFacts;
    if (scopes.empty()) {
        // A demand is staged only for a parked candidate of a registered
        // scope, and a scope leaves the registry with its parks.
        assert(demands.size() == 0
            && "drainContradictionDemands: a staged demand without a registered scope");
        arrivals.clear();
        if (index.built()) index.clear();
        return;
    }
    if (parameters.ban_disintegration) {
        arrivals.clear();
        demands.clear();
        return;
    }
    RT_SCOPE_HERE("CONTRA_DEMAND");
    HashMemory& hm = mb.overallHashMemory;
    integrationProcessor.ensureOriginalsHeadIndexBuilt(mb);
    const int32_t chainsAtStart = hm.originals.count();
    const int32_t oldMark = hm.contradictionChainMark;
    assert(oldMark >= 0 && oldMark <= chainsAtStart
        && "drainContradictionDemands: chain floor above the chain count");
    // The theorem store's chains the block has received carry their own
    // floor (D-663); its head index is built at its seam.
    const Memory* storeBlock = resolveStoreBlock(mb);
    const int32_t storeChainsAtStart = (storeBlock != nullptr)
        ? mb.theoremStore->chainEndOfSegment(*mb.theoremStoreStream, mb.theoremStoreCursor) : 0;
    const int32_t oldStoreMark = mb.storeContradictionChainMark;
    assert(oldStoreMark >= 0 && (storeBlock == nullptr || oldStoreMark <= storeChainsAtStart)
        && "drainContradictionDemands: store chain floor above the store's chain count");

    ScratchArena& gen = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope genFrame(gen), stringFrame(strings);
    DirtyState dirty = DirtyState::Clean;

    // The participating scopes in decoded order: the newly registered ones
    // (bootstrapped below) and the ones earlier drains served.
    PagedVector<NameId> fresh(&gen, &dirty);
    PagedVector<NameId> served(&gen, &dirty);
    {
        PagedVector<NameId> live(&gen, &dirty);
        for (int32_t id = 1; id <= scopes.count(); ++id) {
            const NameId s = static_cast<NameId>(scopes.decodeKey(id));
            if (participates(mb, s)) live.push_back(s);
        }
        const auto less = [&](int32_t a, int32_t b) {
            return compareSpans(mb.nameMap.decodeView(live[a]), mb.nameMap.decodeView(live[b])) < 0;
        };
        ChunkSortedOrdinals<decltype(less)> order(gen, live.size(), 0, less);
        for (int32_t i = 0; i < live.size(); ++i) {
            const NameId s = live[order.next()];
            const int32_t* state = scopes.find(static_cast<int64_t>(s));
            assert(state != nullptr && (*state == 0 || *state == 1)
                && "drainContradictionDemands: a registered scope with an unknown state");
            if (*state == 0) fresh.push_back(s);
            else served.push_back(s);
        }
    }
    // A scope sees the facts at itself and its ancestors, plus any `_if_` scope
    // exposed through `ScopeSyntax::contradictionViewSees` (negated
    // contradiction scopes and the block's step-head scope lift the `_if_`
    // fence; the goal near-miss reductio scopes see only ancestor `_if_`
    // scopes above them, D-732 / D-990 / D-1023).
    const auto sees = [&](NameId scope, NameId factScope) {
        if (factScope == scope || mb.nameMap.isStrictAncestor(factScope, scope)) return true;
        return gl::ScopeSyntax::contradictionViewSees(mb.nameMap, scope, factScope,
            mb.stepHeadContradictionScope);
    };
    const auto seenByAny = [&](NameId factScope) {
        for (int32_t i = 0; i < fresh.size(); ++i) if (sees(fresh[i], factScope)) return true;
        for (int32_t i = 0; i < served.size(); ++i) if (sees(served[i], factScope)) return true;
        return false;
    };

    // 1. The fact index.
    if (!index.built()) {
        index.clear();
        for (int32_t id = 1; id <= mb.intKnownStatements.count(); ++id) {
            const StatementKey k = mb.intKnownStatements.decodeKey(id);
            if (seenByAny(k.validity)) fileFact(mb, packStatementKey(k.orig, k.validity));
        }
        index.markBuilt();
    }

    // 2. Bootstrap: every fact a new scope sees against every chain. Whether
    // a fact has a candidate does not depend on the scope (`matchFact`), so a
    // known row without one is matched once per drain, not once per scope:
    // `noCandidate` marks it, by row id. The marks hold for the smaller
    // ranges of step 3 too. Deciding parks and stages, and adds no row.
    const int32_t rowsAtStart = mb.intKnownStatements.count();
    PagedVector<uint8_t> noCandidate(&gen, &dirty);
    if (fresh.size() > 0)
        for (int32_t id = 0; id <= rowsAtStart; ++id) noCandidate.push_back(0);
    for (int32_t i = 0; i < fresh.size(); ++i) {
        const NameId s = fresh[i];
        assert(mb.intKnownStatements.count() == rowsAtStart
            && "drainContradictionDemands: a decision added a known row");
        PagedVector<int32_t> seen(&gen, &dirty);
        for (int32_t id = 1; id <= rowsAtStart; ++id) {
            const StatementKey k = mb.intKnownStatements.decodeKey(id);
            if (sees(s, k.validity)) seen.push_back(id);
        }
        for (int32_t f = 0; f < seen.size(); ++f) {
            const int32_t row = seen[f];
            const StatementKey k = mb.intKnownStatements.decodeKey(row);
            const int64_t fact = packStatementKey(k.orig, k.validity);
            fileFact(mb, fact);
            if (noCandidate[row] != 0) continue;
            if (!matchFact(mb, s, fact, 1, chainsAtStart, 1, storeChainsAtStart)) noCandidate.setAt(row, 1);
        }
        scopes.upsert(static_cast<int64_t>(s), 1);
    }

    // 3. Arrivals against the chains the served scopes have seen.
    {
        TypedColdSet<int64_t> once(&gen, &dirty);
        for (int32_t i = 0; i < arrivals.size(); ++i) {
            const int64_t a = arrivals[i];
            if (once.contains(a)) continue;
            once.mint(a);
            const StatementKey k = Codec<StatementKey>::decode(a);
            // A row erased since it was staged is no fact.
            if (mb.intKnownStatements.find(k) == nullptr) continue;
            if (!seenByAny(k.validity)) continue;
            fileFact(mb, a);
            // A row without a candidate over step 2's ranges, or for the
            // first scope here, has none for any scope.
            const int32_t row = mb.intKnownStatements.lookup(k);
            assert(row >= 1 && "drainContradictionDemands: a known arrival without a row id");
            bool candidate = !(row < noCandidate.size() && noCandidate[row] != 0);
            for (int32_t j = 0; j < served.size() && candidate; ++j)
                if (sees(served[j], k.validity))
                    candidate = matchFact(mb, served[j], a, 1, oldMark, 1, oldStoreMark);
        }
        arrivals.clear();
    }

    // 4. New chains against the filed facts the served scopes see: the
    // block's own, then the theorem store's (D-663).
    if (served.size() > 0) {
        char keyBuf[kMaxMaskedHeadKeyBytes];
        const auto newChain = [&](const Memory& src, int32_t c) {
            const StrSpan key = integrationProcessor.maskedKeyOfChain(src, c, keyBuf, kMaxMaskedHeadKeyBytes);
            if (key.len == 0) return;
            PagedVector<int64_t> facts(&gen, &dirty);
            index.factsWithKey(key, [&](int64_t f) { facts.push_back(f); });
            for (int32_t f = 0; f < facts.size(); ++f) {
                const StatementKey k = Codec<StatementKey>::decode(facts[f]);
                // A filed fact erased since is no fact.
                if (mb.intKnownStatements.find(k) == nullptr) continue;
                ScratchScope candidateFrame(strings);
                const StrSpan view = mb.nameMap.decodeView(k.orig);
                // copyFrom (I-3): a candidate's park mints between the decisions.
                const ScratchString text = ScratchString::copyFrom(strings, view.ptr, view.len);
                const StrSpan input = negatedInput(StrSpan(text), strings);
                // A candidate the first scope leaves is left for every scope.
                bool candidate = true;
                for (int32_t j = 0; j < served.size() && candidate; ++j)
                    if (sees(served[j], k.validity)) candidate = decideCandidate(mb, src, served[j], c, input);
            }
        };
        for (int32_t c = oldMark + 1; c <= chainsAtStart; ++c) newChain(mb, c);
        for (int32_t c = oldStoreMark + 1; storeBlock != nullptr && c <= storeChainsAtStart; ++c)
            newChain(*storeBlock, c);
    }
    hm.contradictionChainMark = chainsAtStart;
    if (storeBlock != nullptr) mb.storeContradictionChainMark = storeChainsAtStart;

    // 5. The ready demands, once each, in decoded (compound, scope) order.
    if (demands.size() == 0) return;
    PagedVector<int64_t> ready(&gen, &dirty);
    {
        TypedColdSet<int64_t> once(&gen, &dirty);
        for (int32_t i = 0; i < demands.size(); ++i) {
            if (once.contains(demands[i])) continue;
            once.mint(demands[i]);
            ready.push_back(demands[i]);
        }
        demands.clear();
    }
    PagedVector<int64_t> ordered(&gen, &dirty);
    gl::sortTemplateKeysDecoded(mb, gen, ready, ordered);
    for (int32_t i = 0; i < ordered.size(); ++i) {
        const StatementKey k = Codec<StatementKey>::decode(ordered[i]);
        assert(scopes.contains(static_cast<int64_t>(k.validity))
            && "drainContradictionDemands: a demand at an unregistered scope");
        // A scope closing since its candidate was decided gets nothing.
        if (!participates(mb, k.validity)) continue;
        ScratchScope demandFrame(strings);
        // copyFrom (I-3): the integration mints templates and names.
        const StrSpan compoundView = mb.templateInterner.decodeView(k.orig);
        const ScratchString compound = ScratchString::copyFrom(strings, compoundView.ptr, compoundView.len);
        const StrSpan scopeView = mb.nameMap.decodeView(k.validity);
        const ScratchString scope = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
        // Every argument of the compound is fixed: the sorted-unique run is
        // prepareIntegration's unchangeable set, as for a CNFE premise.
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = gl::sortUniqueSpans(args,
            getArgsSpans(StrSpan(compound), args, ExecutionParameters::MAX_ARITY));
        RT_SCOPE_HERE("CONTRA_DEMAND_PREPARE");
        integrationProcessor.prepareIntegration(StrSpan(compound), args, argN, mb,
            StrSpan(scope), StrSpan("", 0));
    }
}

}
