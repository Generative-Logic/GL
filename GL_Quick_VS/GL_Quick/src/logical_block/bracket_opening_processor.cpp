/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "bracket_opening_processor.hpp"
#include "canonicalizer.hpp"
#include "../infra/diagnostics_log.hpp"
#include "../memory_infra/witness_names.hpp"

#include <cassert>
#include <cstring>
#include <mutex>

namespace gl {

/// @brief Bind inputs for the bracket opening.
/// @details Construction stores explicit references; block storage and all
/// invocation lifetimes remain with their owners.
/// @param definitions Borrowed compiled definitions (operator configs, the anchor); must outlive this component.
/// @param anchorInfo Borrowed anchor description of the batch; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer (the catcher facts' canonical forms); must outlive this component.
/// @return None; construction binds the supplied references.
BracketOpeningProcessor::BracketOpeningProcessor(const CompiledDefinitionRegistry& definitions,
    const ce::AnchorInfo& anchorInfo, Canonicalizer& canonicalizer)
    : definitions(definitions), anchorInfo(anchorInfo), canonicalizer(canonicalizer) {}

/// @brief Whether an installed rule is a bracket lemma; registers it the
///        first time.
///
/// @details
/// The install door's question (`CompactRuleProcessor::
/// installExpandedImplication`). A registered lemma text answers at once;
/// any other rule is analysed (`analyzeBracketLemma`) and, when it qualifies,
/// registered in the process-wide `BracketLemmaRegistry`. The first
/// registration of a lemma text writes one `[bracket lemma]` line to the run
/// diagnostics log.
///
/// @param rule The expanded rule text.
/// @return The lemma's registry position, or -1 when the rule is no bracket
///         lemma (both answers are results: most rules are none).
/// @invariant Mints nothing in any block; allocates nothing.
/// @see analyzeBracketLemma, BracketLemmaRegistry.
int32_t BracketOpeningProcessor::recordBracketLemma(StrSpan rule) const {
    BracketLemmaRegistry& registry = BracketLemmaRegistry::instance();
    const int32_t known = registry.find(rule);
    if (known >= 0) return known;
    BracketLemma parsed;
    if (!analyzeBracketLemma(rule, definitions, StrSpan(anchorInfo.name), parsed)) return -1;
    if (registry.add(parsed)) {
        // One buffered line; blocks install rules in parallel.
        constexpr char kPrefix[] = "[bracket lemma] rule=";
        constexpr int32_t kPrefixLength = static_cast<int32_t>(sizeof(kPrefix) - 1);
        char line[kPrefixLength + kBracketTextCap + 1];
        std::memcpy(line, kPrefix, static_cast<std::size_t>(kPrefixLength));
        std::memcpy(line + kPrefixLength, rule.ptr, static_cast<std::size_t>(rule.len));
        const int32_t length = kPrefixLength + rule.len;
        line[length] = '\n';
        std::lock_guard<std::mutex> lock(diagnosticsLogMutex());
        diagnosticsLog().write(line, length + 1);
        diagnosticsLog().flush();
    }
    const int32_t position = registry.find(rule);
    assert(position >= 0 && "recordBracketLemma: a registered lemma is found");
    return position;
}

/// @brief Whether a firing's head is forced: the bracket opening's decision
///        in the firing drain (D-881).
///
/// @details
/// Called by `HashRuleEvaluator::applyFiringRecords` for a head record whose
/// head the drain is about to deposit. A firing of any rule other than a
/// registered bracket lemma answers false at once, as does a firing outside a
/// block of a direct proof (a compressor node, a filter block: rule loads
/// outside the install door hold the lemma as an ordinary rule) or at a scope
/// other than the block's `main` (a case, a subproof, a reductio, an
/// integration trial). At `main` the four facts are read in their canonical
/// forms at the scope and bound to the lemma's premises (`bindBracketFacts`,
/// asserted). The head is not forced when the facts, as matched or canonical,
/// hold a witness a forced bracket head minted (`holdsBracketWitness`): a
/// bracket of an opening's own outputs would only re-expand what the opening
/// expanded. Nor when the bracket, a bracket and its commuted twin sharing
/// one text (`bracketText`), was opened at `main` already
/// (`LbMemory::bracketsOpened`). Otherwise the bracket is recorded, the head
/// is recorded as forced at `main` (`LbMemory::bracketForcedHeads`) and the
/// answer is true: the drain sets the forced flag on the head's signal. An
/// unforced firing is an ordinary firing.
///
/// @param mb   The block whose firing drain runs (single-threaded).
/// @param rec  A head firing record (not a marker, not a demand, not a
///             hypothesis head).
/// @param head The head the drain deposits.
/// @return True when the head is forced (both answers are results).
/// @invariant Mints only the bracket text and the head in the block; records
///            a bracket and a forced head only when it answers true.
/// @see holdsBracketWitness, bracketText, directProofChain.
bool BracketOpeningProcessor::forceBracketHead(Memory& mb, const FiringRecord& rec, StrSpan head) {
    const BracketLemmaRegistry& registry = BracketLemmaRegistry::instance();
    if (registry.count() == 0) return false;
    const int32_t position = registry.find(StrSpan(rec.originDeps[0].original));
    if (position < 0) return false;
    assert(!rec.isMarker && !rec.isOrdis2Demand && !rec.recursionHead
        && "forceBracketHead: a bracket lemma firing is an ordinary head firing");
    if (!directProofChain(mb)) return false;
    if (!equalSpans(StrSpan(rec.validityName), StrSpan("main", 4))) return false;
    const BracketLemma& lemma = registry.at(position);
    const int32_t depN = rec.originDeps.size();
    assert(depN == 1 + kBracketPremiseCount
        && "forceBracketHead: a bracket lemma firing cites its rule and its four facts");

    const unsigned slot = WorkerContext::coreId() >= 0
        ? static_cast<unsigned>(WorkerContext::coreId()) : scratchArenas().slotCount() - 1;
    ScratchArena& strings = scratchArenas().forSlot(slot);
    ScratchScope frame(strings);
    // The facts as matched and in their canonical forms at `main`: a copy the
    // hash engine matched through its class reads as its original.
    StrSpan matched[kBracketPremiseCount];
    StrSpan facts[kBracketPremiseCount];
    for (int32_t i = 1; i < depN; ++i) {
        const StrSpan fact(rec.originDeps[i].original);
        matched[i - 1] = fact;
        int32_t noLevels = 0;
        const CanonicalForm canonical = canonicalizer.canonicalFormAtScope(fact, StrSpan("main", 4), mb, strings,
            nullptr, noLevels, 0, false, false, false);
        facts[i - 1] = canonical.changed ? canonical.text
            : StrSpan(ScratchString::copyFrom(strings, fact.ptr, fact.len));
    }
    // No re-catch: a catcher that holds a witness a forced bracket head
    // minted, as matched or canonical, is not forced.
    if (holdsBracketWitness(mb, matched, kBracketPremiseCount)
        || holdsBracketWitness(mb, facts, kBracketPremiseCount)) return false;
    StrSpan values[kBracketBoundCap];
    const bool bound = bindBracketFacts(lemma, facts, kBracketPremiseCount, values);
    assert(bound && "forceBracketHead: the firing's facts instantiate the bracket lemma's premises");
    (void)bound;
    // One opening per bracket: a bracket and its commuted twin share their
    // text, and the first firing on it at `main` opens it.
    char bracket[kBracketRecordCap];
    const int32_t bracketLength = bracketText(lemma, values, bracket, kBracketRecordCap);
    const int64_t bracketEntry = packInt32Pair(mb.lbStateInterner.encode(StrSpan(bracket, bracketLength)),
        static_cast<int32_t>(NameMap::MAIN_ID));
    if (mb.lbMemory.bracketsOpened.contains(bracketEntry)) return false;
    mb.lbMemory.bracketsOpened.mint(bracketEntry);
    mb.lbMemory.bracketForcedHeads.mint(packInt32Pair(static_cast<int32_t>(mb.nameMap.encode(head)),
        static_cast<int32_t>(NameMap::MAIN_ID)));
    return true;
}

/// @brief Whether a deposit is a forced bracket head at the statement door
///        (D-881).
///
/// @details A forced head reaches the door from the internal mail at status 0
/// (the forced flag of D-527) at the block's `main`, its raw text the one the
/// firing drain recorded in `LbMemory::bracketForcedHeads`.
///
/// @param mb        The block.
/// @param rawHeadId The deposit's NameMap id as it entered the door, before
///                  any canonical rewrite.
/// @param scope     The deposit's scope (a minted NameMap id).
/// @param status    The deposit's status.
/// @return True when the deposit is a forced bracket head (both answers are
///         results).
/// @invariant Reads only; mints and allocates nothing.
/// @see noteBracketWitnesses, forceBracketHead.
bool BracketOpeningProcessor::forcedBracketHead(const Memory& mb, NameId rawHeadId, NameId scope, int status) {
    if (status != 0 || scope != NameMap::MAIN_ID || mb.lbMemory.bracketForcedHeads.empty()) return false;
    return mb.lbMemory.bracketForcedHeads.contains(packInt32Pair(static_cast<int32_t>(rawHeadId),
        static_cast<int32_t>(NameMap::MAIN_ID)));
}

/// @brief Record the witnesses a forced bracket head minted in one of its
///        disintegration products (D-881).
///
/// @details Every argument of @p product that is a forced witness name
/// (`classifyWitnessName`) and no argument of the disintegrated head is a
/// witness the forced disintegration minted; its NameMap id is recorded in
/// `LbMemory::bracketWitnesses`.
///
/// @param mb      The block (single-threaded: the statement door).
/// @param head    The disintegrated head, as the door disintegrated it.
/// @param product One product of its disintegration, registered (its
///                arguments are interned; asserted for a recorded witness).
/// @return Nothing.
/// @invariant Mints no NameMap name; idempotent.
/// @see holdsBracketWitness, forcedBracketHead.
void BracketOpeningProcessor::noteBracketWitnesses(Memory& mb, StrSpan head, StrSpan product) {
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    const int32_t headArgumentN = getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY);
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t argumentN = getArgsSpans(product, arguments, ExecutionParameters::MAX_ARITY);
    for (int32_t j = 0; j < argumentN; ++j) {
        if (classifyWitnessName(arguments[j], false).kind != WitnessNameKind::Forced) continue;
        bool ofHead = false;
        for (int32_t h = 0; h < headArgumentN && !ofHead; ++h) ofHead = equalSpans(headArguments[h], arguments[j]);
        if (ofHead) continue;
        const NameId id = mb.nameMap.lookup(arguments[j]);
        assert(id != 0 && "noteBracketWitnesses: a registered product's witness is interned");
        mb.lbMemory.bracketWitnesses.mint(id);
    }
}

/// @brief Whether facts hold a witness a forced bracket head minted
///        (D-881).
///
/// @details Every argument of every fact is looked up in the block's
/// `NameMap` (non-minting) and probed in `LbMemory::bracketWitnesses`. A name
/// the block never interned is no such witness.
///
/// @param mb    The block.
/// @param facts The facts, bare (any lifetime; not copied).
/// @param factN Their number.
/// @return True when an argument of a fact is a recorded witness (both
///         answers are results).
/// @invariant Mints nothing; allocates nothing; false at once while the block
///            records no witness.
/// @see noteBracketWitnesses, forceBracketHead.
bool BracketOpeningProcessor::holdsBracketWitness(Memory& mb, const StrSpan* facts, int32_t factN) {
    const ColdHashSet<PodKeyStore<int32_t>>& witnesses = mb.lbMemory.bracketWitnesses;
    if (witnesses.empty()) return false;
    for (int32_t f = 0; f < factN; ++f) {
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t argumentN = getArgsSpans(facts[f], arguments, ExecutionParameters::MAX_ARITY);
        for (int32_t j = 0; j < argumentN; ++j) {
            const NameId id = mb.nameMap.lookup(arguments[j]);
            if (id != 0 && witnesses.contains(id)) return true;
        }
    }
    return false;
}

/// @brief Whether a block belongs to a conjecture's direct proof, its whole
///        chain included: the blocks where a bracket lemma is installed
///        (D-778).
///
/// @details
/// The bracket opening is a direct-proof technique: a block gets its
/// premises, opens a bracket and proves its goal. The premise-chain walk of
/// `ProofGridBuilder::recordTheoremSeeding` marks every premise block (the
/// shared anchor block included) and the goal block it creates
/// (`Memory::directProofBlock`); no other creation site does. The answer is
/// an allowlist over that kind: @p mb must carry the mark, and so must every
/// block above it up to the root, the block with no parent and an empty key
/// that the walk starts below. The root itself, induction step and zero
/// blocks, contradiction blocks, every block below one of them, theorem-store
/// blocks and compressor nodes answer false.
///
/// @param mb The block.
/// @return True when @p mb and every block above it below the root were
///         created for a conjecture's direct proof (both answers are
///         results).
/// @invariant Reads creation-time flags and parent pointers only; mints and
///            allocates nothing; every marked block has a parent (asserted).
/// @see Memory::directProofBlock, forceBracketHead,
///      CompactRuleProcessor::installExpandedImplication.
bool BracketOpeningProcessor::directProofChain(const Memory& mb) {
    const Memory* block = &mb;
    if (!block->directProofBlock) return false;
    while (block->directProofBlock) {
        assert(block->parentMemory != nullptr && "directProofChain: a direct-proof block lies below the root");
        block = block->parentMemory;
    }
    // The first unmarked block on the way up must be the root.
    return block->parentMemory == nullptr && block->exprKeyView().len == 0;
}

}
