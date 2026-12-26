/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "bracket_opening_processor.hpp"
#include "canonicalizer.hpp"
#include "canonical_template_matcher.hpp"
#include "../infra/diagnostics_log.hpp"

#include <cassert>
#include <mutex>

namespace gl {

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
    if (!analyzeBracketLemma(rule, definitions, anchorInfo.nameSpan(), parsed)) return -1;
    if (registry.add(parsed)) {
        // One buffered line; blocks install rules in parallel.
        char line[21 + kBracketTextCap + 1];
        FixedTextWriter writer{ line, static_cast<int32_t>(sizeof(line)) };
        writer.append(StrSpan("[bracket lemma] rule=", 21));
        writer.append(rule);
        writer.appendChar('\n');
        std::lock_guard<std::mutex> lock(diagnosticsLogMutex());
        diagnosticsLog().write(line, writer.length);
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

    ScratchArena& strings = workerStringScratch();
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

}
