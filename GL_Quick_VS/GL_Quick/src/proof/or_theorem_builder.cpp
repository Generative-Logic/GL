/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "or_theorem_builder.hpp"
namespace gl {
/// @brief Bind the or theorem builder operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param fullTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param globalTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param orBuiltByPair Borrowed std::vector interface or state; must outlive this component.
/// @param orInRunScannedRows Borrowed std::vector interface or state; must outlive this component.
/// @param orPairsFromHeadSwitch Borrowed std::vector interface or state; must outlive this component.
/// @param orRuleCompiler Borrowed OrRuleCompiler interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param theoremListMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param theoremPublisher Borrowed TheoremPublisher interface or state; must outlive this component.
/// @param orInRunCompanions Existing shared state or operation interface, borrowed for this component lifetime.
/// @param scopeLifecycle Existing shared state or operation interface, borrowed for this component lifetime.
/// @param deactivationSweepOwed Existing shared state or operation interface, borrowed for this component lifetime.
/// @return None; construction binds the supplied references.
OrTheoremBuilder::OrTheoremBuilder(const CompiledDefinitionRegistry& definitions, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& fullTheoremList, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& globalTheoremList, std::map<std::pair<std::string, std::string>, std::string>& orBuiltByPair, std::unordered_set<std::string>& orInRunScannedRows, std::vector<std::pair<std::string, std::string>>& orPairsFromHeadSwitch, OrRuleCompiler& orRuleCompiler, const ProverParameters& parameters, ProofHistory& proofHistory, std::mutex& theoremListMutex, TheoremPublisher& theoremPublisher, std::unordered_set<std::string>& orInRunCompanions, ScopeLifecycle& scopeLifecycle, bool& deactivationSweepOwed) : definitions(definitions), fullTheoremList(fullTheoremList), globalTheoremList(globalTheoremList), orBuiltByPair(orBuiltByPair), orInRunScannedRows(orInRunScannedRows), orPairsFromHeadSwitch(orPairsFromHeadSwitch), orRuleCompiler(orRuleCompiler), parameters(parameters), proofHistory(proofHistory), theoremListMutex(theoremListMutex), theoremPublisher(theoremPublisher) , orInRunCompanions(orInRunCompanions), scopeLifecycle(scopeLifecycle), deactivationSweepOwed(deactivationSweepOwed) {}


/// @brief Move a disintegrated implication's negated premises behind its
///        other premises, each variable bound at its first use.
///
/// @details
/// An or theorem is read off a proved implication: each negated premise
/// that binds no variable is a disjunct besides the head. The order of an
/// implication's premises does not change what it states, as long as every
/// variable is bound before it is used: `!a(x) → (p(x) → h(x))` states the
/// same as `p(x) → (!a(x) → h(x))`. So the head switch and the fold first
/// reshuffle the chain: the anchor link stays first, the other non-negated
/// links follow in their order, and the negated links come last, in their
/// order. Each variable the chain binds is then bound at the first link of
/// the new order whose premise mentions it; a variable no premise mentions
/// stays at its own link. The bound variables are then renamed so that they
/// appear in the new text in the order in which the chain bound them (the
/// first one to appear takes the first bound name, and so on), and every
/// binder list follows that order: the text is in the first-appearance
/// numbering the compiler gives a theorem's compact, so a broadcast or
/// theorem expands to its own registered text. The head is renamed with the
/// premises. A chain whose negated links already follow every other link is
/// returned unchanged, so a theorem written that way keeps its exact text.
///
/// @param chain A chain from `ce::disintegrateImplication`: per link the
///        premise text, the variables bound at the link and the premise's
///        free variables. Its first link is the anchor, never negated.
/// @param head  The chain's head, from the same call.
/// @return The reshuffled chain, in the same format, and the renamed head.
/// @invariant Every variable bound in @p chain is bound exactly once in the
///            result, never at a link after one whose premise uses it.
/// @see OrTheoremBuilder::headSwitchOne — the license and the companion.
/// @see OrTheoremBuilder::constructOrTheorem — the fold.
std::pair<std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>>, std::string>
moveNegatedPremisesLast(
    const std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>>& chain,
    const std::string& head) {
    assert(!chain.empty() && "moveNegatedPremisesLast: a theorem chain starts with its anchor link");
    const auto isNegated = [&chain](std::size_t link) {
        const std::string& premise = std::get<0>(chain[link]);
        return !premise.empty() && premise[0] == '!';
    };
    assert(!isNegated(0) && "moveNegatedPremisesLast: the anchor link is never negated");

    std::vector<std::size_t> order;
    order.reserve(chain.size());
    order.push_back(0);
    for (std::size_t link = 1; link < chain.size(); ++link)
        if (!isNegated(link)) order.push_back(link);
    for (std::size_t link = 1; link < chain.size(); ++link)
        if (isNegated(link)) order.push_back(link);
    bool alreadyLast = true;
    for (std::size_t position = 0; position < order.size(); ++position)
        if (order[position] != position) alreadyLast = false;
    if (alreadyLast) return {chain, head};

    // Each bound variable, in the chain's binding order, with its position
    // in the new order: the first link whose premise mentions it, else its
    // own link.
    std::vector<std::pair<std::string, std::size_t>> placement;
    for (std::size_t link = 0; link < chain.size(); ++link) {
        for (const std::string& variable : std::get<1>(chain[link])) {
            std::size_t position = 0;
            while (position < order.size() && std::get<2>(chain[order[position]]).count(variable) == 0)
                ++position;
            if (position == order.size())
                position = static_cast<std::size_t>(std::find(order.begin(), order.end(), link) - order.begin());
            placement.emplace_back(variable, position);
        }
    }

    // The argument tokens of a text, in order: the comma-separated entries of
    // its `[...]` lists (nested binder names included; they are never bound
    // by the chain itself).
    const auto forEachArgument = [](const std::string& text, const auto& visit) {
        for (std::size_t i = 0; i < text.size(); ++i) {
            if (text[i] != '[' && text[i] != ',') continue;
            std::size_t end = i + 1;
            while (end < text.size() && text[end] != ',' && text[end] != ']') ++end;
            visit(i + 1, end);
            i = end - 1;
        }
    };
    std::set<std::string> bound;
    for (const auto& [variable, home] : placement) bound.insert(variable);
    std::vector<std::string> appearance;
    std::set<std::string> seen;
    for (std::size_t position = 0; position < order.size(); ++position) {
        const std::string& premise = std::get<0>(chain[order[position]]);
        forEachArgument(premise, [&](std::size_t from, std::size_t to) {
            const std::string token = premise.substr(from, to - from);
            if (bound.count(token) != 0 && seen.insert(token).second) appearance.push_back(token);
        });
    }
    for (const auto& [variable, home] : placement)
        if (seen.insert(variable).second) appearance.push_back(variable);
    assert(appearance.size() == placement.size() && "moveNegatedPremisesLast: every bound variable is renamed once");
    // The i-th variable to appear takes the i-th bound name.
    std::map<std::string, std::string> names;
    for (std::size_t i = 0; i < appearance.size(); ++i) names[appearance[i]] = placement[i].first;
    const auto rename = [&](const std::string& text) {
        std::string renamed;
        renamed.reserve(text.size());
        std::size_t copied = 0;
        forEachArgument(text, [&](std::size_t from, std::size_t to) {
            const auto found = names.find(text.substr(from, to - from));
            if (found == names.end()) return;
            renamed.append(text, copied, from - copied);
            renamed += found->second;
            copied = to;
        });
        renamed.append(text, copied, std::string::npos);
        return renamed;
    };

    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> result;
    result.reserve(chain.size());
    for (std::size_t position = 0; position < order.size(); ++position) {
        const auto& link = chain[order[position]];
        std::vector<std::string> variables;
        for (const std::string& variable : appearance) {
            const auto home = std::find_if(placement.begin(), placement.end(),
                [&variable](const auto& entry) { return entry.first == variable; });
            if (home->second == position) variables.push_back(names.at(variable));
        }
        std::set<std::string> freeVariables;
        for (const std::string& variable : std::get<2>(link)) {
            const auto found = names.find(variable);
            freeVariables.insert(found == names.end() ? variable : found->second);
        }
        result.emplace_back(rename(std::get<0>(link)), std::move(variables), std::move(freeVariables));
    }
    return {result, rename(head)};
}

namespace {

/// @brief Reassemble a disintegrated implication chain and its head into
///        a nested implication string.
///
/// @details Builds `(>[v1,...]premise head)` from the last link back to
/// the anchor link, matching the exact format emitted by `headSwitchOne`.
/// @param chain Disintegrated implication links (premise, bound variables,
///        free variables).
/// @param head Implication head text.
/// @return Reassembled implication string; returns @p head when @p chain
///         is empty.
/// @invariant Pure; preserves every binder list and premise text verbatim.
/// @see moveNegatedPremisesLast — produces reshuffled chains.
std::string rebuildImplicationChain(
    const std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>>& chain,
    const std::string& head) {
    std::string rebuilt = head;
    for (std::size_t i = chain.size(); i-- > 0; ) {
        const auto& link = chain[i];
        const std::vector<std::string>& vars = std::get<1>(link);
        std::string vStr;
        for (std::size_t v = 0; v < vars.size(); ++v) {
            if (v > 0) vStr += ",";
            vStr += vars[v];
        }
        rebuilt = "(>[" + vStr + "]" + std::get<0>(link) + rebuilt + ")";
    }
    return rebuilt;
}

/// @brief Return an implication with its negated premises moved behind its
///        other premises in first-appearance variable numbering.
///
/// @details Disintegrates @p theorem, reshuffles its chain with
/// `moveNegatedPremisesLast`, and reassembles it with `rebuildImplicationChain`
/// so canonical pair keys compare both directions of a head switch in the same
/// premise order (`D-1195`).
/// @param theorem Implication theorem text to straighten.
/// @param configurations Read-only compiled core-expression configurations.
/// @return Straightened implication text.
/// @invariant Pure; an implication whose negated premises are already last
///            keeps its exact text.
/// @see OrTheoremBuilder::constructOrTheoremsFromPairs,
///      OrTheoremBuilder::constructOrTheoremsInRun.
std::string straightenImplication(
    const std::string& theorem,
    const ce::CoreExpressionMap& configurations) {
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> written;
    const std::string writtenHead = ce::disintegrateImplication(theorem, written, configurations);
    const auto reshuffled = moveNegatedPremisesLast(written, writtenHead);
    return rebuildImplicationChain(reshuffled.first, reshuffled.second);
}

}  // namespace

std::string OrTheoremBuilder::headSwitchOne(const std::string& theorem) const {
    // Stateless head-switch (contrapositive) construction. The negated
    // premises first move behind the other premises; the chain then licenses
    // the switch when its last premise is negated and binds no variable, and
    // the rebuilt implication is returned; otherwise an empty string.
    std::vector<std::tuple<std::string, std::vector<std::string>,
                           std::set<std::string>>> written;
    const std::string writtenHead = ce::disintegrateImplication(theorem, written, this->definitions.configurations());
    const auto reshuffled = moveNegatedPremisesLast(written, writtenHead);
    const auto& chain = reshuffled.first;
    const std::string& head = reshuffled.second;

    int negIdx = -1;
    for (int i = (int)chain.size() - 1; i >= 0; --i) {
        const std::string& prem = std::get<0>(chain[i]);
        if (!prem.empty() && prem[0] == '!') {
            if (std::get<1>(chain[i]).empty()) negIdx = i;
            break;
        }
    }
    if (negIdx < 0) return std::string();
    // The negated premises stand last, so the one found is the last link:
    // the negated head takes its place, after every binder.
    assert(negIdx == (int)chain.size() - 1 && "headSwitchOne: the switched premise is the last link");

    const std::string& negPrem = std::get<0>(chain[negIdx]);
    std::string newHead = negPrem.substr(1);
    // Negate the old head; an already-negated head loses its `!` instead
    // (double-negation cancellation — GL has no universal `!!` normalizer,
    // and a raw `!!(...)` premise breaks every downstream compiled-core
    // consumer).
    std::string newPrem = (!head.empty() && head[0] == '!')
        ? head.substr(1)
        : "!" + head;

    auto switched = chain;
    std::get<0>(switched[negIdx]) = newPrem;
    return rebuildImplicationChain(switched, newHead);
}

/// @brief Fold a proved hypothesis-chain theorem into a compiled
        /// n-ary OR theorem and register its `or<N>` compact.
        ///
        /// @details
        /// Disintegrates @p existenceThm, moves its negated premises
        /// behind the other premises (`moveNegatedPremisesLast`, as the
        /// head switch does) and folds EVERY negated premise that then
        /// binds no variable into the OR head: classically
        /// `!d_1 → (!d_2 → h)` is equivalent to `d_1 ∨ d_2 ∨ h`, so a
        /// chain with K binder-free negated premises yields K+1 disjuncts
        /// — each folded premise un-negated, the head last, all in chain
        /// order and TRUE polarity (a negated head stays a negated
        /// disjunct). A negated premise that binds variables stays a
        /// shared premise: folding it would orphan its binder. Non-negated
        /// premises survive as the reassembled theorem's premise chain.
        ///
        /// The u_-canonical ordered element list is the or-operator's
        /// registry identity: an existing `or`-category entry with the
        /// identical element vector is reused (I-23); otherwise a fresh
        /// `or<orCounter>` is minted into `compiledExpressions` +
        /// `coreExpressionMap`.
        ///
        /// @param existenceThm  The proved direction; supplies premises,
        ///        folded disjuncts, and the head disjunct.
        /// @param companionThm  The head-switched companion; recorded by
        ///        the caller as parent reference only — not consulted for
        ///        construction.
        /// @return The reassembled OR theorem with compiled `(or<N>[…])`
        ///         head, or the empty string when the chain carries no
        ///         binder-free negated premise (caller asserts against
        ///         this for licensed pairs).
        /// @invariant Single-threaded seam — runs post-`prove()` only.
        /// @see `constructOrTheoremsFromPairs` — the walking caller.
        /// @see `headSwitchOne` — pair producer.
std::string OrTheoremBuilder::constructOrTheorem(
    const std::string& existenceThm, const std::string& companionThm) {

    // Disintegrate both theorems
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> written1, chain2;
    const std::string writtenHead1 = ce::disintegrateImplication(existenceThm, written1, this->definitions.configurations());
    std::string head2 = ce::disintegrateImplication(companionThm, chain2, this->definitions.configurations());
    // The fold reads the same reshuffled chain as the head switch.
    const auto reshuffled1 = moveNegatedPremisesLast(written1, writtenHead1);
    const auto& chain1 = reshuffled1.first;
    const std::string head1 = reshuffled1.second;

    // Existence theorem: chain has shared premises + one or more binder-free
    // negated premises (!d_1, !d_2, ...), head = the last disjunct.

    // Every binder-free negated premise is a disjunct of the OR:
    // classically  !d_1 → (!d_2 → h)  ⟺  d_1 ∨ d_2 ∨ h, so the whole
    // hypothesis chain folds into one n-ary OR head. A negated premise
    // that binds variables cannot fold — its binder would orphan (the
    // or head's arguments must be bound by the surviving premise links)
    // — so it stays a shared premise.
    std::vector<int> foldedIdxs;
    for (std::size_t i = 1; i < chain1.size(); ++i) {
        const std::string& prem = std::get<0>(chain1[i]);
        if (!prem.empty() && prem[0] == '!' && std::get<1>(chain1[i]).empty()) {
            foldedIdxs.push_back((int)i);
        }
    }
    if (foldedIdxs.empty()) return "";

    // Build disjuncts in their TRUE polarity, chain order, head LAST.
    // A premise disjunct is the un-negated form of its negated premise;
    // the head enters VERBATIM — a negated head stays a negated disjunct.
    // Registered or-elements carry each disjunct's real sign; every
    // expansion negates elements with double-negation cancellation.
    // Storing only the positive core would flip a negated disjunct's
    // sign on round-trip and register a FALSE or theorem
    // ((a=b) OR (c=d) instead of (a=b) OR !(c=d)).
    std::vector<std::string> disjuncts;
    disjuncts.reserve(foldedIdxs.size() + 1);
    for (int idx : foldedIdxs) {
        disjuncts.push_back(std::get<0>(chain1[idx]).substr(1));  // strip !
    }
    disjuncts.push_back(head1);

    // Collect unique args across all disjuncts (ordered by first appearance)
    std::vector<std::string> orArgs;
    {
        std::set<std::string> seen;
        for (const std::string& d : disjuncts) {
            for (const auto& a : ce::getArgs(d)) {
                if (seen.insert(a).second) orArgs.push_back(a);
            }
        }
    }

    // Build the u_-canonical elements FIRST — the canonical body of the
    // element list is the or-operator's registry identity (I-323).
    std::map<std::string, std::string> argToU;
    for (std::size_t i = 0; i < orArgs.size(); ++i) {
        argToU[orArgs[i]] = "u_" + std::to_string(i + 1);
    }
    std::vector<std::string> elems;
    elems.reserve(disjuncts.size());
    for (const std::string& d : disjuncts) {
        elems.push_back(ce::replaceKeysInString(d, argToU));
    }

    // Registry dedup-or-mint through the one shared site: the or of this
    // canonical body (I-323), whose stored disjunct order may differ, so
    // the instance args below follow its signature through the returned
    // positions.
    std::vector<int> orArgumentPositions;
    const std::string orCoreName =
        orRuleCompiler.findOrMintOrOperator(elems, static_cast<int>(orArgs.size()), nullptr, &orArgumentPositions);

    // Build compiled OR head: (or0[actual_args])
    std::string compiledOrHead = "(" + orCoreName + "[";
    for (std::size_t i = 0; i < orArgs.size(); ++i) {
        if (i > 0) compiledOrHead += ",";
        compiledOrHead += orArgs[static_cast<std::size_t>(orArgumentPositions[i]) - 1];
    }
    compiledOrHead += "])";

    {
        // Report the De Morgan base form `expandToBaseForm` writes: each
        // disjunct negated with double-negation cancellation, two children
        // per conjunction, nested to the left.
        const auto negated = [](const std::string& d) {
            return (!d.empty() && d[0] == '!') ? d.substr(1) : "!" + d;
        };
        std::string conjunction = negated(disjuncts[0]);
        for (std::size_t i = 1; i < disjuncts.size(); ++i) {
            conjunction = "(&" + conjunction + negated(disjuncts[i]) + ")";
        }
        std::cout << "OR compiled: !" << conjunction << " -> " << compiledOrHead << std::endl;
    }

    // Build the shared premises (everything except the folded negated premises)
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> sharedChain;
    for (std::size_t i = 0; i < chain1.size(); ++i) {
        if (std::binary_search(foldedIdxs.begin(), foldedIdxs.end(), (int)i)) continue;
        sharedChain.push_back(chain1[i]);
    }

    // Reassemble with compiled OR head
    std::string result = compiledOrHead;
    for (std::size_t i = sharedChain.size(); i-- > 0; ) {
        const auto& [expr, args, _] = sharedChain[i];
        std::string joined;
        for (std::size_t j = 0; j < args.size(); ++j) {
            if (j > 0) joined += ',';
            joined += args[j];
        }
        result = "(>[" + joined + "]" + expr + result + ")";
    }

    return result;
}

/// @brief Construct every OR theorem licensed by the head-switch pairs
/// against the CURRENT `globalTheoremList`, register each in the global
/// registries, and report the parents it subsumes.
///
/// @details
/// Walks `orPairsFromHeadSwitch` — one `(theorem, companion)` pair per
/// proved theorem whose straightened shape carries a binder-free negated
/// premise (`headSwitchOne`). A SINGLE proved direction licenses the
/// disjunction: classically `!d_1 → (!d_2 → h)` is equivalent to
/// `d_1 ∨ d_2 ∨ h`, and every other direction is derivable from it, so
/// the companion's own proof is never required — it is recorded only as
/// the or-theorem row's second parent reference.
///
/// A pair whose source theorem is no longer in `globalTheoremList` is
/// skipped — compression pruning and vacuity retraction remove rows
/// between the pair walk and this call, and both removals are defined
/// pipeline states, not failures. Mirror pairs `(x, y)` and `(y, x)`
/// describe the same disjunction; the canonical (min, max) disjunct-set
/// dedup constructs it once.
///
/// @param consumedParents Out-parameter accumulating the proved parent
///        theorems subsumed by a constructed OR; the caller drops them
///        from the saved theorem files.
/// @return The constructed OR theorems in compiled form, in pair order.
/// @invariant Single-threaded seam — must run after `prove()` has joined.
/// @see `constructOrTheorem` — per-pair OR builder.
/// @see `headSwitchOne` — pair producer.
std::vector<std::string> OrTheoremBuilder::constructOrTheoremsFromPairs(
    std::set<std::string>& consumedParents) {

    std::vector<std::string> orTheorems;

    std::unordered_set<std::string> provedSet;
    for (const auto& t : this->globalTheoremList)
        provedSet.insert(std::get<0>(t));

    std::set<std::pair<std::string, std::string>> walkEmitted;

    for (const auto& pr : this->orPairsFromHeadSwitch) {
        const std::string& exist = pr.first;
        const std::string& comp = pr.second;

        // Source theorem pruned by compression or retracted as vacuous —
        // a defined pipeline state; the pair no longer licenses an OR.
        if (!provedSet.count(exist)) continue;

        // (exist, comp) and (comp, exist) describe the same OR (mirror
        // reformulations of one another). Straighten both sides because
        // headSwitchOne leaves comp unstraightened when the old head was
        // negated and another negated premise precedes it; then canonicalize
        // by lexicographically sorting the pair.
        const std::string straightExist =
            straightenImplication(exist, this->definitions.configurations());
        const std::string straightComp =
            straightenImplication(comp, this->definitions.configurations());
        const std::pair<std::string, std::string> pairKey(
            std::min(straightExist, straightComp), std::max(straightExist, straightComp));
        if (!walkEmitted.insert(pairKey).second) {
            std::cout << "OR variant skipped (duplicate disjunct-set already constructed)"
                      << std::endl;
            continue;
        }

        // Cross-seam idempotence: an or built in-run is recovered from the
        // shared ledger — reconstructing from THIS pair's side could mint
        // the mirrored operator. A ledger miss constructs and registers as
        // before. Either way the subsumption bookkeeping and the return
        // vector fire, so the export caller still writes the or row and
        // drops its parents from the saved files.
        std::string orThm;
        const auto built = orBuiltByPair.find(pairKey);
        if (built != orBuiltByPair.end()) {
            orThm = built->second;
            // The or theorem has left the list: the compressor removed it
            // (the surviving theorems, this parent among them, give each of
            // its exclusion steps, D-712) or it was retracted as vacuous.
            // The pair then licenses no or and the parent stays in the list.
            if (provedSet.count(orThm) == 0) {
                std::cout << "OR theorem compressed out, parent kept: " << orThm << std::endl;
                continue;
            }
            std::cout << "OR theorem already constructed in-run: " << orThm << std::endl;
        } else {
            orThm = constructOrTheorem(exist, comp);
            assert(!orThm.empty()
                && "constructOrTheoremsFromPairs: pair source must carry a negated premise");
            orBuiltByPair.emplace(pairKey, orThm);
            if (theoremPublisher.appendGlobalTheorem(orThm, "or theorem", exist, comp)) {
                this->fullTheoremList.emplace_back(orThm, "or theorem", exist, comp);
                std::cout << "OR theorem constructed: " << orThm << std::endl;
            }
        }
        orTheorems.push_back(orThm);

        consumedParents.insert(exist);
        std::cout << "  parent removed (subsumed by OR): " << exist << std::endl;
        if (provedSet.count(comp)) {
            consumedParents.insert(comp);
            std::cout << "  parent removed (subsumed by OR): " << comp << std::endl;
        }
    }

    return orTheorems;
}

/// @brief Filter post-compression OR theorems to those not already written by
///        `saveProvedTheoremsFiltered` and deduplicate repeated entries.
///
/// @details
/// An OR theorem constructed in-run (`constructOrTheoremsInRun`) enters
/// `globalTheoremList`, survives compression as a non-external entry in
/// @p survivingTheorems, and is written to `theorems.txt` and
/// `compiled_theorems.txt` by `TheoremPublisher::saveProvedTheoremsFiltered`.
/// Because `constructOrTheoremsFromPairs` still returns every surviving OR
/// theorem so its parents are consumed, appending its return vector verbatim
/// would write in-run OR theorems twice. This helper seeds an already-saved
/// set from the non-external entries of @p survivingTheorems and returns only
/// the unseen entries of @p orTheorems in input order.
///
/// @param orTheorems Compiled OR theorems returned by `constructOrTheoremsFromPairs`.
/// @param survivingTheorems Post-compression survivors passed to `saveProvedTheoremsFiltered`.
/// @param survivingExternalSet Surviving external theorems skipped by `saveProvedTheoremsFiltered`.
/// @return Subset of @p orTheorems not yet written, deduplicated in input order.
/// @invariant Pure; preserves the relative order of @p orTheorems.
/// @see `constructOrTheoremsFromPairs`, `TheoremPublisher::saveProvedTheoremsFiltered`.
std::vector<std::string> OrTheoremBuilder::filterUnsavedOrTheorems(
    const std::vector<std::string>& orTheorems,
    const std::vector<std::string>& survivingTheorems,
    const std::unordered_set<std::string>& survivingExternalSet) {
    std::unordered_set<std::string> alreadySaved;
    alreadySaved.reserve(survivingTheorems.size() + orTheorems.size());
    for (const std::string& thm : survivingTheorems) {
        if (survivingExternalSet.count(thm) == 0) alreadySaved.insert(thm);
    }
    std::vector<std::string> unsaved;
    unsaved.reserve(orTheorems.size());
    for (const std::string& ot : orTheorems) {
        if (alreadySaved.insert(ot).second) unsaved.push_back(ot);
    }
    return unsaved;
}

/// @brief In-run OR-theorem construction and broadcast — the A16
/// Phase 2 seam.
///
/// @details
/// Runs on the phase-4 barrier of every `proveKernel` iteration
/// (single-threaded, post-`pool.join()`, after the vacuous-theorem
/// retraction sweep). Walks `globalTheoremList` for rows not yet in
/// `orInRunScannedRows`; per new row, `headSwitchOne` licenses the
/// or (a straightened shape with a binder-free negated premise),
/// `constructOrTheorem` folds and registers the `or<N>` compact
/// (I-23 registry dedup), and the or theorem is registered via
/// `appendGlobalTheorem(or, "or theorem", row, companion)` +
/// `fullTheoremList`.
///
/// The broadcast rides the existing D-76 deferred-compaction drain:
/// `recordPendingCompaction` queues the or theorem, the drain this
/// seam feeds compiles it to its implication compact and merges it
/// into the root's mailOut with an empty level set, and every LB
/// installs it through the status-3 rule door two iterations later.
/// Where the rule's premises hold it fires, the `(or<N>[…])` head
/// deposits locally, disintegrates, and the cohort machinery opens
/// under its normal demand gates. A premise-free or theorem has no
/// implication-compact shape: it registers but is not broadcast.
///
/// Every broadcast or theorem also gets the `("theorem", [])` origin at
/// `main` in the root's mailOut, the documentation every other proved
/// theorem's broadcast carries (`updateGlobalSingleChapter`). Receivers
/// thereby hold a proved-theorem leaf for it besides the compaction's
/// compilation/expansion pair, which alone is a two-node cycle the
/// chapter walker (`buildStack`) cannot ground.
///
/// Idempotence is the string dedup in `appendGlobalTheorem`: a
/// mirror row scanned later — or the post-run export seam
/// (`constructOrTheoremsFromPairs`) — reconstructs the SAME or
/// string through the registry reuse, lands `false`, and neither
/// re-registers nor re-broadcasts. In compressor mode the seam is
/// a defined no-op: the compressor's internal re-derivation is a
/// redundancy probe whose theorem list must stay byte-identical to
/// the run it audits; the export seam constructs the ors on the
/// survivor list.
///
/// Every or theorem the seam registers records its companion in
/// `orInRunCompanions` and retires the companion's logic blocks
/// (`retireSubsumedCompanion`), setting `deactivationSweepOwed`. Only when
/// this seam retired at least one companion does it settle its own
/// `ScopeLifecycle::deactivateRecursively()` prune before exit; any unrelated
/// `deactivationSweepOwed` left from earlier theorem drains remains for
/// `ProofBarrier::finish`'s post-quiesce sweep before discharge (D-451,
/// `D-1133`).
///
/// @return Nothing.
/// @invariant Single-threaded seam — phase-4 barrier only; registry
///            mints (`compiledExpressions` / `coreExpressionMap` /
///            `orCounter`) are legal here for the same reason the
///            deferred-compaction drain's are (D-76).
/// @see `constructOrTheorem` — per-pair builder (registry dedup).
/// @see `constructOrTheoremsFromPairs` — the post-run export seam.
/// @see `recordPendingCompaction` — the broadcast queue.
/// @see `mergeTheoremOriginMailIntoRoot` — the documentation door.
/// @see `retireSubsumedCompanion` — the companion's retirement.
void OrTheoremBuilder::constructOrTheoremsInRun() {
    // Compressor re-derivation is a redundancy probe whose theorem list
    // must stay byte-identical to the run it audits; its ors are built by
    // the export seam on the survivor list. Defined mode branch.
    if (parameters.compressor_mode) return;

    std::vector<std::string> newRows;
    {
        std::lock_guard<std::mutex> lock(theoremListMutex);
        const uint64_t epoch = theoremPublisher.nonAppendMutationEpoch();
        if (epoch != scannedEpoch_ || globalTheoremList.size() < scannedWatermark_) {
            scannedWatermark_ = 0;
            scannedEpoch_ = epoch;
        }
        for (std::size_t i = scannedWatermark_; i < globalTheoremList.size(); ++i) {
            const auto& tpl = globalTheoremList[i];
            const std::string& thm = std::get<0>(tpl);
            // Proved-not-broadcast rows never feed the or construction —
            // the tier's contract is zero circulation; mark scanned so the
            // row is settled, then skip.
            if (std::get<1>(tpl) == "proved not broadcast") {
                orInRunScannedRows.insert(thm);
                continue;
            }
            if (orInRunScannedRows.insert(thm).second) newRows.push_back(thm);
        }
        scannedWatermark_ = globalTheoremList.size();
    }

    if (newRows.empty()) {
        orRuleCompiler.preMintReducedOrs();
        definitions.syncStaticImage();
        return;
    }

    // Documentation mail for this seam's broadcasts: the ("theorem", []) origin
    // at main that every other proved theorem's broadcast carries
    // (updateGlobalSingleChapter). Without it a receiver documents the or
    // theorem only through the compaction's compilation/expansion pair, a
    // two-node cycle the chapter walker cannot ground.
    Mail theoremOriginMail;

    bool retiredCompanion = false;
    for (const std::string& thm : newRows) {
        const std::string companion = headSwitchOne(thm);
        if (companion.empty()) continue;

        // Canonical pair gate: a mirror row scanned later describes the
        // SAME disjunction with mirrored element order — constructing it
        // would double-mint or<N> (mirrored orders are distinct registry
        // identities). Straighten both sides because headSwitchOne leaves
        // companion unstraightened when the old head was negated and another
        // negated premise precedes it.
        const std::string straightThm =
            straightenImplication(thm, this->definitions.configurations());
        const std::string straightCompanion =
            straightenImplication(companion, this->definitions.configurations());
        const std::pair<std::string, std::string> pairKey(
            std::min(straightThm, straightCompanion), std::max(straightThm, straightCompanion));
        if (orBuiltByPair.count(pairKey)) continue;

        const std::string orThm = constructOrTheorem(thm, companion);
        assert(!orThm.empty()
            && "constructOrTheoremsInRun: head-switched row must carry a negated premise");
        orBuiltByPair.emplace(pairKey, orThm);

        // String dedup: two DIFFERENT pairs can still fold to one or
        // theorem; the second registers nothing and broadcasts nothing.
        if (!theoremPublisher.appendGlobalTheorem(orThm, "or theorem", thm, companion)) continue;
        this->fullTheoremList.emplace_back(orThm, "or theorem", thm, companion);
        std::cout << "OR theorem constructed (in-run): " << orThm << std::endl;
        // The companion is subsumed by this or theorem from now on: a later
        // proof of it is neither registered nor broadcast, so its own logic
        // blocks have no work left and retire now.
        orInRunCompanions.insert(companion);
        theoremPublisher.retireSubsumedCompanion(companion);
        retiredCompanion = true;

        // Broadcast like any proved implication: the deferred-compaction
        // drain that follows this seam compiles the or theorem to its
        // implication compact and merges it into the root's mailOut (empty
        // level set; status-3 rule door at every receiver). A premise-free
        // or theorem has no implication-compact shape — registry+list only.
        // Respects per-MPL incubator_broadcast = false.
        bool incubatorBroadcastAllowed = true;
        if (parameters.incubator_mode) {
            std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> thmChain;
            const std::string thmHead = ce::disintegrateImplication(thm, thmChain, this->definitions.configurations());
            std::vector<std::string> thmKy;
            thmKy.reserve(thmChain.size());
            for (const auto& link : thmChain) thmKy.push_back(std::get<0>(link));
            incubatorBroadcastAllowed = this->definitions.allowsIncubatorBroadcast(thmKy, thmHead);
        }
        if (startsWith(orThm, "(>[", 3) && incubatorBroadcastAllowed) {
            theoremPublisher.recordPendingCompaction(orThm, /*kySize=*/0, /*coreId=*/-1);
            if (parameters.trackHistory) {
                proofHistory.addOrigin(theoremOriginMail.exprOriginMap,
                    ExpressionWithValidity(orThm, "main"),
                    std::make_pair(std::string("theorem"),
                                   std::vector<ExpressionWithValidity>()),
                    parameters.max_origin_per_expr);
            }
        }
    }

    theoremPublisher.mergeTheoremOriginMailIntoRoot(theoremOriginMail);

    // Only a retired companion's walk within this seam settles a
    // tree-wide prune here; any unrelated deactivationSweepOwed from earlier
    // theorem drains waits for ProofBarrier::finish's post-quiesce sweep
    // before the discharge loop (D-451, D-1133).
    if (retiredCompanion && deactivationSweepOwed) {
        deactivationSweepOwed = false;
        scopeLifecycle.deactivateRecursively();
    }

    // Close the reduced-or single-elimination closure over everything now
    // registered (including the ors this seam just minted) so the
    // single-exclusion emission's registry lookup can hard-assert on a
    // miss (D-268). Idempotent.
    orRuleCompiler.preMintReducedOrs();
    definitions.syncStaticImage();
}



}
