/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschraenkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "project_paths.hpp"
#include "compressor.hpp"
#include "compilation_state.hpp"
#include "compiler/definition_expansion.hpp"
#include "compiler/expression_parser.hpp"
#include "compiler/implication_builder.hpp"
#include "memory_infra/lb_deload.hpp"
#include "memory_infra/rule_index_staging.hpp"
#include "memory_infra/scratch_arena.hpp"
#include "proof/ordered_block_tasks.hpp"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <cassert>
#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <thread>

namespace gl {

    /// @brief Constructor — store references to the prover state and the
    /// full theorem list, seed the compact↔expanded mapping.
    ///
    /// @details
    /// `compactToExpanded` is populated up-front with the identity mapping
    /// (compact == expanded). The compressor's Phase 1 may overwrite some
    /// entries when it discovers that a theorem appears in the prover's
    /// `globalTheoremList` under an expanded form different from its
    /// compact one. The map ensures `runPhase2`'s output
    /// is in the same form the rest of the pipeline expects.
    ///
    /// @param analyzer Prover whose hash engine runs the Phase 1 blocks.
    /// @param all_theorems Full set of theorems to compress.
    /// @param theoremsFolder The batch's configured theorems folder (the
    ///        shortcut tree in shortcut mode); Phase 2 appends the removed
    ///        theorems to its `compressed_out_theorems.txt`.
    Compressor::Compressor(Prover& analyzer,
        const std::vector<std::string>& all_theorems,
        const std::filesystem::path& theoremsFolder)
        : analyzer(analyzer),
        all_theorems(all_theorems),
        theoremsFolder(theoremsFolder)
    {
        for (const std::string& theorem : this->all_theorems) {
            compactToExpanded[theorem] = theorem;
        }
    }

    /// @brief Top-level entry — run Phase 1 (graph extraction) then
    /// Phase 2 (greedy redundancy elimination).
    ///
    /// @details
    /// Prints progress banners between phases for the run-mode log; the
    /// banners are part of `run_modes`'s narrative and downstream log
    /// scrapers grep for them — do not silently change the text.
    /// Returns surviving expanded theorem strings in lexicographic order.
    ///
    /// @return Surviving theorem texts.
    std::vector<std::string> Compressor::run() {
        std::cout << "\n======================================" << std::endl;
        std::cout << "Starting Compressor Phase 1 (Hash Bursts)" << std::endl;
        std::cout << "======================================" << std::endl;
        const auto phase1Started = std::chrono::steady_clock::now();
        runPhase1();
        std::cout << "Compressor Phase 1 seconds: "
                  << std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - phase1Started).count()
                  << std::endl;

        std::cout << "\n======================================" << std::endl;
        std::cout << "Starting Compressor Phase 2 (Greedy Elimination)" << std::endl;
        std::cout << "======================================" << std::endl;
        const auto phase2Started = std::chrono::steady_clock::now();
        auto result = runPhase2();
        std::cout << "Compressor Phase 2 seconds: "
                  << std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - phase2Started).count()
                  << std::endl;
        return result;
    }

    /// @brief Create one independent proof block for a premise list and a
    /// goal.
    ///
    /// @details A root at level 0, active, keyed by @p key. The key holds no
    /// arguments, so the definition sets of the variables of the premises
    /// and the goal are recorded before anything is seeded at the node's main
    /// (I-267); a set- or relation-typed `=` among them integrates by
    /// extensionality, so its entity is made before the goal is seeded.
    /// @param prover The prover whose block store and registries hold the
    ///        block.
    /// @param key The block's expression key; neither empty nor an anchor.
    /// @param premises The premises the block will hold, anchor included.
    /// @param goal The statement the block will try to derive.
    /// @return The new block, released by `Prover::destroyCompressionBlock`.
    /// @invariant Compression is active (asserted); the premise list fits an
    ///            admission key (asserted).
    /// @see seedIndependentNode.
    Memory* createIndependentNode(Prover& prover, const std::string& key,
        const std::vector<std::string>& premises, const std::string& goal) {
        assert(prover.configuration().compressor_mode
            && "an independent node is made in compression mode");
        assert(!key.empty() && key.rfind("(Anchor", 0) != 0
            && "an independent node's key is neither empty nor an anchor");
        Memory* lb = prover.createCompressionBlock();
        lb->level    = 0;
        lb->isActive = true;
        lb->setExprKey(key);
        StrSpan leaves[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
        int32_t leafN = 0;
        for (const std::string& premise : premises) {
            assert(leafN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                && "independent node: premise chain exceeds MAX_ADMISSION_KEY_ELEMENTS");
            leaves[leafN++] = StrSpan(premise);
        }
        leaves[leafN++] = StrSpan(goal);
        prover.types().assignTheoremVarDefinitionSets(*lb, leaves, leafN);
        prover.types().ensureTypedEqualityEntityForTheorem(leaves, leafN);
        return lb;
    }

    /// @brief Install an independent node's rules and seed its premises and
    /// goal.
    ///
    /// @details One node's writes in their sequential order (one block's
    /// setup task, D-650): the rules except @p heldOutRule as implication
    /// rules with their statement rows, the binding to the shared source,
    /// the premises at status 1 and the goal at status 2.
    /// @param prover The prover whose installers write the node.
    /// @param lb The node, made by `createIndependentNode`.
    /// @param rules The rule theorems (MPL, structural operators
    ///        precompiled).
    /// @param ruleChains Each rule's premise chain, anchor included.
    /// @param ruleHeads Each rule's head.
    /// @param heldOutRule The index of the rule the node holds out, or
    ///        `rules.size()` when it holds none out.
    /// @param sharedRules The shared source holding @p rules, or null when
    ///        every rule is installed into the node itself.
    /// @param premises The node's premises, anchor included.
    /// @param goal The node's goal.
    /// @param seconds Receives the node's worker seconds (added).
    /// @return Nothing.
    /// @invariant The node's staging window is closed on entry and on exit
    ///            (asserted); the three rule lists have one length (asserted).
    /// @see createIndependentNode, TheoremStore::bindCompressionReader,
    ///      TheoremStore::bindWholePoolReader.
    void seedIndependentNode(Prover& prover, Memory& lb,
        const std::vector<std::string>& rules,
        const std::vector<std::vector<std::string>>& ruleChains,
        const std::vector<std::string>& ruleHeads,
        std::size_t heldOutRule, const TheoremStore* sharedRules,
        const std::vector<std::string>& premises, const std::string& goal,
        NodeSetupSeconds& seconds) {
        using PhaseClock = std::chrono::steady_clock;
        const auto secondsSince = [](PhaseClock::time_point started) {
            return std::chrono::duration<double>(PhaseClock::now() - started).count();
        };
        assert(ruleChains.size() == rules.size() && ruleHeads.size() == rules.size()
            && heldOutRule <= rules.size() && "independent node: one chain and head per rule");
        // Rule installs and goals keep level {0}; loaded premise STATEMENTS
        // are non-derived and carry the {-1} tier (transparent to level
        // accounting — the statement-levels contract).
        const int lvl0Run[1] = { 0 };
        const int lvlNonDerived[1] = { -1 };

        // No inference consumes the rule indexes during loading. Keep one
        // window across the input sequence and close it before seeding.
        assert(lb.ruleStagingArmDepth == 0);
        ++lb.ruleStagingArmDepth;
        for (std::size_t ruleIndex = 0; ruleIndex < rules.size(); ++ruleIndex) {
            if (ruleIndex == heldOutRule) continue;
            const auto ruleInstallStarted = PhaseClock::now();
            const std::string& rule = rules[ruleIndex];
            const std::string& head = ruleHeads[ruleIndex];
            const auto& chain = ruleChains[ruleIndex];

            StrSpan chainRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t chainRunN = 0;
            for (const std::string& s : chain) {
                assert(chainRunN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                    && "addToHashMemory chain run exceeds cap");
                chainRun[chainRunN++] = StrSpan(s);
            }
            RuleIndexOp inputPolicy;
            if (sharedRules) inputPolicy.kind = RuleIndexOp::Kind::Arrival;
            prover.hashRules().addToHashMemory(
                chainRun, chainRunN, StrSpan(head), nullptr, 0, lb, JoinRuleStore::kPoolAll, lvl0Run, 1, StrSpan(rule),
                prover.configuration().maxIterationNumberVariable,
                prover.configuration().standardMaxSecondaryNumber,
                false, prover.configuration().minNumOperatorsKey,
                StrSpan("implication", 11), false, StrSpan(rule),
                StrSpan("main", 4), inputPolicy);
            seconds.ruleInstall += secondsSince(ruleInstallStarted);

            // The rule load's statement row rides the one presence
            // convention: a row with its paired {-1} (non-derived) levels.
            // Site F stays blind to it in compressor mode (the scan is
            // compiled out there), so the proof engine's view is unchanged.
            const auto registrationStarted = PhaseClock::now();
            {
                const int64_t pkRule = packStatementKey(
                    lb.nameMap.encode(rule), lb.nameMap.encode("main"));
                lb.intStatementLevelsMap.assignSetRange(
                    pkRule, lvlNonDerived, lvlNonDerived + 1);
                ++lb.lbMemory.statementLevelsMutEpoch;
                upsertStatementKey(lb.intKnownStatements, pkRule,
                    /*local=*/true);
            }
            seconds.ruleRegistration += secondsSince(registrationStarted);
        }
        const auto ruleFlushStarted = PhaseClock::now();
        assert(lb.ruleStagingArmDepth == 1);
        --lb.ruleStagingArmDepth;
        gl::HashRuleIndex::closeRuleIndexStaging(lb);
        seconds.ruleInstall += secondsSince(ruleFlushStarted);
        if (sharedRules) {
            if (heldOutRule < rules.size())
                sharedRules->bindCompressionReader(lb, StrSpan(rules[heldOutRule]));
            else
                sharedRules->bindWholePoolReader(lb);
        }

        // Seed the premises and the goal.
        const auto seedingStarted = PhaseClock::now();
        assert(lb.ruleStagingArmDepth == 0);
        ++lb.ruleStagingArmDepth;

        // Insert premises as local fuel (status 1). A node neither
        // disintegrates nor integrates: in compression mode no witness of
        // any kind is minted, so a node derives its goal only by firing its
        // rules (D-662).
        for (const std::string& premise : premises) {
            const TransientOrigin origin{ true, OriginTag::premise, nullptr, 0 };
            prover.statements().addExprToMemoryBlock(
                premise, lb, -1, 1, lvlNonDerived, 1, origin, -1, -1,
                StrSpan("main", 4), false);
        }

        // Set the goal as the node's proof goal.
        prover.statements().addExprToMemoryBlock(
            goal, lb, -1, 2, lvl0Run, 1,
            TransientOrigin{ true, OriginTag::goal, nullptr, 0 },
            -1, -1, StrSpan("main", 4), true);

        assert(lb.ruleStagingArmDepth == 1);
        --lb.ruleStagingArmDepth;
        gl::HashRuleIndex::closeRuleIndexStaging(lb);
        // No anchor handling here: a compressor node holds no copied anchor,
        // so no rule binds a variable to the value of an anchor slot. A later
        // batch's block holds this batch's anchor as an external anchor, which
        // it never copies, and must be able to redo every step a compressor
        // node takes (D-718). The conjecture filter gives its check blocks
        // the copy afterwards (`ProofGridBuilder::handleCheckBlockAnchor`).
        seconds.seeding += secondsSince(seedingStarted);
    }

    /// @brief Is a theorem an anchor bridge `anchor ⇒ anchor`?
    ///
    /// @details The chain is the anchor alone and the head is a positive
    /// anchor (D-757).
    /// @param theorem The theorem or conjecture text.
    /// @param configurations The batch's compiled definitions.
    /// @return True iff @p theorem is an anchor bridge.
    /// @invariant Pure; the chain starts with an anchor (asserted).
    /// @see filterRedundantConjectures.
    bool isAnchorBridge(const std::string& theorem,
        const ce::CoreExpressionMap& configurations) {
        std::vector<std::tuple<std::string, std::vector<std::string>,
                               std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(theorem, chain, configurations);
        assert(!chain.empty() && std::get<0>(chain[0]).rfind("(Anchor", 0) == 0
            && "isAnchorBridge: a theorem starts with its anchor");
        return chain.size() == 1 && head.rfind("(Anchor", 0) == 0;
    }

    /// @brief The atoms of an anchor's definition, written with the anchor's
    /// arguments.
    ///
    /// @details The anchor expands once through its definition
    /// (`DefinitionExpansion::expandExpr`) and its conjunction splits into
    /// its conjuncts in leaf order (`DefinitionExpansion::collectConjuncts`);
    /// a check block holds them as facts beside the anchor
    /// (D-757).
    /// @param anchor The anchor as a conjecture states it.
    /// @param configurations The batch's configured definitions.
    /// @param definitions The batch's compiled definitions.
    /// @return The atoms in leaf order.
    /// @invariant Pure; @p anchor is a defined anchor and every conjunct of
    ///            its definition is a positive atom (asserted).
    /// @see redundancyChecks, ProofGridBuilder::handleCheckBlockAnchor.
    std::vector<std::string> anchorDefinitionFacts(const std::string& anchor,
        const ce::CoreExpressionMap& configurations, const CompiledExpressionMap& definitions) {
        assert(anchor.rfind("(Anchor", 0) == 0 && "anchorDefinitionFacts: an anchor expression");
        DefinitionExpansion expansion(configurations, definitions);
        const std::string body = expansion.expandExpr(anchor);
        assert(body != anchor && "anchorDefinitionFacts: the anchor has a definition");
        std::vector<std::string> conjuncts;
        DefinitionExpansion::collectConjuncts(body, configurations, conjuncts);
        for (const std::string& conjunct : conjuncts)
            assert(conjunct.size() > 2 && conjunct.front() == '(' && conjunct.back() == ')'
                && conjunct.find('(', 1) == std::string::npos
                && "anchorDefinitionFacts: every conjunct of an anchor's definition is a positive atom");
        return conjuncts;
    }

    /// @brief The anchor's arguments that name numbers.
    ///
    /// @details A slot names a number when its definition set is `(1)`
    /// (D-765).
    /// @param anchor The anchor as a conjecture states it.
    /// @param configurations The batch's configured definitions.
    /// @return The number arguments in slot order.
    /// @invariant Pure; @p anchor is a configured anchor whose every slot has
    ///            a definition set (asserted).
    /// @see forcedAnchorValues, filterRedundantConjectures.
    std::vector<std::string> anchorNumberValues(const std::string& anchor,
        const ce::CoreExpressionMap& configurations) {
        assert(anchor.rfind("(Anchor", 0) == 0 && "anchorNumberValues: an anchor expression");
        const auto config = configurations.find(ce::extractExpression(anchor));
        assert(config != configurations.end() && "anchorNumberValues: a configured anchor");
        const std::vector<std::string> arguments = ce::getArgs(anchor);
        std::vector<std::string> numbers;
        for (std::size_t k = 0; k < arguments.size(); ++k) {
            const auto set = config->second.definitionSets.find(std::to_string(k + 1));
            assert(set != config->second.definitionSets.end()
                && "anchorNumberValues: every anchor slot has a definition set");
            if (set->second.first == "(1)") numbers.push_back(arguments[k]);
        }
        return numbers;
    }

    /// @brief Extract proved two-slot predicate symmetry rules compatible with
    ///        a target anchor atom.
    ///
    /// @details Scans @p theorems for implications whose anchor premise shares
    /// the expression name and arity of @p anchorAtom and has a single positive
    /// flat premise `(P[...])` followed by a positive flat conclusion `(P[...])`
    /// with the exact same predicate name and argument count, agreeing on every
    /// slot except two swapped quantified variable slots `slotA < slotB` that
    /// do not appear in the rule's anchor arguments, while every remaining slot
    /// equals one of the rule's anchor arguments (recorded as `(argIdx,
    /// anchorSlot1Based)`). Duplicate extracted rules are collapsed in input order.
    ///
    /// Because each rule derives directly from a proved theorem in the current
    /// batch or an earlier batch, reading `P` and its slot-swapped twin as
    /// interchangeable preserves semantic equivalence without unproved guessing.
    /// @param theorems Candidate proved or external theorem strings (MPL).
    /// @param anchorAtom Target batch's anchor atom `(Anchor...[...])`.
    /// @param configurations Batch's compiled definitions for implication splitting.
    /// @return Deduplicated symmetric predicate rules applicable to @p anchorAtom.
    /// @invariant Pure; @p anchorAtom starts with `(Anchor` (asserted).
    /// @see SymmetricPredicateRule, readAtomChainConjecture,
    ///      dropSubsumedConjectures.
    std::vector<SymmetricPredicateRule> extractSymmetricPredicateRules(
        const std::vector<std::string>& theorems,
        const std::string& anchorAtom,
        const ce::CoreExpressionMap& configurations) {
        assert(anchorAtom.rfind("(Anchor", 0) == 0
            && "extractSymmetricPredicateRules: anchorAtom starts with '(Anchor'");
        const std::string anchorName = ce::extractExpression(anchorAtom);
        const std::vector<std::string> targetAnchorArgs = ce::getArgs(anchorAtom);
        const auto isPositiveAtom = [](const std::string& text) {
            return !text.empty() && text[0] == '(' && text.find('(') == 0
                && text.rfind('(') == 0 && text.find(')') + 1 == text.size()
                && text.find('[') != std::string::npos;
        };

        std::vector<SymmetricPredicateRule> rules;
        for (const std::string& theorem : theorems) {
            std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
            const std::string head = ce::disintegrateImplication(theorem, chain, configurations);
            assert(!chain.empty() && std::get<0>(chain[0]).rfind("(Anchor", 0) == 0
                && "extractSymmetricPredicateRules: every theorem starts with its anchor");
            if (chain.size() != 2) continue;
            const std::string& ruleAnchor = std::get<0>(chain[0]);
            if (ce::extractExpression(ruleAnchor) != anchorName) continue;
            const std::vector<std::string> ruleAnchorArgs = ce::getArgs(ruleAnchor);
            if (ruleAnchorArgs.size() != targetAnchorArgs.size()) continue;

            const std::string& premise = std::get<0>(chain[1]);
            if (!isPositiveAtom(premise) || !isPositiveAtom(head)) continue;
            const std::string predName = ce::extractExpression(premise);
            if (predName != ce::extractExpression(head)) continue;

            const std::vector<std::string> pArgs = ce::getArgs(premise);
            const std::vector<std::string> hArgs = ce::getArgs(head);
            if (pArgs.size() != hArgs.size() || pArgs.size() < 2) continue;

            std::vector<int> diff;
            for (std::size_t k = 0; k < pArgs.size(); ++k) {
                if (pArgs[k] != hArgs[k]) diff.push_back(static_cast<int>(k));
            }
            if (diff.size() != 2) continue;
            const int slotA = diff[0];
            const int slotB = diff[1];
            if (pArgs[slotA] != hArgs[slotB] || pArgs[slotB] != hArgs[slotA]) continue;

            const bool swappedInAnchor =
                std::find(ruleAnchorArgs.begin(), ruleAnchorArgs.end(), pArgs[slotA]) != ruleAnchorArgs.end()
                || std::find(ruleAnchorArgs.begin(), ruleAnchorArgs.end(), pArgs[slotB]) != ruleAnchorArgs.end();
            if (swappedInAnchor) continue;

            SymmetricPredicateRule rule;
            rule.anchorName = anchorName;
            rule.anchorArity = static_cast<int>(ruleAnchorArgs.size());
            rule.predName = predName;
            rule.arity = static_cast<int>(pArgs.size());
            rule.slotA = slotA;
            rule.slotB = slotB;
            bool allAnchorBound = true;
            for (int k = 0; k < rule.arity; ++k) {
                if (k == slotA || k == slotB) continue;
                const auto at = std::find(ruleAnchorArgs.begin(), ruleAnchorArgs.end(), pArgs[k]);
                if (at == ruleAnchorArgs.end()) {
                    allAnchorBound = false;
                    break;
                }
                rule.anchorSlotPositions.emplace_back(
                    k, static_cast<int>(at - ruleAnchorArgs.begin() + 1));
            }
            if (!allAnchorBound) continue;

            const bool duplicate = std::any_of(rules.begin(), rules.end(),
                [&rule](const SymmetricPredicateRule& existing) {
                    return existing.anchorName == rule.anchorName
                        && existing.anchorArity == rule.anchorArity
                        && existing.predName == rule.predName
                        && existing.arity == rule.arity
                        && existing.slotA == rule.slotA
                        && existing.slotB == rule.slotB
                        && existing.anchorSlotPositions == rule.anchorSlotPositions;
                });
            if (!duplicate) rules.push_back(std::move(rule));
        }
        return rules;
    }

    /// @brief Shared check for a flat positive or negated predicate atom
    ///        `(name[args])` or `!(name[args])` with no nested expressions.
    ///
    /// @details Accepts only texts whose single `(` sits at index 0 (positive)
    /// or index 1 (after leading `!`), whose closing `)` is the final byte, and
    /// which carry an argument bracket `[`.
    /// @param text Candidate atom text.
    /// @return `true` iff @p text is a flat atom.
    /// @invariant Pure.
    static bool isFlatAtomText(const std::string& text) {
        if (text.empty()) return false;
        const std::size_t open = text.find('(');
        const std::size_t expectedOpen = text.rfind('!', 0) == 0 ? 1 : 0;
        const std::size_t close = text.find(')');
        return open == expectedOpen && text.rfind('(') == open
            && close != std::string::npos && close + 1 == text.size()
            && text.find('[') != std::string::npos;
    }

    /// @brief Compute an atom's commutative `in3` or proved two-slot symmetry
    ///        twin, or empty string when none applies.
    ///
    /// @details Shared by `readAtomChainConjecture` and implication closure
    /// (`expandImpliedAtoms`) so both apply identical anchor-slot matching and
    /// polarity preservation.
    /// @param atom Flat atom text (positive or negated).
    /// @param anchorName Anchor predicate name (e.g. `AnchorFTA`).
    /// @param anchorArgs Anchor argument tokens in slot order.
    /// @param configurations Batch's compiled expression configurations.
    /// @param commutativePositions Declared 1-based commutative anchor positions, ascending.
    /// @param symmetricRules Proved two-slot symmetry rules.
    /// @return The swapped twin atom, or `""` when unchanged or inapplicable.
    /// @invariant Pure; with a declared commutative position, `in3` must match
    ///            the two-input one-output operation shape (asserted).
    static std::string atomTwinWithRules(const std::string& atom,
        const std::string& anchorName,
        const std::vector<std::string>& anchorArgs,
        const ce::CoreExpressionMap& configurations,
        const std::vector<int16_t>& commutativePositions,
        const std::vector<SymmetricPredicateRule>& symmetricRules) {
        const auto swapSlots = [&atom](std::vector<std::string>& args, int first, int second) {
            std::string swapped;
            if (args[first] == args[second]) return swapped;
            std::swap(args[first], args[second]);
            const std::size_t open = atom.find('[');
            swapped = atom.substr(0, open + 1);
            for (std::size_t a = 0; a < args.size(); ++a) {
                if (a != 0) swapped += ',';
                swapped += args[a];
            }
            swapped += atom.substr(atom.find(']', open));
            return swapped;
        };

        const std::string name = ce::extractExpression(atom);
        if (!commutativePositions.empty() && name == "in3") {
            const auto config = configurations.find(name);
            assert(config != configurations.end() && "atomTwinWithRules: in3 is configured");
            const ce::CoreExpressionConfig& operation = config->second;
            int operationSlot = -1;
            const bool operationShape = ce::twoInputOperationSlot(operation.arity,
                operation.inputIndices.data(), static_cast<int>(operation.inputIndices.size()),
                operation.outputIndices.data(), static_cast<int>(operation.outputIndices.size()),
                operationSlot);
            assert(operationShape && "atomTwinWithRules: in3 has two inputs, one output and an operation");
            std::vector<std::string> args = ce::getArgs(atom);
            assert(static_cast<int>(args.size()) == operation.arity
                && "atomTwinWithRules: an atom has its configured arguments");
            const auto at = std::find(anchorArgs.begin(), anchorArgs.end(), args[operationSlot]);
            if (at != anchorArgs.end()) {
                const int16_t position = static_cast<int16_t>(at - anchorArgs.begin() + 1);
                if (std::binary_search(commutativePositions.begin(), commutativePositions.end(), position))
                    return swapSlots(args, operation.inputIndices[0], operation.inputIndices[1]);
            }
        }

        if (!symmetricRules.empty()) {
            std::vector<std::string> args;
            bool argsLoaded = false;
            for (const SymmetricPredicateRule& rule : symmetricRules) {
                if (rule.predName != name) continue;
                if (!rule.anchorName.empty()
                    && (rule.anchorName != anchorName
                        || rule.anchorArity != static_cast<int>(anchorArgs.size()))) {
                    continue;
                }
                if (!argsLoaded) {
                    args = ce::getArgs(atom);
                    argsLoaded = true;
                }
                if (static_cast<int>(args.size()) != rule.arity) continue;
                bool anchorMatch = true;
                for (const auto& [argIdx, anchorSlot1Based] : rule.anchorSlotPositions) {
                    if (static_cast<std::size_t>(anchorSlot1Based) > anchorArgs.size()
                        || args[argIdx] != anchorArgs[anchorSlot1Based - 1]) {
                        anchorMatch = false;
                        break;
                    }
                }
                if (!anchorMatch) continue;
                return swapSlots(args, rule.slotA, rule.slotB);
            }
        }
        return {};
    }

    /// @brief Infer each quantified variable's definition set for a flat atom
    ///        chain, enforcing I-29 type consistency across atoms and `=` edges.
    ///
    /// @details Seeds anchor-argument types from the anchor's configuration,
    /// records non-equality atom slot types for quantified variables, propagates
    /// types across polymorphic `=` edges until fixpoint (asserting matching
    /// types when both sides are known), and assigns equality slot `1`'s
    /// definition set to any equality-only component.
    /// @param anchor Anchor atom text `(Anchor...[...])`.
    /// @param premises Premise atom texts after the anchor.
    /// @param premiseArguments Extracted argument vectors aligned with @p premises.
    /// @param head Conclusion atom text.
    /// @param headArgs Extracted argument vector of @p head.
    /// @param variables Set of quantified variable tokens in the chain.
    /// @param variableOrder Ordered list of quantified variable tokens.
    /// @param configurations Batch's compiled expression configurations.
    /// @return Map from every variable in @p variableOrder to its definition set.
    /// @invariant Asserts anchor, atom, and equality configurations plus I-29
    ///            type agreement across repeated slots and equalities.
    static std::unordered_map<std::string, std::string> inferAtomChainVarDefSets(
        const std::string& anchor,
        const std::vector<std::string>& premises,
        const std::vector<std::vector<std::string>>& premiseArguments,
        const std::string& head,
        const std::vector<std::string>& headArgs,
        const std::set<std::string>& variables,
        const std::vector<std::string>& variableOrder,
        const ce::CoreExpressionMap& configurations) {
        std::unordered_map<std::string, std::string> anchorArgDefSets;
        const auto anchorCfgIt = configurations.find(ce::extractExpression(anchor));
        assert(anchorCfgIt != configurations.end()
            && "inferAtomChainVarDefSets: anchor without configuration");
        const std::vector<std::string> anchorArgs = ce::getArgs(anchor);
        for (std::size_t s = 0; s < anchorArgs.size(); ++s) {
            const auto slotIt = anchorCfgIt->second.definitionSets.find(std::to_string(s + 1));
            assert(slotIt != anchorCfgIt->second.definitionSets.end()
                && "inferAtomChainVarDefSets: anchor slot without a definition set");
            const auto [ait, ains] = anchorArgDefSets.emplace(anchorArgs[s], slotIt->second.first);
            assert((ains || ait->second == slotIt->second.first)
                && "inferAtomChainVarDefSets: anchor argument has conflicting definition sets");
        }
        std::unordered_map<std::string, std::string> varDefSets;
        std::vector<std::pair<std::string, std::string>> eqEdges;
        const auto recordAtomTypes = [&](const std::string& atom,
                                         const std::vector<std::string>& args) {
            const std::string name = ce::extractExpression(atom);
            if (name == "=") {
                assert(args.size() == 2
                    && "inferAtomChainVarDefSets: equality must have arity 2");
                eqEdges.emplace_back(args[0], args[1]);
                return;
            }
            const auto cfgIt = configurations.find(name);
            assert(cfgIt != configurations.end()
                && "inferAtomChainVarDefSets: an atom without configuration");
            for (std::size_t s = 0; s < args.size(); ++s) {
                if (variables.count(args[s]) == 0) continue;
                const auto slotIt = cfgIt->second.definitionSets.find(std::to_string(s + 1));
                assert(slotIt != cfgIt->second.definitionSets.end()
                    && "inferAtomChainVarDefSets: a slot without a definition set");
                const auto [it, inserted] = varDefSets.emplace(args[s], slotIt->second.first);
                assert((inserted || it->second == slotIt->second.first)
                    && "inferAtomChainVarDefSets: variable has conflicting definition sets");
            }
        };
        for (std::size_t q = 0; q < premises.size(); ++q)
            recordAtomTypes(premises[q], premiseArguments[q]);
        recordAtomTypes(head, headArgs);
        const auto lookupType = [&](const std::string& token) -> std::string {
            const auto vt = varDefSets.find(token);
            if (vt != varDefSets.end()) return vt->second;
            const auto at = anchorArgDefSets.find(token);
            if (at != anchorArgDefSets.end()) return at->second;
            return "";
        };
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& [a, b] : eqEdges) {
                const std::string ta = lookupType(a);
                const std::string tb = lookupType(b);
                if (!ta.empty() && !tb.empty()) {
                    assert(ta == tb
                        && "inferAtomChainVarDefSets: equality joins conflicting definition sets");
                } else if (!ta.empty() && variables.count(b) != 0) {
                    varDefSets.emplace(b, ta);
                    changed = true;
                } else if (!tb.empty() && variables.count(a) != 0) {
                    varDefSets.emplace(a, tb);
                    changed = true;
                }
            }
        }
        for (const std::string& var : variableOrder) {
            if (varDefSets.count(var) != 0) continue;
            const auto eqCfgIt = configurations.find("=");
            assert(eqCfgIt != configurations.end()
                && "inferAtomChainVarDefSets: equality without configuration");
            const auto eqSlotIt = eqCfgIt->second.definitionSets.find("1");
            assert(eqSlotIt != eqCfgIt->second.definitionSets.end()
                && "inferAtomChainVarDefSets: equality slot 1 without a definition set");
            varDefSets.emplace(var, eqSlotIt->second.first);
        }
        return varDefSets;
    }

    /// @brief Format a flat atom string from polarity, predicate name, and arguments.
    /// @details Produces `(pred[a0,a1,...])` or `!(pred[a0,a1,...])`.
    /// @param negated True when prefixed with `!`.
    /// @param pred Predicate name.
    /// @param args Argument tokens in slot order.
    /// @return Formatted atom text.
    /// @invariant Pure; asserts @p pred is non-empty.
    static std::string formatFlatAtom(bool negated, const std::string& pred,
        const std::vector<std::string>& args) {
        assert(!pred.empty() && "formatFlatAtom: predicate name is non-empty");
        std::string out = negated ? "!(" : "(";
        out += pred;
        out += '[';
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (i != 0) out += ',';
            out += args[i];
        }
        out += "])";
        return out;
    }

    /// @brief Equality check across the core signature fields of two
    ///        `UnaryImplicationRule` entries, excluding ambient domain typing.
    /// @details Compares `anchorName`, `anchorArity`, `premiseNegated`,
    ///          `premisePred`, `premiseArity`, `premiseSlotMap`,
    ///          `conclusionNegated`, `conclusionPred`, `conclusionArity`,
    ///          `conclusionSlotMap`, and `strict`. Intentionally excludes
    ///          `domainAnchorSlot` and `varDomainRequirements` so duplicate
    ///          extraction coalesces rules by generality via
    ///          `domainRequirementsSubsume`.
    /// @param a First rule.
    /// @param b Second rule.
    /// @return `true` iff all core signature fields match identically.
    /// @invariant Pure.
    static bool sameUnaryImplicationRule(const UnaryImplicationRule& a,
        const UnaryImplicationRule& b) {
        return a.anchorName == b.anchorName
            && a.anchorArity == b.anchorArity
            && a.premiseNegated == b.premiseNegated
            && a.premisePred == b.premisePred
            && a.premiseArity == b.premiseArity
            && a.premiseSlotMap == b.premiseSlotMap
            && a.conclusionNegated == b.conclusionNegated
            && a.conclusionPred == b.conclusionPred
            && a.conclusionArity == b.conclusionArity
            && a.conclusionSlotMap == b.conclusionSlotMap
            && a.strict == b.strict;
    }

    /// @brief Test whether @p general's ambient domain requirements are at least
    ///        as weak as @p specific's on every rule variable.
    /// @details Variable `v` is covered when @p general imposes
    ///          `AmbientDomainKind::None` or matches both @p specific's kind
    ///          and `domainAnchorSlot`.
    /// @param general Candidate more-general rule.
    /// @param specific Candidate more-specific rule sharing the core signature.
    /// @return `true` iff @p general applies wherever @p specific applies.
    /// @invariant Pure.
    /// @see sameUnaryImplicationRule, extractUnaryImplicationRules.
    static bool domainRequirementsSubsume(const UnaryImplicationRule& general,
        const UnaryImplicationRule& specific) {
        const std::size_t count = std::max(
            general.varDomainRequirements.size(), specific.varDomainRequirements.size());
        for (std::size_t v = 0; v < count; ++v) {
            const AmbientDomainKind g = v < general.varDomainRequirements.size()
                ? general.varDomainRequirements[v] : AmbientDomainKind::None;
            if (g == AmbientDomainKind::None) continue;
            const AmbientDomainKind s = v < specific.varDomainRequirements.size()
                ? specific.varDomainRequirements[v] : AmbientDomainKind::None;
            if (g != s || general.domainAnchorSlot != specific.domainAnchorSlot) return false;
        }
        return true;
    }

    /// @brief Build a transitive anchor-bridge slot map targeting @p anchorAtom.
    /// @details Seeds the identity mapping on `(targetAnchorName, targetAnchorArity)`
    ///          and closes over every anchor-bridge theorem `A1 => A2` in
    ///          @p theorems so rules stated under bridged sub-anchors translate
    ///          onto @p anchorAtom's 1-based slot indices.
    /// @param theorems Theorem rows scanned for anchor bridges (MPL).
    /// @param anchorAtom Target batch anchor atom `(Anchor...[...])`.
    /// @param configurations Batch's compiled expression configurations.
    /// @return Map from `(anchorName, anchorArity)` to 1-based target slot indices.
    /// @invariant @p anchorAtom and every theorem's first premise start with
    ///            `"(Anchor"` (asserted).
    /// @see extractUnaryImplicationRules, extractDomainTypingRules.
    static std::map<std::pair<std::string, int>, std::vector<int>> buildAnchorBridgeSlotMap(
        const std::vector<std::string>& theorems,
        const std::string& anchorAtom,
        const ce::CoreExpressionMap& configurations) {
        assert(anchorAtom.rfind("(Anchor", 0) == 0
            && "buildAnchorBridgeSlotMap: anchorAtom starts with '(Anchor'");
        using AnchorKey = std::pair<std::string, int>;
        const std::string targetAnchorName = ce::extractExpression(anchorAtom);
        const std::vector<std::string> targetAnchorArgs = ce::getArgs(anchorAtom);
        const int targetAnchorArity = static_cast<int>(targetAnchorArgs.size());

        std::map<AnchorKey, std::vector<int>> bridgeMap;
        std::vector<int> identity;
        identity.reserve(targetAnchorArgs.size());
        for (int s = 1; s <= targetAnchorArity; ++s) identity.push_back(s);
        bridgeMap.emplace(AnchorKey{ targetAnchorName, targetAnchorArity }, std::move(identity));

        std::vector<std::pair<std::string, std::string>> bridgeEdges;
        for (const std::string& theorem : theorems) {
            std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
            const std::string head = ce::disintegrateImplication(theorem, chain, configurations);
            assert(!chain.empty() && std::get<0>(chain[0]).rfind("(Anchor", 0) == 0
                && "buildAnchorBridgeSlotMap: every theorem starts with its anchor");
            if (chain.size() == 1 && head.rfind("(Anchor", 0) == 0)
                bridgeEdges.emplace_back(std::get<0>(chain[0]), head);
        }
        bool addedBridge = true;
        while (addedBridge) {
            addedBridge = false;
            for (const auto& [premAnchor, headAnchor] : bridgeEdges) {
                const std::string pName = ce::extractExpression(premAnchor);
                const std::vector<std::string> pArgs = ce::getArgs(premAnchor);
                const auto pIt = bridgeMap.find(AnchorKey{ pName, static_cast<int>(pArgs.size()) });
                if (pIt == bridgeMap.end()) continue;
                const std::string hName = ce::extractExpression(headAnchor);
                const std::vector<std::string> hArgs = ce::getArgs(headAnchor);
                const AnchorKey hKey{ hName, static_cast<int>(hArgs.size()) };
                if (bridgeMap.count(hKey) != 0) continue;
                std::vector<int> mapped;
                mapped.reserve(hArgs.size());
                bool allFound = true;
                for (const std::string& arg : hArgs) {
                    const auto at = std::find(pArgs.begin(), pArgs.end(), arg);
                    if (at == pArgs.end()) {
                        allFound = false;
                        break;
                    }
                    mapped.push_back(pIt->second[static_cast<std::size_t>(at - pArgs.begin())]);
                }
                if (!allFound) continue;
                bridgeMap.emplace(hKey, std::move(mapped));
                addedBridge = true;
            }
        }
        return bridgeMap;
    }

    /// @brief Identify numbered compiler-generated helper predicates excluded
    ///        from unary implication rule extraction.
    ///
    /// @details Recognizes generated `or<N>`, `and<N>`, `implication<N>`, and
    /// `existence<N>` predicate names via `isNumberedCompilationName`. These
    /// anonymous helpers can be minted in-run without `definitionSets` (for
    /// example by `OrRuleCompiler::compileOrExpression`) and never appear in
    /// counterexample fact files, so neither definitional nor proved unary
    /// implication rules should include them.
    /// @param name Predicate name without parentheses or polarity.
    /// @return True iff @p name is a numbered compiler-generated helper name.
    /// @see isNumberedCompilationName, extractDefinitionalImplicationRules,
    ///      extractUnaryImplicationRules.
    static bool isCompiledHelperPredicate(const std::string& name) {
        return isNumberedCompilationName(name, "or")
            || isNumberedCompilationName(name, "and")
            || isNumberedCompilationName(name, "implication")
            || isNumberedCompilationName(name, "existence");
    }

    /// @brief Extract strict unary atomic implication rules from configured
    ///        proper-conjunction definitions.
    ///
    /// @details Iterates every configured entry in deterministic key order,
    /// skipping anchor definitions (`Anchor*`), equality (`=`), numbered
    /// compiler-generated helper predicates (`orN`/`andN`/`implicationN`/`existenceN`),
    /// operation entries (`!cfg.outputIndices.empty()`), entries without
    /// a valid signature, and entries whose single-step expansion
    /// (`DefinitionExpansion::expandExpr`) equals their signature. Splits
    /// top-level conjunctions via `DefinitionExpansion::collectConjuncts` and
    /// requires at least two conjuncts so each extracted flat conjunct is
    /// strictly weaker (`strict == true`). Pure flat conjunctions (such as
    /// `strictOrder(a,b) := preorder(a,b) & !(a=b)`) are included alongside
    /// compound conjunctions (such as `prime` and `minimum`). Each emitted
    /// conjunct must be a flat positive or negated atom whose predicate differs
    /// from the defined predicate, is not an anchor or numbered compiler helper,
    /// is `=` or configured, and references only formal arguments of the signature.
    /// @param configurations The batch's compiled expression configurations.
    /// @param compiledExpressions The batch's compiled definition entries.
    /// @return Deduplicated universal strict `UnaryImplicationRule` entries in
    ///         deterministic order.
    /// @invariant Pure; every returned rule has empty `anchorName`,
    ///            `anchorArity == 0`, and `strict == true`.
    /// @see UnaryImplicationRule, extractUnaryImplicationRules,
    ///      dropSubsumedConjectures.
    std::vector<UnaryImplicationRule> extractDefinitionalImplicationRules(
        const ce::CoreExpressionMap& configurations,
        const CompiledExpressionMap& compiledExpressions) {
        std::vector<std::string> keys;
        keys.reserve(configurations.size());
        for (const auto& [name, cfg] : configurations) {
            (void)cfg;
            keys.push_back(name);
        }
        std::sort(keys.begin(), keys.end());

        DefinitionExpansion expansion(configurations, compiledExpressions);
        std::vector<UnaryImplicationRule> rules;
        for (const std::string& name : keys) {
            if (name.rfind("Anchor", 0) == 0 || name == "="
                || isCompiledHelperPredicate(name)) {
                continue;
            }
            const auto cfgIt = configurations.find(name);
            assert(cfgIt != configurations.end());
            const ce::CoreExpressionConfig& cfg = cfgIt->second;
            if (!cfg.outputIndices.empty()) continue;
            if (!isFlatAtomText(cfg.signature) || cfg.signature.front() == '!') continue;
            const std::vector<std::string> sigArgs = ce::getArgs(cfg.signature);
            if (sigArgs.empty() || static_cast<int>(sigArgs.size()) != cfg.arity) continue;
            std::unordered_map<std::string, int> argIndex;
            bool uniqueFormal = true;
            for (std::size_t k = 0; k < sigArgs.size(); ++k) {
                if (!argIndex.emplace(sigArgs[k], static_cast<int>(k)).second) {
                    uniqueFormal = false;
                    break;
                }
            }
            if (!uniqueFormal) continue;

            const std::string expanded = expansion.expandExpr(cfg.signature);
            if (expanded.empty() || expanded == cfg.signature) continue;
            std::vector<std::string> conjuncts;
            DefinitionExpansion::collectConjuncts(expanded, configurations, conjuncts);
            if (conjuncts.size() < 2) continue;

            std::vector<int> premiseSlotMap;
            premiseSlotMap.reserve(sigArgs.size());
            for (std::size_t k = 0; k < sigArgs.size(); ++k)
                premiseSlotMap.push_back(-static_cast<int>(k));

            for (const std::string& conjunct : conjuncts) {
                if (!isFlatAtomText(conjunct)) continue;
                const bool concNeg = (conjunct.front() == '!');
                const std::string concPred = ce::extractExpression(conjunct);
                if (concPred == name || concPred.rfind("Anchor", 0) == 0
                    || isCompiledHelperPredicate(concPred)) {
                    continue;
                }
                const std::vector<std::string> concArgs = ce::getArgs(conjunct);
                if (concPred == "=") {
                    assert(concArgs.size() == 2
                        && "extractDefinitionalImplicationRules: equality must have arity 2");
                } else {
                    const auto concCfgIt = configurations.find(concPred);
                    if (concCfgIt == configurations.end()
                        || static_cast<int>(concArgs.size()) != concCfgIt->second.arity) {
                        continue;
                    }
                }
                std::vector<int> concSlotMap;
                concSlotMap.reserve(concArgs.size());
                bool allFormal = true;
                for (const std::string& arg : concArgs) {
                    const auto it = argIndex.find(arg);
                    if (it == argIndex.end()) {
                        allFormal = false;
                        break;
                    }
                    concSlotMap.push_back(-it->second);
                }
                if (!allFormal) continue;

                UnaryImplicationRule rule;
                rule.premiseNegated = false;
                rule.premisePred = name;
                rule.premiseArity = static_cast<int>(sigArgs.size());
                rule.premiseSlotMap = premiseSlotMap;
                rule.conclusionNegated = concNeg;
                rule.conclusionPred = concPred;
                rule.conclusionArity = static_cast<int>(concArgs.size());
                rule.conclusionSlotMap = std::move(concSlotMap);
                rule.strict = true;

                const bool duplicate = std::any_of(rules.begin(), rules.end(),
                    [&rule](const UnaryImplicationRule& existing) {
                        return sameUnaryImplicationRule(existing, rule);
                    });
                if (!duplicate) rules.push_back(std::move(rule));
            }
        }
        return rules;
    }

    /// @brief Extract strict unary existential-projection implication rules
    ///        from configured single-witness ambient-domain existential definitions.
    ///
    /// @details Scans every configured entry in deterministic key order,
    /// skipping anchor definitions (`Anchor*`), equality (`=`), numbered
    /// compiler-generated helper predicates (`orN`/`andN`/`implicationN`/`existenceN`),
    /// operation entries (`!cfg.outputIndices.empty()`), entries without a valid
    /// flat signature with unique formal parameters, and entries whose
    /// single-step expansion (`DefinitionExpansion::expandExpr`) does not have
    /// the exact existential shape `!(>[w](guard[w,N])!(Body[...]))` where:
    /// - `w` is a single freshly bound witness variable not among the signature's
    ///   formal parameters;
    /// - `guard` is a positive flat `(in[w,N])` or `(subset[w,N])` atom whose
    ///   second argument `N` is a formal parameter of the defined relation with
    ///   configured definition set `"P(1)"`;
    /// - `Body` is a single positive flat atom (from `!(Body)`) over `=` or a
    ///   configured non-anchor, non-helper predicate distinct from the defined
    ///   relation, referencing only the signature's formal parameters and `w`,
    ///   binding `w` and every formal parameter of the defined relation other
    ///   than `N`.
    ///
    /// Each emitted rule maps `Body` to the defined relation under @p anchorAtom
    /// with `strict == true` (hiding the witness `w` is strictly weaker), binds
    /// `N` to @p anchorAtom's unique slot-1 `"P(1)"` domain set (`domainAnchorSlot = 1`),
    /// and places `AmbientDomainKind::InDomain` (for `in`) or
    /// `AmbientDomainKind::SubsetDomain` (for `subset`) on `w` in
    /// `varDomainRequirements` so `expandImpliedAtoms` fires the projection only
    /// when `DomainTypingTable` deductively verifies `w`'s ambient domain from
    /// the conjecture's premises. Returns an empty vector when @p anchorAtom has
    /// no unique slot-0 `"P(1)"` domain set (`anchorDomainSet`).
    /// @param anchorAtom Target batch anchor atom `(Anchor...[...])`.
    /// @param configurations The batch's compiled expression configurations.
    /// @param compiledExpressions The batch's compiled definition entries.
    /// @return Deduplicated strict existential-projection `UnaryImplicationRule`
    ///         entries targeting @p anchorAtom in deterministic order.
    /// @invariant Pure; @p anchorAtom starts with `"(Anchor"` and any unique
    ///            domain set sits at slot 1 (asserted); every returned rule has
    ///            `strict == true` and `domainAnchorSlot == 1`.
    /// @see UnaryImplicationRule, extractDefinitionalImplicationRules,
    ///      extractUnaryImplicationRules, extractDomainTypingRules,
    ///      dropSubsumedConjectures.
    std::vector<UnaryImplicationRule> extractDefinitionalExistentialImplicationRules(
        const std::string& anchorAtom,
        const ce::CoreExpressionMap& configurations,
        const CompiledExpressionMap& compiledExpressions) {
        assert(anchorAtom.rfind("(Anchor", 0) == 0
            && "extractDefinitionalExistentialImplicationRules: anchorAtom starts with '(Anchor'");
        const std::string targetAnchorName = ce::extractExpression(anchorAtom);
        const std::vector<std::string> targetAnchorArgs = ce::getArgs(anchorAtom);
        const int targetAnchorArity = static_cast<int>(targetAnchorArgs.size());
        const std::string domainSet = anchorDomainSet(anchorAtom, configurations);
        if (domainSet.empty()) return {};
        assert(!targetAnchorArgs.empty() && domainSet == targetAnchorArgs[0]
            && "extractDefinitionalExistentialImplicationRules: unique domain set sits at anchor slot 1");
        constexpr int kDomainAnchorSlot = 1;

        std::vector<std::string> keys;
        keys.reserve(configurations.size());
        for (const auto& [name, cfg] : configurations) {
            (void)cfg;
            keys.push_back(name);
        }
        std::sort(keys.begin(), keys.end());

        DefinitionExpansion expansion(configurations, compiledExpressions);
        std::vector<UnaryImplicationRule> rules;
        for (const std::string& name : keys) {
            if (name.rfind("Anchor", 0) == 0 || name == "="
                || isCompiledHelperPredicate(name)) {
                continue;
            }
            const auto cfgIt = configurations.find(name);
            assert(cfgIt != configurations.end());
            const ce::CoreExpressionConfig& cfg = cfgIt->second;
            if (!cfg.outputIndices.empty()) continue;
            if (!isFlatAtomText(cfg.signature) || cfg.signature.front() == '!') continue;
            const std::vector<std::string> sigArgs = ce::getArgs(cfg.signature);
            if (sigArgs.empty() || static_cast<int>(sigArgs.size()) != cfg.arity) continue;
            std::unordered_map<std::string, int> argIndex;
            bool uniqueFormal = true;
            for (std::size_t k = 0; k < sigArgs.size(); ++k) {
                if (!argIndex.emplace(sigArgs[k], static_cast<int>(k)).second) {
                    uniqueFormal = false;
                    break;
                }
            }
            if (!uniqueFormal) continue;

            const std::string expanded = expansion.expandExpr(cfg.signature);
            if (expanded.rfind("!(>[", 0) != 0) continue;

            std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> exChain;
            const std::string innerHead =
                ce::disintegrateImplication(expanded.substr(1), exChain, configurations);
            if (exChain.size() != 1) continue;
            const std::string& guard = std::get<0>(exChain[0]);
            const std::vector<std::string>& binders = std::get<1>(exChain[0]);
            if (binders.size() != 1 || binders[0].empty() || argIndex.count(binders[0]) != 0)
                continue;
            const std::string& witness = binders[0];
            if (!isFlatAtomText(guard) || guard.front() == '!') continue;
            const std::string guardPred = ce::extractExpression(guard);
            if (guardPred != "in" && guardPred != "subset") continue;
            const std::vector<std::string> guardArgs = ce::getArgs(guard);
            assert(guardArgs.size() == 2
                && "extractDefinitionalExistentialImplicationRules: domain guard has arity 2");
            if (guardArgs[0] != witness) continue;
            const auto domFormalIt = argIndex.find(guardArgs[1]);
            if (domFormalIt == argIndex.end()) continue;
            const std::string& domainFormalName = guardArgs[1];
            const auto domDefSetIt =
                cfg.definitionSets.find(std::to_string(domFormalIt->second + 1));
            if (domDefSetIt == cfg.definitionSets.end() || domDefSetIt->second.first != "P(1)")
                continue;

            if (!isFlatAtomText(innerHead) || innerHead.front() != '!') continue;
            const std::string bodyPred = ce::extractExpression(innerHead);
            if (bodyPred == name || bodyPred.rfind("Anchor", 0) == 0
                || isCompiledHelperPredicate(bodyPred)) {
                continue;
            }
            const std::vector<std::string> bodyArgs = ce::getArgs(innerHead);
            if (bodyPred == "=") {
                assert(bodyArgs.size() == 2
                    && "extractDefinitionalExistentialImplicationRules: equality must have arity 2");
            } else {
                const auto bodyCfgIt = configurations.find(bodyPred);
                if (bodyCfgIt == configurations.end()
                    || static_cast<int>(bodyArgs.size()) != bodyCfgIt->second.arity) {
                    continue;
                }
            }

            std::unordered_map<std::string, int> varIndices;
            int nextVar = 0;
            std::vector<int> premSlotMap;
            premSlotMap.reserve(bodyArgs.size());
            bool allBodyTokensKnown = true;
            for (const std::string& arg : bodyArgs) {
                if (arg == domainFormalName) {
                    premSlotMap.push_back(kDomainAnchorSlot);
                    continue;
                }
                if (arg != witness && argIndex.count(arg) == 0) {
                    allBodyTokensKnown = false;
                    break;
                }
                auto [vit, inserted] = varIndices.emplace(arg, -nextVar);
                if (inserted) ++nextVar;
                premSlotMap.push_back(vit->second);
            }
            if (!allBodyTokensKnown) continue;
            const auto witnessIt = varIndices.find(witness);
            if (witnessIt == varIndices.end()) continue;

            std::vector<int> concSlotMap;
            concSlotMap.reserve(sigArgs.size());
            bool allConclusionBound = true;
            for (const std::string& arg : sigArgs) {
                if (arg == domainFormalName) {
                    concSlotMap.push_back(kDomainAnchorSlot);
                    continue;
                }
                const auto vit = varIndices.find(arg);
                if (vit == varIndices.end()) {
                    allConclusionBound = false;
                    break;
                }
                concSlotMap.push_back(vit->second);
            }
            if (!allConclusionBound) continue;

            UnaryImplicationRule rule;
            rule.anchorName = targetAnchorName;
            rule.anchorArity = targetAnchorArity;
            rule.premiseNegated = false;
            rule.premisePred = bodyPred;
            rule.premiseArity = static_cast<int>(bodyArgs.size());
            rule.premiseSlotMap = std::move(premSlotMap);
            rule.conclusionNegated = false;
            rule.conclusionPred = name;
            rule.conclusionArity = static_cast<int>(sigArgs.size());
            rule.conclusionSlotMap = std::move(concSlotMap);
            rule.strict = true;
            rule.domainAnchorSlot = kDomainAnchorSlot;
            rule.varDomainRequirements.assign(
                static_cast<std::size_t>(nextVar), AmbientDomainKind::None);
            rule.varDomainRequirements[static_cast<std::size_t>(-witnessIt->second)] =
                (guardPred == "in") ? AmbientDomainKind::InDomain : AmbientDomainKind::SubsetDomain;

            const bool duplicate = std::any_of(rules.begin(), rules.end(),
                [&rule](const UnaryImplicationRule& existing) {
                    return sameUnaryImplicationRule(existing, rule)
                        && existing.domainAnchorSlot == rule.domainAnchorSlot
                        && existing.varDomainRequirements == rule.varDomainRequirements;
                });
            if (!duplicate) rules.push_back(std::move(rule));
        }
        return rules;
    }

    /// @brief Extract proved unary atomic implication rules compatible with a
    ///        target anchor atom, optionally classifying strictness on fact files.
    ///
    /// @details Builds a transitive anchor-bridge slot map starting from the
    /// identity mapping on @p anchorAtom so proved rules stated under bridged
    /// sub-anchors (for example `AnchorGauss` bridged from `AnchorFTA`) translate
    /// directly to @p anchorAtom's 1-based slot indices. Scans @p theorems for
    /// single-premise chains (`chain.size() >= 2` with exactly one non-typing
    /// premise after stripping positive ambient `in[v,N]` / `subset[v,N]` domain
    /// premises over quantified variables of that premise) whose premise and conclusion
    /// are distinct flat atoms over configured non-anchor, non-helper predicates
    /// (or `=`), where the premise is a pure relation (`outputIndices.empty()`,
    /// excluding operations such as `in2`, `in3`, `fold`, `appendToSequence`,
    /// `limitSequence`, and `remainder`) and the premise and conclusion share
    /// the exact same set of non-anchor quantified variables (no variable-dropping
    /// projections). Rules carrying ambient typing premises set
    /// `domainAnchorSlot` and per-variable `varDomainRequirements` (coalescing
    /// duplicates by keeping the more general requirement tuple and retaining
    /// incomparable tuples).
    ///
    /// When @p factFiles is non-empty, constructs each extracted rule's converse
    /// conjecture under @p anchorAtom (appending allowed ambient domain-typing
    /// premises from `anchorDomainSet` and `factFileDomainCoverage` to avoid
    /// non-domain counterexample artifacts), batches eligible converses through
    /// `judgeByFactJoin` with `skipDecided = false`, and marks `strict == true`
    /// iff the converse was read and refuted in at least one fact file. When
    /// @p factFiles is empty or a converse is skipped, `strict` remains `false`.
    /// @param theorems Proved, external, and anchor-bridge theorem rows (MPL).
    /// @param anchorAtom Target batch anchor atom `(Anchor...[...])`.
    /// @param configurations Batch's compiled expression configurations.
    /// @param factFiles Optional counterexample fact tables for converse refutation.
    /// @return Deduplicated proved `UnaryImplicationRule` entries targeting @p anchorAtom.
    /// @invariant @p anchorAtom starts with `(Anchor` (asserted).
    /// @see UnaryImplicationRule, extractDefinitionalImplicationRules,
    ///      dropSubsumedConjectures.
    std::vector<UnaryImplicationRule> extractUnaryImplicationRules(
        const std::vector<std::string>& theorems,
        const std::string& anchorAtom,
        const ce::CoreExpressionMap& configurations,
        const std::vector<std::vector<std::string>>& factFiles) {
        assert(anchorAtom.rfind("(Anchor", 0) == 0
            && "extractUnaryImplicationRules: anchorAtom starts with '(Anchor'");
        const std::string targetAnchorName = ce::extractExpression(anchorAtom);
        const std::vector<std::string> targetAnchorArgs = ce::getArgs(anchorAtom);
        const int targetAnchorArity = static_cast<int>(targetAnchorArgs.size());

        using AnchorKey = std::pair<std::string, int>;
        const std::map<AnchorKey, std::vector<int>> bridgeMap =
            buildAnchorBridgeSlotMap(theorems, anchorAtom, configurations);

        std::vector<UnaryImplicationRule> rules;
        for (const std::string& theorem : theorems) {
            std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
            const std::string head = ce::disintegrateImplication(theorem, chain, configurations);
            if (chain.size() < 2) continue;
            const std::string& ruleAnchor = std::get<0>(chain[0]);
            const std::string ruleAnchorName = ce::extractExpression(ruleAnchor);
            const std::vector<std::string> ruleAnchorArgs = ce::getArgs(ruleAnchor);
            const auto bridgeIt = bridgeMap.find(
                AnchorKey{ ruleAnchorName, static_cast<int>(ruleAnchorArgs.size()) });
            if (bridgeIt == bridgeMap.end()) continue;
            const std::vector<int>& anchorSlotToTarget = bridgeIt->second;

            const std::string ruleDomainSet = anchorDomainSet(ruleAnchor, configurations);
            const std::unordered_set<std::string> ruleAnchorArgSet(
                ruleAnchorArgs.begin(), ruleAnchorArgs.end());
            std::unordered_map<std::string, AmbientDomainKind> ambientTypedVars;
            std::vector<std::string> nonTypingPremises;
            nonTypingPremises.reserve(chain.size() - 1);
            for (std::size_t k = 1; k < chain.size(); ++k) {
                const std::string& prem = std::get<0>(chain[k]);
                bool isAmbientTyping = false;
                if (!ruleDomainSet.empty() && isFlatAtomText(prem) && prem.front() != '!') {
                    const std::string pred = ce::extractExpression(prem);
                    if (pred == "in" || pred == "subset") {
                        const std::vector<std::string> args = ce::getArgs(prem);
                        if (args.size() == 2 && args[1] == ruleDomainSet
                            && ruleAnchorArgSet.count(args[0]) == 0) {
                            const AmbientDomainKind kind = (pred == "in")
                                ? AmbientDomainKind::InDomain
                                : AmbientDomainKind::SubsetDomain;
                            const auto existingKind = ambientTypedVars.find(args[0]);
                            if (existingKind == ambientTypedVars.end()
                                || existingKind->second == kind) {
                                ambientTypedVars[args[0]] = kind;
                                isAmbientTyping = true;
                            }
                        }
                    }
                }
                if (!isAmbientTyping) nonTypingPremises.push_back(prem);
            }
            if (nonTypingPremises.size() != 1) continue;
            const std::string& premise = nonTypingPremises[0];
            if (!isFlatAtomText(premise) || !isFlatAtomText(head)) continue;
            if (premise == head) continue;
            const std::string premPred = ce::extractExpression(premise);
            const std::string headPred = ce::extractExpression(head);
            if (premPred.rfind("Anchor", 0) == 0 || headPred.rfind("Anchor", 0) == 0
                || isCompiledHelperPredicate(premPred)
                || isCompiledHelperPredicate(headPred)) {
                continue;
            }
            if (premPred != "=") {
                const auto premCfgIt = configurations.find(premPred);
                if (premCfgIt == configurations.end() || !premCfgIt->second.outputIndices.empty())
                    continue;
            }
            if (headPred != "=" && configurations.count(headPred) == 0) continue;

            const std::vector<std::string> pArgs = ce::getArgs(premise);
            const std::vector<std::string> hArgs = ce::getArgs(head);
            std::unordered_map<std::string, int> varIndices;
            int nextVar = 0;
            std::vector<int> premSlotMap;
            premSlotMap.reserve(pArgs.size());
            for (const std::string& arg : pArgs) {
                const auto at = std::find(ruleAnchorArgs.begin(), ruleAnchorArgs.end(), arg);
                if (at != ruleAnchorArgs.end()) {
                    premSlotMap.push_back(
                        anchorSlotToTarget[static_cast<std::size_t>(at - ruleAnchorArgs.begin())]);
                    continue;
                }
                auto [vit, inserted] = varIndices.emplace(arg, -nextVar);
                if (inserted) ++nextVar;
                premSlotMap.push_back(vit->second);
            }
            bool ambientVarsBound = true;
            for (const auto& [typedVar, kind] : ambientTypedVars) {
                (void)kind;
                if (varIndices.count(typedVar) == 0) {
                    ambientVarsBound = false;
                    break;
                }
            }
            if (!ambientVarsBound) continue;

            std::vector<int> headSlotMap;
            headSlotMap.reserve(hArgs.size());
            bool headBound = true;
            for (const std::string& arg : hArgs) {
                const auto at = std::find(ruleAnchorArgs.begin(), ruleAnchorArgs.end(), arg);
                if (at != ruleAnchorArgs.end()) {
                    headSlotMap.push_back(
                        anchorSlotToTarget[static_cast<std::size_t>(at - ruleAnchorArgs.begin())]);
                    continue;
                }
                const auto vit = varIndices.find(arg);
                if (vit == varIndices.end()) {
                    headBound = false;
                    break;
                }
                headSlotMap.push_back(vit->second);
            }
            if (!headBound) continue;
            std::vector<char> headHasVar(static_cast<std::size_t>(nextVar), 0);
            for (const int slot : headSlotMap) {
                if (slot <= 0) headHasVar[static_cast<std::size_t>(-slot)] = 1;
            }
            if (std::find(headHasVar.begin(), headHasVar.end(), 0) != headHasVar.end()) continue;

            UnaryImplicationRule rule;
            rule.anchorName = targetAnchorName;
            rule.anchorArity = targetAnchorArity;
            rule.premiseNegated = (premise.front() == '!');
            rule.premisePred = premPred;
            rule.premiseArity = static_cast<int>(pArgs.size());
            rule.premiseSlotMap = std::move(premSlotMap);
            rule.conclusionNegated = (head.front() == '!');
            rule.conclusionPred = headPred;
            rule.conclusionArity = static_cast<int>(hArgs.size());
            rule.conclusionSlotMap = std::move(headSlotMap);
            rule.strict = false;
            if (!ambientTypedVars.empty()) {
                rule.domainAnchorSlot = anchorSlotToTarget[0];
                assert(rule.domainAnchorSlot >= 1
                    && static_cast<std::size_t>(rule.domainAnchorSlot) <= targetAnchorArgs.size()
                    && "extractUnaryImplicationRules: domain anchor slot lies in target anchor");
                rule.varDomainRequirements.assign(
                    static_cast<std::size_t>(nextVar), AmbientDomainKind::None);
                for (const auto& [typedVar, kind] : ambientTypedVars) {
                    const int varIdx = -varIndices.at(typedVar);
                    rule.varDomainRequirements[static_cast<std::size_t>(varIdx)] = kind;
                }
            }

            bool alreadyCovered = false;
            std::size_t firstReplaced = rules.size();
            std::size_t write = 0;
            for (std::size_t idx = 0; idx < rules.size(); ++idx) {
                if (sameUnaryImplicationRule(rules[idx], rule)) {
                    if (!alreadyCovered && firstReplaced == rules.size()
                        && domainRequirementsSubsume(rules[idx], rule)) {
                        alreadyCovered = true;
                    } else if (!alreadyCovered && domainRequirementsSubsume(rule, rules[idx])) {
                        if (firstReplaced == rules.size()) {
                            firstReplaced = write;
                            rules[write++] = rule;
                        }
                        continue;
                    }
                }
                if (write != idx) rules[write] = std::move(rules[idx]);
                ++write;
            }
            rules.resize(write);
            if (!alreadyCovered && firstReplaced == rules.size()) {
                rules.push_back(std::move(rule));
            }
        }

        if (!factFiles.empty() && !rules.empty()) {
            const FactFileDomainCoverage coverage = factFileDomainCoverage(factFiles);
            const bool hasEmptySetWitness = factFilesHaveEmptySetWitness(factFiles);
            const std::string domainSet = anchorDomainSet(anchorAtom, configurations);
            const bool allowIn = !domainSet.empty() && coverage.everyFileHasIn
                && configurations.count("in") != 0;
            const bool allowSubset = !domainSet.empty() && coverage.everyFileHasSubset
                && configurations.count("subset") != 0 && hasEmptySetWitness;
            const std::unordered_set<std::string> anchorArgSet(
                targetAnchorArgs.begin(), targetAnchorArgs.end());
            const std::size_t kMaxRewrittenPremises = std::min<std::size_t>(
                static_cast<std::size_t>(CeJoinRule::kMaxPremises),
                static_cast<std::size_t>(ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS - 2));

            std::vector<std::string> converses;
            std::vector<std::size_t> ruleIndices;
            converses.reserve(rules.size());
            ruleIndices.reserve(rules.size());
            for (std::size_t r = 0; r < rules.size(); ++r) {
                const UnaryImplicationRule& rule = rules[r];
                int maxVarIdx = -1;
                for (int slot : rule.premiseSlotMap)
                    if (slot <= 0) maxVarIdx = std::max(maxVarIdx, -slot);
                for (int slot : rule.conclusionSlotMap)
                    if (slot <= 0) maxVarIdx = std::max(maxVarIdx, -slot);

                std::vector<std::string> varNames;
                std::set<std::string> varSet;
                int candidateNum = 1;
                for (int v = 0; v <= maxVarIdx; ++v) {
                    while (anchorArgSet.count(std::to_string(candidateNum)) != 0)
                        ++candidateNum;
                    std::string name = std::to_string(candidateNum++);
                    varSet.insert(name);
                    varNames.push_back(std::move(name));
                }

                const auto mapSlots = [&](const std::vector<int>& slotMap) {
                    std::vector<std::string> args;
                    args.reserve(slotMap.size());
                    for (int slot : slotMap) {
                        if (slot > 0) args.push_back(targetAnchorArgs[static_cast<std::size_t>(slot - 1)]);
                        else args.push_back(varNames[static_cast<std::size_t>(-slot)]);
                    }
                    return args;
                };
                const std::vector<std::string> premArgs = mapSlots(rule.premiseSlotMap);
                const std::vector<std::string> headArgs = mapSlots(rule.conclusionSlotMap);
                const std::string premAtom = formatFlatAtom(rule.premiseNegated, rule.premisePred, premArgs);
                const std::string headAtom = formatFlatAtom(rule.conclusionNegated, rule.conclusionPred, headArgs);

                const std::unordered_map<std::string, std::string> varDefSets =
                    inferAtomChainVarDefSets(anchorAtom, { premAtom }, { premArgs },
                        headAtom, headArgs, varSet, varNames, configurations);

                std::vector<std::string> conversePremises;
                std::unordered_set<std::string> heldVars;
                bool skip = false;
                for (const std::string& v : varNames) {
                    const auto vtIt = varDefSets.find(v);
                    assert(vtIt != varDefSets.end()
                        && "extractUnaryImplicationRules: every variable has a definition set");
                    if (vtIt->second == "(1)") {
                        if (allowIn) {
                            std::string typing = "(in[" + v + "," + domainSet + "])";
                            if (typing != headAtom) {
                                conversePremises.push_back(std::move(typing));
                                heldVars.insert(v);
                            }
                        } else if (coverage.anyFileHasNonDomainIn) {
                            skip = true;
                            break;
                        }
                    } else if (vtIt->second == "P(1)") {
                        if (allowSubset) {
                            std::string typing = "(subset[" + v + "," + domainSet + "])";
                            if (typing != headAtom) {
                                conversePremises.push_back(std::move(typing));
                                heldVars.insert(v);
                            }
                        } else if (coverage.anyFileHasNonDomainSubset) {
                            skip = true;
                            break;
                        }
                    }
                }
                if (skip) continue;
                conversePremises.push_back(headAtom);
                for (const std::string& arg : headArgs)
                    if (varSet.count(arg) != 0) heldVars.insert(arg);

                bool premVarsBound = true;
                for (const std::string& arg : premArgs) {
                    if (varSet.count(arg) != 0 && heldVars.count(arg) == 0) {
                        premVarsBound = false;
                        break;
                    }
                }
                assert(premVarsBound
                    && "extractUnaryImplicationRules: every premise variable occurs in the conclusion");
                if (conversePremises.size() > kMaxRewrittenPremises) continue;

                std::vector<std::string> fullChain;
                fullChain.reserve(1 + conversePremises.size());
                fullChain.push_back(anchorAtom);
                for (std::string& p : conversePremises) fullChain.push_back(std::move(p));
                converses.push_back(ImplicationBuilder::reconstructImplicationFullBind(fullChain, premAtom));
                ruleIndices.push_back(r);
            }

            if (!converses.empty()) {
                CeFactJoin localJoin;
                const std::vector<CeFactJoinTally> tallies =
                    judgeByFactJoin(localJoin, factFiles, converses, /*skipDecided=*/false);
                assert(tallies.size() == converses.size()
                    && "extractUnaryImplicationRules: one tally per converse conjecture");
                for (std::size_t k = 0; k < tallies.size(); ++k) {
                    if (tallies[k].passesRead > 0 && tallies[k].refuted)
                        rules[ruleIndices[k]].strict = true;
                }
            }
        }
        return rules;
    }

    /// @brief RAII guard releasing a heap tree returned by `ce::parseExpr`.
    /// @details Ensures every deductive formula walk frees its parsed tree on
    ///          all exit paths without leaking.
    struct TreeNodeGuard {
        ce::TreeNode1* root = nullptr;
        ~TreeNodeGuard() {
            if (root != nullptr) ce::deleteTree(root);
        }
    };

    /// @brief Scope-local predicate-to-ambient-domain rule used during deductive
    ///        domain typing before anchor-slot conversion.
    struct LocalTypingRule {
        std::string predName;
        int arity = 0;
        std::vector<std::pair<int, std::string>> fixedTokens;
        std::vector<std::pair<int, AmbientDomainKind>> impliedSlots;
    };

    /// @brief Accumulated sound domain facts and local rules inside one
    ///        deductive scope.
    struct DomainScopeState {
        std::unordered_set<std::string> inTokens;
        std::unordered_set<std::string> subsetTokens;
        std::vector<std::pair<std::string, std::string>> inEdges;
        std::vector<std::pair<std::string, std::string>> subsetEdges;
        std::vector<std::pair<std::string, std::string>> eqEdges;
        std::vector<std::pair<std::string, std::vector<std::string>>> posAtoms;
        std::vector<LocalTypingRule> localRules;
    };

    /// @brief Shared read-only tables and counters for one deductive domain-typing
    ///        collection pass.
    struct DomainCollectorEnv {
        const ce::CoreExpressionMap& configurations;
        DefinitionExpansion& expansion;
        std::string domainSet;
        const std::vector<LocalTypingRule>* externalRules = nullptr;
        int nextFreshId = 0;
        static constexpr int kMaxExpandDepth = 5;
        static constexpr int kMaxDisjunctionDepth = 2;
    };

    /// @brief Apply @p rules to all collected positive flat atoms in @p state.
    /// @details Inserts implied element or subset tokens whenever a positive
    ///          atom matches predicate, arity, and all fixed argument tokens.
    /// @param state Scope state whose `posAtoms` are scanned and sets updated.
    /// @param rules Candidate typing rules to fire.
    /// @return True iff at least one new token was inserted.
    /// @invariant Pure with respect to rule definitions.
    static bool applyLocalTypingRules(DomainScopeState& state,
        const std::vector<LocalTypingRule>& rules) {
        bool changed = false;
        for (const LocalTypingRule& rule : rules) {
            for (const auto& [pred, args] : state.posAtoms) {
                if (pred != rule.predName || static_cast<int>(args.size()) != rule.arity)
                    continue;
                bool matched = true;
                for (const auto& [argIdx, tok] : rule.fixedTokens) {
                    if (args[static_cast<std::size_t>(argIdx)] != tok) {
                        matched = false;
                        break;
                    }
                }
                if (!matched) continue;
                for (const auto& [argIdx, kind] : rule.impliedSlots) {
                    const std::string& target = args[static_cast<std::size_t>(argIdx)];
                    if (kind == AmbientDomainKind::InDomain) {
                        if (state.inTokens.insert(target).second) changed = true;
                    } else if (kind == AmbientDomainKind::SubsetDomain) {
                        if (state.subsetTokens.insert(target).second) changed = true;
                    }
                }
            }
        }
        return changed;
    }

    /// @brief Close @p state under typing rules, positive equalities,
    ///        `(in[x, S])` with `S <= domainSet`, and `(subset[A, B])` with
    ///        `B <= domainSet`.
    /// @details Repeats to a least fixpoint over the finite token universe of
    ///          @p state.
    /// @param state Scope state to saturate in place.
    /// @param externalRules Optional anchor-derived typing rules in token form.
    /// @return Nothing.
    /// @invariant Terminates because only existing tokens enter bounded sets.
    static void closeDomainScope(DomainScopeState& state,
        const std::vector<LocalTypingRule>* externalRules) {
        bool changed = true;
        while (changed) {
            changed = false;
            if (externalRules != nullptr && applyLocalTypingRules(state, *externalRules))
                changed = true;
            if (applyLocalTypingRules(state, state.localRules))
                changed = true;
            for (const auto& [a, b] : state.eqEdges) {
                if (state.inTokens.count(a) != 0 && state.inTokens.insert(b).second)
                    changed = true;
                if (state.inTokens.count(b) != 0 && state.inTokens.insert(a).second)
                    changed = true;
                if (state.subsetTokens.count(a) != 0 && state.subsetTokens.insert(b).second)
                    changed = true;
                if (state.subsetTokens.count(b) != 0 && state.subsetTokens.insert(a).second)
                    changed = true;
            }
            for (const auto& [x, s] : state.inEdges) {
                if (state.subsetTokens.count(s) != 0 && state.inTokens.insert(x).second)
                    changed = true;
            }
            for (const auto& [a, b] : state.subsetEdges) {
                if (state.subsetTokens.count(b) != 0 && state.subsetTokens.insert(a).second)
                    changed = true;
            }
        }
    }

    /// @brief Recursively collect sound positive ambient domain facts from an
    ///        MPL expression.
    /// @details Uses only sound positive eliminations: conjunction union,
    ///          existential witness opening, disjunction intersection up to
    ///          `DomainCollectorEnv::kMaxDisjunctionDepth`, universal
    ///          predicate-typing rule extraction (such as `fXY`/`fXYZ` and
    ///          `identity`, requiring every bound variable to occur exactly once
    ///          in the guard so diagonal constraints are never dropped), and
    ///          single-variable subset introduction. Negated flat atoms
    ///          contribute zero facts.
    /// @param expr MPL expression text to inspect.
    /// @param state Scope state accumulating facts and local rules.
    /// @param env Shared configuration, expansion view, and counters.
    /// @param expandDepth Current predicate-expansion depth.
    /// @param disjDepth Current disjunction-branching depth.
    /// @param extractLocalRules True when universal guards may record local rules.
    /// @param activePreds Predicates currently on the expansion stack.
    /// @return Nothing.
    /// @invariant Terminates deterministically under bounded expansion and
    ///            disjunction depths; every parsed tree is freed via `TreeNodeGuard`.
    static void collectDomainFacts(const std::string& expr,
        DomainScopeState& state,
        DomainCollectorEnv& env,
        int expandDepth,
        int disjDepth,
        bool extractLocalRules,
        std::unordered_set<std::string>& activePreds) {
        if (expr.empty()) return;
        TreeNodeGuard guard{ ce::parseExpr(expr) };
        const ce::TreeNode1* node = guard.root;
        if (node == nullptr) return;

        if (node->value == "&") {
            if (node->left != nullptr) {
                collectDomainFacts(ce::treeToExpr(node->left), state, env,
                    expandDepth, disjDepth, extractLocalRules, activePreds);
            }
            if (node->right != nullptr) {
                collectDomainFacts(ce::treeToExpr(node->right), state, env,
                    expandDepth, disjDepth, extractLocalRules, activePreds);
            }
            return;
        }

        if (node->value == "!&") {
            if (disjDepth >= DomainCollectorEnv::kMaxDisjunctionDepth
                || node->left == nullptr || node->right == nullptr) {
                return;
            }
            DomainScopeState leftState = state;
            DomainScopeState rightState = state;
            collectDomainFacts(DefinitionExpansion::negate(ce::treeToExpr(node->left)),
                leftState, env, expandDepth, disjDepth + 1, extractLocalRules, activePreds);
            closeDomainScope(leftState, env.externalRules);
            collectDomainFacts(DefinitionExpansion::negate(ce::treeToExpr(node->right)),
                rightState, env, expandDepth, disjDepth + 1, extractLocalRules, activePreds);
            closeDomainScope(rightState, env.externalRules);
            for (const std::string& tok : leftState.inTokens) {
                if (rightState.inTokens.count(tok) != 0) state.inTokens.insert(tok);
            }
            for (const std::string& tok : leftState.subsetTokens) {
                if (rightState.subsetTokens.count(tok) != 0) state.subsetTokens.insert(tok);
            }
            return;
        }

        if (node->value.rfind("!>[", 0) == 0) {
            if (node->left == nullptr || node->right == nullptr) return;
            const std::vector<std::string> boundVars = ce::getArgs(node->value);
            std::map<std::string, std::string> renameMap;
            for (const std::string& v : boundVars)
                renameMap.emplace(v, "__dt_" + std::to_string(env.nextFreshId++));
            const std::string renamedGuard =
                ce::replaceKeysInString(ce::treeToExpr(node->left), renameMap);
            const std::string renamedBody =
                ce::replaceKeysInString(ce::treeToExpr(node->right), renameMap);
            collectDomainFacts(renamedGuard, state, env,
                expandDepth, disjDepth, extractLocalRules, activePreds);
            collectDomainFacts(DefinitionExpansion::negate(renamedBody), state, env,
                expandDepth, disjDepth, extractLocalRules, activePreds);
            return;
        }

        if (node->value.rfind(">[", 0) == 0) {
            if (node->left == nullptr || node->right == nullptr) return;
            const std::vector<std::string> boundVars = ce::getArgs(node->value);
            if (boundVars.empty()) return;
            std::map<std::string, std::string> renameMap;
            std::vector<std::string> freshVars;
            freshVars.reserve(boundVars.size());
            std::unordered_set<std::string> freshVarSet;
            for (const std::string& v : boundVars) {
                const std::string fresh = "__dt_" + std::to_string(env.nextFreshId++);
                renameMap.emplace(v, fresh);
                freshVars.push_back(fresh);
                freshVarSet.insert(fresh);
            }
            const std::string renamedGuard =
                ce::replaceKeysInString(ce::treeToExpr(node->left), renameMap);
            const std::string renamedBody =
                ce::replaceKeysInString(ce::treeToExpr(node->right), renameMap);
            if (!isFlatAtomText(renamedGuard) || renamedGuard.front() == '!') return;
            const std::string gPred = ce::extractExpression(renamedGuard);
            const std::vector<std::string> gArgs = ce::getArgs(renamedGuard);

            // (b) Single-variable subset introduction: (>[x](in[x,S])B) with B |- in[x,N].
            if (freshVars.size() == 1 && gPred == "in" && gArgs.size() == 2
                && gArgs[0] == freshVars[0] && gArgs[1] != freshVars[0]
                && gArgs[1] != env.domainSet) {
                DomainScopeState child;
                child.inTokens = state.inTokens;
                child.subsetTokens = state.subsetTokens;
                child.inEdges.emplace_back(freshVars[0], gArgs[1]);
                collectDomainFacts(renamedBody, child, env,
                    expandDepth, disjDepth, /*extractLocalRules=*/false, activePreds);
                closeDomainScope(child, env.externalRules);
                if (child.inTokens.count(freshVars[0]) != 0)
                    state.subsetTokens.insert(gArgs[1]);
                return;
            }

            // (a) Predicate typing rule extraction: (>[v...](P[gArgs])B) implying domain membership.
            // Every bound variable must occur exactly once in gArgs because LocalTypingRule
            // cannot represent diagonal equality constraints between non-anchor slots.
            if (extractLocalRules && gPred != "in" && gPred != "subset" && gPred != "=") {
                bool boundDistinctAndPresent = true;
                std::unordered_set<std::string> seenBoundInGuard;
                for (const std::string& arg : gArgs) {
                    if (freshVarSet.count(arg) != 0 && !seenBoundInGuard.insert(arg).second) {
                        boundDistinctAndPresent = false;
                        break;
                    }
                }
                if (boundDistinctAndPresent && seenBoundInGuard.size() != freshVarSet.size())
                    boundDistinctAndPresent = false;
                if (boundDistinctAndPresent) {
                    DomainScopeState child;
                    child.inTokens = state.inTokens;
                    child.subsetTokens = state.subsetTokens;
                    child.posAtoms.emplace_back(gPred, gArgs);
                    collectDomainFacts(renamedBody, child, env,
                        expandDepth, disjDepth, /*extractLocalRules=*/false, activePreds);
                    closeDomainScope(child, env.externalRules);
                    LocalTypingRule localRule;
                    localRule.predName = gPred;
                    localRule.arity = static_cast<int>(gArgs.size());
                    for (std::size_t idx = 0; idx < gArgs.size(); ++idx) {
                        const std::string& arg = gArgs[idx];
                        if (freshVarSet.count(arg) != 0) {
                            if (child.inTokens.count(arg) != 0 && state.inTokens.count(arg) == 0) {
                                localRule.impliedSlots.emplace_back(
                                    static_cast<int>(idx), AmbientDomainKind::InDomain);
                            } else if (child.subsetTokens.count(arg) != 0
                                && state.subsetTokens.count(arg) == 0) {
                                localRule.impliedSlots.emplace_back(
                                    static_cast<int>(idx), AmbientDomainKind::SubsetDomain);
                            }
                        } else {
                            localRule.fixedTokens.emplace_back(static_cast<int>(idx), arg);
                        }
                    }
                    if (!localRule.impliedSlots.empty())
                        state.localRules.push_back(std::move(localRule));
                }
            }
            return;
        }

        if (node->left == nullptr && node->right == nullptr) {
            if (node->value.empty() || node->value.front() == '!') return;
            const std::string atom = "(" + node->value + ")";
            if (!isFlatAtomText(atom)) return;
            const std::string pred = ce::extractExpression(atom);
            const std::vector<std::string> args = ce::getArgs(atom);
            if (pred == "=" && args.size() == 2) {
                state.eqEdges.emplace_back(args[0], args[1]);
                return;
            }
            if (pred == "in" && args.size() == 2) {
                if (args[1] == env.domainSet) state.inTokens.insert(args[0]);
                else state.inEdges.emplace_back(args[0], args[1]);
                return;
            }
            if (pred == "subset" && args.size() == 2) {
                if (args[1] == env.domainSet) state.subsetTokens.insert(args[0]);
                else state.subsetEdges.emplace_back(args[0], args[1]);
                return;
            }
            state.posAtoms.emplace_back(pred, args);
            if (expandDepth < DomainCollectorEnv::kMaxExpandDepth
                && pred.rfind("Anchor", 0) != 0
                && !isCompiledHelperPredicate(pred)
                && activePreds.count(pred) == 0
                && env.configurations.count(pred) != 0) {
                const std::string expanded = env.expansion.expandExpr(atom);
                if (!expanded.empty() && expanded != atom) {
                    activePreds.insert(pred);
                    collectDomainFacts(expanded, state, env,
                        expandDepth + 1, disjDepth, extractLocalRules, activePreds);
                    activePreds.erase(pred);
                }
            }
        }
    }

    /// @brief Sort and deduplicate a `DomainTypingRule` vector deterministically.
    /// @details Sorts internal `fixedAnchorSlots` and `impliedSlots` on each rule
    ///          before sorting and adjacent-deduplicating the outer vector.
    /// @param rules Typing rule vector normalized in place.
    /// @return Nothing.
    /// @invariant Deterministic output independent of input insertion order.
    static void normalizeDomainTypingRules(std::vector<DomainTypingRule>& rules) {
        for (DomainTypingRule& rule : rules) {
            std::sort(rule.fixedAnchorSlots.begin(), rule.fixedAnchorSlots.end());
            rule.fixedAnchorSlots.erase(
                std::unique(rule.fixedAnchorSlots.begin(), rule.fixedAnchorSlots.end()),
                rule.fixedAnchorSlots.end());
            std::sort(rule.impliedSlots.begin(), rule.impliedSlots.end());
            rule.impliedSlots.erase(
                std::unique(rule.impliedSlots.begin(), rule.impliedSlots.end()),
                rule.impliedSlots.end());
        }
        const auto ruleLess = [](const DomainTypingRule& a, const DomainTypingRule& b) {
            if (a.predName != b.predName) return a.predName < b.predName;
            if (a.arity != b.arity) return a.arity < b.arity;
            if (a.fixedAnchorSlots != b.fixedAnchorSlots)
                return a.fixedAnchorSlots < b.fixedAnchorSlots;
            return a.impliedSlots < b.impliedSlots;
        };
        const auto ruleEq = [](const DomainTypingRule& a, const DomainTypingRule& b) {
            return a.predName == b.predName && a.arity == b.arity
                && a.fixedAnchorSlots == b.fixedAnchorSlots
                && a.impliedSlots == b.impliedSlots;
        };
        std::sort(rules.begin(), rules.end(), ruleLess);
        rules.erase(std::unique(rules.begin(), rules.end(), ruleEq), rules.end());
    }

    /// @brief Extract sound ambient domain-typing facts and predicate rules for
    ///        a target anchor atom from its definition, optional proved theorems,
    ///        and optional verified anchor typing facts.
    ///
    /// @details Expands @p anchorAtom using sound positive eliminations only
    /// (conjunction union, existential witness opening, disjunction intersection
    /// up to bounded depth, universal function-domain rules such as `fXY`/`fXYZ`
    /// and `identity` whose bound variables occur once in the guard, and
    /// single-variable subset introduction) to collect `inAnchorSlots`,
    /// `subsetAnchorSlots`, and anchor-fixed `DomainTypingRule` entries. Also
    /// scans @p theorems across transitive anchor bridges for single-premise
    /// positive flat-atom theorems `A, (P[...]) => (in[v, N])` or
    /// `(subset[v, N])` whose predicate `P` is configured, non-anchor,
    /// non-helper, and not `=`/`in`/`subset` and whose non-anchor premise
    /// arguments are pairwise distinct (rejecting diagonal constraints).
    /// Negated atoms never contribute domain facts.
    /// @param anchorAtom Target batch anchor atom `(Anchor...[...])`.
    /// @param configurations Batch's compiled expression configurations.
    /// @param theorems Optional proved/external/bridge-only theorem rows (MPL).
    /// @param anchorTypingFacts Optional verified `(in[slot_i,slot_j])` facts.
    /// @return Deterministically sorted `DomainTypingTable` for @p anchorAtom.
    /// @invariant @p anchorAtom starts with `"(Anchor"` (asserted).
    /// @see DomainTypingTable, DomainTypingRule, UnaryImplicationRule,
    ///      dropSubsumedConjectures.
    DomainTypingTable extractDomainTypingRules(
        const std::string& anchorAtom,
        const ce::CoreExpressionMap& configurations,
        const std::vector<std::string>& theorems,
        const std::unordered_set<std::string>& anchorTypingFacts) {
        assert(anchorAtom.rfind("(Anchor", 0) == 0
            && "extractDomainTypingRules: anchorAtom starts with '(Anchor'");
        DomainTypingTable table;
        table.anchorName = ce::extractExpression(anchorAtom);
        const std::vector<std::string> targetAnchorArgs = ce::getArgs(anchorAtom);
        table.anchorArity = static_cast<int>(targetAnchorArgs.size());
        const std::string domainSet = anchorDomainSet(anchorAtom, configurations);
        if (domainSet.empty()) return table;
        assert(!targetAnchorArgs.empty() && domainSet == targetAnchorArgs[0]
            && "extractDomainTypingRules: unique domain set sits at anchor slot 1");
        table.domainAnchorSlot = 1;

        CompiledExpressionMap emptyCompiled;
        DefinitionExpansion expansion(configurations, emptyCompiled);
        DomainCollectorEnv env{ configurations, expansion, domainSet, nullptr, 0 };
        DomainScopeState anchorState;
        anchorState.subsetTokens.insert(domainSet);
        std::unordered_set<std::string> activePreds{ table.anchorName };
        const std::string expandedAnchor = expansion.expandExpr(anchorAtom);
        if (!expandedAnchor.empty() && expandedAnchor != anchorAtom) {
            collectDomainFacts(expandedAnchor, anchorState, env,
                /*expandDepth=*/1, /*disjDepth=*/0, /*extractLocalRules=*/true, activePreds);
        }
        closeDomainScope(anchorState, nullptr);

        for (std::size_t s = 0; s < targetAnchorArgs.size(); ++s) {
            const std::string& tok = targetAnchorArgs[s];
            const int slot1Based = static_cast<int>(s + 1);
            if (anchorState.inTokens.count(tok) != 0
                || anchorTypingFacts.count("(in[" + tok + "," + domainSet + "])") != 0) {
                table.inAnchorSlots.push_back(slot1Based);
            }
            if (anchorState.subsetTokens.count(tok) != 0)
                table.subsetAnchorSlots.push_back(slot1Based);
        }

        for (const LocalTypingRule& local : anchorState.localRules) {
            DomainTypingRule rule;
            rule.predName = local.predName;
            rule.arity = local.arity;
            bool allAnchor = true;
            for (const auto& [argIdx, tok] : local.fixedTokens) {
                const auto at = std::find(targetAnchorArgs.begin(), targetAnchorArgs.end(), tok);
                if (at == targetAnchorArgs.end()) {
                    allAnchor = false;
                    break;
                }
                rule.fixedAnchorSlots.emplace_back(
                    argIdx, static_cast<int>(at - targetAnchorArgs.begin() + 1));
            }
            if (!allAnchor) continue;
            rule.impliedSlots = local.impliedSlots;
            table.rules.push_back(std::move(rule));
        }

        if (!theorems.empty()) {
            using AnchorKey = std::pair<std::string, int>;
            const std::map<AnchorKey, std::vector<int>> bridgeMap =
                buildAnchorBridgeSlotMap(theorems, anchorAtom, configurations);
            for (const std::string& theorem : theorems) {
                std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
                const std::string head = ce::disintegrateImplication(theorem, chain, configurations);
                if (chain.size() != 2) continue;
                const std::string& ruleAnchor = std::get<0>(chain[0]);
                const std::string ruleAnchorName = ce::extractExpression(ruleAnchor);
                const std::vector<std::string> ruleAnchorArgs = ce::getArgs(ruleAnchor);
                const auto bridgeIt = bridgeMap.find(
                    AnchorKey{ ruleAnchorName, static_cast<int>(ruleAnchorArgs.size()) });
                if (bridgeIt == bridgeMap.end()) continue;
                const std::vector<int>& anchorSlotToTarget = bridgeIt->second;
                const std::string ruleDomainSet = anchorDomainSet(ruleAnchor, configurations);
                if (ruleDomainSet.empty() || anchorSlotToTarget.empty()
                    || anchorSlotToTarget[0] != table.domainAnchorSlot) {
                    continue;
                }
                const std::string& premise = std::get<0>(chain[1]);
                if (!isFlatAtomText(premise) || premise.front() == '!'
                    || !isFlatAtomText(head) || head.front() == '!') {
                    continue;
                }
                const std::string headPred = ce::extractExpression(head);
                if (headPred != "in" && headPred != "subset") continue;
                const std::vector<std::string> headArgs = ce::getArgs(head);
                if (headArgs.size() != 2 || headArgs[1] != ruleDomainSet) continue;
                if (std::find(ruleAnchorArgs.begin(), ruleAnchorArgs.end(), headArgs[0])
                    != ruleAnchorArgs.end()) {
                    continue;
                }
                const std::string premPred = ce::extractExpression(premise);
                if (premPred.rfind("Anchor", 0) == 0 || isCompiledHelperPredicate(premPred)
                    || premPred == "=" || premPred == "in" || premPred == "subset"
                    || configurations.count(premPred) == 0) {
                    continue;
                }
                const std::vector<std::string> pArgs = ce::getArgs(premise);
                const AmbientDomainKind kind = (headPred == "in")
                    ? AmbientDomainKind::InDomain : AmbientDomainKind::SubsetDomain;
                DomainTypingRule rule;
                rule.predName = premPred;
                rule.arity = static_cast<int>(pArgs.size());
                bool distinctNonAnchorArgs = true;
                std::unordered_set<std::string> seenNonAnchorArgs;
                for (std::size_t idx = 0; idx < pArgs.size(); ++idx) {
                    const auto at = std::find(
                        ruleAnchorArgs.begin(), ruleAnchorArgs.end(), pArgs[idx]);
                    if (at != ruleAnchorArgs.end()) {
                        rule.fixedAnchorSlots.emplace_back(
                            static_cast<int>(idx),
                            anchorSlotToTarget[static_cast<std::size_t>(at - ruleAnchorArgs.begin())]);
                    } else {
                        if (!seenNonAnchorArgs.insert(pArgs[idx]).second) {
                            distinctNonAnchorArgs = false;
                            break;
                        }
                        if (pArgs[idx] == headArgs[0]) {
                            rule.impliedSlots.emplace_back(static_cast<int>(idx), kind);
                        }
                    }
                }
                if (distinctNonAnchorArgs && !rule.impliedSlots.empty())
                    table.rules.push_back(std::move(rule));
            }
        }

        normalizeDomainTypingRules(table.rules);
        return table;
    }

    /// @brief Read a conjecture as a chain of atoms under its anchor, with the
    /// commutative or proved symmetric twin of every atom.
    ///
    /// @details Splits the chain (`ce::disintegrateImplication`). A chain
    /// with a premise after its anchor whose premises and conclusion are
    /// atoms, positive or negated, fills @p shape: the shape the conjecture
    /// filter judges (D-757). An `in3` atom has a twin: its two input
    /// arguments exchanged when its operation argument is the anchor's
    /// argument at a declared commutative position
    /// (D-766). Otherwise, a matching proved rule in @p symmetricRules exchanges
    /// its two variable slots when all fixed slots match the anchor.
    /// @param conjecture The conjecture (raw MPL).
    /// @param configurations The batch's compiled definitions.
    /// @param commutativePositions The declared commutative anchor positions,
    ///        1-based, ascending.
    /// @param shape Receives the chain when it is one.
    /// @param symmetricRules Optional proved two-slot predicate symmetry rules.
    /// @return True iff the conjecture is a chain of atoms with a premise
    ///         after its anchor.
    /// @invariant Pure; the chain starts with an anchor, the positions are
    ///            ascending, every @p symmetricRules entry has `0 <= slotA < slotB < arity`,
    ///            with a declared commutative operator `in3`
    ///            is configured with two inputs, one output and an operation
    ///            slot, and every `in3` atom has its configured number of
    ///            arguments (asserted).
    /// @see redundancyChecks, conjectureSubsumes, conjectureSymmetricEquivalent,
    ///      dropSubsumedConjectures, extractSymmetricPredicateRules.
    bool readAtomChainConjecture(const std::string& conjecture,
        const ce::CoreExpressionMap& configurations, const std::vector<int16_t>& commutativePositions,
        AtomChainConjecture& shape, const std::vector<SymmetricPredicateRule>& symmetricRules) {
        assert(std::is_sorted(commutativePositions.begin(), commutativePositions.end())
            && "readAtomChainConjecture: the commutative positions are ascending");
        for (const SymmetricPredicateRule& rule : symmetricRules) {
            assert(0 <= rule.slotA && rule.slotA < rule.slotB && rule.slotB < rule.arity
                && "readAtomChainConjecture: symmetric rule slots are valid and ordered");
            for (const auto& [argIdx, anchorSlot1Based] : rule.anchorSlotPositions) {
                assert(argIdx >= 0 && argIdx < rule.arity && anchorSlot1Based >= 1
                    && "readAtomChainConjecture: symmetric rule anchor slot mapping is valid");
            }
        }
        std::vector<std::tuple<std::string, std::vector<std::string>,
                               std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(conjecture, chain, configurations);
        assert(!chain.empty() && std::get<0>(chain[0]).rfind("(Anchor", 0) == 0
            && "readAtomChainConjecture: a conjecture starts with its anchor");
        // An atom, positive or negated, holds no nested expression:
        // `(name[args])` or `!(name[args])`. A check block holds atoms only,
        // and its typing asserts on any other leaf (an existence conclusion
        // of a supplied conjecture).
        if (chain.size() < 2 || !isFlatAtomText(head)) return false;
        for (std::size_t p = 1; p < chain.size(); ++p)
            if (!isFlatAtomText(std::get<0>(chain[p]))) return false;

        const std::string anchorName = ce::extractExpression(std::get<0>(chain[0]));
        const std::vector<std::string> anchorArgs = ce::getArgs(std::get<0>(chain[0]));
        const auto twinOf = [&](const std::string& atom) {
            return atomTwinWithRules(atom, anchorName, anchorArgs, configurations,
                commutativePositions, symmetricRules);
        };

        AtomChainConjecture read;
        read.anchor = std::get<0>(chain[0]);
        std::set<std::string> seenVariables;
        for (std::size_t p = 1; p < chain.size(); ++p) {
            read.premises.push_back(std::get<0>(chain[p]));
            read.premiseTwins.push_back(twinOf(read.premises.back()));
            for (const std::string& variable : std::get<1>(chain[p]))
                if (seenVariables.insert(variable).second) read.variables.push_back(variable);
        }
        read.head = head;
        read.headTwin = twinOf(head);
        shape = std::move(read);
        return true;
    }

    /// @brief The checks of the conjecture filter for a conjecture list.
    ///
    /// @details Per judged conjecture `A, P1, ..., Pn ⇒ H`: one
    /// redundant-premise check per Pi (facts A, the anchor's atoms and every
    /// Pj with j ≠ i; goal Pi), then one self-cancelling check (facts A, the
    /// anchor's atoms and every Pi; goal H; the chain's variables after the
    /// anchor). A conjecture is judged when it is a chain of atoms
    /// (`readAtomChainConjecture`): it has a premise after its anchor and
    /// every such premise and its conclusion are atoms, positive or negated
    /// (D-757).
    /// @param conjectures The conjectures (raw MPL).
    /// @param configurations The batch's compiled definitions.
    /// @param anchorFacts The atoms of the anchor's definition.
    /// @return The checks in conjecture order: premise checks in chain order,
    ///         then the self-cancelling check.
    /// @invariant Pure; every chain starts with an anchor (asserted).
    /// @see filterRedundantConjectures.
    std::vector<RedundancyCheck> redundancyChecks(const std::vector<std::string>& conjectures,
        const ce::CoreExpressionMap& configurations, const std::vector<std::string>& anchorFacts) {
        std::vector<RedundancyCheck> checks;
        for (std::size_t c = 0; c < conjectures.size(); ++c) {
            // No commutative positions: the checks need no twins.
            AtomChainConjecture shape;
            if (!readAtomChainConjecture(conjectures[c], configurations, {}, shape)) continue;
            std::vector<std::string> prefix;
            prefix.reserve(1 + anchorFacts.size());
            prefix.push_back(shape.anchor);
            prefix.insert(prefix.end(), anchorFacts.begin(), anchorFacts.end());
            for (std::size_t missing = 0; missing < shape.premises.size(); ++missing) {
                RedundancyCheck check;
                check.conjecture = c;
                check.kind = ConjectureCheckKind::redundantPremise;
                check.facts = prefix;
                for (std::size_t p = 0; p < shape.premises.size(); ++p)
                    if (p != missing) check.facts.push_back(shape.premises[p]);
                check.goal = shape.premises[missing];
                checks.push_back(std::move(check));
            }
            RedundancyCheck cancellation;
            cancellation.conjecture = c;
            cancellation.kind = ConjectureCheckKind::selfCancelling;
            cancellation.facts = prefix;
            cancellation.facts.insert(cancellation.facts.end(), shape.premises.begin(), shape.premises.end());
            cancellation.variables = shape.variables;
            cancellation.goal = shape.head;
            checks.push_back(std::move(cancellation));
        }
        return checks;
    }

    /// @brief Did a redundancy check derive its goal?
    ///
    /// @details A history row for the goal at `main` records a derivation:
    /// the goal seed writes none. Contradictory facts derive every goal.
    /// @param node The node, resident.
    /// @param goal The node's goal.
    /// @return True iff the node derived its goal or found its facts
    ///         contradictory.
    /// @invariant Mints nothing.
    /// @see filterRedundantConjectures.
    bool redundancyGoalDerived(const Memory& node, const std::string& goal) {
        if (node.mainContradiction) return true;
        int64_t key = 0;
        if (!lookupOriginKey(node.originInterner, StrSpan(goal), StrSpan("main", 4), key))
            return false;
        const int32_t id = node.exprOriginMap.lookup(key);
        return id != 0 && node.exprOriginMap.runLen(id) > 0;
    }

    /// @brief Did a self-cancelling check make two different variables of its
    /// conjecture equal?
    ///
    /// @details Searches the check block's equality classes at `main` (a
    /// non-minting read of the block's state) for a class with two of
    /// @p variables; anchor names and copied anchor values do not count
    /// (D-757).
    /// @param node The check block, resident.
    /// @param variables The conjecture's variables.
    /// @param first Receives the first of the two variables in member order.
    /// @param second Receives the second of the two variables.
    /// @return True iff one class at `main` holds two of @p variables.
    /// @invariant Mints nothing; @p variables is not empty (asserted).
    /// @see filterRedundantConjectures.
    bool selfCancellingPair(const Memory& node, const std::vector<std::string>& variables,
        std::string& first, std::string& second) {
        assert(!variables.empty() && "selfCancellingPair: a conjecture with variables");
        const std::set<std::string> wanted(variables.begin(), variables.end());
        for (const EquivalenceClass& equalityClass : node.decodeClassesAt("main")) {
            std::vector<std::string> members;
            for (const NameId id : equalityClass.memberIds) {
                std::string name = node.nameMap.decode(id);
                if (wanted.count(name) != 0) members.push_back(std::move(name));
            }
            if (members.size() >= 2) {
                first = members[0];
                second = members[1];
                return true;
            }
        }
        return false;
    }

    /// @brief Which variables of its conjecture did a full check make equal
    /// to an anchor value?
    ///
    /// @details Searches the check block's equality classes at `main` for
    /// classes holding a conjecture variable and an anchor value; each such
    /// variable and value of a class is one forced pair
    /// (D-765).
    /// @param node The check block, resident.
    /// @param variables The conjecture's variables.
    /// @param anchorValues The anchor's number arguments.
    /// @return The forced pairs in class decode order, then member order.
    /// @invariant Mints nothing; @p variables is not empty and shares no name
    ///            with @p anchorValues (asserted).
    /// @see equatesVariableWithAnchorValue, filterRedundantConjectures.
    std::vector<ForcedValue> forcedAnchorValues(const Memory& node,
        const std::vector<std::string>& variables, const std::vector<std::string>& anchorValues) {
        assert(!variables.empty() && "forcedAnchorValues: a conjecture with variables");
        const std::set<std::string> wanted(variables.begin(), variables.end());
        const std::set<std::string> values(anchorValues.begin(), anchorValues.end());
        for (const std::string& value : values)
            assert(wanted.count(value) == 0
                && "forcedAnchorValues: a conjecture variable is no anchor argument");
        std::vector<ForcedValue> forced;
        for (const EquivalenceClass& equalityClass : node.decodeClassesAt("main")) {
            std::vector<std::string> classVariables, classValues;
            for (const NameId id : equalityClass.memberIds) {
                std::string name = node.nameMap.decode(id);
                if (wanted.count(name) != 0) classVariables.push_back(std::move(name));
                else if (values.count(name) != 0) classValues.push_back(std::move(name));
            }
            for (const std::string& variable : classVariables)
                for (const std::string& value : classValues)
                    forced.push_back(ForcedValue{ variable, value });
        }
        return forced;
    }

    /// @brief Does a head equate a conjecture variable with an anchor value?
    ///
    /// @details A positive equality `(=[x,y])` with one side a conjecture
    /// variable and the other an anchor value, in either orientation
    /// (D-765).
    /// @param head The conjecture's head.
    /// @param variables The conjecture's variables.
    /// @param anchorValues The anchor's number arguments.
    /// @return True iff @p head is such an equality.
    /// @invariant Pure; an equality head has two arguments (asserted).
    /// @see forcedAnchorValues, filterRedundantConjectures,
    ///      premiseSetRetirements.
    bool equatesVariableWithAnchorValue(const std::string& head,
        const std::vector<std::string>& variables, const std::vector<std::string>& anchorValues) {
        // `(=[` opens only an equality atom; a negated equality starts with
        // `!` and a compound head with another operator.
        if (head.rfind("(=[", 0) != 0) return false;
        const std::vector<std::string> sides = ce::getArgs(head);
        assert(sides.size() == 2 && "equatesVariableWithAnchorValue: an equality has two sides");
        const auto isVariable = [&variables](const std::string& name) {
            return std::find(variables.begin(), variables.end(), name) != variables.end();
        };
        const auto isAnchorValue = [&anchorValues](const std::string& name) {
            return std::find(anchorValues.begin(), anchorValues.end(), name) != anchorValues.end();
        };
        return (isVariable(sides[0]) && isAnchorValue(sides[1]))
            || (isAnchorValue(sides[0]) && isVariable(sides[1]));
    }

    /// @brief Which open conjectures does pass 2 of the conjecture filter
    /// retire, given its check blocks' verdicts?
    ///
    /// @details Groups the verdicts by premise chain (D-758). A chain is
    /// forced when any open conjecture's full check found a forced pair;
    /// then a head that equates a variable with an anchor value is kept and
    /// goes only with the chain's first premise or contradictory verdict
    /// (D-765). A head `!h`, where h is the head of
    /// a kept conjecture of the chain that stays open, stays open with it,
    /// since its retirement would settle h as disproved; every other
    /// conjecture of a chain with a verdict goes with its first verdict.
    /// @param open The open conjectures, in registration order.
    /// @param dropped The dropped conjectures with their reasons.
    /// @param forced Per open conjecture, the forced pairs of its full check.
    /// @param configurations The batch's compiled definitions.
    /// @return The conjectures to retire with their reasons, in open order.
    /// @invariant Pure; @p forced has one entry per open conjecture and every
    ///            dropped conjecture is open (asserted).
    /// @see Prover::runIntermittentConjectureFilter.
    std::vector<RedundantConjecture> premiseSetRetirements(const std::vector<std::string>& open,
        const std::vector<RedundantConjecture>& dropped,
        const std::vector<std::vector<ForcedValue>>& forced,
        const ce::CoreExpressionMap& configurations) {
        assert(forced.size() == open.size()
            && "premiseSetRetirements: one forced list per open conjecture");
        // Per open conjecture: its premise chain (the key), its head and its
        // variables (the names the chain binds after the anchor).
        struct Shape {
            std::string key;
            std::string head;
            std::vector<std::string> variables;
            std::vector<std::string> anchorValues;
        };
        std::vector<Shape> shapes(open.size());
        std::unordered_map<std::string, std::size_t> position;
        for (std::size_t c = 0; c < open.size(); ++c) {
            std::vector<std::tuple<std::string, std::vector<std::string>,
                                   std::set<std::string>>> chain;
            shapes[c].head = ce::disintegrateImplication(open[c], chain, configurations);
            assert(!chain.empty() && std::get<0>(chain[0]).rfind("(Anchor", 0) == 0
                && "premiseSetRetirements: a conjecture starts with its anchor");
            for (std::size_t p = 0; p < chain.size(); ++p) {
                shapes[c].key += std::get<0>(chain[p]);
                shapes[c].key += '\n';
                if (p == 0) continue;
                for (const std::string& variable : std::get<1>(chain[p]))
                    if (std::find(shapes[c].variables.begin(), shapes[c].variables.end(), variable)
                        == shapes[c].variables.end())
                        shapes[c].variables.push_back(variable);
            }
            shapes[c].anchorValues = anchorNumberValues(std::get<0>(chain[0]), configurations);
            position.emplace(open[c], c);
        }

        // Per premise chain: the first verdict, the first premise or
        // contradictory verdict, and whether a full check found it forced.
        struct ChainVerdict {
            std::string reason;
            std::string headFreeReason;
            bool forced = false;
        };
        std::unordered_map<std::string, ChainVerdict> verdicts;
        for (const RedundantConjecture& row : dropped) {
            const auto at = position.find(row.conjecture);
            assert(at != position.end() && "premiseSetRetirements: every dropped conjecture is open");
            ChainVerdict& verdict = verdicts[shapes[at->second].key];
            if (verdict.reason.empty()) verdict.reason = row.reason;
            if (verdict.headFreeReason.empty()
                && (row.reason.rfind("premise ", 0) == 0 || row.reason == "contradictory premises"))
                verdict.headFreeReason = row.reason;
        }
        for (std::size_t c = 0; c < open.size(); ++c) {
            if (forced[c].empty()) continue;
            const auto it = verdicts.find(shapes[c].key);
            if (it != verdicts.end()) it->second.forced = true;
        }

        // A conjecture the forced rule keeps: a forced chain, a head equating
        // one of its variables with an anchor value.
        const auto keptByForcedRule = [&](std::size_t c, const ChainVerdict& verdict) {
            return verdict.forced
                && equatesVariableWithAnchorValue(shapes[c].head, shapes[c].variables,
                       shapes[c].anchorValues);
        };
        // Per chain without a premise or contradictory verdict: the heads of
        // its kept conjectures, all of which stay open.
        std::unordered_map<std::string, std::set<std::string>> openKeptHeads;
        for (std::size_t c = 0; c < open.size(); ++c) {
            const auto it = verdicts.find(shapes[c].key);
            if (it == verdicts.end() || !it->second.headFreeReason.empty()) continue;
            if (keptByForcedRule(c, it->second)) openKeptHeads[shapes[c].key].insert(shapes[c].head);
        }

        std::vector<RedundantConjecture> retired;
        for (std::size_t c = 0; c < open.size(); ++c) {
            const auto it = verdicts.find(shapes[c].key);
            if (it == verdicts.end()) continue;
            const Shape& shape = shapes[c];
            if (keptByForcedRule(c, it->second)) {
                if (!it->second.headFreeReason.empty())
                    retired.push_back(RedundantConjecture{ open[c], it->second.headFreeReason });
                continue;
            }
            // The negation of an open kept head stays open: its retirement
            // would settle that head as disproved.
            const auto kept = openKeptHeads.find(shape.key);
            if (shape.head.rfind('!', 0) == 0 && kept != openKeptHeads.end()
                && kept->second.count(shape.head.substr(1)) != 0)
                continue;
            retired.push_back(RedundantConjecture{ open[c], it->second.reason });
        }
        return retired;
    }

    /// @brief Which of the conjectures a seam wants to retire may retire
    /// without settling an open sibling as disproved?
    ///
    /// @details A wanted conjecture stays open while the conjecture of
    /// @p open on its premise chain with the negated head
    /// (`DefinitionExpansion::negate`) is open and not wanted; its retirement
    /// would close that sibling as disproved through the shared settled-goal
    /// inbox (D-279). The test repeats until no wanted conjecture changes.
    /// @param open Every open conjecture of the seam, protected ones included.
    /// @param wanted The conjectures to retire, each one of @p open.
    /// @param configurations The batch's compiled definitions.
    /// @return The wanted conjectures that retire, in the order of @p wanted.
    /// @invariant Pure; every wanted conjecture is one of @p open and is
    ///            wanted once (asserted).
    /// @see premiseSetRetirements.
    std::vector<RedundantConjecture> keepNegatedSiblingsOpen(const std::vector<std::string>& open,
        const std::vector<RedundantConjecture>& wanted,
        const ce::CoreExpressionMap& configurations) {
        // Per open conjecture: its premise chain and its head, in one key.
        std::unordered_set<std::string> openStatements;
        std::unordered_map<std::string, std::string> statementOf;
        const auto statement = [&configurations](const std::string& conjecture, bool negateHead) {
            std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
            const std::string head = ce::disintegrateImplication(conjecture, chain, configurations);
            assert(!chain.empty() && std::get<0>(chain[0]).rfind("(Anchor", 0) == 0
                && "keepNegatedSiblingsOpen: a conjecture starts with its anchor");
            std::string key;
            for (const auto& link : chain) {
                key += std::get<0>(link);
                key += '\n';
            }
            key += negateHead ? DefinitionExpansion::negate(head) : head;
            return key;
        };
        for (const std::string& conjecture : open) {
            const std::string key = statement(conjecture, false);
            openStatements.insert(key);
            statementOf.emplace(conjecture, key);
        }
        std::unordered_set<std::string> retiring;
        std::vector<std::string> siblingOf(wanted.size());
        for (std::size_t w = 0; w < wanted.size(); ++w) {
            const auto at = statementOf.find(wanted[w].conjecture);
            assert(at != statementOf.end() && "keepNegatedSiblingsOpen: every wanted conjecture is open");
            const bool fresh = retiring.insert(at->second).second;
            assert(fresh && "keepNegatedSiblingsOpen: a conjecture is wanted once");
            (void)fresh;
            siblingOf[w] = statement(wanted[w].conjecture, true);
        }
        std::vector<bool> stays(wanted.size(), false);
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t w = 0; w < wanted.size(); ++w) {
                if (stays[w]) continue;
                if (openStatements.count(siblingOf[w]) == 0 || retiring.count(siblingOf[w]) != 0) continue;
                stays[w] = true;
                retiring.erase(statementOf.at(wanted[w].conjecture));
                changed = true;
            }
        }
        std::vector<RedundantConjecture> retired;
        for (std::size_t w = 0; w < wanted.size(); ++w)
            if (!stays[w]) retired.push_back(wanted[w]);
        return retired;
    }

    /// @brief The conjecture filter: drop every conjecture with a premise its
    /// other premises derive, every conjecture whose premises force a
    /// variable to an anchor value unless its head equates a variable with an
    /// anchor value, and every self-cancelling conjecture.
    ///
    /// @details One independent check block per check, evaluated in sequential
    /// slices of at most @p chunkSize blocks for @p bursts hash bursts in
    /// compression mode, every block reading the single shared rule pool built
    /// once for the call and holding the copied anchor (D-757). Each slice's
    /// check blocks are scored and destroyed before the next slice is
    /// allocated, bounding simultaneously live memory while preserving check
    /// verdicts bit-for-bit. The full check's verdicts in order: contradictory
    /// facts, the forced test (D-765), the self-cancelling pair; a kept forced
    /// conjecture is not judged for self-cancellation.
    /// @param prover The batch's prover, between its counterexample filter
    ///        and its grid build.
    /// @param conjectures The conjectures to judge (raw MPL).
    /// @param rules The rule theorems (MPL, structural operators
    ///        precompiled); not empty.
    /// @param bursts The number of hash bursts; positive.
    /// @param dropped Receives the dropped conjectures with their reasons, in
    ///        list order; empty on entry.
    /// @param forced Receives the forced pairs of each conjecture's full
    ///        check, in list order; empty on entry.
    /// @param forcedTestOnly The conjectures only a forced verdict drops (the
    ///        protected rows, D-770); their other verdicts
    ///        are ignored.
    /// @param chunkSize Maximum number of independent check blocks allocated,
    ///        proved, and destroyed together per sequential slice; positive.
    /// @return The kept conjectures, in list order.
    /// @invariant Compression mode is off on entry and on exit; @p chunkSize is
    ///            positive (asserted); every check block is destroyed at the
    ///            end of its chunk before return; every conjecture starts with
    ///            the same anchor (asserted); @p forced has one entry per
    ///            conjecture on return.
    /// @see kConjectureFilterChunkSize, redundancyChecks, seedIndependentNode,
    ///      redundancyGoalDerived, forcedAnchorValues,
    ///      equatesVariableWithAnchorValue, selfCancellingPair.
    std::vector<std::string> filterRedundantConjectures(Prover& prover,
        const std::vector<std::string>& conjectures, const std::vector<std::string>& rules,
        int bursts, std::vector<RedundantConjecture>& dropped,
        std::vector<std::vector<ForcedValue>>& forced,
        const std::unordered_set<std::string>& forcedTestOnly,
        std::size_t chunkSize) {
        assert(bursts > 0 && chunkSize > 0 && !rules.empty() && dropped.empty() && forced.empty()
            && "filterRedundantConjectures: positive bursts, positive chunkSize, a rule pool and empty result lists");
        using PhaseClock = std::chrono::steady_clock;
        const auto started = PhaseClock::now();
        forced.assign(conjectures.size(), std::vector<ForcedValue>());
        // Nothing survived the counterexample filter: nothing to judge.
        if (conjectures.empty()) return conjectures;
        const auto& configurations = prover.definitionRegistry().configurations();
        std::vector<std::tuple<std::string, std::vector<std::string>,
                               std::set<std::string>>> firstChain;
        (void)ce::disintegrateImplication(conjectures.front(), firstChain, configurations);
        assert(!firstChain.empty() && "filterRedundantConjectures: a conjecture starts with its anchor");
        const std::string anchor = std::get<0>(firstChain.front());
        const std::vector<std::string> anchorFacts =
            anchorDefinitionFacts(anchor, configurations, prover.definitionRegistry().entries());
        const std::vector<std::string> anchorValues = anchorNumberValues(anchor, configurations);
        const std::vector<RedundancyCheck> checks =
            redundancyChecks(conjectures, configurations, anchorFacts);
        const std::size_t K = checks.size();
        for (const RedundancyCheck& check : checks)
            assert(check.facts.front() == anchor
                && "filterRedundantConjectures: every conjecture states the batch anchor");
        std::cout << "Conjecture filter: " << conjectures.size() << " conjectures, "
                  << K << " check blocks, " << rules.size() << " rules, "
                  << bursts << " bursts." << std::endl;
        // No conjecture with a premise to check: the list stays as it is.
        if (K == 0) return conjectures;

        prover.setCompressionMode(true);
        std::vector<std::vector<std::string>> ruleChains(rules.size());
        std::vector<std::string> ruleHeads(rules.size());
        for (std::size_t r = 0; r < rules.size(); ++r) {
            std::vector<std::tuple<std::string, std::vector<std::string>,
                                   std::set<std::string>>> chain;
            ruleHeads[r] = ce::disintegrateImplication(rules[r], chain, configurations);
            for (const auto& entry : chain) ruleChains[r].push_back(std::get<0>(entry));
        }
        // One shared source holds every rule; each check block reads the
        // whole pool across every sequential chunk.
        std::unique_ptr<TheoremStore> sharedRules;
        if (theoremStoreMode() == 1) {
            sharedRules = prover.createCompressionTheoremStore();
            sharedRules->installCompressionPool(rules, prover.hashRules());
        }
        std::vector<std::string> verdict(K);
        for (std::size_t chunkBegin = 0; chunkBegin < K; ) {
            const std::size_t chunkLen = (K - chunkBegin < chunkSize) ? (K - chunkBegin) : chunkSize;
            std::vector<Memory*> chunkNodes;
            chunkNodes.reserve(chunkLen);
            for (std::size_t i = 0; i < chunkLen; ++i) {
                const std::size_t k = chunkBegin + i;
                chunkNodes.push_back(createIndependentNode(prover,
                    "ConjectureCheck_" + std::to_string(k), checks[k].facts, checks[k].goal));
            }
            // Each check block's setup writes only its own block (D-650): its
            // rules, facts and goal, then its copied anchor.
            std::vector<BlockTask> setupTasks;
            setupTasks.reserve(chunkLen);
            for (std::size_t i = 0; i < chunkLen; ++i) {
                const std::size_t k = chunkBegin + i;
                Memory* lb = chunkNodes[i];
                setupTasks.push_back(BlockTask{ lb, nullptr, [&, k, lb] {
                    NodeSetupSeconds seconds;
                    seedIndependentNode(prover, *lb, rules, ruleChains, ruleHeads, rules.size(),
                        sharedRules.get(), checks[k].facts, checks[k].goal, seconds);
                    prover.gridOperations().handleCheckBlockAnchor(*lb, checks[k].facts);
                } });
            }
            runBlockTasksInOrder(setupTasks, scratchArenas().slotCount() - 1, [](unsigned slot) {
                releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), slot);
            });
            prover.prove(bursts, chunkNodes);

            auto scoreAndDestroy = [&](std::size_t i) {
                assert(chunkNodes[i] != nullptr && chunkNodes[i]->lbMemory.manager.resident()
                    && "scoreAndDestroy: expected live resident check block");
                const std::size_t k = chunkBegin + i;
                const RedundancyCheck& check = checks[k];
                if (check.kind == ConjectureCheckKind::redundantPremise) {
                    if (redundancyGoalDerived(*chunkNodes[i], check.goal)) verdict[k] = "premise " + check.goal;
                } else if (chunkNodes[i]->mainContradiction) {
                    verdict[k] = "contradictory premises";
                } else {
                    // The forced test runs before the self-cancelling pair: a
                    // class {a, c, 0} keeps "premises ⇒ a = 0", which the pair
                    // a, c would drop. Every head that equates a variable with an
                    // anchor value is kept, whichever variable the check found.
                    std::vector<ForcedValue>& values = forced[check.conjecture];
                    values = forcedAnchorValues(*chunkNodes[i], check.variables, anchorValues);
                    if (!values.empty()) {
                        if (!equatesVariableWithAnchorValue(check.goal, check.variables, anchorValues))
                            verdict[k] = "forced " + values.front().variable + " " + values.front().value;
                    } else {
                        std::string first, second;
                        if (selfCancellingPair(*chunkNodes[i], check.variables, first, second))
                            verdict[k] = "equal " + first + " " + second;
                    }
                }
                prover.destroyCompressionBlock(chunkNodes[i]);
                chunkNodes[i] = nullptr;
            };

            // Pass 1: score and destroy already-resident check blocks first to
            // return their RAM before reloading any cold check blocks (while
            // the steward-free parked-grid pressure valve stays installed when
            // SSD deload is enabled).
            for (std::size_t i = 0; i < chunkLen; ++i) {
                if (chunkNodes[i]->lbMemory.manager.resident()) scoreAndDestroy(i);
            }
            // Pass 2: reload remaining cold blocks one at a time, score, and destroy.
            for (std::size_t i = 0; i < chunkLen; ++i) {
                if (chunkNodes[i] != nullptr) {
                    chunkNodes[i]->ensureLoadedForRead(lbdeload::kDeloadDirectory);
                    scoreAndDestroy(i);
                }
            }
            if (staticMemory().useExtent()) staticMemory().trimExtentFile();
            chunkBegin += chunkLen;
        }
        if (sharedRules) {
            sharedRules->clear();
            sharedRules.reset();
        }
        prover.setCompressionMode(false);

        // A conjecture is dropped by its first verdict: the premise checks in
        // chain order, then the full check.
        std::vector<std::string> reason(conjectures.size());
        std::size_t premiseDrops = 0, forcedDrops = 0, cancellationDrops = 0;
        for (std::size_t k = 0; k < K; ++k) {
            const std::size_t c = checks[k].conjecture;
            if (verdict[k].empty() || !reason[c].empty()) continue;
            // A conjecture judged by the forced test only (a protected one,
            // D-770) leaves by a forced verdict alone.
            if (forcedTestOnly.count(conjectures[c]) != 0 && verdict[k].rfind("forced ", 0) != 0) continue;
            reason[c] = verdict[k];
            if (checks[k].kind == ConjectureCheckKind::redundantPremise) ++premiseDrops;
            else if (verdict[k].rfind("forced ", 0) == 0) ++forcedDrops;
            else ++cancellationDrops;
        }
        // A kept conjecture with forced pairs has a head that equates one of
        // its variables with an anchor value.
        std::vector<std::string> kept;
        std::size_t forcedEqualityHeads = 0;
        kept.reserve(conjectures.size());
        for (std::size_t c = 0; c < conjectures.size(); ++c) {
            if (!reason[c].empty()) {
                dropped.push_back(RedundantConjecture{ conjectures[c], reason[c] });
            } else {
                kept.push_back(conjectures[c]);
                if (!forced[c].empty()) ++forcedEqualityHeads;
            }
        }
        std::cout << "Conjecture filter: dropped " << dropped.size() << " (redundant premise "
                  << premiseDrops << ", forced " << forcedDrops << ", self-cancelling "
                  << cancellationDrops << "), kept " << kept.size() << " (forced equality "
                  << forcedEqualityHeads << "), seconds "
                  << std::chrono::duration<double>(PhaseClock::now() - started).count()
                  << "." << std::endl;
        return kept;
    }

    /// @brief The uniqueness probes of a batch: one per slot typed
    /// `P(x(1)(1))` of every configured definition
    /// (D-891).
    ///
    /// @details Configured names in name order; an atomic operator (no
    /// compiled entity, or one of category `atomic`) and an anchor have no
    /// probe. A probe of
    /// slot k of a definition of arity n holds the fact over `1`..n and the
    /// values `(in2[n+1,n+2,k+1])` and `(in2[n+1,n+3,k+1])`, its goal is
    /// `(=[n+2,n+3])`.
    /// @param registry The batch's compiled definitions.
    /// @return The probes, in name and slot order.
    /// @invariant Pure; every slot of a probed definition is typed in its
    ///            configuration (asserted).
    /// @see runUniquenessProbes.
    std::vector<UniquenessProbe> uniquenessProbes(const CompiledDefinitionRegistry& registry) {
        std::vector<UniquenessProbe> probes;
        for (const std::string& name : registry.configuredNames()) {
            // An atomic operator (`in2` itself) has no definition to unpack;
            // its entity, category `atomic`, exists only once an expression
            // compiled it.
            const LogicalEntity* entity = registry.compiledEntity(StrSpan(name));
            if (entity == nullptr || entity->category == "atomic") continue;
            if (name.rfind("Anchor", 0) == 0) continue;
            const ce::CoreExpressionConfig* config = registry.coreConfig(StrSpan(name));
            assert(config != nullptr && "uniquenessProbes: a configured name has its configuration");
            const int arity = config->arity;
            std::string fact = "(" + name + "[";
            for (int a = 1; a <= arity; ++a) {
                if (a > 1) fact += ',';
                fact += std::to_string(a);
            }
            fact += "])";
            const std::string argument = std::to_string(arity + 1);
            for (int k = 0; k < arity; ++k) {
                const auto set = config->definitionSets.find(std::to_string(k + 1));
                assert(set != config->definitionSets.end()
                    && "uniquenessProbes: every slot of a configured definition is typed");
                if (set->second.first != "P(x(1)(1))") continue;
                UniquenessProbe probe;
                probe.definition = name;
                probe.slot = k;
                probe.first = std::to_string(arity + 2);
                probe.second = std::to_string(arity + 3);
                const std::string relation = std::to_string(k + 1);
                probe.facts = { fact,
                    "(in2[" + argument + "," + probe.first + "," + relation + "])",
                    "(in2[" + argument + "," + probe.second + "," + relation + "])" };
                probe.goal = "(=[" + probe.first + "," + probe.second + "])";
                probes.push_back(std::move(probe));
            }
        }
        return probes;
    }

    /// @brief Run uniqueness probes: which relation slots are single-valued?
    /// (D-891)
    ///
    /// @details One independent block per probe, created in list order, set
    /// up by one task each (D-650): the definition
    /// fact at status 0, so its force-deep disintegration mints the forced
    /// witnesses of its existences and installs its universal clauses as
    /// rules although compression mode mints no other witness (D-662), the
    /// two values at status 1, the goal at status 2, all at `main` in one
    /// staging window. The blocks run @p bursts bursts together; a block whose
    /// classes at `main` hold both values marks its probe.
    /// @param prover The batch's prover, before its counterexample filter.
    /// @param probes The probes to run.
    /// @param bursts The number of hash bursts; positive.
    /// @return One flag per probe, in list order: nonzero for a single-valued
    ///         slot.
    /// @invariant Compression mode is off on entry and on exit; every probe
    ///            block is destroyed before return; @p bursts is positive
    ///            (asserted).
    /// @see uniquenessProbes, selfCancellingPair.
    std::vector<char> runUniquenessProbes(Prover& prover, const std::vector<UniquenessProbe>& probes,
        int bursts) {
        assert(bursts > 0 && "runUniquenessProbes: positive bursts");
        std::vector<char> singleValued(probes.size(), 0);
        if (probes.empty()) return singleValued;
        prover.setCompressionMode(true);
        std::vector<Memory*> nodes;
        nodes.reserve(probes.size());
        for (std::size_t p = 0; p < probes.size(); ++p) {
            assert(probes[p].facts.size() == 3 && "runUniquenessProbes: a definition fact and two values");
            nodes.push_back(createIndependentNode(prover, "UniquenessProbe_" + std::to_string(p),
                probes[p].facts, probes[p].goal));
        }
        std::vector<BlockTask> setupTasks;
        setupTasks.reserve(probes.size());
        for (std::size_t p = 0; p < probes.size(); ++p) {
            Memory* lb = nodes[p];
            setupTasks.push_back(BlockTask{ lb, nullptr, [&prover, &probes, p, lb] {
                const UniquenessProbe& probe = probes[p];
                const int lvlGoal[1] = { 0 };
                const int lvlNonDerived[1] = { -1 };
                const TransientOrigin premise{ true, OriginTag::premise, nullptr, 0 };
                assert(lb->ruleStagingArmDepth == 0);
                ++lb->ruleStagingArmDepth;
                prover.statements().addExprToMemoryBlock(probe.facts[0], *lb, -1, 0, lvlNonDerived, 1,
                    premise, -1, -1, StrSpan("main", 4), false);
                for (std::size_t f = 1; f < probe.facts.size(); ++f)
                    prover.statements().addExprToMemoryBlock(probe.facts[f], *lb, -1, 1, lvlNonDerived, 1,
                        premise, -1, -1, StrSpan("main", 4), false);
                prover.statements().addExprToMemoryBlock(probe.goal, *lb, -1, 2, lvlGoal, 1,
                    TransientOrigin{ true, OriginTag::goal, nullptr, 0 }, -1, -1, StrSpan("main", 4), true);
                assert(lb->ruleStagingArmDepth == 1);
                --lb->ruleStagingArmDepth;
                gl::HashRuleIndex::closeRuleIndexStaging(*lb);
            } });
        }
        runBlockTasksInOrder(setupTasks, scratchArenas().slotCount() - 1, [](unsigned slot) {
            releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), slot);
        });
        prover.prove(bursts, nodes);

        // A discharged block was drained to its canonical image: reload it
        // read-only (a no-op when resident, D-158) before reading it.
        for (std::size_t p = 0; p < probes.size(); ++p) {
            nodes[p]->ensureLoadedForRead(lbdeload::kDeloadDirectory);
            std::string first, second;
            singleValued[p] = selfCancellingPair(*nodes[p], { probes[p].first, probes[p].second },
                first, second) ? 1 : 0;
            prover.destroyCompressionBlock(nodes[p]);
        }
        prover.setCompressionMode(false);
        return singleValued;
    }

    /// @brief Phase 1 — extract one `CompressorNode` per theorem by re-running
    /// the prover under compressor flags.
    ///
    /// @details
    /// Toggles `analyzer.configuration().compressor_mode = true` and
    /// `analyzer.configuration().ban_disintegration = true` for the duration of
    /// Phase 1. `compressor_mode` does several things:
    /// 1. Disables Pass B (gated by `!compressor_mode` in compressor.cpp's
    ///    Pass B entry) so the compressor's per-theorem run does not
    ///    spawn disintegration products that would explode the graph.
    /// 2. Caps origin storage at `compressor_max_origins_per_expr`
    ///    (vs the larger `max_origin_per_expr` used in the main run) so
    ///    each `CompressorNode::graph` stays bounded.
    /// 3. Selects compressor-specific filter / mail behaviours where
    ///    relevant.
    ///
    /// `ban_disintegration` is the umbrella flag from D-28 (since
    /// 2026-04-29) that gates Pass B + back-reformulation +
    /// hypo-disintegration together; setting both flags is the
    /// belt-and-suspenders approach.
    ///
    /// @post `extracted_graphs.size() == all_theorems.size()`. Each
    ///       node carries the LB's graph, premises, head, and original
    ///       theorem text.
    /// @invariant [I-7](../../docs/agentic_swdd/30_invariants.md#i-7) — Pass B is
    ///            gated by `!ban_disintegration`; setting that flag here
    ///            disables disintegration for compressor mode.
    void Compressor::runPhase1() {
        using PhaseClock = std::chrono::steady_clock;
        const auto secondsSince = [](PhaseClock::time_point started) {
            return std::chrono::duration<double>(PhaseClock::now() - started).count();
        };
        double creationSeconds = 0.0;
        double originDecodeSeconds = 0.0;
        double graphAssemblySeconds = 0.0;
        double destructionSeconds = 0.0;
        // --- Turn on compressor-specific flags ---
        analyzer.setCompressionMode(true);

        const size_t N = all_theorems.size();
        std::cout << "Building independent Logic Blocks for "
                  << N << " theorems..." << std::endl;

        // Every compression applies the or rules: settlers (D-711),
        // exclusion-step nodes (D-712) and covers (D-713); there is no
        // separate switch (D-717).
        std::vector<Memory*> compressorBodies;

        // ---- 1. Prepare N independent Logic Blocks ----

        // The parser reads only theorem text. Keep its result once per theorem;
        // every independent Logic Block registers its other rules in order.
        const auto parsingStarted = PhaseClock::now();
        std::vector<std::vector<std::string>> premiseChains(N);
        std::vector<std::string> theoremHeads(N);
        for (size_t i = 0; i < N; ++i) {
            std::vector<std::tuple<std::string, std::vector<std::string>,
                                   std::set<std::string>>> chain;
            theoremHeads[i] = ce::disintegrateImplication(
                all_theorems[i], chain, analyzer.definitionRegistry().configurations());
            for (const auto& entry : chain)
                premiseChains[i].push_back(std::get<0>(entry));
        }

        // The node list: one node per theorem, then one node per exclusion
        // step of every or theorem (D-712): the or
        // theorem's premises and the negations of its other disjuncts as the
        // premises, the disjunct as the goal. A node's owner is the theorem
        // whose rule it holds out.
        std::vector<size_t> nodeOwner(N);
        std::vector<std::vector<std::string>> nodePremises = premiseChains;
        std::vector<std::string> nodeHeads = theoremHeads;
        for (size_t i = 0; i < N; ++i) nodeOwner[i] = i;
        for (size_t i = 0; i < N; ++i) {
            const std::vector<ExclusionStep> steps =
                orExclusionSteps(analyzer.definitionRegistry(), premiseChains[i], theoremHeads[i]);
            for (const ExclusionStep& step : steps) {
                nodeOwner.push_back(i);
                nodePremises.push_back(step.premises);
                nodeHeads.push_back(step.head);
            }
        }
        const size_t K = nodeOwner.size();
        compressorBodies.reserve(K);
        extracted_graphs.reserve(N);
        exclusion_graphs.reserve(K - N);
        const auto graphOf = [&](size_t node) -> CompressorNode& {
            return node < N ? extracted_graphs[node] : exclusion_graphs[node - N];
        };
        std::cout << "Exclusion-step nodes: " << (K - N) << std::endl;

        const double parsingSeconds = secondsSince(parsingStarted);
        std::unique_ptr<TheoremStore> sharedTheorems;
        if (theoremStoreMode() == 1) {
            sharedTheorems = analyzer.createCompressionTheoremStore();
            sharedTheorems->installCompressionPool(all_theorems, analyzer.hashRules());
        }


        // ---- 1a. Create the blocks and their batch-wide records, in node order ----
        // Block creation, the definition sets and the typed-equality entities
        // stay on this thread in node order; every later write into a block
        // runs in that block's setup task (1b).
        for (size_t i = 0; i < K; ++i) {
            const auto creationStarted = PhaseClock::now();
            const std::string& theorem = all_theorems[nodeOwner[i]];

            Memory* lb = createIndependentNode(analyzer,
                "CompressorNode_" + std::to_string(i), nodePremises[i], nodeHeads[i]);

            CompressorNode pNode;
            pNode.originalTheorem = theorem;
            pNode.head = ExpressionWithValidity(nodeHeads[i], "main");
            for (const std::string& premise : nodePremises[i])
                pNode.premises.insert(ExpressionWithValidity(premise, "main"));
            // A reached disjunct of an or head or a reached negation of a
            // premise settles the node like its head
            // (D-711). In an
            // exclusion-step node the negated premises include the other
            // disjuncts: reaching one of them is a contradiction with its
            // seeded negation.
            pNode.settlers = nodeSettlers(analyzer.definitionRegistry(),
                nodePremises[i], nodeHeads[i]);
            if (i < N) extracted_graphs.push_back(std::move(pNode));
            else exclusion_graphs.push_back(std::move(pNode));
            compressorBodies.push_back(lb);
            creationSeconds += secondsSince(creationStarted);
        }

        // ---- 1b. Install the rules and seed every block on every worker slot ----
        // A node's setup writes only its own block: its rule installs, rule
        // statement rows, premise and goal seeds, each into per-block
        // interners through the slot's own scratch and staging. One task per
        // block runs those writes in their sequential order, so each block is
        // built exactly as one thread builds it, while different blocks are
        // built at the same time (the grid build's seeding sweep, D-650). A
        // compressor node is a root: no write climbs to another block.
        std::vector<double> nodeRuleInstallSeconds(K, 0.0);
        std::vector<double> nodeRuleRegistrationSeconds(K, 0.0);
        std::vector<double> nodeSeedingSeconds(K, 0.0);
        std::vector<BlockTask> setupTasks;
        setupTasks.reserve(K);
        for (size_t i = 0; i < K; ++i) {
            Memory* lb = compressorBodies[i];
            // The node's own theorem stays out of its rules: it would close the
            // goal in the first burst and stop the node before any other
            // derivation of the head is recorded, and a derivation through it
            // is of no use to Phase 2, which tests a node only once its own
            // theorem is removed (D-662).
            setupTasks.push_back(BlockTask{ lb, nullptr, [&, i, lb] {
                NodeSetupSeconds seconds;
                seedIndependentNode(analyzer, *lb, all_theorems, premiseChains, theoremHeads,
                    nodeOwner[i], sharedTheorems.get(), nodePremises[i], nodeHeads[i], seconds);
                nodeRuleInstallSeconds[i] = seconds.ruleInstall;
                nodeRuleRegistrationSeconds[i] = seconds.ruleRegistration;
                nodeSeedingSeconds[i] = seconds.seeding;
            } });
        }
        const auto setupStarted = PhaseClock::now();
        runBlockTasksInOrder(setupTasks, scratchArenas().slotCount() - 1, [](unsigned slot) {
            releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), slot);
        });
        const double setupSeconds = secondsSince(setupStarted);
        double ruleInstallSeconds = 0.0;
        double ruleRegistrationSeconds = 0.0;
        double seedingSeconds = 0.0;
        for (size_t i = 0; i < K; ++i) {
            ruleInstallSeconds += nodeRuleInstallSeconds[i];
            ruleRegistrationSeconds += nodeRuleRegistrationSeconds[i];
            seedingSeconds += nodeSeedingSeconds[i];
        }

        std::cout << "Running full Prover kernel on all Compressor nodes "
                     "simultaneously..." << std::endl;

        // ---- 2. Run hash bursts ----

        const auto provingStarted = PhaseClock::now();
        analyzer.prove(analyzer.configuration().compressor_hash_bursts,
                       compressorBodies);
        const double provingSeconds = secondsSince(provingStarted);

        std::cout << "Extracting proof graphs and cleaning up..." << std::endl;

        // ---- 3. Extract lightweight graphs ----

        // Chunks of blocks: each chunk is reloaded (a no-op for a resident
        // block) and destroyed on this thread, while its graphs are decoded
        // and assembled on every worker slot. A graph reads only its own
        // block's origin map and interner and writes only its own
        // CompressorNode, so each graph is the one a single thread builds; the
        // chunk bounds how many reloaded blocks live at once.
        const unsigned extractionWorkers = scratchArenas().slotCount() - 1;
        const size_t extractionChunk = 2 * static_cast<size_t>(extractionWorkers);
        std::vector<double> nodeDecodeSeconds(K, 0.0);
        std::vector<double> nodeAssemblySeconds(K, 0.0);
        std::vector<size_t> nodeOrigins(K, 0);
        const auto extractionStarted = PhaseClock::now();
        for (size_t start = 0; start < K; start += extractionChunk) {
            const size_t end = std::min(K, start + extractionChunk);
            // A proved compressor LB was discharged, and its barrier drained
            // it to its canonical image: reload it read-only (no-op when
            // resident, sanctioned on discharged LBs, D-158) before reading
            // its origin history. The block is destroyed after its graph.
            for (size_t i = start; i < end; ++i)
                compressorBodies[i]->ensureLoadedForRead(lbdeload::kDeloadDirectory);
            std::vector<BlockTask> extractionTasks;
            extractionTasks.reserve(end - start);
            for (size_t i = start; i < end; ++i) {
                Memory* lb = compressorBodies[i];
                extractionTasks.push_back(BlockTask{ lb, nullptr, [&, i, lb] {
                    CompressorNode& pNode = graphOf(i);
                    // Decoded lex-sorted snapshot — strings are the cross-LB
                    // common space of the graph (each compressor LB has its
                    // own interner); per-row line order is insertion order.
                    const auto decodingStarted = PhaseClock::now();
                    const auto originRows =
                        decodeOriginMapSorted(lb->exprOriginMap, lb->originInterner);
                    nodeDecodeSeconds[i] = secondsSince(decodingStarted);
                    const auto assemblyStarted = PhaseClock::now();
                    for (const auto& row : originRows) {
                        const ExpressionWithValidity rowKey(row.first.first,
                                                            row.first.second);
                        for (const auto& orig : row.second) {
                            // Store the dep list (orig.second).
                            // Empty dep lists mean the expression is unconditionally
                            // derivable (e.g., premises, tautologies).
                            pNode.graph[rowKey].push_back(orig.second);
                            ++nodeOrigins[i];
                        }
                    }
                    nodeAssemblySeconds[i] = secondsSince(assemblyStarted);
                } });
            }
            runBlockTasksInOrder(extractionTasks, extractionWorkers, [](unsigned slot) {
                releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), slot);
            });
            const auto destructionStarted = PhaseClock::now();
            for (size_t i = start; i < end; ++i)
                analyzer.destroyCompressionBlock(compressorBodies[i]);
            destructionSeconds += secondsSince(destructionStarted);
        }
        size_t total_origins = 0;
        for (size_t i = 0; i < K; ++i) {
            originDecodeSeconds += nodeDecodeSeconds[i];
            graphAssemblySeconds += nodeAssemblySeconds[i];
            total_origins += nodeOrigins[i];
        }
        const double extractionWallSeconds = secondsSince(extractionStarted);

        // ---- 4. Restore global parameters ----

        if (sharedTheorems) {
            sharedTheorems->clear();
            sharedTheorems.reset();
        }
        analyzer.setCompressionMode(false);

        std::cout << "Extracted " << (extracted_graphs.size() + exclusion_graphs.size())
                  << " proof graphs  (" << total_origins
                  << " total origin entries)." << std::endl;
        // Compressor orchestration timings; no timers enter the statified
        // inference functions. The node setup and the graph extraction run on
        // every worker slot: `setup` and `extraction` are their walls, the
        // parts in parentheses are worker-seconds summed over the nodes;
        // `destroy` is the serial block destruction inside the extraction.
        std::cout << "Compressor Phase 1 breakdown seconds:"
                  << " parse=" << parsingSeconds
                  << " create=" << creationSeconds
                  << " setup=" << setupSeconds
                  << " (worker-seconds: rule_install=" << ruleInstallSeconds
                  << " rule_registration=" << ruleRegistrationSeconds
                  << " seeding=" << seedingSeconds << ")"
                  << " prove=" << provingSeconds
                  << " extraction=" << extractionWallSeconds
                  << " (worker-seconds: origin_decode=" << originDecodeSeconds
                  << " graph_assembly=" << graphAssemblySeconds << ")"
                  << " destroy=" << destructionSeconds << std::endl;
    }

    /// @brief Build a reusable integer index of a compressor graph.
    ///
    /// @details Local indices identify full expression and scope pairs. Each
    /// dependency occurrence contributes one reverse link and one counter unit,
    /// including duplicates. Empty alternatives become unconditional seeds.
    /// An integration goal marker (`<goal>_integration_goal`) has no recorded
    /// derivation and is no seed: what is built from it exists only where its
    /// statement is a goal (D-662).
    /// @param node Extracted dependency graph and its premise/head contract.
    /// @param theorems The complete main-scope theorem seed list.
    /// @return An immutable dependency index for repeated candidate tests.
    /// @invariant The graph's logical edges and scope identities are preserved.
    /// @see CompressorReachability::isDerivable
    CompressorReachability::CompressorReachability(
        const CompressorNode& node, const std::vector<std::string>& theorems)
        : CompressorReachability(node, [&theorems] {
            std::unordered_map<std::string, std::size_t> index;
            index.reserve(theorems.size());
            for (std::size_t i = 0; i < theorems.size(); ++i) index.emplace(theorems[i], i);
            return index;
        }(), IndexedTag{}) {}

    /// @brief Construct a reachability index using a prebuilt `theorem -> index` table.
    ///
    /// @details Delegates to the private `IndexedTag` constructor so `{...}` braced-list callers stay unambiguous with the vector constructor.
    /// @param node Extracted graph, premises, and target expression.
    /// @param theoremIndex Map from theorem string to its position in the batch theorem list.
    /// @return Constructed graph index with stable local expression and derivation indices.
    CompressorReachability CompressorReachability::fromTheoremIndex(
        const CompressorNode& node,
        const std::unordered_map<std::string, std::size_t>& theoremIndex) {
        return CompressorReachability(node, theoremIndex, IndexedTag{});
    }

    /// @brief Build a reachability index from a caller-owned `theorem -> index` map.
    ///
    /// @details Scans `indices` once for `main`-validity entries matching @p theoremIndex and sorts seeds in ascending theorem index order.
    /// @param node Extracted graph, premises, and target expression.
    /// @param theoremIndex Map from theorem string to its position in the batch theorem list.
    /// @return Constructed graph index with stable local expression and derivation indices.
    CompressorReachability::CompressorReachability(
        const CompressorNode& node,
        const std::unordered_map<std::string, std::size_t>& theoremIndex,
        IndexedTag) {
        std::map<ExpressionWithValidity, std::size_t> indices;
        const auto indexOf = [&](const ExpressionWithValidity& expression) {
            const auto inserted = indices.emplace(expression, indices.size());
            if (inserted.second) consumers_.emplace_back();
            return inserted.first->second;
        };
        targets_.push_back(indexOf(node.head));
        for (const auto& settler : node.settlers)
            targets_.push_back(indexOf(settler));
        for (const auto& premise : node.premises)
            initialAlive_.push_back(indexOf(premise));
        for (const auto& row : node.graph) {
            const std::size_t head = indexOf(row.first);
            for (const auto& dependencies : row.second) {
                const std::size_t derivation = derivationHeads_.size();
                derivationHeads_.push_back(head);
                dependencyCounts_.push_back(dependencies.size());
                if (dependencies.empty()) initialAlive_.push_back(head);
                for (const auto& dependency : dependencies) {
                    const std::size_t index = indexOf(dependency);
                    consumers_[index].push_back(derivation);
                }
            }
        }
        struct IndexedSeed {
            std::size_t order;
            std::string theorem;
            std::size_t nodeIndex;
        };
        std::vector<IndexedSeed> matched;
        for (const auto& entry : indices) {
            if (entry.first.validityName != "main") continue;
            const auto found = theoremIndex.find(entry.first.original);
            if (found != theoremIndex.end())
                matched.push_back(IndexedSeed{ found->second, entry.first.original, entry.second });
        }
        std::sort(matched.begin(), matched.end(),
            [](const IndexedSeed& a, const IndexedSeed& b) { return a.order < b.order; });
        theoremSeeds_.reserve(matched.size());
        for (IndexedSeed& item : matched)
            theoremSeeds_.emplace_back(std::move(item.theorem), item.nodeIndex);
    }

    /// @brief Evaluate the graph's reachable expressions from available seeds.
    ///
    /// @details Each expression is enqueued once. Each dependency occurrence
    /// decrements its alternative's remaining count once; a zero count reaches
    /// that alternative's head. Early success is exact because reachability is
    /// monotone and this function produces only a Boolean result.
    /// @param deadTheorems Theorem expressions excluded from the initial seeds.
    /// @return The position of the first reached target (0 the head, then
    ///         the settlers), or -1 when the least reachable fixed point
    ///         holds none of them.
    /// @invariant No unseeded cycle can create its own first reachable member.
    /// @see CompressorReachability::CompressorReachability
    int CompressorReachability::reachedTarget(
        const std::set<std::string>& deadTheorems) const {
        const auto aliveTarget = [&](const std::vector<unsigned char>& alive) {
            for (std::size_t position = 0; position < targets_.size(); ++position)
                if (alive[targets_[position]] != 0) return static_cast<int>(position);
            return -1;
        };
        std::vector<unsigned char> alive(consumers_.size(), 0);
        std::vector<std::size_t> remaining = dependencyCounts_;
        std::vector<std::size_t> queue;
        queue.reserve(consumers_.size());
        const auto reach = [&](std::size_t expression) {
            assert(expression < alive.size());
            if (alive[expression] == 0) {
                alive[expression] = 1;
                queue.push_back(expression);
            }
        };
        for (const std::size_t seed : initialAlive_) reach(seed);
        for (const auto& seed : theoremSeeds_) {
            if (deadTheorems.count(seed.first) == 0) reach(seed.second);
        }
        int reached = aliveTarget(alive);
        if (reached >= 0) return reached;
        for (std::size_t cursor = 0; cursor < queue.size(); ++cursor) {
            for (const std::size_t derivation : consumers_[queue[cursor]]) {
                assert(remaining[derivation] > 0);
                if (--remaining[derivation] == 0) {
                    reach(derivationHeads_[derivation]);
                    reached = aliveTarget(alive);
                    if (reached >= 0) return reached;
                }
            }
        }
        return -1;
    }

    /// @brief The disjuncts of a compiled or statement, with its arguments.
    ///
    /// @details A positive statement whose operator is of category `or` is
    /// flattened like `forEachOrIntroductionRule` flattens an or premise: each
    /// level replaces the signature's arguments by the instance's and
    /// recurses into or elements only, so a nested or contributes its own
    /// disjuncts. Every disjunct keeps its sign. Any other statement (negated,
    /// atomic, of another category) is no or statement and has no disjuncts:
    /// a defined result, most theorem heads are no or.
    /// @param definitions The batch's compiled definitions (read only).
    /// @param statement One statement text, a theorem's head for example.
    /// @return The flattened disjuncts in definition order; empty when
    ///         @p statement is no positive compiled or.
    /// @invariant Mints nothing; a compiled or has two or more disjuncts
    ///            (asserted).
    /// @see forEachOrIntroductionRule — the same flattening on scratch spans.
    std::vector<std::string> orHeadLeaves(const CompiledDefinitionRegistry& definitions,
        const std::string& statement) {
        std::vector<std::string> leaves;
        // A negated or atomic statement is no or statement: a defined result.
        if (statement.empty() || statement[0] != '(') return leaves;
        const LogicalEntity* entity =
            definitions.compiledEntity(extractExpressionUniversalSpan(StrSpan(statement)));
        if (entity == nullptr || entity->category != "or") return leaves;
        const auto flatten = [&](const LogicalEntity& node, const std::string& instance,
                                 const auto& self) -> void {
            const std::vector<std::string> formal = ce::getArgs(node.signature);
            const std::vector<std::string> actual = ce::getArgs(instance);
            assert(formal.size() == actual.size()
                && "orHeadLeaves: the instance has the compiled or's arity");
            std::map<std::string, std::string> substitution;
            for (std::size_t i = 0; i < formal.size(); ++i) substitution[formal[i]] = actual[i];
            for (const std::string& element : node.elements) {
                const std::string leaf = ce::replaceKeysInString(element, substitution);
                const LogicalEntity* child = (!leaf.empty() && leaf[0] == '(')
                    ? definitions.compiledEntity(extractExpressionUniversalSpan(StrSpan(leaf)))
                    : nullptr;
                if (child != nullptr && child->category == "or") self(*child, leaf, self);
                else leaves.push_back(leaf);
            }
        };
        flatten(*entity, statement, flatten);
        assert(leaves.size() >= 2 && "orHeadLeaves: a compiled or has two or more disjuncts");
        return leaves;
    }

    /// @brief The exclusion steps of a theorem with an or head.
    ///
    /// @details An or theorem `P => d1 or ... or dk` acts in a later proof
    /// through its exclusion steps: facts refuting every disjunct but one give
    /// the last one. Step i is the implication `P, not dj (all j != i) => di`,
    /// one per disjunct, returned as a premise list (the theorem's premises in
    /// chain order, then the negations of the other disjuncts in disjunct
    /// order, double negation cancelled) and a head. A theorem whose head is
    /// no or has no exclusion step: a defined result.
    /// (D-712)
    /// @param definitions The batch's compiled definitions (read only).
    /// @param premises The theorem's premise chain, anchor included.
    /// @param head The theorem's head.
    /// @return One step per disjunct of an or head, in disjunct order; empty
    ///         when @p head is no positive compiled or.
    /// @invariant Pure; every step keeps the theorem's own variable names.
    /// @see orHeadLeaves — the disjuncts.
    std::vector<ExclusionStep> orExclusionSteps(const CompiledDefinitionRegistry& definitions,
        const std::vector<std::string>& premises, const std::string& head) {
        std::vector<ExclusionStep> steps;
        const std::vector<std::string> leaves = orHeadLeaves(definitions, head);
        for (std::size_t i = 0; i < leaves.size(); ++i) {
            ExclusionStep step;
            step.premises = premises;
            for (std::size_t j = 0; j < leaves.size(); ++j) {
                if (j == i) continue;
                assert(!leaves[j].empty() && "orExclusionSteps: a disjunct has a text");
                step.premises.push_back(leaves[j][0] == '!' ? leaves[j].substr(1) : "!" + leaves[j]);
            }
            step.head = leaves[i];
            steps.push_back(std::move(step));
        }
        return steps;
    }

    /// @brief The covers of one disjunct of an or theorem, read from the
    /// exclusion-step node that seeds this disjunct's negation.
    ///
    /// @details A removed or theorem `P => d or e` no longer offers its case
    /// split. A ground demand for `d` opens the split of any parked or fact
    /// that holds `d` (route (c), `07_or_branching.md`), so the split is kept
    /// when a surviving or fact `S` holds `d` and each other disjunct of `S`
    /// leads to `e`, to `d` or to a contradiction by firing
    /// (D-713). The step node `P, not d => e` shows exactly
    /// this when it reaches a target with the seeded `not d` used only as the
    /// refuter of an exclusion on `S`: the disjunct of `S` that the exclusion
    /// gives then leads to the target. For every or fact of the node's graph
    /// that holds @p disjunct, the function returns the node with every
    /// derivation that uses the seeded negation removed, except the
    /// exclusions on that one or fact. An exclusion is recognised by its
    /// recorded shape: the derived expression is a disjunct of the or fact,
    /// and one dependency descends from the or fact through rows of one
    /// dependency (its expansion, the disintegrated form, the exclusion rule).
    /// @param definitions The batch's compiled definitions (read only).
    /// @param stepNode The exclusion-step node; its premises hold the
    ///        negation of @p disjunct (asserted).
    /// @param disjunct The disjunct of the or theorem whose negation the
    ///        step node seeds.
    /// @return One cover per or fact that holds @p disjunct and excludes on
    ///         the seeded negation, in the order of the or facts' texts;
    ///         empty when the node holds no such exclusion.
    /// @invariant Pure; each returned node keeps the step node's premises,
    ///            head and settlers.
    /// @see orExclusionSteps — the step nodes; CompressorReachability — the
    ///      test of a cover under a removed set.
    std::vector<OrCover> orCoverNodes(const CompiledDefinitionRegistry& definitions,
        const CompressorNode& stepNode, const std::string& disjunct) {
        assert(!disjunct.empty() && "orCoverNodes: the disjunct has a text");
        const ExpressionWithValidity refuter(
            disjunct[0] == '!' ? disjunct.substr(1) : "!" + disjunct, "main");
        assert(stepNode.premises.count(refuter) != 0
            && "orCoverNodes: the step node seeds the disjunct's negation");
        using Alternative = std::vector<ExpressionWithValidity>;
        using Graph = std::map<ExpressionWithValidity, std::vector<Alternative>>;

        // The or facts a dependency descends from through rows of one
        // dependency: an exclusion's rule row, the disintegrated form and the
        // expansion each record exactly their source.
        constexpr int maxHops = 4;
        const auto orSources = [&](const ExpressionWithValidity& start) {
            std::vector<ExpressionWithValidity> found;
            std::vector<ExpressionWithValidity> frontier{ start };
            for (int hop = 0; hop < maxHops && !frontier.empty(); ++hop) {
                std::vector<ExpressionWithValidity> next;
                for (const ExpressionWithValidity& expression : frontier) {
                    const auto row = stepNode.graph.find(expression);
                    // An expression without a row is a premise or a seed: it
                    // descends from no or fact.
                    if (row == stepNode.graph.end()) continue;
                    for (const Alternative& alternative : row->second) {
                        if (alternative.size() != 1) continue;
                        const ExpressionWithValidity& source = alternative[0];
                        if (source.original.rfind("(or", 0) == 0
                            && !orHeadLeaves(definitions, source.original).empty())
                            found.push_back(source);
                        else next.push_back(source);
                    }
                }
                frontier = std::move(next);
            }
            return found;
        };

        // Every derivation without the seeded negation stays in every cover;
        // a derivation with it stays only in the cover of the or fact it
        // excludes on.
        Graph unrestricted;
        std::map<std::string, Graph> exclusions;
        for (const auto& row : stepNode.graph) {
            for (const Alternative& alternative : row.second) {
                if (std::find(alternative.begin(), alternative.end(), refuter) == alternative.end()) {
                    unrestricted[row.first].push_back(alternative);
                    continue;
                }
                for (const ExpressionWithValidity& dependency : alternative) {
                    if (dependency == refuter) continue;
                    for (const ExpressionWithValidity& orFact : orSources(dependency)) {
                        const std::vector<std::string> leaves =
                            orHeadLeaves(definitions, orFact.original);
                        if (std::find(leaves.begin(), leaves.end(), disjunct) == leaves.end()) continue;
                        if (std::find(leaves.begin(), leaves.end(), row.first.original) == leaves.end())
                            continue;
                        std::vector<Alternative>& kept = exclusions[orFact.original][row.first];
                        if (std::find(kept.begin(), kept.end(), alternative) == kept.end())
                            kept.push_back(alternative);
                    }
                }
            }
        }

        std::vector<OrCover> covers;
        covers.reserve(exclusions.size());
        for (const auto& entry : exclusions) {
            OrCover cover;
            cover.orFact = entry.first;
            cover.node.originalTheorem = stepNode.originalTheorem;
            cover.node.head = stepNode.head;
            cover.node.premises = stepNode.premises;
            cover.node.settlers = stepNode.settlers;
            cover.node.graph = unrestricted;
            for (const auto& row : entry.second) {
                std::vector<Alternative>& alternatives = cover.node.graph[row.first];
                alternatives.insert(alternatives.end(), row.second.begin(), row.second.end());
            }
            covers.push_back(std::move(cover));
        }
        return covers;
    }

    /// @brief The expressions that settle a theorem's compressor node besides
    /// its head.
    ///
    /// @details Two kinds, both at `main`
    /// (D-711):
    /// the disjuncts of an or head, and the negation of every premise
    /// (double negation cancelled). A reached disjunct shows a satisfied or:
    /// wherever the theorem's premises hold, the surviving theorems give that
    /// disjunct by firing, and such an or is inert in a real proof (D-438).
    /// A reached negation of a premise shows that the premises never hold
    /// together where the surviving theorems fire, so the theorem is never
    /// needed there.
    /// @param definitions The batch's compiled definitions (read only).
    /// @param premises The theorem's premise chain, anchor included.
    /// @param head The theorem's head.
    /// @return The settling expressions: the or head's disjuncts first, then
    ///         the negated premises, in chain order.
    /// @invariant Pure; a head that is no or contributes nothing.
    /// @see CompressorReachability::reachedTarget — reaches the head or one
    ///      of these.
    std::vector<ExpressionWithValidity> nodeSettlers(const CompiledDefinitionRegistry& definitions,
        const std::vector<std::string>& premises, const std::string& head) {
        std::vector<ExpressionWithValidity> settlers;
        for (const std::string& leaf : orHeadLeaves(definitions, head))
            settlers.emplace_back(leaf, "main");
        for (const std::string& premise : premises) {
            assert(!premise.empty() && "nodeSettlers: a premise has a text");
            settlers.emplace_back(premise[0] == '!' ? premise.substr(1) : "!" + premise, "main");
        }
        return settlers;
    }


    /// @brief List the input-slot admission demands a theorem files as a
    /// received rule.
    ///
    /// @details One record per (premise, input slot) pair that
    /// `AdmissionPolicy::theoremInputSlotDemandSlots` enumerates, in its order.
    /// The marked key is the marked premise with its input-slot argument
    /// replaced by `marker`; the twin is `commutedDemandAtomScratch` of it,
    /// located through the theorem's own anchor premise, and only when that
    /// premise is the batch's anchor: the declared commutative positions are
    /// positions of the batch's anchor. Every other premise, anchor included,
    /// forms the subkey, in key order.
    /// @param policy The batch's admission policy (the two demand predicates).
    /// @param definitions The batch's compiled definitions (operator configs).
    /// @param parameters The batch's parameters (declared commutative
    ///        positions).
    /// @param batchAnchorName The batch anchor's name, `AnchorFTA` for example.
    /// @param theorem The theorem text.
    /// @return The theorem's demands; empty when it files none (a defined
    ///         result: most theorems file no input-slot demand).
    /// @invariant Mints nothing; the twin is built on the seam slot's string
    ///            scratch under a scope that ends before the call returns.
    std::vector<TheoremDemand> theoremDemands(const AdmissionPolicy& policy,
        const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters,
        const std::string& batchAnchorName, const std::string& theorem) {
        StrSpan key[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t keyN = 0;
        StrSpan head;
        constexpr int32_t kSlotCap =
            ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS * ExecutionParameters::MAX_ARITY;
        AdmissionPolicy::InputSlotDemandSlot slots[kSlotCap];
        const int32_t slotN = policy.theoremInputSlotDemandSlots(
            StrSpan(theorem), key, keyN, head, slots, kSlotCap);
        std::vector<TheoremDemand> demands;
        if (slotN == 0) return demands;

        // The batch anchor's premise names the anchor slots a commutative
        // operator's operation argument is looked up in (D-681).
        const std::string anchorPrefix = "(" + batchAnchorName + "[";
        StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
        int32_t anchorN = 0;
        for (int32_t i = 0; i < keyN; ++i) {
            if (key[i].len < static_cast<int32_t>(anchorPrefix.size())) continue;
            if (!equalSpans(StrSpan(key[i].ptr, static_cast<int32_t>(anchorPrefix.size())),
                            StrSpan(anchorPrefix))) continue;
            anchorN = getArgsSpans(key[i], anchorArgs, ExecutionParameters::MAX_ARITY);
            break;
        }

        ScratchArena& arena = scratchArenas().forSlot(scratchArenas().slotCount() - 1);
        demands.reserve(static_cast<size_t>(slotN));
        for (int32_t s = 0; s < slotN; ++s) {
            const StrSpan elem = key[slots[s].index];
            const StaticCoreConfig* cfg =
                definitions.staticImage().coreConfig(extractExpressionSpan(elem));
            assert(cfg != nullptr && "theoremDemands: a demand premise has an operator configuration");
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(elem, args, ExecutionParameters::MAX_ARITY);
            const int idx = cfg->inputIndices[slots[s].inputPos];
            assert(idx >= 0 && idx < argsN && "theoremDemands: the demand slot lies in the premise");
            const StrSpan witness = args[idx];
            TheoremDemand demand;
            demand.markedKey.assign(elem.ptr, static_cast<size_t>(witness.ptr - elem.ptr));
            demand.markedKey += "marker";
            demand.markedKey.append(witness.ptr + witness.len,
                static_cast<size_t>(elem.ptr + elem.len - (witness.ptr + witness.len)));
            {
                ScratchScope scope(arena);
                ScratchString twin;
                if (commutedDemandAtomScratch(StrSpan(demand.markedKey), cfg, anchorArgs, anchorN,
                        parameters.commutativeAnchorPositions,
                        parameters.commutativeAnchorPositionCount, arena, twin)) {
                    demand.twinKey.assign(twin.data(), static_cast<size_t>(twin.size()));
                }
            }
            for (int32_t i = 0; i < keyN; ++i) {
                if (i == slots[s].index) continue;
                demand.subkey.emplace_back(key[i].ptr, static_cast<size_t>(key[i].len));
            }
            demands.push_back(std::move(demand));
        }
        return demands;
    }

    namespace {

        /// @brief An atom split into its text up to `[` and its arguments.
        struct DemandAtom {
            std::string head;
            std::vector<std::string> args;
        };

        /// @brief Split a flat atom `(name[a,b])` or `!(name[a,b])`.
        /// @details The head keeps the polarity and the opening bracket of the
        /// expression, so two atoms match only with equal name and polarity.
        /// @param atom The atom text.
        /// @return The head and the argument tokens in order.
        DemandAtom splitDemandAtom(const std::string& atom) {
            const size_t open = atom.find('[');
            assert(open != std::string::npos && "splitDemandAtom: an atom has an argument list");
            DemandAtom split;
            split.head = atom.substr(0, open);
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(StrSpan(atom), args, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argsN; ++a)
                split.args.emplace_back(args[a].ptr, static_cast<size_t>(args[a].len));
            return split;
        }

        /// @brief An injective renaming under construction, with undo.
        /// @details The conjecture filter's subsumption also lets a variable
        /// go to a constant of the target, an argument of its anchor
        /// (`conjectureSubsumes`): `constants` names them, several variables
        /// may share one, and such a binding takes no backward entry.
        /// `constantBindings` counts the variables bound to a constant;
        /// with `needsConstant` a complete mapping must have one
        /// (`mapDemandSubkey`). The demand cover sets none of them.
        struct DemandRenaming {
            std::map<std::string, std::string> forward;
            std::map<std::string, std::string> backward;
            std::set<std::string> constants;
            int constantBindings = 0;
            bool needsConstant = false;

            /// @brief Extend the renaming by one atom pair or refuse.
            /// @details Binds argument by argument; `marker` maps only to
            /// itself. A name not yet bound may go to a constant of the
            /// target, or to a name no other variable takes. On refusal the
            /// bindings this call made are undone.
            /// @param from The coverer's atom.
            /// @param to The covered demand's atom.
            /// @param made Receives the variables this call bound.
            /// @return True when the atoms agree under the extended renaming.
            bool bind(const DemandAtom& from, const DemandAtom& to, std::vector<std::string>& made) {
                if (from.head != to.head || from.args.size() != to.args.size()) return false;
                for (size_t a = 0; a < from.args.size(); ++a) {
                    const std::string& x = from.args[a];
                    const std::string& y = to.args[a];
                    const bool xMarker = (x == "marker");
                    const bool yMarker = (y == "marker");
                    if (xMarker || yMarker) {
                        if (xMarker != yMarker) { undo(made); return false; }
                        continue;
                    }
                    const auto f = forward.find(x);
                    if (f != forward.end()) {
                        if (f->second != y) { undo(made); return false; }
                        continue;
                    }
                    if (constants.count(y) != 0) {
                        forward.emplace(x, y);
                        ++constantBindings;
                        made.push_back(x);
                        continue;
                    }
                    if (backward.count(y) != 0) { undo(made); return false; }
                    forward.emplace(x, y);
                    backward.emplace(y, x);
                    made.push_back(x);
                }
                return true;
            }

            /// @brief Remove the given bindings.
            /// @param made The variables to unbind; emptied.
            void undo(std::vector<std::string>& made) {
                for (const std::string& x : made) {
                    const auto f = forward.find(x);
                    assert(f != forward.end() && "DemandRenaming::undo: an undone variable is bound");
                    if (constants.count(f->second) != 0) {
                        assert(constantBindings > 0 && "DemandRenaming::undo: a constant binding is counted");
                        --constantBindings;
                    } else {
                        backward.erase(f->second);
                    }
                    forward.erase(f);
                }
                made.clear();
            }
        };

        /// @brief Map the coverer's subkey elements from @p next on into the
        /// covered subkey, backtracking over the choices.
        /// @details A complete mapping counts only with a variable bound to a
        /// constant when the renaming needs one (`DemandRenaming`).
        /// @param from The coverer's subkey atoms.
        /// @param to The covered subkey atoms.
        /// @param next The first coverer element not yet mapped.
        /// @param renaming The renaming so far; restored on failure.
        /// @return True when every remaining element maps.
        bool mapDemandSubkey(const std::vector<DemandAtom>& from, const std::vector<DemandAtom>& to,
                             size_t next, DemandRenaming& renaming) {
            if (next == from.size()) return !renaming.needsConstant || renaming.constantBindings > 0;
            for (const DemandAtom& target : to) {
                std::vector<std::string> made;
                if (!renaming.bind(from[next], target, made)) continue;
                if (mapDemandSubkey(from, to, next + 1, renaming)) return true;
                renaming.undo(made);
            }
            return false;
        }

        /// @brief Pre-split form of a `TheoremDemand` avoiding repeated string
        ///        splitting across coverer-vs-covered tests in `runPhase2`.
        struct ParsedDemand {
            DemandAtom markedKey;
            DemandAtom twinKey;
            bool hasTwin = false;
            std::vector<DemandAtom> subkey;
        };

        /// @brief Split all atoms of one `TheoremDemand` once.
        /// @details Populates `markedKey`, optional `twinKey`, and `subkey` atoms.
        /// @param demand Raw demand strings.
        /// @return Pre-split demand structure.
        ParsedDemand parseDemand(const TheoremDemand& demand) {
            ParsedDemand parsed;
            parsed.markedKey = splitDemandAtom(demand.markedKey);
            if (!demand.twinKey.empty()) {
                parsed.hasTwin = true;
                parsed.twinKey = splitDemandAtom(demand.twinKey);
            }
            parsed.subkey.reserve(demand.subkey.size());
            for (const std::string& element : demand.subkey)
                parsed.subkey.push_back(splitDemandAtom(element));
            return parsed;
        }

        /// @brief Shared pre-split implementation for `demandCovers`.
        /// @details Tests whether @p coverer covers @p covered without repeating
        ///          `splitDemandAtom` parsing.
        /// @param coverer Candidate covering demand.
        /// @param covered Target demand to replace.
        /// @return True iff @p coverer covers @p covered.
        bool parsedDemandCovers(const ParsedDemand& coverer, const ParsedDemand& covered) {
            if (coverer.subkey.size() > covered.subkey.size()) return false;
            const std::array<const DemandAtom*, 2> targets = {
                &covered.markedKey,
                covered.hasTwin ? &covered.twinKey : nullptr
            };
            for (const DemandAtom* target : targets) {
                if (target == nullptr) continue;
                DemandRenaming renaming;
                std::vector<std::string> made;
                if (!renaming.bind(coverer.markedKey, *target, made)) continue;
                if (mapDemandSubkey(coverer.subkey, covered.subkey, 0, renaming)) return true;
            }
            return false;
        }

        /// @brief Whether @p atom is a positive two-argument membership premise `(in[u, w])`.
        /// @details Used when subsumption partitions premises eligible for leaf-level
        ///          anchor-typing discharge against `anchorTypingFactsFromFactFiles`.
        /// @param atom Split premise atom.
        /// @return True iff @p atom has head `(in` and two arguments.
        /// @invariant Pure; inspects only head and arity without touching renaming state.
        /// @see mapSubsumptionPremises, conjectureSubsumes.
        bool isPositiveInPremise(const DemandAtom& atom) {
            return atom.head == "(in" && atom.args.size() == 2;
        }

        /// @brief Map non-typing and typing-eligible premises for `conjectureSubsumes`.
        ///
        /// @details First maps every premise in @p nonTypingFrom onto an atom
        /// in @p to with backtracking (`DemandRenaming`). Then, for each premise
        /// `(in[u, w])` in @p typingFrom, tries either matching it explicitly
        /// against an atom in @p to or (when @p anchorTypingFacts is non-empty)
        /// recording it in @p deferredTyping for leaf-level discharge once all
        /// variable bindings are known. At the leaf, every deferred `(in[u, w])`
        /// succeeds iff both `u` and `w` resolve via @p renaming.forward to
        /// anchor constants `c1` and `c2` such that `(in[c1,c2])` lies in
        /// @p anchorTypingFacts, and @p renaming.needsConstant holds.
        ///
        /// @param nonTypingFrom Premises not eligible for typing discharge.
        /// @param typingFrom Positive `(in[u, w])` premises eligible for typing
        ///        discharge when @p anchorTypingFacts is non-empty.
        /// @param to Target conjecture premises (including commutative twins).
        /// @param primaryTargetCount Number of primary/twin entries at the front
        ///        of @p to before implied atoms.
        /// @param morePremiseCount Premise count of the target conjecture after
        ///        its anchor; enforces effective matched premise count
        ///        `nonTypingFrom.size() + typingFrom.size() - deferredTyping.size()
        ///        <= morePremiseCount` so typing-eligible premises only relax the
        ///        count when actually discharged via @p anchorTypingFacts.
        /// @param usedImplied True when at least one mapped target atom came from
        ///        implication closure (`tIdx >= primaryTargetCount`) or a weakened
        ///        conclusion head.
        /// @param anchorTypingFacts Verified `(in[slot_i,slot_j])` strings across
        ///        counterexample fact files.
        /// @param nonTypingIdx Next unmapped index in @p nonTypingFrom.
        /// @param typingIdx Next unmapped index in @p typingFrom.
        /// @param deferredTyping Indices in @p typingFrom chosen for leaf-level
        ///        typing discharge along the current backtracking path.
        /// @param renaming Current injective-modulo-constants variable renaming.
        /// @return True when every remaining premise maps or discharges, the
        ///         effective matched premise count does not exceed
        ///         @p morePremiseCount, and any constant-binding or implication
        ///         requirement holds.
        /// @invariant Pure with respect to caller state on failure: every failed
        ///            branch restores both @p renaming and @p deferredTyping to
        ///            their entry contents before returning false.
        /// @see conjectureSubsumes, isPositiveInPremise.
        bool mapSubsumptionPremises(const std::vector<DemandAtom>& nonTypingFrom,
                                    const std::vector<DemandAtom>& typingFrom,
                                    const std::vector<DemandAtom>& to,
                                    size_t primaryTargetCount,
                                    size_t morePremiseCount,
                                    bool usedImplied,
                                    const std::unordered_set<std::string>& anchorTypingFacts,
                                    size_t nonTypingIdx, size_t typingIdx,
                                    std::vector<size_t>& deferredTyping,
                                    DemandRenaming& renaming) {
            if (nonTypingIdx < nonTypingFrom.size()) {
                for (size_t tIdx = 0; tIdx < to.size(); ++tIdx) {
                    std::vector<std::string> made;
                    if (!renaming.bind(nonTypingFrom[nonTypingIdx], to[tIdx], made)) continue;
                    if (mapSubsumptionPremises(nonTypingFrom, typingFrom, to, primaryTargetCount,
                            morePremiseCount, usedImplied || (tIdx >= primaryTargetCount),
                            anchorTypingFacts, nonTypingIdx + 1, typingIdx, deferredTyping,
                            renaming))
                        return true;
                    renaming.undo(made);
                }
                return false;
            }
            if (typingIdx < typingFrom.size()) {
                for (size_t tIdx = 0; tIdx < to.size(); ++tIdx) {
                    std::vector<std::string> made;
                    if (!renaming.bind(typingFrom[typingIdx], to[tIdx], made)) continue;
                    if (mapSubsumptionPremises(nonTypingFrom, typingFrom, to, primaryTargetCount,
                            morePremiseCount, usedImplied || (tIdx >= primaryTargetCount),
                            anchorTypingFacts, nonTypingIdx, typingIdx + 1, deferredTyping,
                            renaming))
                        return true;
                    renaming.undo(made);
                }
                if (!anchorTypingFacts.empty()) {
                    deferredTyping.push_back(typingIdx);
                    if (mapSubsumptionPremises(nonTypingFrom, typingFrom, to, primaryTargetCount,
                            morePremiseCount, usedImplied, anchorTypingFacts,
                            nonTypingIdx, typingIdx + 1, deferredTyping, renaming))
                        return true;
                    deferredTyping.pop_back();
                }
                return false;
            }
            if (nonTypingFrom.size() + typingFrom.size() - deferredTyping.size() > morePremiseCount)
                return false;
            for (const size_t idx : deferredTyping) {
                const DemandAtom& atom = typingFrom[idx];
                const auto boundFirst = renaming.forward.find(atom.args[0]);
                const auto boundSecond = renaming.forward.find(atom.args[1]);
                if (boundFirst == renaming.forward.end() || boundSecond == renaming.forward.end())
                    return false;
                if (renaming.constants.count(boundFirst->second) == 0
                    || renaming.constants.count(boundSecond->second) == 0)
                    return false;
                if (anchorTypingFacts.count(
                        "(in[" + boundFirst->second + "," + boundSecond->second + "])") == 0)
                    return false;
            }
            return !renaming.needsConstant || renaming.constantBindings > 0 || usedImplied;
        }

        /// @brief Bijectively map equal-count premise lists modulo twins using
        ///        pure variable-to-variable renaming (`DemandRenaming` with no constants).
        ///
        /// @details Backtracks over unconsumed indices `j` of @p to where @p used[j]
        /// is zero, trying `to[j].first` and, when `hasTwin[j]` is nonzero, `to[j].second`.
        /// @param from Source conjecture premises in order.
        /// @param to Target conjecture premises paired with optional twins.
        /// @param hasTwin Flags indicating which entries of @p to have a valid twin.
        /// @param idx Next unmapped index in @p from.
        /// @param used Visited flags for @p to ensuring a 1-to-1 bijection.
        /// @param renaming Injective renaming fixing anchor slots with no constants.
        /// @return True when every remaining premise bijectively matches a distinct target.
        /// @invariant Pure with respect to caller state on failure: restores @p used
        ///            and @p renaming before returning false.
        /// @see conjectureSymmetricEquivalent.
        bool mapBijectivePremises(const std::vector<DemandAtom>& from,
                                  const std::vector<std::pair<DemandAtom, DemandAtom>>& to,
                                  const std::vector<char>& hasTwin,
                                  size_t idx, std::vector<char>& used,
                                  DemandRenaming& renaming) {
            if (idx == from.size()) return true;
            for (size_t j = 0; j < to.size(); ++j) {
                if (used[j] != 0) continue;
                const DemandAtom* options[2] = {
                    &to[j].first,
                    hasTwin[j] != 0 ? &to[j].second : nullptr
                };
                for (const DemandAtom* option : options) {
                    if (option == nullptr) continue;
                    std::vector<std::string> made;
                    if (!renaming.bind(from[idx], *option, made)) continue;
                    used[j] = 1;
                    if (mapBijectivePremises(from, to, hasTwin, idx + 1, used, renaming))
                        return true;
                    used[j] = 0;
                    renaming.undo(made);
                }
            }
            return false;
        }

        /// @brief Compute a 64-bit bloom signature bit from an atom's head prefix and arity.
        /// @details Uses 64-bit FNV-1a over @p atom.head, a `0xff` separator byte, and the
        ///          8 bytes of `atom.args.size()` so subsumption and symmetry checks reject
        ///          incompatible candidate pairs in O(1) before backtracking.
        /// @param atom Split demand atom whose head prefix includes polarity.
        /// @return Single-bit mask in `[0, 63]`.
        /// @invariant Pure; asserts @p atom.head is non-empty.
        /// @see prepareSubsumptionShape, preparedConjectureSubsumes, preparedConjectureSymmetricEquivalent.
        std::uint64_t atomSignatureBit(const DemandAtom& atom) {
            assert(!atom.head.empty() && "atomSignatureBit: atom head must be non-empty");
            std::uint64_t hash = 14695981039346656037ULL;
            constexpr std::uint64_t kPrime = 1099511628211ULL;
            for (const unsigned char ch : atom.head) {
                hash ^= static_cast<std::uint64_t>(ch);
                hash *= kPrime;
            }
            hash ^= 0xffULL;
            hash *= kPrime;
            std::uint64_t arity = static_cast<std::uint64_t>(atom.args.size());
            for (int b = 0; b < 8; ++b) {
                hash ^= (arity & 0xffULL);
                hash *= kPrime;
                arity >>= 8;
            }
            return std::uint64_t{ 1 } << (hash & 63u);
        }

        /// @brief Deductively verified ambient element (`inTokens`) and subset
        ///        (`subsetTokens`) tokens for one conjecture's premises.
        struct VerifiedDomainTokens {
            int domainAnchorSlot = 0;
            std::unordered_set<std::string> inTokens;
            std::unordered_set<std::string> subsetTokens;
        };

        /// @brief Memoized per-pattern implied domain slots for positive flat
        ///        atoms evaluated single-threaded inside `dropSubsumedConjectures`.
        struct DomainPatternKey {
            std::string anchorName;
            int anchorArity = 0;
            std::string predName;
            int arity = 0;
            std::vector<std::pair<int, int>> fixedAnchorSlots;

            bool operator<(const DomainPatternKey& other) const {
                if (anchorName != other.anchorName) return anchorName < other.anchorName;
                if (anchorArity != other.anchorArity) return anchorArity < other.anchorArity;
                if (predName != other.predName) return predName < other.predName;
                if (arity != other.arity) return arity < other.arity;
                return fixedAnchorSlots < other.fixedAnchorSlots;
            }
        };

        using DomainTypingCache =
            std::map<DomainPatternKey, std::vector<std::pair<int, AmbientDomainKind>>>;

        /// @brief Convert anchor-slot-indexed `DomainTypingTable::rules` into
        ///        token-indexed `LocalTypingRule` entries for one anchor instance.
        /// @details Translates each `(argIdx, anchorSlot1Based)` pair in
        ///          @p table.rules into `(argIdx, anchorArgs[anchorSlot1Based - 1])`
        ///          so scope closure (`closeDomainScope`) can match concrete flat
        ///          atoms against anchor-specific argument spellings without
        ///          mutating the shared table.
        /// @param table Anchor domain-typing table.
        /// @param anchorArgs Anchor argument tokens in slot order.
        /// @return Token-indexed rules matching @p anchorArgs.
        /// @invariant Pure.
        std::vector<LocalTypingRule> instantiateAnchorTypingRules(
            const DomainTypingTable& table,
            const std::vector<std::string>& anchorArgs) {
            std::vector<LocalTypingRule> rules;
            rules.reserve(table.rules.size());
            for (const DomainTypingRule& src : table.rules) {
                LocalTypingRule dst;
                dst.predName = src.predName;
                dst.arity = src.arity;
                bool fits = true;
                for (const auto& [argIdx, anchorSlot1Based] : src.fixedAnchorSlots) {
                    if (anchorSlot1Based < 1
                        || static_cast<std::size_t>(anchorSlot1Based) > anchorArgs.size()) {
                        fits = false;
                        break;
                    }
                    dst.fixedTokens.emplace_back(
                        argIdx, anchorArgs[static_cast<std::size_t>(anchorSlot1Based - 1)]);
                }
                if (!fits) continue;
                dst.impliedSlots = src.impliedSlots;
                rules.push_back(std::move(dst));
            }
            return rules;
        }

        /// @brief Collect deductively verified ambient `in` and `subset` tokens
        ///        implied strictly by @p premises under @p table.
        /// @details Seeds `inTokens` and `subsetTokens` only from @p table's
        ///          verified anchor slots and @p anchorTypingFacts, never from
        ///          unrelated anchor constants or the conjecture's conclusion.
        ///          Evaluates positive non-`=` atoms through @p table.rules and
        ///          memoized predicate expansion in @p cache, then closes under
        ///          positive `=`, `in`, and `subset` edges.
        /// @param premises Conjecture premise atoms only (never conclusion head).
        /// @param anchorName Target anchor predicate name.
        /// @param anchorArgs Target anchor argument tokens in slot order.
        /// @param table Deductively extracted `DomainTypingTable` for the anchor.
        /// @param externalRules Token-indexed form of `table.rules` for @p anchorArgs.
        /// @param configurations Batch's compiled expression configurations.
        /// @param anchorTypingFacts Optional verified `(in[slot_i,slot_j])` facts.
        /// @param cache Single-threaded pattern memoization cache.
        /// @return Verified `inTokens` and `subsetTokens`.
        /// @invariant Pure with respect to conjecture conclusion; single-threaded
        ///            on @p cache.
        VerifiedDomainTokens collectVerifiedDomainTokens(
            const std::vector<std::string>& premises,
            const std::string& anchorName,
            const std::vector<std::string>& anchorArgs,
            const DomainTypingTable& table,
            const std::vector<LocalTypingRule>& externalRules,
            const ce::CoreExpressionMap& configurations,
            const std::unordered_set<std::string>& anchorTypingFacts,
            DomainTypingCache& cache) {
            VerifiedDomainTokens result;
            if (table.domainAnchorSlot <= 0
                || static_cast<std::size_t>(table.domainAnchorSlot) > anchorArgs.size()) {
                return result;
            }
            const std::string& domainSet =
                anchorArgs[static_cast<std::size_t>(table.domainAnchorSlot - 1)];

            DomainScopeState state;
            for (const int slot : table.inAnchorSlots) {
                if (slot >= 1 && static_cast<std::size_t>(slot) <= anchorArgs.size())
                    state.inTokens.insert(anchorArgs[static_cast<std::size_t>(slot - 1)]);
            }
            for (const int slot : table.subsetAnchorSlots) {
                if (slot >= 1 && static_cast<std::size_t>(slot) <= anchorArgs.size())
                    state.subsetTokens.insert(anchorArgs[static_cast<std::size_t>(slot - 1)]);
            }
            state.subsetTokens.insert(domainSet);
            for (const std::string& tok : anchorArgs) {
                if (anchorTypingFacts.count("(in[" + tok + "," + domainSet + "])") != 0)
                    state.inTokens.insert(tok);
            }

            CompiledExpressionMap emptyCompiled;
            DefinitionExpansion expansion(configurations, emptyCompiled);
            for (const std::string& atom : premises) {
                if (!isFlatAtomText(atom) || atom.front() == '!') continue;
                const std::string pred = ce::extractExpression(atom);
                const std::vector<std::string> args = ce::getArgs(atom);
                if (pred == "=" && args.size() == 2) {
                    state.eqEdges.emplace_back(args[0], args[1]);
                    continue;
                }
                if (pred == "in" && args.size() == 2) {
                    if (args[1] == domainSet) state.inTokens.insert(args[0]);
                    else state.inEdges.emplace_back(args[0], args[1]);
                    continue;
                }
                if (pred == "subset" && args.size() == 2) {
                    if (args[1] == domainSet) state.subsetTokens.insert(args[0]);
                    else state.subsetEdges.emplace_back(args[0], args[1]);
                    continue;
                }
                state.posAtoms.emplace_back(pred, args);

                if (pred.rfind("Anchor", 0) == 0 || isCompiledHelperPredicate(pred)
                    || configurations.count(pred) == 0) {
                    continue;
                }
                DomainPatternKey key;
                key.anchorName = anchorName;
                key.anchorArity = static_cast<int>(anchorArgs.size());
                key.predName = pred;
                key.arity = static_cast<int>(args.size());
                for (std::size_t idx = 0; idx < args.size(); ++idx) {
                    const auto at = std::find(anchorArgs.begin(), anchorArgs.end(), args[idx]);
                    if (at != anchorArgs.end()) {
                        key.fixedAnchorSlots.emplace_back(
                            static_cast<int>(idx),
                            static_cast<int>(at - anchorArgs.begin() + 1));
                    }
                }
                auto cit = cache.find(key);
                if (cit == cache.end()) {
                    std::vector<std::string> patternArgs;
                    patternArgs.reserve(args.size());
                    std::vector<std::string> freshSlotTokens(args.size());
                    std::size_t fixedPos = 0;
                    for (std::size_t idx = 0; idx < args.size(); ++idx) {
                        if (fixedPos < key.fixedAnchorSlots.size()
                            && key.fixedAnchorSlots[fixedPos].first == static_cast<int>(idx)) {
                            const int anchorSlot = key.fixedAnchorSlots[fixedPos++].second;
                            patternArgs.push_back(
                                anchorArgs[static_cast<std::size_t>(anchorSlot - 1)]);
                        } else {
                            freshSlotTokens[idx] = "__arg_" + std::to_string(idx);
                            patternArgs.push_back(freshSlotTokens[idx]);
                        }
                    }
                    const std::string patternAtom = formatFlatAtom(false, pred, patternArgs);
                    DomainCollectorEnv env{ configurations, expansion, domainSet, &externalRules, 0 };
                    DomainScopeState patState;
                    patState.subsetTokens.insert(domainSet);
                    std::unordered_set<std::string> activePreds;
                    collectDomainFacts(patternAtom, patState, env,
                        /*expandDepth=*/0, /*disjDepth=*/0, /*extractLocalRules=*/true,
                        activePreds);
                    closeDomainScope(patState, &externalRules);
                    std::vector<std::pair<int, AmbientDomainKind>> implied;
                    for (std::size_t idx = 0; idx < args.size(); ++idx) {
                        if (freshSlotTokens[idx].empty()) continue;
                        if (patState.inTokens.count(freshSlotTokens[idx]) != 0) {
                            implied.emplace_back(
                                static_cast<int>(idx), AmbientDomainKind::InDomain);
                        } else if (patState.subsetTokens.count(freshSlotTokens[idx]) != 0) {
                            implied.emplace_back(
                                static_cast<int>(idx), AmbientDomainKind::SubsetDomain);
                        }
                    }
                    cit = cache.emplace(std::move(key), std::move(implied)).first;
                }
                for (const auto& [argIdx, kind] : cit->second) {
                    const std::string& tok = args[static_cast<std::size_t>(argIdx)];
                    if (kind == AmbientDomainKind::InDomain) state.inTokens.insert(tok);
                    else if (kind == AmbientDomainKind::SubsetDomain) state.subsetTokens.insert(tok);
                }
            }

            closeDomainScope(state, &externalRules);
            result.domainAnchorSlot = table.domainAnchorSlot;
            result.inTokens = std::move(state.inTokens);
            result.subsetTokens = std::move(state.subsetTokens);
            return result;
        }

        /// @brief Compute transitive closure of @p seedAtoms under matching
        ///        `UnaryImplicationRule` entries, commutative/`symmetricRules`
        ///        twins, and equality symmetry (`(=[a,b]) <-> (=[b,a])`,
        ///        `!(=[a,b]) <-> !(=[b,a])`).
        /// @details Because every rule binds conclusion arguments solely from
        ///          premise arguments or anchor slots, the reachable atom set
        ///          over a conjecture's finite token universe is finite; @p visited
        ///          prevents revisiting any atom. Rules with non-empty
        ///          `varDomainRequirements` apply only when every required
        ///          variable is present in the matching set (`inTokens` or
        ///          `subsetTokens`) of @p verifiedDomainTokens, with no blanket
        ///          bypass for anchor arguments.
        /// @param seedAtoms Initial flat atom texts.
        /// @param anchorName Target anchor predicate name.
        /// @param anchorArgs Target anchor argument tokens in slot order.
        /// @param configurations Batch's compiled expression configurations.
        /// @param commutativePositions Declared 1-based commutative anchor positions.
        /// @param symmetricRules Proved two-slot symmetry rules.
        /// @param implicationRules Definitional and proved unary implication rules.
        /// @param strictOnly When true, apply only rules marked `strict == true`.
        /// @param verifiedDomainTokens Optional deductively verified `in`/`subset`
        ///        tokens from the conjecture's premises only.
        /// @return All reachable atoms in deterministic BFS discovery order.
        /// @invariant Pure; asserts conclusion anchor slots lie within @p anchorArgs.
        std::vector<std::string> expandImpliedAtoms(
            const std::vector<std::string>& seedAtoms,
            const std::string& anchorName,
            const std::vector<std::string>& anchorArgs,
            const ce::CoreExpressionMap& configurations,
            const std::vector<int16_t>& commutativePositions,
            const std::vector<SymmetricPredicateRule>& symmetricRules,
            const std::vector<UnaryImplicationRule>& implicationRules,
            bool strictOnly,
            const VerifiedDomainTokens* verifiedDomainTokens = nullptr) {
            std::vector<std::string> queue;
            std::unordered_set<std::string> visited;
            const auto enqueue = [&](const std::string& atom) {
                if (atom.empty()) return;
                if (visited.insert(atom).second) queue.push_back(atom);
            };
            for (const std::string& atom : seedAtoms) enqueue(atom);

            for (std::size_t q = 0; q < queue.size(); ++q) {
                const std::string current = queue[q];
                const bool curNeg = (current.front() == '!');
                const std::string curPred = ce::extractExpression(current);
                const std::vector<std::string> curArgs = ce::getArgs(current);

                if (curPred == "=" && curArgs.size() == 2 && curArgs[0] != curArgs[1]) {
                    enqueue(formatFlatAtom(curNeg, "=", { curArgs[1], curArgs[0] }));
                }
                const std::string twin = atomTwinWithRules(current, anchorName, anchorArgs,
                    configurations, commutativePositions, symmetricRules);
                if (!twin.empty()) enqueue(twin);

                for (const UnaryImplicationRule& rule : implicationRules) {
                    if (strictOnly && !rule.strict) continue;
                    if (!rule.anchorName.empty()
                        && (rule.anchorName != anchorName
                            || rule.anchorArity != static_cast<int>(anchorArgs.size()))) {
                        continue;
                    }
                    if (rule.premiseNegated != curNeg || rule.premisePred != curPred
                        || rule.premiseArity != static_cast<int>(curArgs.size())) {
                        continue;
                    }
                    std::unordered_map<int, std::string> varBind;
                    bool matched = true;
                    for (int k = 0; k < rule.premiseArity; ++k) {
                        const int slot = rule.premiseSlotMap[static_cast<std::size_t>(k)];
                        if (slot > 0) {
                            if (static_cast<std::size_t>(slot) > anchorArgs.size()
                                || curArgs[static_cast<std::size_t>(k)]
                                    != anchorArgs[static_cast<std::size_t>(slot - 1)]) {
                                matched = false;
                                break;
                            }
                        } else {
                            const std::string& token = curArgs[static_cast<std::size_t>(k)];
                            const auto [vit, inserted] = varBind.emplace(-slot, token);
                            if (!inserted && vit->second != token) {
                                matched = false;
                                break;
                            }
                        }
                    }
                    if (!matched) continue;
                    if (!rule.varDomainRequirements.empty()) {
                        if (rule.domainAnchorSlot <= 0
                            || static_cast<std::size_t>(rule.domainAnchorSlot) > anchorArgs.size()
                            || verifiedDomainTokens == nullptr
                            || rule.domainAnchorSlot != verifiedDomainTokens->domainAnchorSlot) {
                            continue;
                        }
                        for (std::size_t v = 0; v < rule.varDomainRequirements.size(); ++v) {
                            const AmbientDomainKind req = rule.varDomainRequirements[v];
                            if (req == AmbientDomainKind::None) continue;
                            const auto vit = varBind.find(static_cast<int>(v));
                            assert(vit != varBind.end()
                                && "expandImpliedAtoms: domain-typed rule variable bound by premise");
                            const auto& allowed = (req == AmbientDomainKind::InDomain)
                                ? verifiedDomainTokens->inTokens
                                : verifiedDomainTokens->subsetTokens;
                            if (allowed.count(vit->second) == 0) {
                                matched = false;
                                break;
                            }
                        }
                        if (!matched) continue;
                    }
                    std::vector<std::string> outArgs;
                    outArgs.reserve(static_cast<std::size_t>(rule.conclusionArity));
                    for (int k = 0; k < rule.conclusionArity; ++k) {
                        const int slot = rule.conclusionSlotMap[static_cast<std::size_t>(k)];
                        if (slot > 0) {
                            assert(static_cast<std::size_t>(slot) <= anchorArgs.size()
                                && "expandImpliedAtoms: conclusion anchor slot within target anchor arity");
                            outArgs.push_back(anchorArgs[static_cast<std::size_t>(slot - 1)]);
                        } else {
                            const auto vit = varBind.find(-slot);
                            assert(vit != varBind.end()
                                && "expandImpliedAtoms: conclusion variable bound by premise");
                            outArgs.push_back(vit->second);
                        }
                    }
                    enqueue(formatFlatAtom(rule.conclusionNegated, rule.conclusionPred, outArgs));
                }
            }
            return queue;
        }

        /// @brief Pre-split atom-chain conjecture and bloom masks for pairwise filtering.
        struct PreparedSubsumptionShape {
            DemandAtom anchorAtom;
            std::vector<DemandAtom> nonTypingFrom;
            std::vector<DemandAtom> typingFrom;
            std::vector<DemandAtom> toAtoms;
            std::size_t primaryTargetCount = 0;
            std::vector<DemandAtom> strictToAtoms;
            std::vector<DemandAtom> allToAtoms;
            std::vector<DemandAtom> fromPremises;
            std::vector<std::pair<DemandAtom, DemandAtom>> toPairs;
            std::vector<char> hasTwin;
            DemandAtom fromHead;
            DemandAtom headTwin;
            bool hasHeadTwin = false;
            std::size_t premiseCount = 0;
            std::size_t variableCount = 0;
            std::uint64_t nonTypingMask = 0;
            std::uint64_t allPremiseMask = 0;
            std::uint64_t targetMask = 0;
            std::uint64_t strictTargetMask = 0;
            std::uint64_t allTargetMask = 0;
        };

        /// @brief Split all atoms of @p shape once and compute its signature bitmasks.
        /// @details Parses anchor, conclusion (plus optional twin), and every premise
        ///          (plus optional twin) a single time so pairwise subsumption and
        ///          symmetric-equivalence tests never re-split strings inside inner loops.
        ///          When @p implicationRules is non-empty, populates `strictToAtoms`
        ///          and `allToAtoms` (with matching bitmasks) from transitive closure
        ///          over @p shape's premises and twins gated by @p verifiedDomainTokens.
        /// @param shape Parsed atom-chain conjecture with populated twins.
        /// @param allowTypingDischarge True when positive `(in[u,w])` premises may
        ///        discharge against anchor typing facts at the backtracking leaf.
        /// @param configurations Optional compiled configs for implication closure.
        /// @param commutativePositions Optional declared commutative anchor positions.
        /// @param symmetricRules Optional proved two-slot symmetry rules.
        /// @param implicationRules Optional definitional/proved unary implication rules.
        /// @param verifiedDomainTokens Optional verified domain tokens from @p shape.premises.
        /// @return Pre-split representation and signature bitmasks.
        /// @invariant Pure; `nonTypingMask` excludes typing-eligible `(in[u,w])` premises
        ///            when @p allowTypingDischarge is true.
        /// @see atomSignatureBit, expandImpliedAtoms, preparedConjectureSubsumes,
        ///      preparedConjectureSymmetricEquivalent.
        PreparedSubsumptionShape prepareSubsumptionShape(
            const AtomChainConjecture& shape, bool allowTypingDischarge,
            const ce::CoreExpressionMap* configurations = nullptr,
            const std::vector<int16_t>& commutativePositions = {},
            const std::vector<SymmetricPredicateRule>& symmetricRules = {},
            const std::vector<UnaryImplicationRule>& implicationRules = {},
            const VerifiedDomainTokens* verifiedDomainTokens = nullptr) {
            PreparedSubsumptionShape prepared;
            prepared.anchorAtom = splitDemandAtom(shape.anchor);
            prepared.fromHead = splitDemandAtom(shape.head);
            prepared.hasHeadTwin = !shape.headTwin.empty();
            if (prepared.hasHeadTwin) prepared.headTwin = splitDemandAtom(shape.headTwin);
            prepared.premiseCount = shape.premises.size();
            prepared.variableCount = shape.variables.size();
            prepared.fromPremises.reserve(shape.premises.size());
            prepared.toAtoms.reserve(shape.premises.size() * 2);
            prepared.toPairs.reserve(shape.premises.size());
            prepared.hasTwin.reserve(shape.premises.size());
            std::unordered_set<std::string> seenStrict;
            std::vector<std::string> seedTexts;
            if (!implicationRules.empty()) seedTexts.reserve(shape.premises.size() * 2);
            for (std::size_t p = 0; p < shape.premises.size(); ++p) {
                DemandAtom primary = splitDemandAtom(shape.premises[p]);
                const std::uint64_t primaryBit = atomSignatureBit(primary);
                prepared.allPremiseMask |= primaryBit;
                prepared.targetMask |= primaryBit;
                prepared.fromPremises.push_back(primary);
                prepared.toAtoms.push_back(primary);
                if (!implicationRules.empty()) {
                    seenStrict.insert(shape.premises[p]);
                    seedTexts.push_back(shape.premises[p]);
                }
                if (allowTypingDischarge && isPositiveInPremise(primary)) {
                    prepared.typingFrom.push_back(primary);
                } else {
                    prepared.nonTypingMask |= primaryBit;
                    prepared.nonTypingFrom.push_back(primary);
                }
                DemandAtom twin;
                const bool twinPresent = !shape.premiseTwins[p].empty();
                if (twinPresent) {
                    twin = splitDemandAtom(shape.premiseTwins[p]);
                    prepared.targetMask |= atomSignatureBit(twin);
                    prepared.toAtoms.push_back(twin);
                    if (!implicationRules.empty()) {
                        seenStrict.insert(shape.premiseTwins[p]);
                        seedTexts.push_back(shape.premiseTwins[p]);
                    }
                }
                prepared.toPairs.emplace_back(std::move(primary), std::move(twin));
                prepared.hasTwin.push_back(twinPresent ? 1 : 0);
            }
            prepared.primaryTargetCount = prepared.toAtoms.size();
            prepared.strictToAtoms = prepared.toAtoms;
            prepared.strictTargetMask = prepared.targetMask;
            if (!implicationRules.empty()) {
                assert(configurations != nullptr
                    && "prepareSubsumptionShape: configurations required for implication closure");
                const std::string anchorName = ce::extractExpression(shape.anchor);
                const std::vector<std::string> anchorArgs = ce::getArgs(shape.anchor);
                const std::vector<std::string> strictClosed = expandImpliedAtoms(
                    seedTexts, anchorName, anchorArgs, *configurations,
                    commutativePositions, symmetricRules, implicationRules, /*strictOnly=*/true,
                    verifiedDomainTokens);
                for (const std::string& atom : strictClosed) {
                    if (!seenStrict.insert(atom).second) continue;
                    DemandAtom split = splitDemandAtom(atom);
                    prepared.strictTargetMask |= atomSignatureBit(split);
                    prepared.strictToAtoms.push_back(std::move(split));
                }
                prepared.allToAtoms = prepared.strictToAtoms;
                prepared.allTargetMask = prepared.strictTargetMask;
                std::unordered_set<std::string> seenAll = seenStrict;
                const std::vector<std::string> allClosed = expandImpliedAtoms(
                    seedTexts, anchorName, anchorArgs, *configurations,
                    commutativePositions, symmetricRules, implicationRules, /*strictOnly=*/false,
                    verifiedDomainTokens);
                for (const std::string& atom : allClosed) {
                    if (!seenAll.insert(atom).second) continue;
                    DemandAtom split = splitDemandAtom(atom);
                    prepared.allTargetMask |= atomSignatureBit(split);
                    prepared.allToAtoms.push_back(std::move(split));
                }
            } else {
                prepared.allToAtoms = prepared.toAtoms;
                prepared.allTargetMask = prepared.targetMask;
            }
            return prepared;
        }

        /// @brief Build the base renaming fixing an anchor atom's slots to themselves.
        /// @details Optionally populates `constants` with the anchor arguments so
        ///          subsumption permits variables to bind to anchor constants while
        ///          symmetric equivalence enforces a pure variable bijection.
        /// @param anchorAtom Pre-split anchor atom.
        /// @param withConstants True for subsumption; false for symmetric equivalence.
        /// @return Base `DemandRenaming` ready to copy per candidate head match.
        /// @invariant Pure; self-binding of @p anchorAtom always succeeds (asserted).
        /// @see preparedConjectureSubsumes, preparedConjectureSymmetricEquivalent.
        DemandRenaming buildAnchoredRenaming(const DemandAtom& anchorAtom, bool withConstants) {
            DemandRenaming anchored;
            std::vector<std::string> made;
            const bool anchorBound = anchored.bind(anchorAtom, anchorAtom, made);
            assert(anchorBound && "buildAnchoredRenaming: equal anchors bind");
            if (withConstants) {
                anchored.constants.insert(anchorAtom.args.begin(), anchorAtom.args.end());
            }
            return anchored;
        }

        /// @brief Test whether pre-split @p fewer subsumes pre-split @p more.
        /// @details Applies O(1) non-typing premise-count and signature-bitmask rejects
        ///          before copying @p anchoredBase and backtracking via `mapSubsumptionPremises`.
        /// @param fewer Pre-split candidate subsumer.
        /// @param more Pre-split candidate subsumed conjecture.
        /// @param anchoredBase Precomputed anchor renaming with anchor constants populated.
        /// @param anchorTypingFacts Verified anchor-slot typing facts, or empty.
        /// @param useAllImplied True to match against `more.allToAtoms` (for proved subsumers).
        /// @param forceImplied True when @p overrideFewerHead already used an implication step.
        /// @param overrideFewerHead Optional weakened head replacing `fewer.fromHead`.
        /// @param allowImplied True to match against implication-closed targets
        ///        (`strictToAtoms` / `allToAtoms`); false to restrict to exact and
        ///        commutative/symmetric-twin targets (`toAtoms`).
        /// @return True iff @p fewer subsumes @p more.
        /// @invariant Pure; thread-safe across concurrent reads of shared inputs.
        /// @see conjectureSubsumes, dropSubsumedConjectures, prepareSubsumptionShape.
        bool preparedConjectureSubsumes(const PreparedSubsumptionShape& fewer,
            const PreparedSubsumptionShape& more, const DemandRenaming& anchoredBase,
            const std::unordered_set<std::string>& anchorTypingFacts,
            bool useAllImplied = false, bool forceImplied = false,
            const DemandAtom* overrideFewerHead = nullptr, bool allowImplied = true) {
            if (fewer.nonTypingFrom.size() > more.premiseCount) return false;
            const std::uint64_t targetMask = !allowImplied
                ? more.targetMask
                : (useAllImplied ? more.allTargetMask : more.strictTargetMask);
            if ((fewer.nonTypingMask & ~targetMask) != 0) return false;
            const std::vector<DemandAtom>& targetAtoms = !allowImplied
                ? more.toAtoms
                : (useAllImplied ? more.allToAtoms : more.strictToAtoms);
            const DemandAtom* fromHead =
                overrideFewerHead != nullptr ? overrideFewerHead : &fewer.fromHead;
            const DemandAtom* targets[2] = {
                &more.fromHead,
                more.hasHeadTwin ? &more.headTwin : nullptr
            };
            std::vector<size_t> deferredTyping;
            for (const DemandAtom* target : targets) {
                if (target == nullptr) continue;
                DemandRenaming renaming = anchoredBase;
                renaming.needsConstant = fewer.premiseCount >= more.premiseCount;
                std::vector<std::string> headMade;
                if (!renaming.bind(*fromHead, *target, headMade)) continue;
                deferredTyping.clear();
                if (mapSubsumptionPremises(fewer.nonTypingFrom, fewer.typingFrom, targetAtoms,
                        more.primaryTargetCount, more.premiseCount, forceImplied,
                        anchorTypingFacts, 0, 0, deferredTyping, renaming))
                    return true;
            }
            return false;
        }

        /// @brief Test whether pre-split @p a and @p b are bijectively equivalent up to twins.
        /// @details Applies O(1) premise-count, variable-count, and bidirectional
        ///          signature-bitmask rejects before copying @p anchoredBase and
        ///          backtracking via `mapBijectivePremises`.
        /// @param a First pre-split conjecture.
        /// @param b Second pre-split conjecture.
        /// @param anchoredBase Precomputed anchor renaming without anchor constants.
        /// @return True iff @p a and @p b are bijectively equivalent modulo twins.
        /// @invariant Pure; thread-safe across concurrent reads of shared inputs.
        /// @see conjectureSymmetricEquivalent, dropSubsumedConjectures, prepareSubsumptionShape.
        bool preparedConjectureSymmetricEquivalent(const PreparedSubsumptionShape& a,
            const PreparedSubsumptionShape& b, const DemandRenaming& anchoredBase) {
            if (a.premiseCount != b.premiseCount || a.variableCount != b.variableCount)
                return false;
            if ((a.allPremiseMask & ~b.targetMask) != 0 || (b.allPremiseMask & ~a.targetMask) != 0)
                return false;
            const DemandAtom* targets[2] = {
                &b.fromHead,
                b.hasHeadTwin ? &b.headTwin : nullptr
            };
            std::vector<char> used(b.premiseCount, 0);
            for (const DemandAtom* target : targets) {
                if (target == nullptr) continue;
                DemandRenaming renaming = anchoredBase;
                std::vector<std::string> headMade;
                if (!renaming.bind(a.fromHead, *target, headMade)) continue;
                std::fill(used.begin(), used.end(), 0);
                if (mapBijectivePremises(a.fromPremises, b.toPairs, b.hasTwin, 0, used, renaming))
                    return true;
            }
            return false;
        }

    } // namespace

    /// @brief Does one theorem's demand file another's wherever the other
    /// files it?
    ///
    /// @details True when an injective renaming of @p coverer's variables
    /// maps its marked key onto @p covered's marked key or twin (the marker at
    /// the same slot) and maps every element of its subkey onto an element of
    /// @p covered's subkey. Then every set of live facts that matches the
    /// covered demand's subkey matches the coverer's subkey too, and the
    /// coverer's variant files the same key text and twin: in a later batch's
    /// proof the coverer replaces the covered theorem's demand by its own
    /// firing, with no witness and no disintegration. Every argument token
    /// other than `marker` is a variable; the shared anchor premise fixes the
    /// anchor's names.
    /// @param coverer The demand that may stand in.
    /// @param covered The demand to be replaced.
    /// @return True iff @p coverer covers @p covered.
    /// @invariant Pure; a demand covers itself.
    bool demandCovers(const TheoremDemand& coverer, const TheoremDemand& covered) {
        if (coverer.subkey.size() > covered.subkey.size()) return false;
        return parsedDemandCovers(parseDemand(coverer), parseDemand(covered));
    }

    // =================================================================
    // The conjecture filter's fewer-premise test (shares the demand
    // renaming above)
    // =================================================================

    /// @brief Extract anchor-slot typing facts agreed upon across every
    ///        counterexample fact file.
    ///
    /// @details
    /// For each fact file in @p factFiles, locates the unique positive row
    /// naming the anchor of @p anchor (matching its predicate name and slot
    /// count), maps ordered pairs `(factArgs[i], factArgs[j])` appearing in
    /// positive `(in[...])` facts back onto the conjecture anchor's slot
    /// tokens `(in[slotTokens[i],slotTokens[j]])`, and intersects those sets
    /// across all files in @p factFiles. Returns an empty set when
    /// @p factFiles is empty so callers without counterexample fact files fall
    /// back to syntactic premise-by-premise subsumption.
    ///
    /// @param anchor The conjecture anchor atom, e.g. `(AnchorFTA[1,2,3,4,5,6,7,8])`.
    /// @param factFiles Loaded counterexample fact tables (one inner vector per file).
    /// @return Positive `(in[slot_i,slot_j])` strings present in every file.
    /// @invariant Pure. Asserts @p anchor starts with `(Anchor`, every fact file
    ///            is non-empty, and each fact file contains a unique matching
    ///            anchor row with matching arity.
    /// @see conjectureSubsumes, dropSubsumedConjectures, Prover::runCeFilterOnly.
    std::unordered_set<std::string> anchorTypingFactsFromFactFiles(
        const std::string& anchor,
        const std::vector<std::vector<std::string>>& factFiles) {
        assert(anchor.rfind("(Anchor", 0) == 0
            && "anchorTypingFactsFromFactFiles: anchor must start with '(Anchor'");
        if (factFiles.empty()) return {};
        const std::string anchorName = ce::extractExpression(anchor);
        const std::vector<std::string> slotTokens = ce::getArgs(anchor);
        assert(!slotTokens.empty()
            && "anchorTypingFactsFromFactFiles: anchor has at least one slot");
        const std::string anchorPrefix = "(" + anchorName + "[";

        std::unordered_set<std::string> agreed;
        for (std::size_t fileIdx = 0; fileIdx < factFiles.size(); ++fileIdx) {
            const std::vector<std::string>& facts = factFiles[fileIdx];
            assert(!facts.empty()
                && "anchorTypingFactsFromFactFiles: fact file is empty");
            std::string anchorRow;
            int matches = 0;
            for (const std::string& fact : facts) {
                if (fact.rfind(anchorPrefix, 0) == 0) {
                    anchorRow = fact;
                    ++matches;
                }
            }
            assert(matches == 1
                && "anchorTypingFactsFromFactFiles: fact file must hold one matching anchor row");
            const std::vector<std::string> factArgs = ce::getArgs(anchorRow);
            assert(factArgs.size() == slotTokens.size()
                && "anchorTypingFactsFromFactFiles: anchor arity mismatch in fact file");

            const std::unordered_set<std::string> factSet(facts.begin(), facts.end());
            std::unordered_set<std::string> fileTyping;
            for (std::size_t i = 0; i < factArgs.size(); ++i) {
                for (std::size_t j = 0; j < factArgs.size(); ++j) {
                    if (factSet.count("(in[" + factArgs[i] + "," + factArgs[j] + "])") != 0) {
                        fileTyping.insert("(in[" + slotTokens[i] + "," + slotTokens[j] + "])");
                    }
                }
            }
            if (fileIdx == 0) {
                agreed = std::move(fileTyping);
            } else {
                for (auto it = agreed.begin(); it != agreed.end(); ) {
                    if (fileTyping.count(*it) == 0) it = agreed.erase(it);
                    else ++it;
                }
            }
        }
        return agreed;
    }

    /// @brief Does a conjecture state everything another states, with fewer
    /// premises or as its constant instance?
    ///
    /// @details The anchors must be equal. With no @p anchorTypingFacts,
    /// @p fewer must have at most as many premises after the anchor as @p more;
    /// with @p anchorTypingFacts, @p fewer must have at most as many non-`in`
    /// premises as @p more's premises. The anchor atoms bind first, so every
    /// anchor argument maps to itself; then the anchor's arguments become the
    /// renaming's constants, to which a variable of @p fewer may go, several
    /// variables to one (D-988). The conclusion binds to @p more's conclusion
    /// or its commutative twin, and every premise of @p fewer maps to a premise
    /// of @p more or its twin (or, for a positive `(in[u, w])` premise with
    /// @p anchorTypingFacts non-empty, may discharge at the leaf when both `u`
    /// and `w` resolve to anchor constants `c1` and `c2` with `(in[c1, c2])` in
    /// @p anchorTypingFacts), with backtracking (`DemandRenaming`,
    /// `mapSubsumptionPremises`, D-766). When
    /// `@p fewer.premises.size() >= @p more.premises.size()`, a complete mapping
    /// counts only when a variable went to a constant.
    /// @param fewer The conjecture that may subsume.
    /// @param more The conjecture that may be subsumed.
    /// @param anchorTypingFacts Optional set of `(in[slot_i,slot_j])` typing
    ///        facts verified across the counterexample fact files; empty by default.
    /// @return True iff @p fewer subsumes @p more.
    /// @invariant Pure. Equal anchors bind (asserted). Notice that a conjecture
    ///            can match itself when two of its premises collapse onto one
    ///            target premise, or when a typing premise discharges under a
    ///            variable-to-constant map.
    /// @see readAtomChainConjecture, dropSubsumedConjectures,
    ///      anchorTypingFactsFromFactFiles, demandCovers.
    bool conjectureSubsumes(const AtomChainConjecture& fewer, const AtomChainConjecture& more,
        const std::unordered_set<std::string>& anchorTypingFacts) {
        if (fewer.anchor != more.anchor) return false;
        // The conclusions need one expression and one polarity: the text up
        // to `[`, which a twin keeps.
        const std::size_t fewerOpen = fewer.head.find('[');
        const std::size_t moreOpen = more.head.find('[');
        if (fewerOpen != moreOpen || fewer.head.compare(0, fewerOpen, more.head, 0, moreOpen) != 0)
            return false;
        const bool allowTypingDischarge = !anchorTypingFacts.empty();
        const PreparedSubsumptionShape preparedFewer =
            prepareSubsumptionShape(fewer, allowTypingDischarge);
        const PreparedSubsumptionShape preparedMore =
            prepareSubsumptionShape(more, allowTypingDischarge);
        const DemandRenaming anchored = buildAnchoredRenaming(preparedMore.anchorAtom, true);
        return preparedConjectureSubsumes(preparedFewer, preparedMore, anchored, anchorTypingFacts);
    }

    /// @brief Are two equal-premise atom-chain conjectures equivalent modulo
    ///        proved predicate/operator symmetry twins and variable renaming?
    ///
    /// @details Returns true when @p a and @p b share the exact same anchor
    /// premise, have equal numbers of premises and bound variables, agree on
    /// conclusion head prefix, and admit a pure variable-to-variable bijection
    /// fixing all anchor arguments that maps @p a's conclusion onto @p b's
    /// conclusion or twin and bijectively maps each premise of @p a onto a
    /// distinct premise (or twin) of @p b. Unlike `conjectureSubsumes`, no
    /// variable may map to an anchor constant and no two premises may collapse
    /// onto one target premise, ensuring symmetric equivalence.
    /// @param a First parsed atom-chain conjecture (with populated twins).
    /// @param b Second parsed atom-chain conjecture (with populated twins).
    /// @return True iff @p a and @p b are bijectively equivalent up to twins.
    /// @invariant Pure; reflexive and symmetric; equal anchors bind (asserted).
    /// @see readAtomChainConjecture, conjectureSubsumes, dropSubsumedConjectures.
    bool conjectureSymmetricEquivalent(const AtomChainConjecture& a, const AtomChainConjecture& b) {
        if (a.anchor != b.anchor || a.premises.size() != b.premises.size()
            || a.variables.size() != b.variables.size())
            return false;
        const std::size_t aOpen = a.head.find('[');
        const std::size_t bOpen = b.head.find('[');
        if (aOpen != bOpen || a.head.compare(0, aOpen, b.head, 0, bOpen) != 0)
            return false;
        const PreparedSubsumptionShape preparedA = prepareSubsumptionShape(a, false);
        const PreparedSubsumptionShape preparedB = prepareSubsumptionShape(b, false);
        const DemandRenaming anchored = buildAnchoredRenaming(preparedA.anchorAtom, false);
        return preparedConjectureSymmetricEquivalent(preparedA, preparedB, anchored);
    }

    /// @brief The conjecture filter's fewer-premise and symmetric-equivalence
    ///        test: drop every conjecture subsumed by or symmetric-equivalent to
    ///        another surviving conjecture.
    ///
    /// @details Reads every conjecture (`readAtomChainConjecture`) with
    /// optional @p symmetricRules and buckets atom-chain conjectures deterministically
    /// by `(anchor, headPrefix)` preserving list order (conjectures with different
    /// anchors or conclusions cannot subsume one another). Within each bucket
    /// of size two or more, computes pairwise dominance via `conjectureSubsumes`
    /// or `conjectureSymmetricEquivalent`, breaking mutual ties by ascending
    /// premise count, keeping supplied rows, descending variable count, and
    /// ascending original list index. Supplied conjectures stay kept and may
    /// dominate non-supplied ones; every other conjecture dominated by a kept
    /// survivor goes, citing the first kept dominator in list order (`subsumed <S>`).
    /// When @p demandContext is non-null, precomputes `theoremDemands` single-threaded
    /// before launching worker threads and gates implication-based premise
    /// expansion (`allowImplied`) and cross-bucket proved-head weakening on every
    /// demand filed by the target being covered (`parsedDemandCovers`) by a demand
    /// filed by the subsumer, while leaving classic D-766/D-988/D-1092 exact
    /// fewer-premise subsumption and symmetric-predicate duplicate collapsing
    /// (`symUpper`) ungated.
    /// @param conjectures The survivors to judge, in list order (raw MPL).
    /// @param supplied The supplied and protected conjectures, never dropped.
    /// @param configurations The batch's compiled definitions.
    /// @param commutativePositions The declared commutative anchor positions,
    ///        1-based, ascending.
    /// @param dropped Receives the dropped conjectures with their reasons, in
    ///        list order; empty on entry.
    /// @param anchorTypingFacts Optional set of `(in[slot_i,slot_j])` typing
    ///        facts from `anchorTypingFactsFromFactFiles`; empty by default.
    /// @param symmetricRules Optional proved two-slot predicate symmetry rules
    ///        from `extractSymmetricPredicateRules`; empty by default.
    /// @param implicationRules Optional definitional and proved unary atomic
    ///        implication rules; empty by default.
    /// @param provedSubsumers Optional subset of @p supplied holding already-proved
    ///        theorems allowed to apply non-strict implication rules and weaken
    ///        their conclusions across buckets; empty by default.
    /// @param demandContext Optional D-716 input-slot demand-preservation
    ///        context; `nullptr` disables demand gating (default).
    /// @param domainTyping Optional deductively extracted `DomainTypingTable`
    ///        for discharging `UnaryImplicationRule::varDomainRequirements`;
    ///        when `nullptr` and @p implicationRules is non-empty, builds a
    ///        per-anchor fallback table via `extractDomainTypingRules` (default).
    /// @return The kept conjectures, in list order.
    /// @invariant @p dropped is empty on entry and every entry of
    ///            @p provedSubsumers belongs to @p supplied (both asserted);
    ///            every dropped conjecture's subsumer is kept.
    /// @see conjectureSubsumes, conjectureSymmetricEquivalent,
    ///      extractSymmetricPredicateRules, extractDefinitionalImplicationRules,
    ///      extractUnaryImplicationRules, extractDomainTypingRules,
    ///      anchorTypingFactsFromFactFiles, SubsumptionDemandContext,
    ///      DomainTypingTable, Prover::runCeFilterOnly,
    ///      Prover::runIntermittentConjectureFilter.
    std::vector<std::string> dropSubsumedConjectures(const std::vector<std::string>& conjectures,
        const std::unordered_set<std::string>& supplied, const ce::CoreExpressionMap& configurations,
        const std::vector<int16_t>& commutativePositions, std::vector<RedundantConjecture>& dropped,
        const std::unordered_set<std::string>& anchorTypingFacts,
        const std::vector<SymmetricPredicateRule>& symmetricRules,
        const std::vector<UnaryImplicationRule>& implicationRules,
        const std::unordered_set<std::string>& provedSubsumers,
        const SubsumptionDemandContext* demandContext,
        const DomainTypingTable* domainTyping) {
        assert(dropped.empty() && "dropSubsumedConjectures: an empty result list");
        for (const std::string& row : provedSubsumers) {
            assert(supplied.count(row) != 0
                && "dropSubsumedConjectures: every proved subsumer must be in supplied");
        }
        const auto started = std::chrono::steady_clock::now();
        const std::size_t count = conjectures.size();
        std::vector<AtomChainConjecture> shapes(count);
        std::vector<char> isProved(count, 0);
        std::map<std::pair<std::string, std::string>, std::vector<std::size_t>> buckets;
        for (std::size_t c = 0; c < count; ++c) {
            if (provedSubsumers.count(conjectures[c]) != 0) isProved[c] = 1;
            if (!readAtomChainConjecture(conjectures[c], configurations, commutativePositions,
                    shapes[c], symmetricRules))
                continue;
            const std::size_t openBracket = shapes[c].head.find('[');
            const std::string headPrefix = shapes[c].head.substr(0, openBracket);
            buckets[{ shapes[c].anchor, headPrefix }].push_back(c);
        }

        // Pre-parse non-trivial buckets once (and lazily prepare proved
        // subsumers / cross-bucket targets), evaluate pairwise subsumption and
        // upper-triangle symmetric equivalence (mirroring after join so rows never
        // race and one-way subsumption + symmetry still resolves as a tie).
        const bool allowTypingDischarge = !anchorTypingFacts.empty();
        DomainTypingCache domainTypingCache;
        std::map<std::string, std::pair<DomainTypingTable, std::vector<LocalTypingRule>>>
            domainTablesByAnchor;
        const auto getDomainTable = [&](const std::string& anchor)
            -> const std::pair<DomainTypingTable, std::vector<LocalTypingRule>>& {
            auto it = domainTablesByAnchor.find(anchor);
            if (it != domainTablesByAnchor.end()) return it->second;
            const std::string anchorName = ce::extractExpression(anchor);
            const std::vector<std::string> anchorArgs = ce::getArgs(anchor);
            DomainTypingTable table = (domainTyping != nullptr
                    && domainTyping->anchorName == anchorName
                    && domainTyping->anchorArity == static_cast<int>(anchorArgs.size()))
                ? *domainTyping
                : extractDomainTypingRules(anchor, configurations, {}, anchorTypingFacts);
            std::vector<LocalTypingRule> extRules = instantiateAnchorTypingRules(table, anchorArgs);
            it = domainTablesByAnchor.emplace(
                anchor, std::make_pair(std::move(table), std::move(extRules))).first;
            return it->second;
        };
        std::vector<VerifiedDomainTokens> verifiedDomains(count);
        std::vector<char> domainReady(count, 0);
        const auto ensureVerifiedDomain = [&](std::size_t idx) -> const VerifiedDomainTokens& {
            if (domainReady[idx] == 0) {
                if (!implicationRules.empty() && !shapes[idx].anchor.empty()) {
                    const auto& [table, extRules] = getDomainTable(shapes[idx].anchor);
                    verifiedDomains[idx] = collectVerifiedDomainTokens(
                        shapes[idx].premises,
                        ce::extractExpression(shapes[idx].anchor),
                        ce::getArgs(shapes[idx].anchor),
                        table, extRules, configurations, anchorTypingFacts, domainTypingCache);
                }
                domainReady[idx] = 1;
            }
            return verifiedDomains[idx];
        };

        std::vector<PreparedSubsumptionShape> prepByIdx(count);
        std::vector<char> prepReady(count, 0);
        const auto ensurePrepared = [&](std::size_t idx) -> const PreparedSubsumptionShape& {
            if (prepReady[idx] == 0) {
                const VerifiedDomainTokens* domainTokens =
                    implicationRules.empty() ? nullptr : &ensureVerifiedDomain(idx);
                prepByIdx[idx] = prepareSubsumptionShape(
                    shapes[idx], allowTypingDischarge, &configurations,
                    commutativePositions, symmetricRules, implicationRules, domainTokens);
                prepReady[idx] = 1;
            }
            return prepByIdx[idx];
        };

        std::vector<std::vector<std::size_t>> bucketList;
        std::vector<DemandRenaming> anchoredSub;
        std::vector<DemandRenaming> anchoredSym;
        std::vector<std::vector<std::vector<char>>> sub;
        std::vector<std::vector<std::vector<char>>> symUpper;
        std::vector<std::pair<std::size_t, std::size_t>> workItems;
        std::size_t totalPairs = 0;
        for (const auto& [bucketKey, members] : buckets) {
            (void)bucketKey;
            const std::size_t m = members.size();
            if (m < 2) continue;
            const std::size_t bi = bucketList.size();
            for (const std::size_t memberIdx : members) (void)ensurePrepared(memberIdx);
            const DemandAtom& frontAnchor = prepByIdx[members.front()].anchorAtom;
            anchoredSub.push_back(buildAnchoredRenaming(frontAnchor, true));
            anchoredSym.push_back(buildAnchoredRenaming(frontAnchor, false));
            sub.emplace_back(m, std::vector<char>(m, 0));
            symUpper.emplace_back(m, std::vector<char>(m, 0));
            bucketList.push_back(members);
            totalPairs += m * (m - 1);
            for (std::size_t i = 0; i < m; ++i) workItems.emplace_back(bi, i);
        }

        // Precompute D-716 input-slot admission demands single-threaded before
        // spawning workers because `theoremDemands` uses the seam scratch slot.
        std::vector<std::vector<ParsedDemand>> parsedDemands;
        if (demandContext != nullptr) {
            assert(demandContext->policy != nullptr
                && demandContext->definitions != nullptr
                && demandContext->parameters != nullptr
                && !demandContext->batchAnchorName.empty()
                && "dropSubsumedConjectures: demandContext must be complete");
            parsedDemands.resize(count);
            for (std::size_t c = 0; c < count; ++c) {
                if (shapes[c].anchor.empty()) continue;
                const std::vector<TheoremDemand> demands = theoremDemands(
                    *demandContext->policy, *demandContext->definitions,
                    *demandContext->parameters, demandContext->batchAnchorName,
                    conjectures[c]);
                parsedDemands[c].reserve(demands.size());
                for (const TheoremDemand& demand : demands)
                    parsedDemands[c].push_back(parseDemand(demand));
            }
        }
        const auto demandsCoveredBy = [&](std::size_t subsumerIdx, std::size_t targetIdx) {
            if (demandContext == nullptr || parsedDemands[targetIdx].empty()) return true;
            if (parsedDemands[subsumerIdx].empty()) return false;
            for (const ParsedDemand& needed : parsedDemands[targetIdx]) {
                bool covered = false;
                for (const ParsedDemand& avail : parsedDemands[subsumerIdx]) {
                    if (parsedDemandCovers(avail, needed)) {
                        covered = true;
                        break;
                    }
                }
                if (!covered) return false;
            }
            return true;
        };

        const auto runRow = [&](std::size_t bi, std::size_t i) {
            const std::size_t m = bucketList[bi].size();
            const std::size_t leftIdx = bucketList[bi][i];
            const PreparedSubsumptionShape& left = prepByIdx[leftIdx];
            const bool leftProved = (isProved[leftIdx] != 0);
            for (std::size_t j = 0; j < m; ++j) {
                if (i == j) continue;
                const std::size_t rightIdx = bucketList[bi][j];
                const PreparedSubsumptionShape& right = prepByIdx[rightIdx];
                const bool allowImplied = demandsCoveredBy(leftIdx, rightIdx);
                if (preparedConjectureSubsumes(left, right, anchoredSub[bi], anchorTypingFacts,
                        leftProved, /*forceImplied=*/false, /*overrideFewerHead=*/nullptr,
                        allowImplied)) {
                    sub[bi][i][j] = 1;
                }
                if (j > i && left.premiseCount == right.premiseCount
                    && left.variableCount == right.variableCount
                    && preparedConjectureSymmetricEquivalent(left, right, anchoredSym[bi])) {
                    symUpper[bi][i][j] = 1;
                }
            }
        };

        const unsigned slots = scratchArenas().slotCount();
        const std::size_t maxWorkers = slots > 1 ? static_cast<std::size_t>(slots - 1) : 1u;
        constexpr std::size_t kParallelPairThreshold = 256;
        if (totalPairs < kParallelPairThreshold || maxWorkers <= 1) {
            for (const auto& [bi, i] : workItems) runRow(bi, i);
        } else {
            const std::size_t workerCount = std::min(maxWorkers, workItems.size());
            std::atomic<std::size_t> next{ 0 };
            std::vector<std::thread> workers;
            workers.reserve(workerCount);
            for (std::size_t w = 0; w < workerCount; ++w) {
                workers.emplace_back([&]() {
                    while (true) {
                        const std::size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= workItems.size()) break;
                        runRow(workItems[idx].first, workItems[idx].second);
                    }
                });
            }
            for (std::thread& worker : workers) worker.join();
        }

        for (std::size_t bi = 0; bi < bucketList.size(); ++bi) {
            const std::size_t m = bucketList[bi].size();
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = i + 1; j < m; ++j) {
                    if (symUpper[bi][i][j] != 0) {
                        sub[bi][i][j] = 1;
                        sub[bi][j][i] = 1;
                    }
                }
            }
        }

        // Per conjecture, the list position of its subsumer; `count` marks a
        // kept conjecture.
        std::vector<std::size_t> subsumer(count, count);

        // Proved-rule conclusion weakening: a proved theorem `P => H` also
        // subsumes non-supplied rows `P' => H'` whenever `H'` follows from `H`
        // (and twins) under `implicationRules`.
        if (!provedSubsumers.empty() && !implicationRules.empty()) {
            std::map<std::string, DemandRenaming> anchorRenamings;
            for (std::size_t c = 0; c < count; ++c) {
                if (isProved[c] == 0 || shapes[c].anchor.empty()) continue;
                std::vector<std::string> seedHeads{ shapes[c].head };
                if (!shapes[c].headTwin.empty()) seedHeads.push_back(shapes[c].headTwin);
                const std::string anchorName = ce::extractExpression(shapes[c].anchor);
                const std::vector<std::string> anchorArgs = ce::getArgs(shapes[c].anchor);
                const VerifiedDomainTokens& verifiedDomainTokens = ensureVerifiedDomain(c);
                const std::vector<std::string> impliedHeads = expandImpliedAtoms(
                    seedHeads, anchorName, anchorArgs, configurations,
                    commutativePositions, symmetricRules, implicationRules, /*strictOnly=*/false,
                    &verifiedDomainTokens);
                for (const std::string& hPrime : impliedHeads) {
                    if (hPrime == shapes[c].head || hPrime == shapes[c].headTwin) continue;
                    const std::size_t hOpen = hPrime.find('[');
                    assert(hOpen != std::string::npos
                        && "dropSubsumedConjectures: implied head is a flat atom");
                    const auto bIt = buckets.find({ shapes[c].anchor, hPrime.substr(0, hOpen) });
                    if (bIt == buckets.end()) continue;
                    const PreparedSubsumptionShape& provedPrep = ensurePrepared(c);
                    auto [rIt, rIns] = anchorRenamings.emplace(shapes[c].anchor, DemandRenaming{});
                    if (rIns) rIt->second = buildAnchoredRenaming(provedPrep.anchorAtom, true);
                    const DemandAtom splitHPrime = splitDemandAtom(hPrime);
                    for (const std::size_t targetIdx : bIt->second) {
                        if (subsumer[targetIdx] != count) continue;
                        if (supplied.count(conjectures[targetIdx]) != 0) continue;
                        if (!demandsCoveredBy(c, targetIdx)) continue;
                        const PreparedSubsumptionShape& targetPrep = ensurePrepared(targetIdx);
                        if (preparedConjectureSubsumes(provedPrep, targetPrep, rIt->second,
                                anchorTypingFacts, /*useAllImplied=*/true,
                                /*forceImplied=*/true, &splitHPrime)) {
                            subsumer[targetIdx] = c;
                        }
                    }
                }
            }
        }

        for (std::size_t bi = 0; bi < bucketList.size(); ++bi) {
            const std::vector<std::size_t>& members = bucketList[bi];
            const std::size_t m = members.size();
            const std::vector<std::vector<char>>& bucketSub = sub[bi];

            const auto prefers = [&shapes, &members, &conjectures, &supplied](std::size_t a, std::size_t b) {
                const std::size_t ca = members[a];
                const std::size_t cb = members[b];
                if (shapes[ca].premises.size() != shapes[cb].premises.size())
                    return shapes[ca].premises.size() < shapes[cb].premises.size();
                const bool sa = supplied.count(conjectures[ca]) != 0;
                const bool sb = supplied.count(conjectures[cb]) != 0;
                if (sa != sb) return sa;
                if (shapes[ca].variables.size() != shapes[cb].variables.size())
                    return shapes[ca].variables.size() > shapes[cb].variables.size();
                return ca < cb;
            };
            const auto dominates = [&bucketSub, &prefers](std::size_t a, std::size_t b) {
                return bucketSub[a][b] != 0 && (bucketSub[b][a] == 0 || prefers(a, b));
            };

            // 0 = undecided, 1 = kept, 2 = dropped
            std::vector<int> state(m, 0);
            for (std::size_t i = 0; i < m; ++i) {
                if (supplied.count(conjectures[members[i]]) != 0) state[i] = 1;
                else if (subsumer[members[i]] != count) state[i] = 2;
            }

            while (true) {
                bool anyUndecided = false;
                bool anyNewlyKept = false;
                for (std::size_t i = 0; i < m; ++i) {
                    if (state[i] != 0) continue;
                    anyUndecided = true;
                    bool hasLiveDominator = false;
                    for (std::size_t j = 0; j < m; ++j) {
                        if (j != i && state[j] != 2 && dominates(j, i)) {
                            hasLiveDominator = true;
                            break;
                        }
                    }
                    if (!hasLiveDominator) {
                        state[i] = 1;
                        anyNewlyKept = true;
                    }
                }
                if (!anyUndecided) break;

                bool anyDropped = false;
                for (std::size_t i = 0; i < m; ++i) {
                    if (state[i] != 0) continue;
                    for (std::size_t j = 0; j < m; ++j) {
                        if (state[j] == 1 && dominates(j, i)) {
                            state[i] = 2;
                            subsumer[members[i]] = members[j];
                            anyDropped = true;
                            break;
                        }
                    }
                }

                if (!anyNewlyKept && !anyDropped) {
                    std::size_t best = m;
                    for (std::size_t i = 0; i < m; ++i) {
                        if (state[i] != 0) continue;
                        if (best == m || prefers(i, best)) best = i;
                    }
                    assert(best < m && "dropSubsumedConjectures: cycle guard found undecided member");
                    state[best] = 1;
                }
            }
        }

        std::vector<std::string> kept;
        kept.reserve(count);
        for (std::size_t c = 0; c < count; ++c) {
            if (subsumer[c] == count) {
                kept.push_back(conjectures[c]);
                continue;
            }
            assert(subsumer[subsumer[c]] == count && "dropSubsumedConjectures: a subsumer is kept");
            dropped.push_back(RedundantConjecture{ conjectures[c], "subsumed " + conjectures[subsumer[c]] });
        }
        std::cout << "Conjecture filter: subsumed " << dropped.size() << ", kept " << kept.size()
                  << ", seconds "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << "." << std::endl;
        return kept;
    }

    /// @brief Prune redundant domain-restricted operator-existence special shapes
    ///        within each canonical operator group.
    ///
    /// @details
    /// Parses survivors of the counterexample filter that match either main-batch
    /// operator-existence special shape: an anchor premise, one positive atomic
    /// unary domain premise per outer quantified variable (either all input slots
    /// for forward totality, or the sole output slot for single-input preimage
    /// existence), and an existential existence conclusion
    /// `!(>[...](...)!(op[...]))` binding the witness slot (and any free
    /// `(1)` parameter slots of `op`). Groups matching candidates by
    /// `(anchorName, anchorArity, opName, witnessHeadTemplate, fixedOpSlots)`.
    ///
    /// Within every group of size two or more, evaluates each domain predicate's
    /// unary extension on every counterexample fact file in `@p factFiles`.
    /// Candidates in `@p heldOut` (those the counterexample join could not read
    /// and thus left unjudged) are skipped completely so they are neither
    /// dropped nor allowed to subsume narrower candidates.
    /// Candidate `A` dominates candidate `B` when for every input slot `j` and
    /// every fact file `f`, `ext_f(B_j) <= ext_f(A_j)`, and either at least one
    /// `(j, f)` inclusion is strict (`|ext_f(A_j)| > |ext_f(B_j)|`) or all
    /// extensions match across all fact files and `A` strictly precedes `B` by:
    /// (1) smaller sum of domain-predicate arities, then (2) lexicographically
    /// smaller sequence of `(predName, slotPattern)` templates, then (3) raw
    /// conjecture text. Non-spared candidates dominated by another group member
    /// are dropped with reason `"domain-subsumed " + survivingSubsumer`; rows in
    /// `@p spared` are never dropped (but may subsume others).
    ///
    /// @param conjectures Counterexample-filter survivors in list order.
    /// @param factFiles Loaded counterexample fact tables, one vector of atom lines
    ///        per pass.
    /// @param heldOut Unjudged conjectures skipped by `ceReadJoinRule`, never
    ///        dropped and never acting as subsumers.
    /// @param spared Supplied and protected conjectures, never dropped.
    /// @param configurations The batch's compiled definitions.
    /// @param dropped Receives dropped rows and their `"domain-subsumed ..."`
    ///        reasons in list order; empty on entry.
    /// @return Kept conjectures in original list order.
    /// @invariant `@p dropped` is empty on entry and every dropped row's named
    ///            subsumer is kept (both asserted).
    /// @see dropSubsumedConjectures, Prover::runCeFilterOnly.
    std::vector<std::string> dropSubsumedDomainSpecialShapes(
        const std::vector<std::string>& conjectures,
        const std::vector<std::vector<std::string>>& factFiles,
        const std::unordered_set<std::string>& heldOut,
        const std::unordered_set<std::string>& spared,
        const ce::CoreExpressionMap& configurations,
        std::vector<RedundantConjecture>& dropped) {
        assert(dropped.empty() && "dropSubsumedDomainSpecialShapes: an empty result list");
        if (conjectures.empty() || factFiles.empty()) return conjectures;

        static const char* const kAnchorFactNames[8] = { "N", "i0", "s", "+", "*", "i1", "i2", "id" };

        struct DomainTemplate {
            std::string predName;
            int arity = 0;
            std::vector<std::pair<int, int>> fixedSlots; // (slotIdx, anchorPos)
            std::vector<int> varSlots;
            std::string canonicalKey;

            bool operator<(const DomainTemplate& other) const {
                if (canonicalKey != other.canonicalKey) return canonicalKey < other.canonicalKey;
                if (predName != other.predName) return predName < other.predName;
                if (arity != other.arity) return arity < other.arity;
                if (fixedSlots != other.fixedSlots) return fixedSlots < other.fixedSlots;
                return varSlots < other.varSlots;
            }
        };

        struct GroupKey {
            std::string anchorName;
            std::size_t anchorArity = 0;
            std::string opName;
            std::string witnessHeadTemplate;
            std::vector<std::pair<int, int>> fixedOpSlots;

            bool operator<(const GroupKey& other) const {
                if (anchorName != other.anchorName) return anchorName < other.anchorName;
                if (anchorArity != other.anchorArity) return anchorArity < other.anchorArity;
                if (opName != other.opName) return opName < other.opName;
                if (witnessHeadTemplate != other.witnessHeadTemplate)
                    return witnessHeadTemplate < other.witnessHeadTemplate;
                return fixedOpSlots < other.fixedOpSlots;
            }
        };

        struct ParsedSpecialShape {
            std::size_t index = 0;
            GroupKey group;
            std::vector<std::size_t> inputDomainIds; // ordered by op's inputIndices
            int aritySum = 0;
            std::vector<std::string> canonicalKeys;
        };

        const auto isPositiveSimpleAtom = [](const std::string& text) {
            return !text.empty() && text[0] == '(' && text.find('(', 1) == std::string::npos
                && text.rfind(')') + 1 == text.size();
        };
        const auto isNegatedSimpleAtom = [](const std::string& text) {
            return text.size() >= 3 && text[0] == '!' && text[1] == '(' && text.find('(', 2) == std::string::npos
                && text.rfind(')') + 1 == text.size();
        };

        std::map<DomainTemplate, std::size_t> templateToId;
        std::vector<DomainTemplate> templates;
        std::map<GroupKey, std::vector<ParsedSpecialShape>> groups;

        for (std::size_t c = 0; c < conjectures.size(); ++c) {
            if (heldOut.count(conjectures[c]) != 0) continue;
            std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
            const std::string head = ce::disintegrateImplication(conjectures[c], chain, configurations);
            if (chain.size() < 2) continue;

            const std::string& anchorAtom = std::get<0>(chain[0]);
            if (anchorAtom.rfind("(Anchor", 0) != 0) continue;
            const std::string anchorName = ce::extractExpression(anchorAtom);
            const std::vector<std::string> anchorArgs = ce::getArgs(anchorAtom);
            if (anchorArgs.empty() || anchorArgs.size() > 8) continue;

            std::unordered_map<std::string, int> anchorIndex;
            for (std::size_t pos = 0; pos < anchorArgs.size(); ++pos)
                anchorIndex.emplace(anchorArgs[pos], static_cast<int>(pos));

            if (head.rfind("!(>[", 0) != 0) continue;
            std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> exChain;
            const std::string innerHead = ce::disintegrateImplication(head.substr(1), exChain, configurations);
            if (exChain.empty() || !isNegatedSimpleAtom(innerHead)) continue;

            std::unordered_map<std::string, int> exVarIndex;
            int nextExIdx = 0;
            std::string witnessHeadTemplate;
            bool validExHead = true;
            for (std::size_t k = 0; k < exChain.size() && validExHead; ++k) {
                const std::string& exPrem = std::get<0>(exChain[k]);
                const std::vector<std::string>& exBinders = std::get<1>(exChain[k]);
                if (!isPositiveSimpleAtom(exPrem) || exBinders.empty()) {
                    validExHead = false;
                    break;
                }
                for (const std::string& bv : exBinders) {
                    if (bv.empty() || anchorIndex.count(bv) != 0 || exVarIndex.count(bv) != 0) {
                        validExHead = false;
                        break;
                    }
                    exVarIndex.emplace(bv, nextExIdx++);
                }
                if (!validExHead) break;
                const std::string exPred = ce::extractExpression(exPrem);
                const std::vector<std::string> exArgs = ce::getArgs(exPrem);
                if (k > 0) witnessHeadTemplate += ';';
                witnessHeadTemplate += exPred + "[";
                for (std::size_t i = 0; i < exArgs.size(); ++i) {
                    if (i > 0) witnessHeadTemplate += ',';
                    const auto aIt = anchorIndex.find(exArgs[i]);
                    if (aIt != anchorIndex.end()) {
                        witnessHeadTemplate += "@" + std::to_string(aIt->second);
                    } else {
                        const auto eIt = exVarIndex.find(exArgs[i]);
                        if (eIt == exVarIndex.end()) {
                            validExHead = false;
                            break;
                        }
                        witnessHeadTemplate += "$" + std::to_string(eIt->second);
                    }
                }
                witnessHeadTemplate += ']';
            }
            if (!validExHead) continue;

            const std::string opName = ce::extractExpressionFromNegation(innerHead);
            const auto opCfgIt = configurations.find(opName);
            if (opCfgIt == configurations.end()) continue;
            const ce::CoreExpressionConfig& opCfg = opCfgIt->second;
            const std::vector<std::string> opArgs = ce::getArgs(innerHead);
            if (static_cast<int>(opArgs.size()) != opCfg.arity) continue;
            if (opCfg.outputIndices.size() != 1) continue;

            const int outSlot = opCfg.outputIndices[0];
            assert(outSlot >= 0 && outSlot < opCfg.arity
                && "dropSubsumedDomainSpecialShapes: output slot within operator arity");
            const auto outWitnessIt = exVarIndex.find(opArgs[static_cast<std::size_t>(outSlot)]);
            const bool forwardWitness = (outWitnessIt != exVarIndex.end());
            std::unordered_map<std::string, int>::const_iterator inWitnessIt = exVarIndex.end();
            bool preimageWitness = false;
            if (!forwardWitness && opCfg.inputIndices.size() == 1) {
                const int soleInSlot = opCfg.inputIndices[0];
                assert(soleInSlot >= 0 && soleInSlot < opCfg.arity
                    && "dropSubsumedDomainSpecialShapes: input slot within operator arity");
                inWitnessIt = exVarIndex.find(opArgs[static_cast<std::size_t>(soleInSlot)]);
                preimageWitness = (inWitnessIt != exVarIndex.end());
            }
            if (!forwardWitness && !preimageWitness) continue;
            if (forwardWitness) {
                if (opCfg.inputIndices.size() != chain.size() - 1) continue;
                witnessHeadTemplate += "|out=$" + std::to_string(outWitnessIt->second);
            } else {
                if (chain.size() != 2) continue;
                witnessHeadTemplate += "|in=$" + std::to_string(inWitnessIt->second);
            }

            std::vector<bool> isInputSlot(static_cast<std::size_t>(opCfg.arity), false);
            for (const int inSlot : opCfg.inputIndices) {
                assert(inSlot >= 0 && inSlot < opCfg.arity
                    && "dropSubsumedDomainSpecialShapes: input slot within operator arity");
                isInputSlot[static_cast<std::size_t>(inSlot)] = true;
            }

            bool validOpArgs = true;
            std::vector<std::pair<int, int>> fixedOpSlots;
            for (int slot = 0; slot < opCfg.arity; ++slot) {
                if (slot == outSlot || isInputSlot[static_cast<std::size_t>(slot)]) continue;
                const std::string& slotArg = opArgs[static_cast<std::size_t>(slot)];
                const auto exIt = exVarIndex.find(slotArg);
                if (exIt != exVarIndex.end()) {
                    witnessHeadTemplate += "|p" + std::to_string(slot) + "=$" + std::to_string(exIt->second);
                    continue;
                }
                const auto aIt = anchorIndex.find(slotArg);
                if (aIt == anchorIndex.end()) {
                    validOpArgs = false;
                    break;
                }
                fixedOpSlots.emplace_back(slot, aIt->second);
            }
            if (!validOpArgs) continue;

            // Parse each domain premise after the anchor; require each to introduce
            // exactly one unique variable distinct from the anchor args and existential vars.
            bool validPremises = true;
            std::unordered_map<std::string, DomainTemplate> domainByVar;
            for (std::size_t p = 1; p < chain.size(); ++p) {
                const std::string& premise = std::get<0>(chain[p]);
                if (!isPositiveSimpleAtom(premise)) {
                    validPremises = false;
                    break;
                }
                DomainTemplate tpl;
                tpl.predName = ce::extractExpression(premise);
                const std::vector<std::string> args = ce::getArgs(premise);
                tpl.arity = static_cast<int>(args.size());
                if (tpl.arity <= 0) {
                    validPremises = false;
                    break;
                }
                std::string boundVar;
                std::string key = tpl.predName + "[";
                for (int slot = 0; slot < tpl.arity; ++slot) {
                    if (slot > 0) key += ',';
                    const std::string& arg = args[static_cast<std::size_t>(slot)];
                    const auto aIt = anchorIndex.find(arg);
                    if (aIt != anchorIndex.end()) {
                        tpl.fixedSlots.emplace_back(slot, aIt->second);
                        key += "@" + std::to_string(aIt->second);
                    } else {
                        if (exVarIndex.count(arg) != 0) {
                            validPremises = false;
                            break;
                        }
                        if (boundVar.empty()) boundVar = arg;
                        else if (boundVar != arg) {
                            validPremises = false;
                            break;
                        }
                        tpl.varSlots.push_back(slot);
                        key += "_";
                    }
                }
                if (!validPremises || boundVar.empty() || tpl.varSlots.empty()) {
                    validPremises = false;
                    break;
                }
                key += "]";
                tpl.canonicalKey = std::move(key);
                if (!domainByVar.emplace(boundVar, std::move(tpl)).second) {
                    validPremises = false;
                    break;
                }
            }
            if (!validPremises) continue;

            ParsedSpecialShape shape;
            shape.index = c;
            shape.group = GroupKey{
                anchorName, anchorArgs.size(), opName, std::move(witnessHeadTemplate), std::move(fixedOpSlots)
            };
            std::set<std::string> matchedVars;
            bool mappedInputs = true;
            const std::vector<int> outerSlots = forwardWitness
                ? opCfg.inputIndices
                : std::vector<int>{ outSlot };
            for (const int outerSlot : outerSlots) {
                const std::string& var = opArgs[static_cast<std::size_t>(outerSlot)];
                const auto domIt = domainByVar.find(var);
                if (domIt == domainByVar.end() || !matchedVars.insert(var).second) {
                    mappedInputs = false;
                    break;
                }
                const DomainTemplate& tpl = domIt->second;
                auto [tIt, inserted] = templateToId.emplace(tpl, templates.size());
                if (inserted) templates.push_back(tpl);
                shape.inputDomainIds.push_back(tIt->second);
                shape.aritySum += tpl.arity;
                shape.canonicalKeys.push_back(tpl.canonicalKey);
            }
            if (!mappedInputs) continue;
            groups[shape.group].push_back(std::move(shape));
        }

        bool anyMultiMemberGroup = false;
        for (const auto& [key, members] : groups) {
            (void)key;
            if (members.size() >= 2) {
                anyMultiMemberGroup = true;
                break;
            }
        }
        if (!anyMultiMemberGroup) return conjectures;

        const std::size_t nFiles = factFiles.size();
        const std::size_t nTemplates = templates.size();
        // Fast lookup index from predicate name to template indices, populated lazily.
        std::unordered_map<std::string, std::vector<std::size_t>> templatesByPred;
        for (const auto& [key, members] : groups) {
            (void)key;
            if (members.size() < 2) continue;
            for (const ParsedSpecialShape& s : members) {
                for (const std::size_t tid : s.inputDomainIds) {
                    auto& bucket = templatesByPred[templates[tid].predName];
                    if (std::find(bucket.begin(), bucket.end(), tid) == bucket.end())
                        bucket.push_back(tid);
                }
            }
        }

        std::vector<std::vector<std::vector<std::string>>> extensions(
            nTemplates, std::vector<std::vector<std::string>>(nFiles));

        for (std::size_t f = 0; f < nFiles; ++f) {
            // Determine anchor argument names for this fact file if present,
            // defaulting to GL's standard 8-slot `kAnchorFactNames` and
            // preferring an `i`-numeral anchor row over copy-letter rows.
            std::vector<std::string> factAnchorArgs(kAnchorFactNames, kAnchorFactNames + 8);
            bool foundAnyAnchor = false;
            for (const std::string& line : factFiles[f]) {
                if (line.rfind("(Anchor", 0) != 0 || !isPositiveSimpleAtom(line)) continue;
                const std::vector<std::string> parsedArgs = ce::getArgs(line);
                if (parsedArgs.empty()) continue;
                const bool isILetterAnchor = parsedArgs.size() >= 2
                    && !parsedArgs[1].empty() && parsedArgs[1][0] == 'i';
                if (!foundAnyAnchor || isILetterAnchor) {
                    const std::size_t copyCount = std::min(parsedArgs.size(), factAnchorArgs.size());
                    for (std::size_t pos = 0; pos < copyCount; ++pos)
                        factAnchorArgs[pos] = parsedArgs[pos];
                    foundAnyAnchor = true;
                    if (isILetterAnchor) break;
                }
            }

            for (const std::string& line : factFiles[f]) {
                if (line.empty() || line[0] == '!' || !isPositiveSimpleAtom(line)) continue;
                const std::string pred = ce::extractExpression(line);
                const auto bIt = templatesByPred.find(pred);
                if (bIt == templatesByPred.end()) continue;
                const std::vector<std::string> args = ce::getArgs(line);
                for (const std::size_t tid : bIt->second) {
                    const DomainTemplate& tpl = templates[tid];
                    if (static_cast<int>(args.size()) != tpl.arity) continue;
                    bool matches = true;
                    for (const auto& [slotIdx, anchorPos] : tpl.fixedSlots) {
                        if (anchorPos < 0 || static_cast<std::size_t>(anchorPos) >= factAnchorArgs.size()
                            || args[static_cast<std::size_t>(slotIdx)] != factAnchorArgs[static_cast<std::size_t>(anchorPos)]) {
                            matches = false;
                            break;
                        }
                    }
                    if (!matches) continue;
                    const std::string& value = args[static_cast<std::size_t>(tpl.varSlots[0])];
                    for (std::size_t vs = 1; vs < tpl.varSlots.size(); ++vs) {
                        if (args[static_cast<std::size_t>(tpl.varSlots[vs])] != value) {
                            matches = false;
                            break;
                        }
                    }
                    if (matches) extensions[tid][f].push_back(value);
                }
            }

            for (const auto& [pred, tids] : templatesByPred) {
                (void)pred;
                for (const std::size_t tid : tids) {
                    auto& vec = extensions[tid][f];
                    std::sort(vec.begin(), vec.end());
                    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
                }
            }
        }

        const std::size_t count = conjectures.size();
        std::vector<std::size_t> subsumer(count, count);

        for (const auto& [key, members] : groups) {
            (void)key;
            if (members.size() < 2) continue;

            const auto covers = [&](const ParsedSpecialShape& a, const ParsedSpecialShape& b) {
                if (a.inputDomainIds.size() != b.inputDomainIds.size()) return false;
                for (std::size_t j = 0; j < a.inputDomainIds.size(); ++j) {
                    const std::size_t tidA = a.inputDomainIds[j];
                    const std::size_t tidB = b.inputDomainIds[j];
                    if (tidA == tidB) continue;
                    for (std::size_t f = 0; f < nFiles; ++f) {
                        const auto& extA = extensions[tidA][f];
                        const auto& extB = extensions[tidB][f];
                        if (!std::includes(extA.begin(), extA.end(), extB.begin(), extB.end()))
                            return false;
                    }
                }
                return true;
            };
            const auto sameExt = [&](const ParsedSpecialShape& a, const ParsedSpecialShape& b) {
                for (std::size_t j = 0; j < a.inputDomainIds.size(); ++j) {
                    const std::size_t tidA = a.inputDomainIds[j];
                    const std::size_t tidB = b.inputDomainIds[j];
                    if (tidA == tidB) continue;
                    for (std::size_t f = 0; f < nFiles; ++f) {
                        if (extensions[tidA][f] != extensions[tidB][f]) return false;
                    }
                }
                return true;
            };
            const auto tieBreakLess = [&](const ParsedSpecialShape& a, const ParsedSpecialShape& b) {
                if (a.aritySum != b.aritySum) return a.aritySum < b.aritySum;
                if (a.canonicalKeys != b.canonicalKeys) return a.canonicalKeys < b.canonicalKeys;
                return conjectures[a.index] < conjectures[b.index];
            };
            const auto dominates = [&](const ParsedSpecialShape& a, const ParsedSpecialShape& b) {
                if (!covers(a, b)) return false;
                if (!sameExt(a, b)) return true;
                return tieBreakLess(a, b);
            };

            const std::size_t m = members.size();
            std::vector<bool> isDropped(m, false);
            for (std::size_t b = 0; b < m; ++b) {
                if (spared.count(conjectures[members[b].index]) != 0) continue;
                for (std::size_t a = 0; a < m; ++a) {
                    if (a == b) continue;
                    if (dominates(members[a], members[b])) {
                        isDropped[b] = true;
                        break;
                    }
                }
            }
            for (std::size_t b = 0; b < m; ++b) {
                if (!isDropped[b]) continue;
                std::size_t bestSubsumer = count;
                for (std::size_t a = 0; a < m; ++a) {
                    if (isDropped[a]) continue;
                    if (dominates(members[a], members[b])) {
                        bestSubsumer = members[a].index;
                        break;
                    }
                }
                assert(bestSubsumer != count
                    && "dropSubsumedDomainSpecialShapes: every dropped row has a surviving subsumer");
                subsumer[members[b].index] = bestSubsumer;
            }
        }

        std::vector<std::string> kept;
        kept.reserve(count);
        for (std::size_t c = 0; c < count; ++c) {
            if (subsumer[c] == count) {
                kept.push_back(conjectures[c]);
                continue;
            }
            assert(subsumer[subsumer[c]] == count
                && "dropSubsumedDomainSpecialShapes: a subsumer is kept");
            dropped.push_back(RedundantConjecture{
                conjectures[c], "domain-subsumed " + conjectures[subsumer[c]]
            });
        }
        return kept;
    }

    // =================================================================
    // The conjecture filter's test that every premise is needed
    // =================================================================

    /// @brief A chain of atoms without one of its premises, written as a
    /// conjecture.
    ///
    /// @details The chain's anchor, its other premises in their order and
    /// its conclusion, written by `ImplicationBuilder::
    /// reconstructImplicationFullBind` with the anchor as the first link: every
    /// name is bound at its first occurrence, the spelling of `conjectures.txt`
    /// (D-987).
    /// @param shape The conjecture as a chain of atoms.
    /// @param premise The position of the premise to leave out.
    /// @return The reduced conjecture.
    /// @invariant @p premise is a premise of @p shape, and every variable of
    ///            the conclusion is held by a remaining premise (both
    ///            asserted).
    /// @see dropUnneededPremiseConjectures.
    std::string conjectureWithoutPremise(const AtomChainConjecture& shape, std::size_t premise) {
        assert(premise < shape.premises.size() && "conjectureWithoutPremise: a premise of the chain");
        std::vector<std::string> chain;
        chain.reserve(shape.premises.size());
        chain.push_back(shape.anchor);
        for (std::size_t p = 0; p < shape.premises.size(); ++p)
            if (p != premise) chain.push_back(shape.premises[p]);
        const std::set<std::string> variables(shape.variables.begin(), shape.variables.end());
        for (const std::string& argument : ce::getArgs(shape.head)) {
            if (variables.count(argument) == 0) continue;
            bool held = false;
            for (std::size_t link = 1; link < chain.size() && !held; ++link) {
                const std::vector<std::string> arguments = ce::getArgs(chain[link]);
                held = std::find(arguments.begin(), arguments.end(), argument) != arguments.end();
            }
            assert(held && "conjectureWithoutPremise: every variable of the conclusion stays bound");
        }
        return ImplicationBuilder::reconstructImplicationFullBind(chain, shape.head);
    }

    /// @brief Return the slot-0 anchor argument when it is the unique `P(1)`
    ///        domain set slot.
    ///
    /// @details Scans every slot of @p anchor in its compiled configuration
    /// (`configurations`) looking for definition set `"P(1)"`. Returns
    /// `arguments[0]` iff slot `0` has definition set `"P(1)"` and no later
    /// slot `k > 0` has `"P(1)"`, matching `ceParseJoinAtom`'s hardcoded
    /// `kAnchorFactNames[0] == "N"` convention. Returns `""` when slot `0` is
    /// not `"P(1)"` or when multiple slots have `"P(1)"`.
    ///
    /// @param anchor The anchor atom as a conjecture states it, e.g.
    ///        `(AnchorFTA[1,2,3,4,5,6,7,8])`.
    /// @param configurations The batch's compiled expression configurations.
    /// @return `arguments[0]` when slot `0` is the unique `"P(1)"` slot, or
    ///         `""` otherwise.
    /// @invariant @p anchor starts with `"(Anchor"`, exists in @p configurations,
    ///            has at least one argument, and defines a definition set for
    ///            every slot (all asserted).
    /// @see anchorNumberValues, dropUnneededPremiseConjectures.
    std::string anchorDomainSet(const std::string& anchor,
        const ce::CoreExpressionMap& configurations) {
        assert(anchor.rfind("(Anchor", 0) == 0 && "anchorDomainSet: an anchor expression");
        const auto config = configurations.find(ce::extractExpression(anchor));
        assert(config != configurations.end() && "anchorDomainSet: a configured anchor");
        const std::vector<std::string> arguments = ce::getArgs(anchor);
        assert(!arguments.empty() && "anchorDomainSet: anchor has at least one argument");
        bool slot0IsDomainSet = false;
        bool otherIsDomainSet = false;
        for (std::size_t k = 0; k < arguments.size(); ++k) {
            const auto set = config->second.definitionSets.find(std::to_string(k + 1));
            assert(set != config->second.definitionSets.end()
                && "anchorDomainSet: every anchor slot has a definition set");
            if (set->second.first == "P(1)") {
                if (k == 0) slot0IsDomainSet = true;
                else otherIsDomainSet = true;
            }
        }
        return (slot0IsDomainSet && !otherIsDomainSet) ? arguments[0] : "";
    }

    /// @brief Write a chain of atoms with one premise replaced by ambient
    ///        domain-typing atoms.
    ///
    /// @details Builds the chain starting with @p shape.anchor, followed by
    /// every premise of @p shape.premises except @p premise in their original
    /// order, followed by @p domainReplacements in order, then formats the
    /// implication with `ImplicationBuilder::reconstructImplicationFullBind`
    /// so every variable is bound at its first occurrence.
    ///
    /// @param shape The conjecture as a chain of atoms
    ///        (`readAtomChainConjecture`).
    /// @param premise The zero-based index of the premise to replace.
    /// @param domainReplacements One or more ambient typing atoms (such as
    ///        `(in[9,1])` or `(subset[9,1])`) to append after the remaining
    ///        premises.
    /// @return The rewritten conjecture text.
    /// @invariant @p premise lies within @p shape.premises,
    ///            @p domainReplacements is non-empty, no replacement atom is
    ///            empty or identical to @p shape.head, and every quantified
    ///            variable of @p shape.head is held by a premise of the
    ///            resulting chain (all asserted).
    /// @see conjectureWithoutPremise, dropUnneededPremiseConjectures,
    ///      ImplicationBuilder::reconstructImplicationFullBind.
    std::string conjectureWithDomainReplacement(const AtomChainConjecture& shape,
        std::size_t premise, const std::vector<std::string>& domainReplacements) {
        assert(premise < shape.premises.size()
            && "conjectureWithDomainReplacement: a premise of the chain");
        assert(!domainReplacements.empty()
            && "conjectureWithDomainReplacement: non-empty domain replacements");
        std::vector<std::string> chain;
        chain.reserve(shape.premises.size() + domainReplacements.size());
        chain.push_back(shape.anchor);
        for (std::size_t p = 0; p < shape.premises.size(); ++p)
            if (p != premise) chain.push_back(shape.premises[p]);
        for (const std::string& replacement : domainReplacements) {
            assert(!replacement.empty()
                && "conjectureWithDomainReplacement: empty replacement atom");
            assert(replacement != shape.head
                && "conjectureWithDomainReplacement: replacement must not equal conclusion");
            chain.push_back(replacement);
        }
        const std::set<std::string> variables(shape.variables.begin(), shape.variables.end());
        for (const std::string& argument : ce::getArgs(shape.head)) {
            if (variables.count(argument) == 0) continue;
            bool held = false;
            for (std::size_t link = 1; link < chain.size() && !held; ++link) {
                const std::vector<std::string> arguments = ce::getArgs(chain[link]);
                held = std::find(arguments.begin(), arguments.end(), argument) != arguments.end();
            }
            assert(held
                && "conjectureWithDomainReplacement: every variable of the conclusion stays bound");
        }
        return ImplicationBuilder::reconstructImplicationFullBind(chain, shape.head);
    }

    /// @brief Determine whether a premise atom serves as an irreplaceable required
    ///        domain premise for another positive premise in the same chain.
    ///
    /// @details Scans every rule in @p requiredPremises whose `requires` matches
    /// the positive expression name at @p index. Whenever another positive premise
    /// `q != index` carries `rule.premise` and agrees with `index` on all
    /// configured 1-based `(pSlot, rSlot)` pairs, verifies whether a distinct
    /// third positive premise `r != index && r != q` already supplies the same
    /// `rule.requires` domain; if not, `index` cannot be dropped without
    /// stripping the required domain guard of `q`.
    /// @param premises Premise strings of the atom chain after the anchor.
    /// @param premiseArguments Extracted argument vectors aligned with @p premises.
    /// @param index Zero-based index of the candidate premise in @p premises.
    /// @param requiredPremises Configured required-domain-premise rules.
    /// @return `true` if dropping @p index would leave a required-premise pair
    ///         unsatisfied; `false` otherwise.
    /// @invariant @p index lies within @p premises, @p premiseArguments
    ///            matches @p premises in length, and every string in @p premises
    ///            is non-empty (all asserted).
    /// @see dropUnneededPremiseConjectures, RequiredPremiseRule.
    bool isRequiredDomainPremise(const std::vector<std::string>& premises,
        const std::vector<std::vector<std::string>>& premiseArguments,
        std::size_t index, const std::vector<RequiredPremiseRule>& requiredPremises) {
        assert(index < premises.size() && "isRequiredDomainPremise: premise index in bounds");
        assert(premiseArguments.size() == premises.size()
            && "isRequiredDomainPremise: extracted argument table aligned with premises");
        for (const std::string& premise : premises) {
            assert(!premise.empty() && "isRequiredDomainPremise: empty premise atom");
        }
        if (requiredPremises.empty() || premises[index][0] == '!') return false;
        const std::string reqName = ce::extractExpression(premises[index]);
        auto matchesSlots = [&](std::size_t pIdx, std::size_t rIdx, const RequiredPremiseRule& rule) -> bool {
            assert(!rule.sharedSlots.empty() && "isRequiredDomainPremise: sharedSlots non-empty");
            for (const auto& [pSlot, rSlot] : rule.sharedSlots) {
                assert(pSlot >= 1 && static_cast<std::size_t>(pSlot) <= premiseArguments[pIdx].size()
                    && "isRequiredDomainPremise: premise slot within atom arity");
                assert(rSlot >= 1 && static_cast<std::size_t>(rSlot) <= premiseArguments[rIdx].size()
                    && "isRequiredDomainPremise: requires slot within atom arity");
                if (premiseArguments[pIdx][static_cast<std::size_t>(pSlot - 1)]
                    != premiseArguments[rIdx][static_cast<std::size_t>(rSlot - 1)]) {
                    return false;
                }
            }
            return true;
        };
        for (const RequiredPremiseRule& rule : requiredPremises) {
            if (rule.requires != reqName) continue;
            for (std::size_t q = 0; q < premises.size(); ++q) {
                if (q == index || premises[q][0] == '!') continue;
                if (ce::extractExpression(premises[q]) != rule.premise) continue;
                if (!matchesSlots(q, index, rule)) continue;
                bool hasBackup = false;
                for (std::size_t r = 0; r < premises.size() && !hasBackup; ++r) {
                    if (r == index || r == q || premises[r][0] == '!') continue;
                    if (ce::extractExpression(premises[r]) == rule.requires && matchesSlots(q, r, rule)) {
                        hasBackup = true;
                    }
                }
                if (!hasBackup) return true;
            }
        }
        return false;
    }

    /// @brief Scan loaded counterexample fact files for ambient `N` domain-typing
    ///        coverage and explicit non-domain witnesses.
    ///
    /// @details Inspects every `in` and `subset` atom (asserting arity 2) whose
    /// second argument is `"N"` (matching `ceParseJoinAtom`'s slot-0
    /// `kAnchorFactNames[0]`) across all tables in @p factFiles. Returns all
    /// `false` if @p factFiles is empty; otherwise sets `everyFileHasIn` /
    /// `everyFileHasSubset` iff every file contains at least one matching
    /// positive row, and sets `anyFileHasNonDomainIn` /
    /// `anyFileHasNonDomainSubset` iff at least one file contains a matching
    /// negative row.
    /// @param factFiles Loaded counterexample fact tables, one vector of atom lines
    ///        per pass.
    /// @return The aggregated `FactFileDomainCoverage` flags.
    /// @invariant Pure; asserts every `in` and `subset` atom encountered has arity 2.
    /// @see FactFileDomainCoverage, dropUnneededPremiseConjectures.
    FactFileDomainCoverage factFileDomainCoverage(
        const std::vector<std::vector<std::string>>& factFiles) {
        FactFileDomainCoverage coverage;
        if (factFiles.empty()) return coverage;
        coverage.everyFileHasIn = true;
        coverage.everyFileHasSubset = true;
        for (const std::vector<std::string>& facts : factFiles) {
            bool fileHasIn = false;
            bool fileHasSubset = false;
            for (const std::string& line : facts) {
                if (line.empty()) continue;
                const bool negated = (line[0] == '!');
                const std::string pred = ce::extractExpression(line);
                if (pred == "in") {
                    const std::vector<std::string> args = ce::getArgs(line);
                    assert(args.size() == 2 && "factFileDomainCoverage: in fact must have arity 2");
                    if (args[1] == "N") {
                        if (negated) coverage.anyFileHasNonDomainIn = true;
                        else fileHasIn = true;
                    }
                } else if (pred == "subset") {
                    const std::vector<std::string> args = ce::getArgs(line);
                    assert(args.size() == 2 && "factFileDomainCoverage: subset fact must have arity 2");
                    if (args[1] == "N") {
                        if (negated) coverage.anyFileHasNonDomainSubset = true;
                        else fileHasSubset = true;
                    }
                }
            }
            if (!fileHasIn) coverage.everyFileHasIn = false;
            if (!fileHasSubset) coverage.everyFileHasSubset = false;
        }
        return coverage;
    }

    /// @brief Do all loaded counterexample fact files contain a witness of an empty set?
    ///
    /// @details Scans every table in @p factFiles for at least one set token `E`
    /// satisfying: (1) `E` appears in at least one negative membership row
    /// `!(in[..., E])`, (2) `E` appears in zero positive membership rows
    /// `(in[..., E])`, and (3) whenever positive `(subset[...])` facts appear
    /// in that table, the reflexive fact `(subset[E, E])` is also present so
    /// set-inclusion chains can instantiate `E` on every subset slot. Returns
    /// `false` if @p factFiles is empty or any file lacks such a complete empty-set
    /// witness (`D-1129`).
    ///
    /// @param factFiles Loaded counterexample fact tables, one vector of atom lines
    ///        per pass.
    /// @return `true` iff every file in @p factFiles holds a complete empty-set witness.
    /// @invariant Pure; asserts every `in` and `subset` atom encountered has arity 2.
    /// @see dropUnneededPremiseConjectures.
    bool factFilesHaveEmptySetWitness(const std::vector<std::vector<std::string>>& factFiles) {
        if (factFiles.empty()) return false;
        for (const std::vector<std::string>& facts : factFiles) {
            std::unordered_set<std::string> hasPositiveIn;
            std::unordered_set<std::string> hasNegativeIn;
            std::unordered_set<std::string> subsetTargets;
            std::unordered_map<std::string, std::unordered_set<std::string>> subsetsByLeft;
            bool hasPositiveSubset = false;
            for (const std::string& line : facts) {
                if (line.empty()) continue;
                const bool negated = (line[0] == '!');
                const std::string pred = ce::extractExpression(line);
                if (pred == "in") {
                    const std::vector<std::string> args = ce::getArgs(line);
                    assert(args.size() == 2 && "factFilesHaveEmptySetWitness: in fact must have arity 2");
                    if (negated) hasNegativeIn.insert(args[1]);
                    else hasPositiveIn.insert(args[1]);
                } else if (!negated && pred == "subset") {
                    const std::vector<std::string> args = ce::getArgs(line);
                    assert(args.size() == 2 && "factFilesHaveEmptySetWitness: subset fact must have arity 2");
                    hasPositiveSubset = true;
                    subsetTargets.insert(args[1]);
                    subsetsByLeft[args[0]].insert(args[1]);
                }
            }
            bool fileHasEmpty = false;
            for (const std::string& candidate : hasNegativeIn) {
                if (hasPositiveIn.count(candidate) != 0) continue;
                if (!hasPositiveSubset) {
                    fileHasEmpty = true;
                    break;
                }
                const auto it = subsetsByLeft.find(candidate);
                if (it == subsetsByLeft.end() || it->second.count(candidate) == 0) continue;
                const bool coversAllTargets = std::all_of(
                    subsetTargets.begin(), subsetTargets.end(),
                    [&](const std::string& target) { return it->second.count(target) != 0; });
                if (coversAllTargets) {
                    fileHasEmpty = true;
                    break;
                }
            }
            if (!fileHasEmpty) return false;
        }
        return true;
    }

    /// @brief The conjecture filter's test that every premise is needed:
    /// drop every conjecture with a premise the facts do not need.
    ///
    /// @details Runs in two stages on non-spared atom chains
    /// (`readAtomChainConjecture`). Stage 1 (`D-987`, `D-1129`) removes each
    /// eligible premise `Pi` outright (`conjectureWithoutPremise`) when every
    /// conclusion variable stays held by a remaining premise, and drops the
    /// conjecture when `judgeByFactJoin` read the reduced conjecture in every
    /// file, refuted it in none, and fired at least once in total. Stage 2
    /// (`D-1247`) runs on Stage 1 survivors
    /// when `factFiles` is non-empty, `anchorDomainSet` confirms slot `0` is
    /// the unique `P(1)` domain set slot (matching `ceParseJoinAtom`'s
    /// `kAnchorFactNames[0] == "N"`), and at least one typing kind is allowed
    /// (`in` configured with `everyFileHasIn && anyFileHasNonDomainIn`, or
    /// `subset` configured with `factFilesHaveEmptySetWitness &&
    /// everyFileHasSubset && anyFileHasNonDomainSubset`). Like Stage 1,
    /// Stage 2 requires every conclusion variable to stay held by a remaining
    /// premise before replacement (`headBound == true`). It infers each
    /// quantified variable's definition set from non-equality and anchor-slot
    /// atoms, propagates types across polymorphic `=` edges to fixpoint
    /// (asserting I-29 consistency), and falls back to `"="` slot `1` only for
    /// equality-only components. For each eligible premise `Pi`, Stage 2
    /// replaces every quantified variable `v` of `Pi` appearing in remaining
    /// premises or the conclusion with its allowed ambient domain-typing atom
    /// (`(in[v, anchorSet])` for `(1)`, `(subset[v, anchorSet])` for `P(1)`)
    /// not already present among remaining premises, skipping when any
    /// replacement equals the conclusion (tautology guard), when no atom is
    /// added, or when premise count would exceed `min(CeJoinRule::kMaxPremises, ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS - 2)`.
    /// Stage 2 drops the conjecture when `judgeByFactJoin` read the rewritten
    /// conjecture in every file, refuted it in none, and fired at least once
    /// in total. Both stages skip
    /// anchor-domain `in[x, anchorSet]`, bound-set `in[x, S]` without a
    /// complete empty-set witness, anchor-domain `subset[A, anchorSet]`, and
    /// irreplaceable `required_premises` (`isRequiredDomainPremise`).
    /// @param join The batch's fact join, not active.
    /// @param factFiles The lines of every fact file, in pass order.
    /// @param conjectures The survivors to judge, in list order (raw MPL).
    /// @param spared The supplied and protected conjectures, never judged.
    /// @param configurations The batch's compiled definitions.
    /// @param dropped Receives the dropped conjectures with their reasons, in
    ///        list order; empty on entry.
    /// @param requiredPremises Configured required-domain-premise rules; a
    ///        positive `requires` premise paired with a partial `premise`
    ///        on matching shared slots is never tested for removal.
    /// @return The kept conjectures, in list order.
    /// @invariant @p dropped is empty on entry (asserted); the join is not
    ///            active on return.
    /// @see anchorDomainSet, conjectureWithDomainReplacement,
    ///      factFileDomainCoverage, factFilesHaveEmptySetWitness,
    ///      judgeByFactJoin, conjectureWithoutPremise,
    ///      Prover::runUnneededPremiseTest.
    std::vector<std::string> dropUnneededPremiseConjectures(CeFactJoin& join,
        const std::vector<std::vector<std::string>>& factFiles,
        const std::vector<std::string>& conjectures, const std::unordered_set<std::string>& spared,
        const ce::CoreExpressionMap& configurations, std::vector<RedundantConjecture>& dropped,
        const std::vector<RequiredPremiseRule>& requiredPremises) {
        assert(dropped.empty() && "dropUnneededPremiseConjectures: an empty result list");
        const auto started = std::chrono::steady_clock::now();
        const bool hasEmptySetWitness = factFilesHaveEmptySetWitness(factFiles);
        const std::size_t count = conjectures.size();
        std::vector<AtomChainConjecture> shapes(count);
        // The reduced conjectures to judge, and per reduced conjecture its
        // conjecture and the position of the premise it leaves out.
        std::vector<std::string> reduced;
        std::vector<std::pair<std::size_t, std::size_t>> tested;
        for (std::size_t c = 0; c < count; ++c) {
            if (spared.count(conjectures[c]) != 0) continue;
            if (!readAtomChainConjecture(conjectures[c], configurations, {}, shapes[c])) continue;
            const AtomChainConjecture& shape = shapes[c];
            const std::set<std::string> variables(shape.variables.begin(), shape.variables.end());
            std::vector<std::vector<std::string>> premiseArguments;
            premiseArguments.reserve(shape.premises.size());
            for (const std::string& premise : shape.premises) premiseArguments.push_back(ce::getArgs(premise));
            std::vector<std::string> headVariables;
            for (const std::string& argument : ce::getArgs(shape.head))
                if (variables.count(argument) != 0) headVariables.push_back(argument);
            for (std::size_t p = 0; p < shape.premises.size(); ++p) {
                // Anchor-domain typing `in[x, anchorSet]`: facts name numbers
                // only and cannot show typing in `N` is needed. Bound-set
                // `in[x, S]` is tested only when every fact file carries a
                // complete empty-set witness (D-1129).
                const std::string& premise = shape.premises[p];
                if (premise[0] != '!' && ce::extractExpression(premise) == "in") {
                    assert(premiseArguments[p].size() == 2
                        && "dropUnneededPremiseConjectures: in must have arity 2");
                    if (!hasEmptySetWitness || variables.count(premiseArguments[p][1]) == 0) continue;
                }
                // A set-typing premise `subset[A, anchorSet]` (e.g. `subset[A, N]`):
                // the incubator's finite sets are all subsets of the anchor's domain,
                // so the facts cannot witness a non-subset to show the premise is needed.
                if (premise[0] != '!' && ce::extractExpression(premise) == "subset") {
                    assert(premiseArguments[p].size() == 2
                        && "dropUnneededPremiseConjectures: subset must have arity 2");
                    if (variables.count(premiseArguments[p][1]) == 0) continue;
                }
                if (isRequiredDomainPremise(shape.premises, premiseArguments, p, requiredPremises)) continue;
                // Without the premise a variable of the conclusion would be
                // held by no premise.
                bool headBound = true;
                for (const std::string& variable : headVariables) {
                    bool held = false;
                    for (std::size_t q = 0; q < shape.premises.size() && !held; ++q)
                        held = q != p && std::find(premiseArguments[q].begin(), premiseArguments[q].end(),
                                             variable) != premiseArguments[q].end();
                    if (!held) {
                        headBound = false;
                        break;
                    }
                }
                if (!headBound) continue;
                reduced.push_back(conjectureWithoutPremise(shape, p));
                tested.emplace_back(c, p);
            }
        }

        const std::vector<CeFactJoinTally> tallies = judgeByFactJoin(join, factFiles, reduced, /*skipDecided=*/true);
        assert(tallies.size() == reduced.size() && "dropUnneededPremiseConjectures: one tally per reduced conjecture");
        // Per conjecture, the position of its first unneeded premise; `none`
        // for a conjecture whose every tested premise is needed.
        constexpr std::size_t none = static_cast<std::size_t>(-1);
        std::vector<std::size_t> unneeded(count, none);
        std::vector<char> unneededDomainTyped(count, 0);
        for (std::size_t k = 0; k < tested.size(); ++k) {
            const CeFactJoinTally& tally = tallies[k];
            const bool readEverywhere = tally.passesRead == static_cast<int32_t>(factFiles.size());
            if (!readEverywhere || tally.refuted || tally.firings <= 0) continue;
            const std::size_t c = tested[k].first;
            if (unneeded[c] == none) unneeded[c] = tested[k].second;
        }

        // Stage 2: for Stage 1 survivors, replace a candidate premise whose
        // removal keeps every conclusion variable bound (`headBound == true`)
        // with ambient domain-typing atoms (`in[v, anchorSet]` /
        // `subset[v, anchorSet]`) for quantified variables appearing in
        // remaining premises or the head. `everyFileHas*` prevents vacuity on
        // files lacking ambient `"N"` rows, while `anyFileHasNonDomain*`
        // restricts Stage 2 to batches with explicit non-domain witnesses.
        const bool hasIn = configurations.count("in") != 0;
        const bool hasSubset = configurations.count("subset") != 0;
        const FactFileDomainCoverage coverage = factFileDomainCoverage(factFiles);
        const bool allowIn = hasIn && coverage.everyFileHasIn && coverage.anyFileHasNonDomainIn;
        const bool allowSubset = hasSubset && hasEmptySetWitness
            && coverage.everyFileHasSubset && coverage.anyFileHasNonDomainSubset;
        if (!factFiles.empty() && (allowIn || allowSubset)) {
            std::vector<std::string> reducedDomain;
            std::vector<std::pair<std::size_t, std::size_t>> testedDomain;
            for (std::size_t c = 0; c < count; ++c) {
                if (unneeded[c] != none || spared.count(conjectures[c]) != 0 || shapes[c].anchor.empty())
                    continue;
                const AtomChainConjecture& shape = shapes[c];
                const std::string anchorSet = anchorDomainSet(shape.anchor, configurations);
                if (anchorSet.empty()) continue;
                const std::set<std::string> variables(shape.variables.begin(), shape.variables.end());
                std::vector<std::vector<std::string>> premiseArguments;
                premiseArguments.reserve(shape.premises.size());
                for (const std::string& premise : shape.premises)
                    premiseArguments.push_back(ce::getArgs(premise));
                const std::vector<std::string> headArgs = ce::getArgs(shape.head);
                std::vector<std::string> headVariables;
                std::unordered_set<std::string> headVarSet;
                for (const std::string& argument : headArgs) {
                    if (variables.count(argument) != 0) {
                        headVariables.push_back(argument);
                        headVarSet.insert(argument);
                    }
                }
                const std::unordered_map<std::string, std::string> varDefSets =
                    inferAtomChainVarDefSets(shape.anchor, shape.premises, premiseArguments,
                        shape.head, headArgs, variables, shape.variables, configurations);

                for (std::size_t p = 0; p < shape.premises.size(); ++p) {
                    const std::string& premise = shape.premises[p];
                    if (premise[0] != '!' && ce::extractExpression(premise) == "in") {
                        assert(premiseArguments[p].size() == 2
                            && "dropUnneededPremiseConjectures: in must have arity 2");
                        if (!hasEmptySetWitness || variables.count(premiseArguments[p][1]) == 0) continue;
                    }
                    if (premise[0] != '!' && ce::extractExpression(premise) == "subset") {
                        assert(premiseArguments[p].size() == 2
                            && "dropUnneededPremiseConjectures: subset must have arity 2");
                        if (variables.count(premiseArguments[p][1]) == 0) continue;
                    }
                    if (isRequiredDomainPremise(shape.premises, premiseArguments, p, requiredPremises))
                        continue;

                    std::unordered_set<std::string> restVars;
                    std::unordered_set<std::string> existingPremises;
                    for (std::size_t q = 0; q < shape.premises.size(); ++q) {
                        if (q == p) continue;
                        existingPremises.insert(shape.premises[q]);
                        for (const std::string& arg : premiseArguments[q])
                            if (variables.count(arg) != 0) restVars.insert(arg);
                    }
                    bool headBound = true;
                    for (const std::string& variable : headVariables) {
                        if (restVars.count(variable) == 0) {
                            headBound = false;
                            break;
                        }
                    }
                    if (!headBound) continue;

                    std::unordered_set<std::string> seen;
                    std::vector<std::string> domainReplacements;
                    bool tautology = false;
                    for (const std::string& v : premiseArguments[p]) {
                        if (variables.count(v) == 0) continue;
                        if (restVars.count(v) == 0 && headVarSet.count(v) == 0) continue;
                        if (!seen.insert(v).second) continue;
                        const auto vtIt = varDefSets.find(v);
                        assert(vtIt != varDefSets.end()
                            && "dropUnneededPremiseConjectures: every quantified variable has a definition set");
                        std::string typingAtom;
                        if (vtIt->second == "(1)" && allowIn) {
                            typingAtom = "(in[" + v + "," + anchorSet + "])";
                        } else if (vtIt->second == "P(1)" && allowSubset) {
                            typingAtom = "(subset[" + v + "," + anchorSet + "])";
                        } else {
                            continue;
                        }
                        if (typingAtom == shape.head) {
                            tautology = true;
                            break;
                        }
                        if (existingPremises.insert(typingAtom).second)
                            domainReplacements.push_back(std::move(typingAtom));
                    }
                    if (tautology || domainReplacements.empty()) continue;
                    // Rebuilding the chain passes `[anchor, premises...]` plus `head` to
                    // `reconstructImplicationFullBind`, which asserts `chainCount <= MAX_RULE_CHAIN_ELEMENTS`.
                    const std::size_t kMaxRewrittenPremises = std::min<std::size_t>(
                        static_cast<std::size_t>(CeJoinRule::kMaxPremises),
                        static_cast<std::size_t>(ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS - 2));
                    if ((shape.premises.size() - 1 + domainReplacements.size()) > kMaxRewrittenPremises) {
                        continue;
                    }
                    reducedDomain.push_back(
                        conjectureWithDomainReplacement(shape, p, domainReplacements));
                    testedDomain.emplace_back(c, p);
                }
            }

            if (!reducedDomain.empty()) {
                const std::vector<CeFactJoinTally> tallies2 =
                    judgeByFactJoin(join, factFiles, reducedDomain, /*skipDecided=*/true);
                assert(tallies2.size() == reducedDomain.size()
                    && "dropUnneededPremiseConjectures: one tally per domain-typed conjecture");
                for (std::size_t k = 0; k < testedDomain.size(); ++k) {
                    const CeFactJoinTally& tally = tallies2[k];
                    const bool readEverywhere =
                        tally.passesRead == static_cast<int32_t>(factFiles.size());
                    if (!readEverywhere || tally.refuted || tally.firings <= 0) continue;
                    const std::size_t c = testedDomain[k].first;
                    if (unneeded[c] == none) {
                        unneeded[c] = testedDomain[k].second;
                        unneededDomainTyped[c] = 1;
                    }
                }
            }
        }

        std::vector<std::string> kept;
        kept.reserve(count);
        std::size_t domainTypedDrops = 0;
        for (std::size_t c = 0; c < count; ++c) {
            if (unneeded[c] == none) {
                kept.push_back(conjectures[c]);
                continue;
            }
            if (unneededDomainTyped[c] != 0) {
                ++domainTypedDrops;
                dropped.push_back(RedundantConjecture{ conjectures[c],
                    "unneeded premise (domain-typed) " + shapes[c].premises[unneeded[c]] });
            } else {
                dropped.push_back(RedundantConjecture{ conjectures[c],
                    "unneeded premise " + shapes[c].premises[unneeded[c]] });
            }
        }
        std::cout << "Conjecture filter: unneeded premise " << dropped.size()
                  << " (domain-typed " << domainTypedDrops << "), kept " << kept.size()
                  << ", seconds "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << "." << std::endl;
        return kept;
    }

    // =================================================================
    // Phase 2 — Greedy Elimination with multi-pass
    // =================================================================

    /// @brief Phase 2 — greedy multi-pass redundancy elimination.
    ///
    /// @details
    /// A theorem that files input-slot admission demands
    /// (`theoremDemands`) gets one demand graph per demand beside its head
    /// graph: the demand is derivable through every other theorem whose
    /// demand covers it (`demandCovers`), so a theorem whose demand no other
    /// theorem files stays, and a theorem whose demands survivors file is an
    /// ordinary candidate (D-716, replacing D-689's
    /// keep-every-source rule).
    /// Orders candidates by ascending usage count, then theorem text. Each
    /// candidate is tentatively unavailable as an initial theorem seed; the
    /// indexed derivability oracle then checks the head and demand graphs of
    /// every removed theorem, the candidate's included: a node's graph holds
    /// no derivation through its own theorem (Phase 1 leaves that rule out),
    /// and a node whose theorem survives derives its head through that
    /// theorem. A candidate is removed only if every checked graph remains
    /// derivable. Passes repeat until no further candidate is removed.
    ///
    /// Output is the surviving expanded theorem texts in lexicographic order.
    /// The removed theorems are appended here to
    /// `compressed_out_theorems.txt` in the batch's theorems folder
    /// (`theoremsFolder`); `run_modes::fullRun`'s post-compressor step
    /// rewrites `compressed_external_theorems.txt` for the externals path.
    ///
    /// @return Surviving theorem texts.
    /// @see OPEN-13 in `docs/agentic_swdd/SwDD.md` — stable-sort determinism.
    std::vector<std::string> Compressor::runPhase2() {
        using PhaseClock = std::chrono::steady_clock;
        const auto secondsSince = [](PhaseClock::time_point started) {
            return std::chrono::duration<double>(PhaseClock::now() - started).count();
        };
        const auto orderingStarted = PhaseClock::now();

        // ---- 1. Compute per-theorem usage counts ----
        std::unordered_map<std::string, int> usage_count;
        for (const auto& thm : all_theorems) usage_count[thm] = 0;

        for (const auto& node : extracted_graphs) {
            for (const auto& kv : node.graph) {
                for (const auto& deps : kv.second) {
                    for (const auto& dep : deps) {
                        auto it = usage_count.find(dep.original);
                        if (it != usage_count.end()) {
                            it->second++;
                        }
                    }
                }
            }
        }

        // ---- 2. Sort by usage count ascending ----
        std::vector<std::string> sorted_theorems = all_theorems;
        std::stable_sort(sorted_theorems.begin(), sorted_theorems.end(),
            [&](const std::string& a, const std::string& b) {
                int ca = usage_count[a], cb = usage_count[b];
                return ca < cb || (ca == cb && a < b);
            });

        const double orderingSeconds = secondsSince(orderingStarted);

        // Compile scope-preserving graph indices once for all candidate sets.
        const auto indexingStarted = PhaseClock::now();

        // Demand graphs (D-716): a theorem that files an
        // input-slot admission demand admits witnesses a later batch's blocks
        // need, and a derivation of its head does not file that demand. One
        // graph per (theorem, demand): its premises are the demand's subkey,
        // its head the demand, and each other theorem whose demand covers it
        // (`demandCovers`) is one alternative derivation through that theorem
        // alone. A removed theorem's demand graphs must stay derivable like
        // its head graph: a surviving theorem then files every demand the
        // removed one filed, wherever it filed it.
        const AdmissionPolicy admissionPolicy(analyzer.definitionRegistry(),
                                              analyzer.configuration());
        std::vector<std::vector<TheoremDemand>> demands(all_theorems.size());
        std::set<std::string> demandSources;
        for (size_t t = 0; t < all_theorems.size(); ++t) {
            demands[t] = theoremDemands(admissionPolicy, analyzer.definitionRegistry(),
                analyzer.configuration(), analyzer.anchor().name, all_theorems[t]);
            if (!demands[t].empty()) demandSources.insert(all_theorems[t]);
        }
        std::vector<std::vector<ParsedDemand>> parsedDemands(all_theorems.size());
        std::unordered_map<std::string, std::vector<std::pair<std::size_t, std::size_t>>> demandsByHead;
        for (size_t t = 0; t < all_theorems.size(); ++t) {
            parsedDemands[t].reserve(demands[t].size());
            for (size_t d = 0; d < demands[t].size(); ++d) {
                ParsedDemand parsed = parseDemand(demands[t][d]);
                assert((!parsed.hasTwin || parsed.twinKey.head == parsed.markedKey.head)
                    && "runPhase2: commutative twin changes demand predicate head");
                demandsByHead[parsed.markedKey.head].emplace_back(t, d);
                parsedDemands[t].push_back(std::move(parsed));
            }
        }
        std::vector<CompressorNode> demandGraphs;
        size_t demandsFiledByNoOther = 0;
        for (size_t t = 0; t < all_theorems.size(); ++t) {
            for (size_t d = 0; d < demands[t].size(); ++d) {
                const TheoremDemand& demand = demands[t][d];
                const ParsedDemand& target = parsedDemands[t][d];
                CompressorNode node;
                node.originalTheorem = all_theorems[t];
                node.head = ExpressionWithValidity("demand " + demand.markedKey, "main");
                for (const std::string& element : demand.subkey)
                    node.premises.insert(ExpressionWithValidity(element, "main"));
                std::vector<std::vector<ExpressionWithValidity>> alternatives;
                const auto bucketIt = demandsByHead.find(target.markedKey.head);
                if (bucketIt != demandsByHead.end()) {
                    std::size_t lastMatchedC = all_theorems.size();
                    for (const auto& candidate : bucketIt->second) {
                        const std::size_t c = candidate.first;
                        if (c == t || c == lastMatchedC) continue;
                        if (!parsedDemandCovers(parsedDemands[c][candidate.second], target)) continue;
                        alternatives.push_back({ ExpressionWithValidity(all_theorems[c], "main") });
                        lastMatchedC = c;
                    }
                }
                if (alternatives.empty()) ++demandsFiledByNoOther;
                else node.graph.emplace(node.head, std::move(alternatives));
                demandGraphs.push_back(std::move(node));
            }
        }
        std::cout << "Demand sources: " << demandSources.size()
                  << " (demands: " << demandGraphs.size()
                  << ", filed by no other theorem: " << demandsFiledByNoOther << ")" << std::endl;

        std::vector<const CompressorNode*> graphs;
        graphs.reserve(extracted_graphs.size() + demandGraphs.size() + 2 * exclusion_graphs.size());
        for (const auto& node : extracted_graphs) graphs.push_back(&node);
        for (const auto& node : demandGraphs) graphs.push_back(&node);
        const size_t firstExclusionGraph = graphs.size();
        for (const auto& node : exclusion_graphs) graphs.push_back(&node);

        std::unordered_map<std::string, size_t> theoremIndex;
        theoremIndex.reserve(all_theorems.size());
        for (size_t t = 0; t < all_theorems.size(); ++t) theoremIndex.emplace(all_theorems[t], t);

        // Covers (D-713): a removed or theorem's case split
        // must stay available. For an or theorem with two disjuncts each step
        // node seeds the negation of one disjunct; when a ground demand can
        // open a case split on that disjunct (`ordis2KeyEligible`), the step
        // needs a cover: a surviving or fact that holds the disjunct and
        // whose exclusion on the seeded negation reaches the step's target
        // without any other use of that negation (`orCoverNodes`). An or
        // theorem with three or more disjuncts has no cover and is not
        // removed through its steps.
        struct StepCover {
            bool required = false;
            std::string disjunct;
            std::vector<size_t> graphs;
        };
        std::vector<StepCover> stepCovers(exclusion_graphs.size());
        std::vector<OrCover> coverNodes;
        std::vector<size_t> coverStep;
        {
            for (size_t e = 0; e < exclusion_graphs.size(); ++e) {
                const CompressorNode& step = exclusion_graphs[e];
                const std::vector<std::string> leaves = orHeadLeaves(analyzer.definitionRegistry(),
                    extracted_graphs[theoremIndex.at(step.originalTheorem)].head.original);
                StepCover& cover = stepCovers[e];
                cover.required = true;
                if (leaves.size() != 2) continue;
                assert((step.head.original == leaves[0] || step.head.original == leaves[1])
                    && "runPhase2: a step node's head is a disjunct of its or theorem");
                cover.disjunct = step.head.original == leaves[0] ? leaves[1] : leaves[0];
                cover.required = admissionPolicy.ordis2KeyEligible(StrSpan(cover.disjunct));
                if (!cover.required) continue;
                for (OrCover& found : orCoverNodes(analyzer.definitionRegistry(), step, cover.disjunct)) {
                    coverNodes.push_back(std::move(found));
                    coverStep.push_back(e);
                }
            }
        }
        const size_t firstCoverGraph = graphs.size();
        for (const OrCover& cover : coverNodes) graphs.push_back(&cover.node);
        {
            size_t required = 0;
            for (const StepCover& cover : stepCovers) required += cover.required ? 1 : 0;
            std::cout << "Cover nodes: " << coverNodes.size() << " (steps that need a cover: "
                      << required << " of " << stepCovers.size() << ")" << std::endl;
        }
        std::vector<std::optional<CompressorReachability>> builtReachability(graphs.size());
        const unsigned workers = graphs.size() >= 64
            ? std::min<unsigned>(static_cast<unsigned>(graphs.size()),
                std::min(std::max(1u, std::thread::hardware_concurrency()), 8u))
            : 1u;
        if (workers > 1u) {
            std::atomic<size_t> nextGraph{ 0 };
            std::vector<std::thread> pool;
            pool.reserve(workers);
            for (unsigned w = 0; w < workers; ++w) {
                pool.emplace_back([&]() {
                    while (true) {
                        const size_t start = nextGraph.fetch_add(16, std::memory_order_relaxed);
                        if (start >= graphs.size()) break;
                        const size_t stop = std::min(graphs.size(), start + size_t{ 16 });
                        for (size_t g = start; g < stop; ++g)
                            builtReachability[g].emplace(
                                CompressorReachability::fromTheoremIndex(*graphs[g], theoremIndex));
                    }
                });
            }
            for (std::thread& t : pool) t.join();
        } else {
            for (size_t g = 0; g < graphs.size(); ++g)
                builtReachability[g].emplace(
                    CompressorReachability::fromTheoremIndex(*graphs[g], theoremIndex));
        }
        std::vector<CompressorReachability> reachability;
        reachability.reserve(graphs.size());
        for (auto& slot : builtReachability) reachability.push_back(std::move(*slot));

        // A graph's answer depends on the dead set only through the theorem
        // seeds it retains, and every graph the test reads is derivable under
        // the current dead set (below). Removing a candidate can therefore
        // change only the graphs that retain it, so a candidate is tested
        // against exactly those, plus its own graphs, which the removal adds
        // to the tested set (D-664).
        //
        // A theorem's requirement: every demand graph, and its head graph or,
        // for an or theorem, every one of its exclusion-step graphs
        // (D-712): the or
        // goes when the surviving theorems give each exclusion step by firing
        // and each step that needs a cover has one
        // (D-713).
        struct Requirement {
            size_t headGraph = 0;
            std::vector<size_t> demandGraphs;
            std::vector<size_t> exclusionGraphs;
        };
        std::unordered_map<std::string, std::vector<std::string>> theoremsRetaining;
        std::unordered_map<std::string, std::unordered_set<std::string>> retainingSeen;
        std::unordered_map<std::string, Requirement> requirementOf;
        for (size_t g = 0; g < reachability.size(); ++g) {
            const std::string& owner = graphs[g]->originalTheorem;
            for (const auto& seed : reachability[g].theoremSeeds()) {
                if (retainingSeen[seed.first].insert(owner).second)
                    theoremsRetaining[seed.first].push_back(owner);
            }
            Requirement& own = requirementOf[owner];
            if (g < extracted_graphs.size()) own.headGraph = g;
            else if (g < firstExclusionGraph) own.demandGraphs.push_back(g);
            else if (g < firstCoverGraph) own.exclusionGraphs.push_back(g);
            else stepCovers[coverStep[g - firstCoverGraph]].graphs.push_back(g);
        }
        assert(requirementOf.size() == all_theorems.size()
            && "runPhase2: one head graph per theorem");
        const double indexingSeconds = secondsSince(indexingStarted);

        // ---- 3. Multi-pass greedy elimination ----
        const auto eliminationStarted = PhaseClock::now();
        std::set<std::string> essential;
        std::set<std::string> current_dead;

        const auto settled = [&](const Requirement& requirement) {
            for (const size_t g : requirement.demandGraphs)
                if (!reachability[g].isDerivable(current_dead)) return false;
            if (reachability[requirement.headGraph].isDerivable(current_dead)) return true;
            if (requirement.exclusionGraphs.empty()) return false;
            for (const size_t g : requirement.exclusionGraphs) {
                if (!reachability[g].isDerivable(current_dead)) return false;
                const StepCover& cover = stepCovers[g - firstExclusionGraph];
                if (!cover.required) continue;
                bool covered = false;
                for (const size_t c : cover.graphs) {
                    if (reachability[c].isDerivable(current_dead)) { covered = true; break; }
                }
                if (!covered) return false;
            }
            return true;
        };

        bool pass_removed_any = true;
        int  pass_number = 0;

        while (pass_removed_any) {
            ++pass_number;
            pass_removed_any = false;
            int pass_removed_count = 0;
            int pass_essential_count = 0;

            std::cout << "\n--- Elimination pass " << pass_number
                << " ---" << std::endl;

            for (const std::string& candidate : sorted_theorems) {
                if (essential.count(candidate))    continue;
                if (current_dead.count(candidate)) continue;

                current_dead.insert(candidate);

                // A node whose own theorem survives derives its head from its
                // premises through that theorem, and the theorem files its own
                // demands; only a removed theorem's head and demand graphs
                // must be derivable without it. Only the graphs retaining the
                // candidate can change.
                bool all_survive = settled(requirementOf.at(candidate));
                const auto retaining = theoremsRetaining.find(candidate);
                if (all_survive && retaining != theoremsRetaining.end()) {
                    for (const std::string& owner : retaining->second) {
                        if (owner == candidate || current_dead.count(owner) == 0) continue;
                        if (!settled(requirementOf.at(owner))) {
                            all_survive = false;
                            break;
                        }
                    }
                }

                if (!all_survive) {
                    essential.insert(candidate);
                    current_dead.erase(candidate);
                    pass_essential_count++;
                }
                else {
                    pass_removed_any = true;
                    pass_removed_count++;
                }
            }

            std::cout << "Pass " << pass_number << " complete: "
                << pass_removed_count << " removed this pass, "
                << current_dead.size() << " total removed, "
                << essential.size() << " essential so far."
                << std::endl;
        }

        const double eliminationSeconds = secondsSince(eliminationStarted);
        {
            size_t kept = 0;
            for (const std::string& source : demandSources) kept += essential.count(source);
            std::cout << "Demand sources kept: " << kept << std::endl;
        }
        // How the removed theorems' head graphs are settled under the final
        // removed set: through the head, through a disjunct of an or head
        // (satisfied or) or through the negation of a premise
        // (D-711).
        {
            size_t orPool = 0, orKept = 0, orByHead = 0, orByDisjunct = 0, orByPremises = 0;
            size_t orBySteps = 0;
            size_t orKeptForCover = 0;
            size_t plainByPremises = 0;
            for (size_t t = 0; t < all_theorems.size(); ++t) {
                const std::string head = extracted_graphs[t].head.original;
                const size_t disjuncts = orHeadLeaves(analyzer.definitionRegistry(), head).size();
                const bool removed = essential.count(all_theorems[t]) == 0;
                const int reached = removed ? reachability[t].reachedTarget(current_dead) : -1;
                assert((!removed || reached >= 0 || disjuncts != 0)
                    && "runPhase2: a removed theorem's head graph is settled, or it is an or theorem");
                assert((!removed || settled(requirementOf.at(all_theorems[t])))
                    && "runPhase2: a removed theorem's requirement holds under the final removed set");
                const bool byPremises = reached > static_cast<int>(disjuncts);
                if (disjuncts == 0) {
                    if (byPremises) ++plainByPremises;
                    continue;
                }
                ++orPool;
                if (!removed) ++orKept;
                else if (reached < 0) ++orBySteps;
                else if (reached == 0) ++orByHead;
                else if (!byPremises) ++orByDisjunct;
                else ++orByPremises;
                // A surviving or theorem is kept only for a missing cover
                // when, with the theorem removed, its demand graphs and
                // every exclusion step hold and its requirement still fails.
                if (!removed) {
                    const Requirement& own = requirementOf.at(all_theorems[t]);
                    current_dead.insert(all_theorems[t]);
                    bool holds = !own.exclusionGraphs.empty() && !settled(own);
                    for (const size_t g : own.demandGraphs)
                        holds = holds && reachability[g].isDerivable(current_dead);
                    for (const size_t g : own.exclusionGraphs)
                        holds = holds && reachability[g].isDerivable(current_dead);
                    if (holds) ++orKeptForCover;
                    current_dead.erase(all_theorems[t]);
                }
            }
            std::cout << "Or theorems: " << orPool << " in the pool, " << orKept << " kept"
                      << " (removed through the head: " << orByHead
                      << ", a disjunct: " << orByDisjunct
                      << ", contradictory premises: " << orByPremises
                      << ", every exclusion step with its case split covered: " << orBySteps << ")."
                      << " Kept only for a missing cover: " << orKeptForCover << "."
                      << " Other theorems removed through contradictory premises: "
                      << plainByPremises << std::endl;
        }
        std::cout << "Compressor Phase 2 breakdown seconds: ordering=" << orderingSeconds
                  << " indexing=" << indexingSeconds
                  << " elimination=" << eliminationSeconds << std::endl;

        // ---- 4. Collect results in expanded form ----
        std::vector<std::string> essential_list;
        essential_list.reserve(essential.size());
        for (const auto& thm : essential) {
            auto it = compactToExpanded.find(thm);
            essential_list.push_back(it != compactToExpanded.end() ? it->second : thm);
        }
        std::sort(essential_list.begin(), essential_list.end());

        // Anything not essential is compressed out
        std::vector<std::string> compressed_out_list;
        for (const auto& thm : all_theorems) {
            if (!essential.count(thm))
                compressed_out_list.push_back(thm);
        }

        // ---- 5. Write output files ----
        // The batch's configured theorems folder: files/theorems in a full
        // run, the shortcut tree in shortcut mode.
        assert(std::filesystem::is_directory(theoremsFolder)
            && "Compressor: the batch's theorems folder exists");
        {
            const auto path = theoremsFolder / "compressed_out_theorems.txt";
            std::ofstream out(path, std::ios::app);
            assert(out.is_open() && "Compressor: compressed_out_theorems.txt opens for append");
            for (const auto& th : compressed_out_list)
                out << th << "\n";
            out.flush();
            assert(out.good() && "Compressor: compressed_out_theorems.txt written");
        }

        // ---- 6. Summary ----
        std::cout << "\n*** Compression Complete ***" << std::endl;
        std::cout << "Essential core: " << essential_list.size()
            << " / " << all_theorems.size() << " theorems."
            << std::endl;
        std::cout << "Compressed out: " << compressed_out_list.size()
            << " redundant theorems saved to '"
            << (theoremsFolder / "compressed_out_theorems.txt").generic_string()
            << "'." << std::endl;
        std::cout << "Convergence reached after " << pass_number
            << " pass(es)." << std::endl;

        return essential_list;
    }

} // namespace gl
