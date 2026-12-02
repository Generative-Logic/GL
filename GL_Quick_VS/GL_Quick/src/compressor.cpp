/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschraenkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "project_paths.hpp"
#include "compressor.hpp"
#include "compiler/definition_expansion.hpp"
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

    /// @brief Read a conjecture as a chain of atoms under its anchor, with the
    /// commutative twin of every atom.
    ///
    /// @details Splits the chain (`ce::disintegrateImplication`). A chain
    /// with a premise after its anchor whose premises and conclusion are
    /// atoms, positive or negated, fills @p shape: the shape the conjecture
    /// filter judges (D-757). Only an `in3` atom has a twin: its two input
    /// arguments exchanged when its operation argument is the anchor's
    /// argument at a declared commutative position
    /// (D-766).
    /// @param conjecture The conjecture (raw MPL).
    /// @param configurations The batch's compiled definitions.
    /// @param commutativePositions The declared commutative anchor positions,
    ///        1-based, ascending.
    /// @param shape Receives the chain when it is one.
    /// @return True iff the conjecture is a chain of atoms with a premise
    ///         after its anchor.
    /// @invariant Pure; the chain starts with an anchor, the positions are
    ///            ascending, and with a declared commutative operator `in3`
    ///            is configured with two inputs, one output and an operation
    ///            slot, and every `in3` atom has its configured number of
    ///            arguments (asserted).
    /// @see redundancyChecks, conjectureSubsumes, dropSubsumedConjectures.
    bool readAtomChainConjecture(const std::string& conjecture,
        const ce::CoreExpressionMap& configurations, const std::vector<int16_t>& commutativePositions,
        AtomChainConjecture& shape) {
        assert(std::is_sorted(commutativePositions.begin(), commutativePositions.end())
            && "readAtomChainConjecture: the commutative positions are ascending");
        std::vector<std::tuple<std::string, std::vector<std::string>,
                               std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(conjecture, chain, configurations);
        assert(!chain.empty() && std::get<0>(chain[0]).rfind("(Anchor", 0) == 0
            && "readAtomChainConjecture: a conjecture starts with its anchor");
        // An atom, positive or negated, holds no nested expression:
        // `(name[args])` or `!(name[args])`. A check block holds atoms only,
        // and its typing asserts on any other leaf (an existence conclusion
        // of a supplied conjecture).
        const auto isAtom = [](const std::string& text) {
            const std::size_t open = text.find('(');
            const std::size_t expectedOpen = text.rfind('!', 0) == 0 ? 1 : 0;
            return open == expectedOpen && text.rfind('(') == open
                && text.find(')') + 1 == text.size();
        };
        if (chain.size() < 2 || !isAtom(head)) return false;
        for (std::size_t p = 1; p < chain.size(); ++p)
            if (!isAtom(std::get<0>(chain[p]))) return false;

        const std::vector<std::string> anchorArgs = ce::getArgs(std::get<0>(chain[0]));
        // The atom with its two inputs exchanged: only an `in3` atom
        // (`a op b = c`) whose operation is the anchor's argument at a
        // declared commutative position, the statement the commutative law
        // is about (D-659); empty for any other atom and for one name at both
        // inputs. Another expression with two inputs, one output and an
        // operation slot need not be symmetric in its inputs:
        // `residual[n,m,p,+]` states p + m = n.
        const auto twinOf = [&](const std::string& atom) {
            std::string twin;
            if (commutativePositions.empty()) return twin;
            const std::string name = ce::extractExpression(atom);
            if (name != "in3") return twin;
            const auto config = configurations.find(name);
            assert(config != configurations.end() && "readAtomChainConjecture: in3 is configured");
            const ce::CoreExpressionConfig& operation = config->second;
            int operationSlot = -1;
            const bool operationShape = ce::twoInputOperationSlot(operation.arity,
                operation.inputIndices.data(), static_cast<int>(operation.inputIndices.size()),
                operation.outputIndices.data(), static_cast<int>(operation.outputIndices.size()),
                operationSlot);
            assert(operationShape && "readAtomChainConjecture: in3 has two inputs, one output and an operation");
            std::vector<std::string> args = ce::getArgs(atom);
            assert(static_cast<int>(args.size()) == operation.arity
                && "readAtomChainConjecture: an atom has its configured arguments");
            const auto at = std::find(anchorArgs.begin(), anchorArgs.end(), args[operationSlot]);
            if (at == anchorArgs.end()) return twin;
            const int16_t position = static_cast<int16_t>(at - anchorArgs.begin() + 1);
            if (!std::binary_search(commutativePositions.begin(), commutativePositions.end(), position))
                return twin;
            const int first = operation.inputIndices[0];
            const int second = operation.inputIndices[1];
            if (args[first] == args[second]) return twin;
            std::swap(args[first], args[second]);
            const std::size_t open = atom.find('[');
            twin = atom.substr(0, open + 1);
            for (std::size_t a = 0; a < args.size(); ++a) {
                if (a != 0) twin += ',';
                twin += args[a];
            }
            twin += atom.substr(atom.find(']', open));
            return twin;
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
    /// @details One independent check block per check, all run together for
    /// @p bursts hash bursts in compression mode, every block reading the
    /// whole rule pool and holding the copied anchor
    /// (D-757). The full check's verdicts in order: contradictory facts,
    /// the forced test (D-765), the
    /// self-cancelling pair; a kept forced conjecture is not judged for
    /// self-cancellation.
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
    /// @return The kept conjectures, in list order.
    /// @invariant Compression mode is off on entry and on exit; every check
    ///            block is destroyed before return; every conjecture starts
    ///            with the same anchor (asserted); @p forced has one entry
    ///            per conjecture on return.
    /// @see redundancyChecks, seedIndependentNode, redundancyGoalDerived,
    ///      forcedAnchorValues, equatesVariableWithAnchorValue,
    ///      selfCancellingPair.
    std::vector<std::string> filterRedundantConjectures(Prover& prover,
        const std::vector<std::string>& conjectures, const std::vector<std::string>& rules,
        int bursts, std::vector<RedundantConjecture>& dropped,
        std::vector<std::vector<ForcedValue>>& forced,
        const std::unordered_set<std::string>& forcedTestOnly) {
        assert(bursts > 0 && !rules.empty() && dropped.empty() && forced.empty()
            && "filterRedundantConjectures: positive bursts, a rule pool and empty result lists");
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
        // whole pool.
        std::unique_ptr<TheoremStore> sharedRules;
        if (theoremStoreMode() == 1) {
            sharedRules = prover.createCompressionTheoremStore();
            sharedRules->installCompressionPool(rules, prover.hashRules());
        }
        std::vector<Memory*> nodes;
        nodes.reserve(K);
        for (std::size_t k = 0; k < K; ++k)
            nodes.push_back(createIndependentNode(prover,
                "ConjectureCheck_" + std::to_string(k), checks[k].facts, checks[k].goal));
        // Each check block's setup writes only its own block (D-650): its
        // rules, facts and goal, then its copied anchor.
        std::vector<BlockTask> setupTasks;
        setupTasks.reserve(K);
        for (std::size_t k = 0; k < K; ++k) {
            Memory* lb = nodes[k];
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
        prover.prove(bursts, nodes);

        // A discharged block was drained to its canonical image: reload it
        // read-only (a no-op when resident, D-158) before reading it.
        std::vector<std::string> verdict(K);
        for (std::size_t k = 0; k < K; ++k) {
            nodes[k]->ensureLoadedForRead(lbdeload::kDeloadDirectory);
            const RedundancyCheck& check = checks[k];
            if (check.kind == ConjectureCheckKind::redundantPremise) {
                if (redundancyGoalDerived(*nodes[k], check.goal)) verdict[k] = "premise " + check.goal;
            } else if (nodes[k]->mainContradiction) {
                verdict[k] = "contradictory premises";
            } else {
                // The forced test runs before the self-cancelling pair: a
                // class {a, c, 0} keeps "premises ⇒ a = 0", which the pair
                // a, c would drop. Every head that equates a variable with an
                // anchor value is kept, whichever variable the check found.
                std::vector<ForcedValue>& values = forced[check.conjecture];
                values = forcedAnchorValues(*nodes[k], check.variables, anchorValues);
                if (!values.empty()) {
                    if (!equatesVariableWithAnchorValue(check.goal, check.variables, anchorValues))
                        verdict[k] = "forced " + values.front().variable + " " + values.front().value;
                } else {
                    std::string first, second;
                    if (selfCancellingPair(*nodes[k], check.variables, first, second))
                        verdict[k] = "equal " + first + " " + second;
                }
            }
            prover.destroyCompressionBlock(nodes[k]);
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
        const CompressorNode& node, const std::vector<std::string>& theorems) {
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
        for (const auto& theorem : theorems) {
            const auto found = indices.find(ExpressionWithValidity(theorem, "main"));
            if (found != indices.end())
                theoremSeeds_.emplace_back(theorem, found->second);
        }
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
            const ce::CoreExpressionConfig* cfg =
                definitions.coreConfig(extractExpressionSpan(elem));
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
        struct DemandRenaming {
            std::map<std::string, std::string> forward;
            std::map<std::string, std::string> backward;

            /// @brief Extend the renaming by one atom pair or refuse.
            /// @details Binds argument by argument; `marker` maps only to
            /// itself. On refusal the bindings this call made are undone.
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
                    backward.erase(f->second);
                    forward.erase(f);
                }
                made.clear();
            }
        };

        /// @brief Map the coverer's subkey elements from @p next on into the
        /// covered subkey, backtracking over the choices.
        /// @param from The coverer's subkey atoms.
        /// @param to The covered subkey atoms.
        /// @param next The first coverer element not yet mapped.
        /// @param renaming The renaming so far; restored on failure.
        /// @return True when every remaining element maps.
        bool mapDemandSubkey(const std::vector<DemandAtom>& from, const std::vector<DemandAtom>& to,
                             size_t next, DemandRenaming& renaming) {
            if (next == from.size()) return true;
            for (const DemandAtom& target : to) {
                std::vector<std::string> made;
                if (!renaming.bind(from[next], target, made)) continue;
                if (mapDemandSubkey(from, to, next + 1, renaming)) return true;
                renaming.undo(made);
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
        const DemandAtom fromKey = splitDemandAtom(coverer.markedKey);
        std::vector<DemandAtom> fromSub;
        for (const std::string& element : coverer.subkey) fromSub.push_back(splitDemandAtom(element));
        std::vector<DemandAtom> toSub;
        for (const std::string& element : covered.subkey) toSub.push_back(splitDemandAtom(element));
        for (const std::string* target : { &covered.markedKey, &covered.twinKey }) {
            if (target->empty()) continue;
            DemandRenaming renaming;
            std::vector<std::string> made;
            if (!renaming.bind(fromKey, splitDemandAtom(*target), made)) continue;
            if (mapDemandSubkey(fromSub, toSub, 0, renaming)) return true;
        }
        return false;
    }

    // =================================================================
    // The conjecture filter's fewer-premise test (shares the demand
    // renaming above)
    // =================================================================

    /// @brief Does a conjecture with fewer premises state everything another
    /// states?
    ///
    /// @details The anchors must be equal and @p fewer must have fewer
    /// premises after the anchor. The anchor atoms bind first, so every
    /// anchor argument maps to itself and no variable maps to one; then the
    /// conclusion binds to @p more's conclusion or its commutative twin, and
    /// every premise of @p fewer to a premise of @p more or its twin, under
    /// one injective renaming with backtracking (`DemandRenaming`,
    /// `mapDemandSubkey`, D-766).
    /// @param fewer The conjecture that may subsume.
    /// @param more The conjecture that may be subsumed.
    /// @return True iff @p fewer subsumes @p more.
    /// @invariant Pure; equal anchors bind (asserted).
    /// @see readAtomChainConjecture, dropSubsumedConjectures, demandCovers.
    bool conjectureSubsumes(const AtomChainConjecture& fewer, const AtomChainConjecture& more) {
        if (fewer.anchor != more.anchor || fewer.premises.size() >= more.premises.size()) return false;
        // The conclusions need one expression and one polarity: the text up
        // to `[`, which a twin keeps.
        const std::size_t fewerOpen = fewer.head.find('[');
        const std::size_t moreOpen = more.head.find('[');
        if (fewerOpen != moreOpen || fewer.head.compare(0, fewerOpen, more.head, 0, moreOpen) != 0)
            return false;
        DemandRenaming anchored;
        std::vector<std::string> made;
        const bool anchorBound = anchored.bind(splitDemandAtom(fewer.anchor), splitDemandAtom(more.anchor), made);
        assert(anchorBound && "conjectureSubsumes: equal anchors bind");
        std::vector<DemandAtom> from;
        for (const std::string& premise : fewer.premises) from.push_back(splitDemandAtom(premise));
        std::vector<DemandAtom> to;
        for (std::size_t p = 0; p < more.premises.size(); ++p) {
            to.push_back(splitDemandAtom(more.premises[p]));
            if (!more.premiseTwins[p].empty()) to.push_back(splitDemandAtom(more.premiseTwins[p]));
        }
        const DemandAtom fromHead = splitDemandAtom(fewer.head);
        for (const std::string* target : { &more.head, &more.headTwin }) {
            if (target->empty()) continue;
            DemandRenaming renaming = anchored;
            std::vector<std::string> headMade;
            if (!renaming.bind(fromHead, splitDemandAtom(*target), headMade)) continue;
            if (mapDemandSubkey(from, to, 0, renaming)) return true;
        }
        return false;
    }

    /// @brief The conjecture filter's fewer-premise test: drop every
    /// conjecture that another surviving conjecture with fewer premises
    /// subsumes.
    ///
    /// @details Reads every conjecture (`readAtomChainConjecture`) and
    /// judges the chains of atoms in ascending premise count, list order
    /// within a count, so the verdict of every possible subsumer is final
    /// when a conjecture is judged. A conjecture that is not supplied goes
    /// with the first kept chain in list order that subsumes it
    /// (`conjectureSubsumes`); its reason is `subsumed <S>`, S that chain's
    /// text (D-766).
    /// @param conjectures The survivors to judge, in list order (raw MPL).
    /// @param supplied The supplied conjectures, never dropped.
    /// @param configurations The batch's compiled definitions.
    /// @param commutativePositions The declared commutative anchor positions,
    ///        1-based, ascending.
    /// @param dropped Receives the dropped conjectures with their reasons, in
    ///        list order; empty on entry.
    /// @return The kept conjectures, in list order.
    /// @invariant @p dropped is empty on entry and every dropped conjecture's
    ///            subsumer is kept (asserted).
    /// @see conjectureSubsumes, Prover::runCeFilterOnly.
    std::vector<std::string> dropSubsumedConjectures(const std::vector<std::string>& conjectures,
        const std::unordered_set<std::string>& supplied, const ce::CoreExpressionMap& configurations,
        const std::vector<int16_t>& commutativePositions, std::vector<RedundantConjecture>& dropped) {
        assert(dropped.empty() && "dropSubsumedConjectures: an empty result list");
        const auto started = std::chrono::steady_clock::now();
        const std::size_t count = conjectures.size();
        std::vector<AtomChainConjecture> shapes(count);
        std::vector<bool> isChain(count, false);
        std::vector<std::size_t> order;
        for (std::size_t c = 0; c < count; ++c) {
            isChain[c] = readAtomChainConjecture(conjectures[c], configurations, commutativePositions, shapes[c]);
            if (isChain[c]) order.push_back(c);
        }
        std::stable_sort(order.begin(), order.end(), [&shapes](std::size_t a, std::size_t b) {
            return shapes[a].premises.size() < shapes[b].premises.size();
        });

        // Per conjecture, the list position of its subsumer; `count` marks a
        // kept conjecture.
        std::vector<std::size_t> subsumer(count, count);
        for (const std::size_t c : order) {
            if (supplied.count(conjectures[c]) != 0) continue;
            for (std::size_t s = 0; s < count; ++s) {
                if (!isChain[s] || subsumer[s] != count
                    || shapes[s].premises.size() >= shapes[c].premises.size())
                    continue;
                if (conjectureSubsumes(shapes[s], shapes[c])) {
                    subsumer[c] = s;
                    break;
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
        std::vector<CompressorNode> demandGraphs;
        size_t demandsFiledByNoOther = 0;
        for (size_t t = 0; t < all_theorems.size(); ++t) {
            for (const TheoremDemand& demand : demands[t]) {
                CompressorNode node;
                node.originalTheorem = all_theorems[t];
                node.head = ExpressionWithValidity("demand " + demand.markedKey, "main");
                for (const std::string& element : demand.subkey)
                    node.premises.insert(ExpressionWithValidity(element, "main"));
                std::vector<std::vector<ExpressionWithValidity>> alternatives;
                for (size_t c = 0; c < all_theorems.size(); ++c) {
                    if (c == t) continue;
                    for (const TheoremDemand& other : demands[c]) {
                        if (!demandCovers(other, demand)) continue;
                        alternatives.push_back({ ExpressionWithValidity(all_theorems[c], "main") });
                        break;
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
            std::unordered_map<std::string, size_t> theoremIndex;
            for (size_t t = 0; t < all_theorems.size(); ++t) theoremIndex.emplace(all_theorems[t], t);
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
        std::vector<CompressorReachability> reachability;
        reachability.reserve(graphs.size());
        for (const CompressorNode* node : graphs)
            reachability.emplace_back(*node, all_theorems);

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
        std::unordered_map<std::string, Requirement> requirementOf;
        for (size_t g = 0; g < reachability.size(); ++g) {
            const std::string& owner = graphs[g]->originalTheorem;
            for (const auto& seed : reachability[g].theoremSeeds()) {
                std::vector<std::string>& retaining = theoremsRetaining[seed.first];
                if (std::find(retaining.begin(), retaining.end(), owner) == retaining.end())
                    retaining.push_back(owner);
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
