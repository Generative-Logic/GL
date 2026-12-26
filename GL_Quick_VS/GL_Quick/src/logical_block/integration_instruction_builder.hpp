/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../compiler/implication_builder.hpp"
#include "canonical_template_matcher.hpp"
#include <cstdio>
#include <string_view>
namespace gl {
namespace tests { struct IntegrationInstructionFixture; }
/// @brief Build integration signatures and instructions in their existing order.
/// @details Uses the supplied block and arenas without owning proof coordination state.
class IntegrationInstructionBuilder {
friend struct tests::IntegrationInstructionFixture;
public:
/// @brief Bind definitions used to prepare integration instructions.
/// @details Construction binds the reader only; instructions and fresh names use caller storage.
/// @param definitions Read-only compiled definitions and configured signatures.
/// @return Constructed integration instruction builder.
IntegrationInstructionBuilder(const CompiledDefinitionRegistry& definitions) : definitions(definitions) {}
        /// @brief Instantiate a compiled integration template into @p instruction
        ///        — the span-native integration core.
        ///
        /// @details
        /// Byte-for-byte the former heap body, plus the one-entity-per-signature
        /// probe: (1) the core is
        /// `extractExpressionUniversalSpan`; the `leEntry == nullptr` fast path
        /// returns on the `">"` universal, else asserts (a `std::cout`
        /// diagnostic materializes ONLY inside the abort branch, Rule 19). (2)
        /// The signature→expression argument map becomes a `StrReplacement` run
        /// over `getArgsSpans` spans (sig keys → expr-arg slices). (3) The
        /// instantiated signature is built from those pairs alone (template
        /// signatures carry only `u_` arguments and `replaceKeysScratch` is
        /// token-boundary, so the bound-variable pairs minted later can never
        /// rewrite it). Atomic input polarity is retained before probing the
        /// already-committed entities. On a hit the call RETURNS — the entity table is the unfolded definition
        /// graph, one node per distinct signature, and every consumer resolves
        /// children by first-match signature scan. Re-unfolding a repeated
        /// occurrence would mint divergent `pi_lev_` placeholders for the same
        /// node and break the duplicate-identity contract `flattenOrLeaves`
        /// asserts. (4) The
        /// `existence` branch mints a fresh `pi_lev_<level>_<startIntPi>` value
        /// per FIRST-SEEN bound (non-`u_`) element argument (the map's
        /// `find==end` dedup is a linear span-scan over the pairs built so far;
        /// `startIntPi++` order FROZEN; skipped entities burn no ids). (5) Each
        /// element is
        /// rewritten via `replaceKeysScratch` (the byte-exact greedy-longest twin
        /// of `ce::replaceKeysInString`) and committed with the step-(3)
        /// signature; the new elements are stored on the instruction for (6) the
        /// `existence`/`and`/`or`/counterexample iterative DFS, which opens a fresh
        /// string-tier `ScratchScope` per popped element. Each node reads its input
        /// span from `instruction.elemAt` so string scratch rewinds cleanly on every step.
        ///
        /// @param expression   The integration-template expression (span over
        ///                      stable input).
        /// @param instruction  The working instruction to append into.
        /// @param level        The level written into every fresh
        ///                      `pi_lev_<level>_<n>` name (a block's `level`;
        ///                      0 at compile time).
        /// @param nameCounter  The next fresh-name number `<n>`, advanced once
        ///                      per minted name (a block's `startIntPi`; a
        ///                      local counter at compile time).
        /// @param goal         The marked goal to set on @p instruction (span
        ///                      source; read-only, must outlive the call).
        /// @param disintegration Enable negative-OR conjunctions and negative
        ///                      implications, never integration demand.
        /// @param rootEntity   The entity to instantiate for @p expression
        ///                      instead of its registry entry, or `nullptr`.
        ///                      `prepareIntegration` passes the extensionality
        ///                      entity of a set- or relation-typed `=` goal
        ///                      (I-267); it applies to the root
        ///                      node only, never to child expansions.
        /// @param allowMultiWitnessCounterexample Enable multi-witness negative
        ///                      implications (forced disintegration only,
        ///                      `D-947`)
        ///                      when all head locals occur in premises.
        /// @return Void.
        /// @invariant Mints into no interner (pure string/arena operations);
        ///            atomic leaves preserve input polarity (I-84 mint-neutral).
        /// @invariant At most ONE entity per distinct instantiated signature is
        ///            committed into @p instruction — the table is a function
        ///            signature → structure (the contract `flattenOrLeaves`'s
        ///            duplicate-identity asserts guard).
        /// @see replaceKeysScratch, extractExpressionUniversalSpan; callers pass
        ///      an explicit `StrSpan(expr)` over a stable `std::string` local.
void prepareIntegrationCore(StrSpan expression,
            WorkInstruction& instruction,
            int level, int& nameCounter,
            StrSpan goal, bool disintegration = false,
            const StaticLogicalEntity* rootEntity = nullptr,
            bool allowMultiWitnessCounterexample = false) {
            instruction.setMarkedGoal(goal);
            struct Frame {
                int32_t entityIdx;
                int32_t nextElem;
                int32_t elemCount;
            };
            Frame frames[ExecutionParameters::MAX_INSTRUCTION_ENTITIES];
            int32_t sp = -1;
            StrSpan curExpr = expression;
            const StaticLogicalEntity* curEntityOverride = rootEntity;
            ScratchArena& sArena = workerStringScratch();

            while (true) {
                {
                    ScratchScope scope(sArena);

                    // 1. Extract core and find corresponding StaticLogicalEntity (a typed `=`
                    //    goal brings its extensionality entity instead).
                    const StrSpan core = extractExpressionUniversalSpan(curExpr);
                    assert((curEntityOverride == nullptr || !disintegration)
                        && "prepareIntegrationCore: a typed root entity is integration-only");
                    const StaticLogicalEntity* leEntry = curEntityOverride != nullptr
                        ? curEntityOverride : this->definitions.staticImage().compiledEntity(core);

                    bool skipNode = false;
                    // Safety check: if core not found, we cannot proceed with template instantiation
                    if (leEntry == nullptr) {
                        // ">" is the universal quantifier — a structural operator, never compiled.
                        // Negated universals like !(>[...](...)(...)) reach here when OR conjectures
                        // are disintegrated. They cannot be integrated; return with empty instruction.
                        if (equalSpans(core, StrSpan(">", 1))) {
                            skipNode = true;
                        } else {
                            std::cout << "ASSERT: prepareIntegrationCore unknown core='"
                                << std::string_view(core.ptr, static_cast<size_t>(core.len))
                                << "' expression='"
                                << std::string_view(curExpr.ptr, static_cast<size_t>(curExpr.len))
                                << "'" << std::endl;
                            assert(false);
                        }
                    }

                    if (!skipNode) {
                        // Use const reference to ensure we do not modify the original template
                        const StaticLogicalEntity& le = *leEntry;

                        const bool negative = curExpr.len >= 2 && curExpr.ptr[0] == '!'
                            && curExpr.ptr[1] == '(';
                        bool counterexample = false;
                        const bool negativeOr = disintegration && negative && le.category == EntityCategory::Or;
                        if (disintegration && negative && le.category == EntityCategory::Implication && le.elements.size() >= 2) {
                            // Non-forced paths admit only one quantified witness (I-256).
                            // Forced paths (forceDeep) also admit multi-witness negative
                            // implications whose head locals are all bound by premises
                            // (D-947).
                            StrSpan premiseLocals[ExecutionParameters::MAX_KEY_SLOTS];
                            int32_t boundCount = 0;
                            bool withinCap = true;
                            for (int32_t e = 0; e + 1 < le.elements.size() && withinCap; ++e) {
                                StrSpan args[ExecutionParameters::MAX_ARITY];
                                const int32_t n = getArgsSpans(le.elements[e], args,
                                    ExecutionParameters::MAX_ARITY);
                                for (int32_t a = 0; a < n; ++a) {
                                    if (startsWithSpan(args[a], "u_", 2)) continue;
                                    if (!spanListContains(premiseLocals, boundCount, args[a])) {
                                        if (boundCount >= ExecutionParameters::MAX_KEY_SLOTS) {
                                            withinCap = false;
                                            break;
                                        }
                                        premiseLocals[boundCount++] = args[a];
                                    }
                                }
                            }
                            bool headCovered = withinCap;
                            if (headCovered) {
                                StrSpan headArgs[ExecutionParameters::MAX_ARITY];
                                const int32_t hn = getArgsSpans(le.elements.back(), headArgs,
                                    ExecutionParameters::MAX_ARITY);
                                for (int32_t a = 0; a < hn; ++a) {
                                    if (startsWithSpan(headArgs[a], "u_", 2)) continue;
                                    if (!spanListContains(premiseLocals, boundCount, headArgs[a])) {
                                        headCovered = false;
                                        break;
                                    }
                                }
                            }
                            counterexample = headCovered
                                && (allowMultiWitnessCounterexample ? (boundCount >= 1) : (boundCount == 1));
                            if (counterexample) assert(le.elements.size() >= 2);
                        }

                        // Polarity guard: a negated COMPOUND input never instantiates the
                        // positive template — the polarity travels with the expression.
                        // Integration never unfolds a negative compound. Disintegration
                        // may request a one-witness counterexample or the conjunction of
                        // negated OR leaves. Other negative compounds keep separate doors.
                        if (!(negative && le.category != EntityCategory::Atomic && !counterexample && !negativeOr)) {
                            // 2. Create Replacement Map (Signature -> Expression Arguments)
                            StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t sigN = getArgsSpans(le.signature, sigArgs,
                                                              ExecutionParameters::MAX_ARITY);
                            StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t exprN = getArgsSpans(curExpr, exprArgs,
                                                               ExecutionParameters::MAX_ARITY);
                            StrReplacement pairs[2 * ExecutionParameters::MAX_ARITY];
                            int32_t pairN = 0;

                            // Map u_x in signature to actual arguments in expression
                            const int32_t argLimit = sigN < exprN ? sigN : exprN;
                            for (int32_t i = 0; i < argLimit; ++i) {
                                pairs[pairN].key = sigArgs[i];
                                pairs[pairN].value = exprArgs[i];
                                ++pairN;
                            }

                            // One entity per DISTINCT instantiated signature. The signature
                            // carries only `u_` arguments and replaceKeysScratch substitutes
                            // whole argument tokens, so it is computable from the pairs built
                            // so far — BEFORE the fresh-`pi_lev_` mint below. On a probe hit
                            // this occurrence is already unfolded: skip without minting,
                            // committing, or descending (every consumer resolves children by
                            // first-match signature scan, so the first unfold IS this node; a
                            // second unfold would mint divergent `pi_lev_` placeholders and
                            // break the duplicate-identity contract flattenOrLeaves asserts).
                            const ScratchString unsignedSignature =
                                replaceKeysScratch(sArena, le.signature, pairs, pairN);
                            // Registry signatures are positive; an atomic input's sign is part
                            // of its instruction identity and subsequent admission demand.
                            const bool negatedAtomic = le.category == EntityCategory::Atomic && negative;
                            const StrSpan newSig = (negatedAtomic || counterexample || negativeOr)
                                ? gl::DefinitionExpansion::negateScratch(sArena, StrSpan(unsignedSignature))
                                : StrSpan(unsignedSignature);
                            bool duplicate = false;
                            for (int32_t e = 0; e < instruction.entityCount(); ++e) {
                                if (equalSpans(instruction.signature(e), StrSpan(newSig))) {
                                    duplicate = true;
                                    break;
                                }
                            }

                            if (!duplicate) {
                                // 3. Special Handling for "existence" category
                                // We must identify bound variables (args without "u_") in the original elements
                                // and map them to fresh variables.
                                if (le.category == EntityCategory::Existence || counterexample) {
                                    for (const StrSpan& rawElement : le.elements) {
                                        StrSpan elemArgs[ExecutionParameters::MAX_ARITY];
                                        const int32_t elemArgN = getArgsSpans(rawElement,
                                            elemArgs, ExecutionParameters::MAX_ARITY);
                                        for (int32_t a = 0; a < elemArgN; ++a) {
                                            const StrSpan& arg = elemArgs[a];
                                            if (!startsWithSpan(arg, "u_", 2) && !replacementPairsContainKey(pairs, pairN, arg)) {
                                                // A bound variable — assign a fresh id iff unseen.
                                                assert(pairN < 2 * ExecutionParameters::MAX_ARITY
                                                    && "prepareIntegrationCore: replacement pair count exceeds cap");
                                                pairs[pairN].key = arg;
                                                pairs[pairN].value = mintFreshNameScratch(sArena, "pi_lev_", level, nameCounter);
                                                ++pairN;
                                            }
                                        }
                                    }
                                }

                                // 4. Instantiate the template: rewrite the elements by the
                                // replacement map and commit the entity (under the signature
                                // built for the dedup probe above — byte-identical, the
                                // bound-variable pairs never match inside a signature) into
                                // the working instruction.
                                assert(le.elements.size()
                                        <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                                    && "prepareIntegrationCore: element count exceeds MAX_INSTRUCTION_ELEMENTS");
                                const int32_t em = instruction.elemMark();
                                int32_t newElemN = 0;
                                for (const StrSpan& rawElement : le.elements) {
                                    StrSpan elemSpan(replaceKeysScratch(sArena, rawElement, pairs, pairN));
                                    if (negativeOr || (counterexample && newElemN + 1 == le.elements.size()))
                                        elemSpan = StrSpan(gl::DefinitionExpansion::negateScratch(sArena, elemSpan));
                                    instruction.addElement(elemSpan);
                                    ++newElemN;
                                }
                                instruction.commitEntity(counterexample ? StrSpan("counterexample", 14)
                                    : negativeOr ? StrSpan("and", 3) : le.categoryText, StrSpan(newSig),
                                    le.definedSet, le.arity, em);

                                // 5. Explicit DFS push for nested elements
                                // If category is "existence" or "and" or "or" or counterexample,
                                // visit the committed elements in preorder.
                                if ((le.category == EntityCategory::Existence || le.category == EntityCategory::And
                                     || le.category == EntityCategory::Or || counterexample)
                                    && newElemN > 0) {
                                    ++sp;
                                    assert(sp < ExecutionParameters::MAX_INSTRUCTION_ENTITIES
                                        && "prepareIntegrationCore: entity nesting exceeds MAX_INSTRUCTION_ENTITIES");
                                    frames[sp] = { instruction.entityCount() - 1, 0, newElemN };
                                }
                            }
                        }
                    }
                }

                while (sp >= 0 && frames[sp].nextElem >= frames[sp].elemCount) --sp;
                if (sp < 0) break;
                curExpr = instruction.elemAt(frames[sp].entityIdx, frames[sp].nextElem++);
                curEntityOverride = nullptr;
            }
        }

        /// @brief Instantiate a compiled integration template into
        ///        @p instruction for a logic block — the run-time door of the
        ///        block-free core.
        ///
        /// @details
        /// Forwards to the block-free overload with the block's `level` and
        /// its `startIntPi` counter, so fresh `pi_lev_<level>_<n>` names keep
        /// the block's numbering and the counter advances on the block.
        ///
        /// @param expression   The integration-template expression.
        /// @param instruction  The working instruction to append into.
        /// @param mb           The memory block (reads `level`, advances
        ///                      `startIntPi`).
        /// @param goal         The marked goal to set on @p instruction.
        /// @param disintegration Enable the disintegration-only shapes.
        /// @param rootEntity   The entity to instantiate instead of the
        ///                      registry entry, or `nullptr`.
        /// @param allowMultiWitnessCounterexample Enable multi-witness negative
        ///                      implications (forced disintegration only).
        /// @return Void.
        /// @see the block-free overload (the body).
void prepareIntegrationCore(StrSpan expression,
            WorkInstruction& instruction,
            Memory& mb,
            StrSpan goal, bool disintegration = false,
            const StaticLogicalEntity* rootEntity = nullptr,
            bool allowMultiWitnessCounterexample = false) {
            prepareIntegrationCore(expression, instruction, mb.level, mb.startIntPi, goal,
                disintegration, rootEntity, allowMultiWitnessCounterexample);
        }

/// @brief Collect the DISTINCT `u_`-stripped argument names across a
        ///        signature + its elements, as zero-copy slices — 0% heap.
        ///
        /// @details Span-native: each expression is sliced by `getArgsSpans`,
        ///          and every `u_`-prefixed argument contributes its
        ///          `u_`-stripped tail. Duplicates are removed in place (the set
        ///          semantics the former `std::set<std::string>` gave), so the
        ///          output is the distinct set — but as `StrSpan` slices into the
        ///          caller's `signature` / `elements` bytes, owning no container.
        ///          Output order is first-seen, NOT sorted; a caller needing the
        ///          sorted set builds a `std::set<std::string>` from the slices
        ///          (which re-sorts). Byte-identical distinct set to the former
        ///          `ce::getArgs` + `substr(2)` collection.
        ///
        /// @param signature The entity signature (borrowed; slices point in).
        /// @param elements  Array of the entity's defining-element spans.
        /// @param elemN     Number of elements in `elements`.
        /// @param out       Caller array receiving the distinct stripped slices.
        /// @param cap       Capacity of `out`; overflow asserts (Rule 19).
        /// @return Number of distinct slices written to `out[0..return)`.
        /// @see prepareIntegrationCore2 (Case B — the sole caller); the still-
        ///      heap `addToHashMemory` sink there builds the `std::set`.
int32_t findAllUArgs(StrSpan signature, const StrSpan* elements,
            int32_t elemN, StrSpan* out, int32_t cap) {
            int32_t count = 0;

            // Slice each expression's args; emit each DISTINCT u_-stripped tail
            // as a slice (dedup in place — the former std::set's set semantics).
            const auto processExpression = [&](StrSpan expr) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(expr, args,
                                                  ExecutionParameters::MAX_ARITY);
                for (int32_t a = 0; a < argN; ++a) {
                    if (!startsWithSpan(args[a], "u_", 2)) continue;
                    const StrSpan tail = stripUPrefixSpan(args[a]);
                    if (!spanListContains(out, count, tail)) {
                        assert(count < cap && "findAllUArgs: out capacity exceeded");
                        out[count++] = tail;
                    }
                }
            };

            // 1. Signature, then 2. all elements.
            processExpression(signature);
            for (int32_t e = 0; e < elemN; ++e) processExpression(elements[e]);

            return count;
        }

/// @brief The sorted distinct `u_`-stripped arguments of a rule head and its
        ///        premises — the unchangeables an integration install carries.
        ///
        /// @details
        /// `findAllUArgs` collects the distinct names first-seen; this sorts
        /// them ascending under `compareSpans` (byte-lex, the former
        /// `std::set<std::string>` order), the run every integration install
        /// hands to `addToHashMemory`.
        ///
        /// @param head      The rule head.
        /// @param premises  The rule premises.
        /// @param premiseN  Number of @p premises.
        /// @param out       Caller array receiving the run (slices into the
        ///                  inputs).
        /// @param cap       Capacity of @p out; overflow asserts.
        /// @return Number of names written.
        /// @invariant Pure; allocates nothing.
        /// @see findAllUArgs, CompactRuleProcessor::installIntegrationCompact.
int32_t collectUnchangeables(StrSpan head, const StrSpan* premises,
            int32_t premiseN, StrSpan* out, int32_t cap) {
            const int32_t n = findAllUArgs(head, premises, premiseN, out, cap);
            return sortUniqueSpans(out, n);
        }

/// @brief Fill a compiled integration compact's owner tokens with an
        ///        instance's arguments (D-503).
        ///
        /// @details
        /// An integration set's compacts name only owner tokens `u_1..u_k`
        /// (`IntegrationRuleCompiler::compactOf` asserts it): token `u_i`
        /// stands for the owner's i-th argument, `u_<arity+1>` for an occupied
        /// existence's witness. One token-boundary pass replaces every token
        /// by @p owners[i-1], so an owner argument that itself reads `u_<j>`
        /// is never replaced twice. Every token is asserted to have an owner.
        ///
        /// @param arena   Scratch arena receiving the filled compact.
        /// @param compact The compiled compact `(implication<N>[u_…])`.
        /// @param owners  The owner's arguments (`u_`-prefixed run-time names).
        /// @param ownerN  Their number.
        /// @return The filled compact.
        /// @invariant 0% heap: the token names and the result ride @p arena.
        /// @see expandIntegrationCompactScratch.
ScratchString fillIntegrationCompactScratch(ScratchArena& arena, StrSpan compact,
            const StrSpan* owners, int32_t ownerN) const {
            assert(ownerN > 0 && ownerN <= ExecutionParameters::MAX_ARITY
                && "fillIntegrationCompactScratch: owner count out of range");
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(compact, args, ExecutionParameters::MAX_ARITY);
            StrReplacement pairs[ExecutionParameters::MAX_ARITY];
            for (int32_t i = 0; i < ownerN; ++i) {
                char name[16];
                const int len = std::snprintf(name, sizeof(name), "u_%d", i + 1);
                assert(len > 0 && len < static_cast<int>(sizeof(name)));
                pairs[i] = StrReplacement{ StrSpan(ScratchString::copyFrom(arena, name, len)), owners[i] };
            }
            for (int32_t a = 0; a < argN; ++a)
                assert(replacementPairsContainKey(pairs, ownerN, args[a])
                    && "fillIntegrationCompactScratch: a compact token without an owner argument");
            return replaceKeysScratch(arena, compact, pairs, ownerN);
        }

/// @brief Rename a chain's arguments
        ///        into caller-owned spans over arena-built renamed elements, with
        ///        no heap `std::vector<std::string>` / `std::map`.
        ///
        /// @details
        /// Byte-for-byte the heap oracle: a first-seen walk over every chain
        /// element's arguments builds a `StrReplacement` run keyed by the distinct
        /// argument (the `std::map<std::string,std::string>` twin, deduped by a
        /// linear span-scan over the pairs built so far). A `u_`-prefixed argument
        /// maps to its `u_`-stripped INPUT SLICE (no fresh bytes); every other
        /// distinct argument mints a FRESH `repl_lev_<level>_<startIntRepl>` name
        /// on @p arena and bumps `startIntRepl` — the assignment ORDER (first-seen
        /// across the chain) is FROZEN, so the `startIntRepl` progression is
        /// byte-identical. Each element is then rewritten via `replaceKeysScratch`
        /// (the byte-exact greedy-longest twin of `ce::replaceKeysInString`) into
        /// `out`. Mints into no interner.
        ///
        /// The fresh `repl_lev_*` bytes and the renamed element bytes ride
        /// @p arena; the returned `out` spans stay live until the caller's
        /// `ScratchScope` rewinds it (Pitfall 4 — held as spans, never across a
        /// rewind).
        ///
        /// @param arena  Scratch (string-tier) arena receiving the fresh names +
        ///               the `replaceKeysScratch` results; the caller owns the scope.
        /// @param chain  The chain elements as spans over stable input.
        /// @param chainN Element count of @p chain.
        /// @param mb     The memory block (reads `level`, mutates `startIntRepl`).
        /// @param out    Caller buffer receiving the renamed spans; filled positionally.
        /// @param outCap Capacity of @p out.
        /// @return The renamed element count (always `== chainN`).
        /// @invariant Byte-identical to `renamingChain2` element-for-element AND in
        ///            the `startIntRepl` progression (I-84 mint-neutral).
        /// @see renamingChain2 (the retained byte-oracle), replaceKeysScratch.
int32_t renamingChain2Scratch(ScratchArena& arena,
            const StrSpan* chain, int32_t chainN, Memory& mb,
            StrSpan* out, int32_t outCap) {
            assert(chainN <= outCap
                && "renamingChain2Scratch: chain element count exceeds caller capacity");

            constexpr int32_t kPairsCap = ExecutionParameters::MAX_ADMISSION_REM_ARGS;
            StrReplacement pairs[kPairsCap]; int32_t pairN = 0;

            for (int32_t i = 0; i < chainN; ++i) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(chain[i], args,
                                                  ExecutionParameters::MAX_ARITY);
                for (int32_t a = 0; a < argN; ++a) {
                    const StrSpan& arg = args[a];
                    if (replacementPairsContainKey(pairs, pairN, arg)) continue;
                    assert(pairN < kPairsCap
                        && "renamingChain2Scratch: replacement pair count exceeds cap");
                    pairs[pairN].key = arg;
                    pairs[pairN].value = startsWithSpan(arg, "u_", 2)
                        ? stripUPrefixSpan(arg)
                        : mintFreshNameScratch(arena, "repl_lev_", mb.level, mb.startIntRepl);
                    ++pairN;
                }
            }

            for (int32_t i = 0; i < chainN; ++i)
                out[i] = StrSpan(replaceKeysScratch(arena, chain[i], pairs, pairN));

            return chainN;
        }

private:
/// @brief Scratch twin of @ref reconstructImplicationForIntegration —
        ///        build the fully-bound implication then apply the outermost
        ///        `(>[...]` pi_lev / occupied rewrite, on @p arena.
        ///
        /// @details
        /// Reuses the EXISTING T5 foundation `reconstructImplicationFullBindScratch`
        /// for the nested build, then reproduces the oracle's outermost-bracket
        /// check byte-for-byte: on a `(>[` head, the first `]` from index 3 slices
        /// the bound-var list; a `pi_lev_` prefix (the 7-char test) returns the
        /// build unchanged (unoccupied), otherwise the occupied form `"(>[]" +
        /// tail` is built on @p arena.
        ///
        /// @param arena Scratch arena receiving the result.
        /// @param key   Premise spans.
        /// @param keyN  Number of premises.
        /// @param value Consequent span.
        /// @return The reconstructed implication as a `ScratchString`.
        /// @invariant Byte-identical to `reconstructImplicationForIntegration`;
        ///            mints into no interner.
        /// @see reconstructImplicationForIntegration (the retained heap oracle),
        ///      reconstructImplicationFullBindScratch (the reused T5 foundation).
ScratchString reconstructImplicationForIntegrationScratch(ScratchArena& arena,
            const StrSpan* key, int32_t keyN, StrSpan value) {
            return collapseNonPiBinderScratch(arena,
                gl::ImplicationBuilder::reconstructImplicationFullBindScratch(arena, key, keyN, value));
        }

public:
/// @brief Scratch twin of @ref expandSignatureForIntegration — expand a
        ///        category-specific signature template into its clean, `u_`-stripped
        ///        form on @p arena, with no heap `std::string` / `std::map` / `std::set`.
        ///
        /// @details
        /// Step-for-step the oracle: (1) the signature args build a `u_`-prefix
        /// `StrReplacement` run (keeping the per-arg no-`u_` assert) + a sorted
        /// `u_`-form membership run (`std::set` order for the boundVars test);
        /// (2) the chain + signature are `u_`-prefixed via `replaceKeysScratch`;
        /// (3) the category logic builds `result` on @p arena — the `and`
        /// left-nested `(&…)` fold, the `existence` `!(>[bound]…)` / `(>[]…)`
        /// form (its bound vars = body args not in the sorted `u_`-sig run,
        /// collected sorted-unique = the oracle's `std::set` order for the
        /// comma-join; `negateScratch` supplies the negated head; the `allPi`
        /// 7-char scan and `hasPiBoundVars` out-param preserved; the
        /// `!boundVars.empty()` assert kept), or the `implication`
        /// `reconstructImplicationFullBindScratch` (the reused foundation, chain
        /// split at the last element); the forbidden-category `assert(false)`
        /// kept; (4-6) the final token walk + `u_`-strip IS `stripUPrefixASTScratch`
        /// verbatim.
        ///
        /// @param arena          Scratch arena receiving all fresh bytes + the result.
        /// @param category       `"and"` / `"existence"` / `"implication"` span.
        /// @param renamedChain   The renamed chain element spans.
        /// @param chainN         Number of chain elements.
        /// @param cleanSignature The clean (no-`u_`) signature span.
        /// @param hasPiBoundVars Optional out-param: set to the existence-branch
        ///                       `allPi` verdict (unchanged from the oracle).
        /// @return The expanded, `u_`-stripped signature as a `ScratchString`.
        /// @invariant Byte-identical to `expandSignatureForIntegration`; mints into
        ///            no interner.
        /// @see expandSignatureForIntegration (the retained heap oracle),
        ///      negateScratch, stripUPrefixASTScratch,
        ///      reconstructImplicationFullBindScratch, replaceKeysScratch.
ScratchString expandSignatureForIntegrationScratch(ScratchArena& arena,
            StrSpan category, const StrSpan* renamedChain, int32_t chainN,
            StrSpan cleanSignature, bool* hasPiBoundVars = nullptr) {
            // 1. Signature args -> u_-prefix pairs + sorted u_-form membership run.
            StrSpan sigArgsVec[ExecutionParameters::MAX_ARITY];
            const int32_t sigVecN = getArgsSpans(cleanSignature, sigArgsVec,
                                                 ExecutionParameters::MAX_ARITY);
            StrReplacement toUPairs[ExecutionParameters::MAX_ARITY];
            int32_t toUN = 0;
            StrSpan uSigArgs[ExecutionParameters::MAX_ARITY];
            int32_t uSigN = 0;
            for (int32_t i = 0; i < sigVecN; ++i) {
                const StrSpan& arg = sigArgsVec[i];
                assert(!startsWithSpan(arg, "u_", 2)
                    && "Signature argument already contains 'u_' prefix!");
                const StrSpan uSpan(uPrefixScratch(arena, arg));
                toUPairs[toUN].key = arg;
                toUPairs[toUN].value = uSpan;
                ++toUN;
                insertSortedUniqueSpan(uSigArgs, uSigN, ExecutionParameters::MAX_ARITY, uSpan,
                    "expandSignatureForIntegrationScratch: signature argument count exceeds MAX_ARITY");
            }

            // 2. u_-prefix the chain + signature.
            ScratchString modifiedChain[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            assert(chainN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "expandSignatureForIntegrationScratch: chain exceeds MAX_INSTRUCTION_ELEMENTS");
            for (int32_t i = 0; i < chainN; ++i)
                modifiedChain[i] = replaceKeysScratch(arena, renamedChain[i], toUPairs, toUN);
            const ScratchString modifiedSignature =
                replaceKeysScratch(arena, cleanSignature, toUPairs, toUN);

            // 3. Category logic -> result.
            ScratchString result;
            if (equalSpans(category, StrSpan("and", 3))) {
                if (chainN == 0) result = modifiedSignature;
                else if (chainN == 1) result = modifiedChain[0];
                else {
                    ScratchString current = modifiedChain[0];
                    for (int32_t i = 1; i < chainN; ++i)
                        current = concatScratch(arena, { StrSpan("(&", 2), StrSpan(current),
                                                         StrSpan(modifiedChain[i]), StrSpan(")", 1) });
                    result = current;
                }
            } else if (equalSpans(category, StrSpan("existence", 9))) {
                if (chainN < 2) result = modifiedSignature;
                else {
                    const StrSpan body(modifiedChain[0]);
                    const StrSpan head(modifiedChain[1]);
                    const StrSpan negatedHead = gl::DefinitionExpansion::negateScratch(arena, head);

                    StrSpan bodyArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t bodyArgN = getArgsSpans(body, bodyArgs,
                                                          ExecutionParameters::MAX_ARITY);
                    StrSpan boundVars[ExecutionParameters::MAX_ARITY];
                    int32_t bvN = 0;
                    for (int32_t i = 0; i < bodyArgN; ++i) {
                        const StrSpan& arg = bodyArgs[i];
                        if (!sortedSpansContain(uSigArgs, uSigN, arg))
                            insertSortedUniqueSpan(boundVars, bvN, ExecutionParameters::MAX_ARITY, arg,
                                "expandSignatureForIntegrationScratch: bound variable count exceeds MAX_ARITY");
                    }
                    assert(bvN > 0
                        && "Existence must have at least one bound variable after expansion for integration");

                    bool allPi = true;
                    for (int32_t i = 0; i < bvN; ++i) {
                        if (!startsWithSpan(boundVars[i], "pi_lev_", 7)) {
                            allPi = false;
                            break;
                        }
                    }
                    if (hasPiBoundVars) *hasPiBoundVars = allPi;

                    if (allPi) {
                        const ScratchString headVars = buildAtomWithArgsScratch(
                            arena, StrSpan("!(>[", 4), boundVars, bvN, StrSpan("]", 1));
                        result = concatScratch(arena, { StrSpan(headVars), body, negatedHead, StrSpan(")", 1) });
                    } else {
                        result = concatScratch(arena, { StrSpan("(>[]", 4), body, head, StrSpan(")", 1) });
                    }
                }
            } else if (equalSpans(category, StrSpan("implication", 11))) {
                if (chainN == 0) result = modifiedSignature;
                else {
                    StrSpan chainSpans[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                    for (int32_t i = 0; i < chainN - 1; ++i) chainSpans[i] = StrSpan(modifiedChain[i]);
                    result = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(arena, chainSpans,
                        chainN - 1, StrSpan(modifiedChain[chainN - 1]));
                }
            } else {
                assert(false && "Forbidden category encountered in expandSignatureForIntegration.");
                return ScratchString::copyFrom(arena, cleanSignature.ptr, cleanSignature.len);
            }

            // 4-6. Token walk + final u_-strip == stripUPrefixASTScratch verbatim.
            return gl::DefinitionExpansion::stripUPrefixASTScratch(arena, StrSpan(result));
        }

/// @brief Scratch twin of @ref buildIntegrationInstruction — build the
        ///        integration instruction's history + hash forms on @p arena, with
        ///        no heap `std::string` / `std::pair`.
        ///
        /// @details
        /// Byte-for-byte the oracle: the HASH form is
        /// `reconstructImplicationForIntegrationScratch` (@p outHash); the HISTORY
        /// form is `gl::DefinitionExpansion::stripUPrefixASTScratch(hash)` then, on a `(>[` head whose bound
        /// var is NOT `pi_lev_`, the outermost `(>[...]` collapses to `(>[]`
        /// (@p outHistory). Both fields byte-identical to the heap pair.
        ///
        /// @param arena      Scratch arena receiving both results.
        /// @param elements   The premise spans.
        /// @param elemN      Number of premises.
        /// @param signature  The consequent span.
        /// @param outHistory Filled with the history form (pi_lev_ kept, else stripped).
        /// @param outHash    Filled with the hash form (u_-preserved implication).
        /// @invariant Both outputs byte-identical to `buildIntegrationInstruction`;
        ///            mints into no interner.
        /// @see buildIntegrationInstruction (the retained heap oracle),
        ///      reconstructImplicationForIntegrationScratch, stripUPrefixASTScratch.
/// @return The constructed result through the documented output.
void buildIntegrationInstructionScratch(ScratchArena& arena,
            const StrSpan* elements, int32_t elemN, StrSpan signature,
            ScratchString& outHistory, ScratchString& outHash) {
            const ScratchString implication =
                reconstructImplicationForIntegrationScratch(arena, elements, elemN, signature);
            outHash = implication;
            outHistory = collapseNonPiBinderScratch(arena,
                gl::DefinitionExpansion::stripUPrefixASTScratch(arena, StrSpan(implication)));
        }

/// @brief Expand one filled integration compact into the premises and the
        ///        head of its rule, in `u_`-prefixed instruction form.
        ///
        /// @details
        /// The compact names an implication entity of the registry — an entry
        /// of some entity's integration set
        /// (D-503) whose owner tokens were filled
        /// with the instance's `u_`-prefixed arguments. The entity's elements
        /// are substituted in one token-boundary pass: every signature formal
        /// by the compact's argument at the same position, every bound
        /// placeholder (an element argument that is not a formal) by a fresh
        /// `pi_lev_<level>_<n>` name taken from the block's name counter, the
        /// names `prepareIntegrationCore` gives a definition's witnesses. A
        /// placeholder never meets an instance argument, so repeated and
        /// canonical arguments expand as they stand. The last element is the
        /// head; the others are the premises in stored order.
        ///
        /// @param arena      Scratch arena receiving the expanded elements.
        /// @param compact    The filled compact `(implication<N>[u_…])`.
        /// @param mb         The owning block: its level and name counter
        ///                   (advanced by one per placeholder).
        /// @param premises   Out: the premises (spans onto @p arena).
        /// @param premiseCap Capacity of @p premises; overflow asserts.
        /// @param head       Out: the head (span onto @p arena).
        /// @return The number of premises.
        /// @invariant 0% heap: stack pairs, fresh names and results on @p arena;
        ///            the registry is read only.
        /// @see IntegrationRuleCompiler::expandIntegrationCompact (the
        ///      compile-side twin), buildIntegrationInstructionScratch.
int32_t expandIntegrationCompactScratch(ScratchArena& arena, StrSpan compact, Memory& mb,
            StrSpan* premises, int32_t premiseCap, StrSpan& head) const {
            const StaticLogicalEntity* le = this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(compact));
            assert(le != nullptr && le->category == EntityCategory::Implication && le->elements.size() >= 2
                && "expandIntegrationCompactScratch: a compact must name an implication entity");
            StrSpan formals[ExecutionParameters::MAX_ARITY];
            const int32_t formalN = getArgsSpans(le->signature, formals, ExecutionParameters::MAX_ARITY);
            StrSpan actuals[ExecutionParameters::MAX_ARITY];
            const int32_t actualN = getArgsSpans(compact, actuals, ExecutionParameters::MAX_ARITY);
            assert(formalN == actualN && "expandIntegrationCompactScratch: compact arity differs from its entity");
            StrReplacement pairs[ExecutionParameters::MAX_ARITY + ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t pairN = 0;
            for (int32_t i = 0; i < formalN; ++i) pairs[pairN++] = StrReplacement{ formals[i], actuals[i] };
            for (const StrSpan& element : le->elements) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(element, args, ExecutionParameters::MAX_ARITY);
                for (int32_t a = 0; a < argN; ++a) {
                    if (replacementPairsContainKey(pairs, pairN, args[a])) continue;
                    assert(pairN < ExecutionParameters::MAX_ARITY + ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                        && "expandIntegrationCompactScratch: bound placeholders exceed the cap");
                    pairs[pairN++] = StrReplacement{ args[a],
                        mintFreshNameScratch(arena, "pi_lev_", mb.level, mb.startIntPi) };
                }
            }
            const int32_t elementN = le->elements.size();
            assert(elementN - 1 <= premiseCap && "expandIntegrationCompactScratch: premise count exceeds the cap");
            for (int32_t e = 0; e + 1 < elementN; ++e)
                premises[e] = StrSpan(replaceKeysScratch(arena, le->elements[e], pairs, pairN));
            head = StrSpan(replaceKeysScratch(arena, le->elements.back(), pairs, pairN));
            return elementN - 1;
        }
private:
/// @brief Format a fresh `"<prefix><level>_<counter>"` identifier onto @p arena and bump @p counter.
/// @details Prints digits unconditionally via `std::snprintf`; when @p level is negative (for unlevelled test or root blocks), omits the level digits identically across integration-core, renaming, and compact-expansion callers.
/// @param arena   String-tier scratch arena receiving the identifier bytes.
/// @param prefix  Identifier stem (such as `"pi_lev_"` or `"repl_lev_"`).
/// @param level   Owning block level (omitted when negative).
/// @param counter Monotonic per-block sequence counter; incremented on each call.
/// @return Non-owning span referencing the newly allocated identifier on @p arena.
/// @invariant Mints into no interner; asserts non-negative counter and formatted buffer fit.
static inline StrSpan mintFreshNameScratch(ScratchArena& arena, const char* prefix, int level, int& counter) {
    assert(counter >= 0 && "mintFreshNameScratch: negative counter");
    char buf[64];
    const int len = level < 0
        ? std::snprintf(buf, sizeof(buf), "%s_%d", prefix, counter)
        : std::snprintf(buf, sizeof(buf), "%s%d_%d", prefix, level, counter);
    assert(len > 0 && len < static_cast<int>(sizeof(buf)));
    ++counter;
    return StrSpan(ScratchString::copyFrom(arena, buf, len));
}

/// @brief Collapse non-`pi_lev_` outermost `(>[...]` binder lists to `(>[]`.
/// @details Scans `(>[` up to the first `]` strictly after index three; when the leading binder prefix is not `pi_lev_`, rebuilds `(>[]` plus trailing text on @p arena via `concatScratch`.
/// @param arena      Scratch arena receiving the rewritten implication when collapsed.
/// @param expression Implication string to inspect.
/// @return Collapsed `ScratchString`, or @p expression unchanged.
/// @invariant Zero heap; mints into no interner.
static inline ScratchString collapseNonPiBinderScratch(ScratchArena& arena, const ScratchString& expression) {
    const StrSpan s(expression);
    if (s.len > 3 && s.ptr[0] == '(' && s.ptr[1] == '>' && s.ptr[2] == '[') {
        int32_t be = -1;
        for (int32_t p = 3; p < s.len; ++p)
            if (s.ptr[p] == ']') { be = p; break; }
        if (be > 3 && !startsWithSpan(StrSpan(s.ptr + 3, be - 3), "pi_lev_", 7))
            return concatScratch(arena, { StrSpan("(>[]", 4), StrSpan(s.ptr + be + 1, s.len - (be + 1)) });
    }
    return expression;
}

const CompiledDefinitionRegistry& definitions;
};
}
