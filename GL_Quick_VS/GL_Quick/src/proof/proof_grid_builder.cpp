/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../logical_block/statement_registry_operations.hpp"
#include "proof_grid_builder.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../compiler/existence_rule_compiler.hpp"
#include <string_view>
#include "../infra/diagnostics_log.hpp"
#include "or_theorem_builder.hpp"
#include "../logical_block/block_mail_processor.hpp"
#include "../logical_block/theorem_store.hpp"
#include "../logical_block/shared_fact_store.hpp"
#include "variable_copy_detector.hpp"
#include "../memory_infra/rule_index_staging.hpp"
#include "../memory_infra/scratch_arena.hpp"
#include "../memory_infra/ram_budget.hpp"
#include "../memory_infra/deload_disk_budget.hpp"
#include "../memory_infra/lb_deload.hpp"
#include <unordered_map>
namespace gl {
/// @brief Bind the proof grid builder operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param anchorInfo Borrowed ce::AnchorInfo interface or state; must outlive this component.
/// @param anchorScopeQueries Borrowed AnchorScopeQueries interface or state; must outlive this component.
/// @param blockIdentity Borrowed LogicBlockIdentity interface or state; must outlive this component.
/// @param body Borrowed Memory interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param hashRuleInstaller Borrowed HashRuleInstaller interface or state; must outlive this component.
/// @param implicationSubproofs Borrowed ImplicationSubproofs interface or state (the step-head reductio
///        of a step block's setup); must outlive this component.
/// @param inductionUsefulness Borrowed InductionUsefulness interface or state; must outlive this component.
/// @param integrationProcessor Borrowed IntegrationProcessor interface or state; must outlive this component.
/// @param lbStore Borrowed LbStore interface or state; must outlive this component.
/// @param mailLog Borrowed MailLog interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param permanentBodies Borrowed std::vector interface or state; must outlive this component.
/// @param scopeTypes Borrowed ScopeTypeResolver interface or state; must outlive this component.
/// @param simpleMapStore Borrowed SimpleMapStore interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param theoremPublisher Borrowed TheoremPublisher interface or state; must outlive this component.
/// @param theoremStore The theorem store `destroyGrid` releases with the grid; must outlive this component.
/// @return None; construction binds the supplied references.
ProofGridBuilder::ProofGridBuilder(AdmissionMemory& admissionMemory, const ce::AnchorInfo& anchorInfo, AnchorScopeQueries& anchorScopeQueries, LogicBlockIdentity& blockIdentity, Memory& body, const CompiledDefinitionRegistry& definitions, HashRuleInstaller& hashRuleInstaller, ImplicationSubproofs& implicationSubproofs, InductionUsefulness& inductionUsefulness, IntegrationProcessor& integrationProcessor, LbStore& lbStore, MailLog& mailLog, const ProverParameters& parameters, std::vector<Memory*>& permanentBodies, ScopeTypeResolver& scopeTypes, SimpleMapStore& simpleMapStore, StatementMemory& statementMemory, TheoremPublisher& theoremPublisher, TheoremStore& theoremStore) : admissionMemory(admissionMemory), anchorInfo(anchorInfo), anchorScopeQueries(anchorScopeQueries), blockIdentity(blockIdentity), body(body), definitions(definitions), hashRuleInstaller(hashRuleInstaller), implicationSubproofs(implicationSubproofs), inductionUsefulness(inductionUsefulness), integrationProcessor(integrationProcessor), lbStore(lbStore), mailLog(mailLog), parameters(parameters), permanentBodies(permanentBodies), scopeTypes(scopeTypes), simpleMapStore(simpleMapStore), statementMemory(statementMemory), theoremPublisher(theoremPublisher), theoremStore(theoremStore) {}



/// @brief The arguments a weak induction hypothesis on @p digit keeps fixed.
///
/// @details
/// A value that changes with the induction variable is never fixed
/// (D-1012). The varying arguments start
/// as @p digit and @p freeDigits; over the operator premises of the chain
/// (their configured inputs, combinable free `(1)` parameters via
/// `ScopeTypeResolver::isFreeNumericParamSlot`, and outputs; the head takes no part)
/// a premise with a varying driving slot makes its outputs vary, to a fixpoint. The fixed
/// arguments are the conjecture's digit arguments that do not vary, closed
/// forward: an operator premise whose driving slots are all fixed fixes
/// its configured outputs, except an output that varies. A conflict is a
/// premise whose driving slots are all fixed (in the fixed set or arguments
/// of the anchor, D-1145) and whose output
/// varies: it would fix a value that changes, so its non-anchor driving slots
/// change too. The first conflict in chain order makes its driving slots that
/// are not arguments of the anchor vary, and the computation repeats until no
/// conflict is left. A premise whose driving slots are only partly fixed
/// changes nothing.
///
/// Everything not fixed is universal in the hypothesis; that is sound,
/// because the step block proves its goal for arbitrary values of every
/// non-anchor argument it leaves universal. A twin partner of @p digit is
/// passed in @p freeDigits, so the hypothesis is universal in it (D-587).
///
/// @param theorem    The canonical compiled conjecture.
/// @param digit      The induction variable.
/// @param freeDigits Digit arguments the hypothesis leaves universal.
/// @return The fixed arguments, ascending.
/// @invariant Reads the compiled configuration only; writes nothing.
/// @invariant No returned argument is @p digit, a member of @p freeDigits or
///            an argument that varies with them.
/// @see createAuxyImplication, twinInductionPartners.
std::set<std::string>
ProofGridBuilder::findImmutableArgs(const std::string& theorem,
    const std::string& digit, const std::set<std::string>& freeDigits) {
    // Disintegrate implication to a chain of left subexpressions.
    std::vector< std::tuple<
        std::string,                  // leftExpr
        std::vector<std::string>,     // args of current '>'
        std::set<std::string>         // left node arguments (unused here)
    > > tempChain;

    ce::disintegrateImplication(theorem, tempChain, this->definitions.configurations());

    // The operator premises with their configured input and output arguments,
    // and every argument of an anchor premise.
    std::vector<std::pair<std::vector<std::string>, std::vector<std::string>>> operatorPremises;
    std::set<std::string> anchorArgs;
    for (std::size_t i = 0; i < tempChain.size(); ++i) {
        const std::string& expression = std::get<0>(tempChain[i]);
        if (expression.find(this->anchorInfo.name) != std::string::npos) {
            for (const std::string& arg : ce::getArgs(expression)) anchorArgs.insert(arg);
        }
        const StrSpan coreSpan = extractExpressionSpan(StrSpan(expression));
        if (this->definitions.operatorNames().find(std::string_view(coreSpan.ptr,
                static_cast<std::size_t>(coreSpan.len))) == this->definitions.operatorNames().end()) {
            continue;
        }
        const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(coreSpan);
        assert(cfg && "findImmutableArgs: operator core must be compiled");
        const std::vector<std::string> args = ce::getArgs(expression);
        assert(cfg->arity == static_cast<int>(args.size())
            && "findImmutableArgs: operator arity mismatch");
        std::pair<std::vector<std::string>, std::vector<std::string>> premise;
        for (int idx : cfg->inputIndices) {
            assert(idx >= 0 && idx < static_cast<int>(args.size())
                && "findImmutableArgs: configured input index outside the expression");
            premise.first.push_back(args[idx]);
        }
        for (int idx = 0; idx < cfg->arity; ++idx) {
            if (!ScopeTypeResolver::isFreeNumericParamSlot(*cfg, idx)) continue;
            assert(idx < static_cast<int>(args.size())
                && "findImmutableArgs: free numeric parameter index outside the expression");
            premise.first.push_back(args[idx]);
        }
        for (int idx : cfg->outputIndices) {
            assert(idx >= 0 && idx < static_cast<int>(args.size())
                && "findImmutableArgs: configured output index outside the expression");
            premise.second.push_back(args[idx]);
        }
        operatorPremises.push_back(std::move(premise));
    }

    // The digit arguments. findDigitArgs is 0% heap (sorted-unique StrSpan
    // run); copy them into the still-heap vector.
    std::vector<std::string> digitArgs;
    StrSpan digitBuf[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    const int32_t digitN = scopeTypes.findDigitArgs(theorem, anchorInfo, digitBuf,
                                         ExecutionParameters::MAX_ADMISSION_REM_ARGS);
    for (int32_t i = 0; i < digitN; ++i)
        digitArgs.emplace_back(digitBuf[i].ptr, static_cast<std::size_t>(digitBuf[i].len));

    std::set<std::string> varying = freeDigits;
    varying.insert(digit);
    std::set<std::string> immutables;
    while (true) {
        // 1. A varying input makes the premise's outputs vary, to a fixpoint.
        bool grown = true;
        while (grown) {
            grown = false;
            for (const auto& premise : operatorPremises) {
                bool inputVaries = false;
                for (const std::string& input : premise.first) {
                    if (varying.count(input) != 0) { inputVaries = true; break; }
                }
                if (!inputVaries) continue;
                for (const std::string& output : premise.second) {
                    if (varying.insert(output).second) grown = true;
                }
            }
        }

        // 2. The fixed arguments: the digit arguments that do not vary, closed
        // forward (a premise whose inputs are all fixed fixes its outputs),
        // never adding a varying argument.
        immutables.clear();
        for (const std::string& digitArg : digitArgs) {
            if (varying.count(digitArg) == 0) immutables.insert(digitArg);
        }
        bool found = true;
        while (found) {
            found = false;
            for (const auto& premise : operatorPremises) {
                bool inputsAreImmutable = true;
                for (const std::string& input : premise.first) {
                    if (immutables.count(input) == 0) { inputsAreImmutable = false; break; }
                }
                if (!inputsAreImmutable) continue;
                for (const std::string& output : premise.second) {
                    if (varying.count(output) != 0) continue;
                    if (immutables.insert(output).second) found = true;
                }
            }
        }

        // 3. The first conflict in chain order: a premise whose configured
        // inputs are all fixed (immutable or anchor arguments,
        // D-1145) and whose output varies. Its
        // non-anchor inputs vary too, and the computation repeats; without a
        // conflict the fixed arguments are final.
        bool conflict = false;
        for (const auto& premise : operatorPremises) {
            bool outputVaries = false;
            for (const std::string& output : premise.second) {
                if (varying.count(output) != 0) { outputVaries = true; break; }
            }
            if (!outputVaries) continue;
            bool inputsAreImmutable = true;
            for (const std::string& input : premise.first) {
                if (immutables.count(input) == 0 && anchorArgs.count(input) == 0) {
                    inputsAreImmutable = false;
                    break;
                }
            }
            if (!inputsAreImmutable) continue;
            for (const std::string& input : premise.first) {
                if (anchorArgs.count(input) != 0) continue;
                if (varying.insert(input).second) conflict = true;
            }
            if (conflict) break;
        }
        if (!conflict) break;
    }

    return immutables;
}


std::vector<std::string> ProofGridBuilder::extractSubstringsForAuxy(const std::string& expr2) {
    // Lexical twin of the unanchored iterator over !?\(([^>(\[]+\[[^\]]*\])\):
    // at each '(' the [^>(\[]+ run is maximal and excludes '>','(','[', so its
    // terminator is the first such byte and the pattern then REQUIRES '[' — if
    // the terminator is '>' or '(' the attempt fails with no shorter-run retry
    // possible ('[' cannot occur inside the run); [^\]]* terminates at the
    // first ']'. One deterministic scan per attempt decides exactly what the
    // engine decides. Leftmost / resume-after-match / failed-start-advances-one;
    // a later match may START inside a failed attempt's window ("((a[b]))"
    // matches at offset 1), which the ++pos rule preserves. A '!' immediately
    // preceding the matched '(' belongs to the subexpression — a NEGATED leaf
    // premise (e.g. the OR-companion theorem's !(existence3[...]) universal)
    // must keep its negation, or the induction-hypothesis rule built from the
    // chain silently inverts that premise into an unsound positive form. The
    // whole match (WITH the leading '!' when present and the surrounding
    // parens) is pushed as a std::string — the createAuxyImplication
    // tuple-return boundary heap. THE RULE: in the burst kernel the only
    // permitted heap is the Rule-14 hashburst_trace.txt dump; this
    // tuple-return boundary heap is an OPEN violation to statify, not a
    // sanctioned island.
    const StrSpan s(expr2);
    const int32_t n = s.len;
    std::vector<std::string> out;
    int32_t pos = 0;
    while (pos < n) {
        if (s.ptr[pos] != '(') { ++pos; continue; }
        int32_t i = pos + 1;
        while (i < n && s.ptr[i] != '>' && s.ptr[i] != '(' && s.ptr[i] != '[') ++i;
        if (i - (pos + 1) < 1) { ++pos; continue; }   // [^>(\[]+ needs >= 1
        if (i >= n || s.ptr[i] != '[') { ++pos; continue; }
        int32_t j = i + 1;
        while (j < n && s.ptr[j] != ']') ++j;
        if (j >= n) { ++pos; continue; }              // no ']'
        if (j + 1 >= n || s.ptr[j + 1] != ')') { ++pos; continue; }
        const int32_t start = (pos > 0 && s.ptr[pos - 1] == '!') ? pos - 1 : pos;
        out.push_back(std::string(s.ptr + start,
            static_cast<std::size_t>(j + 1 - start + 1)));  // s[start .. j+1] inclusive
        pos = j + 2;
    }
    return out;
}


std::tuple<
    std::string,
    std::vector<std::string>,
    std::string,
    std::set<std::string>,
    std::string,
    std::string
>
ProofGridBuilder::createAuxyImplication(const std::string& expr,
    const std::string& arg,
    const std::string& recArg,
    const std::set<std::string>& digitArgs,
    const std::string& anchorName) {
    // untouchables as a sorted-unique StrSpan array (spans into digitArgs /
    // recArg / subexprs, all alive to function end); membership via
    // binary_search(compareSpans); replMap2 reuses the same run. The tuple
    // returns (chain / remainingArgsKey / subexprs) are still heap-allocated
    // (I-138) — an OPEN violation to statify, not a sanctioned "by decision"
    // carve-out. THE RULE: in the burst kernel the only permitted heap is the
    // Rule-14 hashburst_trace.txt dump.
    constexpr int kUntouchCap = 4 * ExecutionParameters::MAX_ARITY;
    StrSpan untouchables[kUntouchCap];
    int32_t untouchN = 0;
    for (const std::string& d : digitArgs) {
        assert(untouchN < kUntouchCap);
        untouchables[untouchN++] = StrSpan(d);
    }
    assert(untouchN < kUntouchCap);
    untouchables[untouchN++] = StrSpan(recArg);

    std::vector<std::string> chain;
    std::string zeroArgName;
    std::string sName;

    // replace arg -> recArg in the whole expression (value is an input slice,
    // so replaceKeysToString needs no arena)
    StrReplacement replPair[1];
    replPair[0].key = StrSpan(arg);
    replPair[0].value = StrSpan(recArg);
    const std::string replExpr = replaceKeysToString(StrSpan(expr), replPair, 1);

    // collect non-top-level subexpressions "(X[...])" with X != '>'
    const std::vector<std::string> subexprs = extractSubstringsForAuxy(replExpr);
    for (std::size_t i = 0; i < subexprs.size(); ++i) {
        const std::string& sub = subexprs[i];
        if (sub.find(anchorName) != std::string::npos) {
            StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
            const int32_t anchorN = getArgsSpans(
                StrSpan(sub), anchorArgs, ExecutionParameters::MAX_ARITY);
            // add all anchor args to untouchables (spans into the stable sub)
            for (int32_t k = 0; k < anchorN; ++k) {
                assert(untouchN < kUntouchCap);
                untouchables[untouchN++] = anchorArgs[k];
            }

            zeroArgName = anchorScopeQueries.findZeroArgNameFromAnchor(sub);
            sName = anchorScopeQueries.findSArgNameFromAnchor(sub);
        }
        else {
            chain.push_back(sub);
        }
    }

    // Sort + dedup so binary_search membership and the replMap2 walk reproduce
    // the former std::set (ascending, unique) byte-for-byte.
    std::sort(untouchables, untouchables + untouchN,
        [](const StrSpan& a, const StrSpan& b) { return compareSpans(a, b) < 0; });
    {
        int32_t w = 0;
        for (int32_t r = 0; r < untouchN; ++r) {
            if (w == 0 || !equalSpans(untouchables[w - 1], untouchables[r])) {
                untouchables[w++] = untouchables[r];
            }
        }
        untouchN = w;
    }

    // remaining_args_key: args from all but the last element of chain that intersect untouchables
    std::set<std::string> remainingArgsKey;
    if (chain.size() >= 1U) {
        for (std::size_t elementIndex = 0; elementIndex + 1 < chain.size(); ++elementIndex) {
            StrSpan elementArgs[ExecutionParameters::MAX_ARITY];
            const int32_t elementN = getArgsSpans(
                StrSpan(chain[elementIndex]), elementArgs,
                ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < elementN; ++a) {
                if (std::binary_search(untouchables, untouchables + untouchN,
                        elementArgs[a],
                        [](const StrSpan& x, const StrSpan& y) {
                            return compareSpans(x, y) < 0;
                        })) {
                    remainingArgsKey.insert(elementArgs[a].toStdString());
                }
            }
        }
    }

    // prefix all untouchables with "u_" inside chain
    if (untouchN > 0) {
        const unsigned uSlot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : scratchArenas().slotCount() - 1;
        ScratchArena& uArena = scratchArenas().forSlot(uSlot);
        ScratchScope uScope(uArena);

        // Build the "u_"+key run ONCE (fresh bytes on the string-scratch arena
        // under a ScratchScope spanning the whole chain loop), then reuse it
        // across every chain element via replaceKeysScratch.
        StrReplacement replPairs2[kUntouchCap];
        for (int32_t i = 0; i < untouchN; ++i) {
            char* v = uArena.allocBytes(2 + untouchables[i].len);
            v[0] = 'u';
            v[1] = '_';
            if (untouchables[i].len > 0) {
                std::memcpy(v + 2, untouchables[i].ptr,
                    static_cast<size_t>(untouchables[i].len));
            }
            replPairs2[i].key = untouchables[i];
            replPairs2[i].value = StrSpan(v, 2 + untouchables[i].len);
        }
        for (std::size_t i = 0; i < chain.size(); ++i) {
            chain[i] = replaceKeysScratch(
                uArena, StrSpan(chain[i]), replPairs2, untouchN).toStdString();
        }
    }

    // head is last element; chain are the preceding elements
    assert(!chain.empty());
    const std::string head = chain.back();
    chain.pop_back();

    const std::string implication = gl::ImplicationBuilder::reconstructImplication(chain, head);

    return std::make_tuple(implication, chain, head, remainingArgsKey, zeroArgName, sName);
}

/// @brief Build the strong-induction hypothesis of a conjecture for one
///        induction variable.
///
/// @details
/// The weak hypothesis (`createAuxyImplication`) is the conjecture at the
/// step block's fixed predecessor `rec`, with every other digit argument
/// fixed. The strong hypothesis is the conjecture at every smaller value:
/// a fresh universal variable `m` replaces the induction variable `n`
/// everywhere, and two leading premises bound it, written with atomic
/// expressions only — `(in3[m,x,n,+])` (some `x` with `m+x=n`) and
/// `!(=[m,n])` — so `m<n` (D-500).
/// Only `n` and the anchor arguments are fixed (`u_` prefix); every other
/// variable, digit arguments included, is universal, because the step uses
/// the hypothesis with changed arguments (G3 applies it at `(b,r)` for the
/// goal `(a,b)`). `n` occurs only in the two bounding premises.
///
/// The fresh names `m` and `x` are the two decimal names after the largest
/// decimal argument of the conjecture, so they collide with no conjecture
/// variable. The anchor is dropped from the chain, as in the weak builder;
/// the remaining-arguments key is formed by the same rule.
///
/// The product form is the strong step's multiplication catcher
/// (D-566): its bound premise is
/// `(in3[x,m,n,*])` (some `x` with `x·m=n`, `m` the second factor), the rest
/// unchanged. In a step block `n` is a successor, so `x·m=n` forces `x≥1`,
/// hence `m≤n`, and with `m≠n` again `m<n`.
///
/// @param expr       The conjecture (an implication whose first premise is the
///                   anchor).
/// @param arg        The induction variable `n` (a digit argument of @p expr).
/// @param anchorName The batch anchor's name, for example `AnchorFTA`.
/// @param product    Build the multiplication catcher instead of the sum form.
/// @return The tuple (hypothesis implication, its premise chain, its head,
///         the remaining-arguments key, the anchor's zero name, the anchor's
///         successor name) — the same shape as `createAuxyImplication`.
/// @invariant The hypothesis names `n` only in its first two premises; its
///            fixed names are exactly `n` and the anchor arguments.
/// @see createAuxyImplication, AnchorScopeQueries::findPlusArgNameFromAnchor,
///      addTheoremToMemory.
std::tuple<
    std::string,
    std::vector<std::string>,
    std::string,
    std::set<std::string>,
    std::string,
    std::string
>
ProofGridBuilder::createStrongAuxyImplication(const std::string& expr,
    const std::string& arg,
    const std::string& anchorName,
    bool product) {
    // Fresh universal names after the conjecture's largest decimal argument.
    long long maxDecimal = 0;
    bool argFound = false;
    for (const std::string& sub : extractSubstringsForAuxy(expr)) {
        for (const std::string& name : ce::getArgs(sub)) {
            if (name == arg) argFound = true;
            if (name.empty()) continue;
            bool decimal = true;
            for (const char c : name) {
                if (c < '0' || c > '9') { decimal = false; break; }
            }
            if (decimal) maxDecimal = std::max(maxDecimal, std::stoll(name));
        }
    }
    assert(argFound && "createStrongAuxyImplication: the induction variable occurs in no expression");
    const std::string boundName = std::to_string(maxDecimal + 1);
    const std::string offsetName = std::to_string(maxDecimal + 2);

    // n -> m in the whole conjecture.
    StrReplacement replPair[1];
    replPair[0].key = StrSpan(arg);
    replPair[0].value = StrSpan(boundName);
    const std::string replExpr = replaceKeysToString(StrSpan(expr), replPair, 1);

    std::set<std::string> untouchables;
    untouchables.insert(arg);
    std::vector<std::string> conjectureChain;
    std::string zeroArgName;
    std::string sName;
    std::string plusName;
    std::string timesName;
    for (const std::string& sub : extractSubstringsForAuxy(replExpr)) {
        if (sub.find(anchorName) != std::string::npos) {
            for (const std::string& anchorArg : ce::getArgs(sub)) untouchables.insert(anchorArg);
            zeroArgName = anchorScopeQueries.findZeroArgNameFromAnchor(sub);
            sName = anchorScopeQueries.findSArgNameFromAnchor(sub);
            plusName = anchorScopeQueries.findPlusArgNameFromAnchor(sub);
            timesName = anchorScopeQueries.findTimesArgNameFromAnchor(sub);
        } else {
            conjectureChain.push_back(sub);
        }
    }
    assert(!plusName.empty() && "createStrongAuxyImplication: the conjecture names no anchor");
    assert(!conjectureChain.empty() && "createStrongAuxyImplication: the conjecture has no head");

    // m<n as two atomic premises, ahead of the conjecture's own premises:
    // m+x=n, or x·m=n for the multiplication catcher.
    std::vector<std::string> chain;
    chain.reserve(conjectureChain.size() + 2);
    chain.push_back(product
        ? "(in3[" + offsetName + "," + boundName + "," + arg + "," + timesName + "])"
        : "(in3[" + boundName + "," + offsetName + "," + arg + "," + plusName + "])");
    chain.push_back("!(=[" + boundName + "," + arg + "])");
    for (const std::string& element : conjectureChain) chain.push_back(element);

    // remaining_args_key: fixed names among the premises (all but the head).
    std::set<std::string> remainingArgsKey;
    for (std::size_t elementIndex = 0; elementIndex + 1 < chain.size(); ++elementIndex) {
        for (const std::string& name : ce::getArgs(chain[elementIndex])) {
            if (untouchables.count(name) != 0) remainingArgsKey.insert(name);
        }
    }

    // Prefix the fixed names with "u_" in every element.
    std::vector<std::string> prefixedValues;
    prefixedValues.reserve(untouchables.size());
    for (const std::string& name : untouchables) prefixedValues.push_back("u_" + name);
    std::vector<StrReplacement> prefixPairs(untouchables.size());
    {
        std::size_t i = 0;
        for (const std::string& name : untouchables) {
            prefixPairs[i].key = StrSpan(name);
            prefixPairs[i].value = StrSpan(prefixedValues[i]);
            ++i;
        }
    }
    for (std::string& element : chain) {
        element = replaceKeysToString(StrSpan(element), prefixPairs.data(),
            static_cast<int32_t>(prefixPairs.size()));
    }

    const std::string head = chain.back();
    chain.pop_back();
    assert(chain.size() >= 2 && "createStrongAuxyImplication: the bounding premises lead the chain");

    const std::string implication = gl::ImplicationBuilder::reconstructImplication(chain, head);
    return std::make_tuple(implication, chain, head, remainingArgsKey, zeroArgName, sName);
}

/// @brief The lemma digits a strong step block's induction demand refuses
///        (D-502).
///
/// @details
/// A digit is a number at a slot whose configured definition set is `(1)`,
/// an element of N: the conjecture's own element variables and the anchor's
/// constants. The demand serves only the lemma's input values and combinable
/// free numeric parameter slots: a digit is allowed when it fills a configured
/// input slot (`CoreExpressionConfig::inputIndices`) or a combinable free `(1)`
/// parameter slot (`ScopeTypeResolver::isFreeNumericParamSlot`) of a
/// non-anchor premise or of the head; every other digit is refused. `rec` is
/// never a lemma digit and is refused by `hasOnlyInductionDigits` itself; sets
/// and operators are no digits and pass. A premise or head without a
/// configuration contributes nothing. For G3 (`coprime(a,b) -> bez1(a,b)`) the
/// inputs are a and b, and zero (a non-combinable parameter of `coprime`), one
/// (a non-combinable parameter of `bez1`) and two (in the anchor only) are
/// refused.
///
/// @param premises The conjecture's premise chain, the anchor premise
///                 included (compiled form).
/// @param head     The conjecture's head.
/// @param out      Receives the refused digits, ascending.
/// @param cap      Capacity of @p out (asserted, never truncated).
/// @return Number of refused digits written.
/// @invariant Reads configurations only; mints nothing; no heap.
/// @see hasOnlyInductionDigits, addTheoremToMemory,
///      AdmissionMemory::isAdmittedIntegrationDouble.
int32_t ProofGridBuilder::inductionParameterDigits(const std::vector<std::string>& premises,
            const std::string& head, int32_t* out, int32_t cap) const {
    assert(cap >= 0 && (cap == 0 || out != nullptr)
        && "inductionParameterDigits: an output without storage");
    int32_t elements[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    int32_t elementCount = 0;
    int32_t inputs[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    int32_t inputCount = 0;
    const auto add = [](int32_t* values, int32_t& count, int32_t value) {
        for (int32_t i = 0; i < count; ++i)
            if (values[i] == value) return;
        assert(count < ExecutionParameters::MAX_ADMISSION_REM_ARGS
            && "inductionParameterDigits: digit count exceeds cap");
        values[count++] = value;
    };
    const int32_t leafCount = static_cast<int32_t>(premises.size()) + 1;
    for (int32_t e = 0; e < leafCount; ++e) {
        const StrSpan leaf = e + 1 < leafCount ? StrSpan(premises[static_cast<std::size_t>(e)]) : StrSpan(head);
        const StrSpan core = extractExpressionUniversalSpan(leaf);
        const StaticCoreConfig* config = this->definitions.staticImage().coreConfig(core);
        if (config == nullptr) continue;
        const bool anchor = equalSpans(core, StrSpan(this->anchorInfo.name));
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t count = getArgsSpans(leaf, arguments, ExecutionParameters::MAX_ARITY);
        for (int32_t i = 0; i < count; ++i) {
            int value = 0;
            const bool number = parseDigitRunToInt(arguments[i].ptr, arguments[i].len, value);
            assert(number && "inductionParameterDigits: a compiled lemma names its arguments by numbers");
            (void)number;
            const StaticDefSetEntry* definition = StaticDefinitionImage::findDefinitionSet(config, i + 1);
            assert(definition != nullptr && "inductionParameterDigits: every configured slot has a definition set");
            if (equalSpans(definition->pattern, StrSpan("(1)", 3))) add(elements, elementCount, value);
            if (anchor) continue;
            for (const int32_t input : config->inputIndices)
                if (input == i) add(inputs, inputCount, value);
            if (ScopeTypeResolver::isFreeNumericParamSlot(*config, i))
                add(inputs, inputCount, value);
        }
    }
    std::sort(elements, elements + elementCount);
    int32_t written = 0;
    for (int32_t i = 0; i < elementCount; ++i) {
        bool input = false;
        for (int32_t k = 0; k < inputCount && !input; ++k) input = inputs[k] == elements[i];
        if (input) continue;
        assert(written < cap && "inductionParameterDigits: refused digits exceed the output capacity");
        out[written++] = elements[i];
    }
    return written;
}

/// @brief Whether a lemma admits a strong triad on one of its induction
///        variables (D-594).
///
/// @details
/// The strong hypothesis states the lemma at every smaller value m with
/// every other variable universal; it serves the step only where what the
/// premises demand of the induction variable carries over to m. Every
/// non-anchor premise that contains @p variable must therefore have one of
/// four shapes:
/// - a property: every other argument is an argument of the anchor premise;
/// - a relation: exactly one other non-anchor argument, itself one of
///   @p inductionVariables;
/// - a set membership `(in[variable, S])`: positive `in` with @p variable
///   at the element slot (slot 0) and a single other non-anchor set argument;
/// - a set operator: every other non-anchor argument sits at a slot the
///   element's configuration lists as uniquely definable
///   (`CoreExpressionConfig::uniquelyDefinableIndices`) and types as a set
///   of numbers (definition set `P(1)`), as the divisor set of a number.
///
/// In addition no element of the lemma, premises and head, may be an
/// operator whose configured output slot is typed other than `P(1)`.
/// Premises that do not contain @p variable are free; an element without a
/// configuration is neither an operator nor a set operator.
///
/// @param premises               The conjecture's premise chain, the anchor
///                               premise included (compiled form).
/// @param head                   The conjecture's head.
/// @param variable               The induction variable of the strong triad.
/// @param inductionVariables     Every induction variable of the lemma
///                               (`ScopeTypes::findDigitArgs`).
/// @param inductionVariableCount Number of @p inductionVariables.
/// @return True iff the strong triad on @p variable may be built.
/// @invariant Reads configurations only; mints nothing; no heap.
/// @see addTheoremToMemory, inductionParameterDigits,
///      ScopeTypes::findDigitArgs.
bool ProofGridBuilder::strongInductionEligible(const std::vector<std::string>& premises,
            const std::string& head, StrSpan variable,
            const StrSpan* inductionVariables, int32_t inductionVariableCount) const {
    assert(inductionVariableCount >= 0 && (inductionVariableCount == 0 || inductionVariables != nullptr)
        && "strongInductionEligible: induction variables without storage");
    // The definition set a configuration gives the argument at position slot.
    const auto definitionSetIs = [](const ce::CoreExpressionConfig& config, int32_t slot, const char* pattern) {
        for (const auto& entry : config.definitionSets) {
            int key = 0;
            const bool decimal = parseDigitRunToInt(entry.first.data(),
                static_cast<int32_t>(entry.first.size()), key);
            assert(decimal && "strongInductionEligible: definition slot key must be decimal");
            (void)decimal;
            if (key == slot + 1) return entry.second.first == pattern;
        }
        assert(false && "strongInductionEligible: every configured slot has a definition set");
        return false;
    };
    // The arguments of the anchor premise: the values every lemma shares.
    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
    int32_t anchorN = 0;
    for (const std::string& premise : premises)
        if (equalSpans(extractExpressionUniversalSpan(StrSpan(premise)), StrSpan(this->anchorInfo.name)))
            anchorN = getArgsSpans(StrSpan(premise), anchorArgs, ExecutionParameters::MAX_ARITY);
    assert(anchorN > 0 && "strongInductionEligible: the lemma has its anchor premise");
    const auto isAnchorArg = [&](StrSpan argument) {
        for (int32_t i = 0; i < anchorN; ++i)
            if (equalSpans(anchorArgs[i], argument)) return true;
        return false;
    };
    const auto isInductionVariable = [&](StrSpan argument) {
        for (int32_t i = 0; i < inductionVariableCount; ++i)
            if (equalSpans(inductionVariables[i], argument)) return true;
        return false;
    };
    const int32_t leafCount = static_cast<int32_t>(premises.size()) + 1;
    for (int32_t e = 0; e < leafCount; ++e) {
        const bool isHead = e + 1 == leafCount;
        const StrSpan leaf = isHead ? StrSpan(head) : StrSpan(premises[static_cast<std::size_t>(e)]);
        const StrSpan core = extractExpressionUniversalSpan(leaf);
        if (equalSpans(core, StrSpan(this->anchorInfo.name))) continue;
        const ce::CoreExpressionConfig* config = this->definitions.coreConfig(core);
        // No operator whose output is not a set of numbers.
        if (config != nullptr)
            for (const int output : config->outputIndices)
                if (!definitionSetIs(*config, output, "P(1)")) return false;
        if (isHead) continue;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t count = getArgsSpans(leaf, arguments, ExecutionParameters::MAX_ARITY);
        bool holdsVariable = false;
        for (int32_t i = 0; i < count && !holdsVariable; ++i) holdsVariable = equalSpans(arguments[i], variable);
        if (!holdsVariable) continue;
        // The other non-anchor arguments decide the shape.
        StrSpan other;
        int32_t distinctOthers = 0;
        bool setOperator = config != nullptr;
        for (int32_t i = 0; i < count; ++i) {
            if (equalSpans(arguments[i], variable) || isAnchorArg(arguments[i])) continue;
            if (distinctOthers == 0) {
                other = arguments[i];
                distinctOthers = 1;
            } else if (!equalSpans(arguments[i], other)) {
                distinctOthers = 2;
            }
            if (!setOperator) continue;
            bool uniquelyDefined = false;
            for (const int index : config->uniquelyDefinableIndices) uniquelyDefined = uniquelyDefined || index == i;
            setOperator = uniquelyDefined && definitionSetIs(*config, i, "P(1)");
        }
        if (distinctOthers == 0) continue;                                   // property
        if (distinctOthers == 1 && isInductionVariable(other)) continue;     // relation
        if (distinctOthers == 1 && leaf.len > 0 && leaf.ptr[0] == '('
            && equalSpans(core, StrSpan("in", 2))
            && count == 2 && equalSpans(arguments[0], variable)) continue;   // set membership
        if (setOperator) continue;                                           // set operator
        return false;
    }
    return true;
}

namespace {
constexpr int32_t kTransferPremises = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
constexpr int32_t kTransferArity = ExecutionParameters::MAX_ARITY;

struct TransferCalculation {
    int32_t premise;
    int32_t slot;
    StrSpan result;
};

struct TransferRecipe {
    int32_t guard;
    int32_t calculationCount;
    TransferCalculation calculations[kTransferPremises];
};

/// @brief Select transfer properties and their prerequisite calculations.
///
/// @details Track first bindings and positive operator outputs separately.
/// A dependence walk follows first bindings as well as operator outputs, so
/// a value can change with the index without having a reconstructible value.
/// A second walk starts at the index and orders single-producer calculations
/// only after their changing inputs are available. Each property retains just
/// the calculations that supply its tested argument.
///
/// @param premises The compiled premise chain, starting at its anchor.
/// @param variable The otherwise eligible weak-induction digit.
/// @param anchorName The batch's configured anchor name.
/// @param definitions The compiled configuration and entities.
/// @param recipes Receives one recipe per distinct guard, in premise order.
/// @return Number of recipes written.
/// @invariant Reads only the premise chain and registry. Uses bounded stack
///            storage. Result spans borrow the premise strings.
/// @see ProofGridBuilder::weakTransferChecks.
int32_t describeWeakTransfers(const std::vector<std::string>& premises, StrSpan variable,
        StrSpan anchorName, const CompiledDefinitionRegistry& definitions, TransferRecipe* recipes) {
    assert(!premises.empty() && premises.size() <= kTransferPremises);
    const auto premiseCount = static_cast<int32_t>(premises.size());
    struct Argument {
        StrSpan name;
        int32_t firstPremise;
        int32_t producer = -1;
        bool ambiguous = false;
        bool varies = false;
        bool reached = false;
    };
    struct Premise {
        const ce::CoreExpressionConfig* config = nullptr;
        int32_t arguments[kTransferArity];
        int32_t arity;
        bool outputs[kTransferArity]{};
        bool declaredInput[kTransferArity]{};
        int32_t calculationSlot = -1;
        int32_t propertySlot = -1;
    };
    Argument values[kTransferPremises * kTransferArity];
    Premise facts[kTransferPremises];
    int32_t valueCount = 0;
    int32_t index = -1;
    for (int32_t i = 0; i < premiseCount; ++i) {
        const StrSpan text(premises[i]);
        Premise& fact = facts[i];
        StrSpan args[kTransferArity];
        fact.arity = getArgsSpans(text, args, kTransferArity);
        for (int32_t a = 0; a < fact.arity; ++a) {
            assert(!args[a].empty());
            int32_t id = 0;
            while (id < valueCount && !equalSpans(values[id].name, args[a])) ++id;
            if (id == valueCount) {
                assert(valueCount < kTransferPremises * kTransferArity);
                values[valueCount++] = Argument{ args[a], i };
                if (equalSpans(args[a], variable)) index = id;
            }
            fact.arguments[a] = id;
        }

        StrSpan core;
        int32_t negation = 0;
        int32_t flatArity = 0;
        const bool flat = SharedFactStore::flatAtom(text, negation, core, args, flatArity);
        if (i == 0) {
            assert(flat && negation == 0 && equalSpans(core, anchorName) && index < 0);
            continue;
        }
        if (!flat || negation != 0) continue;
        assert(flatArity == fact.arity);
        const std::string_view name(core.ptr, static_cast<std::size_t>(core.len));
        const bool isOperator = definitions.operatorNames().count(name) != 0;
        const bool configured = definitions.configuredNames().count(name) != 0;
        const auto* config = definitions.coreConfig(core);
        assert((!configured && !isOperator) || config != nullptr);
        if (config == nullptr) continue;
        fact.config = config;
        assert(config->arity == fact.arity);
        for (const int32_t slot : config->inputIndices) {
            assert(slot >= 0 && slot < fact.arity);
            const int32_t id = fact.arguments[slot];
            for (int32_t a = 0; a < fact.arity; ++a) {
                if (fact.arguments[a] == id) fact.declaredInput[a] = true;
            }
        }
        for (const int32_t slot : config->outputIndices) {
            assert(slot >= 0 && slot < fact.arity);
            fact.outputs[slot] = true;
            Argument& output = values[fact.arguments[slot]];
            if (output.producer < 0) output.producer = i;
            else if (premises[output.producer] != premises[i]) output.ambiguous = true;
        }
        for (const int32_t slot : config->uniquelyDefinableIndices) assert(slot >= 0 && slot < fact.arity);
        if (isOperator && config->outputIndices.size() == 1 && !config->inputIndices.empty()) {
            const int32_t slot = config->outputIndices.front();
            if (std::find(config->uniquelyDefinableIndices.begin(),
                    config->uniquelyDefinableIndices.end(), slot) != config->uniquelyDefinableIndices.end()) {
                fact.calculationSlot = slot;
            }
        }
        if (configured && config->inputIndices.size() == 1 && config->outputIndices.empty()) {
            const LogicalEntity* property = definitions.compiledEntity(core);
            assert(property != nullptr);
            if (property->category != "atomic") fact.propertySlot = config->inputIndices.front();
        }
    }
    if (index < 0) return 0;
    values[index].varies = true;
    values[index].reached = true;

    // A premise first introducing an object can make that object depend on
    // the index even when its configuration declares no output for it.
    // Declared inputs are given, including an input first bound in an
    // application or relation, unless another premise makes it vary.
    for (bool changed = true; changed;) {
        changed = false;
        for (int32_t i = 1; i < premiseCount; ++i) {
            const Premise& fact = facts[i];
            bool usesVaryingArgument = false;
            for (int32_t a = 0; a < fact.arity; ++a) {
                if (!fact.outputs[a] && values[fact.arguments[a]].varies) usesVaryingArgument = true;
            }
            if (!usesVaryingArgument) continue;
            for (int32_t a = 0; a < fact.arity; ++a) {
                Argument& value = values[fact.arguments[a]];
                const bool newConstruction = value.firstPremise == i && !fact.declaredInput[a];
                if (value.firstPremise != 0 && !value.varies && (fact.outputs[a] || newConstruction)) {
                    value.varies = true;
                    changed = true;
                }
            }
        }
    }

    int32_t orderedCalculations[kTransferPremises];
    int32_t calculationCount = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (int32_t i = 1; i < premiseCount; ++i) {
            const Premise& fact = facts[i];
            if (fact.calculationSlot < 0) continue;
            Argument& value = values[fact.arguments[fact.calculationSlot]];
            if (!value.varies || value.reached || value.ambiguous || value.producer != i) continue;
            bool hasReachedInput = false;
            for (const int32_t slot : fact.config->inputIndices) {
                hasReachedInput = hasReachedInput || values[fact.arguments[slot]].reached;
            }
            if (!hasReachedInput) continue;
            bool ready = true;
            for (int32_t a = 0; a < fact.arity; ++a) {
                const Argument& argument = values[fact.arguments[a]];
                if (a != fact.calculationSlot && argument.varies && !argument.reached) ready = false;
            }
            if (!ready) continue;
            value.reached = true;
            assert(calculationCount < kTransferPremises);
            orderedCalculations[calculationCount++] = i;
            changed = true;
        }
    }

    int32_t recipeCount = 0;
    for (int32_t i = 1; i < premiseCount; ++i) {
        const Premise& fact = facts[i];
        if (fact.propertySlot < 0) continue;
        const int32_t tested = fact.arguments[fact.propertySlot];
        if (!values[tested].reached) continue;
        bool hasSameParameters = true;
        for (int32_t a = 0; a < fact.arity; ++a) {
            const Argument& parameter = values[fact.arguments[a]];
            if (a != fact.propertySlot && (parameter.varies || parameter.firstPremise >= i)) {
                hasSameParameters = false;
            }
        }
        if (!hasSameParameters) continue;
        bool duplicate = false;
        for (int32_t r = 0; r < recipeCount; ++r) {
            duplicate = duplicate || premises[recipes[r].guard] == premises[i];
        }
        if (duplicate) continue;

        // The calculation order is topological. Mark the guarded value's
        // prerequisites backwards, then emit each marked premise once.
        bool needed[kTransferPremises]{};
        const auto requireValue = [&](int32_t id) {
            const Argument& value = values[id];
            if (id == index || !value.varies) return;
            assert(value.reached && value.producer >= 0 && !value.ambiguous);
            needed[value.producer] = true;
        };
        requireValue(tested);
        for (int32_t c = calculationCount; c-- > 0;) {
            const int32_t source = orderedCalculations[c];
            if (!needed[source]) continue;
            const Premise& calculation = facts[source];
            for (int32_t a = 0; a < calculation.arity; ++a) {
                if (a != calculation.calculationSlot) requireValue(calculation.arguments[a]);
            }
        }
        assert(recipeCount < kTransferPremises);
        TransferRecipe& recipe = recipes[recipeCount++];
        recipe.guard = i;
        recipe.calculationCount = 0;
        for (int32_t c = 0; c < calculationCount; ++c) {
            const int32_t source = orderedCalculations[c];
            if (!needed[source]) continue;
            const Premise& calculation = facts[source];
            const int32_t result = calculation.arguments[calculation.calculationSlot];
            recipe.calculations[recipe.calculationCount++] = TransferCalculation{ source, calculation.calculationSlot, values[result].name };
        }
    }
    return recipeCount;
}
} // namespace

/// @brief Form the predecessor-transfer requests for one weak-induction digit.
///
/// @details Keep the ordinary premise names, add the predecessor relation
/// and rebuild just the calculations supporting each property. Original
/// premise strings stay at the caller's goal block. This grid-build boundary
/// owns the emitted strings, while `describeWeakTransfers` uses stack spans.
///
/// @param premises The compiled premise chain, starting at the batch anchor.
/// @param variable The otherwise eligible weak-induction digit.
/// @return The distinct transfer requests in original guard order.
/// @invariant Each request has a single fresh name per predecessor value.
/// @see describeWeakTransfers, recordTheoremSeeding.
std::vector<ProofGridBuilder::WeakTransferCheck> ProofGridBuilder::weakTransferChecks(
        const std::vector<std::string>& premises, StrSpan variable) const {
    TransferRecipe recipes[kTransferPremises];
    const int32_t recipeCount = describeWeakTransfers(premises, variable, StrSpan(anchorInfo.name), definitions, recipes);
    std::vector<WeakTransferCheck> checks;
    if (recipeCount == 0) return checks;

    StrSpan largest;
    for (const std::string& premise : premises) {
        collectExprTokens(StrSpan(premise), [&](StrSpan token) {
            if (!std::all_of(token.ptr, token.ptr + token.len, isDecimalDigitByte)) return;
            while (token.len > 1 && token[0] == '0') token = StrSpan(token.ptr + 1, token.len - 1);
            if (token.len > largest.len || (token.len == largest.len && compareSpans(token, largest) > 0)) {
                largest = token;
            }
        });
    }
    const std::string maximum = largest.empty() ? std::string("0") : largest.toStdString();
    const std::string successor = anchorScopeQueries.findSArgNameFromAnchor(premises.front());
    assert(!successor.empty());
    checks.reserve(recipeCount);
    for (int32_t r = 0; r < recipeCount; ++r) {
        const TransferRecipe& recipe = recipes[r];
        std::string decimal = maximum;
        const auto nextName = [&]() {
            for (std::size_t i = decimal.size(); i-- > 0;) {
                if (decimal[i] != '9') {
                    ++decimal[i];
                    return decimal;
                }
                decimal[i] = '0';
            }
            decimal.insert(decimal.begin(), '1');
            return decimal;
        };
        std::string freshNames[kTransferPremises + 1];
        StrReplacement replacements[kTransferPremises + 1];
        freshNames[0] = nextName();
        replacements[0] = StrReplacement{ variable, StrSpan(freshNames[0]) };
        WeakTransferCheck& check = checks.emplace_back();
        check.extraPremises.reserve(recipe.calculationCount + 1);
        check.currentCalculations.reserve(recipe.calculationCount);
        check.extraPremises.push_back("(in2[" + freshNames[0] + "," + variable.toStdString() + "," + successor + "])");
        for (int32_t c = 0; c < recipe.calculationCount; ++c) {
            const TransferCalculation& calculation = recipe.calculations[c];
            freshNames[c + 1] = nextName();
            replacements[c + 1] = StrReplacement{ calculation.result, StrSpan(freshNames[c + 1]) };
            const std::string& source = premises[calculation.premise];
            check.currentCalculations.push_back(source);
            check.extraPremises.push_back(replaceKeysToString(StrSpan(source), replacements, c + 2));
        }
        check.guard = premises[recipe.guard];
        check.target = replaceKeysToString(StrSpan(check.guard), replacements, recipe.calculationCount + 1);

        // An identical available application already gives the value of its
        // uniquely defined slot. Reuse its name in subsequent calculations.
        if (recipe.calculationCount == 0) continue;
        check.reusedPremises.reserve(recipe.calculationCount + 1);
        check.reusedPremises.push_back(check.extraPremises.front());
        bool reused = false;
        for (int32_t c = 0; c < recipe.calculationCount; ++c) {
            const TransferCalculation& calculation = recipe.calculations[c];
            const std::string copied = replaceKeysToString(StrSpan(premises[calculation.premise]), replacements, c + 2);
            const StrSpan text(copied);
            const StrSpan core = extractExpressionSpan(text);
            StrSpan args[kTransferArity];
            const int32_t arity = getArgsSpans(text, args, kTransferArity);
            const auto existingResult = [&](StrSpan fact) {
                if (fact.empty() || fact[0] == '!' || !equalSpans(extractExpressionSpan(fact), core)) return StrSpan();
                StrSpan given[kTransferArity];
                if (getArgsSpans(fact, given, kTransferArity) != arity) return StrSpan();
                for (int32_t a = 0; a < arity; ++a) {
                    if (a != calculation.slot && !equalSpans(args[a], given[a])) return StrSpan();
                }
                return given[calculation.slot];
            };
            StrSpan result = existingResult(StrSpan(check.reusedPremises.front()));
            if (!result.empty()) check.reusesPredecessorRelation = true;
            for (std::size_t i = 1; result.empty() && i < check.reusedPremises.size(); ++i) {
                result = existingResult(StrSpan(check.reusedPremises[i]));
            }
            for (const std::string& premise : premises) {
                if (!result.empty()) break;
                result = existingResult(StrSpan(premise));
            }
            if (result.empty()) {
                check.reusedPremises.push_back(copied);
            } else {
                replacements[c + 1].value = result;
                reused = true;
            }
        }
        if (reused) check.reusedTarget = replaceKeysToString(StrSpan(check.guard), replacements, recipe.calculationCount + 1);
        else check.reusedPremises.clear();
    }
    return checks;
}

namespace {
/// @brief Match one predecessor-transfer pattern against an ordinary conjecture.
///
/// @details The anchor and target bind names first. An iterative assignment
/// matches checker premises to available atoms of the same polarity, core and
/// arity. Each branch extends both directions of the name bijection and records
/// which required facts it used. Retrying rolls back only that branch's names.
///
/// @param current The waiting conjecture's premise chain, its anchor first.
/// @param transfer The property, its calculations and the predecessor facts.
/// @param premises The existing checker's premises, its anchor first.
/// @param head The existing checker's conclusion.
/// @param reuseResults Whether to reuse exact known operator values.
/// @return Whether every candidate premise is available and every required
///         transfer fact occurs under one consistent, injective renaming.
/// @invariant Reads only compiled atoms. Stack capacities follow the existing
///            maximum premise and arity bounds. Makes no heap allocations.
/// @see ProofGridBuilder::matchesWeakTransfer.
bool matchesTransferFacts(const std::vector<std::string>& current,
        const ProofGridBuilder::WeakTransferCheck& transfer, const std::vector<std::string>& premises,
        StrSpan head, bool reuseResults) {
    constexpr int32_t kMaxFacts = 2 * kTransferPremises;
    constexpr int32_t kMaxNames = (kMaxFacts + 1) * kTransferArity;
    assert(!current.empty() && current.size() <= kTransferPremises);
    assert(!premises.empty() && premises.size() <= kTransferPremises);
    struct Atom {
        StrSpan core;
        int32_t args[kTransferArity];
        int32_t count;
        bool negated;
    };
    struct Fact {
        StrSpan text;
        Atom atom;
        bool required;
    };
    StrSpan leftNames[kMaxNames], rightNames[kMaxNames];
    int32_t leftCount = 0, rightCount = 0;
    const auto parseAtom = [&](StrSpan text, StrSpan* names, int32_t& nameCount) {
        Atom atom{};
        atom.core = extractExpressionSpan(text);
        assert(!atom.core.empty() && "transfer patterns contain compiled atoms");
        atom.negated = text[0] == '!';
        StrSpan args[kTransferArity];
        atom.count = getArgsSpans(text, args, kTransferArity);
        for (int32_t a = 0; a < atom.count; ++a) {
            assert(!args[a].empty());
            int32_t id = 0;
            while (id < nameCount && !equalSpans(names[id], args[a])) ++id;
            if (id == nameCount) {
                assert(nameCount < kMaxNames);
                names[nameCount++] = args[a];
            }
            atom.args[a] = id;
        }
        return atom;
    };
    Fact facts[kMaxFacts];
    int32_t factCount = 0;
    const auto addFact = [&](StrSpan text) {
        int32_t i = 0;
        while (i < factCount && !equalSpans(facts[i].text, text)) ++i;
        if (i == factCount) {
            assert(factCount < kMaxFacts);
            facts[factCount++] = Fact{ text, parseAtom(text, leftNames, leftCount), false };
        }
        return i;
    };
    for (const std::string& premise : current) addFact(StrSpan(premise));
    int32_t missing = 0;
    const auto requireFact = [&](StrSpan text) {
        Fact& fact = facts[addFact(text)];
        if (!fact.required) {
            fact.required = true;
            ++missing;
        }
    };
    requireFact(StrSpan(transfer.guard));
    for (const std::string& premise : transfer.currentCalculations) requireFact(StrSpan(premise));
    const auto& calculations = reuseResults ? transfer.reusedPremises : transfer.extraPremises;
    for (std::size_t i = 0; i < calculations.size(); ++i) {
        const StrSpan premise(calculations[i]);
        if (reuseResults && i == 0 && transfer.reusesPredecessorRelation) addFact(premise);
        else requireFact(premise);
    }
    const int32_t count = static_cast<int32_t>(premises.size());
    if (missing > count - 1) return false;
    const Atom target = parseAtom(StrSpan(reuseResults ? transfer.reusedTarget : transfer.target),
        leftNames, leftCount);
    const Atom conclusion = parseAtom(head, rightNames, rightCount);
    Atom checker[kTransferPremises];
    for (int32_t i = 0; i < count; ++i) checker[i] = parseAtom(StrSpan(premises[i]), rightNames, rightCount);
    const auto sameCore = [](const Atom& left, const Atom& right) {
        return left.count == right.count && left.negated == right.negated && equalSpans(left.core, right.core);
    };

    int32_t leftToRight[kMaxNames], rightToLeft[kMaxNames], trail[kMaxNames];
    std::fill(leftToRight, leftToRight + leftCount, -1);
    std::fill(rightToLeft, rightToLeft + rightCount, -1);
    int32_t trailCount = 0;
    const auto bind = [&](const Atom& left, const Atom& right) {
        if (!sameCore(left, right)) return false;
        for (int32_t i = 0; i < left.count; ++i) {
            const int32_t l = left.args[i], r = right.args[i];
            if (leftToRight[l] == r) continue;
            if (leftToRight[l] != -1 || rightToLeft[r] != -1) return false;
            leftToRight[l] = r;
            rightToLeft[r] = l;
            trail[trailCount++] = l;
        }
        return true;
    };
    const auto undoBindings = [&](int32_t begin) {
        while (trailCount > begin) {
            const int32_t left = trail[--trailCount];
            rightToLeft[leftToRight[left]] = -1;
            leftToRight[left] = -1;
        }
    };
    if (!bind(facts[0].atom, checker[0]) || !bind(target, conclusion)) return false;

    int32_t order[kTransferPremises], choices[kTransferPremises];
    for (int32_t i = 1; i < count; ++i) {
        order[i] = i;
        choices[i] = 0;
        for (int32_t f = 0; f < factCount; ++f) {
            const int32_t begin = trailCount;
            if (bind(facts[f].atom, checker[i])) ++choices[i];
            undoBindings(begin);
        }
        if (choices[i] == 0) return false;
    }
    std::sort(order + 1, order + count, [&](int32_t left, int32_t right) {
        return choices[left] != choices[right] ? choices[left] < choices[right] : left < right;
    });

    int32_t used[kMaxFacts]{};
    int32_t nextFact[kTransferPremises]{}, assigned[kTransferPremises], checkpoint[kTransferPremises];
    int32_t depth = 1;
    while (true) {
        if (depth == count && missing == 0) return true;
        bool advanced = false;
        if (depth < count && missing <= count - depth) {
            const Atom& premise = checker[order[depth]];
            while (nextFact[depth] < factCount) {
                const int32_t f = nextFact[depth]++;
                const int32_t begin = trailCount;
                if (!bind(facts[f].atom, premise)) {
                    undoBindings(begin);
                    continue;
                }
                checkpoint[depth] = begin;
                assigned[depth] = f;
                if (used[f]++ == 0 && facts[f].required) --missing;
                ++depth;
                if (depth < count) nextFact[depth] = 0;
                advanced = true;
                break;
            }
        }
        if (advanced) continue;
        if (depth == 1) return false;
        --depth;
        const int32_t f = assigned[depth];
        if (--used[f] == 0 && facts[f].required) ++missing;
        undoBindings(checkpoint[depth]);
    }
}
} // namespace

/// @brief Find whether an existing conjecture rounds out a transfer request.
///
/// @details Match complete atoms with consistent, injective variable names.
/// A checker may use any subset of the surrounding context that contains the
/// required transfer facts. An alternate pattern can use a value already
/// determined by an identical operator application in the available context.
///
/// @param current Premises of the ordinary conjecture, with the anchor first.
/// @param transfer The analyzed guard and predecessor calculation pattern.
/// @param premises Premises of a candidate checker, with the anchor first.
/// @param head The candidate checker's conclusion.
/// @return True when a complete match exists.
/// @invariant Reads only the supplied pattern and compiled atoms.
/// @see weakTransferChecks, matchesTransferFacts.
bool ProofGridBuilder::matchesWeakTransfer(const std::vector<std::string>& current, const WeakTransferCheck& transfer,
        const std::vector<std::string>& premises, StrSpan head) {
    return matchesTransferFacts(current, transfer, premises, head, false) ||
        (!transfer.reusedTarget.empty() && matchesTransferFacts(current, transfer, premises, head, true));
}

/// @brief Index existing checker conjectures before scheduling either induction kind.
///
/// @details Each positive property head has a list of ordinary conjectures.
/// For each eligible weak digit, look up all its guards in that list and
/// retain the matched ordinary row identities. A matching row is a checker
/// throughout grid registration, even when it follows its subscriber.
///
/// @param conjectures The canonically compiled ordinary batch rows.
/// @param dependencies Receives batch-local checker identities.
/// @return One row plan per conjecture, in input order.
/// @invariant Reads only formulas and configuration. Registers no proof work.
/// @see matchesWeakTransfer, recordTheoremSeeding.
std::vector<ProofGridBuilder::WeakTransferRowPlan> ProofGridBuilder::planWeakTransfers(
        const std::vector<std::string>& conjectures, Dependencies& dependencies) {
    std::vector<WeakTransferRowPlan> plans(conjectures.size());
    if (!parameters.weak_induction || parameters.compressor_mode) return plans;

    struct Row {
        std::vector<std::string> premises;
        std::string head;
    };
    std::vector<Row> rows;
    rows.reserve(conjectures.size());
    std::map<std::string, std::vector<std::size_t>, std::less<>> byCore;
    for (const std::string& conjecture : conjectures) {
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
        std::string head = ce::disintegrateImplication(conjecture, links, definitions.configurations());
        const std::size_t i = rows.size();
        Row& row = rows.emplace_back();
        row.head = std::move(head);
        row.premises.reserve(links.size());
        for (auto& link : links) row.premises.push_back(std::move(std::get<0>(link)));
        assert(!row.head.empty());
        if (row.head.front() == '!') continue;
        const StrSpan core = extractExpressionSpan(StrSpan(row.head));
        const auto* config = definitions.coreConfig(core);
        if (config != nullptr && config->inputIndices.size() == 1 && config->outputIndices.empty()) {
            byCore[core.toStdString()].push_back(i);
        }
    }

    std::map<std::string, std::size_t> checkerIds;
    for (std::size_t i = 0; i < conjectures.size(); ++i) {
        const std::string& conjecture = conjectures[i];
        const Row& row = rows[i];
        StrSpan digits[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t count = scopeTypes.findDigitArgs(conjecture, anchorInfo, digits, ExecutionParameters::MAX_ADMISSION_REM_ARGS);
        if (count == 0) continue;
        const auto twins = twinInductionPartners(conjecture, digits, count);
        std::set<std::string> partners;
        for (const auto& pair : twins) partners.insert(pair.second);
        for (int32_t d = 0; d < count; ++d) {
            const StrSpan digit = digits[d];
            if (scopeTypes.occursAtNoInductionSlot(StrSpan(conjecture), digit)) continue;
            const std::string variable = digit.toStdString();
            if (partners.count(variable) != 0) continue;
            auto requests = weakTransferChecks(row.premises, digit);
            if (requests.empty()) continue;
            auto& guards = plans[i].digits[variable];
            for (const WeakTransferCheck& request : requests) {
                WeakTransferGuard& guard = guards.emplace_back(WeakTransferGuard{ request.guard, {} });
                const StrSpan core = extractExpressionSpan(StrSpan(request.target));
                const auto candidates = byCore.find(std::string_view(core.ptr, static_cast<std::size_t>(core.len)));
                if (candidates == byCore.end()) continue;
                for (std::size_t c : candidates->second) {
                    if (conjecture == conjectures[c]) continue;
                    if (!matchesWeakTransfer(row.premises, request, rows[c].premises, StrSpan(rows[c].head))) continue;
                    const auto [entry, added] = checkerIds.emplace(conjectures[c], dependencies.weakTransferCheckers.size());
                    if (added) {
                        dependencies.weakTransferCheckers.push_back(WeakTransferChecker{ conjectures[c], false });
                        diagnosticsLog() << "[weak transfer] existing checker=" << entry->second
                            << " conjecture=" << conjectures[c] << '\n';
                    }
                    const std::size_t id = entry->second;
                    if (std::find(guard.checkers.begin(), guard.checkers.end(), id) != guard.checkers.end()) continue;
                    guard.checkers.push_back(id);
                    diagnosticsLog() << "[weak transfer] linked checker=" << id << " variable=" << variable
                        << " guard=" << guard.property << " conjecture=" << conjecture << '\n';
                }
            }
        }
    }
    for (std::size_t i = 0; i < conjectures.size(); ++i) {
        plans[i].checker = checkerIds.count(conjectures[i]) != 0;
    }
    if (!checkerIds.empty()) {
        assert(transferDependencies == nullptr || transferDependencies == &dependencies);
        transferDependencies = &dependencies;
    }
    return plans;
}

/// @brief Whether a lemma's premises stay the same when two of its strong
///        candidates are exchanged (D-595).
///
/// @details
/// The qualification of a lemma with two strong candidates (the induction
/// variables `strongInductionEligible` admits): their strong triads are
/// built only when the premises cannot tell the two apart, as coprime(a, b)
/// cannot; a shot that exchanges them, as Euclid's step sets (a, b) to
/// (b, a mod b), then lands in the premises again. Every non-anchor premise
/// is renamed by exchanging @p first and @p second, and the renamed
/// premises must be the original ones again, counted with multiplicity.
/// A renamed premise matches an original when both agree in negation, core
/// and every argument, except that a relation its configuration flags
/// symmetric (`CoreExpressionConfig::symmetric`) matches with its two
/// inputs in either order. The head is not read. Premises are flat
/// elements, as `strongInductionEligible` reads them.
///
/// @param premises The conjecture's premise chain, the anchor premise
///                 included (compiled form).
/// @param first    One strong candidate.
/// @param second   The other strong candidate, distinct from @p first.
/// @return True iff the premises are symmetric in @p first and @p second.
/// @invariant Reads configurations only; mints nothing; no heap.
/// @see strongInductionEligible, addTheoremToMemory.
bool ProofGridBuilder::strongPremiseSymmetric(const std::vector<std::string>& premises,
            StrSpan first, StrSpan second) const {
    assert(!equalSpans(first, second) && "strongPremiseSymmetric: two distinct candidates");
    constexpr int32_t kMaxPremises = 64;
    StrSpan own[kMaxPremises];
    int32_t ownN = 0;
    for (const std::string& premise : premises) {
        if (equalSpans(extractExpressionUniversalSpan(StrSpan(premise)), StrSpan(this->anchorInfo.name))) continue;
        assert(ownN < kMaxPremises && "strongPremiseSymmetric: premise chain exceeds 64");
        own[ownN++] = StrSpan(premise);
    }
    // Whether premise a, its candidates exchanged, is premise b.
    const auto renamedMatches = [&](StrSpan a, StrSpan b) {
        if ((a.len > 0 && a.ptr[0] == '!') != (b.len > 0 && b.ptr[0] == '!')) return false;
        const StrSpan core = extractExpressionUniversalSpan(a);
        if (!equalSpans(core, extractExpressionUniversalSpan(b))) return false;
        StrSpan renamed[ExecutionParameters::MAX_ARITY];
        StrSpan target[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(a, renamed, ExecutionParameters::MAX_ARITY);
        if (n != getArgsSpans(b, target, ExecutionParameters::MAX_ARITY)) return false;
        for (int32_t i = 0; i < n; ++i) {
            if (equalSpans(renamed[i], first)) renamed[i] = second;
            else if (equalSpans(renamed[i], second)) renamed[i] = first;
        }
        const ce::CoreExpressionConfig* config = this->definitions.coreConfig(core);
        if (config != nullptr && config->symmetric) {
            assert(config->inputIndices.size() == 2 && "strongPremiseSymmetric: a symmetric relation has two inputs");
            const int32_t x = config->inputIndices[0];
            const int32_t y = config->inputIndices[1];
            assert(x < n && y < n && "strongPremiseSymmetric: relation inputs inside the argument list");
            if (compareSpans(renamed[x], renamed[y]) > 0) std::swap(renamed[x], renamed[y]);
            if (compareSpans(target[x], target[y]) > 0) std::swap(target[x], target[y]);
        }
        for (int32_t i = 0; i < n; ++i)
            if (!equalSpans(renamed[i], target[i])) return false;
        return true;
    };
    bool matched[kMaxPremises] = {};
    for (int32_t i = 0; i < ownN; ++i) {
        bool found = false;
        for (int32_t j = 0; j < ownN && !found; ++j) {
            if (matched[j] || !renamedMatches(own[i], own[j])) continue;
            matched[j] = true;
            found = true;
        }
        if (!found) return false;
    }
    return true;
}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)

// Member of gl::Prover
/// @brief Register one conjecture in the grid and seed its blocks at once.
///
/// @details
/// `recordTheoremSeeding` followed by `runRecordedSeeding(0)`: the blocks are
/// created and their seed work runs on the calling thread, in the order it is
/// recorded, before the call returns. For callers that register a single
/// conjecture; `prepareBatch` records every conjecture of the batch first and
/// seeds them together on the worker slots.
///
/// @param expr            The conjecture (compiled, canonical).
/// @param memory          The block the premise chain starts below (the root).
/// @param iteration       Iteration stamped on the seeded statements.
/// @param proved          Must be false: registration accepts conjectures only.
/// @param dependencyTable The batch's dependency table.
/// @return Nothing.
/// @see recordTheoremSeeding, runRecordedSeeding.
void ProofGridBuilder::addTheoremToMemory(const std::string& expr,
                                            Memory& memory,
                                            int iteration,
                                            bool proved,
                                            Dependencies& dependencyTable) {
    assert(!proved);
    (void)proved;
    addTheoremsToMemory(std::vector<std::string>{ expr }, memory, iteration, dependencyTable);
}

/// @brief Register and seed a complete ordinary conjecture pool on this thread.
///
/// @details Identify all checker rows before recording the first ordinary
/// goal. This entry shares the prepass used by the parallel grid build.
///
/// @param conjectures The compiled, canonical ordinary rows.
/// @param memory The block below which their premise chains begin.
/// @param iteration The seed iteration.
/// @param dependencyTable The batch's dependency records.
/// @return Nothing.
/// @invariant All rows of this call participate in the checker lookup.
/// @see addTheoremToMemory, planWeakTransfers, prepareBatch.
void ProofGridBuilder::addTheoremsToMemory(const std::vector<std::string>& conjectures,
        Memory& memory, int iteration, Dependencies& dependencyTable) {
    const auto plans = planWeakTransfers(conjectures, dependencyTable);
    for (std::size_t i = 0; i < conjectures.size(); ++i) {
        recordTheoremSeeding(conjectures[i], memory, iteration, false, dependencyTable, plans[i]);
    }
    runRecordedSeeding(0);
}

/// @brief Free bytes of the RAM limit below which the grid build moves a
///        finished block to the SSD.
///
/// @details
/// The steward's reserve (`steward::kReserveBlocks` main-pool blocks), the
/// level at which it starts to evict during a burst. A unit test sets another
/// value with `setBuildEvictionReserveForTest`.
///
/// @return The reserve in bytes, at least 0.
/// @see evictBuiltBlock, MemorySteward.
int64_t ProofGridBuilder::buildEvictionReserveBytes() const {
    if (buildEvictionReserveOverride_ >= 0) return buildEvictionReserveOverride_;
    return steward::kReserveBlocks * static_cast<int64_t>(staticMemory().blockBytes());
}

/// @brief Move a block the grid build has finished writing to the SSD when
///        the run's RAM is short.
///
/// @details
/// No steward exists before `prove()`, so without this the grid build holds
/// every block in RAM and a grid larger than the RAM limit stops with
/// "RAM exhausted" before the first burst. The block's containers are written
/// as a raw image and its pool blocks returned; its claim word becomes
/// `Dumped`, the state in which the burst loop and the seams after it already
/// find evicted blocks. Nothing is moved while the RAM budget has more free
/// bytes than `buildEvictionReserveBytes`, when the run forbids SSD deload, or
/// for a block that is not active (its reload door is the export's).
///
/// @param block A resident block no later build step writes without loading
///              it first (`loadBuiltBlock`).
/// @return True when the block was moved to the SSD.
/// @invariant On true: the block is not resident and its claim is `Dumped`.
/// @see bindSeedEviction, loadBuiltBlock, MemorySteward::evictOneForReload.
bool ProofGridBuilder::evictBuiltBlock(Memory& block) {
    if (!parameters.allow_ssd_deload) return false;
    if (!block.isActive || block.dischargedForever) return false;
    if (gl::ramBudget().freeBytes() >= buildEvictionReserveBytes()) return false;
    assert(block.lbMemory.manager.resident()
        && "evictBuiltBlock: the block is on the SSD already");
    assert(block.stewardClaim.load(std::memory_order_acquire)
               == static_cast<uint8_t>(Memory::StewardClaim::Idle)
        && "evictBuiltBlock: the grid build runs without claims");
    block.deloadStaticContainersRaw(lbdeload::kDeloadDirectory);
    gl::deloadDiskBudget().notePressureDeload();
    block.stewardClaim.store(static_cast<uint8_t>(Memory::StewardClaim::Dumped),
                             std::memory_order_release);
    builtBlocksEvicted_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

/// @brief Let the seeding sweep evict each childless block after its last
///        seed task.
///
/// @details
/// Wraps the recorded seed tasks: the task that is the last one naming a
/// block offers that block to `evictBuiltBlock` when its work is done. A
/// block with a child stays in RAM: the seeds of the blocks below it read it,
/// and the deferred ancestor admissions are written to it after the sweep.
/// The root stays too. Without SSD deload the tasks are left as recorded.
///
/// @return Nothing.
/// @invariant Every task's recorded work runs exactly as before; only what
///            happens after the last task of a childless block is added.
/// @see runRecordedSeeding, evictBuiltBlock.
void ProofGridBuilder::bindSeedEviction() {
    if (!parameters.allow_ssd_deload) return;
    // The blocks that stay: the root and every block with a child.
    std::unordered_set<const Memory*> kept;
    kept.insert(&this->body);
    for (const Memory* lb : permanentBodies) {
        assert(lb != nullptr && "bindSeedEviction: permanentBodies contains null");
        if (lb->parentMemory != nullptr) kept.insert(lb->parentMemory);
    }
    // The last task that names each block.
    std::unordered_map<const void*, std::size_t> lastTask;
    lastTask.reserve(this->seedTasks.size());
    for (std::size_t i = 0; i < this->seedTasks.size(); ++i) {
        lastTask[this->seedTasks[i].first] = i;
        if (this->seedTasks[i].second != nullptr) lastTask[this->seedTasks[i].second] = i;
    }
    for (std::size_t i = 0; i < this->seedTasks.size(); ++i) {
        BlockTask& task = this->seedTasks[i];
        Memory* finished[2] = { nullptr, nullptr };
        int finishedN = 0;
        for (const void* key : { task.first, task.second }) {
            if (key == nullptr || lastTask.at(key) != i) continue;
            Memory* const block = static_cast<Memory*>(const_cast<void*>(key));
            if (kept.count(block) != 0) continue;
            finished[finishedN++] = block;
        }
        if (finishedN == 0) continue;
        task.work = [this, recorded = std::move(task.work), a = finished[0], b = finished[1]] {
            recorded();
            evictBuiltBlock(*a);
            if (b != nullptr) evictBuiltBlock(*b);
        };
    }
}

/// @brief Bring a block the grid build evicted back for one build step.
///
/// @details
/// The steward-free seam door of the grid build (compare
/// `TheoremPublisher::conjectureOpen`). A resident block is left alone. A cold
/// block is reloaded: fully for a step that writes it, without its derived
/// indexes for a pure read.
///
/// @param block    The block the step is about to touch.
/// @param forWrite Whether the step writes the block.
/// @return True when the block was cold; the caller then ends the step with
///         `unloadBuiltBlock`.
/// @invariant The block is resident on return; a cold block's claim is
///            `Dumped` (the build evicted it).
/// @see unloadBuiltBlock, evictBuiltBlock.
bool ProofGridBuilder::loadBuiltBlock(Memory& block, bool forWrite) {
    if (block.lbMemory.manager.resident()) return false;
    assert(block.stewardClaim.load(std::memory_order_acquire)
               == static_cast<uint8_t>(Memory::StewardClaim::Dumped)
        && "loadBuiltBlock: a cold block of the grid build was evicted by the build");
    if (forWrite) block.ensureLoaded(lbdeload::kDeloadDirectory);
    else block.ensureLoadedForRead(lbdeload::kDeloadDirectory);
    return true;
}

/// @brief Return a block `loadBuiltBlock` reloaded to the SSD.
///
/// @details
/// After a step that wrote the block its image is written again; after a pure
/// read the image on disk is still exact and the blocks are only released.
/// The claim word stays `Dumped`.
///
/// @param block   The block `loadBuiltBlock` reported cold.
/// @param written Whether the step wrote the block.
/// @return Nothing.
/// @invariant The block is not resident on return.
/// @see loadBuiltBlock.
void ProofGridBuilder::unloadBuiltBlock(Memory& block, bool written) {
    assert(block.lbMemory.manager.resident()
        && "unloadBuiltBlock: the block was not reloaded");
    if (written) block.deloadStaticContainersRaw(lbdeload::kDeloadDirectory);
    else block.releaseStaticBlocksDispatch();
}

/// @brief Whether a premise block has at least one direct-proof child block
///        (another conjecture extends its premise chain).
///
/// @details
/// Queries `simpleMapStore.anyChild` for a child whose `directProofBlock` flag
/// is set. The query reads only the frozen routing edges and shell flag after
/// all conjectures of the batch have been registered, so it is thread-safe,
/// non-recursive, allocates nothing, and never accesses deloadable per-block
/// arenas. Used during recorded seeding to keep head-only fixed-constant copy
/// axioms off shared premise blocks (D-1204).
///
/// @param block The premise block to inspect (asserted non-null).
/// @return True iff at least one child edge reaches a `directProofBlock`.
/// @invariant Pure read over `simpleMapStore` and child `Memory::directProofBlock`.
/// @see recordTheoremSeeding, runRecordedSeeding.
bool ProofGridBuilder::premiseBlockIsShared(const Memory* block) const {
    assert(block != nullptr && "premiseBlockIsShared: block is null");
    return simpleMapStore.anyChild(block, [](const Memory* child) {
        assert(child != nullptr && "premiseBlockIsShared: child edge is null");
        return child->directProofBlock;
    });
}

/// @brief Run the recorded seed work, then publish the directly proved
///        conjectures.
///
/// @details
/// First caches `Memory::sharedPremiseBlock` single-threaded for every
/// `directProofBlock` in `permanentBodies` via `premiseBlockIsShared`, before
/// any seed tasks run. With @p workerSlots 0 the tasks run on the calling thread in recorded
/// order. Otherwise `runBlockTasksInOrder` runs them on worker slots
/// `0 .. workerSlots-1`, every block's tasks in recorded order, and releases
/// the slot's scratch after each task (every staging window closed inside the
/// task). A goal admission whose climb leaves its task's blocks (a sub-goal
/// registered inside a seed) is deferred during the sweep and replayed after
/// it by `AdmissionMemory::drainGridBuildAncestorAdmissions`, in the drain's
/// fixed order. Then each `directTheorems` row whose goal block already knew
/// the head is published to the global theorem list, in registration order
/// (`TheoremPublisher::publishDirectProof`: first-class, or the
/// proved-not-broadcast tier for a lemma added only as a bridge).
/// Both lists are empty afterwards.
///
/// @param workerSlots Number of worker slots, or 0 for the calling thread.
/// @return Nothing.
/// @invariant Every block's own writes happen in the order
///            `recordTheoremSeeding` recorded them; deferred ancestor
///            admissions land after the sweep; the global theorem list grows
///            in registration order.
/// @see recordTheoremSeeding, runBlockTasksInOrder,
///      TheoremPublisher::publishDirectProof.
void ProofGridBuilder::runRecordedSeeding(unsigned workerSlots) {
    definitions.syncStaticImage();
    for (Memory* lb : this->permanentBodies) {
        assert(lb != nullptr && "runRecordedSeeding: permanentBodies contains null");
        if (lb->directProofBlock && premiseBlockIsShared(lb)) {
            lb->sharedPremiseBlock = true;
        }
    }
    if (workerSlots == 0) {
        for (BlockTask& task : this->seedTasks) task.work();
    } else {
        // Under a short RAM limit a childless block goes to the SSD after its
        // last seed task (D-876).
        bindSeedEviction();
        // A sub-goal registered inside a seed may write the admission map of a
        // block its task does not hold; that write is deferred and replayed
        // after the sweep in the drain's fixed order (D-650).
        admissionMemory.openGridBuildAncestorAdmissions();
        runBlockTasksInOrder(this->seedTasks, workerSlots, [](unsigned slot) {
            releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), slot);
        });
        admissionMemory.drainGridBuildAncestorAdmissions();
    }
    this->seedTasks.clear();
    // Directly proved conjectures, in registration order: the goal block
    // already knew the head when its goal step ran. A lemma added only as a
    // bridge lands in the proved-not-broadcast tier (D-770).
    for (const DirectTheorem& row : this->directTheorems) {
        if (!row.known) continue;
        if (theoremPublisher.publishDirectProof(row.theorem, row.producer)) {
            std::cout << row.theorem << std::endl;
        }
    }
    this->directTheorems.clear();
}

/// @brief Record one ordinary conjecture's seed tasks on its own.
///
/// @details Uses the same checker-role lookup with a one-row pool. The
/// caller controls when the recorded tasks run.
///
/// @param expr The compiled canonical conjecture.
/// @param memory The block below which its premise chain begins.
/// @param iteration The seed iteration.
/// @param proved Must be false for conjecture registration.
/// @param dependencyTable The batch's dependency records.
/// @return Nothing.
/// @invariant Records tasks without running them.
/// @see addTheoremsToMemory, runRecordedSeeding.
void ProofGridBuilder::recordTheoremSeeding(const std::string& expr, Memory& memory, int iteration,
        bool proved, Dependencies& dependencyTable) {
    const auto plans = planWeakTransfers(std::vector<std::string>{ expr }, dependencyTable);
    recordTheoremSeeding(expr, memory, iteration, proved, dependencyTable, plans.front());
}

/// @brief Create a conjecture's blocks and record their seed work.
///
/// @details
/// Walks the conjecture's premise chain, creating each missing premise block,
/// the induction triads, the contradiction blocks and the batch-wide records
/// (dependency table, recursion counters, typed-equality entities,
/// diagnostics) at once. Every write into a block after its creation — the
/// seeds, history lines, rule installs, admission filings and flags — is
/// appended to `seedTasks` as a task bound to that block, in the order it is
/// written; a goal seed's task also names the block that owns the goal's
/// numeral (`AdmissionMemory::goalAdmissionBlock`), whose admission map the
/// goal writes. The goal step adds a row to `directTheorems`. Nothing is seeded
/// until `runRecordedSeeding` (D-650).
///
/// @param expr               The conjecture (compiled, canonical).
/// @param memory             The block the premise chain starts below (the root).
/// @param iteration          Iteration stamped on the seeded statements.
/// @param proved             Must be false: registration accepts conjectures only.
/// @param dependencyTable    The batch's dependency table.
/// @param transferPlan       Checker role and weak guard matches in this pool.
/// @param conjectureStratum  Definition-depth stratum minimized onto every non-root,
///                           non-anchor block created or visited for @p expr.
/// @return Nothing.
/// @invariant Writes no block other than by creating it or minimizing `activationStratum`; reads no seeded state.
/// @see runRecordedSeeding, addTheoremToMemory, prepareBatch, computeConjectureStratum.
void ProofGridBuilder::recordTheoremSeeding(const std::string& expr,
                                            Memory& memory,
                                            int iteration,
                                            bool proved,
                                            Dependencies& dependencyTable, const WeakTransferRowPlan& transferPlan,
                                            uint16_t conjectureStratum) {
    assert(conjectureStratum < UINT16_MAX
        && "recordTheoremSeeding: UINT16_MAX is reserved for unassigned block strata");
    const auto assignBlockStratum = [this, conjectureStratum](Memory* block) {
        if (!block || block == &this->body || blockIdentity.isAnchorLb(*block)) return;
        if (conjectureStratum < block->activationStratum)
            block->activationStratum = conjectureStratum;
    };
    // This function creates the conjecture's blocks and keeps the batch-wide
    // records (dependency table, recursion counters, registry entities,
    // diagnostics). Every write into a block after its creation is recorded as
    // a task bound to that block, in the order it used to run here; the grid
    // build runs the tasks on worker threads, every block's tasks in that order
    // (D-650).
    const auto record = [this](Memory* block, Memory* second, std::function<void()> work) {
        this->seedTasks.push_back(BlockTask{ block, second, std::move(work) });
    };
    // A goal seed also writes the admission map of the block that owns the
    // goal's numeral (`AdmissionMemory::updateAdmissionMap3`); its task holds
    // that block too when it is not the goal's own block.
    const auto goalAdmissionSecond = [this](const std::string& goal, Memory* block) -> Memory* {
        StrSpan digitBuf[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        int32_t digitN = 0;
        Memory* const owner = this->admissionMemory.goalAdmissionBlock(StrSpan(goal), *block, digitBuf, digitN);
        return owner == block ? nullptr : owner;
    };
    // Initial compound deposits can install many rules before the next reader.
    // Use the same staging window as premise seeding in the compressor.
    StatementMemory* const statements = &this->statementMemory;
    const auto seedExpression = [statements](auto&& expression, Memory& block, auto&&... args) {
        ++block.ruleStagingArmDepth;
        statements->addExprToMemoryBlock(std::forward<decltype(expression)>(expression),
            block, std::forward<decltype(args)>(args)...);
        --block.ruleStagingArmDepth;
        if (block.ruleStagingArmDepth == 0) gl::HashRuleIndex::closeRuleIndexStaging(block);
    };
    const bool trackHistory = parameters.trackHistory;
    const int maxOriginsLocal = parameters.compressor_mode
        ? parameters.compressor_max_origins_per_expr
        : parameters.max_origin_per_expr;
    // The dead-end variable-copy axiom (=[v,v_copy]) at a premise block or a
    // zero block (variableCopy origin, no dependencies), shared by the
    // output-collision, antisymmetry, defined-set, base-case and
    // number-typing triggers (D-265, D-235, D-599, D-736,
    // D-768). LB-creation paired mailOut write — the
    // same timing exception as the premise deposit: buildGrid's startup
    // commit needs mailOut populated so every descendant receives the axiom
    // and its history line on its first phase-1 pull. Family sibling rows
    // sharing the block re-run the deposit; the door dedups.
    const auto depositVariableCopy = [seedExpression, iteration, trackHistory, maxOriginsLocal](
            Memory& block, const std::string& variable) {
        const std::string copyEquality = "(=[" + variable + "," + variable + "_copy])";
        const TransientOrigin copyOrigin{ true, OriginTag::variableCopy, nullptr, 0 };
        const int lvRunCopy[1] = { block.level };
        seedExpression(StrSpan(copyEquality), block, iteration, 0, lvRunCopy, 1,
            copyOrigin, -1, -1, StrSpan("main", 4), false);
        // The statement ships with or without history; only its history row
        // depends on trackHistory.
        ExpressionWithValidity ev(copyEquality, "main");
        block.insertMailOutStatement(StrSpan(ev.original), StrSpan(ev.validityName), lvRunCopy, 1);
        if (trackHistory) {
            block.addMailOutOrigin(StrSpan(ev.original), StrSpan(ev.validityName), copyOrigin.tag,
                copyOrigin.deps, copyOrigin.depN, maxOriginsLocal);
        }
    };
    // A join batch writes no copy axiom: the join binds two variables to one
    // name (D-863).
    const bool variableCopies = parameters.inference_engine == InferenceEngine::hash;
    const auto recordVariableCopy = [&record, depositVariableCopy, variableCopies](Memory* block,
                                                                                   const std::string& variable) {
        if (!variableCopies) return;
        record(block, nullptr, [depositVariableCopy, block, variable] { depositVariableCopy(*block, variable); });
    };
    const auto recordVariableCopyIfLeaf = [&record, depositVariableCopy, variableCopies](
            Memory* block, const std::string& variable) {
        if (!variableCopies) return;
        record(block, nullptr, [depositVariableCopy, block, variable] {
            assert(block != nullptr && block->directProofBlock
                && "recordVariableCopyIfLeaf: block must be a directProofBlock");
            if (!block->sharedPremiseBlock) depositVariableCopy(*block, variable);
        });
    };
    const auto recordVariableCopyIfParentShared = [&record, depositVariableCopy, variableCopies](
            Memory* child, const Memory* parentPremise, const std::string& variable) {
        if (!variableCopies) return;
        record(child, nullptr, [depositVariableCopy, child, parentPremise, variable] {
            assert(parentPremise != nullptr && parentPremise->directProofBlock
                && "recordVariableCopyIfParentShared: parentPremise must be a directProofBlock");
            if (parentPremise->sharedPremiseBlock) depositVariableCopy(*child, variable);
        });
    };
    // Initial registration accepts conjectures only. Supplied theorems enter
    // through broadcast and mail absorption as already available rule fuel.
    assert(!proved);
    (void)proved;

    // 1) Disintegrate implication -> chain (left nodes) + head (rightmost)
    std::vector< std::tuple<
        std::string,                  // left expression
        std::vector<std::string>,     // node args
        std::set<std::string>         // left-node arguments
    > > tempChain;
    const std::string head = ce::disintegrateImplication(expr, tempChain, this->definitions.configurations());
    const std::size_t firstWait = dependencyTable.weakTransferWaits.size();

    std::vector<std::string> chain;
    chain.reserve(tempChain.size());
    for (std::size_t i = 0; i < tempChain.size(); ++i) chain.push_back(std::get<0>(tempChain[i]));

    // A set- or relation-typed `=` head integrates by extensionality
    // (I-267): compile its entity on this single-threaded
    // seam, before the head is seeded as a goal below.
    {
        StrSpan leaves[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
        int32_t leafN = 0;
        for (const std::string& premise : chain) {
            assert(leafN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                && "addTheoremToMemory: premise chain exceeds MAX_ADMISSION_KEY_ELEMENTS");
            leaves[leafN++] = StrSpan(premise);
        }
        leaves[leafN++] = StrSpan(head);
        scopeTypes.ensureTypedEqualityEntityForTheorem(leaves, leafN);
    }

    // Output-collision conjecture: two same-operator premises fuse their
    // result binders into one shared output name (the MPL encoding of an
    // equality between compound terms). Detect before the walk; the
    // deposit lands during the walk at the SECOND colliding premise LB —
    // mail flows only ancestor-to-descendant, and every consumer of the
    // copy (deeper premise LBs, contradiction twins under the innermost
    // premise, recursion auxiliaries) sits at or below it, while foreign
    // conjectures sharing only the first colliding premise as a chain
    // prefix never see it.
    std::string collisionCopyVar;
    std::size_t collisionDepositIndex = 0;
    const bool haveOutputCollision = gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, this->definitions.configurations(), collisionCopyVar, collisionDepositIndex);

    // Number-typing conjecture: the premise right below the anchor types an
    // arbitrary number v; its LB is the root every lemma about v shares, and
    // the deposit there reaches all of them by mail
    // (D-768).
    std::string typingCopyVar;
    const bool haveNumberTyping = gl::VariableCopyDetector::detectNumberTypingCopyVar(chain, typingCopyVar);

    // 2) Walk/build the memory path for the chain
    Memory* memoryBlock = &memory;
    bool markedGoalPending = false;
    for (std::size_t index = 0; index < chain.size(); ++index) {
        const std::string& element = chain[index];

        Memory* existingChild = simpleMapStore.findChild(memoryBlock, element);
        if (existingChild != NULL) {
            // A shared chain prefix: the record is a function of the key chain
            // (I-267), so the rebuilt record must agree.
            assert(scopeTypes.lbVarDefinitionSetsMatch(*existingChild)
                && "addTheoremToMemory: shared LB's variable definition sets changed");
            // A premise key names only premise blocks: induction and
            // contradiction blocks have keys no premise spells.
            assert(existingChild->directProofBlock
                && "addTheoremToMemory: a shared chain prefix is a premise block");
            assignBlockStratum(existingChild);
            memoryBlock = existingChild;
        } else {
            Memory* child = lbStore.create<Memory>();
            simpleMapStore.linkChild(memoryBlock, element, child);

            child->parentMemory = memoryBlock;
            child->level = static_cast<int>(index);
            child->setExprKey(element);
            if (child != &this->body && !blockIdentity.isAnchorLb(*child)) {
                child->activationStratum = UINT16_MAX;
                assignBlockStratum(child);
            }
            // A premise block or the goal block: a block of the conjecture's
            // direct proof, where a bracket lemma is installed and its heads
            // are forced (D-778, D-881).
            child->directProofBlock = true;
            scopeTypes.assignLbVarDefinitionSets(*child);

            this->permanentBodies.push_back(child);

            memoryBlock = child;

            // A conjecture's last non-anchor premise is seeded into its goal
            // block with the goal pending (D-495).
            // Every non-anchor premise carries the conjecture-premise
            // permission: the ORs it unfolds into open their case split where
            // its block has proof work, and travel to every descendant with
            // the unconditional-ordis mail flag
            // (D-528). The anchor block is shared
            // by every conjecture and takes neither the mark nor the
            // permission.
            const bool nonAnchorPremise =
                !equalSpans(extractExpressionUniversalSpan(StrSpan(element)),
                            StrSpan(this->anchorInfo.name));
            const bool goalBlockPremise = index == chain.size() - 1 && nonAnchorPremise;
            if (goalBlockPremise) markedGoalPending = true;
            record(child, nullptr, [seedExpression, child, element, iteration, goalBlockPremise,
                                    nonAnchorPremise, trackHistory, maxOriginsLocal] {
                if (goalBlockPremise) {
                    assert(!child->goalPending
                        && "addTheoremToMemory: a fresh block has no pending goal");
                    child->goalPending = true;
                }
                const int lvRun[1] = { child->level };
                const TransientOrigin origin{ true, OriginTag::taskFormulation, nullptr, 0 };
                seedExpression(element, *child, iteration, 0, lvRun, 1, origin, -1, -1, StrSpan("main", 4), false,
                    /*allowOrDisintegration=*/false, /*registeredOut=*/nullptr,
                    /*recursionHead=*/false, /*convergenceMailOut=*/nullptr,
                    /*replayKinds=*/0, /*replayIntegrationDepth=*/-1,
                    /*integrationPremise=*/false, /*conjecturePremise=*/nonAnchorPremise);

                // LB-creation paired mailOut write — documented exception to the
                // "fillMailOut sole writer" invariant. fillMailOut runs only
                // during prover steps (step 1's pre-burst standardProcessing);
                // buildGrid()'s startup commit needs mailOut already populated so
                // the LB's task-formulation entry lands in its log and reaches every
                // descendant on that descendant's first phase-1 pull. Without this
                // pair, a descendant's exprOriginMap would miss the dep history at
                // its step 1. The statement ships with or without history; only
                // its history row depends on trackHistory.
                ExpressionWithValidity ev(element, "main");
                child->insertMailOutStatement(StrSpan(ev.original),
                    StrSpan(ev.validityName), lvRun, 1);
                // A premise that is itself an OR was staged for the
                // unconditional-ordis mail by its seeding (D-528, route (b)
                // for the root OR). This startup row reaches every descendant
                // before fillMailOut's flagged copy, which a descendant then
                // refuses as known (Site F of addExprToMemoryBlock), so the
                // row carries flag 6 itself, as fillMailOut would set it.
                const NameId premiseId = child->nameMap.lookup(StrSpan(ev.original));
                assert(premiseId != 0
                    && "addTheoremToMemory: the seeded premise is interned in its block");
                if (child->lbMemory.pendingUnconditionalOrdis.lookup(premiseId) != 0) {
                    child->setMailOutStatementFlag(StrSpan(ev.original),
                        StrSpan(ev.validityName), kMailStatementFlagUnconditionalOrdis, -1);
                }
                if (trackHistory) {
                    child->addMailOutOrigin(StrSpan(ev.original),
                        StrSpan(ev.validityName), origin.tag, origin.deps,
                        origin.depN, maxOriginsLocal);
                }
            });
        }

        // Output-collision copy axiom (=[r,r_copy]) at the second
        // colliding premise LB.
        if (haveOutputCollision && index == collisionDepositIndex)
            recordVariableCopy(memoryBlock, collisionCopyVar);
        // Number-typing copy axiom (=[v,v_copy]) at the typing premise LB
        // directly below the anchor.
        if (haveNumberTyping && index == 1)
            recordVariableCopy(memoryBlock, typingCopyVar);

        // 3) At the last node: set up recursion/auxiliaries.
        // (D-45: the historical proved=true branch was dead — single caller
        // always passes proved=false. Guarded by assert at function entry.)
        if (index == chain.size() - 1) {
            const gl::VariableCopyDetector::FixedConstantCopies fixedConstantCopies =
                gl::VariableCopyDetector::fixedConstantCopyVariablesBySource(
                    chain, head, this->definitions.configurations(), &this->definitions.entries());
            {
                // digits / immutables. findDigitArgs is now 0% heap (sorted-unique
                // StrSpan run); materialize the std::set in this still-heap caller.
                StrSpan digitBuf[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                const int32_t digitN = scopeTypes.findDigitArgs(expr, this->anchorInfo, digitBuf,
                                                     ExecutionParameters::MAX_ADMISSION_REM_ARGS);
                std::set<std::string> digits;
                for (int32_t i = 0; i < digitN; ++i)
                    digits.emplace(digitBuf[i].ptr, static_cast<std::size_t>(digitBuf[i].len));
                // Twin premises: the induction runs on the first twin's
                // variable only, and its weak hypothesis leaves the partner
                // universal (D-587).
                const std::map<std::string, std::string> twinPartners =
                    twinInductionPartners(expr, digitBuf, digitN);
                std::set<std::string> partnerDigits;
                for (const auto& twin : twinPartners) {
                    partnerDigits.insert(twin.second);
                    std::ostringstream line;
                    line << "[twin induction] induction=" << twin.first
                         << " partner=" << twin.second
                         << " conjecture=" << expr << '\n';
                    diagnosticsLog() << line.str() << std::flush;
                }
                // The strong candidates: the induction variables whose
                // premises carry over to a smaller value
                // (D-594). A single candidate keeps
                // its strong triad; two keep theirs only when the premises
                // are symmetric in them; three or more keep none
                // (D-595).
                std::set<std::string> strongCandidates;
                if (parameters.strong_induction && !transferPlan.checker)
                    for (const std::string& digit : digits)
                        if (partnerDigits.count(digit) == 0
                            && strongInductionEligible(chain, head, StrSpan(digit), digitBuf, digitN))
                            strongCandidates.insert(digit);
                const bool strongCandidatesQualify = strongCandidates.size() == 1
                    || (strongCandidates.size() == 2
                        && strongPremiseSymmetric(chain, StrSpan(*strongCandidates.begin()),
                            StrSpan(*strongCandidates.rbegin())));
                // A variable at a slot whose interface marks it as never
                // inducted on gets no triad, weak or strong
                // (D-795). The twin partners and the
                // strong candidates above are chosen as before, so every
                // other variable keeps today's selection.
                std::set<std::string> markedDigits;
                for (const std::string& digit : digits) {
                    if (!scopeTypes.occursAtNoInductionSlot(StrSpan(expr), StrSpan(digit))) continue;
                    markedDigits.insert(digit);
                    std::ostringstream line;
                    line << "[induction slot] skipped variable=" << digit
                         << " conjecture=" << expr << '\n';
                    diagnosticsLog() << line.str() << std::flush;
                }
                // One triad per eligible digit argument and enabled induction
                // kind, weak before strong (D-500). Both
                // kinds share the step and zero block shapes; they differ
                // only in the hypothesis the step block installs.
                for (std::set<std::string>::const_iterator dit = digits.begin(); dit != digits.end(); ++dit)
                for (int inductionKind = 0; inductionKind < 2; ++inductionKind) {
                    if (transferPlan.checker) continue;
                    const bool strongInduction = inductionKind == 1;
                    if (strongInduction ? !parameters.strong_induction : !parameters.weak_induction) continue;
                    if (partnerDigits.count(*dit) != 0) continue;
                    if (markedDigits.count(*dit) != 0) continue;
                    if (strongInduction && strongCandidates.count(*dit) == 0) {
                        std::ostringstream line;
                        line << "[strong induction] skipped variable=" << *dit
                             << " conjecture=" << expr << '\n';
                        diagnosticsLog() << line.str() << std::flush;
                        continue;
                    }
                    if (strongInduction && !strongCandidatesQualify) {
                        std::ostringstream line;
                        line << "[strong induction] refused variable=" << *dit
                             << " candidates=" << strongCandidates.size()
                             << " conjecture=" << expr << '\n';
                        diagnosticsLog() << line.str() << std::flush;
                        continue;
                    }
                    const std::vector<WeakTransferGuard>* guards = nullptr;
                    if (!strongInduction) {
                        const auto transfer = transferPlan.digits.find(*dit);
                        if (transfer != transferPlan.digits.end()) {
                            guards = &transfer->second;
                            bool missing = false;
                            for (const WeakTransferGuard& guard : *guards) {
                                if (!guard.checkers.empty()) continue;
                                missing = true;
                                diagnosticsLog() << "[weak transfer] unavailable variable=" << *dit
                                    << " guard=" << guard.property << " conjecture=" << expr << '\n';
                            }
                            if (missing) continue;
                        }
                    }
                    const std::string digitArg = *dit;
                    const std::map<std::string, std::string>::const_iterator twin = twinPartners.find(digitArg);
                    const std::string partner = twin == twinPartners.end() ? std::string() : twin->second;
                    std::set<std::string> freeDigits;
                    if (!partner.empty()) freeDigits.insert(partner);

                    // recX label for equality block, generic 'rec' for the auxy implication chain
                    const std::string recArg = std::string("rec") + std::to_string(memoryBlock->recursionCounter);


                    std::string auxyImplication;
                    std::vector<std::string> auxyChain;
                    std::string auxyHead;
                    std::set<std::string> remainingArgsKey;
                    std::string zeroArgName;
                    std::string sName;

                    // Weak: createAuxyImplication(expr, digitArg, "rec", immutables, anchorName).
                    // Strong: every smaller value of digitArg, other variables universal.
                    {
                        std::tuple<
                            std::string,
                            std::vector<std::string>,
                            std::string,
                            std::set<std::string>,
                            std::string,
                            std::string
                        > tpl = strongInduction
                            ? createStrongAuxyImplication(expr, digitArg, this->anchorInfo.name)
                            : createAuxyImplication(expr, digitArg, "rec",
                                  this->findImmutableArgs(expr, digitArg, freeDigits), this->anchorInfo.name);

                        auxyImplication  = std::get<0>(tpl);
                        auxyChain        = std::get<1>(tpl);
                        auxyHead         = std::get<2>(tpl);
                        remainingArgsKey = std::get<3>(tpl);
                        zeroArgName      = std::get<4>(tpl);
                        sName            = std::get<5>(tpl);
                    }

                    // --- Recursion block #1 ----------------------------------------------------
                    const std::string tempExpr  = std::string("(in2[") + recArg + "," + digitArg + "," + sName + "])";
                    const std::string tempExpr2 = std::string("(in2[") + "rec"   + "," + digitArg + "," + sName + "])";



                    // ensure unique
                    if (Memory* existingTempMb = simpleMapStore.findChild(memoryBlock, tempExpr); existingTempMb == nullptr) {
                        Memory* tempMb = lbStore.create<Memory>();
                        simpleMapStore.linkChild(memoryBlock, tempExpr, tempMb);

                        tempMb->level = static_cast<int>(index + 1);
                        tempMb->parentMemory = memoryBlock;
                        tempMb->setExprKey(tempExpr);
                        tempMb->activationStratum = UINT16_MAX;
                        assignBlockStratum(tempMb);
                        scopeTypes.assignLbVarDefinitionSets(*tempMb);
                        assert(!zeroArgName.empty() && "step block: the anchor names the induction's zero");

                        this->permanentBodies.push_back(tempMb);

                        if (guards != nullptr) {
                            assert(!strongInduction && !guards->empty());
                            tempMb->isActive = false;
                            tempMb->weakTransferAdmissions = std::make_unique<WeakTransferAdmissions>();
                            tempMb->weakTransferAdmissions->pages.bind(&staticMemory());
                            const std::size_t subscriber = dependencyTable.weakTransferWaits.size();
                            dependencyTable.weakTransferWaits.push_back(WeakTransferWait{
                                tempMb, memoryBlock, dependencyTable.originalIndex, head, 0, *guards, WeakTransferStep::Waiting
                            });
                            diagnosticsLog() << "[weak transfer] parked subscriber=" << subscriber
                                << " variable=" << digitArg << " guards=" << guards->size()
                                << " conjecture=" << expr << '\n';
                        }

                        // Queue head as "to be proved" with auxy index on tempMb,
                        // and update the dependency table before installing the
                        // step machinery so an optional complement-reductio child
                        // LB knows the parent step's headAuxyIndex.
                        const int headAuxyIndex = dependencyTable.auxyIndex;

                        // Qualifying strong step block with a positive existence
                        // head whose body decomposes when negated (named
                        // conjunction per D-383): pair tempMb with a complement
                        // contradiction child LB `__contradiction__!<head>`
                        // holding the same strong hypothesis rules at tempMb's
                        // level plus the negated-head seed at its own level.
                        Memory* contraLB = nullptr;
                        if (strongInduction && !parameters.compressor_mode && !parameters.incubator_mode
                            && !head.empty() && head[0] == '(') {
                            const LogicalEntity* headLe = this->definitions.compiledEntity(
                                extractExpressionUniversalSpan(StrSpan(head)));
                            if (headLe != nullptr
                                && ExistenceRuleCompiler::existenceBodyExpandsWhenNegated(*headLe, this->definitions)) {
                                const std::string negHead = gl::DefinitionExpansion::negate(head);
                                const std::string contraKey = "__contradiction__" + negHead;
                                if (Memory* existingContraLB = simpleMapStore.findChild(tempMb, contraKey); existingContraLB == nullptr) {
                                    contraLB = lbStore.create<Memory>();
                                    simpleMapStore.linkChild(tempMb, contraKey, contraLB);
                                    contraLB->parentMemory = tempMb;
                                    contraLB->level = tempMb->level + 1;
                                    contraLB->setExprKey(contraKey);
                                    contraLB->activationStratum = UINT16_MAX;
                                    assignBlockStratum(contraLB);
                                    scopeTypes.assignLbVarDefinitionSets(*contraLB);
                                    this->permanentBodies.push_back(contraLB);
                                } else {
                                    assignBlockStratum(existingContraLB);
                                }
                            }
                        }

                        // A strong step block demands a value below n: the
                        // hypothesis's bound premise in3[m,x,n,+] (m and x open,
                        // n and + fixed; atomics only) is filed as a
                        // double-marker integration demand, so an existence
                        // offering a witness r with r+x=n (G3: D1's division of
                        // a by n) can be admitted and the hypothesis fires at r
                        // (D-500, D-492). It is the
                        // block's induction demand: it admits only for an
                        // original whose arguments are the lemma's input
                        // values, sets and operators; the block records the
                        // lemma digits it refuses
                        // (D-502).
                        struct StrongStepInstallData {
                            std::vector<int> variableDigits;
                            std::string productImplication;
                            std::vector<std::string> productChain;
                            std::string productHead;
                            std::set<std::string> productRemaining;
                            std::vector<std::vector<std::string>> mergedChains;
                            std::vector<std::string> mergedHeads;
                            std::vector<std::string> mergedImplications;
                        } strongData;

                        if (strongInduction) {
                            assert(!auxyChain.empty() && startsWithSpan(StrSpan(auxyChain[0]), "(in3[", 5)
                                && "strong step block: the hypothesis does not open with its bound premise");
                            // The lemma's induction variables: the demand admits an
                            // original only when its inputs are among them
                            // (D-601).
                            assert(digitN <= ExecutionParameters::MAX_ARITY
                                && "strong step block: more induction variables than its record holds");
                            for (int32_t v = 0; v < digitN; ++v) {
                                int value = 0;
                                const bool decimal = parseDigitRunToInt(digitBuf[v].ptr, digitBuf[v].len, value);
                                assert(decimal && "strong step block: an induction variable is a number");
                                (void)decimal;
                                strongData.variableDigits.push_back(value);
                            }
                            // The multiplication catcher
                            // (D-566): x·m = n,
                            // m ≠ n and the lemma's premises at m give the
                            // lemma at m. Installed like the sum form, it is
                            // the block's second induction implication and
                            // files the block's second induction demand.
                            const auto productTuple = createStrongAuxyImplication(expr, digitArg,
                                this->anchorInfo.name, true);
                            strongData.productImplication = std::get<0>(productTuple);
                            strongData.productChain = std::get<1>(productTuple);
                            strongData.productHead = std::get<2>(productTuple);
                            strongData.productRemaining = std::get<3>(productTuple);
                            // The strong hypothesis with each partner of n's set
                            // written as n: its instance at partner = n (Euclid's
                            // gcd(b, a mod b) for gcd(a, b)), which the exact match
                            // cannot reach from the hypothesis itself; a rule of
                            // its own beside the catcher, with no demand of its own
                            // (D-737).
                            const std::vector<std::string> strongPartnerVariables =
                                gl::VariableCopyDetector::strongPartners(chain, digitArg, digits);
                            assert(static_cast<int32_t>(strongPartnerVariables.size()) <= Memory::kMaxStrongPartners
                                && "strong step block: more partners of n's set than the block records");
                            for (const std::string& strongPartner : strongPartnerVariables) {
                                std::vector<std::string> mergedChain;
                                for (const std::string& element : auxyChain)
                                    mergedChain.push_back(gl::VariableCopyDetector::mergePartnerIntoInductionVariable(
                                        element, strongPartner, digitArg));
                                const std::string mergedHead = gl::VariableCopyDetector::mergePartnerIntoInductionVariable(
                                    auxyHead, strongPartner, digitArg);
                                strongData.mergedImplications.push_back(gl::ImplicationBuilder::reconstructImplication(
                                    mergedChain, mergedHead));
                                strongData.mergedChains.push_back(mergedChain);
                                strongData.mergedHeads.push_back(mergedHead);
                            }
                        }

                        // Shared step hypothesis installer for tempMb and any
                        // paired step-reductio child LB: hypothesis rules and
                        // the `(in2[rec,…])` seed always take `ruleLevel` (= tempMb->level).
                        // `stepHeadReductio` is true for the step block itself,
                        // which may also assume its head wrong in a scope of its
                        // own (D-1014).
                        const auto installStepHypothesis = [this, seedExpression, tempExpr2, strongInduction,
                                                            partner, zeroArgName, sName, auxyImplication, auxyChain,
                                                            auxyHead, remainingArgsKey, iteration, trackHistory,
                                                            maxOriginsLocal, chain, head, strongData](Memory* targetMb, int ruleLevel,
                                                                                                      bool stepHeadReductio) {
                            targetMb->recursionHypothesisId = targetMb->nameMap.encode(tempExpr2);
                            targetMb->isPartOfRecursion = true;
                            targetMb->weakStepBlock = !strongInduction;
                            targetMb->strongStepBlock = strongInduction;
                            targetMb->inductionZeroId = targetMb->nameMap.encode(zeroArgName);
                            if (!strongInduction && !partner.empty()) {
                                targetMb->twinPartnerId = targetMb->nameMap.encode(partner);
                                targetMb->twinZeroId = targetMb->nameMap.encode(zeroArgName);
                                targetMb->twinSuccessorId = targetMb->nameMap.encode(sName);
                            }
                            // A positive existence head is also assumed wrong in
                            // a scope of its own. Before the install: the
                            // hypothesis's negated compound premises are
                            // prepared at that scope too
                            // (D-1014).
                            if (stepHeadReductio && integrationProcessor.stepHeadTakesReductio(StrSpan(head), *targetMb))
                                implicationSubproofs.prepareStepHeadContradiction(StrSpan(head), *targetMb);

                            if (trackHistory)
                                addOriginEncoded(targetMb->exprOriginMap, targetMb->originInterner,
                                    StrSpan(auxyImplication), StrSpan("main", 4),
                                    OriginTag::recursion, nullptr, 0, maxOriginsLocal);

                            const int lvRun[1] = { ruleLevel };

                            StrSpan auxyChainRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            int32_t auxyChainRunN = 0;
                            for (const std::string& s : auxyChain) {
                                assert(auxyChainRunN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                                    && "addToHashMemory auxyChain run exceeds cap");
                                auxyChainRun[auxyChainRunN++] = StrSpan(s);
                            }
                            StrSpan auxyRemRun[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                            int32_t auxyRemRunN = 0;
                            for (const std::string& s : remainingArgsKey) {
                                assert(auxyRemRunN < ExecutionParameters::MAX_ADMISSION_REM_ARGS
                                    && "addToHashMemory auxyRem run exceeds cap");
                                auxyRemRun[auxyRemRunN++] = StrSpan(s);
                            }
                            hashRuleInstaller.addToHashMemory(auxyChainRun, auxyChainRunN, StrSpan(auxyHead),
                                auxyRemRun, auxyRemRunN,
                                *targetMb, JoinRuleStore::kPoolAll, lvRun, 1,
                                StrSpan(auxyImplication),
                                parameters.inductionMaxAdmissionDepth,
                                parameters.inductionMaxSecondaryNumber,
                                static_cast<uint8_t>(kAdmissionRecursionFlag | kAdmissionInductionHypothesisFlag),
                                parameters.minNumOperatorsKey,
                                StrSpan("implication", 11), true, StrSpan(auxyImplication), StrSpan("main", 4),
                                RuleIndexOp{}, false, !strongInduction);

                            targetMb->recursionAuxyImplId =
                                targetMb->ruleInterner.lookup(StrSpan(auxyImplication));
                            assert(targetMb->recursionAuxyImplId != 0
                                && "recursion block #1: auxy implication not in ruleInterner after install");
                            admissionMemory.fileHypothesisDemandsAtMain(*targetMb, auxyChainRun, auxyChainRunN,
                                targetMb->recursionAuxyImplId);

                            {
                                const TransientOrigin or1{ true, OriginTag::recursion, nullptr, 0 };
                                seedExpression(tempExpr2, *targetMb, iteration, 0, lvRun, 1, or1, -1, -1, StrSpan("main", 4), false);
                            }

                            if (!strongInduction) return;

                            const bool filed = admissionMemory.updateAdmissionMapIntegrationDouble(*targetMb,
                                StrSpan(auxyChain[0]), StrSpan("main", 4), InductionDemand::sum);
                            assert(filed && "strong step block: its bound premise files no double-marker demand");
                            (void)filed;
                            targetMb->inductionParameterDigitCount = inductionParameterDigits(chain, head,
                                targetMb->inductionParameterDigits, ExecutionParameters::MAX_ARITY);
                            assert(targetMb->inductionVariableDigitCount == 0
                                && "installStepHypothesis: inductionVariableDigits already populated");
                            for (const int value : strongData.variableDigits) {
                                assert(targetMb->inductionVariableDigitCount < ExecutionParameters::MAX_ARITY
                                    && "installStepHypothesis: inductionVariableDigitCount exceeds MAX_ARITY");
                                targetMb->inductionVariableDigits[targetMb->inductionVariableDigitCount++] = value;
                            }

                            const unsigned chainSlot = gl::WorkerContext::coreId() >= 0
                                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                                : scratchArenas().slotCount() - 1;
                            ScratchArena& chainStrings = scratchArenas().forSlot(chainSlot);
                            ScratchScope chainFrame(chainStrings);
                            const ScratchString markedChain = gl::ScopeSyntax::inductionDoubleChainScratch(
                                chainStrings, auxyChainRun, auxyChainRunN);
                            targetMb->inductionDoubleChainId = targetMb->nameMap.encode(StrSpan(markedChain));

                            if (trackHistory)
                                addOriginEncoded(targetMb->exprOriginMap, targetMb->originInterner,
                                    StrSpan(strongData.productImplication),
                                    StrSpan("main", 4), OriginTag::recursion, nullptr, 0, maxOriginsLocal);
                            StrSpan productChainRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            int32_t productChainRunN = 0;
                            for (const std::string& s : strongData.productChain) {
                                assert(productChainRunN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                                    && "addToHashMemory product chain run exceeds cap");
                                productChainRun[productChainRunN++] = StrSpan(s);
                            }
                            StrSpan productRemRun[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                            int32_t productRemRunN = 0;
                            for (const std::string& s : strongData.productRemaining) {
                                assert(productRemRunN < ExecutionParameters::MAX_ADMISSION_REM_ARGS
                                    && "addToHashMemory product remaining run exceeds cap");
                                productRemRun[productRemRunN++] = StrSpan(s);
                            }
                            hashRuleInstaller.addToHashMemory(productChainRun, productChainRunN, StrSpan(strongData.productHead),
                                productRemRun, productRemRunN,
                                *targetMb, JoinRuleStore::kPoolAll, lvRun, 1,
                                StrSpan(strongData.productImplication),
                                parameters.inductionMaxAdmissionDepth,
                                parameters.inductionMaxSecondaryNumber,
                                static_cast<uint8_t>(kAdmissionRecursionFlag | kAdmissionInductionHypothesisFlag),
                                parameters.minNumOperatorsKey,
                                StrSpan("implication", 11), true, StrSpan(strongData.productImplication), StrSpan("main", 4));
                            targetMb->recursionProductImplId = targetMb->ruleInterner.lookup(StrSpan(strongData.productImplication));
                            assert(targetMb->recursionProductImplId != 0
                                && targetMb->recursionProductImplId != targetMb->recursionAuxyImplId
                                && "strong step block: the multiplication catcher is a rule of its own");
                            admissionMemory.fileHypothesisDemandsAtMain(*targetMb, productChainRun, productChainRunN,
                                targetMb->recursionProductImplId);
                            const bool productFiled = admissionMemory.updateAdmissionMapIntegrationDouble(*targetMb,
                                StrSpan(strongData.productChain[0]), StrSpan("main", 4), InductionDemand::product);
                            assert(productFiled
                                && "strong step block: the multiplication catcher files no double-marker demand");
                            (void)productFiled;
                            const ScratchString productMarkedChain = gl::ScopeSyntax::inductionDoubleChainScratch(
                                chainStrings, productChainRun, productChainRunN);
                            targetMb->inductionProductChainId = targetMb->nameMap.encode(StrSpan(productMarkedChain));
                            for (std::size_t p = 0; p < strongData.mergedImplications.size(); ++p) {
                                StrSpan mergedRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                                int32_t mergedRunN = 0;
                                for (const std::string& s : strongData.mergedChains[p]) {
                                    assert(mergedRunN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                                        && "addToHashMemory merged chain run exceeds cap");
                                    mergedRun[mergedRunN++] = StrSpan(s);
                                }
                                StrSpan mergedRemRun[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                                int32_t mergedRemRunN = 0;
                                for (const std::string& s : remainingArgsKey) {
                                    assert(mergedRemRunN < ExecutionParameters::MAX_ADMISSION_REM_ARGS
                                        && "addToHashMemory merged remaining run exceeds cap");
                                    mergedRemRun[mergedRemRunN++] = StrSpan(s);
                                }
                                hashRuleInstaller.addToHashMemory(mergedRun, mergedRunN, StrSpan(strongData.mergedHeads[p]),
                                    mergedRemRun, mergedRemRunN,
                                    *targetMb, JoinRuleStore::kPoolAll, lvRun, 1,
                                    StrSpan(strongData.mergedImplications[p]),
                                    parameters.inductionMaxAdmissionDepth,
                                    parameters.inductionMaxSecondaryNumber,
                                    static_cast<uint8_t>(0),
                                    parameters.minNumOperatorsKey,
                                    StrSpan("implication", 11), false, StrSpan(strongData.mergedImplications[p]),
                                    StrSpan("main", 4), RuleIndexOp{}, false, false);
                                const int32_t mergedId = targetMb->ruleInterner.lookup(StrSpan(strongData.mergedImplications[p]));
                                assert(mergedId != 0 && mergedId != targetMb->recursionAuxyImplId
                                    && mergedId != targetMb->recursionProductImplId
                                    && "strong step block: a partner-merged hypothesis is a rule of its own");
                                targetMb->recursionPartnerImplIds[p] = mergedId;
                            }
                        };

                        record(tempMb, nullptr, [tempMb, installStepHypothesis] {
                            installStepHypothesis(tempMb, tempMb->level, /*stepHeadReductio=*/true);
                        });

                        record(tempMb, goalAdmissionSecond(head, tempMb), [seedExpression, tempMb, head, iteration,
                                                                           headAuxyIndex] {
                            seedExpression(head,
                                           *tempMb,
                                           iteration,
                                           2,
                                           nullptr, 0,
                                           TransientOrigin{},
                                           -1,
                                           headAuxyIndex,
                                           StrSpan("main", 4),
                                           false);
                        });

                        if (contraLB != nullptr) {
                            const int stepRuleLevel = tempMb->level;
                            const std::string negHead = gl::DefinitionExpansion::negate(head);
                            record(contraLB, nullptr, [contraLB, installStepHypothesis, stepRuleLevel, headAuxyIndex,
                                                       seedExpression, negHead, iteration, trackHistory, maxOriginsLocal] {
                                contraLB->primedForContradiction = true;
                                contraLB->contradictionTheoremId = 0;
                                contraLB->stepReductioAuxyIndex = headAuxyIndex;
                                installStepHypothesis(contraLB, stepRuleLevel, /*stepHeadReductio=*/false);
                                const int lvSeed[1] = { contraLB->level };
                                const TransientOrigin origin{ true, OriginTag::taskFormulation, nullptr, 0 };
                                seedExpression(negHead, *contraLB, iteration, 0, lvSeed, 1, origin, -1, -1, StrSpan("main", 4), false,
                                    /*allowOrDisintegration=*/false, /*registeredOut=*/nullptr,
                                    /*recursionHead=*/false, /*convergenceMailOut=*/nullptr,
                                    /*replayKinds=*/0, /*replayIntegrationDepth=*/-1,
                                    /*integrationPremise=*/false, /*conjecturePremise=*/true);
                                ExpressionWithValidity ev(negHead, "main");
                                contraLB->insertMailOutStatement(
                                    StrSpan(ev.original), StrSpan(ev.validityName), lvSeed, 1);
                                const NameId seedId = contraLB->nameMap.lookup(StrSpan(ev.original));
                                if (seedId != 0
                                    && contraLB->lbMemory.pendingUnconditionalOrdis.lookup(seedId) != 0) {
                                    contraLB->setMailOutStatementFlag(StrSpan(ev.original),
                                        StrSpan(ev.validityName), kMailStatementFlagUnconditionalOrdis, -1);
                                }
                                if (trackHistory) {
                                    contraLB->addMailOutOrigin(
                                        StrSpan(ev.original), StrSpan(ev.validityName),
                                        origin.tag, origin.deps, origin.depN, maxOriginsLocal);
                                }
                            });
                        }

                        // A weak step is tested when its hypothesis head can only
                        // repeat the conjecture premise with its operator (D-521),
                        // or when its premises have one instance in the block: the
                        // hypothesis premises (and the head of the first kind)
                        // are planted at main_boundary_is_useful, where main's
                        // rules fire on them. A head caught there switches the
                        // step off at a barrier; an instance contradicting the
                        // block retires the hypothesis and keeps the step.
                        if (!strongInduction) {
                            InductionUsefulness::Test usefulnessTest;
                            if (inductionUsefulness.qualify(chain, this->anchorInfo.name, auxyChain, auxyHead,
                                    tempMb->level, usefulnessTest)) {
                                record(tempMb, nullptr, [this, seedExpression, tempMb, usefulnessTest, iteration] {
                                    const int lvRunTest[1] = { tempMb->level };
                                    const TransientOrigin testOrigin{ true, OriginTag::recursion, nullptr, 0 };
                                    // The scope exists even when every planted row
                                    // is known at main already.
                                    tempMb->nameMap.encodePush(NameMap::MAIN_ID,
                                        StrSpan(gl::ScopeSyntax::kUsefulnessScopePayload,
                                            static_cast<int32_t>(sizeof(gl::ScopeSyntax::kUsefulnessScopePayload) - 1)));
                                    const StrSpan testScope(gl::ScopeSyntax::kUsefulnessScopeName,
                                        static_cast<int32_t>(sizeof(gl::ScopeSyntax::kUsefulnessScopeName) - 1));
                                    for (const std::string& premise : usefulnessTest.premises)
                                        seedExpression(StrSpan(premise), *tempMb, iteration, 0, lvRunTest, 1,
                                            testOrigin, -1, -1, testScope, true);
                                    if ((usefulnessTest.kinds & InductionUsefulness::kHeadKind) != 0)
                                        seedExpression(StrSpan(usefulnessTest.head), *tempMb, iteration, 0, lvRunTest, 1,
                                            testOrigin, -1, -1, testScope, true);
                                    this->inductionUsefulness.arm(*tempMb, usefulnessTest);
                                });
                                const bool headKind = (usefulnessTest.kinds & InductionUsefulness::kHeadKind) != 0;
                                const bool contradictionKind =
                                    (usefulnessTest.kinds & InductionUsefulness::kContradictionKind) != 0;
                                std::ostringstream line;
                                line << "[STEP-USEFULNESS] kind="
                                     << (headKind && contradictionKind ? "both" : headKind ? "head" : "contradiction")
                                     << " variable=" << digitArg
                                     << " step=" << tempMb->exprKey()
                                     << " head=" << usefulnessTest.head
                                     << " key=" << usefulnessTest.key
                                     << " conjecture=" << expr << '\n';
                                diagnosticsLog() << line.str() << std::flush;
                            }
                        }

                        // A fixed constant that one atom of the conjecture holds
                        // at several element slots (E6's 0ⁿ = 0: 0 at the base
                        // and the result) needs a name per occurrence where the
                        // pattern is read: in this step block, whose hypothesis
                        // repeats the head. Premise-triggered first names stay
                        // at the premise block (D-776); further names stay in
                        // the step block (D-878); head-only first names move
                        // off shared premise blocks into this conjecture's own
                        // blocks (D-1204).
                        for (const std::string& copyVar : fixedConstantCopies.premise) {
                            if (copyVar.find("_copy") != std::string::npos) {
                                recordVariableCopy(tempMb, copyVar);
                                if (contraLB != nullptr) recordVariableCopy(contraLB, copyVar);
                            }
                        }
                        for (const std::string& copyVar : fixedConstantCopies.headOnly) {
                            if (copyVar.find("_copy") != std::string::npos) {
                                recordVariableCopy(tempMb, copyVar);
                                if (contraLB != nullptr) recordVariableCopy(contraLB, copyVar);
                            } else {
                                recordVariableCopyIfParentShared(tempMb, memoryBlock, copyVar);
                                if (contraLB != nullptr)
                                    recordVariableCopyIfParentShared(contraLB, memoryBlock, copyVar);
                            }
                        }

                        // A premise that states an instance of the
                        // multiplication catcher's bound (even[N,*,2,n]: some i
                        // with i·2 = n) has the anchor constant as the bound's
                        // partner where the hypothesis stands at its witness;
                        // the rule fixes that constant, so this strong step
                        // block gets a second name of it. The sum bound stays
                        // closed, and the anchor's zero and one are never the
                        // catcher's partner (D-1017).
                        // A join batch writes no copy axiom (D-863).
                        if (strongInduction && variableCopies) {
                            std::string anchorPremise;
                            for (const std::string& element : chain)
                                if (equalSpans(extractExpressionUniversalSpan(StrSpan(element)),
                                        StrSpan(this->anchorInfo.name)))
                                    anchorPremise = element;
                            assert(!anchorPremise.empty() && "strong step block: the lemma has its anchor premise");
                            for (const std::string& constant : gl::VariableCopyDetector::boundPartnerCopyVariables(
                                    chain, digitArg, anchorScopeQueries.findTimesArgNameFromAnchor(anchorPremise),
                                    anchorScopeQueries.findZeroArgNameFromAnchor(anchorPremise),
                                    anchorScopeQueries.findOneArgNameFromAnchor(anchorPremise),
                                    this->definitions.configurations(), this->definitions.entries())) {
                                recordVariableCopy(tempMb, constant);
                                if (contraLB != nullptr) recordVariableCopy(contraLB, constant);
                                std::ostringstream line;
                                line << "[STEP-PARTNER-COPY] variable=" << digitArg
                                     << " constant=" << constant
                                     << " step=" << tempMb->exprKey()
                                     << " conjecture=" << expr << '\n';
                                diagnosticsLog() << line.str() << std::flush;
                            }
                        }

                        // update dependency table (original entry collects this auxy)
                        dependencyTable.originalAuxyMap[dependencyTable.originalIndex] = DependencyItem();
                        dependencyTable.originalAuxyMap[dependencyTable.originalIndex].auxies.insert(dependencyTable.auxyIndex);
                        dependencyTable.originalAuxyMap[dependencyTable.originalIndex].expr = expr;
                        dependencyTable.auxyOriginalMap[dependencyTable.auxyIndex] = dependencyTable.originalIndex;
                        // The step-win seam resolves a closed step block to its
                        // triad through this record
                        // (D-517).
                        dependencyTable.stepBlockOriginal[tempMb] = dependencyTable.originalIndex;
                        dependencyTable.auxyIndex += 1;
                    } else {
                        assignBlockStratum(existingTempMb);
                    }

                    // --- Recursion block #2 (equality side-chain) -----------------------------
                    const std::string tempExpr3 = std::string("(=[s(") + recArg + ")," + zeroArgName + "])";
                    const std::string tempExpr4 = std::string("(=[") + digitArg + "," + zeroArgName + "])";

                    if (Memory* existingTempMb2 = simpleMapStore.findChild(memoryBlock, tempExpr3); existingTempMb2 == nullptr) {
                        Memory* tempMb2 = lbStore.create<Memory>();
                        simpleMapStore.linkChild(memoryBlock, tempExpr3, tempMb2);

                        tempMb2->level = static_cast<int>(index + 1);
                        tempMb2->parentMemory = memoryBlock;
                        // _induction_<recN>_ marker: recursion-block-#2
                        // instances across DIFFERENT induction triads share
                        // the same substituted equality (distinct routing
                        // keys (=[s(recN),zero]), identical exprKey after
                        // substitution — Rule 12), making coexisting LBs
                        // chain-identical; the full chain is the LB identity
                        // and the deload file identity. The suffix carries
                        // the per-triad recArg so every instance is disjoint.
                        // Parsers are unaffected (getArgs reads only the
                        // first [...] window); the routing key
                        // (tempExpr3) and the recursion hypothesis keep the
                        // unmarked form.
                        tempMb2->setExprKey(
                            tempExpr4 + "_induction_" + recArg + "_");
                        tempMb2->activationStratum = UINT16_MAX;
                        assignBlockStratum(tempMb2);
                        scopeTypes.assignLbVarDefinitionSets(*tempMb2);
                        record(tempMb2, nullptr, [tempMb2, tempExpr4, partner, zeroArgName, sName] {
                            tempMb2->recursionHypothesisId =
                                tempMb2->nameMap.encode(tempExpr4);
                            tempMb2->isPartOfRecursion = true;
                            // The zero block reads the functions' values at
                            // the zero and at its successor (route 7,
                            // D-889).
                            assert(!sName.empty() && "zero block: the anchor names its successor");
                            tempMb2->inductionSuccessorId = tempMb2->nameMap.encode(sName);
                            // A zero block releases the successor case of the
                            // partner's zero-or-successor OR
                            // (D-588).
                            if (!partner.empty()) {
                                tempMb2->twinPartnerId = tempMb2->nameMap.encode(partner);
                                tempMb2->twinZeroId = tempMb2->nameMap.encode(zeroArgName);
                                tempMb2->twinSuccessorId = tempMb2->nameMap.encode(sName);
                                tempMb2->twinExperiment = TwinExperiment::successorCase;
                            }
                        });

                        // Register toBeProved (status=2) BEFORE adding expression (status=0).
                        // When head == tempExpr4 (e.g. companion theorem where head is (=[7,2])),
                        // the status=0 add puts it in intKnownStatements, which would cause
                        // the status=2 call to return early without creating the toBeProved entry.
                        const int headAuxyIndex = dependencyTable.auxyIndex;
                        record(tempMb2, goalAdmissionSecond(head, tempMb2), [seedExpression, tempMb2, head, iteration,
                                                                             headAuxyIndex] {
                            seedExpression(head,
                                           *tempMb2,
                                           iteration,
                                           2,
                                           nullptr, 0,
                                           TransientOrigin{},
                                           -1,
                                           headAuxyIndex,
                                           StrSpan("main", 4),
                                           false);
                        });

                        record(tempMb2, nullptr, [seedExpression, tempMb2, tempExpr4, iteration] {
                            const int lvRun4[1] = { tempMb2->level };
                            const TransientOrigin or2{ true, OriginTag::recursion, nullptr, 0 };
                            seedExpression(tempExpr4, *tempMb2, iteration, 0, lvRun4, 1, or2, -1, -1, StrSpan("main", 4), false);
                            tempMb2->isActive = false;
                        });

                        // The base case of a lemma whose head is constructed
                        // through flattened integration implications receives two
                        // more names of every other induction variable the head
                        // names (D-736): gcd(a, 0) = a with
                        // a·1 = a binds three rule variables to a, and rule
                        // variables bind only distinct names.
                        const LogicalEntity* headEntity = (head.empty() || head[0] != '(')
                            ? nullptr
                            : this->definitions.compiledEntity(extractExpressionSpan(StrSpan(head)));
                        for (const std::string& copyVariable :
                                VariableCopyDetector::baseCaseCopyVariables(head, headEntity, digitArg, digits)) {
                            recordVariableCopy(tempMb2, copyVariable);
                            recordVariableCopy(tempMb2, copyVariable + "_copy");
                        }
                        for (const std::string& copyVar : fixedConstantCopies.headOnly) {
                            if (copyVar.find("_copy") == std::string::npos)
                                recordVariableCopyIfParentShared(tempMb2, memoryBlock, copyVar);
                        }

                        this->permanentBodies.push_back(tempMb2);

                        dependencyTable.auxyOriginalMap[dependencyTable.auxyIndex] = dependencyTable.originalIndex;
                        dependencyTable.originalAuxyMap[dependencyTable.originalIndex].auxies.insert(dependencyTable.auxyIndex);
                        dependencyTable.originalInductionVariableMap[dependencyTable.originalIndex] = std::make_tuple(digitArg, std::to_string(memoryBlock->recursionCounter));
                        if (strongInduction)
                            dependencyTable.strongInductionOriginals.insert(dependencyTable.originalIndex);
                        dependencyTable.auxyIndex += 1;
                        dependencyTable.originalIndex += 1;
                        memoryBlock->recursionCounter += 1;
                    } else {
                        assignBlockStratum(existingTempMb2);
                    }
                }

                // finally mark head as "to be proved" at the original block too.
                // Whether the goal block already knows the head is decided in
                // the goal block's order; a known head's theorem is published
                // after the seeding, in registration order.
                const std::size_t directRow = this->directTheorems.size();
                this->directTheorems.push_back(DirectTheorem{
                    gl::ImplicationBuilder::reconstructImplication(chain, head), memoryBlock, false });
                record(memoryBlock, goalAdmissionSecond(head, memoryBlock),
                       [this, seedExpression, memoryBlock, head, iteration, directRow, markedGoalPending,
                        &dependencyTable, firstWait, waitEnd = dependencyTable.weakTransferWaits.size()] {
                    const StatementFlags* headRow = lookupStatementFlags(
                        memoryBlock->intKnownStatements, memoryBlock->nameMap, head, "main");
                    if (headRow != nullptr) {
                        // Head already derived (e.g. from anchor disintegration) — register directly
                        this->directTheorems[directRow].known = true;
                    } else {
                        seedExpression(head, *memoryBlock, iteration, 2, nullptr, 0, TransientOrigin{}, -1, -1, StrSpan("main", 4), false);
                    }
                    if (firstWait < waitEnd) {
                        const NameId goalName = memoryBlock->nameMap.lookup(StrSpan(head));
                        assert(goalName != 0);
                        for (std::size_t id = firstWait; id < waitEnd; ++id) {
                            WeakTransferWait& wait = dependencyTable.weakTransferWaits[id];
                            assert(wait.goal == memoryBlock && wait.goalName == 0);
                            wait.goalName = goalName;
                        }
                    }
                    // The goal step is done: the goal is registered, or the
                    // theorem is published directly.
                    if (markedGoalPending) {
                        assert(memoryBlock->goalPending
                            && "addTheoremToMemory: the goal block's mark survives until its goal step");
                        memoryBlock->goalPending = false;
                    }
                });
            }

            // Antisymmetry-shaped conjecture: the variable-copy axiom
            // (=[X,X_copy]) at this innermost LB, so the equivalence class
            // can generate the all-distinct statement variants the exact
            // request match needs; the induction triads above and the
            // contradiction LBs below receive it by mail (D-235).
            {
                std::string copyVar;
                if (gl::VariableCopyDetector::detectAntisymmetryCopyVar(chain, head, copyVar))
                    recordVariableCopy(memoryBlock, copyVar);
            }
            // Defined-set conjecture: the head is a property of a set D that
            // a premise defines from one number n, so the proof about D's
            // members needs a second name of n; the copy axiom (=[n,n_copy])
            // at this innermost LB supplies it
            // (D-599).
            {
                std::string copyVar;
                if (gl::VariableCopyDetector::detectDefinedSetCopyVar(chain, head,
                        this->definitions.configurations(), copyVar))
                    recordVariableCopy(memoryBlock, copyVar);
            }
            // Repeated number slots: an atom holding a variable at two number
            // slots (A4's r·r = d) needs the value under two names, because
            // the exact normalized-key match binds distinct rule variables
            // only to distinct names; the copy axiom (=[v,v_copy]) at this
            // innermost LB gives each such value its second name
            // (D-775).
            for (const std::string& copyVar : gl::VariableCopyDetector::repeatedNumberSlotCopyVariables(
                    chain, head, this->definitions.configurations()))
                recordVariableCopy(memoryBlock, copyVar);
            // Fixed constants at element slots: an atom holding one of its own
            // fixed element parameters' anchor constants at an element slot
            // (E1's a¹ = p: 1 at the exponent of power[…,i0,…,i1,a,n,p]) cannot
            // be read by a rule with a variable there, since every rule over the
            // atom names the same constant at the fixed slot; the copy axiom
            // (=[c,c_copy]) of each such constant gives the second name
            // (D-776).
            // The names of further element-slot occurrences (those with a
            // `_copy` suffix) go to the conjecture's own induction step
            // blocks instead (D-878). Head-only first names stay on leaf
            // premise blocks and otherwise go to this conjecture's own child
            // blocks so unrelated descendants do not pull them via mail
            // (D-1204).
            for (const std::string& copyVar : fixedConstantCopies.premise)
                if (copyVar.find("_copy") == std::string::npos)
                    recordVariableCopy(memoryBlock, copyVar);
            for (const std::string& copyVar : fixedConstantCopies.headOnly)
                if (copyVar.find("_copy") == std::string::npos)
                    recordVariableCopyIfLeaf(memoryBlock, copyVar);

            // A primed contradiction block's own records, its fuel and the
            // fuel's paired mailOut write — see the comment at the chain-walk
            // LB-creation site for the rationale (documented exception to the
            // fillMailOut sole-writer invariant).
            const auto recordContradictionSeed = [&record, seedExpression, iteration, trackHistory, maxOriginsLocal](
                    Memory* contradictionLB, const std::string& theorem, const std::string& fuel) {
                record(contradictionLB, nullptr, [seedExpression, contradictionLB, theorem, fuel, iteration,
                                                  trackHistory, maxOriginsLocal] {
                    contradictionLB->primedForContradiction = true;
                    contradictionLB->contradictionTheoremId =
                        contradictionLB->nameMap.encode(theorem);
                    const int lvRun[1] = { contradictionLB->level };
                    const TransientOrigin origin{ true, OriginTag::taskFormulation, nullptr, 0 };
                    seedExpression(fuel, *contradictionLB, iteration, 0, lvRun, 1, origin, -1, -1, StrSpan("main", 4), false,
                        /*allowOrDisintegration=*/false, /*registeredOut=*/nullptr,
                        /*recursionHead=*/false, /*convergenceMailOut=*/nullptr,
                        /*replayKinds=*/0, /*replayIntegrationDepth=*/-1,
                        /*integrationPremise=*/false, /*conjecturePremise=*/true);
                    // The statement ships with or without history; only its
                    // history row depends on trackHistory.
                    ExpressionWithValidity ev(fuel, "main");
                    contradictionLB->insertMailOutStatement(
                        StrSpan(ev.original), StrSpan(ev.validityName),
                        lvRun, 1);
                    const NameId fuelId = contradictionLB->nameMap.lookup(StrSpan(ev.original));
                    if (fuelId != 0
                        && contradictionLB->lbMemory.pendingUnconditionalOrdis.lookup(fuelId) != 0) {
                        contradictionLB->setMailOutStatementFlag(StrSpan(ev.original),
                            StrSpan(ev.validityName), kMailStatementFlagUnconditionalOrdis, -1);
                    }
                    if (trackHistory) {
                        contradictionLB->addMailOutOrigin(
                            StrSpan(ev.original), StrSpan(ev.validityName),
                            origin.tag, origin.deps, origin.depN,
                            maxOriginsLocal);
                    }
                });
            };

            // --- Incubator: create contradiction LB ---
            if (parameters.try_contradiction && !proved) {
                // Trap: reformulated operator conjecture?
                // head = =[x,a], one non-anchor operator premise, equality concerns output var.
                // Create __contradiction__(op[a]) under the ANCHOR (predecessor), seeded with
                // clean operator expression. Any contradiction in that LB -> !(op[a]).
                bool reformulatedOperator = false;
                if (parameters.incubator_mode) {
                    std::string eqExpr = ce::extractExpression(head);
                    if (eqExpr == "=" && chain.size() >= 2) {
                        const std::string& lastPremise = chain.back();
                        std::string opName = ce::extractExpression(lastPremise);
                        const ce::CoreExpressionConfig* cfg = this->definitions.coreConfig(StrSpan(opName));
                        if (cfg != nullptr && !cfg->outputIndices.empty() && cfg->incubatorEqualityHead) {
                            int outIdx = cfg->outputIndices[0];
                            std::vector<std::string> opArgs = ce::getArgs(lastPremise);
                            std::vector<std::string> eqArgs = ce::getArgs(head);
                            if (eqArgs.size() == 2 && outIdx < static_cast<int>(opArgs.size())) {
                                std::string x = opArgs[outIdx];
                                std::string a_out;
                                if (eqArgs[0] == x) a_out = eqArgs[1];
                                else if (eqArgs[1] == x) a_out = eqArgs[0];

                                if (!a_out.empty()) {
                                    // Back-reformulate: clean operator with original output var
                                    opArgs[outIdx] = a_out;
                                    std::string cleanOp = "(" + opName + "[";
                                    for (size_t ci = 0; ci < opArgs.size(); ++ci) {
                                        if (ci > 0) cleanOp += ",";
                                        cleanOp += opArgs[ci];
                                    }
                                    cleanOp += "])";

                                    std::vector<std::string> outerChain(chain.begin(), chain.end() - 1);
                                    std::string negCleanOp = "!" + cleanOp;
                                    std::string contrTheorem = gl::ImplicationBuilder::reconstructImplication(outerChain, negCleanOp);

                                    // Create __contradiction__(op[a]) under the predecessor (Anchor LB)
                                    Memory* predecessor = memoryBlock->parentMemory;
                                    const std::string contradictionKey = "__contradiction__" + cleanOp;
                                    if (predecessor != nullptr) {
                                        if (Memory* existingContraLB = simpleMapStore.findChild(predecessor, contradictionKey); existingContraLB == nullptr) {

                                            Memory* contradictionLB = lbStore.create<Memory>();
                                            simpleMapStore.linkChild(predecessor, contradictionKey, contradictionLB);

                                            contradictionLB->parentMemory = predecessor;
                                            contradictionLB->level = static_cast<int>(index);
                                            contradictionLB->setExprKey(contradictionKey);
                                            contradictionLB->activationStratum = UINT16_MAX;
                                            assignBlockStratum(contradictionLB);
                                            scopeTypes.assignLbVarDefinitionSets(*contradictionLB);

                                            this->permanentBodies.push_back(contradictionLB);

                                            // Seed with clean operator expression as fuel
                                            recordContradictionSeed(contradictionLB, contrTheorem, cleanOp);
                                        } else {
                                            assignBlockStratum(existingContraLB);
                                        }
                                    }
                                    reformulatedOperator = true;
                                }
                            }
                        }
                    }
                }

                if (!reformulatedOperator) {
                    const std::string contradictionKey = "__contradiction__" + head;
                    Memory* contradictionLB = simpleMapStore.findChild(memoryBlock, contradictionKey);
                    if (contradictionLB == nullptr) {
                        contradictionLB = lbStore.create<Memory>();
                        simpleMapStore.linkChild(memoryBlock, contradictionKey, contradictionLB);

                        contradictionLB->parentMemory = memoryBlock;
                        contradictionLB->level = static_cast<int>(index + 1);
                        contradictionLB->setExprKey(contradictionKey);
                        contradictionLB->activationStratum = UINT16_MAX;
                        assignBlockStratum(contradictionLB);
                        scopeTypes.assignLbVarDefinitionSets(*contradictionLB);

                        this->permanentBodies.push_back(contradictionLB);

                        // Add the head expression as fuel (status 0)
                        recordContradictionSeed(contradictionLB,
                            gl::ImplicationBuilder::reconstructImplication(chain, gl::DefinitionExpansion::negate(head)),
                            head);
                    } else {
                        assignBlockStratum(contradictionLB);
                    }
                    for (const std::string& copyVar : fixedConstantCopies.headOnly)
                        if (copyVar.find("_copy") == std::string::npos)
                            recordVariableCopyIfParentShared(contradictionLB, memoryBlock, copyVar);
                }
            }

            // --- Incubator: complementary contradiction LB (reductio) ---
            // Assumes the NEGATION of the head; a contradiction then proves
            // the conjecture itself. Dual of the try_contradiction LB above,
            // which assumes the head verbatim and can only ever disprove it.
            // Enabled either batch-wide via try_contradiction_negated_head or
            // selectively in incubator mode via per-MPL
            // incubator_negated_head_contradiction.
            const bool spawnNegatedHeadContradiction =
                parameters.try_contradiction_negated_head
                || (parameters.incubator_mode
                    && this->definitions.allowsIncubatorNegatedHeadContradiction(head));
            if (spawnNegatedHeadContradiction && !proved) {
                const std::string negHead = gl::DefinitionExpansion::negate(head);
                const std::string contradictionKey = "__contradiction__" + negHead;
                Memory* contradictionLB = simpleMapStore.findChild(memoryBlock, contradictionKey);
                if (contradictionLB == nullptr) {
                    contradictionLB = lbStore.create<Memory>();
                    simpleMapStore.linkChild(memoryBlock, contradictionKey, contradictionLB);

                    contradictionLB->parentMemory = memoryBlock;
                    contradictionLB->level = static_cast<int>(index + 1);
                    contradictionLB->setExprKey(contradictionKey);
                    contradictionLB->activationStratum = UINT16_MAX;
                    assignBlockStratum(contradictionLB);
                    scopeTypes.assignLbVarDefinitionSets(*contradictionLB);

                    this->permanentBodies.push_back(contradictionLB);

                    // Add the negated head as fuel (status 0)
                    recordContradictionSeed(contradictionLB,
                        gl::ImplicationBuilder::reconstructImplication(chain, head),
                        negHead);
                } else {
                    assignBlockStratum(contradictionLB);
                }
                for (const std::string& copyVar : fixedConstantCopies.headOnly)
                    if (copyVar.find("_copy") == std::string::npos)
                        recordVariableCopyIfParentShared(contradictionLB, memoryBlock, copyVar);
            }

        }
    }
}

/// @brief Whether a head-switched mirror is the SAME statement as
///        its source up to a renaming of bound variables — the
///        normalize-recognize-skip test of the mirror pre-emit.
///
/// @details
/// A conjecture of the totality shape — symmetric binder prefix,
/// identically-guarded element binders — head-switches into an
/// alpha-variant of itself (rename 9↔10 and the two `(in[·,1])`
/// binder blocks exchange); scheduling that mirror as its own
/// conjecture grid proves the identical statement twice. The test:
///
/// 1. Disintegrate both strings into (chain, head); equal chain
///    lengths required.
/// 2. Derive the candidate variable bijection π from the
///    token-aligned pairing of the two heads: the delimiter
///    skeletons must match byte-for-byte, and every differing token
///    pair must be two BOUND variables, accumulated into a
///    consistent bijection (identity pairs of bound variables are
///    recorded too; unconstrained bound variables complete as
///    identity).
/// 3. Verify π globally: the π-image of the source's chain links
///    (premise plus bound-var list, token-boundary substitution)
///    must equal the mirror's links as a MULTISET. Multiset — not
///    sequence — because the renaming legitimately exchanges
///    identically-shaped binder blocks; both strings are
///    well-formed theorems, so each side's own binder order is
///    scope-legal and multiset equality under π is statement
///    equality.
///
/// A structural mismatch anywhere (head skeletons differ, a
/// non-bound token differs, π inconsistent, chain multisets differ)
/// returns false — the mirror is a genuinely different statement
/// (the Peano or0 parents) and stays scheduled.
///
/// @param original The source conjecture (compiled form).
/// @param mirror   Its `headSwitchOne` output (compiled form).
/// @return True iff the mirror is an alpha-variant of the source.
/// @invariant Pure — no analyzer state is read beyond
///            `coreExpressionMap` (the disintegration walk) and no
///            state is written.
/// @see headSwitchOne — the mirror producer; the pre-emit block in
///      `analyzeExpressions` — the sole production caller.
bool ProofGridBuilder::mirrorIsAlphaVariant(const std::string& original,
                                              const std::string& mirror) const {
    // 1. Disintegrate both sides.
    std::vector<std::tuple<std::string, std::vector<std::string>,
                           std::set<std::string>>> chainO, chainM;
    const std::string headO =
        ce::disintegrateImplication(original, chainO, this->definitions.configurations());
    const std::string headM =
        ce::disintegrateImplication(mirror, chainM, this->definitions.configurations());
    if (chainO.size() != chainM.size()) return false;

    // Bound-variable universe of the source (every binder-list entry).
    std::set<std::string> bound;
    for (const auto& link : chainO)
        for (const std::string& v : std::get<1>(link)) bound.insert(v);

    // 2. Candidate bijection from the token-aligned head pairing.
    const auto isTokByte = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
            || (c >= '0' && c <= '9') || c == '_';
    };
    std::map<std::string, std::string> pi;     // source var -> mirror var
    std::map<std::string, std::string> piInv;
    {
        std::size_t i = 0, j = 0;
        while (i < headO.size() || j < headM.size()) {
            const bool ta = i < headO.size() && isTokByte(headO[i]);
            const bool tb = j < headM.size() && isTokByte(headM[j]);
            if (ta != tb) return false;
            if (!ta) {
                if (i >= headO.size() || j >= headM.size()
                    || headO[i] != headM[j]) return false;
                ++i; ++j;
                continue;
            }
            const std::size_t i0 = i, j0 = j;
            while (i < headO.size() && isTokByte(headO[i])) ++i;
            while (j < headM.size() && isTokByte(headM[j])) ++j;
            const std::string tokO = headO.substr(i0, i - i0);
            const std::string tokM = headM.substr(j0, j - j0);
            const bool boundO = bound.count(tokO) != 0;
            const bool boundM = bound.count(tokM) != 0;
            if (tokO != tokM && (!boundO || !boundM)) return false;
            if (boundO != boundM) return false;
            if (boundO) {
                const auto it = pi.find(tokO);
                if (it != pi.end()) {
                    if (it->second != tokM) return false;
                } else {
                    if (piInv.count(tokM)) return false;
                    pi[tokO] = tokM;
                    piInv[tokM] = tokO;
                }
            }
        }
    }
    // Complete π to a permutation: untouched bound variables map to
    // themselves (must not collide with an existing image).
    for (const std::string& v : bound) {
        if (pi.count(v)) continue;
        if (piInv.count(v)) return false;
        pi[v] = v;
        piInv[v] = v;
    }

    // 3. Global verification: π-image of the source links == mirror links
    //    as a multiset (premise + ordered bound-var list per link).
    const char SEP = '\x01';
    std::vector<std::string> imgO, keysM;
    imgO.reserve(chainO.size());
    keysM.reserve(chainM.size());
    for (const auto& link : chainO) {
        std::string key = ce::replaceKeysInString(std::get<0>(link), pi);
        for (const std::string& v : std::get<1>(link)) {
            key += SEP;
            const auto it = pi.find(v);
            key += (it != pi.end()) ? it->second : v;
        }
        imgO.push_back(std::move(key));
    }
    for (const auto& link : chainM) {
        std::string key = std::get<0>(link);
        for (const std::string& v : std::get<1>(link)) {
            key += SEP;
            key += v;
        }
        keysM.push_back(std::move(key));
    }
    std::sort(imgO.begin(), imgO.end());
    std::sort(keysM.begin(), keysM.end());
    return imgO == keysM;
}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)
void ProofGridBuilder::prefillIntegrationMapsRecursive(Memory* mb) {
    if (mb == nullptr) return;
    if (mb->isPartOfRecursion)
    {
        return;
    }

    // Collect expression keys from the current block and all its predecessors
    std::vector<std::string> exprKeys;
    Memory* current = mb;
    while (current != nullptr) {
        if (!current->exprKey().empty()) {
            exprKeys.push_back(current->exprKey());
        }
        current = current->parentMemory;
    }

    // Process all collected expressions for the current block *mb
    for (const std::string& expr : exprKeys) {
        const StrSpan coreSpan = extractExpressionSpan(StrSpan(expr));
        if (this->definitions.operatorNames().find(std::string_view(coreSpan.ptr,
                static_cast<std::size_t>(coreSpan.len))) != this->definitions.operatorNames().end()) {
            const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(coreSpan);
            assert(cfg && "prefillIntegrationMapsRecursive: operator core must be in coreExpressionMap");

            const LogicalEntity* le = this->definitions.compiledEntity(coreSpan);
            assert(le && "prefillIntegrationMapsRecursive: operator core must be compiled");

            if (!equalSpans(StrSpan(le->category), StrSpan("atomic", 6))) {
                assert(!cfg->outputIndices.empty());

                std::vector<std::string> args = ce::getArgs(expr);
                // Assuming the operator has one output variable as implied by context
                int outIdx = cfg->outputIndices[0];

                assert(outIdx >= 0 && outIdx < static_cast<int>(args.size()));

                std::string outputArg = args[outIdx];

                std::map<std::string, std::string> replacementMap;
                replacementMap[outputArg] = "marker";
                std::string rplExpr2 = ce::replaceKeysInString(expr, replacementMap);

                std::vector<std::string> tempArgs = ce::getArgs(rplExpr2);
                std::set<std::string> argSet(tempArgs.begin(), tempArgs.end());

                // Per instructions: erase marker from argSet and call prepareIntegration
                assert(argSet.find("marker") != argSet.end());

                argSet.erase("marker");
                StrSpan unchRun[ExecutionParameters::MAX_ARITY];
                int32_t unchN = 0;
                for (const std::string& a : argSet) {
                    assert(unchN < ExecutionParameters::MAX_ARITY
                        && "prepareIntegration: unchangeable args exceed MAX_ARITY");
                    unchRun[unchN++] = StrSpan(a);
                }
                integrationProcessor.prepareIntegration(StrSpan(rplExpr2), unchRun, unchN, *mb, StrSpan("main", 4), StrSpan());
            }
        }
    }

    // Recurse into children
    simpleMapStore.forEachChild(mb, [&](const gl::StrSpan&, Memory* child) {
        prefillIntegrationMapsRecursive(child);
    });
}

//#pragma optimize("", off)

/// @brief Whether a goal cites a `(1)`-typed anchor slot value as a
///        combinable argument: the trigger of the anchor-numeral
///        exception.
///
/// @details
/// The goal is expanded to base form (`DefinitionExpansion::expandToBaseForm`
/// unfolds every compiled `and` / `or` / `implication` / `existence` name),
/// so every remaining atom `(name[args])` names a configured expression.
/// An argument equal to a slot value counts only when its position is
/// combinable in that expression's `definition_sets`, the flag the
/// conjecturer generalises over. A fixed definition parameter (the flag
/// off, as `nontrivialFactor`'s lower bound `i2` or `prime`'s `i1` and
/// `i2`) belongs to the definition and is no value the theorem is about,
/// so it never triggers the exception (D-548).
/// Quantifier lists `(>[...]` are no atoms and are skipped.
///
/// @param goal The goal text as queued (compiled or base form).
/// @param slotValues The batch anchor's `(1)`-typed slot values.
/// @return True when some atom cites a slot value at a combinable position.
/// @invariant Every atom of the base form names a configured expression
///            whose `definition_sets` covers each argument position
///            (asserted).
/// @see prehandleAnchor (the caller); I-188.
bool ProofGridBuilder::goalCitesSlotValueAsArgument(const std::string& goal,
    const std::set<std::string>& slotValues) const {
    const DefinitionExpansion expansion(definitions.configurations(), definitions.entries());
    const std::string base = expansion.expandToBaseForm(goal);
    const StrSpan text(base);
    for (int32_t open = 0; open < text.len; ++open) {
        if (text.ptr[open] != '[') continue;
        int32_t start = open;
        while (start > 0 && text.ptr[start - 1] != '(') --start;
        assert(start > 0 && "goalCitesSlotValueAsArgument: an argument list without its expression");
        int32_t close = open + 1;
        while (close < text.len && text.ptr[close] != ']') ++close;
        assert(close < text.len && "goalCitesSlotValueAsArgument: an unclosed argument list");
        const StrSpan name(text.ptr + start, open - start);
        if (equalSpans(name, StrSpan(">", 1))) {
            open = close;
            continue;
        }
        assert(definitions.configuredNames().count(std::string_view(name.ptr, static_cast<std::size_t>(name.len))) != 0
            && "goalCitesSlotValueAsArgument: a base-form atom names no configured expression");
        const ce::CoreExpressionConfig* config = definitions.coreConfig(name);
        assert(config != nullptr && "goalCitesSlotValueAsArgument: a configured expression without its configuration");
        int32_t position = 0;
        int32_t from = open + 1;
        for (int32_t at = open + 1; at <= close; ++at) {
            if (at < close && text.ptr[at] != ',') continue;
            const StrSpan argument(text.ptr + from, at - from);
            ++position;
            from = at + 1;
            bool slotValue = false;
            for (const std::string& value : slotValues)
                slotValue = slotValue || equalSpans(argument, StrSpan(value));
            if (!slotValue) continue;
            const std::pair<std::string, bool>* definitionSet =
                CompiledDefinitionRegistry::findDefinitionSet(config, position);
            assert(definitionSet != nullptr
                && "goalCitesSlotValueAsArgument: a configured position without a definition set");
            if (definitionSet->second) return true;
        }
        open = close;
    }
    return false;
}

/// @brief Collect anchor-bound argument names appearing inside hypothetical
///        assumptions opened when proving @p goal, iteratively without
///        leaking local bound variables.
///
/// @details
/// Uses an iterative worklist over positive simple atoms (`compiledEntity`):
/// - `"atomic"` and `"existence"` goals open no hypothetical sub-premises and
///   contribute nothing.
/// - `"and"` pushes each positive simple conjunct onto the worklist with
///   substituted parameters.
/// - `"implication"` inserts substituted formal-parameter arguments of all
///   premises (`elements[0 .. size - 2]`) into @p out and pushes a positive
///   simple conclusion (`elements.back()`) onto the worklist.
/// - `"or"` inserts substituted formal-parameter arguments of every disjunct
///   into @p out (hypothetical premises assumed negated under OR-integration).
/// Local bound variables absent from the enclosing `LogicalEntity` signature
/// map to empty strings so they never alias outer anchor slot indices.
///
/// @param goal Queued goal text from `intToBeProved`.
/// @param out Set receiving every collected outer-bound assumption argument
///            (cumulative; caller clears if a fresh set is desired).
/// @return Nothing.
/// @invariant @p goal is non-empty, every reached positive simple entity
///            resolves in `definitions.compiledEntity`, `"and"` /
///            `"implication"` elements are non-empty simple expressions,
///            expansion is acyclic (asserts per-path depth at most `128`,
///            with `(name, actualArgs)` state deduplication), and signature
///            arities match actual argument counts (all asserted).
/// @see prehandleAnchor, goalCitesSlotValueAsArgument.
void ProofGridBuilder::collectGoalAssumptionArgs(const std::string& goal,
    std::set<std::string>& out) const {
    assert(!goal.empty()
        && "collectGoalAssumptionArgs: queued goal must be non-empty");
    if (goal[0] == '!' || !ce::expressionIsSimple(goal)) return;

    struct WorkItem {
        std::string name;
        std::vector<std::string> actualArgs;
        int depth = 0;
    };

    const StrSpan rootCore = extractExpressionSpan(StrSpan(goal));
    std::vector<WorkItem> stack;
    stack.push_back({
        std::string(rootCore.ptr, static_cast<std::size_t>(rootCore.len)),
        ce::getArgs(goal),
        0
    });

    std::set<std::pair<std::string, std::vector<std::string>>> visited;
    while (!stack.empty()) {
        const WorkItem item = std::move(stack.back());
        stack.pop_back();
        assert(item.depth <= 128
            && "collectGoalAssumptionArgs: definition graph must be acyclic");
        if (!visited.emplace(item.name, item.actualArgs).second) continue;

        const LogicalEntity* le = this->definitions.compiledEntity(StrSpan(item.name));
        assert(le != nullptr
            && "collectGoalAssumptionArgs: compiled goal or entity element must resolve in definitions");

        assert((le->category == "atomic" || le->category == "existence"
                || le->category == "and" || le->category == "implication" || le->category == "or")
            && "collectGoalAssumptionArgs: unexpected LogicalEntity category");
        if (le->category == "atomic" || le->category == "existence") continue;

        const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
        assert(sigArgs.size() == item.actualArgs.size()
            && "collectGoalAssumptionArgs: actual argument count mismatches signature arity");
        std::unordered_map<std::string, std::string> paramMap;
        paramMap.reserve(sigArgs.size());
        for (std::size_t i = 0; i < sigArgs.size(); ++i)
            paramMap.emplace(sigArgs[i], item.actualArgs[i]);

        const auto mapElementArgs = [&paramMap](const std::string& elem) {
            std::vector<std::string> mapped;
            for (const std::string& tok : ce::getArgs(elem)) {
                const auto it = paramMap.find(tok);
                mapped.push_back(it != paramMap.end() ? it->second : std::string());
            }
            return mapped;
        };

        if (le->category == "and") {
            assert(!le->elements.empty()
                && "collectGoalAssumptionArgs: compiled and must have at least one element");
            for (const std::string& elem : le->elements) {
                assert(!elem.empty() && ce::expressionIsSimple(elem)
                    && "collectGoalAssumptionArgs: compiled and element must be non-empty simple expression");
                if (elem[0] != '!') {
                    const StrSpan elemCore = extractExpressionSpan(StrSpan(elem));
                    stack.push_back({
                        std::string(elemCore.ptr, static_cast<std::size_t>(elemCore.len)),
                        mapElementArgs(elem),
                        item.depth + 1
                    });
                }
            }
        } else if (le->category == "implication") {
            assert(le->elements.size() >= 2
                && "collectGoalAssumptionArgs: compiled implication must have premises and head");
            for (std::size_t i = 0; i + 1 < le->elements.size(); ++i) {
                for (const std::string& arg : mapElementArgs(le->elements[i])) {
                    if (!arg.empty()) out.insert(arg);
                }
            }
            const std::string& head = le->elements.back();
            assert(!head.empty() && ce::expressionIsSimple(head)
                && "collectGoalAssumptionArgs: compiled implication head must be non-empty simple expression");
            if (head[0] != '!') {
                const StrSpan headCore = extractExpressionSpan(StrSpan(head));
                stack.push_back({
                    std::string(headCore.ptr, static_cast<std::size_t>(headCore.len)),
                    mapElementArgs(head),
                    item.depth + 1
                });
            }
        } else {
            assert(le->category == "or"
                && "collectGoalAssumptionArgs: expected or category");
            assert(le->elements.size() >= 2
                && "collectGoalAssumptionArgs: compiled or must have at least two disjuncts");
            for (const std::string& elem : le->elements) {
                for (const std::string& arg : mapElementArgs(elem)) {
                    if (!arg.empty()) out.insert(arg);
                }
            }
        }
    }
}

/// @brief Grid-wide axed-anchor pre-pass: walk the LB tree once; outside
///        recursion subtrees every LB under the batch anchor mints its
///        axed x-names into `intAxedVariables` AND registers its
///        x-substituted anchor expression as a `{-1}`-tier statement with
///        an `anchor handling` history line; recursion subtrees take one
///        of two containment modes (set-only, or the anchor-numeral
///        mode, which holds the copied anchor like a block outside
///        recursion).
///
/// @details
/// For each LB whose ancestor chain reaches the batch anchor LB, the pass
/// collects two trace sets: `ownTraceVariables` (every argument cited by the
/// chain's `exprKey`s plus hypothetical assumption arguments from the LB's own
/// queued goals `intToBeProved` via `collectGoalAssumptionArgs`) and
/// `doorTraceVariables` (every argument in `ownTraceVariables` plus
/// hypothetical assumption arguments from ancestor LBs' queued goals).
/// `ownTraceVariables` determines which `(1)`-typed slots are x-copied in this
/// LB's own copied-anchor statement (preventing both ancestor-goal leakage and
/// unnecessary copies on `atomic` or `existence` goals), while
/// `doorTraceVariables` mints `intAxedVariables` (slot value `6` becomes `x6`)
/// so every descendant's armed door stays a superset of every ancestor's
/// copied anchor (D-272, D-788, D-1106).
/// The x-copy is the anchor-premise completion for rules whose element
/// arguments collide with anchor slot values (the element-vs-anchor-slot
/// collision, I-36 family); the minted axed set makes the containment checks —
/// the `addExprToMemoryBlock` prologue, the `addStatement` door, and the
/// orbit-commit refusal — drop every DERIVED x-citing deposit, so the copies
/// never breed x-facts. The statement write is direct — deliberately bypassing
/// those doors.
///
/// Recursion subtrees (D-272,
/// I-188): a block-#1 root whose goal (the
/// theorem head, queued verbatim at creation) cites a `(1)`-typed anchor
/// slot value as a combinable argument (`goalCitesSlotValueAsArgument`)
/// puts its whole subtree in the ANCHOR-NUMERAL mode: every LB mints its
/// axed names and registers its own copied anchor, as outside recursion,
/// so the armed doors refuse every derived x-citing deposit, the mailed
/// ancestor form included, and the x-names stay in the copied anchor
/// (D-788). Every other recursion subtree — block-#2
/// `_induction_` side-chains always included — is SET-ONLY: axed names
/// minted, no statement, the mailed ancestor form refused at the armed
/// door (a descendant's trace-accumulated axed set is a superset of its
/// ancestors'), keeping those induction sub-blocks entirely x-free.
///
/// @param mb Subtree root to process; the sole production caller passes
///           the grid root once per grid build (from `buildGrid`).
/// @param axedMode Threaded subtree mode: 0 outside recursion subtrees,
///                 1 set-only containment, 2 anchor-numeral mode
///                 (see the mode comment in the body); callers pass 0.
/// @invariant Registration is level-tier `{-1}` (definitional, not
///            derived) and dedup-guarded by the `intKnownStatements`
///            lookup, so re-walks never double-register.
/// @see `addExprToMemoryBlock` — the axed-containment door; SwDD
///      `20_core_concepts/06_anchors_and_scopes.md`.
void ProofGridBuilder::prehandleAnchor(Memory* mb, int axedMode) {
    if (mb == nullptr) return;

    // Recursion-subtree mode, threaded down the walk (only subtree roots
    // carry `isPartOfRecursion`):
    //   0 — outside recursion subtrees: mint + register (full treatment).
    //   1 — set-only containment: mint the axed names so the door refuses
    //       every x-citing deposit (the mailed ancestor-form axed anchor
    //       included); no statement. The subtree stays entirely x-free.
    //   2 — anchor-numeral subtree: mint + register, as in mode 0. Every
    //       LB holds its own copied anchor and its armed doors refuse every
    //       derived x-citing deposit, the mailed ancestor form included,
    //       so the x-names stay in the copied anchor
    //       (D-788). Chosen at a block-#1 recursion root
    //       whose goal (the theorem head verbatim) cites a `(1)`-typed
    //       anchor slot value as a combinable argument, never as a fixed
    //       definition parameter; block-#2 roots (`_induction_` equality
    //       side-chains) always take mode 1 — their synthetic
    //       `(=[digitArg,zero])` goal cites the zero numeral by
    //       construction, not because the theorem is about numerals.
    int mode = axedMode;
    const bool isSubtreeRoot = (axedMode == 0) && mb->isPartOfRecursion;
    if (isSubtreeRoot) mode = 1;

    const bool isAnchorLB = blockIdentity.isAnchorLb(*mb);

    // Skip the body work for the Anchor LB itself; still recurse below.
    if (!isAnchorLB) {

        // 1. Trace the hierarchy to find the specific Anchor Key
        std::string anchorExprKey;
        Memory* current = mb;
        std::set<std::string> ownTraceVariables;  // Chain exprKeys + own goal hypothetical assumptions
        std::set<std::string> doorTraceVariables; // Chain exprKeys + own & ancestor goal assumptions

        while (current != nullptr) {
            if (!current->exprKey().empty()) {
                // Check if this ancestor is the Anchor LB
                if (blockIdentity.isAnchorLb(*current)) {
                    anchorExprKey = current->exprKey();
                    break;
                }
                // Collect variables from the current trace element's key
                std::vector<std::string> kArgs = ce::getArgs(current->exprKey());
                ownTraceVariables.insert(kArgs.begin(), kArgs.end());
                doorTraceVariables.insert(kArgs.begin(), kArgs.end());
            }
            for (const DecodedToBeProvedRow& row :
                 decodeToBeProvedSorted(current->intToBeProved, current->nameMap)) {
                collectGoalAssumptionArgs(row.original, doorTraceVariables);
                if (current == mb) collectGoalAssumptionArgs(row.original, ownTraceVariables);
            }
            current = current->parentMemory;
        }

        // 2. If we found an anchor ancestor, proceed
        if (!anchorExprKey.empty()) {
            // 3. Collect the (1)-typed slot VALUES and build both replacement maps:
            //    `replacementMap` (chain exprKeys + own goal assumptions) drives this LB's
            //    copied anchor, while `doorReplacementMap` (adding ancestor goal assumptions)
            //    arms `intAxedVariables` so descendants stay a door superset.
            std::set<std::string> slotValues;
            const std::map<std::string, std::string> replacementMap =
                axedAnchorReplacements(anchorExprKey, ownTraceVariables, slotValues);
            std::set<std::string> doorSlotValues;
            const std::map<std::string, std::string> doorReplacementMap =
                axedAnchorReplacements(anchorExprKey, doorTraceVariables, doorSlotValues);

            // 3b. Anchor-numeral exception: at a block-#1 recursion root,
            //     scan the LB's own goals (the theorem head, queued
            //     verbatim at recursion-block creation) for a (1)-typed
            //     slot value cited as a combinable argument. A hit
            //     upgrades the subtree to mode 2 (copied anchor held).
            if (isSubtreeRoot
                && mb->exprKey().find("_induction_") == std::string::npos
                && !slotValues.empty()) {
                for (const DecodedToBeProvedRow& row :
                     decodeToBeProvedSorted(mb->intToBeProved, mb->nameMap)) {
                    if (goalCitesSlotValueAsArgument(row.original, slotValues)) { mode = 2; break; }
                }
            }

            // 3c/4. Mint every door-trace axed name (the armed door) and
            //    register this LB's own copied anchor in modes 0 and 2
            //    (D-272, D-788, D-1106):
            //    mode-1 subtrees mint the axed set but never hold the statement,
            //    so no x-citing firing can exist there. Every descendant's
            //    `doorReplacementMap` stays a superset of its ancestors'
            //    `replacementMap`, so mailed ancestor copies are refused at
            //    descendant doors while shorter ancestor goals do not leak
            //    extra copies into descendants.
            for (const auto& [originalVar, xVar] : doorReplacementMap)
                mb->intAxedVariables.mint(mb->nameMap.encode(xVar));
            registerAxedAnchor(*mb, anchorExprKey, replacementMap, mode != 1);
        }
    }

    // 5. Recurse into children, threading the subtree mode
    simpleMapStore.forEachChild(mb, [&](const gl::StrSpan&, Memory* child) {
        prehandleAnchor(child, mode);
    });
}

/// @brief Map each `(1)`-typed slot value of a batch-anchor expression that a
///        trace cites to its x-copy name.
///
/// @details
/// The anchor's slots are typed by `anchorInfo.definitionSets`; a slot typed
/// `(1)` (an element of the base domain, such as `i0` or `i1`) is copied
/// when its value in @p anchorExprKey is one of @p traceVariables and is not
/// already an x-name: value `6` maps to `x6`. Every `(1)`-typed slot value is
/// also collected into @p slotValues, the input of the anchor-numeral test.
/// The copies let a rule bind an element argument to an anchor slot value
/// (the element-versus-anchor-slot collision, I-36 family).
///
/// @param anchorExprKey The batch anchor expression as a theorem states it,
///        with `anchorInfo.arity` arguments.
/// @param traceVariables Every argument the trace cites: the exprKeys between
///        an LB and its anchor LB.
/// @param slotValues Receives every `(1)`-typed slot value; cleared first.
/// @return Original slot value to x-copy name, for the cited slots only.
/// @invariant Every `(1)`-typed slot index lies inside the anchor's argument
///            list (asserted).
/// @see prehandleAnchor.
std::map<std::string, std::string> ProofGridBuilder::axedAnchorReplacements(
    const std::string& anchorExprKey, const std::set<std::string>& traceVariables,
    std::set<std::string>& slotValues) const {
    const std::vector<std::string> args = ce::getArgs(anchorExprKey);
    slotValues.clear();
    std::map<std::string, std::string> replacementMap;
    for (const auto& [slot, pattern] : this->anchorInfo.definitionSets) {
        if (pattern != "(1)") continue;
        const int index = std::stoi(slot) - 1;
        assert(index >= 0 && index < static_cast<int>(args.size())
            && "axedAnchorReplacements: an element slot lies inside the anchor's arguments");
        const std::string& originalVar = args[index];
        slotValues.insert(originalVar);
        if (traceVariables.count(originalVar) != 0 && originalVar.rfind("x", 0) != 0)
            replacementMap[originalVar] = "x" + originalVar;
    }
    return replacementMap;
}

/// @brief Mint an LB's axed names and, when asked, register its axed anchor
///        statement with an `anchor handling` history line.
///
/// @details
/// Each x-copy in @p replacementMap is minted into `intAxedVariables`, which
/// arms the containment doors against derived x-citing deposits. With
/// @p withStatement and a non-empty map, the anchor expression with every
/// copied value replaced is registered on the LB as a `{-1}`-tier
/// (non-derived) statement at `main`, written directly past the doors, and,
/// with history on, its `anchor handling` origin cites @p anchorExprKey on
/// the same LB, so `buildStack` resolves any firing that cites the axed
/// anchor. A statement already known is not registered again.
///
/// @param mb The LB to write; only its own interners and statement stores.
/// @param anchorExprKey The original anchor expression.
/// @param replacementMap Original slot value to x-copy name
///        (`axedAnchorReplacements`).
/// @param withStatement Whether to register the statement and history line
///        (modes 0 and 2 of `prehandleAnchor`) or only to mint the names (set-only
///        containment).
/// @return Nothing.
/// @invariant Writes only @p mb; registration is dedup-guarded by the
///            `intKnownStatements` lookup.
/// @see prehandleAnchor.
void ProofGridBuilder::registerAxedAnchor(Memory& mb, const std::string& anchorExprKey,
    const std::map<std::string, std::string>& replacementMap, bool withStatement) {
    for (const auto& [originalVar, xVar] : replacementMap)
        mb.intAxedVariables.mint(mb.nameMap.encode(xVar));
    if (withStatement && !replacementMap.empty()) {
        const std::string replacedAnchor = ce::replaceKeysInString(anchorExprKey, replacementMap);
        EncodedExpression enc(replacedAnchor, "main");
        const StatementFlags* anchorRow = lookupStatementFlags(
            mb.intKnownStatements, mb.nameMap, enc.original, enc.validityName);
        if (anchorRow == nullptr) {
            // Anchors are definitional, not derived — the {-1} non-derived
            // tier, transparent to level accounting.
            const int lv0[1] = { -1 };
            { IntEncodedExpr ie = encodeExpression(enc, mb.nameMap);
              mb.intEncodedStatements.push_back(ie);
              mb.intLocalEncodedStatements.push_back(ie);
              mb.intLocalEncodedStatementsDelta.push_back(ie);
              mb.intLocalEncodedStatementsSet.mint(
                  packStatementKey(ie.originalId, ie.validityId));
              mb.intStatementLevelsMap.assignSetRange(
                  packStatementKey(ie.originalId, ie.validityId),
                  lv0, lv0 + 1); }
            gl::StatementRegistryOperations::publishKnownStatementKey(mb, packStatementKey(
                mb.nameMap.encode(enc.original),
                mb.nameMap.encode(enc.validityName)),
                /*local=*/true);

            // L3 span-record door: the "anchor handling" antecedent (the
            // original anchor expression) and the key are in-hand strings;
            // "main" is a static literal.
            const StrSpan pMain("main", 4);
            const OriginDep pDeps[1] = { { StrSpan(anchorExprKey), pMain } };
            if (parameters.trackHistory)
                addOriginEncoded(mb.exprOriginMap, mb.originInterner, StrSpan(replacedAnchor), pMain, OriginTag::anchorHandling, pDeps, 1, (parameters.compressor_mode ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr));
        }
    }
}

/// @brief Give a check block of the conjecture filter the anchor handling a
///        conjecture's goal block receives in the main prover.
///
/// @details
/// The trace is the arguments of every fact after the anchor; the cited
/// `(1)`-typed slot values are x-copied and the copied anchor is registered
/// at `main` (`axedAnchorReplacements`, `registerAxedAnchor`), as
/// `prehandleAnchor` does for a goal block. Compressor nodes hold no copy
/// (D-718); check blocks do (D-757).
///
/// @param block The check block, seeded with its facts and goal; a root
///        block.
/// @param facts The block's facts in chain order, the batch anchor first.
/// @return Nothing.
/// @invariant Compression is active and @p block is a root (asserted);
///            @p facts starts with the batch anchor (asserted); writes only
///            @p block.
/// @see prehandleAnchor, axedAnchorReplacements, registerAxedAnchor.
void ProofGridBuilder::handleCheckBlockAnchor(Memory& block, const std::vector<std::string>& facts) {
    assert(parameters.compressor_mode && block.parentMemory == nullptr
        && "handleCheckBlockAnchor: a check block is a root in compression mode");
    const std::string batchAnchor = "(" + this->anchorInfo.name + "[";
    assert(!facts.empty() && facts.front().rfind(batchAnchor, 0) == 0
        && "handleCheckBlockAnchor: a check block's first fact is the batch anchor");
    std::set<std::string> traceVariables;
    for (std::size_t f = 1; f < facts.size(); ++f) {
        const std::vector<std::string> args = ce::getArgs(facts[f]);
        traceVariables.insert(args.begin(), args.end());
    }
    std::set<std::string> slotValues;
    const std::map<std::string, std::string> replacementMap =
        axedAnchorReplacements(facts.front(), traceVariables, slotValues);
    registerAxedAnchor(block, facts.front(), replacementMap, true);
}

/// @brief Tear down the LB grid at batch end — delete every child Memory and
///        reset the root's grid links. See the declaration for the full
///        contract.
///
/// @details
/// The four `HashMemory` instances per LB are arena-backed (every cold map
/// on the cold `lbMemory.manager`) yet declared before that arena, so their
/// `~PagedVector` would otherwise `freePage` on a dead arena. Empty each LB's
/// cold maps while the arena is alive — children before `delete`, the root in
/// place — then drop the grid links. A deload-released LB is already empty, so
/// the release is residency-gated.
void ProofGridBuilder::destroyGrid() {
    if (transferDependencies != nullptr) {
        auto& dependencies = *transferDependencies;
        for (std::size_t id = 0; id < dependencies.weakTransferWaits.size(); ++id) {
            const WeakTransferWait& wait = dependencies.weakTransferWaits[id];
            if (wait.state == WeakTransferStep::Waiting) {
                diagnosticsLog() << "[weak transfer] unresolved subscriber=" << id
                    << " conjecture=" << dependencies.originalAuxyMap.at(wait.originalIndex).expr << '\n';
            }
        }
        dependencies.weakTransferWaits.clear();
        dependencies.weakTransferCheckers.clear();
        transferDependencies = nullptr;
    }
    // 1) Delete every child Memory, emptying its arena-backed encodedMaps
    //    first so ~Memory does not freePage on an already-released arena.
    std::unordered_set<Memory*> seen;
    seen.insert(&this->body);  // never delete the root
    // Fill census of the blocks still in RAM at batch end: how much of the
    // pool blocks they hold is live pages and byte-bump storage.
    int64_t fillBlocks = 0, fillPoolBlocks = 0, fillLivePages = 0, fillBumpBytes = 0;
    // The same blocks' bytes per container (`LbMemory::visitLiveBytes`).
    std::map<std::string, int64_t> fillByContainer;
    std::vector<Memory*> stack;
    simpleMapStore.forEachChild(&this->body, [&](const gl::StrSpan&, Memory* child) {
        if (child) stack.push_back(child);
    });
    while (!stack.empty()) {
        Memory* node = stack.back(); stack.pop_back();
        if (!node || !seen.insert(node).second) continue;
        simpleMapStore.forEachChild(node, [&](const gl::StrSpan&, Memory* child) {
            if (child) stack.push_back(child);
        });
        if (node->lbMemory.manager.resident()) {
            ++fillBlocks;
            fillPoolBlocks += node->lbMemory.manager.blocksHeld();
            fillLivePages += node->lbMemory.manager.livePages();
            fillBumpBytes += node->lbMemory.manager.usedBytes();
            node->lbMemory.visitLiveBytes([&fillByContainer](const char* name, int64_t bytes) {
                fillByContainer[name] += bytes;
            });
            node->lbMemory.existenceLookups.clear();
            node->lbMemory.contradictionFacts.clear();
            node->lbMemory.ownJoinRuleIndex.clear();
            node->lbMemory.processedOrLookup.clear();
            node->overallHashMemory.releaseAllCold();
            node->lbMemory.localPremisePatterns.release();
            node->lbMemory.localDeltaPremisePatterns.release();
        }
        lbStore.destroy(node);
    }
    // 2) Empty the root's arena-backed cold HashMemory containers in place (its
    //    arena destructs before them at end of process — same hazard).
    if (this->body.lbMemory.manager.resident()) {
        this->body.lbMemory.existenceLookups.clear();
        this->body.lbMemory.contradictionFacts.clear();
        this->body.lbMemory.ownJoinRuleIndex.clear();
        this->body.lbMemory.processedOrLookup.clear();
        this->body.overallHashMemory.releaseAllCold();
        this->body.lbMemory.localPremisePatterns.release();
        this->body.lbMemory.localDeltaPremisePatterns.release();
    }
    if (fillBlocks > 0)
        // permanent instrument: block fill census
        gl::diagnosticsLog() << "[lb-fill] resident_blocks=" << fillBlocks
            << " pool_blocks=" << fillPoolBlocks
            << " pool_bytes=" << fillPoolBlocks * static_cast<int64_t>(staticMemory().blockBytes())
            << " live_pages=" << fillLivePages
            << " live_page_bytes=" << fillLivePages * static_cast<int64_t>(staticMemory().pageBytes())
            << " byte_bump_bytes=" << fillBumpBytes << std::endl;
    if (fillBlocks > 0) {
        // The sixteen largest containers of those blocks, largest first.
        std::vector<std::pair<int64_t, std::string>> largest;
        int64_t named = 0;
        for (const auto& entry : fillByContainer) {
            largest.emplace_back(entry.second, entry.first);
            named += entry.second;
        }
        std::sort(largest.begin(), largest.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        // permanent instrument: block fill census
        gl::diagnosticsLog() << "[lb-fill-containers] named_bytes=" << named;
        for (std::size_t i = 0; i < largest.size() && i < 16; ++i)
            gl::diagnosticsLog() << ' ' << largest[i].second << '=' << largest[i].first;
        gl::diagnosticsLog() << std::endl;
    }
    // 3) Drop child links and reset the grid LB list to the root.
    simpleMapStore.clear();
    permanentBodies.clear();
    permanentBodies.push_back(&this->body);
    // New mail system (D-137): drop the per-LB pull logs and
    // cursors. The Memory* keys were just freed above, so clearing here keeps a
    // stale pointer-keyed entry from aliasing a reused address next batch.
    this->mailLog.clear();
    // The shared anchor facts name blobs of the cleared log. Their census is
    // written before they go: how many facts the anchor block kept in the
    // store, how many of its statements stayed mail and how many facts the
    // blocks below it took in over the whole batch.
    if (gl::sharedFactStore().active()) {
        gl::diagnosticsLog() << "[shared-facts] facts=" << gl::sharedFactStore().count()
                  << " atom_rows=" << gl::sharedFactStore().sortedCount()
                  << " mailed_statements=" << gl::sharedFactStore().keptStatements
                  << " intakes=" << gl::sharedFactStore().intakes.load(std::memory_order_relaxed)
                  << " full_intakes=" << gl::sharedFactStore().fullIntakes.load(std::memory_order_relaxed)
                  << " new_fact_intakes=" << gl::sharedFactStore().newFactIntakes.load(std::memory_order_relaxed)
                  << " unseen_row_intakes=" << gl::sharedFactStore().unseenRowIntakes.load(std::memory_order_relaxed)
                  << " whole_for_no_rows=" << gl::sharedFactStore().wholeForNoRows.load(std::memory_order_relaxed)
                  << " whole_for_classes=" << gl::sharedFactStore().wholeForClasses.load(std::memory_order_relaxed)
                  << "\n";
    }
    gl::sharedFactStore().reset();
    // The theorem store's blocks go with the grid (D-663).
    theoremStore.clear();
}
/// @brief The canonical spelling of a compiled conjecture: its variables
///        renumbered in first-occurrence order and each bound at its first
///        premise (D-493).
///
/// @details
/// A compiled implication compact stores its chain in this form —
/// first-occurrence numbering over the compiled premises and the head
/// (`CompilationNormalizer::makeNormalizedEncodedKey`) — and expands to it
/// with full binding (`ImplicationBuilder::reconstructImplicationFullBind`).
/// A supplied conjecture may number its bound variables in another order, or
/// leave a numbering gap where a bound variable disappeared into a compiled
/// existence; the theorem it proves would then be registered under a spelling
/// its compact never expands to, and a chapter citing the compact could not
/// reach the theorem's `theorem` history row. Generated conjectures are
/// canonical already, so for them the call is the identity.
///
/// @param compiled A conjecture after
///                 `StructuralCompiler::compileConjecture`:
///                 every premise and the head a simple, possibly negated,
///                 atom; every argument a bound variable.
/// @return The canonical spelling.
/// @invariant The result is alpha-equivalent to @p compiled: the same premise
///            and head shapes under a bijective renaming. Every chain element
///            is simple and every argument is bound (asserted).
/// @see prepareBatch — the caller; addTheoremToMemory.
std::string ProofGridBuilder::canonicalConjecture(const std::string& compiled) const {
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
    const std::string head = ce::disintegrateImplication(compiled, links, definitions.configurations());
    std::vector<std::string> premises;
    premises.reserve(links.size());
    for (const auto& link : links) premises.push_back(std::get<0>(link));

    // Every binder list of the compiled text names bound variables only.
    std::set<std::string> bound;
    for (std::size_t at = compiled.find(">["); at != std::string::npos; at = compiled.find(">[", at + 2)) {
        const std::size_t close = compiled.find(']', at + 2);
        assert(close != std::string::npos && "canonicalConjecture: an unterminated binder list");
        const std::string list = compiled.substr(at + 2, close - at - 2);
        for (std::size_t from = 0; from < list.size(); ) {
            const std::size_t comma = list.find(',', from);
            const std::size_t to = comma == std::string::npos ? list.size() : comma;
            if (to > from) bound.insert(list.substr(from, to - from));
            from = to + 1;
        }
    }

    std::map<std::string, std::string> renaming;
    const auto number = [&](const std::string& element) {
        assert(ce::expressionIsSimple(element) && "canonicalConjecture: a chain element is not a simple atom");
        for (const std::string& argument : ce::getArgs(element)) {
            assert(bound.count(argument) != 0 && "canonicalConjecture: a conjecture argument is not bound");
            if (renaming.find(argument) == renaming.end())
                renaming.emplace(argument, std::to_string(renaming.size() + 1));
        }
    };
    for (const std::string& premise : premises) number(premise);
    number(head);
    for (std::string& premise : premises) premise = ce::replaceKeysInString(premise, renaming);
    return ImplicationBuilder::reconstructImplicationFullBind(premises, ce::replaceKeysInString(head, renaming));
}

/// @brief Number the variables of an MPL text in first-occurrence order.
///
/// @details
/// Every list item of the text, between a `[` or `,` and the next `,` or
/// `]` (the arguments of an atom and the variables of a binder list), that
/// is a number is a variable. The first one met becomes `1`, the next new one
/// `2`, and so on; every occurrence of one variable gets the same number.
/// Other list items and every other byte stay as they are. Two texts that
/// differ only in the numbers of their variables, gaps in the numbering
/// included, get the same result.
///
/// @param text An MPL text in numbered form.
/// @return The text with its variables renumbered.
/// @invariant The renumbering is a bijection on the text's variables, so two
///            texts with the same result differ by a renaming only. Every list
///            of the text is closed (asserted).
/// @see dropKnownTheorems — the caller.
std::string ProofGridBuilder::numberVariablesInOrder(const std::string& text) {
    std::unordered_map<std::string, std::string> numbers;
    std::string numbered;
    numbered.reserve(text.size());
    std::size_t at = 0;
    while (at < text.size()) {
        const char c = text[at++];
        numbered += c;
        if (c != '[' && c != ',') continue;
        std::size_t end = at;
        while (end < text.size() && text[end] != ',' && text[end] != ']') ++end;
        assert(end < text.size() && "numberVariablesInOrder: every list of the text is closed");
        const std::string item = text.substr(at, end - at);
        const bool variable = !item.empty() && std::all_of(item.begin(), item.end(),
            [](char digit) { return digit >= '0' && digit <= '9'; });
        if (variable) {
            const std::string next = std::to_string(numbers.size() + 1);
            numbered += numbers.emplace(item, next).first->second;
        } else {
            numbered += item;
        }
        at = end;
    }
    return numbered;
}

/// @brief Remove from a batch's compiled conjectures each one that restates a
///        theorem the batch loaded as proved.
///
/// @details
/// The batch applies the theorems it loaded as proved as rules, so it would
/// prove such a conjecture again through the theorem itself: the conclusion's
/// only derivation cites the chapter's own theorem, which a chapter never
/// cites (D-715), and the theorem would be listed twice. So the conjecture
/// opens no goal block (D-809).
///
/// A conjecture is compared in the form a theorem file stores: its canonical
/// spelling (`canonicalConjecture`) expanded to base form
/// (`DefinitionExpansion::expandToBaseForm`), as a batch writes its proved
/// theorems. A loaded theorem is read as stored. Both are renumbered in
/// first-occurrence order (`numberVariablesInOrder`), so the match holds up to
/// a renaming of the variables. Nothing is compiled or minted. The kept
/// conjectures keep their order.
///
/// @param compiledConjectures The batch's conjectures after
///        `StructuralCompiler::compileConjecture`; the restating ones are
///        removed.
/// @param provedTheorems The theorems the batch loaded as proved, as read from
///        the theorem file.
/// @return Each removed conjecture with the proved theorem it restates, in the
///         conjectures' order.
/// @invariant Writes nothing but @p compiledConjectures; mints no registry
///            entry.
/// @see canonicalConjecture, numberVariablesInOrder,
///      Prover::analyzeExpressions — the caller.
std::vector<std::pair<std::string, std::string>> ProofGridBuilder::dropKnownTheorems(
        std::vector<std::string>& compiledConjectures,
        const std::vector<std::string>& provedTheorems) const {
    const DefinitionExpansion expansion(definitions.configurations(), definitions.entries());
    std::unordered_map<std::string, const std::string*> known;
    for (const std::string& theorem : provedTheorems)
        known.emplace(numberVariablesInOrder(theorem), &theorem);
    std::vector<std::pair<std::string, std::string>> dropped;
    std::vector<std::string> kept;
    kept.reserve(compiledConjectures.size());
    for (std::string& conjecture : compiledConjectures) {
        const auto found = known.find(numberVariablesInOrder(
            expansion.expandToBaseForm(canonicalConjecture(conjecture))));
        if (found != known.end()) {
            dropped.emplace_back(conjecture, *found->second);
        } else {
            kept.push_back(std::move(conjecture));
        }
    }
    compiledConjectures = std::move(kept);
    return dropped;
}

/// @brief The partner of each induction variable of a conjecture with twin
///        premises (D-587).
///
/// @details
/// Two non-anchor premises are twins when they are the only two premises of
/// one predicate and polarity, no other predicate repeats, and the conjecture
/// is symmetric in them: exchanging the two premises gives the same lemma
/// after normalization (`canonicalConjecture`: first-occurrence numbering,
/// every variable bound at its first premise). An equality head, positive or
/// negated, reads unordered, so the exchanged lemma may also match with the
/// head's two arguments swapped.
///
/// A digit variable k of the first twin has the partner l when the second
/// twin holds l at the same argument slot, l is a digit variable, l differs
/// from k, k does not occur in the second twin and l does not occur in the
/// first. Exchanging the twins maps an induction on l onto the induction on
/// k, so the grid builds triads on k only and its weak hypothesis leaves l
/// universal. FTA2's full I5 `primeFactorSeq(k,P,n) ∧ primeFactorSeq(l,Q,n)
/// → P = Q` gives k ↦ l; the equal-length form, with k in both premises,
/// gives nothing.
///
/// @param compiled A conjecture after
///                 `StructuralCompiler::compileConjecture`
///                 (every premise and the head a simple, possibly negated,
///                 atom; every argument bound).
/// @param digits   The conjecture's digit arguments (`findDigitArgs`).
/// @param digitN   Number of @p digits.
/// @return Map from each first-twin induction variable to its partner; empty
///         when the conjecture has no twin premises or the twins hold no
///         partner pair.
/// @invariant Pure: reads the compiled configuration only, writes nothing.
///            Twins of one predicate have one arity (asserted).
/// @see addTheoremToMemory, findImmutableArgs, canonicalConjecture.
std::map<std::string, std::string> ProofGridBuilder::twinInductionPartners(const std::string& compiled,
    const StrSpan* digits, int32_t digitN) const {
    std::map<std::string, std::string> partners;
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
    const std::string head = ce::disintegrateImplication(compiled, links, definitions.configurations());
    assert(!head.empty() && "twinInductionPartners: the conjecture has no head");
    std::vector<std::string> premises;
    premises.reserve(links.size());
    for (const auto& link : links) premises.push_back(std::get<0>(link));

    // 1. The twins: the one predicate (with its polarity) that two non-anchor
    //    premises share; a predicate held three times or a second repeated
    //    predicate leaves the conjecture without twins.
    std::map<std::string, std::vector<std::size_t>> byPredicate;
    for (std::size_t i = 0; i < premises.size(); ++i) {
        const StrSpan core = extractExpressionSpan(StrSpan(premises[i]));
        assert(core.len > 0 && "twinInductionPartners: a premise has no predicate");
        const std::string name(core.ptr, static_cast<std::size_t>(core.len));
        if (name == anchorInfo.name) continue;
        byPredicate[(premises[i][0] == '!' ? std::string("!") : std::string()) + name].push_back(i);
    }
    std::size_t first = 0;
    std::size_t second = 0;
    int repeated = 0;
    for (const auto& entry : byPredicate) {
        if (entry.second.size() == 1) continue;
        if (entry.second.size() != 2) return partners;
        first = entry.second[0];
        second = entry.second[1];
        ++repeated;
    }
    if (repeated != 1) return partners;

    // 2. Symmetry: the exchanged lemma normalizes to the conjecture itself;
    //    an equality head reads unordered.
    std::vector<std::string> exchanged = premises;
    std::swap(exchanged[first], exchanged[second]);
    const std::string normalized = canonicalConjecture(compiled);
    bool symmetric = canonicalConjecture(
        ImplicationBuilder::reconstructImplicationFullBind(exchanged, head)) == normalized;
    if (!symmetric && equalSpans(extractExpressionSpan(StrSpan(head)), StrSpan("=", 1))) {
        const std::vector<std::string> headArgs = ce::getArgs(head);
        assert(headArgs.size() == 2 && "twinInductionPartners: an equality head has two arguments");
        const std::string mirrored = std::string(head[0] == '!' ? "!" : "")
            + "(=[" + headArgs[1] + "," + headArgs[0] + "])";
        symmetric = canonicalConjecture(
            ImplicationBuilder::reconstructImplicationFullBind(exchanged, mirrored)) == normalized;
    }
    if (!symmetric) return partners;

    // 3. Partners: a digit of the first twin facing another digit of the
    //    second twin at the same slot, each absent from the other twin.
    const std::vector<std::string> firstArgs = ce::getArgs(premises[first]);
    const std::vector<std::string> secondArgs = ce::getArgs(premises[second]);
    assert(firstArgs.size() == secondArgs.size()
        && "twinInductionPartners: twins of one predicate differ in arity");
    const auto isDigit = [&](const std::string& argument) {
        for (int32_t i = 0; i < digitN; ++i)
            if (equalSpans(digits[i], StrSpan(argument))) return true;
        return false;
    };
    const auto occursIn = [](const std::vector<std::string>& arguments, const std::string& argument) {
        return std::find(arguments.begin(), arguments.end(), argument) != arguments.end();
    };
    for (std::size_t slot = 0; slot < firstArgs.size(); ++slot) {
        const std::string& k = firstArgs[slot];
        const std::string& l = secondArgs[slot];
        if (k == l || !isDigit(k) || !isDigit(l)) continue;
        if (occursIn(secondArgs, k) || occursIn(firstArgs, l)) continue;
        partners.emplace(k, l);
    }
    return partners;
}

/// @brief Test whether a predicate name is an anonymous compiler-generated
///        structural entity (`and`, `or`, `existence`, or `implication` followed
///        by one or more ASCII digits).
///
/// @details
/// Named predicates that merely share a prefix (for example `andGate`,
/// `orGate`, or `order`) return `false` because at least one character after
/// the prefix is not an ASCII digit. Used by `computeDefinitionDepth` so
/// structural wrappers created by compilation do not inflate definition depth.
///
/// @param name Predicate name span to classify.
/// @return `true` iff @p name equals `and`, `or`, `existence`, or `implication`
///         followed solely by one or more ASCII digits.
/// @invariant Pure; allocates nothing and mutates no state.
/// @see computeDefinitionDepth, computeConjectureStratum.
bool ProofGridBuilder::isAnonymousStructuralEntity(StrSpan name) {
    if (name.len <= 0 || name.ptr == nullptr) return false;
    const auto matchesNumbered = [name](const char* prefix, int32_t prefixLen) -> bool {
        if (name.len <= prefixLen) return false;
        if (std::memcmp(name.ptr, prefix, static_cast<std::size_t>(prefixLen)) != 0) return false;
        for (int32_t i = prefixLen; i < name.len; ++i) {
            if (name.ptr[i] < '0' || name.ptr[i] > '9') return false;
        }
        return true;
    };
    return matchesNumbered("and", 3)
        || matchesNumbered("or", 2)
        || matchesNumbered("existence", 9)
        || matchesNumbered("implication", 11);
}

/// @brief Compute the named definition-dependency depth of a predicate.
///
/// @details
/// Recursively walks `LogicalEntity::elements` inside @p definitions with
/// memoization in @p memo and an active-call cycle guard. Primitives, atomic
/// entities (`category == "atomic"`), and entities with empty `elements` return
/// `0`. Anonymous structural entities
/// (`isAnonymousStructuralEntity`) return the maximum depth of their body atoms
/// (`+0`). Named defined predicates with non-empty `elements` return one plus
/// the maximum depth of their body atoms (`+1`). Results that hit an active
/// cycle return `0` on the back-edge and are not stored in @p memo so cyclic
/// ancestors cannot poison unrelated entries.
///
/// @param predName    Predicate name span to measure.
/// @param definitions Compiled definition registry (read-only).
/// @param memo        Caller-owned depth cache shared across conjectures.
/// @return Definition-dependency depth, strictly below `UINT16_MAX`.
/// @invariant Read-only over @p definitions; asserts no depth overflow below
///            `UINT16_MAX - 1`.
/// @see isAnonymousStructuralEntity, computeConjectureStratum.
uint16_t ProofGridBuilder::computeDefinitionDepth(
        StrSpan predName,
        const CompiledDefinitionRegistry& definitions,
        std::unordered_map<std::string, uint16_t>& memo) {
    if (predName.len <= 0 || predName.ptr == nullptr) return 0;
    std::unordered_set<std::string> visiting;
    std::function<uint16_t(StrSpan, bool&)> walk = [&](StrSpan name, bool& hitCycle) -> uint16_t {
        if (name.len <= 0 || name.ptr == nullptr) return 0;
        const std::string key(name.ptr, static_cast<std::size_t>(name.len));
        const auto cached = memo.find(key);
        if (cached != memo.end()) return cached->second;
        if (visiting.count(key) != 0) {
            hitCycle = true;
            return 0;
        }
        const LogicalEntity* entity = definitions.compiledEntity(name);
        if (entity == nullptr || entity->category == "atomic" || entity->elements.empty()) {
            memo.emplace(key, static_cast<uint16_t>(0));
            return 0;
        }
        visiting.insert(key);
        uint16_t maxChild = 0;
        bool childHitCycle = false;
        for (const std::string& elem : entity->elements) {
            const StrSpan childPred = extractExpressionUniversalSpan(StrSpan(elem));
            if (childPred.len <= 0) continue;
            const uint16_t childDepth = walk(childPred, childHitCycle);
            if (childDepth > maxChild) maxChild = childDepth;
        }
        visiting.erase(key);
        assert(maxChild < UINT16_MAX - 1
            && "computeDefinitionDepth: definition depth exceeds uint16_t stratum range");
        const uint16_t selfWeight = isAnonymousStructuralEntity(name) ? 0 : 1;
        const uint16_t depth = static_cast<uint16_t>(maxChild + selfWeight);
        if (childHitCycle) {
            hitCycle = true;
        } else {
            memo.emplace(key, depth);
        }
        return depth;
    };
    bool hitCycle = false;
    return walk(predName, hitCycle);
}

/// @brief Compute the activation stratum of a compiled conjecture.
///
/// @details
/// Disintegrates @p conjecture into its premise chain and head, skips any
/// premise matching @p anchorName, and returns the maximum
/// `computeDefinitionDepth` across all remaining premises and the head.
/// Because a conjecture's premise chain contains its parent blocks' premises,
/// every premise-chain child has a stratum greater than or equal to its
/// parent.
///
/// @param conjecture  Compiled canonical conjecture string.
/// @param definitions Compiled definition registry (read-only).
/// @param memo        Caller-owned depth cache passed to `computeDefinitionDepth`.
/// @param anchorName  Optional batch anchor predicate name to skip (depth `0`).
/// @return Maximum definition depth across non-anchor premises and head.
/// @invariant Read-only over @p definitions.
/// @see computeDefinitionDepth, prepareBatch.
uint16_t ProofGridBuilder::computeConjectureStratum(
        const std::string& conjecture,
        const CompiledDefinitionRegistry& definitions,
        std::unordered_map<std::string, uint16_t>& memo,
        StrSpan anchorName) {
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
    const std::string head = ce::disintegrateImplication(conjecture, links, definitions.configurations());
    uint16_t maxDepth = 0;
    for (const auto& link : links) {
        const StrSpan pred = extractExpressionUniversalSpan(StrSpan(std::get<0>(link)));
        if (anchorName.len > 0 && equalSpans(pred, anchorName)) continue;
        const uint16_t depth = computeDefinitionDepth(pred, definitions, memo);
        if (depth > maxDepth) maxDepth = depth;
    }
    const StrSpan headPred = extractExpressionUniversalSpan(StrSpan(head));
    if (headPred.len > 0 && !(anchorName.len > 0 && equalSpans(headPred, anchorName))) {
        const uint16_t depth = computeDefinitionDepth(headPred, definitions, memo);
        if (depth > maxDepth) maxDepth = depth;
    }
    return maxDepth;
}

/// @brief Coalesce undersized strata and decide whether a batch's definition-
///        depth distribution is suitable for stratified block activation.
///
/// @details
/// Groups @p blockStrata by ascending stratum value. When fewer than two raw
/// strata exist, clears @p stratumLevelsOut and returns
/// `StratificationDecision::Trivial`. Otherwise walks the ascending raw strata,
/// accumulating consecutive counts until a wave holds at least
/// `policy.minStratumBlocks` blocks and emitting its highest stratum as the
/// wave upper bound; any trailing remainder below `policy.minStratumBlocks` is
/// absorbed into the previous wave (updating its upper bound to the maximum
/// stratum so every parked block wakes by the final wave) or emitted as a sole
/// wave when no earlier wave exists.
///
/// Stratification is accepted (`StratificationDecision::Selected`) iff
/// `totalBlocks >= policy.minStratifiedBlocks`, at least two coalesced waves
/// exist, the exact integer effective stratum count satisfies
/// `(totalBlocks^2) / sum(waveCount^2) >= policy.minEffectiveStrata`, and
/// `availableProofBursts >= coalescedWaves * kMinBurstsPerStratum`. On any skip
/// decision, @p stratumLevelsOut is left empty so the batch runs unstratified
/// and leaves rolling mail-history eligibility (`I-161`) unaffected.
///
/// @param blockStrata          Activation strata of active non-root,
///                             non-anchor, non-successorCase logical blocks.
/// @param availableProofBursts Nonnegative Phase-2 proof burst budget.
/// @param stratumLevelsOut     Cleared on entry; populated with sorted unique
///                             coalesced wave upper bounds iff selected.
/// @param policy               Structural suitability and coalescing
///                             thresholds (defaults to production values).
/// @return Summary recording the decision, raw/coalesced counts, wave-size
///         sum of squares, and burst requirement.
/// @invariant Pure and deterministic: performs no I/O and mutates no grid
///            state. Asserts `availableProofBursts >= 0`,
///            `policy.minEffectiveStrata >= 2`, `policy.minStratumBlocks >= 1`,
///            and `blockStrata.size() <= UINT32_MAX`. When returning
///            `Selected`, `stratumLevelsOut.size() >= 2` and
///            `stratumLevelsOut.back()` equals the maximum stratum in
///            @p blockStrata.
/// @see prepareBatch, parkHigherStrata, Prover::maybeAdvanceStratum.
ProofGridBuilder::StratificationSummary ProofGridBuilder::selectStratificationLevels(
        const std::vector<uint16_t>& blockStrata,
        int availableProofBursts,
        std::vector<uint16_t>& stratumLevelsOut,
        const StratificationPolicy& policy) {
    assert(availableProofBursts >= 0
        && "selectStratificationLevels: availableProofBursts must be nonnegative");
    assert(policy.minEffectiveStrata >= 2
        && "selectStratificationLevels: minEffectiveStrata must be at least 2");
    assert(policy.minStratumBlocks >= 1
        && "selectStratificationLevels: minStratumBlocks must be at least 1");
    assert(blockStrata.size() <= static_cast<std::size_t>(UINT32_MAX)
        && "selectStratificationLevels: block count exceeds 32-bit squaring bound");
    stratumLevelsOut.clear();
    StratificationSummary summary{};
    summary.totalBlocks = blockStrata.size();
    if (blockStrata.empty()) {
        summary.decision = StratificationDecision::Trivial;
        return summary;
    }

    std::vector<uint16_t> sorted = blockStrata;
    std::sort(sorted.begin(), sorted.end());

    std::vector<std::pair<uint16_t, std::size_t>> rawBuckets;
    for (uint16_t s : sorted) {
        if (rawBuckets.empty() || rawBuckets.back().first != s) {
            rawBuckets.emplace_back(s, std::size_t(1));
        } else {
            ++rawBuckets.back().second;
        }
    }
    summary.rawStrata = rawBuckets.size();
    if (rawBuckets.size() < 2) {
        const uint64_t total = static_cast<uint64_t>(summary.totalBlocks);
        summary.coalescedWaves = rawBuckets.size();
        summary.sumSquaredWaveSizes = total * total;
        summary.decision = StratificationDecision::Trivial;
        return summary;
    }

    std::vector<std::pair<uint16_t, std::size_t>> waves;
    std::size_t accum = 0;
    for (const auto& bucket : rawBuckets) {
        accum += bucket.second;
        if (accum >= policy.minStratumBlocks) {
            waves.emplace_back(bucket.first, accum);
            accum = 0;
        }
    }
    if (accum > 0) {
        if (waves.empty()) {
            waves.emplace_back(rawBuckets.back().first, accum);
        } else {
            waves.back().first = rawBuckets.back().first;
            waves.back().second += accum;
        }
    }
    assert(!waves.empty()
        && "selectStratificationLevels: non-empty input must yield at least one wave");

    uint64_t sumSq = 0;
    for (const auto& wave : waves) {
        const uint64_t count = static_cast<uint64_t>(wave.second);
        sumSq += count * count;
    }
    assert(sumSq > 0
        && "selectStratificationLevels: wave count sum of squares must be positive");
    const uint64_t total = static_cast<uint64_t>(summary.totalBlocks);
    const uint64_t totalSq = total * total;

    summary.coalescedWaves = waves.size();
    summary.sumSquaredWaveSizes = sumSq;
    summary.requiredBursts =
        static_cast<int64_t>(waves.size()) * static_cast<int64_t>(kMinBurstsPerStratum);

    if (summary.totalBlocks < policy.minStratifiedBlocks) {
        summary.decision = StratificationDecision::SkippedSmallGrid;
        return summary;
    }
    if (waves.size() < 2 || totalSq / sumSq < static_cast<uint64_t>(policy.minEffectiveStrata)) {
        summary.decision = StratificationDecision::SkippedLowBalance;
        return summary;
    }
    if (static_cast<int64_t>(availableProofBursts) < summary.requiredBursts) {
        summary.decision = StratificationDecision::SkippedBudget;
        return summary;
    }

    stratumLevelsOut.reserve(waves.size());
    for (const auto& wave : waves) {
        stratumLevelsOut.push_back(wave.first);
    }
    assert(stratumLevelsOut.size() >= 2 && stratumLevelsOut.back() == rawBuckets.back().first
        && "selectStratificationLevels: selected waves must cover maximum stratum");
    summary.decision = StratificationDecision::Selected;
    return summary;
}

/// @brief Park active non-root, non-anchor blocks strictly above the lowest
///        stratum in @p stratumLevels.
///
/// @details
/// For every live, active block in `permanentBodies` other than the root
/// sentinel and the batch anchor, asserts `activationStratum != UINT16_MAX`
/// and, when `activationStratum > stratumLevels[0]`, sets `isActive = false`,
/// `pendingStratumActivation = true`, and records `stratumActivationBurst =
/// proofBurstNumber` so `Prover::maybeAdvanceStratum` converts the field to
/// the exact count of bursts spent parked on wake. Logs `[STRATUM] init` to
/// `diagnosticsLog()` and `std::cout`.
///
/// @param stratumLevels    Sorted unique activation wave upper bounds (must
///                         contain at least two entries).
/// @param proofBurstNumber Batch proof-burst counter at the moment of parking
///                         (`0` at grid build, or `preIterations` after
///                         warm-up); must be nonnegative.
/// @return Number of blocks newly parked.
/// @invariant Runs single-threaded before Phase 2; never touches zero blocks
///            or already-inactive blocks.
/// @see prepareBatch, Prover::maybeAdvanceStratum.
std::size_t ProofGridBuilder::parkHigherStrata(const std::vector<uint16_t>& stratumLevels,
    int proofBurstNumber) {
    assert(stratumLevels.size() >= 2
        && "parkHigherStrata: at least two strata are required");
    assert(proofBurstNumber >= 0
        && "parkHigherStrata: proofBurstNumber must be nonnegative");
    const uint16_t initialStratum = stratumLevels[0];
    std::size_t activeCnt = 0;
    std::size_t parkedCnt = 0;
    for (Memory* lb : permanentBodies) {
        assert(lb != nullptr && "parkHigherStrata: permanentBodies contains null");
        if (lb == &this->body || blockIdentity.isAnchorLb(*lb)
            || lb->twinExperiment == TwinExperiment::successorCase
            || lb->inductionSuccessorId != 0 || !lb->isActive)
            continue;
        assert(lb->activationStratum != UINT16_MAX
            && "parkHigherStrata: non-root non-anchor block left with unassigned stratum");
        if (lb->activationStratum > initialStratum) {
            assert(!lb->dischargedForever && !lb->pendingStratumActivation
                && "parkHigherStrata: active block must be live and unparked");
            lb->isActive = false;
            lb->pendingStratumActivation = true;
            lb->stratumActivationBurst = proofBurstNumber;
            ++parkedCnt;
        } else {
            ++activeCnt;
        }
    }
    std::ostringstream line;
    line << "[STRATUM] init strata=" << stratumLevels.size()
         << " initial=" << initialStratum
         << " active=" << activeCnt
         << " parked=" << parkedCnt
         << " park_burst=" << proofBurstNumber;
    diagnosticsLog() << line.str() << std::endl;
    std::cout << line.str() << std::endl;
    return parkedCnt;
}

/// @brief Register compiled conjectures and prepare their logical-block grid.
/// @details Preserves mirror generation, registration, anchor preprocessing and startup mail order. The conjecture vector and raw-to-compiled map remain caller-owned at their original lifetimes. The conjectures arrive compiled (`StructuralCompiler::compileConjecture`, called by `Prover::analyzeExpressions`): every premise and head a simple, possibly negated, atom; `canonicalConjecture` asserts it. When @p enableStratification is true outside compressor and incubator modes, assigns each non-root, non-anchor block the minimum definition-depth stratum of the conjectures sharing it and invokes `selectStratificationLevels` with @p stratificationPolicy to coalesce undersized strata and check grid size, effective-strata balance, and burst budget; when selected, records the coalesced wave upper bounds in @p stratumLevelsOut and forces `rollingMailHistoryEnabled = false` so full mail history is preserved, and otherwise logs `[STRATUM] skipped` (for non-trivial multi-stratum grids) and leaves @p stratumLevelsOut empty. Parks higher-stratum blocks immediately when @p parkImmediately is true; otherwise leaves all blocks active so warm-up bursts run before `parkHigherStrata`.
/// @param filteredConjectures Surviving conjectures, compiled, extended with distinct mirrors.
/// @param rawToCompiled Caller-owned mapping from a compiled conjecture to its canonical spelling where the two differ.
/// @param orTheoremBuilder Mirror construction operation.
/// @param globalDependencies Existing global dependency store.
/// @param blockMailProcessor Ancestor-routing operation.
/// @param dormantLogicBlocksAtGridBuild Dormant-block observation count.
/// @param rollingMailHistoryEnabled Existing retention-policy result.
/// @param stratumLevelsOut Sorted unique coalesced activation wave upper bounds across active non-root, non-anchor blocks (empty when stratification does not apply, is disabled, or is skipped by `selectStratificationLevels`).
/// @param availableProofBursts Nonnegative Phase-2 proof burst budget for this batch; defaults to `INT_MAX` for callers without a stage limit.
/// @param enableStratification When `false`, skips definition-depth parking (used by callers running intermittent compression and conjecture filtering over the whole batch).
/// @param parkImmediately When `true`, parks higher-stratum blocks inside `buildGrid()`; when `false`, records `stratumLevelsOut` and disables rolling mail retirement so the caller can park after warm-up via `parkHigherStrata`.
/// @param stratificationPolicy Structural suitability and coalescing thresholds forwarded to `selectStratificationLevels`.
/// @return No value.
void ProofGridBuilder::prepareBatch(std::vector<std::string>& filteredConjectures, std::unordered_map<std::string, std::string>& rawToCompiled, OrTheoremBuilder& orTheoremBuilder, Dependencies& globalDependencies, BlockMailProcessor& blockMailProcessor, int& dormantLogicBlocksAtGridBuild, bool& rollingMailHistoryEnabled, std::vector<uint16_t>& stratumLevelsOut, int availableProofBursts, bool enableStratification, bool parkImmediately, const StratificationPolicy& stratificationPolicy) {
    assert(availableProofBursts >= 0
        && "prepareBatch: availableProofBursts must be nonnegative");
    stratumLevelsOut.clear();
    std::unordered_map<std::string, uint16_t> depthMemo;
    auto compileAndRegister = [&](const std::vector<std::string>& conjectures) {
        std::vector<std::string> compiled;
        compiled.reserve(conjectures.size());
        for (const std::string& raw : conjectures) {
            // Register the spelling the theorem's compact expands to (D-493).
            std::string& conjecture = compiled.emplace_back(canonicalConjecture(raw));
            if (conjecture != raw) rawToCompiled[raw] = conjecture;
        }
        const auto plans = planWeakTransfers(compiled, globalDependencies);
        for (std::size_t i = 0; i < compiled.size(); ++i) {
            const uint16_t stratum = computeConjectureStratum(
                compiled[i], this->definitions, depthMemo, StrSpan(this->anchorInfo.name));
            recordTheoremSeeding(compiled[i], this->body, 0, false, globalDependencies, plans[i], stratum);
        }
    };

    // Grid teardown is the member `ProofGridBuilder::destroyGrid()`, called
    // after the proof-graph export in `run_modes::fullRun` (the grid must
    // survive `analyzeExpressions` for the export).

    // =========================================================================
    // Helper: build grid from current permanentBodies
    // =========================================================================
    auto buildGrid = [&]() {
        // Integration demand comes from explicit goals and installed rule premises.
        // A known operator premise does not request alternative output witnesses.
        // A join batch makes no anchor copy: a rule variable binds an anchor
        // slot's value directly (D-863).
        if (parameters.inference_engine == InferenceEngine::hash) prehandleAnchor(&this->body);

        // Definition-depth stratified block activation: when enabled outside
        // compressor and incubator modes, collect active non-root, non-anchor
        // strata, coalesce undersized waves, and stratify only when the grid
        // passes structural suitability and burst-budget gates. When
        // stratifying, disable rolling mail retirement (I-161) so MailLog
        // retains full ancestor history whether blocks park now or after
        // Phase-1 warm-up.
        if (enableStratification && !parameters.compressor_mode && !parameters.incubator_mode) {
            std::vector<uint16_t> blockStrata;
            blockStrata.reserve(permanentBodies.size());
            for (Memory* lb : permanentBodies) {
                assert(lb != nullptr && "buildGrid: permanentBodies contains null");
                if (lb == &this->body || blockIdentity.isAnchorLb(*lb)
                    || lb->twinExperiment == TwinExperiment::successorCase) continue;
                assert(lb->activationStratum != UINT16_MAX
                    && "buildGrid: non-root non-anchor block left with unassigned stratum");
                if (!lb->isActive) continue;
                blockStrata.push_back(lb->activationStratum);
            }
            const StratificationSummary summary = selectStratificationLevels(
                blockStrata, availableProofBursts, stratumLevelsOut, stratificationPolicy);
            if (summary.decision == StratificationDecision::Selected) {
                if (parkImmediately) {
                    parkHigherStrata(stratumLevelsOut, /*proofBurstNumber=*/0);
                }
            } else if (summary.decision != StratificationDecision::Trivial) {
                assert(summary.sumSquaredWaveSizes > 0
                    && "prepareBatch: skipped non-trivial stratification must have positive wave sum of squares");
                const char* skipReason = nullptr;
                switch (summary.decision) {
                    case StratificationDecision::SkippedSmallGrid:
                        skipReason = "small_grid";
                        break;
                    case StratificationDecision::SkippedLowBalance:
                        skipReason = "low_effective_strata";
                        break;
                    case StratificationDecision::SkippedBudget:
                        skipReason = "budget";
                        break;
                    case StratificationDecision::Trivial:
                    case StratificationDecision::Selected:
                        assert(false && "prepareBatch: unexpected stratification skip decision");
                        break;
                }
                const uint64_t total = static_cast<uint64_t>(summary.totalBlocks);
                const double effStrata = static_cast<double>(total * total)
                    / static_cast<double>(summary.sumSquaredWaveSizes);
                char effBuf[32];
                std::snprintf(effBuf, sizeof(effBuf), "%.2f", effStrata);
                std::ostringstream line;
                line << "[STRATUM] skipped reason=" << skipReason
                     << " blocks=" << summary.totalBlocks
                     << " raw_strata=" << summary.rawStrata
                     << " waves=" << summary.coalescedWaves
                     << " eff_strata=" << effBuf
                     << " available_bursts=" << availableProofBursts
                     << " required=" << summary.requiredBursts;
                diagnosticsLog() << line.str() << std::endl;
                std::cout << line.str() << std::endl;
            }
        }

        // Process-documentation telemetry for the mail-history experiment.
        // Count after every LB has been created and anchor prehandling has run,
        // at the exact program point where the retention policy is fixed.
        dormantLogicBlocksAtGridBuild = 0;
        for (const Memory* lb : permanentBodies) {
            assert(lb != nullptr && "buildGrid: permanentBodies contains null");
            if (!lb->isActive) ++dormantLogicBlocksAtGridBuild;
        }
        rollingMailHistoryEnabled =
            dormantLogicBlocksAtGridBuild == 0 && stratumLevelsOut.empty();

        // Shared anchor facts (D-868): every block
        // below the incubator's anchor block reads the anchor's facts from
        // the shared store. The facts' blobs live in the mail log for the
        // whole batch, so the batch keeps its full mail history.
        if (parameters.shared_anchor_facts) {
            const Memory* const anchorLb = blockMailProcessor.incubatorAnchorLb();
            for (Memory* lb : permanentBodies)
                lb->readsSharedFacts = lb != &this->body && lb != anchorLb;
            gl::sharedFactStore().setActive(true);
            rollingMailHistoryEnabled = false;
        }

        // New mail system (D-137): register every LB so the
        // parallel phase-1 pull only advances pre-existing cursor cells, never
        // inserting or rehashing. Every LB the prover will ever run -- the root
        // &body included (it is pushed into permanentBodies at construction) --
        // is in permanentBodies and no LB is born after this point, so this
        // single pass covers every ancestor any pull will read.
        // The ancestor list is the LB's whole chain outside incubator mode
        // and stops at the anchor LB inside it (collectMailAncestors,
        // D-332).
        std::vector<const Memory*> ancestors;
        // The first reader of each stream, which the store compares every
        // later reader with, and those of them the build had evicted: they
        // stay loaded until the loop ends (D-876).
        std::unordered_map<const Memory*, Memory*> firstReaders;
        std::vector<Memory*> reloadedFirstReaders;
        for (Memory* lb : permanentBodies) {
            if (!lb) continue;
            blockMailProcessor.collectMailAncestors(lb, ancestors);
            this->mailLog.registerLb(lb, ancestors);
            // The theorem store a block reads is the one of the outermost log
            // it pulls: the root's, or in incubator mode the anchor block's for
            // the blocks below it (D-663). While the store is
            // off no block reads it.
            if (!ancestors.empty()) {
                const Memory* stream = ancestors.back();
                assert((stream == &this->body
                        || (parameters.incubator_mode && blockIdentity.isAnchorLb(*stream)))
                    && "buildGrid: a block's outermost mail ancestor is neither the root nor the anchor");
                // The stream's store installs with this block's anchor element.
                // It reads the element in this block and in the stream's first
                // reader, so both are in RAM for the call.
                Memory*& firstReader = firstReaders[stream];
                bool cold = false;
                if (firstReader == nullptr) {
                    firstReader = lb;
                    if (loadBuiltBlock(*lb, /*forWrite=*/false)) reloadedFirstReaders.push_back(lb);
                } else {
                    cold = loadBuiltBlock(*lb, /*forWrite=*/false);
                }
                theoremStore.noteStreamReader(*stream, *lb, StrSpan(anchorInfo.name));
                if (cold) unloadBuiltBlock(*lb, /*written=*/false);
            }
            if (theoremStoreMode() != 0 && !ancestors.empty()) {
                const Memory* stream = ancestors.back();
                lb->theoremStoreStream = stream;
                lb->theoremStore = &this->theoremStore;
                lb->theoremStoreCursor = 0;
                lb->theoremStoreCursorBefore = 0;
                lb->storeGoalScanChainMark = 0;
                lb->storeContradictionChainMark = 0;
            }
        }
        for (Memory* reloaded : reloadedFirstReaders) unloadBuiltBlock(*reloaded, /*written=*/false);

        // New mail system (D-137): commit every LB's startup
        // mailOut (the LB-creation paired writes at theorem-load +
        // prehandleAnchor) into its own log, so each descendant pulls its
        // ancestors' startup batches at step-1 phase-1. Replaces the old
        // sendMail-into-boxes + smashMail dispatch. Single-threaded at grid
        // build; every LB was registered just above, so commit never inserts.
        for (Memory* lb : permanentBodies) {
            if (!lb || lb->weakTransferAdmissions) continue;
            // A block the build evicted is loaded for its commit and returned
            // to the SSD after it (D-876).
            const bool cold = loadBuiltBlock(*lb, /*forWrite=*/true);
            if (parameters.shared_anchor_facts && lb == blockMailProcessor.incubatorAnchorLb())
                gl::commitAnchorMailThroughStore(*lb, this->mailLog, this->definitions);
            else if (this->mailLog.hasReaders(lb))
                this->mailLog.commit(lb, lb->mailOut);
            lb->clearMailOut();
            // Capture resident statement count while loaded (I-111) so blocks
            // parked for later strata report accurate counts upon waking.
            lb->lastEncodedStatementCount = lb->intEncodedStatementsCount();
            if (cold) unloadBuiltBlock(*lb, /*written=*/true);
        }
        if (builtBlocksEvicted() > 0)
            diagnosticsLog() << "[grid-build] blocks_moved_to_ssd=" << builtBlocksEvicted()
                             << " of " << permanentBodies.size() << std::endl;
    };

    // =========================================================================
    // 2. Initial grid setup
    // =========================================================================
    // Pre-emit head-switched mirrors. Folds the contrapositive of every
    // structurally-qualifying conjecture into the initial pool so the prover
    // gets the same proof opportunities in one pass that the legacy
    // multi-iteration path reached across multiple passes. headSwitchOne
    // calls disintegrateImplication on the compiled conjecture (every chain
    // element a compiled name such as or<N> / existence<N> / and<N>).
    {
        std::unordered_set<std::string> seen(filteredConjectures.begin(),
                                             filteredConjectures.end());
        std::vector<std::string> mirrors;
        for (const std::string& conj : filteredConjectures) {
            std::string mirror = orTheoremBuilder.headSwitchOne(conj);
            if (mirror.empty()) continue;
            // Normalize-recognize-skip (maintainer-designed): a mirror that
            // is the SAME statement as its source up to bound-variable
            // renaming (the totality shape — symmetric binder prefix with
            // identical guards) would prove the identical theorem twice on
            // its own conjecture grid. Recognize the alpha-variant and skip
            // scheduling it; genuinely different mirrors (the Peano or0
            // parents, predicate-swapping shapes) keep being scheduled so
            // the pair or-construction stays intact.
            if (mirrorIsAlphaVariant(conj, mirror)) {
                diagnosticsLog() << "[head-switch pre-emit] mirror is an "
                             "alpha-variant of its source - skipped: "
                          << conj << std::endl;
                continue;
            }
            if (seen.insert(mirror).second) mirrors.push_back(mirror);
        }
        if (!mirrors.empty()) {
            diagnosticsLog() << "[head-switch pre-emit] adding "
                      << mirrors.size() << " head-switched mirrors to the "
                      << "conjecture pool (was " << filteredConjectures.size()
                      << ")" << std::endl;
            filteredConjectures.insert(filteredConjectures.end(),
                                       mirrors.begin(), mirrors.end());
        }
    }
    assert(this->seedTasks.empty() && this->directTheorems.empty()
        && "prepareBatch: seed work left over from an earlier batch");
    compileAndRegister(filteredConjectures);
    // The batch's seed work on every worker slot, every block's tasks in
    // their recorded order (D-650).
    runRecordedSeeding(scratchArenas().slotCount() - 1);
    buildGrid();

}

}
