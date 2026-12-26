/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "induction_usefulness.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../logical_block/statement_memory.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/implication_subproofs.hpp"
#include "../logical_block/admission_memory.hpp"
#include "../inference/hash_rule_installer.hpp"
#include "../infra/rt_tracker.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace gl {

namespace {

/// @brief The plain arguments of a flat expression as owned strings.
///
/// @details Grid-build helper over `getArgsSpans`; the expression may be
/// negated (the leading `!` is transparent to the argument list).
///
/// @param expression A flat expression.
/// @return Its arguments in order.
std::vector<std::string> argumentsOf(const std::string& expression) {
    StrSpan spans[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(StrSpan(expression), spans, ExecutionParameters::MAX_ARITY);
    std::vector<std::string> out;
    out.reserve(static_cast<std::size_t>(count));
    for (int32_t i = 0; i < count; ++i) out.push_back(spans[i].toStdString());
    return out;
}

/// @brief The core name of a flat expression as an owned string.
///
/// @details The leading `!` of a negated expression is not part of the core.
///
/// @param expression A flat expression.
/// @return Its core name, e.g. `fold`.
std::string coreOf(const std::string& expression) {
    return extractExpressionSpan(StrSpan(expression)).toStdString();
}

/// @brief The usefulness scope's full validity name as a span.
///
/// @details Over the static `ScopeSyntax::kUsefulnessScopeName`.
///
/// @return `main_boundary_is_useful`.
StrSpan usefulnessScopeName() {
    return StrSpan(ScopeSyntax::kUsefulnessScopeName,
        static_cast<int32_t>(sizeof(ScopeSyntax::kUsefulnessScopeName) - 1));
}

/// @brief Whether a premise is a flat atom: `(c[...])` or `!(c[...])` with
///        one argument list and nothing nested.
///
/// @details A text check of the premise as written: it opens with `(` or
/// `!(`, holds exactly one `[`, no further `(` after its opening one, and
/// ends with `])`. A quantified or compound text (`(>[...]...)`,
/// `(&...)`) fails the check. Used by the contradiction kind, which reads
/// only flat premises (`InductionUsefulness::instanceDetermined`,
/// `InductionUsefulness::ownGoalsOf`). Reads the text only.
///
/// @param premise A premise text.
/// @return `true` iff the premise is a flat atom.
bool flatAtom(const std::string& premise) {
    const std::size_t open = premise.find('[');
    if (open == std::string::npos) return false;
    const bool positive = premise.rfind("(", 0) == 0;
    const bool negative = premise.rfind("!(", 0) == 0;
    if (!positive && !negative) return false;
    if (premise.find('[', open + 1) != std::string::npos) return false;
    if (premise.find('(', negative ? 2 : 1) != std::string::npos) return false;
    return premise.size() >= open + 3 && premise.compare(premise.size() - 2, 2, "])") == 0;
}

} // anonymous namespace

/// @brief Bind the test to its collaborators and the proof burst counter.
///
/// @details The component owns no state; it borrows its collaborators for
/// the prover's lifetime. The burst counter is the prover's own
/// (`Prover::proofBurstNumber`, 1-based, warm-up included).
///
/// @param canonicalizer        Class-canonical forms at a scope.
/// @param definitions          Compiled definitions and their configuration.
/// @param equivalenceQueries   Class-aware knowledge of statements.
/// @param hashRuleInstaller    The rule install and removal doors.
/// @param implicationSubproofs The subproof parks.
/// @param admissionMemory      The install's demand classification
///                             (`AdmissionMemory::classifyChainElement`).
/// @param proofBurstNumber     The number of the batch's current proof burst.
/// @return None; construction binds the references.
InductionUsefulness::InductionUsefulness(Canonicalizer& canonicalizer,
                                         const CompiledDefinitionRegistry& definitions,
                                         EquivalenceQueries& equivalenceQueries,
                                         HashRuleInstaller& hashRuleInstaller,
                                         ImplicationSubproofs& implicationSubproofs,
                                         const AdmissionMemory& admissionMemory,
                                         const int& proofBurstNumber)
    : canonicalizer(canonicalizer), definitions(definitions), equivalenceQueries(equivalenceQueries),
      hashRuleInstaller(hashRuleInstaller), implicationSubproofs(implicationSubproofs),
      admissionMemory(admissionMemory), proofBurstNumber(proofBurstNumber) {}

/// @brief Return a flat expression with one argument replaced.
///
/// @details Rebuilds `(<core>[a0,...,an])` with argument @p slot set to
/// @p value; the expression must be positive and flat.
///
/// @param expression A positive flat expression.
/// @param slot       The argument index to replace (asserted in range).
/// @param value      The replacement argument.
/// @return The rebuilt expression.
std::string InductionUsefulness::withArgumentAt(const std::string& expression, int32_t slot,
                                                const std::string& value) {
    assert(!expression.empty() && expression[0] == '('
        && "withArgumentAt: a positive flat expression");
    const std::vector<std::string> arguments = argumentsOf(expression);
    assert(slot >= 0 && slot < static_cast<int32_t>(arguments.size())
        && "withArgumentAt: slot outside the argument list");
    std::string out = "(" + coreOf(expression) + "[";
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        if (i > 0) out += ",";
        out += (static_cast<int32_t>(i) == slot) ? value : arguments[i];
    }
    out += "])";
    return out;
}

/// @brief Decide whether a weak step block's hypothesis qualifies for the
///        usefulness test, and build the test when it does.
///
/// @details
/// Two kinds, decided independently. The head kind: the head is a
/// positive operator expression with exactly one output argument, that
/// output is a free variable (no `u_` prefix) and is listed in the
/// operator's `uniquely_definable`, every other head argument is fixed or
/// named in a hypothesis premise, and the conjecture has exactly one
/// positive premise with the head's operator. The contradiction kind: the
/// premises have one instance in the block (@ref instanceDetermined). On
/// success @p out receives the kinds and the plain-form premises; for the
/// head kind also the head (output replaced by the test variable
/// `test_level_<blockLevel>_0`), the key (that premise with its output
/// written as `marker`) and the open slot; for the contradiction kind the
/// hypothesis's own goals. A hypothesis with more own goals than a block
/// records (`Memory::kMaxHypothesisOwnGoals`) does not qualify for the
/// contradiction kind. A hypothesis that qualifies for neither kind is a
/// defined result.
///
/// @param conjectureChain The conjecture's premises, anchor included, in
///                        order (plain form).
/// @param anchorName      The batch anchor's name (`AnchorFTA`, ...).
/// @param hypothesisChain The hypothesis premises (`u_` form), as built by
///                        `ProofGridBuilder::createAuxyImplication`.
/// @param hypothesisHead  The hypothesis head (`u_` form).
/// @param blockLevel      The step block's level (the test variable's level).
/// @param out             Receives the test on success.
/// @return `true` iff the hypothesis qualifies for at least one kind.
/// @see arm, instanceDetermined, ownGoalsOf.
bool InductionUsefulness::qualify(const std::vector<std::string>& conjectureChain,
                                  const std::string& anchorName,
                                  const std::vector<std::string>& hypothesisChain,
                                  const std::string& hypothesisHead,
                                  int blockLevel,
                                  Test& out) const {
    assert(!hypothesisHead.empty() && "qualify: a hypothesis without a head");
    // The head kind: the head's output slot and the one conjecture premise
    // with the head's operator.
    int32_t openSlot = -1;
    const std::string* sameCore = nullptr;
    const auto headKind = [&]() -> bool {
        if (hypothesisHead[0] == '!') return false;
        const std::string core = coreOf(hypothesisHead);
        if (definitions.operatorNames().find(std::string_view(core)) == definitions.operatorNames().end())
            return false;
        const ce::CoreExpressionConfig* cfg = definitions.coreConfig(StrSpan(core));
        assert(cfg != nullptr && "qualify: an operator without its configuration");
        if (cfg->outputIndices.size() != 1) return false;
        openSlot = cfg->outputIndices[0];
        if (std::find(cfg->uniquelyDefinableIndices.begin(), cfg->uniquelyDefinableIndices.end(), openSlot)
            == cfg->uniquelyDefinableIndices.end()) return false;

        const std::vector<std::string> headArguments = argumentsOf(hypothesisHead);
        assert(openSlot < static_cast<int32_t>(headArguments.size())
            && "qualify: the output slot lies outside the head's arguments");
        if (startsWith(headArguments[openSlot], "u_", 2)) return false;

        // Every other head argument is fixed or named by a hypothesis premise.
        for (std::size_t k = 0; k < headArguments.size(); ++k) {
            if (static_cast<int32_t>(k) == openSlot) continue;
            const std::string& argument = headArguments[k];
            if (startsWith(argument, "u_", 2)) continue;
            bool named = false;
            for (const std::string& premise : hypothesisChain) {
                const std::vector<std::string> premiseArguments = argumentsOf(premise);
                named = named || std::find(premiseArguments.begin(), premiseArguments.end(), argument)
                    != premiseArguments.end();
            }
            if (!named) return false;
        }

        // The one conjecture premise with the head's operator.
        int sameCoreCount = 0;
        bool anchorSeen = false;
        for (const std::string& premise : conjectureChain) {
            if (coreOf(premise) == anchorName) {
                anchorSeen = true;
                continue;
            }
            if (premise[0] == '!' || coreOf(premise) != core) continue;
            sameCore = &premise;
            ++sameCoreCount;
        }
        assert(anchorSeen && "qualify: the conjecture has no anchor premise");
        (void)anchorSeen;
        if (sameCoreCount != 1) return false;
        assert(argumentsOf(*sameCore).size() == headArguments.size()
            && "qualify: one operator with two arities");
        return true;
    };
    const bool head = headKind();
    // The contradiction kind needs the block to record every own goal.
    std::vector<std::string> ownGoals;
    bool contradiction = instanceDetermined(conjectureChain, hypothesisChain);
    if (contradiction) {
        ownGoals = ownGoalsOf(conjectureChain, hypothesisChain);
        contradiction = static_cast<int32_t>(ownGoals.size()) <= Memory::kMaxHypothesisOwnGoals;
    }
    if (!head && !contradiction) return false;

    out = Test{};
    out.kinds = static_cast<uint8_t>((head ? kHeadKind : 0) | (contradiction ? kContradictionKind : 0));
    for (const std::string& premise : hypothesisChain)
        out.premises.push_back(DefinitionExpansion::removeUPrefixFromArguments(premise));
    if (contradiction) out.ownGoals = std::move(ownGoals);
    if (!head) return true;

    char name[64];
    const int written = std::snprintf(name, sizeof(name), "test_level_%d_0", blockLevel);
    assert(written > 0 && written < static_cast<int>(sizeof(name)) && "qualify: test variable name overflow");
    out.testVariable = std::string(name, static_cast<std::size_t>(written));
    out.head = withArgumentAt(DefinitionExpansion::removeUPrefixFromArguments(hypothesisHead),
        openSlot, out.testVariable);
    out.key = withArgumentAt(*sameCore, openSlot, "marker");
    out.openSlot = openSlot;
    return true;
}

/// @brief Decide whether a hypothesis's premises have exactly one
///        instance in the block, under the conjecture's own names.
///
/// @details
/// Every premise must be a flat atom (`(c[...])` or `!(c[...])`); its
/// arguments without `u_` are its free variables. A free variable is
/// determined when it is the argument at a uniquely definable index
/// (`CoreExpressionConfig::uniquelyDefinableIndices`) of a positive premise
/// whose core is an operator and whose other arguments are fixed (`u_`) or
/// determined, and the conjecture chain holds a positive premise equal to
/// that premise with its `u_` prefixes removed; the determination is
/// iterated until nothing changes. The premises have one instance, the
/// premises with the prefixes removed, when every free variable is
/// determined (vacuously when there is none). Reads the texts and the
/// operators' configuration only.
///
/// @param conjectureChain The conjecture's premises, anchor included
///                        (plain form).
/// @param hypothesisChain The hypothesis premises (`u_` form).
/// @return `true` iff every premise is flat and every free variable is
///         determined.
/// @see qualify, contradictory.
bool InductionUsefulness::instanceDetermined(const std::vector<std::string>& conjectureChain,
                                             const std::vector<std::string>& hypothesisChain) const {
    std::vector<std::string> freeVariables;
    for (const std::string& premise : hypothesisChain) {
        if (!flatAtom(premise)) return false;
        for (const std::string& argument : argumentsOf(premise))
            if (!startsWith(argument, "u_", 2)
                && std::find(freeVariables.begin(), freeVariables.end(), argument) == freeVariables.end())
                freeVariables.push_back(argument);
    }
    std::vector<std::string> determined;
    const auto known = [&](const std::string& argument) {
        return startsWith(argument, "u_", 2)
            || std::find(determined.begin(), determined.end(), argument) != determined.end();
    };
    for (bool progress = true; progress;) {
        progress = false;
        for (const std::string& premise : hypothesisChain) {
            if (premise[0] == '!') continue;
            const std::string core = coreOf(premise);
            if (definitions.operatorNames().find(std::string_view(core)) == definitions.operatorNames().end())
                continue;
            if (std::find(conjectureChain.begin(), conjectureChain.end(),
                    DefinitionExpansion::removeUPrefixFromArguments(premise)) == conjectureChain.end())
                continue;
            const ce::CoreExpressionConfig* cfg = definitions.coreConfig(StrSpan(core));
            assert(cfg != nullptr && "instanceDetermined: an operator without its configuration");
            const std::vector<std::string> arguments = argumentsOf(premise);
            for (const int index : cfg->uniquelyDefinableIndices) {
                assert(index >= 0 && index < static_cast<int>(arguments.size())
                    && "instanceDetermined: a uniquely definable index outside the arguments");
                const std::string& argument = arguments[static_cast<std::size_t>(index)];
                if (known(argument)) continue;
                bool inputsKnown = true;
                for (std::size_t k = 0; k < arguments.size(); ++k)
                    if (static_cast<int>(k) != index && !known(arguments[k])) inputsKnown = false;
                if (!inputsKnown) continue;
                determined.push_back(argument);
                progress = true;
            }
        }
    }
    for (const std::string& variable : freeVariables)
        if (!known(variable)) return false;
    return true;
}

/// @brief The hypothesis's own goals: what its integration demands serve
///        only it.
///
/// @details
/// The premises of the one instance (each hypothesis premise with its
/// `u_` prefixes removed) that are not premises of the conjecture, in
/// chain order, then the marked form of each of them that the hypothesis
/// install files: the install's own classification
/// (`AdmissionMemory::classifyChainElement`, recursion-owned, the
/// hypothesis's fixed names as remaining arguments) gives the premise one
/// open argument, and the marked form is the instance with that argument
/// written `marker`. A premise without such a demand (an atomic core, a
/// negated or two-input compound relation, two or more open arguments)
/// has no marked form. A premise of the conjecture is a key on the
/// block's parent chain: it is the block's own and never the hypothesis's
/// alone. Duplicates are kept once.
///
/// @param conjectureChain The conjecture's premises (plain form).
/// @param hypothesisChain The hypothesis premises (`u_` form), every one
///                        flat (asserted).
/// @return The own goals, instance premises first.
/// @see qualify, retireDeadHypothesis, AdmissionMemory::updateAdmissionMap.
std::vector<std::string> InductionUsefulness::ownGoalsOf(const std::vector<std::string>& conjectureChain,
                                                         const std::vector<std::string>& hypothesisChain) const {
    // The install's remaining arguments: the hypothesis's fixed names, its
    // `u_` arguments without the prefix, sorted and unique.
    std::vector<std::string> fixedNames;
    for (const std::string& premise : hypothesisChain)
        for (const std::string& argument : argumentsOf(premise))
            if (startsWith(argument, "u_", 2)) fixedNames.push_back(argument.substr(2));
    std::sort(fixedNames.begin(), fixedNames.end());
    fixedNames.erase(std::unique(fixedNames.begin(), fixedNames.end()), fixedNames.end());
    std::vector<StrSpan> remaining;
    remaining.reserve(fixedNames.size());
    for (const std::string& name : fixedNames) remaining.emplace_back(name);

    std::vector<std::string> instances;
    std::vector<std::string> marked;
    for (const std::string& premise : hypothesisChain) {
        assert(flatAtom(premise) && "ownGoalsOf: a hypothesis premise of the one instance is flat");
        const std::string instance = DefinitionExpansion::removeUPrefixFromArguments(premise);
        if (std::find(conjectureChain.begin(), conjectureChain.end(), instance) != conjectureChain.end())
            continue;
        if (std::find(instances.begin(), instances.end(), instance) != instances.end()) continue;
        instances.push_back(instance);
        StrSpan unbound[ExecutionParameters::MAX_ARITY];
        int32_t unboundN = 0;
        const AdmissionMemory::ChainElementDemand demand = admissionMemory.classifyChainElement(
            StrSpan(instance), remaining.data(), static_cast<int32_t>(remaining.size()),
            /*partOfRecursion=*/true, unbound, unboundN);
        if (demand != AdmissionMemory::ChainElementDemand::singleMarker) continue;
        assert(unboundN == 1 && "ownGoalsOf: a single-marker demand has one open argument");
        const std::string open = unbound[0].toStdString();
        const bool negated = instance[0] == '!';
        std::string text = std::string(negated ? "!(" : "(") + coreOf(instance) + "[";
        const std::vector<std::string> arguments = argumentsOf(instance);
        for (std::size_t k = 0; k < arguments.size(); ++k) {
            if (k > 0) text += ",";
            text += arguments[k] == open ? std::string("marker") : arguments[k];
        }
        text += "])";
        if (std::find(marked.begin(), marked.end(), text) == marked.end()) marked.push_back(text);
    }
    for (const std::string& text : marked) instances.push_back(text);
    return instances;
}

/// @brief Record a planted test on its step block and mark it pending.
///
/// @details Called by the grid build right after the test's premises (and,
/// for the head kind, its head) entered the step block at
/// `main_boundary_is_useful` through the statement door. Resolves the head
/// through `main_boundary_is_useful`'s equivalence classes (`canonicalFormAtScope`,
/// mint-free) so an equality premise that rewrote the head at the canonical door
/// matches the registered statement. Stores the scope id and the open kinds
/// (`Memory::usefulnessScopeId`, `usefulnessKinds`); for the head kind also
/// the registered head id and key id and the open slot (`usefulnessHeadId`,
/// `usefulnessKeyId`, `usefulnessOpenSlot`); for the contradiction kind the
/// hypothesis's own goals (`hypothesisOwnGoalIds`). Sets
/// `Memory::usefulnessTest` to `Pending`.
///
/// @param stepBlock The weak step block (resident, at grid build).
/// @param test      The planted test.
/// @return None.
/// @invariant The block carries no test yet, the test has a kind, the scope
///            is a child of `main`, a head kind's canonical head registered at
///            the scope, and the own goals fit the block's record (all
///            asserted).
/// @see qualify, settle.
void InductionUsefulness::arm(Memory& stepBlock, const Test& test) const {
    assert(stepBlock.usefulnessTest == Memory::UsefulnessTest::None
        && "arm: the step block already carries a usefulness test");
    assert(test.kinds != 0 && "arm: an unqualified test");
    const NameId scope = stepBlock.nameMap.lookup(usefulnessScopeName());
    assert(scope != 0 && stepBlock.nameMap.parentOf(scope) == NameMap::MAIN_ID
        && "arm: the usefulness scope is not a child of main");
    stepBlock.usefulnessScopeId = scope;
    if ((test.kinds & kHeadKind) != 0) {
        assert(test.openSlot >= 0 && "arm: a head kind without its open slot");
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        int32_t noLevels = 0;
        const CanonicalForm canonHead = canonicalizer.canonicalFormAtScope(
            StrSpan(test.head), usefulnessScopeName(), stepBlock, strings,
            nullptr, noLevels, 0, false, false, false);
        const NameId head = stepBlock.nameMap.lookup(canonHead.text);
        assert(head != 0 && stepBlock.intKnownStatements.find(StatementKey{ head, scope }) != nullptr
            && "arm: the planted head did not register at the usefulness scope");
        stepBlock.usefulnessHeadId = head;
        stepBlock.usefulnessKeyId = stepBlock.nameMap.encode(StrSpan(test.key));
        stepBlock.usefulnessOpenSlot = test.openSlot;
    }
    if ((test.kinds & kContradictionKind) != 0) {
        assert(static_cast<int32_t>(test.ownGoals.size()) <= Memory::kMaxHypothesisOwnGoals
            && "arm: more own goals than the block records");
        stepBlock.hypothesisOwnGoalCount = 0;
        for (const std::string& goal : test.ownGoals)
            stepBlock.hypothesisOwnGoalIds[stepBlock.hypothesisOwnGoalCount++] =
                stepBlock.nameMap.encode(StrSpan(goal));
    }
    stepBlock.usefulnessKinds = test.kinds;
    stepBlock.usefulnessTest = Memory::UsefulnessTest::Pending;
}

/// @brief Whether the key catches the planted head under the usefulness
///        scope's classes.
///
/// @details Reads the head and the key through the classes at
/// `main_boundary_is_useful` (text-only `canonicalFormAtScope`, which
/// mints nothing) and compares them: the same operator and every argument
/// equal except the open slot. Heap-free; the canonical texts ride the
/// per-slot string scratch and are released on return.
///
/// @param stepBlock A step block with a pending head kind (asserted).
/// @return `true` iff the key catches the head: the step is useless.
/// @see settle.
bool InductionUsefulness::caught(Memory& stepBlock) const {
    assert(stepBlock.usefulnessTest == Memory::UsefulnessTest::Pending
        && (stepBlock.usefulnessKinds & kHeadKind) != 0
        && "caught: the block has no pending head kind");
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    // canonicalFormAtScope mints nothing, so the decoded spans stay valid.
    const StrSpan scope = stepBlock.nameMap.decodeView(stepBlock.usefulnessScopeId);
    int32_t noLevels = 0;
    const CanonicalForm head = canonicalizer.canonicalFormAtScope(
        stepBlock.nameMap.decodeView(stepBlock.usefulnessHeadId), scope, stepBlock, strings,
        nullptr, noLevels, 0, false, false, false);
    const CanonicalForm key = canonicalizer.canonicalFormAtScope(
        stepBlock.nameMap.decodeView(stepBlock.usefulnessKeyId), scope, stepBlock, strings,
        nullptr, noLevels, 0, false, false, false);
    assert(equalSpans(extractExpressionSpan(head.text), extractExpressionSpan(key.text))
        && "caught: the key and the head carry different operators");
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    StrSpan keyArguments[ExecutionParameters::MAX_ARITY];
    const int32_t headCount = getArgsSpans(head.text, headArguments, ExecutionParameters::MAX_ARITY);
    const int32_t keyCount = getArgsSpans(key.text, keyArguments, ExecutionParameters::MAX_ARITY);
    assert(headCount == keyCount && stepBlock.usefulnessOpenSlot < headCount
        && "caught: the key and the head differ in arity");
    for (int32_t k = 0; k < headCount; ++k) {
        if (k == stepBlock.usefulnessOpenSlot) continue;
        if (!equalSpans(headArguments[k], keyArguments[k])) return false;
    }
    return true;
}

/// @brief Whether the usefulness scope has become contradictory with the
///        block through what was planted there.
///
/// @details The scope is contradictory when (a) a row registered and known
/// at the scope has its negation known at the scope or above, up to the
/// scope's complete classes (`EquivalenceQueries::elementKnownAtOrAbove`),
/// while the row itself is not known at `main`; or (b) an inequality
/// `!(=[a,b])` known at `main` or at the scope has its equality `(=[a,b])`
/// read with one class on both sides through the scope's classes
/// (`Canonicalizer::canonicalFormAtScope`, text only, as @ref caught reads
/// them) but not through `main`'s. The conditions at `main` keep a
/// contradiction of `main` itself, which proves the step's goal, out of the
/// catch. Mints nothing and opens nothing; the texts ride the per-slot
/// string scratch, released on return.
///
/// @param stepBlock A step block with a pending contradiction kind
///                  (asserted).
/// @return `true` iff the planted instance contradicts the block.
/// @see settle, instanceDetermined.
bool InductionUsefulness::contradictory(Memory& stepBlock) const {
    RT_SCOPE_HERE("USEFULNESS_CONTRADICTION_CHECK");
    assert(stepBlock.usefulnessTest == Memory::UsefulnessTest::Pending
        && (stepBlock.usefulnessKinds & kContradictionKind) != 0
        && "contradictory: the block has no pending contradiction kind");
    const NameId scope = stepBlock.usefulnessScopeId;
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    // Nothing below mints the NameMap, so the decoded spans stay valid.
    const StrSpan scopeName = stepBlock.nameMap.decodeView(scope);
    const StrSpan mainName = stepBlock.nameMap.decodeView(NameMap::MAIN_ID);
    // Whether the two sides of an equality are one class at a scope.
    const auto joined = [&](StrSpan equality, StrSpan at) {
        int32_t noLevels = 0;
        const CanonicalForm form = canonicalizer.canonicalFormAtScope(equality, at, stepBlock, strings,
            nullptr, noLevels, 0, false, false, false);
        StrSpan sides[ExecutionParameters::MAX_ARITY];
        const int32_t sideCount = getArgsSpans(form.text, sides, ExecutionParameters::MAX_ARITY);
        assert(sideCount == 2 && "contradictory: an equality has two sides");
        (void)sideCount;
        return equalSpans(sides[0], sides[1]);
    };
    for (int32_t r = 0; r < stepBlock.intEncodedStatements.size(); ++r) {
        const IntEncodedExpr& row = stepBlock.intEncodedStatements[r];
        if (row.validityId != scope && row.validityId != NameMap::MAIN_ID) continue;
        if (stepBlock.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) continue;
        ScratchScope rowFrame(strings);
        const StrSpan text = stepBlock.nameMap.decodeView(row.originalId);
        // (a) A row of the scope whose negation is known.
        if (row.validityId == scope) {
            const StrSpan negation = DefinitionExpansion::negateScratch(strings, text);
            if (equivalenceQueries.elementKnownAtOrAbove(negation, scope, stepBlock)
                && !equivalenceQueries.elementKnownAtOrAbove(text, NameMap::MAIN_ID, stepBlock))
                return true;
        }
        // (b) An inequality whose sides the scope's classes join.
        if (!startsWithSpan(text, "!(=[", 4)) continue;
        const StrSpan equality(text.ptr + 1, text.len - 1);
        if (joined(equality, scopeName) && !joined(equality, mainName)) return true;
    }
    return false;
}

/// @brief The rows at a step block's usefulness scope.
///
/// @details Counts the statement registry's rows whose validity is
/// `Memory::usefulnessScopeId` (the scope holds no nested scope).
///
/// @param stepBlock A step block carrying a usefulness test (asserted).
/// @return The number of rows at the scope.
/// @invariant Reads only; heap-free.
/// @see settle.
int32_t InductionUsefulness::usefulnessScopeRows(const Memory& stepBlock) {
    assert(stepBlock.usefulnessScopeId != 0 && "usefulnessScopeRows: the block carries a usefulness test");
    int32_t rows = 0;
    for (int32_t r = 0; r < stepBlock.intEncodedStatements.size(); ++r)
        if (stepBlock.intEncodedStatements[r].validityId == stepBlock.usefulnessScopeId) ++rows;
    return rows;
}

/// @brief Retire a weak step block's hypothesis that can never fire, and
///        keep the block.
///
/// @details
/// Called by @ref settle when the contradiction kind catches. Only the
/// hypothesis goes; the block stays active with its goal, its seed and
/// everything else, as the case block it also is:
/// - the hypothesis rule leaves the block's rule pool
///   (`HashRuleInstaller::removeRuleFromHashMemory` of
///   `Memory::recursionAuxyImplId`'s text at `main`, then
///   `finishRuleRemovals`);
/// - every algebra admission value carrying
///   `kAdmissionInductionHypothesisFlag` is erased
///   (`eraseInductionHypothesisAdmissionValues`);
/// - every OR-opening demand the hypothesis filed is erased
///   (`eraseOrdis2DemandValuesOfSource` with the hypothesis's rule id);
/// - `Memory::hypothesisRetired` is set, so every instruction, park or
///   marker preparation whose original goal is one of the hypothesis's own
///   goals takes no fill (`CanonicalTemplateMatcher::retiredHypothesisGoal`);
/// - the hypothesis's joint and reductio parks and the parks with one of
///   its own goals are erased
///   (`ImplicationSubproofs::eraseRetiredHypothesisParks`);
/// - every `main`-level scope `_var…_hypo_<g>` of an own goal `g` without a
///   marker is queued for the wipe.
///
/// The induction scopes `_is_…`, the bare subproofs already open, the
/// integration rules of the own goals and the history stay.
///
/// @param stepBlock The weak step block (resident, owned by the caller's
///                  worker or the single-threaded seam).
/// @return None.
/// @invariant Runs once per block (asserted through
///            `Memory::hypothesisRetired`); the block has its hypothesis
///            installed (asserted); heap-free.
/// @see settle, eraseInductionHypothesisAdmissionValues,
///      eraseOrdis2DemandValuesOfSource,
///      ImplicationSubproofs::eraseRetiredHypothesisParks.
void InductionUsefulness::retireDeadHypothesis(Memory& stepBlock) const {
    RT_SCOPE_HERE("USEFULNESS_RETIRE_HYPOTHESIS");
    assert(!stepBlock.hypothesisRetired && stepBlock.weakStepBlock && stepBlock.recursionAuxyImplId != 0
        && "retireDeadHypothesis: a weak step block retires its installed hypothesis once");
    ScratchArena& strings = workerStringScratch();
    ScratchArena& general = workerGenScratch();
    ScratchScope stringFrame(strings);

    // The rule: its join records, chains, premise patterns and marker
    // variants leave the pool of all rules, as the install entered them.
    {
        const StrSpan view = stepBlock.ruleInterner.decodeView(stepBlock.recursionAuxyImplId);
        const ScratchString rule = ScratchString::copyFrom(strings, view.ptr, view.len);
        // The visited set lives on an arena of its own: the removal frames
        // the slot's general scratch arena.
        LbArena removalArena(&staticMemory());
        DirtyState removalDirty = DirtyState::Clean;
        ColdHashSet<BytesKeyStore> visited(&removalArena, &removalDirty);
        const bool removed = hashRuleInstaller.removeRuleFromHashMemory(stepBlock, JoinRuleStore::kPoolAll,
            StrSpan(rule), StrSpan("main", 4), visited);
        assert(removed && "retireDeadHypothesis: the hypothesis rule is installed");
        (void)removed;
        HashRuleInstaller::finishRuleRemovals(stepBlock, general);
    }

    // The keys of a cold map, collected first: an erase may compact the ids.
    const auto keysOf = [&](const auto& map, PagedVector<int64_t>& keys) {
        for (int32_t id = 1; id <= map.count(); ++id) {
            const int64_t key = map.decodeKey(id);
            if (map.lookup(key) != 0) keys.push_back(key);
        }
    };
    {
        ScratchScope keyFrame(general);
        DirtyState dirty = DirtyState::Clean;
        PagedVector<int64_t> keys(&general, &dirty);
        auto& algebra = stepBlock.overallHashMemory.admissionMap;
        keysOf(algebra, keys);
        for (int32_t k = 0; k < keys.size(); ++k)
            if (eraseInductionHypothesisAdmissionValues(algebra, keys[k], general) != 0)
                stepBlock.lbMemory.canonicalUses.algebraDemands.changed(keys[k]);
    }
    {
        ScratchScope keyFrame(general);
        DirtyState dirty = DirtyState::Clean;
        PagedVector<int64_t> keys(&general, &dirty);
        auto& demands = stepBlock.overallHashMemory.admissionMapOrdis2;
        keysOf(demands, keys);
        for (int32_t k = 0; k < keys.size(); ++k)
            eraseOrdis2DemandValuesOfSource(demands, keys[k], stepBlock.recursionAuxyImplId, general);
    }

    stepBlock.hypothesisRetired = true;
    implicationSubproofs.eraseRetiredHypothesisParks(stepBlock);

    // The hypothesis scopes of the own goals at main, as the cleanup of a
    // disproved goal finds them: a payload `_var…_hypo_<goal>`.
    static const char kHypo[] = "_hypo_";
    const int32_t hypoLength = static_cast<int32_t>(sizeof(kHypo) - 1);
    for (int32_t g = 0; g < stepBlock.hypothesisOwnGoalCount; ++g) {
        ScratchScope goalFrame(strings);
        const StrSpan goalView = stepBlock.nameMap.decodeView(stepBlock.hypothesisOwnGoalIds[g]);
        const ScratchString goal = ScratchString::copyFrom(strings, goalView.ptr, goalView.len);
        if (containsSpan(StrSpan(goal), StrSpan("marker", 6))) continue;
        const StrSpan own(goal);
        for (NameId id = 2; id <= stepBlock.nameMap.nameCount(); ++id) {
            if (stepBlock.nameMap.stackEmpty(id) || stepBlock.nameMap.parentOf(id) != NameMap::MAIN_ID) continue;
            const StrSpan payload = stepBlock.nameMap.decodeSubView(stepBlock.nameMap.stackBack(id));
            if (payload.len <= hypoLength + own.len || payload.ptr[0] != '_') continue;
            if (!equalSpans(StrSpan(payload.ptr + payload.len - own.len, own.len), own)) continue;
            if (std::memcmp(payload.ptr + payload.len - own.len - hypoLength, kHypo,
                    static_cast<std::size_t>(hypoLength)) != 0) continue;
            if (stepBlock.pendingWipeScopes.lookup(id) == 0 && !stepBlock.intValidityNamesToFilter.contains(id))
                stepBlock.pendingWipeScopes.mint(id);
        }
    }
}

/// @brief Settle a pending usefulness test at the end of a standard
///        processing call.
///
/// @details Does nothing for a block without a pending test. The head kind
/// is read first (@ref caught): a catch makes the test `Caught` and the
/// barrier switches the block off (`ScopeLifecycle::switchOffUselessStep`).
/// Otherwise the contradiction kind is read (@ref contradictory): a catch
/// retires the hypothesis at once (@ref retireDeadHypothesis) and closes
/// the kind. Without a catch the head kind closes after burst
/// @ref kTestBursts and the contradiction kind after burst
/// @ref kContradictionTestBursts since step activation. When the
/// contradiction kind closes (caught, expired, or ended by a head-kind
/// switch-off), the proof burst and the rows at the usefulness scope are
/// recorded for the barrier's diagnostics line
/// (`Memory::usefulnessReportOwed` 2, 1 or 3, `usefulnessEndBurst`,
/// `usefulnessEndRows`). With no kind left open the test becomes `Done`.
/// On `Caught` and `Done` the scope is queued on
/// `Memory::pendingWipeScopes`, so the same call's scope cleanup wipes it.
///
/// @param stepBlock The block whose standard processing call ends.
/// @return None.
/// @see caught, contradictory, retireDeadHypothesis, arm.
void InductionUsefulness::settle(Memory& stepBlock) const {
    if (stepBlock.usefulnessTest != Memory::UsefulnessTest::Pending) return;
    assert(stepBlock.usefulnessKinds != 0 && "settle: a pending test has an open kind");
    const int age = proofBurstNumber - stepBlock.weakTransferActivationBurst;
    assert(age >= 0);
    // The end of the contradiction kind, recorded for the barrier's line.
    const auto endContradictionKind = [&](uint8_t report) {
        stepBlock.usefulnessKinds = static_cast<uint8_t>(stepBlock.usefulnessKinds & ~kContradictionKind);
        stepBlock.usefulnessReportOwed = report;
        stepBlock.usefulnessEndBurst = proofBurstNumber;
        stepBlock.usefulnessEndRows = usefulnessScopeRows(stepBlock);
    };
    assert(stepBlock.stratumActivationBurst <= proofBurstNumber
        && "settle: a block's stratum activation burst cannot follow the current burst");
    const int activeBurst = std::min(proofBurstNumber - stepBlock.stratumActivationBurst, age);
    if ((stepBlock.usefulnessKinds & kHeadKind) != 0 && caught(stepBlock)) {
        // The block is switched off: an open contradiction kind ends with it.
        if ((stepBlock.usefulnessKinds & kContradictionKind) != 0) endContradictionKind(3);
        stepBlock.usefulnessTest = Memory::UsefulnessTest::Caught;
    } else {
        if ((stepBlock.usefulnessKinds & kContradictionKind) != 0) {
            if (contradictory(stepBlock)) {
                endContradictionKind(2);
                retireDeadHypothesis(stepBlock);
            } else if (activeBurst > kContradictionTestBursts) {
                endContradictionKind(1);
            }
        }
        if ((stepBlock.usefulnessKinds & kHeadKind) != 0 && activeBurst > kTestBursts)
            stepBlock.usefulnessKinds = static_cast<uint8_t>(stepBlock.usefulnessKinds & ~kHeadKind);
        if (stepBlock.usefulnessKinds != 0) return;
        stepBlock.usefulnessTest = Memory::UsefulnessTest::Done;
    }
    if (stepBlock.pendingWipeScopes.lookup(stepBlock.usefulnessScopeId) == 0)
        stepBlock.pendingWipeScopes.mint(stepBlock.usefulnessScopeId);
}

} // namespace gl
