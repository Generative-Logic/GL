/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "project_paths.hpp"
#include <string>
#include <vector>
#include <map>
#include <set>
#include <atomic>
#include <chrono>
#include <regex>
#include <cassert>
#include <tuple>
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <unordered_set>
#include <unordered_map>
#include <cstring>
#include <utility>
#include <variant>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include "parameters.hpp"
#include "memory_infra/str_ops.hpp"
#include <iostream>

// ============================================================================
// namespace ce — *create_expressions* helpers (formerly
// create_expressions_shim.hpp). The compiler-side counterpart to the
// Python create_expressions module.
//
// Hosts:
//   - the language-level configuration types `CoreExpressionConfig` and
//     `AnchorInfo`,
//   - `loadCoreExpressionMap` / `modifyCoreExpressionMap` — JSON config
//     loaders that produce the per-anchor `coreExpressionMap` consumed by
//     `Prover`,
//   - the parser surface (`getArgs`, `extractExpression`,
//     `extractExpressionFromNegation`, `cleanExpr`, `replaceKeysInString`,
//     `joinWithComma`, `orderByPattern`),
//   - the tree-shaped intermediate (`TreeNode1` + `nodeToStr` + `treeToExpr` +
//     `deleteTree`),
//   - the disintegration kernel (`disintegrateImplication`) and its companion
//     `createReshuffledMirrored`,
//   - utility analyzers (`KeyTrie`, `ArgumentAnalyzer`, `expressionIsSimple`,
//     `prioritizeAnchor`, `staysOutputVariable`, `extractDifference`).
//
// Almost everything is `inline` so the compiler can fold the small parser
// helpers into hot-path callers without out-of-line dispatch. The two
// non-inline declarations (`generateAllPermutations`, `generateBinarySequencesAsLists`)
// have bodies in compiler.cpp because they are larger and rarely inlined.
// ============================================================================

namespace ce {

/// @brief All unique permutations of the integers `0..n-1`, grouped by the
/// number of fixed points (zero-based).
///
/// @details
/// Bodies in compiler.cpp. The output is `std::map<int, std::vector<std::vector<int>>>`
/// where the integer key is the count of positions where `perm[i] == i`
/// (the number of fixed points) and the value is the list of all
/// permutations with that fixed-point count. Within each group permutations
/// are emitted in lexicographic order, so iteration is deterministic.
///
/// Used by the conjecturer when generating renamings of placeholder
/// variables and by the static request pipeline when enumerating
/// arg-permutations of a key.
///
/// @param n Length of the permutation. `n < 0` returns an empty map; `n == 0`
///          returns a map with the trivial empty permutation under key 0.
/// @return Map from fixed-point count to permutation list, lexicographically
///         ordered within each group.
/// @see [`generateBinarySequencesAsLists`](#generatebinarysequencesaslists) —
///      the binary-mask counterpart.
std::map<int, std::vector<std::vector<int>>> generateAllPermutations(int n);

/// @brief All `2^n` binary sequences of length `n`, encoded as
/// `std::vector<int>` of 0/1 bits, MSB first.
///
/// @details
/// Body in compiler.cpp. Pre-reserves `1 << n` rows; iterates `mask` from
/// 0 to `2^n - 1`; each row is the big-endian bit list of `mask`. Used as
/// a binary-mask generator inside `makeNormalizedKeysForAdmission` and the
/// static-pipeline subkey enumeration.
///
/// @param n Sequence length. `n < 0` returns an empty vector; `n == 0`
///          returns a vector with one empty inner vector (the unique
///          length-0 sequence).
/// @return Vector of `2^n` bit-pattern rows.
/// @pre  `n` should be non-negative and small; `n > 30` will overflow
///       memory long before the loop completes.
std::vector<std::vector<int>> generateBinarySequencesAsLists(int n);

using Mapping = std::map<int,int>;

inline const std::filesystem::path DEFINITIONS_FOLDER =
    gl::projectRoot() / "files" / "definitions";

/// @brief Per-core-expression configuration record loaded from the batch
/// config `gl::batchConfigPath(<Anchor>)` (default `files/runs/main/configs/Config<Anchor>.json`).
///
/// @details
/// One `CoreExpressionConfig` describes a single named expression in the
/// MPL — its arity, signature, definition body (inline pattern or path
/// to a file in `files/definitions/`), and the typing-set patterns
/// associated with each definition slot.
///
/// Fields:
/// - `arity`           — declared arity. The signature must declare exactly
///   this many positional placeholders.
/// - `definition`      — `variant<string, filesystem::path>`. A string is
///   treated as an inline pattern; a path is a relative reference into
///   `files/definitions/` whose contents are read at load time.
/// - `signature`       — the canonical string form, e.g. `(in[1,2])`.
///   Each numeric placeholder is one positional argument.
/// - `definitionSets`  — slot name → (typing-set pattern, mandatory flag).
///   Used by `addStatement` and the typing-set checks.
/// - `inputArgs`       — positional names of the operator's input
///   arguments.
/// - `outputArgs`      — positional names of the operator's output
///   arguments. Most operators have arity 0 or 1 outputs; multi-output
///   operators are not supported by the static pipeline (the
///   `single-output-arg` assert in `makeNormalizedKeysForAdmission`
///   guards this).
/// - `uniquelyDefinableArgs` — positional names of the arguments the
///   maintainer presumes uniquely determined once every other argument of
///   the definition is given (config field `uniquely_definable`, present in
///   every definition entry, possibly empty). A search hint only: the
///   induction usefulness test (`InductionUsefulness`) reads it inside its
///   own scope, `IntegrationProcessor::premiseVersionSettlesMarkedGoal`
///   skips an integration whose marked position it lists, and nothing
///   derives an equality from it.
/// - `symmetric` — whether a relation (exactly two input arguments, no
///   output) keeps its meaning when its two inputs are exchanged (config
///   field `symmetric`, present in every relation entry and in no other).
///   The strong-induction qualification reads it to compare a lemma's
///   premises with its two strong candidates exchanged
///   (D-595).
/// - `noInductionArgs` — positional names of the arguments at which GL never
///   inducts: a variable that occurs at one of them anywhere in a conjecture
///   is no induction variable, weak or strong (config field `no_induction`,
///   written only for an entry whose interface marks a slot
///   `"induction": false`; an absent field is the empty list,
///   D-795). The grid build reads it through
///   `ScopeTypeResolver::occursAtNoInductionSlot`.
/// - `fixedElementIndices` — zero-based positions of the definition's fixed
///   element parameters: slots typed `(1)` whose combinable flag is off, a
///   structure constant such as `power`'s `i0` and `i1`. Every rule binds
///   them to the anchor's own variables, so equivalence-class rewriting
///   never rewrites them (`EqualityPropagation::stageReadSpellings`,
///   D-774). Computed at load time for the
///   configured definitions; empty for compiled compacts.
/// - `inputIndices` / `outputIndices` / `uniquelyDefinableIndices` /
///   `noInductionIndices` — derived index arrays into the signature
///   placeholders. Computed once at load time so hot-path consumers can avoid
///   re-parsing.
/// - `typedThroughElements` — set on a compact with a formal that only `=`
///   reaches, so the typing rule of `=` leaves it unfixed (a generic
///   compact; `StructuralCompiler::extendCoreExpressionMap`, I-267). Its
///   configured `(1)` slot for that formal is the typing of the compact
///   alone; typed together with other leaves the compact is typed through
///   its elements (`ScopeTypeResolver::typesThroughElements`), so such an
///   argument takes the type its context gives it, while a fixed formal
///   types the same either way. False for every name of the batch
///   configuration.
/// - `incubatorEqualityHead` — controls whether incubator mode rewrites
///   positive single-output operator conclusions into equality heads and routes
///   contradiction seeding / back-reformulation through `=[...]` (loaded from
///   optional boolean `incubator_equality_head`, default `true`).
/// - `incubatorBackReformulation` — controls whether proved incubator
///   equality-head theorems (`anchor -> ... -> (op[..., x] -> [!]=[x, a])`)
///   are back-reformulated into direct `[!]op[..., a]` conclusions (loaded from
///   optional boolean `incubator_back_reformulation`, default `true`).
/// - `incubatorBroadcast` — controls whether incubator mode broadcasts proved
///   lemmas of this expression (and their `existenceNNN` reformulations) as
///   rules to other logic blocks (loaded from optional boolean
///   `incubator_broadcast`, default `true`).
/// - `incubatorNegatedHeadContradiction` — controls whether incubator mode
///   spawns a negated-head contradiction LB (`__contradiction__!head`) for
///   conjectures whose head predicate is this expression, independently of
///   batch-wide `try_contradiction_negated_head` (loaded from optional boolean
///   `incubator_negated_head_contradiction`, default `false`).
///
/// @see [`AnchorInfo`](#anchorinfo) — the per-anchor view derived from
///      the `Anchor<ID>` entry of a `CoreExpressionConfig` map.
/// @see `loadCoreExpressionMap`, `modifyCoreExpressionMap` — JSON loaders.
struct CoreExpressionConfig {
    int arity;
    std::variant<std::string, std::filesystem::path> definition; // inline pattern OR file path
    std::string signature;

    // Slot -> (pattern, mandatory)
    std::map<std::string, std::pair<std::string, bool>> definitionSets;

    // New fields to match Python's logic
    std::vector<std::string> inputArgs;
    std::vector<std::string> outputArgs;
    std::vector<std::string> uniquelyDefinableArgs;
    std::vector<std::string> noInductionArgs;
    bool symmetric;

    // Indices for logic replication (calculated from signature)
    std::vector<int> inputIndices;
    std::vector<int> outputIndices;
    std::vector<int> uniquelyDefinableIndices;
    std::vector<int> noInductionIndices;
    // Fixed element parameters, ascending (D-774).
    std::vector<int> fixedElementIndices;

    // A compact with a formal only `=` reaches: typed through its elements in context (I-267).
    bool typedThroughElements;

    /// @brief Rewrite positive operator conclusions into equality heads in incubator mode (default `true`).
    bool incubatorEqualityHead;

    /// @brief Back-reformulate proved incubator equality-head theorems into direct operator conclusions (default `true`).
    bool incubatorBackReformulation;

    /// @brief Broadcast proved lemmas of this expression as rules in incubator mode (default `true`).
    bool incubatorBroadcast;

    /// @brief Spawn a negated-head contradiction LB for conjectures with this head in incubator mode (default `false`).
    bool incubatorNegatedHeadContradiction;

    CoreExpressionConfig()
        : arity(0),
        definition(std::string()),
        signature(),
        definitionSets(),
        inputArgs(),
        outputArgs(),
        uniquelyDefinableArgs(),
        noInductionArgs(),
        symmetric(false),
        inputIndices(),
        outputIndices(),
        uniquelyDefinableIndices(),
        noInductionIndices(),
        fixedElementIndices(),
        typedThroughElements(false),
        incubatorEqualityHead(true),
        incubatorBackReformulation(true),
        incubatorBroadcast(true),
        incubatorNegatedHeadContradiction(false) {
    }

    CoreExpressionConfig(int arity_,
        const std::variant<std::string, std::filesystem::path>& definition_,
        const std::string& signature_)
        : arity(arity_),
        definition(definition_),
        signature(signature_),
        definitionSets(),
        inputArgs(),
        outputArgs(),
        uniquelyDefinableArgs(),
        noInductionArgs(),
        symmetric(false),
        inputIndices(),
        outputIndices(),
        uniquelyDefinableIndices(),
        noInductionIndices(),
        fixedElementIndices(),
        typedThroughElements(false),
        incubatorEqualityHead(true),
        incubatorBackReformulation(true),
        incubatorBroadcast(true),
        incubatorNegatedHeadContradiction(false) {
    }
};

/// @brief The core-expression map: `CoreExpressionConfig` keyed by core
///        expression name, with a transparent comparator.
///
/// @details
/// This is the storage type of `CompiledDefinitionRegistry` configuration storage (and
/// the conjecturer's `coreExprMap_`) — the config-loaded half of the
/// compiledMap / compiled-definition layer, which still allocates on the
/// heap. THE RULE: in the burst kernel the ONLY permitted heap is the
/// Rule-14 `hashburst_trace.txt` debug dump (off the compute path, not
/// silicon-mapped). This map is NOT that dump — it is an OPEN violation of
/// the static-memory rule, still to be statified, NOT a sanctioned heap
/// island and NOT a user-approved carve-out (`I-137`). The comparator is `std::less<>`
/// (transparent) rather than the default `std::less<std::string>` so that a
/// heterogeneous `find(std::string_view)` probe compiles without
/// materializing a `std::string` key — the zero-allocation read the
/// `Prover::coreConfig` accessor relies on.
///
/// **Byte-order contract.** `std::less<>` compares two stored `std::string`
/// keys via `std::string::operator<` — byte-lexicographic, the SAME strict
/// weak order the default `std::less<std::string>` produced. The tree shape,
/// insertion results, and every whole-map iteration order (`findAnchorKey`'s
/// sorted walk included) are byte-identical to the pre-switch map. A
/// heterogeneous probe compares a stored `std::string` against a
/// `std::string_view` via `std::string_view::operator<` — also
/// byte-lexicographic — so a span probe returns exactly the entry a
/// materialized-`std::string` probe returned. No mint, interner, or
/// serialization touches this map (config-load populated, never deloaded),
/// so the switch has zero observable surface beyond compile-time type
/// identity.
///
/// @invariant `I-137` — this map is an OPEN heap violation still to be
///            statified, not a sanctioned carve-out.
/// @see `Prover::coreConfig` — the reader accessor.
/// @see `gl::CompiledExpressionMap` — the sibling transparent map.
using CoreExpressionMap = std::map<std::string, CoreExpressionConfig, std::less<>>;


/// @brief Per-anchor summary derived from a `CoreExpressionConfig` map.
///
/// @details
/// `initAnchor("Peano")` constructs an `AnchorInfo` for `AnchorPeano` by
/// looking up its `CoreExpressionConfig` and projecting:
/// - `name`             — the full anchor key, e.g. `"AnchorPeano"`.
/// - `arity`            — the declared arity of the anchor.
/// - `exampleExpression` — a synthesized example, produced by
///   `makeAnchorSignature(name, arity)`, e.g. `"(AnchorPeano[1,2,3,4])"`.
/// - `definitionSets`   — slot name → typing-set pattern (the mandatory
///   flag from `CoreExpressionConfig::definitionSets` is dropped here
///   because the per-anchor consumers all treat the typing as
///   mandatory).
///
/// `AnchorInfo` is the structure handed to the compiler-side init pass
/// in `Prover`. It is built once per batch and never mutated
/// afterwards.
///
/// @see `initAnchor`, `findAnchorKey`, `makeAnchorSignature`.
struct AnchorInfo {
    /// @brief Fixed maximum byte length of an anchor name stored in `staticNameBuf`.
    static constexpr int32_t kMaxAnchorNameBytes = 128;

    std::string exampleExpression;
    int arity;
    std::map<std::string, std::string> definitionSets;
    std::string name;
    char staticNameBuf[kMaxAnchorNameBytes]{};
    int32_t staticNameLen = 0;

    /// @brief Copy `name` into the fixed inline buffer `staticNameBuf`.
    /// @details Must be called whenever `name` is assigned directly outside the
    ///          constructors so Phase 1/2/3 readers calling `nameSpan()` observe
    ///          the current anchor name with zero heap access. Asserts `name`
    ///          fits inside `kMaxAnchorNameBytes`.
    /// @return Nothing.
    void syncStatic() {
        assert(name.size() <= static_cast<std::size_t>(kMaxAnchorNameBytes)
            && "AnchorInfo::syncStatic: anchor name exceeds kMaxAnchorNameBytes");
        staticNameLen = static_cast<int32_t>(name.size());
        if (staticNameLen > 0) {
            std::memcpy(staticNameBuf, name.data(), static_cast<std::size_t>(staticNameLen));
        }
    }

    /// @brief Return a zero-heap span over the synced inline anchor name.
    /// @details Reads solely from `staticNameBuf` and `staticNameLen` without
    ///          touching the host `std::string name`. Asserts `staticNameLen`
    ///          lies within `[0, kMaxAnchorNameBytes]`.
    /// @return Non-owning span over the anchor name bytes.
    gl::StrSpan nameSpan() const {
        assert(staticNameLen >= 0 && staticNameLen <= kMaxAnchorNameBytes
            && "AnchorInfo::nameSpan: staticNameLen out of bounds");
        return staticNameLen == 0 ? gl::StrSpan() : gl::StrSpan(staticNameBuf, staticNameLen);
    }

    AnchorInfo()
        : exampleExpression(),
        arity(0),
        definitionSets(),
        name() {
        syncStatic();
    }

    AnchorInfo(const std::string& exampleExpression_,
        int arity_,
        const std::map<std::string, std::string>& definitionSets_,
        const std::string& name_)
        : exampleExpression(exampleExpression_),
        arity(arity_),
        definitionSets(definitionSets_),
        name(name_) {
        syncStatic();
    }
};

/// @brief Find the `Anchor<ID>` entry of a `coreExpressionMap`.
///
/// @details
/// Walks the map in `std::map` (sorted) order and returns the first key
/// whose prefix is `"Anchor"`. There is at most one anchor per
/// configuration; the assumption is enforced by the `Config<ID>.json`
/// schema (one `Anchor<ID>` block per file) but not asserted here.
///
/// @param coreExpressionMap Output of `loadCoreExpressionMap` /
///                          `modifyCoreExpressionMap`.
/// @return The full anchor key string (e.g. `"AnchorPeano"`), or empty
///         string if no key starts with `"Anchor"` (a missing anchor
///         tripping `initAnchor`'s assert).
/// @see `initAnchor` — primary consumer.
inline std::string
findAnchorKey(const ce::CoreExpressionMap& coreExpressionMap)
{
    for (const auto& kv : coreExpressionMap) {
        const std::string& k = kv.first;
        if (k.rfind("Anchor", 0) == 0) {
            return k;
        }
    }
    return "";
}

/// @brief Synthesize the canonical example expression for an anchor name.
///
/// @details
/// Produces `"(<name>[1,2,...,arity])"`. Used as the `exampleExpression`
/// slot of `AnchorInfo`. Throws `std::invalid_argument` if `arity < 0`.
///
/// @param name  Anchor name (e.g. `"AnchorPeano"`).
/// @param arity Declared arity. Must be non-negative.
/// @return Canonical signature string.
inline std::string makeAnchorSignature(const std::string& name, int arity)
{
    if (arity < 0) {
        throw std::invalid_argument("arity must be non-negative");
    }

    std::string sig;
    sig.reserve(1 + name.size() + 1 + arity * 2 + 2);

    sig.push_back('(');
    sig += name;
    sig.push_back('[');

    for (int i = 1; i <= arity; ++i) {
        if (i > 1) sig.push_back(',');
        sig += std::to_string(i);
    }

    sig += "])";
    return sig;
}


/// @brief Build an `AnchorInfo` for a named anchor inside a `coreExpressionMap`.
///
/// @details
/// Looks up `"Anchor" + anchorID` in `coreExpressionMap` and projects the
/// per-anchor view documented at `AnchorInfo`. Asserts via `assert(false ...)`
/// when the key is missing — a firing assert here means the JSON config
/// for the requested anchor is missing or has the wrong key shape.
///
/// @param coreExpressionMap Output of `loadCoreExpressionMap` /
///                          `modifyCoreExpressionMap`.
/// @param anchorID          Anchor short name without the `"Anchor"`
///                          prefix (e.g. `"Peano"`, `"Gauss"`).
/// @return Populated `AnchorInfo`. The `definitionSets` field carries
///         only the patterns; the mandatory flag is dropped.
/// @invariant [I-19](../../docs/agentic_swdd/30_invariants.md#i-19) — the missing-anchor
///            assert is intentional; a misnamed batch trips it loud.
inline AnchorInfo initAnchor(const ce::CoreExpressionMap& coreExpressionMap, const std::string& anchorID) {

    std::string key = "Anchor" + anchorID;

    if (coreExpressionMap.find(key) == coreExpressionMap.end()) {
        assert(false && "The requested Anchor ID was not found in the configuration.");
    }

    std::string exampleExpression;
    int arity = 0;
    std::map<std::string, std::string> definitionSetsStr;

    auto it = coreExpressionMap.find(key);
    if (it != coreExpressionMap.end()) {
        exampleExpression = makeAnchorSignature(key, it->second.arity);
        arity = it->second.arity;

        for (const auto& kv : it->second.definitionSets) {
            definitionSetsStr[kv.first] = kv.second.first;
        }
    }
    return AnchorInfo(exampleExpression, arity, definitionSetsStr, key);
}


/// @brief Resolve the operators a batch declares with a property to the
///        1-based positions of the anchor arguments they name.
///
/// @details
/// A batch config lists the operators it declares commutative
/// (`parameters.commutative_operators`, e.g. `+` and `*` for
/// `(AnchorFTA[N,i0,s,+,*,i1,i2,id])`) or cancellative
/// (`parameters.cancellative_operators`, e.g. `+`) by the anchor's own
/// argument names. Every theorem of the batch shares the anchor's
/// arguments, so an operator is identified by its anchor position,
/// independent of how a block or a rule spells it. The conjecturer
/// (`Conjecturer::resolveCommutativeOperators`) and the prover
/// (`ProverInitialization::initialize`) resolve every declaration through
/// this one function, so both read the same operators.
///
/// A declared name that is not an argument of the anchor, or a name declared
/// twice, asserts: the run compile rejects both, so either is a broken
/// config.
///
/// @param anchorArgs The anchor's argument names in interface order (the
///                   arguments of its `short_mpl`).
/// @param declared   The declared operator names.
/// @return The 1-based positions of the declared names in @p anchorArgs,
///         ascending; empty when nothing is declared.
/// @invariant Pure; the result has one position per declared name.
/// @see twoInputOperationSlot — the atoms such a position applies to.
inline std::vector<int16_t> resolveOperatorAnchorPositions(
        const std::vector<std::string>& anchorArgs,
        const std::vector<std::string>& declared) {
    std::vector<int16_t> positions;
    for (const std::string& name : declared) {
        const auto it = std::find(anchorArgs.begin(), anchorArgs.end(), name);
        assert(it != anchorArgs.end()
               && "resolveOperatorAnchorPositions: a declared operator is not an argument of the anchor");
        positions.push_back(static_cast<int16_t>(it - anchorArgs.begin() + 1));
    }
    std::sort(positions.begin(), positions.end());
    assert(std::adjacent_find(positions.begin(), positions.end()) == positions.end()
           && "resolveOperatorAnchorPositions: an operator is declared twice");
    return positions;
}


/// @brief The core whose two inputs a commutative law exchanges.
///
/// @details
/// The run compile states every commutative law over `in3` alone
/// (`python/commutative_laws.py::commutative_laws`; the compile asserts that a
/// batch declaring commutative operators uses `in3`), so a law covers atoms of
/// this core and of no other core of the same shape, such as
/// `residual[n,m,p,+]` (two inputs, the operation `+`, a uniquely definable
/// result). `commutativeLawText` writes the law over it, and the known witness
/// value check reads exchanged inputs only for atoms of it
/// (`AdmissionMemory::witnessValueKnownAtScope`).
inline constexpr char kCommutativeLawCore[] = "in3";


/// @brief The text of the commutative law of the operator at an anchor
///        position, as the run compile supplies it.
///
/// @details
/// The law states, under the anchor, that the two inputs of `in3`
/// (`kCommutativeLawCore`) over the operator may trade places:
/// `(>[1..n](Anchor[1..n])(>[a,b,c](in3[a,b,c,op])(in3[b,a,c,op])))`, with
/// the anchor's arguments numbered `1..n`, `a, b, c` the next three numbers,
/// as the conjecturer numbers a conjecture, and `op` the operator's anchor
/// position. The text is byte-identical to the row
/// `python/commutative_laws.py::commutative_laws` builds; the run compile
/// writes that row into the supplied conjectures of the first batch of the
/// run that declares the operator (D-735), so a batch recognizes a law it
/// was supplied by exact line comparison
/// (`commutativePositionsWithoutSuppliedLaw`).
///
/// @param anchor   The anchor's name (`AnchorInfo::name`, e.g. `AnchorFTA`).
/// @param arity    The anchor's argument count (positive).
/// @param position The operator's anchor position, 1-based, at most @p arity.
/// @return The law's text.
/// @invariant Pure. An empty anchor name, a non-positive arity or a position
///            outside `1..arity` asserts: declared positions come from
///            `resolveOperatorAnchorPositions`, which yields positions inside
///            the anchor.
/// @see kCommutativeLawCore, commutativePositionsWithoutSuppliedLaw,
///      resolveOperatorAnchorPositions.
inline std::string commutativeLawText(const std::string& anchor, int arity, int position) {
    assert(!anchor.empty() && arity > 0 && position >= 1 && position <= arity
           && "commutativeLawText: an anchor and an operator position inside its arity");
    std::string numbers;
    for (int i = 1; i <= arity; ++i) {
        if (i > 1) numbers.push_back(',');
        numbers += std::to_string(i);
    }
    const std::string a = std::to_string(arity + 1);
    const std::string b = std::to_string(arity + 2);
    const std::string c = std::to_string(arity + 3);
    const std::string op = std::to_string(position);
    const std::string core = kCommutativeLawCore;
    return "(>[" + numbers + "](" + anchor + "[" + numbers + "])(>[" + a + "," + b + "," + c
        + "](" + core + "[" + a + "," + b + "," + c + "," + op + "])(" + core + "[" + b + "," + a
        + "," + c + "," + op + "])))";
}


/// @brief The declared commutative operators whose law a batch was not
///        supplied.
///
/// @details
/// The run compile supplies each commutative law once per run, to the first
/// batch in run order that declares its operator (D-735); a later batch keeps
/// the declaration and holds the law as an earlier batch's theorem. A
/// declared position whose law (`commutativeLawText`) is not a line of the
/// batch's conjectures therefore names a law proved before the batch (I-369):
/// the law is a line of the shared `theorems.txt`, which the broadcast of the
/// proved theorems installs in every block, or the compressor removed it as
/// derivable from the kept theorems the broadcast installs. A law among the
/// conjectures is still to be proved by the batch itself. Lines are compared
/// exactly, as `commutative_laws.assert_laws_proved` compares them, so the
/// result rests on the text equality with the rows the run compile supplied;
/// the `[INIT] commutative laws in force` line of `Prover::analyzeExpressions`
/// is the only sign of a drift.
///
/// `Prover::analyzeExpressions` fills `ProverParameters::commutativeLawPositions`
/// from the result right after the broadcast.
///
/// @param anchor      The anchor's name (`AnchorInfo::name`).
/// @param arity       The anchor's argument count.
/// @param declared    The declared commutative anchor positions
///                    (`ProverParameters::commutativeAnchorPositions`),
///                    1-based, ascending.
/// @param declaredN   Their count; 0 when nothing is declared.
/// @param conjectures The batch's conjectures, one per element (the
///                    `theorems` argument of `Prover::analyzeExpressions`).
/// @return The declared positions whose law is not among @p conjectures,
///         ascending; empty when every declared law is supplied or nothing
///         is declared.
/// @invariant Pure; the result is a subsequence of @p declared. Declared
///            positions that do not ascend, or lie outside the anchor,
///            assert.
/// @see commutativeLawText, resolveOperatorAnchorPositions.
inline std::vector<int16_t> commutativePositionsWithoutSuppliedLaw(const std::string& anchor,
        int arity, const int16_t* declared, int32_t declaredN,
        const std::vector<std::string>& conjectures) {
    std::vector<int16_t> positions;
    for (int32_t i = 0; i < declaredN; ++i) {
        assert((i == 0 || declared[i - 1] < declared[i])
               && "commutativePositionsWithoutSuppliedLaw: declared positions ascend");
        const std::string law = commutativeLawText(anchor, arity, declared[i]);
        if (std::find(conjectures.begin(), conjectures.end(), law) == conjectures.end())
            positions.push_back(declared[i]);
    }
    return positions;
}


/// @brief The operation slot of an operator signature with two inputs and one
///        output — the shape whose inputs a commutative operator may exchange
///        and a cancellative operator determines.
///
/// @details
/// An operator atom such as `(in3[a,b,c,op])` states `a op b = c`: its
/// configuration marks two input slots and one output slot, and the one
/// remaining slot holds the operation, an anchor argument. Only this shape
/// can be commutative or cancellative: when the operation is declared
/// commutative (`resolveOperatorAnchorPositions`), the two inputs may trade
/// places; when it is declared cancellative, the output and one input
/// determine the other input. Any other shape (one input, two or more
/// remaining slots, no remaining slot) has no operation slot; that is a
/// defined answer, not a failure.
///
/// Shared by the conjecturer's open-argument check and fold
/// (`Conjecturer::openPremiseArgumentQualifies`,
/// `Conjecturer::equivalenceKey`), the prover's commutative demand twin
/// (`gl::commutedDemandAtomScratch`) and its known witness value check
/// (`AdmissionMemory::witnessValueKnownAtScope`).
///
/// @tparam Index   The index element type of the caller's configuration
///                 (`int` or `int16_t`).
/// @param arity    The operator's argument count.
/// @param inputs   The input slot indices (0-based).
/// @param inputN   Their count.
/// @param outputs  The output slot indices (0-based).
/// @param outputN  Their count.
/// @param operationSlot Receives the operation slot when the shape matches;
///                 untouched otherwise.
/// @return `true` iff the signature has exactly two inputs, one output and
///         exactly one further slot.
/// @invariant Pure. Every index lies inside the arity and no input is an
///            output (asserted: a broken configuration).
/// @see resolveOperatorAnchorPositions.
template <typename Index>
inline bool twoInputOperationSlot(int arity, const Index* inputs, int inputN,
                                  const Index* outputs, int outputN, int& operationSlot) {
    for (int k = 0; k < inputN; ++k)
        assert(inputs[k] >= 0 && inputs[k] < arity && "twoInputOperationSlot: input slot outside the arity");
    for (int k = 0; k < outputN; ++k)
        assert(outputs[k] >= 0 && outputs[k] < arity && "twoInputOperationSlot: output slot outside the arity");
    if (inputN != 2 || outputN != 1) return false;
    assert(inputs[0] != inputs[1] && inputs[0] != outputs[0] && inputs[1] != outputs[0]
           && "twoInputOperationSlot: a slot is both input and output");
    int found = -1;
    for (int slot = 0; slot < arity; ++slot) {
        if (slot == inputs[0] || slot == inputs[1] || slot == outputs[0]) continue;
        if (found >= 0) return false;
        found = slot;
    }
    if (found < 0) return false;
    operationSlot = found;
    return true;
}


/// @brief Binary-tree intermediate used by the parser to represent an MPL
/// expression as an explicit tree before flattening back to the canonical
/// string form.
///
/// @details
/// Each node carries a `value` (the expression name or operator), pointers
/// to `left` / `right` children (null for leaves), and a set of bound
/// argument names propagated upward. Used by `readTreeFromFile`,
/// `nodeToStr`, `treeToExpr`, `disintegrateImplication`, and the
/// `ArgumentAnalyzer` parser.
///
/// Lifetime is owned by the constructing function. The companion
/// `deleteTree(node)` function recursively frees a tree built with
/// raw `new`.
///
/// @see `readTreeFromFile`, `nodeToStr`, `treeToExpr`, `deleteTree`.
struct TreeNode1 {
    std::string value;
    TreeNode1* left;
    TreeNode1* right;
    std::set<std::string> arguments;

    TreeNode1()
        : value(),
        left(NULL),
        right(NULL),
        arguments() {
    }

    TreeNode1(const std::string& value_, int numberLeafs_)
        : value(value_),
        left(NULL),
        right(NULL),
        arguments() {
    }
};


/// @brief Whether a line is the interface line of definition `name`.
///
/// @details
/// Every MPL definition file starts with its interface, written as in the
/// paper: `(NaturalNumbers[N,i0,s,+,*]) :=`. The line names the definition
/// and its parameters in slot order; the body on the following lines uses
/// those names. Whitespace inside the line is ignored. The parameter list may
/// contain no bracket or parenthesis. The Python twin is
/// `configuration_reader.split_mpl_definition`.
///
/// @param line The candidate line, without its line break.
/// @param name The definition name the line must declare.
/// @return True when the line is `(name[parameters]) :=`.
inline bool isMplInterfaceLine(const std::string& line, const std::string& name) {
    std::string compact;
    compact.reserve(line.size());
    for (char c : line) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') compact.push_back(c);
    }
    const std::string prefix = "(" + name + "[";
    const std::string suffix = "]):=";
    if (compact.size() < prefix.size() + suffix.size()) return false;
    if (compact.compare(0, prefix.size(), prefix) != 0) return false;
    if (compact.compare(compact.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
    const std::string parameters =
        compact.substr(prefix.size(), compact.size() - prefix.size() - suffix.size());
    return parameters.find_first_of("[]()") == std::string::npos;
}

/// @brief Split the interface line off the text of an MPL definition file.
///
/// @details
/// The definition compiler consumes only the body; the interface line is the
/// file's own declaration of its name and parameters, which the batch config
/// repeats as `short_mpl`. A file without its interface line, or one whose line
/// names another definition, is a broken definition library and asserts.
///
/// @param text The complete file content.
/// @param name The definition name the file must declare (its file stem).
/// @return The text after the interface line, unchanged.
inline std::string stripMplInterfaceLine(const std::string& text, const std::string& name) {
    const std::size_t lineEnd = text.find('\n');
    assert(lineEnd != std::string::npos
           && "an MPL definition file starts with its interface line, then the body");
    assert(isMplInterfaceLine(text.substr(0, lineEnd), name)
           && "an MPL definition file starts with its interface line (name[parameters]) :=");
    return text.substr(lineEnd + 1);
}

/// @brief Read an MPL definition file and return its body without whitespace.
///
/// @details
/// The file must exist (callers resolve the path first). The interface line
/// is removed by `stripMplInterfaceLine` with the file stem as the expected
/// name; every line break, space and tab of the body is deleted, so the result
/// is one compact MPL expression.
///
/// @param p Path of the `.mpl` file.
/// @return The compact definition body.
inline std::string readTreeFromFile(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::in | std::ios::binary);
    assert(in && "readTreeFromFile: the definition file must open");
    std::string content;
    in.seekg(0, std::ios::end);
    std::streampos len = in.tellg();
    in.seekg(0, std::ios::beg);
    content.resize(static_cast<std::size_t>(len));
    if (len > 0) {
        in.read(&content[0], len);
    }
    const std::string body = stripMplInterfaceLine(content, p.stem().string());

    std::string stripped;
    stripped.reserve(body.size());
    for (std::size_t i = 0; i < body.size(); ++i) {
        char c = body[i];
        if (c != '\n' && c != ' ' && c != '\t' && c != '\r') {
            stripped.push_back(c);
        }
    }
    return stripped;
}

/// @brief The MPL folder a batch config names: where the batch's definition
/// files (`full_mpl`) are read.
///
/// @details
/// The run configurator writes the run's MPL folder into every batch config
/// it compiles, as `definitions_dir`: a path relative to the project root,
/// or an absolute path for a folder outside the project. A config without
/// the key (a hand-written test config) reads the project's own folder
/// `<root>/files/definitions`. The compiler's config loader
/// (`modifyCoreExpressionMap`) and the conjecturer
/// (`Conjecturer::loadConfiguration`) both resolve `full_mpl` file names in
/// this folder, so one batch never mixes definitions of two folders.
///
/// @param config The parsed batch config.
/// @param root The project root a relative folder is resolved against.
/// @return The absolute MPL folder.
/// @invariant A folder the config names is a string naming an existing directory.
/// @see DEFINITIONS_FOLDER
inline std::filesystem::path definitionsFolderOf(const nlohmann::json& config,
                                                 const std::filesystem::path& root)
{
    if (!config.contains("definitions_dir")) {
        return root / "files" / "definitions";
    }
    assert(config["definitions_dir"].is_string() && "definitions_dir names a folder");
    const std::filesystem::path named(config["definitions_dir"].get<std::string>());
    const std::filesystem::path folder = named.is_absolute() ? named : root / named;
    assert(std::filesystem::is_directory(folder) && "the batch config's MPL folder exists");
    return folder;
}

// Forward declaration required for modifyCoreExpressionMap logic
inline std::vector<std::string> getArgs(const std::string& expr);


inline CoreExpressionMap
modifyCoreExpressionMap(const std::filesystem::path& configPath)
{
    using json = nlohmann::json;

    auto strip_ws = [](const std::string& s) -> std::string {
        std::string out; out.reserve(s.size());
        for (char c : s) {
            if (c != '\n' && c != ' ' && c != '\t' && c != '\r') out.push_back(c);
        }
        return out;
        };

    std::ifstream in(configPath);
    if (!in) {
        return {};
    }
    json j;
    in >> j;

    CoreExpressionMap resolved;
    const std::filesystem::path cfgDir = configPath.parent_path();
    const std::filesystem::path definitionsFolder = definitionsFolderOf(j, gl::projectRoot());

    for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string name = it.key();
        const json& spec = it.value();

        if (!spec.is_object()) continue;
        if (!spec.contains("arity")) continue;

        const int arity = spec.value("arity", 0);

        std::string definition_text;
        std::string full_mpl_raw = spec.value("full_mpl", std::string{});
        const bool looks_like_file =
            (!full_mpl_raw.empty()) &&
            (full_mpl_raw.size() >= 4 &&
                full_mpl_raw.rfind(".mpl") == full_mpl_raw.size() - 4 ||
                full_mpl_raw.find('/') != std::string::npos ||
                full_mpl_raw.find('\\') != std::string::npos);

        if (looks_like_file) {
            std::filesystem::path p(full_mpl_raw);

            std::vector<std::filesystem::path> candidates;
            if (p.is_absolute()) {
                candidates.push_back(p);
            }
            else {
                candidates.push_back(definitionsFolder / p.filename());
                candidates.push_back(cfgDir / p);
                candidates.push_back(cfgDir / p.filename());
            }

            bool loaded = false;
            std::error_code ec;
            for (const auto& cand : candidates) {
                if (std::filesystem::is_regular_file(cand, ec) && !ec) {
                    definition_text = readTreeFromFile(cand);
                    loaded = true;
                    break;
                }
            }
            if (!loaded) {
                definition_text = strip_ws(full_mpl_raw);
            }
        }
        else {
            definition_text = strip_ws(full_mpl_raw);
        }

        std::string signature;
        if (spec.contains("short_mpl") && spec["short_mpl"].is_string()) {
            signature = strip_ws(spec["short_mpl"].get<std::string>());
        }
        else {
            signature.reserve(name.size() + static_cast<std::size_t>(3 * std::max(arity, 1)));
            signature += "("; signature += name; signature += "[";
            if (arity > 0) {
                for (int i = 1; i <= arity; ++i) {
                    if (i > 1) signature += ",";
                    signature += std::to_string(i);
                }
            }
            signature += "])";
        }

        CoreExpressionConfig cfg(
            arity,
            std::variant<std::string, std::filesystem::path>(definition_text),
            signature
        );

        if (spec.contains("definition_sets") && spec["definition_sets"].is_object()) {
            const json& ds = spec["definition_sets"];
            for (auto sit = ds.begin(); sit != ds.end(); ++sit) {
                const std::string slot = sit.key();
                const json& node = sit.value();

                std::string pattern;
                bool mandatory = false;

                if (node.is_array()) {
                    if (!node.empty() && node[0].is_string()) {
                        pattern = strip_ws(node[0].get<std::string>());
                    }
                    if (node.size() >= 2) {
                        if (node[1].is_boolean()) {
                            mandatory = node[1].get<bool>();
                        }
                        else if (node[1].is_string()) {
                            const std::string s = node[1].get<std::string>();
                            mandatory = (s == "true" || s == "True" || s == "1");
                        }
                        else if (node[1].is_number_integer()) {
                            mandatory = (node[1].get<int>() != 0);
                        }
                    }
                }
                else if (node.is_object()) {
                    if (node.contains("pattern") && node["pattern"].is_string())
                        pattern = strip_ws(node["pattern"].get<std::string>());
                    if (node.contains("mandatory")) {
                        if (node["mandatory"].is_boolean())
                            mandatory = node["mandatory"].get<bool>();
                        else if (node["mandatory"].is_string()) {
                            const std::string s = node["mandatory"].get<std::string>();
                            mandatory = (s == "true" || s == "True" || s == "1");
                        }
                        else if (node["mandatory"].is_number_integer()) {
                            mandatory = (node["mandatory"].get<int>() != 0);
                        }
                    }
                }
                else if (node.is_string()) {
                    pattern = strip_ws(node.get<std::string>());
                }

                if (!pattern.empty()) {
                    cfg.definitionSets[slot] = std::make_pair(pattern, mandatory);
                }
            }
        }

        if (spec.contains("input_args") && spec["input_args"].is_array()) {
            cfg.inputArgs = spec["input_args"].get<std::vector<std::string>>();
        }
        if (spec.contains("output_args") && spec["output_args"].is_array()) {
            cfg.outputArgs = spec["output_args"].get<std::vector<std::string>>();
        }
        // Every definition entry states its uniquely definable arguments,
        // an empty list included: the hint has no default.
        assert(spec.contains("uniquely_definable") && spec["uniquely_definable"].is_array()
            && "modifyCoreExpressionMap: a definition entry lacks its uniquely_definable list");
        cfg.uniquelyDefinableArgs = spec["uniquely_definable"].get<std::vector<std::string>>();
        // The slots the interface marks as never inducted on
        // (D-795): the compile writes the
        // list only for an entry with a marked slot, so an absent field is the
        // empty list and a written one names at least one slot.
        if (spec.contains("no_induction")) {
            assert(spec["no_induction"].is_array() && !spec["no_induction"].empty()
                && "modifyCoreExpressionMap: no_induction is a non-empty list of slot names");
            cfg.noInductionArgs = spec["no_induction"].get<std::vector<std::string>>();
        }
        // A relation (two inputs, no output) states whether exchanging its
        // inputs keeps its meaning; no other entry carries the flag
        // (D-595).
        const bool relation = cfg.inputArgs.size() == 2 && cfg.outputArgs.empty();
        assert(spec.contains("symmetric") == relation
            && "modifyCoreExpressionMap: exactly the relations (two inputs, no output) state symmetric");
        if (relation) {
            assert(spec["symmetric"].is_boolean() && "modifyCoreExpressionMap: symmetric is a boolean");
            cfg.symmetric = spec["symmetric"].get<bool>();
        }
        if (spec.contains("incubator_equality_head")) {
            assert(spec["incubator_equality_head"].is_boolean()
                && "modifyCoreExpressionMap: incubator_equality_head must be boolean");
            cfg.incubatorEqualityHead = spec["incubator_equality_head"].get<bool>();
        }
        if (spec.contains("incubator_back_reformulation")) {
            assert(spec["incubator_back_reformulation"].is_boolean()
                && "modifyCoreExpressionMap: incubator_back_reformulation must be boolean");
            cfg.incubatorBackReformulation = spec["incubator_back_reformulation"].get<bool>();
        }
        if (spec.contains("incubator_broadcast")) {
            assert(spec["incubator_broadcast"].is_boolean()
                && "modifyCoreExpressionMap: incubator_broadcast must be boolean");
            cfg.incubatorBroadcast = spec["incubator_broadcast"].get<bool>();
        }
        if (spec.contains("incubator_negated_head_contradiction")) {
            assert(spec["incubator_negated_head_contradiction"].is_boolean()
                && "modifyCoreExpressionMap: incubator_negated_head_contradiction must be boolean");
            cfg.incubatorNegatedHeadContradiction = spec["incubator_negated_head_contradiction"].get<bool>();
        }

        std::vector<std::string> signatureParams = getArgs(cfg.signature);

        for (const auto& argName : cfg.inputArgs) {
            auto it = std::find(signatureParams.begin(), signatureParams.end(), argName);
            if (it != signatureParams.end()) {
                cfg.inputIndices.push_back(static_cast<int>(std::distance(signatureParams.begin(), it)));
            }
        }

        for (const auto& argName : cfg.outputArgs) {
            auto it = std::find(signatureParams.begin(), signatureParams.end(), argName);
            if (it != signatureParams.end()) {
                cfg.outputIndices.push_back(static_cast<int>(std::distance(signatureParams.begin(), it)));
            }
        }

        for (const auto& argName : cfg.uniquelyDefinableArgs) {
            auto it = std::find(signatureParams.begin(), signatureParams.end(), argName);
            assert(it != signatureParams.end()
                && "modifyCoreExpressionMap: uniquely_definable names an argument outside the signature");
            cfg.uniquelyDefinableIndices.push_back(static_cast<int>(std::distance(signatureParams.begin(), it)));
        }

        for (const auto& argName : cfg.noInductionArgs) {
            auto it = std::find(signatureParams.begin(), signatureParams.end(), argName);
            assert(it != signatureParams.end()
                && "modifyCoreExpressionMap: no_induction names an argument outside the signature");
            cfg.noInductionIndices.push_back(static_cast<int>(std::distance(signatureParams.begin(), it)));
        }

        // Fixed element parameters: element-typed slots whose combinable
        // flag is off (D-774). The map iterates the
        // slot names as strings, so the positions are sorted afterwards.
        for (const auto& [slot, set] : cfg.definitionSets) {
            if (set.first != "(1)" || set.second) continue;
            const int index = std::stoi(slot) - 1;
            assert(index >= 0 && index < cfg.arity
                && "modifyCoreExpressionMap: a fixed element parameter lies outside the signature");
            cfg.fixedElementIndices.push_back(index);
        }
        std::sort(cfg.fixedElementIndices.begin(), cfg.fixedElementIndices.end());

        resolved.emplace(name, std::move(cfg));
    }

    return resolved;
}


inline CoreExpressionMap
modifyCoreExpressionMap(std::string anchorID)
{
    const auto configPath = gl::batchConfigPath(anchorID);

    return modifyCoreExpressionMap(configPath);
}


/// @brief Split the comma-separated argument list of a flat MPL expression.
///
/// @details
/// Operates on flat canonical MPL form: `(<name>[arg1,arg2,...,argN])` where
/// each `argI` is itself a *flat* identifier (no inner brackets). Implementation:
/// finds the **first** `[` and the **first** `]` after it, takes the substring
/// between them, and splits on every `,` it sees.
///
/// **Important.** This is *not* a bracket-balanced parse. If a nested expression
/// containing its own `[` / `]` / `,` appears as one of the args (e.g.
/// `(p[(q[a,b]),c])`), `getArgs` will mis-parse:
///
/// - `find(']', start)` returns the **inner** `]` of `(q[a,b])`, so the
///   captured substring is `(q[a,b` (truncated).
/// - The inner `,` between `a` and `b` is then treated as an outer-arg
///   separator, yielding `{"(q[a", "b"}`.
///
/// Callers therefore must only pass flat expressions. The static request
/// pipeline and most prover hot paths satisfy this naturally because they
/// pre-disintegrate compound forms into atomic predicates before reaching
/// `getArgs`. For the few callers that need a balanced parse, the canonical
/// path goes through `parseExpr` (a real recursive descent) instead.
///
/// @param expr Flat canonical MPL expression text.
/// @return Vector of argument strings in source order, possibly empty if
///         the expression has no `[...]` block.
/// @pre  `expr` is flat MPL (no nested `(`/`)`/`[`/`]` inside the args).
/// @warning Nested-expression input is silently mis-parsed; see details above.
inline std::vector<std::string> getArgs(const std::string& expr) {
    std::vector<std::string> out;

    std::size_t start = expr.find('[', 0);
    if (start == std::string::npos) {
        return out;
    }
    std::size_t end = expr.find(']', start);
    if (end == std::string::npos) {
        return out;
    }

    std::size_t begin = start + 1;
    std::size_t len = end > begin ? (end - begin) : 0;
    std::string subExpr = expr.substr(begin, len);

    if (subExpr.empty()) {
        return out;
    }

    std::size_t pos = 0;
    while (pos <= subExpr.size()) {
        std::size_t comma = subExpr.find(',', pos);
        if (comma == std::string::npos) {
            out.push_back(subExpr.substr(pos));
            break;
        }
        out.push_back(subExpr.substr(pos, comma - pos));
        pos = comma + 1;
    }
    return out;
}

/// @brief Extract the *core expression name* from a canonical MPL expression.
///
/// @details
/// Strips the leading `(` and reads the name up to the first `[`. For
/// `(=[a,b])` returns `"="`; for `(in2[x,y,z])` returns `"in2"`; for
/// `(AnchorPeano[N,...])` returns `"AnchorPeano"`. Companion functions
/// `gl::extractExpressionUniversalSpan` (the span twin handling both negated
/// and non-negated forms) and `extractExpressionFromNegation` (specifically
/// for `!(<...>)` shape) cover the negation cases.
///
/// @param s Canonical MPL expression text. Must NOT be a negated form;
///          for that use `gl::extractExpressionUniversalSpan` or
///          `extractExpressionFromNegation`.
/// @return Expression name (no enclosing parens or brackets).
inline std::string extractExpression(const std::string& s) {
    std::size_t index = s.find('[');
    if (index != std::string::npos) {
        if (!s.empty() && s[0] == '(') {
            return s.substr(1, index - 1);
        }
        else if (s.size() >= 2 && s[0] == '!' && s[1] == '(') {
            // Negated expression: !(name[args]) -> name
            return s.substr(2, index - 2);
        }
        else {
            return s.substr(0, index);
        }
    }
    return std::string();
}


/// @brief Extract the core expression name from a `!(p[...])` form.
///
/// @details
/// Specialized for the negated shape: skips the leading `!(` and reads
/// the name up to the first `[`. For `!(=[a,b])` returns `"="`; for
/// `!(in[x,y])` returns `"in"`. Companion to `extractExpression`.
///
/// @param s Canonical negated MPL expression. Must start with `!(`.
/// @return Core expression name (no negation prefix, no parens, no
///         brackets).
inline std::string extractExpressionFromNegation(const std::string& s) {
    std::size_t startIndex = s.find("!(");
    std::size_t endIndex = s.find('[');
    if (startIndex != std::string::npos && endIndex != std::string::npos && startIndex < endIndex) {
        return s.substr(startIndex + 2, endIndex - (startIndex + 2));
    }
    return std::string();
}

TreeNode1* parseExpr(const std::string& treeStrIn);

inline void nodeToStr(const TreeNode1* node, std::string& out) {
    if (node == NULL) {
        return;
    }

    const std::string& v = node->value;

    if (!v.empty() && v[0] == '>') {
        out += "(";
        out += v;
    }
    else if (v == "&") {
        out += "(&";
    }
    else if (v.size() >= 2 && v[0] == '!' && v[1] == '>') {
        out += "!(";
        out += v.substr(1);
    }
    else if (v == "!&") {
        out += "!(&";
    }
    else if (!v.empty() && v[0] == '!') {
        out += "!(";
        if (v.size() >= 3) {
            out += v.substr(2, v.size() - 3);
        }
    }
    else {
        out += "(";
        out += v;
    }

    if (node->left != NULL) {
        nodeToStr(node->left, out);
    }
    if (node->right != NULL) {
        nodeToStr(node->right, out);
    }
    out.push_back(')');
}

inline std::string treeToExpr(const TreeNode1* root) {
    std::string localExpr;
    nodeToStr(root, localExpr);
    return localExpr;
}

inline std::string joinWithComma(const std::vector<std::string>& v) {
    std::string out;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += v[i];
    }
    return out;
}


/// @brief Trie data structure used by `replaceKeysInString` for greedy
/// longest-match key replacement.
///
/// @details
/// Nodes carry transition arrays + an optional terminal index that
/// identifies the matched key in the original key-list order. `build`
/// constructs the trie from a vector of keys; `matchFirst` returns the
/// longest matching key starting at `pos` in `text` (or `false` if
/// none).
///
/// Tries are cached process-wide by `getCompiledMatcher` keyed on
/// `makeCacheKey`'s joined sorted-key string, so repeated invocations
/// with the same key set don't re-pay the construction cost.
///
/// @see `replaceKeysInString` — primary consumer.
struct KeyTrie {
    struct Node {
        std::map<char, int> next;
        int terminalIndex;
        Node() : next(), terminalIndex(-1) {}
    };
    std::vector<Node> nodes;
    std::vector<std::string> orderedKeys;

    KeyTrie() : nodes(1), orderedKeys() {}

    void build(const std::vector<std::string>& keys) {
        orderedKeys = keys;
        for (std::size_t k = 0; k < keys.size(); ++k) {
            const std::string& s = keys[k];
            int cur = 0;
            for (std::size_t i = 0; i < s.size(); ++i) {
                const char ch = s[i];
                std::map<char, int>::iterator it = nodes[cur].next.find(ch);
                if (it == nodes[cur].next.end()) {
                    nodes[cur].next.insert(std::make_pair(ch, static_cast<int>(nodes.size())));
                    nodes.push_back(Node());
                    cur = static_cast<int>(nodes.size() - 1);
                }
                else {
                    cur = it->second;
                }
            }
            if (nodes[cur].terminalIndex == -1) nodes[cur].terminalIndex = static_cast<int>(k);
        }
    }

    bool matchFirst(const std::string& text, std::size_t pos, int& keyIndex,
        std::size_t& matchLen) const {
        int cur = 0;
        keyIndex = -1;
        matchLen = 0;

        int bestIndex = -1;
        std::size_t bestLen = 0;

        for (std::size_t i = pos; i < text.size(); ++i) {
            std::map<char, int>::const_iterator it = nodes[cur].next.find(text[i]);
            if (it == nodes[cur].next.end()) break;
            cur = it->second;

            if (nodes[cur].terminalIndex != -1) {
                bestIndex = nodes[cur].terminalIndex;
                bestLen = i - pos + 1;
            }
        }

        if (bestIndex != -1) {
            keyIndex = bestIndex;
            matchLen = bestLen;
            return true;
        }
        return false;
    }

};

inline std::string makeCacheKey(const std::vector<std::string>& keys) {
    std::string key;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        key += keys[i];
        key.push_back('\x1F');
    }
    return key;
}

inline const KeyTrie& getCompiledMatcher(const std::vector<std::string>& sortedKeys) {
    thread_local std::unordered_map<std::string, KeyTrie> cache;
    const std::string cacheKey = makeCacheKey(sortedKeys);
    auto it = cache.find(cacheKey);
    if (it != cache.end()) return it->second;
    KeyTrie trie; trie.build(sortedKeys);
    return cache.emplace(cacheKey, std::move(trie)).first->second;
}


/// @brief Multi-key substring replacement using a precomputed `KeyTrie`.
///
/// @details
/// Replaces every occurrence of any key from the substitution map with
/// its mapped value, scanning left-to-right and using `KeyTrie::matchFirst`
/// for greedy longest-match dispatch. Cached `KeyTrie`s are kept in a
/// process-wide map keyed on the joined sorted-key string
/// (`makeCacheKey`), so repeated invocations with the same key set
/// re-use the same trie — important on the static-pipeline path where
/// per-LB caches must compile predictably.
///
/// @param bigString       Source text.
/// @param replacementMap  Map from search key to replacement.
/// @return New string with replacements applied.
/// @see [`KeyTrie`](#keytrie), `makeCacheKey`, `getCompiledMatcher`.
inline std::string replaceKeysInString(const std::string& bigString,
    const std::map<std::string, std::string>& replacementMap) {
    if (replacementMap.empty()) return bigString;

    std::vector<std::string> keys;
    keys.reserve(replacementMap.size());
    for (std::map<std::string, std::string>::const_iterator it = replacementMap.begin();
        it != replacementMap.end(); ++it) {
        keys.push_back(it->first);
    }
    std::sort(keys.begin(), keys.end());

    const KeyTrie& matcher = getCompiledMatcher(keys);

    std::string out;
    out.reserve(bigString.size());
    const std::size_t n = bigString.size();
    std::size_t i = 0;

    while (i < n) {
        const char prev = (i == 0) ? '\0' : bigString[i - 1];
        if (prev == '[' || prev == ',') {
            int keyIndex = -1;
            std::size_t mlen = 0;
            if (matcher.matchFirst(bigString, i, keyIndex, mlen)) {
                const std::size_t nextPos = i + mlen;
                if (nextPos < n) {
                    const char nextc = bigString[nextPos];
                    if (nextc == ']' || nextc == ',') {
                        const std::string& key = matcher.orderedKeys[static_cast<std::size_t>(keyIndex)];
                        std::map<std::string, std::string>::const_iterator rit = replacementMap.find(key);
                        const std::string& repl = (rit != replacementMap.end()) ? rit->second : key;
                        out += repl;
                        i = nextPos;
                        continue;
                    }
                }
            }
        }
        out.push_back(bigString[i]);
        ++i;
    }

    return out;
}

/// @brief Strip non-canonical artifacts (whitespace, surplus parens) from
/// an MPL expression text.
///
/// @details
/// Defensive normalizer for cases where an upstream produced a
/// non-canonical form. Canonical MPL never has whitespace; this function
/// removes any space / tab / newline that might have leaked in, plus any
/// extraneous outer wrapping. Used by the compressor and a few
/// external-theorem ingest paths.
///
/// @param expr Possibly-non-canonical expression text.
/// @return Canonical form.
inline std::string cleanExpr(const std::string& expr) {
    std::string out;
    out.reserve(expr.size());
    std::size_t i = 0, n = expr.size();
    while (i < n) {
        std::size_t start = expr.find(">[", i);
        if (start == std::string::npos) {
            out.append(expr, i, n - i);
            break;
        }
        out.append(expr, i, start - i);
        std::size_t close = expr.find(']', start + 2);
        if (close == std::string::npos) {
            out.append(expr, start, n - start);
            break;
        }
        std::size_t innerOpen = expr.find('[', start + 2);
        if (innerOpen != std::string::npos && innerOpen < close) {
            out.append(expr, start, (start + 2) - start);
            i = start + 2;
            continue;
        }
        out += ">[]";
        i = close + 1;
    }
    return out;
}

inline std::vector<std::string> orderByPattern(const std::string& inputStr,
    const std::set<std::string>& argSet) {
    std::vector<std::string> result;
    if (argSet.empty()) return result;

    const std::string cleaned = cleanExpr(inputStr);

    std::map<char, std::vector<std::string> > buckets;
    for (std::set<std::string>::const_iterator it = argSet.begin(); it != argSet.end(); ++it) {
        if (!it->empty()) {
            buckets[(*it)[0]].push_back(*it);
        }
    }
    for (std::map<char, std::vector<std::string> >::iterator bit = buckets.begin(); bit != buckets.end(); ++bit) {
        std::vector<std::string>& v = bit->second;
        std::sort(v.begin(), v.end(), [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            return a < b;
            });
    }

    std::map<std::string, std::size_t> firstOccurrence;
    const std::size_t n = cleaned.size();
    for (std::size_t i = 0; i < n; ++i) {
        const char prev = (i == 0) ? '\0' : cleaned[i - 1];
        if (prev != '[' && prev != ',') continue;

        std::map<char, std::vector<std::string> >::const_iterator bit = buckets.find(cleaned[i]);
        if (bit == buckets.end()) continue;

        const std::vector<std::string>& candidates = bit->second;
        for (std::size_t k = 0; k < candidates.size(); ++k) {
            const std::string& key = candidates[k];
            const std::size_t len = key.size();
            if (i + len > n) continue;
            if (cleaned.compare(i, len, key) != 0) continue;
            const std::size_t nextPos = i + len;
            if (nextPos < n) {
                const char nextc = cleaned[nextPos];
                if (nextc == ']' || nextc == ',') {
                    if (firstOccurrence.find(key) == firstOccurrence.end()) {
                        firstOccurrence.insert(std::make_pair(key, i));
                        if (firstOccurrence.size() == argSet.size()) break;
                    }
                }
            }
        }
        if (firstOccurrence.size() == argSet.size()) break;
    }

    std::vector<std::pair<std::string, std::size_t> > found(firstOccurrence.begin(), firstOccurrence.end());
    std::sort(found.begin(), found.end(),
        [](const std::pair<std::string, std::size_t>& a, const std::pair<std::string, std::size_t>& b) {
            return a.second < b.second;
        });
    result.reserve(found.size());
    for (std::size_t i = 0; i < found.size(); ++i) {
        result.push_back(found[i].first);
    }
    return result;
}

inline void deleteTree(TreeNode1* n) {
    if (n == NULL) return;
    deleteTree(n->left);
    deleteTree(n->right);
    delete n;
}

// Temporary profiling globals (session_24042026 int-story campaign).
// Summed over all callers from compiler.hpp::disintegrateImplication.
// Toggle GL_DISINT_PROFILE to 1 to re-enable the atomic bookkeeping
// (has measurable 32-thread contention overhead — keep off in release).
#ifndef GL_DISINT_PROFILE
#define GL_DISINT_PROFILE 0
#endif
inline std::atomic<uint64_t> g_disintCalls{0};
inline std::atomic<uint64_t> g_disintNs{0};
inline std::atomic<uint64_t> g_disintCacheHits{0};

/// @brief Decompose an implication string into its premise / head /
/// remaining-args triple, applying the disintegration normalization.
///
/// @details
/// `disintegrateImplication` is the parser-side counterpart of the
/// prover's `disintegrateExpr2`: it walks an implication expression and
/// extracts the canonical chain of `(key, value, remaining_args)` triples
/// that the prover's hash engine expects. The result is cached in a
/// thread-local `DisintCache` keyed on the input string so repeat calls
/// with the same expression are O(1).
///
/// Three thread-safe atomic counters (`g_disintCalls`, `g_disintNs`,
/// `g_disintCacheHits`) are bumped per call for profiling. They are
/// inspected by some run-mode summaries but never affect behaviour.
///
/// @return The disintegrated head expression text. Side-effect: also
/// fills the per-thread `DisintCache::chain` with the full
/// `(key, value, remainingArgs)` chain so subsequent callers can read
/// it via the same accessor pattern.
/// @pre  Input expression follows MPL grammar; nested implications are
///       fully bracket-balanced.
/// @see `prover.hpp::disintegrateExpr2` — runtime counterpart.
inline std::string disintegrateImplication(
    const std::string& exprForDesintegration,
    std::vector< std::tuple<
    std::string,
    std::vector<std::string>,
    std::set<std::string>
    > >& chain,
    const CoreExpressionMap& coreExpressionMap) {

#if GL_DISINT_PROFILE
    auto _t0 = std::chrono::steady_clock::now();
#endif

    // Thread-local last-input cache: the same `expr` is typically
    // disintegrated ~10 times in a row by successive filters on one
    // candidate (checkInputVariablesTheoremOperatorHead →
    // checkInputVariablesOrder → evaluateOperatorExprs2
    // → passesMaxSizeFinished → passesComplexityFinished →
    // reshuffle → createReshuffledMirrored → passesInPremiseFilter → ...).
    // A single-slot thread_local cache matches the access pattern: each
    // new candidate misses once, then all subsequent filter calls on the
    // same string hit.
    using ChainT = std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>>;
    struct DisintCache {
        std::string key;
        std::string head;
        ChainT chain;
        bool valid = false;
    };
    thread_local DisintCache _dc;
    if (_dc.valid && _dc.key == exprForDesintegration) {
        chain = _dc.chain;
    #if GL_DISINT_PROFILE
        auto _dt_hit = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - _t0).count();
        g_disintCalls.fetch_add(1, std::memory_order_relaxed);
        g_disintNs.fetch_add((uint64_t)_dt_hit, std::memory_order_relaxed);
        g_disintCacheHits.fetch_add(1, std::memory_order_relaxed);
    #endif
        return _dc.head;
    }

    // Iterative walker (session_24042026 int-story campaign). Replaces the
    // earlier `parseExpr -> TreeNode1 tree -> treeToExpr + node->arguments`
    // pipeline with a direct string walk that allocates nothing but the
    // output chain entries.
    //
    // Structure we're peeling: `(>[bvs1](p1)(>[bvs2](p2)...(head)))`.
    // Each layer of peel: strip outer `(>[bvs]` prefix and the matching
    // `)` suffix (by decrementing `end`), extract the first paren-balanced
    // `(premise)` substring, continue with the rest. When the current
    // range does not start with `(>[`, the range IS the head — return it.
    //
    // `leftArgs` (set of free variables in the premise subtree) is
    // reconstructed by walking `[...]` arg-lists inside the premise:
    // collect atoms (non-`>[`) minus all bvs declared in nested `>[bvs]`
    // inside that premise. This reproduces parseExpr's recursive
    // `node->arguments = union - this-level-bvs` for the standard MPL
    // shapes the conjecturer emits (atoms, `!atom`, `&`, `!&`, `>`,
    // `!>`). See G-34 for the cache-shape stability caveat.
    std::string head;
    {
        const std::string& s = exprForDesintegration;
        size_t cursor = 0;
        size_t end = s.size();
        while (cursor + 3 <= end
               && s[cursor] == '(' && s[cursor + 1] == '>' && s[cursor + 2] == '[') {
            // Parse this layer's bv list: `[id1,id2,...]`.
            const size_t bvStart = cursor + 3;
            const size_t bvClose = s.find(']', bvStart);
            if (bvClose == std::string::npos || bvClose >= end) break;
            std::vector<std::string> bvs;
            {
                size_t p = bvStart;
                while (p < bvClose) {
                    size_t c = s.find(',', p);
                    if (c == std::string::npos || c > bvClose) c = bvClose;
                    if (c > p) bvs.emplace_back(s.substr(p, c - p));
                    p = c + 1;
                }
            }

            // Locate the premise. Two shapes allowed:
            //   (prem)      — positive form, a paren-balanced subexpression.
            //   !(prem)     — negated form, `!` prefix + paren-balanced body.
            // Anything else at this position means the layer-peel can't
            // continue; the rest is the head.
            if (bvClose + 1 >= end) break;
            size_t premRealStart = bvClose + 1;
            size_t balanceFrom;
            if (s[premRealStart] == '(') {
                balanceFrom = premRealStart;
            } else if (s[premRealStart] == '!' && premRealStart + 1 < end && s[premRealStart + 1] == '(') {
                balanceFrom = premRealStart + 1;
            } else {
                break;
            }
            size_t premEnd = balanceFrom;
            int depth = 0;
            for (; premEnd < end; ++premEnd) {
                char ch = s[premEnd];
                if (ch == '(') ++depth;
                else if (ch == ')') { --depth; if (depth == 0) break; }
            }
            if (premEnd >= end) break;
            // premise = s[premRealStart .. premEnd] inclusive (includes `!` prefix if present).
            std::string leftExpr = s.substr(premRealStart, premEnd - premRealStart + 1);

            // leftArgs: atoms in the premise minus bvs declared in any
            // nested `>[...]` inside it.
            std::set<std::string> leftArgs;
            {
                std::set<std::string> nestedBvs;
                size_t pos = 0;
                while (pos < leftExpr.size()) {
                    size_t lb = leftExpr.find('[', pos);
                    if (lb == std::string::npos) break;
                    const bool isBv = (lb > 0 && leftExpr[lb - 1] == '>');
                    size_t rb = leftExpr.find(']', lb);
                    if (rb == std::string::npos) break;
                    size_t p = lb + 1;
                    while (p < rb) {
                        size_t c = leftExpr.find(',', p);
                        if (c == std::string::npos || c > rb) c = rb;
                        if (c > p) {
                            std::string tok = leftExpr.substr(p, c - p);
                            if (isBv) nestedBvs.insert(std::move(tok));
                            else leftArgs.insert(std::move(tok));
                        }
                        p = c + 1;
                    }
                    pos = rb + 1;
                }
                for (auto& b : nestedBvs) leftArgs.erase(b);
            }

            chain.emplace_back(std::move(leftExpr), std::move(bvs), std::move(leftArgs));

            // Advance past the premise; the matching `)` of this wrapper
            // sits at `end - 1`, so shrink the range by 1 to account for
            // it (we will peel it along with this layer).
            cursor = premEnd + 1;
            end = end - 1;
        }
        head = s.substr(cursor, end - cursor);
    }

    // Populate cache for next caller on this thread.
    _dc.key = exprForDesintegration;
    _dc.chain = chain;
    _dc.head = head;
    _dc.valid = true;

#if GL_DISINT_PROFILE
    auto _dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - _t0).count();
    g_disintCalls.fetch_add(1, std::memory_order_relaxed);
    g_disintNs.fetch_add((uint64_t)_dt, std::memory_order_relaxed);
#endif
    return head;
}

/// @brief Span-native twin of @ref disintegrateImplication — the layer-peel
///        walk emitting `(key, boundVars)` per chain triple as zero-copy spans,
///        no heap chain, no `leftArgs`, no cache.
///
/// @details
/// Byte-for-byte the heap walker's iterative layer-peel (strip the `(>[bvs]`
/// prefix + matching `)`, parse the `[id1,id2,...]` bound-var list as
/// comma-split spans, locate the paren-balanced `(prem)` / `!(prem)`, emit the
/// triple, advance, and finally set @p headOut to the residual `s[cursor..end)`)
/// — but every emitted string is a `gl::StrSpan` INTO the caller's stable
/// @p expr (the heap form's `s.substr(...)` outputs), so the twin allocates
/// nothing. Three deliberate drops relative to the heap form: (1) the
/// `std::set<std::string> leftArgs` third field is NOT computed (never read
/// in-tree); (2) no `DisintCache` (correctness-first; byte-identity unaffected);
/// (3) the unused `coreExpressionMap` param. The visitor @p sink fires
/// SYNCHRONOUSLY per triple with a stack `bvSpans` array valid only for that
/// call — I-116: it must not stash a `StrSpan`; copy what it needs.
///
/// @tparam TripleSink `void(gl::StrSpan keySpan, const gl::StrSpan* bvSpans,
///                    int32_t bvN)`.
/// @param expr    The implication expression (span over stable input).
/// @param headOut Set to the disintegrated head span on return.
/// @param sink    Per-triple visitor.
/// @invariant Mints / allocates nothing; every span aliases @p expr, which must
///            outlive the call and the sink's use of the spans.
/// @see disintegrateImplication — the retained heap oracle (byte-twin test
///      `disintegrate_implication_spans_matches_heap`); prover.hpp::disintegrateExpr2.
template <typename TripleSink>
inline void disintegrateImplicationSpans(gl::StrSpan expr,
    gl::StrSpan& headOut, TripleSink&& sink) {
    const char* s = expr.ptr;
    int32_t cursor = 0;
    int32_t end = expr.len;
    while (cursor + 3 <= end
           && s[cursor] == '(' && s[cursor + 1] == '>' && s[cursor + 2] == '[') {
        // Parse this layer's bound-var list `[id1,id2,...]` into a stack array.
        const int32_t bvStart = cursor + 3;
        int32_t bvClose = -1;
        for (int32_t i = bvStart; i < end; ++i) { if (s[i] == ']') { bvClose = i; break; } }
        if (bvClose < 0) break;
        gl::StrSpan bvs[gl::ExecutionParameters::MAX_ARITY];
        int32_t bvN = 0;
        {
            int32_t p = bvStart;
            while (p < bvClose) {
                int32_t c = -1;
                for (int32_t i = p; i < bvClose; ++i) { if (s[i] == ',') { c = i; break; } }
                if (c < 0) c = bvClose;
                if (c > p) {
                    assert(bvN < gl::ExecutionParameters::MAX_ARITY
                        && "disintegrateImplicationSpans: bound-var count exceeds MAX_ARITY");
                    bvs[bvN++] = gl::StrSpan(s + p, c - p);
                }
                p = c + 1;
            }
        }

        // Locate the premise: `(prem)` positive, or `!(prem)` negated; anything
        // else ends the peel (the rest is the head).
        if (bvClose + 1 >= end) break;
        const int32_t premRealStart = bvClose + 1;
        int32_t balanceFrom;
        if (s[premRealStart] == '(') {
            balanceFrom = premRealStart;
        } else if (s[premRealStart] == '!' && premRealStart + 1 < end
                   && s[premRealStart + 1] == '(') {
            balanceFrom = premRealStart + 1;
        } else {
            break;
        }
        int32_t premEnd = balanceFrom;
        int depth = 0;
        for (; premEnd < end; ++premEnd) {
            const char ch = s[premEnd];
            if (ch == '(') ++depth;
            else if (ch == ')') { --depth; if (depth == 0) break; }
        }
        if (premEnd >= end) break;
        // key = s[premRealStart .. premEnd] inclusive (keeps the `!` prefix).
        const gl::StrSpan keySpan(s + premRealStart, premEnd - premRealStart + 1);
        sink(keySpan, bvs, bvN);

        cursor = premEnd + 1;
        end = end - 1;
    }
    headOut = gl::StrSpan(s + cursor, end - cursor);
}



inline void prioritizeAnchor(std::vector<std::string>& chain, const std::string& anchor) {
    for (std::size_t i = 0; i < chain.size(); ++i) {
        if (chain[i].find(anchor) != std::string::npos) {
            const std::string picked = chain[i];
            chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(i));
            chain.insert(chain.begin(), picked);
            break;
        }
    }
}

inline bool staysOutputVariable(const std::string& fullExpr,
    const std::string& outputVariable,
    const CoreExpressionMap& coreExpressionMap) {

    const std::string coreExpr = extractExpression(fullExpr);
    auto it = coreExpressionMap.find(coreExpr);

    if (it == coreExpressionMap.end() || it->second.outputIndices.empty()) {
        return false;
    }

    const std::vector<std::string> args = getArgs(fullExpr);

    for (int outIdx : it->second.outputIndices) {
        if (outIdx >= 0 && outIdx < static_cast<int>(args.size())) {
            if (args[outIdx] == outputVariable) {
                return true;
            }
        }
    }

    return false;
}

/// @brief Produce the *mirrored* form of an external theorem expression —
/// the reverse direction obtained by swapping the head with the premise
/// that shares the head's output variable, anchor pinned in place.
///
/// @details
/// Used by the `--mirror-externals` entry-point in `main.cpp` and by the
/// external-theorem ingest path inside `run_modes::fullRun`. Given an
/// external theorem `expr`, the anchor name (`anchorName`), a flag
/// controlling whether the anchor is forced to premise position 0, and
/// the relevant `coreExpressionMap`, this function:
///
/// 1. Disintegrates the implication into its premise chain plus head and
///    reads the head's output variable from the head operator's
///    `outputIndices`.
/// 2. Promotes the unique premise whose own output slot holds that
///    variable (`ce::staysOutputVariable`) to be the new head, demotes
///    the old head to the last premise, and keeps the anchor premise in
///    place (`prioritizeAnchor` when `anchorFirst`).
/// 3. Redistributes binder groups by first body occurrence and renames
///    bound variables into canonical occurrence order, then returns the
///    mirrored expression text — or empty when the input is not
///    mirrorable (head not an operator with an output slot, or no
///    premise shares the output variable): a defined "no distinct
///    reverse direction" result, not a failure fallback.
///
/// The free-function twin of `Conjecturer::createReshuffledMirrored`
/// (which canonicalises via `reshuffle` instead of the rename step) —
/// the two implementations have diverged internally, which is why the
/// CE filter's mirror-refutation pass matches pairs through the
/// conjecturer-authored `mirror_pairs.txt` rather than recomputing
/// mirrors with this function.
inline std::string createReshuffledMirrored(const std::string& expr,
    const std::string& anchorName,
    bool anchorFirst,
    const CoreExpressionMap& coreExpressionMap) {

    std::vector< std::tuple< std::string, std::vector<std::string>, std::set<std::string> > > tempChain;
    const std::string head = disintegrateImplication(expr, tempChain, coreExpressionMap);

    const std::vector<std::string> headArgs = getArgs(head);
    const std::string headExpr = extractExpression(head);

    std::string outputVariable;
    auto itHead = coreExpressionMap.find(headExpr);

    if (itHead != coreExpressionMap.end() && !itHead->second.outputIndices.empty()) {
        int primaryOutputIndex = itHead->second.outputIndices[0];
        assert(primaryOutputIndex >= 0 && primaryOutputIndex < static_cast<int>(headArgs.size()));
        outputVariable = headArgs[primaryOutputIndex];
    }

    if (outputVariable.empty()) {
        return std::string();
    }

    std::string alternative;
    std::vector<std::string> chain;
    for (std::size_t i = 0; i < tempChain.size(); ++i) {
        const std::string& leftExpr = std::get<0>(tempChain[i]);

        if (ce::staysOutputVariable(leftExpr, outputVariable, coreExpressionMap)) {
            alternative = leftExpr;
        }
        else {
            chain.push_back(leftExpr);
        }
    }

    if (anchorFirst) {
        prioritizeAnchor(chain, anchorName);
    }

    if (alternative.empty()) {
        return std::string();
    }

    chain.push_back(head);
    chain.push_back(alternative);

    std::set<std::string> argsToRemove;
    for (const auto& t : tempChain) {
        const std::vector<std::string>& nodeArgs = std::get<1>(t);
        argsToRemove.insert(nodeArgs.begin(), nodeArgs.end());
    }

    if (chain.empty()) return std::string();
    std::vector< std::vector<std::string> > howToRemove(chain.size() - 1);

    // Assign each bound variable to the >[...] group of the chain element where
    // it FIRST appears, in left-to-right body-occurrence order (FullBind form,
    // I-4) — the same rule reshuffle() applies via ce::orderByPattern. The
    // earlier formulation iterated argsToRemove (a sorted std::set), so each
    // binder list came out in lexicographic order — e.g. >[v4,v5] over a body
    // in3[v2,v5,v4] where v5 occurs before v4. The verifier reconstructs
    // implications in occurrence order, so the sorted form misses.
    std::set<std::string> placed;
    for (std::size_t idx = 0; idx < chain.size(); ++idx) {
        const std::vector<std::string> bodyArgs = getArgs(chain[idx]);
        for (std::size_t j = 0; j < bodyArgs.size(); ++j) {
            const std::string& arg = bodyArgs[j];
            if (argsToRemove.find(arg) != argsToRemove.end()
                && placed.find(arg) == placed.end()) {
                placed.insert(arg);
                if (idx < howToRemove.size()) {
                    howToRemove[idx].push_back(arg);
                }
            }
        }
    }

    // Rename body bound variables to canonical occurrence order.
    //
    // `decdaaee` made the BINDER LIST WITHIN each chain element follow
    // occurrence order. But the variable NAMES themselves were inherited
    // verbatim from the input. After the mirror swap (the original "head"
    // becomes a premise, the original "alternative" premise becomes the new
    // head), the same names appear at different body positions — so the
    // post-mirror occurrence order of names is no longer canonical (e.g. the
    // induction source's body names 7..12 in occurrence order become 7,8,9,
    // 12,10,11 in the mirror). The deferred-compaction drain's
    // `StructuralCompiler::compileCoreExpressionMap` / `makeNormalizedEncodedKey` then
    // renormalizes during compaction, producing a body whose names ARE in
    // canonical occurrence order — making the mirror's globalTheoremList
    // entry and the chapter's binary-canonical reconstruction byte-different
    // even though they share the same alpha-class. The verifier's `origin`
    // meta-check has no permutation/canonicalization fallback (I-16: sacred),
    // so the implication-row citation (canonical via binary) misses the
    // registry entry (non-canonical via mirror).
    //
    // Fix: re-assign body bound-var names in occurrence order across the
    // rearranged chain, using the same name set the SOURCE expression
    // provided (preserves the conjecturer's numbering scheme — numeric for
    // compiled theorems, named for named MPL). Result is byte-identical to
    // what `makeNormalizedEncodedKey` will derive later, so registry and
    // chapter citation agree.
    std::vector<std::string> canonicalPool;
    {
        std::set<std::string> seen;
        for (const auto& t : tempChain) {
            const std::vector<std::string>& nodeArgs = std::get<1>(t);
            for (const std::string& a : nodeArgs) {
                if (seen.insert(a).second) {
                    canonicalPool.push_back(a);
                }
            }
        }
    }
    std::vector<std::string> newOrder;
    {
        std::set<std::string> seen;
        for (std::size_t idx = 0; idx < chain.size(); ++idx) {
            const std::vector<std::string> bodyArgs = getArgs(chain[idx]);
            for (const std::string& a : bodyArgs) {
                if (argsToRemove.find(a) != argsToRemove.end()
                    && seen.insert(a).second) {
                    newOrder.push_back(a);
                }
            }
        }
    }
    assert(newOrder.size() == canonicalPool.size()
        && "createReshuffledMirrored: post-mirror bound-var count must match pre-mirror");
    std::map<std::string, std::string> renameMap;
    for (std::size_t i = 0; i < newOrder.size(); ++i) {
        if (newOrder[i] != canonicalPool[i]) {
            renameMap[newOrder[i]] = canonicalPool[i];
        }
    }

    std::string newExpr = chain.back();
    for (int ind = static_cast<int>(chain.size()) - 2; ind >= 0; --ind) {
        const std::vector<std::string>& v = howToRemove[ind];
        std::string joined;
        for (std::size_t j = 0; j < v.size(); ++j) {
            if (j > 0) joined.push_back(',');
            joined += v[j];
        }
        newExpr = "(>[" + joined + "]" + chain[ind] + newExpr + ")";
    }

    if (!renameMap.empty()) {
        newExpr = replaceKeysInString(newExpr, renameMap);
    }
    return newExpr;
}

inline std::string trimCopy(const std::string& s) {
    std::size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    std::size_t j = s.size();
    while (j > i && std::isspace(static_cast<unsigned char>(s[j - 1]))) --j;
    return s.substr(i, j - i);
}

inline std::set<std::string> extractDifference(const std::string& s) {
    std::set<std::string> firstSet;
    std::set<std::string> secondSet;

    {
        const std::regex re1(R"(>\[([^\]]*)\])");
        std::sregex_iterator it(s.begin(), s.end(), re1);
        std::sregex_iterator end;
        for (; it != end; ++it) {
            const std::string inside = (*it)[1].str();
            std::size_t start = 0;
            while (start <= inside.size()) {
                std::size_t pos = inside.find(',', start);
                const std::string token = trimCopy(inside.substr(
                    start, (pos == std::string::npos ? inside.size() : pos) - start));
                if (!token.empty()) firstSet.insert(token);
                if (pos == std::string::npos) break;
                start = pos + 1;
            }
        }
    }

    {
        const std::regex re2(R"(\[([^\]]*)\])");
        std::sregex_iterator it(s.begin(), s.end(), re2);
        std::sregex_iterator end;
        for (; it != end; ++it) {
            const std::size_t lpos = static_cast<std::size_t>((*it).position());
            if (lpos > 0 && s[lpos - 1] == '>') {
                continue;
            }
            const std::string inside = (*it)[1].str();
            std::size_t start = 0;
            while (start <= inside.size()) {
                std::size_t pos = inside.find(',', start);
                const std::string token = trimCopy(inside.substr(
                    start, (pos == std::string::npos ? inside.size() : pos) - start));
                if (!token.empty()) secondSet.insert(token);
                if (pos == std::string::npos) break;
                start = pos + 1;
            }
        }
    }

    std::set<std::string> diff;
    for (std::set<std::string>::const_iterator it = secondSet.begin();
        it != secondSet.end(); ++it) {
        if (firstSet.find(*it) == firstSet.end()) {
            diff.insert(*it);
        }
    }
    return diff;
}

/// @brief True iff the given MPL expression is *not* a top-level
/// compound (`(>...)` / `(&...)` / their negated counterparts).
///
/// @details
/// Used as a fast guard in places that need to choose between scalar
/// and structured handling. The implementation looks only at the
/// first few characters: it returns `false` when `expr` starts with
/// `(>`, `!(>`, `(&`, or `!(&`, and `true` otherwise. As a
/// consequence, negated atomic predicates such as `!(p[a])` are
/// reported as simple, even though they carry a leading `!`. Inner
/// parentheses elsewhere in the string are NOT inspected — callers
/// that need a deeper structural test should route through
/// `parseExpr` and walk the resulting tree.
///
/// @param expr Canonical MPL expression text.
/// @return False for top-level compound shapes; true for everything
///         else, including negated atomics.
inline bool expressionIsSimple(const std::string& expr) {
    if (expr.size() >= 2 && expr[0] == '(' && expr[1] == '>') {
        return false;
    }
    if (expr.size() >= 3 && expr[0] == '!' && expr[1] == '(' && expr[2] == '>') {
        return false;
    }
    if (expr.size() >= 2 && expr[0] == '(' && expr[1] == '&') {
        return false;
    }
    if (expr.size() >= 3 && expr[0] == '!' && expr[1] == '(' && expr[2] == '&') {
        return false;
    }
    return true;
}


/// @brief Key-only span twin of the retired `extractKeyValue` — the
///        disintegrated implication `key` (the input with its innermost head
///        spliced out), built on a scratch arena with zero heap.
///
/// @details
/// The retired heap oracle returned `(key, value)`; its sole prover caller read
/// ONLY `key` (the `value` field was dead there), so this twin produces the key
/// alone and never builds a parse tree.
///
/// The `value` the oracle spliced out is the innermost consequent
/// `treeToExpr(first-non-'>'-node)`. For canonical MPL that is byte-identical
/// to @ref disintegrateImplicationSpans's `headOut` — a slice of @p expr2 —
/// because the oracle descended the SAME `>`-binder chain (`node->right`) that
/// the peel strips, and the head re-serialises to its own input bytes. The key
/// is then @p expr2 with the LAST occurrence of that head removed
/// (`std::string::rfind` semantics, reproduced by @ref gl::rfindSpanBefore):
/// `expr2[0..pos) ++ expr2[pos+head.len..end)`. A bare non-implication atom
/// peels nothing, so `headOut == expr2`, `pos == 0`, and the spliced length is
/// 0 — an empty key, matching the oracle's `"" + ""`.
///
/// The result rides @p arena's byte-bump (string) tier via one explicit-length
/// fill; hold it as a NAMED `ScratchString` across its reads (I-116 — a raw
/// `StrSpan` carries no liveness stamp).
///
/// @param expr2 The implication expression (span over stable input); reads no
///              interner, so there is no `decodeView`/`copyFrom` concern.
/// @param arena Scratch arena (string tier) receiving the fresh key bytes.
/// @return The disintegrated key as a fresh `ScratchString` on @p arena; empty
///         when @p expr2 is a bare non-implication atom.
/// @invariant Allocates on the heap NOTHING; every read span aliases @p expr2,
///            which must outlive the call.
/// @see disintegrateImplicationSpans; gl::rfindSpanBefore; byte-twin test
///      `extract_key_value_key_scratch_matches_heap` (against the retained
///      test-local `extractKeyValueOracle`).
inline gl::ScratchString
extractKeyValueKeyScratch(const gl::StrSpan& expr2, gl::ScratchArena& arena) {
    // value = innermost consequent = disintegrateImplicationSpans headOut,
    // a slice of expr2 (triples ignored -- only the head is needed).
    gl::StrSpan headOut;
    disintegrateImplicationSpans(expr2, headOut,
        [](gl::StrSpan, const gl::StrSpan*, int32_t) {});
    assert(headOut.len > 0
        && "extractKeyValueKeyScratch: disintegrated head must be non-empty");

    // key = expr2 with the LAST occurrence of headOut removed.
    const int32_t pos = gl::rfindSpanBefore(expr2, headOut, expr2.len);
    assert(pos >= 0
        && "extractKeyValueKeyScratch: head span must occur in expr2");
    const int32_t n = expr2.len - headOut.len;
    if (n == 0) return gl::ScratchString();   // bare atom -> empty key
    char* buf = arena.allocBytes(n);
    int32_t at = 0;
    for (int32_t i = 0; i < pos; ++i) buf[at++] = expr2.ptr[i];
    for (int32_t i = pos + headOut.len; i < expr2.len; ++i) buf[at++] = expr2.ptr[i];
    assert(at == n);
    return gl::ScratchString::wrap(arena, buf, n);
}


} // namespace ce

// ============================================================================
// argument_analyzer.hpp content (formerly a separate header)
// ============================================================================

/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

// ce:: types provided by namespace ce above
