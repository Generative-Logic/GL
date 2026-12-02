
/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschraenkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include <string>
#include <vector>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <utility>
#include <regex>
#include <filesystem>
#include <atomic>
#include <thread>
#include <mutex>
#include <functional>
#include "compiler.hpp"

namespace conj {

// ============================================================================
// Int-path constants
// ============================================================================

/// @brief Hard upper bound on argument count in a conjecture's
///        def-set map.
///
/// @details
/// Sized for the largest expected anchor (Incubator with its 7
/// `(1)`-typed slots) plus chain-introduced bound variables and a
/// safety margin. The fixed-size `IntDefSetMap::argId[]` and sibling
/// arrays use this as their dimension; every writer asserts
/// `count <= MAX_CONJ_ARGS` before adding an entry.
static constexpr int MAX_CONJ_ARGS   = 32;

/// @brief Maximum int16_t words in a flat `IntConjBuf`.
///
/// @details
/// Each conjecture block is `[boundCount, bv0..bvN, nameId, arity,
/// arg0..argN]`; a typical conjecture occupies 30-80 words. Overflow
/// of this cap indicates either a misconfigured `max_size_expression_*`
/// setting or a conjecture that escapes the cascade-filter accounting
/// — treat as a hard error.
static constexpr int MAX_CONJ_BUF    = 256;

/// @brief Cap on connection maps materialised from the cartesian
///        product over `(p, q)` pairs in `makeAllConnectionMapsInt`.
///
/// @details
/// Exceeding this means the candidate generated more bijection
/// permutations than the buffer can hold. Misconfiguration in
/// `max_values_for_def_sets` or `max_size_mapping_def_set` is the
/// typical cause. The hot-path callers stop appending past
/// `MAX_CONN_MAPS` rather than reallocate, so the cap is observable
/// as a silent truncation if it ever fires; keep batch configs
/// sized so it does not.
static constexpr int MAX_CONN_MAPS   = 512;

/// @brief Maximum distinct def-set types in a single conjecture.
///
/// @details
/// One slot per type group (`(1)`, `P(x(1))`, etc.). Sized to cover
/// the union of all per-batch type spectra; the conjecturer never
/// emits more types than this in a single candidate.
static constexpr int MAX_DEFSET_GROUPS = 8;

/// @brief Byte capacity of a conjecture rendered by `reshuffleInt`.
///
/// @details
/// The integer reshuffle renders every candidate permutation of a
/// connected chain into a fixed character buffer and keeps the winner in
/// `IntReshuffle::text`. A chain of `MAX_CONJ_BUF` words renders to well
/// under this size (at most six characters per argument word plus the
/// expression names and the `(>[`, `](`, `])` punctuation of each block);
/// every writer asserts before appending a character.
static constexpr int MAX_CONJ_TEXT = 8192;

/// @brief Maximum args belonging to one def-set group inside a
///        single conjecture.
///
/// @details
/// Together with `MAX_DEFSET_GROUPS` bounds the per-conjecture
/// type-position table used by `checkDefSets*`.
static constexpr int MAX_PER_GROUP   = 16;

// ============================================================================
// Int-path structs
// ============================================================================

/// @brief Bidirectional name <-> int16_t map for expression names
///        and def-set texts.
///
/// @details
/// Built once during `Conjecturer::buildNameMap` from the per-batch
/// config; immutable thereafter. Variables (already numeric in
/// conjecture strings) are NOT in this map — they are stored
/// directly as int16_t. ID 0 is reserved for invalid/empty so that
/// an unmatched `lookup` can be distinguished from a valid encoding
/// without a sentinel parameter.
///
/// @invariant `idToName[0] == ""` — the reserved "empty" slot is
///            installed by the default constructor and never
///            overwritten.
/// @invariant `nameToId[s] == id` iff `idToName[id] == s` for every
///            inserted `s`.
struct ConjNameMap {
    /// @brief Forward map: name -> id. Lookup is O(1) average.
    std::unordered_map<std::string, int16_t> nameToId;

    /// @brief Reverse map: id -> name. Indexed directly by id;
    ///        `idToName[0]` is the reserved empty string.
    std::vector<std::string> idToName;

    /// @brief Next id to mint. The constructor seeds it at 1
    ///        because id 0 is reserved.
    int16_t nextId = 1;

    /// @brief Construct with the reserved 0 slot installed.
    ConjNameMap() { idToName.push_back(""); }

    /// @brief Look up `s`, minting a new id on miss. Idempotent.
    /// @param s Name to encode.
    /// @return Stable id for `s` (>= 1).
    int16_t encode(const std::string& s) {
        auto it = nameToId.find(s);
        if (it != nameToId.end()) return it->second;
        int16_t id = nextId++;
        nameToId[s] = id;
        idToName.push_back(s);
        return id;
    }

    /// @brief Recover the string for a previously minted id.
    ///
    /// @details
    /// The returned reference points into `idToName` and is stable
    /// across the map's lifetime as long as no concurrent `encode`
    /// runs (the underlying vector may reallocate on `push_back`).
    /// All `Conjecturer` users observe `nameMap_` only after
    /// construction completes, so this is safe in production.
    ///
    /// @param id A previously minted id, or 0 for the empty slot.
    /// @return Reference into `idToName`.
    const std::string& decode(int16_t id) const {
        return idToName[static_cast<std::size_t>(id)];
    }

    /// @brief Read-only lookup; returns 0 (the reserved invalid id)
    ///        on miss instead of inserting.
    /// @param s Name to look up.
    /// @return Id of `s` if present, else 0.
    int16_t lookup(const std::string& s) const {
        auto it = nameToId.find(s);
        return (it != nameToId.end()) ? it->second : 0;
    }
};

/// @brief Flat int16_t buffer for a conjecture expression.
///
/// @details
/// Layout: repeating blocks of `[boundCount, bv0..bvN, nameId,
/// arity, arg0..argN]`. The last block is the head and always has
/// `boundCount == 0`. Each block represents one quantifier layer
/// with its bound variables and the predicate it scopes. The flat
/// encoding lets the int-path filter cascade walk a candidate
/// without repeatedly parsing the string form.
///
/// @invariant `len <= MAX_CONJ_BUF`. Every writer asserts before
///            adding a block; overflow indicates a misconfigured
///            `max_size_expression_*` cap.
struct IntConjBuf {
    /// @brief Block-formatted payload. Walk via the layout described
    ///        in the struct documentation.
    int16_t data[MAX_CONJ_BUF];

    /// @brief Words used in `data`. Always <= `MAX_CONJ_BUF`.
    int16_t len = 0;
};

/// @brief Argument -> def-set mapping as parallel arrays.
///
/// @details
/// Replaces the string-keyed `DefSetMap` in the hot path so the int
/// lane does not pay for `std::map` lookups inside per-candidate
/// filtering. Each parallel array is indexed by position `i` in
/// `[0, count)`; position `i` of every array describes the same
/// argument.
///
/// @invariant `count <= MAX_CONJ_ARGS`. All four arrays are kept in
///            sync — never write `argId[i]` without writing the
///            companion entries at the same index.
struct IntDefSetMap {
    /// @brief Active entries in the parallel arrays.
    int16_t count = 0;

    /// @brief variable ID (1, 2, 3, ...) of position `i`.
    int16_t argId[MAX_CONJ_ARGS];

    /// @brief `ConjNameMap` id of the def-set text at position `i`.
    int16_t defSetId[MAX_CONJ_ARGS];

    /// @brief 0 or 1 — the "combinable" flag inherited from the
    ///        expression's `definition_sets` config field.
    int16_t combinable[MAX_CONJ_ARGS];

    /// @brief 0 or 1 — the "connectable" flag inherited from the
    ///        expression's `definition_sets` config field.
    int16_t connectable[MAX_CONJ_ARGS];
};

/// @brief Connection map: argId -> target argId. Array-indexed, no
///        `std::map`.
///
/// @details
/// `map[srcArgId] == targetArgId`; an entry of 0 means unmapped.
/// The array dimension is `MAX_CONJ_ARGS * 2` so two distinct
/// candidates' arg-IDs can coexist during a `connectExpressionsInt`
/// merge without collision (the second candidate's IDs are shifted
/// past `MAX_CONJ_ARGS`).
///
/// @invariant `maxArg < MAX_CONJ_ARGS * 2`. Every writer enforces.
struct IntConnMap {
    /// @brief `map[argId] = targetArgId`; 0 = unmapped.
    int16_t map[MAX_CONJ_ARGS * 2];

    /// @brief Highest argId in use. Used to bound iteration.
    int16_t maxArg = 0;
};

/// @brief Result of `Conjecturer::reshuffleInt` — a connected chain in
///        its canonical (reshuffled) form, in every representation the
///        worker needs.
///
/// @details
/// `text` holds the canonical expression exactly as the string-path
/// `reshuffle` returns it; `buf` is its block encoding (equal to
/// `encodeExpr(text)`); `defSets` is the canonical definition-set map
/// (equal to `encodeDefSetMap` of the string path's re-keyed map, entries
/// in decimal-string key order); `operatorCount` is the number of `(>[`
/// headers in `text` (equal to `countOperatorOccurrences(text)`).
///
/// @invariant `textLen <= MAX_CONJ_TEXT` and `buf.len <= MAX_CONJ_BUF`.
struct IntReshuffle {
    /// @brief Block encoding of the canonical form.
    IntConjBuf buf;

    /// @brief Canonical definition-set map.
    IntDefSetMap defSets;

    /// @brief Number of `(>[` headers in `text`.
    int16_t operatorCount = 0;

    /// @brief Characters used in `text`.
    int16_t textLen = 0;

    /// @brief Canonical expression text (not NUL-terminated).
    char text[MAX_CONJ_TEXT];
};

// ============================================================================
// Type aliases
// ============================================================================

/// @brief Definition-set tuple: `(text, combinable_flag,
///        connectable_flag)`.
///
/// @details
/// `text` is the normalised def-set text (e.g. `"(1)"`,
/// `"P(x(1))"`); the two flags drive cascade-filter decisions about
/// whether the arg may be combined with others or connected to the
/// anchor.
using DefSetTuple = std::tuple<std::string, bool, bool>;

/// @brief Argument-name -> `DefSetTuple` map.
///
/// @details
/// The string-path twin of `IntDefSetMap`. A candidate carries one
/// of these from the moment the conjecturer recognises its arg
/// structure until the int-path encoding takes over. Keys are arg
/// names as strings (e.g. `"1"`, `"5"`).
using DefSetMap = std::map<std::string, DefSetTuple>;

/// @brief Pre-computed injective-mapping table.
///
/// @details
/// `MappingsMap[size][(left, right)]` is the list of every injective
/// map of arity `size` from `[1..left]` -> `[1..right]`. Built once
/// by `Conjecturer::createMap` (and the `Anchor` twin) and consumed
/// read-only in the hot path by `makeAllConnectionMapsInt`.
using MappingsMap = std::map<int, std::map<std::pair<int,int>, std::vector<std::map<int,int>>>>;

/// @brief Permutations: `chain_length` -> list of permutation
///        vectors.
///
/// @details
/// Used by the reshuffle pipeline to enumerate canonical renamings.
using PermutationsMap = std::map<int, std::vector<std::vector<int>>>;

/// @brief Binary sequences: `length` -> list of `{0, 1}` vectors.
///
/// @details
/// Drives the sign-bit enumeration for negation variants in the
/// conjecturer's combine loop.
using BinarySeqsMap = std::map<int, std::vector<std::vector<int>>>;

// ============================================================================
// Configuration structs (mirrors Python's configuration_reader.py)
// ============================================================================

/// @brief Per-expression configuration record loaded from
///        `Config<Tag>.json`.
///
/// @details
/// One instance per registered expression name (`=`, `in`, `in2`,
/// `in3`, `fold`, ...). Carries the structural shape (arity,
/// definition-set types per position, MPL text), the combinatorial
/// budget (count caps, size caps), and the per-expression policy
/// flag (negation allowed).
///
/// @see `Conjecturer::loadConfiguration` (`conjecturer.cpp`) for
///      the JSON parser.
struct ExpressionDescription {
    /// @brief Number of arguments the expression takes.
    int arity = 0;

    /// @brief Per-position definition-set mapping. Key is the
    ///        position string (`"1"`, `"2"`, ...); value is
    ///        `(text, combinable, connectable)`.
    DefSetMap definition_sets;

    /// @brief Full MPL form of the expression definition.
    std::string full_mpl;

    /// @brief Short handle used in the conjecture-emission text.
    std::string handle;

    /// @brief Short MPL form as authored in the config.
    std::string short_mpl_raw;

    /// @brief Short MPL form after normalisation (whitespace and
    ///        arg-renaming canonicalisation).
    std::string short_mpl_normalized;

    /// @brief Cap on copies of this expression in one conjecture.
    int max_count_per_conjecture = 0;

    /// @brief Chain size cap while a candidate grows. Applies at the
    ///        `checkComplexityPerOp` call sites.
    int max_size_expression_building = 0;

    /// @brief Size cap of the anchored candidate, checked before
    ///        emission (`passesMaxSizeFinished`).
    int max_size_expression_finished = 0;

    /// @brief Minimum size for an expression carrying this head.
    int min_size_expression = 1;

    /// @brief Names of input arguments.
    std::vector<std::string> input_args;

    /// @brief Names of output arguments.
    std::vector<std::string> output_args;

    /// @brief 0-based positions of input args within
    ///        `definition_sets`.
    std::vector<int> indices_input_args;

    /// @brief 0-based positions of output args within
    ///        `definition_sets`.
    std::vector<int> indices_output_args;

    /// @brief May a premise of this expression appear negated as
    ///        `!(...)`? (`generateNegatedPremiseVariants`)
    bool allow_negation = false;

    /// @brief May a conclusion of this expression appear negated as
    ///        `!(...)`? (`generateNegatedConclusionVariants`,
    ///        D-647)
    bool allow_negated_conclusion = false;

    /// @brief May a premise of this expression stand positive? When
    ///        false, the expression is a premise only in negated form
    ///        (`holdsBarredPositivePremise`,
    ///        D-709); its conclusions are not
    ///        affected.
    bool allow_positive_premise = true;

    /// @brief For a relation (two input arguments, no output): does it
    ///        keep its meaning when its two inputs are exchanged? Read
    ///        from the config's `symmetric` field, which every relation
    ///        states; `false` for every other expression. Read by the
    ///        totality addon (`totalityQualifyingRelations`).
    bool symmetric = false;
};

/// @brief Top-level conjecturer parameters loaded from
///        `Config<Tag>.json`'s `parameters` block.
///
/// @details
/// One instance per `Conjecturer` (immutable after construction).
/// Drives every cascade-filter threshold: how many simple
/// expressions per conjecture, how big a single arg-mapping table
/// may be, per-def-set complexity caps while building and of the finished conjecture, and
/// a small handful of policy flags.
///
/// @see `Conjecturer::loadConfiguration` (`conjecturer.cpp`) for
///      the JSON loader.
struct ConfigurationParameters {
    /// @brief Lower bound for `nse` iteration. Setting `1` enables
    ///        the preliminary single-expression-anchor pass
    ///        (`singleExprAnchorConnection`).
    int min_number_simple_expressions = 2;

    /// @brief Upper bound for `nse` iteration. Below 2, the combine
    ///        loop is skipped entirely.
    int max_number_simple_expressions = 0;

    /// @brief Argument to `Conjecturer::createMap(N)` — controls
    ///        bijection-table size.
    int max_size_mapping_def_set = 0;

    /// @brief Cap on combinable arguments before anchor connection;
    ///        consulted by the conjecture worker drivers.
    int max_number_args_expr = 0;

    /// @brief Filter-cascade gate: reject when operator-block count
    ///        exceeds this.
    int operator_threshold = 0;

    /// @brief Per-def-set cap on the number of combinable args
    ///        (consumed by `checkDefSets`).
    std::map<std::string, int> max_values_for_def_sets;

    /// @brief Per-def-set cap on uncombinable args (consumed by
    ///        `checkDefSets`).
    std::map<std::string, int> max_values_for_uncomb_def_sets;

    /// @brief Per-def-set prior-connection cap (combined-candidate
    ///        gate consumed by `checkDefSetsPriorToConnection`).
    std::map<std::string, int> max_values_for_def_sets_prior_connection;

    /// @brief Per-type complexity cap while candidates grow
    ///        (consumed by `checkComplexityLevelForDefSets`).
    std::map<std::string, int> max_complexity_if_anchor_parameter_connected_building;

    /// @brief Per-type cap of the finished conjecture as a 2-tuple
    ///        `[complexity, arity_sum]`.
    ///
    /// @details
    /// `first` = complexity-level cap (count of `(>[`); legacy
    /// semantics.
    /// `second` = max sum of non-anchor leaf arities; new dimension
    /// that lets simple/small theorems escape type-pinning
    /// rejection. Reject only when BOTH caps are exceeded AND a slot
    /// of this type appears in non-anchor leaves. Set
    /// `second = 100` (or any value larger than realistic
    /// arity-sums) to disable the new dimension for that type.
    /// JSON shape: `[a, b]`; legacy int values auto-promote to
    /// `[int, 100]`. See SwDD chapter `02_conjecturer.md` section
    /// *passesComplexityFinished* and decision
    /// [D-23](../../docs/agentic_swdd/40_decisions.md#d-23).
    std::map<std::string, std::pair<int, int>> max_complexity_if_anchor_parameter_connected_finished;

    /// @brief Length cap for binary-sequence enumeration in
    ///        negation variants.
    int max_size_binary_list = 0;

    /// @brief Reserved for downstream consumers; unused inside
    ///        `conjecturer.cpp`.
    std::vector<int> simple_facts_parameters;

    /// @brief Reserved for downstream consumers; unused inside
    ///        `conjecturer.cpp` (SwDD `OPEN-CFG-2`).
    std::vector<std::string> fact_variable_kinds;

    /// @brief When true, branch-specific incubator paths in
    ///        `Conjecturer::run` are taken.
    bool incubator_mode = false;

    /// @brief Per-def-set cap on the number of DISTINCT anchor-slot
    ///        values of that type allowed to appear as arguments in
    ///        non-anchor leaves of a conjecture.
    ///
    /// @details
    /// Example Peano: `"(1)" : 1` means at most 1 distinct
    /// `(1)`-typed anchor slot value in leaves (i0 = 2 OR i1 = 6,
    /// not both) — rejects shapes like `in3[i0, i1, c, +]` while
    /// keeping the cancellation family `in3[a, b, i0, +]`. Absent
    /// keys -> no cap for that type (filter off for that type).
    /// Empty map -> filter fully off. Gauss leaves this empty to
    /// keep double-digit identities alive. Consumed by
    /// `passesMaxDistinctAnchorValuesPerType`.
    std::map<std::string, int> max_distinct_anchor_values_per_type;

    /// @brief Anchor arguments the batch declares commutative
    ///        operators (`commutative_operators`, e.g. `+`, `*`).
    ///
    /// @details
    /// A declared operator makes the two inputs of an operator atom
    /// over it interchangeable. The conjecturer then keeps one
    /// conjecture per class of equal statements
    /// (`Conjecturer::foldEquivalentConjectures`: input swaps and
    /// contrapositive pairs), and an open premise argument must be an
    /// input of such an atom (`Conjecturer::openPremiseArgumentQualifies`).
    /// The run's compile supplies each law as a conjecture of the
    /// batch, and the pipeline asserts that the batch proved it.
    /// Empty: no fold, and open inputs of every operator as before
    /// (D-626).
    std::vector<std::string> commutative_operators;

    /// @brief Units the batch declares for its operators
    ///        (`operator_units`, entries `op=e`, e.g. `+=i0`, `*=i1`).
    ///
    /// @details
    /// Each entry names two anchor arguments: an operator and the number
    /// that is its unit on both sides, `e op x = x` and `x op e = x` for
    /// every number `x`. With `operator_zeros` it switches on the settled
    /// shapes (`Conjecturer::settledShape`): conjectures whose conclusion or
    /// a premise holds for every number, or whose conclusion the definition
    /// settles through a premise beside further premises. Empty together
    /// with `operator_zeros`: no settled shapes (D-764).
    std::vector<std::string> operator_units;

    /// @brief Zeros the batch declares for its operators
    ///        (`operator_zeros`, entries `op=z`, e.g. `*=i0`).
    ///
    /// @details
    /// Each entry names two anchor arguments: an operator and the number
    /// that absorbs it on both sides, `z op x = z` and `x op z = z` for every
    /// number `x`. See `operator_units` (D-764).
    std::vector<std::string> operator_zeros;

    /// @brief Whether the batch proves the equivalences of its literals in a
    ///        round of its own and merges its conjectures through them
    ///        (`equivalence_round`, D-763).
    ///
    /// @details
    /// On: the conjecturer writes the candidate lemmas of the literal classes
    /// its pool shows on the fact table (`Conjecturer::writeEquivalenceCandidates`),
    /// the pipeline proves them in a round of the batch's prover before its
    /// main run, and the merge mode (`Conjecturer::mergeEquivalentConjectures`)
    /// keeps one conjecture per statement up to the classes proved both ways.
    /// Off: none of this. Never on in an incubator batch (the run compile
    /// refuses it).
    bool equivalence_round = false;
};

/// @brief Aggregate configuration record for one conjecturer batch.
///
/// @details
/// Combines the per-expression `ExpressionDescription` map with the
/// top-level `ConfigurationParameters`, plus the regex-based
/// exclusion patterns, the prohibited-combination / prohibited-head
/// block lists, the anchor identity, and the I/O folder paths.
/// Constructed once by `Conjecturer::loadConfiguration`; immutable
/// thereafter.
/// @brief The value rule of one argument slot of an MPL: the anchor
///        arguments the slot never takes, or the only ones it takes.
///
/// @details
/// Written by the run configurator into the compiled config
/// (`slot_values`) from the batch's slot rules "never" and "only", beside
/// the exclusion pattern compiled from the same rule. A `never` slot may
/// still hold a variable of the conjecture; an `only` slot holds one of the
/// listed anchor arguments and nothing else. Values are anchor argument
/// numbers: the anchor's `k`-th argument is `k` (counting from one), the
/// numbering the exclusion patterns use.
struct SlotValueRule {
    /// @brief `true` for an `only` rule, `false` for a `never` rule.
    bool only = false;

    /// @brief The listed anchor argument numbers, ascending.
    std::vector<int> values;
};

struct ConfigurationData {
    /// @brief Expression name -> description.
    std::map<std::string, ExpressionDescription> data;

    /// @brief MPL name -> 1-based argument slot -> its value rule
    ///        (`slot_values` of the compiled config; absent = none).
    std::map<std::string, std::map<int, SlotValueRule>> slot_values;

    /// @brief MPL name -> 1-based argument slots that hold the same
    ///        object in every atom of the MPL in one conjecture
    ///        (`uniform_slots` of the compiled config; absent = none).
    std::map<std::string, std::vector<int>> uniform_slots;

    /// @brief JSON key insertion order; preserved for deterministic
    ///        enumeration in `Conjecturer::run`.
    std::vector<std::string> expressionOrder;

    /// @brief Top-level parameter block.
    ConfigurationParameters parameters;

    /// @brief Raw regex strings for `patternInConjecture` as
    ///        authored in the config.
    std::vector<std::string> patterns_to_exclude_raw;

    /// @brief Compiled regexes consulted by `patternInConjecture`.
    std::vector<std::regex> patterns_to_exclude;

    /// @brief Raw regex strings for the `onlyInHeadGood` filter.
    std::vector<std::string> only_in_head_raw;

    /// @brief Compiled regexes consulted by `onlyInHeadGood`.
    std::vector<std::regex> only_in_head_patterns;

    /// @brief Block-listed expression-combinations consulted by
    ///        `checkProhibitedCombinations`.
    std::vector<std::set<std::string>> prohibited_combinations;

    /// @brief Block-listed expression heads consulted by
    ///        `prohibitedHeadsGood`.
    std::vector<std::string> prohibited_heads;

    /// @brief Override path for the theorem-output folder. Empty
    ///        means "derive from `Conjecturer::projectRoot_`".
    std::string theorems_folder;

    /// @brief Override path for OR-pair / external-theorem inputs.
    std::string background_theorems_folder;

    /// @brief Full anchor name (e.g. `"AnchorPeano"`).
    std::string anchor_name;

    /// @brief Short anchor id (e.g. `"Peano"`); the constructor's
    ///        input.
    std::string anchor_id;

    /// @brief Convenience accessor — matches Python's
    ///        `get_anchor_name`.
    /// @return Copy of `anchor_name`.
    std::string getAnchorName() const;
};

// ============================================================================
// Worker result
// ============================================================================

/// @brief One intermediate connection that grows further, with the
///        encodings the main loop stores for a new growing theorem.
///
/// @details
/// A worker emits a candidate for every connected (not yet anchored)
/// expression with fewer simple expressions than
/// `max_number_simple_expressions` and at least one numeric argument
/// (`Conjecturer::qualifiesAsGrowingTheorem`). The main loop keeps the
/// first arrival of each expression as a growing theorem and discards
/// the rest, so it needs nothing else from the worker.
///
/// @invariant `intBuf == encodeExpr(expr)`.
struct GrowingCandidate {
    /// @brief Canonical (reshuffled) expression text.
    std::string expr;

    /// @brief Block encoding of `expr`.
    IntConjBuf intBuf;

    /// @brief Encoded definition-set map of `expr`.
    IntDefSetMap intDefSets;
};

/// @brief Result bundle returned by every worker driver.
///
/// @details
/// Returned from `singleThreadCalculation*` and
/// `singleExprAnchorConnection*`. `growing_list` carries the
/// intermediate (non-anchor) connections that seed the next `nse`
/// round, with their encodings (`GrowingCandidate`).
/// `connected_list2` carries final-stage conjectures already
/// attached to the anchor. `reshuffled_list` is the canonicalised
/// companion for `connected_list2`, and `reshuffled_mirrored_list`
/// carries the mirror variants emitted via
/// `createReshuffledMirrored`.
///
/// @invariant `reshuffled_list.size() == connected_list2.size()`
///            after a complete worker invocation; the mirror list
///            may differ in length when a mirror collapses to its
///            own canonical form (rejected by I-9's distinctness
///            guard).
struct WorkerResult {
    /// @brief Intermediate non-anchor connections that grow further,
    ///        in emission order.
    std::vector<GrowingCandidate> growing_list;

    /// @brief Final conjectures (anchor-attached).
    std::vector<std::string> connected_list2;

    /// @brief Canonical-form companion for `connected_list2`.
    std::vector<std::string> reshuffled_list;

    /// @brief Mirror variants emitted via `createReshuffledMirrored`.
    std::vector<std::string> reshuffled_mirrored_list;
};

// ============================================================================
// RAII guard for TreeNode1
// ============================================================================

/// @brief RAII guard for `ce::TreeNode1*`.
///
/// @details
/// Owns a `TreeNode1*` and calls `ce::deleteTree` on destruction.
/// Move-only (copy explicitly deleted) so a tree is never freed
/// twice. Use `release()` to hand ownership to a caller that
/// intends to free the tree itself. Used inside conjecturer
/// functions that build a short-lived tree from `ce::parseExpr` and
/// need exception-safe cleanup.
struct TreeGuard {
    /// @brief Owned tree pointer; may be null after `release`.
    ce::TreeNode1* root;

    /// @brief Adopt ownership of the tree.
    explicit TreeGuard(ce::TreeNode1* r) : root(r) {}

    /// @brief Delete the owned tree on scope exit.
    ~TreeGuard() { if (root) ce::deleteTree(root); }

    TreeGuard(const TreeGuard&) = delete;
    TreeGuard& operator=(const TreeGuard&) = delete;

    /// @brief Borrow the underlying pointer without releasing
    ///        ownership.
    ce::TreeNode1* get() const { return root; }

    /// @brief Hand ownership of the tree to the caller; the guard
    ///        becomes inert.
    ce::TreeNode1* release() { auto* r = root; root = nullptr; return r; }
};

// ============================================================================
// Free utility functions (no config dependency)
// ============================================================================

/// @brief Check whether any inner-paren leaf token (`(...)` with no
///        nested parens) appears more than once in `s`.
///
/// @details
/// Scans `s` with the regex `\([^()]*\)` and counts distinct
/// inner-paren tokens. Returns `true` when the same leaf token
/// appears at least twice — for example `"(in[1,2])(in[1,2])"`.
/// Used by the structural-uniqueness gate that rejects conjectures
/// whose chain carries duplicate predicates. NOT about repeated
/// arg ids inside a single leaf — `(in[1,1])` is a single token
/// and passes this check.
///
/// @param s Conjecture or sub-expression text.
/// @return `true` if any inner-paren leaf token occurs at least
///         twice; `false` otherwise.
bool repetitionsExist(const std::string& s);

/// @brief Append the reverse-direction mirror conjectures into the prove
///        pool, de-duplicated, so each is genuinely proved.
///
/// @details
/// The conjecturer computes, for every conjecture, the mirror that swaps the
/// head with the premise sharing the head's output variable (see
/// `Conjecturer::createReshuffledMirrored`). Those mirrors were historically
/// written only to the archival `reshuffled_mirrored_conjectures.txt`, and the
/// prover fabricated the reverse direction post-proof as an unproved
/// `mirrored statement` row. This helper instead folds the mirrors into the
/// actual prove pool (`conjectures.txt`), so each mirror passes through the
/// counterexample filter — a false mirror is discarded there — and is proved
/// by the normal engine. The reverse direction therefore becomes an explicit, genuine proof
/// rather than an assertion.
///
/// Entries are appended in input order, skipping two defined cases that are
/// part of the contract (not failure fallbacks): an empty string — the mirror
/// of a conjecture whose head is symmetric collapses to nothing under I-9, a
/// defined "no distinct reverse direction" result — and any mirror already
/// present in `pool` (or repeated within `mirrors`). The caller sorts `pool`
/// afterwards for deterministic output.
///
/// @param pool    The prove-pool conjecture list, appended to in place.
/// @param mirrors Mirror conjectures; may contain empties and duplicates.
/// @return Number of mirror conjectures actually appended to `pool`.
/// @see Conjecturer::createReshuffledMirrored — produces the mirror strings.
/// @see D-112 — the decision this helper implements.
int mergeMirrorConjecturesIntoPool(std::vector<std::string>& pool,
                                   const std::vector<std::string>& mirrors);

/// @brief Bind the one open premise argument of an anchored candidate
///        at the premise that carries it.
///
/// @details
/// `connectExpressionsInt` binds a chain argument only where two joined
/// expressions share it, and the anchor attachment binds the anchor's
/// arguments. A candidate whose anchor mapping leaves one premise
/// argument unmapped (`Conjecturer::openPremiseArgumentQualifies`)
/// therefore carries exactly one argument that no block binds. This
/// helper adds it to the bound list of the first block whose atom
/// mentions it, keeping that block's bound list in the order the
/// atom's arguments first mention them, so the candidate binds every
/// variable (I-4) at the premise where it first occurs
/// (D-626).
///
/// @param buf Block-encoded anchored candidate, rewritten in place.
/// @pre Exactly one argument of `buf` occurs in an atom and in no
///      block's bound list, and its atom is not the head block.
void bindOpenPremiseArgument(IntConjBuf& buf);

/// @brief Parse a definition-set text into a tree plus the list of
///        argument ids it references.
///
/// @details
/// Wraps `ce::parseExpr` with a definition-set-aware post-process
/// that extracts the integer ids referenced inside the tree. The
/// returned tree is heap-allocated; the caller owns it (use
/// `TreeGuard` for exception-safe cleanup).
///
/// @param s Definition-set text (e.g. `"(1)"`, `"P(x(1))"`).
/// @return Pair `(root, argIds)` where `root` is the parsed tree
///         and `argIds` is the integer ids referenced.
std::pair<ce::TreeNode1*, std::vector<int>> parseDefSet(const std::string& s);

/// @brief Render a `TreeNode1` to its string form, reordering
///        commutative arg lists into canonical (ascending) order.
///
/// @details
/// Used by the def-set canonicalisation pipeline so two def-set
/// texts that differ only in arg-list ordering compare equal after
/// rendering. Symmetric heads (`=`, `&`, `|`) get their args
/// sorted; non-symmetric heads pass through.
///
/// @param root Tree to render. Must be non-null.
/// @return Canonical string form.
std::string treeToStrReorder(const ce::TreeNode1* root);

/// @brief Render a `TreeNode1` to its string form, applying
///        `subMap` as an integer-id substitution and shifting every
///        retained id by `offset`.
///
/// @details
/// Used by the def-set unifier (`defSetsEqual`) and by the
/// connection helpers that need to renumber a def-set's args before
/// merging it with another. Substitution is total: every id in the
/// tree is either remapped via `subMap` or shifted by `offset`
/// (those not in `subMap`).
///
/// @param root   Tree to render. Must be non-null.
/// @param offset Integer shift applied to ids that survive
///               `subMap`.
/// @param subMap Substitution map (`oldId -> newId`).
/// @return String form with substitutions and shift applied.
std::string treeToStr(const ce::TreeNode1* root, int offset, const std::map<int,int>& subMap);

/// @brief Find the minimum and maximum integer arg ids appearing in
///        `s`.
///
/// @details
/// Scans every `[...]`-bounded integer token. When `s` contains no
/// integer ids the function returns `(INT_MAX, INT_MIN)` — callers
/// expecting a non-empty range should check before consuming.
///
/// @param s Expression text.
/// @return Pair `(min, max)`.
std::pair<int,int> findMinMaxNumbers(const std::string& s);

/// @brief Collect every distinct integer arg id in `s`.
///
/// @details
/// Scans every `[...]`-bounded integer token and deduplicates via
/// `std::set` insertion. Order in the returned set is ascending
/// (the `std::set` ordering invariant).
///
/// @param s Expression text.
/// @return Sorted set of ids.
std::set<int> findAllIds(const std::string& s);

/// @brief Merge `(num1, num2)` into a transitive replacement map.
///
/// @details
/// Equates `num1` and `num2` in `repMap` while preserving any
/// existing equivalences. After the call,
/// `repMap[num1] == repMap[num2]` and any chain of prior
/// equivalences reaching either endpoint is collapsed to the same
/// representative. Used by `defSetsEqual` to track the unifier
/// between two definition-set texts.
///
/// @param repMap Mutable replacement map (in/out).
/// @param num1   First endpoint to equate.
/// @param num2   Second endpoint to equate.
void updateReplacementMap(std::map<int,int>& repMap, int num1, int num2);

/// @brief Test whether two definition-set texts are equal up to a
///        consistent renaming of integer arg ids.
///
/// @details
/// Pairs the two trees position-by-position; whenever both sides
/// carry an integer id at the same node, the pair feeds
/// `updateReplacementMap`. The trees are equal up to renaming iff
/// the resulting map is consistent (no two distinct ids in `ds1`
/// equate to the same id in `ds2`). When the result is `true`,
/// the returned map IS the unifier; when `false`, the map is
/// undefined.
///
/// @param ds1 First definition-set text.
/// @param ds2 Second definition-set text.
/// @return Pair `(equal, unifier)`.
std::pair<bool, std::map<int,int>> defSetsEqual(const std::string& ds1, const std::string& ds2);

/// @brief Subtract `subtractValue` from every integer arg id in
///        `s`, applying `m` as an additional substitution map.
///
/// @details
/// First applies `m` to each integer id, then subtracts
/// `subtractValue`. Useful for shifting a def-set's arg-id space
/// down to start from 1 after a connection step has consumed some
/// ids.
///
/// @param s             Expression text.
/// @param subtractValue Constant to subtract from each surviving
///                      id.
/// @param m             Substitution applied before subtraction.
/// @return Pair `(transformed, newIds)` where `newIds` lists the
///         resulting ids in occurrence order.
std::pair<std::string, std::vector<int>> subtractAndReplaceNumbers(const std::string& s, int subtractValue, const std::map<int,int>& m);

/// @brief Canonicalise the integer arg ids in `s` so they form the
///        contiguous sequence `1, 2, 3, ...` in first-occurrence
///        order.
///
/// @details
/// Walks `s` left-to-right, assigning the next free id (starting at
/// 1) the first time each old id is encountered. Subsequent
/// occurrences of the same old id are mapped consistently.
///
/// @param s Expression text with possibly-sparse integer ids.
/// @return Pair `(transformed, oldIdsInOrder)`.
std::pair<std::string, std::vector<int>> reorderNumbers(const std::string& s);

/// @brief Adjust every def-set text in `argDefSetMap` so they share
///        a contiguous integer-id space.
///
/// @details
/// Maps the union of ids across every value in the map to `1..N`
/// in first-occurrence order, then rewrites every value in-place
/// using the substitution. After the call, no two values use
/// disjoint or overlapping id ranges; the global view is
/// contiguous.
///
/// @param argDefSetMap Mutable map (in/out) of arg name -> def-set
///                     text.
void shiftTogether(std::map<std::string,std::string>& argDefSetMap);

/// @brief Connect two expression sets and return the merge result.
///
/// @details
/// Computes the intersection / extension between two `(name, kind)`
/// expression sets given a connection type, a definition flag, an
/// argument-removal set, and a grooming flag. Used by the
/// string-path expression-merge engine.
///
/// @param set1            First expression set.
/// @param set2            Second expression set.
/// @param connectionType  Type label that drives the merge policy.
/// @param isDefinition    Non-zero when a definition (vs ordinary
///                        statement) is being connected.
/// @param argsToRemove    Args to drop from the merged result.
/// @param afterGrooming   Whether the inputs have already been
///                        through the grooming pass.
/// @return Tuple `(common_map, common_set, success,
///         removed_args)` where `success` is `1` on a clean merge
///         and `0` on rejection.
std::tuple<std::map<std::string,std::string>, std::set<std::pair<std::string,std::string>>, int, std::vector<std::string>>
    connectExpressionSets(
        const std::set<std::pair<std::string,std::string>>& set1,
        const std::set<std::pair<std::string,std::string>>& set2,
        const std::string& connectionType,
        int isDefinition,
        const std::set<std::string>& argsToRemove,
        bool afterGrooming);

/// @brief Extract the substring between the first `[` at or after
///        `startIndex` and its matching `]`.
///
/// @details
/// Bracket matching is balanced — handles nested `[...]` correctly.
/// Returns the bracketed content (without the outer brackets); the
/// empty string is returned if no `[` is found at or after
/// `startIndex`.
///
/// @param s          Source text.
/// @param startIndex Position to begin searching from.
/// @return Bracketed content, or empty string on miss.
std::string extractBetweenBrackets(const std::string& s, size_t startIndex = 0);

/// @brief Find the position of `substring` inside `text`, accepting
///        only matches that are themselves enclosed by `[...]`
///        brackets.
///
/// @details
/// Used by argument-position lookups where matching outside a
/// bracket pair (e.g. inside a head name) would yield a false
/// positive.
///
/// @param text      Source text.
/// @param substring Substring to find.
/// @return `-1` on miss, otherwise the 0-based index of the
///         match.
int findPositionSurrounded(const std::string& text, const std::string& substring);

/// @brief Reorder `lst` so its elements appear in the same order as
///        their first occurrence inside `text`.
///
/// @details
/// Stable-sort by first-occurrence index. Elements not appearing
/// in `text` are placed at the end in their original relative
/// order.
///
/// @param lst  Elements to reorder.
/// @param text Source text whose ordering controls the sort.
/// @return Reordered copy of `lst`.
std::vector<std::string> sortListAccordingToOccurrence(const std::vector<std::string>& lst, const std::string& text);

/// @brief Extract integer-ish strings from `intStrings` ordered by
///        their first occurrence in `bigString`.
///
/// @details
/// Returns those entries of `intStrings` that appear at least once
/// in `bigString`, sorted by their first-occurrence position.
/// Entries absent from `bigString` are dropped.
///
/// @param intStrings Candidate integer strings.
/// @param bigString  Source text whose ordering controls the sort.
/// @return Filtered + reordered list.
std::vector<std::string> findOrderedIntegers(const std::vector<std::string>& intStrings, const std::string& bigString);

/// @brief Replace one occurrence of an integer-ish substring inside
///        a bigger string.
///
/// @details
/// Replacement is single-shot (first match only) so callers can
/// perform a controlled rename without disturbing identically-named
/// later occurrences.
///
/// @param bigString      Source text.
/// @param targetInt      Integer (as string) to find.
/// @param replacementInt Replacement integer (as string).
/// @return New string with one occurrence replaced; original
///         unchanged.
std::string replaceIntegerInString(const std::string& bigString, const std::string& targetInt, const std::string& replacementInt);

/// @brief Subtract `number` from every integer arg id in `expr`
///        that satisfies the `numbersToReplace` filter.
///
/// @details
/// When `replaceAll` is `true`, every integer id is shifted by
/// `-number`. When `replaceAll` is `false`, only ids appearing in
/// `numbersToReplace` are shifted. Used by the post-connect
/// renumber step in `connectExpressionsInt`.
///
/// @param expr               Source expression text.
/// @param number             Constant to subtract.
/// @param numbersToReplace   Selective filter (consulted when
///                           `replaceAll == false`).
/// @param replaceAll         Override the filter and shift every
///                           id.
/// @return Shifted expression text.
std::string subtractNumberFromInts(const std::string& expr, int number, const std::set<int>& numbersToReplace, bool replaceAll);

/// @brief Count the distinct non-identity targets in `mapping`.
///
/// @details
/// Filters out identity entries (`key == value`), then returns the
/// size of the residual values-set. So a mapping that is entirely
/// identity returns 0; a mapping `{"a"->"x", "b"->"y"}` returns 2;
/// a mapping `{"a"->"x", "b"->"x"}` returns 1 (the two non-identity
/// entries share one target).
///
/// @param mapping Substitution map.
/// @return Count of distinct non-identity values.
int getNumberRemovableArgs(const std::map<std::string,std::string>& mapping);

/// @brief Reject mappings that are not "self-rooted" — every target
///        must be reachable from a key equal to itself.
///
/// @details
/// Builds the reverse map `value -> min(key)` and accepts the
/// mapping only when every reverse entry has `min(key) == value`.
/// In effect: every entry `(k, v)` must satisfy `k == v`. Used as
/// a pre-acceptance gate before applying the mapping in
/// `connectExpressions`; substitutions that re-name args (i.e.
/// any non-identity entry) are rejected.
///
/// @param mapping Substitution map to validate.
/// @return `true` when every entry is identity (`k == v`); `false`
///         otherwise.
bool mappingGood(const std::map<std::string,std::string>& mapping);

/// @brief Decide whether a generating batch's cleanup of its theorems
///        folder keeps a file.
///
/// @details
/// Before it writes its lists, the conjecturer empties the batch's
/// theorems folder of the previous batch's products. Two kinds of file
/// outlive that cleanup until the run ends: the run-cumulative theorem
/// records (`theorems.txt`, `compiled_theorems.txt`,
/// `compressed_out_theorems.txt` with every theorem a compression of the
/// run removed, which a later batch's `earlierTheoremKeys` reads, the two
/// externals files, `vacuous_theorems.txt`) and each earlier batch's kept
/// conjecture lists, `conjectures_<tag>.txt` and
/// `filtered_conjectures_<tag>.txt`, which `run_modes._keep_batch_lists`
/// copies after the batch's native run (several batches share one
/// theorems folder, and a later batch rewrites the plain lists). The run
/// start clears the kept lists (`run_modes._setup_theorem_folder`).
///
/// @param name File name inside the theorems folder (no directory part).
/// @return `true` when the cleanup keeps the file; `false` when it
///         removes it.
bool keptByTheoremsFolderCleanup(const std::string& name);

// ============================================================================
// Equivalent literals: candidates, round and merge (D-763)
// ============================================================================

/// @brief The conjecturer's list of the round's candidates: the literal
///        classes, their lemmas and the addon rows (`writeEquivalenceCandidatesFile`).
inline constexpr const char* kEquivalenceCandidatesFile = "equivalence_candidates.txt";

/// @brief The round's conjecture list: the lemmas no earlier batch proved,
///        then the anchor connections the pipeline appends.
inline constexpr const char* kEquivalenceRoundConjecturesFile = "equivalence_round_conjectures.txt";

/// @brief The round's proved rows, written by the round's prover process
///        (`run_modes::writeRoundTheorems`) and read by the merge.
inline constexpr const char* kEquivalenceRoundTheoremsFile = "equivalence_round_theorems.txt";

/// @brief The batch's bridges: every lemma direction the round left
///        unproved, written by the merge (`Conjecturer::mergeEquivalentConjectures`)
///        and protected in the batch's main run until it is proved.
inline constexpr const char* kEquivalenceBridgesFile = "equivalence_bridges.txt";

/// @brief The bridges the merge added to the batch's conjectures as lemma
///        rows (no conjecture states them): the main run proves them without
///        broadcast, for the merge alone (D-770).
inline constexpr const char* kEquivalenceAddedBridgesFile = "equivalence_added_bridges.txt";

/// @brief One premise or the conclusion of a chain of atoms: an atom
///        `(name[args])` or a negated atom.
struct ChainLiteral {
    /// @brief Whether the atom is negated (`!(name[args])`).
    bool negated = false;
    /// @brief The atom's expression.
    std::string name;
    /// @brief The atom's arguments, in slot order.
    std::vector<std::string> args;
};

/// @brief Whether two literals are the same text.
///
/// @details
/// Equal sign, expression and arguments.
///
/// @param a One literal.
/// @param b The other literal.
/// @return True when the two literals read the same.
bool operator==(const ChainLiteral& a, const ChainLiteral& b);

/// @brief The MPL text of a literal.
///
/// @details
/// `(name[a,b])`, with a leading `!` when negated: the spelling of a premise
/// or conclusion in a conjecture row.
///
/// @param literal The literal.
/// @return Its text.
std::string literalText(const ChainLiteral& literal);

/// @brief Read a literal from its text.
///
/// @details
/// The inverse of `literalText`: an optional `!`, then `(`, the name, `[`,
/// the comma-separated arguments, `]` and `)`, with nothing after. Reads the
/// shapes of the candidates file.
///
/// @param text A literal's text.
/// @return The literal.
/// @invariant A text that is not one literal asserts.
ChainLiteral parseLiteralText(const std::string& text);

/// @brief Whether an argument of a shape is a shape variable.
///
/// @details
/// A shape (`Conjecturer::literalShape`) keeps the anchor arguments, which
/// are numbers in a normalized conjecture, and names its variables `x0`,
/// `x1`, ...: an argument is a variable when it is `x` followed by digits.
///
/// @param arg An argument of a shape.
/// @return True for a shape variable.
bool isShapeVariable(const std::string& arg);

/// @brief A batch's counterexample facts as truth values of ground atoms.
///
/// @details
/// Read from the anchor's fact files (`parseFactTable`). Every number of a
/// fact, whatever its copy letter (`i4`, `j4`, `l4`), is written as its
/// decimal value, so `(preorder[N,+,i4,j4])` is the key `preorder[N,+,4,4]`.
struct FactTable {
    /// @brief The largest number of the facts: the largest file suffix.
    int bound = 0;
    /// @brief Per anchor slot (0-based): the value the facts give it, a
    ///        decimal number (`0`, `1`, `2`) or a name (`N`, `+`, `s`).
    std::vector<std::string> anchorValues;
    /// @brief Ground atom `name[args]` → its truth value.
    std::map<std::string, bool> facts;
};

/// @brief Read the truth values of a batch's counterexample facts.
///
/// @details
/// Every non-empty line of every file is an atom or a negated atom, as the
/// counterexample filter's fact join reads them (`CeFactJoin::build`
/// asserts it), and gives its atom's value. An argument made of a letter followed by digits is a number. The
/// first fact of the batch's anchor gives the slot values; every other fact
/// of the anchor gives the same ones. The bound is the largest file suffix.
///
/// @param files `(suffix, lines)` per fact file (`gl::simpleFactsFilesIn`).
/// @param anchorName The batch's anchor, for example `AnchorFTA`.
/// @return The table.
/// @invariant No files, a line that is no atom or negated atom, no fact of
///            the anchor, two facts of the anchor with different values, or
///            an atom true in one line and false in another assert.
FactTable parseFactTable(const std::vector<std::pair<int, std::vector<std::string>>>& files,
                         const std::string& anchorName);

/// @brief One member of a literal class and the two lemmas that tie it to
///        the class's representative.
///
/// @details
/// Shapes are literals over anchor arguments and the variables `x0`, `x1`,
/// ... in first-occurrence order. The correspondence maps member variable
/// `i` to the representative's variable `correspondence[i]`: the two shapes
/// then have the same truth table.
struct EquivalenceMember {
    /// @brief The class's number, from 0.
    int classIndex = 0;
    /// @brief The class's representative, as a shape.
    std::string representative;
    /// @brief The member, as a shape.
    std::string member;
    /// @brief Member variable `i` → representative variable.
    std::vector<int> correspondence;
    /// @brief Whether an earlier batch proved `forward`.
    bool forwardEarlier = false;
    /// @brief The lemma row representative ⇒ member.
    std::string forward;
    /// @brief Whether an earlier batch proved `backward`.
    bool backwardEarlier = false;
    /// @brief The lemma row member ⇒ representative.
    std::string backward;
};

/// @brief Write the candidates file.
///
/// @details
/// One tab-separated line per addon row, `addon<TAB><row>`, then one per
/// member, `member<TAB><class><TAB><representative><TAB><member><TAB>
/// <correspondence><TAB><earlier|round><TAB><forward><TAB><earlier|round>
/// <TAB><backward>`, the correspondence comma-separated.
///
/// @param file The file to write.
/// @param members The classes' members.
/// @param addons The addon rows of the pool, which take no part in the merge.
/// @invariant The file opens and is written completely (asserted).
void writeEquivalenceCandidatesFile(const std::filesystem::path& file,
                                    const std::vector<EquivalenceMember>& members,
                                    const std::set<std::string>& addons);

/// @brief Read the candidates file.
///
/// @details
/// The inverse of `writeEquivalenceCandidatesFile`.
///
/// @param file The file to read.
/// @param addons Receives the addon rows.
/// @return The members, in file order.
/// @invariant A missing file or a line of another shape asserts.
std::vector<EquivalenceMember> readEquivalenceCandidatesFile(const std::filesystem::path& file,
                                                             std::set<std::string>& addons);

/// @brief A conjecture the merge drops, with its reason.
struct MergeDrop {
    /// @brief The dropped row.
    std::string row;
    /// @brief `twin` (another row states the same up to the classes) or
    ///        `lemma` (its conclusion equals a premise up to the classes).
    std::string reason;
    /// @brief The kept row for `twin`; `<representative>|<member>` of the
    ///        class for `lemma`.
    std::string cited;
};

/// @brief The mirror pairs both of whose rows a pool keeps.
///
/// @details
/// A row `source<TAB>mirror` stays when the pool holds both texts; the fold
/// of equal statements and the merge drop the pairs of removed rows.
///
/// @param rows The `mirror_pairs.txt` rows.
/// @param pool The kept conjectures.
/// @return The rows that stay, in their order.
/// @invariant A row without its tab asserts.
std::vector<std::string> pruneMirrorPairRows(const std::vector<std::string>& rows,
                                             const std::set<std::string>& pool);

// ============================================================================
// Main class
// ============================================================================

namespace testing { class Friend; }  // forward declaration for the unit-test access shim.

/// @brief Conjecturer — combinatorial enumeration of candidate
///        theorems for one anchor batch.
///
/// @details
/// Constructed once per batch; load the config, run, write output.
/// Equivalent to Python's legacy `create_expressions_parallel(config)`.
/// Public API is deliberately minimal: construction loads the
/// config and seeds every cache; `run()` does everything else.
///
/// Two execution lanes coexist (int-path / string-path); see the
/// SwDD chapter for the full architecture. The int-path was added
/// during the 100x acceleration campaign
/// ([D-20](../../docs/agentic_swdd/40_decisions.md#d-20)) and is the hot lane.
/// The string-path is retained for final-stage structural checks
/// (pattern matching, mirror generation, reshuffle) where the
/// string form is unavoidable.
///
/// **Thread safety.** The class itself is single-threaded; the
/// hot-path workers (`singleThreadCalculation*`) are driven by a
/// thread pool inside `run()` and read only the immutable post-
/// construction state.
///
/// @see [`docs/agentic_swdd/10_pipeline/02_conjecturer.md`](../../docs/agentic_swdd/10_pipeline/02_conjecturer.md)
///      — full architecture, filter-cascade details, reshuffle
///      pipeline, weaknesses.
/// @see [I-8](../../docs/agentic_swdd/30_invariants.md#i-8),
///      [I-9](../../docs/agentic_swdd/30_invariants.md#i-9),
///      [I-10](../../docs/agentic_swdd/30_invariants.md#i-10),
///      [I-11](../../docs/agentic_swdd/30_invariants.md#i-11) — invariants the
///      conjecturer enforces or relies on.
class Conjecturer {
public:
    /// @brief Construct the conjecturer for one anchor batch.
    ///
    /// @details
    /// Steps performed:
    /// 1. Locate the batch config `gl::batchConfigPath(anchorId)` via
    ///    search-path walk (the same default search list as the
    ///    prover).
    /// 2. Load the JSON via `loadConfiguration`, populating
    ///    `config_`.
    /// 3. Build the `ce::CoreExpressionConfig` adapter
    ///    (`buildCoreExprMapAdapter`) so any shim function
    ///    expecting prover-side compiled expression metadata can
    ///    borrow it.
    /// 4. Build the int-path lookup tables (`buildNameMap`,
    ///    `buildIntExprConfigs`).
    /// 5. Pre-compute the bijection / permutation / binary-sequence
    ///    tables (`createMap`, `createMapAnchor`,
    ///    permutation/binary enumeration) into the immutable
    ///    caches.
    ///
    /// Construction does NOT enumerate conjectures — that is
    /// `run()`'s job. Construction also does not write any output
    /// file.
    ///
    /// @param anchorId Short anchor name (e.g. `"Peano"`,
    ///                 `"Gauss"`, `"IncubatorPeano"`). The
    ///                 `"Anchor"` prefix is prepended internally
    ///                 where the full name is needed.
    /// @pre  The batch config `gl::batchConfigPath(anchorId)` exists and is
    ///       well-formed JSON.
    /// @post `config_`, `anchor_`, `mappingsMap_`,
    ///       `mappingsMapAnchor_`, `binarySeqsMap_`,
    ///       `allPermutations_`, the operator / relation / property
    ///       classifications, the int-path lookup tables, and
    ///       `projectRoot_` are all populated.
    explicit Conjecturer(const std::string& anchorId);

    /// @brief Generate conjectures for the loaded batch and write
    ///        `conjectures.txt` plus the canonical-form / mirror-form
    ///        companion files.
    ///
    /// @details
    /// Walks the `nse` axis from
    /// `parameters.min_number_simple_expressions` to
    /// `parameters.max_number_simple_expressions`; for each `nse`
    /// enumerates candidate combinations, runs them through the
    /// filter cascade, reshuffles survivors into canonical form,
    /// generates mirror variants, and adds the typed second
    /// conjectures (`buildTypedSecondConjecture`). Final write to:
    ///
    /// - `conjectures.txt` — raw survivors.
    /// - `reshuffled_conjectures.txt` — canonical-form survivors.
    /// - `reshuffled_mirrored_conjectures.txt` — mirror variants.
    /// - `mirror_pairs.txt` — the counterexample filter's
    ///   mirror-refutation input.
    ///
    /// Equivalent to Python's `create_expressions_parallel(config)`.
    void run();

    /// @brief Merge the batch's conjectures through the literal classes the
    ///        round proved (`--merge-conjectures <Tag>`).
    ///
    /// @details
    /// Reads the folder's `conjectures.txt`, `mirror_pairs.txt`, the
    /// candidates file the batch's conjecturer wrote and the round's proved
    /// rows. A member whose two lemmas are each proved (by an earlier batch,
    /// or by a round row with the lemma's `equivalenceKey`) is a merge rule
    /// (`provedMergeRules`); `mergeEquivalentRows` then keeps one conjecture
    /// per statement up to the rules. Every lemma direction of a member that
    /// is no merge rule and that no one proved becomes a bridge for the
    /// batch's main run (`bridgeRows`): the pool row with its statement, or
    /// the lemma row appended to the pool. Rewrites `conjectures.txt`
    /// (sorted) and `mirror_pairs.txt` (pairs of kept rows), writes the
    /// bridges to `equivalence_bridges.txt` and those added only as bridges
    /// to `equivalence_added_bridges.txt`, one `[CONJ-MERGE]` line per
    /// dropped row and one `[CONJ-BRIDGE]` line per bridge to the run
    /// diagnostics log and its counts to the run log (D-763,
    /// D-770).
    ///
    /// @param folder The batch's theorems folder (`theoremsFolder`).
    /// @invariant The four input files exist (asserted); the switch
    ///            `equivalence_round` is on and the batch is no incubator.
    void mergeEquivalentConjectures(const std::filesystem::path& folder);

    /// @brief Key shared by every spelling of the same statement.
    ///
    /// @details
    /// Splits a pool conjecture into its anchor, premises and head. A
    /// conjecture that is not a chain of atoms under its anchor keeps
    /// itself as key. Otherwise the key is the smallest text over
    /// every premise order and every input order of the operator atoms
    /// over a declared commutative operator (an atom whose expression
    /// has two inputs, one output and its remaining argument a declared
    /// anchor position), with the non-anchor variables renamed in
    /// first-occurrence order (`x0`, `x1`, ...). When the last premise
    /// is negated and the head is not, the contrapositive (that
    /// premise's atom as head, the negated head as last premise) is
    /// one more spelling: the two state the same disjunction, and one
    /// proved direction licenses the or theorem
    /// (`OrTheoremBuilder::constructOrTheoremsFromPairs`).
    ///
    /// @param conj Pool conjecture text.
    /// @return The key; equal keys mean equal statements.
    /// @pre `commutativeAnchorIds_` is resolved.
    std::string equivalenceKey(const std::string& conj) const;

    /// @brief The members that are merge rules when the rows with the given
    ///        keys are proved.
    ///
    /// @details
    /// A lemma is proved when an earlier batch proved it (its candidates
    /// mark) or @p provedKeys holds its `equivalenceKey`, so its
    /// contrapositive spelling counts too. A member is a merge rule when
    /// both its lemmas are (D-763). The prover asks after each burst that
    /// published a proof whether a rule is new: the proof event the
    /// equivalence merge of the main run waits for (D-770).
    ///
    /// @param members The candidates file's members.
    /// @param provedKeys The keys of the proved rows.
    /// @param proved Out: per member, whether its forward and its backward
    ///        lemma are proved.
    /// @return The indices of the members that are merge rules, ascending.
    std::vector<std::size_t> mergeRuleMembers(const std::vector<EquivalenceMember>& members,
                                              const std::set<std::string>& provedKeys,
                                              std::vector<std::pair<bool, bool>>& proved) const;

    /// @brief The conjectures the batch's main run retires through the merge
    ///        rules its session's proofs completed.
    ///
    /// @details
    /// The merge before the run uses the classes the round proved both ways
    /// (and the earlier batches). The main run may prove a missing direction
    /// later, a bridge among them (D-770): after every burst
    /// whose proofs complete a rule (`mergeRuleMembers`), the rules are
    /// computed again from @p roundTheorems and @p provedRows
    /// (`provedMergeRules`). When no rule is new, nothing is retired. When
    /// one is, every row of @p open that the merge can read (a chain of
    /// atoms of the batch's expressions) gets its keys under the new rules
    /// (`mergeSpellings`); a row is touched when its keys or its stated
    /// lemma differ from those under the rules before the run. Rows that
    /// share a key form groups (union over all keys); a group with a touched
    /// row is acted on: when one of its keys is a key of a proved row, every
    /// row of the group is covered and retires (`twin`, citing the proved
    /// row); otherwise the row with the fewest premises, then the most
    /// literals already in representative spelling, then the smallest text
    /// stays and the others retire (`twin`, citing it). A touched row whose
    /// mapped conclusion equals a mapped premise retires as `lemma`. Rows
    /// the merge cannot read take no part. The caller leaves protected rows
    /// out of @p open and guards the negated-head siblings
    /// (`Prover::runIntermittentEquivalenceMerge`).
    ///
    /// @param open The open conjectures of the session, as registered.
    /// @param provedRows The rows the session published so far.
    /// @param members The candidates file's members.
    /// @param roundTheorems The rows the round proved.
    /// @return The rows to retire, in @p open order, with their reasons.
    std::vector<MergeDrop> sessionMerge(const std::vector<std::string>& open,
                                     const std::vector<std::string>& provedRows,
                                     const std::vector<EquivalenceMember>& members,
                                     const std::vector<std::string>& roundTheorems) const;

    /// @brief The batch's theorems folder below the output root.
    ///
    /// @details
    /// The folder the config names (`theorems_folder`), `theorems` when it
    /// names none (`gl::outputFolder`): where `run` writes its lists and the
    /// merge reads them.
    ///
    /// @return The folder.
    std::filesystem::path theoremsFolder() const;

private:
    /// @brief Test-only access shim. Defined inside
    ///        `test_conjecturer.cpp`; production code never
    ///        references it. The friend declaration grants the
    ///        unit-test suite access to private methods (filters,
    ///        int-path encode/decode, `createMap*` statics, etc.)
    ///        without widening the public surface.
    friend class ::conj::testing::Friend;

    // ---- Immutable after construction (thread-safe to share) ----

    /// @brief Loaded per-batch config record.
    ConfigurationData config_;

    /// @brief Description record for the anchor expression itself
    ///        (looked up from `config_.data` by name).
    ExpressionDescription anchor_;

    /// @brief Pre-computed bijections for non-anchor combine.
    MappingsMap mappingsMap_;

    /// @brief Pre-computed bijections for anchor-attach connections.
    MappingsMap mappingsMapAnchor_;

    /// @brief Pre-computed binary sign sequences for negation
    ///        enumeration in `connectExpressionsInt`.
    BinarySeqsMap binarySeqsMap_;

    /// @brief Pre-computed permutations consumed by reshuffle.
    PermutationsMap allPermutations_;

    /// @brief Names of expressions classified as operators (both
    ///        `input_args` AND `output_args` non-empty).
    std::vector<std::string> operators_;

    /// @brief Names of expressions classified as relations
    ///        (2 `input_args` AND no `output_args`).
    std::vector<std::string> relations_;

    /// @brief Names of expressions classified as properties
    ///        (1 `input_arg` AND no `output_args`).
    std::vector<std::string> properties_;

    /// @brief Adapter for shim functions that need
    ///        `ce::CoreExpressionConfig`. One entry per expression
    ///        name; populated by `buildCoreExprMapAdapter`.
    ce::CoreExpressionMap coreExprMap_;

    /// @brief Resolved project root (for theorem-file output).
    ///        Computed in the constructor from `argv[0]`.
    std::filesystem::path projectRoot_;

    // ---- Int-path data (immutable after construction) ----

    /// @brief Bidirectional name <-> id map for every expression
    ///        name and def-set text appearing in `config_.data`.
    ///        Populated by `buildNameMap`.
    ConjNameMap nameMap_;

    /// @brief Encoded anchor expression buffer.
    IntConjBuf anchorInt_;

    /// @brief Encoded anchor def-set map.
    IntDefSetMap anchorDefSetsInt_;

    /// @brief 1-based anchor positions of the declared commutative
    ///        operators (`ConfigurationParameters::commutative_operators`),
    ///        ascending. Filled by `resolveCommutativeOperators`.
    std::vector<int16_t> commutativeAnchorIds_;

    /// @brief 1-based anchor position of each declared operator's unit, by
    ///        the operator's 1-based anchor position
    ///        (`ConfigurationParameters::operator_units`). Filled by
    ///        `resolveOperatorConstants`.
    std::map<int, int> operatorUnits_;

    /// @brief 1-based anchor position of each declared operator's zero, by
    ///        the operator's 1-based anchor position
    ///        (`ConfigurationParameters::operator_zeros`). Filled by
    ///        `resolveOperatorConstants`.
    std::map<int, int> operatorZeros_;

    /// @brief What an expression says of an argument that is an object no
    ///        relation names.
    ///
    /// @details
    /// One entry per argument position, in the expression's interface
    /// order. `falseFor[j]`: the expression is false whenever argument `j`
    /// is such an object, whatever the other arguments are. `trueFor[j]`:
    /// it is then true. An argument may be neither. Filled for every
    /// expression of the batch by `computeUnrelatedArguments`.
    struct UnrelatedObjectArguments {
        /// @brief Per position: the expression is false for such an object there.
        std::vector<bool> falseFor;
        /// @brief Per position: the expression is true for such an object there.
        std::vector<bool> trueFor;
    };

    /// @brief `UnrelatedObjectArguments` of every expression of the batch
    ///        configuration, by name. Filled at construction.
    std::map<std::string, UnrelatedObjectArguments> unrelatedArguments_;

    /// @brief nameMap ids of the entries in `operators_`.
    std::vector<int16_t> operatorNameIds_;

    /// @brief nameMap ids of the entries in `relations_`.
    std::vector<int16_t> relationNameIds_;

    /// @brief Compact per-expression config record indexed densely
    ///        by nameId.
    ///
    /// @details
    /// One entry per expression name. Stores arity, count cap,
    /// handle id, size caps while building / finished, min size,
    /// and the input / output argument index lists as fixed-size
    /// int16_t arrays so a hot-path filter can fetch the record
    /// with a single indexed read.
    struct IntExprConfig {
        /// @brief Owning nameMap id.
        int16_t nameId = 0;

        /// @brief Argument count.
        int16_t arity = 0;

        /// @brief Cap on copies per conjecture.
        int16_t maxCountPerConj = 0;

        /// @brief nameMap id of the handle string.
        int16_t handleId = 0;

        /// @brief Size cap while candidates grow
        ///        (`max_size_expression_building`).
        int16_t maxSizeExprBuilding = 0;

        /// @brief Size cap of the finished conjecture
        ///        (`max_size_expression_finished`).
        int16_t maxSizeExprFinished = 0;

        /// @brief Minimum size cap.
        int16_t minSizeExpr = 1;

        /// @brief 0-based input-arg positions.
        int16_t indicesInputArgs[gl::ExecutionParameters::MAX_ARITY];

        /// @brief Active entries in `indicesInputArgs`.
        int16_t numInputArgs = 0;

        /// @brief 0-based output-arg positions.
        int16_t indicesOutputArgs[4];

        /// @brief Active entries in `indicesOutputArgs`.
        int16_t numOutputArgs = 0;

        /// @brief Definition-set `nameMap_` id of argument position
        ///        `i` (the `definition_sets` key `i + 1`).
        int16_t positionDefSetId[gl::ExecutionParameters::MAX_ARITY];

        /// @brief Combinable flag (0 or 1) of argument position `i`.
        int16_t positionCombinable[gl::ExecutionParameters::MAX_ARITY];

        /// @brief Connectable flag (0 or 1) of argument position `i`.
        int16_t positionConnectable[gl::ExecutionParameters::MAX_ARITY];

        /// @brief Bit `i` set when `definition_sets` has the key `i + 1`.
        uint32_t positionPresent = 0;

        /// @brief Every `definition_sets` key is a decimal position.
        ///        `reshuffleInt` requires it: the string path adds
        ///        other keys to its definition-set maps, the integer
        ///        map has no place for them.
        bool positionKeysOnly = true;

        /// @brief The leaf text `"(" + name + "["` contains the anchor
        ///        handle — the condition under which `reshuffle` pins
        ///        a chain entry at permutation position 0.
        bool leafHasAnchorHandle = false;

        /// @brief Bit `k` set when argument position `i` may take the
        ///        anchor's `k`-th argument (`slot_values`; every anchor
        ///        argument when the slot has no value rule).
        uint32_t slotAnchorValues[gl::ExecutionParameters::MAX_ARITY];

        /// @brief Argument position `i` may hold a variable of the
        ///        conjecture (false under an `only` rule).
        bool slotVariableAllowed[gl::ExecutionParameters::MAX_ARITY];

        /// @brief Argument position `i` holds the same object in every
        ///        atom of this MPL in one conjecture (`uniform_slots`).
        bool slotUniform[gl::ExecutionParameters::MAX_ARITY];
    };

    /// @brief What the slot rules let each open argument of one connected
    ///        chain become at the anchor step.
    ///
    /// @details
    /// Indexed by the chain's own argument ids (before the anchor step
    /// shifts them past the anchor's). Filled by `anchorSlotDomainsInt` and
    /// read by `makeAllConnectionMapsInt`, which then builds only the
    /// anchor maps whose every assignment the slot rules admit.
    struct AnchorSlotDomains {
        /// @brief Bit `k` set when the argument may become the anchor's
        ///        `k`-th argument.
        uint32_t anchorValues[MAX_CONJ_ARGS * 2];

        /// @brief The argument may stay a variable of the conjecture.
        bool mayStayOpen[MAX_CONJ_ARGS * 2];
    };

    /// @brief Per-expression config table indexed by nameId.
    ///        Populated by `buildIntExprConfigs`.
    std::vector<IntExprConfig> intExprConfigs_;

    /// @brief Per-defSetId combinable cap from
    ///        `parameters.max_values_for_def_sets`.
    std::vector<int16_t> maxForDefSets_;

    /// @brief Per-defSetId uncombinable cap from
    ///        `parameters.max_values_for_uncomb_def_sets`.
    std::vector<int16_t> maxForUncombDefSets_;

    /// @brief Per-defSetId prior-connection cap.
    std::vector<int16_t> maxForDefSetsPrior_;

    /// @brief Per-defSetId complexity cap while building.
    std::vector<int16_t> maxComplexityAnchorConn_;

    // ---- Configuration loading ----

    /// @brief Locate and parse `Config<anchorId>.json`.
    ///
    /// @details
    /// Builds the full `ConfigurationData` record including the
    /// regex compilation for `patterns_to_exclude` and
    /// `only_in_head_patterns`. Uses `nlohmann::ordered_json` for
    /// the first parse so the JSON key order in `expressionOrder`
    /// survives — downstream enumeration walks expressions in
    /// author order for deterministic conjecture sequences.
    ///
    /// @param anchorId Short anchor name.
    /// @return Populated `ConfigurationData`.
    /// @pre  Config file present on the search path.
    ConfigurationData loadConfiguration(const std::string& anchorId);

    /// @brief Build the `coreExprMap_` adapter shim from
    ///        `config_.data`.
    ///
    /// @details
    /// One-to-one projection: every `ExpressionDescription` produces
    /// a `ce::CoreExpressionConfig` that downstream shim functions
    /// (originally written against the prover's compiled-config
    /// record shape) consume without further translation.
    void buildCoreExprMapAdapter();

    // ---- Pre-computation ----

    /// @brief Pre-compute every injective mapping of arity `2..N`
    ///        from `[1..p]` -> `[1..q]` for every `(p, q)` cross
    ///        product within the size budget.
    ///
    /// @details
    /// Built once during construction; consumed read-only by
    /// `makeAllConnectionMaps` / `makeAllConnectionMapsInt` in the
    /// hot path. Memory footprint scales combinatorially in `N`;
    /// the current production batches use `N <= 5` so the table
    /// fits comfortably in a few MB.
    ///
    /// @param N Maximum arity to enumerate.
    /// @return `MappingsMap[size][(p, q)]` -> list of injections.
    static MappingsMap createMap(int N);

    /// @brief Pre-compute anchor <-> expression argument
    ///        permutation tables.
    ///
    /// @details
    /// Cartesian product over `T \subseteq S` with `targets^|T|`
    /// images per subset. For `AnchorIncubator` with its 7
    /// `(1)`-typed slots `leftMax = 7`; `rightMax` is the max over
    /// def-sets of `(uncomb + comb)` values from the per-batch
    /// config.
    ///
    /// @warning `rightMax > 3` causes RAM explosion: millions of
    ///          permutation dicts materialise. There is no assert
    ///          currently — see SwDD `OPEN-8`. Keep
    ///          `parameters.max_values_for_def_sets` plus
    ///          `parameters.max_values_for_uncomb_def_sets` so that
    ///          their per-type maximum sum stays at most 3. Adding
    ///          the assert is recommended; doing so is a Rule-8
    ///          architectural touch and is currently deferred.
    ///
    /// @param leftMax  Anchor-side slot count.
    /// @param rightMax Candidate-side slot count.
    static MappingsMap createMapAnchor(int leftMax, int rightMax);

    /// @brief Compute the maximum anchor-slot id over the loaded
    ///        config; used as `leftMax` for `createMapAnchor`.
    int determineLeftSideBoundary() const;

    /// @brief Compute the maximum candidate-slot id (sum of `uncomb
    ///        + comb` per type) over the loaded config; used as
    ///        `rightMax` for `createMapAnchor`. Result must stay
    ///        <= 3 to avoid RAM explosion (SwDD `OPEN-8`).
    int determineRightSideBoundary() const;

    // ---- Expression parsing & arg maps ----

    /// @brief Walk `expr` and extract every arg name with its
    ///        definition-set type, combinable flag, and connectable
    ///        flag.
    ///
    /// @details
    /// Pure walk: descends into nested `(>[...])` quantifier blocks,
    /// pulls every `name[arg0, arg1, ...]` token, and looks up the
    /// def-set tuple for each arg position via `coreExprMap_`. The
    /// returned `DefSetMap` is the canonical input to every
    /// string-path filter and to the encoders that produce the
    /// int-path twin.
    ///
    /// @param expr Expression text in numbered-variable form.
    /// @return `DefSetMap` keyed by arg name (as string). Empty
    ///         when `expr` carries no recognised expression.
    DefSetMap findArgMap(const std::string& expr) const;

    /// @brief Legacy reshuffle predecessor: rename bound variables
    ///        in `expr` to canonical `1..N` ids in first-occurrence
    ///        order.
    ///
    /// @details
    /// Largely superseded by `reshuffle` but retained because some
    /// callers still consume its returned `(text, defSets,
    /// renameMap)` triple directly.
    ///
    /// @param expr Source expression.
    /// @param deep Whether to descend into nested existence heads.
    /// @return Tuple `(renamed, defSets, renameMap)`.
    std::tuple<std::string, DefSetMap, std::map<std::string,std::string>>
        renameVariablesInExpr(const std::string& expr, bool deep) const;

    // ---- Expression connection ----

    /// @brief String-path: merge two expressions via a substitution
    ///        map and a binary-sign vector.
    ///
    /// @details
    /// `subMap` carries the bijection between a subset of `map1`'s
    /// args and a subset of `map2`'s args; `binaryList` carries one
    /// sign bit per merge slot to enumerate negation variants.
    /// `connectToAnchor` toggles whether the second expression is
    /// the anchor (uses `mappingsMapAnchor_` instead of
    /// `mappingsMap_`). String-path twin of `connectExpressionsInt`;
    /// the int lane is the hot path and is byte-equivalent in
    /// output.
    ///
    /// @param expr1            First expression.
    /// @param expr2            Second expression (or anchor).
    /// @param map1             First expression's def-set map.
    /// @param map2             Second expression's def-set map.
    /// @param subMap           Bijection between subset args.
    /// @param binaryList       Per-slot sign bits.
    /// @param connectToAnchor  Toggle anchor-attach mode.
    /// @return Tuple `(success, mergedExpr, mergedDefSets)`.
    std::tuple<bool, std::string, DefSetMap>
        connectExpressions(const std::string& expr1, const std::string& expr2,
                          const DefSetMap& map1, const DefSetMap& map2,
                          const std::map<std::string,std::string>& subMap,
                          const std::vector<int>& binaryList, bool connectToAnchor) const;

    /// @brief String-path: enumerate every valid connection map
    ///        between the args of `map1` and `map2`.
    ///
    /// @details
    /// Uses `mappingsMap` (or `mappingsMapAnchor_` when `withAnchor`
    /// is true). One entry in the returned vector becomes the
    /// `subMap` argument of a subsequent `connectExpressions` call.
    ///
    /// @param map1         First def-set map.
    /// @param map2         Second def-set map.
    /// @param withAnchor   Toggle anchor-attach mode.
    /// @param mappingsMap  Pre-computed bijection table.
    /// @return All valid connection maps.
    std::vector<std::map<std::string,std::string>>
        makeAllConnectionMaps(const DefSetMap& map1, const DefSetMap& map2,
                             bool withAnchor, const MappingsMap& mappingsMap) const;

    // ---- Validation filters ----

    /// @brief First-pass structural sanity check on `expr`.
    ///
    /// @details
    /// Cheap gate the conjecturer applies before per-conjecture
    /// filters. Catches malformed expression shapes that would
    /// trip up downstream filters.
    bool exprGood(const std::string& expr) const;

    /// @brief Second-pass structural sanity check, given an `nse`
    ///        depth and the candidate's connected-arg map.
    ///
    /// @details
    /// Final survivor gate at the string-path level — combines
    /// numeric-arg contiguity, per-type combinable / uncombinable
    /// caps, and operator-block accounting. String-path twin of
    /// `exprGood2Int`.
    bool exprGood2(const std::string& expr, int nse, const DefSetMap& connectedMap) const;

    /// @brief Per-expression occurrence-count cap.
    ///
    /// @details
    /// For each registered expression name, counts how many times
    /// its handle appears in `expr`; rejects when any count
    /// exceeds the per-expression `max_count_per_conjecture` cap
    /// from `config_.data`. String-path twin of `numbersGoodInt`.
    /// Despite the name, this is a count-cap check, not an
    /// arg-id contiguity check.
    bool numbersGood(const std::string& expr) const;

    /// @brief Reject when the def-set type assigned to any arg is
    ///        inconsistent across positions, OR when the number of
    ///        combinable / uncombinable args of a given type
    ///        exceeds its config cap. String-path twin of
    ///        `checkDefSetsInt`.
    bool checkDefSets(const DefSetMap& argMap) const;

    /// @brief Reject when any def-set type's complexity exceeds
    ///        the configured cap while building.
    ///
    /// @details
    /// Consults
    /// `parameters.max_complexity_if_anchor_parameter_connected_building`.
    /// String-path twin of `checkComplexityLevelInt`.
    bool checkComplexityLevelForDefSets(const DefSetMap& argMap, int complexityLevel) const;

    /// @brief Pre-equality-emission qualification check on a head
    ///        expression.
    ///
    /// @details
    /// Used before letting `(=[...])` into a candidate's head
    /// position; rejects equalities among un-typed positions and
    /// other ill-formed cases that would slip past the more general
    /// filters.
    bool qualifiedForEquality(const std::string& expr) const;

    /// @brief Validate every operator-headed sub-expression in
    ///        `expression`.
    ///
    /// @details
    /// Skipped when `anchorAttached` is false on the `nse = 1`
    /// path — operator-output binding cannot be established with
    /// only one expression. See SwDD chapter `02_conjecturer.md`
    /// section *Operator head vs relation head*.
    bool evaluateOperatorExprs2(const std::string& expression, bool anchorAttached) const;

    /// @brief Collect operator-headed sub-expressions inside
    ///        `expr`. Pure walk over the expression tree.
    std::vector<std::string> extractOperatorExpressions(const std::string& expr) const;

    /// @brief Reject when `expression` matches an entry on
    ///        `config_.prohibited_combinations` (per-batch block
    ///        list).
    bool checkProhibitedCombinations(const std::string& expression) const;

    /// @brief Reject when the head of `conjecture` is on
    ///        `config_.prohibited_heads`. String-path twin of
    ///        `prohibitedHeadsGoodInt`.
    bool prohibitedHeadsGood(const std::string& conjecture) const;

    /// @brief Reject repeated `(1)`-typed digit arguments within an atom.
    ///
    /// @details Set and operation parameters may repeat after anchor connection.
    /// Incubator atoms permit repeated digit values except in equality. The
    /// configured slot type determines eligibility, independently of findDigitArgs.
    ///
    /// @param conjecture Candidate implication chain or atom; empty text has no arguments.
    /// @return True when every checked atom satisfies digit-argument uniqueness.
    /// @invariant Equality with identical operands remains excluded in every mode.
    /// @see controlEquality; I-257.
    bool countArgumentsFilter(const std::string& conjecture) const;

    /// @brief Reject when `conjecture` matches any compiled regex
    ///        in `config_.patterns_to_exclude`.
    bool patternInConjecture(const std::string& conjecture) const;

    /// @brief Reject when an `only_in_head` pattern matches outside
    ///        the head position of `conjecture`.
    bool onlyInHeadGood(const std::string& conjecture) const;

    /// @brief Reject if appending `newExpr` to `conjecture` would
    ///        push any per-operator complexity over its config cap.
    ///        String-path twin of `checkComplexityPerOpInt`.
    bool checkConjectureComplexityPerOperator(const std::string& conjecture, const std::string& newExpr) const;

    /// @brief Reject if `conjecture` is below the per-expression
    ///        minimum-size threshold (`min_size_expression`).
    bool checkMinSizeExpression(const std::string& conjecture) const;

    /// @brief Operator-head-specific validity check.
    ///
    /// @details
    /// Skipped on the `nse = 1` path because a single expression
    /// cannot consume an operator's output binding.
    bool checkInputVariablesTheoremOperatorHead(const std::string& theorem) const;

    /// @brief Enforce input-variable ordering across the chain to
    ///        suppress trivially-rearranged conjectures.
    ///
    /// @details
    /// Uses 13 sub-helpers (`findDigitArgs`, `getLeftRight`,
    /// `getRightChain`, `getLeftRightChains`, `getOperatorId`,
    /// `checkInputVariablePosition`, `removeOutputs`,
    /// `checkTautology`, `checkFunctions`, `onlyOneOperator`,
    /// `findEntryArgs2`, `getTertiaries`, `checkTertiaries`) to
    /// walk the chain and verify the ordering invariant.
    ///
    /// @invariant [I-10](../../docs/agentic_swdd/30_invariants.md#i-10) — bound
    ///            variables appear left-to-right in input-arg
    ///            positions.
    bool checkInputVariablesOrder(const std::string& theorem) const;

    /// @brief Equality-head canonicalisation guard.
    ///
    /// @details
    /// Rejects descending-ordered positive equality `(=[a, b])`
    /// with `stoi(a) > stoi(b)` so that the symmetric pair has
    /// only one orientation in the output set. Forwards to
    /// `countArgumentsFilter` (the AND-combine at the bottom),
    /// which provides the I-8 enforcement via its digit-argument
    /// uniqueness rule — `(=[x, x])` is rejected because the two args
    /// are identical, not because `controlEquality` itself spots
    /// the trivial form. See SwDD chapter `02_conjecturer.md`
    /// section *controlEquality* for the D-21 -> D-23 history.
    ///
    /// @invariant [I-8](../../docs/agentic_swdd/30_invariants.md#i-8) — trivial
    ///            equality forbidden in head; enforced via
    ///            `countArgumentsFilter`.
    bool controlEquality(const std::string& conjecture) const;

    /// @brief Pre-connection per-type cap.
    ///
    /// @details
    /// Reject when the union of candidate args from both sides
    /// would exceed the configured prior-connection cap. Consults
    /// `parameters.max_values_for_def_sets_prior_connection`.
    /// String-path twin of `checkDefSetsPriorInt`.
    bool checkDefSetsPriorToConnection(const DefSetMap& argsStatement, const DefSetMap& argsGrowingTheorem) const;

    // ---- Sub-functions for checkInputVariablesOrder ----

    /// @brief Collect every "digit" arg id appearing in `theorem`.
    ///
    /// @details
    /// A digit arg is a bound variable that will appear in the
    /// rendered output as a numeric token (1, 2, ...). The
    /// returned set drives the ordering checks in
    /// `checkInputVariablesOrder`.
    std::set<std::string> findDigitArgs(const std::string& theorem) const;

    /// @brief Walk a chain from a chosen `expression` and partition
    ///        the visited digit args into left-side and right-side
    ///        contributions.
    ///
    /// @param chain      Chain entries.
    /// @param expression Anchor entry to walk from.
    /// @param digits     Digit args to consider.
    /// @param counter    Recursion depth tracker.
    /// @param visited    Mutable set of already-visited entries.
    /// @return Pair `(leftDigits, rightDigits)`.
    std::pair<std::set<std::string>, std::set<std::string>>
        getLeftRight(const std::vector<std::string>& chain,
                     const std::string& expression,
                     const std::set<std::string>& digits, int counter,
                     std::set<std::string>& visited) const;

    /// @brief Compute the right-side sub-chain reachable from
    ///        `head`, marking visited entries to prevent
    ///        re-traversal.
    std::vector<std::string>
        getRightChain(const std::vector<std::string>& chain,
                      const std::string& head, std::set<std::string>& visited) const;

    /// @brief Split `chain` into its left and right subchains
    ///        relative to the conjecture's outer implication.
    std::pair<std::vector<std::string>, std::vector<std::string>>
        getLeftRightChains(const std::vector<std::string>& chain) const;

    /// @brief Build an operator-skeleton string for `expr`.
    ///
    /// @details
    /// Returns the empty string when `expr`'s core expression is not
    /// on the operators list (e.g. `(in[1, 2])` -> `""`). For an
    /// operator-headed expression like `(in2[1, 2, 3])`, returns
    /// the expression with every input/output arg replaced by an
    /// empty string — leaving a "skeleton" that the caller uses to
    /// compare operator usage across chain entries. Despite the
    /// name, this is NOT the bare expression name.
    std::string getOperatorId(const std::string& expr) const;

    /// @brief Check that input-variable positions in `chain`
    ///        respect the canonical left-to-right order over
    ///        `digits`.
    bool checkInputVariablePosition(const std::vector<std::string>& chain,
                                    const std::set<std::string>& digits) const;

    /// @brief Drop output-arg indices from each entry in `chain`.
    /// @return Collapsed chain text with only input args
    ///         preserved.
    std::string removeOutputs(const std::vector<std::string>& chain) const;

    /// @brief Reject a conjecture whose left and right subchains
    ///        are identical modulo bound-var renaming.
    bool checkTautology(const std::vector<std::string>& leftChain, const std::vector<std::string>& rightChain) const;

    /// @brief Reject a chain whose function-position usage violates
    ///        the conjecturer's well-formedness rules.
    bool checkFunctions(const std::vector<std::string>& chain) const;

    /// @brief Test whether `chain` carries exactly one operator
    ///        expression (used as a special-case relaxation gate
    ///        in `checkInputVariablesOrder`).
    bool onlyOneOperator(const std::vector<std::string>& chain) const;

    /// @brief Compute the closure of input args reachable from
    ///        position `index`, threading through output-arg
    ///        bindings.
    ///
    /// @param inputArgsList   Per-position input-arg lists.
    /// @param outputArgsList  Per-position output-arg lists.
    /// @param index           Starting position.
    /// @param visited         Mutable visit-tracking set for cycle
    ///                        prevention.
    /// @return Closure of reachable input args.
    std::set<std::string> findEntryArgs2(
        const std::vector<std::vector<std::string>>& inputArgsList,
        const std::vector<std::vector<std::string>>& outputArgsList,
        int index, std::set<int>& visited) const;

    /// @brief Whether a conjecture's operator atoms form one term
    ///        structure: one group, two atoms joined when they share a
    ///        node.
    ///
    /// @details
    /// The nodes of an operator atom are its input and output arguments,
    /// variables and constants alike (`x`, `y`, `z` of `x + y = z`, or
    /// `x` and `1` of `s(x) = 1`); its operation or set slot is no node.
    /// Two arguments that a positive equality premise identifies count as
    /// one node, since the premise only renames a variable or names a
    /// constant. Two terms that share no node (`x + y = z`, `u + v = w`)
    /// are related only through relations between their parts; such a
    /// conjecture combines statements about one term each through an
    /// intermediate term, and the counterexample filter must enumerate
    /// every pair of the two terms' instances in its model. Called by
    /// `evaluateOperatorExprs2` once the anchor is attached
    /// (D-760).
    ///
    /// @param atomNodes   The nodes of each operator atom, one list per
    ///                    atom.
    /// @param identified  Argument pairs that a positive equality premise
    ///                    identifies.
    /// @return `true` when the atoms form at most one group; `false` when
    ///         two atoms are not joined through shared nodes.
    /// @see evaluateOperatorExprs2
    static bool operatorTermsConnected(
        const std::vector<std::vector<std::string>>& atomNodes,
        const std::vector<std::pair<std::string, std::string>>& identified);

    /// @brief Collect tertiary (third-tier) bound variables from
    ///        `chain` (those not directly cited in the head's
    ///        input positions).
    std::set<std::string> getTertiaries(const std::vector<std::string>& chain) const;

    /// @brief Check tertiary-variable compatibility between left
    ///        and right subchains; backstop for `checkTautology`.
    bool checkTertiaries(const std::vector<std::string>& leftChain, const std::vector<std::string>& rightChain) const;

    // ---- Reshuffling & mirroring ----

    /// @brief Canonicalise a conjecture into its `conjectures.txt` /
    ///        `reshuffled_conjectures.txt` form.
    ///
    /// @details
    /// Pipeline (per SwDD chapter `02_conjecturer.md` section
    /// *Reshuffle pipeline*):
    /// 1. Flat-walk rename — first-occurrence numbering of the
    ///    arg-id space.
    /// 2. Contiguous-arg renumber post-connect — drop holes left
    ///    by `connectExpressionsInt`'s subMap.
    /// 3. Anchor position-0 pin — anchor args are never permuted.
    ///
    /// Each stage's output feeds the next; skipping any stage
    /// produces drift in the canonical form vs the `_mirrored`
    /// companion.
    ///
    /// @param expr Source expression.
    /// @param deep Passed to the `renameVariablesInExpr` fallback.
    /// @return Tuple `(canonical, defSets, renameMap)`.
    std::tuple<std::string, DefSetMap, std::map<std::string,std::string>>
        reshuffle(const std::string& expr, bool deep) const;

    /// @brief Build the mirror variant of a reshuffled conjecture.
    ///
    /// @details
    /// The mirror swaps left and right of the implication; for
    /// equality heads the mirror is the symmetric orientation.
    /// `anchorFirst` toggles whether the anchor lands at position
    /// 0 of the result (used when the caller has not yet anchor-
    /// pinned).
    ///
    /// @invariant [I-9](../../docs/agentic_swdd/30_invariants.md#i-9) — a
    ///            mirror survives only if it differs from its
    ///            source after both pass through `reshuffle`.
    std::string createReshuffledMirrored(const std::string& expr, bool anchorFirst = false) const;

    /// @brief Test whether a conjecture consists exclusively of plain
    ///        operator applications, anchor exempt.
    ///
    /// @details
    /// Disintegrates `expr` into its full premise chain plus head via
    /// `ce::disintegrateImplication` and checks every constituent:
    /// the anchor premise (core name equal to `config_.getAnchorName()`)
    /// is exempt; every other premise and the head must be a plain,
    /// non-negated operator application — an expression whose core name
    /// is in `operators_` (entries with both input and output
    /// arguments). Equality elements, `or0` / existence shapes, nested
    /// implication elements, and negated elements all fail the test.
    ///
    /// Negation is detected on the element string itself
    /// (`elem[0] == '!'`), never via the extracted core name, because
    /// `ce::extractExpression` strips the `!(...)` wrapper and would
    /// report the inner operator for a negated element.
    ///
    /// This is the emission gate for `mirror_pairs.txt`: the CE
    /// filter's mirror-refutation heuristic applies only to
    /// operator-only conjectures (see
    /// [D-229](../../docs/agentic_swdd/40_decisions.md#d-229)).
    ///
    /// @param expr Conjecture in canonical pool form.
    /// @return `true` when every non-anchor constituent is a plain
    ///         operator application.
    bool consistsOnlyOfOperators(const std::string& expr) const;

    /// @brief Build the `mirror_pairs.txt` rows from the captured
    ///        source→mirror map.
    ///
    /// @details
    /// Iterates `capturedPairs` in ascending source order (the
    /// `std::map` iteration order — deterministic output) and keeps
    /// only rows whose source passes `consistsOnlyOfOperators`. Each
    /// kept row is emitted as `source + "\t" + mirror`. Both strings
    /// are byte-identical to their `conjectures.txt` lines because the
    /// capture sites in `run()` record them at pool admission, before
    /// any further mutation. An empty mirror is a capture-site bug,
    /// not a defined case — asserted.
    ///
    /// @param capturedPairs Source-conjecture → mirror-conjecture map
    ///                      captured at the pool-admission sites.
    /// @return Tab-separated rows for `mirror_pairs.txt`, source-sorted.
    /// @see consistsOnlyOfOperators — the emission gate.
    std::vector<std::string> buildMirrorPairRows(
        const std::map<std::string, std::string>& capturedPairs) const;

    /// @brief Count `(>[` operator-block headers in `s`. Equivalent
    ///        to the conjecture's complexity level. String-path
    ///        twin of `countOperatorOccurrencesInt`.
    int countOperatorOccurrences(const std::string& s) const;

    /// @brief Test whether `fullExpr` is an operator atom whose
    ///        output argument is the variable `headExpr`.
    ///
    /// @details
    /// `createReshuffledMirrored` uses it to find the premise that
    /// produces the head's output variable.
    ///
    /// @param fullExpr One atom of the conjecture.
    /// @param headExpr Variable id (as string) at the head
    ///                 operator's output position.
    /// @return `true` when `fullExpr` is an operator atom with that
    ///         variable at its output position.
    bool staysOutputVariable(const std::string& fullExpr, const std::string& headExpr) const;

    // ---- Worker functions ----

    /// @brief String-path worker: combine `statement` with
    ///        `growingTheorem` and emit `(connected,
    ///        anchor-attached, reshuffled, mirrored)` lists.
    ///
    /// @details
    /// Drives the per-candidate string-path filter cascade. Mirror
    /// of `singleThreadCalculationInt` on the int path. Both paths
    /// must agree on output (see `worker_*` test category for the
    /// int-vs-string identity check on a fixed candidate).
    ///
    /// @param statement           First input expression.
    /// @param growingTheorem      Second input expression (the
    ///                            partial theorem being grown).
    /// @param nseStatement        Number of simple expressions in
    ///                            `statement`.
    /// @param nseGrowingTheorem   Number of simple expressions in
    ///                            `growingTheorem`.
    /// @param argsStatement       `statement`'s def-set map.
    /// @param argsGrowingTheorem  `growingTheorem`'s def-set map.
    /// @return Filled `WorkerResult`.
    WorkerResult singleThreadCalculation(
        const std::string& statement, const std::string& growingTheorem,
        int nseStatement, int nseGrowingTheorem,
        const DefSetMap& argsStatement, const DefSetMap& argsGrowingTheorem) const;

    /// @brief String-path worker: attach a single expression
    ///        directly to the anchor (`nse = 1` path).
    ///
    /// @details
    /// Skips operator-head validity checks — an operator's output
    /// cannot be bound to anything in this configuration. Only
    /// runs when `parameters.min_number_simple_expressions == 1`.
    WorkerResult singleExprAnchorConnection(
        const std::string& expr, const DefSetMap& exprDefSets) const;

    /// @brief Detect an ungrounded-operator-head conjecture and
    ///        rewrite it with the operator's allowed argument
    ///        wrapped in a negated-universal existence head.
    ///
    /// @details
    /// Pass-through if no reformulation applies; the new form is
    /// returned otherwise.
    std::string reformulateOperatorHead(const std::string& conjecture) const;

    /// @brief Per-expression size cap of the finished conjecture.
    ///
    /// @details
    /// Returns true iff every leaf expression in `conj` has
    /// `max_size_expression_finished >= leafCount` (a cap
    /// of 0 is no limit). Called on the post-anchor-attach
    /// conjecture; a single disintegrate pass yields the flat
    /// chain + head and we check each leaf once (no descent into
    /// any nested structure).
    ///
    /// @param conj      Post-anchor-attach conjecture.
    /// @param leafCount Already-available leaf count (typically
    ///                  `nse + 1`).
    bool passesMaxSizeFinished(const std::string& conj, int leafCount) const;

    /// @brief Per-type 2-tuple cap of the finished conjecture.
    ///
    /// @details
    /// Mirror of `checkComplexityLevelForDefSets` but keyed by
    /// `max_complexity_if_anchor_parameter_connected_finished`.
    /// Operates on the pre-reformulation post-anchor-attach
    /// string; gathers every def-set type that appears on any leaf
    /// via the static per-expression definition, then rejects when,
    /// for some capped type T, all three hold: complexity-level
    /// exceeds T's complexity cap, arity-sum exceeds T's
    /// arity-sum cap, AND a slot of type T appears in non-anchor
    /// leaves. See SwDD chapter `02_conjecturer.md` section
    /// *passesComplexityFinished* (post-D-23 3-condition
    /// rule).
    bool passesComplexityFinished(const std::string& conj) const;

    /// @brief Per-type cap on distinct anchor-slot values appearing
    ///        in non-anchor leaves.
    ///
    /// @details
    /// For each def-set type T present in
    /// `max_distinct_anchor_values_per_type`, counts how many
    /// DISTINCT anchor-slot values of type T appear as args of
    /// non-anchor leaves of `conj`. Returns false (reject) if any
    /// type's count exceeds the configured cap. Empty config map
    /// -> always true (filter off). Walk descends into nested
    /// `!(>[...]...)` existence heads so the cap applies to the
    /// full body, not just the top-level chain.
    bool passesMaxDistinctAnchorValuesPerType(const std::string& conj) const;

    /// @brief Rejects a conjecture with an `(in[...])` premise the
    ///        anchor itself states.
    ///
    /// @details
    /// Anchor-membership-axiom rejection
    /// ([D-23](../../docs/agentic_swdd/40_decisions.md#d-23)): a premise
    /// `(in[v, X])` or `!(in[v, X])` whose arguments `v` and `X` are both
    /// anchor-slot values (`i0 ∈ N`) repeats one of the anchor's own
    /// axioms, so the conjecture is vacuous in it.
    ///
    /// Where a typing premise `(in[v, X])` may stand otherwise — alone,
    /// beside other premises, typing a head variable — is decided by the
    /// batch's configuration (counts, forbidden pairs, never-a-conclusion
    /// list), not here
    /// ([D-645](../../docs/agentic_swdd/40_decisions.md#d-645)).
    ///
    /// @param conj Post-anchor-attach conjecture text.
    /// @return `false` when a chain premise is such an anchor
    ///         membership; `true` otherwise.
    bool passesInPremiseFilter(const std::string& conj) const;

    /// @brief Emit one negated-premise variant per negatable
    ///        premise in `conj`.
    ///
    /// @details
    /// For each premise of `conj` whose core expression has
    /// `allow_negation = true` in the config, emit one new
    /// conjecture where that single premise is wrapped in
    /// `!(...)`. The head of the outer implication is never
    /// negated. Multiple negatable premises -> one new variant per
    /// premise (never co-negated). The original is NOT included in
    /// the returned list. The conclusion's own negation is
    /// `generateNegatedConclusionVariants`.
    std::vector<std::string> generateNegatedPremiseVariants(const std::string& conj) const;

    /// @brief Emit the negated-conclusion variants of a conjecture and
    ///        of its negated-premise variants.
    ///
    /// @details
    /// The conclusion has its own switch, `allow_negated_conclusion`
    /// (D-647), apart from the premises'
    /// `allow_negation`: when the core expression of `conj`'s conclusion
    /// has `allow_negated_conclusion = true` in the config, the result
    /// holds `conj` with its conclusion wrapped in `!(...)`,
    /// followed by the same for each negated-premise variant in
    /// `premiseVariants`, in their order. A premise and the conclusion
    /// are thus negated together where both allow it; premises are
    /// still never negated together. Otherwise the result is empty.
    ///
    /// The rows come from a conjecture that passed the filter cascade
    /// and the never-a-conclusion list; like the negated-premise
    /// variants, each is then checked against `patterns_to_exclude` at
    /// the call site, where a pattern with a leading `!` bars a negated
    /// atom only (D-705).
    ///
    /// @param conj Source conjecture, with a positive atom as its
    ///        conclusion.
    /// @param premiseVariants The negated-premise variants of `conj`, as
    ///        `generateNegatedPremiseVariants(conj)` returned them.
    /// @return The negated-conclusion variants: `conj` first, then the
    ///         premise variants in order; empty when the conclusion's
    ///         core expression does not allow a negated conclusion.
    /// @invariant `conj` and every premise variant end in the same
    ///            positive conclusion, followed only by closing brackets.
    /// @see generateNegatedPremiseVariants
    std::vector<std::string> generateNegatedConclusionVariants(
        const std::string& conj, const std::vector<std::string>& premiseVariants) const;

    // ---- Open premise argument ----

    /// @brief Decide whether an argument the anchor step leaves
    ///        unmapped may stay open in the conjecture.
    ///
    /// @details
    /// The anchor step maps every open argument of a connected chain
    /// onto an anchor slot of its type. At most one argument may stay
    /// unmapped instead: a premise variable no other atom shares
    /// (D-626). It qualifies when its
    /// definition set is `(1)`, it occurs in exactly one block of
    /// `chain`, that block is not the head (the last block), and that
    /// block's expression is an operator (input and output arguments,
    /// `in2` / `in3`). An operator premise types the variable through
    /// the anchor's function definitions and is never negated by
    /// `generateNegatedPremiseVariants` (operators carry no
    /// `allow_negation`), so the variable stays a typed, universally
    /// bound premise variable. The argument must be an input of its
    /// operator: an open output only states that the inputs are
    /// numbers. When the batch declares commutative operators, the
    /// operator atom must also have two inputs and an operation
    /// argument that the anchor step maps onto a declared operator, so
    /// the open input can trade places with the other input; an open
    /// `in2` input is then rejected (`inSequence` states it without an
    /// open variable). Both results are defined outcomes: a candidate
    /// whose unmapped argument does not qualify is dropped.
    ///
    /// @param chain        Block encoding of the reshuffled connected
    ///                     chain (positive atoms only).
    /// @param chainDefSets Definition-set map of `chain`'s open
    ///                     arguments.
    /// @param arg          Argument id in `chain`'s id space.
    /// @param anchorMap    The anchor step's connection map; its ids
    ///                     are `chain`'s ids shifted past the anchor's.
    /// @return `true` when `arg` may stay open.
    /// @pre `arg` is an entry of `chainDefSets`.
    bool openPremiseArgumentQualifies(const IntConjBuf& chain,
                                      const IntDefSetMap& chainDefSets,
                                      int16_t arg,
                                      const IntConnMap& anchorMap) const;

    // ---- Fold of equal statements ----

    /// @brief Resolve the declared commutative operators to anchor
    ///        positions.
    ///
    /// @details
    /// Reads `config_.parameters.commutative_operators` and the
    /// anchor's own argument names (`anchor_.short_mpl_raw`) and fills
    /// `commutativeAnchorIds_` with the 1-based positions of the
    /// declared names, ascending. A declared name that is not an
    /// argument of the anchor, or is declared twice, asserts: the run
    /// compile already rejects both, so either is a broken config.
    ///
    /// @post `commutativeAnchorIds_` holds one position per declared
    ///       operator.
    void resolveCommutativeOperators();


    /// @brief Keep one conjecture per statement in the final pool.
    ///
    /// @details
    /// Groups `pool` by `equivalenceKey` and keeps the lexicographically
    /// smallest text of each group, so the result does not depend on
    /// the order the pool was built in. Runs only when the batch
    /// declares commutative operators; otherwise `pool` is unchanged.
    /// The declared laws themselves are supplied conjectures and never
    /// pass through the pool.
    ///
    /// @param pool Final pool; sorted on return.
    /// @return Number of conjectures removed.
    int foldEquivalentConjectures(std::vector<std::string>& pool) const;

    /// @brief Split a conjecture into its anchor, premises and conclusion.
    ///
    /// @details
    /// The parser of `equivalenceKey`: a conjecture is a chain of atoms under
    /// the batch's anchor when it is a nest of implications `(>[vars]...`
    /// whose first premise is the positive anchor atom, every further premise
    /// an atom or a negated atom, and the innermost body one such literal,
    /// closed by one `)` per implication. Both results are defined: a
    /// conjecture of another shape (a compound premise or conclusion, an
    /// anchor bridge to another anchor) is no chain.
    ///
    /// @param conj Conjecture text.
    /// @param anchorArgs Out: the anchor's arguments, in slot order.
    /// @param premises Out: the premises after the anchor, in order.
    /// @param head Out: the conclusion.
    /// @return True when the conjecture is a chain of atoms under the batch's anchor.
    bool readLiteralChain(const std::string& conj, std::vector<std::string>& anchorArgs,
                          std::vector<ChainLiteral>& premises, ChainLiteral& head) const;

    /// @brief Smallest spelling of premises ⇒ conclusion.
    ///
    /// @details
    /// The text `literal|literal|...|` over every premise order and every
    /// input order of the atoms over a declared commutative operator
    /// (`commutativeInputSlots`), the conclusion last, with the variables
    /// that are no anchor argument renamed `x0`, `x1`, ... in first-occurrence
    /// order; the smallest text wins. `equivalenceKey` is the smaller of this
    /// spelling and, for a negated last premise and a positive conclusion, its
    /// contrapositive's.
    ///
    /// @param body The premises.
    /// @param last The conclusion.
    /// @param anchorArgs The anchor's arguments, which keep their names.
    /// @return The smallest spelling.
    std::string smallestSpelling(const std::vector<ChainLiteral>& body, const ChainLiteral& last,
                                 const std::vector<std::string>& anchorArgs) const;

    // ---- Equivalent literals (D-763) ----

    /// @brief The variables the premises show to be numbers.
    ///
    /// @details
    /// A premise types a variable when it is false for an object no relation
    /// names at the variable's position (`UnrelatedObjectArguments`): a
    /// positive premise whose expression is false there, a negated premise
    /// whose expression is true there. An equality `a = b` types `a` when `b`
    /// is a number of the anchor (an anchor argument of definition set `(1)`)
    /// or a typed variable, and the other way round, to a fixpoint; a negated
    /// equality types nothing. Stricter than the reading of
    /// `conclusionNamesUntypedVariable`, for which a premise that is neither
    /// true nor false there counts: a merge needs a proof that the variable
    /// is a number. The proof is as good as the analysis's trust in the
    /// definition sets (`analyzeUnrelatedArguments`): an atomic `in`, `in2`
    /// or `in3` counts as false for such an object in every argument.
    ///
    /// @param premises The premises, the anchor excluded.
    /// @param anchorArgs The anchor's arguments.
    /// @return The typed variables.
    std::set<std::string> numberTypedVariables(const std::vector<ChainLiteral>& premises,
                                               const std::vector<std::string>& anchorArgs) const;

    /// @brief A literal's shape: its text with its variables renamed.
    ///
    /// @details
    /// The anchor arguments keep their names; every other argument is a
    /// variable, renamed `x0`, `x1`, ... in first-occurrence order. Two
    /// literals with the same shape differ only by the names of their
    /// variables.
    ///
    /// @param literal The literal.
    /// @param anchorArgs The anchor's arguments.
    /// @param variables Out: the literal's variables, in first-occurrence order.
    /// @return The shape's text.
    std::string literalShape(const ChainLiteral& literal, const std::vector<std::string>& anchorArgs,
                             std::vector<std::string>& variables) const;

    /// @brief Whether every variable of a shape stands at a number slot.
    ///
    /// @details
    /// Each argument `x<i>` of the shape stands at a slot whose definition
    /// set is `(1)` in the expression's configuration. Only such shapes get
    /// a truth table: the fact table names numbers only.
    ///
    /// @param shape A shape (`literalShape`), read as a literal.
    /// @return True when every variable is a number variable.
    /// @invariant An expression without its configuration, or a slot without
    ///            a definition set, asserts.
    bool numberShape(const ChainLiteral& shape) const;

    /// @brief The number of number constants of a shape.
    ///
    /// @details
    /// Counts the arguments that are anchor arguments at a slot of
    /// definition set `(1)` of the anchor (FTA: 0, 1, 2). The representative
    /// of a class has the fewest.
    ///
    /// @param shape A shape, read as a literal.
    /// @return The count.
    int numberConstantCount(const ChainLiteral& shape) const;

    /// @brief A shape's truth table on the fact table.
    ///
    /// @details
    /// One character per assignment of numbers 0 to the bound to the shape's
    /// variables `x0`, ..., in lexicographic order (`x0` most significant):
    /// `T` when the fact table holds the literal, `F` when it holds its
    /// negation, `?` when the table has no row for the atom (an operator atom
    /// whose result lies beyond the bound). Anchor arguments take the values
    /// the facts give the anchor's slots.
    ///
    /// @param shape A number shape, read as a literal.
    /// @param variableCount The number of its variables.
    /// @param table The fact table.
    /// @return The table.
    /// @invariant An anchor argument the batch's anchor does not have asserts.
    std::string truthTable(const ChainLiteral& shape, int variableCount, const FactTable& table) const;

    /// @brief The literal classes of a pool on the fact table.
    ///
    /// @details
    /// Collects the shapes of every premise and conclusion of the pool's
    /// chains of atoms, addon rows excluded. A shape takes part when it is a
    /// number shape whose table holds both `T` and `F` (a constant shape,
    /// such as `x ∈ ℕ` or `1 ∣ x`, never does). Two shapes with the same
    /// number of variables are linked when one correspondence of their
    /// variables makes their tables equal cell by cell; a class is a
    /// connected group of two or more shapes. Its representative is the
    /// positive shape first, then the one with fewer number constants, then
    /// an equality, then the smaller text. Each other member gets its
    /// correspondence to the representative and its two lemma rows
    /// (`lemmaRow`). Members are ordered by class, then by shape.
    ///
    /// @param pool The batch's final pool.
    /// @param addons The pool's addon rows (typed second, totality,
    ///        trichotomy and asymmetry conjectures).
    /// @param table The fact table.
    /// @param shapeCount Out: the number of shapes that took part.
    /// @return One entry per member that is no representative.
    std::vector<EquivalenceMember> literalClasses(const std::vector<std::string>& pool,
                                                  const std::set<std::string>& addons,
                                                  const FactTable& table, int& shapeCount) const;

    /// @brief The lemma row premise ⇒ conclusion.
    ///
    /// @details
    /// Both literals are over the same variables. The row starts with the
    /// anchor implication, then one typing premise `in[v,N]` for every
    /// variable the premise does not type (`numberTypedVariables`; `N` the
    /// anchor's number set), bound there, then the premise, which binds the
    /// other variables, then the conclusion. Variables are numbered from the
    /// anchor's arity plus one in first-occurrence order:
    /// `x∈ℕ, ¬(0 = x) ⇒ 1 ≤ x` is
    /// `(>[1,…,8](AnchorFTA[1,…,8])(>[9](in[9,1])(>[]!(=[2,9])(preorder[1,4,6,9]))))`.
    ///
    /// @param premise The premise, over shape variables.
    /// @param head The conclusion, over the same variables.
    /// @return The row.
    /// @invariant An anchor without a number set (`anchorNumberSet_` 0) asserts.
    std::string lemmaRow(const ChainLiteral& premise, const ChainLiteral& head) const;

    /// @brief An earlier batch's theorem written over the batch's anchor.
    ///
    /// @details
    /// An earlier theorem starts with its anchor implication. A theorem of
    /// the batch's own anchor stays as it is. A theorem of another anchor
    /// serves only when that anchor is among `connected` (anchors a proved
    /// connection row maps slot by slot, `earlierTheoremKeys`) and its
    /// arguments are among the batch anchor's (slot positions): slot k is
    /// slot k, the theorem's prefix becomes the batch's anchor implication
    /// and its other variables move up by the difference of the arities.
    /// Both results are defined: a theorem of an anchor the batch's is not
    /// proved to extend cannot serve it.
    ///
    /// @param theorem An earlier batch's theorem row.
    /// @param connected The anchors other than the batch's whose theorems
    ///        may serve it.
    /// @param mapped Out: the row over the batch's anchor.
    /// @return True when the theorem serves the batch.
    /// @invariant A row that does not start with an anchor implication asserts.
    bool onBatchAnchor(const std::string& theorem, const std::set<std::string>& connected,
                       std::string& mapped) const;

    /// @brief The `equivalenceKey`s of the earlier batches' theorems.
    ///
    /// @details
    /// Reads the batch's `theorems.txt` and, beside it,
    /// `compressed_out_theorems.txt` before the batch proves anything: every
    /// theorem an earlier batch proved, also one its compression removed
    /// (a bridge proved in an earlier batch still counts, D-770).
    /// An earlier anchor counts when a row of the files connects the batch's
    /// anchor to it slot by slot, the anchor connection
    /// `(>[1,…,n](AnchorB[1,…,n])(AnchorE[1,…,k]))` an earlier batch of anchor
    /// B proved; theorems of the batch's own anchor count always. Each theorem
    /// that serves the batch is written over the batch's anchor
    /// (`onBatchAnchor`) and keyed. An anchor that merely has fewer slots is no
    /// anchor the batch extends: a run may hold unrelated theories, whose
    /// connection conjecture fails.
    ///
    /// @param theoremsFile The batch's `theorems.txt`.
    /// @return The keys.
    /// @invariant A missing file asserts (the run start creates both).
    std::set<std::string> earlierTheoremKeys(const std::filesystem::path& theoremsFile) const;

    /// @brief The batch's fact table.
    ///
    /// @details
    /// The anchor's files in a facts folder (`gl::simpleFactsFilesIn`; the
    /// run's `simple_facts` folder), read by `parseFactTable`.
    ///
    /// @param factsFolder The folder of the fact files.
    /// @return The table.
    /// @invariant A file that does not open asserts; so does a folder
    ///            without the anchor's files (`parseFactTable`).
    FactTable readFactTable(const std::filesystem::path& factsFolder) const;

    /// @brief Write the round's candidates after the batch's generation.
    ///
    /// @details
    /// The literal classes of the final pool (`literalClasses`) with each
    /// member's two lemmas, marked when an earlier batch proved them
    /// (`earlierTheoremKeys` of the folder's `theorems.txt`), go to the
    /// candidates file; the lemmas no earlier batch proved go to the round's
    /// conjecture list, sorted. Prints one line with the counts.
    ///
    /// @param pool The batch's final pool.
    /// @param addons The pool's addon rows.
    /// @param folder The batch's theorems folder.
    /// @param table The batch's fact table.
    /// @invariant Both files open and are written completely (asserted).
    void writeEquivalenceCandidates(const std::vector<std::string>& pool, const std::set<std::string>& addons,
                                    const std::filesystem::path& folder, const FactTable& table) const;

    /// @brief The members proved both ways: the merge rules.
    ///
    /// @details
    /// A lemma is proved when an earlier batch proved it or a row the round
    /// proved has its `equivalenceKey` (so its contrapositive spelling, which
    /// the prover's head switch proves, counts too). A member is a merge rule
    /// when both its lemmas are.
    ///
    /// @param members The candidates file's members.
    /// @param roundTheorems The rows the round proved.
    /// @param proved Out: per member, whether its forward and its backward
    ///        lemma are proved.
    /// @return The members that are merge rules, in order.
    std::vector<EquivalenceMember> provedMergeRules(const std::vector<EquivalenceMember>& members,
                                                    const std::vector<std::string>& roundTheorems,
                                                    std::vector<std::pair<bool, bool>>& proved) const;

    /// @brief A merge rule read for matching.
    struct ParsedMergeRule {
        /// @brief The representative shape.
        ChainLiteral representative;
        /// @brief The member shape.
        ChainLiteral member;
        /// @brief Member variable `i` → representative variable.
        std::vector<int> correspondence;
        /// @brief `<representative>|<member>`, cited by a `lemma` drop.
        std::string cited;
    };

    /// @brief Map a literal to its class's representative.
    ///
    /// @details
    /// The literal matches a rule's member shape when sign, expression and
    /// arity agree, each anchor argument of the shape stands in the literal
    /// and the shape's variables bind distinct variables of the literal. When
    /// every bound variable is typed, the literal becomes the representative
    /// over the variables the correspondence gives it.
    ///
    /// @param literal The literal; rewritten when mapped.
    /// @param rules The merge rules.
    /// @param typed The variables the spelling's premises type.
    /// @param anchorArgs The anchor's arguments.
    /// @return The index of the rule that mapped it, or -1 when none did
    ///         (both defined outcomes).
    int mapLiteral(ChainLiteral& literal, const std::vector<ParsedMergeRule>& rules,
                   const std::set<std::string>& typed, const std::vector<std::string>& anchorArgs) const;

    /// @brief What the merge reads of one conjecture.
    struct MergeSpellings {
        /// @brief The number of premises after the anchor.
        int premises = 0;
        /// @brief Literals of the conjecture as written that no rule maps.
        int unchanged = 0;
        /// @brief The rule under which a spelling's conclusion equals one of
        ///        its premises, or -1.
        int statingRule = -1;
        /// @brief Per spelling, the smallest spelling of its mapped form, or of
        ///        its form as written when the mapped form loses a typing.
        std::vector<std::string> keys;
    };

    /// @brief The mapped spellings of a chain of atoms.
    ///
    /// @details
    /// The spellings are the conjecture as written and, when its last
    /// premise is negated and its conclusion is not, its contrapositive.
    /// In each, every literal whose variables the spelling's premises type is
    /// mapped (`mapLiteral`) and a premise repeated by the mapping is kept
    /// once. The mapped form is the spelling's statement only when its own
    /// premises still type every variable a rule bound
    /// (`numberTypedVariables`): then each rule's two lemmas apply in both
    /// directions, so the spelling and its mapped form imply each other. The
    /// key is the `smallestSpelling` of the mapped form then, of the
    /// spelling as written otherwise (a representative that types fewer
    /// variables than its member, such as `x = y` for `0 + x = y`, would
    /// otherwise let a row stand for one it does not imply). A spelling
    /// whose mapped conclusion equals a mapped premise states the rule's
    /// lemma; that needs the spelling's own typing only.
    ///
    /// @param conj A chain of atoms under the batch's anchor.
    /// @param rules The merge rules.
    /// @return Its spellings' keys and counts.
    /// @pre `readLiteralChain(conj)` holds.
    MergeSpellings mergeSpellings(const std::string& conj, const std::vector<ParsedMergeRule>& rules) const;

    /// @brief Keep one conjecture per statement up to the merge rules.
    ///
    /// @details
    /// Rows that share a key of their spellings (`mergeSpellings`) state the
    /// same, since every key is a spelling equivalent to its row (union over
    /// all keys of all rows). In each group the row with the fewest premises
    /// stays, then the one with the most literals already in representative
    /// spelling, then the smallest text; the others drop as `twin`. A row
    /// with a spelling that states a lemma drops as `lemma`. Addon rows and
    /// rows that are no chain of atoms take no part. The pool is sorted on
    /// return.
    ///
    /// @param pool The batch's conjectures; the dropped rows are removed.
    /// @param addons The addon rows.
    /// @param rules The merge rules.
    /// @return The dropped rows, in pool order.
    std::vector<MergeDrop> mergeEquivalentRows(std::vector<std::string>& pool,
                                               const std::set<std::string>& addons,
                                               const std::vector<EquivalenceMember>& rules) const;

    /// @brief The bridges the round leaves to the batch's main run.
    ///
    /// @details
    /// For every member that is no merge rule, each lemma direction no one
    /// proved (round or earlier batch) is a bridge: a goal of the main run,
    /// protected there until it is proved (D-770). When a
    /// row of @p pool has the lemma's `equivalenceKey`, that row is the
    /// bridge, a conjecture the batch would prove anyway; otherwise the lemma
    /// row is appended to @p pool and listed in @p added: a lemma added only as
    /// a bridge, which the main run proves without broadcast, for the merge
    /// alone. A member whose two directions are proved gives none. The pool is
    /// sorted on return.
    ///
    /// @param members The candidates file's members.
    /// @param proved Per member, whether its forward and its backward lemma
    ///        are proved (`provedMergeRules`).
    /// @param pool The batch's conjectures after the merge; the appended
    ///        bridges join it.
    /// @param added Out: the lemma rows appended to @p pool, sorted and unique.
    /// @return The bridges, sorted and unique, as @p pool spells them.
    /// @invariant @p proved has one entry per member (asserted).
    std::vector<std::string> bridgeRows(const std::vector<EquivalenceMember>& members,
                                        const std::vector<std::pair<bool, bool>>& proved,
                                        std::vector<std::string>& pool, std::vector<std::string>& added) const;

    /// @brief Whether the merge can read a row: a chain of atoms under the
    ///        batch's anchor whose every literal is an expression of the batch.
    ///
    /// @details
    /// The merge reads a row's literals through the unrelated-object
    /// analysis (`numberTypedVariables`), which knows the batch's configured
    /// expressions only. A proved row of a session may carry a compiled
    /// name (an or theorem's `or15`, an anchor of a connection); such a row
    /// takes no part in the merge during the run. Both results are defined.
    ///
    /// @param row A conjecture or theorem row.
    /// @return True when every premise and the conclusion name an expression
    ///         of the batch's configuration.
    bool mergeReadable(const std::string& row) const;

    // ---- Typed second conjecture ----

    /// @brief Decide whether a pool conjecture gets a typed second
    ///        conjecture.
    ///
    /// @details
    /// The core search writes no `in[x,N]` premise, so a variable
    /// that only a negated definition mentions has no type. A
    /// conjecture qualifies when, besides the anchor, it has exactly
    /// one premise; that premise is negated; its expression is a
    /// property (one input argument, no output) whose definition body
    /// is an existence (`!(>[`) or an implication (`(>[`); and the
    /// premise names exactly one variable that is not an anchor
    /// argument. Example: `!(inSequence[N,n,s]) → (=[n,i0])`
    /// (D-625). Both results are defined
    /// outcomes.
    ///
    /// @param conj Pool conjecture text.
    /// @return `true` when `buildTypedSecondConjecture(conj)` applies.
    bool qualifiesForTypedSecondConjecture(const std::string& conj) const;

    /// @brief Build the typed second conjecture of a qualifying
    ///        conjecture.
    ///
    /// @details
    /// Inserts `(in[n,N])` as the first premise after the anchor, binds
    /// `n` there, and keeps the negated premise last with an empty
    /// binder, then the head unchanged: `n∈N, ¬P(n) → H`. The negated
    /// premise stays last so the barrier's head switch
    /// (`OrTheoremBuilder::headSwitchOne`) turns the proved conjecture
    /// into its or theorem. `N` is the anchor argument at the anchor's
    /// single `P(1)` slot. The original conjecture stays in the pool;
    /// when the typing is already contained in the definition, the
    /// typed copy is the redundant one.
    ///
    /// @param conj Pool conjecture text.
    /// @return The typed second conjecture.
    /// @pre `qualifiesForTypedSecondConjecture(conj)`.
    std::string buildTypedSecondConjecture(const std::string& conj) const;

    // ---- Untyped conclusion variables ----

    /// @brief Fill `unrelatedArguments_` for every expression of the batch.
    ///
    /// @details
    /// Calls `analyzeUnrelatedArguments` for every expression of
    /// `config_.data`, the anchors included. Run once by the constructor,
    /// after the configuration is loaded; the result is read by
    /// `conclusionNamesUntypedVariable`.
    ///
    /// @post `unrelatedArguments_` holds one entry per expression of
    ///       `config_.data`.
    void computeUnrelatedArguments();

    /// @brief Work out what an expression says of an argument that is an
    ///        object no relation names.
    ///
    /// @details
    /// An atomic expression (its definition is the bare atom: `=`, `in`,
    /// `in2`, `in3`) is false for such an object in every argument and
    /// never true for it. A defined expression is analysed from its
    /// definition body (`unrelatedVariables` over `ce::parseExpr` of
    /// `full_mpl`), after every expression the body names; its interface
    /// (`short_mpl_raw`) gives the argument order. The analysis trusts the
    /// definition sets: a bound number variable ranges over numbers, and a
    /// set, relation or function argument holds numbers only. Examples:
    /// `preorder` (∃p: n + p = m) is false in every argument, `fold` in
    /// `N`, `n`, `m` and `p` but not in its function `f`, which the body
    /// mentions only in premises of implications; `coprime` (an
    /// implication) is true for such an object in `a` and `b`.
    ///
    /// @param name Expression of the batch configuration.
    /// @param inProgress Expressions whose analysis is under way; a
    ///        definition that names itself through others asserts.
    /// @pre `name` is an expression of `config_.data`, and so is every
    ///      expression its body names.
    /// @post `unrelatedArguments_` holds `name` and every expression its
    ///       body names.
    void analyzeUnrelatedArguments(const std::string& name, std::set<std::string>& inProgress);

    /// @brief The variables a formula is false for, and true for, when
    ///        they are an object no relation names.
    ///
    /// @details
    /// Recursion over a parsed definition body: a positive atom gives the
    /// arguments at the positions its expression's
    /// `UnrelatedObjectArguments` mark; a conjunction is false when either
    /// part is and true when both are; an implication `P → Q` is false when
    /// `P` is true and `Q` is false, true when `P` is false or `Q` is true;
    /// a quantifier removes its bound variables; a negation swaps the two
    /// sets. Every expression the formula names has its entry already.
    ///
    /// @param node Parsed formula (`ce::parseExpr` node).
    /// @param falseFor Receives the variables the formula is false for.
    /// @param trueFor Receives the variables the formula is true for.
    /// @pre `node` is a parsed MPL formula.
    void unrelatedVariables(const ce::TreeNode1* node, std::set<std::string>& falseFor,
                            std::set<std::string>& trueFor) const;

    /// @brief The `UnrelatedObjectArguments` of an expression.
    ///
    /// @param name Expression of the batch configuration.
    /// @return Its entry of `unrelatedArguments_`.
    /// @pre `computeUnrelatedArguments` has filled the entry.
    const UnrelatedObjectArguments& unrelatedArgumentsOf(const std::string& name) const;

    /// @brief Whether a conjecture concludes a relation of a variable the
    ///        premises say nothing about.
    ///
    /// @details
    /// The conjecture is a chain of atoms under the anchor with a positive
    /// conclusion. One of the conclusion's variables (not an anchor
    /// argument) stands at a position where the conclusion is false for an
    /// object no relation names, and every premise that mentions the
    /// variable is true for such an object: a negated premise because its
    /// expression is false there, a positive one because it is true there
    /// (`UnrelatedObjectArguments`). Nothing then says that the variable is
    /// a number: such an object satisfies every premise that mentions it
    /// and fails the conclusion, so the conjecture is false, or vacuous
    /// when its other premises cannot hold together. The counterexample
    /// filter cannot refute it, since its facts name numbers only, and the
    /// prover cannot prove it. Example: `s(a) = b, ¬(b ≤ c) ⇒ c ≤ a`; with
    /// `c ∈ ℕ` as a premise the variable is typed and the conjecture is a
    /// different one. A negated conclusion and a conjecture with a premise
    /// that is not an atom or a negated atom are not judged. For the
    /// generator's conjectures (at most one negated premise, every
    /// variable of a relation in two atoms) a conjecture and its
    /// contrapositive spelling get the same verdict, so the fold of equal
    /// statements does not depend on it.
    ///
    /// @param conj Pool conjecture text.
    /// @return `true` when the conclusion names such a variable.
    /// @pre `conj` starts with the batch anchor.
    bool conclusionNamesUntypedVariable(const std::string& conj) const;

    /// @brief Drop the conjectures whose conclusion names an untyped
    ///        variable.
    ///
    /// @details
    /// Removes every conjecture of `pool` for which
    /// `conclusionNamesUntypedVariable` holds and keeps the order of the
    /// others. `run` calls it outside incubator mode after the typed
    /// second conjectures, which type such a variable where the typed
    /// form applies, and before the fold of equal statements.
    ///
    /// @param pool Final pool of the batch; the removed conjectures are
    ///        erased from it.
    /// @return Number of conjectures removed.
    int dropUntypedConclusions(std::vector<std::string>& pool) const;

    // ---- Relation rules (D-705) ----

    /// @brief The operator atom that witnesses a relation's definition.
    ///
    /// @details
    /// A relation whose definition says that some witness makes one
    /// operator atom true, `!(>[w...](typing premises)!(operator atom))`,
    /// holds whenever a conjecture states that atom for some value of the
    /// witness, provided the value meets the typings:
    /// `preorder[N,+,n,m] := !(>[p](in[p,N])!(in3[n,p,m,+]))` has the
    /// witness atom `in3[n,p,m,+]`, the witness `p`, the typing set `N` and
    /// the function slot 3 (`+`).
    struct DefinitionWitness {
        /// @brief The relation's interface parameter names, in slot order.
        std::vector<std::string> params;
        /// @brief The witness atom's expression, a membership atom with an
        ///        output (`in2`, `in3`).
        std::string op;
        /// @brief The witness atom's arguments: parameter or witness names.
        std::vector<std::string> args;
        /// @brief The witness names the definition binds.
        std::set<std::string> witnesses;
        /// @brief The parameters the typing premises `in[w,P]` name as `P`.
        std::set<std::string> typingSets;
        /// @brief The witness atom's slots (0-based) that are neither inputs
        ///        nor outputs: the function, each holding a parameter.
        std::vector<int> functionSlots;
    };

    /// @brief `DefinitionWitness` of every relation of the batch whose
    ///        definition has that shape, by name. Filled at construction by
    ///        `computeDefinitionWitnesses`.
    std::map<std::string, DefinitionWitness> definitionWitnesses_;

    /// @brief 1-based anchor slot of the anchor's number set, its one
    ///        argument of definition set `P(1)`; 0 when the anchor has none
    ///        or several. Set by `computeDefinitionWitnesses`.
    int anchorNumberSet_ = 0;

    /// @brief Find the relations whose definition one operator atom settles.
    ///
    /// @details
    /// For every expression of the batch with no output argument other than
    /// the anchor, parses its definition body (`full_mpl`). It qualifies
    /// when the body is a negated implication whose premises are typings
    /// `in[w,P]` of its bound names `w` over a parameter `P` and whose head
    /// is one negated atom of a membership expression with an output (a
    /// bare atom: `in2`, `in3`) naming every bound name, with a parameter in
    /// each slot that is neither input nor output (the function). Then the
    /// relation holds when that atom holds for some values of the bound
    /// names that meet the typings. A conjecture meets them when the
    /// function is an anchor argument and every typing set is the anchor's
    /// number set: the anchor defines its functions over that set
    /// (`NaturalNumbers`, `identity`), so every value in an atom of such a
    /// function lies in it (`premiseSettledByDefinition` checks this).
    /// Fills `definitionWitnesses_` and `anchorNumberSet_`; an anchor with
    /// no number set or with several settles nothing and leaves both empty.
    /// Generic over the definitions; on FTA it finds `preorder` (witness
    /// atom `in3[n,p,m,+]`) and `inSequence` (`in2[i,p,P]`).
    ///
    /// @return None.
    /// @invariant A body naming an expression the batch does not define
    ///            asserts.
    void computeDefinitionWitnesses();

    /// @brief Input slots of an atom over a declared commutative operator.
    ///
    /// @details
    /// An atom whose expression has two inputs, one output and an operation
    /// slot (`ce::twoInputOperationSlot`) holding a declared commutative
    /// operator (`commutativeAnchorIds_`) may have its two inputs exchanged
    /// without changing what it states. Shared by the fold of equal
    /// statements (`equivalenceKey`) and the relation rules
    /// (`premiseSettledByDefinition`).
    ///
    /// @param name The atom's expression.
    /// @param args The atom's arguments.
    /// @param anchorArgs The conjecture's anchor arguments, in slot order.
    /// @param first Out: the first input slot (0-based) when true.
    /// @param second Out: the second input slot (0-based) when true.
    /// @return True when the atom is over a declared commutative operator.
    bool commutativeInputSlots(const std::string& name, const std::vector<std::string>& args,
                               const std::vector<std::string>& anchorArgs, int& first, int& second) const;

    /// @brief The atoms of a chain of atoms under the anchor.
    ///
    /// @details
    /// Splits a pool conjecture into its anchor's arguments, its premises
    /// and its conclusion. Each premise and the conclusion must be an atom
    /// `(name[args])` or a negated atom; otherwise `atoms` is left empty and
    /// the conjecture is not a chain of atoms (a defined answer: the
    /// relation rules judge chains of atoms only).
    ///
    /// @param conj Pool conjecture text.
    /// @param anchorArgs Out: the anchor's arguments, in slot order.
    /// @param atoms Out: premises then conclusion, `!` kept on negated ones.
    /// @return True when the conjecture is a chain of atoms under the anchor.
    /// @invariant A conjecture that does not start with the batch's anchor asserts.
    bool chainOfAtoms(const std::string& conj, std::vector<std::string>& anchorArgs,
                      std::vector<std::string>& atoms) const;

    /// @brief Relation rule 1: a premise the definition settles through an
    ///        operator atom of the same conjecture.
    ///
    /// @details
    /// A premise of a relation with a `DefinitionWitness`, positive or
    /// negated, is settled when a positive premise atom of the conjecture
    /// is the relation's witness atom with the premise's arguments for the
    /// relation's parameters and any arguments for the witnesses (the
    /// inputs exchanged too over a declared commutative operator), and the
    /// premise gives an anchor argument to each function slot and the
    /// anchor's number set to each typing set, so the witness values meet
    /// the typings: beside `a + p = c` the premise `a ≤ c` is redundant and
    /// `¬(a ≤ c)` contradicts it. The conclusion is not a premise:
    /// `a + b = c ⇒ a ≤ c` is a lemma. Beside `P(i) = p` for a sequence
    /// variable `P`, `inSequence[N,p,P]` is not settled: nothing puts `i`
    /// in `N`. Judges a chain of atoms and negated atoms under the anchor;
    /// any other conjecture is not settled.
    ///
    /// @param conj Pool conjecture text.
    /// @return True when a premise is settled.
    /// @pre `computeDefinitionWitnesses` and `resolveCommutativeOperators` ran.
    bool premiseSettledByDefinition(const std::string& conj) const;

    /// @brief Relation rule 3: in a four-atom conjecture, more comparisons
    ///        between two variables than operator atoms.
    ///
    /// @details
    /// Counts, among the four atoms besides the anchor (premises and
    /// conclusion, any sign), the comparisons between two variables (atoms
    /// of a relation with two inputs, no output and `symmetric: false`
    /// whose two inputs are not anchor arguments) and the operator atoms
    /// (atoms of an expression with an output argument). A comparison
    /// relates terms that operators build; more comparisons than operator
    /// atoms only chain free variables by order. Conjectures of any other
    /// size, or with an atom that is not an atom or a negated atom, are not
    /// judged.
    ///
    /// @param conj Pool conjecture text.
    /// @return True when the conjecture has four atoms and more comparisons
    ///         between two variables than operator atoms.
    bool comparisonsOutnumberOperators(const std::string& conj) const;

    /// @brief Drop the conjectures that break relation rule 1 or 3.
    ///
    /// @details
    /// Removes every conjecture of `pool` for which
    /// `premiseSettledByDefinition` or `comparisonsOutnumberOperators`
    /// holds and keeps the order of the others. `run` calls it outside
    /// incubator mode right after the mirror merge, so the mirrors are
    /// judged too and the addon rows that follow (typed second conjectures,
    /// typed totality) are not. Rule 2, a negated variant matching an
    /// exclusion pattern, acts where the variants are built.
    ///
    /// @param pool The batch's pool; the removed conjectures are erased.
    /// @param settled Out: the conjectures removed by rule 1.
    /// @param comparisons Out: the conjectures removed by rule 3 (and not by rule 1).
    /// @return Number of conjectures removed.
    int dropRelationRuleViolations(std::vector<std::string>& pool, int& settled, int& comparisons) const;

    /// @brief Resolve the declared units and zeros of operators to anchor
    ///        positions.
    ///
    /// @details
    /// Reads `config_.parameters.operator_units` and `operator_zeros`, whose
    /// entries `op=c` name two arguments of the anchor (`anchor_.short_mpl_raw`):
    /// an operator and its unit or zero. Fills `operatorUnits_` and
    /// `operatorZeros_` with the 1-based positions, the operator's as key.
    /// The run compile already rejects an entry without `=`, a name that is
    /// no anchor argument and an operator declared twice in one list
    /// (`check_operator_constants`), so each of these asserts here.
    ///
    /// @post `operatorUnits_` and `operatorZeros_` hold one entry per
    ///       declared entry.
    void resolveOperatorConstants();

    /// @brief The premise atom through which the definition settles an atom.
    ///
    /// @details
    /// `atom` (without `!`) belongs to a relation with a `DefinitionWitness`.
    /// A positive premise atom `atoms[j]`, `j` other than `skip`, settles it
    /// when it is the relation's witness atom with `atom`'s arguments for the
    /// relation's parameters and any arguments for the witnesses (the inputs
    /// exchanged too over a declared commutative operator), and `atom` gives
    /// an anchor argument to each function slot and the anchor's number set
    /// to each typing set, so the witness values meet the typings: `a + p = c`
    /// settles `a ≤ c`. Relation rule 1 asks it of every premise, the settled
    /// shapes of the conclusion (`settledShape`).
    ///
    /// @param atom The atom to settle, its `!` removed.
    /// @param skip Index of `atom` among `atoms` when it is a premise, else
    ///        `premiseCount`.
    /// @param atoms The conjecture's premises then its conclusion
    ///        (`chainOfAtoms`).
    /// @param premiseCount Number of premises at the front of `atoms`.
    /// @param anchorArgs The conjecture's anchor arguments, in slot order.
    /// @return The index of the settling premise, or -1 when none settles
    ///         `atom` (also when its relation has no witness or its
    ///         arguments do not meet the typings).
    /// @pre `computeDefinitionWitnesses` and `resolveCommutativeOperators` ran.
    int settlingPremise(const std::string& atom, std::size_t skip, const std::vector<std::string>& atoms,
                        std::size_t premiseCount, const std::vector<std::string>& anchorArgs) const;

    /// @brief Does an atom of an operator's order hold for every number?
    ///
    /// @details
    /// The atom (without `!`) belongs to a relation whose `DefinitionWitness`
    /// is an operator atom with two inputs and one output, the witness in one
    /// input: `R(n,m)` holds when `n op p = m` (or `p op n = m`) for some
    /// number `p`, as `preorder` over `+` (≤) and over `*` (∣). With the
    /// operator's declared unit `e` and zero `z` (`operatorUnits_`,
    /// `operatorZeros_`) it holds for every number when `n` is `e`
    /// (`e op m = m`), when `n` and `m` are one argument (`n op e = n`), or
    /// when `m` is `z` (`n op z = z`): `1 ∣ x`, `0 ≤ x`, `x ∣ x`, `x ≤ x`,
    /// `x ∣ 0`. The atom's arguments must meet the witness's typings as for
    /// relation rule 1.
    ///
    /// @param atom The atom, its `!` removed.
    /// @param anchorArgs The conjecture's anchor arguments, in slot order.
    /// @return True when the atom holds for every number.
    /// @pre `computeDefinitionWitnesses` and `resolveOperatorConstants` ran.
    bool holdsForEveryNumber(const std::string& atom, const std::vector<std::string>& anchorArgs) const;

    /// @brief Shapes of conjectures that say nothing a smaller conjecture
    ///        does not say.
    enum class SettledShape {
        None,                 ///< None of the shapes.
        UniversalConclusion,  ///< The conclusion holds for every number; a premise besides the typings.
        UniversalPremise,     ///< A premise, either sign, holds for every number.
        WitnessedConclusion   ///< A premise settles the conclusion; a further premise besides the typings.
    };

    /// @brief The settled shape of a conjecture, in the order of
    ///        `SettledShape`.
    ///
    /// @details
    /// Judges a chain of atoms under the anchor (`chainOfAtoms`) when the
    /// batch declares a unit or a zero of an operator (`operator_units`,
    /// `operator_zeros`). A conclusion that holds for every number
    /// (`holdsForEveryNumber`) follows from its typings alone, so further
    /// premises only weaken it: `a · b = c, 1 ≤ d ⇒ 1 ∣ d` says less than
    /// `d ∈ ℕ ⇒ 1 ∣ d`. A positive premise that holds for every number can be
    /// dropped (`a + b = c, 1 ∣ c ⇒ a ≤ c`); a negated one never holds, so the
    /// conjecture is vacuous. A conclusion a premise settles through the
    /// definition (`settlingPremise`) follows from that premise alone, so a
    /// further premise only weakens the two-atom conjecture
    /// (`a · b = c, b ≤ a ⇒ a ∣ c`). Typings are the premises `in[x,S]` over
    /// the anchor's number set `S`. A conjecture of none of the shapes, or no
    /// chain of atoms, is `None` (D-764).
    ///
    /// @param conj Pool conjecture text.
    /// @return The first shape the conjecture has, or `SettledShape::None`.
    /// @pre The constructor ran (witnesses, commutative operators, units and zeros resolved).
    SettledShape settledShape(const std::string& conj) const;

    /// @brief Drop the conjectures of a settled shape.
    ///
    /// @details
    /// Removes every conjecture of `pool` whose `settledShape` is not
    /// `SettledShape::None` and keeps the order of the others. `run` calls it
    /// outside incubator mode right after the relation rules, when the batch
    /// declares a unit or a zero of an operator.
    ///
    /// @param pool The batch's pool; the removed conjectures are erased.
    /// @param universalConclusion Out: removed for a conclusion that holds for every number.
    /// @param universalPremise Out: removed for a premise that holds for every number.
    /// @param witnessedConclusion Out: removed for a conclusion a premise settles, with a further premise.
    /// @return Number of conjectures removed.
    int dropSettledShapes(std::vector<std::string>& pool, int& universalConclusion, int& universalPremise,
                          int& witnessedConclusion) const;

    /// @brief Does the conjecture hold a positive premise of an expression
    ///        that may be a premise only when negated?
    ///
    /// @details
    /// An expression whose usage says `allow_positive_premise = false`
    /// (the run configurator's "May be a positive premise: no") is a
    /// premise only in negated form. A positive equality premise only
    /// renames a variable or names a constant: `a = b, a < c ⇒ b ≤ c` says
    /// what `a < c ⇒ a ≤ c` says, while `a ≠ b ⇒ …` is a condition of its
    /// own. The positive row is still built, since the negated variant is
    /// derived from it (`generateNegatedPremiseVariants`); this judgement
    /// runs on the pool afterwards. Judges a chain of atoms and negated
    /// atoms under the anchor; the conclusion is not a premise, and any
    /// other conjecture is kept.
    ///
    /// @param conj Pool conjecture text.
    /// @return True when a positive premise atom's expression has
    ///         `allow_positive_premise = false`.
    /// @invariant An atom of an expression outside the batch config asserts.
    bool holdsBarredPositivePremise(const std::string& conj) const;

    /// @brief Drop the conjectures with a positive premise of an expression
    ///        that may be a premise only when negated.
    ///
    /// @details
    /// Removes every conjecture of `pool` for which
    /// `holdsBarredPositivePremise` holds and keeps the order of the
    /// others. `run` calls it right after the relation rules when an
    /// expression of the batch has `allow_positive_premise = false`: the
    /// negated variants are in the pool by then, the addon rows that
    /// follow are not judged (D-709).
    ///
    /// @param pool The batch's pool; the removed conjectures are erased.
    /// @return Number of conjectures removed.
    int dropBarredPositivePremises(std::vector<std::string>& pool) const;

    // ---- Template addon: injectivity-contrapositive stumps ----

    /// @brief Names of operators eligible for the template addon.
    ///
    /// @details
    /// An operator qualifies when it has exactly one input argument,
    /// exactly one output argument, and a positive
    /// `max_count_per_conjecture`. Additionally the whole addon is
    /// gated on equality: when `=` is absent from the config or
    /// carries `max_count_per_conjecture == 0`, the returned list is
    /// empty regardless of the operators (the template's negated
    /// equalities would cite an expression the batch does not use).
    /// Names are returned in `expressionOrder` (JSON key order) so
    /// the emission order is deterministic across runs.
    ///
    /// @return Qualifying operator names; empty when equality is not
    ///         usable in this batch.
    std::vector<std::string> templateQualifyingOperators() const;

    /// @brief Build the injectivity-contrapositive stump for one
    ///        single-input operator.
    ///
    /// @details
    /// The stump encodes `op(a)=b and op(c)=d and b!=d implies a!=c`
    /// with digit
    /// variable names: `a=1, b=2` in the first premise copy,
    /// `c=3, d=4` in the second, and one fresh shared variable
    /// (`5`, `6`, ...) per remaining operator slot, identical in both
    /// copies and bound by no stump binder. For `in2` the result is
    /// `(>[1,2](in2[1,2,5])(>[3,4](in2[3,4,5])(>[]!(=[2,4])!(=[1,3]))))`.
    /// Because the stump binds `1..4` itself, `findArgMap` leaves
    /// exactly the shared slot variables free, so the anchor-coupling
    /// enumeration couples only those to anchor slots of matching
    /// type — in all possible ways, like any other body.
    ///
    /// @param opName Config key of a qualifying operator; must be a
    ///               member of `templateQualifyingOperators()`.
    /// @return `(stump, defSetMap)` — the stump text and its free-arg
    ///         map from `findArgMap` (only the shared slot variables).
    std::pair<std::string, DefSetMap> buildTemplateStump(const std::string& opName) const;

    /// @brief Generate all template-addon conjectures for this batch.
    ///
    /// @details
    /// For every qualifying operator, builds the stump via
    /// `buildTemplateStump` and routes it through the standard
    /// string-path anchor attachment `singleExprAnchorConnection`,
    /// which enumerates every coupling of the stump's free slot
    /// variables to anchor slots and applies the standard filters.
    /// The bundles are concatenated in operator order. The mirrored
    /// lane stays empty by construction (the head `!(=[..])` is not
    /// an operator, so `createReshuffledMirrored` yields `""`).
    ///
    /// @pre `mappingsMapAnchor_` and `allPermutations_` are
    ///      populated (`run()` pre-computation).
    /// @return Concatenated `WorkerResult` across all qualifying
    ///         operators; empty lists when none qualify.
    WorkerResult generateTemplateConjectures() const;

    // ---- Totality addon: typed totality of non-symmetric relations ----

    /// @brief Names of the relations the totality addon formulates.
    ///
    /// @details
    /// Every relation of the batch (two input arguments, no output) whose
    /// config states `symmetric: false` (D-677). No
    /// other rule of the batch applies: neither the relation's count nor
    /// its negation, head, combination or slot rules. Names are returned
    /// in `expressionOrder`.
    ///
    /// @return Qualifying relation names; empty when the batch has no
    ///         non-symmetric relation.
    /// @invariant The two inputs of a non-symmetric relation are numbers
    ///            (`(1)`): the addon types them with `in[x,N]`.
    std::vector<std::string> totalityQualifyingRelations() const;

    /// @brief Whether a qualifying relation is the strict part of another
    ///        non-symmetric relation.
    ///
    /// @details
    /// A relation R is the strict part of a relation Q when R's definition
    /// is an AND of exactly two parts: a positive, explicit usage of Q — a
    /// relation other than R that also states `symmetric: false` (two
    /// inputs, no output) — over R's two inputs, and the negated equality
    /// of R's two inputs; parts and arguments in either order. A definition
    /// that writes Q's body out instead of naming Q does not qualify. Such
    /// an R never relates a number to itself, so besides its plain totality
    /// `generateTotalityConjectures` formulates its trichotomy
    /// `a∈N, b∈N, ¬R(a,b), a≠b → R(b,a)`. FTA's `strictOrder[N,+,n,m]` is
    /// `(preorder[N,+,n,m])` and `!(=[n,m])` (D-682).
    ///
    /// @param name A relation of `totalityQualifyingRelations`.
    /// @return True when its definition has that shape; false for every
    ///         other definition, an atomic expression's included.
    /// @invariant Every expression a definition names is defined in the
    ///            batch config (asserted).
    /// @see generateTotalityConjectures
    bool isStrictPartOfRelation(const std::string& name) const;

    /// @brief Formulate the typed totality of every non-symmetric relation.
    ///
    /// @details
    /// The core search writes no `in[x,N]` premise, so it never builds the
    /// typed totality `a∈N, b∈N, ¬R(a,b) → R(b,a)` of a relation. For each
    /// relation of `totalityQualifyingRelations` and each filling of its
    /// other slots with anchor arguments of the slot's type (odometer order
    /// over the slots), emits
    /// `(>[anchor](Anchor)(>[a](in[a,N])(>[b](in[b,N])(>[]!(R[..a..b..])(R[..b..a..])))))`
    /// with `a`, `b` numbered after the anchor's arguments and `N` the
    /// anchor argument at its single `P(1)` slot. The batch's conjecture
    /// rules (counts, caps, patterns, heads, combinations) do not apply;
    /// the CE filter and the prover decide which rows hold. A relation
    /// whose other slot has no anchor argument of its type has no filling.
    /// For a relation `isStrictPartOfRelation` names, each filling's plain
    /// row is followed by its trichotomy
    /// `(>[anchor](Anchor)(>[a](in[a,N])(>[b](in[b,N])(>[]!(R[..a..b..])(>[]!(=[a,b])(R[..b..a..]))))))`
    /// (D-682) and then by its asymmetry
    /// `(>[anchor](Anchor)(>[a,b](R[..a..b..])!(R[..b..a..])))`, in which
    /// the relation's own atom binds both numbers
    /// (D-692).
    ///
    /// @return The totality conjectures in relation, then filling order, a
    ///         strict relation's trichotomy and asymmetry right after its
    ///         plain row; empty when the batch has no non-symmetric relation.
    /// @pre The config defines `in`; the anchor has exactly one `P(1)` slot.
    std::vector<std::string> generateTotalityConjectures() const;

    // ---- Int-path: encode/decode ----

    /// @brief Build `nameMap_` from every expression name, handle,
    ///        and def-set text appearing in `config_.data`. Called
    ///        once during construction.
    void buildNameMap();

    /// @brief Populate `intExprConfigs_` (indexed by nameId) plus
    ///        the per-defSetId limit arrays from `config_`.
    ///
    /// @details
    /// Walks every `ExpressionDescription` once, projecting it
    /// into the dense int16_t per-expression record. A second
    /// pass over the per-type config maps populates
    /// `maxForDefSets_`, `maxForUncombDefSets_`,
    /// `maxForDefSetsPrior_`, and `maxComplexityAnchorConn_`.
    /// After this returns the int-path hot loop can answer every
    /// per-expression / per-def-set query with a single indexed
    /// read.
    void buildIntExprConfigs();

    /// @brief Serialize an MPL expression string into a flat
    ///        `IntConjBuf`.
    ///
    /// @details
    /// Walks `expr` block by block, emitting `[boundCount,
    /// bv0..bvN, nameId, arity, arg0..argN]` per quantifier layer.
    /// The output buffer is suitable for the int-path filter
    /// cascade — no further string-form parsing is needed once it
    /// is built. Inverse of `decodeExpr`; round-trip is
    /// byte-stable on every conjecture emitted by the conjecturer
    /// (tested via `intpath_*` suite).
    ///
    /// @param expr Expression in numbered-variable form.
    /// @return Encoded buffer with `len <= MAX_CONJ_BUF`.
    IntConjBuf encodeExpr(const std::string& expr) const;

    /// @brief Deserialize a flat `IntConjBuf` back into its MPL
    ///        string form. Inverse of `encodeExpr`.
    ///
    /// @details
    /// Walks the buffer block by block, reconstructing the
    /// `(>[bv0,bv1](nameHandle[arg0,arg1])(...))` shape. The
    /// returned string is byte-equivalent to the input of
    /// `encodeExpr` for any expression the conjecturer emits.
    std::string decodeExpr(const IntConjBuf& buf) const;

    /// @brief Serialize a string-keyed `DefSetMap` into the
    ///        parallel-array `IntDefSetMap`.
    ///
    /// @details
    /// Each `argId` is decoded from the stringified arg name
    /// (e.g. `"5"` -> `5`); each def-set text goes through
    /// `nameMap_.encode`. The combinable / connectable bools are
    /// projected to int16_t.
    IntDefSetMap encodeDefSetMap(const DefSetMap& dsm) const;

    /// @brief Deserialize an `IntDefSetMap` back into a
    ///        string-keyed `DefSetMap`. Inverse of
    ///        `encodeDefSetMap`.
    DefSetMap decodeDefSetMap(const IntDefSetMap& idsm) const;

    // ---- Int-path: connection ----

    /// @brief Int-path: merge two encoded expressions via a
    ///        connection map and binary-sign vector. Hot-path
    ///        twin of `connectExpressions`.
    ///
    /// @details
    /// `subMap` carries the bijection between a subset of `map1`'s
    /// args and a subset of `map2`'s args; `binaryList` carries
    /// one sign bit per merge slot to enumerate negation variants.
    /// `connectToAnchor` toggles whether the second expression is
    /// the anchor (uses `mappingsMapAnchor_` instead of
    /// `mappingsMap_`). Outputs are written into `outExpr` /
    /// `outMap` (caller-owned) to avoid per-call allocation; this
    /// keeps the hot loop allocation-free.
    ///
    /// @return `true` on a successful merge; `false` on rejection.
    bool connectExpressionsInt(
        const IntConjBuf& expr1, const IntConjBuf& expr2,
        const IntDefSetMap& map1, const IntDefSetMap& map2,
        const IntConnMap& subMap,
        const int16_t* binaryList, int binaryLen,
        bool connectToAnchor,
        IntConjBuf& outExpr, IntDefSetMap& outMap) const;

    /// @brief Int-path: enumerate every connection map between two
    ///        encoded def-set maps. Hot-path twin of
    ///        `makeAllConnectionMaps`.
    ///
    /// @details
    /// Walks the precomputed `mappingsMap` (or `mappingsMapAnchor_`
    /// when `withAnchor` is true), generating every valid
    /// bijection between the two arg sets. Output appended to
    /// `outMaps`. With `domains` (the anchor step only), a map in
    /// which an argument of `argsMap1` takes an anchor argument its slot
    /// rules bar, or stays a variable where they forbid it, is not
    /// built; the remaining maps keep their order.
    ///
    /// @param argsMap1    Def-set map of the first input (at the anchor
    ///                    step, the connected chain).
    /// @param argsMap2    Def-set map of the second input (at the anchor
    ///                    step, the anchor).
    /// @param withAnchor  `true` at the anchor step.
    /// @param mappingsMap Precomputed mapping tables.
    /// @param outMaps     Receives the maps.
    /// @param domains     The slot rules' admissible values per argument
    ///                    of `argsMap1` (`anchorSlotDomainsInt`); nullptr
    ///                    for no restriction.
    /// @pre `domains` is nullptr unless `withAnchor`.
    void makeAllConnectionMapsInt(
        const IntDefSetMap& argsMap1, const IntDefSetMap& argsMap2,
        bool withAnchor, const MappingsMap& mappingsMap,
        std::vector<IntConnMap>& outMaps,
        const AnchorSlotDomains* domains = nullptr) const;

    /// @brief What the slot rules let each open argument of a connected
    ///        chain become at the anchor step.
    ///
    /// @details
    /// The slot rules "never" and "only" (`ConfigurationData::slot_values`)
    /// say which anchor arguments an argument slot of an MPL may take; the
    /// exclusion patterns compiled from the same rules reject a finished
    /// conjecture that breaks them. This function applies the rules where
    /// the values are assigned: for each open argument of `chain` (an entry
    /// of `chainDefSets`) it intersects the admissible anchor arguments of
    /// every slot that holds it, and lets it stay a variable only when its
    /// definition set is `(1)` (the one kind of argument the anchor step
    /// may leave open, `openPremiseArgumentQualifies`) and no slot holding
    /// it is under an `only` rule. A bound argument of `chain` (one no
    /// entry of `chainDefSets` lists) in an `only` slot is a variable where
    /// the rule admits none, so no anchor map can satisfy the rules.
    ///
    /// @param chain        Block encoding of the reshuffled connected
    ///                     chain.
    /// @param chainDefSets Def-set map of `chain`'s open arguments.
    /// @param domains      Receives, per open argument id, its admissible
    ///                     anchor arguments and whether it may stay open.
    /// @return `false` when a bound argument sits in an `only` slot, or an
    ///         open argument can neither take an admissible anchor
    ///         argument nor stay open: the anchor step then builds no
    ///         candidate from `chain`; `true` otherwise.
    bool anchorSlotDomainsInt(const IntConjBuf& chain, const IntDefSetMap& chainDefSets,
                              AnchorSlotDomains& domains) const;

    /// @brief Whether an anchor map keeps every uniform slot of `chain`
    ///        on one object.
    ///
    /// @details
    /// A uniform slot (`ConfigurationData::uniform_slots`, the run
    /// configurator's "same in every atom") holds the same object in every
    /// atom of its MPL; the exclusion pattern compiled from the rule
    /// rejects a finished conjecture in which two such atoms differ there.
    /// The object of a chain argument after the anchor step is the anchor
    /// argument `anchorMap` maps it to, or the argument itself when it
    /// stays a variable (`anchorMap` leaves it unmapped or maps it to
    /// itself).
    ///
    /// @param chain     Block encoding of the reshuffled connected chain.
    /// @param anchorMap An anchor map of the chain; its ids are `chain`'s
    ///                  ids shifted past the anchor's arguments.
    /// @return `true` when, for every MPL and uniform slot, all atoms of
    ///         the MPL in `chain` hold one object there.
    bool uniformSlotsAgreeInt(const IntConjBuf& chain, const IntConnMap& anchorMap) const;

    // ---- Int-path: filters ----

    /// @brief Int-path twin of `repetitionsExist`. Reject when the
    ///        same leaf (same `nameId` AND same arg list) appears
    ///        more than once in `buf`. NOT about repeated arg ids
    ///        inside a single leaf.
    bool repetitionsExistInt(const IntConjBuf& buf) const;

    /// @brief Int-path twin of `numbersGood`. Per-expression
    ///        occurrence-count cap: counts how many times each
    ///        registered nameId appears in `buf`; rejects when
    ///        any count exceeds its `maxCountPerConj`.
    bool numbersGoodInt(const IntConjBuf& buf) const;

    /// @brief Int-path twin of `checkDefSets`. Reject if def-set
    ///        type per-arg counts exceed the per-type
    ///        `max_values_for_def_sets` /
    ///        `max_values_for_uncomb_def_sets` caps.
    bool checkDefSetsInt(const IntDefSetMap& argMap) const;

    /// @brief Int-path twin of `checkComplexityLevelForDefSets`.
    ///        Reject if any def-set type's complexity exceeds the
    ///        configured cap while building (consults
    ///        `maxComplexityAnchorConn_`).
    bool checkComplexityLevelInt(const IntDefSetMap& argMap, int complexityLevel) const;

    /// @brief Int-path twin of `checkDefSetsPriorToConnection`.
    ///        Pre-merge per-type cap: reject when the union of
    ///        args from both sides would exceed the configured
    ///        prior-connection cap.
    bool checkDefSetsPriorInt(const IntDefSetMap& argsStmt, const IntDefSetMap& argsGT) const;

    /// @brief Int-path twin of `exprGood2`. Final survivor gate
    ///        at the int-path level — combines numeric-arg
    ///        contiguity, per-type combinable / uncombinable caps,
    ///        and operator-block accounting.
    bool exprGood2Int(const IntConjBuf& buf, int nse, const IntDefSetMap& connMap) const;

    /// @brief Int-path twin of `onlyInHeadGood`. Reject when a
    ///        "head-only" expression appears outside the head
    ///        position of `buf`.
    bool onlyInHeadGoodInt(const IntConjBuf& buf) const;

    /// @brief Int-path twin of `prohibitedHeadsGood`. Reject when
    ///        the head of `buf` is on `config_.prohibited_heads`.
    bool prohibitedHeadsGoodInt(const IntConjBuf& buf) const;

    /// @brief Count identity entries in `connMap` (entries
    ///        `k -> k`). Int-path twin of
    ///        `getNumberRemovableArgs`.
    int getNumberRemovableArgsInt(const IntConnMap& connMap) const;

    /// @brief Sort `removableArgs` (length `numRemovable`) by
    ///        their first-occurrence position inside `expr`.
    ///        Result written to `sortedOut` (caller-owned, must
    ///        hold `numRemovable` entries).
    void sortByOccurrenceInt(const IntConjBuf& expr, const int16_t* removableArgs, int numRemovable,
                             int16_t* sortedOut) const;

    /// @brief Int-path twin of `countOperatorOccurrences`. Counts
    ///        operator-block headers in `buf`.
    int countOperatorOccurrencesInt(const IntConjBuf& buf) const;

    /// @brief Integer-path twin of `reshuffle(decodeExpr(expr), true)`
    ///        for the plain connected chains a worker builds.
    ///
    /// @details
    /// `expr` is a chain of one or more premise leaves and a head leaf
    /// (`connectExpressionsInt` output: no negation, no existence head).
    /// Reproduces the string reshuffle step by step: the permutation
    /// table `allPermutations_[chainLen]` in its order; the anchor pin
    /// (only permutations starting with the first premise whose
    /// `(name[` contains the anchor handle); each bound variable placed
    /// at the first permuted level whose leaf uses it, in that leaf's
    /// first-occurrence order (`orderByPattern`); first-occurrence
    /// renaming over the permuted leaves and then the head; every
    /// candidate rendered to bytes and the lexicographically smallest
    /// kept (first wins ties). The definition-set map follows
    /// `findArgMap` on the input — a deeper part of the chain overrides
    /// an outer leaf, a later position overrides an earlier one, each
    /// level removes its bound variables — re-keyed by the winner's
    /// renaming and ordered by the decimal text of the keys, as
    /// `encodeDefSetMap` iterates the string map. Nothing is allocated.
    ///
    /// @param expr Connected chain in block encoding.
    /// @param out  Receives the canonical text, its block encoding, its
    ///             definition-set map and its `(>[` count.
    /// @return None.
    /// @invariant `out.text` equals the string reshuffle's canonical form,
    ///            `out.buf == encodeExpr(out.text)`, and `out.defSets`
    ///            equals `encodeDefSetMap` of its definition-set map.
    /// @see reshuffle — the string-path original (parity test
    ///      `reshuffle_int_matches_string_reshuffle_*`).
    void reshuffleInt(const IntConjBuf& expr, IntReshuffle& out) const;

    /// @brief Int-path twin of
    ///        `checkConjectureComplexityPerOperator`. Reject if
    ///        appending `statement` to `growingTheorem` would push
    ///        any per-operator complexity over its config cap.
    bool checkComplexityPerOpInt(const IntConjBuf& growingTheorem, const IntConjBuf& statement) const;

    // ---- Int-path: workers ----

    /// @brief Whether a connected (not yet anchored) expression becomes
    ///        a growing theorem for the next round.
    ///
    /// @details
    /// True when the expression combines fewer simple expressions than
    /// `max_number_simple_expressions` and its definition-set map has a
    /// numeric argument to connect through. Both are properties of the
    /// expression alone, so every arrival of the same expression gets the
    /// same answer and the workers can drop the other connections before
    /// the main loop sees them.
    ///
    /// @param nse     Simple expressions combined in the expression.
    /// @param defSets Encoded definition-set map of the expression.
    /// @return `true` when the expression grows further.
    bool qualifiesAsGrowingTheorem(int nse, const IntDefSetMap& defSets) const;

    /// @brief Int-path twin of `singleThreadCalculation`. Hot-path
    ///        per-candidate driver.
    ///
    /// @details
    /// Drives the per-candidate int-path filter cascade. Mirror
    /// of `singleThreadCalculation` on the string path. Both paths
    /// must agree on output (see `worker_*` test category).
    ///
    /// @return Filled `WorkerResult`.
    WorkerResult singleThreadCalculationInt(
        const IntConjBuf& intStatement, const IntConjBuf& intGrowingTheorem,
        int nseStatement, int nseGrowingTheorem,
        const IntDefSetMap& intArgsStatement, const IntDefSetMap& intArgsGrowingTheorem) const;

    /// @brief Int-path twin of `singleExprAnchorConnection`.
    ///        Attach a single encoded expression directly to the
    ///        encoded anchor (`nse = 1` path).
    WorkerResult singleExprAnchorConnectionInt(
        const IntConjBuf& intExpr, const IntDefSetMap& intExprDefSets) const;
};

} // namespace conj
