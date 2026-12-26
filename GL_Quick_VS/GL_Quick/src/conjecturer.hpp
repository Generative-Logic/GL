
/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschraenkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include <string>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include <algorithm>
#include <string_view>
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
/// type-position table used by `checkDefSets*` and anchor slot
/// domain grouping cleanly above `gl::ExecutionParameters::MAX_ARITY`.
static constexpr int MAX_PER_GROUP   = 24;

/// @brief Capacity ceiling for dense `nameMap_` id-indexed tables.
///
/// @details
/// `buildIntExprConfigs` asserts `nameMap_.nextId <= MAX_NAME_IDS` so
/// stack arrays indexed by `nameId` or `defSetId` never truncate or
/// silently bypass checks.
static constexpr int MAX_NAME_IDS    = 512;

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

/// @brief Flat `IntConjBuf` paired with per-block negation flags.
///
/// @details
/// Keeps positive and negated-premise / negated-conclusion conjecture variants
/// in integer form throughout post-anchor filtering, compiled exclusion-pattern
/// matching, canonical reshuffling, and mirror generation.
///
/// @invariant `negated[i] != 0` iff block `i` is wrapped in `!(...)`.
struct SignedIntConjBuf {
    /// @brief Underlying block-encoded expression buffer.
    IntConjBuf buf;

    /// @brief Per-block negation flag (0 = positive, 1 = negated).
    uint8_t negated[MAX_CONJ_ARGS] = {};
};

/// @brief Compact stack-friendly decoded view of an `IntConjBuf` or
///        `SignedIntConjBuf`.
///
/// @details
/// Populated in a single linear pass over the flat buffer so multi-pass integer
/// filters inspect blocks, bound-variable slices, and leaf arguments with zero
/// heap allocation.
struct ParsedChainInt {
    /// @brief Decoded view of one block in the implication chain.
    struct Block {
        int16_t boundCount = 0;
        int16_t bvOffset = 0;
        int16_t nameId = 0;
        int16_t arity = 0;
        int16_t args[gl::ExecutionParameters::MAX_ARITY] = {};
        uint8_t negated = 0;
    };

    /// @brief Number of populated entries in `blocks`.
    int numBlocks = 0;

    /// @brief Block entries in chain order, conclusion last.
    Block blocks[MAX_CONJ_ARGS];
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

    /// @brief 0-based positions, within the signature, of the arguments
    ///        the definition determines once its other arguments are
    ///        given (config field `uniquely_definable`): the set an
    ///        enumeration defines, an operator's result. Read by
    ///        `checkInputVariablesTheoremOperatorHead`.
    std::vector<int> indices_uniquely_definable;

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

    /// @brief Allow this `(1)`-output operator to emit operator-existence
    ///        special shapes (ground numbered existence queries in incubator
    ///        mode, or domain-guarded existence conjectures in main batches).
    bool allow_special_shapes = false;

    /// @brief Allow this unary property or 2-input relation (with one input
    ///        anchored via slot rules) to act as a unary domain predicate in
    ///        operator-existence special shapes.
    bool allow_as_domain = false;

    /// @brief Rewrite positive operator conclusions into equality heads in
    ///        incubator mode.
    ///
    /// @details
    /// Default `true`: in `incubator_mode`, `reformulateOperatorHead` turns an
    /// operator head `(op[..., a])` into `(>[x](op[..., x])(=[x, a]))` and
    /// prover contradiction/back-reformulation paths match the equality form.
    /// When `false`, the operator is conjectured, proved, and disproved in its
    /// direct signature without `=[...]` heads.
    bool incubator_equality_head = true;

    /// @brief Back-reformulate proved incubator equality-head theorems into
    ///        direct operator conclusions when `incubator_equality_head` is enabled.
    bool incubator_back_reformulation = true;

    /// @brief For a relation (two input arguments, no output): does it
    ///        keep its meaning when its two inputs are exchanged? Read
    ///        from the config's `symmetric` field, which every relation
    ///        states; `false` for every other expression. Read by the
    ///        totality addon (`totalityQualifyingRelations`), relation
    ///        rule 3 (`comparisonsOutnumberOperators`) and the closure-law
    ///        recognizers (`closureLawRelation`, and through
    ///        `IntExprConfig::symmetric` `closureLawRelationInt`).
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

    /// @brief Maximum distinct downstream operator consumer positions for any
    ///        single-producer intermediate operator output (`>= 1`).
    ///
    /// @details
    /// Default `1` restricts intermediate operator outputs to tree-like single
    /// consumption (`nIn == 1 && nOut == 1`). Raising to `k >= 2` permits
    /// feed-forward DAG sharing where one operator output feeds up to `k`
    /// distinct operator input positions while keeping mixed self-loops and
    /// relation comparisons rejected.
    int max_operator_output_uses = 1;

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
    /// settles through a premise beside further premises, also once an
    /// equality of the conjecture is substituted. Empty together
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

/// @brief Explicit finite tuple restriction on selected 1-based slots of one MPL.
///
/// @details
/// Authored by the run configurator (`slot_tuples[mpl]`) to restrict combinations
/// of anchor arguments assigned to `slots` without expanding the Cartesian product
/// of individual `slot_values` bounds.
struct SlotTupleRule {
    /// @brief 1-based slot numbers restricted together, matching each row of `tuples`.
    std::vector<int> slots;

    /// @brief Sorted unique 1-based anchor argument tuples admitted at `slots`.
    std::vector<std::vector<int>> tuples;
};

/// @brief Optional tuple-level containment mode for `allowed_producer_pairs`.
///
/// @details
/// Controls whether the non-output argument tuples of the two matched
/// producer premises feeding `slotA` and `slotB` must satisfy a subset or
/// superset relation after anchor mapping.
enum class ProducerPairContainment : uint8_t {
    /// @brief No containment check beyond the producer pair allowlist.
    None = 0,

    /// @brief Every tuple of producer A occurs in producer B (`A ⊆ B`).
    Subset = 1,

    /// @brief Every tuple of producer B occurs in producer A (`B ⊆ A`).
    Superset = 2
};

/// @brief Allowed premise-producer pairs for two 1-based argument slots of a concluding MPL.
///
/// @details
/// Authored by the run configurator (`allowed_producer_pairs[headMpl]`) to keep
/// only premise producer pairs whose trailing output arguments feed `slotA` and
/// `slotB` of `headMpl`, optionally permitting identical producer premises
/// (`allowSame == true` when both atoms use the same MPL and identical mapped
/// non-output arguments) and optionally enforcing tuple-level subset or
/// superset containment between their non-output arguments.
struct AllowedProducerPairRule {
    /// @brief First constrained 1-based slot index on the concluding MPL.
    int slotA = 0;

    /// @brief Second constrained 1-based slot index on the concluding MPL.
    int slotB = 0;

    /// @brief Permit both arguments to come from the same producer MPL when all
    ///        mapped non-output arguments agree (diagonal `P = Q` cases).
    bool allowSame = false;

    /// @brief Ordered `(producerA, producerB)` MPL name pairs permitted at `(slotA, slotB)`.
    std::vector<std::pair<std::string, std::string>> pairs;

    /// @brief Optional tuple-level containment check enforced between matched
    ///        producer atoms (`None` when omitted in JSON).
    ProducerPairContainment containment = ProducerPairContainment::None;

    /// @brief Width of each element tuple in producer non-output arguments
    ///        (`1` for finite sets, `2` for binary relations; `0` when
    ///        `containment == None`).
    int elementArity = 0;
};

/// @brief Producer tuple-coordinate membership rule for a concluding MPL.
///
/// @details
/// Authored by the run configurator (`producer_contains_slot[headMpl]`) to
/// require that whenever a listed producer premise feeds `producerSlot` of
/// `headMpl`, the anchor-mapped argument at `valueSlot` appears at offset
/// `coordOffset` in at least one `elementArity`-tuple of that producer's
/// non-output arguments. Unlisted producers remain unconstrained.
struct ProducerContainsSlotRule {
    /// @brief 1-based slot on the concluding MPL fed by a producer's output.
    int producerSlot = 0;

    /// @brief 1-based slot on the concluding MPL whose mapped value must appear.
    int valueSlot = 0;

    /// @brief Width of each tuple in the producer's non-output arguments.
    int elementArity = 0;

    /// @brief 0-based coordinate offset inside each tuple to match against `valueSlot`.
    int coordOffset = 0;

    /// @brief Producer MPL names subject to this membership check.
    std::vector<std::string> producers;
};

/// @brief Reference to one 1-based slot of an MPL with optional anchor-value conditions.
///
/// @details
/// Used inside `DisjointSlotGroupRule` (`disjoint_slot_groups` in compiled
/// config JSON) to select arguments from atoms whose `mpl` and optional
/// `when` / `when_not` `[slot, anchorValue]` conditions match after anchor mapping.
struct DisjointSlotRef {
    /// @brief Target MPL expression name.
    std::string mpl;

    /// @brief 1-based argument slot whose mapped argument is collected.
    int slot = 0;

    /// @brief Required `[1-based slot, 1-based anchor value]` pairs that must match.
    std::vector<std::pair<int, int>> when;

    /// @brief Required `[1-based slot, 1-based anchor value]` pairs that must NOT match.
    std::vector<std::pair<int, int>> whenNot;
};

/// @brief Symmetric propagation edge linking two 1-based slots of an MPL with optional anchor conditions.
///
/// @details
/// Used inside `DisjointSlotGroupRule::propagateA` and `DisjointSlotGroupRule::propagateB`
/// (`disjoint_slot_groups` in compiled config JSON) to propagate group membership symmetrically
/// between resolved arguments at `slotA` and `slotB` whenever an atom matches `mpl` and optional
/// `when` / `when_not` `[slot, anchorValue]` conditions after anchor mapping.
struct DisjointSlotPropEdge {
    /// @brief Target MPL expression name.
    std::string mpl;

    /// @brief First 1-based argument slot linked by this propagation edge.
    int slotA = 0;

    /// @brief Second 1-based argument slot linked by this propagation edge.
    int slotB = 0;

    /// @brief Required `[1-based slot, 1-based anchor value]` pairs that must match.
    std::vector<std::pair<int, int>> when;

    /// @brief Required `[1-based slot, 1-based anchor value]` pairs that must NOT match.
    std::vector<std::pair<int, int>> whenNot;
};

/// @brief Pair of slot selector groups whose resolved (and propagated) arguments must remain disjoint.
///
/// @details
/// Authored by the run configurator (`disjoint_slot_groups` in compiled config
/// JSON); collects resolved arguments for `groupA` and `groupB`, transitively
/// expands `groupA` along `propagateA` edges and `groupB` along `propagateB`
/// edges until reaching a fixpoint, and rejects any conjecture where the two
/// expanded sets intersect.
struct DisjointSlotGroupRule {
    /// @brief First slot selector group.
    std::vector<DisjointSlotRef> groupA;

    /// @brief Second slot selector group, kept disjoint from `groupA`.
    std::vector<DisjointSlotRef> groupB;

    /// @brief Optional symmetric propagation edges expanding `groupA`.
    std::vector<DisjointSlotPropEdge> propagateA;

    /// @brief Optional symmetric propagation edges expanding `groupB`.
    std::vector<DisjointSlotPropEdge> propagateB;
};

/// @brief Alternative required positive domain premise paired with a partial-predicate head.
///
/// @details
/// Authored inside `required_premises[].conclusion_requires` in compiled config JSON;
/// when a positive atom matching the parent rule's `premise` appears as a conjecture's
/// conclusion, at least one alternative in `conclusionRequires` must match a positive
/// premise atom on every `[1-based pSlot, 1-based rSlot]` pair in `sharedSlots`.
struct RequiredPremiseAlt {
    /// @brief Domain-predicate MPL allowed to justify the concluding atom.
    std::string requires;

    /// @brief Matching `[1-based conclusion slot, 1-based requires premise slot]` pairs.
    std::vector<std::pair<int, int>> sharedSlots;
};

/// @brief Required positive domain premise paired with a partial-predicate premise
///        and optional conclusion-domain alternatives.
///
/// @details
/// Authored by the run configurator (`required_premises` in compiled config
/// JSON); whenever a positive atom of `premise` appears among a conjecture's
/// premises, at least one positive atom of `requires` must also appear among
/// its premises and agree on every `[1-based pSlot, 1-based rSlot]` pair in
/// `sharedSlots`. When `conclusionRequires` is non-empty and a positive atom
/// of `premise` appears as the conjecture's conclusion, at least one positive
/// premise atom must satisfy one entry of `conclusionRequires`.
struct RequiredPremiseRule {
    /// @brief Partial-predicate MPL whose premise appearance triggers the requirement.
    std::string premise;

    /// @brief Domain-predicate MPL required among the premises.
    std::string requires;

    /// @brief Matching `[1-based premise slot, 1-based requires slot]` pairs.
    std::vector<std::pair<int, int>> sharedSlots;

    /// @brief Optional disjunctive domain-premise alternatives enforced when `premise` concludes.
    std::vector<RequiredPremiseAlt> conclusionRequires;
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

    /// @brief MPL name -> explicit tuple restriction (`slot_tuples` of the
    ///        compiled config; absent = none).
    std::map<std::string, SlotTupleRule> slot_tuples;

    /// @brief Concluding MPL name -> producer-pair restriction
    ///        (`allowed_producer_pairs` of the compiled config; absent = none).
    std::map<std::string, AllowedProducerPairRule> allowed_producer_pairs;

    /// @brief Concluding MPL name -> producer tuple-coordinate membership rule
    ///        (`producer_contains_slot` of the compiled config; absent = none).
    std::map<std::string, ProducerContainsSlotRule> producer_contains_slot;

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

    /// @brief Block-listed premise-only expression-combinations consulted by
    ///        `prohibitedPremiseCombosGoodInt`.
    std::vector<std::vector<std::string>> prohibited_premise_combinations;

    /// @brief Pairwise disjoint slot-group rules consulted by
    ///        `disjointSlotGroupsAgreeInt`.
    std::vector<DisjointSlotGroupRule> disjoint_slot_groups;

    /// @brief Required domain-premise rules consulted by
    ///        `requiredPremisesAgreeInt` and `requiredPremisesSignedAgreeInt`.
    std::vector<RequiredPremiseRule> required_premises;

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
    /// @brief Block encoding of the canonical candidate.
    IntConjBuf intBuf;

    /// @brief Encoded definition-set map of `intBuf`.
    IntDefSetMap intDefSets;
};

/// @brief FNV-1a hash functor for flat `IntConjBuf` keys in `std::unordered_set`.
struct IntConjBufHash {
    /// @brief Compute 64-bit hash over `buf.data[0..buf.len)`.
    std::size_t operator()(const IntConjBuf& buf) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint64_t lenWord = static_cast<uint64_t>(buf.len);
        h ^= lenWord;
        h *= 1099511628211ULL;
        for (int i = 0; i < buf.len; ++i) {
            h ^= static_cast<uint16_t>(buf.data[i]);
            h *= 1099511628211ULL;
        }
        return static_cast<std::size_t>(h);
    }
};

/// @brief Packed per-argument definition-set descriptor stored inside `PackedGrowingPool`.
///
/// @details
/// Compresses `IntDefSetMap`'s four `int16_t` arrays into 4 bytes per live
/// open argument (`argId`, `combinable`/`connectable` bit flags, and
/// `ConjNameMap` definition-set identifier) for flat contiguous slab storage.
///
/// @invariant `sizeof(PackedDefSetItem) == 4`.
/// @invariant Bit `0` of `flags` is `combinable`; bit `1` is `connectable`.
struct PackedDefSetItem {
    /// @brief Compact variable identifier (`0..255`).
    uint8_t argId = 0;

    /// @brief Bit `0` = `combinable`, bit `1` = `connectable`.
    uint8_t flags = 0;

    /// @brief `ConjNameMap` identifier of the definition-set text.
    int16_t defSetId = 0;
};
static_assert(sizeof(PackedDefSetItem) == 4, "PackedDefSetItem must be 4 bytes");

/// @brief Compact slab + open-addressing deduplication pool for `Conjecturer::run()`.
///
/// @details
/// Replaces separate `std::deque<ExprLeafEntry>` (fixed-capacity inline
/// `IntConjBuf` and `IntDefSetMap`) and `std::unordered_set<IntConjBuf>`
/// hash-node allocations with four contiguous vectors: compact per-entry headers
/// (`entries_`), variable-length `int16_t` expression words (`bufSlab_`),
/// 4-byte `PackedDefSetItem` descriptors (`defSetSlab_`), and an open-addressing
/// 60%-load-factor hash table storing `(entryIdx + 1, hash32)` slots (`hashTable_`).
/// After seeding and wave admission complete on the main thread, workers read and
/// unpack entries concurrently via `unpack()` without locks.
///
/// @invariant `entries_.size() < UINT32_MAX`.
/// @invariant Every occupied slot `s` in `hashTable_` satisfies
///            `1 <= s.entryIdxPlusOne <= entries_.size()` and `s.hash32 == hashBuf32(...)`.
class PackedGrowingPool {
public:
    /// @brief Pre-allocate slab and hash-table capacity for at least @p entryCapacity entries.
    ///
    /// @details
    /// Reserves storage in `entries_`, `bufSlab_`, and `defSetSlab_` and grows
    /// `hashTable_` to a power-of-two size meeting the 60% load ceiling. No-op when
    /// @p entryCapacity is zero.
    ///
    /// @param entryCapacity Expected total entries before reallocation.
    /// @invariant Asserts @p entryCapacity fits within 32-bit entry indexing (Rule 19).
    void reserve(std::size_t entryCapacity);

    /// @brief Append an initial seed entry and register its buffer in `hashTable_` if absent.
    ///
    /// @details
    /// Validates and appends `(nse, buf, defSets)` unconditionally so initial seed
    /// indexing matches `exprList` indices in `Conjecturer::run()`, then records the
    /// index in `hashTable_` only when no equal buffer is already registered.
    ///
    /// @param nse     Simple-expression count (`0..255`).
    /// @param buf     Flat encoded conjecture buffer (`len <= MAX_CONJ_BUF`).
    /// @param defSets Definition-set map of open arguments (`count <= MAX_CONJ_ARGS`).
    /// @invariant Asserts valid bounds on @p nse, @p buf, and @p defSets (Rule 19).
    void appendSeed(int nse, const IntConjBuf& buf, const IntDefSetMap& defSets);

    /// @brief Deduplicate and append a newly generated growing theorem candidate.
    ///
    /// @details
    /// Computes the 32-bit folded FNV-1a + SplitMix64 digest of @p buf and linearly
    /// probes `hashTable_`. If an entry with byte-identical words is present, returns
    /// `false` without mutating the slabs; otherwise appends the entry to the slabs
    /// and registers it in `hashTable_`.
    ///
    /// @param nse     Combined simple-expression count (`0..255`).
    /// @param buf     Canonical flat encoded conjecture buffer (`len <= MAX_CONJ_BUF`).
    /// @param defSets Canonical definition-set map (`count <= MAX_CONJ_ARGS`).
    /// @return `true` if the candidate was novel and inserted; `false` if duplicate.
    /// @invariant Asserts valid bounds on @p nse, @p buf, and @p defSets (Rule 19).
    bool tryInsert(int nse, const IntConjBuf& buf, const IntDefSetMap& defSets);

    /// @brief Check read-only whether a buffer identical to @p buf is already stored.
    ///
    /// @details
    /// Computes `hashBuf32` and linearly probes `hashTable_` without mutating any
    /// slab or table slot. Safe to call concurrently from worker threads while
    /// `Conjecturer::run()` holds `growingPool` immutable during
    /// `PersistentPool::dispatch()`. Returns `false` when the pool is empty.
    ///
    /// @param buf Candidate flat encoded conjecture buffer (`0 <= len <= MAX_CONJ_BUF`).
    /// @return `true` if a byte-identical buffer is registered in `hashTable_`.
    /// @invariant Asserts @p buf.len in `[0, MAX_CONJ_BUF]` and power-of-two table size when non-empty (Rule 19).
    bool contains(const IntConjBuf& buf) const;

    /// @brief Decode entry @p idx into stack-owned `IntConjBuf` and `IntDefSetMap` structs.
    ///
    /// @details
    /// Read-only operation safe across concurrent worker threads while `Conjecturer::run()`
    /// holds `growingPool` immutable during `PersistentPool::dispatch()`.
    ///
    /// @param idx        Zero-based entry index (`idx < size()`).
    /// @param nseOut     Out: stored simple-expression count.
    /// @param bufOut     Out: reconstructed `IntConjBuf`.
    /// @param defSetsOut Out: reconstructed `IntDefSetMap`.
    /// @invariant Asserts @p idx < `entries_.size()` and valid header lengths (Rule 19).
    void unpack(std::size_t idx, int& nseOut, IntConjBuf& bufOut, IntDefSetMap& defSetsOut) const;

    /// @brief Read the stored `nse` wave depth for entry @p idx without unpacking slabs.
    ///
    /// @details
    /// Used by `Conjecturer::run()` for post-chunk memory diagnostics.
    ///
    /// @param idx Zero-based entry index (`idx < size()`).
    /// @return Stored simple-expression count.
    /// @invariant Asserts @p idx < `entries_.size()` (Rule 19).
    int entryNse(std::size_t idx) const;

    /// @brief Return total stored entries (seeds plus admitted growing candidates).
    ///
    /// @details
    /// Constant-time accessor backed by `entries_.size()`.
    ///
    /// @return Number of entries in the pool.
    std::size_t size() const noexcept;

    /// @brief Free all slab and hash-table heap allocations immediately.
    ///
    /// @details
    /// Swaps `entries_`, `bufSlab_`, `defSetSlab_`, and `hashTable_` with empty
    /// vectors so peak growth memory is returned before sorting and post-processing.
    void clearAndRelease() noexcept;

private:
    /// @brief Fixed-size metadata header for one entry stored across the flat slabs.
    struct EntryHeader {
        uint64_t bufOffset = 0;
        uint64_t defOffset = 0;
        uint16_t bufLen = 0;
        uint8_t defCount = 0;
        uint8_t nse = 0;
    };

    /// @brief Open-addressing hash slot storing 1-based entry index and full 32-bit digest.
    struct HashSlot {
        uint32_t entryIdxPlusOne = 0;
        uint32_t hash32 = 0;
    };

    /// @brief Compute 32-bit folded FNV-1a + SplitMix64 digest for an `IntConjBuf` payload.
    ///
    /// @details
    /// Hashes `len` followed by every `int16_t` word in `data[0..len)` and applies a
    /// SplitMix64 avalanche before folding to 32 bits.
    ///
    /// @param data Word pointer (may be null only if @p len == 0).
    /// @param len  Word count (`0 <= len <= MAX_CONJ_BUF`).
    /// @return 32-bit folded hash digest.
    /// @invariant Asserts @p len is in `[0, MAX_CONJ_BUF]` and @p data non-null when `len > 0` (Rule 19).
    static uint32_t hashBuf32(const int16_t* data, int16_t len);

    /// @brief Validate entry inputs and append payload slices into slabs, returning zero-based index.
    ///
    /// @details
    /// Shared writer for `appendSeed` and `tryInsert` so input validation and slab
    /// encoding are never duplicated.
    ///
    /// @param nse     Simple-expression count (`0..255`).
    /// @param buf     Flat encoded conjecture buffer.
    /// @param defSets Definition-set map of open arguments.
    /// @return Zero-based index of the newly appended `EntryHeader`.
    /// @invariant Asserts all range preconditions on @p nse, @p buf, and @p defSets (Rule 19).
    uint32_t appendEntryRaw(int nse, const IntConjBuf& buf, const IntDefSetMap& defSets);

    /// @brief Grow `hashTable_` to maintain <= 60% load factor before inserting another entry.
    ///
    /// @details
    /// Allocates power-of-two capacity (minimum 64) when empty or when
    /// `(entries_.size() + 1) * 10 > hashTable_.size() * 6`.
    void maybeGrowHash();

    /// @brief Rebuild `hashTable_` to power-of-two size @p newCap using stored `hash32` values.
    ///
    /// @details
    /// Re-inserts every occupied slot directly from its cached `hash32` without
    /// touching `bufSlab_`.
    ///
    /// @param newCap Target slot count (power of two `>= 64` and `> entries_.size()`).
    /// @invariant Asserts power-of-two capacity and `newCap > entries_.size()` (Rule 19).
    void rehash(std::size_t newCap);

    /// @brief Exact content comparison between stored entry @p entryIdx and @p buf.
    ///
    /// @details
    /// Checks `bufLen == buf.len` and compares the raw `int16_t` slice with `std::memcmp`.
    ///
    /// @param entryIdx Zero-based index of existing entry.
    /// @param buf      Candidate `IntConjBuf`.
    /// @return `true` when lengths and words match identically.
    /// @invariant Asserts @p entryIdx < `entries_.size()` (Rule 19).
    bool bufEquals(std::size_t entryIdx, const IntConjBuf& buf) const;

    std::vector<EntryHeader> entries_;
    std::vector<int16_t> bufSlab_;
    std::vector<PackedDefSetItem> defSetSlab_;
    std::vector<HashSlot> hashTable_;
};

/// @brief Exact equality predicate for `IntConjBuf` keys.
struct IntConjBufEq {
    /// @brief Compare lengths and `buf.data[0..buf.len)` words.
    bool operator()(const IntConjBuf& a, const IntConjBuf& b) const noexcept {
        if (a.len != b.len) return false;
        return std::memcmp(a.data, b.data, static_cast<std::size_t>(a.len) * sizeof(int16_t)) == 0;
    }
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
    /// @brief Maximum `growing_list` capacity retained across reused wave slots.
    static constexpr std::size_t kMaxRetainedGrowingCap = 64;

    /// @brief Maximum connected/reshuffled/mirror vector capacity retained across reused wave slots.
    static constexpr std::size_t kMaxRetainedConnectedCap = 16;

    /// @brief Intermediate non-anchor connections that grow further,
    ///        in emission order.
    std::vector<GrowingCandidate> growing_list;

    /// @brief Final conjectures (anchor-attached).
    std::vector<std::string> connected_list2;

    /// @brief Canonical-form companion for `connected_list2`.
    std::vector<std::string> reshuffled_list;

    /// @brief Mirror variants emitted via `createReshuffledMirrored`.
    std::vector<std::string> reshuffled_mirrored_list;

    /// @brief Clear all four output vectors while releasing oversized spike allocations.
    ///
    /// @details
    /// Keeps vector buffers intact when their capacity is within
    /// `kMaxRetainedGrowingCap` (for `growing_list`) or `kMaxRetainedConnectedCap`
    /// (for the three string lists) so steady-state wave slots avoid repeated heap
    /// allocation, and swap-frees any vector whose capacity exceeded those ceilings
    /// so rare high-fanout candidates cannot pin permanent memory across waves.
    ///
    /// @invariant All four vectors are empty on return.
    void clearKeepingSmallCapacity() noexcept {
        if (growing_list.capacity() > kMaxRetainedGrowingCap) {
            std::vector<GrowingCandidate>().swap(growing_list);
        } else {
            growing_list.clear();
        }
        auto resetStringVec = [](std::vector<std::string>& v) noexcept {
            if (v.capacity() > kMaxRetainedConnectedCap) {
                std::vector<std::string>().swap(v);
            } else {
                v.clear();
            }
        };
        resetStringVec(connected_list2);
        resetStringVec(reshuffled_list);
        resetStringVec(reshuffled_mirrored_list);
    }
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

/// @brief Compute the worker count used by `parallelForPoolIndexed` for @p n items.
///
/// @details
/// Returns `1` when `n < 256` or `std::thread::hardware_concurrency() <= 1`;
/// otherwise returns `min(hardware_concurrency, n / 64)` so small pools avoid
/// thread-spawn overhead while large pools spread evenly across hardware threads.
///
/// @param n Total number of elements in the range `[0, n)`.
/// @return Positive worker count (`>= 1`).
/// @invariant Pure function; allocates nothing.
/// @see parallelForPoolIndexed.
inline std::size_t parallelPoolWorkerCount(std::size_t n) {
    const unsigned int hc = std::thread::hardware_concurrency();
    return (n >= 256 && hc > 1) ? std::min<std::size_t>(hc, n / 64) : std::size_t(1);
}

/// @brief Run read-only pool evaluation across contiguous worker slices, passing
///        each slice's zero-based worker index to @p fn.
///
/// @details
/// Splits `[0, n)` into up to `parallelPoolWorkerCount(n)` disjoint contiguous
/// slices `[start, end)` and invokes `fn(workerIdx, start, end)` concurrently
/// with `workerIdx` strictly ascending in slice order so callers can collect
/// per-worker results and merge them deterministically without locking.
///
/// @tparam Fn Callable matching `void(std::size_t workerIdx, std::size_t start, std::size_t end)`.
/// @param n   Total number of elements in the index range `[0, n)`.
/// @param fn  Worker callable invoked once per non-empty disjoint slice.
/// @return Number of slices actually dispatched (`>= 1` when `n > 0`, `1` when `n == 0`
///         or single-threaded).
/// @invariant All spawned worker threads are joined before returning.
/// @see parallelPoolWorkerCount.
template <typename Fn>
std::size_t parallelForPoolIndexed(std::size_t n, Fn&& fn) {
    const std::size_t maxWorkers = parallelPoolWorkerCount(n);
    if (maxWorkers <= 1) {
        fn(std::size_t(0), std::size_t(0), n);
        return std::size_t(1);
    }
    const std::size_t chunk = (n + maxWorkers - 1) / maxWorkers;
    std::vector<std::pair<std::size_t, std::size_t>> slices;
    slices.reserve(maxWorkers);
    for (std::size_t start = 0; start < n; ) {
        const std::size_t end = std::min(n, start + chunk);
        slices.emplace_back(start, end);
        start = end;
    }
    const std::size_t sliceCount = slices.size();
    std::vector<std::thread> workers;
    workers.reserve(sliceCount > 0 ? sliceCount - 1 : 0);
    for (std::size_t w = 0; w + 1 < sliceCount; ++w) {
        const auto [start, end] = slices[w];
        workers.emplace_back([&fn, w, start, end]() { fn(w, start, end); });
    }
    if (sliceCount > 0) {
        const auto [start, end] = slices[sliceCount - 1];
        fn(sliceCount - 1, start, end);
    }
    for (auto& t : workers) t.join();
    return sliceCount;
}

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

/// @brief The mirror pairs both of whose rows a sorted pool vector keeps.
///
/// @details
/// Zero-copy binary-search twin of `pruneMirrorPairRows` avoiding construction
/// of a temporary `std::set<std::string>` when the caller already holds a sorted
/// vector of kept conjectures. Uses `std::string_view` slices against
/// `std::lower_bound`.
///
/// @param rows       The `mirror_pairs.txt` rows (`source<TAB>mirror`).
/// @param sortedPool Sorted vector of kept conjectures.
/// @return The rows that stay, in their input order.
/// @invariant Asserts @p sortedPool is sorted and every row contains `'\t'`.
/// @see pruneMirrorPairRows.
std::vector<std::string> pruneMirrorPairRowsSorted(const std::vector<std::string>& rows,
                                                   const std::vector<std::string>& sortedPool);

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
    ///    tables (`buildFlatMappingsDirect`, `createMapAnchor`,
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

    /// @brief Pre-computed assignments for anchor-attach connections
    ///        (`createMapAnchor`).
    ///
    /// @details
    /// Read only by the template add-on's string lane
    /// (`generateTemplateConjectures` -> `singleExprAnchorConnection` ->
    /// `makeAllConnectionMaps`); `run()` builds it only when
    /// `templateQualifyingOperators()` is not empty. The anchor step of
    /// the integer lane builds its maps from the slot domains
    /// (`admissibleAnchorAssignments`) and reads no table.
    MappingsMap mappingsMapAnchor_;

    /// @brief `leftMax` of the anchor table: the largest number of
    ///        anchor arguments sharing one definition set
    ///        (`determineLeftSideBoundary`). Set by `run()`.
    int anchorLeftBound_ = 0;

    /// @brief `rightMax` of the anchor table: the largest
    ///        `comb + uncomb` cap over the listed definition sets
    ///        (`determineRightSideBoundary`). Set by `run()`.
    int anchorRightBound_ = 0;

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

    /// @brief Batch anchor/configuration identifier passed to the constructor
    ///        (e.g. `"Peano"`, `"FTA1"`). Used in memory diagnostics.
    std::string anchorId_;

    /// @brief Hard process-memory ceiling in bytes, initialized from
    ///        `GL_RAM_LIMIT_BYTES` via `gl::configuredRamLimitBytes()`.
    int64_t memoryLimitBytes_ = 0;

    /// @brief Maximum worker-input items dispatched in one chunk of a
    ///        `Conjecturer::run()` main-loop wave.
    static constexpr int kWaveChunkSize = 4096;

    /// @brief Worker-dispatch polling stride for checking process memory inside
    ///        `PersistentPool`.
    static constexpr int kWorkerMemoryPollStride = 1024;

    /// @brief Contiguous work-item batch claimed per atomic increment by a
    ///        `PersistentPool` worker thread.
    static constexpr int kWorkerClaimBatch = 32;

    /// @brief Intra-task candidate-emission stride for checking process memory
    ///        inside `singleThreadCalculationIntInto` and
    ///        `singleExprAnchorConnectionInt`.
    static constexpr int kIntraTaskMemoryCheckStride = 4096;

    static_assert(kWaveChunkSize > 0, "Conjecturer::kWaveChunkSize must be positive");
    static_assert(kWorkerMemoryPollStride > 0 && (kWorkerMemoryPollStride & (kWorkerMemoryPollStride - 1)) == 0,
                  "Conjecturer::kWorkerMemoryPollStride must be a positive power of two");
    static_assert(kWorkerClaimBatch > 0 && (kWorkerClaimBatch & (kWorkerClaimBatch - 1)) == 0,
                  "Conjecturer::kWorkerClaimBatch must be a positive power of two");
    static_assert(kWorkerMemoryPollStride % kWorkerClaimBatch == 0,
                  "Conjecturer::kWorkerMemoryPollStride must be a multiple of kWorkerClaimBatch");
    static_assert(kIntraTaskMemoryCheckStride > 0,
                  "Conjecturer::kIntraTaskMemoryCheckStride must be positive");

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

        /// @brief 0-based operator-producer input-arg positions (configured
        ///        `indicesInputArgs` union combinable non-output slots).
        int16_t indicesProducerInputArgs[gl::ExecutionParameters::MAX_ARITY];

        /// @brief Active entries in `indicesProducerInputArgs`.
        int16_t numProducerInputArgs = 0;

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

        /// @brief 1-based slots covered by `slotTuples` (preserving column order
        ///        of `slotTuples`; empty when unrestricted).
        std::vector<int16_t> slotTupleSlots;

        /// @brief Sorted unique fixed-width tuples of 1-based anchor argument
        ///        ids permitted at `slotTupleSlots` (entries past
        ///        `slotTupleSlots.size()` are zero-padded).
        std::vector<std::array<int16_t, gl::ExecutionParameters::MAX_ARITY>> slotTuples;

        /// @brief True when `allowed_producer_pairs` restricts the head's
        ///        two producer premises.
        bool hasAllowedProducerPairRule = false;

        /// @brief 1-based slot indices `(A, B)` of this concluding MPL whose
        ///        producer premises are constrained.
        int16_t allowedPairSlotA = 0;
        int16_t allowedPairSlotB = 0;

        /// @brief Whether identical producer atoms (same MPL and mapped
        ///        non-output arguments) are allowed even if `(P, P)` is omitted
        ///        from `allowedProducerPairs`.
        bool allowedPairAllowSame = false;

        /// @brief Sorted `(producerNameIdA, producerNameIdB)` pairs permitted at
        ///        `(allowedPairSlotA, allowedPairSlotB)`.
        std::vector<std::pair<int16_t, int16_t>> allowedProducerPairs;

        /// @brief Sorted unique producer MPL name ids referenced by
        ///        `allowedProducerPairs`.
        std::vector<int16_t> allowedProducerIds;

        /// @brief Optional tuple-level containment mode enforced on admitted
        ///        `(prodA, prodB)` pairs (`None` when absent).
        ProducerPairContainment allowedPairContainment = ProducerPairContainment::None;

        /// @brief Width of each element tuple checked when
        ///        `allowedPairContainment != None` (`0` when absent).
        int16_t allowedPairElementArity = 0;

        /// @brief True when `producer_contains_slot` constrains a head slot
        ///        against a listed producer premise's non-output tuples.
        bool hasProducerContainsSlotRule = false;

        /// @brief 1-based slot on this concluding MPL fed by the producer output.
        int16_t producerContainsProducerSlot = 0;

        /// @brief 1-based slot on this concluding MPL whose mapped value is checked.
        int16_t producerContainsValueSlot = 0;

        /// @brief Width of each element tuple in producer non-output arguments.
        int16_t producerContainsElementArity = 0;

        /// @brief 0-based coordinate offset inside each tuple matched to `valueSlot`.
        int16_t producerContainsCoordOffset = 0;

        /// @brief Sorted unique producer MPL name ids governed by this rule.
        std::vector<int16_t> producerContainsProducerIds;

        /// @brief Expression has both input and output arguments.
        bool isOperator = false;

        /// @brief Expression has two input arguments and no outputs.
        bool isRelation = false;

        /// @brief Expression has one input argument and no outputs.
        bool isProperty = false;

        /// @brief Configured `symmetric` flag (`ExpressionDescription::symmetric`;
        ///        every relation with two inputs and no output states it).
        bool symmetric = false;

        /// @brief Normalized short MPL differs from expanded `full_mpl`.
        bool hasExpansion = false;

        /// @brief Appears in `config_.only_in_head_raw`.
        bool onlyInHead = false;

        /// @brief Appears in `config_.prohibited_heads`.
        bool prohibitedHead = false;

        /// @brief Configured `allow_negation` flag.
        bool allowNegation = false;

        /// @brief Configured `allow_negated_conclusion` flag.
        bool allowNegatedConclusion = false;

        /// @brief Position `i` has definition set `"(1)"`.
        bool slotIsElement[gl::ExecutionParameters::MAX_ARITY] = {};

        /// @brief Precomputed `ce::twoInputOperationSlot` when `isOperator`.
        int16_t twoInputOpSlot = -1;

        /// @brief 0-based `uniquely_definable` slot positions.
        int16_t indicesUniquelyDefinable[gl::ExecutionParameters::MAX_ARITY] = {};

        /// @brief Active entries in `indicesUniquelyDefinable`.
        int16_t numUniquelyDefinable = 0;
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

    // ---- Extended dense integer tables & compiled exclusion patterns ----

    int16_t anchorNameId_ = 0;
    int16_t eqNameId_ = 0;
    int16_t inNameId_ = 0;
    int16_t decRank_[256] = {};
    std::vector<int16_t> defSetLexRank_;
    std::vector<uint8_t> defSetIsPType_;
    std::vector<uint8_t> defSetIsElement_;
    int16_t anchorPosDefSet_[gl::ExecutionParameters::MAX_ARITY] = {};
    std::vector<int16_t> maxDistinctAnchorCap_;
    std::vector<std::pair<int16_t, int16_t>> maxComplexityFinishedCap_;
    std::vector<std::vector<int16_t>> prohibitedCombosInt_;
    std::vector<uint64_t> prohibitedComboMasks_;
    std::vector<std::vector<int16_t>> prohibitedPremiseCombosInt_;
    std::vector<uint64_t> prohibitedPremiseComboMasks_;

    struct IntDisjointSlotRef {
        int16_t nameId = 0;
        int16_t slot0 = 0;
        std::vector<std::pair<int16_t, int16_t>> when;
        std::vector<std::pair<int16_t, int16_t>> whenNot;
    };
    struct IntDisjointSlotPropEdge {
        int16_t nameId = 0;
        int16_t slotA0 = 0;
        int16_t slotB0 = 0;
        std::vector<std::pair<int16_t, int16_t>> when;
        std::vector<std::pair<int16_t, int16_t>> whenNot;
    };
    struct IntDisjointSlotGroupRule {
        std::vector<IntDisjointSlotRef> groupA;
        std::vector<IntDisjointSlotRef> groupB;
        std::vector<IntDisjointSlotPropEdge> propagateA;
        std::vector<IntDisjointSlotPropEdge> propagateB;
    };
    std::vector<IntDisjointSlotGroupRule> intDisjointSlotGroups_;

    struct IntRequiredPremiseAlt {
        int16_t requiresId = 0;
        std::vector<std::pair<int16_t, int16_t>> sharedSlots0;
    };
    struct IntRequiredPremiseRule {
        int16_t premiseId = 0;
        int16_t requiresId = 0;
        std::vector<std::pair<int16_t, int16_t>> sharedSlots0;
        std::vector<IntRequiredPremiseAlt> conclusionRequires;
    };
    std::vector<IntRequiredPremiseRule> intRequiredPremises_;

    /// @brief Compiled exclusion pattern evaluated directly against a
    ///        `ParsedChainInt` / `SignedIntConjBuf` whenever expressible without
    ///        regex matching, falling back to `config_.patterns_to_exclude`
    ///        guarded by sound necessary-condition prechecks.
    struct CompiledExcludePattern {
        enum class Kind : uint8_t {
            SingleAtomBranch,
            SameArgTwoSlots,
            MinNameSetCount,
            TwoPosEqWithAnyName,
            ExactlyTwoPosEqLastArgNot,
            TwoPosEqFirstEqBranch,
            TwoSameAtomsSlotDiff,
            TailAtomMatchesEarlierPrefixDiffSlot,
            AtomPairCrossEq,
            NonFinalOrAfterSetAtom,
            FallbackRegex,
        };
        struct Branch {
            uint64_t wildMask = 0;
            uint64_t eqMask = 0;
            uint64_t neqMask = 0;
            int16_t arity = 0;
            int16_t eqVals[gl::ExecutionParameters::MAX_ARITY] = {};
            uint32_t charClassMask[gl::ExecutionParameters::MAX_ARITY] = {};
            uint32_t charClassUsed = 0;
            int16_t neqListCount[gl::ExecutionParameters::MAX_ARITY] = {};
            int16_t neqVals[gl::ExecutionParameters::MAX_ARITY][16] = {};
        };
        /// @brief Pair of 0-based slot indices compared across two atoms.
        struct SlotPair {
            int16_t slotA = -1;
            int16_t slotB = -1;
        };

        Kind kind = Kind::FallbackRegex;
        int rawIndex = -1;
        int16_t nameId = 0;
        bool requireNegated = false;
        int16_t arity = 0;
        int16_t slotA = -1;
        int16_t slotB = -1;
        int16_t reqNotVal = -1;
        std::vector<Branch> branches;
        std::vector<SlotPair> slotPairs;

        // Sound necessary-condition / exact-set fields
        int16_t reqNameId = 0;
        int16_t minReqNameCount = 0;
        int16_t altNameIds[16] = {};
        int16_t altNameCount = 0;
        int16_t minAltSumCount = 0;
        bool reqTwoEqPositive = false;
    };
    std::vector<CompiledExcludePattern> compiledExcludePatterns_;

    /// @brief Flattened contiguous bijection table indexed by `(totalSize, dgCount, sgCount)`
    ///        replacing nested `std::map` lookups in `makeAllConnectionMapsInt`.
    struct FlatMappingBlock {
        int numMappings = 0;
        std::vector<int8_t> data;  // numMappings * totalSize entries (0-based target indices)
    };
    std::vector<FlatMappingBlock> flatMappings_;
    int flatMappingMaxN_ = 0;
    std::vector<int> flatMappingLookup_;  // indexed by (n * stride + p) * stride + q -> block index or -1

    /// @brief Compile `config_.patterns_to_exclude_raw` into integer-native
    ///        matchers paired with sound fallback prechecks.
    ///
    /// @details
    /// Rewrites supported regex forms into 10 structural matcher kinds over
    /// `ParsedChainInt` (`SingleAtomBranch`, `SameArgTwoSlots`, `MinNameSetCount`,
    /// `TwoPosEqWithAnyName`, `ExactlyTwoPosEqLastArgNot`, `TwoPosEqFirstEqBranch`,
    /// `TwoSameAtomsSlotDiff`, `TailAtomMatchesEarlierPrefixDiffSlot`,
    /// `AtomPairCrossEq`, `NonFinalOrAfterSetAtom`), covering all Peano (4/4)
    /// and FTA1 (11/11) exclusion patterns with zero regex fallback, and
    /// attaches sound necessary-condition prechecks to remaining `FallbackRegex`
    /// entries so regex search runs only when preconditions hold.
    void compileExclusionPatterns();

    /// @brief Flatten `mappingsMap_` into contiguous lookup tables for O(1)
    ///        pair-connection access.
    ///
    /// @details
    /// Populates `flatMappings_`, `flatMappingMaxN_`, and `flatMappingLookup_`
    /// from the completed `mappingsMap_` table so `makeAllConnectionMapsInt`
    /// indexes contiguous `int8_t` target slices directly instead of probing
    /// nested `std::map` containers.
    void buildFlatMappings();

    /// @brief Directly construct `flatMappings_`, `flatMappingMaxN_`, and
    ///        `flatMappingLookup_` up to `maxSize` without materializing
    ///        `MappingsMap` (`std::map<int, int>`).
    ///
    /// @details
    /// Produces the exact same bijection slices, subset order, and Python
    /// `itertools.permutations` ordering as `createMap(maxSize)` followed by
    /// `buildFlatMappings()`, using stack arrays for combinations and cycles
    /// so `Conjecturer::run()` pays zero heap-map overhead in pre-computation.
    ///
    /// @param maxSize Maximum `(p + q)` mapping size (`<= MAX_PER_GROUP`).
    void buildFlatMappingsDirect(int maxSize);

    // ---- Configuration loading ----

    /// @brief Locate and parse `Config<anchorId>.json`.
    ///
    /// @details
    /// Resolves `gl::batchConfigPath(anchorId)` and delegates to
    /// `loadConfigurationFromPath`.
    ///
    /// @param anchorId Short anchor name.
    /// @return Populated `ConfigurationData`.
    /// @pre  Config file present on the search path.
    ConfigurationData loadConfiguration(const std::string& anchorId);

    /// @brief Parse one compiled batch configuration JSON file into
    ///        `ConfigurationData`.
    ///
    /// @details
    /// Builds the full `ConfigurationData` record including regex compilation
    /// for `patterns_to_exclude` and `only_in_head_patterns`, plus `slot_values`,
    /// `uniform_slots`, and per-expression usage flags. Uses
    /// `nlohmann::ordered_json` for the first parse so JSON key order in
    /// `expressionOrder` survives — downstream enumeration walks expressions
    /// in author order for deterministic conjecture sequences.
    ///
    /// @param configPath Path to the compiled batch config JSON file.
    /// @param anchorId   Short anchor name assigned to `ConfigurationData::anchor_id`.
    /// @return Populated `ConfigurationData`.
    /// @pre  @p configPath names an existing, well-formed compiled batch JSON file.
    ConfigurationData loadConfigurationFromPath(const std::filesystem::path& configPath,
                                                const std::string& anchorId);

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
    /// images per subset. For `AnchorIncubator15` with its 16
    /// `(1)`-typed slots `leftMax = 16`; `rightMax` is the max over
    /// def-sets of `(uncomb + comb)` values from the per-batch
    /// config.
    ///
    /// @warning The table holds `(p + 1)^q` maps for every pair
    ///          `p <= leftMax`, `q <= rightMax`, so its memory grows
    ///          exponentially in `rightMax` (`IncubatorFTA2`, `leftMax`
    ///          4 and `rightMax` 8, would hold 586,010 maps). No assert
    ///          bounds it (SwDD `OPEN-8`). `run()` builds it only for
    ///          the template add-on's string lane; the integer anchor
    ///          step reads no table
    ///          (D-911).
    ///
    /// @param leftMax  Anchor-side slot count.
    /// @param rightMax Candidate-side slot count.
    static MappingsMap createMapAnchor(int leftMax, int rightMax);

    /// @brief The admissible assignments of one definition-set group
    ///        at the anchor step, in the order of the anchor table.
    ///
    /// @details
    /// The group has `p` anchor arguments (the targets `1..p`, in the
    /// group's argument order) and `q` chain arguments (the positions
    /// `0..q-1`). For the pair `(p, q)` the anchor table
    /// (`createMapAnchor`) lists every subset `T` of the positions, by
    /// size and within one size in lexicographic order, and for each `T`
    /// every assignment of its members to the targets, the first member
    /// slowest. An entry is admissible when every member of `T` takes one
    /// of its allowed targets and every position outside `T` may stay
    /// open.
    ///
    /// This function writes exactly the admissible entries, in that
    /// order, without building the table. A position that may not stay
    /// open is in every admissible `T`; a position without an allowed
    /// target is in none; the remaining positions form the subsets, by
    /// size and then lexicographically. Two subsets of one size compare
    /// at the smallest position in which they differ, which the fixed
    /// members do not change, so the order of the subsets is the table's.
    /// Each member runs over its own allowed targets in ascending order,
    /// the first member slowest. No bound on `q` other than
    /// `MAX_PER_GROUP` applies.
    ///
    /// @param p              Number of anchor arguments of the group,
    ///                       1 to 31.
    /// @param q              Number of chain arguments of the group,
    ///                       1 to `MAX_PER_GROUP`.
    /// @param allowedTargets Per position, bit `t` set when the position
    ///                       may take target `t` (`1..p`); no other bit.
    /// @param mayStayOpen    Per position, whether it may stay a variable.
    /// @param out            Cleared, then receives `q` values per entry:
    ///                       0 for a position that stays open, else its
    ///                       target.
    /// @return Number of entries written. It is 0 when a position that
    ///         may not stay open has no allowed target: no admissible
    ///         entry exists.
    /// @invariant The entries are the admissible entries of
    ///            `createMapAnchor(p, q)[p + q][{p, q}]`, in that order.
    /// @see makeAllConnectionMapsInt
    static int admissibleAnchorAssignments(int p, int q, const uint32_t* allowedTargets,
                                           const bool* mayStayOpen, std::vector<int8_t>& out);

    /// @brief The largest group size `p + q` the anchor table holds:
    ///        the guard value of the `nse = 1` anchor attachment.
    ///
    /// @details
    /// `createMapAnchor(leftMax, rightMax)` holds the sizes `2` to
    /// `leftMax + rightMax` when both bounds are at least 1 and nothing
    /// otherwise. `singleExprAnchorConnectionInt` drops an expression
    /// when a definition set's expression and anchor arguments together
    /// exceed this value; it computes the value from the bounds, so it
    /// needs no table.
    ///
    /// @param leftMax  The table's anchor-side bound
    ///                 (`determineLeftSideBoundary`).
    /// @param rightMax The table's chain-side bound
    ///                 (`determineRightSideBoundary`).
    /// @return `leftMax + rightMax` when both are at least 1, else 0.
    /// @invariant Equals the largest key of
    ///            `createMapAnchor(leftMax, rightMax)`, 0 for an empty
    ///            table.
    static int largestAnchorGroupSize(int leftMax, int rightMax);

    /// @brief Compute the maximum anchor-slot id over the loaded
    ///        config; used as `leftMax` for `createMapAnchor` and for
    ///        the guard of `singleExprAnchorConnectionInt`.
    int determineLeftSideBoundary() const;

    /// @brief Compute the maximum candidate-slot id (sum of `uncomb
    ///        + comb` per type) over the loaded config; used as
    ///        `rightMax` for `createMapAnchor` and for the guard of
    ///        `singleExprAnchorConnectionInt` (SwDD `OPEN-8`).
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
    /// Combines numeric-arg contiguity (`numbersGood`), per-type combinable and
    /// uncombinable caps (`checkDefSets`), and operator-block accounting
    /// (`operator_threshold` DAG fan-out check governed by `max_operator_output_uses`,
    /// D-1086). String-path twin of `exprGood2Int`.
    /// Called after `exprGood` and before the per-cascade filters so cheap
    /// rejections land before expensive filter work runs.
    ///
    /// @param expr           Expression text.
    /// @param nse            Number of simple expressions in `expr`.
    /// @param connectedMap   Def-set map after the latest connection step.
    /// @return `true` to accept; `false` to reject.
    bool exprGood2(const std::string& expr, int nse, const DefSetMap& connectedMap) const;

    /// @brief Per-expression occurrence-count cap.
    ///
    /// @details
    /// For each registered expression name, counts how many times
    /// its handle appears in `expr`; rejects when any count
    /// exceeds the per-expression `max_count_per_conjecture` cap
    /// from `config_.data`. String-path twin of `numbersGoodInt`.
    /// Despite the name, this is a count-cap check, not an
    /// arg-id contiguity check. It applies no closure-law rule
    /// (`closureLawRelationInt`): its only caller, the string worker
    /// `exprGood2`, runs in unit tests alone and never on a closure law.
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

    /// @brief Reject repeated combinable `(1)`-typed digit arguments within an ordinary atom.
    ///
    /// @details Uncombinable `(1)` anchor parameters as well as set and
    /// operation parameters may repeat after anchor connection. Incubator atoms
    /// permit repeated digit values except in equality. Both the definition-set
    /// type and `combinable` flag determine eligibility, independently of findDigitArgs.
    ///
    /// @param conjecture Candidate implication chain or atom; empty text has no arguments.
    /// @return True when every checked atom satisfies combinable digit-argument uniqueness.
    /// @invariant Equality with identical operands remains excluded in every mode.
    /// @see controlEquality; I-257.
    bool countArgumentsFilter(const std::string& conjecture) const;

    /// @brief Reject when `conjecture` matches any compiled regex
    ///        in `config_.patterns_to_exclude`.
    ///
    /// @details
    /// Plain regex search, without the closure-law rule of the integer twin
    /// `patternInConjectureSignedInt`: its callers, the string worker (unit
    /// tests alone) and the template addon's injectivity stump (negated atoms,
    /// two operator atoms), never pass a closure law.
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
    /// cannot consume an operator's output binding. Requires the
    /// operator head's output argument to match either an earlier
    /// chain producer with identical non-anchor entry arguments, an
    /// anchor constant in `incubator_mode` (`D-940`), or a defining-
    /// premise round-trip whose sole non-anchor upstream entry input
    /// through at least one defining-premise producer is that output
    /// argument.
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
    /// Reject when the combinable or uncombinable candidate arguments from both
    /// sides would exceed the configured `max_values_for_def_sets_prior_connection`
    /// or `max_values_for_uncomb_def_sets` caps before enumerating connection
    /// mappings. String-path twin of `checkDefSetsPriorInt`.
    ///
    /// @param argsStatement       Definition-set map of the candidate statement.
    /// @param argsGrowingTheorem  Definition-set map of the partial theorem being grown.
    /// @return `true` to accept; `false` to reject.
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

    /// @brief One producer atom of a chain: its position, its input and
    ///        its output arguments (`producerAtoms`).
    struct ProducerAtom {
        int index = 0;
        std::vector<std::string> inputs;
        std::vector<std::string> outputs;
    };

    /// @brief All 0-based argument positions through which an operator atom
    ///        receives inputs in the producer graph.
    ///
    /// @details
    /// Collects every configured input position (`indices_input_args`)
    /// together with every combinable non-output position (`definition_sets`
    /// entry combinable and not in `indices_output_args`), sorted in
    /// ascending slot order. Combinable non-output slots of an operator
    /// (such as the sequence slot `f` of `fold`) may consume a defining
    /// premise's determined output while leaving the operator's `input_args`
    /// untouched for prover and admission rules.
    ///
    /// @param desc Configured description of an operator expression.
    /// @return Sorted vector of distinct 0-based producer input slot indices.
    /// @invariant Requires non-empty `indices_input_args` and
    ///            `indices_output_args` within `[0, desc.arity)`,
    ///            `desc.arity <= MAX_ARITY`, disjoint input and output indices,
    ///            and a `definition_sets` entry for every slot `1..arity`;
    ///            asserts otherwise.
    /// @see producerAtoms, evaluateOperatorExprs2Parsed,
    ///      checkInputVariablesTheoremOperatorHeadInt.
    static std::vector<int> operatorProducerInputIndices(const ExpressionDescription& desc);

    /// @brief The atoms of a chain that produce a value: its operators and
    ///        the defining premises an operator atom uses.
    ///
    /// @details
    /// An operator produces its output argument from its producer input
    /// arguments (`operatorProducerInputIndices`: configured `indices_input_args`
    /// plus combinable non-output slots). A positive premise
    /// that is no operator (no input and no output arguments) and whose
    /// config entry lists arguments its definition determines
    /// (`uniquely_definable`) produces those arguments from its other
    /// arguments, but only when an operator atom of the chain has one of
    /// them as a producer input or output argument: the relation an
    /// `EnumerationRelationSet` defines, beside an `appendToSequence` or
    /// `fold` that reads or gives it. A defining premise no operator uses
    /// (an interval beside a sum), a negated premise, the anchor and the
    /// chain's last atom when it is no operator are no producers, nor is an
    /// atom that is no configured expression. The operator checks
    /// read the chain through this list, so an operator head may get its
    /// second producer or defining-premise round-trip from a defining
    /// premise (D-910).
    ///
    /// @param chain The atoms of a conjecture in order, the conclusion last;
    ///              with or without the anchor atom.
    /// @return One entry per producer atom, in chain order, with its
    ///         position in @p chain, its input and its output arguments.
    /// @invariant An operator's entry holds its producer input arguments
    ///            and its output arguments; every entry has at least one output.
    /// @see operatorProducerInputIndices,
    ///      checkInputVariablesTheoremOperatorHead, evaluateOperatorExprs2.
    std::vector<ProducerAtom> producerAtoms(const std::vector<std::string>& chain) const;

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
    /// pinned). Returns empty when moving the source head into the
    /// premises violates `config_.only_in_head_raw` or moving the
    /// swapped premise into the head violates `config_.prohibited_heads`.
    ///
    /// @invariant [I-9](../../docs/agentic_swdd/30_invariants.md#i-9) — a
    ///            mirror survives only if it differs from its
    ///            source after both pass through `reshuffle`.
    std::string createReshuffledMirrored(const std::string& expr, bool anchorFirst = false) const;

    /// @brief Build one-hop injective-mirror variants of a conjecture.
    ///
    /// @details
    /// Sibling to `createReshuffledMirrored` for positive operator-headed
    /// chains whose concluding operator shares its output variable with an
    /// alternative positive operator premise (`P_alt`). For each remaining
    /// positive operator premise `P_cand` (not in `P_alt`, not
    /// `prohibitedHead`) whose output variable appears among `P_alt`'s
    /// configured input arguments and all of whose arguments occur in
    /// the remaining premises or the original head, swaps `P_cand` into the head,
    /// moves the original head into the premises, enforces
    /// `prohibited_premise_combinations`, `required_premises`, and
    /// `patterns_to_exclude`, and canonicalizes via `reshuffleSignedInt`.
    ///
    /// Returns candidates exclusively for prove-pool insertion (never added to
    /// `mirror_pairs.txt`, because refuting a non-injective premise inversion
    /// does not refute the forward implication).
    ///
    /// @param expr Conjecture text in numbered-variable form.
    /// @return Canonical injective-mirror strings (empty when none qualify).
    /// @see createReshuffledInjectiveMirrorsSignedInt, createReshuffledMirrored.
    std::vector<std::string> createReshuffledInjectiveMirrors(const std::string& expr) const;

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
    /// Pass-through if no reformulation applies, if the head operator enables
    /// `allow_special_shapes` (partial operators whose undefined inputs make
    /// `(>[x](op[...x])(=[x,r]))` back-reformulation unsound), or if
    /// `incubator_equality_head` is `false`; the new form is returned
    /// otherwise.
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

    /// @brief Identify unary object-definer relation expressions and
    ///        return their input and defined-object slot indices.
    ///
    /// @details
    /// A unary object-definer relation is a non-negatable predicate with
    /// one combinable element `(1)` input slot (`input_args` size 1,
    /// `output_args` empty), one combinable `uniquely_definable` slot
    /// distinct from the input slot, and no other combinable slot (such as
    /// `divisorSet` and `pow2Seq`, excluding multi-object relations such as
    /// `limitSequence`). Used by `tightenAnchorSlotDomainsInt` and
    /// `openPremiseArgumentQualifies` to permit an unmapped input variable
    /// `a` when its defined object `A` is bound by another atom in the
    /// conjecture (`∃a. divisorSet(a, A) ∧ ...`).
    ///
    /// @param ic          Compiled integer expression configuration.
    /// @param inputSlot   Receives the 0-based input slot index on success.
    /// @param definedSlot Receives the 0-based uniquely definable slot index
    ///                    on success.
    /// @return `true` if `ic` configures a unary object-definer relation;
    ///         `false` otherwise.
    /// @invariant Asserts that configured input and uniquely definable slot
    ///            indices fall strictly within `[0, ic.arity)` whenever present
    ///            (Rule 19).
    static bool unaryObjectDefinerSlots(const IntExprConfig& ic,
                                        int16_t& inputSlot,
                                        int16_t& definedSlot);

    /// @brief Decide whether an argument the anchor step leaves
    ///        unmapped may stay open in the conjecture.
    ///
    /// @details
    /// The anchor step maps every open argument of a connected chain
    /// onto an anchor slot of its type. At most one argument may stay
    /// unmapped instead: a premise variable no other atom shares
    /// (D-626). It qualifies when its definition set is `(1)`, it occurs
    /// in exactly one block of `chain`, that block is not the head (the
    /// last block), and either:
    /// - that block's expression is an operator (input and output arguments,
    ///   `in2` / `in3`). An operator premise types the variable through
    ///   the anchor's function definitions and is never negated by
    ///   `generateNegatedPremiseVariants` (operators carry no
    ///   `allow_negation`), so the variable stays a typed, universally
    ///   bound premise variable. The argument must be an input of its
    ///   operator: an open output only states that the inputs are
    ///   numbers. When the batch declares commutative operators, the
    ///   operator atom must also have two inputs and an operation
    ///   argument that the anchor step maps onto a declared operator, so
    ///   the open input can trade places with the other input; an open
    ///   `in2` input is then rejected (`inSequence` states it without an
    ///   open variable); or
    /// - that block's expression is a non-negatable `in[arg, A]` membership
    ///   premise whose element slot holds `arg` and whose set slot `A`
    ///   is bound in `chain` (`A` is not an entry of `chainDefSets`, so it
    ///   cannot map onto an anchor constant such as `N`), expressing set
    ///   non-emptiness `∃a. a ∈ A` (`D-1066`); or
    /// - that block's expression is a unary object-definer relation
    ///   identified by `unaryObjectDefinerSlots` whose element input slot
    ///   holds `arg` (and no other slot holds `arg`) and whose uniquely
    ///   definable object slot `A` is distinct from `arg` and bound in
    ///   `chain` (`D-1075`).
    /// Both results are defined outcomes: a candidate whose unmapped
    /// argument does not qualify is dropped.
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
    /// Preserves proved/generated symmetry lemmas (`isSymmetricRelationLemma`)
    /// under distinct `"sym|..."` keys. The declared commutative laws themselves
    /// are supplied conjectures and never pass through the pool.
    ///
    /// @param pool Final pool; sorted on return.
    /// @return Number of conjectures removed.
    int foldEquivalentConjectures(std::vector<std::string>& pool) const;

    /// @brief Generate missing single-premise symmetry lemmas `R(a, b) => R(b, a)`
    ///        for non-`=` two-input `symmetric: true` relations present in @p pool.
    ///
    /// @details
    /// Scans chains in @p pool (`readLiteralChain`) for atoms whose expression
    /// satisfies `symmetricRelationInputSlots` with `name != "="`. For each
    /// distinct `(predName, first, second, nonInputTemplate)` configuration (anchor
    /// slots fixed verbatim; any non-anchor non-input variable distinct from the
    /// two swapped arguments normalized deterministically, skipping atoms where
    /// an extra slot aliases either swapped argument), formats the single-premise
    /// lemma `(>[anchor](Anchor[...])(>[vars](R[...a...b...])(R[...b...a...])))`.
    /// Callers deduplicate emitted rows against @p pool by `equivalenceKey`.
    ///
    /// @param pool Conjecture pool to inspect for non-`=` symmetric relations.
    /// @return Deterministic sorted vector of candidate symmetry lemmas.
    /// @invariant Pure; non-input slots aliasing either swapped input are skipped.
    /// @see symmetricRelationInputSlots, isSymmetricRelationLemma,
    ///      foldEquivalentConjectures.
    std::vector<std::string> generateSymmetricRelationLemmas(const std::vector<std::string>& pool) const;

    /// @brief Extract element-tuple argument slots for multi-element finite enumerations.
    ///
    /// @details
    /// Pure AST inspection of `desc.full_mpl` (no hardcoded predicate names):
    /// accepts a configured non-primitive definition whose top-level biconditional
    /// is `in_m(vars, out) <=> Phi` in either conjunct order (`m` in `{1, 2, 3}`,
    /// matching `definition_sets` slot type `P(1)`, `P(x(1)(1))`, or
    /// `P(x(1)(x(1)(1)))` on `out`, regardless of `uniquely_definable`) with
    /// identical `Phi` and `out` absent from `Phi`, where `Phi` is a De Morgan
    /// disjunction `!(& ...)` of `k >= 2` element equalities pinning each distinct
    /// non-output parameter slot once. Returns empty for primitive expressions,
    /// single-element enumerations (`k == 1`), empty predicates, or non-enumeration
    /// definitions.
    ///
    /// @param name Configured expression name (`config_.data` key, asserted).
    /// @return Vector of `k >= 2` slot-index tuples (0-based into `args`), or empty.
    /// @invariant Requires `name` in `config_.data` and consistent parameter/arity counts.
    std::vector<std::vector<int>> finiteEnumerationTupleSlots(const std::string& name) const;

    /// @brief Drop degenerate multi-element enumerations and fold tuple-order permutations.
    ///
    /// @details
    /// Walks literal chains parsed by `readLiteralChain`: for every atom whose
    /// expression satisfies `finiteEnumerationTupleSlots` (`k >= 2` tuples),
    /// sorts its element tuples in canonical token order and drops the
    /// conjecture immediately if any two element tuples are identical (a
    /// degenerate lower-cardinality repetition). For atoms whose tuples contain
    /// only fixed anchor arguments, the canonical sorted order is written once
    /// in O(1) before `smallestSpelling`. For atoms containing at least one
    /// non-anchor variable, all `k!` tuple permutations across those atoms are
    /// searched to take the lexicographically smallest `smallestSpelling`,
    /// preserving alpha-equivalence and cross-predicate symmetry. Keeps the
    /// lexicographically smallest original row per equivalence class so
    /// asymmetric slot filters are respected and uninvolved conjectures pass
    /// through untouched.
    ///
    /// @param pool Final conjecture pool; sorted on return.
    /// @return Number of conjectures removed.
    int dropNonCanonicalEnumerations(std::vector<std::string>& pool) const;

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
    /// input order of atoms over a declared commutative operator
    /// (`commutativeInputSlots`) or (when @p foldSymmetricRelations is true)
    /// a `symmetric: true` two-input relation (`symmetricRelationInputSlots`),
    /// the conclusion last, with the variables that are no anchor argument
    /// renamed `x0`, `x1`, ... in first-occurrence order; the smallest text
    /// wins. `equivalenceKey` is the smaller of this spelling and, for a
    /// negated last premise and a positive conclusion, its contrapositive's.
    ///
    /// @param body The premises.
    /// @param last The conclusion.
    /// @param anchorArgs The anchor's arguments, which keep their names.
    /// @param foldSymmetricRelations When true (default), also swap input slots
    ///        of `symmetric: true` two-input relations (`symmetricRelationInputSlots`);
    ///        set false to preserve direction on explicit symmetry lemmas.
    /// @return The smallest spelling.
    std::string smallestSpelling(const std::vector<ChainLiteral>& body, const ChainLiteral& last,
                                 const std::vector<std::string>& anchorArgs,
                                 bool foldSymmetricRelations = true) const;

    /// @brief Whether a chain states a direct two-slot symmetry lemma
    ///        `R(..., a, b, ...) ⇒ R(..., b, a, ...)` for a non-`=`
    ///        `symmetric: true` relation.
    ///
    /// @details
    /// Matches single-premise positive-premise/positive-head chains sharing one
    /// non-`=` predicate `R` (`symmetricRelationInputSlots`), agreeing identically
    /// on every non-input slot and swapping two distinct non-anchor quantified
    /// input arguments `(first, second)`. Used by `chainEquivalenceKey` so
    /// symmetry lemmas receive `"sym|..."` keys and are never folded away.
    ///
    /// @param premises The premises after the anchor.
    /// @param head The conclusion.
    /// @param anchorArgs The anchor's arguments in slot order.
    /// @return True iff the chain is a non-`=` two-input relation symmetry lemma.
    /// @invariant Pure.
    /// @see symmetricRelationInputSlots, chainEquivalenceKey,
    ///      generateSymmetricRelationLemmas.
    bool isSymmetricRelationLemma(const std::vector<ChainLiteral>& premises, const ChainLiteral& head,
                                  const std::vector<std::string>& anchorArgs) const;

    /// @brief The `equivalenceKey` of a conjecture already split into its
    ///        parts.
    ///
    /// @details
    /// The smallest spelling of the premises and the conclusion
    /// (`smallestSpelling`). When the last premise is negated and the
    /// conclusion is not, the key is the smaller of that spelling and the
    /// contrapositive's (that premise's atom as conclusion, the negated
    /// conclusion as last premise). `equivalenceKey` applies it to the
    /// parts `readLiteralChain` returns; `dropEarlierSettled` applies it
    /// also to the parts with the conclusion negated.
    ///
    /// @param premises The premises after the anchor, in order.
    /// @param head The conclusion.
    /// @param anchorArgs The anchor's arguments, which keep their names.
    /// @return The key; equal keys mean equal statements.
    /// @pre `commutativeAnchorIds_` is resolved.
    /// @see equivalenceKey, smallestSpelling.
    std::string chainEquivalenceKey(const std::vector<ChainLiteral>& premises, const ChainLiteral& head,
                                    const std::vector<std::string>& anchorArgs) const;

    /// @brief Remove the conjectures an earlier batch already settled.
    ///
    /// @details
    /// A batch loads the theorems the earlier batches proved over its
    /// anchor. A conjecture is settled when @p earlier holds its
    /// `equivalenceKey` (an earlier batch proved it) or, for a chain of
    /// atoms under the anchor, the key of the conjecture with its
    /// conclusion negated (an earlier batch disproved it). The prover
    /// would settle such a conjecture by citing the earlier theorem, which
    /// states the new theorem itself, and the chapter export cannot write
    /// a theorem that cites itself. Settled conjectures leave @p pool; the
    /// others keep their order. A conjecture that is no chain has its text
    /// as key (`equivalenceKey`) and is settled only by that key.
    ///
    /// @param pool The final pool; the unsettled conjectures on return.
    /// @param earlier The earlier batches' keys (`earlierTheoremKeys`).
    /// @return Number of conjectures removed.
    /// @pre `commutativeAnchorIds_` is resolved.
    /// @see earlierTheoremKeys, chainEquivalenceKey.
    int dropEarlierSettled(std::vector<std::string>& pool, const std::set<std::string>& earlier) const;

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
    /// equality types nothing. Differs from `conclusionNamesUntypedVariable`:
    /// its isolated-object pass treats neither-flag premises as typing while
    /// its non-number pass drops `(1)` elements constrained only by
    /// comprehension defining premises. The proof is as good as the analysis's
    /// trust in the definition sets (`analyzeUnrelatedArguments`): an atomic
    /// `in`, `in2` or `in3` counts as false for such an object in every
    /// argument.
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
    /// chains of atoms, addon rows excluded. When an accepted positive
    /// literal belongs to an expression with `allow_negation` enabled, its
    /// negated twin is also collected even if slot rules excluded that
    /// negated atom from the pool. A shape takes part when it is a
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
    ///        trichotomy, asymmetry and transitivity conjectures).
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

    /// @brief Three-valued truth under substitution of a non-number element
    ///        (`u ∉ N`) with unconstrained non-anchor sets/functions.
    enum class NonNumberTruth { Unknown, False, True };

    /// @brief Test whether `name` is a ZFC bounded comprehension defining
    ///        expression whose sole uniquely definable output set/relation can
    ///        hold `u ∉ N` whenever an input parameter is `u ∉ N`.
    ///
    /// @details
    /// Verifies both configuration preconditions and the parsed definition
    /// structure (`desc.full_mpl`):
    /// 1. Defined (non-atomic) expression having exactly one
    ///    `uniquely_definable` slot whose definition set maps to primitive
    ///    membership (`P(1)` -> `in`, `P(x(1)(1))` -> `in2`,
    ///    `P(x(1)(x(1)(1)))` -> `in3`), with no non-output position flagged in
    ///    `unrelatedArgumentsOf(name).falseFor`.
    /// 2. Top-level biconditional between the membership atom over bound
    ///    variables `vars` and the output parameter `outParam`, and a body
    ///    formula `Φ` in either conjunct order (`in_k(vars, out) <=> Φ`), with
    ///    `vars` pairwise distinct and disjoint from interface parameters and
    ///    `outParam` not free in `Φ`.
    /// 3. Every bound variable of `vars` is bounded in ZFC across all positive
    ///    conjunctive/disjunctive/existential branches of `Φ` (propagating
    ///    membership from free parameters, equality, and unfolded definitions
    ///    while rejecting universal implications such as `split`), guaranteeing
    ///    the witness set/relation exists by ZFC Separation/Replacement for
    ///    any assignment to the input parameters.
    ///
    /// @param name    Expression name in `config_.data`.
    /// @param outSlot Receives the 0-based uniquely definable output slot on `true`.
    /// @return `true` when `name` is a ZFC bounded comprehension defining expression.
    /// @invariant Requires `name` in `config_.data`, uniquely definable index in
    ///            `[0, arity)`, and matching `definition_sets` / `falseFor` sizes.
    bool isComprehensionDefiningExpr(const std::string& name, int& outSlot) const;

    /// @brief Evaluate Kleene 3-valued truth of `node` when every variable in
    ///        `targetParams` equals `u ∉ N`, `anchorParams` are anchor symbols over `N`,
    ///        `subsetOfN` are subsets of `N`, and `codomainInN` are relations
    ///        whose codomain lies in `N`.
    ///
    /// @details
    /// Walks the parsed formula tree in Kleene three-valued logic (`True`,
    /// `False`, `Unknown`) over an arbitrary ZFC assignment where variables in
    /// `targetParams` hold `u ∉ N`, `anchorParams` name anchor symbols defined
    /// over `N`, `subsetOfN` holds sets known to satisfy `S ⊆ N`, and
    /// `codomainInN` holds relations known to map into `N`. Evaluates `&` /
    /// `!&` and `>[...]` / `!>[...]` while stripping shadowed binder names on
    /// entry to implications, propagates positive left-hand container guards
    /// (`interval` with anchored domain and operation sets, `subset` over `N`,
    /// `fXY` targeting `N`, and `sequence` over `N`) into the right-hand branch,
    /// decides primitive atoms (`=`, `in`, `in2`, `in3`) against known `N`-containers,
    /// and recursively unfolds defined predicates.
    ///
    /// @param node         Parsed MPL formula node.
    /// @param targetParams Variables assigned `u ∉ N`.
    /// @param anchorParams Variables/constants anchored over `N`.
    /// @param subsetOfN    Bound set variables known to satisfy `X ⊆ N`.
    /// @param codomainInN  Bound relation variables whose values lie in `N`.
    /// @return `False`, `True`, or `Unknown` when all free non-anchor containers
    ///         remain arbitrary ZFC sets/relations possibly naming `u`.
    /// @invariant `node != nullptr` and `targetParams` is disjoint from
    ///            `anchorParams` (asserted).
    NonNumberTruth evalNonNumberFormula(const ce::TreeNode1* node,
                                        const std::set<std::string>& targetParams,
                                        const std::set<std::string>& anchorParams,
                                        const std::set<std::string>& subsetOfN,
                                        const std::set<std::string>& codomainInN) const;

    /// @brief Evaluate `nonNumberAtomTruth` on a single atom `atomText` (positive
    ///        or negated) with `var` set to `u ∉ N` and `anchorArgs` anchored over `N`.
    ///
    /// @details
    /// Parses a standalone positive or negated atom string via `ce::parseExpr`
    /// and delegates evaluation to `evalNonNumberFormula` with `targetParams = {var}`,
    /// `anchorParams` populated from `anchorArgs`, and empty bound-container
    /// sets (`subsetOfN`, `codomainInN`), freeing the temporary syntax tree via
    /// `TreeGuard`. Used by Pass 2 of `conclusionNamesUntypedVariable` to test
    /// each untainted/tainted clause atom uniformly without hardcoding per-predicate rules.
    ///
    /// @param atomText   Positive or `'!`-prefixed atom string.
    /// @param var        Conjecture variable mapped to `u ∉ N`.
    /// @param anchorArgs Anchor arguments from `chainTuples[0]`.
    /// @return Three-valued truth of `atomText` for `var = u ∉ N`.
    /// @invariant `var` is not present in `anchorArgs` and `atomText` parses
    ///            to a non-null syntax tree (asserted).
    NonNumberTruth nonNumberAtomTruth(const std::string& atomText,
                                      const std::string& var,
                                      const std::vector<std::string>& anchorArgs) const;

    /// @brief Whether a conjecture concludes a relation of a variable the
    ///        premises say nothing about (isolated object or non-number `u ∉ N`
    ///        under comprehension defining premises).
    ///
    /// @details
    /// Two sound eliminability models over a chain of atoms under the anchor:
    /// 1. Isolated object (D-667): if the conclusion is positive and names a
    ///    non-anchor variable where `conclusion.falseFor[j]` holds and no
    ///    premise types it (`mentions && !holds`), an isolated object satisfies
    ///    all premises and fails the conclusion.
    /// 2. Non-number `u ∉ N` under bounded-comprehension defining premises: if
    ///    a non-anchor `(1)` variable `v` (type resolved from non-`=` atoms per
    ///    [I-267]) inputs into an acyclic comprehension chain
    ///    (`isComprehensionDefiningExpr`), all other positive premises mentioning
    ///    `v` stay `True` (and none outside the chain mention tainted
    ///    comprehension outputs), and every positive-polarity clause atom
    ///    (conclusion and negated premises) mentioning `v` or a tainted output
    ///    stays `False` with at least one `False`: for every assignment to the
    ///    untainted variables, choosing `v = u ∉ N` and the ZFC witness sets
    ///    satisfies every premise while falsifying every tainted positive-polarity
    ///    atom. When `head` mentions a tainted variable, this directly falsifies
    ///    the conjecture (false, or vacuous if the untainted premises are
    ///    unsatisfiable); when `head` mentions no tainted variable, the tainted
    ///    premises and negated premises are unconditionally eliminable so the
    ///    conjecture is either false or strictly subsumed by its shorter
    ///    untainted subclause.
    /// Preserves polymorphic `=`, pure set-theory element theorems over free
    /// sets/sequences, and exact contrapositive invariance.
    ///
    /// @param conj Pool conjecture text.
    /// @return `true` when the conjecture fails in either model or reduces via
    ///         unconditionally eliminable comprehension/negated-premise atoms.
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

    /// @brief Input slots of an atom over a configured `symmetric: true` two-input
    ///        relation (`output_args` empty).
    ///
    /// @details
    /// Inspects `config_.data` for @p name and succeeds when the expression is
    /// declared `symmetric: true`, takes exactly two input arguments and zero
    /// output arguments, and `@p args.size()` matches its configured `arity`.
    /// Unlike `commutativeInputSlots`, handles relations (such as `=`,
    /// `coprime`, `bez1`) rather than two-input-one-output operators, and is not
    /// consulted by `premiseSettledByDefinition`.
    ///
    /// @param name The atom's expression name.
    /// @param args The atom's argument tokens.
    /// @param first Out: 0-based index of the first input slot when true.
    /// @param second Out: 0-based index of the second input slot when true.
    /// @return True iff @p name is a matching `symmetric: true` two-input relation.
    /// @invariant Asserts `first` and `second` are distinct valid indices `< arity`
    ///            before returning true.
    /// @see commutativeInputSlots, smallestSpelling, isSymmetricRelationLemma.
    bool symmetricRelationInputSlots(const std::string& name, const std::vector<std::string>& args,
                                     int& first, int& second) const;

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
    /// judged. A closure law (`closureLawRelation`) has one comparison, one
    /// property stated of each term of its operator atom, and is never
    /// dropped: `a | b, b + c = d, a | d => a | c` is kept, while its negated
    /// variants, which are no closure laws, are judged by their counts.
    ///
    /// @param conj Pool conjecture text.
    /// @return True when the conjecture has four atoms, is no closure law,
    ///         and has more comparisons between two variables than operator
    ///         atoms.
    bool comparisonsOutnumberOperators(const std::string& conj) const;

    /// @brief Is a pool conjecture a closure law, and of which relation?
    ///
    /// @details
    /// String form of `closureLawRelationInt` on a pool conjecture, built on
    /// `chainOfAtoms`; the conjecture has the anchor, so the after-the-anchor
    /// form applies: exactly one positive operator atom (an expression with
    /// an output argument) whose terms (its input and output arguments) are
    /// pairwise different and no anchor arguments; as many positive atoms of
    /// one relation R (two inputs, no output, `symmetric: false`) as terms,
    /// equal in every argument except one input position, which holds the
    /// terms, each once; the argument at R's other input position (the
    /// partner) is no term; the conclusion an atom of R; nothing else. A
    /// conjecture that is no chain of atoms, or holds a negated atom, is no
    /// closure law (a defined answer). Example: `a | b, b + c = d, a | d =>
    /// a | c` is a closure law of `preorder` (over `*`); `a | b, b + c = d,
    /// e | d => a | c` is not (two partners).
    ///
    /// @param conj     Pool conjecture text.
    /// @param relation Out: the name of R when true; left unchanged otherwise.
    /// @return True when the conjecture is a closure law.
    /// @see closureLawRelationInt
    bool closureLawRelation(const std::string& conj, std::string& relation) const;

    /// @brief Drop the conjectures that break relation rule 1 or 3.
    ///
    /// @details
    /// Removes every conjecture of `pool` for which
    /// `premiseSettledByDefinition` or `comparisonsOutnumberOperators`
    /// holds and keeps the order of the others. `run` calls it outside
    /// incubator mode right after the mirror merge, so the mirrors are
    /// judged too and the addon rows that follow (typed second conjectures,
    /// typed totality, transitivity) are not. Rule 2, a negated variant matching an
    /// exclusion pattern, acts where the variants are built. Rule 3 keeps
    /// closure laws (`closureLawRelation`): their comparisons count as one.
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
        WitnessedConclusion,  ///< A premise settles the conclusion; a further premise besides the typings.
        SubstitutedEquality   ///< A reading with an equality substituted is a tautology or of one of the shapes above.
    };

    /// @brief The shape of a chain of atoms among the first three settled
    ///        shapes.
    ///
    /// @details
    /// Judges an already split chain: the anchor's arguments and the atoms,
    /// premises then conclusion, as `chainOfAtoms` gives them. A conclusion
    /// that holds for every number (`holdsForEveryNumber`) beside a premise
    /// other than a typing is `UniversalConclusion`; a premise of either sign
    /// that holds for every number is `UniversalPremise`; a positive
    /// conclusion a premise settles through the definition
    /// (`settlingPremise`) beside a further premise other than a typing is
    /// `WitnessedConclusion`. Typings are the premises `in[x,S]` over the
    /// anchor's number set `S`. `settledShape` asks it of a conjecture and of
    /// each of its substituted readings (`substitutedReadings`), so the three
    /// tests exist once.
    ///
    /// @param anchorArgs The chain's anchor arguments, in slot order.
    /// @param atoms The chain's premises then its conclusion, `!` kept on
    ///        negated ones.
    /// @return The first of the three shapes the chain has, or
    ///         `SettledShape::None`; never `SettledShape::SubstitutedEquality`.
    /// @pre The constructor ran (witnesses, commutative operators, units and zeros resolved).
    /// @invariant `atoms` holds at least the conclusion; an empty chain asserts.
    SettledShape settledShapeOfChain(const std::vector<std::string>& anchorArgs,
                                     const std::vector<std::string>& atoms) const;

    /// @brief The readings of a chain of atoms with one of its equalities
    ///        substituted.
    ///
    /// @details
    /// A chain says that its assumptions, the premises and the negation of
    /// its conclusion, cannot hold together. Each positive equality `x = t`
    /// among the assumptions with a variable (an argument that is no anchor
    /// argument) on at least one side gives readings: a positive premise
    /// `(=[x,t])` gives one, the other premises and the conclusion; a
    /// conclusion `!(=[x,t])` gives one per negated premise `!R`, the other
    /// premises with `R` as the positive conclusion. A chain without a
    /// negated premise has no reading of the second kind. In a reading the
    /// variable is replaced by the other side in every atom; when both sides
    /// are variables, the one with the larger number (compared as integers)
    /// is replaced by the one with the smaller. Whole argument tokens are
    /// replaced, never a part of one. The readings of the premise equalities
    /// come first, in premise order, then those of the conclusion, in the
    /// order of the negated premises. An equality between two anchor
    /// arguments gives no reading.
    ///
    /// @param anchorArgs The chain's anchor arguments, in slot order.
    /// @param atoms The chain's premises then its conclusion, `!` kept on
    ///        negated ones.
    /// @return Each reading as its premises then its conclusion; empty when
    ///         the chain has none.
    /// @invariant Every atom is in the compiled spelling `(name[args])` or
    ///            `!(name[args])`, every equality has two sides, and two
    ///            variable sides are written as numbers; otherwise it asserts.
    std::vector<std::vector<std::string>> substitutedReadings(const std::vector<std::string>& anchorArgs,
                                                              const std::vector<std::string>& atoms) const;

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
    /// the anchor's number set `S`; `settledShapeOfChain` holds these three
    /// tests. A conjecture of none of them is judged in its substituted
    /// readings (`substitutedReadings`): it is `SubstitutedEquality` when a
    /// reading's conclusion is one of its premises (a tautology) or the three
    /// tests fit a reading: `a ≤ b, ¬(c ≤ b) ⇒ a ≠ c` reads
    /// `a ≤ b ⇒ a ≤ b`. A conjecture of none of the shapes, or no chain of
    /// atoms, is `None` (D-764).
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
    /// @param substitutedEquality Out: removed for a reading with an equality substituted that is settled.
    /// @return Number of conjectures removed.
    int dropSettledShapes(std::vector<std::string>& pool, int& universalConclusion, int& universalPremise,
                          int& witnessedConclusion, int& substitutedEquality) const;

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

    /// @brief The fillings of a relation's slots other than its two inputs
    ///        with anchor arguments, shared by the totality and the
    ///        transitivity addons.
    ///
    /// @details
    /// Each slot of the relation other than its two inputs
    /// (`indices_input_args`) takes every anchor argument whose
    /// definition-set type equals the slot's, in the order of the anchor's
    /// definition sets. The fillings run in odometer order over the slots,
    /// the last slot fastest. A filling holds `arity` texts with the two
    /// input positions left empty for the caller's variables. A relation
    /// with a slot that no anchor argument can fill has no filling and so
    /// gets no row; a relation with no slot besides its inputs has exactly
    /// one filling, its two input positions empty. FTA's
    /// `preorder[N,+,n,m]` has the fillings `{1,4,,}` and `{1,5,,}`.
    ///
    /// @param desc The relation: two input arguments, no output.
    /// @param anchorArgs The anchor's arguments in signature order
    ///        (`ce::getArgs` of the anchor's normalized short form).
    /// @return The fillings in odometer order; empty when a slot has no
    ///         anchor argument of its type.
    /// @pre `desc` has exactly two input positions (asserted).
    /// @see generateTotalityConjectures, generateTransitivityConjectures
    std::vector<std::vector<std::string>> relationSlotFillings(const ExpressionDescription& desc,
                                                               const std::vector<std::string>& anchorArgs) const;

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
    /// @see relationSlotFillings
    std::vector<std::string> generateTotalityConjectures() const;

    // ---- Transitivity addon: transitivity of relations ----

    /// @brief Names of the relations the transitivity addon formulates.
    ///
    /// @details
    /// Every expression of the batch with exactly two input arguments and
    /// no output argument that meets three conditions
    /// (D-984): its name is not `=`, whose
    /// transitivity GL assumes; its `max_count_per_conjecture` is 1 or
    /// more, since a relation the batch has switched off gets no row; and
    /// its two input slots have the same definition-set type, since the
    /// middle term of the row stands at both. Symmetric and non-symmetric
    /// relations alike. Each condition decides between a row and no row;
    /// none is a failure. Names are returned in `expressionOrder`.
    ///
    /// @return Qualifying relation names; empty when no relation of the
    ///         batch meets the conditions.
    /// @invariant A relation's two input arguments have two input
    ///            positions (asserted).
    /// @see generateTransitivityConjectures
    std::vector<std::string> transitivityQualifyingRelations() const;

    /// @brief Formulate the transitivity of every qualifying relation.
    ///
    /// @details
    /// For each relation of `transitivityQualifyingRelations` and each
    /// filling of its other slots (`relationSlotFillings`, the fillings of
    /// the totality addon), emits `R(..a..b..), R(..b..c..) → R(..a..c..)`:
    /// `(>[anchor](Anchor)(>[a,b](R[..a..b..])(>[c](R[..b..c..])(R[..a..c..]))))`
    /// with `a`, `b`, `c` numbered after the anchor's arguments, `x` at
    /// the relation's first input position and `y` at its second in
    /// `R(x,y)`. The relation's own positive atoms bind all three
    /// variables, so the row has no typing premise. FTA's `preorder` over
    /// `*`:
    /// `(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,5,9,10])(>[11](preorder[1,5,10,11])(preorder[1,5,9,11]))))`.
    /// The batch's conjecture rules do not apply; the CE filter and the
    /// prover decide which rows hold (D-984).
    ///
    /// @return The transitivity conjectures in relation, then filling
    ///         order; empty when no relation qualifies or none has a
    ///         filling.
    /// @see transitivityQualifyingRelations, relationSlotFillings
    std::vector<std::string> generateTransitivityConjectures() const;

    // ---- Operator-existence addon: ground incubator & domain main shapes ----

    /// @brief Names of qualifying operators with `allow_special_shapes` set.
    ///
    /// @details
    /// Walks `config_.expressionOrder`; collects every expression whose
    /// `allow_special_shapes` flag is `true`. Each flagged expression must
    /// be an operator with exactly one output argument and at least
    /// one input argument (asserted). Incubator ground existence generators
    /// additionally restrict the single output to definition set `(1)`, while
    /// main-batch generators support non-`(1)` outputs paired with matching
    /// `allow_as_domain` relations.
    ///
    /// @return Qualifying operator names in `expressionOrder`; empty when none
    ///         has `allow_special_shapes` enabled.
    /// @invariant Every `allow_special_shapes` expression has 1 output
    ///            and >= 1 input argument (asserted).
    /// @see generateIncubatorOperatorExistenceConjectures,
    ///      generateOperatorExistenceConjectures,
    ///      generateOperatorUniquenessConjectures
    std::vector<std::string> operatorExistenceQualifyingOperators() const;

    /// @brief Anchor argument indices admitted in one MPL slot of type @p defSet.
    ///
    /// @details
    /// Scans the batch anchor's arguments in 1-based signature order, keeps
    /// those whose anchor definition set equals @p defSet, and applies any
    /// `slot_values[mplName][oneBasedSlot]` (`only` or `never`) restriction.
    ///
    /// @param mplName      Expression name in `config_.data`.
    /// @param oneBasedSlot 1-based slot index within @p mplName.
    /// @param defSet       Required definition-set string (e.g. `"(1)"`).
    /// @return Sorted ascending 1-based anchor argument indices.
    /// @pre @p mplName exists in `config_.data` and @p oneBasedSlot lies in
    ///      `[1, arity]`.
    std::vector<int> slotAdmittedAnchorArgs(const std::string& mplName,
                                            int oneBasedSlot,
                                            const std::string& defSet) const;

    /// @brief Formulate ground numbered operator-existence queries for incubator mode.
    ///
    /// @details
    /// For each qualifying operator (`operatorExistenceQualifyingOperators`),
    /// asserting its sole output has definition set `(1)`,
    /// enumerates the Cartesian product of `slotAdmittedAnchorArgs` across
    /// fixed non-output slots and input slots. To keep the compiled
    /// `existenceNNN` arity identical across diagonal tuples where two slots
    /// share the same anchor argument (or an input equals the anchor set or
    /// a fixed slot), each colliding input slot receives a fresh bound
    /// variable `w` wrapped with `(>[w](=[w,k])...)`; distinct slots use the
    /// anchor argument directly. Emits
    /// `(>[1..M](Anchor[1..M]) <wrappers> !(>[c](in[c,N_idx])!(op[...c...])))`.
    ///
    /// @return Generated ground operator-existence conjectures; empty when no
    ///         operator qualifies or a required slot has no admitted anchor arg.
    /// @pre If any operator qualifies, the batch config defines `in` and `=`,
    ///      each qualifying operator's output slot has definition set `(1)`,
    ///      and the anchor has a unique `P(1)` slot.
    /// @see operatorExistenceQualifyingOperators, slotAdmittedAnchorArgs
    std::vector<std::string> generateIncubatorOperatorExistenceConjectures() const;

    /// @brief Single-variable domain premise with fixed anchor slots and optional free `(1)` parameter slots.
    ///
    /// @details
    /// Produced by `generateDomainAtoms` for predicates flagged `allow_as_domain`:
    /// a 1-input property `P(..., X, ...)` or a 2-input relation
    /// `R(..., k, X)` / `R(..., X, k)` with non-free non-parameter slots
    /// instantiated from admissible anchor arguments and any combinable `(1)`
    /// free configuration parameters (on non-`(1)` domain properties) recorded
    /// in `freeParamSlots`. Calling `instantiate(varName, paramVars)` substitutes
    /// @p varName into `freeSlot` and each @p paramVars entry into its slot.
    struct DomainAtomSpec {
        /// @brief Expression name in `config_.data`.
        std::string mplName;
        /// @brief Normalized atom prefix `"(name["`.
        std::string handle;
        /// @brief Total number of predicate slots.
        int arity = 0;
        /// @brief Zero-based slot replaced by the quantified input or witness variable.
        int freeSlot = 0;
        /// @brief Zero-based combinable `(1)` configuration parameter slots bound via `in[p, N]`.
        std::vector<int> freeParamSlots;
        /// @brief Arity entries; `freeSlot` and `freeParamSlots` stay empty until instantiated.
        std::vector<std::string> args;

        /// @brief Instantiate this parameterless domain predicate with @p varName.
        ///
        /// @details
        /// Delegates to `instantiate(varName, {})` after asserting
        /// `freeParamSlots.empty()`.
        ///
        /// @param varName Bound variable token (e.g. `"9"`).
        /// @return Formatted MPL atom string (e.g. `"(preorder[1,4,6,9])"`).
        /// @pre `freeParamSlots.empty()`.
        std::string instantiate(const std::string& varName) const;

        /// @brief Instantiate this domain predicate with @p varName and parameter variables @p paramVars.
        ///
        /// @details
        /// Copies `args`, places @p varName at `freeSlot` and each
        /// `paramVars[i]` at `freeParamSlots[i]`, and formats
        /// `handle + joinWithComma(filled) + "])"`.
        ///
        /// @param varName   Bound variable token (e.g. `"11"`).
        /// @param paramVars Bound free-parameter tokens matching `freeParamSlots`.
        /// @return Formatted MPL atom string (e.g. `"(sequence[1,4,2,10,11])"`).
        /// @pre `freeSlot >= 0 && freeSlot < static_cast<int>(args.size())` and
        ///      `paramVars.size() == freeParamSlots.size()`.
        std::string instantiate(const std::string& varName,
                                const std::vector<std::string>& paramVars) const;
    };

    /// @brief 1-based anchor argument index carrying definition set `P(1)`.
    ///
    /// @details
    /// Scans `anchor_.definition_sets` across `1..M`, asserting that the batch
    /// anchor defines a unique number-set slot (`P(1)`). Shared by incubator
    /// and main-batch operator-existence generators.
    ///
    /// @return 1-based anchor argument index in `[1, anchorArgs.size()]`.
    /// @invariant The batch anchor has exactly one `P(1)` slot (asserted).
    /// @see generateIncubatorOperatorExistenceConjectures,
    ///      generateOperatorExistenceConjectures.
    int anchorNumberSetSlot() const;

    /// @brief Enumerate single-variable domain premise atoms for type @p targetDefSet.
    ///
    /// @details
    /// Walks `config_.expressionOrder`; collects every expression with
    /// `allow_as_domain` enabled. Asserts zero outputs and 1 or 2 input slots.
    /// For each candidate `(freePos, anchoredInputPos)` whose free slot has
    /// definition set @p targetDefSet (deduplicating symmetric 2-input relations
    /// with identical slot-rule extensions), records any combinable `(1)`
    /// non-input configuration parameter slots when `indices_input_args.size() == 1`
    /// and `freeDefSet != "(1)"`, and enumerates every admissible tuple of
    /// anchor arguments (`slotAdmittedAnchorArgs`) across remaining slots.
    ///
    /// @param targetDefSet Required definition set of the quantified slot (e.g. `"(1)"`).
    /// @return Domain specifications in author, candidate, and slot-filling order.
    /// @invariant Every `allow_as_domain` expression has 0 output args and 1 or 2
    ///            input args (asserted).
    /// @see generateOperatorExistenceConjectures, slotAdmittedAnchorArgs.
    std::vector<DomainAtomSpec> generateDomainAtoms(const std::string& targetDefSet) const;

    /// @brief Formulate domain-restricted operator-existence special shapes for main batches.
    ///
    /// @details
    /// For each qualifying operator (`operatorExistenceQualifyingOperators`),
    /// separates non-input, non-output slots into anchor-fixed slots
    /// (`!combinable`, enumerated via `slotAdmittedAnchorArgs`) and free
    /// combinable `(1)` parameter slots (`combinable`). When an operator's sole
    /// input appears in `indices_uniquely_definable`, emits preimage existence
    /// (surjectivity) over `generateDomainAtoms(outDefSet)` -> existential
    /// input domain (`generateDomainAtoms(inDefSet)` or `in[w,N]`) with any
    /// free `(1)` operator parameters shared with the inner domain's free
    /// parameters and extra parameters bound via `(in[p,N])`. Otherwise,
    /// emits forward existence (totality) over `generateDomainAtoms` across
    /// each input slot -> existential output (in `in[w,N]` for `(1)` outputs
    /// or `generateDomainAtoms(outDefSet)` for non-`(1)` outputs).
    ///
    /// @return Generated conjectures in operator, fixed-slot, outer-domain, and
    ///         inner-domain Cartesian order; empty when no operator qualifies or
    ///         a required slot/domain has no candidate.
    /// @pre If any operator qualifies, the batch config defines `in` and the anchor has
    ///      a unique `P(1)` slot.
    /// @see operatorExistenceQualifyingOperators, generateDomainAtoms,
    ///      slotAdmittedAnchorArgs, generateOperatorUniquenessConjectures.
    std::vector<std::string> generateOperatorExistenceConjectures() const;

    /// @brief Formulate injectivity or output-uniqueness special shapes for qualifying operators.
    ///
    /// @details
    /// For each qualifying operator (`operatorExistenceQualifyingOperators`):
    /// if the operator has a sole input listed in `indices_uniquely_definable`,
    /// emits input uniqueness (injectivity) sharing the output slot across both
    /// premises and equating the two independently quantified input variables;
    /// otherwise, if the sole output slot appears in
    /// `indices_uniquely_definable`, emits output uniqueness sharing all input
    /// slots across both premises and equating the two outputs. In both cases,
    /// non-input/non-output slots are enumerated via `slotAdmittedAnchorArgs`
    /// when `!combinable` and bound independently per premise when `combinable`
    /// `(1)`, with variables numbered in slot occurrence order (`target1 < target2`).
    ///
    /// @return Generated uniqueness conjectures in operator and fixed-slot order.
    /// @pre If any operator qualifies for uniqueness, the batch config defines `=`.
    /// @see operatorExistenceQualifyingOperators,
    ///      generateOperatorExistenceConjectures, slotAdmittedAnchorArgs.
    std::vector<std::string> generateOperatorUniquenessConjectures() const;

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

    /// @brief Precomputed `subMap`-invariant connection state shared across all
    ///        `binaryList` subsets for one non-anchor `(expr1, expr2, subMap)`.
    ///
    /// @details
    /// Captures the post-substitution `leftMap`/`rightMap` compatibility
    /// check, the `expr1 != expr2` substituted-leaf distinctness check, the
    /// occurrence-sorted `sortedRemovable` arguments, the unpruned union map
    /// `baseOutMap`, and the pre-substituted buffer body (everything after
    /// block 0's `boundCount` and bound variables), leaving only Check 2 and
    /// contiguous renumbering to `finalizeConnectionInt`.
    struct PreparedConnectionInt {
        IntDefSetMap baseOutMap;
        IntConjBuf bodyBuf;
        int16_t sortedRemovable[MAX_CONJ_ARGS] = {};
        int16_t firstBlockBvs[MAX_CONJ_ARGS] = {};
        bool removableBlocked[MAX_CONJ_ARGS] = {};
        int16_t firstBlockBc = 0;
        int numRemovable = 0;
    };

    /// @brief Precomputed bitmask filter plan for fast subset enumeration in
    ///        `singleThreadCalculationInt`.
    ///
    /// @details
    /// Encodes forced-zero removable slots (`mustBeZeroMask`: Check-2 blocked or
    /// `!slotVariableAllowed` / multi-block `slotUniform` slots), forced-one
    /// removable slots (`mustBeOneMask`: `needZeroSizeArgs` or `!mayGrow`
    /// complexity-exceeded slots), and remaining unconstrained removable slots
    /// (`freeMask`), using MSB-first bit positions `numRemovable - 1 - b` so
    /// submask iteration reproduces `ce::generateBinarySequencesAsLists` order.
    struct SubsetFilterPlanInt {
        /// Bitmask of removable slots forced to 0 (cannot be bound/removed).
        uint32_t mustBeZeroMask = 0;
        /// Bitmask of removable slots forced to 1 (must be bound/removed).
        uint32_t mustBeOneMask = 0;
        /// Bitmask of unconstrained removable slots enumerated via submasks.
        uint32_t freeMask = 0;
        /// Bitmask of removable slots whose `baseOutMap` entry is combinable.
        uint32_t removableCombMask = 0;
        /// Count of combinable entries in `prep.baseOutMap` before removal.
        int baseCombinable = 0;
        /// Total number of removable slots (`prep.numRemovable`).
        int numRemovable = 0;
    };

    /// @brief Int-path: compute the `subMap`-invariant portion of a
    ///        non-anchor connection once before iterating `binaryList`.
    ///
    /// @details
    /// Performs `leftMap`/`rightMap` building, Check 1 (def-set equality on
    /// overlapping argIds), `newExpr1 == newExpr2` equality rejection,
    /// `baseOutMap` union, `sortedRemovable` ordering, and full substitution
    /// of block bodies so `finalizeConnectionInt` only tests P-type removal
    /// rules and renumbers surviving arguments.
    ///
    /// @param expr1 First encoded expression.
    /// @param expr2 Second encoded expression.
    /// @param map1  Encoded def-set map of `expr1`.
    /// @param map2  Encoded def-set map of `expr2`.
    /// @param subMap Connection substitution map from `makeAllConnectionMapsInt`.
    /// @param out   Populated `PreparedConnectionInt` on `true` return.
    /// @return `true` when Check 1 and distinctness pass; `false` to skip all
    ///         binary lists for this `subMap`.
    /// @see finalizeConnectionInt, connectExpressionsInt
    bool prepareConnectionInt(
        const IntConjBuf& expr1, const IntConjBuf& expr2,
        const IntDefSetMap& map1, const IntDefSetMap& map2,
        const IntConnMap& subMap,
        PreparedConnectionInt& out) const;

    /// @brief Int-path: extract the `subMap`-invariant subset-independent
    ///        block chain from `prep.bodyBuf` once before iterating `binaryList`.
    ///
    /// @details
    /// Populates `out` with block 0 starting directly at `(nameId, arity, args)`
    /// (`boundCount = 0`, omitting `firstBlockBvs`) and subsequent blocks in
    /// `[bc, bvs..., nameId, arity, args]` layout. The resulting `nameId`s and
    /// argument-equality relations are invariant across every `binaryList`
    /// choice and across bijective `renumberConnectedExprInt`.
    ///
    /// @param prep Precomputed `PreparedConnectionInt` whose `bodyBuf` is non-empty.
    /// @param out  Destination decoded chain buffer.
    /// @invariant Asserts non-empty `prep.bodyBuf`, valid `nameId`, `arity`,
    ///            positive argument bounds, and exact consumption of `bodyBuf`.
    /// @see prepareConnectionInt, checkPreparedConnectionInvariantInt
    static void parsePreparedBodyInt(const PreparedConnectionInt& prep, ParsedChainInt& out);

    /// @brief Int-path: evaluate all `binaryList`-invariant checks once per
    ///        `PreparedConnectionInt` before looping over `binarySeqsMap_`.
    ///
    /// @details
    /// Evaluates duplicate-leaf absence (matching `repetitionsExistInt`),
    /// closure-law eligibility when `closureCandidate` is true, operator
    /// output/input producer checks, operator fan-out rules (`opFanoutOk`,
    /// reporting via `needZeroSizeArgs` when `numOps == operator_threshold - 1`
    /// fails fan-out so only zero-`sizeArgs` subsets pass), and
    /// `evaluateOperatorExprs2Parsed(baseChain, false)`.
    ///
    /// @param baseChain        Decoded pre-finalization block chain from `parsePreparedBodyInt`.
    /// @param closureCandidate True when `passesPairPrecheckInt` allowed this pair
    ///                         only as a closure-law candidate.
    /// @param needZeroSizeArgs Out: true when `numOps == operator_threshold - 1`
    ///                         failed the fan-out check and requires `sizeArgs == 0`
    ///                         in `outMap`.
    /// @return `true` when invariant gates pass (or only depend on `needZeroSizeArgs` /
    ///         `outMap`); `false` to skip all `binaryList` entries for this map.
    /// @see parsePreparedBodyInt, exprGood2Int, singleThreadCalculationInt
    bool checkPreparedConnectionInvariantInt(const ParsedChainInt& baseChain,
                                             bool closureCandidate,
                                             bool& needZeroSizeArgs) const;

    /// @brief Int-path: filter `prep.baseOutMap` and check Check 2 P-type
    ///        removal rules for one `binaryList` without materializing `outExpr`.
    ///
    /// @details
    /// Scans `binaryList[0..binaryLen)`, rejecting immediately when any active
    /// bit corresponds to `prep.removableBlocked[i]`. Otherwise writes the
    /// selected arguments into `argsToRemove[0..numToRemove)` and copies
    /// unremoved entries of `prep.baseOutMap` into `outMap` (without
    /// renumbering `argId`).
    ///
    /// @param prep         Precomputed invariant state from `prepareConnectionInt`.
    /// @param binaryList   Binary flags (`0` or `1`) of length `binaryLen`.
    /// @param binaryLen    Number of removable entries (`<= prep.numRemovable`).
    /// @param outMap       Destination pre-renumbered def-set map.
    /// @param argsToRemove Caller-owned array of length `>= MAX_CONJ_ARGS`.
    /// @param numToRemove  Out: count of removed arguments written to `argsToRemove`.
    /// @return `true` when Check 2 permits removing the selected slots; `false` otherwise.
    /// @see materializeConnectionExprInt, finalizeConnectionInt
    bool buildSubsetOutMapInt(
        const PreparedConnectionInt& prep,
        const int16_t* binaryList, int binaryLen,
        IntDefSetMap& outMap,
        int16_t* argsToRemove, int& numToRemove) const;

    /// @brief Branchless 32-bit population count used by bitmask subset enumeration.
    ///
    /// @details
    /// Counts the number of set bits in @p x using parallel SWAR bit-pairwise
    /// horizontal additions in constant time with no lookup table or branch.
    ///
    /// @param x Unsigned 32-bit bitmask.
    /// @return Number of set bits in `[0, 32]`.
    static int popcount32(uint32_t x) noexcept;

    /// @brief Int-path: compute forced-0 / forced-1 / free subset bitmasks once per
    ///        `PreparedConnectionInt` before enumerating removable-slot subsets.
    ///
    /// @details
    /// Analyzes `prep` and `baseChain` against Check-2 P-type blocking,
    /// `!slotVariableAllowed`, multi-block `slotUniform`, `needZeroSizeArgs`,
    /// and `!mayGrow` complexity and per-type caps (`maxComplexityAnchorConn_`,
    /// `maxForDefSets_`, `maxForUncombDefSets_`, `max_number_args_expr`). Rejects
    /// infeasible `connMap`s outright (returns `false`) before iterating any
    /// subset mask. Bit `prep.numRemovable - 1 - b` represents slot `b`.
    ///
    /// @param prep                Precomputed invariant state from `prepareConnectionInt`.
    /// @param baseChain           Decoded chain from `parsePreparedBodyInt`.
    /// @param needZeroSizeArgs    True when operator fanout requires `sizeArgs == 0`.
    /// @param mayGrow             Whether candidate may still grow further.
    /// @param baseComplexityLevel Implication complexity (`baseChain.numBlocks`).
    /// @param plan                Out: populated `SubsetFilterPlanInt` on `true`.
    /// @return `true` when at least one subset mask may survive; `false` to skip all.
    /// @see buildSubsetOutMapMaskInt, singleThreadCalculationInt
    bool buildSubsetFilterPlanInt(
        const PreparedConnectionInt& prep,
        const ParsedChainInt& baseChain,
        bool needZeroSizeArgs,
        bool mayGrow,
        int baseComplexityLevel,
        SubsetFilterPlanInt& plan) const;

    /// @brief Int-path: filter `prep.baseOutMap` for one 32-bit MSB-first removal
    ///        bitmask without materializing `outExpr`.
    ///
    /// @details
    /// Reads bits `(mask >> (prep.numRemovable - 1 - b)) & 1u`, asserting no
    /// active bit targets a blocked slot, collects `argsToRemove`, and copies
    /// surviving `prep.baseOutMap` entries into `outMap`.
    ///
    /// @param prep         Precomputed invariant state from `prepareConnectionInt`.
    /// @param mask         MSB-first bitmask (`bit = prep.numRemovable - 1 - b`).
    /// @param outMap       Destination pre-renumbered def-set map.
    /// @param argsToRemove Caller-owned array of length `>= MAX_CONJ_ARGS`.
    /// @param numToRemove  Out: count of removed arguments written to `argsToRemove`.
    /// @return `true` always when bits exclude blocked slots (asserted).
    /// @see buildSubsetFilterPlanInt, buildSubsetOutMapInt
    bool buildSubsetOutMapMaskInt(
        const PreparedConnectionInt& prep,
        uint32_t mask,
        IntDefSetMap& outMap,
        int16_t* argsToRemove, int& numToRemove) const;

    /// @brief Int-path: materialize `outExpr` from `prep` and `argsToRemove`,
    ///        then canonically renumber both `outExpr` and `outMap`.
    ///
    /// @details
    /// Writes block 0's `boundCount = numToRemove + prep.firstBlockBc`, appends
    /// `argsToRemove` and `prep.firstBlockBvs`, copies `prep.bodyBuf`, and calls
    /// `renumberConnectedExprInt(outExpr, outMap)`.
    ///
    /// @param prep         Precomputed invariant state from `prepareConnectionInt`.
    /// @param argsToRemove Array of `numToRemove` removed argument IDs.
    /// @param numToRemove  Count of entries in `argsToRemove`.
    /// @param outExpr      Destination encoded merged conjecture.
    /// @param outMap       In/out def-set map renumbered to match `outExpr`.
    /// @return None.
    /// @see buildSubsetOutMapInt, finalizeConnectionInt
    void materializeConnectionExprInt(
        const PreparedConnectionInt& prep,
        const int16_t* argsToRemove, int numToRemove,
        IntConjBuf& outExpr, IntDefSetMap& outMap) const;

    /// @brief Int-path: complete one non-anchor connection for `binaryList`
    ///        using a precomputed `PreparedConnectionInt`.
    ///
    /// @details
    /// Selects `argsToRemove` according to `binaryList[0..binaryLen)`, runs
    /// Check 2 (for `!connectToAnchor`, removed P-type arguments must be
    /// combinable on both sides), prunes `baseOutMap`, prepends `argsToRemove`
    /// to block 0's bound variables, and runs contiguous `1..N` renumbering
    /// identically to `connectExpressionsInt(..., false, ...)`.
    ///
    /// @param prep       Precomputed invariant state from `prepareConnectionInt`.
    /// @param binaryList Binary flags (`0` or `1`) of length `binaryLen`.
    /// @param binaryLen  Number of removable entries (`<= prep.numRemovable`).
    /// @param outExpr    Destination encoded merged conjecture.
    /// @param outMap     Destination encoded def-set map.
    /// @return `true` on acceptance; `false` when Check 2 rejects.
    /// @see prepareConnectionInt, connectExpressionsInt
    bool finalizeConnectionInt(
        const PreparedConnectionInt& prep,
        const int16_t* binaryList, int binaryLen,
        IntConjBuf& outExpr, IntDefSetMap& outMap) const;

    /// @brief Stream every non-anchor connection map between `argsMap1` and
    ///        `argsMap2` into callback `cb(const IntConnMap&)`.
    ///
    /// @details
    /// Matches the exact grouping, sorting, block lookup from `flatMappings_`,
    /// Cartesian product order, and identity fill of
    /// `makeAllConnectionMapsInt(..., withAnchor=false, ...)` without
    /// allocating a `std::vector<IntConnMap>` or per-block `std::vector`s.
    ///
    /// @tparam Cb       Callable accepting `const IntConnMap&`.
    /// @param argsMap1  Def-set map of the first input.
    /// @param argsMap2  Def-set map of the second input.
    /// @param cb        Per-map visitor callback.
    /// @pre `!flatMappings_.empty()`.
    template <typename Cb>
    void forEachConnectionMapInt(
        const IntDefSetMap& argsMap1, const IntDefSetMap& argsMap2, Cb&& cb) const;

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
    /// Without `domains`, walks the precomputed `mappingsMap`, generating
    /// every valid bijection between the two arg sets; a definition-set
    /// group whose size pair the table does not hold gets no block. With
    /// `domains` (the anchor step only), the entries of every group the
    /// chain and the anchor share come from the slot domains
    /// (`admissibleAnchorAssignments`): exactly the entries of the anchor
    /// table in which no argument of `argsMap1` takes an anchor argument
    /// its slot rules bar or stays a variable where they forbid it, in
    /// the table's order, for any group size; `mappingsMap` is not read
    /// (D-911). Output appended to
    /// `outMaps`.
    ///
    /// @param argsMap1    Def-set map of the first input (at the anchor
    ///                    step, the connected chain).
    /// @param argsMap2    Def-set map of the second input (at the anchor
    ///                    step, the anchor).
    /// @param withAnchor  `true` at the anchor step.
    /// @param mappingsMap Precomputed mapping tables; not read when
    ///                    `domains` is given.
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

    /// @brief Pre-anchor filter for `allowed_producer_pairs`: check that a
    ///        reshuffled chain whose concluding MPL carries a producer-pair rule
    ///        receives both constrained arguments from permitted producer MPLs.
    ///
    /// @details
    /// Walks preceding atoms in `chain` before `anchorMap` enumeration, matching
    /// each producer candidate whose trailing argument equals `argA` or `argB`
    /// of the head atom. Rejects immediately when either argument lacks a listed
    /// producer or the `(prodA, prodB)` pair is outside `allowedProducerPairs`
    /// (unless `allowedPairAllowSame && prodA == prodB`, whose coordinate match is
    /// verified post-anchor in `allowedProducerPairsAgreeInt`).
    ///
    /// @param chain Reshuffled connected chain (head atom last).
    /// @return `true` when unconstrained or compatible at the MPL-pair level.
    bool allowedProducerPairsPrecheckInt(const IntConjBuf& chain) const;

    /// @brief Verify post-anchor `allowed_producer_pairs` containment and
    ///        `allow_same` coordinate identity.
    ///
    /// @details
    /// Chains permitted directly by `(prodA, prodB) in allowedProducerPairs`
    /// pass immediately when `allowedPairContainment == None`; otherwise they
    /// must satisfy `producerTuplesContainedInt` with `(prodA, prodB)` for
    /// `Subset` or `(prodB, prodA)` for `Superset`. When `prodA == prodB`
    /// passes via `allow_same`, checks that all mapped non-output arguments of
    /// the two producer atoms agree identically under `anchorMap` (representing
    /// the `P = Q` diagonal).
    ///
    /// @param chain     Reshuffled connected chain (head atom last).
    /// @param anchorMap An anchor map of the chain (`chain` ids shifted by
    ///                  `anchorDefSetsInt_.count`).
    /// @return `true` when unconstrained or the mapped producer pair satisfies
    ///         the rule.
    bool allowedProducerPairsAgreeInt(const IntConjBuf& chain, const IntConnMap& anchorMap) const;

    /// @brief Verify post-anchor `producer_contains_slot` tuple-coordinate membership.
    ///
    /// @details
    /// Walks `chain` (head atom last) using a fixed stack-allocated array (zero
    /// heap allocations, zero recursion). When the concluding atom configures
    /// `producer_contains_slot`, locates the first preceding premise atom whose
    /// `nameId` belongs to `producerContainsProducerIds` and whose trailing
    /// output argument matches `producerContainsProducerSlot`. If no listed
    /// producer feeds that slot, the chain is unconstrained (`true`). Otherwise
    /// resolves `producerContainsValueSlot` and each tuple coordinate at
    /// `producerContainsCoordOffset` (stride `producerContainsElementArity`)
    /// through `anchorMap` after shifting by `anchorDefSetsInt_.count`,
    /// returning `true` iff at least one tuple matches. Empty producers
    /// (`arity == 1`) contain no coordinates and return `false`.
    ///
    /// @param chain     Reshuffled connected chain (head atom last).
    /// @param anchorMap An anchor map of the chain (`chain` ids shifted by
    ///                  `anchorDefSetsInt_.count`).
    /// @return `true` when unconstrained or the mapped value appears in a tuple
    ///         of the matched producer; `false` otherwise.
    /// @invariant Chain holds fewer than 64 atoms; matched producer arity is
    ///            `>= 1` with `(arity - 1) % producerContainsElementArity == 0`;
    ///            shifted argument ids satisfy `0 <= shifted < MAX_CONJ_ARGS * 2`.
    bool producerContainsSlotAgreeInt(const IntConjBuf& chain, const IntConnMap& anchorMap) const;

    /// @brief Reject when all members of any configured `prohibited_premise_combinations`
    ///        entry co-occur among the premise atoms of `chain`.
    ///
    /// @details
    /// Walks the reshuffled block-encoded chain `chain` (where the last atom is
    /// the concluding atom) and checks only non-final premise blocks against
    /// `prohibitedPremiseCombosInt_`. A rule pair with one member in premises
    /// and the other in the conclusion stays allowed.
    ///
    /// @param chain Reshuffled connected chain in block encoding (conclusion last).
    /// @return `true` when no prohibited premise combination occurs; `false` otherwise.
    bool prohibitedPremiseCombosGoodInt(const IntConjBuf& chain) const;

    /// @brief Reject when any configured `disjoint_slot_groups` rule has a common
    ///        resolved argument between its propagated `groupA` and `groupB` sets.
    ///
    /// @details
    /// Evaluates every atom of `chain` under `anchorMap` (`shifted = raw + shift`,
    /// mapped anchor id if nonzero else `shifted`). For each rule, collects the
    /// resolved arguments matching every selector in `groupA` and `groupB`
    /// (respecting optional `when` / `whenNot` anchor-value conditions), closes
    /// `groupA` transitively under `propagateA` and `groupB` under `propagateB`,
    /// and returns `false` if the two sets intersect.
    ///
    /// @param chain     Connected chain in block encoding.
    /// @param anchorMap An anchor map of the chain (`chain` ids shifted by
    ///                  `anchorDefSetsInt_.count`).
    /// @return `true` when all disjoint slot-group rules hold; `false` otherwise.
    bool disjointSlotGroupsAgreeInt(const IntConjBuf& chain, const IntConnMap& anchorMap) const;

    /// @brief Require every configured `premise` atom among the chain's premises
    ///        to pair with a matching `requires` premise on `sharedSlots`, and
    ///        optionally enforce `conclusionRequires` on matching conclusions.
    ///
    /// @details
    /// Evaluates every non-final premise block of `chain` under `anchorMap`
    /// (`shifted = raw + shift`, mapped anchor id if nonzero else `shifted`).
    /// For every configured rule and every premise atom whose MPL matches
    /// `premiseId`, verifies that another premise atom with `requiresId`
    /// agrees on every resolved `(pSlot0, rSlot0)` pair in `sharedSlots0`.
    /// When `conclusionRequires` is non-empty and the concluding block's MPL
    /// matches `premiseId`, verifies that at least one premise block satisfies
    /// at least one `conclusionRequires` alternative; rules with empty
    /// `conclusionRequires` leave conclusions unconstrained.
    ///
    /// @param chain     Connected chain in block encoding (conclusion last).
    /// @param anchorMap An anchor map of the chain (`chain` ids shifted by
    ///                  `anchorDefSetsInt_.count`).
    /// @return `true` when all required domain-premise rules hold; `false` otherwise.
    bool requiredPremisesAgreeInt(const IntConjBuf& chain, const IntConnMap& anchorMap) const;

    /// @brief Require every positive configured `premise` atom among `sbuf`'s
    ///        premises to pair with a positive matching `requires` premise, and
    ///        optionally enforce `conclusionRequires` on positive matching conclusions.
    ///
    /// @details
    /// Evaluates every non-final block of `sbuf` (`parseChainInt` with
    /// `sbuf.negated`). For every configured rule and every positive premise
    /// block matching `premiseId`, requires another positive premise block
    /// matching `requiresId` whose raw arguments match on every
    /// `(pSlot0, rSlot0)` pair in `sharedSlots0`. When `conclusionRequires` is
    /// non-empty and the conclusion block is a positive atom matching `premiseId`,
    /// requires at least one positive premise block matching one entry of
    /// `conclusionRequires`. Used on negated-premise variants and operator mirrors.
    ///
    /// @param sbuf Signed conjecture buffer (conclusion block last).
    /// @return `true` when all required domain-premise rules hold; `false` otherwise.
    bool requiredPremisesSignedAgreeInt(const SignedIntConjBuf& sbuf) const;

    /// @brief Verify every atom in `chain` against configured `slot_tuples`
    ///        restrictions under `anchorMap`.
    ///
    /// @details
    /// For each atom whose MPL configures `slotTuples`, maps the configured
    /// `slotTupleSlots` via `anchorMap` to 1-based anchor argument ids and
    /// checks membership in the sorted `slotTuples` table. Open (unmapped)
    /// tuple slots are rejected.
    ///
    /// @param chain     Connected chain in block encoding.
    /// @param anchorMap An anchor map of the chain (`chain` ids shifted by
    ///                  `anchorDefSetsInt_.count`).
    /// @return `true` iff every atom satisfies its `slot_tuples` table.
    bool slotTuplesAgreeInt(const IntConjBuf& chain, const IntConnMap& anchorMap) const;

    struct MatchedProducerAtom {
        int16_t nameId = 0;
        int16_t arity = 0;
        int32_t argsPos = 0;
    };

    /// @brief Locate the concluding atom and producer premise atoms matching its
    ///        constrained `allowed_producer_pairs` slots.
    ///
    /// @details
    /// Walks `chain` (head atom last) to identify the concluding atom's
    /// `IntExprConfig` and scans preceding premise atoms whose trailing slot
    /// outputs match `allowedPairSlotA` and `allowedPairSlotB` while belonging
    /// to `allowedProducerIds`.
    ///
    /// @param chain         Reshuffled connected chain (head atom last).
    /// @param headConfigOut Out: concluding atom's `IntExprConfig` (or null if empty).
    /// @param prodAOut      Out: matched producer atom feeding `allowedPairSlotA`.
    /// @param prodBOut      Out: matched producer atom feeding `allowedPairSlotB`.
    /// @return `true` if unconstrained or both producer atoms were found.
    bool findHeadProducersInt(const IntConjBuf& chain, const IntExprConfig*& headConfigOut,
                              MatchedProducerAtom& prodAOut, MatchedProducerAtom& prodBOut) const;

    /// @brief Check whether every mapped element tuple of `subAtom` occurs in `supAtom`.
    ///
    /// @details
    /// Treats the non-output arguments of each producer atom (all slots except
    /// its trailing output slot) as a contiguous sequence of fixed-width tuples
    /// of length `elementArity` (`1` for finite sets, `2` for binary relations).
    /// Each slot is resolved through `anchorMap` after shifting by `shift`;
    /// unmapped arguments retain their shifted chain identifier. Uses zero heap
    /// allocations and no recursion. An empty `subAtom` (`arity == 1`) is
    /// vacuously contained in any `supAtom`.
    ///
    /// @param chain        Connected chain in block encoding holding both atoms.
    /// @param anchorMap    Anchor map of `chain` (chain ids shifted by `shift`).
    /// @param shift        Anchor definition-set count added to chain ids.
    /// @param subAtom      Candidate subset producer atom.
    /// @param supAtom      Candidate superset producer atom.
    /// @param elementArity Positive width of each tuple dividing both atoms'
    ///                     non-output argument counts.
    /// @return `true` if every mapped `elementArity`-tuple of `subAtom` matches
    ///         at least one mapped `elementArity`-tuple of `supAtom`.
    /// @invariant `elementArity >= 1`, both producer arities are `>= 1`, both
    ///            non-output counts are divisible by `elementArity`, and all
    ///            shifted argument ids satisfy `0 <= shifted < MAX_CONJ_ARGS * 2`.
    static bool producerTuplesContainedInt(const IntConjBuf& chain, const IntConnMap& anchorMap,
                                           int16_t shift, const MatchedProducerAtom& subAtom,
                                           const MatchedProducerAtom& supAtom, int16_t elementArity);

    // ---- Int-path: filters ----

    /// @brief Int-path twin of `repetitionsExist`. Reject when the
    ///        same leaf (same `nameId` AND same arg list) appears
    ///        more than once in `buf`. NOT about repeated arg ids
    ///        inside a single leaf.
    bool repetitionsExistInt(const IntConjBuf& buf) const;

    /// @brief Int-path twin of `numbersGood`: the usage count
    ///        (`max_count_per_conjecture`) of a connected chain before
    ///        the anchor step.
    ///
    /// @details
    /// Counts how many times each registered nameId appears in `buf` and
    /// rejects when a count exceeds its `maxCountPerConj` (a cap of 0 sets
    /// no limit). The relation atoms of a closure law count as one atom
    /// (`closureLawRelationInt`, its before-the-anchor form): see
    /// `usageCountsHoldInt`, which this function calls with
    /// `anchorAttached = false`. Unlike the string twin, the closure-law
    /// rule applies here.
    ///
    /// @param buf Connected chain before the anchor step (`encodeExpr` or
    ///            `connectExpressionsInt` output, no anchor block).
    /// @return `true` when every count stays within its cap.
    /// @see usageCountsHoldInt
    bool numbersGoodInt(const IntConjBuf& buf) const;

    /// @brief The usage count (`max_count_per_conjecture`) of a chain, with
    ///        the atoms of a closure law counting as one atom.
    ///
    /// @details
    /// Counts the atoms of every expression in `buf` (the anchor block
    /// included; its cap is 0, no limit) and compares each count with the
    /// expression's `maxCountPerConj` (0 sets no limit). Only when a count
    /// exceeds its cap does the function parse the chain and ask
    /// `closureLawRelationInt` (in the form `anchorAttached` names) whether
    /// it is a closure law; the closure law's relation then counts once and
    /// the counts are compared again. A chain without a count violation is
    /// accepted without the recognizer, so the result differs from a plain
    /// count only for closure laws.
    ///
    /// @param buf            Encoded chain, all atoms positive.
    /// @param anchorAttached `true` for a chain after the anchor step (its
    ///                       first block is the anchor), `false` for a
    ///                       connected chain before it.
    /// @param closureRelief  Out: `true` when the counts hold only because
    ///                       the chain is a closure law whose relation
    ///                       exceeds its cap; `false` otherwise.
    /// @return `true` when every count, a closure law's relation counted
    ///         once, stays within its cap.
    /// @see closureLawRelationInt, numbersGoodInt, emitAnchorConnectedVariantsInt
    bool usageCountsHoldInt(const IntConjBuf& buf, bool anchorAttached, bool& closureRelief) const;

    /// @brief The relation of a closure law, or 0 when the chain is no
    ///        closure law (integer form).
    ///
    /// @details
    /// A closure law states one property of each term of one operator atom:
    /// `a | b, b + c = d, a | d => a | c` says that the multiples of `a`
    /// are closed under the addition `b + c = d`. The atoms of the chain
    /// (after the anchor block when `anchorAttached`; every block before
    /// the anchor step) form a closure law when all of the following hold:
    ///
    /// 1. Exactly one atom is an operator atom: its expression has at
    ///    least one output argument (`numOutputArgs >= 1`). Its terms are
    ///    its arguments at the input and output positions (for
    ///    `in3[x,y,z,op]`: x, y, z); they are pairwise different, and after
    ///    the anchor step none of them is an anchor argument.
    /// 2. Every other atom is an atom of one and the same relation R: two
    ///    input arguments, no output argument, `symmetric == false`. There
    ///    are as many of them as the operator atom has terms.
    /// 3. One input position of R, the subject position, holds exactly the
    ///    terms across the R atoms, each once. The R atoms agree in every
    ///    other position: after the anchor step in every position (the same
    ///    number set, operation and partner); before it only in the
    ///    positions R's configuration marks combinable
    ///    (`IntExprConfig::positionCombinable`), since arguments at
    ///    non-combinable positions are separate open variables until the
    ///    anchor step maps them. The partner, the argument at R's other
    ///    input position, is not a term.
    /// 4. The conclusion (the last block) is an R atom.
    /// 5. Every atom is positive (the block negation flags of `chain`).
    ///
    /// Nothing else may be in the chain. The caps on comparisons (the usage
    /// count, group limits, the restated conclusion and relation rule 3)
    /// count the R atoms of a closure law as one atom of R.
    ///
    /// @param chain          Parsed chain, with negation flags when signed.
    /// @param anchorAttached `true` when the first block is the anchor
    ///                       (asserted), `false` before the anchor step (no
    ///                       anchor block, asserted).
    /// @return The nameId of R, or 0 when the chain is no closure law.
    /// @see closureLawRelation (the string form, on pool conjectures)
    int16_t closureLawRelationInt(const ParsedChainInt& chain, bool anchorAttached) const;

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

    /// @brief Int-path twin of `checkDefSetsPriorToConnection`. Pre-merge
    ///        per-type cap: reject when the combinable or uncombinable
    ///        arguments from both sides would exceed `maxForDefSetsPrior_`
    ///        or `maxForUncombDefSets_`.
    ///
    /// @param argsStmt Encoded definition-set map of the candidate statement.
    /// @param argsGT   Encoded definition-set map of the partial theorem being grown.
    /// @return `true` when both combinable and uncombinable sums stay within caps;
    ///         `false` to skip the pair immediately.
    bool checkDefSetsPriorInt(const IntDefSetMap& argsStmt, const IntDefSetMap& argsGT) const;

    /// @brief Int-path twin of `exprGood2`. Final structural-approval
    ///        gate at the int-path level — combines numeric-arg
    ///        contiguity, per-type combinable / uncombinable caps, and
    ///        operator-block accounting without heap allocation.
    ///
    /// @details
    /// Evaluates repetition absence (`repetitionsExistInt`), numeric-argument
    /// contiguity (`numbersGoodInt`), completed-depth definition-set caps
    /// (`checkDefSetsInt`), operator-threshold DAG fan-out bounded by
    /// `max_operator_output_uses` (`D-1086`),
    /// chain connectivity (`evaluateOperatorExprs2Parsed`), and prohibited
    /// predicate combinations (`checkProhibitedCombinationsInt`).
    ///
    /// @param buf           Encoded candidate expression buffer.
    /// @param nse           Combined simple-expression count.
    /// @param connMap       Connected def-set map of `buf`.
    /// @param pairPrechecked When `true`, caller already passed
    ///                      `passesPairPrecheckInt` for the pair, so redundant
    ///                      `numbersGoodInt` and `checkProhibitedCombinationsInt`
    ///                      scans are asserted only in debug and skipped in Release.
    /// @return `true` when structural checks accept `buf`; `false` otherwise.
    bool exprGood2Int(const IntConjBuf& buf, int nse, const IntDefSetMap& connMap,
                      bool pairPrechecked = false) const;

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

    /// @brief Int-path twin of `countOperatorOccurrences`. Count all
    ///        implication blocks (`numBlocks - 1`, including empty-binder
    ///        layers with `boundCount == 0`) in `buf`.
    ///
    /// @details
    /// Matches `countOperatorOccurrences(decodeExpr(buf))` and
    /// `IntReshuffle::operatorCount` by counting every `(>[` layer
    /// (`numBlocks - 1` in a flat implication chain).
    ///
    /// @param buf Encoded candidate expression buffer.
    /// @return Number of implication layers (`0` when `buf` has at most one block).
    /// @see countOperatorOccurrences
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

    /// @brief Int-path per-candidate driver writing directly into caller-owned @p result.
    ///
    /// @details
    /// Drives the per-candidate int-path filter cascade without constructing a
    /// fresh `WorkerResult` per call so `Conjecturer::run()` can reuse bounded-capacity
    /// wave slots. When @p existingPool is non-null, growing candidates already present
    /// in @p existingPool are dropped lock-free before appending to `result.growing_list`;
    /// anchor attachment and finished-theorem checks are unaffected.
    ///
    /// @param intStatement            First encoded input.
    /// @param intGrowingTheorem       Second encoded input (the partial theorem being grown).
    /// @param nseStatement            `nse` count of `intStatement`.
    /// @param nseGrowingTheorem       `nse` count of `intGrowingTheorem`.
    /// @param intArgsStatement        Encoded def-set map for the first input.
    /// @param intArgsGrowingTheorem   Encoded def-set map for the second input.
    /// @param result                  Empty caller-owned output bundle filled in place.
    /// @param existingPool            Optional read-only `PackedGrowingPool` for duplicate prefiltering.
    /// @param existingResults         Optional read-only `resultExprSet` for duplicate prefiltering on workers.
    /// @param existingControl         Optional read-only `controlSet` for reshuffled/mirror duplicate prefiltering.
    /// @invariant Asserts all four vectors of @p result are empty on entry (Rule 19).
    void singleThreadCalculationIntInto(
        const IntConjBuf& intStatement, const IntConjBuf& intGrowingTheorem,
        int nseStatement, int nseGrowingTheorem,
        const IntDefSetMap& intArgsStatement, const IntDefSetMap& intArgsGrowingTheorem,
        WorkerResult& result,
        const PackedGrowingPool* existingPool = nullptr,
        const std::unordered_set<std::string>* existingResults = nullptr,
        const std::unordered_set<std::string>* existingControl = nullptr) const;

    /// @brief Int-path twin of `singleThreadCalculation`. Hot-path
    ///        per-candidate driver.
    ///
    /// @details
    /// Thin forwarding wrapper around `singleThreadCalculationIntInto` with
    /// `existingPool = nullptr`. Mirror of `singleThreadCalculation` on the
    /// string path. Both paths must agree on output (see `worker_*` test category).
    ///
    /// @param intStatement            First encoded input.
    /// @param intGrowingTheorem       Second encoded input (the partial theorem being grown).
    /// @param nseStatement            `nse` count of `intStatement`.
    /// @param nseGrowingTheorem       `nse` count of `intGrowingTheorem`.
    /// @param intArgsStatement        Encoded def-set map for the first input.
    /// @param intArgsGrowingTheorem   Encoded def-set map for the second input.
    /// @return Filled `WorkerResult`.
    WorkerResult singleThreadCalculationInt(
        const IntConjBuf& intStatement, const IntConjBuf& intGrowingTheorem,
        int nseStatement, int nseGrowingTheorem,
        const IntDefSetMap& intArgsStatement, const IntDefSetMap& intArgsGrowingTheorem) const;

    /// @brief Int-path twin of `singleExprAnchorConnection`.
    ///
    /// @details
    /// Attach a single encoded expression directly to the encoded anchor
    /// (`nse = 1` path). Its size guard is
    /// `largestAnchorGroupSize(anchorLeftBound_, anchorRightBound_)`;
    /// it reads no anchor mapping table.
    ///
    /// @param intExpr        Encoded candidate expression.
    /// @param intExprDefSets Encoded definition-set map for `intExpr`.
    /// @return Filled `WorkerResult` with positive and negated survivor lists.
    WorkerResult singleExprAnchorConnectionInt(
        const IntConjBuf& intExpr, const IntDefSetMap& intExprDefSets) const;

    // ---- Extended integer-native pipeline helpers ----

    /// @brief Decode `buf` into a compact stack-allocated `ParsedChainInt`.
    ///
    /// @details
    /// Performs a single linear pass over the flat word stream in `buf`,
    /// validating block count, arities, bound counts, and value bounds against
    /// `MAX_CONJ_ARGS * 2`, and attaching optional per-block negation flags.
    ///
    /// @param buf     Encoded implication chain buffer.
    /// @param out     Destination `ParsedChainInt` populated in chain order.
    /// @param negated Optional per-block negation array (length `out.numBlocks`),
    ///                or `nullptr` when all blocks are positive.
    static void parseChainInt(const IntConjBuf& buf, ParsedChainInt& out,
                              const uint8_t* negated = nullptr);

    /// @brief Decide whether a monotonic pair composition can still grow into
    ///        a valid closure law under the batch configuration.
    ///
    /// @details
    /// Evaluates whether the combined multiset of expressions described by
    /// @p counts, @p chainLen, @p headNid, @p operatorAtoms, and @p operatorNid
    /// can finish as a closure law (`closureLawRelationInt`) after further
    /// non-anchor growth steps. Growth only prepends premises without changing
    /// @p headNid, so the conclusion must already be a non-symmetric two-input
    /// zero-output relation, at most one operator atom may be present, and every
    /// atom in the chain must belong to either @p headNid or that single operator.
    /// When an operator atom is present, it must fit `max_number_simple_expressions`
    /// and `max_size_expression_building`; when none is present yet, at least one
    /// configured non-head-only usable operator in the batch must fit alongside it,
    /// and adding remaining relation premises must not require a head-only relation
    /// outside the conclusion.
    ///
    /// @param counts        Per-expression atom counts indexed by `ConjNameMap` identifier.
    /// @param chainLen      Total number of atoms across statement and growing theorem.
    /// @param headNid       `ConjNameMap` identifier of the conclusion block (0 if empty).
    /// @param operatorAtoms Total count of operator atoms (`numOutputArgs >= 1`).
    /// @param operatorNid   `ConjNameMap` identifier of the operator atom when `operatorAtoms == 1`.
    /// @return `true` when the composition can still complete a valid closure law;
    ///         `false` otherwise.
    /// @invariant Asserts valid array pointer, bounds, and identifier ranges (Rule 19).
    /// @see closureLawRelationInt, passesPairPrecheckInt
    bool canGrowIntoClosureLawInt(const int16_t* counts, int chainLen,
                                  int16_t headNid, int operatorAtoms,
                                  int operatorNid) const;

    /// @brief Validate multiset `required_premises` and `conclusion_requires` presence invariants.
    ///
    /// @details
    /// Evaluates whether every non-head occurrence of a rule's `premiseId` has a
    /// companion non-head `requiresId` in `premisePresent` (requiring count `>= 2`
    /// when `requiresId == premiseId`), and whether a concluding `premiseId` with a
    /// non-empty `conclusionRequires` list has at least one matching alternative
    /// present in `premisePresent`. Sound necessary condition for `requiredPremisesAgreeInt`
    /// at the composition level.
    ///
    /// @param counts         Per-expression atom counts indexed by `ConjNameMap` id.
    /// @param premisePresent Boolean presence flags across non-head atoms only.
    /// @param headNid        `ConjNameMap` id of the conclusion block (`0` if empty).
    /// @return `true` when all `intRequiredPremises_` multiset requirements hold; `false` otherwise.
    /// @invariant Asserts non-null pointers, valid `headNid`, and valid rule ids (Rule 19).
    /// @see passesCompositionPrecheckInt, passesPairPrecheckInt, requiredPremisesAgreeInt
    bool requiredPremisesCompositionSatisfiedInt(const int16_t* counts,
                                                 const bool* premisePresent,
                                                 int16_t headNid) const;

    /// @brief Validate combined atom counts, exclusions, and closure-law
    ///        eligibility for an assembled composition multiset.
    ///
    /// @details
    /// Evaluates per-expression `max_count_per_conjecture` and
    /// `max_size_expression_building` caps (preserving a single non-symmetric
    /// two-input relation above its count cap when it can form a closure law),
    /// `prohibited_combinations`, `prohibited_premise_combinations`, monotonic
    /// compiled exclusion rules (`MinNameSetCount` with closure-law relief and
    /// `TwoPosEqWithAnyName`), and terminal/closure-law `required_premises`
    /// multiset satisfaction (`requiredPremisesCompositionSatisfiedInt`). Shared
    /// between `passesPairPrecheckInt` and `canCompositionGrowFurtherInt` so
    /// current-wave admission and next-wave growth pruning evaluate identical
    /// composition invariants.
    ///
    /// @param counts                        Per-expression atom counts indexed by `ConjNameMap` id.
    /// @param present                       Boolean presence flags across the whole composition.
    /// @param presentMask                   Bitmask for `present` ids `< 64`.
    /// @param premisePresent                Boolean presence flags across non-head atoms only.
    /// @param premisePresentMask            Bitmask for `premisePresent` ids `< 64`.
    /// @param chainLen                      Total number of atoms in the composition.
    /// @param headNid                       `ConjNameMap` id of the conclusion block (0 if empty).
    /// @param closureCandidate              Out: `true` when the composition passes only as a
    ///                                      closure-law candidate (`overCountNid != 0`).
    /// @param requiredPremisesSatisfiedOut  Optional out: set to `requiredPremisesCompositionSatisfiedInt`
    ///                                      when non-null.
    /// @return `true` when the composition multiset passes all static structural
    ///         and exclusion caps; `false` otherwise.
    /// @invariant Asserts non-null pointers, `chainLen >= 1`, and valid `headNid` (Rule 19).
    /// @see passesPairPrecheckInt, canCompositionGrowFurtherInt, requiredPremisesCompositionSatisfiedInt
    bool passesCompositionPrecheckInt(const int16_t* counts,
                                      const bool* present, uint64_t presentMask,
                                      const bool* premisePresent, uint64_t premisePresentMask,
                                      int chainLen, int16_t headNid,
                                      bool& closureCandidate,
                                      bool* requiredPremisesSatisfiedOut = nullptr) const;

    /// @brief Reject doomed `(statement, growingTheorem)` pairs before mapping
    ///        enumeration.
    ///
    /// @details
    /// Scans `intStatement` and `intGrowingTheorem`, enforces `only_in_head` on
    /// non-head blocks and `prohibited_heads` on the head block, and delegates the
    /// multiset caps and exclusion checks to `passesCompositionPrecheckInt`.
    ///
    /// The atoms of a closure law count as one comparison
    /// (`closureLawRelationInt`). Before the connection the arguments are not
    /// known, only the composition: when the only count violation is one
    /// relation R (two inputs, no output, not symmetric) and the union of the
    /// two parts has the composition of a closure law (exactly one atom with
    /// an output argument, with t terms, its input and output positions;
    /// exactly t atoms of R; no other atom; the head an atom of R), the pair is
    /// not rejected for the count and `closureCandidate` is set. The caller
    /// then keeps a connected chain of the pair only when it is a closure law.
    ///
    /// @param intStatement                  Encoded expression to attach.
    /// @param intGrowingTheorem             Encoded theorem chain being grown.
    /// @param closureCandidate              Out: `true` when the pair passes only as a
    ///                                      possible closure law (a relation's count above
    ///                                      its cap); `false` otherwise.
    /// @param requiredPremisesSatisfiedOut  Optional out: receives whether
    ///                                      `required_premises` multiset rules currently hold.
    /// @return `true` if at least one connection could survive these caps;
    ///         `false` to skip the pair immediately.
    bool passesPairPrecheckInt(const IntConjBuf& intStatement,
                               const IntConjBuf& intGrowingTheorem,
                               bool& closureCandidate,
                               bool* requiredPremisesSatisfiedOut = nullptr) const;

    /// @brief Decide whether `(statement + growingTheorem)` can pass `passesPairPrecheckInt`
    ///        with at least one seed in a later growth wave.
    ///
    /// @details
    /// Prevents un-growable "dead zombie" chains (for example chains containing an
    /// expression at its `max_size_expression_building` ceiling, closure-law
    /// candidates already at target length, or chains saturated against
    /// `max_count_per_conjecture`, `prohibited_combinations`, or `group_limits`)
    /// from forcing pre-anchor `reshuffleInt` and consuming `growingEntries` /
    /// `growingTheoremsSet` memory without ever producing a next-wave survivor.
    /// Scans the merged composition once and tests each active non-head-only
    /// seed through `passesCompositionPrecheckInt` at `chainLen + 1`.
    ///
    /// @pre `(intStatement, intGrowingTheorem)` passed `passesPairPrecheckInt` (no non-head
    ///      `only_in_head` atoms and no `prohibited_heads` conclusion).
    /// @param intStatement      Encoded seed statement to prepend.
    /// @param intGrowingTheorem Encoded growing chain being extended.
    /// @param closureCandidate  `true` when `(intStatement + intGrowingTheorem)` is
    ///                          already a closure-law candidate.
    /// @return `true` when at least one next-wave seed extension is statically
    ///         feasible; `false` when inserting into `growing_list` is dead work.
    /// @invariant Asserts non-empty `intStatement` and `intGrowingTheorem` buffers, valid name
    ///            ids, no non-head `only_in_head` atoms, and no `prohibited_heads` head atom (Rule 19).
    /// @see passesCompositionPrecheckInt, passesPairPrecheckInt, singleThreadCalculationInt
    bool canCompositionGrowFurtherInt(const IntConjBuf& intStatement,
                                      const IntConjBuf& intGrowingTheorem,
                                      bool closureCandidate) const;

    /// @brief Check pre-growth structural feasibility on a pre-parsed chain (`ParsedChainInt`).
    ///
    /// @details
    /// Because non-anchor growth combines only combinable open arguments
    /// injectively, preserves bound variables, never binds uncombinable open
    /// arguments, and only prepends premises before the fixed conclusion atom,
    /// any contradiction among monotonic slot and exclusion constraints on the
    /// current chain eliminates all anchor-attached completions and all further
    /// grown descendants cleanly. Evaluates `slot_values`, uncombinable
    /// non-element anchor requirements, `uniform_slots`, `slot_tuples`,
    /// `disjoint_slot_groups`, `SameArgTwoSlots`, and order-invariant
    /// `AtomPairCrossEq` directly over @p parsed and pre-renumbered or
    /// post-renumbered @p openDefSets without re-parsing or copying a flat
    /// buffer.
    ///
    /// @param parsed      Parsed chain structure whose open arguments match @p openDefSets.
    /// @param openDefSets Definition-set map of open arguments remaining in @p parsed.
    /// @return `true` when at least one valid descendant or anchor completion
    ///         remains possible; `false` to reject before materialization or reshuffle.
    /// @invariant Asserts valid identifier bounds and def-set entries (Rule 19).
    /// @see canGrowPrecheckInt, buildSubsetFilterPlanInt, singleThreadCalculationInt
    bool canGrowPrecheckParsedInt(const ParsedChainInt& parsed, const IntDefSetMap& openDefSets) const;

    /// @brief Check pre-growth structural feasibility of a connected chain and
    ///        reject branches guaranteed to fail every descendant anchor completion.
    ///
    /// @details
    /// Parses @p chain with `parseChainInt` and delegates to
    /// `canGrowPrecheckParsedInt`.
    ///
    /// @param chain       Flat integer buffer of the newly connected chain.
    /// @param openDefSets Definition-set map of open arguments remaining in @p chain.
    /// @return `true` when at least one valid descendant or anchor completion
    ///         remains possible; `false` to drop the candidate before reshuffle
    ///         and `growing_list` insertion.
    /// @invariant Asserts valid block encoding and identifier bounds (Rule 19).
    /// @see canGrowPrecheckParsedInt, anchorSlotDomainsInt, tightenAnchorSlotDomainsInt, singleThreadCalculationInt
    bool canGrowPrecheckInt(const IntConjBuf& chain, const IntDefSetMap& openDefSets) const;

    /// @brief Tighten `AnchorSlotDomains::mayStayOpen` before enumeration using
    ///        the map-independent structural rules of `openPremiseArgumentQualifies`.
    ///
    /// @details
    /// Audits each open chain argument's occurrences across blocks: an argument
    /// may stay open only if it appears in exactly one non-head block, strictly
    /// in operator input slot(s) satisfying commutative-anchor restrictions, or
    /// in slot 0 of a non-negatable `in[arg, A]` membership premise whose set
    /// argument `A` is bound (`D-1066`), or in the
    /// element input slot of a unary object-definer relation (`unaryObjectDefinerSlots`)
    /// whose defined object argument is distinct and bound
    /// (`D-1075`). Also rejects when more
    /// than one argument has zero allowed anchor targets.
    ///
    /// @param chain        Encoded candidate chain (pre-anchor).
    /// @param chainDefSets Definition-set map of open arguments in `chain`.
    /// @param domains      Slot domains updated in place with tightened `mayStayOpen`.
    /// @return `true` if valid assignments may exist; `false` if forced-open
    ///         constraints already eliminate all maps.
    bool tightenAnchorSlotDomainsInt(const IntConjBuf& chain,
                                     const IntDefSetMap& chainDefSets,
                                     AnchorSlotDomains& domains) const;

    /// @brief Stream every admissible anchor connection map into callback `fn`
    ///        without materializing an output vector.
    ///
    /// @details
    /// Mirrors `makeAllConnectionMapsInt(..., true, ..., &domains)` order
    /// (subset size `r = numOptional - 1` then `r = numOptional`, lexicographic
    /// member/target progression, last group fastest) while pruning any branch
    /// exceeding `numOpen <= 1` or per-defSet `max_distinct_anchor_values_per_type`.
    ///
    /// @param chainDefSets Definition-set map of the chain to anchor.
    /// @param domains      Precomputed anchor slot domains and `mayStayOpen` flags.
    /// @param fn           Type-erased callback `(ctx, anchorMap, numOpen, openArg)`.
    /// @param ctx          Opaque user pointer forwarded unchanged to `fn`.
    void forEachAnchorMapRaw(
        const IntDefSetMap& chainDefSets,
        const AnchorSlotDomains& domains,
        void (*fn)(void*, const IntConnMap&, int, int16_t), void* ctx) const;

    /// @brief Strongly typed template wrapper around `forEachAnchorMapRaw`.
    ///
    /// @details
    /// Captures any callable `cb(anchorMap, numOpen, openArg)` by address and
    /// forwards invocations through a stateless trampoline into
    /// `forEachAnchorMapRaw`.
    ///
    /// @param chainDefSets Definition-set map of the chain to anchor.
    /// @param domains      Precomputed anchor slot domains and `mayStayOpen` flags.
    /// @param cb           Callable invoked as `cb(const IntConnMap&, int, int16_t)`.
    template <typename Callback>
    void forEachAnchorMapInt(const IntDefSetMap& chainDefSets,
                             const AnchorSlotDomains& domains,
                             Callback&& cb) const {
        using Fn = std::decay_t<Callback>;
        Fn* ptr = &cb;
        forEachAnchorMapRaw(
            chainDefSets, domains,
            [](void* rawCtx, const IntConnMap& m, int numOpen, int16_t openArg) {
                (*static_cast<Fn*>(rawCtx))(m, numOpen, openArg);
            },
            ptr);
    }

    /// @brief Integer-native twin of `qualifiedForEquality`.
    ///
    /// @details
    /// Accepts chains with three non-anchor blocks consisting of two identical
    /// expandable operators producing distinct outputs equated by a concluding `=` atom,
    /// matching anchor agreement rules when an anchor block is present.
    ///
    /// @param chain Decoded implication chain.
    /// @return `true` when `chain` qualifies as an operator-output equality theorem.
    bool qualifiedForEqualityInt(const ParsedChainInt& chain) const;

    /// @brief Integer-native twin of `evaluateOperatorExprs2`.
    ///
    /// @details
    /// Parses `buf` (with optional block negation flags) into a `ParsedChainInt`
    /// and delegates to `evaluateOperatorExprs2Parsed`.
    ///
    /// @param buf            Encoded implication chain buffer.
    /// @param anchorAttached True when `buf` already includes the anchor premise.
    /// @param negated        Optional per-block negation array, or `nullptr`.
    /// @return `true` when operator-flow and end-operator relation rules hold.
    bool evaluateOperatorExprs2Int(const IntConjBuf& buf, bool anchorAttached,
                                   const uint8_t* negated = nullptr) const;

    /// @brief Evaluate operator-flow connectivity and end-operator rules directly
    ///        on an already-parsed `ParsedChainInt`.
    ///
    /// @details
    /// Avoids duplicate `parseChainInt` decoding in callers (such as `exprGood2Int`)
    /// that already hold a `ParsedChainInt`. Enforces producer connectivity
    /// (mod positive `=` when anchored), output arity rules, `qualifiedForEqualityInt`,
    /// at most two end operators, and dual-end relation separation.
    ///
    /// @param chain          Pre-decoded implication chain.
    /// @param anchorAttached True when `chain` already includes the anchor premise.
    /// @return `true` when all operator-flow and end-operator checks pass.
    bool evaluateOperatorExprs2Parsed(const ParsedChainInt& chain, bool anchorAttached) const;

    /// @brief Integer-native twin of `checkProhibitedCombinations`.
    ///
    /// @details
    /// Rejects when any configured entry in `prohibitedCombosInt_` has all of its
    /// member `nameId` values simultaneously present in `buf`.
    ///
    /// @param buf Encoded candidate expression buffer.
    /// @return `true` if no prohibited combination is present; `false` otherwise.
    bool checkProhibitedCombinationsInt(const IntConjBuf& buf) const;

    /// @brief Integer-native twin of `checkMinSizeExpression`.
    ///
    /// @details
    /// Rejects when any non-anchor expression inside `buf` declares a
    /// `min_size_expression` threshold strictly greater than `chainSize`.
    ///
    /// @param buf       Encoded anchor-connected conjecture buffer.
    /// @param chainSize Number of non-anchor blocks (`nse`) in `buf`.
    /// @return `true` if all configured minimum-size requirements are satisfied.
    bool checkMinSizeExpressionInt(const IntConjBuf& buf, int chainSize) const;

    /// @brief Integer-native twin of `passesMaxSizeFinished`.
    ///
    /// @details
    /// Rejects when any block inside `buf` has a positive
    /// `max_size_expression_finished` cap strictly below `leafCount`.
    ///
    /// @param buf       Encoded conjecture buffer.
    /// @param leafCount Number of non-anchor leaves in the finished conjecture.
    /// @return `true` if all finished-size caps are respected.
    bool passesMaxSizeFinishedInt(const IntConjBuf& buf, int leafCount) const;

    /// @brief Integer-native twin of `controlEquality`.
    ///
    /// @details
    /// Enforces ordered arguments on the first equality atom (`args[0] <= args[1]`)
    /// and rejects repeated combinable element (`"(1)"`) arguments within any
    /// checked atom (uncombinable `"(1)"` parameters may repeat; incubator mode
    /// checks `=` only).
    ///
    /// @param buf Encoded conjecture buffer.
    /// @return `true` when equality orientation and combinable element distinctness hold.
    bool controlEqualityInt(const IntConjBuf& buf) const;

    /// @brief Integer-native twin of `passesMaxDistinctAnchorValuesPerType`.
    ///
    /// @details
    /// Counts distinct argument values shared between the anchor atom and
    /// non-anchor atoms per definition-set type and rejects when any configured
    /// `max_distinct_anchor_values_per_type` cap is exceeded.
    ///
    /// @param buf Encoded anchor-connected conjecture buffer.
    /// @return `true` when distinct shared anchor values stay within configured caps.
    bool passesMaxDistinctAnchorValuesPerTypeInt(const IntConjBuf& buf) const;

    /// @brief Integer-native twin of `passesComplexityFinished`.
    ///
    /// @details
    /// Enforces `max_complexity_if_anchor_parameter_connected_finished` per
    /// definition set when both complexity level and non-anchor arity sum exceed
    /// the configured thresholds while an anchor slot of that type is connected.
    ///
    /// @param buf Encoded anchor-connected conjecture buffer.
    /// @return `true` when finished complexity caps are satisfied.
    bool passesComplexityFinishedInt(const IntConjBuf& buf) const;

    /// @brief Integer-native twin of `passesInPremiseFilter`.
    ///
    /// @details
    /// Rejects any anchor-connected conjecture containing a premise `in[a,b]`
    /// where both `a` and `b` appear directly inside the anchor atom.
    ///
    /// @param buf Encoded anchor-connected conjecture buffer.
    /// @return `true` when no premise tests membership between two anchor values.
    bool passesInPremiseFilterInt(const IntConjBuf& buf) const;

    /// @brief Integer-native twin of `checkInputVariablesTheoremOperatorHead`.
    ///
    /// @details
    /// When the conclusion is an operator atom, requires either an earlier
    /// producer of its output variable whose non-anchor entry arguments match
    /// the conclusion's, an anchor constant output in `incubator_mode`, or a
    /// defining-premise round-trip whose sole non-anchor upstream entry input
    /// through at least one defining-premise producer is that output variable.
    ///
    /// @param buf Encoded anchor-connected conjecture buffer.
    /// @return `true` when operator-head producer rules hold (or head is non-operator).
    bool checkInputVariablesTheoremOperatorHeadInt(const IntConjBuf& buf) const;

    /// @brief Integer-native twin of `checkInputVariablesOrder`.
    ///
    /// @details
    /// Enforces canonical left-to-right input variable ordering, per-side input
    /// position consistency, tertiary overlap, only-one-operator mirror relaxation,
    /// non-tautology (`removeOutputs(left) != removeOutputs(right)`), and
    /// single-input unary function uniqueness.
    ///
    /// @param buf Encoded anchor-connected conjecture buffer.
    /// @return `true` when all input-variable ordering and structure rules hold.
    bool checkInputVariablesOrderInt(const IntConjBuf& buf) const;

    /// @brief Integer-native twin of `patternInConjecture` operating directly on
    ///        a `SignedIntConjBuf`, decoding only on guarded fallback matches.
    ///
    /// @details
    /// Evaluates compiled structural matchers across all 10 `CompiledExcludePattern::Kind`
    /// variants directly on decoded integer blocks; for remaining `FallbackRegex`
    /// entries, checks sound necessary preconditions before lazily rendering to text
    /// and invoking `std::regex_search`.
    ///
    /// The atoms of a closure law (`closureLawRelationInt`, after-the-anchor
    /// form, every atom positive) count as one atom of its relation R in two
    /// kinds: a group limit (`MinNameSetCount`) whose group holds R counts R
    /// once, and the restated conclusion of R
    /// (`TailAtomMatchesEarlierPrefixDiffSlot` with `nameId` R) does not refuse
    /// a closure law. The recognizer runs only when one of these two kinds
    /// would refuse the chain. A negated variant is no closure law and is
    /// judged with its full counts. The string twin `patternInConjecture`
    /// applies no closure-law rule: it never sees a closure law.
    ///
    /// @param sbuf Signed integer-encoded conjecture buffer, the anchor block first.
    /// @return `true` if `sbuf` matches any exclusion pattern and should be rejected.
    bool patternInConjectureSignedInt(const SignedIntConjBuf& sbuf) const;

    /// @brief Render `sbuf` into caller-supplied character buffer `outBuf` without
    ///        heap allocation.
    ///
    /// @details
    /// Emits exact nested `(>[...](...)...)` syntax including `!(...)` prefixes
    /// for negated premises/conclusion into `outBuf[0..capacity-1]`.
    ///
    /// @param sbuf     Signed integer-encoded conjecture buffer.
    /// @param outBuf   Destination character array.
    /// @param capacity Byte capacity of `outBuf`.
    /// @return Number of bytes written to `outBuf`.
    int decodeSignedExpr(const SignedIntConjBuf& sbuf, char* outBuf, int capacity) const;

    /// @brief Canonicalize `sbuf` using lexicographic prefix branch-and-bound.
    ///
    /// @details
    /// Searches anchor-pinned premise permutations in exact `std::next_permutation`
    /// lexicographic order with canonical bound/free variable renumbering, pruning
    /// any prefix strictly larger than the best complete string seen so far.
    /// Optionally emits the reshuffled open-argument `IntDefSetMap`, canonical
    /// `IntConjBuf` (only valid when `sbuf` has no negations), and implication count.
    ///
    /// @param sbuf             Signed integer-encoded conjecture buffer.
    /// @param outText          Destination character buffer for canonical text.
    /// @param capacity         Byte capacity of `outText`.
    /// @param outDefSets       Optional output buffer for reshuffled open-arg def sets.
    /// @param outBuf           Optional output buffer for canonical `IntConjBuf`.
    /// @param outOperatorCount Optional output pointer receiving `(>[` layer count.
    /// @return Number of bytes written to `outText`.
    int reshuffleSignedInt(const SignedIntConjBuf& sbuf, char* outText, int capacity,
                           IntDefSetMap* outDefSets = nullptr,
                           IntConjBuf* outBuf = nullptr,
                           int16_t* outOperatorCount = nullptr) const;

    /// @brief Integer-native twin of `createReshuffledMirrored(expr, false)`.
    ///
    /// @details
    /// Swaps the concluding operator with premise(s) producing its output variable
    /// (matching `staysOutputVariable` exclusions), verifies `head` is not
    /// `onlyInHead`, verifies the swapped head premise is not `prohibitedHead`,
    /// verifies all swapped arguments appear elsewhere, rebinds removed
    /// variables in chain order, and canonicalizes via `reshuffleSignedInt`.
    ///
    /// @param sbuf     Signed integer-encoded conjecture buffer.
    /// @param outText  Destination character buffer for canonical mirror text.
    /// @param capacity Byte capacity of `outText`.
    /// @return Number of bytes written to `outText`, or `0` when no mirror exists.
    int createReshuffledMirroredSignedInt(const SignedIntConjBuf& sbuf,
                                         char* outText, int capacity) const;

    /// @brief Integer-native twin of `createReshuffledInjectiveMirrors(expr)`.
    ///
    /// @details
    /// Scans `sbuf` for positive operator premises sharing the concluding
    /// operator's output variable (`P_alt`), identifies every remaining positive
    /// operator premise `P_cand` (not `prohibitedHead`) whose output variable
    /// is a configured input of some `P_alt` and whose arguments all occur in
    /// the remaining atoms (`elsewhere` guard), swaps `P_cand` into the head,
    /// rebinds removed variables in chain order asserting [I-4] closure,
    /// checks `prohibitedPremiseCombosGoodInt`, `requiredPremisesSignedAgreeInt`,
    /// and `patternInConjectureSignedInt`, and canonicalizes via
    /// `reshuffleSignedInt`.
    ///
    /// @param sbuf Signed integer-encoded conjecture buffer.
    /// @return Canonical injective-mirror strings (empty when none qualify).
    /// @see createReshuffledInjectiveMirrors, createReshuffledMirroredSignedInt.
    std::vector<std::string> createReshuffledInjectiveMirrorsSignedInt(const SignedIntConjBuf& sbuf) const;

    /// @brief Filter one anchor-attached positive buffer `outExpr2`, then emit
    ///        positive, negated-premise, and negated-conclusion survivors into
    ///        `result`.
    ///
    /// @details
    /// Runs the integer-native post-anchor filter cascade on `outExpr2`, emits
    /// positive survivors when `passesInPremiseFilterInt` holds, and (when
    /// `checkOperatorHead` is true) generates single-premise and negated-conclusion
    /// `SignedIntConjBuf` variants checked against compiled exclusion patterns.
    ///
    /// The cascade starts with the exact usage count of the positive chain
    /// (`usageCountsHoldInt`, after-the-anchor form): a chain the count let
    /// through before the anchor as a closure law may have received different
    /// operations at the anchor step and is then refused. A chain that passes
    /// the count only as a closure law gets no negated variants: a negated
    /// atom makes a chain no closure law, so its relation's count exceeds the
    /// cap.
    ///
    /// @param outExpr2          Encoded anchor-connected positive conjecture buffer.
    /// @param nse               Number of non-anchor simple expressions (`>= 1`).
    /// @param checkOperatorHead True on `nse >= 2` paths; false on `nse == 1` path.
    /// @param result            Worker bundle receiving text, reshuffled, and mirror rows.
    /// @param existingResults   Optional read-only `resultExprSet` checked after `exprGood` and before reshuffling.
    /// @param existingControl   Optional read-only `controlSet` checked on reshuffled and mirrored spellings.
    void emitAnchorConnectedVariantsInt(const IntConjBuf& outExpr2, int nse,
                                        bool checkOperatorHead,
                                        WorkerResult& result,
                                        const std::unordered_set<std::string>* existingResults = nullptr,
                                        const std::unordered_set<std::string>* existingControl = nullptr) const;

    /// @brief Combine resident working set and private commit into the
    ///        conjecturer's process-memory reading.
    ///
    /// @details
    /// Returns the larger of @p workingSetBytes and @p privateBytes so both
    /// mapped RAM residency and paged-out Windows commit charge are counted
    /// against `GL_RAM_LIMIT_BYTES` before heavy pagefile thrashing begins.
    ///
    /// @param workingSetBytes Current resident working set in bytes (>= 0).
    /// @param privateBytes    Current private commit charge in bytes (>= 0).
    /// @return Effective process memory footprint in bytes.
    /// @invariant Asserts non-negative inputs (Rule 19).
    static int64_t processMemoryBytes(int64_t workingSetBytes, int64_t privateBytes);

    /// @brief Test whether process memory counters stay within @p limitBytes.
    ///
    /// @details
    /// Computes @p usedBytesOut via `processMemoryBytes` and returns `true`
    /// if and only if `usedBytesOut <= limitBytes`.
    ///
    /// @param workingSetBytes Current resident working set in bytes (>= 0).
    /// @param privateBytes    Current private commit charge in bytes (>= 0).
    /// @param limitBytes      Hard ceiling in bytes (> 0).
    /// @param usedBytesOut    Receives `processMemoryBytes(workingSetBytes, privateBytes)`.
    /// @return `true` when within the configured limit; `false` on breach.
    /// @invariant Asserts `limitBytes > 0` and non-negative counters (Rule 19).
    static bool memoryWithinLimit(int64_t workingSetBytes, int64_t privateBytes,
                                  int64_t limitBytes, int64_t& usedBytesOut);

    /// @brief Compute the exclusive upper bound for one chunk of a main-loop
    ///        worker wave.
    ///
    /// @details
    /// Bounds `[chunkStart, chunkEnd)` to at most @p chunkSize elements while
    /// never advancing past @p waveEnd. Uses `chunkStart + std::min(waveEnd -
    /// chunkStart, chunkSize)` so large @p chunkSize values cannot overflow
    /// signed 32-bit addition.
    ///
    /// @param chunkStart Inclusive start index (`0 <= chunkStart < waveEnd`).
    /// @param waveEnd    Exclusive wave end index (`> chunkStart`).
    /// @param chunkSize  Positive maximum chunk size (`> 0`).
    /// @return Exclusive chunk end index `std::min(chunkStart + chunkSize, waveEnd)`.
    /// @invariant Asserts valid non-empty range and positive @p chunkSize.
    static int waveChunkEnd(int chunkStart, int waveEnd, int chunkSize);

    /// @brief Read live process memory counters and compare against
    ///        `memoryLimitBytes_`.
    ///
    /// @details
    /// Queries `gl::memory_census::readProcess()` once, populates all three
    /// byte outputs, and evaluates `memoryWithinLimit`.
    ///
    /// @param usedBytesOut       Receives `std::max(workingSet, private)`.
    /// @param workingSetBytesOut Receives current resident working set in bytes.
    /// @param privateBytesOut    Receives current private commit in bytes.
    /// @return `true` when `usedBytesOut <= memoryLimitBytes_`; `false` on breach.
    /// @invariant Pure read; asserts valid operating-system counter query inside `readProcess()`.
    bool checkMemoryWithinLimit(int64_t& usedBytesOut,
                                int64_t& workingSetBytesOut,
                                int64_t& privateBytesOut) const;

    /// @brief Enforce `memoryLimitBytes_` at conjecturer dispatch, worker, and
    ///        stage seams.
    ///
    /// @details
    /// Validates @p stage via `assert`, then calls `checkMemoryWithinLimit` and
    /// returns at once when within budget. On breach, acquires a local mutex,
    /// prints a `[RAM-EXHAUSTED]` diagnostic line naming the stage, anchor, byte
    /// ceiling, counters, `nse`, growing count, result count, and active
    /// expression to `std::cerr`, and fails fast with `assert` and `std::abort`
    /// (Rule 19).
    ///
    /// @param stage        Non-empty stage label (e.g. `"main_loop"`, `"worker_dispatch"`).
    /// @param nse          Current simple-expression count (or `0` outside waves).
    /// @param growingCount Current growing-candidate count (`growingEntries.size()`
    ///                     at outer seams, `result.growing_list.size()` inside
    ///                     `worker_emit`, or `0` where unavailable).
    /// @param resultCount  Current result conjecture count.
    /// @param exprName     Active seed expression name (empty outside seed waves).
    /// @return None; aborts the process on memory exhaustion.
    /// @invariant Asserts @p stage is non-null and non-empty (Rule 19).
    void enforceMemoryLimit(const char* stage, int nse, std::size_t growingCount,
                            std::size_t resultCount, const std::string& exprName) const;
};

/// @brief Stream every non-anchor connection map between `argsMap1` and
///        `argsMap2` into callback `cb(const IntConnMap&)`.
///
/// @details
/// Matches the exact grouping, sorting, block lookup from `flatMappings_`,
/// Cartesian product order, and identity fill of
/// `makeAllConnectionMapsInt(..., withAnchor=false, ...)` without
/// allocating a `std::vector<IntConnMap>` or per-block `std::vector`s.
///
/// @tparam Cb       Callable accepting `const IntConnMap&`.
/// @param argsMap1  Def-set map of the first input.
/// @param argsMap2  Def-set map of the second input.
/// @param cb        Per-map visitor callback.
/// @pre `!flatMappings_.empty()`.
template <typename Cb>
void Conjecturer::forEachConnectionMapInt(
    const IntDefSetMap& argsMap1, const IntDefSetMap& argsMap2, Cb&& cb) const
{
    assert(!flatMappings_.empty() && "forEachConnectionMapInt: flatMappings_ must be initialized");

    int16_t shiftNum = 0;
    for (int i = 0; i < argsMap2.count; ++i)
        if (argsMap2.argId[i] > shiftNum) shiftNum = argsMap2.argId[i];

    struct Group {
        int16_t defSetId;
        int16_t args[MAX_PER_GROUP];
        int16_t count;
    };
    Group srcGroups[MAX_DEFSET_GROUPS];
    int numSrcGroups = 0;
    Group dstGroups[MAX_DEFSET_GROUPS];
    int numDstGroups = 0;

    auto findOrAddGroup = [](Group* groups, int& numGroups, int16_t dsId) -> int {
        for (int i = 0; i < numGroups; ++i)
            if (groups[i].defSetId == dsId) return i;
        int idx = numGroups++;
        assert(idx < MAX_DEFSET_GROUPS);
        groups[idx].defSetId = dsId;
        groups[idx].count = 0;
        return idx;
    };

    for (int i = 0; i < argsMap1.count; ++i) {
        if (!argsMap1.combinable[i]) continue;
        int gi = findOrAddGroup(srcGroups, numSrcGroups, argsMap1.defSetId[i]);
        assert(srcGroups[gi].count < MAX_PER_GROUP && "forEachConnectionMapInt: srcGroup exceeds MAX_PER_GROUP");
        srcGroups[gi].args[srcGroups[gi].count++] = argsMap1.argId[i];
    }
    for (int i = 0; i < argsMap2.count; ++i) {
        if (!argsMap2.combinable[i]) continue;
        int gi = findOrAddGroup(dstGroups, numDstGroups, argsMap2.defSetId[i]);
        assert(dstGroups[gi].count < MAX_PER_GROUP && "forEachConnectionMapInt: dstGroup exceeds MAX_PER_GROUP");
        dstGroups[gi].args[dstGroups[gi].count++] = argsMap2.argId[i];
    }

    auto sortGroup = [this](Group& g) {
        for (int i = 1; i < g.count; ++i) {
            int16_t key = g.args[i];
            assert(key >= 0 && key < 256 && "forEachConnectionMapInt: key out of decRank_ range");
            int j = i - 1;
            while (j >= 0 && (assert(g.args[j] >= 0 && g.args[j] < 256), decRank_[key] < decRank_[g.args[j]])) {
                g.args[j + 1] = g.args[j];
                j--;
            }
            g.args[j + 1] = key;
        }
    };
    for (int i = 0; i < numSrcGroups; ++i) sortGroup(srcGroups[i]);
    for (int i = 0; i < numDstGroups; ++i) sortGroup(dstGroups[i]);

    auto sortGroups = [this](Group* groups, int count) {
        for (int i = 1; i < count; ++i) {
            Group key = groups[i];
            const int16_t keyRank = defSetLexRank_[key.defSetId];
            int j = i - 1;
            while (j >= 0 && defSetLexRank_[groups[j].defSetId] > keyRank) {
                groups[j + 1] = groups[j]; j--;
            }
            groups[j + 1] = key;
        }
    };
    sortGroups(srcGroups, numSrcGroups);
    sortGroups(dstGroups, numDstGroups);

    // Precompute base identity map once (identical to trailing identity fill + single-entry identity blocks).
    IntConnMap baseMap;
    std::memset(baseMap.map, 0, sizeof(baseMap.map));
    baseMap.maxArg = 0;
    for (int i = 0; i < argsMap1.count; ++i) {
        const int16_t shifted = (int16_t)(argsMap1.argId[i] + shiftNum);
        assert(shifted > 0 && shifted < MAX_CONJ_ARGS * 2 && "forEachConnectionMapInt: shifted arg out of range");
        baseMap.map[shifted] = shifted;
        if (shifted > baseMap.maxArg) baseMap.maxArg = shifted;
    }
    for (int i = 0; i < argsMap2.count; ++i) {
        const int16_t a = argsMap2.argId[i];
        assert(a > 0 && a < MAX_CONJ_ARGS * 2 && "forEachConnectionMapInt: dst arg out of range");
        if (baseMap.map[a] == 0) {
            baseMap.map[a] = a;
            if (a > baseMap.maxArg) baseMap.maxArg = a;
        }
    }

    struct ActiveBlock {
        const FlatMappingBlock* fmb;
        int16_t allArgs[MAX_PER_GROUP * 2];
        int totalSize;
    };
    ActiveBlock activeBlocks[MAX_DEFSET_GROUPS];
    int numActive = 0;
    const int stride = flatMappingMaxN_ + 1;

    for (int s = 0; s < numSrcGroups; ++s) {
        const int16_t dsId = srcGroups[s].defSetId;
        int dstIdx = -1;
        for (int d = 0; d < numDstGroups; ++d)
            if (dstGroups[d].defSetId == dsId) { dstIdx = d; break; }
        if (dstIdx < 0) continue;

        const auto& sg = srcGroups[s];
        const auto& dg = dstGroups[dstIdx];
        const int totalSize = dg.count + sg.count;
        if (totalSize > flatMappingMaxN_ || dg.count > flatMappingMaxN_ || sg.count > flatMappingMaxN_)
            continue;
        const int bIdx = flatMappingLookup_[(size_t)((totalSize * stride + dg.count) * stride + sg.count)];
        if (bIdx < 0) continue;
        const FlatMappingBlock* fmb = &flatMappings_[bIdx];
        if (fmb->numMappings <= 0) return;

        assert(numActive < MAX_DEFSET_GROUPS && "forEachConnectionMapInt: activeBlocks overflow");
        ActiveBlock& ab = activeBlocks[numActive++];
        ab.fmb = fmb;
        ab.totalSize = totalSize;
        for (int i = 0; i < dg.count; ++i) ab.allArgs[i] = dg.args[i];
        for (int i = 0; i < sg.count; ++i) ab.allArgs[dg.count + i] = (int16_t)(sg.args[i] + shiftNum);
    }

    if (numActive == 0) {
        cb(baseMap);
        return;
    }

    int indices[MAX_DEFSET_GROUPS] = {};
    while (true) {
        IntConnMap m = baseMap;
        for (int b = 0; b < numActive; ++b) {
            const ActiveBlock& ab = activeBlocks[b];
            const int8_t* row = ab.fmb->data.data() + (size_t)indices[b] * (size_t)ab.totalSize;
            for (int i = 0; i < ab.totalSize; ++i) {
                const int16_t fromArg = ab.allArgs[i];
                const int16_t toArg = ab.allArgs[row[i]];
                m.map[fromArg] = toArg;
                if (fromArg > m.maxArg) m.maxArg = fromArg;
            }
        }
        cb(m);

        int carry = numActive - 1;
        while (carry >= 0) {
            indices[carry]++;
            if (indices[carry] < activeBlocks[carry].fmb->numMappings) break;
            indices[carry] = 0;
            carry--;
        }
        if (carry < 0) break;
    }
}

} // namespace conj
