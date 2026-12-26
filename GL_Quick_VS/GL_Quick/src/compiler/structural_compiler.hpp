/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "compiled_definition_registry.hpp"

namespace gl {
namespace tests { struct StructuralCompilerFixture; }
class CompiledDefinitionRegistry;
class CompilationReuse;
class DefinitionExpansion;
class OrRuleCompiler;
class ExistenceRuleCompiler;
class SupportingRuleCompiler;
class IntegrationRuleCompiler;

/// @brief Compile source structure and prepare definition metadata.
/// @details Composes through definition interfaces without retaining a prover.
class StructuralCompiler {
friend struct tests::StructuralCompilerFixture;
public:
/// @brief Bind the cooperating compilation components.
/// @details Construction stores references only; all bound objects outlive this component.
/// @param definitions Borrowed definitions component.
/// @param compilationReuse Borrowed compilationReuse component.
/// @param definitionExpansion Borrowed definitionExpansion component.
/// @param orRuleCompiler Borrowed orRuleCompiler component.
/// @param existenceRuleCompiler Borrowed existenceRuleCompiler component.
/// @param supportingRuleCompiler Borrowed supportingRuleCompiler component.
/// @param integrationRuleCompiler Borrowed integrationRuleCompiler component (the integration hooks).
/// @return Constructed compilation component.
StructuralCompiler(CompiledDefinitionRegistry& definitions, CompilationReuse& compilationReuse, DefinitionExpansion& definitionExpansion, OrRuleCompiler& orRuleCompiler, ExistenceRuleCompiler& existenceRuleCompiler, SupportingRuleCompiler& supportingRuleCompiler, IntegrationRuleCompiler& integrationRuleCompiler);
/// @brief Compile one source expression to its retained compact definition.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param inputExpression Source expression to compile.
/// @return The result of the documented operation.
std::string compileExpression(const std::string& inputExpression);
/// @brief Compile configured definitions and derive their type metadata.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @return None.
void compileCoreExpressionMap();
/// @brief Compile a mail-bound implication into its compact named
        /// form `(implication<N>[args])`.
        ///
        /// @details
        /// Wrapper invoked at every site where a proved or internal
        /// implication is broadcast on the mail "implications" channel.
        /// It normalises the implication's free arguments and delegates to
        /// the existing `compileExpression` implication branch
        /// (the `(>` branch — the only branch reached for a top-level
        /// non-negated implication), returning the compact instance.
        ///
        /// Free arguments arrive in `u_`-prefixed template form for
        /// internal implications; a fully-bound proved theorem carries no
        /// `u_` at all (every variable is bound — see
        /// [D-75](../../docs/agentic_swdd/40_decisions.md)). `stripUPrefixAST` removes a
        /// leading `u_` from every argument token at every nesting level,
        /// yielding a uniform bare-argument `(>[]()())` string before
        /// compilation. A fully-bound theorem then has zero free arguments
        /// and compiles to `(implication<N>[])`; an implication with
        /// genuinely-free arguments compiles to `(implication<N>[args])`.
        ///
        /// Preparatory for ASIC 0.1: the returned compact form is
        /// additionally deposited as a mail expression; it has no effect on
        /// which theorems prove.
        ///
        /// No defensive fallback (CLAUDE.md Rule 19): an implication that
        /// reached the mail channel and fails to compile to a simple
        /// `(implication<N>[...])` is a bug and asserts at its origin — it
        /// never returns an empty / sentinel string the caller would have
        /// to test-and-skip.
        ///
        /// @param implication Canonical MPL implication string — the
        ///        original expanded `(>[]()())` as it enters the mail
        ///        channel (the 5th element of a `mailOut.implications`
        ///        tuple).
        /// @return The compact `(implication<N>[args])` form;
        ///         `(implication<N>[])` for a fully-bound theorem.
        /// @invariant The result is non-empty, satisfies
        ///            `ce::expressionIsSimple`, and its core name begins
        ///            with `"implication"`.
        /// @see stripUPrefixAST, compileExpression,
        ///      excludeRepetitions
std::string compileImplicationToCompact(const std::string& implication);

/// @brief The largest number of row combinations one table join may walk.
static constexpr std::size_t kMaxTableJoinCombinations = 4096;

/// @brief Compute and compile the joined table of one group key.
///
/// @details
/// The key (`CompiledDefinitionRegistry::tableJoin`) names the group's
/// tables with numbered arguments and the numbers that are anchor
/// arguments. Every table's rows are read from its compiled `or` entity as
/// lists of equalities between argument numbers. Every combination of one
/// row per table is walked: a union-find over the argument numbers joins the
/// two sides of every equality of the chosen rows. A combination that puts
/// two anchor arguments into one class is dropped. A surviving combination
/// becomes one row of the joined table: every argument that is not its
/// class's representative equals the representative (the class's anchor
/// argument when it has one, else its smallest number). Equal rows are
/// merged. A dropped combination whose classes already make every equality
/// of some kept row true needs nothing: the joined table holds in it. Any
/// other dropped combination names its joined anchor pairs as needed: it is
/// impossible exactly where those two arguments are different.
///
/// The joined table is compiled as the negated conjunction of its negated
/// rows over the placeholders `tj1`, `tj2`, ...
/// (`compileNegatedConjunction`), which mints or reuses its `or` and its row
/// conjunctions. The answer is "no join" (an entry with an empty compact)
/// when the combinations exceed `kMaxTableJoinCombinations`, when no
/// combination was dropped, when fewer than two or more than
/// `ExecutionParameters::kMaxReducedOrLeaves` rows remain, or when a row
/// holds no equality (D-807).
///
/// @param key The group key.
/// @return The registry entry for the key.
/// @invariant Single-threaded seam only; every table of the key is a
///            compiled finite table (asserted).
/// @see compileRequestedTableJoins,
///      CompiledDefinitionRegistry::isFiniteTable.
CompiledDefinitionRegistry::TableJoinEntry buildTableJoin(const std::string& key);

/// @brief Compile the joined table of every group key requested in the
///        completed burst.
///
/// @details
/// Takes the waiting keys in text order
/// (`CompiledDefinitionRegistry::takeTableJoinRequests`) and stores, for
/// every key without an entry, the entry `buildTableJoin` computes. The
/// reduced OR operators of a new joined table follow at the barrier's
/// `OrRuleCompiler::preMintReducedOrs` call (D-807).
///
/// @return The number of keys that received an entry.
/// @invariant Single-threaded seam only (I-137): called by the barrier after
///            every worker has joined.
/// @see buildTableJoin, CompiledDefinitionRegistry::requestTableJoin.
int compileRequestedTableJoins();
/// @brief Perform precompileStructuralOperators using the registered definitions.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param theorem Input to this compilation operation.
/// @return None.
void precompileStructuralOperators(std::string& theorem);
/// @brief Prepare the supporting rule families of every compiled entity
///        that does not carry them yet.
///
/// @details
/// Runs the contraposition-family pass and then the disintegration-package
/// pass of the bound `SupportingRuleCompiler` — the two passes that end
/// every `precompileStructuralOperators` call. Both passes skip an entity
/// that is already prepared, so a call after a compile prepares only what
/// that compile minted. `compileConjecture` runs it again after compiling
/// a compound chain element. Runs only on the single-threaded compile
/// seams, because preparing mints auxiliary registry entries.
///
/// @return None.
/// @invariant Afterwards every `and` and `implication` entity that is not a
///            contraposition auxiliary has `contrapositionPrepared`, and
///            every existence entity has `shotsPrepared`.
/// @see precompileStructuralOperators,
///      SupportingRuleCompiler::compileContrapositionFamilies,
///      SupportingRuleCompiler::compileDisintegrationPackages.
void compileSupportingFamilies();
/// @brief Compile a conjecture whole: every premise and the head of its
///        implication chain becomes a simple, possibly negated, atom.
///
/// @details
/// The grid builder takes compiled conjectures only (maintainer,
/// 2026-11-03: "conjs must be compiled before they r given to grid
/// builder"). A generated conjecture is a chain of atoms already; a supplied
/// one may take any form past its anchor. `precompileStructuralOperators`
/// first compiles every `!(&...)` (into `or<N>`) and `!(>...)` (into
/// `existence<N>`; a negated implication that binds no variable states the
/// conjunction of its premise and its negated conclusion and compiles into
/// `and<N>`) anywhere in the text. Then every chain element that is
/// still compound — a conjunction `(&...)` as a premise or as the head, an
/// implication `(>...)` as a premise — compiles through `compileExpression`
/// into its compact (`and<N>`, `implication<N>`, or the public predicate
/// with that body, D-349), with the entity's integration rules; the
/// supporting compilers then prepare the new entities. The chain is rebuilt
/// with every variable bound at its first premise
/// (`ImplicationBuilder::reconstructImplicationFullBind`), the spelling
/// `ProofGridBuilder::canonicalConjecture` registers. A conjecture whose chain
/// was simple already keeps its own text.
///
/// @param conjecture The conjecture text; replaced by its compiled form.
/// @return None.
/// @invariant Every chain element of the result is simple
///            (`ce::expressionIsSimple`); an element that does not compile to
///            a simple atom asserts.
/// @see precompileStructuralOperators, compileExpression,
///      ProofGridBuilder::prepareBatch, ProofGridBuilder::canonicalConjecture.
void compileConjecture(std::string& conjecture);

/// @brief Resolve a single-witness existence head against already-compiled existence definitions for counterexample checking.
///
/// @details
/// Performs a strictly read-only lookup for conjectures whose conclusion is
/// a single-witness negated implication `!(>[w](left)!(right))` with simple
/// atomic sides. Encodes both sides identically to `compileExpression`'s
/// existence branch (marking free variables unchangeable via `root->arguments`
/// and using a collision-free local `comp_<k>` witness name) and queries
/// `CompilationReuse::tryLookupRepetition` under `"existence"`. On hit, rebuilds
/// the implication chain with the resolved `(existence<N>[args])` compact as
/// the conclusion; on miss or non-matching shape, returns `@p conjecture`
/// unchanged without minting any registry name or incrementing any counter.
///
/// @param conjecture Raw candidate conjecture text.
/// @return Rewritten conjecture with compact existence head on hit, or
///         `@p conjecture` unchanged on miss.
/// @invariant Strictly `const`; mutates no definition registry, reuse map, or counter.
/// @see CompilationReuse::tryLookupRepetition, compileConjecture.
std::string tryResolveExistenceHeadForCe(const std::string& conjecture) const;
/// @brief Compile the head of a loaded theorem to the compact its proving
///        batch installed.
///
/// @details
/// A theorem file stores a theorem in base form: every compiled compact
/// expanded (`DefinitionExpansion::expandToBaseForm`). The batch that proved a
/// theorem compiled its conjecture whole (`compileConjecture`), an AND
/// conclusion to one `and<N>` compact, so its rule has that compact as its
/// head. A batch that loads the theorem compiles the head back to it here:
/// a positive conjunction `(&...)` goes through `compileExpression`, the
/// conjecture path's compile entry, whose repetition map returns the existing
/// compact for the same body (`and<N>`, or the public predicate with that
/// body; I-323, I-226); the supporting compilers then prepare an entity the
/// compile minted, as `compileConjecture` does. A negated implication
/// `!(>...)`, an existence not yet compiled, goes through `compileExpression`
/// to its `existence<N>`. Every other head is returned as it is. Runs only on
/// the single-threaded load seams, because compiling mints registry entries
/// (D-905).
///
/// @param head The head of a loaded theorem's implication chain
///        (`ce::disintegrateImplication`).
/// @return The compiled head: `existence<N>` for an `!(>` head, the and
///         compact for a `(&` head, otherwise @p head.
/// @invariant A conjunction head compiles to a simple atom of an `and`
///            entity (asserted).
/// @see compileLoadedTheorem, compileConjecture,
///      BlockMailProcessor::broadcastTheorems.
std::string compileTheoremHead(const std::string& head);
/// @brief Compile a theorem read from a theorem file for loading: its
///        structural operators, then its head.
///
/// @details
/// The one compile of every theorem-load path (I-1): the proved theorems of
/// the precursor batches and the external theorems, before they are installed
/// (`Prover::analyzeExpressions`, `BlockMailProcessor::broadcastTheorems`), as
/// rules of the conjecture filter's check blocks (`Prover::runCeFilterOnly`)
/// and in the compression pools (`Prover::analyzeExpressions`,
/// `run_modes::fullRun`). `precompileStructuralOperators` first compiles every
/// `!(&...)` and `!(>...)`; then `compileTheoremHead` compiles the head, an
/// AND conclusion to the `and<N>` compact its proving batch used. A theorem
/// whose head changes is rebuilt with every variable bound at its first
/// premise (`ImplicationBuilder::reconstructImplication`), the form
/// `broadcastTheorems` rebuilds, so every load path holds one text per
/// theorem: the theorem store matches the compression pool's text against the
/// broadcast's original. A theorem whose head stays keeps the text
/// `precompileStructuralOperators` gave. Premises are not compiled here.
///
/// @param theorem The theorem text in base form; replaced by its loaded form.
/// @return None.
/// @invariant Idempotent: a second call leaves the text as it is.
/// @see compileTheoremHead, precompileStructuralOperators.
void compileLoadedTheorem(std::string& theorem);
/// @brief Compile, once, the extensionality entity of a non-digit
        ///        definition set.
        ///
        /// @details
        /// Finds the membership operator (`in`, `in2`, `in3`) whose last slot
        /// carries @p label — asserts when none does (no extensionality for
        /// that type). Compiles its subset implication
        /// `(>[x..](m[x..,A])(m[x..,B]))` through the ordinary compact compiler
        /// (`compileImplicationToCompact`; an existing compact with the same
        /// body is reused, e.g. `implication37` for sets in FTA), with
        /// non-numeric names so no bound variable meets a free one. The compact
        /// instance's argument order fixes which formal is `A`. Runs only on
        /// the single-threaded registration seams, because compiling mints
        /// registry entries.
        ///
        /// @param label A definition set other than `(1)`.
        /// @invariant At most one entity per label.
        /// @see typedEqualityEntity, ensureTypedEqualityEntityForTheorem.
/// @return None.
void ensureTypedEqualityEntity(StrSpan label);

/// @brief Verify that compiled implication heads resolve to registered definitions.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @return None.
void checkCompiledCoreExpressionMap();

/// @brief Compile a negated conjunction `!(&L R)` as the or of its negated conjuncts, with the or's K-rule compacts.
///
/// @details
/// `!(&L R)` states that not every conjunct holds, so it is the disjunction
/// of the conjuncts' negations. The conjuncts are collected left to right:
/// a positive `&` child splits into its own conjuncts (associativity, so
/// right- and left-nested chains give the same list), any other child, a
/// negated conjunction `!(&A B)` included, is one conjunct
/// (`DefinitionExpansion::collectConjuncts`). Each conjunct is negated with
/// double-negation cancellation (`DefinitionExpansion::negate`), so every
/// disjunct keeps its true polarity (I-175): `!(&!(&A B)!d)` is
/// `(A and B) or d`. Each disjunct is compiled, every argument marked
/// bound, and the or registered: under the public name when the negated
/// conjunction is the whole body of a simple predicate, else as a numbered
/// `or<N>`, an existing or with the same body reused (I-323). The or's
/// K-rule compacts are compiled at once, the or mint hook (D-309,
/// idempotent on a reuse); the subset-exclusion family follows at the
/// `preMintReducedOrs` seam. This is the one compile of a negated
/// conjunction: a definition body, a grouped part of a body and a
/// non-simple expression (a raw structural or of theorems.txt) all come
/// here.
///
/// @param negatedConjunction The expression `!(&L R)`.
/// @param publicExpression The simple predicate instance whose whole body
///        this is, such as `(andGate[i0,i1,a,b,c])`; empty for a numbered or.
/// @return The or's compact: the public expression itself, or `(or<N>[args])`.
/// @invariant At least two disjuncts; a public registration keeps the
///            public expression (asserted).
/// @see compileExpression, OrRuleCompiler::compileOrKRules,
///      DefinitionExpansion::collectConjuncts
std::string compileNegatedConjunction(const std::string& negatedConjunction, const std::string& publicExpression);

private:
/// @brief Configure every compiled compact that has no configuration yet.
///
/// @details
/// A compact's configuration carries its arity, its signature (also as its
/// definition) and a definition set on every slot. The definition sets come
/// from the typing rule of `=` (I-267) through the routine the prover types
/// with (`ScopeTypeResolver::typeLeafInto`): the compact's elements are typed
/// together, a configured name fixes its arguments by its slots, `=` only
/// joins its two arguments, and a compact without a configuration is typed
/// through its own elements. Each formal takes its group's label, or `=`'s
/// starting label `(1)` when nothing fixes the group
/// (`ScopeTypeResolver::resolvedLabel`).
///
/// Every new configuration is computed from the configurations present when
/// the step starts, and all are added at the end: no compact configured in
/// this step types another one through its slots, so the result does not
/// depend on the order of the compacts.
///
/// A compact with a formal the typing leaves unfixed (only `=` reaches it) is
/// marked `typedThroughElements`. Its configured `(1)` slot for that formal
/// stays the typing of the compact alone, which the readers of a single
/// compact use; wherever it is typed together with other leaves it is typed
/// through its elements (`ScopeTypeResolver::typesThroughElements`), because
/// compilation reuse hands it to arguments of any type. A formal something
/// fixes types the same through its slot and through the elements.
///
/// @return None.
/// @invariant I-267. Every formal of a compact occurs in its elements
///            (asserted).
/// @see ScopeTypeResolver::typeLeafInto, ScopeTypeResolver::resolvedLabel,
///      ScopeTypeResolver::typesThroughElements.
void extendCoreExpressionMap();
CompiledDefinitionRegistry& definitions;
CompilationReuse& compilationReuse;
DefinitionExpansion& definitionExpansion;
OrRuleCompiler& orRuleCompiler;
ExistenceRuleCompiler& existenceRuleCompiler;
SupportingRuleCompiler& supportingRuleCompiler;
IntegrationRuleCompiler& integrationRuleCompiler;
};
} // namespace gl
