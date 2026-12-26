/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschraenkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "prover.hpp"
#include <filesystem>
#include <string>
#include <vector>
#include <set>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <limits>

namespace gl {

    /// @brief The approved theorem-count threshold for intermittent compression.
    /// @details The first threshold is max(2 * received, minimum). Doubling
    /// updates keep the threshold when fewer than three quarters survive and
    /// otherwise double it; additive updates advance from the surviving count
    /// by max(minimum, received / 2) so theorem compression runs more often
    /// than the doubling Pass-2 conjecture filter schedule.
    class CompressionThreshold {
    public:
        /// @brief Initialize a batch's compression threshold.
        /// @details Counts received input rows; the minimum is a positive config value.
        /// @param received Number of earlier-batch and external input theorems.
        /// @param minimum Configured compression_min_threshold.
        /// @return Initialized threshold policy.
        CompressionThreshold(size_t received, int minimum) {
            assert(minimum > 0 && "compression_min_threshold must be positive");
            assert(received <= std::numeric_limits<size_t>::max() / 2
                && "received theorem count overflows the compression threshold");
            const size_t minValue = static_cast<size_t>(minimum);
            threshold_ = std::max(2 * received, minValue);
            step_ = std::max(minValue, received / 2);
        }
        /// @brief Read the current threshold.
        /// @details The value changes only after a scheduled compression.
        /// @return Current positive theorem-count threshold.
        size_t value() const { return threshold_; }
        /// @brief Read the additive growth step between theorem compressions.
        /// @details Equals max(compression_min_threshold, received / 2).
        /// @return Positive theorem-count increment added to surviving theorems.
        size_t step() const { return step_; }
        /// @brief Decide whether the current eligible pool requires compression.
        /// @details Pool size is the last kept set plus newly proved eligible inputs.
        /// @param pool Number of currently eligible inputs.
        /// @return True when the pool reaches or exceeds the threshold.
        bool ready(size_t pool) const { return pool >= threshold_; }
        /// @brief Update the threshold after a scheduled compression.
        /// @details The integer comparison implements strict survivor < 0.75*T
        /// without multiplication overflow or floating-point rounding.
        /// @param pool Input size of a compression triggered by this threshold.
        /// @param kept Number of surviving inputs, no larger than the input pool.
        /// @return Nothing.
        void record(size_t pool, size_t kept) {
            assert(pool >= threshold_ && kept <= pool
                && "compression threshold update requires a due pool and valid survivors");
            if (kept < threshold_ - threshold_ / 4) return;
            assert(threshold_ <= std::numeric_limits<size_t>::max() / 2
                && "compression threshold doubling overflows");
            threshold_ *= 2;
        }
        /// @brief Advance the threshold additively from the surviving theorem count.
        /// @details Sets the next threshold to kept + step() so theorem compression
        /// fires after a bounded number of net new theorems instead of waiting for
        /// a doubled threshold.
        /// @param pool Input size of a compression triggered by this threshold.
        /// @param kept Number of surviving inputs, no larger than the input pool.
        /// @return Nothing.
        void recordAdditive(size_t pool, size_t kept) {
            assert(pool >= threshold_ && kept <= pool
                && "additive compression threshold update requires a due pool and valid survivors");
            assert(kept <= std::numeric_limits<size_t>::max() - step_
                && "additive compression threshold update overflows");
            threshold_ = kept + step_;
        }
    private:
        size_t threshold_ = 0;
        size_t step_ = 0;
    };

    /// @brief Per-LB proof graph extracted from the prover's hash bursts —
    /// the input to the compressor's redundancy elimination pass.
    ///
    /// @details
    /// One `CompressorNode` per LB the compressor wants to consider. After
    /// the prover finishes, each LB's `exprOriginMap` is walked into a
    /// `(expression → list of alternative dependency-lists)` shape; that
    /// shape lives in `graph`. Premises are the expressions loaded as
    /// fuel (always alive), `head` is the proof goal of this LB, and
    /// `originalTheorem` carries the raw MPL text of the theorem the LB
    /// proves.
    ///
    /// The compressor's redundancy pass uses `isDerivable` to test, for
    /// each candidate "dead" theorem set, whether `head` is still
    /// reachable from the surviving theorems + premises through the graph.
    /// Theorems that can be killed without breaking any head's
    /// derivability are dropped; survivors form the output set.
    ///
    /// @see [`Compressor`](#compressor) — owns a `std::vector<CompressorNode>`.
    /// @see CompressorReachability::isDerivable — derivability oracle.
    struct CompressorNode {
        // expression -> list of alternative dep lists
        std::map<ExpressionWithValidity,
                 std::vector<std::vector<ExpressionWithValidity>>> graph;
        std::set<ExpressionWithValidity> premises;
        ExpressionWithValidity head;
        std::string originalTheorem;
        // Expressions that settle the node like its head when reached
        // (`nodeSettlers`): a disjunct of an or head, the negation of a premise.
        std::vector<ExpressionWithValidity> settlers;
    };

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
        const std::string& statement);

    /// @brief One exclusion step of an or theorem, as a premise list and a
    /// head (`orExclusionSteps`).
    struct ExclusionStep {
        std::vector<std::string> premises;
        std::string head;
    };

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
        const std::vector<std::string>& premises, const std::string& head);

    /// @brief One cover of an exclusion-step node (`orCoverNodes`): the or
    /// fact a case split can open on, and the node restricted to what that
    /// split gives.
    struct OrCover {
        std::string orFact;
        CompressorNode node;
    };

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
        const CompressorNode& stepNode, const std::string& disjunct);

    /// @brief The expressions that settle a theorem's compressor node besides
    /// its head.
    ///
    /// @details Two kinds, both at `main`
    /// (D-711):
    /// the disjuncts of an or head, and the negation of every premise
    /// (double negation cancelled). A node that reaches a disjunct of its or
    /// head from its premises shows a satisfied or: wherever the theorem's
    /// premises hold, the surviving theorems give that disjunct by firing,
    /// and an or with a disjunct that holds opens no case split, is not
    /// parked, and its exclusion steps conclude only what is known or sit in
    /// a contradictory scope (D-438). A node that reaches the negation of one
    /// of its premises shows that the premises never hold together where the
    /// surviving theorems fire: the theorem is never needed, the
    /// contradiction closes that scope.
    /// @param definitions The batch's compiled definitions (read only).
    /// @param premises The theorem's premise chain, anchor included.
    /// @param head The theorem's head.
    /// @return The settling expressions: the or head's disjuncts first, then
    ///         the negated premises, in chain order.
    /// @invariant Pure; a head that is no or contributes nothing.
    /// @see CompressorReachability::isDerivable — reaches the head or one of
    ///      these.
    std::vector<ExpressionWithValidity> nodeSettlers(const CompiledDefinitionRegistry& definitions,
        const std::vector<std::string>& premises, const std::string& head);

    /// @brief One input-slot admission demand a theorem files when a later
    /// batch installs it as a received rule (D-288, D-370).
    ///
    /// @details The marker variant of the theorem's (premise, input slot) pair
    /// fires whenever the other premises (`subkey`, anchor included, in key
    /// order) match live facts, and files the marked premise with `marker` at
    /// the witness slot (`markedKey`); for a declared commutative operator the
    /// demand drain files the twin with the two inputs exchanged as well
    /// (`twinKey`, empty when there is none, D-681). The theorem's head is no
    /// part of a demand.
    struct TheoremDemand {
        std::string markedKey;
        std::string twinKey;
        std::vector<std::string> subkey;
    };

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
        const std::string& batchAnchorName, const std::string& theorem);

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
    bool demandCovers(const TheoremDemand& coverer, const TheoremDemand& covered);

    /// @brief Worker seconds of one independent node's setup
    /// (`seedIndependentNode`).
    struct NodeSetupSeconds {
        double ruleInstall = 0.0;
        double ruleRegistration = 0.0;
        double seeding = 0.0;
    };

    /// @brief Create one independent proof block for a premise list and a
    /// goal.
    ///
    /// @details The compressor's nodes and the redundancy filter's checks are
    /// independent blocks: a root at level 0, active, keyed by @p key. The
    /// key holds no arguments, so the definition sets of the variables of
    /// the premises and the goal are recorded before anything is seeded at
    /// the node's main (I-267). A set- or relation-typed `=` among them
    /// integrates by extensionality, so its entity is made before the goal
    /// is seeded. Creation runs on the calling thread, in node order; every
    /// later write into the block runs in its setup task
    /// (`seedIndependentNode`).
    /// @param prover The prover whose block store and registries hold the
    ///        block.
    /// @param key The block's expression key; neither empty nor an anchor.
    /// @param premises The premises the block will hold as facts, anchor
    ///        included.
    /// @param goal The statement the block will try to derive.
    /// @return The new block, released by `Prover::destroyCompressionBlock`.
    /// @invariant Compression is active (asserted); the premise list fits an
    ///            admission key (asserted).
    /// @see seedIndependentNode, Compressor::runPhase1,
    ///      filterRedundantConjectures.
    Memory* createIndependentNode(Prover& prover, const std::string& key,
        const std::vector<std::string>& premises, const std::string& goal);

    /// @brief Install an independent node's rules and seed its premises and
    /// goal.
    ///
    /// @details The writes of one node, in their sequential order, on the
    /// calling worker slot (one block's setup task, D-650). Every rule
    /// except @p heldOutRule is installed as an implication rule, each with
    /// its statement row at the non-derived level {-1}; with a shared source
    /// only the rule's arrival is registered in the node, the source holds
    /// the rule (D-663). The node is then bound to the shared source:
    /// excluding the held-out theorem (a compressor node, D-662), or reading
    /// the whole pool when it holds none out (a redundancy check,
    /// D-757). Then the premises are seeded as local
    /// fuel at status 1, which in compression mode mints no witness of any
    /// kind (D-662), and the goal as the node's proof goal at status 2. A
    /// node holds no copied anchor, so no rule in it binds a variable to the
    /// value of an anchor slot (D-718).
    /// @param prover The prover whose installers write the node.
    /// @param lb The node, made by `createIndependentNode`.
    /// @param rules The rule theorems (MPL, structural operators
    ///        precompiled).
    /// @param ruleChains Each rule's premise chain, anchor included.
    /// @param ruleHeads Each rule's head.
    /// @param heldOutRule The index of the rule the node holds out, or
    ///        `rules.size()` when it holds none out.
    /// @param sharedRules The shared source holding @p rules, or null when
    ///        every rule is installed into the node itself (the private
    ///        theorem-store modes of the unit tests).
    /// @param premises The node's premises, anchor included.
    /// @param goal The node's goal.
    /// @param seconds Receives the node's install, registration and seeding
    ///        worker seconds (added).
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
        NodeSetupSeconds& seconds);

    /// @brief What a check block of the conjecture filter is read for.
    enum class ConjectureCheckKind {
        // The other premises as facts, the missing premise as the goal: is
        // the goal derived?
        redundantPremise,
        // The full check, every premise as a fact and the head as the goal:
        // do the facts contradict each other, make a variable of the
        // conjecture equal to an anchor value (the forced test), or make two
        // different variables of the conjecture equal?
        selfCancelling
    };

    /// @brief One check of the conjecture filter: the facts its check block
    /// holds, its goal and what its result is read for.
    struct RedundancyCheck {
        // Position of the conjecture in the judged list.
        std::size_t conjecture = 0;
        // What the check block's result is read for.
        ConjectureCheckKind kind = ConjectureCheckKind::redundantPremise;
        // The anchor, the anchor definition's atoms and the premises the
        // block holds, in chain order.
        std::vector<std::string> facts;
        // The missing premise, or the head of a self-cancelling check.
        std::string goal;
        // A self-cancelling check: the conjecture's variables (the names its
        // chain binds after the anchor); empty for a premise check.
        std::vector<std::string> variables;
    };

    /// @brief A conjecture the conjecture filter drops, with the reason.
    struct RedundantConjecture {
        std::string conjecture;
        // `premise <P>` (the other premises derive P), `forced <a> <c>` (the
        // premises make the variable a equal to the anchor value c and the
        // head equates no variable with an anchor value), `equal <a> <b>`
        // (the premises make the variables a and b equal), `contradictory
        // premises`, `subsumed <S>` (the surviving conjecture S states the
        // same with fewer premises or more variables,
        // `dropSubsumedConjectures`), `unneeded premise <P>` or
        // `unneeded premise (domain-typed) <P>` (the conjecture without its
        // premise P, or with P replaced by ambient domain typing, holds on
        // every fact file, `dropUnneededPremiseConjectures`).
        std::string reason;
    };

    /// @brief A conjecture variable that a full check of the conjecture
    /// filter found equal to an anchor value.
    struct ForcedValue {
        // The conjecture's variable.
        std::string variable;
        // The anchor argument at a number slot of the anchor (FTA and
        // Gauss: 0, 1, 2; Peano: 0, 1).
        std::string value;
    };

    /// @brief Is a theorem an anchor bridge `anchor ⇒ anchor`?
    ///
    /// @details The pipeline attaches one bridge per earlier batch to a
    /// batch's conjectures, `current anchor ⇒ earlier anchor` (main.py's
    /// anchor implications); the batch proves it from the two anchors'
    /// definitions. A bridge is the one premise the anchor and a head that
    /// is an anchor (D-757).
    /// @param theorem The theorem or conjecture text.
    /// @param configurations The batch's compiled definitions.
    /// @return True iff the chain is the anchor alone and the head is a
    ///         positive anchor.
    /// @invariant Pure; the first premise of every chain is an anchor
    ///            (asserted).
    /// @see filterRedundantConjectures — the bridges join its rules.
    bool isAnchorBridge(const std::string& theorem,
        const ce::CoreExpressionMap& configurations);

    /// @brief The atoms of an anchor's definition, written with the anchor's
    /// arguments.
    ///
    /// @details A check block holds these atoms as facts beside the anchor,
    /// so a rule can use what the anchor states: for `AnchorFTA` they are
    /// `NaturalNumbers[N,0,s,+,*]`, `s(0) = 1`, `s(1) = 2` and
    /// `identity[N,id]` (D-757). The anchor expands
    /// once through its definition (`DefinitionExpansion::expandExpr`) and
    /// its conjunction splits into its conjuncts in leaf order
    /// (`DefinitionExpansion::collectConjuncts`). The definition of every
    /// anchor of a batch with proved lemmas is a conjunction of atoms.
    /// @param anchor The anchor as a conjecture states it, e.g.
    ///        `(AnchorFTA[1,2,3,4,5,6,7,8])`.
    /// @param configurations The batch's configured definitions.
    /// @param definitions The batch's compiled definitions.
    /// @return The atoms in leaf order.
    /// @invariant Pure; @p anchor is a defined anchor and every conjunct of
    ///            its definition is a positive atom (asserted).
    /// @see redundancyChecks, ProofGridBuilder::handleCheckBlockAnchor.
    std::vector<std::string> anchorDefinitionFacts(const std::string& anchor,
        const ce::CoreExpressionMap& configurations, const CompiledExpressionMap& definitions);

    /// @brief The anchor's arguments that name numbers.
    ///
    /// @details An anchor argument names a number when the anchor's slot has
    /// the definition set `(1)` in the anchor's configuration: for
    /// `(AnchorFTA[1,2,3,4,5,6,7,8])` the
    /// arguments 2, 6 and 7 (the numbers 0, 1 and 2), for `AnchorGauss` the
    /// same slots, for `AnchorPeano` the arguments 2 and 6 (0 and 1). These
    /// are the anchor values the conjecture filter's forced test looks for in
    /// a full check's classes (`forcedAnchorValues`).
    /// @param anchor The anchor as a conjecture states it.
    /// @param configurations The batch's configured definitions (definition
    ///        sets by slot).
    /// @return The number arguments in slot order; empty for an anchor
    ///         without a number slot.
    /// @invariant Pure; @p anchor is a configured anchor whose every slot has
    ///            a definition set (asserted).
    /// @see forcedAnchorValues, filterRedundantConjectures.
    std::vector<std::string> anchorNumberValues(const std::string& anchor,
        const ce::CoreExpressionMap& configurations);

    /// @brief A conjecture as the conjecture filter judges it: a chain of
    /// atoms under its anchor.
    struct AtomChainConjecture {
        // The anchor premise, e.g. `(AnchorFTA[1,2,3,4,5,6,7,8])`.
        std::string anchor;
        // The premises after the anchor, in chain order; at least one.
        std::vector<std::string> premises;
        // Per premise, an `in3` premise over a declared commutative operator
        // with its two inputs exchanged (`b + a = c` for `a + b = c`); empty
        // for every other premise and for one name at both inputs.
        std::vector<std::string> premiseTwins;
        // The conclusion.
        std::string head;
        // The conclusion's twin, read as for a premise.
        std::string headTwin;
        // The names the chain binds after the anchor, in chain order, each
        // once: the conjecture's variables.
        std::vector<std::string> variables;
    };

    /// @brief A proved two-slot symmetry rule for a predicate under fixed
    ///        anchor arguments: exchanging two quantified input slots preserves
    ///        the predicate atom.
    ///
    /// @details Extracted from proved single-premise implications `(Anchor[...])
    /// ⇒ (P[...] ⇒ P[...])` whose premise and conclusion are positive flat atoms
    /// of `@p predName` with identical arguments except at two swapped quantified
    /// variable slots (`slotA < slotB`) while every remaining slot matches a
    /// fixed anchor argument position (`anchorSlotPositions`).
    /// @invariant `0 <= slotA && slotA < slotB && slotB < arity`, and every
    ///            entry in `anchorSlotPositions` maps a non-swapped 0-based
    ///            predicate slot to a positive 1-based anchor slot.
    /// @see extractSymmetricPredicateRules, readAtomChainConjecture.
    struct SymmetricPredicateRule {
        // Anchor head name under which the theorem was proved, e.g. `AnchorFTA`.
        std::string anchorName;
        // Anchor argument count under which the theorem was proved.
        int anchorArity = 0;
        // Predicate symbol name, e.g. `coprime` or `bez1`.
        std::string predName;
        // Total number of arguments taken by `@p predName`.
        int arity = 0;
        // Lower 0-based swapped argument index (`slotA < slotB`).
        int slotA = -1;
        // Higher 0-based swapped argument index (`slotA < slotB`).
        int slotB = -1;
        // Pairs `(argIdx, anchorSlot1Based)` constraining all non-swapped slots.
        std::vector<std::pair<int, int>> anchorSlotPositions;
    };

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
        const ce::CoreExpressionMap& configurations);

    /// @brief Per-variable ambient domain membership requirement recorded on a
    ///        `UnaryImplicationRule` or derived by `DomainTypingTable`.
    /// @details Distinguishes untyped variables (`None`), natural/domain element
    ///          membership `in[v, domainSet]` (`InDomain`), and subset membership
    ///          `subset[v, domainSet]` (`SubsetDomain`) so ambient-typed proved
    ///          rules never conflate element and subset typing.
    enum class AmbientDomainKind : std::uint8_t {
        None = 0,
        InDomain = 1,
        SubsetDomain = 2
    };

    /// @brief One extracted unary atomic implication rule used by implication-aware
    ///        conjecture subsumption (`extractDefinitionalImplicationRules`,
    ///        `extractUnaryImplicationRules`, `dropSubsumedConjectures`).
    ///
    /// @details Represents a single-premise implication `P(...) => Q(...)` where
    /// every argument slot is either a 1-based target anchor slot (`> 0`) or a
    /// quantified variable index encoded as `-varIndex` (`<= 0`, so `0` is
    /// variable 0, `-1` is variable 1, and so on). Definitional rules extracted
    /// from proper conjunction definitions leave `anchorName` empty and
    /// `anchorArity == 0` with `strict == true`; proved rules record the target
    /// anchor name and arity and set `strict == true` only when the converse
    /// implication is refuted on the loaded counterexample fact files. Rules
    /// extracted from proved theorems that carry ambient domain-typing premises
    /// (`in[v, domainSet]` / `subset[v, domainSet]`) record the target anchor
    /// slot in `domainAnchorSlot` and per-variable requirements in
    /// `varDomainRequirements` so closure applies them only when each required
    /// variable is deductively verified from the conjecture's premises via
    /// `DomainTypingTable`.
    /// @invariant Every non-anchor variable index in `conclusionSlotMap` occurs
    ///            in `premiseSlotMap`; positive entries are 1-based anchor slots;
    ///            `domainAnchorSlot > 0` iff at least one entry in
    ///            `varDomainRequirements` is non-`None`.
    /// @see AmbientDomainKind, DomainTypingTable,
    ///      extractDefinitionalImplicationRules, extractUnaryImplicationRules,
    ///      extractDomainTypingRules, dropSubsumedConjectures.
    struct UnaryImplicationRule {
        // Target anchor name for proved rules; empty for universal definitional rules.
        std::string anchorName;
        // Target anchor argument count for proved rules; 0 for universal definitional rules.
        int anchorArity = 0;
        // Polarity of the premise atom (`true` when prefixed with `!`).
        bool premiseNegated = false;
        // Premise predicate name (without parentheses or polarity).
        std::string premisePred;
        // Argument count of the premise atom.
        int premiseArity = 0;
        // Slot mapping for each premise argument (`> 0`: 1-based anchor slot; `<= 0`: `-varIdx`).
        std::vector<int> premiseSlotMap;
        // Polarity of the conclusion atom (`true` when prefixed with `!`).
        bool conclusionNegated = false;
        // Conclusion predicate name (without parentheses or polarity).
        std::string conclusionPred;
        // Argument count of the conclusion atom.
        int conclusionArity = 0;
        // Slot mapping for each conclusion argument (`> 0`: 1-based anchor slot; `<= 0`: `-varIdx`).
        std::vector<int> conclusionSlotMap;
        // True iff the converse is strictly weaker (proper definitional conjunction or refuted on fact files).
        bool strict = false;
        // 1-based target anchor slot naming the ambient domain set when any variable requires typing; 0 otherwise.
        int domainAnchorSlot = 0;
        // Per-variable ambient domain requirements indexed by rule variable `0 .. numVars - 1`; empty if untyped.
        std::vector<AmbientDomainKind> varDomainRequirements;
    };

    /// @brief One sound predicate-to-ambient-domain typing rule derived from
    ///        anchor definitions or proved single-premise theorems.
    ///
    /// @details Whenever a positive flat atom `(predName[a_0, ..., a_{arity-1}])`
    /// matches every `(argIdx, anchorSlot1Based)` pair in `fixedAnchorSlots`
    /// against the target anchor's arguments, each `(argIdx, kind)` in
    /// `impliedSlots` deductively establishes `in[a_{argIdx}, domainSet]`
    /// (`InDomain`) or `subset[a_{argIdx}, domainSet]` (`SubsetDomain`).
    /// @invariant `0 <= argIdx < arity` and `anchorSlot1Based >= 1` for every
    ///            entry in `fixedAnchorSlots`; `kind != AmbientDomainKind::None`
    ///            for every entry in `impliedSlots`.
    /// @see DomainTypingTable, extractDomainTypingRules, dropSubsumedConjectures.
    struct DomainTypingRule {
        // Predicate symbol name (without parentheses or polarity).
        std::string predName;
        // Total number of arguments taken by `predName`.
        int arity = 0;
        // Pairs `(argIdx, anchorSlot1Based)` constraining anchor-matched slots.
        std::vector<std::pair<int, int>> fixedAnchorSlots;
        // Pairs `(argIdx, kind)` giving deductively implied ambient domain membership.
        std::vector<std::pair<int, AmbientDomainKind>> impliedSlots;
    };

    /// @brief Anchor-indexed collection of sound ambient domain-typing facts and
    ///        rules for discharging `UnaryImplicationRule::varDomainRequirements`.
    ///
    /// @details Populated by `extractDomainTypingRules` strictly from positive
    /// deductive eliminations (conjunction, existential, disjunction intersection,
    /// `fXY`/`fXYZ` universal function-domain mappings, subset introduction, and
    /// proved single-premise `in`/`subset` theorems) plus verified
    /// `anchorTypingFacts`. Purely universal predicates such as `coprime`,
    /// `ordered`, `primeseq`, and `empty` contribute no facts.
    /// @invariant `domainAnchorSlot == 0` when the anchor has no unique slot-0
    ///            `"P(1)"` domain set; otherwise `domainAnchorSlot == 1` and
    ///            `inAnchorSlots` / `subsetAnchorSlots` hold sorted unique
    ///            1-based anchor slots.
    /// @see DomainTypingRule, extractDomainTypingRules, dropSubsumedConjectures.
    struct DomainTypingTable {
        // Target anchor predicate name, e.g. `AnchorFTA`.
        std::string anchorName;
        // Target anchor argument count.
        int anchorArity = 0;
        // 1-based target anchor slot naming the ambient domain set; 0 when none exists.
        int domainAnchorSlot = 0;
        // Sorted unique 1-based anchor slots verified in `domainSet`.
        std::vector<int> inAnchorSlots;
        // Sorted unique 1-based anchor slots verified as subsets of `domainSet`.
        std::vector<int> subsetAnchorSlots;
        // Deterministically ordered predicate-to-domain typing rules.
        std::vector<DomainTypingRule> rules;
    };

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
        const std::vector<std::string>& theorems = {},
        const std::unordered_set<std::string>& anchorTypingFacts = {});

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
        const CompiledExpressionMap& compiledExpressions);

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
        const CompiledExpressionMap& compiledExpressions);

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
        const std::vector<std::vector<std::string>>& factFiles = {});

    /// @brief Read a conjecture as a chain of atoms under its anchor, with the
    /// commutative or proved symmetric twin of every atom.
    ///
    /// @details The conjecture filter judges only conjectures whose premises
    /// after the anchor and whose conclusion are atoms, positive or negated:
    /// the shape the conjecturer writes. Its check blocks (`redundancyChecks`,
    /// D-757) and its fewer-premise and symmetric-equivalence tests
    /// (`conjectureSubsumes`, D-766; `conjectureSymmetricEquivalent`) read every
    /// conjecture through this function. A conjecture with a compound premise
    /// or a compound conclusion (a supplied existence statement), or without a
    /// premise after its anchor (an anchor bridge), is no such chain: a defined
    /// answer, the filter leaves it alone.
    ///
    /// An `in3` atom `(in3[a,b,c,op])` states `a op b = c`. When its
    /// operation `op` is the anchor's argument at a declared commutative
    /// position, it states the same with its two inputs exchanged, the
    /// statement of the batch's commutative law; that spelling is the atom's
    /// twin, the atom's text with the two input arguments swapped and its
    /// polarity kept. The conjecturer folds the two spellings into one row
    /// (D-659), so the test reads them as equal. When no commutative `in3` twin
    /// applies, any matching proved rule in @p symmetricRules swaps its two
    /// slots `slotA` and `slotB` (preserving leading polarity) whenever all
    /// constrained slots match the conjecture's anchor arguments and the two
    /// swapped arguments differ.
    /// @param conjecture The conjecture (raw MPL).
    /// @param configurations The batch's compiled definitions (operator
    ///        configurations).
    /// @param commutativePositions The 1-based anchor positions of the
    ///        batch's declared commutative operators
    ///        (`ProverParameters::commutativeAnchorPositions`), ascending;
    ///        empty when none is declared.
    /// @param shape Receives the chain when it is one; untouched otherwise.
    /// @param symmetricRules Optional proved two-slot predicate symmetry rules
    ///        from `extractSymmetricPredicateRules`; empty by default.
    /// @return True iff the conjecture is a chain of atoms with at least one
    ///         premise after its anchor.
    /// @invariant Pure; the chain starts with an anchor, the positions are
    ///            ascending, every @p symmetricRules entry has `0 <= slotA < slotB < arity`,
    ///            with a declared commutative operator `in3` is configured with
    ///            two inputs, one output and an operation slot, and every `in3`
    ///            atom has its configured number of arguments (asserted).
    /// @see redundancyChecks, conjectureSubsumes, conjectureSymmetricEquivalent,
    ///      dropSubsumedConjectures, extractSymmetricPredicateRules,
    ///      ce::resolveOperatorAnchorPositions.
    bool readAtomChainConjecture(const std::string& conjecture,
        const ce::CoreExpressionMap& configurations, const std::vector<int16_t>& commutativePositions,
        AtomChainConjecture& shape, const std::vector<SymmetricPredicateRule>& symmetricRules = {});

    /// @brief The checks of the conjecture filter for a conjecture list.
    ///
    /// @details A conjecture `A, P1, ..., Pn ⇒ H` (A its anchor) has n + 1
    /// checks (D-757). For each premise Pi there is a
    /// redundant-premise check: the facts are A, the anchor's atoms and
    /// every Pj with j ≠ i, in chain order, and the goal is Pi. A
    /// self-cancelling check follows: the facts are A, the anchor's atoms
    /// and every premise, the goal is H, and the variables are the names
    /// the chain binds after the anchor. Only a conjecture whose premises
    /// after the anchor and whose conclusion are atoms, positive or negated,
    /// is judged (`readAtomChainConjecture`): the conjecturer writes only such
    /// chains, and a check block can neither seed nor reach a compound
    /// statement without the disintegration and integration that compression
    /// mode switches off (its typing asserts on one). A conjecture with a
    /// compound premise, a compound conclusion (a supplied existence
    /// statement) or no premise after its anchor (an anchor bridge) has no
    /// check.
    /// @param conjectures The conjectures (raw MPL).
    /// @param configurations The batch's compiled definitions.
    /// @param anchorFacts The atoms of the anchor's definition
    ///        (`anchorDefinitionFacts`).
    /// @return The checks, conjecture by conjecture in list order: the
    ///         premise checks in chain order, then the self-cancelling check.
    /// @invariant Pure; every chain starts with an anchor (asserted).
    /// @see readAtomChainConjecture, filterRedundantConjectures.
    std::vector<RedundancyCheck> redundancyChecks(const std::vector<std::string>& conjectures,
        const ce::CoreExpressionMap& configurations, const std::vector<std::string>& anchorFacts);

    /// @brief Did a redundancy check derive its goal?
    ///
    /// @details After the node's bursts, its goal counts as derived when the
    /// node's history holds a row for the goal at `main`: the goal is seeded
    /// as a goal, which writes no history row, so a row records a
    /// derivation. A node whose other premises contradict each other
    /// (`Memory::mainContradiction`) derives every goal. The node's own
    /// history is the record the compressor reads too (I-44); it survives
    /// the node's discharge.
    /// @param node The node, resident (reloaded by the caller).
    /// @param goal The node's goal.
    /// @return True iff the node derived its goal or found its facts
    ///         contradictory.
    /// @invariant Mints nothing.
    /// @see filterRedundantConjectures.
    bool redundancyGoalDerived(const Memory& node, const std::string& goal);

    /// @brief Did a self-cancelling check make two different variables of its
    /// conjecture equal?
    ///
    /// @details After the check block's bursts, its equality classes at
    /// `main` (`Memory::decodeClassesAt`, a non-minting read of the block's
    /// state, not of its history) are searched for a class holding two of
    /// @p variables. Classes join anchor names, copied anchor values and
    /// other names too; only the conjecture's own variables count, so a
    /// variable made equal to an anchor value (`x = 0`) is no
    /// self-cancellation (D-757).
    /// @param node The check block, resident (reloaded by the caller).
    /// @param variables The conjecture's variables.
    /// @param first Receives the first of the two variables in the class's
    ///        member order when one is found.
    /// @param second Receives the second of the two variables.
    /// @return True iff one class at `main` holds two of @p variables.
    /// @invariant Mints nothing; @p variables is not empty (asserted).
    /// @see filterRedundantConjectures, Memory::decodeClassesAt.
    bool selfCancellingPair(const Memory& node, const std::vector<std::string>& variables,
        std::string& first, std::string& second);

    /// @brief Which variables of its conjecture did a full check make equal
    /// to an anchor value?
    ///
    /// @details After the check block's bursts, its equality classes at
    /// `main` (`Memory::decodeClassesAt`, a non-minting read of the block's
    /// state, not of its history) are searched for classes holding one of
    /// @p variables together with one of @p anchorValues: the premises force
    /// that variable to that number (D-765). Every
    /// such variable and value of a class gives one pair, so a class
    /// {a, c, 0} gives (a, 0) and (c, 0). The copied anchor's x-names never
    /// join a class (the deposit doors refuse derived x-citing statements),
    /// so only the anchor's own names count.
    /// @param node The check block, resident (reloaded by the caller).
    /// @param variables The conjecture's variables (`RedundancyCheck::
    ///        variables`).
    /// @param anchorValues The anchor's number arguments
    ///        (`anchorNumberValues`).
    /// @return The forced pairs: classes in decode order, inside a class its
    ///         variables, then its anchor values, in member order; empty when
    ///         no class joins a variable with an anchor value.
    /// @invariant Mints nothing; @p variables is not empty and shares no name
    ///            with @p anchorValues (asserted).
    /// @see equatesVariableWithAnchorValue, selfCancellingPair,
    ///      filterRedundantConjectures.
    std::vector<ForcedValue> forcedAnchorValues(const Memory& node,
        const std::vector<std::string>& variables, const std::vector<std::string>& anchorValues);

    /// @brief Does a head equate a conjecture variable with an anchor value?
    ///
    /// @details A forced premise set (one whose full check joins a variable
    /// with an anchor value) keeps exactly the conjectures whose head is such
    /// a link: a positive equality between one of the conjecture's variables
    /// and one of the anchor's number arguments, in either orientation
    /// (`(=[a,0])` or `(=[0,a])`), whichever variable the check found forced
    /// (D-765). A negated equality, an equality of
    /// two variables or of two anchor values, any other atom and a compound
    /// head are no such link.
    /// @param head The conjecture's head, an atom or a compound expression.
    /// @param variables The conjecture's variables (the names its chain binds
    ///        after the anchor).
    /// @param anchorValues The anchor's number arguments
    ///        (`anchorNumberValues`).
    /// @return True iff @p head is `(=[x,y])` with one side in @p variables
    ///         and the other in @p anchorValues.
    /// @invariant Pure; an equality head has two arguments (asserted).
    /// @see forcedAnchorValues, filterRedundantConjectures,
    ///      premiseSetRetirements.
    bool equatesVariableWithAnchorValue(const std::string& head,
        const std::vector<std::string>& variables, const std::vector<std::string>& anchorValues);

    /// @brief Which open conjectures does pass 2 of the conjecture filter
    /// retire, given its check blocks' verdicts?
    ///
    /// @details A verdict belongs to the premise set (D-758): every open
    /// conjecture whose premise chain (the anchor included) equals a dropped
    /// one's is retired, with the first verdict of that chain in list order.
    /// A forced verdict depends on the head (D-765):
    /// a premise set is forced when the full check of any of its open
    /// conjectures found a forced pair (@p forced), and then a conjecture
    /// whose head equates one of its variables with an anchor value
    /// (`equatesVariableWithAnchorValue`) is kept: it is retired only by a
    /// premise or contradictory verdict of its set (the first in list order)
    /// and otherwise stays open. A conjecture whose head is `!h`, for the
    /// head h of a kept conjecture of the same set that stays open, stays
    /// open too: retiring it would put h into the goal block's settled-goal
    /// inbox, whose drain closes the kept conjecture as disproved
    /// (`TheoremPublisher::retireSubsumedCompanion`,
    /// `GoalProcessor::drainDisprovedGoals`). A negation without such a
    /// sibling goes with the set's first verdict, like every other head.
    /// @param open The open conjectures, in registration order.
    /// @param dropped The conjectures of @p open the filter dropped, with
    ///        their reasons, in list order (`filterRedundantConjectures`).
    /// @param forced Per conjecture of @p open, the forced pairs of its full
    ///        check (`filterRedundantConjectures`).
    /// @param configurations The batch's compiled definitions.
    /// @return The conjectures to retire with the reason to log, in the
    ///         order of @p open.
    /// @invariant Pure; @p forced has one entry per conjecture of @p open and
    ///            every dropped conjecture is one of @p open (asserted).
    /// @see Prover::runIntermittentConjectureFilter, filterRedundantConjectures.
    std::vector<RedundantConjecture> premiseSetRetirements(const std::vector<std::string>& open,
        const std::vector<RedundantConjecture>& dropped,
        const std::vector<std::vector<ForcedValue>>& forced,
        const ce::CoreExpressionMap& configurations);

    /// @brief Which of the conjectures a seam wants to retire may retire
    /// without settling an open sibling as disproved?
    ///
    /// @details Retiring a conjecture puts its negated head into its goal
    /// block's settled-goal inbox, whose drain closes the conjecture with
    /// success semantics and closes the conjecture on the same premise chain
    /// with the negated head as disproved
    /// (`TheoremPublisher::retireSubsumedCompanion`, D-279). A wanted
    /// conjecture therefore retires only when no conjecture of @p open with
    /// the same premise chain (the anchor included) and the negated head stays
    /// open, that is, is not wanted as well. A protected conjecture (a bridge,
    /// D-770) belongs to @p open and is never wanted, so its
    /// sibling stays open with it. The rule is applied until no wanted
    /// conjecture changes; with one sibling per head one round decides.
    /// @param open Every open conjecture of the seam, protected ones included,
    ///        as registered.
    /// @param wanted The conjectures the seam wants to retire, each one of
    ///        @p open, with the reason to log.
    /// @param configurations The batch's compiled definitions.
    /// @return The wanted conjectures that retire, in the order of @p wanted.
    /// @invariant Pure; every wanted conjecture is one of @p open and is
    ///            wanted once (asserted).
    /// @see premiseSetRetirements, Prover::runIntermittentConjectureFilter,
    ///      Prover::runIntermittentEquivalenceMerge.
    std::vector<RedundantConjecture> keepNegatedSiblingsOpen(const std::vector<std::string>& open,
        const std::vector<RedundantConjecture>& wanted,
        const ce::CoreExpressionMap& configurations);

    /// @brief Default batch size for chunked conjecture-filter check blocks.
    ///
    /// @details Bounds the number of independent check blocks allocated, proved,
    /// and kept live simultaneously inside `filterRedundantConjectures` so
    /// high-conjecture intermittent filter sweeps during theorem proving do not
    /// exhaust the configured RAM budget (`GL_RAM_LIMIT_BYTES`, default `16 GiB`)
    /// while keeping every check independent.
    /// @invariant Strictly positive.
    /// @see filterRedundantConjectures.
    inline constexpr std::size_t kConjectureFilterChunkSize = 1024;

    /// @brief The conjecture filter: drop every conjecture with a premise its
    /// other premises derive, every conjecture whose premises force a
    /// variable to an anchor value unless its head equates a variable with an
    /// anchor value, and every self-cancelling conjecture.
    ///
    /// @details A conjecture with a premise that the other premises derive
    /// through the rules says nothing more than the conjecture without that
    /// premise (human design, 2026-11-18); a conjecture whose premises make
    /// two different variables equal names one object twice (human,
    /// 2026-11-19: "filters out redundent and self cancelling ones";
    /// D-757). Each check of `redundancyChecks` runs
    /// on its own independent check block, built like a compressor node:
    /// @p rules are its implication rules (the pass's theorems and the
    /// batch's anchor bridges, read from one shared source built once for the
    /// call), its facts are seeded as premises and its goal as the goal, and
    /// sequential slices of at most @p chunkSize independent check blocks run
    /// @p bursts hash bursts together in compression mode: firing only, no
    /// witness, no theorem published, and each slice's check blocks are scored
    /// and destroyed before the next slice is allocated. Unlike a compressor
    /// node, a check block holds the copied anchor (`ProofGridBuilder::
    /// handleCheckBlockAnchor`), so a rule binds a lemma variable to an
    /// anchor value: dropping a conjecture is no step a later batch must
    /// redo, the reason D-718 removed the copy from compressor nodes. A
    /// conjecture is dropped when a premise check derives its goal or finds
    /// its facts contradictory (`redundancyGoalDerived`), or when its full
    /// (self-cancelling) check finds its facts contradictory. Otherwise the
    /// full check's classes decide: when they join a variable with an anchor
    /// value (`forcedAnchorValues`), the conjecture is kept only when its
    /// head equates one of its variables with an anchor value
    /// (`equatesVariableWithAnchorValue`): "premises ⇒ a = 0" links the
    /// premises to the anchor, and every other true head follows from the
    /// premises and that link (D-765). A kept forced
    /// conjecture is not judged for self-cancellation, so a class {a, c, 0},
    /// or the classes {a, 0} and {b, c}, keep "premises ⇒ a = 0". Without a
    /// forced variable, a class joining two of its variables drops the
    /// conjecture (`selfCancellingPair`). The reason is the first derived
    /// premise in chain order, else the contradiction, the first forced pair
    /// or the equal pair.
    /// @param prover The batch's prover, between its counterexample filter
    ///        and its grid build.
    /// @param conjectures The conjectures to judge (raw MPL).
    /// @param rules The rule theorems (MPL, structural operators
    ///        precompiled); not empty.
    /// @param bursts The number of hash bursts; positive.
    /// @param dropped Receives the dropped conjectures with their reasons, in
    ///        list order; empty on entry.
    /// @param forced Receives, per conjecture in list order, the forced
    ///        pairs its full check found (`forcedAnchorValues`; empty for a
    ///        conjecture without a full check, with contradictory facts or
    ///        without a forced variable); empty on entry. Pass 2 reads it
    ///        to tell a forced premise set (`premiseSetRetirements`).
    /// @param forcedTestOnly The conjectures only a forced verdict drops: a
    ///        protected conjecture (a lemma row of the equivalence round or a
    ///        bridge, D-770) leaves the filter only by the
    ///        forced test of D-765; a premise, contradictory or equal verdict
    ///        keeps it. Empty by default.
    /// @param chunkSize Maximum number of independent check blocks allocated,
    ///        proved, and destroyed together per sequential slice; strictly
    ///        positive, defaults to `kConjectureFilterChunkSize`.
    /// @return The kept conjectures, in list order.
    /// @invariant Compression mode is off on entry and on exit (asserted by
    ///            `Prover::setCompressionMode`); @p chunkSize is positive
    ///            (asserted); every check block is destroyed at the end of its
    ///            chunk before return; every conjecture starts with the same
    ///            anchor (asserted); @p forced has one entry per conjecture on
    ///            return.
    /// @see kConjectureFilterChunkSize, redundancyChecks, seedIndependentNode,
    ///      forcedAnchorValues, Prover::runCeFilterOnly.
    std::vector<std::string> filterRedundantConjectures(Prover& prover,
        const std::vector<std::string>& conjectures, const std::vector<std::string>& rules,
        int bursts, std::vector<RedundantConjecture>& dropped,
        std::vector<std::vector<ForcedValue>>& forced,
        const std::unordered_set<std::string>& forcedTestOnly = {},
        std::size_t chunkSize = kConjectureFilterChunkSize);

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
        const std::vector<std::vector<std::string>>& factFiles);

    /// @brief Does a conjecture state everything another states, with fewer
    /// premises or as its constant instance?
    ///
    /// @details @p fewer subsumes @p more when both have the same anchor and
    /// a substitution of @p fewer's variables maps @p fewer's conclusion onto
    /// @p more's conclusion and every premise of @p fewer onto a premise of
    /// @p more (D-766). When @p anchorTypingFacts is non-empty, a positive
    /// typing premise `(in[u, w])` of @p fewer may alternatively be discharged
    /// at the complete match when both `u` and `w` resolve to anchor constants
    /// `c1` and `c2` such that `(in[c1, c2])` is in @p anchorTypingFacts. The
    /// substitution sends each variable of @p fewer either to a variable of
    /// @p more, two different variables never to the same one, or to an
    /// argument of @p more's anchor, a constant, which several variables may
    /// share (D-988). The anchor's own arguments map to themselves. With no
    /// @p anchorTypingFacts, @p fewer has at most as many premises after the
    /// anchor as @p more; with @p anchorTypingFacts, @p fewer has at most as
    /// many non-`in` premises as @p more's premises. When
    /// `@p fewer.premises.size() >= @p more.premises.size()`, at least one
    /// variable of @p fewer must go to an anchor argument. Premise order does
    /// not matter, and an atom matches the commutative twin of its target as
    /// well as the target itself (`readAtomChainConjecture`). Then @p more is
    /// an instance of @p fewer, weakened by its extra premises or instantiated
    /// at a known typed anchor constant, and says nothing @p fewer does not.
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
        const std::unordered_set<std::string>& anchorTypingFacts = {});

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
    bool conjectureSymmetricEquivalent(const AtomChainConjecture& a, const AtomChainConjecture& b);

    /// @brief Context enabling D-716 input-slot admission-demand preservation
    ///        inside `dropSubsumedConjectures`.
    ///
    /// @details Holds non-owning pointers to the batch's admission policy,
    /// compiled definition registry, prover parameters, and batch anchor name
    /// so `dropSubsumedConjectures` can precompute `theoremDemands` single-threaded
    /// and gate implication-based premise expansion (`allowImplied`) and
    /// cross-bucket proved-head weakening whenever a target files a D-716
    /// input-slot admission demand not syntactically covered (`demandCovers`)
    /// by its subsumer, while leaving classic D-766/D-988/D-1092 exact
    /// fewer-premise subsumption and equal-premise symmetric-predicate duplicate
    /// collapsing ungated.
    /// @invariant All pointers are non-null and @p batchAnchorName is non-empty
    ///            when passed to `dropSubsumedConjectures` (asserted).
    /// @see dropSubsumedConjectures, theoremDemands, demandCovers.
    struct SubsumptionDemandContext {
        const AdmissionPolicy* policy = nullptr;
        const CompiledDefinitionRegistry* definitions = nullptr;
        const ProverParameters* parameters = nullptr;
        std::string batchAnchorName;
    };

    /// @brief The conjecture filter's fewer-premise and symmetric-equivalence
    ///        test: drop every conjecture subsumed by or symmetric-equivalent to
    ///        another surviving conjecture.
    ///
    /// @details Pass 1 of the conjecture filter runs it after every verdict
    /// of `filterRedundantConjectures`, on that filter's survivors
    /// (D-766): both survived the counterexample
    /// filter, so both are probably true, and the conjecture with more
    /// premises and the same conclusion, an instance of the other with
    /// an anchor argument for a variable (D-988), or an orientation equivalent
    /// under proved predicate symmetry (`extractSymmetricPredicateRules`),
    /// says nothing new. Chains are grouped deterministically by
    /// `(anchor, headPrefix)` in original list order and pruned by pairwise
    /// dominance (`conjectureSubsumes` or `conjectureSymmetricEquivalent`),
    /// breaking mutual ties by ascending premise count, keeping supplied rows,
    /// descending variable count, and ascending list order. A conjecture R is
    /// dropped when a kept survivor S in its bucket strictly dominates it; the
    /// reason is `subsumed <S>`, S the first such kept survivor in list order,
    /// written as its text. Subsumption is transitive, so a chain S ⊂ R ⊂ T
    /// drops R and T, both citing S. A supplied conjecture (a row of the
    /// batch's supplied-conjectures file, or a protected row; the set @p supplied)
    /// is never dropped, but it subsumes like any survivor. A conjecture that is
    /// no chain of atoms (`readAtomChainConjecture`) takes no part: one with a
    /// compound premise or conclusion, and an anchor bridge, which has no
    /// premise after its anchor. When @p demandContext is supplied,
    /// implication-based premise expansion (`allowImplied` in
    /// `dropSubsumedConjectures`) and cross-bucket proved-head weakening
    /// additionally preserve every D-716 input-slot admission demand
    /// (`theoremDemands`, `demandCovers`), while classic D-766/D-988/D-1092 exact
    /// fewer-premise subsumption and equal-premise symmetric-predicate duplicate
    /// collapsing stay ungated. One line
    /// `Conjecture filter: subsumed N, kept M, seconds T.` goes to the run
    /// log.
    /// @param conjectures The survivors to judge, in list order (raw MPL).
    /// @param supplied The supplied and protected conjectures among them,
    ///        which this test never drops.
    /// @param configurations The batch's compiled definitions.
    /// @param commutativePositions The 1-based anchor positions of the
    ///        batch's declared commutative operators, ascending.
    /// @param dropped Receives the dropped conjectures with their reasons, in
    ///        list order; empty on entry.
    /// @param anchorTypingFacts Optional set of `(in[slot_i,slot_j])` typing
    ///        facts from `anchorTypingFactsFromFactFiles`; empty by default.
    /// @param symmetricRules Optional proved two-slot predicate symmetry rules
    ///        from `extractSymmetricPredicateRules`; empty by default.
    /// @param implicationRules Optional definitional and proved unary atomic
    ///        implication rules from `extractDefinitionalImplicationRules` and
    ///        `extractUnaryImplicationRules`; empty by default.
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
    ///      anchorTypingFactsFromFactFiles, filterRedundantConjectures,
    ///      SubsumptionDemandContext, DomainTypingTable,
    ///      Prover::runCeFilterOnly, Prover::runIntermittentConjectureFilter.
    std::vector<std::string> dropSubsumedConjectures(const std::vector<std::string>& conjectures,
        const std::unordered_set<std::string>& supplied, const ce::CoreExpressionMap& configurations,
        const std::vector<int16_t>& commutativePositions, std::vector<RedundantConjecture>& dropped,
        const std::unordered_set<std::string>& anchorTypingFacts = {},
        const std::vector<SymmetricPredicateRule>& symmetricRules = {},
        const std::vector<UnaryImplicationRule>& implicationRules = {},
        const std::unordered_set<std::string>& provedSubsumers = {},
        const SubsumptionDemandContext* demandContext = nullptr,
        const DomainTypingTable* domainTyping = nullptr);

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
        std::vector<RedundantConjecture>& dropped);

    /// @brief A chain of atoms without one of its premises, written as a
    /// conjecture.
    ///
    /// @details The conjecture filter's test that every premise is needed
    /// (`dropUnneededPremiseConjectures`) judges each survivor without one
    /// premise. The reduced conjecture keeps the anchor, the other premises
    /// in their order and the conclusion; it is written by the builder of an
    /// implication chain with full binding
    /// (`ImplicationBuilder::reconstructImplicationFullBind`, the anchor as
    /// the chain's first link), which binds every name at its first
    /// occurrence, the anchor's arguments at the anchor and every variable at
    /// the first remaining premise that holds it: the spelling of the batch's
    /// `conjectures.txt`. With @p shape `a + b = c, s(a) = d, b ≤ d ⇒ a ≤ c`
    /// (premises `(in3[9,10,11,4])`, `(in2[9,12,3])`,
    /// `(preorder[1,4,10,12])`), removing the second premise gives
    /// `(>[1,...,8](AnchorFTA[1,...,8])(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,4,10,12])(preorder[1,4,9,11]))))`:
    /// d is now bound at the premise `b ≤ d`.
    /// @param shape The conjecture as a chain of atoms
    ///        (`readAtomChainConjecture`).
    /// @param premise The position of the premise to leave out, among the
    ///        premises after the anchor.
    /// @return The reduced conjecture.
    /// @invariant @p premise is a premise of @p shape, and every variable of
    ///            the conclusion is held by a remaining premise after the
    ///            anchor (both asserted): the builder binds no name that only
    ///            the conclusion holds.
    /// @see dropUnneededPremiseConjectures, readAtomChainConjecture,
    ///      ImplicationBuilder::reconstructImplicationFullBind.
    std::string conjectureWithoutPremise(const AtomChainConjecture& shape, std::size_t premise);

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
        const ce::CoreExpressionMap& configurations);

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
        std::size_t premise, const std::vector<std::string>& domainReplacements);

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
        std::size_t index, const std::vector<RequiredPremiseRule>& requiredPremises);

    /// @brief Per-batch ambient domain-typing coverage across loaded
    ///        counterexample fact files.
    ///
    /// @details Tracks whether every loaded fact file supplies positive
    /// `(in[*, N])` and `(subset[*, N])` rows (slot `0` `"N"` per
    /// `ceParseJoinAtom`'s `kAnchorFactNames[0]`), and whether any fact file
    /// carries an explicit non-domain witness (`!(in[*, N])` or
    /// `!(subset[*, N])`). In Stage 2 of `dropUnneededPremiseConjectures`,
    /// `everyFileHasIn` / `everyFileHasSubset` guard against vacuity on files
    /// lacking ambient `"N"` rows, while `anyFileHasNonDomainIn` /
    /// `anyFileHasNonDomainSubset` restrict Stage 2 to batches with explicit
    /// non-domain witnesses because Stage 1 already tested plain
    /// `headBound == true` removal.
    struct FactFileDomainCoverage {
        // True iff every fact file contains at least one positive `(in[*, N])` row.
        bool everyFileHasIn = false;
        // True iff every fact file contains at least one positive `(subset[*, N])` row.
        bool everyFileHasSubset = false;
        // True iff at least one fact file contains a negative `!(in[*, N])` row.
        bool anyFileHasNonDomainIn = false;
        // True iff at least one fact file contains a negative `!(subset[*, N])` row.
        bool anyFileHasNonDomainSubset = false;
    };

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
        const std::vector<std::vector<std::string>>& factFiles);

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
    bool factFilesHaveEmptySetWitness(const std::vector<std::vector<std::string>>& factFiles);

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
    /// irreplaceable `required_premises` (`isRequiredDomainPremise`). Stage 1
    /// records `"unneeded premise <P>"`; Stage 2 records
    /// `"unneeded premise (domain-typed) <P>"`. Never dropped: rows in
    /// @p spared or non-atom-chain rows. Logs
    /// `Conjecture filter: unneeded premise N (domain-typed D), kept M, seconds T.`.
    /// @param join The batch's fact join, not active
    ///        (`Prover::ceFactJoin`).
    /// @param factFiles The lines of every fact file of the batch, in pass
    ///        order.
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
    ///            active on entry and on return (`judgeByFactJoin`).
    /// @see anchorDomainSet, conjectureWithDomainReplacement,
    ///      factFileDomainCoverage, factFilesHaveEmptySetWitness,
    ///      judgeByFactJoin, conjectureWithoutPremise,
    ///      Prover::runUnneededPremiseTest, Prover::runCeFilterOnly.
    std::vector<std::string> dropUnneededPremiseConjectures(CeFactJoin& join,
        const std::vector<std::vector<std::string>>& factFiles,
        const std::vector<std::string>& conjectures, const std::unordered_set<std::string>& spared,
        const ce::CoreExpressionMap& configurations, std::vector<RedundantConjecture>& dropped,
        const std::vector<RequiredPremiseRule>& requiredPremises = {});

    /// @brief The hash bursts of one uniqueness probe block
    ///        (D-891).
    ///
    /// @details Firing the relation's typing clause puts the argument into
    /// the domain in one burst, the uniqueness clause joins the two values
    /// in the next; the third burst is slack for a definition whose
    /// uniqueness takes one more step.
    constexpr int kUniquenessProbeBursts = 3;

    /// @brief One test of the uniqueness probe: is a relation slot of a
    /// configured definition single-valued? (D-891)
    ///
    /// @details The probe block holds the definition fact over the
    /// variables `1`..arity, then two values `(in2[x,y,F])` and
    /// `(in2[x,z,F])` of the slot's relation F, x, y and z the next three
    /// numbers, and the goal `(=[y,z])`.
    struct UniquenessProbe {
        // The configured definition and its zero-based slot typed P(x(1)(1)).
        std::string definition;
        int32_t slot = 0;
        // The definition fact, then the two values.
        std::vector<std::string> facts;
        // (=[y,z]).
        std::string goal;
        // The two value variables y and z.
        std::string first;
        std::string second;
    };

    /// @brief The uniqueness probes of a batch: one per slot typed
    /// `P(x(1)(1))` of every configured definition
    /// (D-891).
    ///
    /// @details An atomic operator (`in2` itself: no compiled entity, or one
    /// of category `atomic`) has no probe; an anchor has none either,
    /// since the anchor's relations are those of the definitions it is made
    /// of (`NaturalNumbers` holds the successor). The probes follow the
    /// configured names in name order and each definition's slots in
    /// ascending order, so a batch's probe list is a function of its
    /// configuration alone.
    /// @param registry The batch's compiled definitions.
    /// @return The probes, in name and slot order.
    /// @invariant Pure; every slot of a probed definition is typed in its
    ///            configuration (asserted).
    /// @see runUniquenessProbes, Prover::markSingleValuedSlots.
    std::vector<UniquenessProbe> uniquenessProbes(const CompiledDefinitionRegistry& registry);

    /// @brief Run uniqueness probes: which relation slots are single-valued?
    /// (D-891)
    ///
    /// @details One independent block per probe (`createIndependentNode`),
    /// all run together for @p bursts hash bursts in compression mode. A
    /// block holds no rule but those of its own facts: the definition fact is
    /// seeded at status 0, whose force-deep disintegration mints the forced
    /// witnesses of its existences and installs its universal clauses as the
    /// block's rules even in compression mode; the two values are seeded as
    /// facts at status 1 and the equality of the two values as the goal. A
    /// probe finds its slot single-valued when its block's classes at `main`
    /// hold both values (`selfCancellingPair`): the clauses of the definition
    /// alone equate any two values of the relation at one argument.
    /// @param prover The batch's prover, before its counterexample filter.
    /// @param probes The probes to run (`uniquenessProbes`).
    /// @param bursts The number of hash bursts; positive.
    /// @return One flag per probe, in list order: nonzero for a single-valued
    ///         slot.
    /// @invariant Compression mode is off on entry and on exit (asserted by
    ///            `Prover::setCompressionMode`); every probe block is
    ///            destroyed before return; @p bursts is positive (asserted).
    /// @see uniquenessProbes, createIndependentNode, selfCancellingPair,
    ///      Prover::markSingleValuedSlots.
    std::vector<char> runUniquenessProbes(Prover& prover, const std::vector<UniquenessProbe>& probes,
        int bursts);

    /// @brief Reusable integer projection of one compressor dependency graph.
    ///
    /// @details Expression and scope pairs retain distinct identities. Each
    /// alternative derivation stores its dependency count and reverse links,
    /// allowing each newly reachable expression to notify only its consumers.
    /// The graph is immutable between candidate tests; only the seed theorem
    /// availability changes. No ordering or provenance is emitted by this type.
    class CompressorReachability {
    public:
        /// @brief Index one extracted graph for repeated derivability tests.
        ///
        /// @details Preserves every alternative, repeated dependency, premise,
        /// and expression scope. Only theorem seeds that occur in this graph
        /// are retained, since other expressions cannot affect its head.
        /// @param node Extracted graph, premises, and target expression.
        /// @param theorems Complete theorem seed list; seeds have main scope.
        /// @return A graph with stable local expression and derivation indices.
        /// @invariant Construction does not modify the source graph or prover.
        CompressorReachability(const CompressorNode& node,
                               const std::vector<std::string>& theorems);

        /// @brief Construct a reachability index using a prebuilt `theorem -> index` table.
        ///
        /// @details Walks the graph's `main`-validity node indices once in
        /// `O(|indices|)` time and orders matching `theoremSeeds()` strictly by
        /// their index in the caller's `theorems` list. Named static factory so
        /// `{...}` braced-list callers stay unambiguous with the vector overload.
        /// @param node Extracted graph, premises, and target expression.
        /// @param theoremIndex Map from theorem string to its position in the
        ///        batch theorem list.
        /// @return Constructed graph index with stable local expression and
        ///         derivation indices.
        /// @invariant Produces exact `theoremSeeds()` order matching the vector
        ///            constructor without scanning non-occurring theorems.
        static CompressorReachability fromTheoremIndex(
            const CompressorNode& node,
            const std::unordered_map<std::string, std::size_t>& theoremIndex);

        /// @brief Test the least fixed point under the candidate removed set.
        ///
        /// @details Seeds premises, unconditional derivations, and surviving
        /// theorem expressions. A derivation fires when all its dependency
        /// occurrences are reached. An unseeded cycle remains unreachable.
        /// @param deadTheorems Theorem expressions unavailable as initial seeds.
        /// @return True exactly when the head or one of the node's settlers
        ///         is reachable.
        /// @invariant All per-query state is local; repeated calls are independent.
        bool isDerivable(const std::set<std::string>& deadTheorems) const {
            return reachedTarget(deadTheorems) >= 0;
        }

        /// @brief Which target the least fixed point reaches first.
        ///
        /// @details The targets are the node's head (position 0) and its
        /// settlers (positions 1.., in `CompressorNode::settlers` order). The
        /// propagation stops at the first target it reaches; the order of
        /// discovery is a pure function of the graph and the dead set.
        /// @param deadTheorems Theorem expressions unavailable as initial seeds.
        /// @return The reached target's position, or -1 when none is
        ///         reachable (a defined result: the node is not settled).
        /// @invariant All per-query state is local; repeated calls are independent.
        int reachedTarget(const std::set<std::string>& deadTheorems) const;

        /// @brief The theorem seeds this graph retains.
        ///
        /// @details Only theorems that occur in the graph at main scope are
        /// retained, so `isDerivable` depends on a dead set only through
        /// these theorems: removing any other theorem cannot change the
        /// graph's answer. Phase 2 tests a candidate against the graphs that
        /// retain it (D-664).
        /// @return Theorem text and local expression index per retained
        ///         seed, in the order of the theorem list given to the
        ///         constructor.
        /// @invariant Read-only; the index never changes after construction.
        const std::vector<std::pair<std::string, std::size_t>>& theoremSeeds() const {
            return theoremSeeds_;
        }

    private:
        /// @brief Tag disambiguating the pre-indexed constructor from `{...}` list init.
        struct IndexedTag {};

        /// @brief Construct a reachability index using a caller-owned theorem index map.
        /// @details Shared private constructor behind `fromTheoremIndex` and the vector overload.
        /// @param node Extracted graph, premises, and target expression.
        /// @param theoremIndex Map from theorem string to its position in the batch theorem list.
        /// @return Constructed graph index with stable local expression and derivation indices.
        CompressorReachability(const CompressorNode& node,
                               const std::unordered_map<std::string, std::size_t>& theoremIndex,
                               IndexedTag);

        // Head first, then the node's settlers.
        std::vector<std::size_t> targets_;
        std::vector<std::vector<std::size_t>> consumers_;
        std::vector<std::size_t> derivationHeads_;
        std::vector<std::size_t> dependencyCounts_;
        std::vector<std::size_t> initialAlive_;
        std::vector<std::pair<std::string, std::size_t>> theoremSeeds_;
    };


    /// @brief Post-proof redundancy eliminator — drops theorems that are
    /// derivable from the rest.
    ///
    /// @details
    /// The compressor runs after the main prover stage on the full set of
    /// proved theorems. For each theorem it runs the prover one more time
    /// (Phase 1) to extract a `CompressorNode` whose graph captures every
    /// alternative derivation path of the theorem's head. Phase 2 then
    /// performs greedy multi-pass redundancy elimination: a theorem is
    /// "dead" if it can be removed without breaking any extracted theorem's
    /// derivability. Survivors form the output set, which becomes the
    /// authoritative `files/theorems/theorems.txt` content — the
    /// regression-claim source of truth for the run.
    ///
    /// Determinism is non-negotiable: `std::stable_sort` orders the
    /// theorem list before the elimination pass so the kill order is
    /// reproducible across runs (see OPEN-13 in the SwDD).
    ///
    /// @see [`CompressorNode`](#compressornode) — per-LB graph type.
    /// @see `docs/agentic_swdd/10_pipeline/05_compressor.md` — full pipeline-stage
    ///      chapter.
    class Compressor {
    public:
        /// @brief Construct a compressor over an existing
        /// `Prover` and the full theorem list.
        /// @param analyzer    Prover instance that provides the hash-engine
        ///                    state for Phase 1.
        /// @param all_theorems Full set of proved theorems (raw MPL).
        /// @param theoremsFolder The batch's configured theorems folder;
        ///                    Phase 2 appends the removed theorems to its
        ///                    `compressed_out_theorems.txt`.
        Compressor(Prover& analyzer,
               const std::vector<std::string>& all_theorems,
               const std::filesystem::path& theoremsFolder);

        /// @brief Run Phase 1 (graph extraction) + Phase 2 (greedy
        /// redundancy elimination).
        /// @return The essential (surviving) theorem strings, in
        ///         lexicographic order after expansion.
        std::vector<std::string> run();

    private:
        Prover&            analyzer;
        std::vector<std::string>       all_theorems;
        std::filesystem::path          theoremsFolder;
        std::vector<CompressorNode>    extracted_graphs;  // N graphs
        // One graph per exclusion step of every or theorem
        // (D-712).
        std::vector<CompressorNode>    exclusion_graphs;

        // Maps compact form back to original expanded form from globalTheoremList
        std::unordered_map<std::string, std::string> compactToExpanded;

        /// @brief Phase 1 — extract per-LB proof graphs by running the
        /// prover one more time and walking each LB's exprOriginMap.
        /// @details Populates `extracted_graphs` with one
        ///          [`CompressorNode`](#compressornode) per theorem.
        void runPhase1();

        /// @brief Phase 2 — greedy multi-pass redundancy elimination.
        /// @details Each pass walks the theorem list in stable order,
        ///          tests each theorem for being killable (i.e. all
        ///          heads still derivable without it), and kills
        ///          survivors that pass. Repeats until a fixed point.
        /// @return Surviving theorem texts.
        std::vector<std::string> runPhase2();

    };

} // namespace gl
