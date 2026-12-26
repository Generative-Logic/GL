/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
namespace gl {
/// @brief Detect the existing theorem shapes requiring a variable-copy witness.
/// @details Pure shape queries retain premise order, anchor exclusions and the original copy-variable selection.
class VariableCopyDetector {
public:
/// @brief Detect the antisymmetry conjecture shape and name the
    ///        variable to duplicate — the fourth variable-copy trigger.
    ///
    /// @details
    /// An antisymmetry-shaped conjecture carries two positive premises of
    /// the same operator whose argument lists are equal except exactly two
    /// positions holding the same two arguments swapped
    /// (`P[..,x,..,y,..]` / `P[..,y,..,x,..]`), with an equality head over
    /// exactly that argument pair. Proving such a head forces downstream
    /// rule instances to bind two template-distinct slots to one name —
    /// the collision pattern the exact normalized-key request match cannot
    /// assemble. The cure is a dead-end variable-copy axiom
    /// `(=[x,x_copy])` at the innermost premise LB: the equivalence class
    /// then generates all-distinct statement variants and the standard
    /// machinery (demand markers, witness revival, rule firings) closes
    /// the proof.
    ///
    /// This function is the pure detection half: it scans every ordered
    /// pair of chain elements for the shape and, on the first match,
    /// reports the swapped argument that appears first left-to-right in
    /// the earlier premise — the variable the caller duplicates. Both
    /// verdicts are defined results of the detection contract (most
    /// conjectures simply do not have the shape).
    ///
    /// @param chain      The disintegrated premise chain of the conjecture
    ///                   (raw element strings, e.g.
    ///                   `"(preorder[1,4,7,8])"`).
    /// @param head       The conjecture head (e.g. `"(=[7,8])"`).
    /// @param copyVarOut On detection, the variable to duplicate (the
    ///                   swapped argument at the earlier mismatch position
    ///                   of the earlier element); untouched otherwise.
    /// @return True iff the antisymmetry shape was detected.
    /// @see ProofGridBuilder::recordTheoremSeeding — the deposit site;
    ///      IntegrationProcessor::checkNecessityForEquality — variable-copy
    ///      emission site using the `variableCopy` origin contract.
static bool detectAntisymmetryCopyVar(const std::vector<std::string>& chain,
                                   const std::string& head,
                                   std::string& copyVarOut);
/// @brief Detect the output-collision conjecture shape and name the
    ///        variable to duplicate — the fifth variable-copy trigger.
    ///
    /// @details
    /// Two positive premises of the same operator carrying the same name
    /// in the operator's single output slot while their input slots
    /// differ (every other slot byte-equal) — the MPL encoding of an
    /// equality between two compound terms. The caller deposits the
    /// dead-end axiom `(=[r,r_copy])` at the SECOND colliding premise LB
    /// so the equivalence class can generate the all-distinct statement
    /// variants request matching needs while foreign conjectures sharing
    /// only the first colliding premise as a chain prefix never receive
    /// the copy. The gate is exactly-two premises by design; a third
    /// premise matching the same signature suppresses it, and an
    /// anchor-argument shared name never fires (theory constant — the
    /// I-24 analogue). Full contract at the definition.
    ///
    /// @param chain         Disintegrated premise chain of the conjecture.
    /// @param coreMap       Compiled operator configurations (slot
    ///                      classification source).
    /// @param copyVarOut    On detection, the shared output name;
    ///                      untouched otherwise.
    /// @param firstIndexOut On detection, the chain index of the second
    ///                      colliding premise (the deposit LB); untouched
    ///                      otherwise.
    /// @return True iff the output-collision shape was detected.
    /// @see gl::detectAntisymmetryCopyVar — sibling trigger sharing the
    ///      `variableCopy` deposit contract;
    ///      ProofGridBuilder::recordTheoremSeeding — the deposit site.
static bool detectOutputCollisionCopyVar(const std::vector<std::string>& chain,
                                      const ce::CoreExpressionMap& coreMap,
                                      std::string& copyVarOut,
                                      std::size_t& firstIndexOut);
/// @brief Detect the defined-set conjecture shape and name the number to
    ///        duplicate — the sixth variable-copy trigger
    ///        (D-599).
    ///
    /// @details
    /// The head is a property of one set D: D is the head's only argument
    /// besides the anchor's, at an input slot of the head's predicate. A
    /// positive premise defines D from one number n: D sits at a uniquely
    /// definable slot of that premise typed as a set of numbers (`P(1)`),
    /// and n is the premise's only other argument outside the anchor at an
    /// input slot typed as a number (`(1)`) — I1's `divisorSet[N,+,*,2,n,D]`
    /// with head `hasMinimum[N,+,D]`. A proof about D's members then
    /// applies rules at n with two of their variables bound to n (n ≤ n,
    /// n ∣ n for n ∈ D), which the exact normalized-key match cannot
    /// assemble while rule multiplication is off. The caller deposits the
    /// dead-end axiom `(=[n,n_copy])` at the innermost premise LB, and the
    /// equivalence class supplies the second name.
    ///
    /// Both verdicts are defined results of the detection contract; most
    /// conjectures do not have the shape.
    ///
    /// @param chain      Disintegrated premise chain of the conjecture, the
    ///                   anchor premise included.
    /// @param head       The conjecture head, possibly negated.
    /// @param coreMap    Compiled operator configurations (slot
    ///                   classification and definition sets).
    /// @param copyVarOut On detection, the number n to duplicate; untouched
    ///                   otherwise.
    /// @return True iff the defined-set shape was detected.
    /// @see gl::detectAntisymmetryCopyVar, gl::detectOutputCollisionCopyVar —
    ///      sibling triggers sharing the `variableCopy` deposit contract;
    ///      ProofGridBuilder::recordTheoremSeeding — the deposit site.
static bool detectDefinedSetCopyVar(const std::vector<std::string>& chain,
                                    const std::string& head,
                                    const ce::CoreExpressionMap& coreMap,
                                    std::string& copyVarOut);
    /// @brief The variables one positive atom of a conjecture holds at two
    ///        number slots — the eighth variable-copy trigger
    ///        (D-775).
    ///
    /// @details
    /// A4's premises r·r = d and q·q = e hold r and q twice. A rule that
    /// reads such a fact through two of its variables needs the value under
    /// two names, because the exact normalized-key match binds distinct rule
    /// variables only to distinct names: the bracket lemma X* binds a and c
    /// to r and b and d to q. The caller deposits the dead-end axiom
    /// `(=[v,v_copy])` at the innermost premise LB for every returned v, and
    /// the equivalence class supplies the second name.
    ///
    /// The scan covers every premise of @p chain and @p head. It skips negated
    /// atoms, the anchor premise and equalities, and never returns an argument
    /// of the anchor. A number slot is a slot whose definition set in the
    /// atom's configuration is `(1)`; an atom without a configuration has no
    /// number slot. Every variable that one atom holds at two number slots is
    /// returned once.
    ///
    /// @param chain   Disintegrated premise chain of the conjecture, the
    ///                anchor premise included.
    /// @param head    The conjecture head, possibly negated.
    /// @param coreMap Compiled operator configurations (definition sets).
    /// @return The variables to copy in the order of their first repeated
    ///         occurrence (chain first, then the head); empty when no atom
    ///         repeats a variable at number slots.
    /// @see detectDefinedSetCopyVar — the sibling innermost-LB trigger;
    ///      ProofGridBuilder::recordTheoremSeeding — the deposit site.
static std::vector<std::string> repeatedNumberSlotCopyVariables(const std::vector<std::string>& chain,
                                                                const std::string& head,
                                                                const ce::CoreExpressionMap& coreMap);

    /// @brief Fixed-constant copy names split by whether a premise or only the
    ///        head triggers each name.
    ///
    /// @details
    /// Separates the names returned by `fixedConstantCopyVariables` into two
    /// disjoint ordered lists: `premise` holds names whose first occurrence
    /// appears at an element slot of a premise in `chain`, and `headOnly` holds
    /// names triggered solely by `head`. Callers keep `premise` first names on
    /// the innermost premise block (shared descendants inherit the triggering
    /// premise) while scoping `headOnly` first names off shared premise blocks
    /// so unrelated descendant conjectures do not pull them via mail.
    ///
    /// @see fixedConstantCopyVariablesBySource, fixedConstantCopyVariables,
    ///      ProofGridBuilder::recordTheoremSeeding.
    struct FixedConstantCopies {
        /// @brief Names triggered by at least one positive premise in `chain`,
        ///        in first-occurrence order.
        std::vector<std::string> premise;
        /// @brief Names triggered only by `head` (absent from `premise`), in
        ///        first-occurrence order.
        std::vector<std::string> headOnly;
    };

    /// @brief Return fixed-constant copy names grouped into premise-triggered
    ///        and head-only lists.
    ///
    /// @details
    /// Scans every premise of @p chain first into `premise`, then scans @p head
    /// into `headOnly`, skipping any name already present in either list. The
    /// same atom rules, anchor exclusions, slot-type assertions, and per-slot
    /// `_copy` suffixes of `fixedConstantCopyVariables` apply (D-776, D-877).
    /// When @p compiled is non-null, positive flat compiled conjunctions
    /// (`category == "and"`) are iteratively unfolded (zero recursion) so
    /// fixed-and-combinable `(1)` anchor constants exposed by their positive
    /// flat conjuncts are detected as well
    /// (`D-1226`). Concatenating
    /// `premise` followed by `headOnly` equals the exact output of
    /// `fixedConstantCopyVariables`.
    ///
    /// @param chain    Disintegrated premise chain of the conjecture, the
    ///                 anchor premise included.
    /// @param head     The conjecture head, possibly negated.
    /// @param coreMap  Compiled operator configurations (definition sets).
    /// @param compiled Optional compiled definitions map used to unfold
    ///                 positive flat `and` entities iteratively.
    /// @return Disjoint premise-triggered and head-only copy-name vectors.
    /// @see FixedConstantCopies, fixedConstantCopyVariables,
    ///      ProofGridBuilder::recordTheoremSeeding.
static FixedConstantCopies fixedConstantCopyVariablesBySource(const std::vector<std::string>& chain,
                                                              const std::string& head,
                                                              const ce::CoreExpressionMap& coreMap,
                                                              const CompiledExpressionMap* compiled = nullptr);

    /// @brief The anchor constants one atom holds both at a fixed element slot
    ///        and at an element slot — the ninth variable-copy trigger
    ///        (D-776).
    ///
    /// @details
    /// A definition such as `power[N,i0,s,+,*,i1,a,n,p]` carries the
    /// anchor's 0 and 1 as fixed element parameters: slots typed `(1)` whose
    /// combinable flag is off. Every rule over such an atom names the same
    /// constants at those slots, and the exact normalized-key match binds
    /// distinct rule variables only to distinct names, so no rule binds one of
    /// its variables at an element slot of the atom to one of those constants.
    /// The copied anchor cannot serve here: a fact's fixed slots keep the
    /// constants. Row E1 of ENT2, a¹ = p, holds 1 at the exponent and at
    /// `power`'s `i1`. The caller deposits the dead-end axiom `(=[c,c_copy])`
    /// at the innermost premise LB for every returned c; the equivalence class
    /// supplies the variants, and the class closure keeps the constants in the
    /// fixed slots (D-774).
    ///
    /// The scan covers every premise of @p chain and @p head. It skips negated
    /// atoms, the anchor premise, equalities and atoms without a configuration.
    /// It returns every anchor argument that one atom holds at one of its
    /// fixed element slots and also at a slot typed `(1)` whose combinable flag
    /// is on, in the order of those element slots; each name is returned once.
    /// A further element slot of the same atom holding that constant returns
    /// the constant with one `_copy` per earlier such slot, so every
    /// occurrence has a name of its own (E6's 0⁹ = 0: `2` and `2_copy`)
    /// (D-877). Delegates to `fixedConstantCopyVariablesBySource` and returns
    /// `premise` followed by `headOnly`.
    ///
    /// @param chain    Disintegrated premise chain of the conjecture, the
    ///                 anchor premise included.
    /// @param head     The conjecture head, possibly negated.
    /// @param coreMap  Compiled operator configurations (definition sets).
    /// @param compiled Optional compiled definitions map used to unfold
    ///                 positive flat `and` entities iteratively.
    /// @return The anchor arguments to copy, in the order of their first
    ///         element-slot occurrence (chain first, then the head); empty
    ///         when no atom holds one at both kinds of slot.
    /// @see repeatedNumberSlotCopyVariables — the eighth trigger, which never
    ///      returns an anchor argument; fixedConstantCopyVariablesBySource;
    ///      ProofGridBuilder::recordTheoremSeeding — the deposit site.
static std::vector<std::string> fixedConstantCopyVariables(const std::vector<std::string>& chain,
                                                           const std::string& head,
                                                           const ce::CoreExpressionMap& coreMap,
                                                           const CompiledExpressionMap* compiled = nullptr);

    /// @brief The anchor constants a premise holds as the partner of an
    ///        instance of the multiplication catcher's bound — the
    ///        bound-partner variable-copy trigger
    ///        (D-1017).
    ///
    /// @details
    /// A strong step block on n installs the multiplication catcher, whose
    /// bound x·m = n (the anchor's multiplication) states the hypothesis below
    /// n. A premise such as `even[N,*,2,n]`, "there is i with i·2 = n", states
    /// an instance of that bound itself: its witness at one input place, an
    /// anchor constant c at the other. Where the hypothesis stands at the
    /// witness, the bound's partner is c, and the rule fixes c (the catcher's
    /// `u_` constants, every theorem's anchor premise), while the exact
    /// normalized-key match binds distinct rule variables only to distinct
    /// names; the copied anchor cannot serve, because definitions such as
    /// `power` cite the anchor's constants at fixed slots (D-776). So c needs
    /// a second name in the strong step block. The caller deposits the
    /// dead-end axiom `(=[c,c_copy])` there for every returned c.
    ///
    /// Only the multiplication form is read; the sum bound m + x = n of the
    /// hypothesis (an order premise c ≤ n, "some p with c + p = n") gives
    /// nothing. The anchor's zero and one never qualify: the catcher's bound
    /// has m ≠ n, and in the step block n is a successor, not 0, so x = 1
    /// (m = n) and x = 0 (n = 0) cannot be its partner.
    ///
    /// The scan reads each premise P of @p chain in order. It skips negated
    /// premises, the anchor premise and equalities. P's compiled definition
    /// (@p compiled, by P's core) must be an existence (`category` `existence`)
    /// over exactly one bound variable: exactly one argument name of its
    /// elements is no parameter of its signature. An element of that
    /// definition qualifies when it is a positive instance of the bound's
    /// relation `in3`, its operator argument is P's argument @p timesName, its
    /// output argument is P's argument @p inductionVariable, and of its two
    /// input arguments one is the bound variable and the other a parameter
    /// that P fills with an argument c of the anchor premise at a slot P's
    /// configuration types `(1)` (either input place: `even[N,*,2,n]` and
    /// `preorder[N,*,c,n]`, "c divides n"). The slots of `in3` are read from
    /// its configuration (two inputs, one output, the remaining slot the
    /// operator). The anchor's zero and one are left out. Each c is returned
    /// once, in chain order. A premise without a
    /// compiled definition gives nothing, as in the sibling triggers; a compiled
    /// existence always has its configuration (asserted).
    ///
    /// @param chain             Disintegrated premise chain of the conjecture,
    ///                          the anchor premise included (asserted).
    /// @param inductionVariable The strong triad's variable n (nonempty).
    /// @param timesName         The anchor's multiplication argument, as
    ///                          `AnchorScopeQueries::findTimesArgNameFromAnchor`
    ///                          reads it for the catcher's bound (nonempty).
    /// @param zeroName          The anchor's zero, as
    ///                          `AnchorScopeQueries::findZeroArgNameFromAnchor`
    ///                          reads it for the hypothesis (nonempty).
    /// @param oneName           The anchor's one, as
    ///                          `AnchorScopeQueries::findOneArgNameFromAnchor`
    ///                          reads it (nonempty).
    /// @param coreMap           Compiled operator configurations (`in3`'s
    ///                          slots asserted present; definition sets).
    /// @param compiled          Compiled definitions by core name.
    /// @return The anchor constants to copy, each once, in chain order; empty
    ///         when no premise states such a bound instance.
    /// @see fixedConstantCopyVariables — the D-776 trigger whose further names
    ///      the same step block receives (D-878);
    ///      ProofGridBuilder::createStrongAuxyImplication — the catcher's bound;
    ///      ProofGridBuilder::recordTheoremSeeding — the deposit site.
static std::vector<std::string> boundPartnerCopyVariables(const std::vector<std::string>& chain,
                                                          const std::string& inductionVariable,
                                                          const std::string& timesName,
                                                          const std::string& zeroName,
                                                          const std::string& oneName,
                                                          const ce::CoreExpressionMap& coreMap,
                                                          const CompiledExpressionMap& compiled);

/// @brief Detect a number-typing premise directly below the anchor and name
    ///        the number to duplicate — the number-typing variable-copy
    ///        trigger (D-768).
    ///
    /// @details
    /// The premise right after the anchor premise is the positive typing
    /// `(in[v,N])`, N the anchor's first argument (its set of numbers) and v
    /// no anchor argument. Its premise LB is the root every lemma about an
    /// arbitrary number v shares, and a lemma about v uses identity instances
    /// at v (v + 0 = v, 1 · v = v): definitions and theorems state them with
    /// two variables joined by an equality, and rule variables bind only
    /// distinct names, so v needs a second name. The caller deposits the
    /// dead-end axiom `(=[v,v_copy])` at that premise LB, and mail carries it
    /// into every lemma below it, their induction and contradiction blocks
    /// included. A typing premise further down the chain is not a root of
    /// that kind and receives nothing.
    ///
    /// Both verdicts are defined results of the detection contract.
    ///
    /// @param chain      Disintegrated premise chain of the conjecture, the
    ///                   anchor premise first (asserted).
    /// @param copyVarOut On detection, the number v to duplicate; untouched
    ///                   otherwise.
    /// @return True iff the chain's second premise types a number v in N.
    /// @see detectDefinedSetCopyVar — a trigger at the innermost premise LB;
    ///      ProofGridBuilder::recordTheoremSeeding — the deposit site, the
    ///      chain walk at the typing premise.
static bool detectNumberTypingCopyVar(const std::vector<std::string>& chain,
                                      std::string& copyVarOut);
    /// @brief The partners of a strong triad's variable n: the other
    ///        induction variables typed in n's set
    ///        (D-737).
    ///
    /// @details
    /// A strong step block on n installs a hypothesis that holds for every
    /// value below n and leaves every other induction variable universal. A
    /// partner p typed in the same set as n may be needed at n itself
    /// (Euclid's step: gcd(a, b) from the hypothesis at (b, a mod b)), and the
    /// hypothesis names n as its fixed bound, so the exact normalized-key match
    /// never binds p to n. The step block therefore installs, for each
    /// partner, the strong hypothesis with that partner written as n.
    ///
    /// The test reads the chain's positive typings `(in[v,S])`: n is typed in
    /// a set S, and every other induction variable typed in the same S is a
    /// partner.
    ///
    /// @param chain              Disintegrated premise chain of the
    ///                           conjecture, the anchor premise included.
    /// @param inductionVariable  The strong triad's variable n.
    /// @param inductionVariables Every induction variable of the conjecture
    ///                           (its digit arguments), n included (asserted).
    /// @return The partners in the order of @p inductionVariables; empty when
    ///         n is untyped or no other variable shares its set.
    /// @see mergePartnerIntoInductionVariable,
    ///      ProofGridBuilder::recordTheoremSeeding.
static std::vector<std::string> strongPartners(const std::vector<std::string>& chain,
                                               const std::string& inductionVariable,
                                               const std::set<std::string>& inductionVariables);

    /// @brief One element of the strong hypothesis with a partner written as
    ///        the induction variable n
    ///        (D-737).
    ///
    /// @details
    /// Every argument occurrence of @p partner becomes `u_<n>`, the fixed
    /// spelling the strong hypothesis gives n (`replaceKeysToString`, token
    /// boundaries only). Applied to every premise and the head of the strong
    /// hypothesis, it gives the hypothesis's instance at partner = n, which the
    /// exact normalized-key match cannot reach from the hypothesis itself.
    ///
    /// @param element           A premise or the head of the strong hypothesis.
    /// @param partner           The partner variable (asserted nonempty).
    /// @param inductionVariable The strong triad's variable n (asserted
    ///                          nonempty, distinct from @p partner).
    /// @return The element with the partner written as `u_<n>`.
    /// @see strongPartners.
static std::string mergePartnerIntoInductionVariable(const std::string& element,
                                                     const std::string& partner,
                                                     const std::string& inductionVariable);

    /// @brief The induction variables whose values the base case of an
    ///        induction on n receives two more names of — the seventh
    ///        variable-copy trigger (D-736).
    ///
    /// @details
    /// The base case n = 0 builds the head's witnesses at the values of the
    /// head's other arguments: gcd(a, 0) = a takes the witness g = a, and the
    /// coefficient construction a·1 = u takes u = a as well. Such a
    /// construction binds three distinct rule variables to one value, while
    /// the exact normalized-key match binds rule variables only to distinct
    /// names, so the value needs three names in the zero block. The caller
    /// deposits `(=[d,d_copy])` and `(=[d_copy,d_copy_copy])` for every
    /// returned variable d.
    ///
    /// Only a head that is constructed through flattened integration
    /// implications triggers: a positive head whose compiled integration set
    /// holds a `Flat` or `DisjunctFlat` rule (D-352). A relation such as `≤`
    /// or `∣` (one-level existence, no flat rule), an atomic or OR head and a
    /// negated head receive no copies. Both verdicts are defined results of
    /// the detection contract.
    ///
    /// @param head               The conjecture head, possibly negated.
    /// @param headEntity         The compiled entity of the head's core
    ///                           expression, or nullptr when the core has none.
    /// @param inductionVariable  The triad's variable n.
    /// @param inductionVariables Every induction variable of the conjecture
    ///                           (its digit arguments), n included (asserted).
    /// @return The other induction variables that are arguments of the head,
    ///         in the order of @p inductionVariables; empty when the head does
    ///         not trigger.
    /// @see detectDefinedSetCopyVar — the defined-set trigger (D-599);
    ///      ProofGridBuilder::recordTheoremSeeding — the deposit site.
static std::vector<std::string> baseCaseCopyVariables(const std::string& head,
                                                      const LogicalEntity* headEntity,
                                                      const std::string& inductionVariable,
                                                      const std::set<std::string>& inductionVariables);
};
}
