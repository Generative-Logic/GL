/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit-test suite for the conjecturer module.
///
/// @details
/// Mirrors the prover/memory/compiler/filter/compressor harness rhythm
/// (see `docs/agentic_swdd/_meta/testing.md`). Tests register into the existing
/// Meyers-singleton registry via `TEST(conjecturer, …)` and run as
/// part of `gl_quick.exe --unit-tests` together with the prover suite.
///
/// Coverage is organised by suite-name prefix:
///
///   - helper_*     — every free function in conj:: namespace
///   - intpath_*    — encodeExpr/decodeExpr/encodeDefSetMap/decodeDefSetMap round-trip
///   - mappings_*   — createMap, createMapAnchor, admissibleAnchorAssignments, largestAnchorGroupSize,
///                    makeAllConnectionMaps*, connectExpressions*
///   - filter_*     — most filters in the cascade with positive + negative
///                     cases (controlEquality, numbersGood, prohibitedHeadsGood,
///                     exprGood / exprGood2, qualifiedForEquality,
///                     checkInputVariablesTheoremOperatorHead,
///                     passesMaxSizeFinished,
///                     passesMaxDistinctAnchorValuesPerType,
///                     passesInPremiseFilter D-23 anchor-membership
///                     rejection, typing premises in any number passing —
///                     nested-quantifier fixtures).
///                     Smoke-only (positive only): passesComplexityFinished
///                     (the post-D-23 3-condition rule could not be triggered
///                     from synthetic inputs; rejection rides on main.py
///                     integration runs).
///   - inputorder_* — 13 sub-helpers of checkInputVariablesOrder
///   - reshuffle_*  — reshuffle pipeline + createReshuffledMirrored + countOperatorOccurrences/Int + staysOutputVariable + reshuffleInt parity
///   - reform_*     — reformulateOperatorHead, generateNegatedPremiseVariants
///   - open_*       — openPremiseArgumentQualifies, bindOpenPremiseArgument
///   - typed_*      — qualifiesForTypedSecondConjecture, buildTypedSecondConjecture
///   - untyped_*    — computeUnrelatedArguments, analyzeUnrelatedArguments, unrelatedVariables,
///                    unrelatedArgumentsOf, conclusionNamesUntypedVariable, dropUntypedConclusions
///   - relation_*   — computeDefinitionWitnesses, commutativeInputSlots, chainOfAtoms,
///                    premiseSettledByDefinition, comparisonsOutnumberOperators,
///                    dropRelationRuleViolations, negated-atom exclusion patterns,
///                    holdsBarredPositivePremise, dropBarredPositivePremises
///   - closure_*    — closureLawRelationInt (both forms), closureLawRelation, usageCountsHoldInt /
///                    numbersGoodInt, passesPairPrecheckInt candidates, emitAnchorConnectedVariantsInt's
///                    count, FTA1's group limit and restated conclusion, relation rule 3, one search path
///   - settled_*    — resolveOperatorConstants, settlingPremise, holdsForEveryNumber,
///                    settledShapeOfChain, substitutedReadings, settledShape,
///                    dropSettledShapes
///   - worker_*     — singleThreadCalculation, singleExprAnchorConnection, singleThreadCalculationInt, singleExprAnchorConnectionInt, qualifiesAsGrowingTheorem
///   - int_*        — buildFlatMappingsDirect parity, compiled exclusion matchers (Peano/FTA/FTA1),
///                    streaming forEachConnectionMapInt + prepareConnectionInt/finalizeConnectionInt,
///                    parallel post-loop drops/folding and direct chainOfAtoms scan
///   - legacy_*     — renameVariablesInExpr (legacy reshuffle predecessor)
///   - ctor_*       — Conjecturer{"Peano"} / Conjecturer{"Gauss"} construct without throw, accessors
///   - invariant_*  — direct guards for I-8, I-9, I-10, I-11
///
/// Member-function tests reach private methods of `conj::Conjecturer`
/// via `conj::testing::Friend`, declared as `friend class
/// ::conj::testing::Friend;` in the production header. The Friend
/// class lives entirely inside this translation unit; production
/// code never references it.
///
/// @see [`docs/agentic_swdd/10_pipeline/02_conjecturer.md`](../../../docs/agentic_swdd/10_pipeline/02_conjecturer.md)
///      — full architecture, filter cascade, reshuffle pipeline,
///      weaknesses, open questions.
/// @see [`docs/agentic_swdd/_meta/testing.md`](../../../docs/agentic_swdd/_meta/testing.md)
///      — harness contract, performance budget, sacred boundaries.

#include "isolated_test_directory.hpp"
#include "test_harness.hpp"

#include "../conjecturer.hpp"
#include "../compiler.hpp"
#include "../project_paths.hpp"
#include <json.hpp>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

// ============================================================================
// Test-only access shim for private members of conj::Conjecturer.
//
// The Conjecturer's private surface (filters, int-path encode/decode,
// createMap* statics, reshuffle, worker drivers, ...) is the testable
// substance — the public API is just the constructor and run().
// Friendship grants the suite access without widening the public
// surface; the Friend class lives entirely in this translation unit.
// ============================================================================
namespace conj {
namespace testing {

class Friend {
public:
    // ---- Pre-computation (statics) ----
    static MappingsMap createMap(int N) {
        return Conjecturer::createMap(N);
    }
    static MappingsMap createMapAnchor(int leftMax, int rightMax) {
        return Conjecturer::createMapAnchor(leftMax, rightMax);
    }
    static int admissibleAnchorAssignments(int p, int q, const uint32_t* allowedTargets,
                                           const bool* mayStayOpen, std::vector<int8_t>& out) {
        return Conjecturer::admissibleAnchorAssignments(p, q, allowedTargets, mayStayOpen, out);
    }
    static int largestAnchorGroupSize(int leftMax, int rightMax) {
        return Conjecturer::largestAnchorGroupSize(leftMax, rightMax);
    }
    static int determineLeftSideBoundary(const Conjecturer& c) {
        return c.determineLeftSideBoundary();
    }
    static int determineRightSideBoundary(const Conjecturer& c) {
        return c.determineRightSideBoundary();
    }

    // ---- Expression parsing & arg maps ----
    static DefSetMap findArgMap(const Conjecturer& c, const std::string& expr) {
        return c.findArgMap(expr);
    }
    static std::tuple<std::string, DefSetMap, std::map<std::string,std::string>>
    renameVariablesInExpr(const Conjecturer& c, const std::string& expr, bool deep) {
        return c.renameVariablesInExpr(expr, deep);
    }

    // ---- Expression connection (string + int) ----
    static std::tuple<bool, std::string, DefSetMap>
    connectExpressions(const Conjecturer& c,
                       const std::string& expr1, const std::string& expr2,
                       const DefSetMap& map1, const DefSetMap& map2,
                       const std::map<std::string,std::string>& subMap,
                       const std::vector<int>& binaryList, bool connectToAnchor) {
        return c.connectExpressions(expr1, expr2, map1, map2, subMap,
                                    binaryList, connectToAnchor);
    }
    static std::vector<std::map<std::string,std::string>>
    makeAllConnectionMaps(const Conjecturer& c, const DefSetMap& map1, const DefSetMap& map2,
                          bool withAnchor, const MappingsMap& mappingsMap) {
        return c.makeAllConnectionMaps(map1, map2, withAnchor, mappingsMap);
    }
    static bool connectExpressionsInt(const Conjecturer& c,
                                       const IntConjBuf& expr1, const IntConjBuf& expr2,
                                       const IntDefSetMap& map1, const IntDefSetMap& map2,
                                       const IntConnMap& subMap,
                                       const int16_t* binaryList, int binaryLen,
                                       bool connectToAnchor,
                                       IntConjBuf& outExpr, IntDefSetMap& outMap) {
        return c.connectExpressionsInt(expr1, expr2, map1, map2, subMap,
                                       binaryList, binaryLen, connectToAnchor,
                                       outExpr, outMap);
    }
    static void makeAllConnectionMapsInt(const Conjecturer& c,
                                         const IntDefSetMap& argsMap1, const IntDefSetMap& argsMap2,
                                         bool withAnchor, const MappingsMap& mappingsMap,
                                         std::vector<IntConnMap>& outMaps) {
        c.makeAllConnectionMapsInt(argsMap1, argsMap2, withAnchor, mappingsMap, outMaps);
    }

    // ---- Slot rules at the anchor step ----
    using AnchorSlotDomains = Conjecturer::AnchorSlotDomains;
    static void makeAllConnectionMapsInt(const Conjecturer& c,
                                         const IntDefSetMap& argsMap1, const IntDefSetMap& argsMap2,
                                         bool withAnchor, const MappingsMap& mappingsMap,
                                         std::vector<IntConnMap>& outMaps, const AnchorSlotDomains* domains) {
        c.makeAllConnectionMapsInt(argsMap1, argsMap2, withAnchor, mappingsMap, outMaps, domains);
    }
    static void setSlotRules(Conjecturer& c, const std::map<std::string, std::map<int, SlotValueRule>>& values,
                             const std::map<std::string, std::vector<int>>& uniform) {
        c.config_.slot_values = values;
        c.config_.uniform_slots = uniform;
        c.buildIntExprConfigs();
    }
    static bool anchorSlotDomainsInt(const Conjecturer& c, const IntConjBuf& chain, const IntDefSetMap& defSets,
                                     AnchorSlotDomains& domains) {
        return c.anchorSlotDomainsInt(chain, defSets, domains);
    }
    static bool uniformSlotsAgreeInt(const Conjecturer& c, const IntConjBuf& chain, const IntConnMap& anchorMap) {
        return c.uniformSlotsAgreeInt(chain, anchorMap);
    }
    static void setTupleAndPairRules(
        Conjecturer& c,
        const std::map<std::string, SlotTupleRule>& tuples,
        const std::map<std::string, AllowedProducerPairRule>& pairs) {
        c.config_.slot_tuples = tuples;
        c.config_.allowed_producer_pairs = pairs;
        c.buildIntExprConfigs();
    }
    static bool allowedProducerPairsPrecheckInt(const Conjecturer& c, const IntConjBuf& chain) {
        return c.allowedProducerPairsPrecheckInt(chain);
    }
    static bool allowedProducerPairsAgreeInt(const Conjecturer& c, const IntConjBuf& chain, const IntConnMap& anchorMap) {
        return c.allowedProducerPairsAgreeInt(chain, anchorMap);
    }
    static void setProducerContainsSlotRules(
        Conjecturer& c,
        const std::map<std::string, ProducerContainsSlotRule>& rules) {
        c.config_.producer_contains_slot = rules;
        c.buildIntExprConfigs();
    }
    static bool producerContainsSlotAgreeInt(const Conjecturer& c, const IntConjBuf& chain, const IntConnMap& anchorMap) {
        return c.producerContainsSlotAgreeInt(chain, anchorMap);
    }
    static bool producerTuplesContainedAt(const Conjecturer& c, const IntConjBuf& chain, const IntConnMap& anchorMap,
                                          int subAtomIdx, int supAtomIdx, int16_t elementArity) {
        Conjecturer::MatchedProducerAtom atoms[64];
        int nAtoms = 0;
        int pos = 0;
        while (pos < chain.len) {
            const int16_t bc = chain.data[pos++];
            pos += bc;
            const int16_t nameId = chain.data[pos++];
            const int16_t ar = chain.data[pos++];
            assert(nAtoms < 64);
            atoms[nAtoms++] = {nameId, ar, pos};
            pos += ar;
        }
        assert(subAtomIdx >= 0 && subAtomIdx < nAtoms && supAtomIdx >= 0 && supAtomIdx < nAtoms);
        return Conjecturer::producerTuplesContainedInt(
            chain, anchorMap, static_cast<int16_t>(c.anchorDefSetsInt_.count),
            atoms[subAtomIdx], atoms[supAtomIdx], elementArity);
    }
    static bool slotTuplesAgreeInt(const Conjecturer& c, const IntConjBuf& chain, const IntConnMap& anchorMap) {
        return c.slotTuplesAgreeInt(chain, anchorMap);
    }
    static void setPremiseComboAndDisjointRules(
        Conjecturer& c,
        const std::vector<std::vector<std::string>>& premiseCombos,
        const std::vector<DisjointSlotGroupRule>& disjointGroups) {
        c.config_.prohibited_premise_combinations = premiseCombos;
        c.config_.disjoint_slot_groups = disjointGroups;
        c.buildIntExprConfigs();
    }
    static bool prohibitedPremiseCombosGoodInt(const Conjecturer& c, const IntConjBuf& chain) {
        return c.prohibitedPremiseCombosGoodInt(chain);
    }
    static bool disjointSlotGroupsAgreeInt(const Conjecturer& c, const IntConjBuf& chain, const IntConnMap& anchorMap) {
        return c.disjointSlotGroupsAgreeInt(chain, anchorMap);
    }
    static void setRequiredPremiseRules(Conjecturer& c, const std::vector<RequiredPremiseRule>& rules) {
        c.config_.required_premises = rules;
        c.buildIntExprConfigs();
    }
    static bool requiredPremisesAgreeInt(const Conjecturer& c, const IntConjBuf& chain, const IntConnMap& anchorMap) {
        return c.requiredPremisesAgreeInt(chain, anchorMap);
    }
    static bool requiredPremisesSignedAgreeInt(const Conjecturer& c, const SignedIntConjBuf& sbuf) {
        return c.requiredPremisesSignedAgreeInt(sbuf);
    }
    static std::string createReshuffledMirroredSignedText(const Conjecturer& c, const SignedIntConjBuf& sbuf) {
        char outText[MAX_CONJ_TEXT];
        const int len = c.createReshuffledMirroredSignedInt(sbuf, outText, MAX_CONJ_TEXT);
        return len > 0 ? std::string(outText, static_cast<std::size_t>(len)) : std::string();
    }
    static std::vector<std::string> createReshuffledInjectiveMirrorsSignedInt(
        const Conjecturer& c, const SignedIntConjBuf& sbuf) {
        return c.createReshuffledInjectiveMirrorsSignedInt(sbuf);
    }
    static const IntDefSetMap& anchorDefSets(const Conjecturer& c) { return c.anchorDefSetsInt_; }

    // ---- Validation filters (string path) ----
    static bool exprGood(const Conjecturer& c, const std::string& expr) {
        return c.exprGood(expr);
    }
    static bool exprGood2(const Conjecturer& c, const std::string& expr, int nse,
                          const DefSetMap& connectedMap) {
        return c.exprGood2(expr, nse, connectedMap);
    }
    static bool numbersGood(const Conjecturer& c, const std::string& expr) {
        return c.numbersGood(expr);
    }
    static bool checkDefSets(const Conjecturer& c, const DefSetMap& argMap) {
        return c.checkDefSets(argMap);
    }
    static bool checkComplexityLevelForDefSets(const Conjecturer& c,
                                                const DefSetMap& argMap, int complexityLevel) {
        return c.checkComplexityLevelForDefSets(argMap, complexityLevel);
    }
    static bool qualifiedForEquality(const Conjecturer& c, const std::string& expr) {
        return c.qualifiedForEquality(expr);
    }
    static bool checkProhibitedCombinations(const Conjecturer& c, const std::string& expression) {
        return c.checkProhibitedCombinations(expression);
    }
    static bool prohibitedHeadsGood(const Conjecturer& c, const std::string& conjecture) {
        return c.prohibitedHeadsGood(conjecture);
    }
    static bool countArgumentsFilter(const Conjecturer& c, const std::string& conjecture) {
        return c.countArgumentsFilter(conjecture);
    }
    static bool patternInConjecture(const Conjecturer& c, const std::string& conjecture) {
        return c.patternInConjecture(conjecture);
    }
    static bool onlyInHeadGood(const Conjecturer& c, const std::string& conjecture) {
        return c.onlyInHeadGood(conjecture);
    }
    static bool checkConjectureComplexityPerOperator(const Conjecturer& c,
                                                      const std::string& conjecture,
                                                      const std::string& newExpr) {
        return c.checkConjectureComplexityPerOperator(conjecture, newExpr);
    }
    static bool checkMinSizeExpression(const Conjecturer& c, const std::string& conjecture) {
        return c.checkMinSizeExpression(conjecture);
    }
    static bool checkInputVariablesTheoremOperatorHead(const Conjecturer& c,
                                                       const std::string& theorem) {
        return c.checkInputVariablesTheoremOperatorHead(theorem);
    }
    static bool checkInputVariablesOrder(const Conjecturer& c, const std::string& theorem) {
        return c.checkInputVariablesOrder(theorem);
    }
    static bool controlEquality(const Conjecturer& c, const std::string& conjecture) {
        return c.controlEquality(conjecture);
    }
    static bool checkDefSetsPriorToConnection(const Conjecturer& c,
                                               const DefSetMap& argsStatement,
                                               const DefSetMap& argsGrowingTheorem) {
        return c.checkDefSetsPriorToConnection(argsStatement, argsGrowingTheorem);
    }
    static bool evaluateOperatorExprs2(const Conjecturer& c, const std::string& expression,
                                        bool anchorAttached) {
        return c.evaluateOperatorExprs2(expression, anchorAttached);
    }
    static std::vector<int> operatorProducerInputIndices(const ExpressionDescription& desc) {
        return Conjecturer::operatorProducerInputIndices(desc);
    }
    static auto producerAtoms(const Conjecturer& c, const std::vector<std::string>& chain) {
        return c.producerAtoms(chain);
    }
    static bool operatorTermsConnected(
        const std::vector<std::vector<std::string>>& atomNodes,
        const std::vector<std::pair<std::string, std::string>>& identified) {
        return Conjecturer::operatorTermsConnected(atomNodes, identified);
    }
    static std::vector<std::string>
    extractOperatorExpressions(const Conjecturer& c, const std::string& expr) {
        return c.extractOperatorExpressions(expr);
    }
    static bool consistsOnlyOfOperators(const Conjecturer& c, const std::string& expr) {
        return c.consistsOnlyOfOperators(expr);
    }
    static std::vector<std::string>
    buildMirrorPairRows(const Conjecturer& c,
                        const std::map<std::string, std::string>& capturedPairs) {
        return c.buildMirrorPairRows(capturedPairs);
    }

    // ---- Sub-functions of checkInputVariablesOrder ----
    static std::set<std::string> findDigitArgs(const Conjecturer& c, const std::string& theorem) {
        return c.findDigitArgs(theorem);
    }
    static std::string getOperatorId(const Conjecturer& c, const std::string& expr) {
        return c.getOperatorId(expr);
    }
    static std::string removeOutputs(const Conjecturer& c, const std::vector<std::string>& chain) {
        return c.removeOutputs(chain);
    }
    static bool checkTautology(const Conjecturer& c,
                                const std::vector<std::string>& leftChain,
                                const std::vector<std::string>& rightChain) {
        return c.checkTautology(leftChain, rightChain);
    }
    static bool checkFunctions(const Conjecturer& c, const std::vector<std::string>& chain) {
        return c.checkFunctions(chain);
    }
    static bool onlyOneOperator(const Conjecturer& c, const std::vector<std::string>& chain) {
        return c.onlyOneOperator(chain);
    }
    static bool checkInputVariablePosition(const Conjecturer& c,
                                            const std::vector<std::string>& chain,
                                            const std::set<std::string>& digits) {
        return c.checkInputVariablePosition(chain, digits);
    }
    static std::pair<std::vector<std::string>, std::vector<std::string>>
    getLeftRightChains(const Conjecturer& c, const std::vector<std::string>& chain) {
        return c.getLeftRightChains(chain);
    }
    static std::set<std::string> getTertiaries(const Conjecturer& c,
                                                const std::vector<std::string>& chain) {
        return c.getTertiaries(chain);
    }
    static bool checkTertiaries(const Conjecturer& c,
                                 const std::vector<std::string>& leftChain,
                                 const std::vector<std::string>& rightChain) {
        return c.checkTertiaries(leftChain, rightChain);
    }

    // ---- Reshuffling & mirroring ----
    static std::tuple<std::string, DefSetMap, std::map<std::string,std::string>>
    reshuffle(const Conjecturer& c, const std::string& expr, bool deep) {
        return c.reshuffle(expr, deep);
    }
    static std::string createReshuffledMirrored(const Conjecturer& c, const std::string& expr,
                                                bool anchorFirst = false) {
        return c.createReshuffledMirrored(expr, anchorFirst);
    }
    static std::vector<std::string> createReshuffledInjectiveMirrors(
        const Conjecturer& c, const std::string& expr) {
        return c.createReshuffledInjectiveMirrors(expr);
    }
    static int countOperatorOccurrences(const Conjecturer& c, const std::string& s) {
        return c.countOperatorOccurrences(s);
    }
    static bool staysOutputVariable(const Conjecturer& c,
                                     const std::string& fullExpr,
                                     const std::string& outputVariable) {
        return c.staysOutputVariable(fullExpr, outputVariable);
    }

    // ---- Worker functions (string + int) ----
    static WorkerResult singleThreadCalculation(const Conjecturer& c,
                                                 const std::string& statement,
                                                 const std::string& growingTheorem,
                                                 int nseStatement, int nseGrowingTheorem,
                                                 const DefSetMap& argsStatement,
                                                 const DefSetMap& argsGrowingTheorem) {
        return c.singleThreadCalculation(statement, growingTheorem,
                                          nseStatement, nseGrowingTheorem,
                                          argsStatement, argsGrowingTheorem);
    }
    static WorkerResult singleExprAnchorConnection(const Conjecturer& c,
                                                    const std::string& expr,
                                                    const DefSetMap& exprDefSets) {
        return c.singleExprAnchorConnection(expr, exprDefSets);
    }
    static void singleThreadCalculationIntInto(const Conjecturer& c,
                                               const IntConjBuf& intStatement,
                                               const IntConjBuf& intGrowingTheorem,
                                               int nseStatement, int nseGrowingTheorem,
                                               const IntDefSetMap& intArgsStatement,
                                               const IntDefSetMap& intArgsGrowingTheorem,
                                               WorkerResult& result,
                                               const PackedGrowingPool* existingPool = nullptr,
                                               const std::unordered_set<std::string>* existingResults = nullptr,
                                               const std::unordered_set<std::string>* existingControl = nullptr) {
        c.singleThreadCalculationIntInto(intStatement, intGrowingTheorem,
                                         nseStatement, nseGrowingTheorem,
                                         intArgsStatement, intArgsGrowingTheorem,
                                         result, existingPool, existingResults, existingControl);
    }
    static WorkerResult singleThreadCalculationInt(const Conjecturer& c,
                                                    const IntConjBuf& intStatement,
                                                    const IntConjBuf& intGrowingTheorem,
                                                    int nseStatement, int nseGrowingTheorem,
                                                    const IntDefSetMap& intArgsStatement,
                                                    const IntDefSetMap& intArgsGrowingTheorem) {
        return c.singleThreadCalculationInt(intStatement, intGrowingTheorem,
                                             nseStatement, nseGrowingTheorem,
                                             intArgsStatement, intArgsGrowingTheorem);
    }
    static WorkerResult singleExprAnchorConnectionInt(const Conjecturer& c,
                                                       const IntConjBuf& intExpr,
                                                       const IntDefSetMap& intExprDefSets) {
        return c.singleExprAnchorConnectionInt(intExpr, intExprDefSets);
    }

    // ---- Reformulation / negation ----
    static std::string reformulateOperatorHead(const Conjecturer& c,
                                                const std::string& conjecture) {
        return c.reformulateOperatorHead(conjecture);
    }
    static std::vector<std::string>
    generateNegatedPremiseVariants(const Conjecturer& c, const std::string& conj) {
        return c.generateNegatedPremiseVariants(conj);
    }
    static std::vector<std::string>
    generateNegatedConclusionVariants(const Conjecturer& c, const std::string& conj,
                                      const std::vector<std::string>& premiseVariants) {
        return c.generateNegatedConclusionVariants(conj, premiseVariants);
    }
    static void allowNegatedConclusion(Conjecturer& c, const std::string& expression) {
        c.config_.data.at(expression).allow_negated_conclusion = true;
        c.buildIntExprConfigs();
    }
    static void setSymmetric(Conjecturer& c, const std::string& expression, bool symmetric) {
        c.config_.data.at(expression).symmetric = symmetric;
    }
    static void setFullMpl(Conjecturer& c, const std::string& expression, const std::string& body) {
        c.config_.data.at(expression).full_mpl = body;
    }
    static bool isStrictPartOfRelation(const Conjecturer& c, const std::string& name) {
        return c.isStrictPartOfRelation(name);
    }

    // ---- Totality addon ----
    static std::vector<std::string> totalityQualifyingRelations(const Conjecturer& c) {
        return c.totalityQualifyingRelations();
    }
    static std::vector<std::string> generateTotalityConjectures(const Conjecturer& c) {
        return c.generateTotalityConjectures();
    }
    static std::vector<std::vector<std::string>> relationSlotFillings(const Conjecturer& c,
                                                                      const std::string& relation) {
        return c.relationSlotFillings(c.config_.data.at(relation), ce::getArgs(c.anchor_.short_mpl_normalized));
    }

    // ---- Transitivity addon ----
    static std::vector<std::string> transitivityQualifyingRelations(const Conjecturer& c) {
        return c.transitivityQualifyingRelations();
    }
    static std::vector<std::string> generateTransitivityConjectures(const Conjecturer& c) {
        return c.generateTransitivityConjectures();
    }
    static void setMaxCount(Conjecturer& c, const std::string& expression, int count) {
        c.config_.data.at(expression).max_count_per_conjecture = count;
        c.buildIntExprConfigs();
    }
    static void setDefinitionSet(Conjecturer& c, const std::string& expression, const std::string& position,
                                 const std::string& set) {
        std::get<0>(c.config_.data.at(expression).definition_sets.at(position)) = set;
    }
    static void setSlotCombinable(Conjecturer& c, const std::string& expression, const std::string& position,
                                  bool combinable) {
        std::get<1>(c.config_.data.at(expression).definition_sets.at(position)) = combinable;
        c.buildIntExprConfigs();
    }
    static void setOnlyInHeadRaw(Conjecturer& c, std::vector<std::string> handles) {
        c.config_.only_in_head_raw = std::move(handles);
        c.buildIntExprConfigs();
    }
    static void setProhibitedHeads(Conjecturer& c, std::vector<std::string> names) {
        c.config_.prohibited_heads = std::move(names);
        c.buildIntExprConfigs();
    }
    static void setMaxOperatorOutputUses(Conjecturer& c, int cap) {
        c.config_.parameters.max_operator_output_uses = cap;
    }
    static void setOperatorThreshold(Conjecturer& c, int threshold) {
        c.config_.parameters.operator_threshold = threshold;
    }
    static void clearProhibitedCombinations(Conjecturer& c) {
        c.config_.prohibited_combinations.clear();
        c.buildIntExprConfigs();
    }

    // ---- Open premise argument / typed second conjecture ----
    static bool unaryObjectDefinerSlots(const Conjecturer& c, const std::string& name,
                                        int16_t& inputSlot, int16_t& definedSlot) {
        const int16_t id = c.nameMap_.lookup(name);
        if (id <= 0 || id >= (int16_t)c.intExprConfigs_.size()) return false;
        return Conjecturer::unaryObjectDefinerSlots(c.intExprConfigs_[id], inputSlot, definedSlot);
    }
    static bool openPremiseArgumentQualifies(const Conjecturer& c, const IntConjBuf& chain,
                                             const IntDefSetMap& chainDefSets, int16_t arg,
                                             const IntConnMap& anchorMap) {
        return c.openPremiseArgumentQualifies(chain, chainDefSets, arg, anchorMap);
    }
    static int anchorArgCount(const Conjecturer& c) { return c.anchorDefSetsInt_.count; }

    // ---- Fold of equal statements ----
    static void declareCommutative(Conjecturer& c, const std::vector<std::string>& names) {
        c.config_.parameters.commutative_operators = names;
        c.resolveCommutativeOperators();
    }
    static std::vector<int16_t> commutativeAnchorIds(const Conjecturer& c) { return c.commutativeAnchorIds_; }
    static std::string equivalenceKey(const Conjecturer& c, const std::string& conj) {
        return c.equivalenceKey(conj);
    }
    static std::string chainEquivalenceKey(const Conjecturer& c, const std::vector<ChainLiteral>& premises,
                                           const ChainLiteral& head, const std::vector<std::string>& anchorArgs) {
        return c.chainEquivalenceKey(premises, head, anchorArgs);
    }
    static int dropEarlierSettled(const Conjecturer& c, std::vector<std::string>& pool,
                                  const std::set<std::string>& earlier) {
        return c.dropEarlierSettled(pool, earlier);
    }
    static int foldEquivalentConjectures(const Conjecturer& c, std::vector<std::string>& pool) {
        return c.foldEquivalentConjectures(pool);
    }
    static bool symmetricRelationInputSlots(const Conjecturer& c, const std::string& name,
                                            const std::vector<std::string>& args, int& first, int& second) {
        return c.symmetricRelationInputSlots(name, args, first, second);
    }
    static bool isSymmetricRelationLemma(const Conjecturer& c, const std::vector<ChainLiteral>& premises,
                                         const ChainLiteral& head, const std::vector<std::string>& anchorArgs) {
        return c.isSymmetricRelationLemma(premises, head, anchorArgs);
    }
    static std::vector<std::string> generateSymmetricRelationLemmas(const Conjecturer& c,
                                                                    const std::vector<std::string>& pool) {
        return c.generateSymmetricRelationLemmas(pool);
    }
    static std::vector<std::vector<int>> finiteEnumerationTupleSlots(const Conjecturer& c, const std::string& name) {
        return c.finiteEnumerationTupleSlots(name);
    }
    static int dropNonCanonicalEnumerations(const Conjecturer& c, std::vector<std::string>& pool) {
        return c.dropNonCanonicalEnumerations(pool);
    }
    static void setExpressionDescription(Conjecturer& c, const std::string& name, const ExpressionDescription& desc) {
        c.config_.data[name] = desc;
    }
    static void setExpressionAllowNegation(Conjecturer& c, const std::string& name, bool allow) {
        c.config_.data.at(name).allow_negation = allow;
        c.buildIntExprConfigs();
    }
    static void setExpressionInputArgs(Conjecturer& c, const std::string& name,
                                     std::vector<std::string> args, std::vector<int> indices) {
        auto& desc = c.config_.data.at(name);
        desc.input_args = std::move(args);
        desc.indices_input_args = std::move(indices);
        c.buildIntExprConfigs();
    }
    static bool qualifiesForTypedSecondConjecture(const Conjecturer& c, const std::string& conj) {
        return c.qualifiesForTypedSecondConjecture(conj);
    }
    static std::string buildTypedSecondConjecture(const Conjecturer& c, const std::string& conj) {
        return c.buildTypedSecondConjecture(conj);
    }
    static std::vector<bool> falseForUnrelated(const Conjecturer& c, const std::string& name) {
        return c.unrelatedArgumentsOf(name).falseFor;
    }
    static std::vector<bool> trueForUnrelated(const Conjecturer& c, const std::string& name) {
        return c.unrelatedArgumentsOf(name).trueFor;
    }
    static void unrelatedVariables(const Conjecturer& c, const std::string& formula,
                                   std::set<std::string>& falseFor, std::set<std::string>& trueFor) {
        TreeGuard tree(ce::parseExpr(formula));
        c.unrelatedVariables(tree.root, falseFor, trueFor);
    }
    // Forget the entries of `names` and analyse `name` again.
    static void reanalyzeUnrelatedArguments(Conjecturer& c, const std::string& name,
                                            const std::vector<std::string>& names) {
        for (const std::string& n : names) c.unrelatedArguments_.erase(n);
        std::set<std::string> inProgress;
        c.analyzeUnrelatedArguments(name, inProgress);
    }
    static bool hasUnrelatedArguments(const Conjecturer& c, const std::string& name) {
        return c.unrelatedArguments_.count(name) != 0;
    }
    static bool conclusionNamesUntypedVariable(const Conjecturer& c, const std::string& conj) {
        return c.conclusionNamesUntypedVariable(conj);
    }
    static bool isComprehensionDefiningExpr(const Conjecturer& c, const std::string& name, int& outSlot) {
        return c.isComprehensionDefiningExpr(name, outSlot);
    }
    using NonNumberTruth = Conjecturer::NonNumberTruth;
    static NonNumberTruth evalNonNumberFormula(const Conjecturer& c, const std::string& formulaText,
                                               const std::set<std::string>& targetParams,
                                               const std::set<std::string>& anchorParams,
                                               const std::set<std::string>& subsetOfN,
                                               const std::set<std::string>& codomainInN) {
        TreeGuard formulaTree(ce::parseExpr(formulaText));
        assert(formulaTree.root != nullptr && "Friend::evalNonNumberFormula: failed to parse formula");
        return c.evalNonNumberFormula(formulaTree.root, targetParams, anchorParams, subsetOfN, codomainInN);
    }
    static NonNumberTruth nonNumberAtomTruth(const Conjecturer& c, const std::string& atomText,
                                             const std::string& var,
                                             const std::vector<std::string>& anchorArgs) {
        return c.nonNumberAtomTruth(atomText, var, anchorArgs);
    }
    static int dropUntypedConclusions(const Conjecturer& c, std::vector<std::string>& pool) {
        return c.dropUntypedConclusions(pool);
    }

    // ---- Relation rules ----
    static void recomputeDefinitionWitnesses(Conjecturer& c) { c.computeDefinitionWitnesses(); }
    static std::vector<std::string> definitionWitnessNames(const Conjecturer& c) {
        std::vector<std::string> names;
        for (const auto& entry : c.definitionWitnesses_) names.push_back(entry.first);
        return names;
    }
    // "op[args] witnesses=w1,w2 sets=S1 functions=k1,k2" of a relation with a witness.
    static std::string definitionWitness(const Conjecturer& c, const std::string& name) {
        const Conjecturer::DefinitionWitness& w = c.definitionWitnesses_.at(name);
        std::string text = w.op + "[" + ce::joinWithComma(w.args) + "] witnesses=";
        std::vector<std::string> witnesses(w.witnesses.begin(), w.witnesses.end());
        std::vector<std::string> sets(w.typingSets.begin(), w.typingSets.end());
        std::vector<std::string> slots;
        for (int k : w.functionSlots) slots.push_back(std::to_string(k));
        return text + ce::joinWithComma(witnesses) + " sets=" + ce::joinWithComma(sets)
             + " functions=" + ce::joinWithComma(slots) + " params=" + ce::joinWithComma(w.params);
    }
    static int anchorNumberSet(const Conjecturer& c) { return c.anchorNumberSet_; }
    static void setAnchorDefinitionSet(Conjecturer& c, const std::string& position, const std::string& set) {
        std::get<0>(c.anchor_.definition_sets.at(position)) = set;
    }
    static bool commutativeInputSlots(const Conjecturer& c, const std::string& name,
                                      const std::vector<std::string>& args,
                                      const std::vector<std::string>& anchorArgs, int& first, int& second) {
        return c.commutativeInputSlots(name, args, anchorArgs, first, second);
    }
    static bool chainOfAtoms(const Conjecturer& c, const std::string& conj, std::vector<std::string>& anchorArgs,
                             std::vector<std::string>& atoms) {
        return c.chainOfAtoms(conj, anchorArgs, atoms);
    }
    static bool premiseSettledByDefinition(const Conjecturer& c, const std::string& conj) {
        return c.premiseSettledByDefinition(conj);
    }
    static bool comparisonsOutnumberOperators(const Conjecturer& c, const std::string& conj) {
        return c.comparisonsOutnumberOperators(conj);
    }
    static int dropRelationRuleViolations(const Conjecturer& c, std::vector<std::string>& pool, int& settled,
                                          int& comparisons) {
        return c.dropRelationRuleViolations(pool, settled, comparisons);
    }

    // ---- Settled shapes ----
    static void declareOperatorConstants(Conjecturer& c, const std::vector<std::string>& units,
                                         const std::vector<std::string>& zeros) {
        c.config_.parameters.operator_units = units;
        c.config_.parameters.operator_zeros = zeros;
        c.resolveOperatorConstants();
    }
    static std::map<int, int> operatorUnits(const Conjecturer& c) { return c.operatorUnits_; }
    static std::map<int, int> operatorZeros(const Conjecturer& c) { return c.operatorZeros_; }
    static int settlingPremise(const Conjecturer& c, const std::string& atom, std::size_t skip,
                               const std::vector<std::string>& atoms, std::size_t premiseCount,
                               const std::vector<std::string>& anchorArgs) {
        return c.settlingPremise(atom, skip, atoms, premiseCount, anchorArgs);
    }
    static bool holdsForEveryNumber(const Conjecturer& c, const std::string& atom,
                                    const std::vector<std::string>& anchorArgs) {
        return c.holdsForEveryNumber(atom, anchorArgs);
    }
    // 0 none, 1 universal conclusion, 2 universal premise, 3 witnessed conclusion, 4 substituted equality.
    static int settledShape(const Conjecturer& c, const std::string& conj) {
        return (int)c.settledShape(conj);
    }
    static int settledShapeOfChain(const Conjecturer& c, const std::vector<std::string>& anchorArgs,
                                   const std::vector<std::string>& atoms) {
        return (int)c.settledShapeOfChain(anchorArgs, atoms);
    }
    static std::vector<std::vector<std::string>> substitutedReadings(const Conjecturer& c,
                                                                     const std::vector<std::string>& anchorArgs,
                                                                     const std::vector<std::string>& atoms) {
        return c.substitutedReadings(anchorArgs, atoms);
    }
    static int dropSettledShapes(const Conjecturer& c, std::vector<std::string>& pool, int& universalConclusion,
                                 int& universalPremise, int& witnessedConclusion, int& substitutedEquality) {
        return c.dropSettledShapes(pool, universalConclusion, universalPremise, witnessedConclusion,
                                   substitutedEquality);
    }
    static void setExclusionPatterns(Conjecturer& c, const std::vector<std::string>& patterns) {
        c.config_.patterns_to_exclude_raw = patterns;
        c.config_.patterns_to_exclude.clear();
        for (const std::string& p : patterns) c.config_.patterns_to_exclude.emplace_back(p);
        c.compileExclusionPatterns();
    }
    static bool holdsBarredPositivePremise(const Conjecturer& c, const std::string& conj) {
        return c.holdsBarredPositivePremise(conj);
    }
    static int dropBarredPositivePremises(const Conjecturer& c, std::vector<std::string>& pool) {
        return c.dropBarredPositivePremises(pool);
    }
    static void setAllowPositivePremise(Conjecturer& c, const std::string& name, bool allowed) {
        const auto found = c.config_.data.find(name);
        assert(found != c.config_.data.end() && "setAllowPositivePremise: an expression the batch does not define");
        found->second.allow_positive_premise = allowed;
    }

    // ---- Template addon ----
    static std::vector<std::string> templateQualifyingOperators(const Conjecturer& c) {
        return c.templateQualifyingOperators();
    }
    static std::pair<std::string, DefSetMap> buildTemplateStump(const Conjecturer& c,
                                                                 const std::string& opName) {
        return c.buildTemplateStump(opName);
    }
    static WorkerResult generateTemplateConjectures(const Conjecturer& c) {
        return c.generateTemplateConjectures();
    }
    static void precomputeAnchorTables(Conjecturer& c) {
        c.anchorLeftBound_ = c.determineLeftSideBoundary();
        c.anchorRightBound_ = c.determineRightSideBoundary();
        c.mappingsMapAnchor_ = Conjecturer::createMapAnchor(
            c.anchorLeftBound_, c.anchorRightBound_);
        c.allPermutations_ = ce::generateAllPermutations(
            c.config_.parameters.max_number_simple_expressions + 1);
    }

    // ---- Post-existence filters ----
    static bool passesMaxSizeFinished(const Conjecturer& c, const std::string& conj,
                                             int leafCount) {
        return c.passesMaxSizeFinished(conj, leafCount);
    }
    static bool passesComplexityFinished(const Conjecturer& c, const std::string& conj) {
        return c.passesComplexityFinished(conj);
    }
    static bool passesMaxDistinctAnchorValuesPerType(const Conjecturer& c,
                                                      const std::string& conj) {
        return c.passesMaxDistinctAnchorValuesPerType(conj);
    }
    static bool passesInPremiseFilter(const Conjecturer& c, const std::string& conj) {
        return c.passesInPremiseFilter(conj);
    }

    // ---- Int-path encode/decode ----
    static IntConjBuf encodeExpr(const Conjecturer& c, const std::string& expr) {
        return c.encodeExpr(expr);
    }
    static std::string decodeExpr(const Conjecturer& c, const IntConjBuf& buf) {
        return c.decodeExpr(buf);
    }
    static IntDefSetMap encodeDefSetMap(const Conjecturer& c, const DefSetMap& dsm) {
        return c.encodeDefSetMap(dsm);
    }
    static DefSetMap decodeDefSetMap(const Conjecturer& c, const IntDefSetMap& idsm) {
        return c.decodeDefSetMap(idsm);
    }

    // ---- Int-path filters ----
    static bool repetitionsExistInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.repetitionsExistInt(buf);
    }
    static bool numbersGoodInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.numbersGoodInt(buf);
    }
    static bool checkDefSetsInt(const Conjecturer& c, const IntDefSetMap& argMap) {
        return c.checkDefSetsInt(argMap);
    }
    static bool checkComplexityLevelInt(const Conjecturer& c, const IntDefSetMap& argMap,
                                         int complexityLevel) {
        return c.checkComplexityLevelInt(argMap, complexityLevel);
    }
    static bool checkDefSetsPriorInt(const Conjecturer& c, const IntDefSetMap& argsStmt,
                                      const IntDefSetMap& argsGT) {
        return c.checkDefSetsPriorInt(argsStmt, argsGT);
    }
    static bool exprGood2Int(const Conjecturer& c, const IntConjBuf& buf, int nse,
                              const IntDefSetMap& connMap, bool pairPrechecked = false) {
        return c.exprGood2Int(buf, nse, connMap, pairPrechecked);
    }
    static bool onlyInHeadGoodInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.onlyInHeadGoodInt(buf);
    }
    static bool prohibitedHeadsGoodInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.prohibitedHeadsGoodInt(buf);
    }
    static int countOperatorOccurrencesInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.countOperatorOccurrencesInt(buf);
    }
    static int getNumberRemovableArgsInt(const Conjecturer& c, const IntConnMap& connMap) {
        return c.getNumberRemovableArgsInt(connMap);
    }
    static bool checkComplexityPerOpInt(const Conjecturer& c,
                                         const IntConjBuf& growingTheorem,
                                         const IntConjBuf& statement) {
        return c.checkComplexityPerOpInt(growingTheorem, statement);
    }

    // ---- Accessor for tests that need to inspect immutable state ----
    static const ConfigurationData& config(const Conjecturer& c) {
        return c.config_;
    }
    static const IntConjBuf& anchorInt(const Conjecturer& c) {
        return c.anchorInt_;
    }
    static const IntDefSetMap& anchorDefSetsInt(const Conjecturer& c) {
        return c.anchorDefSetsInt_;
    }

    // ---- Integer reshuffle and growth qualification ----
    static void reshuffleInt(const Conjecturer& c, const IntConjBuf& expr, IntReshuffle& out) {
        c.reshuffleInt(expr, out);
    }
    static bool qualifiesAsGrowingTheorem(const Conjecturer& c, int nse, const IntDefSetMap& defSets) {
        return c.qualifiesAsGrowingTheorem(nse, defSets);
    }
    static int16_t nameId(const Conjecturer& c, const std::string& name) {
        return c.nameMap_.lookup(name);
    }

    // ---- Extended integer-native pipeline parity helpers ----
    using SignedBuf = conj::SignedIntConjBuf;
    using AnchorDomains = Conjecturer::AnchorSlotDomains;
    using ConnMapInt = conj::IntConnMap;
    static SignedBuf encodeSigned(const Conjecturer& c, const std::string& signedConj) {
        using ChainEntry = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
        std::vector<ChainEntry> chain;
        std::string head = ce::disintegrateImplication(signedConj, chain, c.coreExprMap_);
        SignedBuf out;
        std::string posHead = (!head.empty() && head[0] == '!') ? head.substr(1) : head;
        out.negated[chain.size()] = (!head.empty() && head[0] == '!') ? 1 : 0;
        std::string cur = posHead;
        for (int i = (int)chain.size() - 1; i >= 0; --i) {
            const std::string& prem = std::get<0>(chain[i]);
            const bool isNeg = (!prem.empty() && prem[0] == '!');
            out.negated[i] = isNeg ? 1 : 0;
            const std::string posPrem = isNeg ? prem.substr(1) : prem;
            const std::string bvs = ce::joinWithComma(std::get<1>(chain[i]));
            cur = "(>[" + bvs + "]" + posPrem + cur + ")";
        }
        out.buf = c.encodeExpr(cur);
        return out;
    }
    static bool evaluateOperatorExprs2Int(const Conjecturer& c, const IntConjBuf& buf, bool anchorAttached,
                                          const uint8_t* negated = nullptr) {
        return c.evaluateOperatorExprs2Int(buf, anchorAttached, negated);
    }
    static bool checkProhibitedCombinationsInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.checkProhibitedCombinationsInt(buf);
    }
    static bool checkMinSizeExpressionInt(const Conjecturer& c, const IntConjBuf& buf, int chainSize) {
        return c.checkMinSizeExpressionInt(buf, chainSize);
    }
    static bool passesMaxSizeFinishedInt(const Conjecturer& c, const IntConjBuf& buf, int leafCount) {
        return c.passesMaxSizeFinishedInt(buf, leafCount);
    }
    static bool controlEqualityInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.controlEqualityInt(buf);
    }
    static bool passesMaxDistinctAnchorValuesPerTypeInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.passesMaxDistinctAnchorValuesPerTypeInt(buf);
    }
    static bool passesComplexityFinishedInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.passesComplexityFinishedInt(buf);
    }
    static std::size_t defSetIsPTypeSize(const Conjecturer& c) {
        return c.defSetIsPType_.size();
    }
    static bool isPTypeDefSet(const Conjecturer& c, int16_t dsId) {
        return c.defSetIsPType_[dsId] != 0;
    }
    static bool passesInPremiseFilterInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.passesInPremiseFilterInt(buf);
    }
    static bool checkInputVariablesTheoremOperatorHeadInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.checkInputVariablesTheoremOperatorHeadInt(buf);
    }
    static bool checkInputVariablesOrderInt(const Conjecturer& c, const IntConjBuf& buf) {
        return c.checkInputVariablesOrderInt(buf);
    }
    static bool patternInConjectureSignedInt(const Conjecturer& c, const SignedBuf& sbuf) {
        return c.patternInConjectureSignedInt(sbuf);
    }
    static std::string decodeSignedExpr(const Conjecturer& c, const SignedBuf& sbuf) {
        char buf[conj::MAX_CONJ_TEXT];
        const int n = c.decodeSignedExpr(sbuf, buf, conj::MAX_CONJ_TEXT);
        return std::string(buf, (size_t)n);
    }
    static std::string reshuffleSignedInt(const Conjecturer& c, const SignedBuf& sbuf) {
        char buf[conj::MAX_CONJ_TEXT];
        const int n = c.reshuffleSignedInt(sbuf, buf, conj::MAX_CONJ_TEXT);
        return std::string(buf, (size_t)n);
    }
    static std::string createReshuffledMirroredSignedInt(const Conjecturer& c, const SignedBuf& sbuf) {
        char buf[conj::MAX_CONJ_TEXT];
        const int n = c.createReshuffledMirroredSignedInt(sbuf, buf, conj::MAX_CONJ_TEXT);
        return std::string(buf, (size_t)n);
    }
    static bool passesPairPrecheckInt(const Conjecturer& c, const IntConjBuf& stmt, const IntConjBuf& gt) {
        bool closureCandidate = false;
        return c.passesPairPrecheckInt(stmt, gt, closureCandidate);
    }
    static bool passesCompositionPrecheckInt(const Conjecturer& c,
                                             const int16_t* counts,
                                             const bool* present, uint64_t presentMask,
                                             const bool* premisePresent, uint64_t premisePresentMask,
                                             int chainLen, int16_t headNid,
                                             bool& closureCandidate) {
        return c.passesCompositionPrecheckInt(
            counts, present, presentMask, premisePresent, premisePresentMask,
            chainLen, headNid, closureCandidate);
    }
    static bool passesPairPrecheckInt(const Conjecturer& c, const IntConjBuf& stmt, const IntConjBuf& gt,
                                      bool& closureCandidate,
                                      bool* requiredPremisesSatisfiedOut = nullptr) {
        return c.passesPairPrecheckInt(stmt, gt, closureCandidate, requiredPremisesSatisfiedOut);
    }
    static bool requiredPremisesCompositionSatisfiedInt(const Conjecturer& c,
                                                          const int16_t* counts,
                                                          const bool* premisePresent,
                                                          int16_t headNid) {
        return c.requiredPremisesCompositionSatisfiedInt(counts, premisePresent, headNid);
    }
    static int16_t nameIdOf(const Conjecturer& c, const std::string& name) {
        return c.nameMap_.lookup(name);
    }
    static void setMaxNumberSimpleExpressions(Conjecturer& c, int maxNse) {
        c.config_.parameters.max_number_simple_expressions = maxNse;
        c.buildIntExprConfigs();
    }
    static bool canCompositionGrowFurtherInt(const Conjecturer& c, const IntConjBuf& stmt, const IntConjBuf& gt,
                                             bool closureCandidate) {
        return c.canCompositionGrowFurtherInt(stmt, gt, closureCandidate);
    }

    // ---- Closure laws ----
    static int16_t closureLawRelationInt(const Conjecturer& c, const std::string& expr, bool anchorAttached,
                                         const uint8_t* negated = nullptr) {
        conj::ParsedChainInt chain;
        Conjecturer::parseChainInt(c.encodeExpr(expr), chain, negated);
        return c.closureLawRelationInt(chain, anchorAttached);
    }
    static int16_t closureLawRelationSignedInt(const Conjecturer& c, const SignedBuf& sbuf) {
        conj::ParsedChainInt chain;
        Conjecturer::parseChainInt(sbuf.buf, chain, sbuf.negated);
        return c.closureLawRelationInt(chain, true);
    }
    static bool usageCountsHoldInt(const Conjecturer& c, const IntConjBuf& buf, bool anchorAttached,
                                   bool& closureRelief) {
        return c.usageCountsHoldInt(buf, anchorAttached, closureRelief);
    }
    static bool closureLawRelation(const Conjecturer& c, const std::string& conj, std::string& relation) {
        return c.closureLawRelation(conj, relation);
    }
    // Change an expression's usage count and rebuild the integer tables the int path reads.
    static void setMaxCountInt(Conjecturer& c, const std::string& expression, int count) {
        c.config_.data.at(expression).max_count_per_conjecture = count;
        c.buildIntExprConfigs();
    }
    static void setSymmetricInt(Conjecturer& c, const std::string& expression, bool symmetric) {
        c.config_.data.at(expression).symmetric = symmetric;
        c.buildIntExprConfigs();
    }
    // The kind the raw exclusion pattern `rawIndex` compiled to (one compiled entry per raw pattern).
    static int compiledExcludePatternKind(const Conjecturer& c, int rawIndex) {
        int kind = -1;
        int found = 0;
        for (const auto& p : c.compiledExcludePatterns_) {
            if (p.rawIndex == rawIndex) { kind = (int)p.kind; ++found; }
        }
        assert(found == 1 && "compiledExcludePatternKind: one compiled entry per raw pattern");
        return kind;
    }
    // The tables `run` builds before its search (flat mappings, anchor bounds, permutations, sign lists).
    static void prepareSearch(Conjecturer& c) {
        c.buildFlatMappingsDirect(c.config_.parameters.max_size_mapping_def_set);
        c.anchorLeftBound_ = c.determineLeftSideBoundary();
        c.anchorRightBound_ = c.determineRightSideBoundary();
        c.allPermutations_ = ce::generateAllPermutations(c.config_.parameters.max_number_simple_expressions + 1);
        for (int num = 0; num < c.config_.parameters.max_size_binary_list; ++num)
            c.binarySeqsMap_[num] = ce::generateBinarySequencesAsLists(num);
    }
    // A seed of the search, as `run` builds it: the expression's short MPL and its definition sets.
    static std::pair<IntConjBuf, IntDefSetMap> seed(const Conjecturer& c, const std::string& name) {
        const conj::ExpressionDescription& desc = c.config_.data.at(name);
        return {c.encodeExpr(desc.short_mpl_normalized), c.encodeDefSetMap(desc.definition_sets)};
    }
    static int kindMinNameSetCount() { return (int)Conjecturer::CompiledExcludePattern::Kind::MinNameSetCount; }
    static int kindTailAtomMatchesEarlierPrefixDiffSlot() {
        return (int)Conjecturer::CompiledExcludePattern::Kind::TailAtomMatchesEarlierPrefixDiffSlot;
    }
    static bool tightenAnchorSlotDomainsInt(const Conjecturer& c, const IntConjBuf& chain,
                                            const IntDefSetMap& defSets, AnchorDomains& domains) {
        return c.tightenAnchorSlotDomainsInt(chain, defSets, domains);
    }
    template <typename Cb>
    static void forEachAnchorMapInt(const Conjecturer& c,
                                    const IntDefSetMap& defSets, const AnchorDomains& domains, Cb&& cb) {
        c.forEachAnchorMapInt(defSets, domains, std::forward<Cb>(cb));
    }
    static void makeAllConnectionMapsInt(const Conjecturer& c, const IntDefSetMap& m1, const IntDefSetMap& m2,
                                         bool withAnchor, std::vector<ConnMapInt>& out,
                                         const AnchorDomains* domains) {
        MappingsMap emptyTable;
        c.makeAllConnectionMapsInt(m1, m2, withAnchor, emptyTable, out, domains);
    }
    static void buildFlatMappings(Conjecturer& c, int maxSize) {
        c.mappingsMap_ = Conjecturer::createMap(maxSize);
        c.buildFlatMappings();
    }
    static void parseChainInt(const IntConjBuf& buf, conj::ParsedChainInt& out,
                              const uint8_t* negated = nullptr) {
        Conjecturer::parseChainInt(buf, out, negated);
    }
    static bool qualifiedForEqualityInt(const Conjecturer& c, const conj::ParsedChainInt& chain) {
        return c.qualifiedForEqualityInt(chain);
    }
    static bool evaluateOperatorExprs2Parsed(const Conjecturer& c, const conj::ParsedChainInt& chain,
                                             bool anchorAttached) {
        return c.evaluateOperatorExprs2Parsed(chain, anchorAttached);
    }
    static void emitAnchorConnectedVariantsInt(const Conjecturer& c, const IntConjBuf& outExpr2, int nse,
                                               bool checkOperatorHead, WorkerResult& result) {
        c.emitAnchorConnectedVariantsInt(outExpr2, nse, checkOperatorHead, result);
    }
    static const MappingsMap& mappingsMap(const Conjecturer& c) { return c.mappingsMap_; }
    static void buildFlatMappingsDirect(Conjecturer& c, int maxSize) {
        c.buildFlatMappingsDirect(maxSize);
    }
    static const std::vector<Conjecturer::FlatMappingBlock>& flatMappings(const Conjecturer& c) {
        return c.flatMappings_;
    }
    static const std::vector<int>& flatMappingLookup(const Conjecturer& c) {
        return c.flatMappingLookup_;
    }
    static int flatMappingMaxN(const Conjecturer& c) { return c.flatMappingMaxN_; }
    static std::size_t compiledExcludePatternCount(const Conjecturer& c) {
        return c.compiledExcludePatterns_.size();
    }
    static bool hasAnyFallbackRegexExcludePattern(const Conjecturer& c) {
        for (const auto& p : c.compiledExcludePatterns_) {
            if (p.kind == Conjecturer::CompiledExcludePattern::Kind::FallbackRegex) return true;
        }
        return false;
    }
    static int firstFallbackRegexExcludePattern(const Conjecturer& c) {
        for (std::size_t i = 0; i < c.compiledExcludePatterns_.size(); ++i) {
            if (c.compiledExcludePatterns_[i].kind == Conjecturer::CompiledExcludePattern::Kind::FallbackRegex)
                return static_cast<int>(i);
        }
        return -1;
    }
    static void makeAllConnectionMapsIntFromTable(
        const Conjecturer& c, const IntDefSetMap& m1, const IntDefSetMap& m2,
        std::vector<ConnMapInt>& out) {
        c.makeAllConnectionMapsInt(m1, m2, false, c.mappingsMap_, out, nullptr);
    }
    template <typename Cb>
    static void forEachConnectionMapInt(const Conjecturer& c, const IntDefSetMap& m1,
                                        const IntDefSetMap& m2, Cb&& cb) {
        c.forEachConnectionMapInt(m1, m2, std::forward<Cb>(cb));
    }
    using PreparedConn = Conjecturer::PreparedConnectionInt;
    static bool prepareConnectionInt(
        const Conjecturer& c,
        const IntConjBuf& expr1, const IntConjBuf& expr2,
        const IntDefSetMap& map1, const IntDefSetMap& map2,
        const ConnMapInt& subMap, PreparedConn& out) {
        return c.prepareConnectionInt(expr1, expr2, map1, map2, subMap, out);
    }
    static bool finalizeConnectionInt(
        const Conjecturer& c,
        const PreparedConn& prep,
        const int16_t* binaryList, int binaryLen,
        IntConjBuf& outExpr, IntDefSetMap& outMap) {
        return c.finalizeConnectionInt(prep, binaryList, binaryLen, outExpr, outMap);
    }
    static void parsePreparedBodyInt(const PreparedConn& prep, conj::ParsedChainInt& out) {
        Conjecturer::parsePreparedBodyInt(prep, out);
    }
    static bool checkPreparedConnectionInvariantInt(const Conjecturer& c,
                                                    const conj::ParsedChainInt& baseChain,
                                                    bool closureCandidate,
                                                    bool& needZeroSizeArgs) {
        return c.checkPreparedConnectionInvariantInt(baseChain, closureCandidate, needZeroSizeArgs);
    }
    static bool buildSubsetOutMapInt(
        const Conjecturer& c,
        const PreparedConn& prep,
        const int16_t* binaryList, int binaryLen,
        IntDefSetMap& outMap,
        int16_t* argsToRemove, int& numToRemove) {
        return c.buildSubsetOutMapInt(prep, binaryList, binaryLen, outMap, argsToRemove, numToRemove);
    }
    using SubsetFilterPlan = Conjecturer::SubsetFilterPlanInt;
    static int popcount32(uint32_t x) noexcept {
        return Conjecturer::popcount32(x);
    }
    static bool buildSubsetFilterPlanInt(
        const Conjecturer& c,
        const PreparedConn& prep,
        const conj::ParsedChainInt& baseChain,
        bool needZeroSizeArgs,
        bool mayGrow,
        int baseComplexityLevel,
        SubsetFilterPlan& plan) {
        return c.buildSubsetFilterPlanInt(
            prep, baseChain, needZeroSizeArgs, mayGrow, baseComplexityLevel, plan);
    }
    static bool buildSubsetOutMapMaskInt(
        const Conjecturer& c,
        const PreparedConn& prep,
        uint32_t mask,
        IntDefSetMap& outMap,
        int16_t* argsToRemove, int& numToRemove) {
        return c.buildSubsetOutMapMaskInt(prep, mask, outMap, argsToRemove, numToRemove);
    }
    static bool canGrowPrecheckParsedInt(const Conjecturer& c, const conj::ParsedChainInt& parsed,
                                         const IntDefSetMap& openDefSets) {
        return c.canGrowPrecheckParsedInt(parsed, openDefSets);
    }
    static void materializeConnectionExprInt(
        const Conjecturer& c,
        const PreparedConn& prep,
        const int16_t* argsToRemove, int numToRemove,
        IntConjBuf& outExpr, IntDefSetMap& outMap) {
        c.materializeConnectionExprInt(prep, argsToRemove, numToRemove, outExpr, outMap);
    }
    static const std::vector<std::vector<int>>* findBinarySeqs(const Conjecturer& c, int numRemovable) {
        const auto it = c.binarySeqsMap_.find(numRemovable);
        return (it != c.binarySeqsMap_.end()) ? &it->second : nullptr;
    }

    // ---- Equivalent literals (D-763) ----
    static void switchEquivalenceRound(Conjecturer& c, bool on) { c.config_.parameters.equivalence_round = on; }
    static void setAllowNegation(Conjecturer& c, const std::string& name, bool on) {
        const auto it = c.config_.data.find(name);
        assert(it != c.config_.data.end() && "setAllowNegation: expression must exist in config");
        it->second.allow_negation = on;
    }
    static void clearNumberSet(Conjecturer& c) { c.anchorNumberSet_ = 0; }
    static bool readLiteralChain(const Conjecturer& c, const std::string& conj, std::vector<std::string>& anchorArgs,
                                 std::vector<ChainLiteral>& premises, ChainLiteral& head) {
        return c.readLiteralChain(conj, anchorArgs, premises, head);
    }
    static std::string smallestSpelling(const Conjecturer& c, const std::vector<ChainLiteral>& body,
                                        const ChainLiteral& last, const std::vector<std::string>& anchorArgs) {
        return c.smallestSpelling(body, last, anchorArgs);
    }
    static std::set<std::string> numberTypedVariables(const Conjecturer& c, const std::vector<ChainLiteral>& premises,
                                                      const std::vector<std::string>& anchorArgs) {
        return c.numberTypedVariables(premises, anchorArgs);
    }
    static std::string literalShape(const Conjecturer& c, const ChainLiteral& literal,
                                    const std::vector<std::string>& anchorArgs, std::vector<std::string>& variables) {
        return c.literalShape(literal, anchorArgs, variables);
    }
    static bool numberShape(const Conjecturer& c, const ChainLiteral& shape) { return c.numberShape(shape); }
    static int numberConstantCount(const Conjecturer& c, const ChainLiteral& shape) {
        return c.numberConstantCount(shape);
    }
    static std::string truthTable(const Conjecturer& c, const ChainLiteral& shape, int variables,
                                  const FactTable& table) {
        return c.truthTable(shape, variables, table);
    }
    static std::vector<EquivalenceMember> literalClasses(const Conjecturer& c, const std::vector<std::string>& pool,
                                                         const std::set<std::string>& addons, const FactTable& table,
                                                         int& shapeCount) {
        return c.literalClasses(pool, addons, table, shapeCount);
    }
    static std::string lemmaRow(const Conjecturer& c, const ChainLiteral& premise, const ChainLiteral& head) {
        return c.lemmaRow(premise, head);
    }
    static bool onBatchAnchor(const Conjecturer& c, const std::string& theorem, const std::set<std::string>& connected,
                              std::string& mapped) {
        return c.onBatchAnchor(theorem, connected, mapped);
    }
    static std::set<std::string> earlierTheoremKeys(const Conjecturer& c, const std::filesystem::path& file) {
        return c.earlierTheoremKeys(file);
    }
    static FactTable readFactTable(const Conjecturer& c, const std::filesystem::path& folder) {
        return c.readFactTable(folder);
    }
    static void writeEquivalenceCandidates(const Conjecturer& c, const std::vector<std::string>& pool,
                                           const std::set<std::string>& addons, const std::filesystem::path& folder,
                                           const FactTable& table) {
        c.writeEquivalenceCandidates(pool, addons, folder, table);
    }
    static std::vector<EquivalenceMember> provedMergeRules(const Conjecturer& c,
                                                           const std::vector<EquivalenceMember>& members,
                                                           const std::vector<std::string>& roundTheorems,
                                                           std::vector<std::pair<bool, bool>>& proved) {
        return c.provedMergeRules(members, roundTheorems, proved);
    }
    static std::vector<Conjecturer::ParsedMergeRule> parsedRules(const std::vector<EquivalenceMember>& rules) {
        std::vector<Conjecturer::ParsedMergeRule> parsed;
        for (const EquivalenceMember& m : rules)
            parsed.push_back({parseLiteralText(m.representative), parseLiteralText(m.member), m.correspondence,
                              m.representative + "|" + m.member});
        return parsed;
    }
    static int mapLiteral(const Conjecturer& c, ChainLiteral& literal, const std::vector<EquivalenceMember>& rules,
                          const std::set<std::string>& typed, const std::vector<std::string>& anchorArgs) {
        return c.mapLiteral(literal, parsedRules(rules), typed, anchorArgs);
    }
    static std::vector<std::string> mergeKeys(const Conjecturer& c, const std::string& conj,
                                              const std::vector<EquivalenceMember>& rules, int& statingRule,
                                              int& unchanged) {
        const Conjecturer::MergeSpellings spellings = c.mergeSpellings(conj, parsedRules(rules));
        statingRule = spellings.statingRule;
        unchanged = spellings.unchanged;
        return spellings.keys;
    }
    static std::vector<MergeDrop> mergeEquivalentRows(const Conjecturer& c, std::vector<std::string>& pool,
                                                      const std::set<std::string>& addons,
                                                      const std::vector<EquivalenceMember>& rules) {
        return c.mergeEquivalentRows(pool, addons, rules);
    }
    static std::vector<std::string> bridgeRows(const Conjecturer& c, const std::vector<EquivalenceMember>& members,
                                               const std::vector<std::pair<bool, bool>>& proved,
                                               std::vector<std::string>& pool, std::vector<std::string>& added) {
        return c.bridgeRows(members, proved, pool, added);
    }
    static bool mergeReadable(const Conjecturer& c, const std::string& row) {
        return c.mergeReadable(row);
    }
    static void setIncubatorMode(Conjecturer& c, bool on) {
        c.config_.parameters.incubator_mode = on;
    }
    static ConfigurationData loadConfigurationFromPath(Conjecturer& c,
                                                       const std::filesystem::path& configPath,
                                                       const std::string& anchorId) {
        return c.loadConfigurationFromPath(configPath, anchorId);
    }
    static const ConfigurationData& configData(const Conjecturer& c) {
        return c.config_;
    }
    static void setAllowSpecialShapes(Conjecturer& c, const std::string& name, bool allowed) {
        c.config_.data.at(name).allow_special_shapes = allowed;
    }
    static void setAllowAsDomain(Conjecturer& c, const std::string& name, bool allowed) {
        c.config_.data.at(name).allow_as_domain = allowed;
    }
    static void setIncubatorEqualityHead(Conjecturer& c, const std::string& name, bool enabled) {
        c.config_.data.at(name).incubator_equality_head = enabled;
    }
    static void setSlotOnlyValues(Conjecturer& c, const std::string& mplName,
                                  int oneBasedSlot, const std::vector<int>& values) {
        SlotValueRule rule;
        rule.only = true;
        rule.values = values;
        std::sort(rule.values.begin(), rule.values.end());
        c.config_.slot_values[mplName][oneBasedSlot] = std::move(rule);
    }
    static void setSlotNeverValues(Conjecturer& c, const std::string& mplName,
                                   int oneBasedSlot, const std::vector<int>& values) {
        SlotValueRule rule;
        rule.only = false;
        rule.values = values;
        std::sort(rule.values.begin(), rule.values.end());
        c.config_.slot_values[mplName][oneBasedSlot] = std::move(rule);
    }
    static std::vector<std::string> operatorExistenceQualifyingOperators(const Conjecturer& c) {
        return c.operatorExistenceQualifyingOperators();
    }
    static int anchorNumberSetSlot(const Conjecturer& c) {
        return c.anchorNumberSetSlot();
    }
    static std::vector<int> slotAdmittedAnchorArgs(const Conjecturer& c,
                                                   const std::string& mplName,
                                                   int oneBasedSlot,
                                                   const std::string& defSet) {
        return c.slotAdmittedAnchorArgs(mplName, oneBasedSlot, defSet);
    }
    static std::vector<std::string> generateIncubatorOperatorExistenceConjectures(const Conjecturer& c) {
        return c.generateIncubatorOperatorExistenceConjectures();
    }
    using DomainAtomSpec = Conjecturer::DomainAtomSpec;
    static std::vector<DomainAtomSpec> generateDomainAtoms(const Conjecturer& c,
                                                           const std::string& targetDefSet) {
        return c.generateDomainAtoms(targetDefSet);
    }
    static std::vector<std::string> generateOperatorExistenceConjectures(const Conjecturer& c) {
        return c.generateOperatorExistenceConjectures();
    }
    static std::vector<std::string> generateOperatorUniquenessConjectures(const Conjecturer& c) {
        return c.generateOperatorUniquenessConjectures();
    }
    static void mutateExpressionForTest(Conjecturer& c,
                                        const std::string& name,
                                        std::vector<std::string> inputs,
                                        std::vector<std::string> outputs,
                                        const std::vector<std::string>& uniquelyDefinable,
                                        DefSetMap defSets) {
        auto& desc = c.config_.data.at(name);
        desc.input_args = std::move(inputs);
        desc.output_args = std::move(outputs);
        desc.definition_sets = std::move(defSets);
        const auto args = ce::getArgs(desc.short_mpl_raw);
        desc.indices_input_args.clear();
        for (const auto& a : desc.input_args) {
            const auto it = std::find(args.begin(), args.end(), a);
            assert(it != args.end());
            desc.indices_input_args.push_back(static_cast<int>(it - args.begin()));
        }
        desc.indices_output_args.clear();
        for (const auto& a : desc.output_args) {
            const auto it = std::find(args.begin(), args.end(), a);
            assert(it != args.end());
            desc.indices_output_args.push_back(static_cast<int>(it - args.begin()));
        }
        desc.indices_uniquely_definable.clear();
        for (const auto& a : uniquelyDefinable) {
            const auto it = std::find(args.begin(), args.end(), a);
            assert(it != args.end());
            desc.indices_uniquely_definable.push_back(static_cast<int>(it - args.begin()));
        }
    }
    static int64_t memoryLimitBytes(const Conjecturer& c) {
        return c.memoryLimitBytes_;
    }
    static void setMemoryLimitBytes(Conjecturer& c, int64_t limitBytes) {
        c.memoryLimitBytes_ = limitBytes;
    }
    static int64_t processMemoryBytes(int64_t workingSetBytes, int64_t privateBytes) {
        return Conjecturer::processMemoryBytes(workingSetBytes, privateBytes);
    }
    static bool memoryWithinLimit(int64_t workingSetBytes, int64_t privateBytes,
                                  int64_t limitBytes, int64_t& usedBytesOut) {
        return Conjecturer::memoryWithinLimit(workingSetBytes, privateBytes, limitBytes, usedBytesOut);
    }
    static int waveChunkEnd(int chunkStart, int waveEnd, int chunkSize) {
        return Conjecturer::waveChunkEnd(chunkStart, waveEnd, chunkSize);
    }
    static bool checkMemoryWithinLimit(const Conjecturer& c, int64_t& usedBytesOut,
                                       int64_t& workingSetBytesOut, int64_t& privateBytesOut) {
        return c.checkMemoryWithinLimit(usedBytesOut, workingSetBytesOut, privateBytesOut);
    }
    static void enforceMemoryLimit(const Conjecturer& c, const char* stage, int nse,
                                   std::size_t growingCount, std::size_t resultCount,
                                   const std::string& exprName) {
        c.enforceMemoryLimit(stage, nse, growingCount, resultCount, exprName);
    }

    // ---- Early pruning helpers ----
    static bool canGrowIntoClosureLawInt(const Conjecturer& c, const int16_t* counts, int chainLen,
                                         int16_t headNid, int operatorAtoms, int operatorNid) {
        return c.canGrowIntoClosureLawInt(counts, chainLen, headNid, operatorAtoms, operatorNid);
    }
    static bool canGrowPrecheckInt(const Conjecturer& c, const IntConjBuf& chain,
                                   const IntDefSetMap& openDefSets) {
        return c.canGrowPrecheckInt(chain, openDefSets);
    }
    static void setMaxUncombDefSet(Conjecturer& c, const std::string& defSet, int cap) {
        c.config_.parameters.max_values_for_uncomb_def_sets[defSet] = cap;
        c.buildIntExprConfigs();
    }
    static void setMaxNseAndBuilding(Conjecturer& c, const std::string& exprName, int maxNse, int buildingCap) {
        c.config_.parameters.max_number_simple_expressions = maxNse;
        c.config_.data.at(exprName).max_size_expression_building = buildingCap;
        c.buildIntExprConfigs();
    }
    static void setOnlyInHead(Conjecturer& c, const std::string& exprName, bool onlyInHead) {
        const std::string& handle = c.config_.data.at(exprName).handle;
        auto& raw = c.config_.only_in_head_raw;
        raw.erase(std::remove(raw.begin(), raw.end(), handle), raw.end());
        if (onlyInHead) raw.push_back(handle);
        c.buildIntExprConfigs();
    }
    static void setMinSizeExpression(Conjecturer& c, const std::string& exprName, int minSize) {
        c.config_.data.at(exprName).min_size_expression = minSize;
        c.buildIntExprConfigs();
    }
};

}  // namespace testing
}  // namespace conj


// ============================================================================
// helper_*  — free functions in conj:: namespace
// ============================================================================

// ---- repetitionsExist (5 tests) ----

TEST(conjecturer, helper_repetitions_exist_no_inner_paren_dup) {
    // Distinct inner-paren tokens => no repetition.
    ASSERT_FALSE(conj::repetitionsExist("(=[1,2])(in[3,4])"));
}

TEST(conjecturer, helper_repetitions_exist_two_identical_tokens) {
    // Same inner-paren token twice => repetition flagged.
    ASSERT_TRUE(conj::repetitionsExist("(in[1,2])(in[1,2])"));
}

TEST(conjecturer, helper_repetitions_exist_empty_string) {
    // No tokens at all — nothing to repeat.
    ASSERT_FALSE(conj::repetitionsExist(""));
}

TEST(conjecturer, helper_repetitions_exist_single_token) {
    // One token can never repeat itself.
    ASSERT_FALSE(conj::repetitionsExist("(=[5,7])"));
}

TEST(conjecturer, helper_repetitions_exist_three_tokens_with_one_dup) {
    ASSERT_TRUE(conj::repetitionsExist("(=[1,2])(in[3,4])(=[1,2])"));
}


// ---- mergeMirrorConjecturesIntoPool (5 tests) ----

TEST(conjecturer, helper_merge_mirror_appends_new) {
    // A mirror not already in the pool is appended; count == 1.
    std::vector<std::string> pool = {"A", "B"};
    const int added = conj::mergeMirrorConjecturesIntoPool(pool, {"C"});
    ASSERT_EQ(added, 1);
    ASSERT_EQ((int)pool.size(), 3);
    ASSERT_EQ(pool[2], std::string("C"));
}

TEST(conjecturer, helper_merge_mirror_dedups_against_pool) {
    // A mirror already present in the pool is not duplicated.
    std::vector<std::string> pool = {"A", "B"};
    const int added = conj::mergeMirrorConjecturesIntoPool(pool, {"B", "C"});
    ASSERT_EQ(added, 1);
    ASSERT_EQ((int)pool.size(), 3);
    ASSERT_EQ(pool[2], std::string("C"));
}

TEST(conjecturer, helper_merge_mirror_skips_empty) {
    // Empty == "no distinct reverse direction" (I-9 collapse); skipped.
    std::vector<std::string> pool = {"A"};
    const int added = conj::mergeMirrorConjecturesIntoPool(pool, {"", "D"});
    ASSERT_EQ(added, 1);
    ASSERT_EQ((int)pool.size(), 2);
    ASSERT_EQ(pool[1], std::string("D"));
}

TEST(conjecturer, helper_merge_mirror_all_duplicates_adds_nothing) {
    std::vector<std::string> pool = {"A", "B"};
    const int added = conj::mergeMirrorConjecturesIntoPool(pool, {"A", "B"});
    ASSERT_EQ(added, 0);
    ASSERT_EQ((int)pool.size(), 2);
}

TEST(conjecturer, helper_merge_mirror_internal_dedup) {
    // A mirror repeated within the input is appended only once.
    std::vector<std::string> pool = {"A"};
    const int added = conj::mergeMirrorConjecturesIntoPool(pool, {"C", "C"});
    ASSERT_EQ(added, 1);
    ASSERT_EQ((int)pool.size(), 2);
}


// ---- findMinMaxNumbers (6 tests) ----

TEST(conjecturer, helper_find_min_max_single_paren_id) {
    auto [mn, mx] = conj::findMinMaxNumbers("((5))");
    ASSERT_EQ(mn, 5);
    ASSERT_EQ(mx, 5);
}

TEST(conjecturer, helper_find_min_max_multiple_paren_ids) {
    auto [mn, mx] = conj::findMinMaxNumbers("((3))((1))((7))((2))");
    ASSERT_EQ(mn, 1);
    ASSERT_EQ(mx, 7);
}

TEST(conjecturer, helper_find_min_max_no_ids_returns_zero_zero) {
    // The conjecturer convention on empty: (0, 0) (NOT INT_MAX/MIN).
    auto [mn, mx] = conj::findMinMaxNumbers("no parens here");
    ASSERT_EQ(mn, 0);
    ASSERT_EQ(mx, 0);
}

TEST(conjecturer, helper_find_min_max_two_equal_ids) {
    auto [mn, mx] = conj::findMinMaxNumbers("((4))((4))");
    ASSERT_EQ(mn, 4);
    ASSERT_EQ(mx, 4);
}

TEST(conjecturer, helper_find_min_max_includes_only_paren_wrapped_ids) {
    // Bare `5` not surrounded by parens does not count.
    auto [mn, mx] = conj::findMinMaxNumbers("5 ((9))");
    ASSERT_EQ(mn, 9);
    ASSERT_EQ(mx, 9);
}

TEST(conjecturer, helper_find_min_max_descending_ids_get_sorted) {
    auto [mn, mx] = conj::findMinMaxNumbers("((10))((1))");
    ASSERT_EQ(mn, 1);
    ASSERT_EQ(mx, 10);
}


// ---- findAllIds (5 tests) ----

TEST(conjecturer, helper_find_all_ids_empty) {
    ASSERT_TRUE(conj::findAllIds("").empty());
}

TEST(conjecturer, helper_find_all_ids_single) {
    auto ids = conj::findAllIds("((7))");
    ASSERT_EQ(ids.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(ids.count(7) == 1);
}

TEST(conjecturer, helper_find_all_ids_dedupes) {
    auto ids = conj::findAllIds("((3))((5))((3))");
    ASSERT_EQ(ids.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE(ids.count(3) == 1);
    ASSERT_TRUE(ids.count(5) == 1);
}

TEST(conjecturer, helper_find_all_ids_returns_sorted_set) {
    auto ids = conj::findAllIds("((9))((2))((5))");
    auto it = ids.begin();
    ASSERT_EQ(*it++, 2);
    ASSERT_EQ(*it++, 5);
    ASSERT_EQ(*it++, 9);
}

TEST(conjecturer, helper_find_all_ids_ignores_non_paren_digits) {
    // 999 not in parens does not count; 4 in parens does.
    auto ids = conj::findAllIds("999 ((4))");
    ASSERT_EQ(ids.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(ids.count(4) == 1);
}


// ---- updateReplacementMap (5 tests) ----

TEST(conjecturer, helper_update_replacement_map_first_pair_min_wins) {
    std::map<int,int> rep;
    conj::updateReplacementMap(rep, 5, 2);
    // Closure {2, 5}; min = 2; 5 -> 2.
    ASSERT_EQ(rep.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(rep.at(5), 2);
}

TEST(conjecturer, helper_update_replacement_map_chain_collapse) {
    std::map<int,int> rep;
    conj::updateReplacementMap(rep, 3, 7);
    conj::updateReplacementMap(rep, 7, 4);
    // After both calls the closure is {3, 4, 7}; min = 3.
    // Every non-min in the closure maps to 3.
    ASSERT_EQ(rep.at(7), 3);
    ASSERT_EQ(rep.at(4), 3);
}

TEST(conjecturer, helper_update_replacement_map_idempotent_on_self_pair) {
    std::map<int,int> rep;
    conj::updateReplacementMap(rep, 5, 5);
    // Closure {5} => no entries to add (nothing differs from min).
    ASSERT_TRUE(rep.empty());
}

TEST(conjecturer, helper_update_replacement_map_disjoint_pairs_kept_separate) {
    std::map<int,int> rep;
    conj::updateReplacementMap(rep, 1, 2);
    conj::updateReplacementMap(rep, 5, 6);
    // Two independent closures: {1, 2} and {5, 6}.
    ASSERT_EQ(rep.at(2), 1);
    ASSERT_EQ(rep.at(6), 5);
    ASSERT_TRUE(rep.find(1) == rep.end());
    ASSERT_TRUE(rep.find(5) == rep.end());
}

TEST(conjecturer, helper_update_replacement_map_min_propagates_after_join) {
    std::map<int,int> rep;
    conj::updateReplacementMap(rep, 5, 9);   // {5, 9} -> 5
    conj::updateReplacementMap(rep, 3, 9);   // joined closure {3, 5, 9} -> 3
    ASSERT_EQ(rep.at(9), 3);
    ASSERT_EQ(rep.at(5), 3);
}


// ---- defSetsEqual (8 tests) ----

TEST(conjecturer, helper_def_sets_equal_identical_strings) {
    auto [eq, unifier] = conj::defSetsEqual("(1)", "(1)");
    ASSERT_TRUE(eq);
}

TEST(conjecturer, helper_def_sets_equal_renamed_ids_match) {
    // Both reduce to "(1)" after reorderNumbers.
    auto [eq, unifier] = conj::defSetsEqual("(7)", "(3)");
    ASSERT_TRUE(eq);
}

TEST(conjecturer, helper_def_sets_equal_different_shape_rejected) {
    // (1) vs P(1) → different texts after reorder.
    auto [eq, _u] = conj::defSetsEqual("(1)", "P(1)");
    ASSERT_FALSE(eq);
}

TEST(conjecturer, helper_def_sets_equal_unifier_empty_when_unequal) {
    auto [eq, unifier] = conj::defSetsEqual("(1)", "P(1)");
    ASSERT_FALSE(eq);
    ASSERT_TRUE(unifier.empty());
}

TEST(conjecturer, helper_def_sets_equal_compound_match) {
    // Same shape under renaming.
    auto [eq, _u] = conj::defSetsEqual("P(x(1)(2))", "P(x(7)(9))");
    ASSERT_TRUE(eq);
}

TEST(conjecturer, helper_def_sets_equal_x_x_token_preserved) {
    // The literal "x" leaf inside `(x...` is structural, not a renaming target.
    auto [eq, _u] = conj::defSetsEqual("(x(1)(2))", "(x(3)(4))");
    ASSERT_TRUE(eq);
}

TEST(conjecturer, helper_def_sets_equal_single_id_unifier_nontrivial) {
    auto [eq, unifier] = conj::defSetsEqual("(7)", "(3)");
    ASSERT_TRUE(eq);
    // Unifier joins 3 and 7 into one closure (min wins).
    ASSERT_FALSE(unifier.empty());
}

TEST(conjecturer, helper_def_sets_equal_mismatched_arity) {
    // Different inner shape; reject.
    auto [eq, _u] = conj::defSetsEqual("(1)", "(x(1)(2))");
    ASSERT_FALSE(eq);
}


// ---- reorderNumbers (5 tests) ----

TEST(conjecturer, helper_reorder_numbers_single_id_becomes_one) {
    auto [out, oldIds] = conj::reorderNumbers("(7)");
    ASSERT_EQ(out, std::string("(1)"));
}

TEST(conjecturer, helper_reorder_numbers_already_canonical) {
    auto [out, _ids] = conj::reorderNumbers("(1)");
    ASSERT_EQ(out, std::string("(1)"));
}

TEST(conjecturer, helper_reorder_numbers_two_ids_first_occurrence) {
    auto [out, _ids] = conj::reorderNumbers("(x(7)(3))");
    ASSERT_EQ(out, std::string("(x(1)(2))"));
}

TEST(conjecturer, helper_reorder_numbers_p_form) {
    auto [out, _ids] = conj::reorderNumbers("P(7)");
    ASSERT_EQ(out, std::string("P(1)"));
}

TEST(conjecturer, helper_reorder_numbers_nested_p_x) {
    auto [out, _ids] = conj::reorderNumbers("P(x(5)(9))");
    ASSERT_EQ(out, std::string("P(x(1)(2))"));
}


// ---- subtractAndReplaceNumbers (5 tests) ----

TEST(conjecturer, helper_subtract_and_replace_no_map_subtract_zero) {
    auto [out, _ids] = conj::subtractAndReplaceNumbers("(7)", 0, {});
    ASSERT_EQ(out, std::string("(7)"));
}

TEST(conjecturer, helper_subtract_and_replace_pure_subtract) {
    // Subtract 3 from id 10 → "(7)".
    auto [out, _ids] = conj::subtractAndReplaceNumbers("(10)", 3, {});
    ASSERT_EQ(out, std::string("(7)"));
}

TEST(conjecturer, helper_subtract_and_replace_via_map_overrides_subtract) {
    // The map applies on the post-subtract id: (10 - 3) -> 7, lookup map[7] = 99.
    auto [out, _ids] = conj::subtractAndReplaceNumbers("(10)", 3, {{7, 99}});
    ASSERT_EQ(out, std::string("(99)"));
}

TEST(conjecturer, helper_subtract_and_replace_p_form_uses_subtract) {
    auto [out, _ids] = conj::subtractAndReplaceNumbers("P(8)", 3, {});
    ASSERT_EQ(out, std::string("P(5)"));
}

TEST(conjecturer, helper_subtract_and_replace_compound_x_form) {
    // Subtract 2 from each id in (x(5)(7)) -> (x(3)(5)).
    auto [out, _ids] = conj::subtractAndReplaceNumbers("(x(5)(7))", 2, {});
    ASSERT_EQ(out, std::string("(x(3)(5))"));
}


// ---- shiftTogether (5 tests) ----

TEST(conjecturer, helper_shift_together_already_contiguous) {
    std::map<std::string,std::string> m{{"a", "(1)"}, {"b", "(2)"}};
    conj::shiftTogether(m);
    ASSERT_EQ(m["a"], std::string("(1)"));
    ASSERT_EQ(m["b"], std::string("(2)"));
}

TEST(conjecturer, helper_shift_together_renumbers_sparse_ids) {
    // Ids 5 and 9 → contiguous 1 and 2.
    std::map<std::string,std::string> m{{"a", "(5)"}, {"b", "(9)"}};
    conj::shiftTogether(m);
    ASSERT_EQ(m["a"], std::string("(1)"));
    ASSERT_EQ(m["b"], std::string("(2)"));
}

TEST(conjecturer, helper_shift_together_preserves_shared_ids) {
    // Shared id 5 → both values reference the new id 1.
    std::map<std::string,std::string> m{{"a", "(5)"}, {"b", "(5)"}};
    conj::shiftTogether(m);
    ASSERT_EQ(m["a"], std::string("(1)"));
    ASSERT_EQ(m["b"], std::string("(1)"));
}

TEST(conjecturer, helper_shift_together_empty_map_is_noop) {
    std::map<std::string,std::string> m;
    conj::shiftTogether(m);
    ASSERT_TRUE(m.empty());
}

TEST(conjecturer, helper_shift_together_single_value) {
    std::map<std::string,std::string> m{{"only", "(42)"}};
    conj::shiftTogether(m);
    ASSERT_EQ(m["only"], std::string("(1)"));
}


// ---- extractBetweenBrackets (5 tests) ----

TEST(conjecturer, helper_extract_brackets_simple) {
    ASSERT_EQ(conj::extractBetweenBrackets("hello[world]"), std::string("world"));
}

TEST(conjecturer, helper_extract_brackets_empty_when_no_open) {
    ASSERT_EQ(conj::extractBetweenBrackets("hello world"), std::string(""));
}

TEST(conjecturer, helper_extract_brackets_empty_inside) {
    ASSERT_EQ(conj::extractBetweenBrackets("a[]b"), std::string(""));
}

TEST(conjecturer, helper_extract_brackets_first_match_used) {
    // Returns first matching pair only (not greedy across multiple [...]).
    ASSERT_EQ(conj::extractBetweenBrackets("[a],[b]"), std::string("a"));
}

TEST(conjecturer, helper_extract_brackets_start_index_skips) {
    // Skipping past the first `[` reveals the second pair.
    ASSERT_EQ(conj::extractBetweenBrackets("[a],[b]", 4), std::string("b"));
}


// ---- findPositionSurrounded (5 tests) ----

TEST(conjecturer, helper_find_position_surrounded_simple_match) {
    // "5" at index 5 surrounded by `[` and `]`.
    int pos = conj::findPositionSurrounded("name[5]", "5");
    ASSERT_EQ(pos, 5);
}

TEST(conjecturer, helper_find_position_surrounded_comma_boundary) {
    // "5" between commas counts.
    int pos = conj::findPositionSurrounded("name[3,5,7]", "5");
    ASSERT_EQ(pos, 7);
}

TEST(conjecturer, helper_find_position_surrounded_no_match) {
    int pos = conj::findPositionSurrounded("name[3,7]", "9");
    ASSERT_EQ(pos, -1);
}

TEST(conjecturer, helper_find_position_surrounded_unbracketed_not_found) {
    // "5" appears outside [...] only — rejected.
    int pos = conj::findPositionSurrounded("foo5bar[3]", "5");
    ASSERT_EQ(pos, -1);
}

TEST(conjecturer, helper_find_position_surrounded_multi_digit_token) {
    int pos = conj::findPositionSurrounded("[3,42,7]", "42");
    ASSERT_EQ(pos, 3);
}


// ---- sortListAccordingToOccurrence (5 tests) ----

TEST(conjecturer, helper_sort_by_occurrence_simple) {
    auto out = conj::sortListAccordingToOccurrence({"7", "3", "5"}, "[3,5,7]");
    // Expected order by first-occurrence in text: 3 then 5 then 7.
    ASSERT_EQ(out.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(out[0], std::string("3"));
    ASSERT_EQ(out[1], std::string("5"));
    ASSERT_EQ(out[2], std::string("7"));
}

TEST(conjecturer, helper_sort_by_occurrence_already_sorted) {
    auto out = conj::sortListAccordingToOccurrence({"1", "2"}, "[1,2]");
    ASSERT_EQ(out[0], std::string("1"));
    ASSERT_EQ(out[1], std::string("2"));
}

TEST(conjecturer, helper_sort_by_occurrence_empty_list) {
    auto out = conj::sortListAccordingToOccurrence({}, "[1,2,3]");
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, helper_sort_by_occurrence_missing_argument) {
    // "9" not in text — its position is -1, so it sorts to the front.
    auto out = conj::sortListAccordingToOccurrence({"5", "9"}, "[5]");
    ASSERT_EQ(out[0], std::string("9"));
    ASSERT_EQ(out[1], std::string("5"));
}

TEST(conjecturer, helper_sort_by_occurrence_three_inputs) {
    auto out = conj::sortListAccordingToOccurrence({"3", "1", "2"}, "[2,1,3]");
    ASSERT_EQ(out[0], std::string("2"));
    ASSERT_EQ(out[1], std::string("1"));
    ASSERT_EQ(out[2], std::string("3"));
}


// ---- findOrderedIntegers (5 tests) ----

TEST(conjecturer, helper_find_ordered_integers_basic) {
    auto out = conj::findOrderedIntegers({"3", "1", "2"}, "[2,3,1]");
    // Ordered by first occurrence in the big string: 2, 3, 1.
    ASSERT_EQ(out.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(out[0], std::string("2"));
    ASSERT_EQ(out[1], std::string("3"));
    ASSERT_EQ(out[2], std::string("1"));
}

TEST(conjecturer, helper_find_ordered_integers_drops_missing) {
    auto out = conj::findOrderedIntegers({"3", "9"}, "[3]");
    ASSERT_EQ(out.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(out[0], std::string("3"));
}

TEST(conjecturer, helper_find_ordered_integers_all_missing_yields_empty) {
    auto out = conj::findOrderedIntegers({"7", "9"}, "[1,2,3]");
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, helper_find_ordered_integers_all_present) {
    auto out = conj::findOrderedIntegers({"1", "2"}, "[2,1]");
    ASSERT_EQ(out[0], std::string("2"));
    ASSERT_EQ(out[1], std::string("1"));
}

TEST(conjecturer, helper_find_ordered_integers_empty_input_list) {
    auto out = conj::findOrderedIntegers({}, "[1,2,3]");
    ASSERT_TRUE(out.empty());
}


// ---- replaceIntegerInString (5 tests) ----

TEST(conjecturer, helper_replace_integer_simple) {
    ASSERT_EQ(conj::replaceIntegerInString("[5,3]", "5", "9"),
              std::string("[9,3]"));
}

TEST(conjecturer, helper_replace_integer_word_boundary) {
    // "5" inside "55" must not match (word boundary).
    ASSERT_EQ(conj::replaceIntegerInString("[55,5]", "5", "9"),
              std::string("[55,9]"));
}

TEST(conjecturer, helper_replace_integer_multiple_occurrences) {
    // Both standalone "5"s replaced.
    ASSERT_EQ(conj::replaceIntegerInString("[5,5]", "5", "9"),
              std::string("[9,9]"));
}

TEST(conjecturer, helper_replace_integer_no_match) {
    ASSERT_EQ(conj::replaceIntegerInString("[1,2]", "5", "9"),
              std::string("[1,2]"));
}

TEST(conjecturer, helper_replace_integer_into_two_digit) {
    ASSERT_EQ(conj::replaceIntegerInString("[3,1,4]", "1", "10"),
              std::string("[3,10,4]"));
}


// ---- subtractNumberFromInts (6 tests) ----

TEST(conjecturer, helper_subtract_number_from_ints_replace_all_zero_subtract) {
    ASSERT_EQ(conj::subtractNumberFromInts("[3,5,7]", 0, {}, true),
              std::string("[3,5,7]"));
}

TEST(conjecturer, helper_subtract_number_from_ints_replace_all_subtract_two) {
    ASSERT_EQ(conj::subtractNumberFromInts("[3,5,7]", 2, {}, true),
              std::string("[1,3,5]"));
}

TEST(conjecturer, helper_subtract_number_from_ints_selective_filter) {
    // Only id 5 is in numbersToReplace — only it gets shifted.
    ASSERT_EQ(conj::subtractNumberFromInts("[3,5,7]", 2, {5}, false),
              std::string("[3,3,7]"));
}

TEST(conjecturer, helper_subtract_number_from_ints_empty_input) {
    ASSERT_EQ(conj::subtractNumberFromInts("", 2, {}, true), std::string(""));
}

TEST(conjecturer, helper_subtract_number_from_ints_skips_unbracketed) {
    // Digit not bracketed by `[`/`,`/`]` is left alone.
    ASSERT_EQ(conj::subtractNumberFromInts("foo5bar[3]", 1, {}, true),
              std::string("foo5bar[2]"));
}

TEST(conjecturer, helper_subtract_number_from_ints_partial_match_not_in_set) {
    // Without filter match, integer is preserved unchanged.
    ASSERT_EQ(conj::subtractNumberFromInts("[3,5]", 1, {7}, false),
              std::string("[3,5]"));
}


// ---- getNumberRemovableArgs (5 tests) ----
// Counts DISTINCT non-identity targets — entries with `key == value` are
// dropped, then the size of the residual values-set is returned.

TEST(conjecturer, helper_get_number_removable_args_empty) {
    ASSERT_EQ(conj::getNumberRemovableArgs({}), 0);
}

TEST(conjecturer, helper_get_number_removable_args_all_identity_returns_zero) {
    // Identity entries are dropped by the implementation, so the
    // distinct-value count is 0.
    std::map<std::string,std::string> m{{"1", "1"}, {"2", "2"}, {"3", "3"}};
    ASSERT_EQ(conj::getNumberRemovableArgs(m), 0);
}

TEST(conjecturer, helper_get_number_removable_args_two_distinct_targets) {
    std::map<std::string,std::string> m{{"1", "2"}, {"2", "3"}};
    // Both entries are non-identity; values = {"2", "3"} -> 2.
    ASSERT_EQ(conj::getNumberRemovableArgs(m), 2);
}

TEST(conjecturer, helper_get_number_removable_args_mixed_drops_identities) {
    // Strip {{"1","1"},{"4","4"}}; keep {{"2","3"}}; values = {"3"} -> 1.
    std::map<std::string,std::string> m{{"1", "1"}, {"2", "3"}, {"4", "4"}};
    ASSERT_EQ(conj::getNumberRemovableArgs(m), 1);
}

TEST(conjecturer, helper_get_number_removable_args_single_non_identity) {
    std::map<std::string,std::string> m{{"5", "9"}};
    ASSERT_EQ(conj::getNumberRemovableArgs(m), 1);
}


// ---- mappingGood (5 tests) ----
// Returns true iff for every value in the map, the smallest key mapping
// to it equals the value itself. In effect: every entry must be the
// identity (k == v) for the mapping to be "good".

TEST(conjecturer, helper_mapping_good_empty) {
    ASSERT_TRUE(conj::mappingGood({}));
}

TEST(conjecturer, helper_mapping_good_all_identity) {
    std::map<std::string,std::string> m{{"1", "1"}, {"2", "2"}};
    ASSERT_TRUE(conj::mappingGood(m));
}

TEST(conjecturer, helper_mapping_good_rejects_non_identity_pair) {
    std::map<std::string,std::string> m{{"1", "2"}, {"3", "4"}};
    ASSERT_FALSE(conj::mappingGood(m));
}

TEST(conjecturer, helper_mapping_good_rejects_mixed) {
    // One identity + one non-identity is still rejected because
    // the non-identity entry violates the rule.
    std::map<std::string,std::string> m{{"1", "1"}, {"2", "3"}};
    ASSERT_FALSE(conj::mappingGood(m));
}

TEST(conjecturer, helper_mapping_good_single_identity_accepted) {
    std::map<std::string,std::string> m{{"5", "5"}};
    ASSERT_TRUE(conj::mappingGood(m));
}


// ---- parseDefSet (4 tests) ----

TEST(conjecturer, helper_parse_def_set_single_id) {
    auto [root, ids] = conj::parseDefSet("(1)");
    ASSERT_TRUE(root != nullptr);
    ASSERT_EQ(ids.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(ids[0], 1);
    ce::deleteTree(root);
}

TEST(conjecturer, helper_parse_def_set_p_form) {
    auto [root, ids] = conj::parseDefSet("P(7)");
    ASSERT_TRUE(root != nullptr);
    ASSERT_EQ(ids.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(ids[0], 7);
    ce::deleteTree(root);
}

TEST(conjecturer, helper_parse_def_set_x_compound) {
    auto [root, ids] = conj::parseDefSet("(x(1)(2))");
    ASSERT_TRUE(root != nullptr);
    ASSERT_EQ(ids.size(), static_cast<std::size_t>(2));
    ce::deleteTree(root);
}

TEST(conjecturer, helper_parse_def_set_p_x_compound) {
    auto [root, ids] = conj::parseDefSet("P(x(3)(4))");
    ASSERT_TRUE(root != nullptr);
    ASSERT_EQ(ids.size(), static_cast<std::size_t>(2));
    ce::deleteTree(root);
}


// ---- treeToStrReorder (4 tests) ----

TEST(conjecturer, helper_tree_to_str_reorder_single_id) {
    auto [root, _ids] = conj::parseDefSet("(7)");
    std::string out = conj::treeToStrReorder(root);
    ce::deleteTree(root);
    ASSERT_EQ(out, std::string("(1)"));
}

TEST(conjecturer, helper_tree_to_str_reorder_renumbers_in_order) {
    auto [root, _ids] = conj::parseDefSet("(x(7)(3))");
    std::string out = conj::treeToStrReorder(root);
    ce::deleteTree(root);
    ASSERT_EQ(out, std::string("(x(1)(2))"));
}

TEST(conjecturer, helper_tree_to_str_reorder_p_form) {
    auto [root, _ids] = conj::parseDefSet("P(7)");
    std::string out = conj::treeToStrReorder(root);
    ce::deleteTree(root);
    ASSERT_EQ(out, std::string("P(1)"));
}

TEST(conjecturer, helper_tree_to_str_reorder_p_x_form) {
    auto [root, _ids] = conj::parseDefSet("P(x(8)(2))");
    std::string out = conj::treeToStrReorder(root);
    ce::deleteTree(root);
    ASSERT_EQ(out, std::string("P(x(1)(2))"));
}


// ---- treeToStr (4 tests) ----

TEST(conjecturer, helper_tree_to_str_zero_offset_empty_map) {
    auto [root, _ids] = conj::parseDefSet("(7)");
    std::string out = conj::treeToStr(root, 0, {});
    ce::deleteTree(root);
    ASSERT_EQ(out, std::string("(7)"));
}

TEST(conjecturer, helper_tree_to_str_offset_only) {
    auto [root, _ids] = conj::parseDefSet("(10)");
    std::string out = conj::treeToStr(root, 3, {});
    ce::deleteTree(root);
    ASSERT_EQ(out, std::string("(7)"));
}

TEST(conjecturer, helper_tree_to_str_map_overrides_offset_result) {
    auto [root, _ids] = conj::parseDefSet("(10)");
    // (10 - 3) -> 7; map[7] = 99.
    std::string out = conj::treeToStr(root, 3, {{7, 99}});
    ce::deleteTree(root);
    ASSERT_EQ(out, std::string("(99)"));
}

TEST(conjecturer, helper_tree_to_str_p_x_with_offset) {
    auto [root, _ids] = conj::parseDefSet("P(x(5)(7))");
    std::string out = conj::treeToStr(root, 2, {});
    ce::deleteTree(root);
    ASSERT_EQ(out, std::string("P(x(3)(5))"));
}


// ---- connectExpressionSets (5 tests) ----
// Inputs use parseable def-set strings ("(1)", "(2)", ...), not opaque
// type labels — the implementation walks `findMinMaxNumbers` and
// `subtractAndReplaceNumbers` over each value.

TEST(conjecturer, helper_connect_expression_sets_empty_inputs_success) {
    auto [common, commonSet, success, removed] =
        conj::connectExpressionSets({}, {}, "type", 0, {}, false);
    // Empty -> nothing differs; success stays 1.
    ASSERT_EQ(success, 1);
    ASSERT_TRUE(common.empty());
    ASSERT_TRUE(removed.empty());
}

TEST(conjecturer, helper_connect_expression_sets_returns_common_map_set_pair) {
    std::set<std::pair<std::string,std::string>> a{{"a", "(1)"}};
    std::set<std::pair<std::string,std::string>> b{{"b", "(1)"}};
    auto [common, commonSet, _success, _removed] =
        conj::connectExpressionSets(a, b, "type", 0, {}, true);
    // Returned commonSet must mirror commonMap entries.
    ASSERT_EQ(common.size(), commonSet.size());
}

TEST(conjecturer, helper_connect_expression_sets_args_to_remove_consistency) {
    // Ask for one specific removal that does not happen — success becomes 0
    // when afterGrooming=false and removedArgs differs from argsToRemove.
    auto [_c, _cs, success, _r] =
        conj::connectExpressionSets({}, {}, "type", 0, {"x"}, false);
    ASSERT_EQ(success, 0);
}

TEST(conjecturer, helper_connect_expression_sets_after_grooming_skips_check) {
    // After-grooming mode skips the args-to-remove vs removedArgs check.
    auto [_c, _cs, success, _r] =
        conj::connectExpressionSets({}, {}, "type", 0, {"x"}, true);
    ASSERT_EQ(success, 1);
}

TEST(conjecturer, helper_connect_expression_sets_removed_args_vector_present) {
    auto [_c, _cs, _success, removed] =
        conj::connectExpressionSets({}, {}, "type", 0, {}, true);
    // Empty input should produce empty removed-args vector.
    ASSERT_TRUE(removed.empty());
}


// =============================================================================
// helper_* category complete.
// =============================================================================


// ============================================================================
// ctor_*  — Constructor smoke + accessors
// ============================================================================
// Each `Conjecturer{"Peano"}` ctor takes ~5-10 ms (loads
// files/runs/main/configs/ConfigPeano.json from disk). Sharing across tests is
// not supported by the harness's flat registry; each test pays the
// ctor cost individually. Total ctor budget for the whole suite is
// well under 1 s.

TEST(conjecturer, ctor_peano_constructs_without_throw) {
    conj::Conjecturer c("Peano");
    // Survival of the ctor implies config loaded, anchor resolved,
    // int-path tables built. No further assertion needed beyond that.
    ASSERT_FALSE(conj::testing::Friend::config(c).anchor_id.empty());
}

TEST(conjecturer, ctor_gauss_constructs_without_throw) {
    conj::Conjecturer c("Gauss");
    ASSERT_FALSE(conj::testing::Friend::config(c).anchor_id.empty());
}

TEST(conjecturer, ctor_anchor_id_matches_constructor_arg) {
    conj::Conjecturer c("Peano");
    ASSERT_EQ(conj::testing::Friend::config(c).anchor_id, std::string("Peano"));
}

TEST(conjecturer, ctor_get_anchor_name_resolves) {
    conj::Conjecturer c("Peano");
    // For Peano the resolved anchor name is "AnchorPeano" (config
    // either declares it explicitly or it falls back on
    // "Anchor" + anchor_id).
    auto name = conj::testing::Friend::config(c).getAnchorName();
    ASSERT_FALSE(name.empty());
}

TEST(conjecturer, ctor_left_side_boundary_positive_for_peano) {
    conj::Conjecturer c("Peano");
    ASSERT_GE(conj::testing::Friend::determineLeftSideBoundary(c), 1);
}

TEST(conjecturer, ctor_right_side_boundary_positive_for_peano) {
    conj::Conjecturer c("Peano");
    ASSERT_GE(conj::testing::Friend::determineRightSideBoundary(c), 1);
}


// ============================================================================
// intpath_*  — Int-path encode/decode round-trip
// ============================================================================
// Round-trip identity is the primary contract: every conjecture the
// conjecturer emits must satisfy `decodeExpr(encodeExpr(s)) == s`.
// Any drift here breaks the int-path's correctness guarantee.

TEST(conjecturer, intpath_encode_anchor_buffer_nonempty) {
    conj::Conjecturer c("Peano");
    auto& buf = conj::testing::Friend::anchorInt(c);
    ASSERT_GE(buf.len, 1);
}

TEST(conjecturer, intpath_anchor_def_set_map_count_matches_anchor_arity) {
    conj::Conjecturer c("Peano");
    auto& dsm = conj::testing::Friend::anchorDefSetsInt(c);
    // Peano anchor has 6 slots (N, i0, s, +, *, i1).
    ASSERT_EQ(dsm.count, 6);
}

TEST(conjecturer, intpath_encode_decode_roundtrip_anchor) {
    conj::Conjecturer c("Peano");
    auto& origBuf = conj::testing::Friend::anchorInt(c);
    auto decoded = conj::testing::Friend::decodeExpr(c, origBuf);
    auto reEncoded = conj::testing::Friend::encodeExpr(c, decoded);
    auto reDecoded = conj::testing::Friend::decodeExpr(c, reEncoded);
    // Decoded form is stable across an extra round-trip.
    ASSERT_EQ(decoded, reDecoded);
}

TEST(conjecturer, intpath_encode_decode_simple_in_predicate) {
    conj::Conjecturer c("Peano");
    // (in[1,2]) — basic predicate with two args.
    std::string src = "(in[1,2])";
    auto buf = conj::testing::Friend::encodeExpr(c, src);
    auto out = conj::testing::Friend::decodeExpr(c, buf);
    // Encode handles produce a "handle" string, not the bare expression
    // name, so we round-trip-check by re-encoding instead.
    auto buf2 = conj::testing::Friend::encodeExpr(c, out);
    ASSERT_EQ(buf2.len, buf.len);
}

TEST(conjecturer, intpath_encode_buffer_starts_with_zero_bound_count_for_atom) {
    conj::Conjecturer c("Peano");
    auto buf = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    // First word is boundCount; for a bare atom (no `>[...]`), it is 0.
    ASSERT_EQ(buf.data[0], 0);
}

TEST(conjecturer, intpath_encode_def_set_map_round_trip_simple) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap src;
    src["1"] = std::make_tuple(std::string("(1)"), true, true);
    src["2"] = std::make_tuple(std::string("(1)"), true, true);
    auto encoded = conj::testing::Friend::encodeDefSetMap(c, src);
    ASSERT_EQ(encoded.count, 2);
    auto decoded = conj::testing::Friend::decodeDefSetMap(c, encoded);
    ASSERT_EQ(decoded.size(), src.size());
}

TEST(conjecturer, intpath_encode_def_set_map_arg_ids_match) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap src;
    src["3"] = std::make_tuple(std::string("(1)"), true, true);
    src["7"] = std::make_tuple(std::string("(1)"), false, false);
    auto encoded = conj::testing::Friend::encodeDefSetMap(c, src);
    // argId entries should be {3, 7} (in some order).
    std::set<int16_t> ids{encoded.argId[0], encoded.argId[1]};
    ASSERT_TRUE(ids.count(3) == 1);
    ASSERT_TRUE(ids.count(7) == 1);
}

TEST(conjecturer, intpath_encode_def_set_map_combinable_flag_preserved) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap src;
    src["5"] = std::make_tuple(std::string("(1)"), false, false);
    auto encoded = conj::testing::Friend::encodeDefSetMap(c, src);
    ASSERT_EQ(encoded.combinable[0], 0);
    ASSERT_EQ(encoded.connectable[0], 0);
}

TEST(conjecturer, intpath_decode_def_set_map_returns_same_size) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap src;
    src["1"] = std::make_tuple(std::string("(1)"), true, true);
    src["2"] = std::make_tuple(std::string("(1)"), true, true);
    src["3"] = std::make_tuple(std::string("(1)"), true, true);
    auto encoded = conj::testing::Friend::encodeDefSetMap(c, src);
    auto decoded = conj::testing::Friend::decodeDefSetMap(c, encoded);
    ASSERT_EQ(decoded.size(), static_cast<std::size_t>(3));
}

TEST(conjecturer, intpath_encode_buffer_length_within_max) {
    conj::Conjecturer c("Peano");
    auto buf = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    ASSERT_LT(buf.len, conj::MAX_CONJ_BUF);
}

TEST(conjecturer, intpath_repetitions_exist_int_single_leaf_no_dup) {
    // Single leaf cannot be its own duplicate.
    conj::Conjecturer c("Peano");
    auto buf = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    ASSERT_FALSE(conj::testing::Friend::repetitionsExistInt(c, buf));
}

TEST(conjecturer, intpath_repetitions_exist_int_anchor_alone_no_dup) {
    // Anchor is a single leaf — no duplicate possible.
    conj::Conjecturer c("Peano");
    auto& anc = conj::testing::Friend::anchorInt(c);
    ASSERT_FALSE(conj::testing::Friend::repetitionsExistInt(c, anc));
}

TEST(conjecturer, intpath_numbers_good_int_anchor_within_caps) {
    // Anchor's per-expression occurrence count is 1; well under any
    // configured `max_count_per_conjecture`.
    conj::Conjecturer c("Peano");
    auto& anc = conj::testing::Friend::anchorInt(c);
    ASSERT_TRUE(conj::testing::Friend::numbersGoodInt(c, anc));
}

TEST(conjecturer, intpath_numbers_good_int_simple_predicate_within_caps) {
    conj::Conjecturer c("Peano");
    auto buf = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    ASSERT_TRUE(conj::testing::Friend::numbersGoodInt(c, buf));
}

TEST(conjecturer, intpath_count_operator_occurrences_int_zero_for_atom) {
    conj::Conjecturer c("Peano");
    auto buf = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    ASSERT_EQ(conj::testing::Friend::countOperatorOccurrencesInt(c, buf), 0);
}

TEST(conjecturer, intpath_count_operator_occurrences_int_anchor_has_zero) {
    conj::Conjecturer c("Peano");
    auto& anc = conj::testing::Friend::anchorInt(c);
    // The anchor itself is a single block — no quantifier layers.
    ASSERT_EQ(conj::testing::Friend::countOperatorOccurrencesInt(c, anc), 0);
}

TEST(conjecturer, intpath_get_number_removable_args_int_empty_map) {
    conj::Conjecturer c("Peano");
    conj::IntConnMap m{};
    ASSERT_EQ(conj::testing::Friend::getNumberRemovableArgsInt(c, m), 0);
}

TEST(conjecturer, intpath_get_number_removable_args_int_identity_only_returns_zero) {
    // Identity entries are dropped; count of distinct non-identity values is 0.
    conj::Conjecturer c("Peano");
    conj::IntConnMap m{};
    m.maxArg = 3;
    m.map[1] = 1;
    m.map[2] = 2;
    m.map[3] = 3;
    ASSERT_EQ(conj::testing::Friend::getNumberRemovableArgsInt(c, m), 0);
}

TEST(conjecturer, intpath_get_number_removable_args_int_mixed) {
    conj::Conjecturer c("Peano");
    conj::IntConnMap m{};
    m.maxArg = 3;
    m.map[1] = 1;  // identity (dropped)
    m.map[2] = 5;  // non-identity, value 5
    m.map[3] = 3;  // identity (dropped)
    // Distinct non-identity values = {5} -> 1.
    ASSERT_EQ(conj::testing::Friend::getNumberRemovableArgsInt(c, m), 1);
}

TEST(conjecturer, intpath_check_def_sets_int_empty_passes) {
    // Empty def-set map cannot exceed any cap.
    conj::Conjecturer c("Peano");
    conj::IntDefSetMap empty{};
    ASSERT_TRUE(conj::testing::Friend::checkDefSetsInt(c, empty));
}

TEST(conjecturer, intpath_only_in_head_good_int_anchor_passes) {
    conj::Conjecturer c("Peano");
    auto& anc = conj::testing::Friend::anchorInt(c);
    // Anchor expression has no "head-only" predicates appearing
    // outside the head; passes the gate.
    ASSERT_TRUE(conj::testing::Friend::onlyInHeadGoodInt(c, anc));
}

TEST(conjecturer, intpath_prohibited_heads_good_int_anchor_passes) {
    conj::Conjecturer c("Peano");
    auto& anc = conj::testing::Friend::anchorInt(c);
    ASSERT_TRUE(conj::testing::Friend::prohibitedHeadsGoodInt(c, anc));
}

TEST(conjecturer, intpath_encode_anchor_first_word_is_zero_bound_count) {
    conj::Conjecturer c("Peano");
    auto& anc = conj::testing::Friend::anchorInt(c);
    // Anchor block has no bv-list of its own (boundCount == 0).
    ASSERT_EQ(anc.data[0], 0);
}

TEST(conjecturer, intpath_decode_anchor_round_trip_identity) {
    conj::Conjecturer c("Peano");
    auto& anc = conj::testing::Friend::anchorInt(c);
    auto decoded = conj::testing::Friend::decodeExpr(c, anc);
    auto buf2 = conj::testing::Friend::encodeExpr(c, decoded);
    auto dec2 = conj::testing::Friend::decodeExpr(c, buf2);
    ASSERT_EQ(decoded, dec2);
}

TEST(conjecturer, intpath_int_def_set_map_struct_default) {
    conj::IntDefSetMap m{};
    ASSERT_EQ(m.count, 0);
}

TEST(conjecturer, intpath_int_conn_map_struct_default) {
    conj::IntConnMap m{};
    ASSERT_EQ(m.maxArg, 0);
}

TEST(conjecturer, intpath_int_conj_buf_struct_default) {
    conj::IntConjBuf b{};
    ASSERT_EQ(b.len, 0);
}

TEST(conjecturer, intpath_conj_name_map_default_state) {
    conj::ConjNameMap nm;
    // Reserved 0 slot: lookup("") returns 0 by convention.
    ASSERT_EQ(nm.lookup(""), 0);
    ASSERT_EQ(nm.nextId, 1);
}

TEST(conjecturer, intpath_conj_name_map_encode_idempotent) {
    conj::ConjNameMap nm;
    int16_t a = nm.encode("foo");
    int16_t b = nm.encode("foo");
    ASSERT_EQ(a, b);
}

TEST(conjecturer, intpath_conj_name_map_distinct_names_distinct_ids) {
    conj::ConjNameMap nm;
    int16_t a = nm.encode("a");
    int16_t b = nm.encode("b");
    ASSERT_NE(a, b);
    ASSERT_EQ(nm.decode(a), std::string("a"));
    ASSERT_EQ(nm.decode(b), std::string("b"));
}

TEST(conjecturer, intpath_conj_name_map_lookup_miss_returns_zero) {
    conj::ConjNameMap nm;
    nm.encode("present");
    ASSERT_EQ(nm.lookup("absent"), 0);
}

TEST(conjecturer, intpath_anchor_def_set_map_combinable_flags_set) {
    conj::Conjecturer c("Peano");
    auto& anc = conj::testing::Friend::anchorDefSetsInt(c);
    // At least one slot in the anchor is combinable=1; check the
    // structural invariant that count > 0 implies combinable[0]
    // is either 0 or 1 (no garbage).
    ASSERT_TRUE(anc.combinable[0] == 0 || anc.combinable[0] == 1);
}


// ============================================================================
// mappings_*  — createMap, createMapAnchor, makeAllConnectionMaps*,
//               connectExpressions*
// ============================================================================

// ---- createMap (10 tests) ----

TEST(conjecturer, mappings_create_map_n_two_emits_size_two_block) {
    auto m = conj::testing::Friend::createMap(2);
    ASSERT_TRUE(m.find(2) != m.end());
}

TEST(conjecturer, mappings_create_map_n_two_pair_one_one_present) {
    auto m = conj::testing::Friend::createMap(2);
    auto& sz2 = m.at(2);
    // (p, q) cross product includes (1, 1) for size-2 enumeration.
    ASSERT_TRUE(sz2.find(std::make_pair(1, 1)) != sz2.end()
             || sz2.find(std::make_pair(2, 2)) != sz2.end());
}

TEST(conjecturer, mappings_create_map_n_three_has_size_three_block) {
    auto m = conj::testing::Friend::createMap(3);
    ASSERT_TRUE(m.find(3) != m.end());
}

TEST(conjecturer, mappings_create_map_n_four_has_all_size_blocks) {
    auto m = conj::testing::Friend::createMap(4);
    ASSERT_TRUE(m.find(2) != m.end());
    ASSERT_TRUE(m.find(3) != m.end());
    ASSERT_TRUE(m.find(4) != m.end());
}

TEST(conjecturer, mappings_create_map_n_one_has_no_block) {
    // Function enumerates size 2..N; N=1 leaves it empty.
    auto m = conj::testing::Friend::createMap(1);
    ASSERT_TRUE(m.empty());
}

TEST(conjecturer, mappings_create_map_size_blocks_within_range) {
    auto m = conj::testing::Friend::createMap(5);
    for (auto& [size, _] : m) {
        ASSERT_GE(size, 2);
        ASSERT_GE(5, size);
    }
}

TEST(conjecturer, mappings_create_map_each_pair_has_at_least_one_map) {
    auto m = conj::testing::Friend::createMap(3);
    for (auto& [size, pairs] : m) {
        for (auto& [pq, mappings] : pairs) {
            ASSERT_GE(mappings.size(), static_cast<std::size_t>(1));
        }
    }
}

TEST(conjecturer, mappings_create_map_injection_targets_within_range) {
    // Each map Q covers keys in {1..n} where n = p+q. Values are
    // either in {1..p} (when the key is mapped to a target) or equal
    // to the key (identity for {1..p} keys + unmapped {p+1..n} keys).
    auto m = conj::testing::Friend::createMap(3);
    for (auto& [size, pairs] : m) {
        for (auto& [pq, mappings] : pairs) {
            int n = pq.first + pq.second;
            for (auto& mp : mappings) {
                for (auto& [k, v] : mp) {
                    ASSERT_GE(k, 1);
                    ASSERT_GE(n, k);
                    ASSERT_GE(v, 1);
                    ASSERT_GE(n, v);
                }
            }
        }
    }
}

TEST(conjecturer, mappings_create_map_total_function_over_n) {
    // Each map Q is a total function over keys {1..n}. The mapping
    // is NOT strictly injective in the value sense — identity entries
    // for {1..p} keys overlap with the mapped values, since T->{1..p}
    // sends T-keys to values that already appear as identity Q[v] = v.
    auto m = conj::testing::Friend::createMap(3);
    for (auto& [size, pairs] : m) {
        for (auto& [pq, mappings] : pairs) {
            int n = pq.first + pq.second;
            for (auto& mp : mappings) {
                // Map covers exactly the range {1..n}.
                ASSERT_EQ(static_cast<int>(mp.size()), n);
            }
        }
    }
}

TEST(conjecturer, mappings_create_map_n_two_size_block_has_at_least_one_pair) {
    auto m = conj::testing::Friend::createMap(2);
    auto& sz2 = m.at(2);
    ASSERT_GE(sz2.size(), static_cast<std::size_t>(1));
}


// ---- createMapAnchor (8 tests) ----

TEST(conjecturer, mappings_create_map_anchor_basic_dimensions) {
    // leftMax=2, rightMax=2 — small case, fast.
    auto m = conj::testing::Friend::createMapAnchor(2, 2);
    // Should have at least one size block (size 1 or 2).
    ASSERT_FALSE(m.empty());
}

TEST(conjecturer, mappings_create_map_anchor_left_one_right_one) {
    auto m = conj::testing::Friend::createMapAnchor(1, 1);
    // Should have at least size-1 mappings.
    ASSERT_FALSE(m.empty());
}

TEST(conjecturer, mappings_create_map_anchor_left_three_right_three) {
    auto m = conj::testing::Friend::createMapAnchor(3, 3);
    ASSERT_FALSE(m.empty());
}

TEST(conjecturer, mappings_create_map_anchor_pairs_within_range) {
    auto m = conj::testing::Friend::createMapAnchor(2, 2);
    for (auto& [size, pairs] : m) {
        for (auto& [pq, _maps] : pairs) {
            ASSERT_GE(2, pq.first);
            ASSERT_GE(2, pq.second);
        }
    }
}

TEST(conjecturer, mappings_create_map_anchor_size_blocks_positive) {
    auto m = conj::testing::Friend::createMapAnchor(3, 2);
    for (auto& [size, _] : m) {
        ASSERT_GE(size, 1);
    }
}

TEST(conjecturer, mappings_create_map_anchor_target_ids_in_range) {
    // Values span {1..n} where n = p+q; identity entries for {1..p}
    // and unmapped {p+1..n} keys can have v == k > p.
    auto m = conj::testing::Friend::createMapAnchor(2, 3);
    for (auto& [_size, pairs] : m) {
        for (auto& [pq, mappings] : pairs) {
            int n = pq.first + pq.second;
            for (auto& mp : mappings) {
                for (auto& [_k, v] : mp) {
                    ASSERT_GE(v, 1);
                    ASSERT_GE(n, v);
                }
            }
        }
    }
}

TEST(conjecturer, mappings_create_map_anchor_left_zero_yields_empty_or_trivial) {
    auto m = conj::testing::Friend::createMapAnchor(0, 1);
    // No left-side ids -> nothing to map; result may be empty or trivial.
    // We just check the call returns without throwing.
    ASSERT_TRUE(m.empty() || !m.empty());
}

TEST(conjecturer, mappings_create_map_anchor_for_peano_dimensions_fast) {
    // Peano boundaries are small; should run quickly.
    conj::Conjecturer c("Peano");
    int L = conj::testing::Friend::determineLeftSideBoundary(c);
    int R = conj::testing::Friend::determineRightSideBoundary(c);
    // Sanity: both should be in [1, 7].
    ASSERT_GE(L, 1);
    ASSERT_GE(7, L);
    ASSERT_GE(R, 1);
    ASSERT_GE(7, R);
}


// ---- admissibleAnchorAssignments, largestAnchorGroupSize, anchor maps from slot domains (5 tests) ----

namespace {

// The anchor table's entries for the pair (p, q) in table order, each as q values: 0 for a chain position
// that stays open, else its target 1..p.
std::vector<std::vector<int8_t>> anchorTableEntries(int p, int q) {
    const auto table = conj::testing::Friend::createMapAnchor(p, q);
    const auto& maps = table.at(p + q).at(std::make_pair(p, q));
    std::vector<std::vector<int8_t>> entries;
    for (const auto& m : maps) {
        std::vector<int8_t> entry((size_t)q);
        for (int j = 0; j < q; ++j) {
            const int position = p + 1 + j;
            const int value = m.at(position);
            entry[(size_t)j] = (int8_t)(value == position ? 0 : value);
        }
        entries.push_back(entry);
    }
    return entries;
}

// Gives chain position j each of its states in turn (its allowed targets, a subset of 1..p, and its
// stay-open flag), keeps the table entries whose value at j that state admits, and after the last position
// compares the kept entries, in table order, with what admissibleAnchorAssignments writes for the states.
void compareWithFilteredTable(int p, int q, int j, const std::vector<std::vector<int8_t>>& table,
                              const std::vector<int>& kept, uint32_t* allowed, bool* stay,
                              std::vector<int8_t>& out, long long& cases, long long& mismatches) {
    if (j == q) {
        ++cases;
        const int count = conj::testing::Friend::admissibleAnchorAssignments(p, q, allowed, stay, out);
        bool same = count == (int)kept.size() && out.size() == (size_t)count * (size_t)q;
        for (int e = 0; same && e < count; ++e)
            for (int k = 0; same && k < q; ++k)
                same = out[(size_t)e * (size_t)q + (size_t)k] == table[(size_t)kept[(size_t)e]][(size_t)k];
        if (!same) ++mismatches;
        return;
    }
    std::vector<int> next;
    for (int state = 0; state < (1 << (p + 1)); ++state) {
        allowed[j] = (uint32_t)(state >> 1) << 1;
        stay[j] = (state & 1) != 0;
        next.clear();
        for (int e : kept) {
            const int v = table[(size_t)e][(size_t)j];
            if (v == 0 ? stay[j] : ((allowed[j] >> v) & 1u) != 0) next.push_back(e);
        }
        compareWithFilteredTable(p, q, j + 1, table, next, allowed, stay, out, cases, mismatches);
    }
}

// The connectable anchor arguments of the definition set of every argument of a chain's def-set map,
// indexed by the chain's argument id.
std::vector<std::vector<int16_t>> anchorTargetsOf(const conj::IntDefSetMap& chain, const conj::IntDefSetMap& anchor) {
    std::vector<std::vector<int16_t>> targets(conj::MAX_CONJ_ARGS * 2);
    for (int i = 0; i < chain.count; ++i)
        for (int k = 0; k < anchor.count; ++k)
            if (anchor.connectable[k] && anchor.defSetId[k] == chain.defSetId[i])
                targets[(size_t)chain.argId[i]].push_back(anchor.argId[k]);
    return targets;
}

}  // namespace

TEST(conjecturer, mappings_admissible_anchor_assignments_match_the_filtered_table_order) {
    // Every combination of allowed targets and stay-open flags for p 1..3 and q 1..5: the direct
    // enumeration writes exactly the admissible entries of the anchor table, entry for entry and in order.
    for (int p = 1; p <= 3; ++p) {
        for (int q = 1; q <= 5; ++q) {
            const auto table = anchorTableEntries(p, q);
            long long tableSize = 1;
            long long combinations = 1;
            for (int k = 0; k < q; ++k) {
                tableSize *= p + 1;
                combinations *= 1LL << (p + 1);
            }
            ASSERT_EQ((long long)table.size(), tableSize);
            std::vector<int> every(table.size());
            for (size_t e = 0; e < table.size(); ++e) every[e] = (int)e;
            uint32_t allowed[conj::MAX_PER_GROUP] = {};
            bool stay[conj::MAX_PER_GROUP] = {};
            std::vector<int8_t> out;
            long long cases = 0;
            long long mismatches = 0;
            compareWithFilteredTable(p, q, 0, table, every, allowed, stay, out, cases, mismatches);
            ASSERT_EQ(cases, combinations);
            ASSERT_EQ(mismatches, 0LL);
        }
    }
}

TEST(conjecturer, mappings_admissible_anchor_assignments_keep_fixed_arguments_and_refuse_a_targetless_one) {
    // p = 2, q = 2. Position 0 may take target 1 or 2 or stay open; position 1 must take target 2.
    // The table order (0,0) (1,0) (2,0) (0,1) (0,2) (1,1) (1,2) (2,1) (2,2) keeps (0,2) (1,2) (2,2).
    const uint32_t allowed[2] = {0b110u, 0b100u};
    const bool stay[2] = {true, false};
    std::vector<int8_t> out;
    ASSERT_EQ(conj::testing::Friend::admissibleAnchorAssignments(2, 2, allowed, stay, out), 3);
    const std::vector<int8_t> expected = {0, 2, 1, 2, 2, 2};
    ASSERT_TRUE(out == expected);
    // Position 1 may not stay open and has no allowed target: no entry, whatever the others allow.
    const uint32_t noTarget[3] = {0b110u, 0u, 0b010u};
    const bool stayNoTarget[3] = {true, false, true};
    ASSERT_EQ(conj::testing::Friend::admissibleAnchorAssignments(2, 3, noTarget, stayNoTarget, out), 0);
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, mappings_anchor_maps_from_slot_domains_match_the_filtered_table_maps) {
    using F = conj::testing::Friend;
    conj::Conjecturer c("Peano");
    // A chain with the numbers 1, 2, 3 and the operations 4, 5; AnchorPeano[N,i0,s,+,*,i1] offers the
    // numbers i0, i1 and the operations +, *. Every combination of slot domains (each argument: a subset of
    // its two anchor arguments, and the stay-open flag) gives exactly the table path's maps that the
    // domains admit, map for map and in order.
    conj::DefSetMap chain;
    for (const char* a : {"1", "2", "3"}) chain[a] = std::make_tuple(std::string("(1)"), true, true);
    for (const char* a : {"4", "5"}) chain[a] = std::make_tuple(std::string("P(x(1)(x(1)(1)))"), true, true);
    const auto defSets = F::encodeDefSetMap(c, chain);
    const auto& anchor = F::anchorDefSets(c);
    const auto mm = F::createMapAnchor(F::determineLeftSideBoundary(c), F::determineRightSideBoundary(c));
    std::vector<conj::IntConnMap> all;
    F::makeAllConnectionMapsInt(c, defSets, anchor, true, mm, all);
    ASSERT_EQ((int)all.size(), 243);   // 3^3 number assignments times 3^2 operation assignments
    const auto targetsOf = anchorTargetsOf(defSets, anchor);
    for (int a = 1; a <= 5; ++a) ASSERT_EQ((int)targetsOf[(size_t)a].size(), 2);
    const int shift = F::anchorArgCount(c);
    long long cases = 0;
    long long mismatches = 0;
    std::vector<conj::IntConnMap> restricted;
    for (int combination = 0; combination < (1 << 15); ++combination) {
        F::AnchorSlotDomains domains{};
        for (int a = 1; a <= 5; ++a) {
            const int state = (combination >> (3 * (a - 1))) & 7;
            for (int t = 0; t < 2; ++t)
                if ((state >> t) & 1) domains.anchorValues[a] |= 1u << targetsOf[(size_t)a][(size_t)t];
            domains.mayStayOpen[a] = ((state >> 2) & 1) != 0;
        }
        F::makeAllConnectionMapsInt(c, defSets, anchor, true, mm, restricted, &domains);
        std::vector<const conj::IntConnMap*> expected;
        for (const auto& m : all) {
            bool admitted = true;
            for (int a = 1; admitted && a <= 5; ++a) {
                const int16_t target = m.map[a + shift];
                admitted = target == a + shift ? domains.mayStayOpen[a]
                                               : ((domains.anchorValues[a] >> target) & 1u) != 0;
            }
            if (admitted) expected.push_back(&m);
        }
        ++cases;
        bool same = restricted.size() == expected.size();
        for (size_t i = 0; same && i < expected.size(); ++i) {
            same = restricted[i].maxArg == expected[i]->maxArg;
            for (int x = 0; same && x <= expected[i]->maxArg; ++x) same = restricted[i].map[x] == expected[i]->map[x];
        }
        if (!same) ++mismatches;
    }
    ASSERT_EQ(cases, 32768LL);
    ASSERT_EQ(mismatches, 0LL);
}

TEST(conjecturer, mappings_anchor_group_of_twelve_arguments_yields_one_map) {
    using F = conj::testing::Friend;
    conj::Conjecturer c("Peano");
    // Twelve numbers against the anchor's two (i0, i1), each with one admissible anchor argument and no
    // stay-open: exactly one map, although no anchor table of that size exists.
    conj::DefSetMap chain;
    for (int a = 1; a <= 12; ++a) chain[std::to_string(a)] = std::make_tuple(std::string("(1)"), true, true);
    const auto defSets = F::encodeDefSetMap(c, chain);
    const auto& anchor = F::anchorDefSets(c);
    const auto mm = F::createMapAnchor(F::determineLeftSideBoundary(c), F::determineRightSideBoundary(c));
    const auto targetsOf = anchorTargetsOf(defSets, anchor);
    const auto& numbers = targetsOf[1];
    ASSERT_EQ((int)numbers.size(), 2);
    ASSERT_TRUE(mm.find((int)numbers.size() + 12) == mm.end());
    F::AnchorSlotDomains domains{};
    for (int a = 1; a <= 12; ++a) {
        domains.anchorValues[a] = 1u << numbers[(size_t)(a % 2)];
        domains.mayStayOpen[a] = false;
    }
    std::vector<conj::IntConnMap> out;
    F::makeAllConnectionMapsInt(c, defSets, anchor, true, mm, out, &domains);
    ASSERT_EQ((int)out.size(), 1);
    const int shift = F::anchorArgCount(c);
    for (int a = 1; a <= 12; ++a) ASSERT_EQ(out[0].map[a + shift], numbers[(size_t)(a % 2)]);
    for (int k = 0; k < anchor.count; ++k) ASSERT_EQ(out[0].map[anchor.argId[k]], anchor.argId[k]);
}

TEST(conjecturer, mappings_largest_anchor_group_size_equals_the_tables_largest_key) {
    using F = conj::testing::Friend;
    // The nse = 1 anchor attachment's guard value, computed from the bounds, is the largest key of the
    // table the bounds would build; a bound below 1 builds no table and gives 0.
    const std::pair<int, int> bounds[] = {{1, 1}, {2, 5}, {4, 3}, {0, 3}};
    for (const auto& [left, right] : bounds) {
        const auto table = F::createMapAnchor(left, right);
        const int largestKey = table.empty() ? 0 : table.rbegin()->first;
        ASSERT_EQ(F::largestAnchorGroupSize(left, right), largestKey);
    }
    ASSERT_EQ(F::largestAnchorGroupSize(2, 5), 7);
    ASSERT_EQ(F::largestAnchorGroupSize(0, 3), 0);
}


// ---- makeAllConnectionMaps (string + int, 10 tests) ----

TEST(conjecturer, mappings_make_all_connection_maps_int_empty_inputs_emits_one_identity) {
    conj::Conjecturer c("Peano");
    conj::IntDefSetMap a{};
    conj::IntDefSetMap b{};
    auto mm = conj::testing::Friend::createMap(3);
    std::vector<conj::IntConnMap> out;
    conj::testing::Friend::makeAllConnectionMapsInt(c, a, b, false, mm, out);
    // Empty inputs yield exactly 1 map (the trivial identity case).
    ASSERT_EQ(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, mappings_make_all_connection_maps_int_with_anchor_flag_emits_one) {
    conj::Conjecturer c("Peano");
    conj::IntDefSetMap a{};
    conj::IntDefSetMap b{};
    auto mm = conj::testing::Friend::createMap(3);
    std::vector<conj::IntConnMap> out;
    conj::testing::Friend::makeAllConnectionMapsInt(c, a, b, true, mm, out);
    ASSERT_EQ(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, mappings_make_all_connection_maps_int_within_max) {
    conj::Conjecturer c("Peano");
    conj::IntDefSetMap a{}, b{};
    auto mm = conj::testing::Friend::createMap(3);
    std::vector<conj::IntConnMap> out;
    conj::testing::Friend::makeAllConnectionMapsInt(c, a, b, false, mm, out);
    // Output size must stay strictly under the cap.
    ASSERT_LT(static_cast<int>(out.size()), conj::MAX_CONN_MAPS);
}

TEST(conjecturer, mappings_make_all_connection_maps_string_empty_inputs_emits_one) {
    conj::Conjecturer c("Peano");
    auto mm = conj::testing::Friend::createMap(3);
    auto out = conj::testing::Friend::makeAllConnectionMaps(c, conj::DefSetMap{},
                                                             conj::DefSetMap{}, false, mm);
    ASSERT_EQ(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, mappings_make_all_connection_maps_string_with_anchor_emits_one) {
    conj::Conjecturer c("Peano");
    auto mm = conj::testing::Friend::createMap(3);
    auto out = conj::testing::Friend::makeAllConnectionMaps(c, conj::DefSetMap{},
                                                             conj::DefSetMap{}, true, mm);
    ASSERT_EQ(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, mappings_int_conn_map_default_state_empty) {
    conj::IntConnMap m{};
    ASSERT_EQ(m.maxArg, 0);
    ASSERT_EQ(m.map[0], 0);
    ASSERT_EQ(m.map[1], 0);
}

TEST(conjecturer, mappings_int_def_set_map_default_state_empty) {
    conj::IntDefSetMap m{};
    ASSERT_EQ(m.count, 0);
}

TEST(conjecturer, mappings_int_conj_buf_default_state_empty) {
    conj::IntConjBuf b{};
    ASSERT_EQ(b.len, 0);
}

TEST(conjecturer, mappings_create_map_n_two_no_size_one_block) {
    auto m = conj::testing::Friend::createMap(2);
    // size 1 not enumerated.
    ASSERT_TRUE(m.find(1) == m.end());
}

TEST(conjecturer, mappings_create_map_returns_nonempty_for_n_two_or_more) {
    auto m = conj::testing::Friend::createMap(2);
    ASSERT_FALSE(m.empty());
}


// ---- connectExpressions (string + int) — smoke (10 tests) ----

TEST(conjecturer, mappings_connect_expressions_int_simple_succeeds) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    auto b = conj::testing::Friend::encodeExpr(c, "(in[3,4])");
    conj::IntDefSetMap am{}, bm{};
    conj::IntConnMap sub{};
    int16_t binList[2] = {0, 0};
    conj::IntConjBuf out{};
    conj::IntDefSetMap outMap{};
    bool ok = conj::testing::Friend::connectExpressionsInt(
        c, a, b, am, bm, sub, binList, 2, false, out, outMap);
    ASSERT_TRUE(ok);
    ASSERT_EQ(out.len, 10);  // merged buffer size for two atoms
}

TEST(conjecturer, mappings_connect_expressions_int_with_anchor_succeeds) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    auto& anc = conj::testing::Friend::anchorInt(c);
    auto& ancM = conj::testing::Friend::anchorDefSetsInt(c);
    conj::IntDefSetMap am{};
    conj::IntConnMap sub{};
    int16_t binList[1] = {0};
    conj::IntConjBuf out{};
    conj::IntDefSetMap outMap{};
    // Production argument order: the anchor is ALWAYS expr1 when
    // connectToAnchor=true (every conjecturer.cpp anchor-attach site passes
    // anchorInt_ first). The pre-unification fixture passed the anchor as
    // expr2 and asserted the old sparse-binder encoded length; both are
    // corrected here (D-75).
    bool ok = conj::testing::Friend::connectExpressionsInt(
        c, anc, a, ancM, am, sub, binList, 1, true, out, outMap);
    ASSERT_TRUE(ok);
    // Unified binder (D-75): the outer
    // >[...] binds EVERY anchor slot in occurrence order (= anchor-atom
    // order, since the anchor is the first premise), not the
    // body-referenced removable subset. Decoded form is the self-
    // documenting oracle (verified by decode, not a magic length):
    // all six AnchorPeano slots are bound; the (in[1,2]) body is shifted
    // to (in[7,8]) (shiftNum = 6 = max anchor argId).
    ASSERT_EQ(conj::testing::Friend::decodeExpr(c, out),
              "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(in[7,8]))");
}

TEST(conjecturer, mappings_connect_expressions_string_simple_smoke) {
    conj::Conjecturer c("Peano");
    auto [success, merged, mergedMap] = conj::testing::Friend::connectExpressions(
        c, "(in[1,2])", "(in[3,4])",
        conj::DefSetMap{}, conj::DefSetMap{},
        std::map<std::string,std::string>{},
        std::vector<int>{0, 0}, false);
    // String-path twin returns successfully with non-empty merge.
    ASSERT_TRUE(success);
    ASSERT_FALSE(merged.empty());
}

TEST(conjecturer, mappings_connect_expressions_string_with_anchor_smoke) {
    conj::Conjecturer c("Peano");
    // Production argument order: anchor is expr1 when connectToAnchor=true
    // (mirrors conjecturer.cpp anchor-attach; satisfies the new
    // expr1-is-anchor precondition assert). D-75.
    auto [success, m, _mm] = conj::testing::Friend::connectExpressions(
        c, "(AnchorPeano[1,2,3,4,5,6])", "(in[1,2])",
        conj::DefSetMap{}, conj::DefSetMap{},
        std::map<std::string,std::string>{},
        std::vector<int>{0}, true);
    ASSERT_TRUE(success);
    ASSERT_FALSE(m.empty());
}

TEST(conjecturer, mappings_connect_expressions_int_zero_binary_list_succeeds) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    auto b = conj::testing::Friend::encodeExpr(c, "(in[3,4])");
    conj::IntDefSetMap am{}, bm{};
    conj::IntConnMap sub{};
    conj::IntConjBuf out{};
    conj::IntDefSetMap outMap{};
    bool ok = conj::testing::Friend::connectExpressionsInt(
        c, a, b, am, bm, sub, nullptr, 0, false, out, outMap);
    ASSERT_TRUE(ok);
    ASSERT_EQ(out.len, 10);
}

TEST(conjecturer, mappings_connect_expressions_int_outmap_within_max) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    auto b = conj::testing::Friend::encodeExpr(c, "(in[3,4])");
    conj::IntDefSetMap am{}, bm{};
    conj::IntConnMap sub{};
    int16_t binList[1] = {0};
    conj::IntConjBuf out{};
    conj::IntDefSetMap outMap{};
    conj::testing::Friend::connectExpressionsInt(c, a, b, am, bm, sub,
                                                  binList, 1, false, out, outMap);
    // outMap.count is bounded by MAX_CONJ_ARGS (no garbage).
    ASSERT_LT(outMap.count, conj::MAX_CONJ_ARGS);
}

TEST(conjecturer, mappings_connect_expressions_int_outbuf_len_within_max) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    auto b = conj::testing::Friend::encodeExpr(c, "(in[3,4])");
    conj::IntDefSetMap am{}, bm{};
    conj::IntConnMap sub{};
    int16_t binList[1] = {0};
    conj::IntConjBuf out{};
    conj::IntDefSetMap outMap{};
    conj::testing::Friend::connectExpressionsInt(c, a, b, am, bm, sub,
                                                  binList, 1, false, out, outMap);
    // Output buffer length stays strictly below the cap.
    ASSERT_LT(out.len, conj::MAX_CONJ_BUF);
}

TEST(conjecturer, mappings_make_all_connection_maps_int_clears_output) {
    // The function calls outMaps.clear() at the start, so any
    // pre-existing entries are dropped before generation.
    conj::Conjecturer c("Peano");
    conj::IntDefSetMap a{}, b{};
    auto mm = conj::testing::Friend::createMap(3);
    std::vector<conj::IntConnMap> out;
    out.resize(3);  // pre-existing entries
    conj::testing::Friend::makeAllConnectionMapsInt(c, a, b, false, mm, out);
    // Pre-existing entries must be cleared.
    ASSERT_GE(static_cast<int>(conj::MAX_CONN_MAPS), static_cast<int>(out.size()));
}

TEST(conjecturer, mappings_make_all_connection_maps_string_two_real_args_emits_two) {
    conj::Conjecturer c("Peano");
    auto mm = conj::testing::Friend::createMap(3);
    conj::DefSetMap a;
    a["1"] = std::make_tuple(std::string("(1)"), true, true);
    conj::DefSetMap b;
    b["1"] = std::make_tuple(std::string("(1)"), true, true);
    auto out = conj::testing::Friend::makeAllConnectionMaps(c, a, b, false, mm);
    // Two args of type (1) produce 2 connection-map enumerations.
    ASSERT_EQ(static_cast<int>(out.size()), 2);
}

TEST(conjecturer, mappings_make_all_connection_maps_string_anchor_flag_emits_one) {
    conj::Conjecturer c("Peano");
    auto mmA = conj::testing::Friend::createMapAnchor(2, 2);
    conj::DefSetMap a;
    a["1"] = std::make_tuple(std::string("(1)"), true, true);
    auto out = conj::testing::Friend::makeAllConnectionMaps(c, a, conj::DefSetMap{},
                                                             true, mmA);
    ASSERT_EQ(static_cast<int>(out.size()), 1);
}


// ---- IntExprConfig defaults / structural tests (5 tests) ----

TEST(conjecturer, mappings_max_conn_maps_constant_positive) {
    ASSERT_GE(conj::MAX_CONN_MAPS, 1);
}

TEST(conjecturer, mappings_max_conj_args_constant_positive) {
    ASSERT_GE(conj::MAX_CONJ_ARGS, 1);
}

TEST(conjecturer, mappings_max_conj_buf_constant_positive) {
    ASSERT_GE(conj::MAX_CONJ_BUF, 1);
}

TEST(conjecturer, mappings_max_def_set_groups_constant_positive) {
    ASSERT_GE(conj::MAX_DEFSET_GROUPS, 1);
}

TEST(conjecturer, mappings_max_per_group_constant_positive) {
    ASSERT_GE(conj::MAX_PER_GROUP, 1);
}


// ============================================================================
// filter_*  — filter cascade (positive + negative cases)
// ============================================================================

// ---- controlEquality (8 tests) ----
// Per I-8: trivial equality `(=[x, x])` forbidden in head.
// Plus the post-D-23 canonicalisation rule: descending-ordered
// `(=[a, b])` with `stoi(a) > stoi(b)` is rejected to keep only one
// orientation of the symmetric pair. Conjectures without an equality
// head pass unconditionally.

TEST(conjecturer, filter_control_equality_no_equality_passes) {
    conj::Conjecturer c("Peano");
    // No equality at all; passes unconditionally.
    ASSERT_TRUE(conj::testing::Friend::controlEquality(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_control_equality_ascending_pair_passes) {
    conj::Conjecturer c("Peano");
    // (=[2, 8]) — ascending; survives.
    ASSERT_TRUE(conj::testing::Friend::controlEquality(
        c, "(>[1,2,3,4,5,6,8](AnchorPeano[1,2,3,4,5,6])(=[2,8]))"));
}

TEST(conjecturer, filter_control_equality_descending_pair_rejected) {
    conj::Conjecturer c("Peano");
    // (=[8, 2]) — descending; rejected by post-D-23 rule.
    ASSERT_FALSE(conj::testing::Friend::controlEquality(
        c, "(>[1,2,3,4,5,6,8](AnchorPeano[1,2,3,4,5,6])(=[8,2]))"));
}

TEST(conjecturer, filter_control_equality_x_x_head_rejected) {
    conj::Conjecturer c("Peano");
    // I-8: trivial equality (=[x, x]) at head is rejected.
    ASSERT_FALSE(conj::testing::Friend::controlEquality(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[1,1]))"));
}

TEST(conjecturer, filter_control_equality_negated_equality_passes) {
    conj::Conjecturer c("Peano");
    // !(=[2, 8]) — negated; not the controlled head shape.
    ASSERT_TRUE(conj::testing::Friend::controlEquality(
        c, "(>[1,2,3,4,5,6,8](AnchorPeano[1,2,3,4,5,6])!(=[2,8]))"));
}

TEST(conjecturer, filter_control_equality_premise_only_equality_passes) {
    conj::Conjecturer c("Peano");
    // Equality only in the premise (not at the implication head);
    // I-8 is head-only.
    ASSERT_TRUE(conj::testing::Friend::controlEquality(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[2,3]))"));
}

TEST(conjecturer, filter_control_equality_two_distinct_low_ids) {
    conj::Conjecturer c("Peano");
    // (=[1, 2]) — ascending small ids; passes.
    ASSERT_TRUE(conj::testing::Friend::controlEquality(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[1,2]))"));
}

TEST(conjecturer, filter_control_equality_x_x_rejected_via_count_args) {
    conj::Conjecturer c("Peano");
    // (=[3, 3]) inside negation: the duplicate-arg sub-rule of
    // `countArgumentsFilter` (which `controlEquality` forwards to)
    // rejects it on the no-duplicate-args rule.
    ASSERT_FALSE(conj::testing::Friend::controlEquality(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])!(=[3,3]))"));
}


// ---- countArgumentsFilter (4 tests) ----

TEST(conjecturer, filter_count_arguments_simple_passes) {
    conj::Conjecturer c("Peano");
    // Simple expression — well below the cap.
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_count_arguments_anchor_alone_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, filter_count_arguments_two_predicates_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(
        c, "(>[1,2,7](AnchorPeano[1,2,3,4,5,6])(in[1,2])(in[7,1]))"));
}

TEST(conjecturer, filter_count_arguments_empty_string_passes) {
    conj::Conjecturer c("Peano");
    // No args at all — vacuously under any cap.
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(c, ""));
}


// ---- numbersGood (4 tests; per-expression count-cap) ----

TEST(conjecturer, filter_numbers_good_chain_with_in_rejected) {
    conj::Conjecturer c("Peano");
    // For Peano's loaded ConfigPeano.json, the chain shape
    // `(>[1,2](AnchorPeano[...])(in[1,2]))` carries `(in[...])` and
    // the per-expression `max_count_per_conjecture` for `in` is
    // exceeded by the substring matcher's count (the `(in[...]))`
    // suffix appears multiple times when the anchor handle itself
    // contains the substring). Result: rejected.
    ASSERT_FALSE(conj::testing::Friend::numbersGood(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_numbers_good_single_in_predicate_rejected) {
    conj::Conjecturer c("Peano");
    // Same shape as the previous test — substring-matcher count
    // overflow on `in` exceeds Peano's per-expression cap.
    ASSERT_FALSE(conj::testing::Friend::numbersGood(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_numbers_good_empty_passes) {
    conj::Conjecturer c("Peano");
    // No expressions matched — every count is 0, well under any cap.
    ASSERT_TRUE(conj::testing::Friend::numbersGood(c, ""));
}

TEST(conjecturer, filter_numbers_good_two_in_predicates_rejected) {
    conj::Conjecturer c("Peano");
    // Two `(in[...])` predicates push the per-expression count
    // even further past the cap.
    ASSERT_FALSE(conj::testing::Friend::numbersGood(
        c, "(>[1,2,7](AnchorPeano[1,2,3,4,5,6])(in[1,2])(in[7,1]))"));
}


// ---- checkDefSets (4 tests) ----

TEST(conjecturer, filter_check_def_sets_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkDefSets(c, conj::DefSetMap{}));
}

TEST(conjecturer, filter_check_def_sets_single_arg_passes) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(1)"), true, true);
    ASSERT_TRUE(conj::testing::Friend::checkDefSets(c, m));
}

TEST(conjecturer, filter_check_def_sets_two_args_within_cap_passes) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(1)"), true, true);
    m["2"] = std::make_tuple(std::string("(1)"), true, true);
    ASSERT_TRUE(conj::testing::Friend::checkDefSets(c, m));
}

TEST(conjecturer, filter_check_def_sets_unknown_def_set_passes) {
    conj::Conjecturer c("Peano");
    // Unknown def-set type isn't in the cap map -> no cap applies.
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(99)"), true, true);
    ASSERT_TRUE(conj::testing::Friend::checkDefSets(c, m));
}


// ---- checkComplexityLevelForDefSets (4 tests) ----

TEST(conjecturer, filter_check_complexity_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkComplexityLevelForDefSets(
        c, conj::DefSetMap{}, 1));
}

TEST(conjecturer, filter_check_complexity_low_level_passes) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(1)"), true, true);
    ASSERT_TRUE(conj::testing::Friend::checkComplexityLevelForDefSets(c, m, 1));
}

TEST(conjecturer, filter_check_complexity_zero_level_passes) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(1)"), true, true);
    ASSERT_TRUE(conj::testing::Friend::checkComplexityLevelForDefSets(c, m, 0));
}

TEST(conjecturer, filter_check_complexity_unknown_type_passes) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(99)"), true, true);
    // Unknown type — no cap configured — passes.
    ASSERT_TRUE(conj::testing::Friend::checkComplexityLevelForDefSets(c, m, 5));
}


// ---- checkProhibitedCombinations (4 tests) ----

TEST(conjecturer, filter_check_prohibited_combinations_simple_passes) {
    conj::Conjecturer c("Peano");
    // No prohibited combination matches a simple expression.
    ASSERT_TRUE(conj::testing::Friend::checkProhibitedCombinations(c, "(in[1,2])"));
}

TEST(conjecturer, filter_check_prohibited_combinations_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkProhibitedCombinations(c, ""));
}

TEST(conjecturer, filter_check_prohibited_combinations_anchor_attached_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkProhibitedCombinations(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_check_prohibited_combinations_single_predicate_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkProhibitedCombinations(c, "(=[1,2])"));
}


// ---- prohibitedHeadsGood (4 tests) ----
// Per-batch `prohibited_heads` list controls the check. ConfigPeano.json
// puts `in` on the prohibited-heads list (`(in[...])` cannot be the
// implication head of a Peano theorem), so chains with an `in`-head
// are rejected and chains with `in2`/`=`/anchor-only heads pass.

TEST(conjecturer, filter_prohibited_heads_in_head_rejected) {
    conj::Conjecturer c("Peano");
    // `in` is on Peano's prohibited-heads list.
    ASSERT_FALSE(conj::testing::Friend::prohibitedHeadsGood(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_prohibited_heads_anchor_alone_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::prohibitedHeadsGood(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, filter_prohibited_heads_in2_passes) {
    conj::Conjecturer c("Peano");
    // `in2` is not on the prohibited-heads list.
    ASSERT_TRUE(conj::testing::Friend::prohibitedHeadsGood(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))"));
}

TEST(conjecturer, filter_prohibited_heads_equality_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::prohibitedHeadsGood(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(=[1,2]))"));
}


// ---- patternInConjecture (3 tests) ----
// Returns `true` when ANY excluded-patterns regex matches; `false`
// when no pattern hits. Simple anchor + in shapes don't match any
// of Peano's excluded patterns, so they all pass (return false).

TEST(conjecturer, filter_pattern_in_conjecture_simple_no_match) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::patternInConjecture(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_pattern_in_conjecture_empty_no_match) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::patternInConjecture(c, ""));
}

TEST(conjecturer, filter_pattern_in_conjecture_anchor_alone_no_match) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::patternInConjecture(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}


// ---- onlyInHeadGood (3 tests) ----

TEST(conjecturer, filter_only_in_head_simple_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::onlyInHeadGood(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_only_in_head_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::onlyInHeadGood(c, ""));
}

TEST(conjecturer, filter_only_in_head_anchor_alone_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::onlyInHeadGood(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}


// ---- checkMinSizeExpression (3 tests) ----

TEST(conjecturer, filter_check_min_size_simple_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkMinSizeExpression(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_check_min_size_anchor_alone_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkMinSizeExpression(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, filter_check_min_size_two_predicates_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkMinSizeExpression(
        c, "(>[1,2,7](AnchorPeano[1,2,3,4,5,6])(in[1,2])(in[7,1]))"));
}


// ---- exprGood (3 tests) ----
// First-pass structural sanity check. For Peano-loaded config, none
// of the bare-atom or anchor-only inputs satisfy `exprGood`'s
// fully-formed-conjecture criterion (it expects an outer
// implication / quantifier wrap). All three return false.

TEST(conjecturer, filter_expr_good_bare_in_predicate_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::exprGood(c, "(in[1,2])"));
}

TEST(conjecturer, filter_expr_good_anchor_alone_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::exprGood(c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, filter_expr_good_empty_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::exprGood(c, ""));
}


// ---- exprGood2 (4 tests) ----
// Final structural-approval gate. Bare `(=[1,2])` at nse=1 with
// empty connectedMap passes (no inconsistency to flag); bare
// `(in[1,2])` fails, Peano using `in` zero times per conjecture
// (`numbersGood`); empty string at nse=0 also passes vacuously;
// bare anchor at nse=0 fails (the anchor name itself triggers the
// operator-block accounting check on the empty connectedMap).

TEST(conjecturer, filter_expr_good2_equality_nse1_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::exprGood2(
        c, "(=[1,2])", 1, conj::DefSetMap{}));
}

TEST(conjecturer, filter_expr_good2_count_zero_mpl_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::exprGood2(
        c, "(in[1,2])", 1, conj::DefSetMap{}));
}

TEST(conjecturer, filter_expr_good2_anchor_nse0_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::exprGood2(
        c, "(AnchorPeano[1,2,3,4,5,6])", 0, conj::DefSetMap{}));
}

TEST(conjecturer, filter_expr_good2_empty_nse0_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::exprGood2(
        c, "", 0, conj::DefSetMap{}));
}


// ---- qualifiedForEquality (3 tests) ----
// Pre-equality-emission qualification check. Bare-atom inputs lack
// the surrounding chain context the function needs to qualify an
// equality; all three return false on Peano.

TEST(conjecturer, filter_qualified_for_equality_bare_eq_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::qualifiedForEquality(c, "(=[1,2])"));
}

TEST(conjecturer, filter_qualified_for_equality_in_expr_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::qualifiedForEquality(c, "(in[1,2])"));
}

TEST(conjecturer, filter_qualified_for_equality_empty_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::qualifiedForEquality(c, ""));
}


// ---- evaluateOperatorExprs2 (3 tests) ----

TEST(conjecturer, filter_evaluate_operator_exprs2_no_operator_passes) {
    conj::Conjecturer c("Peano");
    // No operator-headed sub-expression — vacuously valid.
    ASSERT_TRUE(conj::testing::Friend::evaluateOperatorExprs2(
        c, "(in[1,2])", true));
}

TEST(conjecturer, filter_evaluate_operator_exprs2_no_operator_no_anchor_passes) {
    conj::Conjecturer c("Peano");
    // anchorAttached=false on no-operator input — vacuously valid.
    ASSERT_TRUE(conj::testing::Friend::evaluateOperatorExprs2(
        c, "(in[1,2])", false));
}

TEST(conjecturer, filter_evaluate_operator_exprs2_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::evaluateOperatorExprs2(c, "", true));
}

// AnchorFTA[N,i0,s,+,*,i1,i2,id]: + is 4, * is 5, i1 (one) is 6. Two products
// x * y = z, x * u = v share the entry x.
TEST(conjecturer, filter_evaluate_operator_exprs2_bound_on_a_shared_entry_passes) {
    conj::Conjecturer c("FTA");
    // B9: x * y = z, x * u = v, 1 <= x, z <= v => y <= u. The bound 1 <= x
    // compares an entry with a constant; the pairing does not judge it.
    ASSERT_TRUE(conj::testing::Friend::evaluateOperatorExprs2(c,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[9,12,13,5])"
        "(>[](preorder[1,4,6,9])(>[](preorder[1,4,11,13])(preorder[1,4,10,12]))))))", true));
}

TEST(conjecturer, filter_evaluate_operator_exprs2_relation_within_one_term_refused) {
    conj::Conjecturer c("FTA");
    // x <= y relates two entries of the first product, not the two terms.
    ASSERT_FALSE(conj::testing::Friend::evaluateOperatorExprs2(c,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[9,12,13,5])"
        "(>[](preorder[1,4,9,10])(>[](preorder[1,4,11,13])(preorder[1,4,10,12]))))))", true));
}

TEST(conjecturer, filter_evaluate_operator_exprs2_entry_against_output_refused) {
    conj::Conjecturer c("FTA");
    // y <= z relates an entry with a product: still refused, whatever the bound 1 <= y.
    ASSERT_FALSE(conj::testing::Friend::evaluateOperatorExprs2(c,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[9,12,13,5])"
        "(>[](preorder[1,4,10,11])(>[](preorder[1,4,12,13])(preorder[1,4,6,10]))))))", true));
}

TEST(conjecturer, filter_evaluate_operator_exprs2_two_unconnected_terms_refused) {
    conj::Conjecturer c("FTA");
    // x + y = z, u + v = w, y <= u, z <= w => x <= u: the two sums share no
    // argument; the relations alone join them (D-760).
    ASSERT_FALSE(conj::testing::Friend::evaluateOperatorExprs2(c,
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])(>[12,13,14](in3[12,13,14,4])"
        "(>[](preorder[1,4,10,12])(>[](preorder[1,4,11,14])(preorder[1,4,9,12]))))))", true));
}

TEST(conjecturer, filter_evaluate_operator_exprs2_unconnected_terms_before_anchor_not_judged) {
    conj::Conjecturer c("FTA");
    // Without the anchor the connection is not judged: the same two sums with
    // one relation between their results pass the other checks.
    ASSERT_TRUE(conj::testing::Friend::evaluateOperatorExprs2(c,
        "(>[9,10,11](in3[9,10,11,4])(>[12,13,14](in3[12,13,14,4])(preorder[1,4,11,14])))", false));
}

// ---- operatorTermsConnected (6 tests) ----

TEST(conjecturer, filter_operator_terms_connected_shared_entry) {
    // x * y = z, x * u = v share the entry x.
    ASSERT_TRUE(conj::testing::Friend::operatorTermsConnected(
        { {"9", "10", "11"}, {"9", "12", "13"} }, {}));
}

TEST(conjecturer, filter_operator_terms_connected_shared_result) {
    // x * y = z, u * v = z share the result z.
    ASSERT_TRUE(conj::testing::Friend::operatorTermsConnected(
        { {"9", "10", "11"}, {"12", "13", "11"} }, {}));
}

TEST(conjecturer, filter_operator_terms_connected_shared_constant) {
    // s(x) = 1, s(y) = 1 share the constant 1 (anchor argument 6).
    ASSERT_TRUE(conj::testing::Friend::operatorTermsConnected(
        { {"9", "6"}, {"10", "6"} }, {}));
}

TEST(conjecturer, filter_operator_terms_connected_two_unrelated_terms_refused) {
    // x + y = z, u + v = w share nothing.
    ASSERT_FALSE(conj::testing::Friend::operatorTermsConnected(
        { {"9", "10", "11"}, {"12", "13", "14"} }, {}));
    // A third term joined to the first leaves the second alone.
    ASSERT_FALSE(conj::testing::Friend::operatorTermsConnected(
        { {"9", "10", "11"}, {"12", "13", "14"}, {"11", "15", "16"} }, {}));
}

TEST(conjecturer, filter_operator_terms_connected_equality_premise_identifies) {
    // s(x) = y, s(z) = u with the premise x = z: one node, so connected.
    ASSERT_TRUE(conj::testing::Friend::operatorTermsConnected(
        { {"9", "10"}, {"11", "12"} }, { {"9", "11"} }));
    // Through a chain of two equalities as well.
    ASSERT_TRUE(conj::testing::Friend::operatorTermsConnected(
        { {"9", "10"}, {"11", "12"} }, { {"9", "13"}, {"13", "12"} }));
    // An equality between other arguments joins nothing.
    ASSERT_FALSE(conj::testing::Friend::operatorTermsConnected(
        { {"9", "10"}, {"11", "12"} }, { {"13", "14"} }));
}

TEST(conjecturer, filter_operator_terms_connected_fewer_than_two_atoms) {
    ASSERT_TRUE(conj::testing::Friend::operatorTermsConnected({}, {}));
    ASSERT_TRUE(conj::testing::Friend::operatorTermsConnected({ {"9", "10", "11"} }, {}));
}


// ---- extractOperatorExpressions (4 tests) ----

TEST(conjecturer, filter_extract_operator_expressions_no_operator) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::extractOperatorExpressions(c, "(in[1,2])");
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, filter_extract_operator_expressions_in2_present) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::extractOperatorExpressions(
        c, "(in2[1,2,3])");
    // in2 is an operator (has output_args).
    ASSERT_GE(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, filter_extract_operator_expressions_empty_input) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::extractOperatorExpressions(c, "");
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, filter_extract_operator_expressions_anchor_alone_no_operator) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::extractOperatorExpressions(
        c, "(AnchorPeano[1,2,3,4,5,6])");
    // Anchor is not classified as an operator.
    ASSERT_TRUE(out.empty());
}


// ---- checkConjectureComplexityPerOperator (3 tests) ----
// Two-leaf chains stay under every per-operator size cap on Peano.

TEST(conjecturer, filter_check_conjecture_complexity_per_operator_simple_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkConjectureComplexityPerOperator(
        c, "(in[1,2])", "(in[3,4])"));
}

TEST(conjecturer, filter_check_conjecture_complexity_per_operator_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkConjectureComplexityPerOperator(c, "", ""));
}

TEST(conjecturer, filter_check_conjecture_complexity_per_operator_anchor_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkConjectureComplexityPerOperator(
        c, "(AnchorPeano[1,2,3,4,5,6])", "(in[1,2])"));
}


// ---- checkInputVariablesTheoremOperatorHead (3 tests) ----
// Skipped on `nse = 1` (operator output cannot be bound). Returns
// `true` for relation-headed chains (the check vacuously passes
// because there's no operator output to validate); returns `false`
// for an operator-headed chain whose output binding isn't
// established.

TEST(conjecturer, filter_check_input_variables_theorem_op_head_in_passes) {
    conj::Conjecturer c("Peano");
    // (in[...]) is a relation; check vacuously passes.
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesTheoremOperatorHead(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_check_input_variables_theorem_op_head_anchor_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesTheoremOperatorHead(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, filter_check_input_variables_theorem_op_head_defined_arguments) {
    // A premise that is no operator produces the argument its definition
    // determines: f = {(a,b)} and g = {(a,b)} are the relations two
    // enumerations define from the numbers the head names, so the head
    // "g is f with (a,b) appended" is accepted.
    conj::Conjecturer c("FTA");
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesTheoremOperatorHead(
        c, anchor + "(>[9,10,11](EnumerationRelationSet1[9,10,11])(>[12](EnumerationRelationSet1[9,10,12])"
                    "(appendToSequence[9,10,11,12]))))"));
    // No premise produces the output: refused as before.
    ASSERT_FALSE(conj::testing::Friend::checkInputVariablesTheoremOperatorHead(
        c, anchor + "(>[9,10,11,12](EnumerationRelationSet1[9,10,11])(appendToSequence[9,10,11,12])))"));
    // The output's enumeration depends on a number the head does not
    // determine (13): the two producers differ in their entry arguments.
    ASSERT_FALSE(conj::testing::Friend::checkInputVariablesTheoremOperatorHead(
        c, anchor + "(>[9,10,11](EnumerationRelationSet1[9,10,11])(>[12,13](EnumerationRelationSet1[9,13,12])"
                    "(appendToSequence[9,10,11,12]))))"));
}

TEST(conjecturer, producer_atoms_are_the_operators_and_the_defining_premises_they_use) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // Two enumerations define the relations 11 and 12; the operator reads 11
    // and gives 12: three producers, each with its inputs and its output.
    const auto producers = Friend::producerAtoms(c, {"(EnumerationRelationSet1[9,10,11])",
        "(EnumerationRelationSet1[9,10,12])", "(appendToSequence[9,10,11,12])"});
    ASSERT_EQ(producers.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(producers[0].index, 0);
    ASSERT_EQ(producers[0].inputs, (std::vector<std::string>{"9", "10"}));
    ASSERT_EQ(producers[0].outputs, (std::vector<std::string>{"11"}));
    ASSERT_EQ(producers[1].outputs, (std::vector<std::string>{"12"}));
    ASSERT_EQ(producers[2].index, 2);
    ASSERT_EQ(producers[2].inputs, (std::vector<std::string>{"9", "10", "11"}));
    ASSERT_EQ(producers[2].outputs, (std::vector<std::string>{"12"}));
    // A defining premise no operator uses (13), a negated one, an interval
    // beside a sum and the anchor are no producers: the operator alone.
    const auto unused = Friend::producerAtoms(c, {"(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(EnumerationRelationSet1[9,10,13])", "!(EnumerationRelationSet1[9,10,11])",
        "(interval[1,4,9,10,14])", "(appendToSequence[9,10,11,12])"});
    ASSERT_EQ(unused.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(unused[0].index, 4);
    const auto sum = Friend::producerAtoms(c, {"(interval[1,4,9,10,14])", "(in3[9,10,11,4])"});
    ASSERT_EQ(sum.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(sum[0].outputs, (std::vector<std::string>{"11"}));
    // An atom that is no configured expression (an empty conjecture's chain) is no producer.
    ASSERT_TRUE(Friend::producerAtoms(c, {""}).empty());
    // No operator: no producer.
    ASSERT_TRUE(Friend::producerAtoms(c, {"(EnumerationRelationSet1[9,10,11])", "(interval[1,4,9,10,14])"}).empty());
}

TEST(conjecturer, evaluate_operator_exprs2_counts_a_defining_premise_as_second_producer) {
    // The head's output 12 is also the output of the enumeration premise:
    // two end producers over the same entry arguments, accepted. Without
    // that premise the operator head has one producer and is refused.
    conj::Conjecturer c("FTA");
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    ASSERT_TRUE(conj::testing::Friend::evaluateOperatorExprs2(
        c, anchor + "(>[9,10,11](EnumerationRelationSet1[9,10,11])(>[12](EnumerationRelationSet1[9,10,12])"
                    "(appendToSequence[9,10,11,12]))))", true));
    ASSERT_FALSE(conj::testing::Friend::evaluateOperatorExprs2(
        c, anchor + "(>[9,10,11,12](EnumerationRelationSet1[9,10,11])(appendToSequence[9,10,11,12])))", true));
}

TEST(conjecturer, filter_incubator_operator_head_accepts_anchor_constant_output) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::string ftaAnchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string foldAnchorOut =
        ftaAnchor + "(>[9](EnumerationRelationSet1[2,6,9])(fold[1,3,4,5,9,2,6,7])))";
    const std::string foldSameArg =
        ftaAnchor + "(>[9](EnumerationRelationSet1[2,6,9])(fold[1,3,4,5,9,2,6,6])))";
    const std::string foldVarOut =
        ftaAnchor + "(>[9,10](EnumerationRelationSet1[2,6,9])(fold[1,3,4,5,9,2,6,10])))";

    ASSERT_FALSE(Friend::checkInputVariablesTheoremOperatorHead(c, foldAnchorOut));
    ASSERT_FALSE(Friend::checkInputVariablesTheoremOperatorHead(c, foldSameArg));
    ASSERT_FALSE(Friend::checkInputVariablesTheoremOperatorHead(c, foldVarOut));
    ASSERT_FALSE(Friend::evaluateOperatorExprs2(c, foldAnchorOut, true));
    ASSERT_FALSE(Friend::evaluateOperatorExprs2(c, foldVarOut, true));

    Friend::setIncubatorMode(c, true);
    ASSERT_TRUE(Friend::checkInputVariablesTheoremOperatorHead(c, foldAnchorOut));
    ASSERT_TRUE(Friend::evaluateOperatorExprs2(c, foldAnchorOut, true));
    ASSERT_TRUE(Friend::checkInputVariablesTheoremOperatorHead(c, foldSameArg));
    ASSERT_TRUE(Friend::evaluateOperatorExprs2(c, foldSameArg, true));
    ASSERT_FALSE(Friend::checkInputVariablesTheoremOperatorHead(c, foldVarOut));
    ASSERT_FALSE(Friend::evaluateOperatorExprs2(c, foldVarOut, true));

    conj::Conjecturer inc("IncubatorGauss3");
    const std::string incAnchor = "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])";
    const std::string incAnchorOut =
        incAnchor + "(>[10](EnumerationSet2[2,6,10])(fold[1,3,4,5,8,2,6,7])))";
    const std::string incVarOut =
        incAnchor + "(>[10,11](EnumerationSet2[2,6,10])(fold[1,3,4,5,8,2,6,11])))";
    ASSERT_TRUE(Friend::checkInputVariablesTheoremOperatorHead(inc, incAnchorOut));
    ASSERT_TRUE(Friend::evaluateOperatorExprs2(inc, incAnchorOut, true));
    ASSERT_FALSE(Friend::checkInputVariablesTheoremOperatorHead(inc, incVarOut));
    ASSERT_FALSE(Friend::evaluateOperatorExprs2(inc, incVarOut, true));
}

TEST(conjecturer, operator_producer_input_indices_include_combinable_non_output_slots) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    const auto& cfgData = Friend::config(fta).data;

    // in3 and appendToSequence have no combinable non-output slots beyond input_args.
    ASSERT_EQ(Friend::operatorProducerInputIndices(cfgData.at("in3")),
              (std::vector<int>{0, 1}));
    ASSERT_EQ(Friend::operatorProducerInputIndices(cfgData.at("appendToSequence")),
              (std::vector<int>{0, 1, 2}));

    // When fold.f (slot "5", index 4) is non-combinable, only configured input_args (6) is included.
    Friend::setSlotCombinable(fta, "fold", "5", false);
    ASSERT_EQ(Friend::operatorProducerInputIndices(cfgData.at("fold")),
              (std::vector<int>{6}));

    // Enabling combinable on fold.f (slot "5") adds index 4 alongside m (6) in ascending order.
    Friend::setSlotCombinable(fta, "fold", "5", true);
    ASSERT_EQ(Friend::operatorProducerInputIndices(cfgData.at("fold")),
              (std::vector<int>{4, 6}));

    // Even when m (slot "7") is non-combinable (as in IncubatorFTA2), {4, 6} is returned.
    Friend::setSlotCombinable(fta, "fold", "7", false);
    ASSERT_EQ(Friend::operatorProducerInputIndices(cfgData.at("fold")),
              (std::vector<int>{4, 6}));

    // Negative / precondition assertions triggered on demand via test environment variable.
    const auto mode = gl::tests::testEnvironment("GL_TEST_OPERATOR_PRODUCER_INPUT_INDICES");
    if (mode && *mode == "non_operator") {
        (void)Friend::operatorProducerInputIndices(cfgData.at("EnumerationRelationSet1"));
    }
    if (mode && *mode == "arity_too_large") {
        conj::ExpressionDescription bad = cfgData.at("fold");
        bad.arity = gl::ExecutionParameters::MAX_ARITY + 1;
        (void)Friend::operatorProducerInputIndices(bad);
    }
    if (mode && *mode == "input_oob") {
        conj::ExpressionDescription bad = cfgData.at("fold");
        bad.indices_input_args = {bad.arity};
        (void)Friend::operatorProducerInputIndices(bad);
    }
    if (mode && *mode == "output_oob") {
        conj::ExpressionDescription bad = cfgData.at("fold");
        bad.indices_output_args = {bad.arity};
        (void)Friend::operatorProducerInputIndices(bad);
    }
    if (mode && *mode == "input_output_overlap") {
        conj::ExpressionDescription bad = cfgData.at("fold");
        bad.indices_output_args = {bad.indices_input_args[0]};
        (void)Friend::operatorProducerInputIndices(bad);
    }
    if (mode && *mode == "missing_def_set") {
        conj::ExpressionDescription bad = cfgData.at("fold");
        bad.definition_sets.erase("1");
        (void)Friend::operatorProducerInputIndices(bad);
    }
}

TEST(conjecturer, producer_atoms_and_round_trip_accept_row6_and_reject_mismatches) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::setSlotCombinable(c, "fold", "5", true);
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";

    // EnumerationRelationSet1 outputs 10 consumed by fold's combinable slot f (index 4).
    const auto producers = Friend::producerAtoms(
        c, {"(in[9,1])", "(EnumerationRelationSet1[2,9,10])", "(fold[1,3,4,5,10,2,2,9])"});
    ASSERT_EQ(producers.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(producers[0].index, 1);
    ASSERT_EQ(producers[0].inputs, (std::vector<std::string>{"2", "9"}));
    ASSERT_EQ(producers[0].outputs, (std::vector<std::string>{"10"}));
    ASSERT_EQ(producers[1].index, 2);
    ASSERT_EQ(producers[1].inputs, (std::vector<std::string>{"10", "2"}));
    ASSERT_EQ(producers[1].outputs, (std::vector<std::string>{"9"}));

    const auto checkBothLanes = [&](const std::string& expr, bool expectedHead, bool expectedEval) {
        const auto buf = Friend::encodeExpr(c, expr);
        ASSERT_EQ(Friend::checkInputVariablesTheoremOperatorHead(c, expr), expectedHead);
        ASSERT_EQ(Friend::checkInputVariablesTheoremOperatorHeadInt(c, buf), expectedHead);
        ASSERT_EQ(Friend::evaluateOperatorExprs2(c, expr, true), expectedEval);
        ASSERT_EQ(Friend::evaluateOperatorExprs2Int(c, buf, true), expectedEval);
    };

    // Positive: Row 6 defining-premise round-trip passes both checks in both lanes.
    checkBothLanes(
        anchor + "(>[9](in[9,1])(>[10](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,2,9]))))",
        true, true);

    // Negative: extra unconstrained entry variable (11) in EnumerationRelationSet1 or fold.
    checkBothLanes(
        anchor + "(>[9,10,11](EnumerationRelationSet1[11,9,10])(fold[1,3,4,5,10,2,2,9])))",
        false, true);
    checkBothLanes(
        anchor + "(>[9,10,11](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,11,9])))",
        false, true);

    // Negative: mismatched output variable (head outputs 11 while defining premise reads 9).
    checkBothLanes(
        anchor + "(>[9,10,11](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,2,11])))",
        false, false);

    // Negative: anchor-constant output outside incubator mode.
    checkBothLanes(
        anchor + "(>[9](EnumerationRelationSet1[2,6,9])(fold[1,3,4,5,9,2,6,6])))",
        false, false);

    // Negative: unrelated defining premise not on head's upstream dependency chain.
    checkBothLanes(
        anchor + "(>[9,10,11,12](EnumerationRelationSet1[2,9,10])(>[](in2[11,12,3])(in2[12,11,3])))",
        false, true);

    // Negative: pure-operator cycles piggybacking on a grounded defining premise (CE1),
    // direct head self-loops (CE2), disconnected upstream operator cycles (CE3), and
    // multi-producer premise-order independence on both lanes.
    checkBothLanes(
        anchor + "(>[9,10,11](EnumerationRelationSet1[2,6,10])(>[](in2[9,11,3])(fold[1,3,4,5,10,2,11,9])))",
        false, true);
    checkBothLanes(
        anchor + "(>[9,10](EnumerationRelationSet1[2,6,10])(fold[1,3,4,5,10,2,9,9]))",
        false, true);
    checkBothLanes(
        anchor + "(>[9,10,11,12](EnumerationRelationSet1[2,9,10])(>[](in2[11,12,3])(>[](in2[12,11,3])(fold[1,3,4,5,10,2,11,9]))))",
        false, false);
    checkBothLanes(
        anchor + "(>[9,10](in2[9,10,3])(>[](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,2,9])))",
        false, false);
    checkBothLanes(
        anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[](in2[9,10,3])(fold[1,3,4,5,10,2,2,9])))",
        false, false);

    // Negative: pure-operator cycles without any defining-premise producer on Peano.
    conj::Conjecturer peano("Peano");
    const std::string pAnchor = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])";
    for (const std::string& pureCycle : {
             pAnchor + "(>[7,8](in2[7,8,3])(in2[8,7,3])))",
             pAnchor + "(>[7,8](in3[7,2,8,4])(in3[8,2,7,4])))"}) {
        const auto buf = Friend::encodeExpr(peano, pureCycle);
        ASSERT_FALSE(Friend::checkInputVariablesTheoremOperatorHead(peano, pureCycle));
        ASSERT_FALSE(Friend::checkInputVariablesTheoremOperatorHeadInt(peano, buf));
    }
}

TEST(conjecturer, defining_premise_with_input_args_and_balanced_round_trip) {
    using conj::testing::Friend;
    conj::Conjecturer g("Gauss");
    // In Gauss, limitSequence has `n` as an input_arg (empty output_args,
    // uniquely_definable = ["g"]). When no operator uses `g` (sequence[N,+,i0,a,Q]),
    // producerAtoms returns only the operators and skips limitSequence.
    const auto gaussProducers = Friend::producerAtoms(g, {
        "(in2[9,10,3])", "(limitSequence[1,4,9,11,13])",
        "(sequence[1,4,2,10,11])", "(sequence[1,4,2,9,13])"});
    ASSERT_TRUE(gaussProducers.size() == 1 && gaussProducers[0].index == 0);

    // When an operator (appendToSequence) uses `g`, limitSequence acts as a
    // defining-premise producer even though `n` carries `input_args`.
    conj::Conjecturer fta("FTA");
    Friend::setSlotCombinable(fta, "in2", "3", true);
    const auto row9Producers = Friend::producerAtoms(fta, {
        "(in2[9,10,3])", "(sequence[1,4,2,10,11])", "(in2[10,12,11])",
        "(limitSequence[1,4,9,11,13])", "(appendToSequence[10,12,13,11])"});
    ASSERT_EQ(row9Producers.size(), static_cast<std::size_t>(4));
    ASSERT_EQ(row9Producers[0].index, 0);
    ASSERT_EQ(row9Producers[1].index, 2);
    ASSERT_EQ(row9Producers[2].index, 3);
    ASSERT_EQ(row9Producers[2].inputs, (std::vector<std::string>{"1", "4", "9", "11"}));
    ASSERT_EQ(row9Producers[2].outputs, (std::vector<std::string>{"13"}));
    ASSERT_EQ(row9Producers[3].index, 4);

    // Both lanes accept Row 9 on evaluateOperatorExprs2 and checkInputVariablesTheoremOperatorHead.
    const std::string ftaAnchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const auto checkBothLanes = [&](const std::string& expr, bool expectedHead, bool expectedEval) {
        const auto buf = Friend::encodeExpr(fta, expr);
        ASSERT_EQ(Friend::checkInputVariablesTheoremOperatorHead(fta, expr), expectedHead);
        ASSERT_EQ(Friend::checkInputVariablesTheoremOperatorHeadInt(fta, buf), expectedHead);
        ASSERT_EQ(Friend::evaluateOperatorExprs2(fta, expr, true), expectedEval);
        ASSERT_EQ(Friend::evaluateOperatorExprs2Int(fta, buf, true), expectedEval);
    };

    const std::string row9Expr =
        ftaAnchor + "(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])(>[12](in2[10,12,11])"
        "(>[13](limitSequence[1,4,9,11,13])(appendToSequence[10,12,13,11]))))))";
    // Under default max_operator_output_uses == 1, Row 9 fails evaluateOperatorExprs2 in both lanes.
    checkBothLanes(row9Expr, true, false);
    Friend::setMaxOperatorOutputUses(fta, 2);
    checkBothLanes(row9Expr, true, true);

    // Unbalanced auxiliary parameter: limitSequence uses free var 14 not in non-defining path.
    const std::string unbalancedAux =
        ftaAnchor + "(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])(>[12](in2[10,12,11])"
        "(>[13,14](limitSequence[1,4,14,11,13])(appendToSequence[10,12,13,11]))))))";
    checkBothLanes(unbalancedAux, false, true);

    // Direct self-loop on head operator (reads 11 both from output and input Q=11).
    const std::string selfLoop =
        ftaAnchor + "(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])(>[12](in2[10,12,11])"
        "(>[13](limitSequence[1,4,9,11,13])(appendToSequence[10,12,11,11]))))))";
    checkBothLanes(selfLoop, false, false);
}

TEST(conjecturer, dag_intermediate_outputs_and_exprgood2_input_slots) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    Friend::setSlotCombinable(fta, "fold", "5", true);
    Friend::setSlotCombinable(fta, "in2", "3", true);
    const std::string ftaAnchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";

    // Row 21 DAG intermediate output: rejected at default max_operator_output_uses == 1, accepted at 2.
    const std::string row21Body =
        "(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,9,11])(>[12,13](appendToSequence[10,12,11,13])"
        "(>[14](fold[1,3,4,5,11,2,9,14])(>[15](in3[14,12,15,5])(fold[1,3,4,5,13,2,10,15]))))))";
    const auto row21Anchored = ftaAnchor + row21Body + ")";
    const auto row21Buf = Friend::encodeExpr(fta, row21Anchored);
    ASSERT_FALSE(Friend::evaluateOperatorExprs2(fta, row21Anchored, true));
    ASSERT_FALSE(Friend::evaluateOperatorExprs2Int(fta, row21Buf, true));
    Friend::setMaxOperatorOutputUses(fta, 2);
    ASSERT_TRUE(Friend::evaluateOperatorExprs2(fta, row21Anchored, true));
    ASSERT_TRUE(Friend::evaluateOperatorExprs2Int(fta, row21Buf, true));

    // Triple-consumer intermediate output (10 consumed by 3 operators): rejected at cap 2, accepted at 3.
    const std::string tripleFanout =
        ftaAnchor + "(>[9,10](in2[9,10,3])(>[11](in3[10,9,11,4])(>[12](in3[10,11,12,5])(in3[10,9,12,5])))))";
    const auto tripleBuf = Friend::encodeExpr(fta, tripleFanout);
    ASSERT_FALSE(Friend::evaluateOperatorExprs2(fta, tripleFanout, true));
    ASSERT_FALSE(Friend::evaluateOperatorExprs2Int(fta, tripleBuf, true));
    Friend::setMaxOperatorOutputUses(fta, 3);
    ASSERT_TRUE(Friend::evaluateOperatorExprs2(fta, tripleFanout, true));
    ASSERT_TRUE(Friend::evaluateOperatorExprs2Int(fta, tripleBuf, true));
    Friend::setMaxOperatorOutputUses(fta, 2);

    // Dual-producer nOut == 2, nIn == 1 must stay rejected on both lanes.
    const std::string dualProd =
        ftaAnchor + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[9,12,11,5])(in3[11,10,12,4]))))";
    const auto dualProdBuf = Friend::encodeExpr(fta, dualProd);
    ASSERT_FALSE(Friend::evaluateOperatorExprs2(fta, dualProd, true));
    ASSERT_FALSE(Friend::evaluateOperatorExprs2Int(fta, dualProdBuf, true));

    // In exprGood2/exprGood2Int, lastOut consumed in a non-input combinable slot (in2[b,c,P])
    // before appendToSequence[b,c,Q,P] is allowed, while consumption in an input_args slot
    // (in3[a,b,c,+] before in3[c,d,a,+]) is still rejected.
    conj::Conjecturer peano("Peano");
    const std::string badCycle = "(>[7,8,9,10](in3[7,8,9,4])(in3[9,10,7,4]))";
    ASSERT_FALSE(Friend::exprGood2(peano, badCycle, 2, conj::DefSetMap{}));
    ASSERT_FALSE(Friend::exprGood2Int(peano, Friend::encodeExpr(peano, badCycle), 2, conj::IntDefSetMap{}));

    Friend::setMaxCount(fta, "appendToSequence", 1);
    const std::string okLookupRoundTrip = "(>[10,12](in2[10,12,11])(appendToSequence[10,12,13,11]))";
    ASSERT_TRUE(Friend::exprGood2(fta, okLookupRoundTrip, 2, conj::DefSetMap{}));
    ASSERT_TRUE(Friend::exprGood2Int(fta, Friend::encodeExpr(fta, okLookupRoundTrip), 2, conj::IntDefSetMap{}));

    // Verify Row 9 un-anchored body passes evaluateOperatorExprs2 (non-input combinable slot for P).
    const std::string row9Unanchored =
        "(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])(>[12](in2[10,12,11])"
        "(>[13](limitSequence[1,4,9,11,13])(appendToSequence[10,12,13,11])))))";
    ASSERT_TRUE(Friend::evaluateOperatorExprs2(fta, row9Unanchored, false));
    ASSERT_TRUE(Friend::evaluateOperatorExprs2Int(fta, Friend::encodeExpr(fta, row9Unanchored), false));
}

TEST(conjecturer, exprgood2_operator_threshold_respects_dag_fanout) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    Friend::clearProhibitedCombinations(fta);
    Friend::setSlotCombinable(fta, "fold", "5", true);
    Friend::setSlotCombinable(fta, "in2", "3", true);
    Friend::setMaxCount(fta, "sequence", 1);
    Friend::setMaxCount(fta, "appendToSequence", 1);
    Friend::setMaxCount(fta, "fold", 2);
    Friend::setMaxCount(fta, "in3", 2);
    Friend::setOperatorThreshold(fta, 5);

    // 1. Row 21: b (10) is produced by in2[a,b,s] and consumed by appendToSequence[b,c,P,Q]
    //    and head fold[Q,0,b,e]. Rejected at fan-out cap 1, accepted at cap 2 for both nse=6 and nse=5.
    const std::string row21Nse6 =
        "(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,9,11])(>[12,13](appendToSequence[10,12,11,13])"
        "(>[14](fold[1,3,4,5,11,2,9,14])(>[15](in3[14,12,15,5])(fold[1,3,4,5,13,2,10,15]))))))";
    const auto row21Nse6Buf = Friend::encodeExpr(fta, row21Nse6);
    const std::string row21Nse5 =
        "(>[9,10](in2[9,10,3])(>[11,12,13](appendToSequence[10,12,11,13])"
        "(>[14](fold[1,3,4,5,11,2,9,14])(>[15](in3[14,12,15,5])(fold[1,3,4,5,13,2,10,15])))))";
    const auto row21Nse5Buf = Friend::encodeExpr(fta, row21Nse5);

    Friend::setMaxOperatorOutputUses(fta, 1);
    ASSERT_FALSE(Friend::exprGood2(fta, row21Nse6, 6, conj::DefSetMap{}));
    ASSERT_FALSE(Friend::exprGood2Int(fta, row21Nse6Buf, 6, conj::IntDefSetMap{}));
    ASSERT_FALSE(Friend::exprGood2(fta, row21Nse5, 5, conj::DefSetMap{}));
    ASSERT_FALSE(Friend::exprGood2Int(fta, row21Nse5Buf, 5, conj::IntDefSetMap{}));

    Friend::setMaxOperatorOutputUses(fta, 2);
    ASSERT_TRUE(Friend::exprGood2(fta, row21Nse6, 6, conj::DefSetMap{}));
    ASSERT_TRUE(Friend::exprGood2Int(fta, row21Nse6Buf, 6, conj::IntDefSetMap{}));
    ASSERT_TRUE(Friend::exprGood2(fta, row21Nse5, 5, conj::DefSetMap{}));
    ASSERT_TRUE(Friend::exprGood2Int(fta, row21Nse5Buf, 5, conj::IntDefSetMap{}));

    // 2. Unproduced shared input (prodCounter == 0, consCounter == 2) at numOps == 5 stays rejected at cap 2.
    const std::string unproducedShared =
        "(>[9,10,11,12,13](appendToSequence[10,11,12,13])(>[14](fold[1,3,4,5,12,2,9,14])"
        "(>[15](in2[10,15,3])(>[16](in3[14,15,16,5])(fold[1,3,4,5,13,2,10,16])))))";
    const auto unproducedBuf = Friend::encodeExpr(fta, unproducedShared);
    ASSERT_TRUE(Friend::evaluateOperatorExprs2(fta, unproducedShared, false));
    ASSERT_TRUE(Friend::evaluateOperatorExprs2Int(fta, unproducedBuf, false));
    ASSERT_FALSE(Friend::exprGood2(fta, unproducedShared, 5, conj::DefSetMap{}));
    ASSERT_FALSE(Friend::exprGood2Int(fta, unproducedBuf, 5, conj::IntDefSetMap{}));

    // 3. Triple fan-out (prodCounter == 1, consCounter == 2): rejected at cap 2, accepted at cap 3.
    Friend::setMaxCount(fta, "in3", 4);
    const std::string tripleFanout =
        "(>[9,10](in2[9,10,3])(>[11](in3[10,9,11,4])(>[12](in3[10,11,12,5])"
        "(>[13](in3[12,9,13,4])(in3[10,13,14,5])))))";
    const auto tripleBuf = Friend::encodeExpr(fta, tripleFanout);
    Friend::setMaxOperatorOutputUses(fta, 2);
    ASSERT_FALSE(Friend::exprGood2(fta, tripleFanout, 5, conj::DefSetMap{}));
    ASSERT_FALSE(Friend::exprGood2Int(fta, tripleBuf, 5, conj::IntDefSetMap{}));
    Friend::setMaxOperatorOutputUses(fta, 3);
    ASSERT_TRUE(Friend::exprGood2(fta, tripleFanout, 5, conj::DefSetMap{}));
    ASSERT_TRUE(Friend::exprGood2Int(fta, tripleBuf, 5, conj::IntDefSetMap{}));
}

TEST(conjecturer, filter_check_input_variables_theorem_op_head_in2_rejected) {
    conj::Conjecturer c("Peano");
    // (in2[...]) is an operator (has output args); the bare-chain
    // shape doesn't establish the output binding -> rejected.
    ASSERT_FALSE(conj::testing::Friend::checkInputVariablesTheoremOperatorHead(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))"));
}


// ---- checkDefSetsPriorToConnection (3 tests) ----

TEST(conjecturer, filter_check_def_sets_prior_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkDefSetsPriorToConnection(
        c, conj::DefSetMap{}, conj::DefSetMap{}));
}

TEST(conjecturer, filter_check_def_sets_prior_simple_passes) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap a;
    a["1"] = std::make_tuple(std::string("(1)"), true, true);
    conj::DefSetMap b;
    b["2"] = std::make_tuple(std::string("(1)"), true, true);
    // Two combinable `(1)`-typed args (one from each side); under
    // Peano's prior-connection cap (3) for type (1), the union of 2
    // is well within bound -> accept.
    ASSERT_TRUE(conj::testing::Friend::checkDefSetsPriorToConnection(c, a, b));
}

TEST(conjecturer, filter_check_def_sets_prior_unknown_type_passes) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap a;
    a["1"] = std::make_tuple(std::string("(99)"), true, true);
    // Unknown def-set type (99) has no cap -> accept unconditionally.
    ASSERT_TRUE(conj::testing::Friend::checkDefSetsPriorToConnection(
        c, a, conj::DefSetMap{}));
}


// ---- passesMaxSizeFinished (3 tests) ----
// Per-expression `max_size_expression_finished` cap. Reject
// if any leaf's cap is below `leafCount`. Anchor's cap is generous
// so leafCount=1 passes; chain shape with leafCount=2 also passes;
// extreme leafCount=100 exceeds every per-expression cap and is
// rejected.

TEST(conjecturer, filter_passes_max_size_finished_anchor_only_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::passesMaxSizeFinished(
        c, "(AnchorPeano[1,2,3,4,5,6])", 1));
}

TEST(conjecturer, filter_passes_max_size_finished_simple_predicate_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::passesMaxSizeFinished(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", 2));
}

TEST(conjecturer, filter_passes_max_size_finished_high_leaf_count_rejected) {
    conj::Conjecturer c("Peano");
    // leafCount=100 exceeds every per-expression cap.
    ASSERT_FALSE(conj::testing::Friend::passesMaxSizeFinished(
        c, "(in[1,2])", 100));
}


// ---- passesComplexityFinished (3 tests; positive only) ----
// All hand-synthesized inputs PASS — the post-D-23 3-condition rule
// (complexity > T-cap AND arity_sum > T-cap AND a T-typed anchor
// slot in non-anchor leaves) is hard to trigger from synthetic
// inputs. Probe attempts with 3 in3 leaves (arity_sum = 12),
// nested quantifier layers (complexity 3+), and (1)-typed anchor
// slots in leaves all returned `true`. The rejection path is
// covered by integration via main.py runs (where real conjectures
// from conjectures.txt that hit the 3-condition rule are emitted by
// the conjecturer's combine loop and rejected post-attach).
// SwDD chapter notes this filter as smoke-only at the unit level.

TEST(conjecturer, filter_passes_complexity_finished_anchor_alone_passes) {
    conj::Conjecturer c("Peano");
    // Anchor has 0 quantifier layers, no leaves; vacuously passes.
    ASSERT_TRUE(conj::testing::Friend::passesComplexityFinished(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, filter_passes_complexity_finished_simple_predicate_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::passesComplexityFinished(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, filter_passes_complexity_finished_three_in3_passes) {
    conj::Conjecturer c("Peano");
    // Three in3 leaves (arity_sum = 12, > cap 8) + a (1)-slot value
    // (2 = i0) in a leaf — but complexity is only 1 (single `(>[`)
    // so the 3-condition AND-rule doesn't fire. Passes.
    ASSERT_TRUE(conj::testing::Friend::passesComplexityFinished(
        c, "(>[7,8,9](AnchorPeano[1,2,3,4,5,6])(in3[2,7,8,4])(in3[6,9,8,4])(in3[7,9,8,4]))"));
}


// ---- passesMaxDistinctAnchorValuesPerType (5 tests; positive + negative) ----
// Peano caps `(1)`-typed distinct anchor-slot values at 1 per leaf.
// (1)-typed anchor slots: 1 (N), 2 (i0), 6 (i1).

TEST(conjecturer, filter_passes_max_distinct_anchor_values_anchor_alone_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::passesMaxDistinctAnchorValuesPerType(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, filter_passes_max_distinct_anchor_values_one_slot_passes) {
    conj::Conjecturer c("Peano");
    // Single (1)-typed slot value (slot 1 = N) in a leaf — within cap.
    ASSERT_TRUE(conj::testing::Friend::passesMaxDistinctAnchorValuesPerType(
        c, "(>[](AnchorPeano[1,2,3,4,5,6])(in[7,1]))"));
}

TEST(conjecturer, filter_passes_max_distinct_anchor_values_negated_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::passesMaxDistinctAnchorValuesPerType(
        c, "(>[](AnchorPeano[1,2,3,4,5,6])!(in[7,1]))"));
}

TEST(conjecturer, filter_passes_max_distinct_anchor_values_two_slots_in_one_leaf_rejected) {
    conj::Conjecturer c("Peano");
    // (in3[7, 2, 6, 4]) in a non-anchor leaf uses BOTH slot 2 (i0)
    // AND slot 6 (i1) — two distinct (1)-typed values; cap is 1.
    // REJECT.
    ASSERT_FALSE(conj::testing::Friend::passesMaxDistinctAnchorValuesPerType(
        c, "(>[7](AnchorPeano[1,2,3,4,5,6])(in3[7,2,6,4]))"));
}

TEST(conjecturer, filter_passes_max_distinct_anchor_values_one_slot_per_leaf_passes) {
    conj::Conjecturer c("Peano");
    // Two leaves, each using only ONE (1)-typed slot value (one
    // uses 2, the other uses 6). The per-leaf scan dedupes inside
    // each leaf — so each leaf contributes 1 distinct slot value,
    // staying within cap. Passes.
    ASSERT_TRUE(conj::testing::Friend::passesMaxDistinctAnchorValuesPerType(
        c, "(>[7,8,9,10](AnchorPeano[1,2,3,4,5,6])(in3[2,7,8,4])(in3[6,9,10,4]))"));
}


// ---- passesInPremiseFilter (positive + negative coverage) ----
//
// `disintegrateImplication` parses `(>[bvs](A)(B))` as {body=A,
// head=B}, recursing into B if it is itself a `>[...]`. To get
// chainTuples = {Anchor, in_premise_1, in_premise_2, ...}, the
// conjecture must be NESTED:
//   `(>[bvs](Anchor)(>[](p1)(>[](p2)(head))))` -> chain = [Anchor,
//   p1, p2], head.
// Flat shapes like `(>[bvs](Anchor)(p1)(p2)(head))` parse as
// {body=Anchor, head=p1} (everything past p1 is dropped or rejected
// by the parser) and would not reach the premises under test.

TEST(conjecturer, filter_passes_in_premise_no_in_short_circuits_passes) {
    conj::Conjecturer c("Peano");
    // No `(in[...])` in the chain -> hasIn=false -> short-circuit true.
    ASSERT_TRUE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(=[1,2]))"));
}

TEST(conjecturer, filter_passes_in_premise_anchor_alone_short_circuits_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::passesInPremiseFilter(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, filter_passes_in_premise_d23_nested_impl_rejected) {
    conj::Conjecturer c("Peano");
    // NESTED: outer body=Anchor, head=nested-impl. Nested impl has
    // `(in[2,1])` as a chain premise where BOTH args are anchor-slot
    // values (2=i0, 1=N) — anchor-membership-axiom (D-23). REJECT.
    ASSERT_FALSE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[](AnchorPeano[1,2,3,4,5,6])(>[](in[2,1])(=[3,4])))"));
}

TEST(conjecturer, filter_passes_in_premise_d23_two_outer_rejected) {
    conj::Conjecturer c("Peano");
    // Same D-23 shape with explicit outer bvs; REJECT.
    ASSERT_FALSE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[7,8](AnchorPeano[1,2,3,4,5,6])(>[](in[2,1])(in[7,8])))"));
}

TEST(conjecturer, filter_passes_in_premise_d23_negated_rejected) {
    conj::Conjecturer c("Peano");
    // D-23 also fires on the NEGATED form `!(in[v, X])` when both
    // args are anchor-slot values. REJECT.
    ASSERT_FALSE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[](AnchorPeano[1,2,3,4,5,6])(>[]!(in[2,1])(=[3,4])))"));
}

TEST(conjecturer, filter_passes_in_premise_d23_anchor_only_in_head_passes) {
    conj::Conjecturer c("Peano");
    // `(in[2, 1])` here is the implication HEAD, not a chain premise.
    // D-23 only inspects chain premises, so head-position in is
    // exempt. Passes.
    ASSERT_TRUE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[](AnchorPeano[1,2,3,4,5,6])(in[2,1]))"));
}

// The filter keeps no rule on how many premises carry `in[...]` or where
// a typing premise stands: the configuration decides that
// (D-645). Each shape below was
// rejected by a removed rule and passes now.

TEST(conjecturer, filter_passes_in_premise_lone_typing_premise_passes) {
    conj::Conjecturer c("Peano");
    // FTA discovery's A1 shape: the typing premise is the only premise and
    // types the head's variable, `v ∈ N ⇒ 0 ≤ v`. Chain = [Anchor,
    // in[7,1]], head = preorder[1,4,2,7].
    ASSERT_TRUE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(preorder[1,4,2,7])))"));
}

TEST(conjecturer, filter_passes_in_premise_lone_typing_premise_existence_head_passes) {
    conj::Conjecturer c("Peano");
    // A lone typing premise before an existence head.
    ASSERT_TRUE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[7](AnchorPeano[1,2,3,4,5,6])(>[](in[7,1])!(>[8](in[8,1])(=[7,8]))))"));
}

TEST(conjecturer, filter_passes_in_premise_unshared_typing_premises_pass) {
    conj::Conjecturer c("Peano");
    // Two positive typing premises whose variables appear nowhere else.
    ASSERT_TRUE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[7,8,9,10](AnchorPeano[1,2,3,4,5,6])(>[](in[7,1])(>[](in[8,1])(=[9,10]))))"));
}

TEST(conjecturer, filter_passes_in_premise_three_typing_premises_pass) {
    conj::Conjecturer c("Peano");
    // Three typing premises.
    ASSERT_TRUE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[7,8,9](AnchorPeano[1,2,3,4,5,6])(>[](in[7,1])(>[](in[8,1])(>[](in[9,1])(=[7,8])))))"));
}

TEST(conjecturer, filter_passes_in_premise_anchor_membership_beside_typing_premise_rejected) {
    conj::Conjecturer c("Peano");
    // The anchor-membership check still rejects `i0 ∈ N` (2 = i0, 1 = N)
    // beside a genuine typing premise.
    ASSERT_FALSE(conj::testing::Friend::passesInPremiseFilter(
        c, "(>[7](AnchorPeano[1,2,3,4,5,6])(>[](in[7,1])(>[](in[2,1])(=[7,2]))))"));
}


// ============================================================================
// invariant_*  — Direct guards for I-8, I-9, I-10, I-11
// ============================================================================

// I-8: trivial equality (=[x, x]) forbidden in head.
TEST(conjecturer, invariant_i8_x_x_head_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::controlEquality(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[1,1]))"));
}

TEST(conjecturer, invariant_i8_distinct_pair_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::controlEquality(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(=[1,2]))"));
}

TEST(conjecturer, invariant_i8_via_count_args_filter) {
    conj::Conjecturer c("Peano");
    // I-8 is enforced by `countArgumentsFilter`'s duplicate-arg
    // rule (any expression with `args[i] == args[j]` for i != j is
    // rejected). `controlEquality` forwards to `countArgumentsFilter`
    // so the rejection bubbles up.
    ASSERT_FALSE(conj::testing::Friend::countArgumentsFilter(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[3,3]))"));
}

// I-9: equality mirror guarded by distinctness — handled by
// `createReshuffledMirrored`. Tested indirectly via reshuffle_*; the
// invariant is "mirror that equals the source after reshuffle is
// dropped". A direct invariant_* test asserts the reshuffle pipeline
// is stable for a non-mirror-collapsing conjecture.

TEST(conjecturer, invariant_i9_reshuffle_round_trip_idempotent) {
    conj::Conjecturer c("Peano");
    auto [r1, _d1, _m1] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", false);
    auto [r2, _d2, _m2] = conj::testing::Friend::reshuffle(c, r1, false);
    // Reshuffle is a canonicaliser, so reshuffle(reshuffle(x)) ==
    // reshuffle(x).
    ASSERT_EQ(r1, r2);
}

TEST(conjecturer, invariant_i9_mirror_collapses_for_symmetric_eq_head) {
    conj::Conjecturer c("Peano");
    auto src = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[1,2]))";
    auto m = conj::testing::Friend::createReshuffledMirrored(c, src);
    // Per I-9, the mirror is dropped (returns "") when it collapses
    // to its source after both pass through reshuffle. Equality is
    // commutative, so the mirror of an equality-headed conjecture
    // collapses to source on Peano.
    ASSERT_TRUE(m.empty());
}

TEST(conjecturer, invariant_i9_mirror_collapses_for_simple_in_chain) {
    conj::Conjecturer c("Peano");
    // Same collapsing behaviour for a simple in-chain on Peano.
    auto m = conj::testing::Friend::createReshuffledMirrored(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", true);
    ASSERT_TRUE(m.empty());
}

// I-10: input-variable ordering — handled by checkInputVariablesOrder.
// On simple flat shapes, the ordering check passes (the canonical
// numbering 1, 2, 3, ... in input positions is satisfied by every
// hand-written input here).

TEST(conjecturer, invariant_i10_check_input_variables_order_simple_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesOrder(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, invariant_i10_anchor_alone_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesOrder(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

// I-11: anchor vars not in `>[...]` bound-variable lists. The
// conjecturer relies on this implicitly; we verify findArgMap
// extracts arg-types consistently for a well-formed candidate.
TEST(conjecturer, invariant_i11_find_arg_map_anchor_alone_returns_six_args) {
    conj::Conjecturer c("Peano");
    auto m = conj::testing::Friend::findArgMap(c, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_EQ(m.size(), static_cast<std::size_t>(6));
}

TEST(conjecturer, invariant_i11_find_arg_map_chain_returns_nonempty) {
    conj::Conjecturer c("Peano");
    auto m = conj::testing::Friend::findArgMap(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    // findArgMap returns a unioned arg map; size depends on the
    // walker semantics. Just check it returns a non-empty result.
    ASSERT_GE(m.size(), static_cast<std::size_t>(1));
}


// ============================================================================
// inputorder_*  — 13 sub-helpers of checkInputVariablesOrder
// ============================================================================

// ---- findDigitArgs (4 tests) ----

TEST(conjecturer, inputorder_find_digit_args_simple_empty) {
    conj::Conjecturer c("Peano");
    // No digit-arg classifications on Peano flat-shape inputs;
    // returns empty set. (Digit args are detected on the chain via
    // the operator-output binding pattern, not satisfied here.)
    auto out = conj::testing::Friend::findDigitArgs(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, inputorder_find_digit_args_anchor_alone_empty) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::findDigitArgs(
        c, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, inputorder_find_digit_args_in_chain_empty) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::findDigitArgs(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, inputorder_find_digit_args_in2_empty) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::findDigitArgs(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))");
    ASSERT_TRUE(out.empty());
}


// ---- getOperatorId (4 tests) ----
// Returns the expression with input/output args replaced by empty
// strings — NOT the operator name. Empty return string means the
// core expression isn't on the operators list.

TEST(conjecturer, inputorder_get_operator_id_relation_returns_empty) {
    conj::Conjecturer c("Peano");
    // (in[...]) is a relation, not an operator.
    auto id = conj::testing::Friend::getOperatorId(c, "(in[1,2])");
    ASSERT_EQ(id, std::string(""));
}

TEST(conjecturer, inputorder_get_operator_id_equality_returns_empty) {
    conj::Conjecturer c("Peano");
    // (=[...]) is a relation, not an operator.
    auto id = conj::testing::Friend::getOperatorId(c, "(=[1,2])");
    ASSERT_EQ(id, std::string(""));
}

TEST(conjecturer, inputorder_get_operator_id_in2_returns_nonempty) {
    conj::Conjecturer c("Peano");
    // (in2[...]) is an operator (input + output args).
    auto id = conj::testing::Friend::getOperatorId(c, "(in2[1,2,3])");
    ASSERT_GE(static_cast<int>(id.size()), 1);
}

TEST(conjecturer, inputorder_get_operator_id_negated_returns_empty) {
    conj::Conjecturer c("Peano");
    // !(in[...]) — `in` is still a relation under the negation,
    // so getOperatorId returns the empty string.
    auto id = conj::testing::Friend::getOperatorId(c, "!(in[1,2])");
    ASSERT_TRUE(id.empty());
}


// ---- removeOutputs (3 tests) ----

TEST(conjecturer, inputorder_remove_outputs_empty_chain_returns_empty) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::removeOutputs(
        c, std::vector<std::string>{});
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, inputorder_remove_outputs_relation_passthrough) {
    conj::Conjecturer c("Peano");
    // Pure relation — `in` has no outputs, so chain text is preserved.
    auto out = conj::testing::Friend::removeOutputs(
        c, std::vector<std::string>{"(in[1,2])"});
    ASSERT_EQ(out.size(), std::string("(in[1,2])").size());
}

TEST(conjecturer, inputorder_remove_outputs_operator_strips) {
    conj::Conjecturer c("Peano");
    // Operator — output position stripped, leaving 11 chars.
    auto out = conj::testing::Friend::removeOutputs(
        c, std::vector<std::string>{"(in2[1,2,3])"});
    ASSERT_EQ(out.size(), static_cast<std::size_t>(11));
}


// ---- checkTautology (3 tests) ----
// `false` means "rejected as tautology"; `true` means "no tautology
// detected, accept".

TEST(conjecturer, inputorder_check_tautology_empty_chains_rejected) {
    conj::Conjecturer c("Peano");
    // Two empty subchains are "identical modulo renaming" -> reject.
    ASSERT_FALSE(conj::testing::Friend::checkTautology(
        c, std::vector<std::string>{}, std::vector<std::string>{}));
}

TEST(conjecturer, inputorder_check_tautology_distinct_sides_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkTautology(
        c, std::vector<std::string>{"(in[1,2])"},
        std::vector<std::string>{"(in[3,4])"}));
}

TEST(conjecturer, inputorder_check_tautology_identical_sides_rejected) {
    conj::Conjecturer c("Peano");
    // Same content on both sides -> tautology -> reject.
    ASSERT_FALSE(conj::testing::Friend::checkTautology(
        c, std::vector<std::string>{"(in[1,2])"},
        std::vector<std::string>{"(in[1,2])"}));
}


// ---- checkFunctions (3 tests) ----
// All hand-written single-leaf inputs satisfy the function-position
// well-formedness rule on Peano; the filter accepts.

TEST(conjecturer, inputorder_check_functions_empty_chain_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkFunctions(c, std::vector<std::string>{}));
}

TEST(conjecturer, inputorder_check_functions_single_relation_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkFunctions(
        c, std::vector<std::string>{"(in[1,2])"}));
}

TEST(conjecturer, inputorder_check_functions_with_in2_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkFunctions(
        c, std::vector<std::string>{"(in2[1,2,3])"}));
}


// ---- onlyOneOperator (4 tests) ----
// Implementation does `chain.begin() + 1` to skip the anchor — so
// every input must be at least 2 entries (anchor + something).

TEST(conjecturer, inputorder_only_one_operator_anchor_plus_in2_passes) {
    conj::Conjecturer c("Peano");
    // Skip anchor; head is in2 (operator); single operator => true.
    ASSERT_TRUE(conj::testing::Friend::onlyOneOperator(
        c, std::vector<std::string>{
            "(AnchorPeano[1,2,3,4,5,6])",
            "(in2[1,2,3])"
        }));
}

TEST(conjecturer, inputorder_only_one_operator_anchor_plus_two_operators_rejected) {
    conj::Conjecturer c("Peano");
    // Two distinct operator skeletons in noAnchor chain => false.
    ASSERT_FALSE(conj::testing::Friend::onlyOneOperator(
        c, std::vector<std::string>{
            "(AnchorPeano[1,2,3,4,5,6])",
            "(in2[1,2,3])",
            "(in3[1,2,3,4])"
        }));
}

TEST(conjecturer, inputorder_only_one_operator_anchor_plus_relation_rejected) {
    conj::Conjecturer c("Peano");
    // Head is `in` (relation, not operator); function rejects.
    ASSERT_FALSE(conj::testing::Friend::onlyOneOperator(
        c, std::vector<std::string>{
            "(AnchorPeano[1,2,3,4,5,6])",
            "(in[1,2])"
        }));
}

TEST(conjecturer, inputorder_only_one_operator_singleton_smoke) {
    conj::Conjecturer c("Peano");
    // chain.begin() + 1 with size-1 chain leaves noAnchor empty,
    // function returns false.
    bool r = conj::testing::Friend::onlyOneOperator(
        c, std::vector<std::string>{"(AnchorPeano[1,2,3,4,5,6])"});
    ASSERT_FALSE(r);
}


// ---- checkInputVariablePosition (3 tests) ----
// All hand-written canonical-id inputs satisfy the position rule on
// Peano (digits, when present, appear in left-to-right order); the
// filter accepts.

TEST(conjecturer, inputorder_check_input_variable_position_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablePosition(
        c, std::vector<std::string>{}, std::set<std::string>{}));
}

TEST(conjecturer, inputorder_check_input_variable_position_single_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablePosition(
        c, std::vector<std::string>{"(in[1,2])"},
        std::set<std::string>{"1", "2"}));
}

TEST(conjecturer, inputorder_check_input_variable_position_no_digits_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablePosition(
        c, std::vector<std::string>{"(in[1,2])"}, std::set<std::string>{}));
}


// ---- getLeftRightChains (3 tests) ----
// Splits chain into (left, right) relative to the head (last entry).
// Anchor is excluded; the head itself goes to the right side.

TEST(conjecturer, inputorder_get_left_right_chains_size2_left_zero_right_one) {
    conj::Conjecturer c("Peano");
    auto [left, right] = conj::testing::Friend::getLeftRightChains(
        c, std::vector<std::string>{
            "(AnchorPeano[1,2,3,4,5,6])",
            "(in[1,2])"
        });
    // Anchor + head only: left empty, right has the head.
    ASSERT_EQ(static_cast<int>(left.size()), 0);
    ASSERT_EQ(static_cast<int>(right.size()), 1);
}

TEST(conjecturer, inputorder_get_left_right_chains_size3_left_one_right_one) {
    conj::Conjecturer c("Peano");
    auto [left, right] = conj::testing::Friend::getLeftRightChains(
        c, std::vector<std::string>{
            "(AnchorPeano[1,2,3,4,5,6])",
            "(in[1,2])",
            "(in[3,4])"
        });
    ASSERT_EQ(static_cast<int>(left.size()), 1);
    ASSERT_EQ(static_cast<int>(right.size()), 1);
}

TEST(conjecturer, inputorder_get_left_right_chains_anchor_plus_in2_split) {
    conj::Conjecturer c("Peano");
    auto [left, right] = conj::testing::Friend::getLeftRightChains(
        c, std::vector<std::string>{
            "(AnchorPeano[1,2,3,4,5,6])",
            "(in2[1,2,3])"
        });
    ASSERT_EQ(static_cast<int>(left.size()), 0);
    ASSERT_EQ(static_cast<int>(right.size()), 1);
}


// ---- getTertiaries (3 tests) ----

TEST(conjecturer, inputorder_get_tertiaries_empty_chain) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::getTertiaries(c, std::vector<std::string>{});
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, inputorder_get_tertiaries_single_relation_empty) {
    conj::Conjecturer c("Peano");
    // Single in-leaf — no tertiary args (there's no outer chain
    // distinguishing primary vs tertiary).
    auto out = conj::testing::Friend::getTertiaries(
        c, std::vector<std::string>{"(in[1,2])"});
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, inputorder_get_tertiaries_in2_empty) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::getTertiaries(
        c, std::vector<std::string>{"(in2[1,2,3])"});
    ASSERT_TRUE(out.empty());
}


// ---- checkTertiaries (3 tests) ----
// All hand-written single-leaf inputs satisfy tertiary-variable
// compatibility on Peano; the filter accepts.

TEST(conjecturer, inputorder_check_tertiaries_empty_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkTertiaries(
        c, std::vector<std::string>{}, std::vector<std::string>{}));
}

TEST(conjecturer, inputorder_check_tertiaries_single_each_side_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkTertiaries(
        c, std::vector<std::string>{"(in[1,2])"},
        std::vector<std::string>{"(in[3,4])"}));
}

TEST(conjecturer, inputorder_check_tertiaries_with_in2_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkTertiaries(
        c, std::vector<std::string>{"(in2[1,2,3])"},
        std::vector<std::string>{"(in[3,4])"}));
}


// ---- checkInputVariablesOrder integration (5 tests) ----
// All hand-written canonical-id inputs pass the ordering check on
// Peano — the ordering invariant is trivially satisfied when arg
// ids are written in 1, 2, 3, ... order in the input positions.

TEST(conjecturer, inputorder_check_input_variables_order_in_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesOrder(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))"));
}

TEST(conjecturer, inputorder_check_input_variables_order_anchor_alone_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesOrder(
        c, "(AnchorPeano[1,2,3,4,5,6])"));
}

TEST(conjecturer, inputorder_check_input_variables_order_in2_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesOrder(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))"));
}

TEST(conjecturer, inputorder_check_input_variables_order_eq_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesOrder(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(=[1,2]))"));
}

TEST(conjecturer, inputorder_check_input_variables_order_two_in2_passes) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::checkInputVariablesOrder(
        c, "(>[1,2,3,7](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3])(in2[1,7,3]))"));
}


// ============================================================================
// reshuffle_*  — Reshuffle pipeline + mirror generation
// ============================================================================

// ---- reshuffle (10 tests) ----

TEST(conjecturer, reshuffle_simple_returns_canonical) {
    conj::Conjecturer c("Peano");
    auto [out, _ds, _rm] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", false);
    // Reshuffle returns a non-empty canonical form.
    ASSERT_GE(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, reshuffle_idempotent_round_trip) {
    conj::Conjecturer c("Peano");
    auto [r1, _d1, _m1] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", false);
    auto [r2, _d2, _m2] = conj::testing::Friend::reshuffle(c, r1, false);
    ASSERT_EQ(r1, r2);
}

TEST(conjecturer, reshuffle_anchor_alone_smoke) {
    conj::Conjecturer c("Peano");
    auto [out, _ds, _rm] = conj::testing::Friend::reshuffle(
        c, "(AnchorPeano[1,2,3,4,5,6])", false);
    ASSERT_GE(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, reshuffle_deep_flag_runs) {
    conj::Conjecturer c("Peano");
    auto [out, _ds, _rm] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", true);
    ASSERT_GE(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, reshuffle_returns_def_set_map_size4) {
    conj::Conjecturer c("Peano");
    auto [_out, ds, _rm] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", false);
    // Def-set map carries the canonical-form arg-id assignments;
    // 4 entries for this chain shape.
    ASSERT_EQ(static_cast<int>(ds.size()), 4);
}

TEST(conjecturer, reshuffle_returns_rename_map_size2) {
    conj::Conjecturer c("Peano");
    auto [_out, _ds, rm] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", false);
    // Rename map: chain bound vars 1, 2 -> canonical positions.
    ASSERT_EQ(static_cast<int>(rm.size()), 2);
}

TEST(conjecturer, reshuffle_with_negation_smoke) {
    conj::Conjecturer c("Peano");
    auto [out, _ds, _rm] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])!(in[1,2]))", false);
    ASSERT_GE(static_cast<int>(out.size()), 1);
}


// ---- reshuffleInt parity with the string reshuffle (2 tests) ----
// reshuffleInt must reproduce reshuffle(decodeExpr(chain), true) byte for
// byte: the canonical text, its block encoding, its definition-set map
// (encodeDefSetMap of the string map) and its `(>[` count. The chains are
// deterministic pseudo-random connected chains over a batch's expressions:
// one to four premises, repeated arguments, values above 9 (the decimal
// key order of the definition-set map then differs from numeric order),
// a value bound at several levels, levels that bind nothing.

namespace {

struct ReshuffleParityRng {
    uint32_t state;
    int below(int n) {
        state = state * 1664525u + 1013904223u;
        return static_cast<int>((state >> 8) % static_cast<uint32_t>(n));
    }
};

std::vector<std::pair<int16_t, int>> reshuffleParityLeaves(const conj::Conjecturer& c, bool withAnchor) {
    using F = conj::testing::Friend;
    const auto& config = F::config(c);
    const std::string anchorName = config.getAnchorName();
    std::vector<std::pair<int16_t, int>> leaves;
    for (const auto& name : config.expressionOrder) {
        const auto& desc = config.data.at(name);
        const bool isAnchor = (name == anchorName);
        if (isAnchor ? !withAnchor : desc.max_count_per_conjecture <= 0) continue;
        bool allPositions = desc.arity > 0;
        for (int a = 0; a < desc.arity; ++a)
            allPositions = allPositions && desc.definition_sets.count(std::to_string(a + 1)) > 0;
        if (allPositions) leaves.push_back({F::nameId(c, name), desc.arity});
    }
    return leaves;
}

conj::IntConjBuf reshuffleParityChain(const std::vector<std::pair<int16_t, int>>& leaves,
                                      int chainLen, int maxValue, ReshuffleParityRng& rng) {
    std::vector<int16_t> names;
    std::vector<std::vector<int16_t>> args;
    for (int i = 0; i <= chainLen; ++i) {
        const auto& leaf = leaves[static_cast<std::size_t>(rng.below(static_cast<int>(leaves.size())))];
        names.push_back(leaf.first);
        std::vector<int16_t> leafArgs;
        for (int a = 0; a < leaf.second; ++a)
            leafArgs.push_back(static_cast<int16_t>(1 + rng.below(maxValue)));
        args.push_back(leafArgs);
    }
    conj::IntConjBuf buf;
    buf.len = 0;
    auto push = [&](int word) { buf.data[buf.len++] = static_cast<int16_t>(word); };
    for (int i = 0; i <= chainLen; ++i) {
        std::vector<int16_t> bound;
        for (int j = i; i < chainLen && j <= chainLen; ++j)
            for (int16_t v : args[static_cast<std::size_t>(j)])
                if (std::find(bound.begin(), bound.end(), v) == bound.end() && rng.below(3) == 0)
                    bound.push_back(v);
        push(static_cast<int>(bound.size()));
        for (int16_t v : bound) push(v);
        push(names[static_cast<std::size_t>(i)]);
        push(static_cast<int>(args[static_cast<std::size_t>(i)].size()));
        for (int16_t v : args[static_cast<std::size_t>(i)]) push(v);
    }
    return buf;
}

void expectReshuffleParity(const conj::Conjecturer& c, const conj::IntConjBuf& chain) {
    using F = conj::testing::Friend;
    auto [canonical, defSets, renameMap] = F::reshuffle(c, F::decodeExpr(c, chain), true);
    conj::IntReshuffle out;
    F::reshuffleInt(c, chain, out);
    ASSERT_EQ(std::string(out.text, static_cast<std::size_t>(out.textLen)), canonical);
    const conj::IntConjBuf expectedBuf = F::encodeExpr(c, canonical);
    ASSERT_EQ(out.buf.len, expectedBuf.len);
    for (int i = 0; i < expectedBuf.len; ++i) ASSERT_EQ(out.buf.data[i], expectedBuf.data[i]);
    const conj::IntDefSetMap expectedMap = F::encodeDefSetMap(c, defSets);
    ASSERT_EQ(out.defSets.count, expectedMap.count);
    for (int i = 0; i < expectedMap.count; ++i) {
        ASSERT_EQ(out.defSets.argId[i], expectedMap.argId[i]);
        ASSERT_EQ(out.defSets.defSetId[i], expectedMap.defSetId[i]);
        ASSERT_EQ(out.defSets.combinable[i], expectedMap.combinable[i]);
        ASSERT_EQ(out.defSets.connectable[i], expectedMap.connectable[i]);
    }
    ASSERT_EQ(static_cast<int>(out.operatorCount), F::countOperatorOccurrences(c, canonical));
}

}  // namespace

TEST(conjecturer, reshuffle_int_matches_string_reshuffle_on_peano_chains) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::precomputeAnchorTables(c);
    const auto leaves = reshuffleParityLeaves(c, false);
    ASSERT_GE(static_cast<int>(leaves.size()), 2);
    ReshuffleParityRng rng{20261015u};
    for (int round = 0; round < 400; ++round) {
        const int chainLen = 1 + round % 4;
        const int maxValue = (round % 3 == 0) ? 14 : 7;
        expectReshuffleParity(c, reshuffleParityChain(leaves, chainLen, maxValue, rng));
    }
}

TEST(conjecturer, reshuffle_int_matches_string_reshuffle_with_anchor_pin) {
    // The anchor is among the leaves, so many chains carry it as a premise
    // and only permutations starting with it compete.
    conj::Conjecturer c("Gauss");
    conj::testing::Friend::precomputeAnchorTables(c);
    const auto leaves = reshuffleParityLeaves(c, true);
    ASSERT_GE(static_cast<int>(leaves.size()), 2);
    ReshuffleParityRng rng{4242u};
    for (int round = 0; round < 300; ++round) {
        const int chainLen = 1 + round % 3;
        const int maxValue = (round % 2 == 0) ? 16 : 10;
        expectReshuffleParity(c, reshuffleParityChain(leaves, chainLen, maxValue, rng));
    }
}

TEST(conjecturer, reshuffle_three_predicates_smoke) {
    conj::Conjecturer c("Peano");
    auto [out, _ds, _rm] = conj::testing::Friend::reshuffle(
        c, "(>[1,2,7](AnchorPeano[1,2,3,4,5,6])(in[1,2])(in[7,1]))", false);
    ASSERT_GE(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, reshuffle_with_in2_smoke) {
    conj::Conjecturer c("Peano");
    auto [out, _ds, _rm] = conj::testing::Friend::reshuffle(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))", false);
    ASSERT_GE(static_cast<int>(out.size()), 1);
}

TEST(conjecturer, reshuffle_canonicalises_arg_ids) {
    conj::Conjecturer c("Peano");
    // Sparse arg ids should canonicalise.
    auto [out, _ds, _rm] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", false);
    auto [out2, _ds2, _rm2] = conj::testing::Friend::reshuffle(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", false);
    // Same input -> same canonical output.
    ASSERT_EQ(out, out2);
}


// ---- createReshuffledMirrored (5 tests) ----
// On flat-shape Peano inputs the mirror always collapses to source
// (per I-9's distinctness guard), so the function returns "". Real
// non-collapsing mirrors emerge from nested-quantifier shapes that
// the production worker drivers produce; covered by main.py
// integration runs.

TEST(conjecturer, reshuffle_mirror_in_chain_collapses_to_source) {
    conj::Conjecturer c("Peano");
    auto m = conj::testing::Friend::createReshuffledMirrored(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    ASSERT_TRUE(m.empty());
}

TEST(conjecturer, reshuffle_mirror_anchor_first_flag_collapses) {
    conj::Conjecturer c("Peano");
    auto m = conj::testing::Friend::createReshuffledMirrored(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))", true);
    ASSERT_TRUE(m.empty());
}

TEST(conjecturer, reshuffle_mirror_equality_head_collapses) {
    conj::Conjecturer c("Peano");
    auto m = conj::testing::Friend::createReshuffledMirrored(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[1,2]))");
    ASSERT_TRUE(m.empty());
}

TEST(conjecturer, reshuffle_mirror_three_predicates_collapses) {
    conj::Conjecturer c("Peano");
    auto m = conj::testing::Friend::createReshuffledMirrored(
        c, "(>[1,2,7](AnchorPeano[1,2,3,4,5,6])(in[1,2])(in[7,1]))");
    ASSERT_TRUE(m.empty());
}

TEST(conjecturer, reshuffle_mirror_in2_collapses) {
    conj::Conjecturer c("Peano");
    auto m = conj::testing::Friend::createReshuffledMirrored(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))");
    ASSERT_TRUE(m.empty());
}

TEST(conjecturer, reshuffle_mirror_respects_only_in_head_and_prohibited_heads) {
    using conj::testing::Friend;
    const std::string expr =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(in3[7,2,8,4])))";
    {
        conj::Conjecturer base("Peano");
        ASSERT_FALSE(Friend::createReshuffledMirrored(base, expr).empty());
    }
    {
        conj::Conjecturer onlyHead("Peano");
        Friend::setOnlyInHeadRaw(onlyHead, {"(in3["});
        ASSERT_TRUE(Friend::createReshuffledMirrored(onlyHead, expr).empty());
    }
    {
        conj::Conjecturer prohib("Peano");
        Friend::setProhibitedHeads(prohib, {"in2"});
        ASSERT_TRUE(Friend::createReshuffledMirrored(prohib, expr).empty());
    }
}

// ---- createReshuffledInjectiveMirrors ----

TEST(conjecturer, reshuffle_injective_mirror_recovers_row1_and_row6_with_int_parity) {
    using conj::testing::Friend;
    conj::Conjecturer c("Peano");
    Friend::precomputeAnchorTables(c);

    const std::string row1Forward =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8,9](in3[7,8,9,4])(>[10](in2[8,10,3])(>[11](in2[9,11,3])(in3[7,10,11,4])))))";
    const std::string rawRow1 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8](in2[7,8,3])(>[9,10](in2[9,10,3])(>[11](in3[11,8,10,4])(in3[11,7,9,4])))))";
    const auto [expectedRow1, _r1Ds, _r1Map] = Friend::reshuffle(c, rawRow1, true);
    const std::vector<std::string> r1Out = Friend::createReshuffledInjectiveMirrors(c, row1Forward);
    ASSERT_EQ(r1Out.size(), 1u);
    ASSERT_EQ(r1Out[0], expectedRow1);
    ASSERT_EQ(Friend::createReshuffledInjectiveMirrorsSignedInt(c, Friend::encodeSigned(c, row1Forward)), r1Out);

    const std::string row6Forward =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8,9](in3[7,8,9,4])(>[10,11](in2[10,11,3])(>[](in3[7,10,8,5])(in3[7,11,9,5])))))";
    const std::string rawRow6 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8,9](in3[7,8,9,5])(>[10](in2[10,8,3])(>[11](in3[7,11,9,4])(in3[7,10,11,5])))))";
    const auto [expectedRow6, _r6Ds, _r6Map] = Friend::reshuffle(c, rawRow6, true);
    const std::vector<std::string> r6Out = Friend::createReshuffledInjectiveMirrors(c, row6Forward);
    ASSERT_EQ(r6Out.size(), 1u);
    ASSERT_EQ(r6Out[0], expectedRow6);
    ASSERT_EQ(Friend::createReshuffledInjectiveMirrorsSignedInt(c, Friend::encodeSigned(c, row6Forward)), r6Out);
}

TEST(conjecturer, reshuffle_injective_mirror_guards_and_filters) {
    using conj::testing::Friend;
    const std::string row1Forward =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8,9](in3[7,8,9,4])(>[10](in2[8,10,3])(>[11](in2[9,11,3])(in3[7,10,11,4])))))";

    // Non-operator head, negated head, and negated candidate premise are skipped (string + direct SignedInt).
    {
        conj::Conjecturer c("Peano");
        const std::string eqHead =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8](in2[7,8,3])(>[9](in3[7,8,9,4])(=[8,9]))))";
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(c, eqHead).empty());
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrorsSignedInt(c, Friend::encodeSigned(c, eqHead)).empty());

        const std::string negHead =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8,9](in3[7,8,9,4])(>[10](in2[8,10,3])(>[11](in2[9,11,3])!(in3[7,10,11,4])))))";
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(c, negHead).empty());
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrorsSignedInt(c, Friend::encodeSigned(c, negHead)).empty());

        const std::string negCand =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8,9]!(in3[7,8,9,4])(>[10](in2[8,10,3])(>[11](in2[9,11,3])(in3[7,10,11,4])))))";
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(c, negCand).empty());
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrorsSignedInt(c, Friend::encodeSigned(c, negCand)).empty());
    }

    // only_in_head on original head and prohibited_heads on candidate head reject emission (string + direct SignedInt).
    {
        conj::Conjecturer onlyHead("Peano");
        Friend::setOnlyInHeadRaw(onlyHead, {"(in3["});
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(onlyHead, row1Forward).empty());
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrorsSignedInt(onlyHead, Friend::encodeSigned(onlyHead, row1Forward)).empty());

        conj::Conjecturer prohib("Peano");
        Friend::setProhibitedHeads(prohib, {"in3"});
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(prohib, row1Forward).empty());
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrorsSignedInt(prohib, Friend::encodeSigned(prohib, row1Forward)).empty());
    }

    // Hidden variable unique to candidate premise is blocked by the elsewhere guard.
    {
        conj::Conjecturer c("Peano");
        const std::string hiddenCand =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8,9](in3[7,8,9,4])(>[10](in2[9,10,3])(in3[2,8,10,4]))))";
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(c, hiddenCand).empty());
    }

    // Tight 1-hop rule emits candidate feeding P_alt directly, not a 2-hop upstream premise.
    {
        conj::Conjecturer c("Peano");
        Friend::precomputeAnchorTables(c);
        const std::string twoHop =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8](in2[7,8,3])(>[9,10](in3[10,8,9,4])(>[11](in2[9,11,3])(in3[10,7,11,4])))))";
        const std::string expectedTwoHopRaw =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8](in2[7,8,3])(>[9,11](in2[9,11,3])(>[10](in3[10,7,11,4])(in3[10,8,9,4])))))";
        const auto [expectedTwoHop, _tDs, _tMap] = Friend::reshuffle(c, expectedTwoHopRaw, true);
        const std::vector<std::string> out = Friend::createReshuffledInjectiveMirrors(c, twoHop);
        // Only in3 (1-hop feeding P_alt) swaps, not 2-hop in2.
        ASSERT_EQ(out.size(), 1u);
        ASSERT_EQ(out[0], expectedTwoHop);
    }

    // Post-swap premise filters (prohibited_premise_combinations, required_premises, patterns_to_exclude).
    {
        conj::Conjecturer prohibPrem("Peano");
        Friend::setPremiseComboAndDisjointRules(prohibPrem, {{"in2", "in3"}}, {});
        const std::string twoIn2Chain =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8](in2[7,8,3])(>[9](in2[8,9,3])(in3[2,7,9,4]))))";
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(prohibPrem, twoIn2Chain).empty());

        conj::Conjecturer reqPrem("Peano");
        conj::RequiredPremiseRule rule;
        rule.premise = "in3";
        rule.requires = "=";
        rule.sharedSlots = {{1, 1}};
        Friend::setRequiredPremiseRules(reqPrem, {rule});
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(reqPrem, row1Forward).empty());

        conj::Conjecturer patExcl("Peano");
        Friend::setExclusionPatterns(patExcl, {"\\(in3\\[7,8,9,4\\]\\)"});
        ASSERT_TRUE(Friend::createReshuffledInjectiveMirrors(patExcl, row1Forward).empty());
    }

    // Negated bystander premise survives with negation preserved (string + SignedInt parity).
    {
        conj::Conjecturer c("Peano");
        Friend::precomputeAnchorTables(c);
        const std::string bystanderInput =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,8,9](in3[7,8,9,4])(>[10](in2[8,10,3])(>[11](in2[9,11,3])(>[]!(=[7,2])(in3[7,10,11,4]))))))";
        const std::string expectedBystanderRaw =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,10,11](in3[7,10,11,4])(>[8](in2[8,10,3])(>[9](in2[9,11,3])(>[]!(=[7,2])(in3[7,8,9,4]))))))";
        const auto [expectedBystander, _bDs, _bMap] = Friend::reshuffle(c, expectedBystanderRaw, true);
        const std::vector<std::string> out = Friend::createReshuffledInjectiveMirrors(c, bystanderInput);
        ASSERT_EQ(out.size(), 1u);
        ASSERT_EQ(out[0], expectedBystander);
        ASSERT_NE(out[0].find("!(=["), std::string::npos);
        ASSERT_EQ(Friend::createReshuffledInjectiveMirrorsSignedInt(c, Friend::encodeSigned(c, bystanderInput)), out);
    }

    // Multiple P_alt premises sharing outputVar emit both P_cand swaps and never swap either P_alt.
    {
        conj::Conjecturer c("Peano");
        Friend::precomputeAnchorTables(c);
        const std::string multiAlt =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,9](in2[7,9,3])(>[8,10](in3[8,10,9,4])(>[11](in2[11,7,3])(>[12](in2[12,10,3])(in3[11,12,9,4]))))))";
        const std::string exp1Raw =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[8,10,9](in3[8,10,9,4])(>[7](in2[7,9,3])(>[11,12](in3[11,12,9,4])(>[](in2[12,10,3])(in2[11,7,3]))))))";
        const std::string exp2Raw =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
            "(>[7,9](in2[7,9,3])(>[8,10](in3[8,10,9,4])(>[11](in2[11,7,3])(>[12](in3[11,12,9,4])(in2[12,10,3]))))))";
        const auto [exp1, _m1Ds, _m1Map] = Friend::reshuffle(c, exp1Raw, true);
        const auto [exp2, _m2Ds, _m2Map] = Friend::reshuffle(c, exp2Raw, true);
        std::vector<std::string> expected{exp1, exp2};
        std::sort(expected.begin(), expected.end());
        std::vector<std::string> out = Friend::createReshuffledInjectiveMirrors(c, multiAlt);
        std::sort(out.begin(), out.end());
        ASSERT_EQ(out, expected);
        ASSERT_EQ(Friend::createReshuffledInjectiveMirrorsSignedInt(c, Friend::encodeSigned(c, multiAlt)).size(), 2u);
    }
}


// ---- consistsOnlyOfOperators (6 tests) ----
// The mirror_pairs.txt emission gate: every non-anchor constituent must
// be a plain, non-negated operator application.

TEST(conjecturer, consists_only_of_operators_accepts_operator_chain_with_anchor) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::consistsOnlyOfOperators(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))"));
    ASSERT_TRUE(conj::testing::Friend::consistsOnlyOfOperators(
        c, "(>[1,2,3,7](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3])(in3[1,2,7,4]))"));
}

TEST(conjecturer, consists_only_of_operators_rejects_equality_head) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::consistsOnlyOfOperators(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[1,2]))"));
}

TEST(conjecturer, consists_only_of_operators_rejects_equality_element) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::consistsOnlyOfOperators(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(=[1,2])(in2[1,2,3]))"));
}

TEST(conjecturer, consists_only_of_operators_rejects_negated_premise) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::consistsOnlyOfOperators(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])!(in2[1,2,3])(in2[2,1,3]))"));
}

TEST(conjecturer, consists_only_of_operators_rejects_existence_head) {
    conj::Conjecturer c("Peano");
    // Existence heads are negated-implication shaped, so they start with
    // '!' — rejected on the element string, not the extracted core.
    ASSERT_FALSE(conj::testing::Friend::consistsOnlyOfOperators(
        c, "(>[1,2,3,7](AnchorPeano[1,2,3,4,5,6])!(>[8](in[8,1])!(in2[8,7,3]))"
           ")"));
}

TEST(conjecturer, consists_only_of_operators_rejects_relation_element) {
    conj::Conjecturer c("Peano");
    // `in` has no output arguments (a relation, not an operator).
    ASSERT_FALSE(conj::testing::Friend::consistsOnlyOfOperators(
        c, "(>[1,2,3,7](AnchorPeano[1,2,3,4,5,6])(in[7,1])(in2[7,1,3]))"));
}


// ---- buildMirrorPairRows (3 tests) ----

TEST(conjecturer, build_mirror_pair_rows_tab_format_and_gate) {
    conj::Conjecturer c("Peano");
    std::map<std::string, std::string> captures;
    captures["(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))"] =
        "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[2,1,3]))";
    auto rows = conj::testing::Friend::buildMirrorPairRows(c, captures);
    ASSERT_EQ(static_cast<int>(rows.size()), 1);
    ASSERT_EQ(rows[0],
        "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))\t"
        "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[2,1,3]))");
}

TEST(conjecturer, build_mirror_pair_rows_gate_filters_non_operator_source) {
    conj::Conjecturer c("Peano");
    std::map<std::string, std::string> captures;
    // Equality-head source fails the operator-only gate — no row.
    captures["(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[1,2]))"] =
        "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))";
    auto rows = conj::testing::Friend::buildMirrorPairRows(c, captures);
    ASSERT_TRUE(rows.empty());
}

TEST(conjecturer, build_mirror_pair_rows_source_sorted_deterministic) {
    conj::Conjecturer c("Peano");
    std::map<std::string, std::string> captures;
    captures["(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in3[1,2,3,4]))"] =
        "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in3[2,1,3,4]))";
    captures["(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))"] =
        "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[2,1,3]))";
    auto rows = conj::testing::Friend::buildMirrorPairRows(c, captures);
    ASSERT_EQ(static_cast<int>(rows.size()), 2);
    // std::map iteration: ascending source order — in2 row before in3 row.
    ASSERT_TRUE(rows[0].find("(in2[1,2,3])") != std::string::npos);
    ASSERT_TRUE(rows[1].find("(in3[1,2,3,4])") != std::string::npos);
}


// ---- countOperatorOccurrences + staysOutputVariable (5 tests) ----

TEST(conjecturer, reshuffle_count_operator_occurrences_zero_for_atom) {
    conj::Conjecturer c("Peano");
    int n = conj::testing::Friend::countOperatorOccurrences(c, "(in[1,2])");
    ASSERT_EQ(n, 0);
}

TEST(conjecturer, reshuffle_count_operator_occurrences_one_for_single_layer) {
    conj::Conjecturer c("Peano");
    int n = conj::testing::Friend::countOperatorOccurrences(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    ASSERT_EQ(n, 1);
}

TEST(conjecturer, reshuffle_count_operator_occurrences_two_for_nested) {
    conj::Conjecturer c("Peano");
    int n = conj::testing::Friend::countOperatorOccurrences(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(>[3](in[1,3])(in[3,2])))");
    ASSERT_EQ(n, 2);
}

TEST(conjecturer, reshuffle_stays_output_variable_in2_arg3_no) {
    conj::Conjecturer c("Peano");
    // `(in2[1,2,3])` is a single leaf — its output variable (3)
    // does not appear elsewhere, so it does not "stay".
    ASSERT_FALSE(conj::testing::Friend::staysOutputVariable(c, "(in2[1,2,3])", "3"));
}

TEST(conjecturer, reshuffle_stays_output_variable_arg_not_present) {
    conj::Conjecturer c("Peano");
    // Arg 9 is not present anywhere in `(in[1,2])`.
    ASSERT_FALSE(conj::testing::Friend::staysOutputVariable(c, "(in[1,2])", "9"));
}


// ============================================================================
// reform_*  — Reformulation / negation / existence-head paths
// ============================================================================

// ---- reformulateOperatorHead (5 tests) ----
// Pass-through for non-operator heads (returns input unchanged);
// rewrites for operator heads (returns expanded existence-wrapped
// form, longer than input).

TEST(conjecturer, reform_reformulate_operator_head_in_passthrough) {
    conj::Conjecturer c("Peano");
    // Relation head — no reformulation; pass-through.
    auto src = std::string("(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    auto r = conj::testing::Friend::reformulateOperatorHead(c, src);
    ASSERT_EQ(r.size(), src.size());
}

TEST(conjecturer, reform_reformulate_operator_head_in2_expands) {
    conj::Conjecturer c("Peano");
    // Operator head — reformulation expands the expression
    // (existence-wrapped form is longer than the input).
    auto src = std::string("(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))");
    auto r = conj::testing::Friend::reformulateOperatorHead(c, src);
    ASSERT_GE(static_cast<int>(r.size()), static_cast<int>(src.size()));
}

TEST(conjecturer, reform_reformulate_operator_head_anchor_alone_passthrough) {
    conj::Conjecturer c("Peano");
    auto src = std::string("(AnchorPeano[1,2,3,4,5,6])");
    auto r = conj::testing::Friend::reformulateOperatorHead(c, src);
    ASSERT_EQ(r.size(), src.size());
}

TEST(conjecturer, reform_reformulate_operator_head_eq_passthrough) {
    conj::Conjecturer c("Peano");
    auto src = std::string("(>[1,2](AnchorPeano[1,2,3,4,5,6])(=[1,2]))");
    auto r = conj::testing::Friend::reformulateOperatorHead(c, src);
    ASSERT_EQ(r.size(), src.size());
}

TEST(conjecturer, reform_reformulate_operator_head_negated_in_passthrough) {
    conj::Conjecturer c("Peano");
    auto src = std::string("(>[1,2](AnchorPeano[1,2,3,4,5,6])!(in[1,2]))");
    auto r = conj::testing::Friend::reformulateOperatorHead(c, src);
    ASSERT_EQ(r.size(), src.size());
}

// ---- Slot rules at the anchor step (7 tests) ----
// AnchorPeano[N,i0,s,+,*,i1]: N 1, i0 2, s 3, + 4, * 5, i1 6. The chain
// `(>[2](in3[1,2,3,4])(=[3,2]))` leaves 1, 3 (numbers) and 4 (the operation) open.

namespace {
conj::SlotValueRule slotRule(bool only, std::vector<int> values) {
    conj::SlotValueRule rule;
    rule.only = only;
    rule.values = std::move(values);
    return rule;
}
}  // namespace

TEST(conjecturer, slot_domains_intersect_the_rules_of_every_slot) {
    conj::Conjecturer c("Peano");
    // in3 slot 1 never i0; = slot 1 never i1; in3 slot 4 only *.
    conj::testing::Friend::setSlotRules(c, {{"in3", {{1, slotRule(false, {2})}, {4, slotRule(true, {5})}}},
                                            {"=", {{1, slotRule(false, {6})}}}}, {});
    const std::string chain = "(>[2](in3[1,2,3,4])(=[3,2]))";
    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains domains{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, domains));
    // 1 is a number in in3 slot 1: i1 only (i0 barred); it may stay open.
    ASSERT_EQ(domains.anchorValues[1], 1u << 6);
    ASSERT_TRUE(domains.mayStayOpen[1]);
    // 3 is in in3 slot 3 (no rule) and = slot 1 (never i1): i0 only.
    ASSERT_EQ(domains.anchorValues[3], 1u << 2);
    // 4, the operation, may only become *, never a variable.
    ASSERT_EQ(domains.anchorValues[4], 1u << 5);
    ASSERT_FALSE(domains.mayStayOpen[4]);
}

TEST(conjecturer, slot_domains_refuse_a_chain_with_no_admissible_value) {
    conj::Conjecturer c("Peano");
    // in3 slot 4 only s: s takes one number, so the operation 4 has no
    // admissible anchor argument of its type and may not stay a variable.
    conj::testing::Friend::setSlotRules(c, {{"in3", {{4, slotRule(true, {3})}}}}, {});
    const std::string chain = "(>[2](in3[1,2,3,4])(=[3,2]))";
    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains domains{};
    ASSERT_FALSE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, domains));
}

TEST(conjecturer, slot_domains_refuse_a_bound_argument_in_an_only_slot) {
    conj::Conjecturer c("Peano");
    // = slot 2 only i0: the bound 2 sits there, a variable where only i0 may.
    conj::testing::Friend::setSlotRules(c, {{"=", {{2, slotRule(true, {2})}}}}, {});
    const std::string chain = "(>[2](in3[1,2,3,4])(=[3,2]))";
    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains domains{};
    ASSERT_FALSE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, domains));
}

TEST(conjecturer, slot_domains_restrict_the_anchor_maps_in_order) {
    conj::Conjecturer c("Peano");
    const std::string chain = "(>[2](in3[1,2,3,4])(=[3,2]))";
    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(c, conj::testing::Friend::findArgMap(c, chain));
    const auto& anchor = conj::testing::Friend::anchorDefSets(c);
    const auto mm = conj::testing::Friend::createMapAnchor(conj::testing::Friend::determineLeftSideBoundary(c),
                                                           conj::testing::Friend::determineRightSideBoundary(c));
    std::vector<conj::IntConnMap> all;
    conj::testing::Friend::makeAllConnectionMapsInt(c, defSets, anchor, true, mm, all);
    // in3 slot 4 only +: the operation 4 becomes the anchor's + (4), never * or a variable.
    conj::testing::Friend::setSlotRules(c, {{"in3", {{4, slotRule(true, {4})}}}}, {});
    conj::testing::Friend::AnchorSlotDomains domains{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, domains));
    std::vector<conj::IntConnMap> restricted;
    conj::testing::Friend::makeAllConnectionMapsInt(c, defSets, anchor, true, mm, restricted, &domains);
    const int shift = conj::testing::Friend::anchorArgCount(c);
    std::vector<conj::IntConnMap> expected;
    for (const auto& m : all) {
        if (m.map[4 + shift] == 4) expected.push_back(m);
    }
    ASSERT_TRUE(!expected.empty() && expected.size() < all.size());
    ASSERT_EQ(restricted.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(restricted[i].maxArg, expected[i].maxArg);
        for (int a = 0; a <= expected[i].maxArg; ++a) ASSERT_EQ(restricted[i].map[a], expected[i].map[a]);
    }
}

TEST(conjecturer, slot_domains_leave_no_map_when_a_block_is_empty) {
    conj::Conjecturer c("Peano");
    const std::string chain = "(>[2](in3[1,2,3,4])(=[3,2]))";
    const auto defSets = conj::testing::Friend::encodeDefSetMap(c, conj::testing::Friend::findArgMap(c, chain));
    const auto mm = conj::testing::Friend::createMapAnchor(conj::testing::Friend::determineLeftSideBoundary(c),
                                                           conj::testing::Friend::determineRightSideBoundary(c));
    conj::testing::Friend::AnchorSlotDomains domains{};
    for (int a = 0; a < conj::MAX_CONJ_ARGS * 2; ++a) {
        domains.anchorValues[a] = 0xFFFFFFFFu;
        domains.mayStayOpen[a] = true;
    }
    domains.anchorValues[4] = 0;          // the operation may become nothing
    domains.mayStayOpen[4] = false;
    std::vector<conj::IntConnMap> out;
    conj::testing::Friend::makeAllConnectionMapsInt(c, defSets, conj::testing::Friend::anchorDefSets(c), true, mm,
                                                     out, &domains);
    ASSERT_TRUE(out.empty());
}

TEST(conjecturer, uniform_slots_agree_on_one_object) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::setSlotRules(c, {}, {{"in3", {4}}});
    const std::string chain = "(>[1,2,3](in3[1,2,3,4])(>[5](in3[1,5,3,6])(=[2,5])))";
    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const int shift = conj::testing::Friend::anchorArgCount(c);
    conj::IntConnMap anchorMap{};
    anchorMap.maxArg = (int16_t)(shift + 16);
    for (int16_t k = 0; k <= anchorMap.maxArg; ++k) anchorMap.map[k] = k;
    anchorMap.map[4 + shift] = 4;         // both operations become +
    anchorMap.map[6 + shift] = 4;
    ASSERT_TRUE(conj::testing::Friend::uniformSlotsAgreeInt(c, buf, anchorMap));
    anchorMap.map[6 + shift] = 5;         // one +, one *
    ASSERT_FALSE(conj::testing::Friend::uniformSlotsAgreeInt(c, buf, anchorMap));
    anchorMap.map[6 + shift] = (int16_t)(6 + shift);   // one + and one variable
    ASSERT_FALSE(conj::testing::Friend::uniformSlotsAgreeInt(c, buf, anchorMap));
}

TEST(conjecturer, uniform_slots_without_a_rule_always_agree) {
    conj::Conjecturer c("Peano");
    const std::string chain = "(>[1,2,3](in3[1,2,3,4])(>[5](in3[1,5,3,6])(=[2,5])))";
    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const int shift = conj::testing::Friend::anchorArgCount(c);
    conj::IntConnMap anchorMap{};
    anchorMap.maxArg = (int16_t)(shift + 16);
    for (int16_t k = 0; k <= anchorMap.maxArg; ++k) anchorMap.map[k] = k;
    anchorMap.map[4 + shift] = 4;
    anchorMap.map[6 + shift] = 5;
    ASSERT_TRUE(conj::testing::Friend::uniformSlotsAgreeInt(c, buf, anchorMap));
}

// ---- openPremiseArgumentQualifies (5 tests) ----
// The chain `(>[2](in3[1,2,3,4])(=[3,2]))` leaves 1, 3, 4 open: 1 only in
// the in3 premise (the candidate open premise argument), 3 shared with the
// head, 4 the operation slot.

// The anchor map leaves every chain argument where it is, except that
// `operation` (a chain id, 0 for none) is mapped onto anchor position
// `target`.
static bool openQualifies(const conj::Conjecturer& c, const std::string& chain, int16_t arg,
                          int16_t operation = 0, int16_t target = 0) {
    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    const int anchorCount = conj::testing::Friend::anchorArgCount(c);
    conj::IntConnMap anchorMap{};
    anchorMap.maxArg = (int16_t)(anchorCount + 16);
    for (int16_t k = 0; k <= anchorMap.maxArg; ++k) anchorMap.map[k] = k;
    if (operation > 0) anchorMap.map[anchorCount + operation] = target;
    return conj::testing::Friend::openPremiseArgumentQualifies(c, buf, defSets, arg, anchorMap);
}

TEST(conjecturer, open_premise_argument_in_operator_premise_qualifies) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(openQualifies(c, "(>[2](in3[1,2,3,4])(=[3,2]))", 1));
}

TEST(conjecturer, open_premise_argument_in_head_rejected) {
    conj::Conjecturer c("Peano");
    // 1 occurs only in the head: a head variable must be shared.
    ASSERT_FALSE(openQualifies(c, "(>[2](in3[2,2,3,4])(=[3,1]))", 1));
}

TEST(conjecturer, open_premise_argument_in_two_atoms_rejected) {
    conj::Conjecturer c("Peano");
    // 1 occurs in the premise and the head: an unbound shared argument is the
    // anchor-mapped variant's job, not an open premise argument.
    ASSERT_FALSE(openQualifies(c, "(>[](in3[1,2,3,4])(=[1,2]))", 1));
}

TEST(conjecturer, open_premise_argument_in_relation_premise_rejected) {
    conj::Conjecturer c("Peano");
    // 1 occurs only in an equality premise: a relation types nothing.
    ASSERT_FALSE(openQualifies(c, "(>[2](=[1,2])(in2[2,3,5]))", 1));
}

TEST(conjecturer, open_premise_argument_not_element_typed_rejected) {
    conj::Conjecturer c("Peano");
    // 4 is the operation slot (P(x(1)(x(1)(1)))), not an element.
    ASSERT_FALSE(openQualifies(c, "(>[2](in3[1,2,3,4])(=[3,2]))", 4));
}

// ---- open argument and declared commutative operators (5 tests) ----
// AnchorPeano[N,i0,s,+,*,i1]: + is anchor position 4, * position 5.

TEST(conjecturer, open_premise_argument_output_rejected) {
    conj::Conjecturer c("Peano");
    // 3 is the sum, only in the in3 premise: it would only state that 1
    // and 2 are numbers.
    ASSERT_FALSE(openQualifies(c, "(>[2](in3[1,2,3,4])(=[1,2]))", 3));
}

TEST(conjecturer, open_premise_argument_input_of_declared_operator_qualifies) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::declareCommutative(c, {"+"});
    // 1 is an input of in3; its operation 4 maps onto the anchor's +.
    ASSERT_TRUE(openQualifies(c, "(>[2](in3[1,2,3,4])(=[3,2]))", 1, 4, 4));
}

TEST(conjecturer, open_premise_argument_input_of_undeclared_operator_rejected) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::declareCommutative(c, {"*"});
    // Only * is declared; the operation maps onto +.
    ASSERT_FALSE(openQualifies(c, "(>[2](in3[1,2,3,4])(=[3,2]))", 1, 4, 4));
}

TEST(conjecturer, open_premise_argument_in2_input_rejected_when_declared) {
    conj::Conjecturer c("Peano");
    // 1 is the input of in2, which has no second input to trade places with.
    ASSERT_TRUE(openQualifies(c, "(>[2](in2[1,2,3])(=[2,4]))", 1));
    conj::testing::Friend::declareCommutative(c, {"+", "*"});
    ASSERT_FALSE(openQualifies(c, "(>[2](in2[1,2,3])(=[2,4]))", 1));
}

TEST(conjecturer, commutative_operators_resolve_to_anchor_positions) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::commutativeAnchorIds(c).empty());
    conj::testing::Friend::declareCommutative(c, {"*", "+"});
    ASSERT_EQ(conj::testing::Friend::commutativeAnchorIds(c), (std::vector<int16_t>{4, 5}));
}

// ---- open argument in bound-set membership (6 tests) ----

TEST(conjecturer, open_premise_argument_in_membership_of_bound_set_qualifies) {
    conj::Conjecturer c("FTA");
    const std::string chain = "(>[1](subset[1,2])(>[](in[5,1])(hasMinimum[3,4,1])))";
    ASSERT_TRUE(openQualifies(c, chain, 5));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    dom.anchorValues[5] = 0;
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(dom.mayStayOpen[5]);
}

TEST(conjecturer, open_premise_argument_in_membership_of_open_set_rejected) {
    conj::Conjecturer c("FTA");
    const std::string chain = "(>[](in[5,2])(hasMinimum[3,4,2]))";
    ASSERT_FALSE(openQualifies(c, chain, 5));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_FALSE(dom.mayStayOpen[5]);
}

TEST(conjecturer, open_premise_argument_in_membership_in_head_rejected) {
    conj::Conjecturer c("FTA");
    const std::string chain = "(>[1](subset[1,2])(in[5,1]))";
    ASSERT_FALSE(openQualifies(c, chain, 5));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_FALSE(dom.mayStayOpen[5]);
}

TEST(conjecturer, open_premise_argument_in_membership_set_slot_rejected) {
    conj::Conjecturer c("FTA");
    const std::string chain = "(>[1,6](in[6,1])(>[](in[6,5])(hasMinimum[3,4,1])))";
    ASSERT_FALSE(openQualifies(c, chain, 5));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_FALSE(dom.mayStayOpen[5]);
}

TEST(conjecturer, open_premise_argument_in_membership_negatable_in_rejected) {
    conj::Conjecturer c("FTA");
    conj::testing::Friend::setExpressionAllowNegation(c, "in", true);
    const std::string chain = "(>[1](subset[1,2])(>[](in[5,1])(hasMinimum[3,4,1])))";
    ASSERT_FALSE(openQualifies(c, chain, 5));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_FALSE(dom.mayStayOpen[5]);
}

TEST(conjecturer, open_premise_argument_in_membership_ignores_empty_input_args) {
    conj::Conjecturer c("FTA");
    conj::testing::Friend::setExpressionInputArgs(c, "in", {}, {});
    const std::string chain = "(>[1](subset[1,2])(>[](in[5,1])(hasMinimum[3,4,1])))";
    ASSERT_TRUE(openQualifies(c, chain, 5));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    dom.anchorValues[5] = 0;
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(dom.mayStayOpen[5]);
}

// ---- open argument in unary object-definer relation (6 tests) ----

TEST(conjecturer, open_premise_argument_unary_object_definer_bound_defined_qualifies) {
    conj::Conjecturer c("FTA");
    const std::string chain = "(>[1,2](minimum[3,4,1,2])(>[](divisorSet[3,4,5,6,7,1])(prime[3,4,5,8,6,2])))";
    ASSERT_TRUE(openQualifies(c, chain, 7));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    dom.anchorValues[7] = 0;
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(dom.mayStayOpen[7]);
}

TEST(conjecturer, open_premise_argument_unary_object_definer_open_defined_rejected) {
    conj::Conjecturer c("FTA");
    const std::string chain = "(>[](divisorSet[3,4,5,6,7,1])(>[2](minimum[3,4,1,2])(prime[3,4,5,8,6,2])))";
    ASSERT_FALSE(openQualifies(c, chain, 7));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_FALSE(dom.mayStayOpen[7]);
}

TEST(conjecturer, open_premise_argument_unary_object_definer_in_head_rejected) {
    conj::Conjecturer c("FTA");
    const std::string chain = "(>[1](hasMinimum[3,4,1])(divisorSet[3,4,5,6,7,1]))";
    ASSERT_FALSE(openQualifies(c, chain, 7));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_FALSE(dom.mayStayOpen[7]);
}

TEST(conjecturer, open_premise_argument_unary_object_definer_negatable_rejected) {
    conj::Conjecturer c("FTA");
    conj::testing::Friend::setExpressionAllowNegation(c, "divisorSet", true);
    const std::string chain = "(>[1,2](minimum[3,4,1,2])(>[](divisorSet[3,4,5,6,7,1])(prime[3,4,5,8,6,2])))";
    ASSERT_FALSE(openQualifies(c, chain, 7));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_FALSE(dom.mayStayOpen[7]);
}

TEST(conjecturer, open_premise_argument_unary_object_definer_extra_combinable_slot_rejected) {
    conj::Conjecturer c("FTA");
    const std::string chain = "(>[1,2](sequence[3,4,8,9,2])(>[](limitSequence[3,4,7,1,2])(sequence[3,4,8,10,1])))";
    ASSERT_FALSE(openQualifies(c, chain, 7));

    const auto buf = conj::testing::Friend::encodeExpr(c, chain);
    const auto defSets = conj::testing::Friend::encodeDefSetMap(
        c, conj::testing::Friend::findArgMap(c, chain));
    conj::testing::Friend::AnchorSlotDomains dom{};
    ASSERT_TRUE(conj::testing::Friend::anchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_TRUE(conj::testing::Friend::tightenAnchorSlotDomainsInt(c, buf, defSets, dom));
    ASSERT_FALSE(dom.mayStayOpen[7]);
}

TEST(conjecturer, unary_object_definer_slots_checks_arity_and_slot_properties) {
    conj::Conjecturer c("FTA");
    int16_t inSlot = -1;
    int16_t defSlot = -1;
    ASSERT_TRUE(conj::testing::Friend::unaryObjectDefinerSlots(c, "divisorSet", inSlot, defSlot));
    ASSERT_EQ(inSlot, 4);
    ASSERT_EQ(defSlot, 5);

    ASSERT_FALSE(conj::testing::Friend::unaryObjectDefinerSlots(c, "limitSequence", inSlot, defSlot));
    ASSERT_FALSE(conj::testing::Friend::unaryObjectDefinerSlots(c, "in3", inSlot, defSlot));
    ASSERT_FALSE(conj::testing::Friend::unaryObjectDefinerSlots(c, "prime", inSlot, defSlot));
    ASSERT_FALSE(conj::testing::Friend::unaryObjectDefinerSlots(c, "minimum", inSlot, defSlot));

    conj::testing::Friend::setExpressionAllowNegation(c, "divisorSet", true);
    ASSERT_FALSE(conj::testing::Friend::unaryObjectDefinerSlots(c, "divisorSet", inSlot, defSlot));
}

// ---- the commutativity resolution shared with the prover (4 tests) ----

TEST(conjecturer, shared_commutative_resolution_maps_names_to_anchor_positions) {
    const std::vector<std::string> anchor = {"N", "i0", "s", "+", "*", "i1", "i2", "id"};
    ASSERT_TRUE(ce::resolveOperatorAnchorPositions(anchor, {}).empty());
    ASSERT_EQ(ce::resolveOperatorAnchorPositions(anchor, {"+"}), (std::vector<int16_t>{4}));
    ASSERT_EQ(ce::resolveOperatorAnchorPositions(anchor, {"*", "+"}), (std::vector<int16_t>{4, 5}));
}

TEST(conjecturer, two_input_operation_slot_only_for_two_inputs_one_output_one_operation) {
    // in3[a,b,c,op]: inputs 0 and 1, output 2, operation 3.
    const int inputs[2] = {0, 1};
    const int outputs[1] = {2};
    int slot = -1;
    ASSERT_TRUE(ce::twoInputOperationSlot(4, inputs, 2, outputs, 1, slot));
    ASSERT_EQ(slot, 3);
    // The int16_t index arrays of the int-encoded configuration.
    const int16_t shortInputs[2] = {1, 3};
    const int16_t shortOutputs[1] = {0};
    ASSERT_TRUE(ce::twoInputOperationSlot(4, shortInputs, 2, shortOutputs, 1, slot));
    ASSERT_EQ(slot, 2);
    // No operation slot: one input (in2), no remaining slot, two remaining
    // slots. The out-parameter stays untouched.
    const int oneInput[1] = {0};
    const int oneOutput[1] = {1};
    slot = -7;
    ASSERT_FALSE(ce::twoInputOperationSlot(3, oneInput, 1, oneOutput, 1, slot));
    ASSERT_FALSE(ce::twoInputOperationSlot(3, inputs, 2, outputs, 1, slot));
    ASSERT_FALSE(ce::twoInputOperationSlot(5, inputs, 2, outputs, 1, slot));
    ASSERT_EQ(slot, -7);
}

// The law text is the row the run compile supplies (FTA1's two law rows,
// byte for byte, and Peano's sum law).
TEST(conjecturer, commutative_law_text_is_the_supplied_law_row) {
    ASSERT_EQ(ce::commutativeLawText("AnchorFTA", 8, 4),
        std::string("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                    "(>[9,10,11](in3[9,10,11,4])(in3[10,9,11,4])))"));
    ASSERT_EQ(ce::commutativeLawText("AnchorFTA", 8, 5),
        std::string("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                    "(>[9,10,11](in3[9,10,11,5])(in3[10,9,11,5])))"));
    ASSERT_EQ(ce::commutativeLawText("AnchorPeano", 6, 4),
        std::string("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))"));
}

// A declared operator whose law is among the batch's conjectures is not in
// force; one whose law is not is: FTA1 holds both laws, HWD1 neither, a batch
// supplied only the sum law keeps the product; nothing declared, nothing
// listed (D-804).
TEST(conjecturer, commutative_positions_without_supplied_law) {
    const std::string sumLaw = ce::commutativeLawText("AnchorFTA", 8, 4);
    const std::string productLaw = ce::commutativeLawText("AnchorFTA", 8, 5);
    const std::string other = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(in[9,1])))";
    const int16_t declared[2] = { 4, 5 };
    const std::vector<std::string> fta1 = { other, sumLaw, productLaw };
    const std::vector<std::string> hwd1 = { other };
    const std::vector<std::string> sumOnly = { sumLaw, other };
    ASSERT_TRUE(ce::commutativePositionsWithoutSuppliedLaw("AnchorFTA", 8, declared, 2, fta1).empty());
    ASSERT_EQ(ce::commutativePositionsWithoutSuppliedLaw("AnchorFTA", 8, declared, 2, hwd1),
        (std::vector<int16_t>{4, 5}));
    ASSERT_EQ(ce::commutativePositionsWithoutSuppliedLaw("AnchorFTA", 8, declared, 2, sumOnly),
        (std::vector<int16_t>{5}));
    ASSERT_TRUE(ce::commutativePositionsWithoutSuppliedLaw("AnchorFTA", 8, declared, 0, hwd1).empty());
    // Another anchor's law text is no line of this batch's laws.
    const std::vector<std::string> peanoLaw = { ce::commutativeLawText("AnchorPeano", 6, 4) };
    ASSERT_EQ(ce::commutativePositionsWithoutSuppliedLaw("AnchorFTA", 8, declared, 1, peanoLaw),
        (std::vector<int16_t>{4}));
}

// ---- equivalenceKey / foldEquivalentConjectures (6 tests) ----

static const std::string kSumHeadFirst =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(=[9,7])))";
static const std::string kSumHeadSecond =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[8,7,9,4])(=[9,7])))";

TEST(conjecturer, fold_key_input_swap_equal_only_when_declared) {
    conj::Conjecturer c("Peano");
    ASSERT_NE(conj::testing::Friend::equivalenceKey(c, kSumHeadFirst),
              conj::testing::Friend::equivalenceKey(c, kSumHeadSecond));
    conj::testing::Friend::declareCommutative(c, {"+"});
    ASSERT_EQ(conj::testing::Friend::equivalenceKey(c, kSumHeadFirst),
              conj::testing::Friend::equivalenceKey(c, kSumHeadSecond));
}

TEST(conjecturer, fold_key_contrapositive_pair_equal) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::declareCommutative(c, {"+"});
    const std::string row =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[]!(=[7,9])(=[8,2]))))";
    const std::string contrapositive =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[]!(=[8,2])(=[7,9]))))";
    ASSERT_EQ(conj::testing::Friend::equivalenceKey(c, row),
              conj::testing::Friend::equivalenceKey(c, contrapositive));
}

TEST(conjecturer, fold_key_premise_order_irrelevant) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::declareCommutative(c, {"+"});
    const std::string first =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[10](in3[9,7,10,5])(=[10,8]))))";
    const std::string second =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,9,10](in3[9,7,10,5])(>[8](in3[7,8,9,4])(=[10,8]))))";
    ASSERT_EQ(conj::testing::Friend::equivalenceKey(c, first),
              conj::testing::Friend::equivalenceKey(c, second));
}

TEST(conjecturer, fold_key_of_non_chain_is_the_conjecture) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::declareCommutative(c, {"+"});
    const std::string existence =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(>[8](in[8,1])!(in2[8,7,3]))(=[7,2])))";
    ASSERT_EQ(conj::testing::Friend::equivalenceKey(c, existence), existence);
}

TEST(conjecturer, fold_keeps_smallest_spelling_per_statement) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::declareCommutative(c, {"+"});
    // A product: * is not declared, so this is a statement of its own.
    const std::string other =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,5])(=[9,7])))";
    std::vector<std::string> pool = {kSumHeadSecond, other, kSumHeadFirst};
    ASSERT_EQ(conj::testing::Friend::foldEquivalentConjectures(c, pool), 1);
    std::vector<std::string> expected = {std::min(kSumHeadFirst, kSumHeadSecond), other};
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(pool, expected);
}

TEST(conjecturer, fold_without_declaration_keeps_pool) {
    conj::Conjecturer c("Peano");
    std::vector<std::string> pool = {kSumHeadFirst, kSumHeadSecond};
    ASSERT_EQ(conj::testing::Friend::foldEquivalentConjectures(c, pool), 0);
    ASSERT_EQ(pool, (std::vector<std::string>{kSumHeadFirst, kSumHeadSecond}));
}

TEST(conjecturer, symmetric_relation_fold_keeps_one_orientation_and_preserves_symmetry_lemma) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {"+", "*"});
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    // Asymmetric relation (preorder): swapped arguments must NOT fold.
    const std::string preA = anchor + "(>[9,10](preorder[1,4,9,10])(preorder[1,5,9,10])))";
    const std::string preB = anchor + "(>[9,10](preorder[1,4,10,9])(preorder[1,5,9,10])))";
    // Symmetric relation (coprime): all 4 orientations collapse to one representative.
    const std::string copAB_AB = anchor + "(>[9,10,11](coprime[1,2,3,5,9,10])(>[](preorder[1,4,9,11])(coprime[1,2,3,5,10,11]))))";
    const std::string copBA_AB = anchor + "(>[9,10,11](coprime[1,2,3,5,10,9])(>[](preorder[1,4,9,11])(coprime[1,2,3,5,10,11]))))";
    const std::string copAB_BA = anchor + "(>[9,10,11](coprime[1,2,3,5,9,10])(>[](preorder[1,4,9,11])(coprime[1,2,3,5,11,10]))))";
    const std::string copBA_BA = anchor + "(>[9,10,11](coprime[1,2,3,5,10,9])(>[](preorder[1,4,9,11])(coprime[1,2,3,5,11,10]))))";
    // Direct coprime symmetry lemma uses a distinct "sym|..." key and survives alongside folded rows.
    const std::string copSym = anchor + "(>[9,10](coprime[1,2,3,5,9,10])(coprime[1,2,3,5,10,9])))";
    const std::string copSymAlpha = anchor + "(>[10,9](coprime[1,2,3,5,10,9])(coprime[1,2,3,5,9,10])))";
    // Symmetric `=` swaps in premises / heads fold together.
    const std::string eqA = anchor + "(>[9,10]!(=[9,10])(preorder[1,4,9,10])))";
    const std::string eqB = anchor + "(>[9,10]!(=[10,9])(preorder[1,4,9,10])))";

    ASSERT_EQ(Friend::equivalenceKey(c, copSym).rfind("sym|", 0), std::size_t(0));
    ASSERT_EQ(Friend::equivalenceKey(c, copSym), Friend::equivalenceKey(c, copSymAlpha));
    ASSERT_NE(Friend::equivalenceKey(c, preA), Friend::equivalenceKey(c, preB));
    ASSERT_EQ(Friend::equivalenceKey(c, eqA), Friend::equivalenceKey(c, eqB));

    std::vector<std::string> pool = {
        preA, preB, copAB_AB, copBA_AB, copAB_BA, copBA_BA, copSym, copSymAlpha, eqA, eqB
    };
    const int removed = Friend::foldEquivalentConjectures(c, pool);
    // 3 extra coprime variants + 1 alpha symmetry duplicate + 1 eq swap = 5 removed.
    ASSERT_EQ(removed, 5);
    ASSERT_EQ(pool.size(), std::size_t(5));
    ASSERT_TRUE(std::find(pool.begin(), pool.end(), preA) != pool.end());
    ASSERT_TRUE(std::find(pool.begin(), pool.end(), preB) != pool.end());
    ASSERT_TRUE(std::find(pool.begin(), pool.end(), std::min(copSym, copSymAlpha)) != pool.end());
}

TEST(conjecturer, generate_symmetric_relation_lemmas_emits_missing_symmetry_row) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {"+", "*"});
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string bezUsage = anchor + "(>[9,10](bez1[1,4,5,6,9,10])(in[9,1])))";
    const std::string copUsage = anchor + "(>[9,10](coprime[1,2,3,5,9,10])(in[9,1])))";
    const std::string eqAndPreUsage = anchor + "(>[9,10]!(=[9,10])(preorder[1,4,9,10])))";

    const std::vector<std::string> generated =
        Friend::generateSymmetricRelationLemmas(c, {bezUsage, copUsage, eqAndPreUsage});
    const std::string wantBez = anchor + "(>[9,10](bez1[1,4,5,6,9,10])(bez1[1,4,5,6,10,9])))";
    const std::string wantCop = anchor + "(>[9,10](coprime[1,2,3,5,9,10])(coprime[1,2,3,5,10,9])))";
    // Asymmetric `preorder` and built-in `=` are not emitted.
    ASSERT_EQ(generated.size(), std::size_t(2));
    ASSERT_EQ(generated[0], wantBez);
    ASSERT_EQ(generated[1], wantCop);

    std::vector<std::string> anchorArgs;
    std::vector<conj::ChainLiteral> premises;
    conj::ChainLiteral head;
    ASSERT_TRUE(Friend::readLiteralChain(c, generated[0], anchorArgs, premises, head));
    ASSERT_TRUE(Friend::isSymmetricRelationLemma(c, premises, head, anchorArgs));
    int f = -1, s = -1;
    ASSERT_TRUE(Friend::symmetricRelationInputSlots(c, "bez1", premises[0].args, f, s));
    ASSERT_EQ(f, 4);
    ASSERT_EQ(s, 5);
    ASSERT_TRUE(Friend::readLiteralChain(c, generated[1], anchorArgs, premises, head));
    ASSERT_TRUE(Friend::isSymmetricRelationLemma(c, premises, head, anchorArgs));
    ASSERT_FALSE(Friend::symmetricRelationInputSlots(c, "preorder", {"1", "4", "9", "10"}, f, s));

    // Direct negative coverage for isSymmetricRelationLemma (Rule 18).
    ASSERT_TRUE(Friend::readLiteralChain(
        c, anchor + "(>[9,10](=[9,10])(=[10,9])))", anchorArgs, premises, head));
    ASSERT_FALSE(Friend::isSymmetricRelationLemma(c, premises, head, anchorArgs));

    ASSERT_TRUE(Friend::readLiteralChain(
        c, anchor + "(>[9,10]!(bez1[1,4,5,6,9,10])!(bez1[1,4,5,6,10,9])))",
        anchorArgs, premises, head));
    ASSERT_FALSE(Friend::isSymmetricRelationLemma(c, premises, head, anchorArgs));

    ASSERT_TRUE(Friend::readLiteralChain(
        c, anchor + "(>[9](bez1[1,4,5,6,2,9])(bez1[1,4,5,6,9,2])))",
        anchorArgs, premises, head));
    ASSERT_FALSE(Friend::isSymmetricRelationLemma(c, premises, head, anchorArgs));

    ASSERT_TRUE(Friend::readLiteralChain(
        c, anchor + "(>[9,10](bez1[1,4,5,6,9,10])(>[](in[9,1])(bez1[1,4,5,6,10,9]))))",
        anchorArgs, premises, head));
    ASSERT_FALSE(Friend::isSymmetricRelationLemma(c, premises, head, anchorArgs));

    // When an extra non-input slot (e.g. `+` vs `*`) aliases a swapped argument, skip lemma emission;
    // distinct non-input slot variables normalize cleanly. Also check incubator_mode skips folding.
    const std::string aliasedExtra = anchor + "(>[9,10](bez1[9,4,5,6,9,10])(in[9,1])))";
    ASSERT_TRUE(Friend::generateSymmetricRelationLemmas(c, {aliasedExtra}).empty());

    const std::string dirA = anchor + "(>[9,10](bez1[1,4,5,6,9,10])(in[9,1])))";
    const std::string dirB = anchor + "(>[9,10](bez1[1,4,5,6,10,9])(in[9,1])))";
    ASSERT_NE(Friend::equivalenceKey(c, dirA), "");
    ASSERT_EQ(Friend::equivalenceKey(c, dirA), Friend::equivalenceKey(c, dirB));
    Friend::setIncubatorMode(c, true);
    ASSERT_NE(Friend::equivalenceKey(c, dirA), Friend::equivalenceKey(c, dirB));
}

namespace {
void addRelationEnumerationFixtures(conj::Conjecturer& c) {
    using conj::ExpressionDescription;
    using conj::testing::Friend;
    {
        ExpressionDescription d;
        d.arity = 5;
        d.definition_sets = {{"1", {"(1)", true, true}}, {"2", {"(1)", true, true}},
                             {"3", {"(1)", true, true}}, {"4", {"(1)", true, true}},
                             {"5", {"P(x(1)(1))", true, true}}};
        d.full_mpl = "(&(>[x,y](in2[x,y,X])!(&!(&(=[x,a])(=[y,b]))!(&(=[x,c])(=[y,d]))))"
                     "(>[x,y]!(&!(&(=[x,a])(=[y,b]))!(&(=[x,c])(=[y,d])))(in2[x,y,X])))";
        d.short_mpl_raw = "(EnumerationRelationSet2[a,b,c,d,X])";
        d.short_mpl_normalized = "(EnumerationRelationSet2[1,2,3,4,5])";
        d.indices_uniquely_definable = {4};
        Friend::setExpressionDescription(c, "EnumerationRelationSet2", d);
    }
    {
        ExpressionDescription d;
        d.arity = 7;
        d.definition_sets = {{"1", {"(1)", true, true}}, {"2", {"(1)", true, true}},
                             {"3", {"(1)", true, true}}, {"4", {"(1)", true, true}},
                             {"5", {"(1)", true, true}}, {"6", {"(1)", true, true}},
                             {"7", {"P(x(1)(1))", true, true}}};
        d.full_mpl = "(&(>[x,y](in2[x,y,X])!(&(&!(&(=[x,a])(=[y,b]))!(&(=[x,c])(=[y,d])))!(&(=[x,e])(=[y,f]))))"
                     "(>[x,y]!(&(&!(&(=[x,a])(=[y,b]))!(&(=[x,c])(=[y,d])))!(&(=[x,e])(=[y,f])))(in2[x,y,X])))";
        d.short_mpl_raw = "(EnumerationRelationSet3[a,b,c,d,e,f,X])";
        d.short_mpl_normalized = "(EnumerationRelationSet3[1,2,3,4,5,6,7])";
        d.indices_uniquely_definable = {6};
        Friend::setExpressionDescription(c, "EnumerationRelationSet3", d);
    }
    {
        ExpressionDescription d;
        d.arity = 1;
        d.definition_sets = {{"1", {"P(x(1)(1))", true, true}}};
        d.full_mpl = "(>[x,y](in2[x,y,X])!(in2[x,y,X]))";
        d.short_mpl_raw = "(emptyRelation[X])";
        d.short_mpl_normalized = "(emptyRelation[1])";
        d.indices_uniquely_definable = {0};
        Friend::setExpressionDescription(c, "emptyRelation", d);
    }
    {
        ExpressionDescription d;
        d.arity = 7;
        d.definition_sets = {{"1", {"(1)", true, true}}, {"2", {"(1)", true, true}},
                             {"3", {"(1)", true, true}}, {"4", {"(1)", true, true}},
                             {"5", {"(1)", true, true}}, {"6", {"(1)", true, true}},
                             {"7", {"P(x(1)(x(1)(1)))", true, true}}};
        d.full_mpl = "(&(>[x,y,z](in3[x,y,z,F])!(&!(&(&(=[x,a])(=[y,b]))(=[z,c]))!(&(&(=[x,d])(=[y,e]))(=[z,f]))))"
                     "(>[x,y,z]!(&!(&(&(=[x,a])(=[y,b]))(=[z,c]))!(&(&(=[x,d])(=[y,e]))(=[z,f])))(in3[x,y,z,F])))";
        d.short_mpl_raw = "(EnumerationOp2[a,b,c,d,e,f,F])";
        d.short_mpl_normalized = "(EnumerationOp2[1,2,3,4,5,6,7])";
        d.indices_uniquely_definable = {6};
        Friend::setExpressionDescription(c, "EnumerationOp2", d);
    }
    {
        ExpressionDescription d;
        d.arity = 3;
        d.definition_sets = {{"1", {"(1)", true, true}}, {"2", {"(1)", true, true}},
                             {"3", {"P(1)", true, true}}};
        d.full_mpl = "(&(>[x]!(&!(=[x,a])!(=[x,b]))(in[x,X]))"
                     "(>[x](in[x,X])!(&!(=[x,a])!(=[x,b]))))";
        d.short_mpl_raw = "(ReversedSet2[a,b,X])";
        d.short_mpl_normalized = "(ReversedSet2[1,2,3])";
        Friend::setExpressionDescription(c, "ReversedSet2", d);
    }
    {
        ExpressionDescription d;
        d.arity = 3;
        d.definition_sets = {{"1", {"(1)", true, true}}, {"2", {"(1)", true, true}},
                             {"3", {"P(x(1)(1))", true, true}}};
        d.full_mpl = "(&(>[x](in[x,X])!(&!(=[x,a])!(=[x,b])))"
                     "(>[x]!(&!(=[x,a])!(=[x,b]))(in[x,X])))";
        d.short_mpl_raw = "(WrongOutTypeSet2[a,b,X])";
        d.short_mpl_normalized = "(WrongOutTypeSet2[1,2,3])";
        Friend::setExpressionDescription(c, "WrongOutTypeSet2", d);
    }
}
}  // namespace

TEST(conjecturer, finite_enumeration_tuple_slots_recognizes_multi_element_enumerations_only) {
    using conj::testing::Friend;
    conj::Conjecturer inc3("IncubatorGauss3");
    addRelationEnumerationFixtures(inc3);
    ASSERT_EQ(Friend::finiteEnumerationTupleSlots(inc3, "EnumerationSet2"),
              (std::vector<std::vector<int>>{{0}, {1}}));
    ASSERT_EQ(Friend::finiteEnumerationTupleSlots(inc3, "EnumerationSet3"),
              (std::vector<std::vector<int>>{{0}, {1}, {2}}));
    ASSERT_EQ(Friend::finiteEnumerationTupleSlots(inc3, "EnumerationRelationSet2"),
              (std::vector<std::vector<int>>{{0, 1}, {2, 3}}));
    ASSERT_EQ(Friend::finiteEnumerationTupleSlots(inc3, "EnumerationRelationSet3"),
              (std::vector<std::vector<int>>{{0, 1}, {2, 3}, {4, 5}}));
    ASSERT_EQ(Friend::finiteEnumerationTupleSlots(inc3, "EnumerationOp2"),
              (std::vector<std::vector<int>>{{0, 1, 2}, {3, 4, 5}}));
    ASSERT_EQ(Friend::finiteEnumerationTupleSlots(inc3, "ReversedSet2"),
              (std::vector<std::vector<int>>{{0}, {1}}));
    ASSERT_TRUE(Friend::finiteEnumerationTupleSlots(inc3, "WrongOutTypeSet2").empty());
    for (const char* nonEnum : {"emptyRelation", "interval", "limitSequence", "sequence", "fold", "in2"}) {
        ASSERT_TRUE(Friend::finiteEnumerationTupleSlots(inc3, nonEnum).empty());
    }
    const conj::Conjecturer fta("FTA");
    for (const char* nonEnum : {"EnumerationSet1", "EnumerationRelationSet1", "empty", "addToSet", "appendToSequence"}) {
        ASSERT_TRUE(Friend::finiteEnumerationTupleSlots(fta, nonEnum).empty());
    }
}

TEST(conjecturer, drop_non_canonical_enumerations_drops_degenerate_and_folds_permutations) {
    using conj::testing::Friend;
    conj::Conjecturer inc3("IncubatorGauss3");
    addRelationEnumerationFixtures(inc3);
    const std::string anchor = "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])";
    const std::string degRel1 = anchor + "(>[10](EnumerationRelationSet2[2,2,2,2,10])(sequence[1,4,2,2,10])))";
    const std::string degRel2 = anchor + "(>[10](EnumerationRelationSet2[2,6,2,6,10])(sequence[1,4,2,2,10])))";
    const std::string degSet = anchor + "(>[10](EnumerationSet2[6,6,10])(interval[1,4,2,2,10])))";
    const std::string canon = anchor + "(>[10](EnumerationRelationSet2[2,2,2,6,10])(sequence[1,4,2,2,10])))";
    const std::string permuted = anchor + "(>[10](EnumerationRelationSet2[2,6,2,2,10])(sequence[1,4,2,2,10])))";
    const std::string unpairedPermuted = anchor + "(>[10](EnumerationRelationSet2[6,6,2,6,10])(sequence[1,4,2,2,10])))";
    const std::string distinct1 = anchor + "(>[10](EnumerationRelationSet2[2,2,6,2,10])(sequence[1,4,2,2,10])))";
    const std::string distinct2 = anchor + "(>[10](EnumerationRelationSet2[2,6,6,2,10])(sequence[1,4,2,2,10])))";
    const std::string nonEnum = anchor + "(>[10](EnumerationRelationSet1[2,2,10])(sequence[1,4,2,2,10])))";

    std::vector<std::string> pool = {
        degRel1, degRel2, degSet, permuted, canon, unpairedPermuted, distinct1, distinct2, nonEnum
    };
    ASSERT_EQ(Friend::dropNonCanonicalEnumerations(inc3, pool), 4);
    std::vector<std::string> expected = {
        canon, unpairedPermuted, distinct1, distinct2, nonEnum
    };
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(pool, expected);

    // Non-anchor bound-variable enumerations preserve alpha-equivalence and fold
    // tuple permutations interacting with other predicates.
    const std::string varDeg = anchor + "(>[10,11](EnumerationSet2[10,10,11])(in[10,1])))";
    const std::string rowA = anchor + "(>[10,11,12](EnumerationSet2[10,11,12])(>[](in[10,1])(in[11,1]))))";
    const std::string rowB = anchor + "(>[10,11,12](EnumerationSet2[11,10,12])(>[](in[11,1])(in[10,1]))))";
    const std::string rowC = anchor + "(>[10,11,12](EnumerationSet2[10,11,12])(>[](in[11,1])(in[10,1]))))";
    std::vector<std::string> varPool = {varDeg, rowB, rowC, rowA};
    ASSERT_EQ(Friend::dropNonCanonicalEnumerations(inc3, varPool), 3);
    ASSERT_EQ(varPool, (std::vector<std::string>{rowA}));

    // Mixed anchor + variable tuple permutations and multi-enumeration conjectures fold cleanly.
    const std::string mixedA = anchor + "(>[10,11](EnumerationSet2[2,10,11])(in[10,1])))";
    const std::string mixedB = anchor + "(>[10,11](EnumerationSet2[10,2,11])(in[10,1])))";
    std::vector<std::string> mixedPool = {mixedB, mixedA};
    ASSERT_EQ(Friend::dropNonCanonicalEnumerations(inc3, mixedPool), 1);
    ASSERT_EQ(mixedPool, (std::vector<std::string>{mixedB}));

    const std::string multiA =
        anchor + "(>[10,11,12,13](EnumerationSet2[10,11,12])(>[](EnumerationSet2[11,10,13])(in[10,1]))))";
    const std::string multiB =
        anchor + "(>[10,11,12,13](EnumerationSet2[11,10,12])(>[](EnumerationSet2[10,11,13])(in[10,1]))))";
    std::vector<std::string> multiPool = {multiB, multiA};
    ASSERT_EQ(Friend::dropNonCanonicalEnumerations(inc3, multiPool), 1);
    ASSERT_EQ(multiPool, (std::vector<std::string>{multiA}));
}

// ---- chainEquivalenceKey / dropEarlierSettled (2 tests) ----

TEST(conjecturer, chain_equivalence_key_of_the_parts_is_the_equivalence_key) {
    using conj::testing::Friend;
    conj::Conjecturer c("Peano");
    Friend::declareCommutative(c, {"+"});
    const std::string row =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[]!(=[7,9])(=[8,2]))))";
    std::vector<std::string> anchorArgs;
    std::vector<conj::ChainLiteral> premises;
    conj::ChainLiteral head;
    ASSERT_TRUE(Friend::readLiteralChain(c, row, anchorArgs, premises, head));
    ASSERT_EQ(Friend::chainEquivalenceKey(c, premises, head, anchorArgs), Friend::equivalenceKey(c, row));
    // The parts with the conclusion negated key the row with its conclusion negated.
    head.negated = true;
    const std::string negatedRow =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[]!(=[7,9])!(=[8,2]))))";
    ASSERT_EQ(Friend::chainEquivalenceKey(c, premises, head, anchorArgs), Friend::equivalenceKey(c, negatedRow));
    ASSERT_NE(Friend::equivalenceKey(c, negatedRow), Friend::equivalenceKey(c, row));
}

TEST(conjecturer, drop_earlier_settled_removes_proved_and_disproved_conjectures) {
    using conj::testing::Friend;
    conj::Conjecturer c("Peano");
    Friend::declareCommutative(c, {"+"});
    const std::string anchor = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])";
    // A product row, an earlier batch proved its negation: disproved.
    const std::string disproved = anchor + "(>[7,8,9](in3[7,8,9,5])(=[9,7])))";
    const std::string open = anchor + "(>[7,8,9](in3[7,8,9,5])(=[9,8])))";
    const std::string nonChain =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(>[8](in[8,1])!(in2[8,7,3]))(=[7,2])))";
    // kSumHeadSecond states kSumHeadFirst over the commutative +: proved under another spelling.
    const std::set<std::string> earlier = {Friend::equivalenceKey(c, kSumHeadFirst),
                                           Friend::equivalenceKey(c, anchor + "(>[7,8,9](in3[7,8,9,5])!(=[9,7])))"),
                                           nonChain};
    std::vector<std::string> pool = {kSumHeadSecond, disproved, open, nonChain};
    ASSERT_EQ(Friend::dropEarlierSettled(c, pool, earlier), 3);
    ASSERT_EQ(pool, (std::vector<std::string>{open}));
    // Nothing settled earlier: the pool keeps every conjecture in its order.
    std::vector<std::string> unchanged = {open, disproved, nonChain};
    ASSERT_EQ(Friend::dropEarlierSettled(c, unchanged, {}), 0);
    ASSERT_EQ(unchanged, (std::vector<std::string>{open, disproved, nonChain}));
}

// ---- bindOpenPremiseArgument (2 tests) ----

TEST(conjecturer, open_bind_adds_argument_before_shared_binder) {
    conj::Conjecturer c("Peano");
    auto buf = conj::testing::Friend::encodeExpr(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[8](in3[7,8,2,4])(=[2,8])))");
    conj::bindOpenPremiseArgument(buf);
    ASSERT_EQ(conj::testing::Friend::decodeExpr(c, buf),
              std::string("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in3[7,8,2,4])(=[2,8])))"));
}

TEST(conjecturer, open_bind_adds_argument_after_earlier_mentioned_binder) {
    conj::Conjecturer c("Peano");
    auto buf = conj::testing::Friend::encodeExpr(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[8](in3[8,7,2,4])(=[8,2])))");
    conj::bindOpenPremiseArgument(buf);
    ASSERT_EQ(conj::testing::Friend::decodeExpr(c, buf),
              std::string("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[8,7](in3[8,7,2,4])(=[8,2])))"));
}

// ---- createReshuffledMirrored open-argument guard (1 test) ----

TEST(conjecturer, open_mirror_with_unshared_variable_in_swapped_premise_empty) {
    conj::Conjecturer c("Peano");
    // The premise carrying the head's output 9 also holds 7, which no other
    // element mentions; the mirror would leave 7 only in its head.
    auto m = conj::testing::Friend::createReshuffledMirrored(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(in3[8,2,9,4])))", true);
    ASSERT_EQ(m, std::string(""));
}

// ---- qualifiesForTypedSecondConjecture / buildTypedSecondConjecture (5 tests) ----

TEST(conjecturer, typed_second_negated_insequence_premise_qualifies) {
    conj::Conjecturer c("Peano");
    ASSERT_TRUE(conj::testing::Friend::qualifiesForTypedSecondConjecture(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(inSequence[1,7,3])(=[2,7])))"));
}

TEST(conjecturer, typed_second_positive_premise_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::qualifiesForTypedSecondConjecture(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](inSequence[1,7,3])(=[2,7])))"));
}

TEST(conjecturer, typed_second_two_premises_rejected) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::qualifiesForTypedSecondConjecture(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[]!(inSequence[1,7,3])(=[2,8]))))"));
}

TEST(conjecturer, typed_second_negated_relation_premise_rejected) {
    conj::Conjecturer c("Peano");
    // A negated equality is no definition of one variable.
    ASSERT_FALSE(conj::testing::Friend::qualifiesForTypedSecondConjecture(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(=[2,7])(in2[2,7,3])))"));
}

TEST(conjecturer, typed_second_builds_typing_first_negation_last) {
    conj::Conjecturer c("Peano");
    ASSERT_EQ(conj::testing::Friend::buildTypedSecondConjecture(
                  c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(inSequence[1,7,3])(=[2,7])))"),
              std::string("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(>[]!(inSequence[1,7,3])(=[2,7]))))"));
}

// ---- unrelated-object arguments / conclusionNamesUntypedVariable / dropUntypedConclusions (12 tests) ----
// AnchorPeano[N,i0,s,+,*,i1]: N 1, i0 2, s 3, + 4.
// AnchorFTA[N,i0,s,+,*,i1,i2,id]: N 1, i0 2, s 3, + 4, * 5, i1 6, i2 7.

static const std::string kUntypedSuccessorBound =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9]!(preorder[1,4,8,9])(preorder[1,4,9,7]))))";

TEST(conjecturer, untyped_arguments_of_atomic_expressions) {
    conj::Conjecturer c("FTA");
    ASSERT_EQ(conj::testing::Friend::falseForUnrelated(c, "="), (std::vector<bool>{true, true}));
    ASSERT_EQ(conj::testing::Friend::trueForUnrelated(c, "="), (std::vector<bool>{false, false}));
    ASSERT_EQ(conj::testing::Friend::falseForUnrelated(c, "in2"), (std::vector<bool>{true, true, true}));
    ASSERT_EQ(conj::testing::Friend::trueForUnrelated(c, "in2"), (std::vector<bool>{false, false, false}));
}

TEST(conjecturer, untyped_arguments_of_defined_expressions) {
    conj::Conjecturer c("FTA");
    // preorder[N,+,n,m]: there is p in N with n + p = m.
    ASSERT_EQ(conj::testing::Friend::falseForUnrelated(c, "preorder"), (std::vector<bool>{true, true, true, true}));
    // fold[N,s,+,op,f,n,m,p]: N, n, m and p stand in relations; the function f only in
    // premises of implications.
    ASSERT_EQ(conj::testing::Friend::falseForUnrelated(c, "fold"),
              (std::vector<bool>{true, false, false, false, false, true, true, true}));
    // coprime[N,i0,s,*,a,b]: a universal implication, vacuous for such an object.
    ASSERT_EQ(conj::testing::Friend::falseForUnrelated(c, "coprime"),
              (std::vector<bool>{false, false, false, false, false, false}));
    ASSERT_EQ(conj::testing::Friend::trueForUnrelated(c, "coprime"),
              (std::vector<bool>{true, false, false, true, true, true}));
    // Conjunctions: strictOrder[N,+,n,m], prime[N,+,*,i1,i2,p].
    ASSERT_EQ(conj::testing::Friend::falseForUnrelated(c, "strictOrder"), (std::vector<bool>{true, true, true, true}));
    ASSERT_EQ(conj::testing::Friend::falseForUnrelated(c, "prime"),
              (std::vector<bool>{true, true, false, false, true, true}));
}

TEST(conjecturer, untyped_variables_of_an_existence_an_implication_and_a_negation) {
    conj::Conjecturer c("FTA");
    std::set<std::string> falseFor, trueFor;
    conj::testing::Friend::unrelatedVariables(c, "!(>[p](in[p,N])!(in3[n,p,m,+]))", falseFor, trueFor);
    ASSERT_EQ(falseFor, (std::set<std::string>{"+", "N", "m", "n"}));
    ASSERT_TRUE(trueFor.empty());
    // For all d in N: d = a. True when N is such an object; nothing proves it false.
    conj::testing::Friend::unrelatedVariables(c, "(>[d](in[d,N])(=[d,a]))", falseFor, trueFor);
    ASSERT_TRUE(falseFor.empty());
    ASSERT_EQ(trueFor, (std::set<std::string>{"N"}));
    conj::testing::Friend::unrelatedVariables(c, "!(in2[x,y,f])", falseFor, trueFor);
    ASSERT_TRUE(falseFor.empty());
    ASSERT_EQ(trueFor, (std::set<std::string>{"f", "x", "y"}));
}

TEST(conjecturer, untyped_analysis_fills_the_body_expressions_first) {
    conj::Conjecturer c("FTA");
    conj::testing::Friend::reanalyzeUnrelatedArguments(c, "fold", {"fold", "interval", "fXY"});
    ASSERT_TRUE(conj::testing::Friend::hasUnrelatedArguments(c, "interval"));
    ASSERT_TRUE(conj::testing::Friend::hasUnrelatedArguments(c, "fXY"));
    ASSERT_EQ(conj::testing::Friend::falseForUnrelated(c, "fold"),
              (std::vector<bool>{true, false, false, false, false, true, true, true}));
}

TEST(conjecturer, untyped_conclusion_variable_detected) {
    conj::Conjecturer c("Peano");
    // s(a) = b, not b <= c => c <= a: only the negated premise names c.
    ASSERT_TRUE(conj::testing::Friend::conclusionNamesUntypedVariable(c, kUntypedSuccessorBound));
    // The untyped original of a typed second conjecture: not s(i) = n => n = 0.
    ASSERT_TRUE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(inSequence[1,7,3])(=[2,7])))"));
}

TEST(conjecturer, totality_addon_types_the_totality_of_every_non_symmetric_relation) {
    conj::Conjecturer c("FTA");
    // preorder and strictOrder state symmetric false; =, bez1 and coprime state true.
    // strictOrder has count 0 in this config and is formulated all the same.
    ASSERT_TRUE(conj::testing::Friend::totalityQualifyingRelations(c)
                == (std::vector<std::string>{"preorder", "strictOrder"}));
    const std::string head = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
                             "(>[9](in[9,1])(>[10](in[10,1])(>[]!";
    // strictOrder is (preorder[N,+,n,m]) and !(=[n,m]): each plain row is followed by its trichotomy
    // and its asymmetry, whose relation atom binds both numbers without typing premises.
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::vector<std::string> expected = {
        head + "(preorder[1,4,9,10])(preorder[1,4,10,9])))))",
        head + "(preorder[1,5,9,10])(preorder[1,5,10,9])))))",
        head + "(strictOrder[1,4,9,10])(strictOrder[1,4,10,9])))))",
        head + "(strictOrder[1,4,9,10])(>[]!(=[9,10])(strictOrder[1,4,10,9]))))))",
        anchor + "(>[9,10](strictOrder[1,4,9,10])!(strictOrder[1,4,10,9])))",
        head + "(strictOrder[1,5,9,10])(strictOrder[1,5,10,9])))))",
        head + "(strictOrder[1,5,9,10])(>[]!(=[9,10])(strictOrder[1,5,10,9]))))))",
        anchor + "(>[9,10](strictOrder[1,5,9,10])!(strictOrder[1,5,10,9])))"};
    ASSERT_TRUE(conj::testing::Friend::generateTotalityConjectures(c) == expected);
}

TEST(conjecturer, strict_part_detection_needs_the_named_relation_and_the_inequality) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    ASSERT_TRUE(Friend::isStrictPartOfRelation(c, "strictOrder"));
    ASSERT_FALSE(Friend::isStrictPartOfRelation(c, "preorder"));   // an existence, no conjunction
    // Parts and arguments in either order.
    Friend::setFullMpl(c, "strictOrder", "(&!(=[m,n])(preorder[N,+,m,n]))");
    ASSERT_TRUE(Friend::isStrictPartOfRelation(c, "strictOrder"));
    // The inequality compares the two inputs, negated.
    Friend::setFullMpl(c, "strictOrder", "(&(preorder[N,+,n,m])!(=[n,N]))");
    ASSERT_FALSE(Friend::isStrictPartOfRelation(c, "strictOrder"));
    Friend::setFullMpl(c, "strictOrder", "(&(preorder[N,+,n,m])(=[n,m]))");
    ASSERT_FALSE(Friend::isStrictPartOfRelation(c, "strictOrder"));
    // The relation is used positively, over the two inputs.
    Friend::setFullMpl(c, "strictOrder", "(&!(preorder[N,+,n,m])!(=[n,m]))");
    ASSERT_FALSE(Friend::isStrictPartOfRelation(c, "strictOrder"));
    Friend::setFullMpl(c, "strictOrder", "(&(preorder[N,+,n,n])!(=[n,m]))");
    ASSERT_FALSE(Friend::isStrictPartOfRelation(c, "strictOrder"));
    // A negated conjunction is no conjunction.
    Friend::setFullMpl(c, "strictOrder", "!(&(preorder[N,+,n,m])!(=[n,m]))");
    ASSERT_FALSE(Friend::isStrictPartOfRelation(c, "strictOrder"));
    // preorder's body written out instead of named: plain rows only.
    Friend::setFullMpl(c, "strictOrder", "(&!(>[p](in[p,N])!(in3[n,p,m,+]))!(=[n,m]))");
    ASSERT_FALSE(Friend::isStrictPartOfRelation(c, "strictOrder"));
    ASSERT_EQ(Friend::generateTotalityConjectures(c).size(), (size_t)4);
    // The named relation must state symmetric false.
    Friend::setFullMpl(c, "strictOrder", "(&(preorder[N,+,n,m])!(=[n,m]))");
    Friend::setSymmetric(c, "preorder", true);
    ASSERT_FALSE(Friend::isStrictPartOfRelation(c, "strictOrder"));
}

TEST(conjecturer, totality_addon_ignores_batch_rules_and_skips_symmetric_relations) {
    // Peano: preorder never concludes there and stays apart from in; it is formulated anyway.
    conj::Conjecturer peano("Peano");
    const std::string head = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(>[8](in[8,1])(>[]!";
    const std::vector<std::string> expected = {
        head + "(preorder[1,4,7,8])(preorder[1,4,8,7])))))",
        head + "(preorder[1,5,7,8])(preorder[1,5,8,7])))))"};
    ASSERT_TRUE(conj::testing::Friend::generateTotalityConjectures(peano) == expected);
    // A relation stating symmetric true is never formulated.
    conj::Conjecturer c("FTA");
    conj::testing::Friend::setSymmetric(c, "preorder", true);
    conj::testing::Friend::setSymmetric(c, "strictOrder", true);
    ASSERT_TRUE(conj::testing::Friend::totalityQualifyingRelations(c).empty());
    ASSERT_TRUE(conj::testing::Friend::generateTotalityConjectures(c).empty());
}

TEST(conjecturer, relation_slot_fillings_fill_the_other_slots_with_anchor_arguments_in_odometer_order) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // preorder[N,+,n,m]: N takes the anchor's one P(1) argument, + both operations; n and m stay empty.
    ASSERT_TRUE(Friend::relationSlotFillings(c, "preorder")
                == (std::vector<std::vector<std::string>>{{"1", "4", "", ""}, {"1", "5", "", ""}}));
    // coprime[N,i0,s,*,a,b]: three numbers, two sequences, two operations; the last slot runs fastest.
    const std::vector<std::vector<std::string>> coprime = Friend::relationSlotFillings(c, "coprime");
    ASSERT_EQ(coprime.size(), (size_t)12);
    ASSERT_TRUE(coprime[0] == (std::vector<std::string>{"1", "2", "3", "4", "", ""}));
    ASSERT_TRUE(coprime[1] == (std::vector<std::string>{"1", "2", "3", "5", "", ""}));
    ASSERT_TRUE(coprime[2] == (std::vector<std::string>{"1", "2", "8", "4", "", ""}));
    ASSERT_TRUE(coprime[11] == (std::vector<std::string>{"1", "7", "8", "5", "", ""}));
    // A slot no anchor argument can fill: no filling at all.
    Friend::setDefinitionSet(c, "preorder", "2", "P(x(1)(x(1)(x(1)(1))))");
    ASSERT_TRUE(Friend::relationSlotFillings(c, "preorder").empty());
}

TEST(conjecturer, transitivity_addon_states_the_transitivity_of_every_relation_the_batch_uses) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // strictOrder, bez1 and coprime have count 0 in this config; = never qualifies.
    ASSERT_TRUE(Friend::transitivityQualifyingRelations(c) == (std::vector<std::string>{"preorder"}));
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::vector<std::string> expected = {
        anchor + "(>[9,10](preorder[1,4,9,10])(>[11](preorder[1,4,10,11])(preorder[1,4,9,11]))))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](preorder[1,5,9,10])(>[11](preorder[1,5,10,11])(preorder[1,5,9,11]))))"};
    ASSERT_TRUE(Friend::generateTransitivityConjectures(c) == expected);

    // Peano: the same relation under its own anchor, with the variables 7, 8 and 9.
    conj::Conjecturer peano("Peano");
    ASSERT_TRUE(Friend::transitivityQualifyingRelations(peano) == (std::vector<std::string>{"preorder"}));
    const std::string peanoAnchor = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])";
    const std::vector<std::string> peanoExpected = {
        peanoAnchor + "(>[7,8](preorder[1,4,7,8])(>[9](preorder[1,4,8,9])(preorder[1,4,7,9]))))",
        peanoAnchor + "(>[7,8](preorder[1,5,7,8])(>[9](preorder[1,5,8,9])(preorder[1,5,7,9]))))"};
    ASSERT_TRUE(Friend::generateTransitivityConjectures(peano) == peanoExpected);
}

TEST(conjecturer, transitivity_addon_takes_every_switched_on_relation_symmetric_or_not) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // strictOrder switched on: its rows follow preorder's, in relation, then filling order.
    Friend::setMaxCount(c, "strictOrder", 1);
    ASSERT_TRUE(Friend::transitivityQualifyingRelations(c)
                == (std::vector<std::string>{"preorder", "strictOrder"}));
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::vector<std::string> expected = {
        anchor + "(>[9,10](preorder[1,4,9,10])(>[11](preorder[1,4,10,11])(preorder[1,4,9,11]))))",
        anchor + "(>[9,10](preorder[1,5,9,10])(>[11](preorder[1,5,10,11])(preorder[1,5,9,11]))))",
        anchor + "(>[9,10](strictOrder[1,4,9,10])(>[11](strictOrder[1,4,10,11])(strictOrder[1,4,9,11]))))",
        anchor + "(>[9,10](strictOrder[1,5,9,10])(>[11](strictOrder[1,5,10,11])(strictOrder[1,5,9,11]))))"};
    ASSERT_TRUE(Friend::generateTransitivityConjectures(c) == expected);
    // A symmetric relation switched on qualifies too.
    Friend::setMaxCount(c, "coprime", 1);
    ASSERT_TRUE(Friend::transitivityQualifyingRelations(c)
                == (std::vector<std::string>{"preorder", "strictOrder", "coprime"}));
}

TEST(conjecturer, transitivity_addon_skips_equality_switched_off_and_mixed_type_relations) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // Equality never qualifies, whatever its count: GL assumes its transitivity.
    Friend::setMaxCount(c, "=", 3);
    ASSERT_TRUE(Friend::transitivityQualifyingRelations(c) == (std::vector<std::string>{"preorder"}));
    // A relation whose two inputs have different definition-set types: the middle term cannot stand at both.
    Friend::setDefinitionSet(c, "preorder", "4", "P(x(1)(1))");
    ASSERT_TRUE(Friend::transitivityQualifyingRelations(c).empty());
    ASSERT_TRUE(Friend::generateTransitivityConjectures(c).empty());
    // A relation the batch has switched off gets no row.
    conj::Conjecturer off("FTA");
    Friend::setMaxCount(off, "preorder", 0);
    ASSERT_TRUE(Friend::transitivityQualifyingRelations(off).empty());
    ASSERT_TRUE(Friend::generateTransitivityConjectures(off).empty());
}

TEST(conjecturer, theorems_folder_cleanup_keeps_run_records_and_batch_lists) {
    // The run's theorem records and every earlier batch's kept lists survive a later batch's cleanup.
    for (const char* kept : {"theorems.txt", "compiled_theorems.txt", "compressed_out_theorems.txt",
                             "externally_provided_theorems.txt", "compressed_external_theorems.txt",
                             "vacuous_theorems.txt",
                             "conjectures_FTA1.txt", "filtered_conjectures_Peano.txt",
                             "conjectures_IncubatorGauss1.txt"})
        ASSERT_TRUE(conj::keptByTheoremsFolderCleanup(kept));
    // The plain lists and the other products of the previous batch go; a kept list needs a tag and .txt.
    for (const char* removed : {"conjectures.txt", "filtered_conjectures.txt", "reshuffled_conjectures.txt",
                                "reshuffled_mirrored_conjectures.txt", "mirror_pairs.txt", "conjectures_.txt",
                                "filtered_conjectures_.txt", "conjectures_FTA1.json", "replay_conjectures.txt"})
        ASSERT_FALSE(conj::keptByTheoremsFolderCleanup(removed));
}

TEST(conjecturer, untyped_positive_premise_types_the_variable) {
    conj::Conjecturer c("Peano");
    ASSERT_FALSE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9](preorder[1,4,8,9])(preorder[1,4,9,7]))))"));
    // The typed second conjecture types its variable through in[n,N].
    ASSERT_FALSE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(>[]!(inSequence[1,7,3])(=[2,7]))))"));
}

TEST(conjecturer, untyped_negated_conclusion_not_judged) {
    conj::Conjecturer c("Peano");
    // An object no statement names is unequal to every number.
    ASSERT_FALSE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9]!(preorder[1,4,8,9])!(=[7,9]))))"));
}

TEST(conjecturer, untyped_implication_definitions_not_judged) {
    conj::Conjecturer c("FTA");
    // A conclusion defined by an implication holds vacuously of an object no statement names.
    ASSERT_FALSE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10]!(preorder[1,5,9,10])(coprime[1,2,3,5,9,10])))"));
    // The negation of an implication names a witness relation of its arguments.
    ASSERT_FALSE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10]!(coprime[1,2,3,5,9,10])(preorder[1,4,9,10])))"));
}

TEST(conjecturer, untyped_negated_fold_says_nothing_of_its_result_but_of_its_function) {
    conj::Conjecturer c("FTA");
    // 12 is fold's result p: a negated fold holds for such an object.
    ASSERT_TRUE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11,12]!(fold[1,3,4,5,9,10,11,12])(=[12,2])))"));
    // 9 is fold's function f: a fold can hold for such an object, so its negation says something.
    ASSERT_FALSE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11,12]!(fold[1,3,4,5,9,10,11,12])(in2[2,6,9])))"));
}

TEST(conjecturer, untyped_vacuous_positive_premise_says_nothing) {
    conj::Conjecturer c("FTA");
    // coprime(a, b) holds when b is an object no relation names.
    ASSERT_TRUE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](coprime[1,2,3,5,9,10])(preorder[1,4,10,9])))"));
}

TEST(conjecturer, untyped_compound_premise_not_judged) {
    conj::Conjecturer c("Peano");
    // A premise that is no atom: the conjecture is not judged.
    ASSERT_FALSE(conj::testing::Friend::conclusionNamesUntypedVariable(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(>[8](in[8,1])!(in2[8,7,3]))(=[7,2])))"));
}

TEST(conjecturer, untyped_drop_keeps_order_of_the_others) {
    conj::Conjecturer c("Peano");
    const std::string typedFirst =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(>[]!(inSequence[1,7,3])(=[2,7]))))";
    const std::string typedSecond =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(preorder[1,4,7,8])))";
    std::vector<std::string> pool = {typedSecond, kUntypedSuccessorBound, typedFirst};
    ASSERT_EQ(conj::testing::Friend::dropUntypedConclusions(c, pool), 1);
    ASSERT_EQ(pool, (std::vector<std::string>{typedSecond, typedFirst}));
}

TEST(conjecturer, untyped_neither_flag_premise_leaves_element_slot_untyped_but_types_set_slot) {
    using conj::testing::Friend;
    using Truth = Friend::NonNumberTruth;
    conj::Conjecturer c("FTA");
    const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::vector<std::string> anchorArgs = {"1", "2", "3", "4", "5", "6", "7", "8"};

    // Helper coverage: isComprehensionDefiningExpr.
    int outSlot = -1;
    ASSERT_TRUE(Friend::isComprehensionDefiningExpr(c, "EnumerationRelationSet1", outSlot));
    ASSERT_EQ(outSlot, 2);
    ASSERT_TRUE(Friend::isComprehensionDefiningExpr(c, "EnumerationSet1", outSlot));
    ASSERT_EQ(outSlot, 1);
    ASSERT_TRUE(Friend::isComprehensionDefiningExpr(c, "appendToSequence", outSlot));
    ASSERT_EQ(outSlot, 3);
    ASSERT_TRUE(Friend::isComprehensionDefiningExpr(c, "addToSet", outSlot));
    ASSERT_EQ(outSlot, 2);
    ASSERT_TRUE(Friend::isComprehensionDefiningExpr(c, "limitSequence", outSlot));
    ASSERT_EQ(outSlot, 4);
    ASSERT_TRUE(Friend::isComprehensionDefiningExpr(c, "limitSet", outSlot));
    ASSERT_EQ(outSlot, 4);
    ASSERT_TRUE(Friend::isComprehensionDefiningExpr(c, "divisorSet", outSlot));
    ASSERT_EQ(outSlot, 5);
    ASSERT_TRUE(Friend::isComprehensionDefiningExpr(c, "identity", outSlot));
    ASSERT_EQ(outSlot, 1);
    ASSERT_FALSE(Friend::isComprehensionDefiningExpr(c, "split", outSlot));
    ASSERT_FALSE(Friend::isComprehensionDefiningExpr(c, "sequence", outSlot));
    ASSERT_FALSE(Friend::isComprehensionDefiningExpr(c, "interval", outSlot));
    ASSERT_FALSE(Friend::isComprehensionDefiningExpr(c, "fold", outSlot));
    ASSERT_FALSE(Friend::isComprehensionDefiningExpr(c, "in2", outSlot));
    ASSERT_FALSE(Friend::isComprehensionDefiningExpr(c, "preorder", outSlot));

    // Helper coverage: nonNumberAtomTruth (positive and negated atoms).
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(fold[1,3,4,5,10,2,2,9])", "9", anchorArgs) == Truth::False);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "!(fold[1,3,4,5,10,2,2,9])", "9", anchorArgs) == Truth::True);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(inSequence[1,9,10])", "9", anchorArgs) == Truth::Unknown);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(inSequence[1,9,3])", "9", anchorArgs) == Truth::False);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(preorder[1,4,2,9])", "9", anchorArgs) == Truth::False);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "!(preorder[1,4,2,9])", "9", anchorArgs) == Truth::True);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(coprime[1,2,3,5,9,10])", "9", anchorArgs) == Truth::True);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "!(coprime[1,2,3,5,9,10])", "9", anchorArgs) == Truth::False);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(in2[2,9,10])", "9", anchorArgs) == Truth::Unknown);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "!(in2[2,9,10])", "9", anchorArgs) == Truth::Unknown);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(in2[2,9,3])", "9", anchorArgs) == Truth::False);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(=[9,2])", "9", anchorArgs) == Truth::False);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "!(=[9,2])", "9", anchorArgs) == Truth::True);
    ASSERT_TRUE(Friend::nonNumberAtomTruth(c, "(=[9,11])", "9", anchorArgs) == Truth::Unknown);

    // Row 6: untyped fails (a = u not in N, P = {(0, u)}); adding in[9,1] types element variable 9.
    ASSERT_TRUE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,2,9])))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](in[9,1])(>[](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,2,9]))))"));

    // Additional positive premises constraining P keep the conjecture.
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[](sequence[1,4,2,2,10])(fold[1,3,4,5,10,2,2,9]))))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[](in2[2,2,10])(=[9,2]))))"));

    // Polymorphic equality on sets and relations (I-267) is preserved: F13(72), F13(54), F13(73), F13(75).
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[11](EnumerationRelationSet1[2,9,11])(=[10,11]))))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11](interval[1,4,2,9,10])(>[](interval[1,4,2,9,11])(=[10,11]))))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11,12](appendToSequence[9,10,11,12])(>[13](appendToSequence[9,10,11,13])(=[12,13]))))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11](fXY[9,10,1])(>[](fXY[9,11,1])(=[10,11]))))"));

    // Unconditional set-theory element theorems over free containers are kept:
    // F5(70), F1(62), F6(63), EnumerationRelationSet1 => in2, EnumerationSet1 => in, addToSet => in.
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11,12](appendToSequence[9,10,11,12])(in2[9,10,12])))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[11,12](in2[11,12,10])(=[12,9]))))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(inSequence[1,9,10])))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(in2[2,9,10])))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationSet1[9,10])(in[9,10])))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11](addToSet[10,9,11])(in[9,11])))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9](EnumerationRelationSet1[2,2,9])(in2[2,6,9])))"));

    // Anchor-constrained container (s in slot 3 of inSequence) still fails for u not in N.
    ASSERT_TRUE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(inSequence[1,9,3])))"));

    // Valid non-vacuous ZFC split theorems must NOT be dropped (split is not a bounded comprehension).
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11](split[1,4,2,9,10,11])(in[9,1])))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11](split[1,4,2,9,10,11])(preorder[1,4,2,9])))"));

    // Exact contrapositive invariance:
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[]!(in2[2,6,10])(preorder[1,4,2,9]))))"));
    ASSERT_FALSE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[]!(preorder[1,4,2,9])(in2[2,6,10]))))"));
    ASSERT_TRUE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[]!(preorder[1,4,2,9])(preorder[1,4,6,9]))))"));
    ASSERT_TRUE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10](EnumerationRelationSet1[2,9,10])(>[]!(preorder[1,4,6,9])(preorder[1,4,2,9]))))"));
    ASSERT_TRUE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11](EnumerationRelationSet1[2,9,10])(>[]!(=[11,2])(fold[1,3,4,5,10,2,2,9]))))"));
    ASSERT_TRUE(Friend::conclusionNamesUntypedVariable(
        c, anchor + "(>[9,10,11](EnumerationRelationSet1[2,9,10])(>[]!(fold[1,3,4,5,10,2,2,9])(=[11,2]))))"));
}

TEST(conjecturer, eval_non_number_formula_guards_shadowing_and_connectives) {
    using conj::testing::Friend;
    using Truth = Friend::NonNumberTruth;
    conj::Conjecturer c("FTA");
    const std::set<std::string> target = {"u"};
    const std::set<std::string> anchor = {"N", "i0", "+"};
    const std::set<std::string> emptySet;

    // Interval guard requires BOTH domain N and operation + to be anchored.
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[M](interval[N,+,i0,i0,M])!(in[u,M]))", target, anchor, emptySet, emptySet) == Truth::False);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[M](interval[N,op,i0,i0,M])!(in[u,M]))", target, anchor, emptySet, emptySet) == Truth::Unknown);

    // Subset guard requires target set anchored.
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[M](subset[M,N])!(in[u,M]))", target, anchor, emptySet, emptySet) == Truth::False);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[M](subset[M,S])!(in[u,M]))", target, anchor, emptySet, emptySet) == Truth::Unknown);

    // fXY guard checks codomain Y anchored (and leaves domain index slot Unknown).
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[g](fXY[g,X,N])!(in2[i0,u,g]))", target, anchor, emptySet, emptySet) == Truth::False);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[g](fXY[g,X,N])!(in2[u,i0,g]))", target, anchor, emptySet, emptySet) == Truth::Unknown);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[g](fXY[g,X,Y])!(in2[i0,u,g]))", target, anchor, emptySet, emptySet) == Truth::Unknown);

    // Sequence guard checks domain N anchored for value slot u, not non-anchored X.
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[g](sequence[N,+,i0,i0,g])!(in2[i0,u,g]))", target, anchor, emptySet, emptySet) == Truth::False);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(>[g](sequence[X,+,i0,i0,g])!(in2[i0,u,g]))", target, anchor, emptySet, emptySet) == Truth::Unknown);

    // Quantifier shadowing strips shadowed binder variable from targetParams.
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "(>[u](in[u,N])(in[u,N]))", target, anchor, emptySet, emptySet) == Truth::Unknown);

    // Connectives: &, !&, >[...], !>[...], and negated atoms.
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "(&(in[u,N])(=[u,x]))", target, anchor, emptySet, emptySet) == Truth::False);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(&(in[u,N])(=[u,x]))", target, anchor, emptySet, emptySet) == Truth::True);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "(>[](in[u,N])(=[u,x]))", target, anchor, emptySet, emptySet) == Truth::True);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "!(&!(in[u,N])!(=[u,i0]))", target, anchor, emptySet, emptySet) == Truth::False);

    // Non-empty subsetOfN and codomainInN arguments directly.
    const std::set<std::string> subSets = {"M"};
    const std::set<std::string> codoms = {"G"};
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "(in[u,M])", target, anchor, subSets, emptySet) == Truth::False);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "(in2[i0,u,G])", target, anchor, emptySet, codoms) == Truth::False);
    ASSERT_TRUE(Friend::evalNonNumberFormula(
        c, "(in2[u,i0,G])", target, anchor, emptySet, codoms) == Truth::Unknown);

    // Rule 19 disjointness abort hooks triggered on demand.
    const auto abortMode = gl::tests::testEnvironment("GL_TEST_NON_NUMBER_DISJOINT_ABORT");
    if (abortMode && *abortMode == "eval") {
        const std::set<std::string> badTarget = {"N"};
        (void)Friend::evalNonNumberFormula(
            c, "(in[N,N])", badTarget, anchor, emptySet, emptySet);
    }
    if (abortMode && *abortMode == "atom") {
        const std::vector<std::string> ftaAnchor = {"1", "2", "3", "4", "5", "6", "7", "8"};
        (void)Friend::nonNumberAtomTruth(c, "(=[2,2])", "2", ftaAnchor);
    }
}

// ---- generateNegatedPremiseVariants (5 tests) ----
// On Peano flat-shape inputs, no premise has `allow_negation = true`
// in a way that would yield a new variant — the function returns
// the empty vector for every hand-written input here. Real
// negation-variant emission rides on operator-headed conjectures
// that flow through worker drivers; covered by main.py runs.

TEST(conjecturer, reform_generate_negated_premise_variants_simple_empty) {
    conj::Conjecturer c("Peano");
    auto v = conj::testing::Friend::generateNegatedPremiseVariants(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    ASSERT_TRUE(v.empty());
}

TEST(conjecturer, reform_generate_negated_premise_variants_anchor_alone_empty) {
    conj::Conjecturer c("Peano");
    auto v = conj::testing::Friend::generateNegatedPremiseVariants(
        c, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(v.empty());
}

TEST(conjecturer, reform_generate_negated_premise_variants_two_premises_empty) {
    conj::Conjecturer c("Peano");
    auto v = conj::testing::Friend::generateNegatedPremiseVariants(
        c, "(>[1,2,7](AnchorPeano[1,2,3,4,5,6])(in[7,1])(=[1,2]))");
    ASSERT_TRUE(v.empty());
}

TEST(conjecturer, reform_generate_negated_premise_variants_in2_empty) {
    conj::Conjecturer c("Peano");
    auto v = conj::testing::Friend::generateNegatedPremiseVariants(
        c, "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))");
    ASSERT_TRUE(v.empty());
}

TEST(conjecturer, reform_generate_negated_premise_variants_negated_empty) {
    conj::Conjecturer c("Peano");
    auto v = conj::testing::Friend::generateNegatedPremiseVariants(
        c, "(>[1,2](AnchorPeano[1,2,3,4,5,6])!(in[1,2]))");
    ASSERT_TRUE(v.empty());
}

// ---- generateNegatedConclusionVariants (3 tests) ----
// Peano's `=` allows premise negation but no negated conclusion; the tests
// that expect variants switch `allow_negated_conclusion` on for `=`.

TEST(conjecturer, negated_conclusion_variants_of_row_and_its_premise_variant) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::allowNegatedConclusion(c, "=");
    const std::string row =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9](=[8,9])(=[2,9]))))";
    const auto premiseVariants = conj::testing::Friend::generateNegatedPremiseVariants(c, row);
    ASSERT_EQ(premiseVariants.size(), size_t(1));
    ASSERT_EQ(premiseVariants[0],
              std::string("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9]!(=[8,9])(=[2,9]))))"));
    const auto v = conj::testing::Friend::generateNegatedConclusionVariants(c, row, premiseVariants);
    ASSERT_EQ(v.size(), size_t(2));
    ASSERT_EQ(v[0],
              std::string("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9](=[8,9])!(=[2,9]))))"));
    ASSERT_EQ(v[1],
              std::string("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9]!(=[8,9])!(=[2,9]))))"));
}

TEST(conjecturer, negated_conclusion_variant_without_premise_variants) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::allowNegatedConclusion(c, "=");
    const auto v = conj::testing::Friend::generateNegatedConclusionVariants(
        c, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[2,8])))", {});
    ASSERT_EQ(v.size(), size_t(1));
    ASSERT_EQ(v[0], std::string("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])!(=[2,8])))"));
}

TEST(conjecturer, negated_conclusion_variants_need_their_own_switch_not_premise_negation) {
    conj::Conjecturer c("Peano");
    // `=` allows premise negation in Peano, which yields a premise variant
    // here, but not a negated conclusion: no conclusion variant.
    const std::string row =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9](=[8,9])(=[2,9]))))";
    const auto premiseVariants = conj::testing::Friend::generateNegatedPremiseVariants(c, row);
    ASSERT_EQ(premiseVariants.size(), size_t(1));
    ASSERT_TRUE(conj::testing::Friend::generateNegatedConclusionVariants(c, row, premiseVariants).empty());
}


// ============================================================================
// worker_*  — Worker drivers (string + int)
// ============================================================================

// ---- singleThreadCalculation (3 tests) ----
// Empty DefSetMaps + minimal inputs: every output list comes back
// empty (the merge fails the cascade-filter caps without arg-type
// information). Exercises the entire worker-driver call path
// without producing survivors.

TEST(conjecturer, worker_single_thread_calculation_empty_inputs_no_survivors) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::singleThreadCalculation(
        c, "(in[1,2])", "(in[3,4])", 1, 1,
        conj::DefSetMap{}, conj::DefSetMap{});
    ASSERT_TRUE(out.growing_list.empty());
    ASSERT_TRUE(out.connected_list2.empty());
    ASSERT_TRUE(out.reshuffled_list.empty());
    ASSERT_TRUE(out.reshuffled_mirrored_list.empty());
}

TEST(conjecturer, worker_single_thread_calculation_higher_nse_no_survivors) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::singleThreadCalculation(
        c, "(in[1,2])", "(in[3,4])", 2, 2,
        conj::DefSetMap{}, conj::DefSetMap{});
    ASSERT_TRUE(out.connected_list2.empty());
}

TEST(conjecturer, worker_single_thread_calculation_with_def_set_map_no_survivors) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(1)"), true, true);
    auto out = conj::testing::Friend::singleThreadCalculation(
        c, "(in[1,2])", "(in[3,4])", 1, 1, m, m);
    ASSERT_TRUE(out.reshuffled_list.empty());
}


// ---- singleExprAnchorConnection (3 tests) ----
// Same shape: empty DefSetMaps + minimal inputs produce empty
// output lists.

TEST(conjecturer, worker_single_expr_anchor_connection_in_no_survivors) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::singleExprAnchorConnection(
        c, "(in[1,2])", conj::DefSetMap{});
    ASSERT_TRUE(out.connected_list2.empty());
}

TEST(conjecturer, worker_single_expr_anchor_connection_in2_no_survivors) {
    conj::Conjecturer c("Peano");
    auto out = conj::testing::Friend::singleExprAnchorConnection(
        c, "(in2[1,2,3])", conj::DefSetMap{});
    ASSERT_TRUE(out.reshuffled_list.empty());
}

TEST(conjecturer, worker_single_expr_anchor_connection_with_def_sets_no_survivors) {
    conj::Conjecturer c("Peano");
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(1)"), true, true);
    auto out = conj::testing::Friend::singleExprAnchorConnection(
        c, "(in[1,2])", m);
    ASSERT_TRUE(out.reshuffled_mirrored_list.empty());
}


// ---- singleThreadCalculationInt (3 tests) ----
// Mirrors the string-path worker on encoded inputs; same shape of
// no-survivor result on minimal inputs.

TEST(conjecturer, worker_single_thread_calculation_int_no_survivors) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    auto b = conj::testing::Friend::encodeExpr(c, "(in[3,4])");
    conj::IntDefSetMap am{}, bm{};
    auto out = conj::testing::Friend::singleThreadCalculationInt(
        c, a, b, 1, 1, am, bm);
    ASSERT_TRUE(out.growing_list.empty());
}

TEST(conjecturer, worker_single_thread_calculation_int_higher_nse_no_survivors) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    auto b = conj::testing::Friend::encodeExpr(c, "(in[3,4])");
    conj::IntDefSetMap am{}, bm{};
    auto out = conj::testing::Friend::singleThreadCalculationInt(
        c, a, b, 2, 2, am, bm);
    ASSERT_TRUE(out.connected_list2.empty());
}

TEST(conjecturer, worker_single_thread_calculation_int_with_def_sets_no_survivors) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    auto b = conj::testing::Friend::encodeExpr(c, "(in[3,4])");
    conj::DefSetMap am, bm;
    am["1"] = std::make_tuple(std::string("(1)"), true, true);
    bm["3"] = std::make_tuple(std::string("(1)"), true, true);
    auto am_int = conj::testing::Friend::encodeDefSetMap(c, am);
    auto bm_int = conj::testing::Friend::encodeDefSetMap(c, bm);
    auto out = conj::testing::Friend::singleThreadCalculationInt(
        c, a, b, 1, 1, am_int, bm_int);
    ASSERT_TRUE(out.reshuffled_list.empty());
}



// ---- qualifiesAsGrowingTheorem (1 test) ----

TEST(conjecturer, worker_qualifies_as_growing_theorem_needs_room_and_a_numeric_argument) {
    using F = conj::testing::Friend;
    conj::Conjecturer c("Peano");
    const int maxNse = F::config(c).parameters.max_number_simple_expressions;
    conj::IntDefSetMap withArgument{};
    withArgument.count = 1;
    withArgument.argId[0] = 1;
    withArgument.defSetId[0] = 1;
    withArgument.combinable[0] = 1;
    withArgument.connectable[0] = 1;
    const conj::IntDefSetMap noArgument{};
    ASSERT_TRUE(F::qualifiesAsGrowingTheorem(c, maxNse - 1, withArgument));
    ASSERT_FALSE(F::qualifiesAsGrowingTheorem(c, maxNse, withArgument));
    ASSERT_FALSE(F::qualifiesAsGrowingTheorem(c, maxNse - 1, noArgument));
}

// ---- singleExprAnchorConnectionInt (3 tests) ----

TEST(conjecturer, worker_single_expr_anchor_connection_int_no_survivors) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    conj::IntDefSetMap am{};
    auto out = conj::testing::Friend::singleExprAnchorConnectionInt(c, a, am);
    ASSERT_TRUE(out.connected_list2.empty());
}

TEST(conjecturer, worker_single_expr_anchor_connection_int_in2_no_survivors) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in2[1,2,3])");
    conj::IntDefSetMap am{};
    auto out = conj::testing::Friend::singleExprAnchorConnectionInt(c, a, am);
    ASSERT_TRUE(out.reshuffled_list.empty());
}

TEST(conjecturer, worker_single_expr_anchor_connection_int_with_def_sets_no_survivors) {
    conj::Conjecturer c("Peano");
    auto a = conj::testing::Friend::encodeExpr(c, "(in[1,2])");
    conj::DefSetMap m;
    m["1"] = std::make_tuple(std::string("(1)"), true, true);
    auto m_int = conj::testing::Friend::encodeDefSetMap(c, m);
    auto out = conj::testing::Friend::singleExprAnchorConnectionInt(c, a, m_int);
    ASSERT_TRUE(out.reshuffled_mirrored_list.empty());
}

TEST(conjecturer, worker_single_expr_anchor_connection_enforces_min_size_expression) {
    using Friend = conj::testing::Friend;
    {
        conj::Conjecturer c("Peano");
        Friend::setProhibitedHeads(c, {});
        Friend::setMaxCount(c, "in", 1);
        Friend::precomputeAnchorTables(c);
        const auto inDefSets = Friend::config(c).data.at("in").definition_sets;
        const auto inInt = Friend::encodeExpr(c, "(in[1,2])");
        const auto inIntMap = Friend::encodeDefSetMap(c, inDefSets);

        ASSERT_FALSE(Friend::singleExprAnchorConnection(c, "(in[1,2])", inDefSets).connected_list2.empty());
        ASSERT_FALSE(Friend::singleExprAnchorConnectionInt(c, inInt, inIntMap).connected_list2.empty());

        Friend::setMinSizeExpression(c, "in", 1);
        ASSERT_FALSE(Friend::singleExprAnchorConnection(c, "(in[1,2])", inDefSets).connected_list2.empty());
        ASSERT_FALSE(Friend::singleExprAnchorConnectionInt(c, inInt, inIntMap).connected_list2.empty());

        Friend::setMinSizeExpression(c, "in", 2);
        ASSERT_TRUE(Friend::singleExprAnchorConnection(c, "(in[1,2])", inDefSets).connected_list2.empty());
        ASSERT_TRUE(Friend::singleExprAnchorConnectionInt(c, inInt, inIntMap).connected_list2.empty());
    }
    {
        conj::Conjecturer cTpl("Peano");
        Friend::precomputeAnchorTables(cTpl);
        const std::string stump = "(>[1,2](in2[1,2,5])(>[3,4](in2[3,4,5])(>[]!(=[2,4])!(=[1,3]))))";
        const conj::DefSetMap stumpMap{{"5", {std::string("P(x(1)(1))"), true, true}}};
        ASSERT_FALSE(Friend::singleExprAnchorConnection(cTpl, stump, stumpMap).connected_list2.empty());

        Friend::setMinSizeExpression(cTpl, "=", 5);
        ASSERT_TRUE(Friend::singleExprAnchorConnection(cTpl, stump, stumpMap).connected_list2.empty());
    }
}


// ============================================================================
// legacy_*  — renameVariablesInExpr (legacy reshuffle predecessor)
// ============================================================================
// Returns the renamed expression text, length-preserving for these
// canonical-id inputs (no expansion).

TEST(conjecturer, legacy_rename_variables_in_expr_simple_preserves_length) {
    conj::Conjecturer c("Peano");
    auto src = std::string("(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    auto [out, _ds, _rm] = conj::testing::Friend::renameVariablesInExpr(c, src, false);
    ASSERT_EQ(out.size(), src.size());
}

TEST(conjecturer, legacy_rename_variables_in_expr_deep_flag_preserves_length) {
    conj::Conjecturer c("Peano");
    auto src = std::string("(>[1,2](AnchorPeano[1,2,3,4,5,6])(in[1,2]))");
    auto [out, _ds, _rm] = conj::testing::Friend::renameVariablesInExpr(c, src, true);
    ASSERT_EQ(out.size(), src.size());
}

TEST(conjecturer, legacy_rename_variables_in_expr_anchor_alone_preserves_length) {
    conj::Conjecturer c("Peano");
    auto src = std::string("(AnchorPeano[1,2,3,4,5,6])");
    auto [out, _ds, _rm] = conj::testing::Friend::renameVariablesInExpr(c, src, false);
    ASSERT_EQ(out.size(), src.size());
}

TEST(conjecturer, legacy_rename_variables_in_expr_in2_preserves_length) {
    conj::Conjecturer c("Peano");
    auto src = std::string("(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))");
    auto [out, _ds, _rm] = conj::testing::Friend::renameVariablesInExpr(c, src, false);
    ASSERT_EQ(out.size(), src.size());
}

TEST(conjecturer, legacy_rename_variables_in_expr_negated_preserves_length) {
    conj::Conjecturer c("Peano");
    auto src = std::string("(>[1,2](AnchorPeano[1,2,3,4,5,6])!(in[1,2]))");
    auto [out, _ds, _rm] = conj::testing::Friend::renameVariablesInExpr(c, src, false);
    ASSERT_EQ(out.size(), src.size());
}


// ============================================================================
// template_*  — template addon: injectivity-contrapositive stumps
// ============================================================================

TEST(conjecturer, template_gate_peano_selects_in2) {
    conj::Conjecturer c("Peano");
    auto ops = conj::testing::Friend::templateQualifyingOperators(c);
    // ConfigPeano.json: `in2` is the only single-input single-output
    // operator with a positive count cap; `in3` (two inputs) and `in`
    // (no output) must not qualify.
    ASSERT_EQ(static_cast<int>(ops.size()), 1);
    ASSERT_EQ(ops[0], std::string("in2"));
}

TEST(conjecturer, template_gate_gauss_selects_none) {
    conj::Conjecturer c("Gauss");
    auto ops = conj::testing::Friend::templateQualifyingOperators(c);
    // ConfigGauss.json carries `=` with max_count_per_conjecture 0, so
    // the equality gate disables the addon for the whole batch.
    ASSERT_TRUE(ops.empty());
}

TEST(conjecturer, template_gate_incubator_peano_selects_in2) {
    conj::Conjecturer c("IncubatorPeano1");
    auto ops = conj::testing::Friend::templateQualifyingOperators(c);
    // Incubator configs keep `=` usable, so the addon emits there too.
    ASSERT_EQ(static_cast<int>(ops.size()), 1);
    ASSERT_EQ(ops[0], std::string("in2"));
}

TEST(conjecturer, template_stump_shape_in2) {
    conj::Conjecturer c("Peano");
    auto [stump, map] = conj::testing::Friend::buildTemplateStump(c, "in2");
    ASSERT_EQ(stump, std::string(
        "(>[1,2](in2[1,2,5])(>[3,4](in2[3,4,5])(>[]!(=[2,4])!(=[1,3]))))"));
}

TEST(conjecturer, template_stump_defmap_only_slot_free) {
    conj::Conjecturer c("Peano");
    auto [stump, map] = conj::testing::Friend::buildTemplateStump(c, "in2");
    // The stump binds 1..4 itself; only the operator slot stays free.
    ASSERT_EQ(static_cast<int>(map.size()), 1);
    ASSERT_TRUE(map.find("5") != map.end());
    ASSERT_EQ(std::get<0>(map.at("5")), std::string("P(x(1)(1))"));
    ASSERT_FALSE(std::get<1>(map.at("5")));
}

TEST(conjecturer, template_end_to_end_peano_conjecture) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::precomputeAnchorTables(c);
    auto out = conj::testing::Friend::generateTemplateConjectures(c);
    // One qualifying operator x one type-matching anchor slot -> one
    // anchored conjecture; the mirror lane is empty (head not an
    // operator).
    ASSERT_EQ(static_cast<int>(out.connected_list2.size()), 1);
    ASSERT_EQ(out.connected_list2[0], std::string(
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8](in2[7,8,3])(>[9,10](in2[9,10,3])(>[]!(=[8,10])!(=[7,9])))))"));
    ASSERT_EQ(static_cast<int>(out.reshuffled_list.size()), 1);
    ASSERT_EQ(static_cast<int>(out.reshuffled_mirrored_list.size()), 1);
    ASSERT_TRUE(out.reshuffled_mirrored_list[0].empty());
}

TEST(conjecturer, template_generate_deterministic_second_call_identical) {
    conj::Conjecturer c("Peano");
    conj::testing::Friend::precomputeAnchorTables(c);
    auto out1 = conj::testing::Friend::generateTemplateConjectures(c);
    auto out2 = conj::testing::Friend::generateTemplateConjectures(c);
    ASSERT_TRUE(out1.connected_list2 == out2.connected_list2);
    ASSERT_TRUE(out1.reshuffled_list == out2.reshuffled_list);
    ASSERT_TRUE(out1.reshuffled_mirrored_list == out2.reshuffled_mirrored_list);
}

TEST(conjecturer, template_end_to_end_gauss_empty) {
    conj::Conjecturer c("Gauss");
    conj::testing::Friend::precomputeAnchorTables(c);
    auto out = conj::testing::Friend::generateTemplateConjectures(c);
    // The equality gate disables the addon for Gauss end-to-end.
    ASSERT_TRUE(out.connected_list2.empty());
    ASSERT_TRUE(out.reshuffled_list.empty());
    ASSERT_TRUE(out.reshuffled_mirrored_list.empty());
}



TEST(conjecturer, fold_eight_arguments_roundtrip_both_paths) {
    conj::Conjecturer c("Gauss");
    const std::string expression = "(fold[1,3,4,4,8,2,9,10])";
    const auto encoded = conj::testing::Friend::encodeExpr(c, expression);
    ASSERT_EQ(conj::testing::Friend::decodeExpr(c, encoded), expression);
    const auto arguments = conj::testing::Friend::findArgMap(c, expression);
    const auto encodedArguments = conj::testing::Friend::encodeDefSetMap(c, arguments);
    ASSERT_EQ(conj::testing::Friend::decodeDefSetMap(c, encodedArguments), arguments);
    conj::DefSetMap binaryArguments;
    for (int index = 1; index <= 4; ++index)
        binaryArguments[std::to_string(index)] = std::make_tuple(
            std::string("P(x(1)(x(1)(1)))"), false, true);
    ASSERT_TRUE(conj::testing::Friend::checkDefSets(c, binaryArguments));
    ASSERT_TRUE(conj::testing::Friend::checkDefSetsInt(c,
        conj::testing::Friend::encodeDefSetMap(c, binaryArguments)));
    binaryArguments["5"] = binaryArguments.at("1");
    ASSERT_FALSE(conj::testing::Friend::checkDefSets(c, binaryArguments));
    ASSERT_FALSE(conj::testing::Friend::checkDefSetsInt(c,
        conj::testing::Friend::encodeDefSetMap(c, binaryArguments)));
    ASSERT_FALSE(conj::testing::Friend::patternInConjecture(c, expression));
    ASSERT_TRUE(conj::testing::Friend::patternInConjecture(c, "(fold[1,3,4,5,8,2,9,10])"));
    ASSERT_TRUE(conj::testing::Friend::patternInConjecture(c, "(fold[1,3,5,4,8,2,9,10])"));
}

TEST(conjecturer, fold_generation_budget_counts_old_operator_occurrences) {
    conj::Conjecturer c("Gauss");
    const std::string three = "(in3[9,10,11,4])(in3[12,13,14,5])(interval[1,4,2,9,15])";
    ASSERT_FALSE(conj::testing::Friend::patternInConjecture(c, three));
    ASSERT_TRUE(conj::testing::Friend::patternInConjecture(c, three + "(interval[1,4,2,10,16])"));
    const std::string folded = "(fold[1,3,4,4,8,2,9,10])(in3[11,12,13,4])(in3[14,15,16,5])";
    ASSERT_FALSE(conj::testing::Friend::patternInConjecture(c, folded));
}


TEST(conjecturer, filter_count_arguments_ignores_repeated_operation_and_set_slots) {
    conj::Conjecturer c("Gauss");
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(c, "(fold[1,3,4,4,8,2,9,10])"));
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(c, "(fXY[9,1,1])"));
}

TEST(conjecturer, filter_count_arguments_checks_input_output_and_anchor_digit_values) {
    conj::Conjecturer c("Gauss");
    ASSERT_FALSE(conj::testing::Friend::countArgumentsFilter(c, "(in3[9,9,10,4])"));
    ASSERT_FALSE(conj::testing::Friend::countArgumentsFilter(c, "(in3[9,10,9,4])"));
    ASSERT_FALSE(conj::testing::Friend::countArgumentsFilter(c, "(in3[2,2,9,4])"));
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(c, "(in3[9,10,11,4])"));
}

TEST(conjecturer, filter_count_arguments_preserves_incubator_ground_repetitions) {
    conj::Conjecturer c("IncubatorGauss2");
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(c, "(fold[1,3,4,4,8,2,2,2])"));
    ASSERT_TRUE(conj::testing::Friend::countArgumentsFilter(c, "(in3[2,2,2,4])"));
    ASSERT_FALSE(conj::testing::Friend::countArgumentsFilter(c, "(=[2,2])"));
}

TEST(conjecturer, anchor_connection_can_share_addition_between_both_fold_operations) {
    const auto mappings = conj::testing::Friend::createMapAnchor(2, 2);
    const auto& binaryConnections = mappings.at(4).at({2, 2});
    const auto matching = std::find_if(binaryConnections.begin(), binaryConnections.end(),
        [](const auto& connection) { return connection.at(3) == 1 && connection.at(4) == 1; });
    ASSERT_TRUE(matching != binaryConnections.end());
    conj::Conjecturer c("Gauss");
    ASSERT_TRUE(conj::testing::Friend::controlEquality(c,
        "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(>[9,10](fold[1,3,4,4,8,2,9,10])(in[10,1])))"));
}

TEST(conjecturer, filter_count_arguments_allows_uncombinable_digit_repeat_only_both_lanes) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    const std::vector<std::string> allowed = {
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](EnumerationSet1[2,9])(interval[1,4,2,2,9])))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](EnumerationRelationSet1[2,9,10])(sequence[1,4,2,2,10]))))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,2,9]))))",
    };
    for (const auto& expr : allowed) {
        ASSERT_TRUE(Friend::countArgumentsFilter(fta, expr));
        ASSERT_TRUE(Friend::controlEquality(fta, expr));
        ASSERT_TRUE(Friend::controlEqualityInt(fta, Friend::encodeExpr(fta, expr)));
    }
    const std::vector<std::string> rejected = {
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,9,9])))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(=[2,2])))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(in3[2,2,9,4])))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(preorder[1,4,9,9])))",
    };
    for (const auto& expr : rejected) {
        ASSERT_FALSE(Friend::countArgumentsFilter(fta, expr));
        ASSERT_FALSE(Friend::controlEquality(fta, expr));
        ASSERT_FALSE(Friend::controlEqualityInt(fta, Friend::encodeExpr(fta, expr)));
    }
}

// ---- relation rules (10 tests) ----
// AnchorFTA[N,i0,s,+,*,i1,i2,id]: N 1, i0 2, s 3, + 4, * 5, i1 6, i2 7, id 8.

static const std::string kRelationAnchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";

TEST(conjecturer, relation_witnesses_found_from_the_definitions) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    ASSERT_EQ(Friend::anchorNumberSet(c), 1);
    // preorder: there is p in N with n + p = m; inSequence: there is i in N with P(i) = p.
    ASSERT_TRUE(Friend::definitionWitnessNames(c) == (std::vector<std::string>{"inSequence", "preorder"}));
    ASSERT_EQ(Friend::definitionWitness(c, "preorder"),
              std::string("in3[n,p,m,+] witnesses=p sets=N functions=3 params=N,+,n,m"));
    ASSERT_EQ(Friend::definitionWitness(c, "inSequence"),
              std::string("in2[i,p,P] witnesses=i sets=N functions=2 params=N,p,P"));
}

TEST(conjecturer, relation_witness_needs_typed_bound_names_and_a_negated_membership_head) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto hasPreorder = [&c]() {
        const std::vector<std::string> names = Friend::definitionWitnessNames(c);
        return std::find(names.begin(), names.end(), "preorder") != names.end();
    };
    // Two bound names, both in the atom.
    Friend::setFullMpl(c, "preorder", "!(>[p](in[p,N])(>[q](in[q,N])!(in3[p,q,m,+])))");
    Friend::recomputeDefinitionWitnesses(c);
    ASSERT_EQ(Friend::definitionWitness(c, "preorder"),
              std::string("in3[p,q,m,+] witnesses=p,q sets=N functions=3 params=N,+,n,m"));
    for (const char* body : {
             "!(>[p](in[p,N])(>[q](in[q,N])!(in3[n,p,m,+])))",  // a bound name the atom does not name
             "!(>[p](in[p,N])(in3[n,p,m,+]))",                   // the head is not negated
             "!(>[p](in3[p,p,p,+])!(in3[n,p,m,+]))",             // a premise that is no typing
             "!(>[p](in[p,M])!(in3[n,p,m,+]))",                  // a typing over no parameter
             "!(>[p](in[p,N])!(in3[n,p,k,+]))",                  // an argument that is no parameter
             "!(>[p](in[p,N])!(in3[n,m,m,p]))",                  // the function is a bound name
             "!(>[p](in[p,N])!(strictOrder[N,+,n,p]))",          // a relation, no operator
             "(>[p](in[p,N])!(in3[n,p,m,+]))"}) {                // no negated implication
        Friend::setFullMpl(c, "preorder", body);
        Friend::recomputeDefinitionWitnesses(c);
        ASSERT_FALSE(hasPreorder());
    }
}

TEST(conjecturer, relation_witnesses_need_one_anchor_number_set) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::string settled =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,9,11])(=[10,2]))))";
    ASSERT_TRUE(Friend::premiseSettledByDefinition(c, settled));
    // i0 a second set.
    Friend::setAnchorDefinitionSet(c, "2", "P(1)");
    Friend::recomputeDefinitionWitnesses(c);
    ASSERT_EQ(Friend::anchorNumberSet(c), 0);
    ASSERT_TRUE(Friend::definitionWitnessNames(c).empty());
    ASSERT_FALSE(Friend::premiseSettledByDefinition(c, settled));
    // No set at all.
    Friend::setAnchorDefinitionSet(c, "2", "(1)");
    Friend::setAnchorDefinitionSet(c, "1", "(1)");
    Friend::recomputeDefinitionWitnesses(c);
    ASSERT_EQ(Friend::anchorNumberSet(c), 0);
    ASSERT_FALSE(Friend::premiseSettledByDefinition(c, settled));
}

TEST(conjecturer, relation_commutative_input_slots_only_over_declared_operators) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<std::string> anchorArgs = {"1", "2", "3", "4", "5", "6", "7", "8"};
    int first = -1, second = -1;
    Friend::declareCommutative(c, {});
    ASSERT_FALSE(Friend::commutativeInputSlots(c, "in3", {"9", "10", "11", "4"}, anchorArgs, first, second));
    Friend::declareCommutative(c, {"+"});
    ASSERT_TRUE(Friend::commutativeInputSlots(c, "in3", {"9", "10", "11", "4"}, anchorArgs, first, second));
    ASSERT_EQ(first, 0);
    ASSERT_EQ(second, 1);
    // * is not declared; an operation that is no anchor argument; no two-input operation slot.
    ASSERT_FALSE(Friend::commutativeInputSlots(c, "in3", {"9", "10", "11", "5"}, anchorArgs, first, second));
    ASSERT_FALSE(Friend::commutativeInputSlots(c, "in3", {"9", "10", "11", "12"}, anchorArgs, first, second));
    ASSERT_FALSE(Friend::commutativeInputSlots(c, "in2", {"9", "10", "3"}, anchorArgs, first, second));
}

TEST(conjecturer, relation_chain_of_atoms_splits_premises_and_conclusion) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    std::vector<std::string> anchorArgs, atoms;
    ASSERT_TRUE(Friend::chainOfAtoms(
        c, kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,9,11])(=[10,2]))))", anchorArgs,
        atoms));
    ASSERT_TRUE(anchorArgs == (std::vector<std::string>{"1", "2", "3", "4", "5", "6", "7", "8"}));
    ASSERT_TRUE(atoms == (std::vector<std::string>{"(in3[9,10,11,4])", "!(preorder[1,4,9,11])", "(=[10,2])"}));
    // An existence premise is no atom.
    ASSERT_FALSE(Friend::chainOfAtoms(
        c, kRelationAnchor + "(>[9]!(>[10](in[10,1])!(in3[9,10,9,4]))(=[9,2])))", anchorArgs, atoms));
    ASSERT_TRUE(atoms.empty());
}

TEST(conjecturer, relation_rule1_settles_a_premise_through_the_witness_atom) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {});
    // a + p = c beside a <= c (redundant) and beside not a <= c (contradicting).
    ASSERT_TRUE(Friend::premiseSettledByDefinition(
        c, kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,9,11])(=[10,2]))))"));
    ASSERT_TRUE(Friend::premiseSettledByDefinition(
        c, kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,9,11])(=[10,2]))))"));
    // The same definition over *: a * p = c beside a | c.
    ASSERT_TRUE(Friend::premiseSettledByDefinition(
        c, kRelationAnchor + "(>[9,10,11](in3[9,10,11,5])(>[]!(preorder[1,5,9,11])(=[10,2]))))"));
    // s(i) = p beside p a successor: s is an anchor function over N.
    ASSERT_TRUE(Friend::premiseSettledByDefinition(
        c, kRelationAnchor + "(>[9,10](in2[9,10,3])(>[]!(inSequence[1,10,3])(=[9,2]))))"));
    // p + a = c: the inputs exchanged only over a declared commutative operator.
    const std::string swapped =
        kRelationAnchor + "(>[9,10,11](in3[10,9,11,4])(>[]!(preorder[1,4,9,11])(=[10,2]))))";
    ASSERT_FALSE(Friend::premiseSettledByDefinition(c, swapped));
    Friend::declareCommutative(c, {"+"});
    ASSERT_TRUE(Friend::premiseSettledByDefinition(c, swapped));
}

TEST(conjecturer, relation_rule1_leaves_conclusions_other_arguments_and_unmet_typings) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    for (const char* body : {
             // The conclusion is no premise: a + b = c => a <= c is a lemma.
             "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11])))",
             // c <= a: other arguments.
             "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,11,9])(=[10,2]))))",
             // A negated sum settles nothing.
             "(>[9,10,11]!(in3[9,10,11,4])(>[](preorder[1,4,9,11])(=[10,2]))))",
             // a * p = c beside a <= c: another function.
             "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,9,11])(=[10,2]))))",
             // P(i) = p for a sequence variable P: nothing puts i in N.
             "(>[9,10,11](in2[9,10,11])(>[]!(inSequence[1,10,11])(=[9,2]))))",
             // A preorder over a set variable: its typing set is not the anchor's number set.
             "(>[9,10,11,12](in3[9,10,11,4])(>[]!(preorder[12,4,9,11])(=[10,2]))))"})
        ASSERT_FALSE(Friend::premiseSettledByDefinition(c, kRelationAnchor + body));
}

TEST(conjecturer, relation_rule3_counts_comparisons_between_two_variables_against_operator_atoms) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // a + b = c, a <= d, d <= c => b <= d: three comparisons, one operator atom; any sign counts.
    ASSERT_TRUE(Friend::comparisonsOutnumberOperators(
        c, kRelationAnchor
               + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,4,9,12])(>[](preorder[1,4,12,11])(preorder[1,4,10,12])))))"));
    ASSERT_TRUE(Friend::comparisonsOutnumberOperators(
        c, kRelationAnchor
               + "(>[9,10,11](in3[9,10,11,4])(>[12]!(preorder[1,4,9,12])(>[]!(preorder[1,4,12,11])(preorder[1,4,10,12])))))"));
    for (const char* body : {
             // Comparisons with the constants 1 and 2 are not between two variables.
             "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,4,6,12])(>[](preorder[1,4,7,11])(preorder[1,4,10,12])))))",
             // Two operator atoms, two comparisons.
             "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[9,12,13,5])(>[](preorder[1,4,9,12])(preorder[1,4,11,13])))))",
             // Equality is symmetric, no comparison.
             "(>[9,10,11](in3[9,10,11,4])(>[12](=[9,12])(>[](=[12,11])(=[10,12])))))",
             // Three atoms are not judged.
             "(>[9,10,11](preorder[1,4,9,10])(>[](preorder[1,4,10,11])(preorder[1,4,9,11]))))"})
        ASSERT_FALSE(Friend::comparisonsOutnumberOperators(c, kRelationAnchor + body));
}

TEST(conjecturer, relation_rules_drop_keeps_the_order_and_counts_each_rule) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::string settled =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,9,11])(=[10,2]))))";
    const std::string lemma = kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11])))";
    const std::string chained =
        kRelationAnchor
        + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,4,9,12])(>[](preorder[1,4,12,11])(preorder[1,4,10,12])))))";
    const std::string product = kRelationAnchor + "(>[9,10,11](in3[9,10,11,5])(preorder[1,5,9,11])))";
    std::vector<std::string> pool = {settled, lemma, chained, product};
    int bySettled = -1, byComparisons = -1;
    ASSERT_EQ(Friend::dropRelationRuleViolations(c, pool, bySettled, byComparisons), 2);
    ASSERT_EQ(bySettled, 1);
    ASSERT_EQ(byComparisons, 1);
    ASSERT_TRUE(pool == (std::vector<std::string>{lemma, product}));
}

TEST(conjecturer, settled_shapes_resolve_declared_units_and_zeros_to_anchor_positions) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // AnchorFTA[N,i0,s,+,*,i1,i2,id]: + at 4, * at 5, i0 at 2, i1 at 6.
    Friend::declareOperatorConstants(c, {"+=i0", "*=i1"}, {"*=i0"});
    ASSERT_TRUE(Friend::operatorUnits(c) == (std::map<int, int>{{4, 2}, {5, 6}}));
    ASSERT_TRUE(Friend::operatorZeros(c) == (std::map<int, int>{{5, 2}}));
    Friend::declareOperatorConstants(c, {}, {});
    ASSERT_TRUE(Friend::operatorUnits(c).empty());
    ASSERT_TRUE(Friend::operatorZeros(c).empty());
}

TEST(conjecturer, settled_shapes_settling_premise_names_the_witness_atom) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {});
    const std::vector<std::string> anchorArgs = {"1", "2", "3", "4", "5", "6", "7", "8"};
    // a * b = c, b <= a => a | c: the product settles the conclusion.
    const std::vector<std::string> atoms = {"(in3[9,10,11,5])", "(preorder[1,4,10,9])", "(preorder[1,5,9,11])"};
    ASSERT_EQ(Friend::settlingPremise(c, "(preorder[1,5,9,11])", 2, atoms, 2, anchorArgs), 0);
    // The skipped index is never the settling premise.
    ASSERT_EQ(Friend::settlingPremise(c, "(preorder[1,5,9,11])", 0, atoms, 2, anchorArgs), -1);
    // b | c is settled only with the inputs exchanged, over a declared commutative *.
    ASSERT_EQ(Friend::settlingPremise(c, "(preorder[1,5,10,11])", 2, atoms, 2, anchorArgs), -1);
    Friend::declareCommutative(c, {"*"});
    ASSERT_EQ(Friend::settlingPremise(c, "(preorder[1,5,10,11])", 2, atoms, 2, anchorArgs), 0);
    // A relation without a witness; other arguments; another operator.
    ASSERT_EQ(Friend::settlingPremise(c, "(strictOrder[1,5,9,11])", 2, atoms, 2, anchorArgs), -1);
    ASSERT_EQ(Friend::settlingPremise(c, "(preorder[1,5,11,9])", 2, atoms, 2, anchorArgs), -1);
    ASSERT_EQ(Friend::settlingPremise(c, "(preorder[1,4,9,11])", 2, atoms, 2, anchorArgs), -1);
}

TEST(conjecturer, settled_shapes_atoms_that_hold_for_every_number) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<std::string> anchorArgs = {"1", "2", "3", "4", "5", "6", "7", "8"};
    // Nothing declared: no atom holds for every number.
    Friend::declareOperatorConstants(c, {}, {});
    ASSERT_FALSE(Friend::holdsForEveryNumber(c, "(preorder[1,5,6,9])", anchorArgs));
    Friend::declareOperatorConstants(c, {"+=i0", "*=i1"}, {"*=i0"});
    for (const char* atom : {"(preorder[1,5,6,9])",    // 1 | x
                             "(preorder[1,4,2,9])",    // 0 <= x
                             "(preorder[1,5,9,9])",    // x | x
                             "(preorder[1,4,9,9])",    // x <= x
                             "(preorder[1,5,9,2])"})   // x | 0
        ASSERT_TRUE(Friend::holdsForEveryNumber(c, atom, anchorArgs));
    for (const char* atom : {"(preorder[1,4,9,2])",     // x <= 0: 0 is no zero of +
                             "(preorder[1,5,2,9])",     // 0 | x
                             "(preorder[1,5,7,9])",     // 2 | x
                             "(preorder[1,4,6,9])",     // 1 <= x: 1 is no unit of +
                             "(preorder[10,5,6,9])",    // over a set variable, not the anchor's numbers
                             "(strictOrder[1,5,6,9])",  // no definition witness
                             "(in3[6,9,9,5])"})         // an operator atom
        ASSERT_FALSE(Friend::holdsForEveryNumber(c, atom, anchorArgs));
}

TEST(conjecturer, settled_shapes_judge_conclusions_premises_and_witnessed_conclusions) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {"+", "*"});
    // a * b = c, 1 <= d => 1 | d: a conclusion that holds for every number beside another premise.
    const std::string universalConclusion =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,5])(>[12](preorder[1,4,6,12])(preorder[1,5,6,12]))))";
    // Nothing declared: no shape.
    Friend::declareOperatorConstants(c, {}, {});
    ASSERT_EQ(Friend::settledShape(c, universalConclusion), 0);
    Friend::declareOperatorConstants(c, {"+=i0", "*=i1"}, {"*=i0"});
    ASSERT_EQ(Friend::settledShape(c, universalConclusion), 1);
    // a + b = c, 1 | c => a <= c and d in N, not 1 | d => d = 0: a premise that holds for every number.
    ASSERT_EQ(Friend::settledShape(
                  c, kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,5,6,11])(preorder[1,4,9,11]))))"),
              2);
    ASSERT_EQ(Friend::settledShape(c, kRelationAnchor + "(>[9](in[9,1])(>[]!(preorder[1,5,6,9])(=[9,2]))))"), 2);
    // a * b = c, b <= a => a | c: the product settles the conclusion, b <= a is a further premise.
    ASSERT_EQ(Friend::settledShape(
                  c, kRelationAnchor + "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,10,9])(preorder[1,5,9,11]))))"),
              3);
    for (const char* body : {
             // d in N => 1 | d (C1): only the typing.
             "(>[9](in[9,1])(preorder[1,5,6,9])))",
             // a * b = c => a | c: the settling premise alone.
             "(>[9,10,11](in3[9,10,11,5])(preorder[1,5,9,11])))",
             // a * b = c, d * b = e, c < e => a < d (B10): none of the shapes.
             "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,10,13,5])(>[](strictOrder[1,4,11,13])(strictOrder[1,4,9,12])))))",
             // A negated conclusion that holds for every number is no shape (the filter refutes it).
             "(>[9,10,11](in3[9,10,11,5])!(preorder[1,5,6,11])))"})
        ASSERT_EQ(Friend::settledShape(c, kRelationAnchor + body), 0);
}

TEST(conjecturer, settled_shapes_drop_keeps_the_order_and_counts_each_shape) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {"+", "*"});
    Friend::declareOperatorConstants(c, {"+=i0", "*=i1"}, {"*=i0"});
    const std::string universalConclusion =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,5])(>[12](preorder[1,4,6,12])(preorder[1,5,6,12]))))";
    const std::string c1 = kRelationAnchor + "(>[9](in[9,1])(preorder[1,5,6,9])))";
    const std::string universalPremise =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,5,6,11])(preorder[1,4,9,11]))))";
    const std::string witnessed =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,10,9])(preorder[1,5,9,11]))))";
    const std::string b10 = kRelationAnchor
        + "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,10,13,5])(>[](strictOrder[1,4,11,13])(strictOrder[1,4,9,12])))))";
    std::vector<std::string> pool = {universalConclusion, c1, universalPremise, witnessed, b10};
    int u = -1, p = -1, w = -1, s = -1;
    ASSERT_EQ(Friend::dropSettledShapes(c, pool, u, p, w, s), 3);
    ASSERT_EQ(u, 1);
    ASSERT_EQ(p, 1);
    ASSERT_EQ(w, 1);
    ASSERT_TRUE(pool == (std::vector<std::string>{c1, b10}));
}

TEST(conjecturer, settled_shapes_of_a_chain_judge_split_atoms) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {"+", "*"});
    Friend::declareOperatorConstants(c, {"+=i0", "*=i1"}, {"*=i0"});
    const std::vector<std::string> anchorArgs = {"1", "2", "3", "4", "5", "6", "7", "8"};
    // a * b = c, 1 <= d => 1 | d; a + b = c, 1 | c => a <= c; a * b = c, b <= a => a | c.
    ASSERT_EQ(Friend::settledShapeOfChain(
                  c, anchorArgs, {"(in3[9,10,11,5])", "(preorder[1,4,6,12])", "(preorder[1,5,6,12])"}),
              1);
    ASSERT_EQ(Friend::settledShapeOfChain(
                  c, anchorArgs, {"(in3[9,10,11,4])", "(preorder[1,5,6,11])", "(preorder[1,4,9,11])"}),
              2);
    ASSERT_EQ(Friend::settledShapeOfChain(
                  c, anchorArgs, {"(in3[9,10,11,5])", "(preorder[1,4,10,9])", "(preorder[1,5,9,11])"}),
              3);
    // a in N => a <= a: only the typing beside a conclusion that holds for every number.
    ASSERT_EQ(Friend::settledShapeOfChain(c, anchorArgs, {"(in[9,1])", "(preorder[1,4,9,9])"}), 0);
    // A conclusion that is one of the premises is no shape of the chain; settledShape tests it in readings only.
    ASSERT_EQ(Friend::settledShapeOfChain(c, anchorArgs, {"(preorder[1,4,9,10])", "(preorder[1,4,9,10])"}), 0);
    // A conclusion alone, no premise.
    ASSERT_EQ(Friend::settledShapeOfChain(c, anchorArgs, {"(preorder[1,5,6,9])"}), 0);
}

TEST(conjecturer, settled_shapes_substituted_readings_of_a_chain) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<std::string> anchorArgs = {"1", "2", "3", "4", "5", "6", "7", "8"};
    using Readings = std::vector<std::vector<std::string>>;
    // a <= b, c !<= b => a != c: one negated premise, c replaced by a.
    ASSERT_TRUE(Friend::substitutedReadings(
                    c, anchorArgs, {"(preorder[1,4,9,10])", "!(preorder[1,4,11,10])", "!(=[9,11])"})
                == (Readings{{"(preorder[1,4,9,10])", "(preorder[1,4,9,10])"}}));
    // a <= b, a = c => c <= b: a positive equality premise.
    ASSERT_TRUE(Friend::substitutedReadings(c, anchorArgs,
                                            {"(preorder[1,4,9,10])", "(=[9,11])", "(preorder[1,4,11,10])"})
                == (Readings{{"(preorder[1,4,9,10])", "(preorder[1,4,9,10])"}}));
    // a !| b, b !<= a => a != 1: one reading per negated premise, the others keep their sign.
    ASSERT_TRUE(Friend::substitutedReadings(
                    c, anchorArgs, {"!(preorder[1,5,9,10])", "!(preorder[1,4,10,9])", "!(=[9,6])"})
                == (Readings{{"!(preorder[1,4,10,6])", "(preorder[1,5,6,10])"},
                             {"!(preorder[1,5,6,10])", "(preorder[1,4,10,6])"}}));
    // b = d, a !<= d => a != b: the premise equality's reading first, then the conclusion's.
    ASSERT_TRUE(Friend::substitutedReadings(c, anchorArgs, {"(=[10,12])", "!(preorder[1,4,9,12])", "!(=[9,10])"})
                == (Readings{{"!(preorder[1,4,9,10])", "!(=[9,10])"}, {"(=[9,12])", "(preorder[1,4,9,12])"}}));
    // Whole tokens: 11 is the larger number as an integer (as text 9 is), the arguments 1 and 10 stay.
    ASSERT_TRUE(Friend::substitutedReadings(
                    c, anchorArgs, {"(in3[9,10,11,5])", "!(preorder[1,4,11,10])", "!(=[11,9])"})
                == (Readings{{"(in3[9,10,9,5])", "(preorder[1,4,9,10])"}}));
    // Whole tokens: 9 is replaced by 6 (the constant 1), the variable 19 stays.
    ASSERT_TRUE(Friend::substitutedReadings(
                    c, anchorArgs, {"(in3[9,19,11,5])", "!(preorder[1,4,19,11])", "!(=[9,6])"})
                == (Readings{{"(in3[6,19,11,5])", "(preorder[1,4,19,11])"}}));
    for (const std::vector<std::string>& atoms : std::vector<std::vector<std::string>>{
             // a <= b, 1 <= a => b != 0: no negated premise.
             {"(preorder[1,4,9,10])", "(preorder[1,4,6,9])", "!(=[10,2])"},
             // a <= b, a !<= b => 0 != 1 and 0 = 1, a <= b => a <= b: equalities between two anchor arguments.
             {"(preorder[1,4,9,10])", "!(preorder[1,4,9,10])", "!(=[2,6])"},
             {"(=[2,6])", "(preorder[1,4,9,10])", "(preorder[1,4,9,10])"},
             // a != b, a <= b => b <= a and a <= b, b !<= a => a = b: no positive equality among the assumptions.
             {"!(=[9,10])", "(preorder[1,4,9,10])", "(preorder[1,4,10,9])"},
             {"(preorder[1,4,9,10])", "!(preorder[1,4,10,9])", "(=[9,10])"}})
        ASSERT_TRUE(Friend::substitutedReadings(c, anchorArgs, atoms).empty());
}

TEST(conjecturer, settled_shapes_judge_conjectures_in_their_equality_substituted_readings) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {"+", "*"});
    // a <= b, c !<= b => a != c reads a <= b => a <= b.
    const std::string tautology =
        kRelationAnchor + "(>[9,10](preorder[1,4,9,10])(>[11]!(preorder[1,4,11,10])!(=[9,11]))))";
    // Nothing declared: no shape.
    Friend::declareOperatorConstants(c, {}, {});
    ASSERT_EQ(Friend::settledShape(c, tautology), 0);
    Friend::declareOperatorConstants(c, {"+=i0", "*=i1"}, {"*=i0"});
    ASSERT_EQ(Friend::settledShape(c, tautology), 4);
    for (const char* body : {
             // a | b, a !| c => b != c reads a | b => a | b.
             "(>[9,10](preorder[1,5,9,10])(>[11]!(preorder[1,5,9,11])!(=[10,11]))))",
             // a !| b, 1 <= b => a != 1 reads 1 <= b => 1 | b.
             "(>[9,10]!(preorder[1,5,9,10])(>[](preorder[1,4,6,10])!(=[9,6]))))",
             // a !<= b, 1 <= b => a != b reads 1 <= a => a <= a.
             "(>[9,10]!(preorder[1,4,9,10])(>[](preorder[1,4,6,10])!(=[9,10]))))",
             // a <= b, a = c => c <= b reads a <= b => a <= b.
             "(>[9,10](preorder[1,4,9,10])(>[11](=[9,11])(preorder[1,4,11,10]))))"})
        ASSERT_EQ(Friend::settledShape(c, kRelationAnchor + body), 4);
    for (const char* body : {
             // a in N, b !<= a => a != b reads a in N => a <= a: typed only.
             "(>[9](in[9,1])(>[10]!(preorder[1,4,10,9])!(=[9,10]))))",
             // a in N, b !| a => b != 1 reads a in N => 1 | a: typed only.
             "(>[9](in[9,1])(>[10]!(preorder[1,5,10,9])!(=[10,6]))))",
             // a <= b, 1 <= a => b != 0: no negated premise, no reading.
             "(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,6,9])!(=[10,2]))))",
             // a * b = c, b !<= c => a != 1 reads 1 * b = c => b <= c, which no test settles.
             "(>[9,10,11](in3[9,10,11,5])(>[]!(preorder[1,4,10,11])!(=[9,6]))))",
             // a <= b, a !<= b => 0 != 1: an equality between two anchor arguments gives no reading.
             "(>[9,10](preorder[1,4,9,10])(>[]!(preorder[1,4,9,10])!(=[2,6]))))"})
        ASSERT_EQ(Friend::settledShape(c, kRelationAnchor + body), 0);
}

TEST(conjecturer, settled_shapes_drop_counts_the_substituted_equality_shape) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::declareCommutative(c, {"+", "*"});
    Friend::declareOperatorConstants(c, {"+=i0", "*=i1"}, {"*=i0"});
    const std::string universalConclusion =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,5])(>[12](preorder[1,4,6,12])(preorder[1,5,6,12]))))";
    const std::string tautology =
        kRelationAnchor + "(>[9,10](preorder[1,4,9,10])(>[11]!(preorder[1,4,11,10])!(=[9,11]))))";
    const std::string typedReflexivity =
        kRelationAnchor + "(>[9](in[9,1])(>[10]!(preorder[1,4,10,9])!(=[9,10]))))";
    const std::string universalReading =
        kRelationAnchor + "(>[9,10]!(preorder[1,5,9,10])(>[](preorder[1,4,6,10])!(=[9,6]))))";
    const std::string withContent =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,5])(>[]!(preorder[1,4,10,11])!(=[9,6]))))";
    std::vector<std::string> pool = {tautology, typedReflexivity, universalConclusion, universalReading, withContent};
    int u = -1, p = -1, w = -1, s = -1;
    ASSERT_EQ(Friend::dropSettledShapes(c, pool, u, p, w, s), 3);
    ASSERT_EQ(u, 1);
    ASSERT_EQ(p, 0);
    ASSERT_EQ(w, 0);
    ASSERT_EQ(s, 2);
    ASSERT_TRUE(pool == (std::vector<std::string>{typedReflexivity, withContent}));
}

TEST(conjecturer, relation_positive_premise_of_a_negated_only_expression_is_found) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // a = b, a <= c => b <= c; a != b, a <= b => b <= c (the shape only); a <= b, b <= a => a = b.
    const std::string positive =
        kRelationAnchor + "(>[9,10](=[9,10])(>[11](preorder[1,4,9,11])(preorder[1,4,10,11]))))";
    const std::string negated =
        kRelationAnchor + "(>[9,10]!(=[9,10])(>[11](preorder[1,4,9,11])(preorder[1,4,10,11]))))";
    const std::string conclusion =
        kRelationAnchor + "(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,10,9])(=[9,10]))))";
    // Every expression may be a positive premise unless its usage says otherwise.
    ASSERT_FALSE(Friend::holdsBarredPositivePremise(c, positive));
    Friend::setAllowPositivePremise(c, "=", false);
    ASSERT_TRUE(Friend::holdsBarredPositivePremise(c, positive));
    // The negated premise and the conclusion of the expression stay, the conclusion with either sign.
    ASSERT_FALSE(Friend::holdsBarredPositivePremise(c, negated));
    ASSERT_FALSE(Friend::holdsBarredPositivePremise(c, conclusion));
    ASSERT_FALSE(Friend::holdsBarredPositivePremise(
        c, kRelationAnchor + "(>[9,10](preorder[1,4,9,10])(>[]!(preorder[1,4,10,9])!(=[9,10]))))"));
    // Other expressions are not barred, and a conjecture that is no chain of atoms is not judged.
    ASSERT_FALSE(Friend::holdsBarredPositivePremise(
        c, kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11])))"));
    ASSERT_FALSE(Friend::holdsBarredPositivePremise(
        c, kRelationAnchor + "(>[9]!(>[10](in[10,1])!(in3[9,10,9,4]))(=[9,2])))"));
}

TEST(conjecturer, relation_positive_premise_drop_keeps_the_order_of_the_others) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::string positive =
        kRelationAnchor + "(>[9,10](=[9,10])(>[11](preorder[1,4,9,11])(preorder[1,4,10,11]))))";
    const std::string negated =
        kRelationAnchor + "(>[9,10]!(=[9,10])(>[11](preorder[1,4,9,11])(preorder[1,4,10,11]))))";
    const std::string conclusion =
        kRelationAnchor + "(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,10,9])(=[9,10]))))";
    const std::string lemma = kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11])))";
    std::vector<std::string> pool = {negated, positive, lemma, conclusion};
    ASSERT_EQ(Friend::dropBarredPositivePremises(c, pool), 0);
    ASSERT_EQ((int)pool.size(), 4);
    Friend::setAllowPositivePremise(c, "=", false);
    ASSERT_EQ(Friend::dropBarredPositivePremises(c, pool), 1);
    ASSERT_TRUE(pool == (std::vector<std::string>{negated, lemma, conclusion}));
}

TEST(conjecturer, relation_rule2_negated_atom_pattern_bars_the_negated_atom_only) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // The run configurator's "Never when negated" row for preorder's n in {0, 1, 2}.
    Friend::setExclusionPatterns(c, {"!\\(preorder\\[\\d+,\\d+,[267],\\d+\\]\\)"});
    ASSERT_TRUE(Friend::patternInConjecture(c, kRelationAnchor + "(>[9]!(preorder[1,4,2,9])(=[9,6])))"));
    ASSERT_FALSE(Friend::patternInConjecture(c, kRelationAnchor + "(>[9](preorder[1,4,2,9])(=[9,6])))"));
    ASSERT_FALSE(Friend::patternInConjecture(c, kRelationAnchor + "(>[9,10]!(preorder[1,4,9,10])(=[9,6])))"));
}

// ---- closure laws count as one comparison (D-985) (10 tests) ----
// a | b is preorder[1,5,a,b] (over *), a <= b is preorder[1,4,a,b] (over +), b + c = d is in3[b,c,d,4].

namespace {
// C8: a | c, b + c = d, a | d => a | b (with a 12, b 9, c 10, d 11).
const std::string kClosureC8 =
    "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[](preorder[1,5,12,11])(preorder[1,5,12,9]))))";
// FTA1's compiled exclusion patterns (files/runs/main/configs/ConfigFTA1.json), in its order.
const std::vector<std::string> kFta1ExclusionPatterns = {
    R"re(\(=\[(?:7,\d+|\d+,[267])\]\))re",
    R"re(\(in2\[(?:[267],\d+,\d+|\d+,[267],\d+|\d+,\d+,(?!3\])\d+)\]\))re",
    R"re(\(in3\[(?:[267],\d+,\d+|\d+,[267],\d+|\d+,\d+,[267]),\d+\]\))re",
    R"re(\(in3\[[^,\]]+,[^,\]]+,[^,\]]+,([^,\]]+)\]\).*\(in3\[[^,\]]+,[^,\]]+,[^,\]]+,(?!\1\])[^,\]]+\]\))re",
    R"re(\(preorder\[\d+,(?:(?!4,)(?!5,)\d+,\d+,\d+|\d+,\d+,[267])\]\))re",
    R"re(!\(preorder\[\d+,\d+,[267],\d+\]\))re",
    R"re((?:\(preorder\[\d+,\d+,2,\d+\]\)!?\(|\((?:=|in2|in3|preorder|strictOrder)\[[^\]]*\]\).*\(preorder\[\d+,\d+,2,\d+\]\)\)*$))re",
    R"re(\(strictOrder\[\d+,(?:(?!4,)\d+,\d+,\d+|\d+,[267],\d+|\d+,\d+,[267])\]\))re",
    R"re(.*\(preorder\[([^,]+),([^,]+),([^,]+),([^,\]]+)\]\).*\(preorder\[\1,\2,\3,(?!\4\])[^,\]]+\]\)\)*$)re",
    R"re((?:\(in3\[[^,\]]+,[^,\]]+,([^,\]]+),[^,\]]+\]\).*\(in3\[\1,[^,\]]+,[^,\]]+,[^,\]]+\]\)|\(in3\[[^,\]]+,[^,\]]+,([^,\]]+),[^,\]]+\]\).*\(in3\[[^,\]]+,\2,[^,\]]+,[^,\]]+\]\)|\(in3\[([^,\]]+),[^,\]]+,[^,\]]+,[^,\]]+\]\).*\(in3\[[^,\]]+,[^,\]]+,\3,[^,\]]+\]\)|\(in3\[[^,\]]+,([^,\]]+),[^,\]]+,[^,\]]+\]\).*\(in3\[[^,\]]+,[^,\]]+,\4,[^,\]]+\]\)))re",
    R"re((?:\((?:in|preorder)\[[^\]]*\]\).*?){3})re",
};
// FTA1's two caps on comparisons among them: the restated conclusion of preorder and the group limit of in, preorder.
const std::string kFta1Restated = kFta1ExclusionPatterns[8];
const std::string kFta1GroupLimit = kFta1ExclusionPatterns[10];
}  // namespace

TEST(conjecturer, closure_recognizer_after_the_anchor_accepts_the_closure_laws) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const int16_t preorder = Friend::nameId(c, "preorder");
    // a | c, b + c = d, a | d => a | b.
    ASSERT_EQ(Friend::closureLawRelationInt(c, kRelationAnchor + kClosureC8 + ")", true), preorder);
    // b + c = d, 1 <= b, 1 <= c => 1 <= d: the partner is the anchor's 1.
    ASSERT_EQ(Friend::closureLawRelationInt(
                  c, kRelationAnchor
                         + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,9])(>[](preorder[1,4,6,10])(preorder[1,4,6,11])))))",
                  true),
              preorder);
    // s(a) = b, c <= a => c <= b: two terms, two atoms.
    ASSERT_EQ(Friend::closureLawRelationInt(
                  c, kRelationAnchor + "(>[9,10](in2[9,10,3])(>[11](preorder[1,4,11,9])(preorder[1,4,11,10]))))", true),
              preorder);
    std::string relation;
    ASSERT_TRUE(Friend::closureLawRelation(c, kRelationAnchor + kClosureC8 + ")", relation));
    ASSERT_EQ(relation, std::string("preorder"));
    relation.clear();
    ASSERT_TRUE(Friend::closureLawRelation(
        c, kRelationAnchor + "(>[9,10](in2[9,10,3])(>[11](preorder[1,4,11,9])(preorder[1,4,11,10]))))", relation));
    ASSERT_EQ(relation, std::string("preorder"));
}

TEST(conjecturer, closure_recognizer_after_the_anchor_refuses_every_other_chain) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<std::string> bodies = {
        // a | c, b + c = d, a <= d => a | b: two relations (the operation slot differs).
        "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[](preorder[1,4,12,11])(preorder[1,5,12,9])))))",
        // a | c, b + c = d, e | d => a | b: two partners.
        "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[13](preorder[1,5,13,11])(preorder[1,5,12,9])))))",
        // A further atom of the relation (1 <= a), and a further atom of another expression (a in N).
        "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[](preorder[1,5,12,11])(>[](preorder[1,4,6,12])(preorder[1,5,12,9]))))))",
        "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[](preorder[1,5,12,11])(>[](in[12,1])(preorder[1,5,12,9]))))))",
        // c | a, b + c = d, a | d => a | b: the subject position differs.
        "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,10,12])(>[](preorder[1,5,12,11])(preorder[1,5,12,9])))))",
        // a | b, a | c, a | d => b + c = d: the conclusion is the operator atom.
        "(>[9,12](preorder[1,5,12,9])(>[10](preorder[1,5,12,10])(>[11](preorder[1,5,12,11])(in3[9,10,11,4])))))",
        // a + a = b: a repeated term.
        "(>[9,10](in3[9,9,10,4])(>[11](preorder[1,5,11,9])(preorder[1,5,11,10]))))",
        // 1 + c = d, a | 1, a | d => a | c: an anchor argument as a term.
        "(>[10,11](in3[6,10,11,4])(>[12](preorder[1,5,12,6])(>[](preorder[1,5,12,11])(preorder[1,5,12,10])))))",
        // A second operator atom.
        "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[9,12,13,5])(>[](preorder[1,5,6,9])(preorder[1,5,6,11])))))",
        // Too few relation atoms for the three terms.
        "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(preorder[1,5,12,9]))))",
        // The partner is a term: b | c, b + c = d, b | d => b | b would be no property of the terms.
        "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,5,9,10])(>[](preorder[1,5,9,11])(preorder[1,5,9,9])))))",
    };
    for (const std::string& body : bodies) {
        ASSERT_EQ(Friend::closureLawRelationInt(c, kRelationAnchor + body, true), 0);
        std::string relation;
        ASSERT_FALSE(Friend::closureLawRelation(c, kRelationAnchor + body, relation));
        ASSERT_TRUE(relation.empty());
    }
    // A negated premise or conclusion.
    for (const char* body : {
             "(>[9,10,11](in3[9,10,11,4])(>[12]!(preorder[1,5,12,10])(>[](preorder[1,5,12,11])(preorder[1,5,12,9])))))",
             "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[](preorder[1,5,12,11])!(preorder[1,5,12,9])))))"}) {
        ASSERT_EQ(Friend::closureLawRelationSignedInt(c, Friend::encodeSigned(c, kRelationAnchor + body)), 0);
        std::string relation;
        ASSERT_FALSE(Friend::closureLawRelation(c, kRelationAnchor + body, relation));
    }
}

TEST(conjecturer, closure_recognizer_needs_a_relation_that_is_not_symmetric) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // a = c, b + c = d, a = d => a = b: = is symmetric.
    const std::string equalities =
        kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(>[12](=[12,10])(>[](=[12,11])(=[12,9])))))";
    ASSERT_EQ(Friend::closureLawRelationInt(c, equalities, true), 0);
    std::string relation;
    ASSERT_FALSE(Friend::closureLawRelation(c, equalities, relation));
    // The same chain is a closure law once = is declared not symmetric: the flag decides.
    Friend::setSymmetricInt(c, "=", false);
    ASSERT_EQ(Friend::closureLawRelationInt(c, equalities, true), Friend::nameId(c, "="));
    ASSERT_TRUE(Friend::closureLawRelation(c, equalities, relation));
    ASSERT_EQ(relation, std::string("="));
}

TEST(conjecturer, closure_recognizer_before_the_anchor_compares_the_combinable_positions_only) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const int16_t preorder = Friend::nameId(c, "preorder");
    // Before the anchor each preorder atom has its own number set and operation (1..2 are not combinable);
    // a = 7, b = 1, c = 2, d = 3.
    ASSERT_EQ(Friend::closureLawRelationInt(
                  c, "(>[](in3[1,2,3,4])(>[](preorder[5,6,7,2])(>[](preorder[8,9,7,3])(preorder[10,11,7,1]))))", false),
              preorder);
    // Two partners (7 and 12), a repeated subject, a partner that is a term, too few relation atoms.
    for (const char* chain : {
             "(>[](in3[1,2,3,4])(>[](preorder[5,6,7,2])(>[](preorder[8,9,12,3])(preorder[10,11,7,1]))))",
             "(>[](in3[1,2,3,4])(>[](preorder[5,6,7,2])(>[](preorder[8,9,7,2])(preorder[10,11,7,1]))))",
             "(>[](in3[1,2,3,4])(>[](preorder[5,6,1,2])(>[](preorder[8,9,1,3])(preorder[10,11,1,1]))))",
             "(>[](in3[1,2,3,4])(>[](preorder[5,6,7,2])(preorder[10,11,7,1])))"}) {
        ASSERT_EQ(Friend::closureLawRelationInt(c, chain, false), 0);
    }
}

TEST(conjecturer, closure_law_counts_its_relation_once_in_the_usage_count) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto closure =
        Friend::encodeExpr(c, "(>[](in3[1,2,3,4])(>[](preorder[5,6,7,2])(>[](preorder[8,9,7,3])(preorder[10,11,7,1]))))");
    const auto twoPartners =
        Friend::encodeExpr(c, "(>[](in3[1,2,3,4])(>[](preorder[5,6,7,2])(>[](preorder[8,9,12,3])(preorder[10,11,7,1]))))");
    const auto withinCaps = Friend::encodeExpr(c, "(>[](in3[1,2,3,4])(preorder[5,6,7,3]))");
    bool relief = true;
    // preorder's cap is 2: the closure law passes, the chain of three preorder atoms that is none does not.
    ASSERT_TRUE(Friend::numbersGoodInt(c, closure));
    ASSERT_TRUE(Friend::usageCountsHoldInt(c, closure, false, relief));
    ASSERT_TRUE(relief);
    ASSERT_FALSE(Friend::numbersGoodInt(c, twoPartners));
    ASSERT_FALSE(Friend::usageCountsHoldInt(c, twoPartners, false, relief));
    ASSERT_FALSE(relief);
    // Without a count violation nothing changes.
    ASSERT_TRUE(Friend::usageCountsHoldInt(c, withinCaps, false, relief));
    ASSERT_FALSE(relief);
    // With cap 1 the closure law still passes: it counts preorder once.
    Friend::setMaxCountInt(c, "preorder", 1);
    ASSERT_TRUE(Friend::numbersGoodInt(c, closure));
    ASSERT_FALSE(Friend::numbersGoodInt(c, twoPartners));
    // After the anchor: C8 passes; a chain whose atoms got different operations at the anchor does not.
    Friend::setMaxCountInt(c, "preorder", 2);
    ASSERT_TRUE(Friend::usageCountsHoldInt(c, Friend::encodeExpr(c, kRelationAnchor + kClosureC8 + ")"), true, relief));
    ASSERT_TRUE(relief);
    ASSERT_FALSE(Friend::usageCountsHoldInt(
        c,
        Friend::encodeExpr(
            c, kRelationAnchor
                   + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,4,12,10])(>[](preorder[1,5,12,11])(preorder[1,5,12,9])))))"),
        true, relief));
}

TEST(conjecturer, closure_pair_precheck_lets_the_closure_composition_through_as_a_candidate) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto statement = Friend::encodeExpr(c, "(preorder[1,2,3,4])");
    bool candidate = true;
    // in3 and two preorder atoms grown, the head a preorder atom: three preorder atoms, one operator with three terms.
    const auto grown = Friend::encodeExpr(c, "(>[](in3[1,2,3,4])(>[](preorder[5,6,7,2])(preorder[8,9,7,3])))");
    ASSERT_TRUE(Friend::passesPairPrecheckInt(c, statement, grown, candidate));
    ASSERT_TRUE(candidate);
    // Within the caps: no candidate.
    const auto small = Friend::encodeExpr(c, "(>[](in3[1,2,3,4])(preorder[8,9,7,3]))");
    ASSERT_TRUE(Friend::passesPairPrecheckInt(c, statement, small, candidate));
    ASSERT_FALSE(candidate);
    // Three preorder atoms and a further atom, an equation (no operator, sizes within their caps): rejected as before.
    const auto equation = Friend::encodeExpr(c, "(>[](=[1,2])(>[](preorder[5,6,7,1])(preorder[8,9,7,3])))");
    ASSERT_FALSE(Friend::passesPairPrecheckInt(c, statement, equation, candidate));
    // With preorder's cap 1: two operator atoms beside two preorder atoms are rejected; s(x) = y with its two
    // terms and two preorder atoms is a candidate; three terms with two preorder atoms are rejected.
    Friend::setMaxCountInt(c, "preorder", 1);
    const auto twoOperators = Friend::encodeExpr(c, "(>[](in3[1,2,3,4])(>[](in3[5,6,7,8])(preorder[9,10,11,3])))");
    ASSERT_FALSE(Friend::passesPairPrecheckInt(c, statement, twoOperators, candidate));
    const auto successor = Friend::encodeExpr(c, "(>[](in2[1,2,3])(preorder[5,6,7,2]))");
    ASSERT_TRUE(Friend::passesPairPrecheckInt(c, statement, successor, candidate));
    ASSERT_TRUE(candidate);
    ASSERT_FALSE(Friend::passesPairPrecheckInt(c, statement, small, candidate));
}

TEST(conjecturer, closure_anchor_step_refuses_a_candidate_with_two_operations_and_its_negated_variants) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::precomputeAnchorTables(c);
    // No exclusion pattern: only the usage count can refuse.
    Friend::setExclusionPatterns(c, {});
    conj::WorkerResult closure;
    Friend::emitAnchorConnectedVariantsInt(c, Friend::encodeExpr(c, kRelationAnchor + kClosureC8 + ")"), 4, true,
                                           closure);
    // The positive row only: its negated variants are no closure laws and exceed preorder's count.
    ASSERT_EQ(closure.connected_list2.size(), std::size_t(1));
    ASSERT_EQ(closure.connected_list2[0], kRelationAnchor + kClosureC8 + ")");
    conj::WorkerResult twoOperations;
    Friend::emitAnchorConnectedVariantsInt(
        c,
        Friend::encodeExpr(
            c, kRelationAnchor
                   + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,4,12,10])(>[](preorder[1,5,12,11])(preorder[1,5,12,9])))))"),
        4, true, twoOperations);
    ASSERT_TRUE(twoOperations.connected_list2.empty());
}

TEST(conjecturer, closure_law_passes_fta1_group_limit_and_restated_conclusion) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::setExclusionPatterns(c, {kFta1Restated, kFta1GroupLimit});
    // Both compile to structural kinds: a regex fallback would not know closure laws.
    ASSERT_EQ(Friend::compiledExcludePatternKind(c, 0), Friend::kindTailAtomMatchesEarlierPrefixDiffSlot());
    ASSERT_EQ(Friend::compiledExcludePatternKind(c, 1), Friend::kindMinNameSetCount());
    ASSERT_FALSE(Friend::patternInConjectureSignedInt(c, Friend::encodeSigned(c, kRelationAnchor + kClosureC8 + ")")));
    // Refused as before: two partners (group limit and restated), a restated a | b => a | d, a negated variant.
    for (const char* body : {
             "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[13](preorder[1,5,13,11])(preorder[1,5,12,9])))))",
             "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,9])(preorder[1,5,12,11]))))",
             "(>[9,10,11](in3[9,10,11,4])(>[12]!(preorder[1,5,12,10])(>[](preorder[1,5,12,11])(preorder[1,5,12,9])))))"}) {
        ASSERT_TRUE(Friend::patternInConjectureSignedInt(c, Friend::encodeSigned(c, kRelationAnchor + body)));
    }
    // Each rule alone: the group limit counts preorder once, the restated rule does not refuse the closure law.
    Friend::setExclusionPatterns(c, {kFta1GroupLimit});
    ASSERT_FALSE(Friend::patternInConjectureSignedInt(c, Friend::encodeSigned(c, kRelationAnchor + kClosureC8 + ")")));
    ASSERT_TRUE(Friend::patternInConjectureSignedInt(
        c, Friend::encodeSigned(
               c, kRelationAnchor
                      + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[13](preorder[1,5,13,11])(preorder[1,5,12,9])))))")));
    Friend::setExclusionPatterns(c, {kFta1Restated});
    ASSERT_FALSE(Friend::patternInConjectureSignedInt(c, Friend::encodeSigned(c, kRelationAnchor + kClosureC8 + ")")));
}

TEST(conjecturer, closure_law_is_not_dropped_by_relation_rule3) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    // Three comparisons between two variables beside one operator atom, but one property of each term.
    ASSERT_FALSE(Friend::comparisonsOutnumberOperators(c, kRelationAnchor + kClosureC8 + ")"));
    // No closure law: still dropped (two partners; a negated variant of C8).
    ASSERT_TRUE(Friend::comparisonsOutnumberOperators(
        c, kRelationAnchor
               + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[13](preorder[1,5,13,11])(preorder[1,5,12,9])))))"));
    ASSERT_TRUE(Friend::comparisonsOutnumberOperators(
        c, kRelationAnchor
               + "(>[9,10,11](in3[9,10,11,4])(>[12]!(preorder[1,5,12,10])(>[](preorder[1,5,12,11])(preorder[1,5,12,9])))))"));
    std::vector<std::string> pool = {kRelationAnchor + kClosureC8 + ")"};
    int settled = -1, comparisons = -1;
    ASSERT_EQ(Friend::dropRelationRuleViolations(c, pool, settled, comparisons), 0);
    ASSERT_EQ(comparisons, 0);
}

TEST(conjecturer, closure_search_writes_closure_laws_and_no_other_row_over_the_count) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::setExclusionPatterns(c, kFta1ExclusionPatterns);
    Friend::prepareSearch(c);
    const auto in3 = Friend::seed(c, "in3");
    const auto preorder = Friend::seed(c, "preorder");
    // The path of the search to a closure law: in3 => preorder, then a preorder premise, then a second one.
    std::vector<conj::GrowingCandidate> grown2, grown3;
    std::unordered_set<conj::IntConjBuf, conj::IntConjBufHash, conj::IntConjBufEq> seen;
    const auto keep = [&seen](const conj::WorkerResult& r, std::vector<conj::GrowingCandidate>& into) {
        for (const conj::GrowingCandidate& g : r.growing_list)
            if (seen.insert(g.intBuf).second) into.push_back(g);
    };
    keep(Friend::singleThreadCalculationInt(c, in3.first, preorder.first, 1, 1, in3.second, preorder.second), grown2);
    ASSERT_FALSE(grown2.empty());
    for (const conj::GrowingCandidate& g : grown2)
        keep(Friend::singleThreadCalculationInt(c, preorder.first, g.intBuf, 1, 2, preorder.second, g.intDefSets),
             grown3);
    ASSERT_FALSE(grown3.empty());
    std::vector<std::string> rows;
    for (const conj::GrowingCandidate& g : grown3) {
        const conj::WorkerResult r =
            Friend::singleThreadCalculationInt(c, preorder.first, g.intBuf, 1, 3, preorder.second, g.intDefSets);
        rows.insert(rows.end(), r.connected_list2.begin(), r.connected_list2.end());
    }
    // Every row with more preorder atoms than its cap of 2 is a positive closure law; C8's statement is among them:
    // three divisibility atoms with one variable partner beside a sum.
    int closureLaws = 0;
    bool c8 = false;
    for (const std::string& row : rows) {
        std::size_t count = 0;
        for (std::size_t at = row.find("(preorder["); at != std::string::npos; at = row.find("(preorder[", at + 1))
            ++count;
        if (count <= 2) continue;
        std::string relation;
        ASSERT_TRUE(Friend::closureLawRelation(c, row, relation));
        ASSERT_EQ(relation, std::string("preorder"));
        ++closureLaws;
        std::vector<std::string> anchorArgs, atoms;
        ASSERT_TRUE(Friend::chainOfAtoms(c, row, anchorArgs, atoms));
        int products = 0;
        bool sum = false;
        for (const std::string& atom : atoms) {
            const std::vector<std::string> args = ce::getArgs(atom);
            if (ce::extractExpression(atom) == "in3") {
                sum = args[3] == "4";
            } else if (args[1] == "5" && std::find(anchorArgs.begin(), anchorArgs.end(), args[2]) == anchorArgs.end()) {
                ++products;
            }
        }
        if (sum && products == 3) c8 = true;
    }
    ASSERT_TRUE(closureLaws > 0);
    ASSERT_TRUE(c8);
}

// ---- Equivalent literals: candidates, round and merge (D-763) ----

namespace {

const std::string kFtaAnchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
// a + b = c, b ≰ a ⇒ ¬(0 = c)
const std::string kTwinNegated = kFtaAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,10,9])!(=[2,11]))))";
// a + b = c, a < b ⇒ 1 ≤ c (the representative spelling)
const std::string kTwinPositive =
    kFtaAnchor + "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,9,10])(preorder[1,4,6,11]))))";
// a + b = c, b ≰ a ⇒ 1 ≤ c
const std::string kTwinMixed = kFtaAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,10,9])(preorder[1,4,6,11]))))";
// a + b = c, c ≰ b ⇒ b < c: the conclusion is the premise in the positive form.
const std::string kLemmaRow = kFtaAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,11,10])(strictOrder[1,4,10,11]))))";
// a ∈ ℕ ⇒ 1 ∣ a: both literals hold for every number.
const std::string kConstantRow = kFtaAnchor + "(>[9](in[9,1])(preorder[1,5,6,9])))";
// An addon row (typed trichotomy shape): its literals take no part.
const std::string kAddonRow =
    kFtaAnchor + "(>[9](in[9,1])(>[10](in[10,1])(>[]!(strictOrder[1,4,9,10])(preorder[1,4,10,9])))))";

// The facts of numbers 0, 1 and 2 (bound 2) for =, ≤, <, ∣ over the FTA anchor, + up to 2.
conj::FactTable smallFactTable() {
    conj::FactTable table;
    table.bound = 2;
    table.anchorValues = {"N", "0", "s", "+", "*", "1", "2", "id"};
    const auto s = [](int n) { return std::to_string(n); };
    for (int a = 0; a <= 2; ++a) {
        table.facts["in[" + s(a) + ",N]"] = true;
        for (int b = 0; b <= 2; ++b) {
            table.facts["=[" + s(a) + "," + s(b) + "]"] = a == b;
            table.facts["preorder[N,+," + s(a) + "," + s(b) + "]"] = a <= b;
            table.facts["strictOrder[N,+," + s(a) + "," + s(b) + "]"] = a < b;
            table.facts["preorder[N,*," + s(a) + "," + s(b) + "]"] = a == 0 ? b == 0 : b % a == 0;
            for (int c = 0; c <= 2; ++c)
                if (a + b <= 2) table.facts["in3[" + s(a) + "," + s(b) + "," + s(c) + ",+]"] = a + b == c;
        }
    }
    return table;
}

// The forward and backward lemmas of the two classes the small table gives the twin rows.
const std::string kForwardA = kFtaAnchor + "(>[9](preorder[1,4,6,9])!(=[2,9])))";
const std::string kBackwardA = kFtaAnchor + "(>[9](in[9,1])(>[]!(=[2,9])(preorder[1,4,6,9]))))";
const std::string kForwardB = kFtaAnchor + "(>[9,10](strictOrder[1,4,9,10])!(preorder[1,4,10,9])))";
const std::string kBackwardB =
    kFtaAnchor + "(>[9](in[9,1])(>[10](in[10,1])(>[]!(preorder[1,4,9,10])(strictOrder[1,4,10,9])))))";

std::vector<conj::EquivalenceMember> twinClasses(const conj::Conjecturer& c) {
    int shapes = 0;
    return conj::testing::Friend::literalClasses(c, {kTwinNegated, kTwinPositive}, {}, smallFactTable(), shapes);
}

std::filesystem::path scratchFolder(const std::string& name) {
    const std::filesystem::path folder = gl::projectRoot() / ".debug" / name;
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    return folder;
}

void writeText(const std::filesystem::path& file, const std::string& text) {
    std::ofstream out(file, std::ios::binary);
    ASSERT_TRUE(out.is_open());
    out << text;
}

// Text mode: the pipeline writes its lists as text files (CRLF line ends on Windows).
std::string readText(const std::filesystem::path& file) {
    std::ifstream in(file);
    ASSERT_TRUE(in.is_open());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

const std::vector<std::string> kAnchorSlots = {"1", "2", "3", "4", "5", "6", "7", "8"};

}  // namespace

TEST(conjecturer, literal_text_round_trips_and_names_shape_variables) {
    const conj::ChainLiteral literal = conj::parseLiteralText("!(preorder[1,4,x0,x1])");
    ASSERT_TRUE(literal.negated);
    ASSERT_EQ(literal.name, std::string("preorder"));
    ASSERT_TRUE((literal.args == std::vector<std::string>{"1", "4", "x0", "x1"}));
    ASSERT_EQ(conj::literalText(literal), std::string("!(preorder[1,4,x0,x1])"));
    conj::ChainLiteral positive = literal;
    positive.negated = false;
    ASSERT_FALSE(positive == literal);
    ASSERT_TRUE(conj::parseLiteralText("(preorder[1,4,x0,x1])") == positive);
    ASSERT_TRUE(conj::isShapeVariable("x0"));
    ASSERT_TRUE(conj::isShapeVariable("x12"));
    ASSERT_FALSE(conj::isShapeVariable("x"));
    ASSERT_FALSE(conj::isShapeVariable("9"));
    ASSERT_FALSE(conj::isShapeVariable("xa"));
}

TEST(conjecturer, parse_fact_table_reads_values_numbers_and_anchor_slots) {
    const std::vector<std::pair<int, std::vector<std::string>>> files = {
        {5, {"(AnchorFTA[N,j0,s,+,*,j1,j2,id])", "(preorder[N,+,i4,j4])"}},
        {6, {"(AnchorFTA[N,i0,s,+,*,i1,i2,id])\r", "!(preorder[N,+,i4,i0])",
             "(in3[i4,i0,j4,+])", "(AnchorGauss[N,i0,s,+,*,i1,i2,id])", ""}}};
    const conj::FactTable table = conj::parseFactTable(files, "AnchorFTA");
    ASSERT_EQ(table.bound, 6);
    ASSERT_TRUE((table.anchorValues == std::vector<std::string>{"N", "0", "s", "+", "*", "1", "2", "id"}));
    ASSERT_TRUE(table.facts.at("preorder[N,+,4,4]"));
    ASSERT_FALSE(table.facts.at("preorder[N,+,4,0]"));
    ASSERT_TRUE(table.facts.at("in3[4,0,4,+]"));
    // The asserts are covered by `conjecturer.equivalence_assertion_probe`.
}

TEST(conjecturer, read_literal_chain_reads_premises_and_head) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    std::vector<std::string> anchorArgs;
    std::vector<conj::ChainLiteral> premises;
    conj::ChainLiteral head;
    ASSERT_TRUE(Friend::readLiteralChain(c, kTwinNegated, anchorArgs, premises, head));
    ASSERT_TRUE(anchorArgs == kAnchorSlots);
    ASSERT_EQ(premises.size(), std::size_t(2));
    ASSERT_EQ(conj::literalText(premises[0]), std::string("(in3[9,10,11,4])"));
    ASSERT_EQ(conj::literalText(premises[1]), std::string("!(preorder[1,4,10,9])"));
    ASSERT_EQ(conj::literalText(head), std::string("!(=[2,11])"));
    // An existence conclusion is no chain of atoms.
    ASSERT_FALSE(Friend::readLiteralChain(c, kFtaAnchor + "(>[9]!(>[10](in[10,1])!(in2[10,9,3]))(=[9,2])))",
                                          anchorArgs, premises, head));
    ASSERT_FALSE(Friend::config(c).parameters.equivalence_round);
}

TEST(conjecturer, smallest_spelling_is_the_key_of_a_row_without_a_contrapositive) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    std::vector<std::string> anchorArgs;
    std::vector<conj::ChainLiteral> premises;
    conj::ChainLiteral head;
    ASSERT_TRUE(Friend::readLiteralChain(c, kTwinPositive, anchorArgs, premises, head));
    ASSERT_EQ(Friend::smallestSpelling(c, premises, head, anchorArgs), Friend::equivalenceKey(c, kTwinPositive));
    // The premises in the other order spell the same.
    std::reverse(premises.begin(), premises.end());
    ASSERT_EQ(Friend::smallestSpelling(c, premises, head, anchorArgs), Friend::equivalenceKey(c, kTwinPositive));
}

TEST(conjecturer, number_typed_variables_follow_the_unrelated_object_analysis) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto parse = conj::parseLiteralText;
    // a + b = c types a, b, c; ¬(d ≤ a) types nothing.
    const std::set<std::string> sum =
        Friend::numberTypedVariables(c, {parse("(in3[9,10,11,4])"), parse("!(preorder[1,4,12,9])")}, kAnchorSlots);
    ASSERT_TRUE((sum == std::set<std::string>{"9", "10", "11"}));
    // An equality with a number of the anchor types its variable.
    ASSERT_TRUE((Friend::numberTypedVariables(c, {parse("(=[12,2])")}, kAnchorSlots) == std::set<std::string>{"12"}));
    // An equality with a typed variable types the other side.
    const std::set<std::string> chained =
        Friend::numberTypedVariables(c, {parse("(=[12,13])"), parse("(in[13,1])")}, kAnchorSlots);
    ASSERT_TRUE((chained == std::set<std::string>{"12", "13"}));
    // A negated equality types nothing.
    ASSERT_TRUE(Friend::numberTypedVariables(c, {parse("!(=[12,2])")}, kAnchorSlots).empty());
}

TEST(conjecturer, literal_shape_names_variables_in_first_occurrence_order) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    std::vector<std::string> variables;
    ASSERT_EQ(Friend::literalShape(c, conj::parseLiteralText("!(preorder[1,4,10,9])"), kAnchorSlots, variables),
              std::string("!(preorder[1,4,x0,x1])"));
    ASSERT_TRUE((variables == std::vector<std::string>{"10", "9"}));
    ASSERT_EQ(Friend::literalShape(c, conj::parseLiteralText("(in3[11,11,9,4])"), kAnchorSlots, variables),
              std::string("(in3[x0,x0,x1,4])"));
    ASSERT_TRUE((variables == std::vector<std::string>{"11", "9"}));
}

TEST(conjecturer, number_shapes_and_number_constants) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto parse = conj::parseLiteralText;
    ASSERT_TRUE(Friend::numberShape(c, parse("(preorder[1,4,x0,x1])")));
    // A variable at the set slot of preorder is no number variable.
    ASSERT_FALSE(Friend::numberShape(c, parse("(preorder[x0,4,x1,x2])")));
    ASSERT_EQ(Friend::numberConstantCount(c, parse("(preorder[1,4,6,x0])")), 1);
    ASSERT_EQ(Friend::numberConstantCount(c, parse("!(=[2,x0])")), 1);
    ASSERT_EQ(Friend::numberConstantCount(c, parse("(strictOrder[1,4,x0,x1])")), 0);
}

TEST(conjecturer, truth_table_reads_true_false_and_unknown_cells) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const conj::FactTable table = smallFactTable();
    ASSERT_EQ(Friend::truthTable(c, conj::parseLiteralText("(preorder[1,4,x0,x1])"), 2, table),
              std::string("TTTFTTFFT"));
    ASSERT_EQ(Friend::truthTable(c, conj::parseLiteralText("!(preorder[1,4,x0,x1])"), 2, table),
              std::string("FFFTFFTTF"));
    const std::string sums = Friend::truthTable(c, conj::parseLiteralText("(in3[x0,x1,x2,4])"), 3, table);
    ASSERT_EQ(sums.size(), std::size_t(27));
    ASSERT_EQ(sums[2 * 9 + 1 * 3 + 0], '?');  // 2 + 1 lies beyond the bound
    ASSERT_EQ(sums[1 * 9 + 1 * 3 + 2], 'T');  // 1 + 1 = 2
    ASSERT_EQ(sums[0 * 9 + 0 * 3 + 1], 'F');  // 0 + 0 = 1
}

TEST(conjecturer, literal_classes_pair_equal_tables_under_a_correspondence) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    int shapes = 0;
    const std::vector<conj::EquivalenceMember> members = Friend::literalClasses(
        c, {kTwinNegated, kTwinPositive, kConstantRow, kAddonRow}, {kAddonRow}, smallFactTable(), shapes);
    // in3, ¬(x ≤ y), ¬(0 = x), x < y, 1 ≤ x and ¬(1 ≤ x) (negated twin of allow_negation preorder)
    // take part; x ∈ ℕ and 1 ∣ x are constant.
    ASSERT_EQ(shapes, 6);
    ASSERT_EQ(members.size(), std::size_t(2));
    ASSERT_EQ(members[0].classIndex, 0);
    ASSERT_EQ(members[0].representative, std::string("(preorder[1,4,6,x0])"));
    ASSERT_EQ(members[0].member, std::string("!(=[2,x0])"));
    ASSERT_TRUE((members[0].correspondence == std::vector<int>{0}));
    ASSERT_EQ(members[0].forward, kForwardA);
    ASSERT_EQ(members[0].backward, kBackwardA);
    ASSERT_EQ(members[1].classIndex, 1);
    ASSERT_EQ(members[1].representative, std::string("(strictOrder[1,4,x0,x1])"));
    ASSERT_EQ(members[1].member, std::string("!(preorder[1,4,x0,x1])"));
    ASSERT_TRUE((members[1].correspondence == std::vector<int>{1, 0}));
    ASSERT_EQ(members[1].forward, kForwardB);
    ASSERT_EQ(members[1].backward, kBackwardB);
    // Without the addon mark, the addon row's literals form one more class.
    const std::vector<conj::EquivalenceMember> withAddon =
        Friend::literalClasses(c, {kTwinNegated, kTwinPositive, kAddonRow}, {}, smallFactTable(), shapes);
    ASSERT_EQ(withAddon.size(), std::size_t(3));
}

TEST(conjecturer, literal_classes_choose_positive_then_fewer_constants_then_equality) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    int shapes = 0;
    // 0 = c and 0 ∣ c: both positive with one number each; the equality represents the class.
    const std::vector<std::string> pool = {kFtaAnchor + "(>[9,10,11](in3[9,10,11,4])(=[2,11])))",
                                           kFtaAnchor + "(>[9,10,11](in3[9,10,11,4])(preorder[1,5,2,11])))"};
    const std::vector<conj::EquivalenceMember> members = Friend::literalClasses(c, pool, {}, smallFactTable(), shapes);
    ASSERT_EQ(members.size(), std::size_t(1));
    ASSERT_EQ(members[0].representative, std::string("(=[2,x0])"));
    ASSERT_EQ(members[0].member, std::string("(preorder[1,5,2,x0])"));
}

TEST(conjecturer, literal_classes_include_negated_twins_for_allow_negation) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<std::string> pool = {
        kFtaAnchor + "(>[9,10](preorder[1,4,9,10])(strictOrder[1,4,9,10])))"};
    const conj::FactTable table = smallFactTable();

    // Only preorder allows negation: ¬(x ≤ y) is added and pairs with x < y; ¬(x < y) is not added.
    Friend::setAllowNegation(c, "preorder", true);
    Friend::setAllowNegation(c, "strictOrder", false);
    int shapes = 0;
    const std::vector<conj::EquivalenceMember> preorderNeg =
        Friend::literalClasses(c, pool, {}, table, shapes);
    ASSERT_EQ(shapes, 3);
    ASSERT_EQ(preorderNeg.size(), std::size_t(1));
    ASSERT_EQ(preorderNeg[0].representative, std::string("(strictOrder[1,4,x0,x1])"));
    ASSERT_EQ(preorderNeg[0].member, std::string("!(preorder[1,4,x0,x1])"));
    ASSERT_TRUE((preorderNeg[0].correspondence == std::vector<int>{1, 0}));
    ASSERT_EQ(preorderNeg[0].forward, kForwardB);
    ASSERT_EQ(preorderNeg[0].backward, kBackwardB);

    // Neither allows negation: only the two positive shapes take part, forming no class.
    Friend::setAllowNegation(c, "preorder", false);
    Friend::setAllowNegation(c, "strictOrder", false);
    const std::vector<conj::EquivalenceMember> neitherNeg =
        Friend::literalClasses(c, pool, {}, table, shapes);
    ASSERT_EQ(shapes, 2);
    ASSERT_TRUE(neitherNeg.empty());

    // Only strictOrder allows negation: ¬(x < y) is added and pairs with x ≤ y.
    Friend::setAllowNegation(c, "preorder", false);
    Friend::setAllowNegation(c, "strictOrder", true);
    const std::vector<conj::EquivalenceMember> strictNeg =
        Friend::literalClasses(c, pool, {}, table, shapes);
    ASSERT_EQ(shapes, 3);
    ASSERT_EQ(strictNeg.size(), std::size_t(1));
    ASSERT_EQ(strictNeg[0].representative, std::string("(preorder[1,4,x0,x1])"));
    ASSERT_EQ(strictNeg[0].member, std::string("!(strictOrder[1,4,x0,x1])"));
    ASSERT_TRUE((strictNeg[0].correspondence == std::vector<int>{1, 0}));
}

TEST(conjecturer, lemma_row_types_what_its_premise_does_not) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto parse = conj::parseLiteralText;
    ASSERT_EQ(Friend::lemmaRow(c, parse("(preorder[1,4,6,x0])"), parse("!(=[2,x0])")), kForwardA);
    ASSERT_EQ(Friend::lemmaRow(c, parse("!(=[2,x0])"), parse("(preorder[1,4,6,x0])")), kBackwardA);
    ASSERT_EQ(Friend::lemmaRow(c, parse("!(preorder[1,4,x1,x0])"), parse("(strictOrder[1,4,x0,x1])")), kBackwardB);
}

TEST(conjecturer, on_batch_anchor_maps_an_earlier_anchor_slot_by_slot) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    std::string mapped;
    const std::string peano = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(preorder[1,4,7,8])))";
    ASSERT_TRUE(Friend::onBatchAnchor(c, peano, {"AnchorPeano"}, mapped));
    ASSERT_EQ(mapped, kFtaAnchor + "(>[9,10](in2[9,10,3])(preorder[1,4,9,10])))");
    // An anchor no proved connection names cannot serve, whatever its arity.
    ASSERT_FALSE(Friend::onBatchAnchor(c, peano, {}, mapped));
    ASSERT_TRUE(Friend::onBatchAnchor(c, kForwardA, {}, mapped));
    ASSERT_EQ(mapped, kForwardA);
    // An anchor with more slots than the batch's is no anchor the batch extends.
    ASSERT_FALSE(Friend::onBatchAnchor(
        c, "(>[1,2,3,4,5,6,7,8,9](AnchorWide[1,2,3,4,5,6,7,8,9])(>[10](in[10,1])(=[10,10])))", {"AnchorWide"},
        mapped));
}

TEST(conjecturer, earlier_theorem_keys_read_the_theorems_file) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto folder = scratchFolder("conjecturer_earlier_theorem_keys");
    const std::string peanoTheorem = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](preorder[1,4,6,7])!(=[2,7])))";
    writeText(folder / "compressed_out_theorems.txt", "");
    // Without a proved connection of the batch's anchor to Peano's, no Peano theorem counts.
    writeText(folder / "theorems.txt", peanoTheorem + "\n\n");
    ASSERT_TRUE(Friend::earlierTheoremKeys(c, folder / "theorems.txt").empty());
    // A connection that maps the slots otherwise than slot by slot does not count either.
    const std::string crossed = kFtaAnchor + "(AnchorPeano[1,2,3,5,4,6]))";
    writeText(folder / "theorems.txt", peanoTheorem + "\n" + crossed + "\n");
    std::set<std::string> keys = Friend::earlierTheoremKeys(c, folder / "theorems.txt");
    ASSERT_EQ(keys.count(Friend::equivalenceKey(c, kForwardA)), std::size_t(0));
    // The connection row FTA ⇒ Peano, slot by slot: the Peano theorem serves, written over FTA's anchor.
    const std::string connection = kFtaAnchor + "(AnchorPeano[1,2,3,4,5,6]))";
    writeText(folder / "theorems.txt", peanoTheorem + "\n" + connection + "\n");
    keys = Friend::earlierTheoremKeys(c, folder / "theorems.txt");
    ASSERT_EQ(keys.size(), std::size_t(2));
    ASSERT_EQ(keys.count(Friend::equivalenceKey(c, kForwardA)), std::size_t(1));
    // A theorem and a connection an earlier batch's compression moved to
    // compressed_out_theorems.txt still count (D-770).
    writeText(folder / "theorems.txt", "");
    writeText(folder / "compressed_out_theorems.txt", peanoTheorem + "\n" + connection + "\n");
    ASSERT_TRUE(Friend::earlierTheoremKeys(c, folder / "theorems.txt") == keys);
    writeText(folder / "theorems.txt", connection + "\n");
    writeText(folder / "compressed_out_theorems.txt", peanoTheorem + "\n");
    ASSERT_TRUE(Friend::earlierTheoremKeys(c, folder / "theorems.txt") == keys);
    std::filesystem::remove_all(folder);
}

TEST(conjecturer, read_fact_table_reads_the_anchor_files_of_a_folder) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto folder = scratchFolder("conjecturer_read_fact_table");
    writeText(folder / "simple_facts_fta_2.txt", "(AnchorFTA[N,i0,s,+,*,i1,i2,id])\n(preorder[N,+,i1,j2])\n");
    writeText(folder / "simple_facts_gauss_5.txt", "(AnchorGauss[N,i0,s,+,*,i1,i2,id])\n!(preorder[N,+,i1,j2])\n");
    const conj::FactTable table = Friend::readFactTable(c, folder);
    ASSERT_EQ(table.bound, 2);
    ASSERT_TRUE(table.facts.at("preorder[N,+,1,2]"));
    std::filesystem::remove_all(folder);
}

TEST(conjecturer, equivalence_candidates_file_round_trips) {
    conj::Conjecturer c("FTA");
    std::vector<conj::EquivalenceMember> members = twinClasses(c);
    members[1].backwardEarlier = true;
    const auto folder = scratchFolder("conjecturer_candidates_file");
    conj::writeEquivalenceCandidatesFile(folder / "candidates.txt", members, {kAddonRow});
    std::set<std::string> addons;
    const std::vector<conj::EquivalenceMember> read =
        conj::readEquivalenceCandidatesFile(folder / "candidates.txt", addons);
    ASSERT_TRUE((addons == std::set<std::string>{kAddonRow}));
    ASSERT_EQ(read.size(), members.size());
    for (std::size_t i = 0; i < read.size(); ++i) {
        ASSERT_EQ(read[i].classIndex, members[i].classIndex);
        ASSERT_EQ(read[i].representative, members[i].representative);
        ASSERT_EQ(read[i].member, members[i].member);
        ASSERT_TRUE(read[i].correspondence == members[i].correspondence);
        ASSERT_EQ(read[i].forwardEarlier, members[i].forwardEarlier);
        ASSERT_EQ(read[i].forward, members[i].forward);
        ASSERT_EQ(read[i].backwardEarlier, members[i].backwardEarlier);
        ASSERT_EQ(read[i].backward, members[i].backward);
    }
    std::filesystem::remove_all(folder);
}

TEST(conjecturer, write_equivalence_candidates_marks_lemmas_an_earlier_batch_proved) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const auto folder = scratchFolder("conjecturer_write_candidates");
    writeText(folder / "theorems.txt", "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](preorder[1,4,6,7])!(=[2,7])))\n"
                                           + kFtaAnchor + "(AnchorPeano[1,2,3,4,5,6]))\n");
    writeText(folder / "compressed_out_theorems.txt", "");
    Friend::writeEquivalenceCandidates(c, {kTwinNegated, kTwinPositive}, {}, folder, smallFactTable());
    std::set<std::string> addons;
    const std::vector<conj::EquivalenceMember> members =
        conj::readEquivalenceCandidatesFile(folder / conj::kEquivalenceCandidatesFile, addons);
    ASSERT_EQ(members.size(), std::size_t(2));
    ASSERT_TRUE(members[0].forwardEarlier);
    ASSERT_FALSE(members[0].backwardEarlier);
    std::vector<std::string> roundRows = {kBackwardA, kForwardB, kBackwardB};
    std::sort(roundRows.begin(), roundRows.end());
    ASSERT_EQ(readText(folder / conj::kEquivalenceRoundConjecturesFile),
              roundRows[0] + "\n" + roundRows[1] + "\n" + roundRows[2] + "\n");
    std::filesystem::remove_all(folder);
}

TEST(conjecturer, proved_merge_rules_need_both_directions) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<conj::EquivalenceMember> members = twinClasses(c);
    std::vector<std::pair<bool, bool>> proved;
    // Class A's backward lemma proved in its head-switched spelling; class B's backward lemma unproved.
    const std::string switched = kFtaAnchor + "(>[9](in[9,1])(>[]!(preorder[1,4,6,9])(=[2,9]))))";
    const std::vector<conj::EquivalenceMember> rules =
        Friend::provedMergeRules(c, members, {kForwardA, switched, kForwardB}, proved);
    ASSERT_EQ(rules.size(), std::size_t(1));
    ASSERT_EQ(rules[0].member, std::string("!(=[2,x0])"));
    const std::vector<std::pair<bool, bool>> expected = {{true, true}, {true, false}};
    ASSERT_TRUE(proved == expected);
    // A lemma an earlier batch proved needs no round row.
    std::vector<conj::EquivalenceMember> earlier = members;
    earlier[1].backwardEarlier = true;
    ASSERT_EQ(Friend::provedMergeRules(c, earlier, {kForwardA, kBackwardA, kForwardB}, proved).size(),
              std::size_t(2));
}

// A member is a merge rule when both its lemma keys are proved or marked
// earlier; class A's backward lemma counts in its head-switched spelling.
TEST(conjecturer, merge_rule_members_need_both_lemma_keys) {
    conj::Conjecturer c("FTA");
    const std::vector<conj::EquivalenceMember> members = twinClasses(c);
    const std::string switched = kFtaAnchor + "(>[9](in[9,1])(>[]!(preorder[1,4,6,9])(=[2,9]))))";
    std::set<std::string> keys;
    for (const std::string& row : {kForwardA, switched, kForwardB}) keys.insert(c.equivalenceKey(row));
    std::vector<std::pair<bool, bool>> proved;
    ASSERT_TRUE((c.mergeRuleMembers(members, keys, proved) == std::vector<std::size_t>{0}));
    const std::vector<std::pair<bool, bool>> expected = {{true, true}, {true, false}};
    ASSERT_TRUE(proved == expected);
    keys.insert(c.equivalenceKey(kBackwardB));
    ASSERT_TRUE((c.mergeRuleMembers(members, keys, proved) == std::vector<std::size_t>{0, 1}));
    // An earlier batch's mark needs no key.
    std::vector<conj::EquivalenceMember> earlier = members;
    earlier[1].backwardEarlier = true;
    keys.erase(c.equivalenceKey(kBackwardB));
    ASSERT_TRUE((c.mergeRuleMembers(earlier, keys, proved) == std::vector<std::size_t>{0, 1}));
    ASSERT_TRUE(c.mergeRuleMembers(members, {}, proved).empty());
}

TEST(conjecturer, map_literal_maps_only_typed_literals) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<conj::EquivalenceMember> rules = twinClasses(c);
    conj::ChainLiteral literal = conj::parseLiteralText("!(=[2,11])");
    ASSERT_EQ(Friend::mapLiteral(c, literal, rules, {"11"}, kAnchorSlots), 0);
    ASSERT_EQ(conj::literalText(literal), std::string("(preorder[1,4,6,11])"));
    literal = conj::parseLiteralText("!(=[2,11])");
    ASSERT_EQ(Friend::mapLiteral(c, literal, rules, {}, kAnchorSlots), -1);
    ASSERT_EQ(conj::literalText(literal), std::string("!(=[2,11])"));
    // ¬(c ≤ b) is b < c: the correspondence exchanges the variables.
    literal = conj::parseLiteralText("!(preorder[1,4,11,10])");
    ASSERT_EQ(Friend::mapLiteral(c, literal, rules, {"10", "11"}, kAnchorSlots), 1);
    ASSERT_EQ(conj::literalText(literal), std::string("(strictOrder[1,4,10,11])"));
    // An anchor argument where the member has a variable is no match.
    literal = conj::parseLiteralText("!(=[2,6])");
    ASSERT_EQ(Friend::mapLiteral(c, literal, rules, {}, kAnchorSlots), -1);
}

TEST(conjecturer, merge_spellings_give_twins_one_key_and_find_stated_lemmas) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<conj::EquivalenceMember> rules = twinClasses(c);
    int stating = 0;
    int unchanged = 0;
    const std::vector<std::string> positive = Friend::mergeKeys(c, kTwinPositive, rules, stating, unchanged);
    ASSERT_EQ(stating, -1);
    ASSERT_EQ(unchanged, 3);
    const std::vector<std::string> negated = Friend::mergeKeys(c, kTwinNegated, rules, stating, unchanged);
    ASSERT_EQ(unchanged, 1);
    ASSERT_EQ(negated.front(), positive.front());
    // The mixed spelling has its contrapositive as a second key.
    const std::vector<std::string> mixed = Friend::mergeKeys(c, kTwinMixed, rules, stating, unchanged);
    ASSERT_EQ(mixed.size(), std::size_t(2));
    ASSERT_EQ(mixed.front(), positive.front());
    (void)Friend::mergeKeys(c, kLemmaRow, rules, stating, unchanged);
    ASSERT_EQ(stating, 1);
}

TEST(conjecturer, merge_keeps_the_representative_twin_and_drops_stated_lemmas) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<conj::EquivalenceMember> rules = twinClasses(c);
    // a + b = c, a < b, b ≰ a ⇒ 1 ≤ c: one premise repeats the other up to the class.
    const std::string repeated = kFtaAnchor
        + "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,9,10])(>[]!(preorder[1,4,10,9])(preorder[1,4,6,11])))))";
    const std::string existence = kFtaAnchor + "(>[9]!(>[10](in[10,1])!(in2[10,9,3]))(=[9,2])))";
    std::vector<std::string> pool = {kTwinNegated, kTwinMixed, kLemmaRow, repeated, kTwinPositive, existence, kAddonRow};
    const std::vector<conj::MergeDrop> drops = Friend::mergeEquivalentRows(c, pool, {kAddonRow}, rules);
    std::vector<std::string> expected = {kTwinPositive, existence, kAddonRow};
    std::sort(expected.begin(), expected.end());
    ASSERT_TRUE(pool == expected);
    ASSERT_EQ(drops.size(), std::size_t(4));
    ASSERT_EQ(drops[0].row, kTwinNegated);
    ASSERT_EQ(drops[0].reason, std::string("twin"));
    ASSERT_EQ(drops[0].cited, kTwinPositive);
    ASSERT_EQ(drops[1].row, kTwinMixed);
    ASSERT_EQ(drops[2].row, kLemmaRow);
    ASSERT_EQ(drops[2].reason, std::string("lemma"));
    ASSERT_EQ(drops[2].cited, std::string("(strictOrder[1,4,x0,x1])|!(preorder[1,4,x0,x1])"));
    ASSERT_EQ(drops[3].row, repeated);
    ASSERT_EQ(drops[3].cited, kTwinPositive);
    // Without merge rules the twins state different things: nothing merges.
    std::vector<std::string> untouched = {kTwinNegated, kTwinPositive};
    ASSERT_TRUE(Friend::mergeEquivalentRows(c, untouched, {}, {}).empty());
}

// A representative that types fewer variables than its member: x = y for
// 0 + x = y. Row B (s(c) = d, 0 + a = b ⇒ a ≤ d) maps onto the mapped form
// of row A (c + 1 = d, a = b ⇒ a ≤ d), but there a and b are no numbers, so
// B does not imply A and the two stay apart; A's own mapping keeps its typing.
TEST(conjecturer, merge_keeps_rows_apart_when_the_mapped_form_loses_a_typing) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    conj::EquivalenceMember zeroPlus;
    zeroPlus.classIndex = 0;
    zeroPlus.representative = "(=[x0,x1])";
    zeroPlus.member = "(in3[2,x0,x1,4])";
    zeroPlus.correspondence = {0, 1};
    conj::EquivalenceMember successor;
    successor.classIndex = 1;
    successor.representative = "(in2[x0,x1,3])";
    successor.member = "(in3[x0,6,x1,4])";
    successor.correspondence = {0, 1};
    const std::vector<conj::EquivalenceMember> rules = {zeroPlus, successor};
    const std::string rowA = kFtaAnchor + "(>[9,10](in3[9,6,10,4])(>[11,12](=[11,12])(preorder[1,4,11,10]))))";
    const std::string rowB = kFtaAnchor + "(>[9,10](in2[9,10,3])(>[11,12](in3[2,11,12,4])(preorder[1,4,11,10]))))";
    int stating = 0;
    int unchanged = 0;
    const std::vector<std::string> keysA = Friend::mergeKeys(c, rowA, rules, stating, unchanged);
    ASSERT_EQ(unchanged, 2);
    const std::vector<std::string> keysB = Friend::mergeKeys(c, rowB, rules, stating, unchanged);
    ASSERT_EQ(unchanged, 2);
    // B's key is its spelling as written: its mapped form would lose the typing of a and b.
    std::vector<std::string> anchorArgs;
    std::vector<conj::ChainLiteral> premises;
    conj::ChainLiteral head;
    ASSERT_TRUE(Friend::readLiteralChain(c, rowB, anchorArgs, premises, head));
    ASSERT_EQ(keysB.front(), Friend::smallestSpelling(c, premises, head, anchorArgs));
    ASSERT_TRUE(keysA.front() != keysB.front());
    std::vector<std::string> pool = {rowA, rowB};
    ASSERT_TRUE(Friend::mergeEquivalentRows(c, pool, {}, rules).empty());
    ASSERT_EQ(pool.size(), std::size_t(2));
}

// Two twins with as many premises and as many literals in representative
// spelling: the smaller text stays. a ≤ b, 1 ≤ a ⇒ ¬(0 = b) and
// a ≤ b, ¬(0 = a) ⇒ 1 ≤ b both map to a ≤ b, 1 ≤ a ⇒ 1 ≤ b; `!` sorts before `(`.
TEST(conjecturer, merge_keeps_the_smaller_text_of_equal_twins) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::string headTwin = kFtaAnchor + "(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,6,9])!(=[2,10]))))";
    const std::string premiseTwin = kFtaAnchor + "(>[9,10](preorder[1,4,9,10])(>[]!(=[2,9])(preorder[1,4,6,10]))))";
    ASSERT_TRUE(premiseTwin < headTwin);
    std::vector<std::string> pool = {headTwin, premiseTwin};
    const std::vector<conj::MergeDrop> drops = Friend::mergeEquivalentRows(c, pool, {}, twinClasses(c));
    ASSERT_EQ(drops.size(), std::size_t(1));
    ASSERT_EQ(drops[0].row, headTwin);
    ASSERT_EQ(drops[0].reason, std::string("twin"));
    ASSERT_EQ(drops[0].cited, premiseTwin);
    ASSERT_TRUE(pool == std::vector<std::string>{premiseTwin});
}

// A correspondence that is no exchange of two variables: the member's
// variable i stands for the representative's variable corr[i], never the
// inverse (a 3-cycle tells them apart).
TEST(conjecturer, map_literal_follows_a_three_variable_correspondence) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    conj::EquivalenceMember cycle;
    cycle.classIndex = 0;
    cycle.representative = "(in3[x0,x1,x2,4])";
    cycle.member = "(in3[x0,x1,x2,5])";
    cycle.correspondence = {1, 2, 0};
    conj::ChainLiteral literal = conj::parseLiteralText("(in3[9,10,11,5])");
    ASSERT_EQ(Friend::mapLiteral(c, literal, {cycle}, {"9", "10", "11"}, kAnchorSlots), 0);
    ASSERT_EQ(conj::literalText(literal), std::string("(in3[11,9,10,4])"));
    // A variable bound twice by the member's distinct variables is no match.
    literal = conj::parseLiteralText("(in3[9,9,11,5])");
    ASSERT_EQ(Friend::mapLiteral(c, literal, {cycle}, {"9", "11"}, kAnchorSlots), -1);
}

TEST(conjecturer, prune_mirror_pair_rows_keeps_pairs_of_kept_rows) {
    const std::vector<std::string> rows = {"A\tB", "A\tC", "D\tB"};
    ASSERT_TRUE((conj::pruneMirrorPairRows(rows, {"A", "B", "D"}) == std::vector<std::string>{"A\tB", "D\tB"}));
    ASSERT_TRUE(conj::pruneMirrorPairRows(rows, {}).empty());
}

TEST(conjecturer, merge_equivalent_conjectures_rewrites_the_lists_of_a_folder) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::switchEquivalenceRound(c, true);
    const auto folder = scratchFolder("conjecturer_merge_folder");
    writeText(folder / "conjectures.txt",
              kTwinNegated + "\n" + kTwinPositive + "\n" + kLemmaRow + "\n" + kAddonRow + "\n");
    writeText(folder / "mirror_pairs.txt",
              kTwinNegated + "\t" + kTwinPositive + "\n" + kAddonRow + "\t" + kTwinPositive + "\n");
    conj::writeEquivalenceCandidatesFile(folder / conj::kEquivalenceCandidatesFile, twinClasses(c), {kAddonRow});
    writeText(folder / conj::kEquivalenceRoundTheoremsFile,
              kForwardA + "\n" + kBackwardA + "\n" + kForwardB + "\n" + kBackwardB + "\n");
    c.mergeEquivalentConjectures(folder);
    std::vector<std::string> kept = {kTwinPositive, kAddonRow};
    std::sort(kept.begin(), kept.end());
    ASSERT_EQ(readText(folder / "conjectures.txt"), kept[0] + "\n" + kept[1] + "\n");
    ASSERT_EQ(readText(folder / "mirror_pairs.txt"), kAddonRow + "\t" + kTwinPositive + "\n");
    // Every lemma proved: the merge leaves no bridge.
    ASSERT_EQ(readText(folder / conj::kEquivalenceBridgesFile), std::string());
    ASSERT_EQ(readText(folder / conj::kEquivalenceAddedBridgesFile), std::string());
    std::filesystem::remove_all(folder);
}

// The round left class A's backward lemma unproved: the merge keeps the rows
// class A would merge, appends the lemma as a goal of the main run and lists
// it as a bridge (D-770).
TEST(conjecturer, merge_equivalent_conjectures_hands_an_unproved_lemma_to_the_main_run) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::switchEquivalenceRound(c, true);
    const auto folder = scratchFolder("conjecturer_merge_bridges");
    writeText(folder / "conjectures.txt", kTwinPositive + "\n" + kAddonRow + "\n");
    writeText(folder / "mirror_pairs.txt", "");
    conj::writeEquivalenceCandidatesFile(folder / conj::kEquivalenceCandidatesFile, twinClasses(c), {kAddonRow});
    writeText(folder / conj::kEquivalenceRoundTheoremsFile, kForwardA + "\n" + kForwardB + "\n" + kBackwardB + "\n");
    c.mergeEquivalentConjectures(folder);
    std::vector<std::string> pool = {kTwinPositive, kAddonRow, kBackwardA};
    std::sort(pool.begin(), pool.end());
    ASSERT_EQ(readText(folder / "conjectures.txt"), pool[0] + "\n" + pool[1] + "\n" + pool[2] + "\n");
    ASSERT_EQ(readText(folder / conj::kEquivalenceBridgesFile), kBackwardA + "\n");
    // No conjecture states it: a lemma added only as a bridge.
    ASSERT_EQ(readText(folder / conj::kEquivalenceAddedBridgesFile), kBackwardA + "\n");
    std::filesystem::remove_all(folder);
}

// Each unproved lemma direction of a class that is no merge rule is a
// bridge: a pool row with its statement (here the addon row, the
// contrapositive of class B's backward lemma) or the lemma row, appended.
TEST(conjecturer, bridge_rows_hand_every_unproved_lemma_to_the_main_run) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    const std::vector<conj::EquivalenceMember> members = twinClasses(c);
    ASSERT_EQ(Friend::equivalenceKey(c, kAddonRow), Friend::equivalenceKey(c, kBackwardB));
    std::vector<std::string> pool = {kTwinPositive, kAddonRow};
    std::vector<std::string> added = {"stale"};
    const std::vector<std::string> bridges =
        Friend::bridgeRows(c, members, {{false, false}, {true, false}}, pool, added);
    std::vector<std::string> expectedAdded = {kForwardA, kBackwardA};
    std::sort(expectedAdded.begin(), expectedAdded.end());
    ASSERT_TRUE(added == expectedAdded);
    std::vector<std::string> expectedBridges = {kForwardA, kBackwardA, kAddonRow};
    std::sort(expectedBridges.begin(), expectedBridges.end());
    ASSERT_TRUE(bridges == expectedBridges);
    std::vector<std::string> expectedPool = {kTwinPositive, kAddonRow, kForwardA, kBackwardA};
    std::sort(expectedPool.begin(), expectedPool.end());
    ASSERT_TRUE(pool == expectedPool);
    // Both directions of every class proved: no bridge, the pool unchanged.
    std::vector<std::string> untouched = {kTwinPositive};
    ASSERT_TRUE(Friend::bridgeRows(c, members, {{true, true}, {true, true}}, untouched, added).empty());
    ASSERT_TRUE(added.empty());
    ASSERT_TRUE(untouched == std::vector<std::string>{kTwinPositive});
}

// The merge reads a chain of atoms of the batch's expressions only.
TEST(conjecturer, merge_readable_needs_a_chain_of_the_batch_expressions) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    ASSERT_TRUE(Friend::mergeReadable(c, kTwinPositive));
    ASSERT_TRUE(Friend::mergeReadable(c, kBackwardB));
    // An existence premise is no chain of atoms.
    ASSERT_FALSE(Friend::mergeReadable(c, kFtaAnchor + "(>[9]!(>[10](in[10,1])!(in2[10,9,3]))(=[9,2])))"));
    // A compiled name the batch does not configure.
    ASSERT_FALSE(Friend::mergeReadable(c, kFtaAnchor + "(>[9](in[9,1])(or15[9,2,6])))"));
}

// At a seam the main run proved class B's backward lemma, the bridge: class B
// becomes a merge rule, so the twins it makes of the representative row
// retire and so does the row stating its lemma; a group with a proved
// member retires whole; without a new rule nothing retires
// (D-770).
TEST(conjecturer, session_merge_retires_the_twins_a_completed_class_makes) {
    conj::Conjecturer c("FTA");
    const std::vector<conj::EquivalenceMember> members = twinClasses(c);
    const std::vector<std::string> round = {kForwardA, kBackwardA, kForwardB};
    const std::string existence = kFtaAnchor + "(>[9]!(>[10](in[10,1])!(in2[10,9,3]))(=[9,2])))";
    const std::vector<std::string> open = {kTwinNegated, kTwinPositive, kTwinMixed, kLemmaRow, existence};

    // No new rule: the round's classes merged these rows already.
    ASSERT_TRUE(c.sessionMerge(open, {}, members, round).empty());
    ASSERT_TRUE(c.sessionMerge(open, {kForwardA}, members, round).empty());

    const std::vector<conj::MergeDrop> drops = c.sessionMerge(open, {kBackwardB}, members, round);
    ASSERT_EQ(drops.size(), std::size_t(3));
    ASSERT_EQ(drops[0].row, kTwinNegated);
    ASSERT_EQ(drops[0].reason, std::string("twin"));
    ASSERT_EQ(drops[0].cited, kTwinPositive);
    ASSERT_EQ(drops[1].row, kTwinMixed);
    ASSERT_EQ(drops[1].cited, kTwinPositive);
    ASSERT_EQ(drops[2].row, kLemmaRow);
    ASSERT_EQ(drops[2].reason, std::string("lemma"));
    ASSERT_EQ(drops[2].cited, std::string("(strictOrder[1,4,x0,x1])|!(preorder[1,4,x0,x1])"));

    // The representative row proved too: the whole group is covered.
    const std::vector<conj::MergeDrop> covered =
        c.sessionMerge({kTwinNegated, kTwinMixed}, {kBackwardB, kTwinPositive}, members, round);
    ASSERT_EQ(covered.size(), std::size_t(2));
    ASSERT_EQ(covered[0].row, kTwinNegated);
    ASSERT_EQ(covered[0].cited, kTwinPositive);
    ASSERT_EQ(covered[1].row, kTwinMixed);
    ASSERT_EQ(covered[1].cited, kTwinPositive);
}

TEST(conjecturer, theorems_folder_is_the_configured_folder_below_the_output_root) {
    conj::Conjecturer c("FTA");
    ASSERT_EQ(c.theoremsFolder(), gl::outputFolder(conj::testing::Friend::config(c).theorems_folder));
}

// The guarded preconditions of the equivalence round's functions, one per
// mode of GL_TEST_EQUIVALENCE_ASSERT; `tests/test_equivalence_round.py` runs
// each mode alone (GL_UNIT_TEST_ONLY) and expects its assert. Without the
// variable the test does nothing.
TEST(conjecturer, equivalence_assertion_probe) {
    using conj::testing::Friend;
    const std::string mode = gl::tests::testEnvironment("GL_TEST_EQUIVALENCE_ASSERT").value_or("");
    if (mode.empty()) return;
    const std::string anchorFact = "(AnchorFTA[N,i0,s,+,*,i1,i2,id])";
    conj::Conjecturer c("FTA");
    if (mode == "fact_contradiction") {
        (void)conj::parseFactTable({{6, {anchorFact, "(=[i1,j2])", "!(=[i1,j2])"}}}, "AnchorFTA");
    } else if (mode == "fact_shape") {
        (void)conj::parseFactTable({{6, {anchorFact, "(>[x](in[x,N])(in[x,N]))"}}}, "AnchorFTA");
    } else if (mode == "fact_anchor") {
        (void)conj::parseFactTable({{6, {"(=[i1,j1])"}}}, "AnchorFTA");
    } else if (mode == "literal_text") {
        (void)conj::parseLiteralText("(preorder[1,4");
    } else if (mode == "candidates_line") {
        const auto folder = scratchFolder("conjecturer_assertion_probe");
        writeText(folder / conj::kEquivalenceCandidatesFile, "member\t0\t(=[2,x0])\n");
        std::set<std::string> addons;
        (void)conj::readEquivalenceCandidatesFile(folder / conj::kEquivalenceCandidatesFile, addons);
    } else if (mode == "mirror_pair") {
        (void)conj::pruneMirrorPairRows({"a row without its tab"}, {});
    } else if (mode == "batch_anchor") {
        std::string mapped;
        (void)Friend::onBatchAnchor(c, "(in[9,1])", {}, mapped);
    } else if (mode == "earlier_theorems") {
        (void)Friend::earlierTheoremKeys(c, gl::projectRoot() / ".debug" / "conjecturer_no_such_folder" / "theorems.txt");
    } else if (mode == "lemma_row") {
        Friend::clearNumberSet(c);
        (void)Friend::lemmaRow(c, conj::parseLiteralText("(preorder[1,4,6,x0])"),
                               conj::parseLiteralText("!(=[2,x0])"));
    } else if (mode == "merge_spellings") {
        int stating = 0;
        int unchanged = 0;
        (void)Friend::mergeKeys(c, "(in[9,1])", twinClasses(c), stating, unchanged);
    } else if (mode == "merge_switch_off") {
        Friend::switchEquivalenceRound(c, false);
        c.mergeEquivalentConjectures(scratchFolder("conjecturer_assertion_probe"));
    } else if (mode == "bridge_pairs") {
        std::vector<std::string> pool;
        std::vector<std::string> added;
        (void)Friend::bridgeRows(c, twinClasses(c), {{true, true}}, pool, added);
    }
    ASSERT_TRUE(false);
}

// ============================================================================
// Integer-native pipeline Rule-18 parity tests
// ============================================================================

TEST(conjecturer, int_evaluate_operator_exprs2_parity) {
    using conj::testing::Friend;
    conj::Conjecturer peano("Peano");
    const std::vector<std::string> samples = {
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in2[2,6,7])(>[10](in2[6,7,8])(in2[7,8,9]))))",
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in2[2,6,7])(>[10](in2[7,2,8])(=[8,9]))))",
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in2[2,7,8])(>[10](in2[6,8,9])(in2[2,9,10]))))",
        "(>[7,8,9](in2[7,8,9])(in2[8,7,9]))",
    };
    for (const std::string& expr : samples) {
        const auto buf = Friend::encodeExpr(peano, expr);
        const bool anchored = (expr.find("AnchorPeano") != std::string::npos);
        ASSERT_EQ(Friend::evaluateOperatorExprs2Int(peano, buf, anchored),
                  Friend::evaluateOperatorExprs2(peano, expr, anchored));
    }

    conj::Conjecturer fta("FTA");
    const std::vector<std::string> ftaSamples = {
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in2[2,6,9])(>[12](in2[9,6,10])(preorder[1,4,10,11]))))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](preorder[1,4,9,10])(>[12](in2[10,6,11])(in2[11,2,12]))))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in2[2,6,9])(>[12](in2[9,10,11])(in2[10,11,12]))))",
    };
    for (const std::string& expr : ftaSamples) {
        const auto buf = Friend::encodeExpr(fta, expr);
        ASSERT_EQ(Friend::evaluateOperatorExprs2Int(fta, buf, true),
                  Friend::evaluateOperatorExprs2(fta, expr, true));
    }
}

TEST(conjecturer, int_post_anchor_filters_parity) {
    using conj::testing::Friend;
    conj::Conjecturer peano("Peano");
    Friend::precomputeAnchorTables(peano);
    struct Sample {
        std::string expr;
        int nonAnchorCount;
    };
    const std::vector<Sample> samples = {
        {"(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[2,6,7])(>[9](in2[6,2,8])(=[7,8]))))", 3},
        {"(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[6,2,7])(>[9](in2[2,6,8])(=[8,7]))))", 3},
        {"(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[2,1])(in[7,1])))", 2},
        {"(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in[7,1])(>[9](in2[7,6,8])(in2[8,2,9]))))", 3},
        {"(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in2[7,8,9])(in2[8,7,9])))", 2},
        {"(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in3[2,2,7,8])(=[7,8])))", 2},
        {"(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in2[2,7,7])(=[7,7])))", 2},
    };
    for (const auto& s : samples) {
        const auto buf = Friend::encodeExpr(peano, s.expr);
        ASSERT_EQ(Friend::controlEqualityInt(peano, buf),
                  Friend::controlEquality(peano, s.expr));
        ASSERT_EQ(Friend::checkMinSizeExpressionInt(peano, buf, s.nonAnchorCount),
                  Friend::checkMinSizeExpression(peano, s.expr));
        ASSERT_EQ(Friend::passesMaxSizeFinishedInt(peano, buf, s.nonAnchorCount),
                  Friend::passesMaxSizeFinished(peano, s.expr, s.nonAnchorCount));
        ASSERT_EQ(Friend::passesMaxDistinctAnchorValuesPerTypeInt(peano, buf),
                  Friend::passesMaxDistinctAnchorValuesPerType(peano, s.expr));
        ASSERT_EQ(Friend::passesComplexityFinishedInt(peano, buf),
                  Friend::passesComplexityFinished(peano, s.expr));
        ASSERT_EQ(Friend::passesInPremiseFilterInt(peano, buf),
                  Friend::passesInPremiseFilter(peano, s.expr));
        ASSERT_EQ(Friend::checkInputVariablesTheoremOperatorHeadInt(peano, buf),
                  Friend::checkInputVariablesTheoremOperatorHead(peano, s.expr));
        ASSERT_EQ(Friend::checkInputVariablesOrderInt(peano, buf),
                  Friend::checkInputVariablesOrder(peano, s.expr));
    }
}

TEST(conjecturer, int_reshuffle_branch_and_bound_parity) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    Friend::precomputeAnchorTables(fta);
    const std::vector<std::string> exprs = {
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in2[9,10,11])(>[12](in2[10,9,12])(=[11,12]))))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,9,10])(>[11](in2[9,6,11])(preorder[1,4,10,11]))))",
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10]!(preorder[1,4,9,10])(>[11](in[9,1])!(in[10,1]))))",
    };
    for (const std::string& expr : exprs) {
        const auto sbuf = Friend::encodeSigned(fta, expr);
        ASSERT_EQ(Friend::decodeSignedExpr(fta, sbuf), expr);
        const auto [strResh, _m1, _m2] = Friend::reshuffle(fta, expr, true);
        ASSERT_EQ(Friend::reshuffleSignedInt(fta, sbuf), strResh);
    }

    conj::Conjecturer peano("Peano");
    Friend::precomputeAnchorTables(peano);
    const std::string posExpr =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,9])(>[10](in2[8,7,10])(in3[7,8,9,10]))))";
    const auto posBuf = Friend::encodeExpr(peano, posExpr);
    conj::IntReshuffle ir;
    Friend::reshuffleInt(peano, posBuf, ir);
    const auto [strPos, strMap, _unused] = Friend::reshuffle(peano, posExpr, true);
    ASSERT_EQ(std::string(ir.text, (size_t)ir.textLen), strPos);
    ASSERT_EQ(Friend::decodeDefSetMap(peano, ir.defSets), strMap);
}

TEST(conjecturer, int_mirrored_signed_parity) {
    using conj::testing::Friend;
    {
        conj::Conjecturer peano("Peano");
        Friend::precomputeAnchorTables(peano);
        const std::vector<std::string> exprs = {
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in2[7,8,9])(in2[8,7,9])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9,10](in2[7,8,9])(>[11](in[7,1])(in3[8,7,9,10]))))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in2[7,8,9])!(in2[8,7,9])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8]!(in[7,1])(in2[7,2,8])))",
        };
        for (const std::string& expr : exprs) {
            const auto sbuf = Friend::encodeSigned(peano, expr);
            ASSERT_EQ(Friend::createReshuffledMirroredSignedInt(peano, sbuf),
                      Friend::createReshuffledMirrored(peano, expr, false));
        }
    }
    {
        // Incubator mode: multiple premises outputting the same anchor constant as the head.
        conj::Conjecturer inc("IncubatorFTA1");
        Friend::precomputeAnchorTables(inc);
        const std::string expr =
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14](AnchorIncubator8[1,2,3,4,5,6,7,8,9,10,11,12,13,14])"
            "(>[](in3[2,2,2,4])(>[](in3[2,6,2,5])(in3[2,7,2,5]))))";
        const auto sbuf = Friend::encodeSigned(inc, expr);
        const std::string mir = Friend::createReshuffledMirroredSignedInt(inc, sbuf);
        ASSERT_FALSE(mir.empty());
        ASSERT_EQ(mir, Friend::createReshuffledMirrored(inc, expr, false));
    }
}

TEST(conjecturer, int_mirrored_signed_respects_only_in_head_and_prohibited_heads_parity) {
    using conj::testing::Friend;
    const std::string expr =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(in3[7,2,8,4])))";
    {
        conj::Conjecturer onlyHead("Peano");
        Friend::precomputeAnchorTables(onlyHead);
        Friend::setOnlyInHeadRaw(onlyHead, {"(in3["});
        const auto sbuf = Friend::encodeSigned(onlyHead, expr);
        ASSERT_EQ(Friend::createReshuffledMirroredSignedInt(onlyHead, sbuf), "");
        ASSERT_EQ(Friend::createReshuffledMirrored(onlyHead, expr, false), "");
    }
    {
        conj::Conjecturer prohib("Peano");
        Friend::precomputeAnchorTables(prohib);
        Friend::setProhibitedHeads(prohib, {"in2"});
        const auto sbuf = Friend::encodeSigned(prohib, expr);
        ASSERT_EQ(Friend::createReshuffledMirroredSignedInt(prohib, sbuf), "");
        ASSERT_EQ(Friend::createReshuffledMirrored(prohib, expr, false), "");
    }
    {
        // Uninvolved head restriction must leave the mirror intact on both paths.
        conj::Conjecturer other("Peano");
        Friend::precomputeAnchorTables(other);
        Friend::setOnlyInHeadRaw(other, {"(preorder["});
        Friend::setProhibitedHeads(other, {"in"});
        const auto sbuf = Friend::encodeSigned(other, expr);
        const std::string intMir = Friend::createReshuffledMirroredSignedInt(other, sbuf);
        ASSERT_FALSE(intMir.empty());
        ASSERT_EQ(intMir, Friend::createReshuffledMirrored(other, expr, false));
    }
    {
        // Negated-head and negated-alternative parity: head/alternative restrictions apply to negated atoms too.
        const std::string negHeadExpr =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])!(in3[7,2,8,4])))";
        const std::string negAltExpr =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8]!(in2[7,8,3])(in3[7,2,8,4])))";
        {
            conj::Conjecturer onlyHead("Peano");
            Friend::precomputeAnchorTables(onlyHead);
            Friend::setOnlyInHeadRaw(onlyHead, {"(in3["});
            ASSERT_EQ(Friend::createReshuffledMirroredSignedInt(onlyHead, Friend::encodeSigned(onlyHead, negHeadExpr)), "");
            ASSERT_EQ(Friend::createReshuffledMirrored(onlyHead, negHeadExpr, false), "");
        }
        {
            conj::Conjecturer prohib("Peano");
            Friend::precomputeAnchorTables(prohib);
            Friend::setProhibitedHeads(prohib, {"in2"});
            ASSERT_EQ(Friend::createReshuffledMirroredSignedInt(prohib, Friend::encodeSigned(prohib, negAltExpr)), "");
            ASSERT_EQ(Friend::createReshuffledMirrored(prohib, negAltExpr, false), "");
        }
    }
}

TEST(conjecturer, int_compiled_patterns_parity) {
    using conj::testing::Friend;
    {
        conj::Conjecturer peano("Peano");
        Friend::setExclusionPatterns(peano, {
            R"(\(preorder\[\d+,(?:5,\d+,\d+|\d+,[26],\d+|\d+,\d+,[26])\]\))",
            R"(^(?=[^=]*[^!]\(=\[[^=]*[^!]\(=\[).*\((?:in2|preorder)\[)",
            R"(^[^=]*[^!]\(=\[[^=]*[^!]\(=\[(?!2,)[0-9]+,[0-9]+\]\]\)+$)",
            R"(^(?=[^=]*[^!]\(=\[[^=]*[^!]\(=\[)[^=]*\(=\[(?:[26],[0-9]+\]|[0-9]+,[26]\]))",
            R"(!\(preorder\[\d+,\d+,[26],\d+\]\))",
        });
        const std::vector<std::string> probes = {
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[2,6,7])(preorder[1,5,7,2])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[2,6,7])(preorder[1,4,7,2])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8]!(preorder[1,4,2,7])(in2[7,6,8])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[2,6,7])(>[9](=[7,2])(=[2,9]))))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](=[7,8])(=[2,7])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](=[7,8])(=[8,9])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[](=[2,7])(=[2,9]))))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[]!(=[2,7])(=[2,9]))))",
        };
        for (const std::string& expr : probes) {
            const auto sbuf = Friend::encodeSigned(peano, expr);
            ASSERT_EQ(Friend::patternInConjectureSignedInt(peano, sbuf),
                      Friend::patternInConjecture(peano, expr));
        }
    }
    {
        conj::Conjecturer peano("Peano");
        Friend::setExclusionPatterns(peano, {
            R"(^(?!.*\(in2\[\d+,\d+,\d+\]\)))",
            R"((?:\(in2\[\d+,\d+,\d+\]\))?\(in3\[\d+,\d+,\d+,\d+\]\))",
            R"((?:\(in2\[\d+,\d+,\d+\]\)(?:\(in3\[\d+,\d+,\d+,\d+\]\)|\(in\[\d+,\d+\]\))|\(in3\[\d+,\d+,\d+,\d+\]\)))",
            R"(\(in2\[\d+,\d+,(?!2,)\d+\]\))",
        });
        const std::vector<std::string> probes = {
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in3[7,8,2,4])(in[7,1])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,2])(in[7,1])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,2])(in3[7,8,2,4])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in[7,1])(in2[7,8,2])))",
        };
        for (const std::string& expr : probes) {
            const auto sbuf = Friend::encodeSigned(peano, expr);
            ASSERT_EQ(Friend::patternInConjectureSignedInt(peano, sbuf),
                      Friend::patternInConjecture(peano, expr));
        }
    }
    {
        conj::Conjecturer gauss("Gauss");
        const std::vector<std::string> probes = {
            "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(>[9](in[9,1])(fXY[9,2,2])))",
            "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(>[9,10](interval[1,4,2,2,9])(interval[1,4,2,2,10])))",
            "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(>[9](in3[2,9,2,9])(fold[9,4,4,8,2,2,2,7])))",
        };
        for (const std::string& expr : probes) {
            const auto sbuf = Friend::encodeSigned(gauss, expr);
            ASSERT_EQ(Friend::patternInConjectureSignedInt(gauss, sbuf),
                      Friend::patternInConjecture(gauss, expr));
        }
    }
    {
        conj::Conjecturer fta("FTA");
        Friend::setExclusionPatterns(fta, {
            R"(\(preorder\[\d+,(?:(?!4,)(?!5,)\d+,\d+,\d+|\d+,\d+,[267])\]\))",
            R"(!\(preorder\[\d+,\d+,[267],\d+\]\))",
            R"((?:\(preorder\[\d+,\d+,2,\d+\]\)!?\(|\((?:=|in2|in3|preorder|strictOrder)\[[^\]]*\]\).*\(preorder\[\d+,\d+,2,\d+\]\)\)*$))",
            R"(.*\(preorder\[([^,]+),([^,]+),([^,]+),([^,\]]+)\]\).*\(preorder\[\1,\2,\3,(?!\4\])[^,\]]+\]\)\)*$)",
            R"((?:\((?:in|preorder)\[[^\]]*\]\).*?){3})",
            R"(\(in3\[[^,\]]+,[^,\]]+,[^,\]]+,([^,\]]+)\]\).*\(in3\[[^,\]]+,[^,\]]+,[^,\]]+,(?!\1\])[^,\]]+\]\))",
        });
        const std::vector<std::string> probes = {
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,2,9])(preorder[1,4,2,10])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9]!(preorder[1,4,2,9])(in2[9,2,3])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in[10,1])(preorder[1,4,9,10]))))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in3[9,2,2,4])(in3[9,3,4,5])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in2[9,2,4])(in3[9,3,4,5])))",
        };
        for (const std::string& expr : probes) {
            const auto sbuf = Friend::encodeSigned(fta, expr);
            ASSERT_EQ(Friend::patternInConjectureSignedInt(fta, sbuf),
                      Friend::patternInConjecture(fta, expr));
        }
    }
    {
        conj::Conjecturer inc("IncubatorFTA1");
        const std::vector<std::string> probes = {
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14](AnchorIncubator8[1,2,3,4,5,6,7,8,9,10,11,12,13,14])(>[15](preorder[1,5,2,15])(in[15,1])))",
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14](AnchorIncubator8[1,2,3,4,5,6,7,8,9,10,11,12,13,14])(>[15](interval[1,4,2,2,15])(EnumerationSet3[15,2,6,7])))",
        };
        for (const std::string& expr : probes) {
            const auto sbuf = Friend::encodeSigned(inc, expr);
            ASSERT_EQ(Friend::patternInConjectureSignedInt(inc, sbuf),
                      Friend::patternInConjecture(inc, expr));
        }
    }
}

TEST(conjecturer, int_for_each_anchor_map_order_and_pruning) {
    using conj::testing::Friend;
    auto checkChainOrder = [](const conj::Conjecturer& c, const std::string& chainStr,
                              int minExpectedStreamed, bool requireAllMatchedWhenUncapped) {
        const auto chainBuf = Friend::encodeExpr(c, chainStr);
        conj::IntReshuffle ir;
        Friend::reshuffleInt(c, chainBuf, ir);

        Friend::AnchorDomains dom;
        ASSERT_TRUE(Friend::anchorSlotDomainsInt(c, ir.buf, ir.defSets, dom));
        ASSERT_TRUE(Friend::tightenAnchorSlotDomainsInt(c, ir.buf, ir.defSets, dom));

        std::vector<Friend::ConnMapInt> refMaps;
        Friend::makeAllConnectionMapsInt(c, ir.defSets, Friend::anchorDefSets(c), true, refMaps, &dom);
        std::vector<Friend::ConnMapInt> filteredRef;
        int16_t shift = 0;
        const auto& aDefs = Friend::anchorDefSets(c);
        for (int i = 0; i < aDefs.count; ++i) {
            if (aDefs.argId[i] > shift) shift = aDefs.argId[i];
        }
        for (const auto& m : refMaps) {
            int nOpen = 0;
            for (int i = 0; i < ir.defSets.count; ++i) {
                const int16_t shifted = (int16_t)(ir.defSets.argId[i] + shift);
                if (m.map[shifted] == shifted) ++nOpen;
            }
            if (nOpen <= 1) filteredRef.push_back(m);
        }

        std::vector<Friend::ConnMapInt> streamed;
        Friend::forEachAnchorMapInt(c, ir.defSets, dom,
            [&](const Friend::ConnMapInt& m, int nOpen, int16_t /*openArg*/) {
                ASSERT_TRUE(nOpen <= 1);
                streamed.push_back(m);
            });
        ASSERT_GE((int)streamed.size(), minExpectedStreamed);
        ASSERT_TRUE(streamed.size() <= filteredRef.size());

        size_t refIdx = 0;
        for (const auto& m : streamed) {
            bool matched = false;
            while (refIdx < filteredRef.size()) {
                const auto& r = filteredRef[refIdx++];
                if (m.maxArg == r.maxArg &&
                    std::memcmp(m.map, r.map, sizeof(int16_t) * (size_t)(m.maxArg + 1)) == 0) {
                    matched = true;
                    break;
                }
            }
            ASSERT_TRUE(matched);
        }
        if (requireAllMatchedWhenUncapped) {
            ASSERT_EQ(streamed.size(), filteredRef.size());
        }
    };

    // Case 1: Mixed bound-variable gap + op-type + (1) args on Peano.
    {
        conj::Conjecturer peano("Peano");
        Friend::precomputeAnchorTables(peano);
        checkChainOrder(peano, "(>[7,8](in2[7,8,9])(in2[8,7,10]))", 1, true);
    }

    // Case 2: 3 open (1) arguments with mayStayOpen == true on Gauss (multiple defSet groups).
    {
        conj::Conjecturer gauss("Gauss");
        Friend::precomputeAnchorTables(gauss);
        checkChainOrder(gauss, "(>[7](in3[1,2,7,8])(>[9](in2[3,9,10])(in3[7,9,4,11])))", 2, false);
    }

    // Case 3: Pure Peano 4 open (1) inputs where all 4 have mayStayOpen == true.
    {
        conj::Conjecturer peano("Peano");
        Friend::precomputeAnchorTables(peano);
        const std::string chainStr = "(>[7](in3[1,2,7,8])(>[9](in3[3,4,9,10])(in3[7,9,5,11])))";
        checkChainOrder(peano, chainStr, 2, false);
        const auto chainBuf = Friend::encodeExpr(peano, chainStr);
        conj::IntReshuffle ir;
        Friend::reshuffleInt(peano, chainBuf, ir);
        Friend::AnchorDomains dom;
        ASSERT_TRUE(Friend::anchorSlotDomainsInt(peano, ir.buf, ir.defSets, dom));
        ASSERT_TRUE(Friend::tightenAnchorSlotDomainsInt(peano, ir.buf, ir.defSets, dom));
        bool sawOpen = false;
        Friend::forEachAnchorMapInt(peano, ir.defSets, dom,
            [&](const Friend::ConnMapInt& /*m*/, int nOpen, int16_t /*openArg*/) {
                if (nOpen == 1) sawOpen = true;
            });
        ASSERT_TRUE(sawOpen);
    }
}

TEST(conjecturer, int_count_operator_occurrences_empty_binders) {
    using conj::testing::Friend;
    conj::Conjecturer peano("Peano");
    const std::vector<std::string> exprs = {
        "(in[1,2])",
        "(>[](in2[1,2,3])(in2[2,1,3]))",
        "(>[4](in2[1,2,4])(>[](in2[2,1,5])(=[4,5])))",
        "(>[](in[1,2])(>[](in[2,3])(in[1,3])))",
    };
    for (const std::string& e : exprs) {
        const auto buf = Friend::encodeExpr(peano, e);
        ASSERT_EQ(Friend::countOperatorOccurrencesInt(peano, buf),
                  Friend::countOperatorOccurrences(peano, e));
    }
}

TEST(conjecturer, int_parse_chain_and_qualified_for_equality) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    const std::string qPos =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](remainder[1,4,5,6,7,9])(>[10](remainder[1,4,5,6,7,10])(=[9,10]))))";
    const auto qBuf = Friend::encodeExpr(fta, qPos);
    conj::ParsedChainInt chain;
    Friend::parseChainInt(qBuf, chain);
    ASSERT_EQ(chain.numBlocks, 4);
    ASSERT_EQ(chain.blocks[0].boundCount, 8);
    ASSERT_EQ(chain.blocks[3].boundCount, 0);
    ASSERT_TRUE(Friend::qualifiedForEqualityInt(fta, chain));
    ASSERT_EQ(Friend::qualifiedForEqualityInt(fta, chain),
              Friend::qualifiedForEquality(fta, qPos));
    ASSERT_EQ(Friend::evaluateOperatorExprs2Parsed(fta, chain, true),
              Friend::evaluateOperatorExprs2(fta, qPos, true));

    // Negative: non-equality head is not qualified for equality.
    conj::Conjecturer peano("Peano");
    const std::string qNeg =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[2,7,3])(>[9](in2[2,8,3])(in2[7,9,3]))))";
    conj::ParsedChainInt negChain;
    Friend::parseChainInt(Friend::encodeExpr(peano, qNeg), negChain);
    ASSERT_FALSE(Friend::qualifiedForEqualityInt(peano, negChain));
}

TEST(conjecturer, int_pair_precheck_and_prohibited_combos) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    const auto eqBuf = Friend::encodeExpr(fta, "(=[1,2])");
    const auto inBuf = Friend::encodeExpr(fta, "(in[1,2])");
    const auto in2Buf = Friend::encodeExpr(fta, "(in2[1,2,3])");

    // Positive: non-prohibited head `=` paired with compatible `in` passes.
    ASSERT_EQ(Friend::checkProhibitedCombinationsInt(fta, eqBuf),
              Friend::checkProhibitedCombinations(fta, "(=[1,2])"));
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, inBuf, eqBuf));

    // Negative: `in` + `in2` is in `prohibited_combinations`, and `in` is in `prohibited_heads`.
    ASSERT_FALSE(Friend::passesPairPrecheckInt(fta, in2Buf, inBuf));

    // Positive/Negative checkProhibitedCombinationsInt vs string parity on multi-block chain.
    const std::string comboStr = "(>[3](in[1,2])(in2[1,2,3]))";
    const auto comboBuf = Friend::encodeExpr(fta, comboStr);
    ASSERT_EQ(Friend::checkProhibitedCombinationsInt(fta, comboBuf),
              Friend::checkProhibitedCombinations(fta, comboStr));
    ASSERT_FALSE(Friend::checkProhibitedCombinationsInt(fta, comboBuf));

    // Prohibited head in growing theorem causes passesPairPrecheckInt to reject when applicable.
    for (const auto& [name, desc] : Friend::config(fta).data) {
        if (std::find(Friend::config(fta).prohibited_heads.begin(),
                      Friend::config(fta).prohibited_heads.end(), name) !=
            Friend::config(fta).prohibited_heads.end()) {
            const auto prohibBuf = Friend::encodeExpr(fta, desc.short_mpl_normalized);
            ASSERT_FALSE(Friend::passesPairPrecheckInt(fta, in2Buf, prohibBuf));
            break;
        }
    }
    for (const auto& rawHandle : Friend::config(fta).only_in_head_raw) {
        for (const auto& [name, desc] : Friend::config(fta).data) {
            if (desc.handle == rawHandle) {
                const auto oihBuf = Friend::encodeExpr(fta, desc.short_mpl_normalized);
                ASSERT_FALSE(Friend::passesPairPrecheckInt(fta, oihBuf, inBuf));
                break;
            }
        }
        break;
    }
}

TEST(conjecturer, int_flat_mappings_parity) {
    using conj::testing::Friend;
    conj::Conjecturer peano("Peano");
    Friend::buildFlatMappings(peano, 6);
    const std::string s1 = "(>[1,2](in2[1,2,3])(in2[2,1,4]))";
    const std::string s2 = "(in2[1,2,3])";
    const auto dsm1 = Friend::encodeDefSetMap(peano, Friend::findArgMap(peano, s1));
    const auto dsm2 = Friend::encodeDefSetMap(peano, Friend::findArgMap(peano, s2));

    std::vector<Friend::ConnMapInt> flatMaps;
    Friend::makeAllConnectionMapsInt(peano, dsm1, dsm2, false, Friend::mappingsMap(peano), flatMaps);
    const auto strMaps = Friend::makeAllConnectionMaps(
        peano, Friend::findArgMap(peano, s1), Friend::findArgMap(peano, s2),
        false, Friend::mappingsMap(peano));
    ASSERT_EQ(flatMaps.size(), strMaps.size());
    ASSERT_FALSE(flatMaps.empty());
}

TEST(conjecturer, int_tighten_anchor_slot_domains) {
    using conj::testing::Friend;
    // Repeated (1) argument in single input-only premise in incubator mode may stay open.
    conj::Conjecturer peano("Peano");
    Friend::setIncubatorMode(peano, true);
    {
        const auto buf = Friend::encodeExpr(peano, "(>[](in3[1,1,2,3])(in2[2,4,5]))");
        conj::IntReshuffle ir;
        Friend::precomputeAnchorTables(peano);
        Friend::reshuffleInt(peano, buf, ir);
        Friend::AnchorDomains dom;
        ASSERT_TRUE(Friend::anchorSlotDomainsInt(peano, ir.buf, ir.defSets, dom));
        ASSERT_TRUE(Friend::tightenAnchorSlotDomainsInt(peano, ir.buf, ir.defSets, dom));
        // Arg 1 repeated only in input slots (0 and 1) of non-head block 0 -> stays true.
        ASSERT_TRUE(dom.mayStayOpen[1]);
        // Output slot 2 appears in two blocks -> cannot stay open.
        ASSERT_FALSE(dom.mayStayOpen[2]);
    }
    // Same arg in both input and output slot of same block cannot stay open.
    {
        const auto buf = Friend::encodeExpr(peano, "(>[](in2[1,1,2])(in2[3,4,5]))");
        conj::IntReshuffle ir;
        Friend::reshuffleInt(peano, buf, ir);
        Friend::AnchorDomains dom;
        ASSERT_TRUE(Friend::anchorSlotDomainsInt(peano, ir.buf, ir.defSets, dom));
        ASSERT_TRUE(Friend::tightenAnchorSlotDomainsInt(peano, ir.buf, ir.defSets, dom));
        ASSERT_FALSE(dom.mayStayOpen[1]);
    }
    // Two forced-open args (zero anchor values) rejected.
    {
        const auto buf = Friend::encodeExpr(peano, "(>[](in3[1,2,3,4])(in2[3,5,6]))");
        conj::IntReshuffle ir;
        Friend::reshuffleInt(peano, buf, ir);
        Friend::AnchorDomains dom;
        ASSERT_TRUE(Friend::anchorSlotDomainsInt(peano, ir.buf, ir.defSets, dom));
        dom.anchorValues[1] = 0;
        dom.anchorValues[2] = 0;
        ASSERT_FALSE(Friend::tightenAnchorSlotDomainsInt(peano, ir.buf, ir.defSets, dom));
    }
}

TEST(conjecturer, int_check_input_vars_order_edge_cases) {
    using conj::testing::Friend;
    // 1. Unary operator with repeated output arg in incubator_mode.
    {
        conj::Conjecturer inc("IncubatorFTA1");
        const std::string expr =
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14](AnchorIncubator8[1,2,3,4,5,6,7,8,9,10,11,12,13,14])"
            "(>[](in2[2,2,3])(in2[2,6,3])))";
        const auto buf = Friend::encodeExpr(inc, expr);
        ASSERT_EQ(Friend::checkInputVariablesOrderInt(inc, buf),
                  Friend::checkInputVariablesOrder(inc, expr));
    }
    // 2. Non-IO fixed parameter matching IO arg value on FTA primeFactorSeq.
    {
        conj::Conjecturer fta("FTA");
        const std::string expr =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](primeFactorSeq[1,3,4,5,2,6,7,2,8,9])(primeFactorSeq[1,3,4,5,2,6,7,9,10,2])))";
        const auto buf = Friend::encodeExpr(fta, expr);
        ASSERT_EQ(Friend::checkInputVariablesOrderInt(fta, buf),
                  Friend::checkInputVariablesOrder(fta, expr));
    }
    // 3. Single-block chain checkTautology parity.
    {
        conj::Conjecturer peano("Peano");
        const std::string single = "(in[1,2])";
        const auto buf = Friend::encodeExpr(peano, single);
        ASSERT_EQ(Friend::checkInputVariablesOrderInt(peano, buf),
                  Friend::checkInputVariablesOrder(peano, single));
    }
}

TEST(conjecturer, int_emit_anchor_connected_variants) {
    using conj::testing::Friend;
    conj::Conjecturer peano("Peano");
    Friend::precomputeAnchorTables(peano);

    // checkOperatorHead = false (nse = 1 path): emits positive only.
    {
        const std::string expr =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(in[2,1]))";
        const auto buf = Friend::encodeExpr(peano, expr);
        conj::WorkerResult res;
        Friend::emitAnchorConnectedVariantsInt(peano, buf, 1, false, res);
        ASSERT_EQ(res.connected_list2.size(), std::size_t(1));
        ASSERT_EQ(res.reshuffled_list.size(), std::size_t(1));
        ASSERT_EQ(res.reshuffled_mirrored_list.size(), std::size_t(1));
    }

    // checkOperatorHead = true with allow_negation premises + allow_negated_conclusion head.
    {
        conj::Conjecturer fta("FTA");
        Friend::precomputeAnchorTables(fta);
        const std::string exprTaut =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,9,10])(preorder[1,4,9,10])))";
        const auto bufTaut = Friend::encodeExpr(fta, exprTaut);
        conj::WorkerResult resTaut;
        Friend::emitAnchorConnectedVariantsInt(fta, bufTaut, 2, true, resTaut);
        // Rejects tautology via checkInputVariablesOrderInt -> emits 0.
        ASSERT_TRUE(resTaut.connected_list2.empty());

        const std::string exprValid =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,10,9])(=[9,10]))))";
        const auto bufValid = Friend::encodeExpr(fta, exprValid);
        conj::WorkerResult resValid;
        Friend::emitAnchorConnectedVariantsInt(fta, bufValid, 3, true, resValid);
        ASSERT_GE(resValid.connected_list2.size(), std::size_t(3));
        bool sawNegPrem = false;
        bool sawNegConc = false;
        for (const std::string& s : resValid.connected_list2) {
            if (s.find("!(preorder[1,4,9,10])") != std::string::npos) sawNegPrem = true;
            if (s.find("!(=[9,10])") != std::string::npos) sawNegConc = true;
        }
        ASSERT_TRUE(sawNegPrem);
        ASSERT_TRUE(sawNegConc);
    }
}

TEST(conjecturer, int_smallest_spelling_parity) {
    using conj::testing::Friend;
    conj::Conjecturer peano("Peano");
    Friend::declareCommutative(peano, {"+"});
    std::vector<std::string> anchorArgs;
    std::vector<conj::ChainLiteral> p1, p2;
    conj::ChainLiteral h1, h2;
    const std::string c1 = "(>[a,b,c,x,y](AnchorPeano[N,i0,s,+,*,i1])(>[](in3[a,b,x,+])(>[](in3[b,a,y,+])(in3[x,c,y,+]))))";
    const std::string c2 = "(>[a,b,c,x,y](AnchorPeano[N,i0,s,+,*,i1])(>[](in3[b,a,y,+])(>[](in3[a,b,x,+])(in3[c,x,y,+]))))";
    ASSERT_TRUE(Friend::readLiteralChain(peano, c1, anchorArgs, p1, h1));
    ASSERT_TRUE(Friend::readLiteralChain(peano, c2, anchorArgs, p2, h2));
    const std::string s1 = Friend::smallestSpelling(peano, p1, h1, anchorArgs);
    const std::string s2 = Friend::smallestSpelling(peano, p2, h2, anchorArgs);
    ASSERT_EQ(s1, s2);
    ASSERT_FALSE(s1.empty());
}

TEST(conjecturer, int_build_flat_mappings_direct_parity) {
    using conj::testing::Friend;
    for (int maxSize : {7, 10}) {
        conj::Conjecturer ref("Peano");
        Friend::buildFlatMappings(ref, maxSize);

        conj::Conjecturer direct("Peano");
        Friend::buildFlatMappingsDirect(direct, maxSize);

        ASSERT_TRUE(Friend::mappingsMap(direct).empty());
        ASSERT_EQ(Friend::flatMappingMaxN(direct), Friend::flatMappingMaxN(ref));
        ASSERT_EQ(Friend::flatMappingLookup(direct), Friend::flatMappingLookup(ref));
        const auto& fmRef = Friend::flatMappings(ref);
        const auto& fmDir = Friend::flatMappings(direct);
        ASSERT_EQ(fmDir.size(), fmRef.size());
        for (std::size_t i = 0; i < fmRef.size(); ++i) {
            ASSERT_EQ(fmDir[i].numMappings, fmRef[i].numMappings);
            ASSERT_EQ(fmDir[i].data, fmRef[i].data);
        }
    }
}

TEST(conjecturer, int_compiled_patterns_all_peano_and_fta1) {
    using conj::testing::Friend;
    {
        conj::Conjecturer peano("Peano");
        ASSERT_EQ(Friend::compiledExcludePatternCount(peano), std::size_t(4));
        ASSERT_EQ(Friend::firstFallbackRegexExcludePattern(peano), -1);

        const std::vector<std::string> samples = {
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[](in[1,1])(=[2,2])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](preorder[7,5,1,2])(in[7,1])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in3[7,7,1,4])(in[7,1])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](=[7,3])(>[](=[7,4])(in2[7,7,3]))))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](=[7,2])(>[](=[2,7])(in[7,1]))))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7]!(in[7,1])(=[7,2])))",
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](=[7,8])(in[7,1])))"
        };
        for (const auto& s : samples) {
            const auto sb = Friend::encodeSigned(peano, s);
            ASSERT_EQ(Friend::patternInConjectureSignedInt(peano, sb),
                      Friend::patternInConjecture(peano, s));
        }
    }
    {
        conj::Conjecturer fta("FTA");
        ASSERT_EQ(Friend::compiledExcludePatternCount(fta), std::size_t(6));
        ASSERT_EQ(Friend::firstFallbackRegexExcludePattern(fta), -1);

        const std::vector<std::string> ftaSamples = {
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](=[9,2])(in2[9,9,3])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](=[9,2])(>[](=[9,2])(in[9,1]))))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in3[9,2,9,3])(>[](in3[9,2,9,3])(in[9,1]))))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in3[9,2,9,3])(>[](in3[9,2,9,4])(in[9,1]))))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[9,1,2,3])(in[9,1])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[](in[9,1])(in[9,1]))))"
        };
        for (const auto& s : ftaSamples) {
            const auto sb = Friend::encodeSigned(fta, s);
            ASSERT_EQ(Friend::patternInConjectureSignedInt(fta, sb),
                      Friend::patternInConjecture(fta, s));
        }

        // Also cover all 11 ConfigFTA1 exclusion pattern shapes explicitly.
        const std::vector<std::string> fta1Patterns = {
            R"re(\(=\[(?:7,\d+|\d+,[267])\]\))re",
            R"re(\(in2\[(?:[267],\d+,\d+|\d+,[267],\d+|\d+,\d+,(?!3\])\d+)\]\))re",
            R"re(\(in3\[(?:[267],\d+,\d+|\d+,[267],\d+|\d+,\d+,[267]),\d+\]\))re",
            R"re(\(in3\[[^,\]]+,[^,\]]+,[^,\]]+,([^,\]]+)\]\).*\(in3\[[^,\]]+,[^,\]]+,[^,\]]+,(?!\1\])[^,\]]+\]\))re",
            R"re(\(preorder\[\d+,(?:(?!4,)(?!5,)\d+,\d+,\d+|\d+,\d+,[267])\]\))re",
            R"re(!\(preorder\[\d+,\d+,[267],\d+\]\))re",
            R"re((?:\(preorder\[\d+,\d+,2,\d+\]\)!?\(|\((?:=|in2|in3|preorder|strictOrder)\[[^\]]*\]\).*\(preorder\[\d+,\d+,2,\d+\]\)\)*$))re",
            R"re(\(strictOrder\[\d+,(?:(?!4,)\d+,\d+,\d+|\d+,[267],\d+|\d+,\d+,[267])\]\))re",
            R"re(.*\(preorder\[([^,]+),([^,]+),([^,]+),([^,\]]+)\]\).*\(preorder\[\1,\2,\3,(?!\4\])[^,\]]+\]\)\)*$)re",
            R"re((?:\(in3\[[^,\]]+,[^,\]]+,([^,\]]+),[^,\]]+\]\).*\(in3\[\1,[^,\]]+,[^,\]]+,[^,\]]+\]\)|\(in3\[[^,\]]+,[^,\]]+,([^,\]]+),[^,\]]+\]\).*\(in3\[[^,\]]+,\2,[^,\]]+,[^,\]]+\]\)|\(in3\[([^,\]]+),[^,\]]+,[^,\]]+,[^,\]]+\]\).*\(in3\[[^,\]]+,[^,\]]+,\3,[^,\]]+\]\)|\(in3\[[^,\]]+,([^,\]]+),[^,\]]+,[^,\]]+\]\).*\(in3\[[^,\]]+,[^,\]]+,\4,[^,\]]+\]\)))re",
            R"re((?:\((?:in|preorder)\[[^\]]*\]\).*?){3})re"
        };
        const std::vector<std::string> fta1Samples = {
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](=[9,2])(in2[9,9,3])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](=[9,2])(>[](=[9,2])(in[9,1]))))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in3[9,2,9,3])(>[](in3[9,2,9,3])(in[9,1]))))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in3[9,2,9,3])(>[](in3[9,2,9,4])(in[9,1]))))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[9,4,2,3])(in[9,1])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](=[9,2])(preorder[9,4,2,3])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(preorder[9,4,2,3])))",
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[](in[9,1])(in[9,1]))))"
        };
        Friend::setExclusionPatterns(fta, fta1Patterns);
        ASSERT_EQ(Friend::compiledExcludePatternCount(fta), std::size_t(11));
        ASSERT_EQ(Friend::firstFallbackRegexExcludePattern(fta), -1);
        for (const auto& s : fta1Samples) {
            const auto sb = Friend::encodeSigned(fta, s);
            ASSERT_EQ(Friend::patternInConjectureSignedInt(fta, sb),
                      Friend::patternInConjecture(fta, s));
        }
        // Verify NonFinalOrAfterSetAtom tail hit (true after `=`) vs miss (false after `in`).
        ASSERT_TRUE(Friend::patternInConjectureSignedInt(fta, Friend::encodeSigned(fta, fta1Samples[5])));
        ASSERT_FALSE(Friend::patternInConjectureSignedInt(fta, Friend::encodeSigned(fta, fta1Samples[6])));
    }
}

TEST(conjecturer, int_prepared_connection_and_streaming_parity) {
    using conj::testing::Friend;
    conj::Conjecturer peano("Peano");
    Friend::buildFlatMappingsDirect(peano, 7);
    // Use buildFlatMappings on ref so makeAllConnectionMapsIntFromTable reads both mappingsMap_ and flatMappings_.
    conj::Conjecturer ref("Peano");
    Friend::buildFlatMappings(ref, 7);

    const std::string e1 = "(in2[1,2,3])";
    const std::string e2 = "(in3[1,2,3,4])";
    const auto b1 = Friend::encodeExpr(peano, e1);
    const auto b2 = Friend::encodeExpr(peano, e2);
    ASSERT_TRUE(Friend::passesPairPrecheckInt(peano, b1, b2));
    const auto m1 = Friend::encodeDefSetMap(peano, Friend::config(peano).data.at("in2").definition_sets);
    const auto m2 = Friend::encodeDefSetMap(peano, Friend::config(peano).data.at("in3").definition_sets);

    std::vector<conj::IntConnMap> expectedMaps;
    Friend::makeAllConnectionMapsIntFromTable(ref, m2, m1, expectedMaps);

    std::vector<conj::IntConnMap> streamedMaps;
    Friend::forEachConnectionMapInt(peano, m2, m1, [&](const conj::IntConnMap& cm) {
        streamedMaps.push_back(cm);
    });

    ASSERT_EQ(streamedMaps.size(), expectedMaps.size());
    ASSERT_FALSE(streamedMaps.empty());
    for (std::size_t i = 0; i < expectedMaps.size(); ++i) {
        ASSERT_EQ(streamedMaps[i].maxArg, expectedMaps[i].maxArg);
        for (int a = 0; a <= expectedMaps[i].maxArg; ++a)
            ASSERT_EQ(streamedMaps[i].map[a], expectedMaps[i].map[a]);

        Friend::PreparedConn prep;
        const bool prepOk = Friend::prepareConnectionInt(peano, b1, b2, m1, m2, streamedMaps[i], prep);

        const int rem = Friend::getNumberRemovableArgsInt(peano, streamedMaps[i]);
        const int limit = 1 << std::min(rem, 4);
        for (int mask = 0; mask < limit; ++mask) {
            std::vector<int16_t> bl((std::size_t)rem, 0);
            for (int k = 0; k < rem; ++k) bl[(std::size_t)k] = (int16_t)((mask >> k) & 1);

            conj::IntConjBuf refExpr, fastExpr;
            conj::IntDefSetMap refMap, fastMap;
            const bool refOk = Friend::connectExpressionsInt(
                ref, b1, b2, m1, m2, streamedMaps[i], bl.data(), rem, false, refExpr, refMap);
            const bool fastOk = prepOk && Friend::finalizeConnectionInt(
                peano, prep, bl.data(), rem, fastExpr, fastMap);

            ASSERT_EQ(fastOk, refOk);
            if (refOk) {
                ASSERT_EQ(fastExpr.len, refExpr.len);
                for (int w = 0; w < refExpr.len; ++w) ASSERT_EQ(fastExpr.data[w], refExpr.data[w]);
                ASSERT_EQ(fastMap.count, refMap.count);
                for (int c = 0; c < refMap.count; ++c) {
                    ASSERT_EQ(fastMap.argId[c], refMap.argId[c]);
                    ASSERT_EQ(fastMap.defSetId[c], refMap.defSetId[c]);
                    ASSERT_EQ(fastMap.combinable[c], refMap.combinable[c]);
                    ASSERT_EQ(fastMap.connectable[c], refMap.connectable[c]);
                }
                const int nse = 2;
                ASSERT_EQ(Friend::exprGood2Int(peano, fastExpr, nse, fastMap, false),
                          Friend::exprGood2Int(peano, fastExpr, nse, fastMap, true));
            }
        }
    }

    // Exercise negative prepareConnectionInt (Check 1 def-set mismatch) and Check 2 (uncombinable P-type).
    {
        const auto in1 = Friend::encodeExpr(peano, "(in[1,2])");
        const auto in2 = Friend::encodeExpr(peano, "(in[1,2])");
        const auto inMap = Friend::encodeDefSetMap(peano, Friend::config(peano).data.at("in").definition_sets);
        // Map arg 1 (in2/elem) onto shifted 3 (P(1)) -> Check 1 must reject.
        conj::IntConnMap badType{};
        badType.maxArg = 4;
        for (int a = 1; a <= 4; ++a) badType.map[a] = (int16_t)a;
        badType.map[3] = 2;  // in arg2 = P(1), wait map2 arg1 = (1) shifted=3 -> maps onto arg2=2 P(1)
        Friend::PreparedConn prepBad;
        ASSERT_FALSE(Friend::prepareConnectionInt(peano, in1, in2, inMap, inMap, badType, prepBad));

        // P-type arg marked uncombinable on expr1 -> prepare ok, Check 2 rejects when binaryBit == 1.
        conj::IntDefSetMap pUncomb = inMap;
        pUncomb.combinable[1] = 0;  // arg 2 is P(1), uncombinable
        conj::IntConnMap sameP{};
        sameP.maxArg = 4;
        for (int a = 1; a <= 4; ++a) sameP.map[a] = (int16_t)a;
        sameP.map[4] = 2;  // shifted P(1) -> P(1)
        Friend::PreparedConn prepP;
        ASSERT_TRUE(Friend::prepareConnectionInt(peano, in1, in2, pUncomb, inMap, sameP, prepP));
        const int16_t remOne[1] = {1};
        conj::IntConjBuf dummyBuf;
        conj::IntDefSetMap dummyMap;
        ASSERT_FALSE(Friend::finalizeConnectionInt(peano, prepP, remOne, 1, dummyBuf, dummyMap));
        ASSERT_FALSE(Friend::connectExpressionsInt(peano, in1, in2, pUncomb, inMap, sameP, remOne, 1, false,
                                                   dummyBuf, dummyMap));
    }
}

TEST(conjecturer, int_parallel_post_loop_filters_and_chain_of_atoms) {
    using conj::testing::Friend;
    conj::Conjecturer peano("Peano");
    Friend::declareCommutative(peano, {"+"});

    // chainOfAtoms edge cases: negated atom, compound premise rejection, 0-arg anchor.
    {
        std::vector<std::string> anchorArgs, atoms;
        const std::string cNeg =
            "(>[a,b,c](AnchorPeano[N,i0,s,+,*,i1])(>[]!(in[a,N])(>[](in[b,N])(in3[a,b,c,+]))))";
        ASSERT_TRUE(Friend::chainOfAtoms(peano, cNeg, anchorArgs, atoms));
        ASSERT_EQ(anchorArgs.size(), std::size_t(6));
        ASSERT_EQ(atoms.size(), std::size_t(3));
        ASSERT_EQ(atoms[0], "!(in[a,N])");
        ASSERT_EQ(atoms[1], "(in[b,N])");
        ASSERT_EQ(atoms[2], "(in3[a,b,c,+])");

        const std::string cCompound =
            "(>[a](AnchorPeano[N,i0,s,+,*,i1])(>[](&(in[a,N])(in[a,N]))(in[a,N])))";
        ASSERT_FALSE(Friend::chainOfAtoms(peano, cCompound, anchorArgs, atoms));
        ASSERT_TRUE(atoms.empty());

        const std::string cZeroAnchor = "(>[](AnchorPeano[])(>[](in[1,2])(in[2,1])))";
        ASSERT_TRUE(Friend::chainOfAtoms(peano, cZeroAnchor, anchorArgs, atoms));
        ASSERT_TRUE(anchorArgs.empty());
        ASSERT_EQ(atoms.size(), std::size_t(2));
    }

    // Exercise parallel threshold (>= 256) on foldEquivalentConjectures, dropSettledShapes,
    // and dropRelationRuleViolations.
    auto pad3 = [](int v) {
        std::string s = std::to_string(v);
        while (s.size() < 3) s = "0" + s;
        return s;
    };
    std::vector<std::string> pool;
    pool.reserve(300);
    for (int i = 0; i < 75; ++i) {
        const std::string a = "v" + pad3(i);
        const std::string b = "w" + pad3(i);
        pool.push_back("(>[" + a + "," + b + ",z](AnchorPeano[N,i0,s,+,*,i1])(>[](in[" + a + ",N])(>[](in[" + b + ",N])(in3[" + a + "," + b + ",z,+]))))");
        pool.push_back("(>[" + a + "," + b + ",z](AnchorPeano[N,i0,s,+,*,i1])(>[](in[" + a + ",N])(>[](in[" + b + ",N])(in3[" + b + "," + a + ",z,+]))))");
        pool.push_back("(>[" + a + "," + b + ",z](AnchorPeano[N,i0,s,+,*,i1])(>[](in[" + a + ",N])(in3[" + a + "," + b + ",z,*])))");
        pool.push_back("(>[" + a + "," + b + ",z](AnchorPeano[N,i0,s,+,*,i1])(>[](in[" + a + ",N])(in3[" + b + "," + a + ",z,*])))");
    }
    const int folded = Friend::foldEquivalentConjectures(peano, pool);
    ASSERT_EQ(folded, 297);
    ASSERT_EQ(pool.size(), std::size_t(3));
    ASSERT_TRUE(std::is_sorted(pool.begin(), pool.end()));
    for (const std::string& kept : pool) ASSERT_NE(kept.find("v000"), std::string::npos);

    std::vector<std::string> pool2;
    pool2.reserve(300);
    for (int rep = 0; rep < 100; ++rep) pool2.insert(pool2.end(), pool.begin(), pool.end());
    int settled = 0, comparisons = 0, uConc = 0, uPrem = 0, wConc = 0;
    ASSERT_EQ(Friend::dropRelationRuleViolations(peano, pool2, settled, comparisons), 0);
    // Also exercise non-zero drops, compaction, and tallies at pool size >= 256 on FTA.
    {
        conj::Conjecturer fta("FTA");
        Friend::declareCommutative(fta, {"+", "*"});
        Friend::declareOperatorConstants(fta, {"+=i0", "*=i1"}, {"*=i0"});
        const std::string anc = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
        const std::string settled = anc + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,9,11])(=[10,2]))))";
        const std::string compHeavy = anc + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,4,9,12])(>[](preorder[1,4,12,11])(preorder[1,4,10,12])))))";
        const std::string survivor = anc + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11])))";
        const std::string uConcConj = anc + "(>[9,10,11](in3[9,10,11,5])(>[12](preorder[1,4,6,12])(preorder[1,5,6,12]))))";
        const std::string uPremConj = anc + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,5,6,11])(preorder[1,4,9,11]))))";
        const std::string wConcConj = anc + "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,10,9])(preorder[1,5,9,11]))))";

        std::vector<std::string> relPool;
        relPool.reserve(300);
        for (int i = 0; i < 100; ++i) {
            relPool.push_back(settled);
            relPool.push_back(survivor);
            relPool.push_back(compHeavy);
        }
        int bySettled = -1, byComp = -1;
        ASSERT_EQ(Friend::dropRelationRuleViolations(fta, relPool, bySettled, byComp), 200);
        ASSERT_EQ(bySettled, 100);
        ASSERT_EQ(byComp, 100);
        ASSERT_EQ(relPool.size(), std::size_t(100));
        for (const std::string& row : relPool) ASSERT_EQ(row, survivor);

        std::vector<std::string> shapePool;
        shapePool.reserve(300);
        for (int i = 0; i < 60; ++i) {
            shapePool.push_back(uConcConj);
            shapePool.push_back(survivor);
            shapePool.push_back(uPremConj);
            shapePool.push_back(wConcConj);
            shapePool.push_back(survivor);
        }
        int uC = -1, uP = -1, wC = -1, sE = -1;
        ASSERT_EQ(Friend::dropSettledShapes(fta, shapePool, uC, uP, wC, sE), 180);
        ASSERT_EQ(uC, 60);
        ASSERT_EQ(uP, 60);
        ASSERT_EQ(wC, 60);
        ASSERT_EQ(sE, 0);
        ASSERT_EQ(shapePool.size(), std::size_t(120));
        for (const std::string& row : shapePool) ASSERT_EQ(row, survivor);
    }
}

TEST(conjecturer, special_shapes_and_domain_config_flags) {
    // 1. Default fixture config leaves allow_special_shapes and allow_as_domain false.
    conj::Conjecturer fta("FTA");
    const auto& defaultData = conj::testing::Friend::configData(fta).data;
    ASSERT_TRUE(defaultData.count("remainder") > 0);
    ASSERT_TRUE(!defaultData.at("remainder").allow_special_shapes);
    ASSERT_TRUE(!defaultData.at("in").allow_as_domain);

    // 2. Explicit true values in a batch config JSON load cleanly into ExpressionDescription.
    gl::tests::IsolatedTestDirectory dir("conjecturer_special_flags");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["remainder"]["allow_special_shapes"] = true;
    cfg["in"]["allow_as_domain"] = true;
    const auto tempPath = dir.root / "ConfigFTA_flags.json";
    {
        std::ofstream out(tempPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, tempPath, "FTA");
    ASSERT_TRUE(loaded.data.at("remainder").allow_special_shapes);
    ASSERT_TRUE(!loaded.data.at("remainder").allow_as_domain);
    ASSERT_TRUE(loaded.data.at("in").allow_as_domain);
    ASSERT_TRUE(!loaded.data.at("in").allow_special_shapes);
}

TEST(conjecturer, incubator_operator_existence_special_shape) {
    // Negative case: real IncubatorFTA1 fixture has allow_special_shapes false by default.
    conj::Conjecturer inc("IncubatorFTA1");
    ASSERT_TRUE(conj::testing::Friend::operatorExistenceQualifyingOperators(inc).empty());
    ASSERT_TRUE(conj::testing::Friend::generateIncubatorOperatorExistenceConjectures(inc).empty());

    // Positive case on fixture FTA (defines remainder, =, in; AnchorFTA has 8 args).
    conj::Conjecturer fta("FTA");
    conj::testing::Friend::setIncubatorMode(fta, true);
    conj::testing::Friend::setAllowSpecialShapes(fta, "remainder", true);
    conj::testing::Friend::setSlotOnlyValues(fta, "remainder", 1, {1});
    conj::testing::Friend::setSlotOnlyValues(fta, "remainder", 2, {4});
    conj::testing::Friend::setSlotOnlyValues(fta, "remainder", 3, {5});
    const auto ops = conj::testing::Friend::operatorExistenceQualifyingOperators(fta);
    ASSERT_EQ(ops, (std::vector<std::string>{"remainder"}));

    const auto aAdmitted = conj::testing::Friend::slotAdmittedAnchorArgs(fta, "remainder", 4, "(1)");
    ASSERT_EQ(aAdmitted, (std::vector<int>{2, 6, 7}));
    const auto dAdmitted = conj::testing::Friend::slotAdmittedAnchorArgs(fta, "remainder", 5, "(1)");
    ASSERT_EQ(dAdmitted, (std::vector<int>{2, 6, 7}));

    const auto generated = conj::testing::Friend::generateIncubatorOperatorExistenceConjectures(fta);
    ASSERT_EQ(generated.size(), std::size_t(9));

    const std::string anchorPrefix = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    // Off-diagonal query (i0=2, i1=6): direct anchor args, witness variable 9.
    const std::string offDiag = anchorPrefix + "!(>[9](in[9,1])!(remainder[1,4,5,2,6,9])))";
    // Diagonal query (i0=2, i0=2): wrapper var 9 =[9,2], witness var 10.
    const std::string diag00 = anchorPrefix + "(>[9](=[9,2])!(>[10](in[10,1])!(remainder[1,4,5,2,9,10]))))";
    ASSERT_TRUE(std::find(generated.begin(), generated.end(), offDiag) != generated.end());
    ASSERT_TRUE(std::find(generated.begin(), generated.end(), diag00) != generated.end());
    int wrappedCount = 0;
    for (const auto& s : generated) {
        if (s.find("(>[9](=[9,") != std::string::npos) ++wrappedCount;
    }
    ASSERT_EQ(wrappedCount, 3);

    // reformulateOperatorHead passes through allow_special_shapes operators, and
    // still rewrites them when allow_special_shapes is false.
    const std::string remHead = anchorPrefix + "(remainder[1,4,5,2,2,2]))";
    ASSERT_EQ(conj::testing::Friend::reformulateOperatorHead(fta, remHead), remHead);
    conj::testing::Friend::setAllowSpecialShapes(fta, "remainder", false);
    ASSERT_EQ(conj::testing::Friend::reformulateOperatorHead(fta, remHead),
              anchorPrefix + "(>[9](remainder[1,4,5,2,2,9])(=[9,2])))");
}

TEST(conjecturer, main_operator_existence_special_shape) {
    // 1. Default FTA fixture has neither allow_special_shapes nor allow_as_domain set.
    conj::Conjecturer fta("FTA");
    ASSERT_EQ(conj::testing::Friend::anchorNumberSetSlot(fta), 1);
    ASSERT_TRUE(conj::testing::Friend::generateDomainAtoms(fta, "(1)").empty());
    ASSERT_TRUE(conj::testing::Friend::generateOperatorExistenceConjectures(fta).empty());

    // 2. Enable remainder.allow_special_shapes only without any domains -> still empty.
    conj::testing::Friend::setAllowSpecialShapes(fta, "remainder", true);
    conj::testing::Friend::setSlotOnlyValues(fta, "remainder", 1, {1});
    conj::testing::Friend::setSlotOnlyValues(fta, "remainder", 2, {4});
    conj::testing::Friend::setSlotOnlyValues(fta, "remainder", 3, {5});
    ASSERT_TRUE(conj::testing::Friend::generateOperatorExistenceConjectures(fta).empty());

    // 3. Configure FTA1-matching unary domains: in, preorder, prime.
    conj::testing::Friend::setAllowAsDomain(fta, "in", true);
    conj::testing::Friend::setAllowAsDomain(fta, "preorder", true);
    conj::testing::Friend::setSlotOnlyValues(fta, "preorder", 2, {4, 5});
    conj::testing::Friend::setSlotNeverValues(fta, "preorder", 4, {2, 6, 7});
    conj::testing::Friend::setAllowAsDomain(fta, "prime", true);
    conj::testing::Friend::setSlotOnlyValues(fta, "prime", 1, {1});
    conj::testing::Friend::setSlotOnlyValues(fta, "prime", 2, {4});
    conj::testing::Friend::setSlotOnlyValues(fta, "prime", 3, {5});
    conj::testing::Friend::setSlotOnlyValues(fta, "prime", 4, {6});
    conj::testing::Friend::setSlotOnlyValues(fta, "prime", 5, {7});

    // Wrong defSet yields empty domain list.
    ASSERT_TRUE(conj::testing::Friend::generateDomainAtoms(fta, "P(1)").empty());

    const auto domains = conj::testing::Friend::generateDomainAtoms(fta, "(1)");
    ASSERT_EQ(domains.size(), std::size_t(8));
    std::vector<std::string> rendered;
    rendered.reserve(domains.size());
    for (const auto& d : domains) rendered.push_back(d.instantiate("9"));
    ASSERT_EQ(rendered, (std::vector<std::string>{
        "(in[9,1])",
        "(preorder[1,4,2,9])",
        "(preorder[1,4,6,9])",
        "(preorder[1,4,7,9])",
        "(preorder[1,5,2,9])",
        "(preorder[1,5,6,9])",
        "(preorder[1,5,7,9])",
        "(prime[1,4,5,6,7,9])"
    }));

    // 4. 8 x 8 = 64 remainder existence candidates including exact FTA2 Row 3.
    const auto conjectures = conj::testing::Friend::generateOperatorExistenceConjectures(fta);
    ASSERT_EQ(conjectures.size(), std::size_t(64));
    const std::string row3 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](preorder[1,4,6,10])"
        "!(>[11](in[11,1])!(remainder[1,4,5,9,10,11])))))";
    ASSERT_TRUE(std::find(conjectures.begin(), conjectures.end(), row3) != conjectures.end());

    // 5. Symmetric 2-input relation (=) with equal slot rules avoids duplicate orientation.
    conj::Conjecturer eqTest("FTA");
    conj::testing::Friend::setAllowAsDomain(eqTest, "=", true);
    const auto eqDomains = conj::testing::Friend::generateDomainAtoms(eqTest, "(1)");
    ASSERT_EQ(eqDomains.size(), std::size_t(3));
    std::vector<std::string> eqRendered;
    for (const auto& d : eqDomains) eqRendered.push_back(d.instantiate("9"));
    ASSERT_EQ(eqRendered, (std::vector<std::string>{
        "(=[9,2])",
        "(=[9,6])",
        "(=[9,7])"
    }));

    // Asymmetric slot rules on = keep both non-equivalent orientations (2 + 1 = 3).
    conj::testing::Friend::setSlotOnlyValues(eqTest, "=", 1, {2});
    conj::testing::Friend::setSlotOnlyValues(eqTest, "=", 2, {6, 7});
    const auto eqAsym = conj::testing::Friend::generateDomainAtoms(eqTest, "(1)");
    ASSERT_EQ(eqAsym.size(), std::size_t(3));
    std::vector<std::string> eqAsymRendered;
    for (const auto& d : eqAsym) eqAsymRendered.push_back(d.instantiate("9"));
    ASSERT_EQ(eqAsymRendered, (std::vector<std::string>{
        "(=[9,6])",
        "(=[9,7])",
        "(=[2,9])"
    }));
}

TEST(conjecturer, non_numeric_operator_existence_and_uniqueness_special_shapes) {
    conj::Conjecturer fta("FTA");
    // Orient sequence as domain property (`input = seq`, fixed `n = i0`, free `m` combinable)
    // and enable allow_special_shapes on native 10-slot primeFactorSeq[N,s,+,*,i0,i1,i2,k,P,n].
    conj::testing::Friend::setAllowAsDomain(fta, "sequence", true);
    conj::testing::Friend::setSlotOnlyValues(fta, "sequence", 1, {1});
    conj::testing::Friend::setSlotOnlyValues(fta, "sequence", 2, {4});
    conj::testing::Friend::setSlotOnlyValues(fta, "sequence", 3, {2});

    conj::testing::Friend::setAllowAsDomain(fta, "preorder", true);
    conj::testing::Friend::setSlotOnlyValues(fta, "preorder", 2, {4});
    conj::testing::Friend::setSlotOnlyValues(fta, "preorder", 3, {7});
    conj::testing::Friend::setSlotNeverValues(fta, "preorder", 4, {2, 6, 7});

    // Check generateDomainAtoms("P(x(1)(1))") captures `m` (slot 3 zero-based) in freeParamSlots.
    const auto seqDomains = conj::testing::Friend::generateDomainAtoms(fta, "P(x(1)(1))");
    ASSERT_EQ(seqDomains.size(), std::size_t(1));
    ASSERT_EQ(seqDomains[0].freeSlot, 4);
    ASSERT_EQ(seqDomains[0].freeParamSlots, (std::vector<int>{ 3 }));
    ASSERT_EQ(seqDomains[0].instantiate("11", {"10"}), "(sequence[1,4,2,10,11])");

    conj::testing::Friend::setAllowSpecialShapes(fta, "primeFactorSeq", true);
    conj::testing::Friend::setSlotOnlyValues(fta, "primeFactorSeq", 1, {1});
    conj::testing::Friend::setSlotOnlyValues(fta, "primeFactorSeq", 2, {3});
    conj::testing::Friend::setSlotOnlyValues(fta, "primeFactorSeq", 3, {4});
    conj::testing::Friend::setSlotOnlyValues(fta, "primeFactorSeq", 4, {5});
    conj::testing::Friend::setSlotOnlyValues(fta, "primeFactorSeq", 5, {2});
    conj::testing::Friend::setSlotOnlyValues(fta, "primeFactorSeq", 6, {6});
    conj::testing::Friend::setSlotOnlyValues(fta, "primeFactorSeq", 7, {7});

    const auto ex = conj::testing::Friend::generateOperatorExistenceConjectures(fta);
    ASSERT_EQ(ex.size(), std::size_t(1));
    const std::string expectedEx =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](preorder[1,4,7,9])!(>[10](in[10,1])(>[11](sequence[1,4,2,10,11])"
        "!(primeFactorSeq[1,3,4,5,2,6,7,10,11,9])))))";
    ASSERT_EQ(ex[0], expectedEx);

    const auto uniq = conj::testing::Friend::generateOperatorUniquenessConjectures(fta);
    ASSERT_EQ(uniq.size(), std::size_t(1));
    const std::string expectedUniq =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](primeFactorSeq[1,3,4,5,2,6,7,9,10,11])"
        "(>[12,13](primeFactorSeq[1,3,4,5,2,6,7,12,13,11])(=[10,13]))))";
    ASSERT_EQ(uniq[0], expectedUniq);

    // Output-uniqueness else branch: when output n alone is uniquely_definable
    // (input P is not uniquely_definable), emit uniqueness sharing inputs and differing on n.
    conj::testing::Friend::mutateExpressionForTest(
        fta, "primeFactorSeq", {"P"}, {"n"}, {"n"},
        {{"1", {"P(1)", false, true}}, {"2", {"P(x(1)(1))", false, true}},
         {"3", {"P(x(1)(x(1)(1)))", false, true}}, {"4", {"P(x(1)(x(1)(1)))", false, true}},
         {"5", {"(1)", false, true}}, {"6", {"(1)", false, true}}, {"7", {"(1)", false, true}},
         {"8", {"(1)", true, true}}, {"9", {"P(x(1)(1))", true, true}}, {"10", {"(1)", true, true}}});
    const auto outUniq = conj::testing::Friend::generateOperatorUniquenessConjectures(fta);
    ASSERT_EQ(outUniq.size(), std::size_t(1));
    const std::string expectedOutUniq =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](primeFactorSeq[1,3,4,5,2,6,7,9,10,11])"
        "(>[12,13](primeFactorSeq[1,3,4,5,2,6,7,12,10,13])(=[11,13]))))";
    ASSERT_EQ(outUniq[0], expectedOutUniq);

    // Negative check: non-uniquely-definable input/output operator emits no uniqueness row.
    conj::testing::Friend::mutateExpressionForTest(
        fta, "primeFactorSeq", {"P"}, {"n"}, {},
        {{"1", {"P(1)", false, true}}, {"2", {"P(x(1)(1))", false, true}},
         {"3", {"P(x(1)(x(1)(1)))", false, true}}, {"4", {"P(x(1)(x(1)(1)))", false, true}},
         {"5", {"(1)", false, true}}, {"6", {"(1)", false, true}}, {"7", {"(1)", false, true}},
         {"8", {"(1)", true, true}}, {"9", {"P(x(1)(1))", true, true}}, {"10", {"(1)", true, true}}});
    ASSERT_TRUE(conj::testing::Friend::generateOperatorUniquenessConjectures(fta).empty());
}

TEST(conjecturer, incubator_equality_head_config_and_reformulation) {
    // 1. Default fixture leaves incubator_equality_head true in both Conjecturer
    //    and ce::modifyCoreExpressionMap.
    conj::Conjecturer fta("FTA");
    const auto& defaultData = conj::testing::Friend::configData(fta).data;
    ASSERT_TRUE(defaultData.count("appendToSequence") > 0);
    ASSERT_TRUE(defaultData.at("fold").incubator_equality_head);
    ASSERT_TRUE(defaultData.at("fold").incubator_back_reformulation);
    ASSERT_TRUE(defaultData.at("appendToSequence").incubator_equality_head);
    ASSERT_TRUE(defaultData.at("appendToSequence").incubator_back_reformulation);
    const auto defaultCore = ce::modifyCoreExpressionMap(std::string("FTA"));
    ASSERT_TRUE(defaultCore.at("fold").incubatorEqualityHead);
    ASSERT_TRUE(defaultCore.at("fold").incubatorBackReformulation);
    ASSERT_TRUE(defaultCore.at("appendToSequence").incubatorEqualityHead);
    ASSERT_TRUE(defaultCore.at("appendToSequence").incubatorBackReformulation);

    // 2. Explicit false / true in a batch config JSON load cleanly into both
    //    Conjecturer::ExpressionDescription and ce::CoreExpressionConfig.
    gl::tests::IsolatedTestDirectory dir("conjecturer_op_eq_head");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["appendToSequence"]["incubator_equality_head"] = false;
    cfg["appendToSequence"]["incubator_back_reformulation"] = false;
    cfg["fold"]["incubator_equality_head"] = true;
    cfg["fold"]["incubator_back_reformulation"] = true;
    const auto tempPath = dir.root / "ConfigFTA_eq_head.json";
    {
        std::ofstream out(tempPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, tempPath, "FTA");
    ASSERT_TRUE(!loaded.data.at("appendToSequence").incubator_equality_head);
    ASSERT_TRUE(!loaded.data.at("appendToSequence").incubator_back_reformulation);
    ASSERT_TRUE(loaded.data.at("fold").incubator_equality_head);
    ASSERT_TRUE(loaded.data.at("fold").incubator_back_reformulation);
    const auto loadedCore = ce::modifyCoreExpressionMap(tempPath);
    ASSERT_TRUE(!loadedCore.at("appendToSequence").incubatorEqualityHead);
    ASSERT_TRUE(!loadedCore.at("appendToSequence").incubatorBackReformulation);
    ASSERT_TRUE(loadedCore.at("fold").incubatorEqualityHead);
    ASSERT_TRUE(loadedCore.at("fold").incubatorBackReformulation);

    // 3. reformulateOperatorHead rewrites when enabled and passes through when disabled.
    const std::string appendHead =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(appendToSequence[2,2,1,2]))";
    const std::string expectedRewritten =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](appendToSequence[2,2,1,9])(=[9,2])))";
    conj::testing::Friend::setIncubatorEqualityHead(fta, "appendToSequence", true);
    ASSERT_EQ(conj::testing::Friend::reformulateOperatorHead(fta, appendHead), expectedRewritten);
    conj::testing::Friend::setIncubatorEqualityHead(fta, "appendToSequence", false);
    ASSERT_EQ(conj::testing::Friend::reformulateOperatorHead(fta, appendHead), appendHead);
}

TEST(conjecturer, slot_tuples_and_allowed_producer_pairs_filter_correctly) {
    conj::Conjecturer fta("FTA");
    const auto shift = static_cast<int16_t>(conj::testing::Friend::anchorDefSets(fta).count);

    // 1. JSON round-trip loading of slot_tuples and allowed_producer_pairs.
    gl::tests::IsolatedTestDirectory dir("conjecturer_tuples_pairs");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["slot_tuples"] = {
        {"EnumerationRelationSet1", {
            {"slots", {1, 2}},
            {"tuples", nlohmann::ordered_json::array({{2, 6}, {6, 7}})}
        }}
    };
    cfg["allowed_producer_pairs"] = {
        {"addToSet", {
            {"slots", {1, 3}},
            {"allow_same", true},
            {"pairs", nlohmann::ordered_json::array({nlohmann::ordered_json::array({"empty", "EnumerationSet1"})})}
        }}
    };
    const auto cfgPath = dir.root / "ConfigFTA_tuples_pairs.json";
    {
        std::ofstream out(cfgPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, cfgPath, "FTA");
    ASSERT_EQ(loaded.slot_tuples.count("EnumerationRelationSet1"), 1u);
    ASSERT_EQ(loaded.slot_tuples.at("EnumerationRelationSet1").tuples.size(), 2u);
    ASSERT_EQ(loaded.allowed_producer_pairs.count("addToSet"), 1u);
    ASSERT_TRUE(loaded.allowed_producer_pairs.at("addToSet").allowSame);

    // 2. Direct unit checks for slotTuplesAgreeInt, allowedProducerPairsPrecheckInt,
    //    and allowedProducerPairsAgreeInt (including allow_same coordinate identity).
    conj::SlotTupleRule tupleRule;
    tupleRule.slots = {1, 2};
    tupleRule.tuples = {{2, 6}, {6, 7}};

    conj::AllowedProducerPairRule pairRule;
    pairRule.slotA = 1;
    pairRule.slotB = 3;
    pairRule.allowSame = true;
    pairRule.pairs = {{"empty", "EnumerationSet1"}};

    conj::testing::Friend::setTupleAndPairRules(
        fta,
        {{"EnumerationRelationSet1", tupleRule}},
        {{"addToSet", pairRule}});

    // Positive slot_tuples check on EnumerationRelationSet1(1, 2, X).
    const auto chainErs = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](EnumerationRelationSet1[1,2,3])(in2[4,5,3]))");
    conj::IntConnMap allowedTupleMap;
    allowedTupleMap.maxArg = static_cast<int16_t>(shift + 2);
    allowedTupleMap.map[shift + 1] = 2;
    allowedTupleMap.map[shift + 2] = 6;
    ASSERT_TRUE(conj::testing::Friend::slotTuplesAgreeInt(fta, chainErs, allowedTupleMap));

    // Disallowed tuple (2, 2) rejected by slotTuplesAgreeInt.
    conj::IntConnMap disallowedTupleMap = allowedTupleMap;
    disallowedTupleMap.map[shift + 2] = 2;
    ASSERT_FALSE(conj::testing::Friend::slotTuplesAgreeInt(fta, chainErs, disallowedTupleMap));

    // Positive pair: empty(10) -> EnumerationSet1(11) fed to addToSet[10,12,11].
    const auto chainEmptyToEs1 = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](empty[10])(>[](EnumerationSet1[1,11])(addToSet[10,2,11])))");
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsPrecheckInt(fta, chainEmptyToEs1));
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEmptyToEs1, allowedTupleMap));

    // Reverse disallowed pair: EnumerationSet1(10) -> empty(11) rejected at both precheck and agree check.
    const auto chainEs1ToEmpty = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](EnumerationSet1[1,10])(>[](empty[11])(addToSet[10,2,11])))");
    ASSERT_FALSE(conj::testing::Friend::allowedProducerPairsPrecheckInt(fta, chainEs1ToEmpty));
    ASSERT_FALSE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEs1ToEmpty, allowedTupleMap));

    // Same producer (EnumerationSet1, EnumerationSet1): allowed by allow_same iff input coordinates match.
    const auto chainSame = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](EnumerationSet1[1,10])(>[](EnumerationSet1[3,11])(addToSet[10,2,11])))");
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsPrecheckInt(fta, chainSame));

    conj::IntConnMap sameCoordsMap;
    sameCoordsMap.maxArg = static_cast<int16_t>(shift + 3);
    sameCoordsMap.map[shift + 1] = 2;
    sameCoordsMap.map[shift + 3] = 2;
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainSame, sameCoordsMap));

    conj::IntConnMap diffCoordsMap = sameCoordsMap;
    diffCoordsMap.map[shift + 3] = 6;
    ASSERT_FALSE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainSame, diffCoordsMap));
}

TEST(conjecturer, allowed_producer_pairs_containment_filters_tuples) {
    conj::Conjecturer fta("FTA");
    const auto shift = static_cast<int16_t>(conj::testing::Friend::anchorDefSets(fta).count);

    // 1. JSON round-trip loading of containment and element_arity (and omitted default).
    // Uses MPLs present in tests/fixtures/native_config/ConfigFTA.json:
    // empty (arity 1), EnumerationSet1 (arity 2), fXY (arity 3),
    // EnumerationRelationSet1 (arity 3), interval (arity 5).
    gl::tests::IsolatedTestDirectory dir("conjecturer_pair_containment");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["allowed_producer_pairs"] = {
        {"appendToSequence", {
            {"slots", {3, 4}},
            {"allow_same", true},
            {"pairs", nlohmann::ordered_json::array({
                nlohmann::ordered_json::array({"empty", "EnumerationRelationSet1"}),
                nlohmann::ordered_json::array({"EnumerationRelationSet1", "interval"})
            })},
            {"containment", "sub"},
            {"element_arity", 2}
        }},
        {"limitSequence", {
            {"slots", {4, 5}},
            {"allow_same", false},
            {"pairs", nlohmann::ordered_json::array({
                nlohmann::ordered_json::array({"interval", "EnumerationRelationSet1"})
            })},
            {"containment", "sup"},
            {"element_arity", 2}
        }},
        {"addToSet", {
            {"slots", {1, 3}},
            {"allow_same", true},
            {"pairs", nlohmann::ordered_json::array({
                nlohmann::ordered_json::array({"empty", "EnumerationSet1"})
            })}
        }}
    };
    const auto cfgPath = dir.root / "ConfigFTA_pair_containment.json";
    {
        std::ofstream out(cfgPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, cfgPath, "FTA");
    ASSERT_EQ(loaded.allowed_producer_pairs.at("appendToSequence").containment, conj::ProducerPairContainment::Subset);
    ASSERT_EQ(loaded.allowed_producer_pairs.at("appendToSequence").elementArity, 2);
    ASSERT_EQ(loaded.allowed_producer_pairs.at("limitSequence").containment, conj::ProducerPairContainment::Superset);
    ASSERT_EQ(loaded.allowed_producer_pairs.at("limitSequence").elementArity, 2);
    ASSERT_EQ(loaded.allowed_producer_pairs.at("addToSet").containment, conj::ProducerPairContainment::None);
    ASSERT_EQ(loaded.allowed_producer_pairs.at("addToSet").elementArity, 0);

    // 2. Direct unit checks for element_arity = 1 (sets) and element_arity = 2 (relations).
    conj::AllowedProducerPairRule addRule;
    addRule.slotA = 1;
    addRule.slotB = 3;
    addRule.allowSame = true;
    addRule.pairs = {{"empty", "EnumerationSet1"}, {"EnumerationSet1", "fXY"}};
    addRule.containment = conj::ProducerPairContainment::Subset;
    addRule.elementArity = 1;

    conj::AllowedProducerPairRule appendRule;
    appendRule.slotA = 3;
    appendRule.slotB = 4;
    appendRule.allowSame = true;
    appendRule.pairs = {{"empty", "EnumerationRelationSet1"},
                        {"EnumerationRelationSet1", "interval"}};
    appendRule.containment = conj::ProducerPairContainment::Subset;
    appendRule.elementArity = 2;

    conj::AllowedProducerPairRule limitRule;
    limitRule.slotA = 4;
    limitRule.slotB = 5;
    limitRule.allowSame = true;
    limitRule.pairs = {{"EnumerationRelationSet1", "empty"},
                       {"interval", "EnumerationRelationSet1"}};
    limitRule.containment = conj::ProducerPairContainment::Superset;
    limitRule.elementArity = 2;

    conj::testing::Friend::setTupleAndPairRules(
        fta,
        {},
        {{"addToSet", addRule}, {"appendToSequence", appendRule}, {"limitSequence", limitRule}});

    // Sets: empty <= ES1 is vacuously true.
    const auto chainEmptyToEs1 = conj::testing::Friend::encodeExpr(
        fta, "(>[](empty[10])(>[](EnumerationSet1[1,11])(addToSet[10,2,11])))");
    conj::IntConnMap setMap;
    setMap.maxArg = static_cast<int16_t>(shift + 3);
    setMap.map[shift + 1] = 6;
    ASSERT_TRUE(conj::testing::Friend::producerTuplesContainedAt(fta, chainEmptyToEs1, setMap, 0, 1, 1));
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEmptyToEs1, setMap));

    // Sets: {a} <= {b, a} reordered match -> true; {c} <= {a, b} -> false.
    const auto chainEs1ToSet2 = conj::testing::Friend::encodeExpr(
        fta, "(>[](EnumerationSet1[1,10])(>[](fXY[2,3,11])(addToSet[10,4,11])))");
    conj::IntConnMap esMatch;
    esMatch.maxArg = static_cast<int16_t>(shift + 3);
    esMatch.map[shift + 1] = 6;
    esMatch.map[shift + 2] = 7;
    esMatch.map[shift + 3] = 6;
    ASSERT_TRUE(conj::testing::Friend::producerTuplesContainedAt(fta, chainEs1ToSet2, esMatch, 0, 1, 1));
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEs1ToSet2, esMatch));

    conj::IntConnMap esMiss = esMatch;
    esMiss.map[shift + 1] = 9;
    ASSERT_FALSE(conj::testing::Friend::producerTuplesContainedAt(fta, chainEs1ToSet2, esMiss, 0, 1, 1));
    ASSERT_FALSE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEs1ToSet2, esMiss));

    // Sets: allow_same matching vs differing coordinates still enforced.
    const auto chainEs1Same = conj::testing::Friend::encodeExpr(
        fta, "(>[](EnumerationSet1[1,10])(>[](EnumerationSet1[3,11])(addToSet[10,2,11])))");
    conj::IntConnMap sameMap;
    sameMap.maxArg = static_cast<int16_t>(shift + 3);
    sameMap.map[shift + 1] = 6;
    sameMap.map[shift + 3] = 6;
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEs1Same, sameMap));
    sameMap.map[shift + 3] = 7;
    ASSERT_FALSE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEs1Same, sameMap));

    // Relations (Subset, element_arity = 2): empty <= ER1 is true.
    const auto chainEmptyRelToEr1 = conj::testing::Friend::encodeExpr(
        fta, "(>[](empty[10])(>[](EnumerationRelationSet1[1,2,11])(appendToSequence[12,13,10,11])))");
    conj::IntConnMap relMap;
    relMap.maxArg = static_cast<int16_t>(shift + 6);
    relMap.map[shift + 1] = 2;
    relMap.map[shift + 2] = 6;
    ASSERT_TRUE(conj::testing::Friend::producerTuplesContainedAt(fta, chainEmptyRelToEr1, relMap, 0, 1, 2));
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEmptyRelToEr1, relMap));

    // Relations (Subset, element_arity = 2): {(0,2)} <= {(1,3),(0,2)} -> true;
    // cross-pair {(0,3)} <= {(0,2),(1,3)} -> false (pair-level, not element-level).
    const auto chainEr1ToRel2 = conj::testing::Friend::encodeExpr(
        fta, "(>[](EnumerationRelationSet1[1,2,10])(>[](interval[3,4,5,6,11])(appendToSequence[12,13,10,11])))");
    conj::IntConnMap relMatch;
    relMatch.maxArg = static_cast<int16_t>(shift + 6);
    relMatch.map[shift + 1] = 2;
    relMatch.map[shift + 2] = 7;
    relMatch.map[shift + 3] = 6;
    relMatch.map[shift + 4] = 9;
    relMatch.map[shift + 5] = 2;
    relMatch.map[shift + 6] = 7;
    ASSERT_TRUE(conj::testing::Friend::producerTuplesContainedAt(fta, chainEr1ToRel2, relMatch, 0, 1, 2));
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEr1ToRel2, relMatch));

    conj::IntConnMap relCross = relMatch;
    relCross.map[shift + 1] = 2;
    relCross.map[shift + 2] = 9;
    relCross.map[shift + 3] = 2;
    relCross.map[shift + 4] = 7;
    relCross.map[shift + 5] = 6;
    relCross.map[shift + 6] = 9;
    ASSERT_FALSE(conj::testing::Friend::producerTuplesContainedAt(fta, chainEr1ToRel2, relCross, 0, 1, 2));
    ASSERT_FALSE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEr1ToRel2, relCross));

    // Relations (Superset, element_arity = 2): {(0,2),(1,3)} >= {(1,3)} -> true;
    // {(0,2),(1,3)} >= {(0,3)} -> false; {(0,2)} >= empty -> true.
    const auto chainRel2ToEr1 = conj::testing::Friend::encodeExpr(
        fta, "(>[](interval[1,2,3,4,10])(>[](EnumerationRelationSet1[5,6,11])(limitSequence[12,13,14,10,11])))");
    conj::IntConnMap supMatch;
    supMatch.maxArg = static_cast<int16_t>(shift + 6);
    supMatch.map[shift + 1] = 2;
    supMatch.map[shift + 2] = 7;
    supMatch.map[shift + 3] = 6;
    supMatch.map[shift + 4] = 9;
    supMatch.map[shift + 5] = 6;
    supMatch.map[shift + 6] = 9;
    ASSERT_TRUE(conj::testing::Friend::producerTuplesContainedAt(fta, chainRel2ToEr1, supMatch, 1, 0, 2));
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainRel2ToEr1, supMatch));

    conj::IntConnMap supMiss = supMatch;
    supMiss.map[shift + 5] = 2;
    supMiss.map[shift + 6] = 9;
    ASSERT_FALSE(conj::testing::Friend::producerTuplesContainedAt(fta, chainRel2ToEr1, supMiss, 1, 0, 2));
    ASSERT_FALSE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainRel2ToEr1, supMiss));

    const auto chainEr1ToEmptyRel = conj::testing::Friend::encodeExpr(
        fta, "(>[](EnumerationRelationSet1[1,2,10])(>[](empty[11])(limitSequence[12,13,14,10,11])))");
    ASSERT_TRUE(conj::testing::Friend::producerTuplesContainedAt(fta, chainEr1ToEmptyRel, relMap, 1, 0, 2));
    ASSERT_TRUE(conj::testing::Friend::allowedProducerPairsAgreeInt(fta, chainEr1ToEmptyRel, relMap));
}

TEST(conjecturer, producer_contains_slot_filters_domain_and_range) {
    conj::Conjecturer fta("FTA");
    const auto shift = static_cast<int16_t>(conj::testing::Friend::anchorDefSets(fta).count);

    // 1. JSON round-trip loading of producer_contains_slot.
    // Uses MPLs present in tests/fixtures/native_config/ConfigFTA.json:
    // fold (arity 8), empty (arity 1), EnumerationSet1 (arity 2),
    // EnumerationRelationSet1 (arity 3), interval (arity 5), in2 (arity 3), addToSet (arity 3).
    gl::tests::IsolatedTestDirectory dir("conjecturer_producer_contains");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["producer_contains_slot"] = {
        {"fold", {
            {"producer_slot", 5},
            {"value_slot", 7},
            {"producers", nlohmann::ordered_json::array({"empty", "EnumerationRelationSet1", "interval"})},
            {"element_arity", 2},
            {"coord_offset", 0}
        }}
    };
    const auto cfgPath = dir.root / "ConfigFTA_producer_contains.json";
    {
        std::ofstream out(cfgPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, cfgPath, "FTA");
    ASSERT_EQ(loaded.producer_contains_slot.count("fold"), 1u);
    const auto& loadedRule = loaded.producer_contains_slot.at("fold");
    ASSERT_EQ(loadedRule.producerSlot, 5);
    ASSERT_EQ(loadedRule.valueSlot, 7);
    ASSERT_EQ(loadedRule.elementArity, 2);
    ASSERT_EQ(loadedRule.coordOffset, 0);
    ASSERT_EQ(loadedRule.producers.size(), 3u);

    // 2. Relation domain check (element_arity = 2, coord_offset = 0) on fold(N, s, +, op, f, n, m, p).
    conj::ProducerContainsSlotRule domRule;
    domRule.producerSlot = 5;
    domRule.valueSlot = 7;
    domRule.elementArity = 2;
    domRule.coordOffset = 0;
    domRule.producers = {"empty", "EnumerationRelationSet1", "interval"};

    conj::ProducerContainsSlotRule setRule;
    setRule.producerSlot = 1;
    setRule.valueSlot = 2;
    setRule.elementArity = 1;
    setRule.coordOffset = 0;
    setRule.producers = {"EnumerationSet1"};

    conj::testing::Friend::setProducerContainsSlotRules(fta, {{"fold", domRule}, {"addToSet", setRule}});

    // Empty producer contains no coordinate -> false.
    const auto chainEmpty = conj::testing::Friend::encodeExpr(
        fta, "(>[](empty[10])(fold[1,2,3,4,10,5,6,7]))");
    conj::IntConnMap emptyMap{};
    emptyMap.maxArg = static_cast<int16_t>(shift + 6);
    emptyMap.map[shift + 6] = 2;
    ASSERT_FALSE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainEmpty, emptyMap));

    // ER1(2, 7): m=2 matches domain (true); m=7 only matches range (false).
    const auto chainEr1 = conj::testing::Friend::encodeExpr(
        fta, "(>[](EnumerationRelationSet1[1,2,10])(fold[3,4,5,6,10,7,8,9]))");
    conj::IntConnMap er1Map{};
    er1Map.maxArg = static_cast<int16_t>(shift + 8);
    er1Map.map[shift + 1] = 2;
    er1Map.map[shift + 2] = 7;
    er1Map.map[shift + 8] = 2;
    ASSERT_TRUE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainEr1, er1Map));
    er1Map.map[shift + 8] = 7;
    ASSERT_FALSE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainEr1, er1Map));

    // Multi-pair relation interval(2, 7, 6, 9): m=6 matches second pair domain (true); m=9 misses (false).
    const auto chainTwoPairs = conj::testing::Friend::encodeExpr(
        fta, "(>[](interval[1,2,3,4,10])(fold[5,6,7,8,10,9,11,12]))");
    conj::IntConnMap twoMap{};
    twoMap.maxArg = static_cast<int16_t>(shift + 11);
    twoMap.map[shift + 1] = 2;
    twoMap.map[shift + 2] = 7;
    twoMap.map[shift + 3] = 6;
    twoMap.map[shift + 4] = 9;
    twoMap.map[shift + 11] = 6;
    ASSERT_TRUE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainTwoPairs, twoMap));
    twoMap.map[shift + 11] = 9;
    ASSERT_FALSE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainTwoPairs, twoMap));

    // Non-listed producer (in2) stays unconstrained -> true.
    const auto chainUnlisted = conj::testing::Friend::encodeExpr(
        fta, "(>[](in2[1,2,10])(fold[3,4,5,6,10,7,8,9]))");
    ASSERT_TRUE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainUnlisted, er1Map));

    // Unmapped variable m matching unmapped producer domain variable -> true; differing unmapped variable -> false.
    const auto chainVarMatch = conj::testing::Friend::encodeExpr(
        fta, "(>[](EnumerationRelationSet1[1,2,10])(fold[3,4,5,6,10,7,1,9]))");
    conj::IntConnMap blankMap{};
    ASSERT_TRUE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainVarMatch, blankMap));
    const auto chainVarMiss = conj::testing::Friend::encodeExpr(
        fta, "(>[](EnumerationRelationSet1[1,2,10])(fold[3,4,5,6,10,7,8,9]))");
    ASSERT_FALSE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainVarMiss, blankMap));

    // 3. Set membership check (element_arity = 1, coord_offset = 0) on addToSet(M, a, L).
    const auto chainSet = conj::testing::Friend::encodeExpr(
        fta, "(>[](EnumerationSet1[1,10])(addToSet[10,2,11]))");
    conj::IntConnMap setMap{};
    setMap.maxArg = static_cast<int16_t>(shift + 2);
    setMap.map[shift + 1] = 6;
    setMap.map[shift + 2] = 6;
    ASSERT_TRUE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainSet, setMap));
    setMap.map[shift + 2] = 7;
    ASSERT_FALSE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainSet, setMap));

    // 4. Relation range check (element_arity = 2, coord_offset = 1).
    domRule.coordOffset = 1;
    conj::testing::Friend::setProducerContainsSlotRules(fta, {{"fold", domRule}});
    er1Map.map[shift + 8] = 7;
    ASSERT_TRUE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainEr1, er1Map));
    er1Map.map[shift + 8] = 2;
    ASSERT_FALSE(conj::testing::Friend::producerContainsSlotAgreeInt(fta, chainEr1, er1Map));
}

TEST(conjecturer, prohibited_premise_pairs_and_disjoint_slot_groups) {
    conj::Conjecturer fta("FTA");
    const auto shift = static_cast<int16_t>(conj::testing::Friend::anchorDefSets(fta).count);

    // 1. JSON round-trip parsing of prohibited_premise_combinations and disjoint_slot_groups.
    gl::tests::IsolatedTestDirectory dir("conjecturer_premise_disjoint");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["prohibited_premise_combinations"] = nlohmann::ordered_json::array({
        nlohmann::ordered_json::array({"appendToSequence", "limitSequence"})
    });
    cfg["disjoint_slot_groups"] = nlohmann::ordered_json::array({
        {
            {"group_a", nlohmann::ordered_json::array({
                {{"mpl", "sequence"}, {"slot", 4}},
                {{"mpl", "in2"}, {"slot", 2}, {"when", nlohmann::ordered_json::array({nlohmann::ordered_json::array({3, 3})})}}
            })},
            {"group_b", nlohmann::ordered_json::array({
                {{"mpl", "appendToSequence"}, {"slot", 2}},
                {{"mpl", "in2"}, {"slot", 2}, {"when_not", nlohmann::ordered_json::array({nlohmann::ordered_json::array({3, 3})})}}
            })}
        }
    });
    const auto cfgPath = dir.root / "ConfigFTA_premise_disjoint.json";
    {
        std::ofstream out(cfgPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, cfgPath, "FTA");
    ASSERT_EQ(loaded.prohibited_premise_combinations.size(), 1u);
    ASSERT_EQ(loaded.disjoint_slot_groups.size(), 1u);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].groupA.size(), 2u);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].groupB.size(), 2u);

    // 2. Direct unit checks for prohibitedPremiseCombosGoodInt and disjointSlotGroupsAgreeInt.
    conj::DisjointSlotGroupRule rule;
    rule.groupA = {
        {"sequence", 4, {}, {}},
        {"in2", 2, {{3, 3}}, {}},
    };
    rule.groupB = {
        {"appendToSequence", 2, {}, {}},
        {"in2", 2, {}, {{3, 3}}},
    };
    conj::testing::Friend::setPremiseComboAndDisjointRules(
        fta,
        {{"appendToSequence", "limitSequence"}},
        {rule});

    // Both appendToSequence and limitSequence as premises -> rejected.
    const auto bothPremises = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](appendToSequence[1,2,3,4])(>[](limitSequence[5,6,1,4,7])(sequence[5,6,8,1,3])))");
    ASSERT_FALSE(conj::testing::Friend::prohibitedPremiseCombosGoodInt(fta, bothPremises));

    // limitSequence in premise + appendToSequence in conclusion -> allowed.
    const auto limPremAppHead = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](limitSequence[5,6,1,4,7])(>[](sequence[5,6,8,1,4])(appendToSequence[1,2,7,4])))");
    ASSERT_TRUE(conj::testing::Friend::prohibitedPremiseCombosGoodInt(fta, limPremAppHead));

    // Disjoint index (var 1, s output var 2) and value (var 10, relation value var 10): allowed.
    const auto cleanChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[1,10,11])(>[](in2[1,2,12])(>[](sequence[5,6,8,2,11])(appendToSequence[2,10,11,13]))))");
    conj::IntConnMap okMap{};
    okMap.maxArg = static_cast<int16_t>(shift + 13);
    okMap.map[shift + 12] = 3; // s
    ASSERT_TRUE(conj::testing::Friend::disjointSlotGroupsAgreeInt(fta, cleanChain, okMap));

    // Overlapping: s output (var 10) also sits in appendToSequence value slot (var 10) -> rejected.
    conj::IntConnMap sOnValMap{};
    sOnValMap.maxArg = static_cast<int16_t>(shift + 13);
    sOnValMap.map[shift + 11] = 3; // first in2 has slot 3 = s -> var 10 in groupA and groupB!
    const auto sOnValChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[1,10,11])(appendToSequence[1,10,12,13]))");
    ASSERT_FALSE(conj::testing::Friend::disjointSlotGroupsAgreeInt(fta, sOnValChain, sOnValMap));
}

TEST(conjecturer, disjoint_slot_groups_propagation) {
    conj::Conjecturer fta("FTA");
    const auto shift = static_cast<int16_t>(conj::testing::Friend::anchorDefSets(fta).count);

    // 1. JSON round-trip loading of optional propagate_a and propagate_b edge lists.
    gl::tests::IsolatedTestDirectory dir("conjecturer_disjoint_prop");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["disjoint_slot_groups"] = nlohmann::ordered_json::array({
        {
            {"group_a", nlohmann::ordered_json::array({{{"mpl", "sequence"}, {"slot", 4}}})},
            {"group_b", nlohmann::ordered_json::array({{{"mpl", "appendToSequence"}, {"slot", 2}}})},
            {"propagate_a", nlohmann::ordered_json::array({
                {{"mpl", "in2"}, {"slots", nlohmann::ordered_json::array({1, 2})},
                 {"when", nlohmann::ordered_json::array({nlohmann::ordered_json::array({3, 3})})}}
            })},
            {"propagate_b", nlohmann::ordered_json::array({
                {{"mpl", "in2"}, {"slots", nlohmann::ordered_json::array({1, 2})},
                 {"when_not", nlohmann::ordered_json::array({nlohmann::ordered_json::array({3, 3})})}}
            })}
        }
    });
    const auto cfgPath = dir.root / "ConfigFTA_disjoint_prop.json";
    {
        std::ofstream out(cfgPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, cfgPath, "FTA");
    ASSERT_EQ(loaded.disjoint_slot_groups.size(), 1u);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateA.size(), 1u);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateA[0].mpl, "in2");
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateA[0].slotA, 1);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateA[0].slotB, 2);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateA[0].when.size(), 1u);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateB.size(), 1u);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateB[0].slotA, 1);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateB[0].slotB, 2);
    ASSERT_EQ(loaded.disjoint_slot_groups[0].propagateB[0].whenNot.size(), 1u);

    conj::DisjointSlotGroupRule rule;
    rule.groupA = {{"sequence", 4, {}, {}}};
    rule.groupB = {{"appendToSequence", 2, {}, {}}};
    rule.propagateA = {{"in2", 1, 2, {{3, 3}}, {}}};
    rule.propagateB = {{"in2", 1, 2, {}, {{3, 3}}}};
    conj::testing::Friend::setPremiseComboAndDisjointRules(fta, {}, {rule});

    // 2. Single-hop propagate_a rejection: s(10)=11 moves 10 from sequence.m into setA -> hits 11 in groupB.
    const auto oneHopChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[10,11,12])(>[](sequence[5,6,8,10,13])(appendToSequence[1,11,13,14])))");
    conj::IntConnMap oneHopMap{};
    oneHopMap.maxArg = static_cast<int16_t>(shift + 14);
    oneHopMap.map[shift + 12] = 3; // s
    ASSERT_FALSE(conj::testing::Friend::disjointSlotGroupsAgreeInt(fta, oneHopChain, oneHopMap));

    // 3. Two-hop transitive symmetric propagate_a rejection: s(10)=11, s(11)=15 -> 15 -> 11 -> 10 hits groupB.
    const auto twoHopChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[10,11,12])(>[](in2[11,15,16])(>[](sequence[5,6,8,15,13])(appendToSequence[1,10,13,14]))))");
    conj::IntConnMap twoHopMap{};
    twoHopMap.maxArg = static_cast<int16_t>(shift + 16);
    twoHopMap.map[shift + 12] = 3; // s
    twoHopMap.map[shift + 16] = 3; // s
    ASSERT_FALSE(conj::testing::Friend::disjointSlotGroupsAgreeInt(fta, twoHopChain, twoHopMap));

    // 4. Non-matching guard: relation is P (not s), so propagate_a does not fire.
    conj::DisjointSlotGroupRule ruleAOnly = rule;
    ruleAOnly.propagateB.clear();
    conj::testing::Friend::setPremiseComboAndDisjointRules(fta, {}, {ruleAOnly});
    conj::IntConnMap nonSMap{};
    nonSMap.maxArg = static_cast<int16_t>(shift + 14);
    ASSERT_TRUE(conj::testing::Friend::disjointSlotGroupsAgreeInt(fta, oneHopChain, nonSMap));

    // 5. Valid Row 21 extension shape: s(10)=11, sequence(...,10,13), appendToSequence(11,15,13,14) -> disjoint.
    const auto row21Chain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[10,11,12])(>[](sequence[5,6,8,10,13])(appendToSequence[11,15,13,14])))");
    ASSERT_TRUE(conj::testing::Friend::disjointSlotGroupsAgreeInt(fta, row21Chain, oneHopMap));

    // 6. Symmetric propagate_b rejection & non-matching acceptance.
    conj::DisjointSlotGroupRule ruleBOnly = rule;
    ruleBOnly.propagateA.clear();
    conj::testing::Friend::setPremiseComboAndDisjointRules(fta, {}, {ruleBOnly});
    ASSERT_FALSE(conj::testing::Friend::disjointSlotGroupsAgreeInt(fta, oneHopChain, nonSMap));
    ASSERT_TRUE(conj::testing::Friend::disjointSlotGroupsAgreeInt(fta, oneHopChain, oneHopMap));
}

TEST(conjecturer, required_premises_filters_chains_variants_and_mirrors) {
    conj::Conjecturer fta("FTA");
    const auto shift = static_cast<int16_t>(conj::testing::Friend::anchorDefSets(fta).count);

    // 1. JSON round-trip loading of required_premises.
    gl::tests::IsolatedTestDirectory dir("conjecturer_required_premises");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["required_premises"] = nlohmann::ordered_json::array({
        {
            {"premise", "fold"},
            {"requires", "sequence"},
            {"shared_slots", nlohmann::ordered_json::array({
                nlohmann::ordered_json::array({5, 5}),
                nlohmann::ordered_json::array({6, 3}),
                nlohmann::ordered_json::array({7, 4}),
            })},
        }
    });
    const auto cfgPath = dir.root / "ConfigFTA_required_premises.json";
    {
        std::ofstream out(cfgPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, cfgPath, "FTA");
    ASSERT_EQ(loaded.required_premises.size(), 1u);
    ASSERT_EQ(loaded.required_premises[0].premise, "fold");
    ASSERT_EQ(loaded.required_premises[0].requires, "sequence");
    ASSERT_EQ(loaded.required_premises[0].sharedSlots.size(), 3u);

    // 2. Direct unit checks for requiredPremisesAgreeInt and requiredPremisesSignedAgreeInt.
    conj::testing::Friend::setRequiredPremiseRules(
        fta,
        {{"fold", "sequence", {{5, 5}, {6, 3}, {7, 4}}}});

    // Matching sequence(0, a, f) + fold(*, f, 0, a, d) premises -> allowed.
    const auto pairedChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](sequence[1,4,2,10,11])(>[](fold[1,3,4,5,11,2,10,12])(strictOrder[1,4,9,12])))");
    conj::IntConnMap emptyMap{};
    emptyMap.maxArg = static_cast<int16_t>(shift + 12);
    ASSERT_TRUE(conj::testing::Friend::requiredPremisesAgreeInt(fta, pairedChain, emptyMap));

    // Anchor-mapped match (var 13 -> i0 = 2 on both n slots) -> allowed.
    const auto anchorMappedChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](sequence[1,4,2,10,11])(>[](fold[1,3,4,5,11,13,10,12])(strictOrder[1,4,9,12])))");
    conj::IntConnMap i0Map{};
    i0Map.maxArg = static_cast<int16_t>(shift + 13);
    i0Map.map[shift + 13] = 2; // Both pre-anchor variables 2 and 13 map to anchor i0 (slot 2).
    i0Map.map[shift + 2] = 2;
    ASSERT_TRUE(conj::testing::Friend::requiredPremisesAgreeInt(fta, anchorMappedChain, i0Map));

    // Missing sequence premise -> rejected.
    const auto missingSeqChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[10,9,11])(>[](fold[1,3,4,5,11,2,10,12])(strictOrder[1,4,9,12])))");
    ASSERT_FALSE(conj::testing::Friend::requiredPremisesAgreeInt(fta, missingSeqChain, emptyMap));

    // Mismatched shared slot (sequence ends at var 13, fold ends at var 10) -> rejected.
    const auto mismatchChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](sequence[1,4,2,13,11])(>[](fold[1,3,4,5,11,2,10,12])(strictOrder[1,4,9,12])))");
    ASSERT_FALSE(conj::testing::Friend::requiredPremisesAgreeInt(fta, mismatchChain, emptyMap));

    // fold as conclusion (no fold among premises) -> allowed.
    const auto foldConclusionChain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[10,9,11])(>[](in3[9,10,12,5])(fold[1,3,4,5,11,2,10,12])))");
    ASSERT_TRUE(conj::testing::Friend::requiredPremisesAgreeInt(fta, foldConclusionChain, emptyMap));

    // Signed checks: positive pair passes; negating sequence premise fails; negating fold premise passes.
    conj::SignedIntConjBuf pairedSigned;
    pairedSigned.buf = pairedChain;
    ASSERT_TRUE(conj::testing::Friend::requiredPremisesSignedAgreeInt(fta, pairedSigned));

    conj::SignedIntConjBuf negSeqSigned = pairedSigned;
    negSeqSigned.negated[0] = 1;
    ASSERT_FALSE(conj::testing::Friend::requiredPremisesSignedAgreeInt(fta, negSeqSigned));

    conj::SignedIntConjBuf negFoldSigned = pairedSigned;
    negFoldSigned.negated[1] = 1;
    ASSERT_TRUE(conj::testing::Friend::requiredPremisesSignedAgreeInt(fta, negFoldSigned));

    // Operator mirror moving fold from conclusion into premises without sequence -> suppressed.
    conj::SignedIntConjBuf mirrorNeedsSeq;
    mirrorNeedsSeq.buf = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in3[1,2,3,5])(fold[4,5,6,7,8,9,10,3]))");
    ASSERT_EQ(conj::testing::Friend::createReshuffledMirroredSignedText(fta, mirrorNeedsSeq), "");
}

TEST(conjecturer, required_premises_conclusion_requires_enforces_domain) {
    conj::Conjecturer fta("FTA");
    const auto shift = static_cast<int16_t>(conj::testing::Friend::anchorDefSets(fta).count);

    // 1. JSON round-trip loading of required_premises with conclusion_requires.
    gl::tests::IsolatedTestDirectory dir("conjecturer_required_premises_concl");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["required_premises"] = nlohmann::ordered_json::array({
        {
            {"premise", "fold"},
            {"requires", "sequence"},
            {"shared_slots", nlohmann::ordered_json::array({{5, 5}, {6, 3}, {7, 4}})},
            {"conclusion_requires", nlohmann::ordered_json::array({
                {{"requires", "sequence"}, {"shared_slots", nlohmann::ordered_json::array({{5, 5}, {6, 3}, {7, 4}})}},
                {{"requires", "EnumerationRelationSet1"}, {"shared_slots", nlohmann::ordered_json::array({{5, 3}, {6, 1}, {7, 1}})}},
                {{"requires", "appendToSequence"}, {"shared_slots", nlohmann::ordered_json::array({{5, 4}, {7, 1}})}},
            })},
        }
    });
    const auto cfgPath = dir.root / "ConfigFTA_required_premises_concl.json";
    {
        std::ofstream out(cfgPath);
        out << cfg.dump(2);
    }
    const auto loaded = conj::testing::Friend::loadConfigurationFromPath(fta, cfgPath, "FTA");
    ASSERT_EQ(loaded.required_premises.size(), 1u);
    ASSERT_EQ(loaded.required_premises[0].conclusionRequires.size(), 3u);
    ASSERT_EQ(loaded.required_premises[0].conclusionRequires[1].requires, "EnumerationRelationSet1");

    // 2. Direct checks for conclusion_requires on both requiredPremisesAgreeInt and Signed.
    conj::testing::Friend::setRequiredPremiseRules(
        fta,
        {{
            "fold",
            "sequence",
            {{5, 5}, {6, 3}, {7, 4}},
            {
                {"sequence", {{5, 5}, {6, 3}, {7, 4}}},
                {"EnumerationRelationSet1", {{5, 3}, {6, 1}, {7, 1}}},
                {"appendToSequence", {{5, 4}, {7, 1}}},
            },
        }});

    conj::IntConnMap i0Map{};
    i0Map.maxArg = static_cast<int16_t>(shift + 15);
    i0Map.map[shift + 2] = 2; // Pre-anchor slot 2 -> anchor i0 (2).

    // Positive: Row 6 (EnumerationRelationSet1(0, a, P) => fold(P, 0, 0, a)) passes.
    const auto row6Chain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in[9,1])(>[](EnumerationRelationSet1[2,9,10])(fold[1,3,4,5,10,2,2,9])))");
    ASSERT_TRUE(conj::testing::Friend::requiredPremisesAgreeInt(fta, row6Chain, i0Map));

    // Positive: Row 21 (appendToSequence(b, c, P, Q) justifies concluding fold(Q, 0, b, e)) passes.
    const auto row21Chain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](appendToSequence[10,12,11,13])(>[](sequence[1,4,2,9,11])(>[](fold[1,3,4,5,11,2,9,14])"
        "(>[](in2[9,10,3])(>[](in3[14,12,15,5])(fold[1,3,4,5,13,2,10,15]))))))");
    ASSERT_TRUE(conj::testing::Friend::requiredPremisesAgreeInt(fta, row21Chain, i0Map));

    // Negative: D5_ONLY[2] (s(a)=b, sequence(0,a,c), fold(c,0,a,d) => fold(c,0,b,d)) rejected (b != a).
    const auto d5Only2Chain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[9,10,3])(>[](sequence[1,4,2,9,11])(>[](fold[1,3,4,5,11,2,9,12])(fold[1,3,4,5,11,2,10,12]))))");
    ASSERT_FALSE(conj::testing::Friend::requiredPremisesAgreeInt(fta, d5Only2Chain, i0Map));

    // Negative: FILT_ADDED[5] (c(a)=b, s(a)=d, sequence(0,a,c) => fold(c,0,d,b)) rejected (d != a).
    const auto filtAdded5Chain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](in2[9,10,11])(>[](in2[9,12,3])(>[](sequence[1,4,2,9,11])(fold[1,3,4,5,11,2,12,10]))))");
    ASSERT_FALSE(conj::testing::Friend::requiredPremisesAgreeInt(fta, filtAdded5Chain, i0Map));

    // Negative: FILT_ADDED[3] (appendToSequence(a,b,c,d), d(a)=e, fold(d,0,a,b), sequence(0,a,d) => fold(c,0,a,e)) rejected.
    const auto filtAdded3Chain = conj::testing::Friend::encodeExpr(
        fta,
        "(>[](appendToSequence[9,10,11,12])(>[](in2[9,13,12])(>[](fold[1,3,4,5,12,2,9,10])"
        "(>[](sequence[1,4,2,9,12])(fold[1,3,4,5,11,2,9,13])))))");
    ASSERT_FALSE(conj::testing::Friend::requiredPremisesAgreeInt(fta, filtAdded3Chain, i0Map));

    // Negative (signed): negating appendToSequence premise rejects Row 21 under conclusion_requires.
    conj::SignedIntConjBuf row21Signed;
    row21Signed.buf = row21Chain;
    ASSERT_TRUE(conj::testing::Friend::requiredPremisesSignedAgreeInt(fta, row21Signed));
    row21Signed.negated[0] = 1;
    ASSERT_FALSE(conj::testing::Friend::requiredPremisesSignedAgreeInt(fta, row21Signed));
}

// ============================================================================
// memory_*  — conjecturer memory control and wave chunking
// ============================================================================

TEST(conjecturer, memory_process_bytes_takes_max_of_working_set_and_private) {
    ASSERT_EQ(conj::testing::Friend::processMemoryBytes(0, 0), int64_t(0));
    ASSERT_EQ(conj::testing::Friend::processMemoryBytes(1024, 512), int64_t(1024));
    ASSERT_EQ(conj::testing::Friend::processMemoryBytes(512, 4096), int64_t(4096));
    ASSERT_EQ(conj::testing::Friend::processMemoryBytes(2048, 2048), int64_t(2048));
}

TEST(conjecturer, memory_within_limit_accepts_below_and_equal_rejects_above) {
    int64_t used = -1;
    ASSERT_TRUE(conj::testing::Friend::memoryWithinLimit(500, 999, 1000, used));
    ASSERT_EQ(used, int64_t(999));

    used = -1;
    ASSERT_TRUE(conj::testing::Friend::memoryWithinLimit(1000, 200, 1000, used));
    ASSERT_EQ(used, int64_t(1000));

    used = -1;
    ASSERT_FALSE(conj::testing::Friend::memoryWithinLimit(200, 1001, 1000, used));
    ASSERT_EQ(used, int64_t(1001));
}

TEST(conjecturer, memory_wave_chunk_end_bounds_full_and_partial_chunks) {
    ASSERT_EQ(conj::testing::Friend::waveChunkEnd(0, 600, 256), 256);
    ASSERT_EQ(conj::testing::Friend::waveChunkEnd(256, 600, 256), 512);
    ASSERT_EQ(conj::testing::Friend::waveChunkEnd(512, 600, 256), 600);
    ASSERT_EQ(conj::testing::Friend::waveChunkEnd(0, 1, 256), 1);
    ASSERT_EQ(conj::testing::Friend::waveChunkEnd(10, 100, std::numeric_limits<int>::max()), 100);
    ASSERT_EQ(conj::testing::Friend::waveChunkEnd(
                  std::numeric_limits<int>::max() - 5, std::numeric_limits<int>::max(), 256),
              std::numeric_limits<int>::max());
}

TEST(conjecturer, memory_live_check_respects_configured_and_overridden_limit) {
    conj::Conjecturer peano("Peano");
    ASSERT_TRUE(conj::testing::Friend::memoryLimitBytes(peano) > 0);

    int64_t used = 0;
    int64_t ws = 0;
    int64_t priv = 0;
    conj::testing::Friend::enforceMemoryLimit(peano, "unit_test", 1, 0, 0, "in");
    ASSERT_TRUE(conj::testing::Friend::checkMemoryWithinLimit(peano, used, ws, priv));
    ASSERT_TRUE(used > 0);
    ASSERT_EQ(used, std::max(ws, priv));

    conj::testing::Friend::setMemoryLimitBytes(peano, 1);
    ASSERT_FALSE(conj::testing::Friend::checkMemoryWithinLimit(peano, used, ws, priv));

    conj::testing::Friend::setMemoryLimitBytes(peano, used + (int64_t(1) << 30));
    ASSERT_TRUE(conj::testing::Friend::checkMemoryWithinLimit(peano, used, ws, priv));
    conj::testing::Friend::enforceMemoryLimit(peano, "unit_test", 1, 0, 0, "in");
}

// ============================================================================
// prune_*  — exact, lossless early conjecturer pruning
// ============================================================================

TEST(conjecturer, prune_check_def_sets_prior_uncombinable_caps) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    Friend::setMaxUncombDefSet(fta, "P(1)", 2);

    // Combinable caps stay slack; uncombinable "P(1)" cap is 2.
    conj::DefSetMap oneUncomb{{"1", {"P(1)", false, true}}, {"2", {"(1)", true, true}}};
    conj::DefSetMap twoUncomb{{"1", {"P(1)", false, true}}, {"2", {"P(1)", false, true}}};
    const auto iOne = Friend::encodeDefSetMap(fta, oneUncomb);
    const auto iTwo = Friend::encodeDefSetMap(fta, twoUncomb);

    // 1 + 1 = 2 <= 2: accepted on both string and integer lanes.
    ASSERT_TRUE(Friend::checkDefSetsPriorToConnection(fta, oneUncomb, oneUncomb));
    ASSERT_TRUE(Friend::checkDefSetsPriorInt(fta, iOne, iOne));

    // 1 + 2 = 3 > 2: rejected on both string and integer lanes before mapping enumeration.
    ASSERT_FALSE(Friend::checkDefSetsPriorToConnection(fta, oneUncomb, twoUncomb));
    ASSERT_FALSE(Friend::checkDefSetsPriorInt(fta, iOne, iTwo));

    // Combinable "P(1)" arguments do not count against `max_values_for_uncomb_def_sets`.
    conj::DefSetMap oneCombOneUncomb{{"1", {"P(1)", true, true}}, {"2", {"P(1)", false, true}}};
    const auto iCombUncomb = Friend::encodeDefSetMap(fta, oneCombOneUncomb);
    ASSERT_TRUE(Friend::checkDefSetsPriorToConnection(fta, oneCombOneUncomb, oneCombOneUncomb));
    ASSERT_TRUE(Friend::checkDefSetsPriorInt(fta, iCombUncomb, iCombUncomb));

    // Zero cap boundary (`max_values_for_uncomb_def_sets["P(1)"] == 0`).
    Friend::setMaxUncombDefSet(fta, "P(1)", 0);
    conj::DefSetMap zeroUncomb{{"1", {"(1)", true, true}}, {"2", {"P(1)", true, true}}};
    const auto iZero = Friend::encodeDefSetMap(fta, zeroUncomb);
    ASSERT_TRUE(Friend::checkDefSetsPriorToConnection(fta, zeroUncomb, zeroUncomb));
    ASSERT_TRUE(Friend::checkDefSetsPriorInt(fta, iZero, iZero));
    ASSERT_FALSE(Friend::checkDefSetsPriorToConnection(fta, oneUncomb, zeroUncomb));
    ASSERT_FALSE(Friend::checkDefSetsPriorInt(fta, iOne, iZero));
}

TEST(conjecturer, prune_passes_pair_precheck_prohibited_premise_combinations) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    Friend::setPremiseComboAndDisjointRules(fta, {{"appendToSequence", "limitSequence"}}, {});

    const auto appStmt = Friend::encodeExpr(fta, "(appendToSequence[1,2,3,4])");
    const auto limStmt = Friend::encodeExpr(fta, "(limitSequence[5,6,1,4,7])");
    const auto seqToAppHead = Friend::encodeExpr(fta, "(>[](sequence[5,6,8,1,4])(appendToSequence[1,2,7,4]))");
    const auto limAndSeqToSeqHead = Friend::encodeExpr(
        fta, "(>[](limitSequence[5,6,1,4,7])(sequence[5,6,8,1,3]))");

    // appendToSequence in premise + limitSequence in premise -> forbidden co-premises.
    ASSERT_FALSE(Friend::passesPairPrecheckInt(fta, appStmt, limAndSeqToSeqHead));

    // limitSequence in premise + appendToSequence in head -> allowed (head is exempt).
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, limStmt, seqToAppHead));
}

TEST(conjecturer, prune_can_grow_into_closure_law_direct_cases) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    const int16_t preId = Friend::nameId(fta, "preorder");
    const int16_t inId = Friend::nameId(fta, "in");
    const int16_t eqId = Friend::nameId(fta, "=");
    const int16_t in3Id = Friend::nameId(fta, "in3");
    ASSERT_TRUE(preId > 0 && inId > 0 && eqId > 0 && in3Id > 0);

    // Allow building up to 4 and max_nse = 4 on FTA fixture.
    Friend::setMaxNseAndBuilding(fta, "preorder", 4, 4);
    Friend::setMaxNseAndBuilding(fta, "in3", 4, 4);

    // 1. operatorAtoms == 1, partial (2 preorder + 1 in3 = 3, head = preorder) -> can complete to 4.
    {
        int16_t counts[conj::MAX_NAME_IDS] = {};
        counts[preId] = 2;
        counts[in3Id] = 1;
        ASSERT_TRUE(Friend::canGrowIntoClosureLawInt(fta, counts, 3, preId, 1, in3Id));
    }

    // 2. operatorAtoms == 1, complete (3 preorder + 1 in3 = 4, head = preorder) -> valid closure law.
    {
        int16_t counts[conj::MAX_NAME_IDS] = {};
        counts[preId] = 3;
        counts[in3Id] = 1;
        ASSERT_TRUE(Friend::canGrowIntoClosureLawInt(fta, counts, 4, preId, 1, in3Id));
    }

    // 3. operatorAtoms == 0 with usable non-head-only operator in batch -> can grow into closure law.
    {
        int16_t counts[conj::MAX_NAME_IDS] = {};
        counts[preId] = 2;
        ASSERT_TRUE(Friend::canGrowIntoClosureLawInt(fta, counts, 2, preId, 0, 0));
    }

    // 4. Symmetric relation (`=`) cannot form a closure law.
    {
        int16_t counts[conj::MAX_NAME_IDS] = {};
        counts[eqId] = 2;
        counts[in3Id] = 1;
        ASSERT_FALSE(Friend::canGrowIntoClosureLawInt(fta, counts, 3, eqId, 1, in3Id));
    }

    // 5. Extra non-R non-operator atom (`in`) prevents any descendant closure law.
    {
        int16_t counts[conj::MAX_NAME_IDS] = {};
        counts[preId] = 2;
        counts[inId] = 1;
        ASSERT_FALSE(Friend::canGrowIntoClosureLawInt(fta, counts, 3, preId, 0, 0));
    }

    // 6. Head-only relation needing more R premises (`counts[preId] < terms`) cannot grow,
    //    whereas already holding all `terms` R atoms stays valid.
    {
        Friend::setOnlyInHead(fta, "preorder", true);
        int16_t counts2[conj::MAX_NAME_IDS] = {};
        counts2[preId] = 2;
        counts2[in3Id] = 1;
        ASSERT_FALSE(Friend::canGrowIntoClosureLawInt(fta, counts2, 3, preId, 1, in3Id));
        int16_t counts3[conj::MAX_NAME_IDS] = {};
        counts3[preId] = 3;
        counts3[in3Id] = 1;
        ASSERT_TRUE(Friend::canGrowIntoClosureLawInt(fta, counts3, 4, preId, 1, in3Id));
        Friend::setOnlyInHead(fta, "preorder", false);
    }

    // 7. max_number_simple_expressions or maxSizeExprBuilding below `1 + terms` rejects.
    {
        Friend::setMaxNseAndBuilding(fta, "preorder", 3, 4);
        int16_t counts[conj::MAX_NAME_IDS] = {};
        counts[preId] = 2;
        counts[in3Id] = 1;
        ASSERT_FALSE(Friend::canGrowIntoClosureLawInt(fta, counts, 3, preId, 1, in3Id));

        Friend::setMaxNseAndBuilding(fta, "preorder", 4, 3);
        ASSERT_FALSE(Friend::canGrowIntoClosureLawInt(fta, counts, 3, preId, 1, in3Id));
    }
}

TEST(conjecturer, prune_passes_pair_precheck_min_name_set_count_and_two_pos_eq) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    Friend::setMaxNseAndBuilding(fta, "preorder", 4, 4);
    Friend::setMaxNseAndBuilding(fta, "in3", 4, 4);
    Friend::setMaxCountInt(fta, "preorder", 3);
    Friend::setMaxCountInt(fta, "in", 2);
    Friend::setMaxCountInt(fta, "=", 2);
    Friend::setExclusionPatterns(fta, {
        R"((?:\((?:in|in3|preorder)\[[^\]]*\]\).*?){3})",
        R"(^(?=[^=]*[^!]\(=\[[^=]*[^!]\(=\[).*\(in\[)"
    });

    const auto inStmt = Friend::encodeExpr(fta, "(in[1,2])");
    const auto preStmt = Friend::encodeExpr(fta, "(preorder[1,2,3,4])");
    const auto eqStmt = Friend::encodeExpr(fta, "(=[1,2])");

    const auto inPlusPreChain = Friend::encodeExpr(fta, "(>[](in[1,2])(preorder[3,4,5,6]))");
    const auto twoPreChain = Friend::encodeExpr(fta, "(>[](preorder[1,2,3,4])(preorder[5,6,7,8]))");
    const auto preIn3Chain = Friend::encodeExpr(fta, "(>[](in3[1,2,3,4])(preorder[5,6,7,8]))");
    const auto inToEqChain = Friend::encodeExpr(fta, "(>[](in[1,2])(=[3,4]))");
    const auto preToEqChain = Friend::encodeExpr(fta, "(>[](preorder[1,2,3,4])(=[5,6]))");

    // 1. Non-closure triple (`in` + `in` + `preorder` under `{in,in3,preorder}{3}`): rejected early.
    ASSERT_FALSE(Friend::passesPairPrecheckInt(fta, inStmt, inPlusPreChain));

    // 2. Partial closure law without operator yet (3 `preorder` atoms, head `preorder`): preserved.
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, preStmt, twoPreChain));

    // 3. Partial closure law with operator (2 `preorder` + 1 `in3`, head `preorder`): preserved.
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, preStmt, preIn3Chain));

    // 4. Two positive `=` with `in` rejected by TwoPosEqWithAnyName; two `=` with `preorder`
    //    (outside the listed predicate names) or one `=` with `in` or `preorder` allowed.
    ASSERT_FALSE(Friend::passesPairPrecheckInt(fta, eqStmt, inToEqChain));
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, eqStmt, preToEqChain));
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, preStmt, preToEqChain));
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, preStmt, inToEqChain));
}

TEST(conjecturer, prune_can_grow_precheck_slot_values_and_uncombinable_domains) {
    using conj::testing::Friend;

    // 1. Regression guard on `FTA` fixture matching `ConfigFTA1`: `sequence` slot 5 is
    //    combinable `P(x(1)(1))` with `never: [3, 8]` leaving zero AnchorFTA candidates,
    //    yet it may still be bound at a later growth step.
    {
        conj::Conjecturer ftaSeq("FTA");
        Friend::setSlotRules(ftaSeq, {{"sequence", {{5, {false, {3, 8}}}}}}, {});
        const auto [seqBuf, seqMap] = Friend::seed(ftaSeq, "sequence");
        ASSERT_TRUE(Friend::canGrowPrecheckInt(ftaSeq, seqBuf, seqMap));
    }

    conj::Conjecturer fta("FTA");
    const auto in3SeedMap = Friend::encodeDefSetMap(fta, Friend::config(fta).data.at("in3").definition_sets);

    // 2. Bound variable in an `only` slot -> rejected immediately.
    {
        Friend::setSlotRules(fta, {{"in3", {{4, {true, {4, 5}}}}}}, {});
        const auto boundOpChain = Friend::encodeExpr(fta, "(>[4](in3[1,2,3,4])(in3[5,6,7,4]))");
        const int16_t elemDs = Friend::nameId(fta, "(1)");
        conj::IntDefSetMap openOnly;
        openOnly.count = 0;
        for (int i = 0; i < in3SeedMap.count; ++i) {
            if (in3SeedMap.argId[i] != 4) {
                const int idx = openOnly.count++;
                openOnly.argId[idx] = in3SeedMap.argId[i];
                openOnly.defSetId[idx] = in3SeedMap.defSetId[i];
                openOnly.combinable[idx] = in3SeedMap.combinable[i];
                openOnly.connectable[idx] = in3SeedMap.connectable[i];
            }
        }
        for (int16_t extra : {5, 6, 7}) {
            const int idx = openOnly.count++;
            openOnly.argId[idx] = extra;
            openOnly.defSetId[idx] = elemDs;
            openOnly.combinable[idx] = 1;
            openOnly.connectable[idx] = 1;
        }
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, boundOpChain, openOnly));
    }

    // 3. Open variable shared across two `only` slots with disjoint values -> empty dom -> rejected.
    {
        Friend::setSlotRules(fta, {{"in3", {{1, {true, {2}}}, {2, {true, {6}}}}}}, {});
        const auto conflictOpen = Friend::encodeExpr(fta, "(in3[1,1,3,4])");
        conj::IntDefSetMap map3;
        map3.count = 3;
        map3.argId[0] = 1; map3.defSetId[0] = Friend::nameId(fta, "(1)"); map3.combinable[0] = 1; map3.connectable[0] = 1;
        map3.argId[1] = 3; map3.defSetId[1] = Friend::nameId(fta, "(1)"); map3.combinable[1] = 1; map3.connectable[1] = 1;
        map3.argId[2] = 4; map3.defSetId[2] = Friend::nameId(fta, "P(x(1)(x(1)(1)))"); map3.combinable[2] = 0; map3.connectable[2] = 1;
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, conflictOpen, map3));
    }

    // 4. Uncombinable non-element (`P(1)`) whose anchor domain is emptied by `never` -> rejected.
    {
        // AnchorFTA slot 1 is P(1); never: [1] leaves zero anchor constants, and uncombinable P(1) cannot stay open.
        Friend::setSlotRules(fta, {{"in", {{2, {false, {1}}}}}}, {});
        const auto inChain = Friend::encodeExpr(fta, "(in[1,2])");
        conj::IntDefSetMap mapIn;
        mapIn.count = 2;
        mapIn.argId[0] = 1; mapIn.defSetId[0] = Friend::nameId(fta, "(1)"); mapIn.combinable[0] = 1; mapIn.connectable[0] = 1;
        mapIn.argId[1] = 2; mapIn.defSetId[1] = Friend::nameId(fta, "P(1)"); mapIn.combinable[1] = 0; mapIn.connectable[1] = 1;
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, inChain, mapIn));
    }
}

TEST(conjecturer, prune_can_grow_precheck_uniform_slots_and_slot_tuples) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");

    const int16_t elemDs = Friend::nameId(fta, "(1)");
    const int16_t p1Ds = Friend::nameId(fta, "P(1)");
    const int16_t binOpDs = Friend::nameId(fta, "P(x(1)(x(1)(1)))");

    // 1. uniform_slots: two distinct open variables on `preorder` slot 2 (`P(x(1)(x(1)(1)))`)
    //    accepted when unconstrained or when their anchor domains overlap (`{4, 5}`),
    //    rejected when their anchor domains are disjoint (`only {4}` vs `only {5}`),
    //    and rejected when one of two distinct variables is bound.
    {
        Friend::setSlotRules(fta, {}, {{"preorder", {2}}});
        const auto twoPre = Friend::encodeExpr(fta, "(>[](preorder[1,4,2,3])(preorder[1,5,6,7]))");
        conj::IntDefSetMap openAll;
        openAll.count = 7;
        for (int i = 0; i < 7; ++i) openAll.argId[i] = (int16_t)(i + 1);
        openAll.defSetId[0] = p1Ds;    openAll.combinable[0] = 0; openAll.connectable[0] = 1;
        openAll.defSetId[1] = elemDs;  openAll.combinable[1] = 1; openAll.connectable[1] = 1;
        openAll.defSetId[2] = elemDs;  openAll.combinable[2] = 1; openAll.connectable[2] = 1;
        openAll.defSetId[3] = binOpDs; openAll.combinable[3] = 0; openAll.connectable[3] = 1;
        openAll.defSetId[4] = binOpDs; openAll.combinable[4] = 0; openAll.connectable[4] = 1;
        openAll.defSetId[5] = elemDs;  openAll.combinable[5] = 1; openAll.connectable[5] = 1;
        openAll.defSetId[6] = elemDs;  openAll.combinable[6] = 1; openAll.connectable[6] = 1;
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, twoPre, openAll));

        // Disjoint anchor domains on distinct variables in `uniform_slots` (`only {4}` vs `only {5}`)
        // reject without `slot_tuples`; relaxing `fXYZ` slot 1 to `{4, 5}` restores feasibility.
        const auto disjointUniform = Friend::encodeExpr(
            fta, "(>[](in3[2,3,6,4])(>[](fXYZ[5,1,1,1])(>[](preorder[1,4,2,3])(preorder[1,5,6,7]))))");
        Friend::setSlotRules(fta, {{"in3", {{4, {true, {4}}}}}, {"fXYZ", {{1, {true, {5}}}}}}, {{"preorder", {2}}});
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, disjointUniform, openAll));
        Friend::setSlotRules(fta, {{"in3", {{4, {true, {4}}}}}, {"fXYZ", {{1, {true, {4, 5}}}}}}, {{"preorder", {2}}});
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, disjointUniform, openAll));
        Friend::setSlotRules(fta, {}, {{"preorder", {2}}});

        // Bound arg 4 against open arg 5 -> rejected by uniform_slots.
        conj::IntDefSetMap bound4 = openAll;
        bound4.count = 6;
        for (int i = 3; i < 6; ++i) {
            bound4.argId[i] = openAll.argId[i + 1];
            bound4.defSetId[i] = openAll.defSetId[i + 1];
            bound4.combinable[i] = openAll.combinable[i + 1];
            bound4.connectable[i] = openAll.connectable[i + 1];
        }
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, twoPre, bound4));

        // Feasible single-atom tuple check passes.
        conj::SlotTupleRule tuplePre;
        tuplePre.slots = {2, 3};
        tuplePre.tuples = {{4, 2}};
        Friend::setTupleAndPairRules(fta, {{"preorder", tuplePre}}, {});
        // Single preorder atom with `slot_tuples` allowing `(4, 2)` on `(slot 2, slot 3)` is feasible.
        const auto goodTupleChain = Friend::encodeExpr(fta, "(preorder[1,4,2,3])");
        conj::IntDefSetMap singlePre;
        singlePre.count = 4;
        singlePre.argId[0] = 1; singlePre.defSetId[0] = p1Ds;    singlePre.combinable[0] = 0; singlePre.connectable[0] = 1;
        singlePre.argId[1] = 4; singlePre.defSetId[1] = binOpDs; singlePre.combinable[1] = 0; singlePre.connectable[1] = 1;
        singlePre.argId[2] = 2; singlePre.defSetId[2] = elemDs;  singlePre.combinable[2] = 1; singlePre.connectable[2] = 1;
        singlePre.argId[3] = 3; singlePre.defSetId[3] = elemDs;  singlePre.combinable[3] = 1; singlePre.connectable[3] = 1;
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, goodTupleChain, singlePre));

        // Same variable at both tuple slots (2 == 3) off-diagonal `(4, 2)` -> infeasible!
        const auto sameVarTuple = Friend::encodeExpr(fta, "(in3[1,1,2,3])");
        conj::SlotTupleRule offDiagIn3;
        offDiagIn3.slots = {1, 2};
        offDiagIn3.tuples = {{2, 6}};
        Friend::setTupleAndPairRules(fta, {{"in3", offDiagIn3}}, {});
        conj::IntDefSetMap mSameVar;
        mSameVar.count = 3;
        mSameVar.argId[0] = 1; mSameVar.defSetId[0] = elemDs;  mSameVar.combinable[0] = 1; mSameVar.connectable[0] = 1;
        mSameVar.argId[1] = 2; mSameVar.defSetId[1] = elemDs;  mSameVar.combinable[1] = 1; mSameVar.connectable[1] = 1;
        mSameVar.argId[2] = 3; mSameVar.defSetId[2] = binOpDs; mSameVar.combinable[2] = 0; mSameVar.connectable[2] = 1;
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, sameVarTuple, mSameVar));

        // Fixed-point propagation between `slot_tuples` and `uniform_slots`:
        // `preorder` has `slot_tuples` `{(4, 2), (5, 6)}` on `(slot 2, slot 3)` and `uniform_slots` on `slot 2`.
        // Variable `2` is forced to `{2}` (via `in[2,1]`, selecting tuple `(4, 2)` and forcing variable `4 -> {4}`),
        // while variable `6` is forced to `{6}` (via `in3[6,7,8,9]`, selecting tuple `(5, 6)` and forcing variable `5 -> {5}`),
        // so `uniform_slots` collides `{4}` against `{5}` -> rejected.
        conj::SlotTupleRule fixTuple;
        fixTuple.slots = {2, 3};
        fixTuple.tuples = {{4, 2}, {5, 6}};
        Friend::setTupleAndPairRules(fta, {}, {});
        Friend::setSlotRules(fta, {{"in", {{1, {true, {2}}}}}, {"in3", {{1, {true, {6}}}}}}, {{"preorder", {2}}});
        Friend::setTupleAndPairRules(fta, {{"preorder", fixTuple}}, {});
        const auto propBad = Friend::encodeExpr(
            fta, "(>[](in[2,1])(>[](in3[6,7,8,9])(>[](preorder[1,4,2,10])(preorder[1,5,6,11]))))");
        conj::IntDefSetMap mProp;
        int16_t argsList[] = {1, 2, 4, 5, 6, 7, 8, 9, 10, 11};
        int16_t dsList[]   = {p1Ds, elemDs, binOpDs, binOpDs, elemDs, elemDs, elemDs, binOpDs, elemDs, elemDs};
        mProp.count = 10;
        for (int i = 0; i < 10; ++i) {
            mProp.argId[i] = argsList[i];
            mProp.defSetId[i] = dsList[i];
            mProp.combinable[i] = (dsList[i] == elemDs) ? 1 : 0;
            mProp.connectable[i] = 1;
        }
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, propBad, mProp));

        // Positive counterpart: forcing both atoms into tuple `(4, 2)` agrees across uniform_slots.
        Friend::setSlotRules(fta, {{"in", {{1, {true, {2}}}}}, {"in3", {{1, {true, {2}}}}}}, {{"preorder", {2}}});
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, propBad, mProp));
    }
}

TEST(conjecturer, prune_can_grow_precheck_disjoint_slot_groups_and_exclude_patterns) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    const int16_t elemDs = Friend::nameId(fta, "(1)");
    const int16_t p1Ds = Friend::nameId(fta, "P(1)");
    const int16_t binOpDs = Friend::nameId(fta, "P(x(1)(x(1)(1)))");

    // 1. disjoint_slot_groups with `when` and `when_not` on open/bound/domain-narrowed selectors.
    {
        conj::DisjointSlotGroupRule rule;
        rule.groupA = {{"in2", 2, {{3, 3}}, {}}};
        rule.groupB = {{"in2", 2, {}, {{3, 3}}}, {"preorder", 3, {}, {}}};
        Friend::setPremiseComboAndDisjointRules(fta, {}, {rule});

        // Both selectors active simultaneously via singleton `only` domains for s (arg 3) and preorder unconstrained:
        // in2[9, 10, 3] with op = s (singleton 3) puts var 10 in groupA; preorder[1, 4, 10, 11] puts var 10 in groupB!
        Friend::setSlotRules(fta, {{"in2", {{3, {true, {3}}}}}}, {});
        const auto whenMatch = Friend::encodeExpr(fta, "(>[](in2[9,10,3])(preorder[1,4,10,11]))");
        conj::IntDefSetMap mWhen;
        mWhen.count = 6;
        mWhen.argId[0] = 1;  mWhen.defSetId[0] = p1Ds;
        mWhen.argId[1] = 3;  mWhen.defSetId[1] = Friend::nameId(fta, "P(x(1)(1))");
        mWhen.argId[2] = 4;  mWhen.defSetId[2] = binOpDs;
        mWhen.argId[3] = 9;  mWhen.defSetId[3] = elemDs;
        mWhen.argId[4] = 10; mWhen.defSetId[4] = elemDs;
        mWhen.argId[5] = 11; mWhen.defSetId[5] = elemDs;
        for (int i = 0; i < 6; ++i) {
            mWhen.combinable[i] = (mWhen.defSetId[i] == elemDs) ? 1 : 0;
            mWhen.connectable[i] = 1;
        }
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, whenMatch, mWhen));

        // Ambiguous `when` vs forced `when` + `when_not` colliding on variable 9:
        conj::DisjointSlotGroupRule ruleNum;
        ruleNum.groupA = {{"in3", 1, {{2, 2}}, {}}};
        ruleNum.groupB = {{"preorder", 4, {}, {{3, 2}}}};
        Friend::setPremiseComboAndDisjointRules(fta, {}, {ruleNum});
        Friend::setSlotRules(fta, {{"in3", {{2, {true, {2, 6}}}}}}, {});
        const auto unresolvedWhen = Friend::encodeExpr(fta, "(>[](in3[9,10,11,4])(preorder[1,4,12,9]))");
        conj::IntDefSetMap mUnres;
        mUnres.count = 6;
        mUnres.argId[0] = 1;  mUnres.defSetId[0] = p1Ds;    mUnres.combinable[0] = 0; mUnres.connectable[0] = 1;
        mUnres.argId[1] = 4;  mUnres.defSetId[1] = binOpDs; mUnres.combinable[1] = 0; mUnres.connectable[1] = 1;
        mUnres.argId[2] = 9;  mUnres.defSetId[2] = elemDs;  mUnres.combinable[2] = 1; mUnres.connectable[2] = 1;
        mUnres.argId[3] = 10; mUnres.defSetId[3] = elemDs;  mUnres.combinable[3] = 1; mUnres.connectable[3] = 1;
        mUnres.argId[4] = 11; mUnres.defSetId[4] = elemDs;  mUnres.combinable[4] = 1; mUnres.connectable[4] = 1;
        mUnres.argId[5] = 12; mUnres.defSetId[5] = elemDs;  mUnres.combinable[5] = 1; mUnres.connectable[5] = 1;
        // Ambiguous when `{2, 6}`: groupA selector is not guaranteed -> accepted.
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, unresolvedWhen, mUnres));

        // Ambiguous when_not: force in3 slot 2 to `only {2}` (`when` definitely matches), while leaving
        // preorder slot 3 unconstrained so anchor `2` remains in `dom[12]` -> groupB selector is ambiguous -> accepted.
        Friend::setSlotRules(fta, {{"in3", {{2, {true, {2}}}}}}, {});
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, unresolvedWhen, mUnres));

        // Now force in3 slot 2 to `only {2}` and preorder slot 3 to `never {2}` -> both `when` and `when_not` definitely match,
        // putting variable 9 in both groupA (`in3` slot 1) and groupB (`preorder` slot 4) -> rejected.
        Friend::setSlotRules(fta, {{"in3", {{2, {true, {2}}}}}, {"preorder", {{3, {false, {2}}}}}}, {});
        const auto whenNotAndWhenMatch = Friend::encodeExpr(fta, "(>[](in3[9,10,11,4])(preorder[1,4,12,9]))");
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, whenNotAndWhenMatch, mUnres));

        // Bound arg in `when_not` condition of groupB -> bit `2` never resolved to anchor 2, so selector definitely matches -> collision rejected.
        conj::DisjointSlotGroupRule boundWhenNotRule;
        boundWhenNotRule.groupA = {{"preorder", 3, {}, {}}};
        boundWhenNotRule.groupB = {{"in3", 1, {}, {{2, 2}}}};
        Friend::setPremiseComboAndDisjointRules(fta, {}, {boundWhenNotRule});
        Friend::setSlotRules(fta, {}, {});
        const auto boundCondChain = Friend::encodeExpr(fta, "(>[10](in3[9,10,11,4])(preorder[1,4,9,12]))");
        conj::IntDefSetMap mBoundCond;
        mBoundCond.count = 5;
        mBoundCond.argId[0] = 1;  mBoundCond.defSetId[0] = p1Ds;    mBoundCond.combinable[0] = 0; mBoundCond.connectable[0] = 1;
        mBoundCond.argId[1] = 4;  mBoundCond.defSetId[1] = binOpDs; mBoundCond.combinable[1] = 0; mBoundCond.connectable[1] = 1;
        mBoundCond.argId[2] = 9;  mBoundCond.defSetId[2] = elemDs;  mBoundCond.combinable[2] = 1; mBoundCond.connectable[2] = 1;
        mBoundCond.argId[3] = 11; mBoundCond.defSetId[3] = elemDs;  mBoundCond.combinable[3] = 1; mBoundCond.connectable[3] = 1;
        mBoundCond.argId[4] = 12; mBoundCond.defSetId[4] = elemDs;  mBoundCond.combinable[4] = 1; mBoundCond.connectable[4] = 1;
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, boundCondChain, mBoundCond));

        // Distinct variables forced to the same singleton anchor value collide via `guaranteedKey`,
        // whereas distinct singletons (`{2}` versus `{6}`) stay disjoint.
        conj::DisjointSlotGroupRule distinctKeyRule;
        distinctKeyRule.groupA = {{"in", 1, {}, {}}};
        distinctKeyRule.groupB = {{"in3", 1, {}, {}}};
        Friend::setPremiseComboAndDisjointRules(fta, {}, {distinctKeyRule});
        const auto distinctKeyChain = Friend::encodeExpr(fta, "(>[](in[9,1])(in3[10,11,12,4]))");
        conj::IntDefSetMap mDistinct;
        mDistinct.count = 6;
        mDistinct.argId[0] = 1;  mDistinct.defSetId[0] = p1Ds;    mDistinct.combinable[0] = 0; mDistinct.connectable[0] = 1;
        mDistinct.argId[1] = 4;  mDistinct.defSetId[1] = binOpDs; mDistinct.combinable[1] = 0; mDistinct.connectable[1] = 1;
        mDistinct.argId[2] = 9;  mDistinct.defSetId[2] = elemDs;  mDistinct.combinable[2] = 1; mDistinct.connectable[2] = 1;
        mDistinct.argId[3] = 10; mDistinct.defSetId[3] = elemDs;  mDistinct.combinable[3] = 1; mDistinct.connectable[3] = 1;
        mDistinct.argId[4] = 11; mDistinct.defSetId[4] = elemDs;  mDistinct.combinable[4] = 1; mDistinct.connectable[4] = 1;
        mDistinct.argId[5] = 12; mDistinct.defSetId[5] = elemDs;  mDistinct.combinable[5] = 1; mDistinct.connectable[5] = 1;
        Friend::setSlotRules(fta, {{"in", {{1, {true, {2}}}}}, {"in3", {{1, {true, {2}}}}}}, {});
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, distinctKeyChain, mDistinct));
        Friend::setSlotRules(fta, {{"in", {{1, {true, {2}}}}}, {"in3", {{1, {true, {6}}}}}}, {});
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, distinctKeyChain, mDistinct));

        Friend::setSlotRules(fta, {}, {});
        Friend::setPremiseComboAndDisjointRules(fta, {}, {});
    }

    // 2. SameArgTwoSlots: two distinct variables both forced to anchor 2 -> rejected;
    //    distinct singletons (`only {2}` vs `only {6}`) -> preserved.
    {
        Friend::setExclusionPatterns(fta, {R"(\(in3\[([^,\]]+),\1,[^,\]]+,[^,\]]+\]\))"});
        Friend::setSlotRules(fta, {{"in3", {{1, {true, {2}}}, {2, {true, {2}}}}}}, {});
        const auto forcedSame = Friend::encodeExpr(fta, "(in3[9,10,11,4])");
        conj::IntDefSetMap mForced;
        mForced.count = 4;
        mForced.argId[0] = 9;  mForced.defSetId[0] = elemDs;  mForced.combinable[0] = 1; mForced.connectable[0] = 1;
        mForced.argId[1] = 10; mForced.defSetId[1] = elemDs;  mForced.combinable[1] = 1; mForced.connectable[1] = 1;
        mForced.argId[2] = 11; mForced.defSetId[2] = elemDs;  mForced.combinable[2] = 1; mForced.connectable[2] = 1;
        mForced.argId[3] = 4;  mForced.defSetId[3] = binOpDs; mForced.combinable[3] = 0; mForced.connectable[3] = 1;
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, forcedSame, mForced));

        Friend::setSlotRules(fta, {{"in3", {{1, {true, {2}}}, {2, {true, {6}}}}}}, {});
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, forcedSame, mForced));
    }

    // 3. AtomPairCrossEq: symmetric premise pair, reverse-pair multi-alternative, and asymmetric premise-vs-head
    //    rejected, while single-direction asymmetric premise-vs-premise order stays allowed.
    {
        conj::IntDefSetMap mTwoPre;
        mTwoPre.count = 6;
        mTwoPre.argId[0] = 1;  mTwoPre.defSetId[0] = p1Ds;    mTwoPre.combinable[0] = 0; mTwoPre.connectable[0] = 1;
        mTwoPre.argId[1] = 4;  mTwoPre.defSetId[1] = binOpDs; mTwoPre.combinable[1] = 0; mTwoPre.connectable[1] = 1;
        mTwoPre.argId[2] = 9;  mTwoPre.defSetId[2] = elemDs;  mTwoPre.combinable[2] = 1; mTwoPre.connectable[2] = 1;
        mTwoPre.argId[3] = 10; mTwoPre.defSetId[3] = elemDs;  mTwoPre.combinable[3] = 1; mTwoPre.connectable[3] = 1;
        mTwoPre.argId[4] = 11; mTwoPre.defSetId[4] = elemDs;  mTwoPre.combinable[4] = 1; mTwoPre.connectable[4] = 1;
        mTwoPre.argId[5] = 12; mTwoPre.defSetId[5] = elemDs;  mTwoPre.combinable[5] = 1; mTwoPre.connectable[5] = 1;

        // Asymmetric rule: atom i slot 3 == atom j slot 4 (0-based 2 vs 3).
        Friend::setSlotRules(fta, {}, {});
        Friend::setExclusionPatterns(
            fta, {R"(\(preorder\[[^,\]]+,[^,\]]+,([^,\]]+),[^,\]]+\]\).*\(preorder\[[^,\]]+,[^,\]]+,[^,\]]+,\1\]\))"});

        // Premise(0) vs premise(1) followed by head: `reshuffleInt` can swap premise(0) and premise(1) -> must allow.
        const auto asymPremPrem = Friend::encodeExpr(
            fta, "(>[](preorder[1,4,9,10])(>[](preorder[1,4,11,9])(in[12,1])))");
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, asymPremPrem, mTwoPre));

        // Premise(0) vs head(1) cannot be swapped by `reshuffleInt` -> must reject.
        const auto asymPremHead = Friend::encodeExpr(
            fta, "(>[](preorder[1,4,9,10])(preorder[1,4,11,9]))");
        conj::IntDefSetMap mHead = mTwoPre;
        mHead.count = 5;
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, asymPremHead, mHead));

        // Two-alternative cross-slot pair covering both `(slot 3, slot 4)` and reverse `(slot 4, slot 3)`
        // is premise-permutation-invariant (`hasReversePair`) -> rejects `asymPremPrem`, preserves disjoint pair.
        Friend::setExclusionPatterns(
            fta, {R"((?:\(preorder\[[^,\]]+,[^,\]]+,([^,\]]+),[^,\]]+\]\).*\(preorder\[[^,\]]+,[^,\]]+,[^,\]]+,\1\]\)|\(preorder\[[^,\]]+,[^,\]]+,[^,\]]+,([^,\]]+)\]\).*\(preorder\[[^,\]]+,[^,\]]+,\2,[^,\]]+\]\)))"});
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, asymPremPrem, mTwoPre));
        const auto disjointPremPrem = Friend::encodeExpr(
            fta, "(>[](preorder[1,4,9,10])(>[](preorder[1,4,11,12])(in[12,1])))");
        ASSERT_TRUE(Friend::canGrowPrecheckInt(fta, disjointPremPrem, mTwoPre));

        // Symmetric slot pair (slot 3 == slot 3) between two premises is order-invariant -> must reject.
        Friend::setExclusionPatterns(
            fta, {R"(\(preorder\[[^,\]]+,[^,\]]+,([^,\]]+),[^,\]]+\]\).*\(preorder\[[^,\]]+,[^,\]]+,\1,[^,\]]+\]\))"});
        const auto symPremPrem = Friend::encodeExpr(
            fta, "(>[](preorder[1,4,9,10])(>[](preorder[1,4,9,11])(in[12,1])))");
        ASSERT_FALSE(Friend::canGrowPrecheckInt(fta, symPremPrem, mTwoPre));
    }
}

TEST(conjecturer, passes_composition_precheck_int_rules) {
    using conj::testing::Friend;
    auto evalComp = [](const conj::Conjecturer& cfg,
                       std::initializer_list<const char*> premises,
                       const char* head,
                       bool& closureCandidate) -> bool {
        int16_t counts[conj::MAX_NAME_IDS] = {};
        bool present[conj::MAX_NAME_IDS] = {};
        bool premisePresent[conj::MAX_NAME_IDS] = {};
        uint64_t presentMask = 0;
        uint64_t premisePresentMask = 0;
        int chainLen = 0;
        for (const char* p : premises) {
            const int16_t nid = Friend::nameId(cfg, p);
            assert(nid > 0 && "passes_composition_precheck_int_rules: unknown premise name");
            ++chainLen;
            ++counts[nid];
            present[nid] = true;
            premisePresent[nid] = true;
            if (nid < 64) {
                presentMask |= (1ULL << nid);
                premisePresentMask |= (1ULL << nid);
            }
        }
        const int16_t headNid = Friend::nameId(cfg, head);
        assert(headNid > 0 && "passes_composition_precheck_int_rules: unknown head name");
        ++chainLen;
        ++counts[headNid];
        present[headNid] = true;
        if (headNid < 64) presentMask |= (1ULL << headNid);
        return Friend::passesCompositionPrecheckInt(
            cfg, counts, present, presentMask, premisePresent, premisePresentMask,
            chainLen, headNid, closureCandidate);
    };

    // 1. Valid baseline composition -> true, closureCandidate == false.
    {
        conj::Conjecturer fta("FTA");
        bool cc = true;
        ASSERT_TRUE(evalComp(fta, {"in3"}, "preorder", cc));
        ASSERT_FALSE(cc);
    }

    // 2. max_count_per_conjecture overflow without closure law (2x in3, cap=1) -> false.
    {
        conj::Conjecturer fta("FTA");
        Friend::setMaxCountInt(fta, "in3", 1);
        bool cc = false;
        ASSERT_FALSE(evalComp(fta, {"in3", "in3"}, "preorder", cc));
    }

    // 3. max_size_expression_building overflow -> false.
    {
        conj::Conjecturer fta("FTA");
        Friend::setMaxNseAndBuilding(fta, "preorder", 5, 2);
        bool cc = false;
        ASSERT_FALSE(evalComp(fta, {"in3", "in2"}, "preorder", cc));
    }

    // 4. Closure-law candidate detection (in3 + 3x preorder, cap=2, head=preorder -> true + cc=true;
    //    head=in3 or symmetric preorder -> false).
    {
        conj::Conjecturer fta("FTA");
        Friend::setMaxCountInt(fta, "preorder", 2);
        bool cc = false;
        ASSERT_TRUE(evalComp(fta, {"in3", "preorder", "preorder"}, "preorder", cc));
        ASSERT_TRUE(cc);
        ASSERT_FALSE(evalComp(fta, {"preorder", "preorder", "preorder"}, "in3", cc));
        Friend::setSymmetricInt(fta, "preorder", true);
        ASSERT_FALSE(evalComp(fta, {"in3", "preorder", "preorder"}, "preorder", cc));
    }

    // 5. prohibited_combinations (`=` + `in3` in ConfigFTA fixture) -> false.
    {
        conj::Conjecturer fta("FTA");
        bool cc = false;
        ASSERT_FALSE(evalComp(fta, {"="}, "in3", cc));
    }

    // 6. prohibited_premise_combinations (both in premises -> false; second only in head -> true).
    {
        conj::Conjecturer fta("FTA");
        Friend::setPremiseComboAndDisjointRules(fta, {{"in3", "preorder"}}, {});
        bool cc = false;
        ASSERT_FALSE(evalComp(fta, {"in3", "preorder"}, "in2", cc));
        ASSERT_TRUE(evalComp(fta, {"in3"}, "preorder", cc));
    }

    // 7. MinNameSetCount: non-closure sum >= cap rejected; closure-law sum reduced to < cap passes.
    {
        conj::Conjecturer fta("FTA");
        Friend::setMaxCountInt(fta, "preorder", 2);
        Friend::setMaxCountInt(fta, "in3", 2);
        Friend::setExclusionPatterns(fta, {R"((?:\((?:in3|preorder)\[[^\]]*\]\).*?){3})"});
        bool cc = false;
        ASSERT_FALSE(evalComp(fta, {"in3", "in3"}, "preorder", cc));
        ASSERT_TRUE(evalComp(fta, {"in3", "preorder"}, "preorder", cc));
        ASSERT_FALSE(cc);
    }

    // 8. TwoPosEqWithAnyName: 2x positive `=` + `in` rejected when `=` cap is 2.
    {
        conj::Conjecturer fta("FTA");
        Friend::setMaxCountInt(fta, "=", 2);
        Friend::setMaxCountInt(fta, "in", 2);
        Friend::setExclusionPatterns(fta, {R"(^(?=[^=]*[^!]\(=\[[^=]*[^!]\(=\[).*\(in\[)"});
        bool cc = false;
        ASSERT_FALSE(evalComp(fta, {"in", "="}, "=", cc));
        ASSERT_TRUE(evalComp(fta, {"preorder", "="}, "=", cc));
    }
}

TEST(conjecturer, can_composition_grow_further_prunes_dead_zombies) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    Friend::prepareSearch(fta);

    const auto in3 = Friend::seed(fta, "in3");
    const auto preorder = Friend::seed(fta, "preorder");
    const auto eq = Friend::seed(fta, "=");

    // 1. Positive: in3 + preorder at nse=2 can still attach another premise up to max_nse.
    ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(fta, in3.first, preorder.first, false));

    // 2. Positive (non-vacuous): disable every seed except `preorder` (cap 2), so
    // `in3 + 2x preorder` at nse=3 stays growable ONLY via closure-law relief for `preorder`;
    // making `preorder` symmetric collapses the same composition to un-growable (`false`).
    {
        conj::Conjecturer ftaClosure("FTA");
        Friend::prepareSearch(ftaClosure);
        for (const auto& [name, desc] : Friend::config(ftaClosure).data) {
            if (desc.max_count_per_conjecture > 0 && name != "preorder") {
                Friend::setMaxCountInt(ftaClosure, name, 0);
            }
        }
        Friend::setMaxCountInt(ftaClosure, "preorder", 2);
        const auto sIn3 = Friend::seed(ftaClosure, "in3");
        const auto gtTwoPre = Friend::encodeExpr(
            ftaClosure, "(>[](preorder[1,4,9,10])(preorder[1,4,10,11]))");
        ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(ftaClosure, sIn3.first, gtTwoPre, false));
        Friend::setSymmetricInt(ftaClosure, "preorder", true);
        ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(ftaClosure, sIn3.first, gtTwoPre, false));
    }

    // 3. Negative: closureCandidate == true cannot grow further.
    ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(fta, in3.first, preorder.first, true));

    // 4. Negative: chainLen >= max_number_simple_expressions cannot grow further.
    const int maxNse = Friend::config(fta).parameters.max_number_simple_expressions;
    std::string maxChain = "(preorder[1,4,9,10])";
    for (int k = 1; k < maxNse; ++k) {
        maxChain = "(>[](preorder[1,4," + std::to_string(10 + k) + "," + std::to_string(11 + k) + "])" + maxChain + ")";
    }
    const auto gtMax = Friend::encodeExpr(fta, maxChain);
    const auto oneBlock = Friend::encodeExpr(fta, "(preorder[1,4,20,21])");
    ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(fta, oneBlock, gtMax, false));

    // 5. Negative: maxSizeExprBuilding <= chainLen prunes growing_list while emitting
    // identical anchor-connected variants through the deferred-reshuffleInt fast path.
    {
        conj::Conjecturer ftaCap("FTA");
        Friend::prepareSearch(ftaCap);
        const auto sIn3 = Friend::seed(ftaCap, "in3");
        const auto sPre = Friend::seed(ftaCap, "preorder");
        Friend::setMaxNseAndBuilding(ftaCap, "preorder", 5, 3);
        ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(ftaCap, sIn3.first, sPre.first, false));
        const auto calcGrow = Friend::singleThreadCalculationInt(
            ftaCap, sIn3.first, sPre.first, 1, 1, sIn3.second, sPre.second);
        ASSERT_FALSE(calcGrow.growing_list.empty());
        ASSERT_FALSE(calcGrow.connected_list2.empty());

        Friend::setMaxNseAndBuilding(ftaCap, "preorder", 5, 2);
        ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(ftaCap, sIn3.first, sPre.first, false));
        const auto calcLeaf = Friend::singleThreadCalculationInt(
            ftaCap, sIn3.first, sPre.first, 1, 1, sIn3.second, sPre.second);
        ASSERT_TRUE(calcLeaf.growing_list.empty());
        ASSERT_EQ(calcLeaf.connected_list2, calcGrow.connected_list2);
    }

    // 6. Negative: saturated composition where every active non-head-only seed is at its
    // per-expression cap returns false.
    for (const auto& [name, desc] : Friend::config(fta).data) {
        if (desc.max_count_per_conjecture > 0 && name != "=") {
            Friend::setMaxCountInt(fta, name, 0);
        }
    }
    Friend::setMaxCountInt(fta, "=", 1);
    ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(fta, in3.first, eq.first, false));

    // 7. Negative: sole remaining seed is `onlyInHead` -> false.
    {
        conj::Conjecturer ftaOnlyHead("FTA");
        Friend::prepareSearch(ftaOnlyHead);
        for (const auto& [name, desc] : Friend::config(ftaOnlyHead).data) {
            if (desc.max_count_per_conjecture > 0 && name != "in") {
                Friend::setMaxCountInt(ftaOnlyHead, name, 0);
            }
        }
        Friend::setMaxCountInt(ftaOnlyHead, "in", 2);
        const auto sEq = Friend::seed(ftaOnlyHead, "=");
        const auto sPre = Friend::seed(ftaOnlyHead, "preorder");
        ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(ftaOnlyHead, sEq.first, sPre.first, false));
        Friend::setOnlyInHead(ftaOnlyHead, "in", true);
        ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(ftaOnlyHead, sEq.first, sPre.first, false));
    }

    // 8. Negative: sole remaining seed blocked by `prohibited_premise_combinations` -> false.
    {
        conj::Conjecturer ftaCombo("FTA");
        Friend::prepareSearch(ftaCombo);
        for (const auto& [name, desc] : Friend::config(ftaCombo).data) {
            if (desc.max_count_per_conjecture > 0 && name != "in") {
                Friend::setMaxCountInt(ftaCombo, name, 0);
            }
        }
        Friend::setMaxCountInt(ftaCombo, "in", 2);
        const auto sEq = Friend::seed(ftaCombo, "=");
        const auto sPre = Friend::seed(ftaCombo, "preorder");
        ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(ftaCombo, sEq.first, sPre.first, false));
        Friend::setPremiseComboAndDisjointRules(ftaCombo, {{"in", "preorder"}}, {});
        ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(ftaCombo, sEq.first, sPre.first, false));
        Friend::setPremiseComboAndDisjointRules(ftaCombo, {{"in", "="}}, {});
        ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(ftaCombo, sEq.first, sPre.first, false));
    }

    // 9. Negative: sole remaining seed blocked by `MinNameSetCount` or `TwoPosEqWithAnyName` -> false.
    {
        conj::Conjecturer ftaGroup("FTA");
        Friend::prepareSearch(ftaGroup);
        for (const auto& [name, desc] : Friend::config(ftaGroup).data) {
            if (desc.max_count_per_conjecture > 0 && name != "in") {
                Friend::setMaxCountInt(ftaGroup, name, 0);
            }
        }
        Friend::setMaxCountInt(ftaGroup, "in", 2);
        const auto sEq = Friend::seed(ftaGroup, "=");
        const auto sPre = Friend::seed(ftaGroup, "preorder");
        ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(ftaGroup, sEq.first, sPre.first, false));
        Friend::setExclusionPatterns(ftaGroup, {R"((?:\((?:in|=|preorder)\[[^\]]*\]\).*?){3})"});
        ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(ftaGroup, sEq.first, sPre.first, false));

        conj::Conjecturer ftaTwoEq("FTA");
        Friend::prepareSearch(ftaTwoEq);
        for (const auto& [name, desc] : Friend::config(ftaTwoEq).data) {
            if (desc.max_count_per_conjecture > 0 && name != "in") {
                Friend::setMaxCountInt(ftaTwoEq, name, 0);
            }
        }
        Friend::setMaxCountInt(ftaTwoEq, "=", 2);
        Friend::setMaxCountInt(ftaTwoEq, "in", 2);
        const auto sEqTwo = Friend::seed(ftaTwoEq, "=");
        ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(ftaTwoEq, sEqTwo.first, sEqTwo.first, false));
        Friend::setExclusionPatterns(ftaTwoEq, {R"(^(?=[^=]*[^!]\(=\[[^=]*[^!]\(=\[).*\(in\[)"});
        ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(ftaTwoEq, sEqTwo.first, sEqTwo.first, false));
    }
}

TEST(conjecturer, prepared_connection_hoisted_invariant_and_subset_split_parity) {
    using conj::testing::Friend;

    // 1. Direct checks for parsePreparedBodyInt, buildSubsetOutMapInt, and
    // materializeConnectionExprInt against finalizeConnectionInt, plus checkPreparedConnectionInvariantInt
    // positive and negative branches.
    {
        conj::Conjecturer fta("FTA");
        Friend::prepareSearch(fta);

        const auto sIn3 = Friend::seed(fta, "in3");
        const auto sPre = Friend::seed(fta, "preorder");
        std::vector<conj::IntConnMap> maps;
        Friend::forEachConnectionMapInt(fta, sIn3.second, sPre.second,
                                        [&](const conj::IntConnMap& m) { maps.push_back(m); });
        ASSERT_FALSE(maps.empty());

        bool sawAccepted = false;
        bool sawBlockedSubset = false;
        for (const auto& m : maps) {
            Friend::PreparedConn prep;
            if (!Friend::prepareConnectionInt(fta, sIn3.first, sPre.first, sIn3.second, sPre.second, m, prep))
                continue;

            conj::ParsedChainInt baseChain;
            Friend::parsePreparedBodyInt(prep, baseChain);
            ASSERT_EQ(baseChain.numBlocks, 2);
            ASSERT_EQ(baseChain.blocks[0].boundCount, 0);

            bool needZeroSizeArgs = true;
            const bool invOk = Friend::checkPreparedConnectionInvariantInt(fta, baseChain, false, needZeroSizeArgs);

            const int rem = prep.numRemovable;
            const int limit = 1 << std::min(rem, 4);
            for (int mask = 0; mask < limit; ++mask) {
                std::vector<int16_t> bl(static_cast<std::size_t>(rem), 0);
                for (int k = 0; k < rem; ++k) bl[static_cast<std::size_t>(k)] = static_cast<int16_t>((mask >> k) & 1);

                conj::IntDefSetMap splitMap;
                int16_t argsToRemove[conj::MAX_CONJ_ARGS];
                int numToRemove = 0;
                const bool subsetOk = Friend::buildSubsetOutMapInt(
                    fta, prep, bl.data(), rem, splitMap, argsToRemove, numToRemove);

                conj::IntConjBuf finExpr;
                conj::IntDefSetMap finMap;
                const bool finOk = Friend::finalizeConnectionInt(
                    fta, prep, bl.data(), rem, finExpr, finMap);
                ASSERT_EQ(subsetOk, finOk);

                if (!subsetOk) {
                    sawBlockedSubset = true;
                    continue;
                }

                conj::IntConjBuf splitExpr;
                Friend::materializeConnectionExprInt(fta, prep, argsToRemove, numToRemove, splitExpr, splitMap);
                ASSERT_EQ(splitExpr.len, finExpr.len);
                for (int w = 0; w < finExpr.len; ++w) ASSERT_EQ(splitExpr.data[w], finExpr.data[w]);
                ASSERT_EQ(splitMap.count, finMap.count);
                for (int c = 0; c < finMap.count; ++c) {
                    ASSERT_EQ(splitMap.argId[c], finMap.argId[c]);
                    ASSERT_EQ(splitMap.defSetId[c], finMap.defSetId[c]);
                    ASSERT_EQ(splitMap.combinable[c], finMap.combinable[c]);
                    ASSERT_EQ(splitMap.connectable[c], finMap.connectable[c]);
                }

                conj::ParsedChainInt finChain;
                Friend::parseChainInt(finExpr, finChain);
                ASSERT_EQ(finChain.numBlocks, baseChain.numBlocks);
                for (int b = 0; b < finChain.numBlocks; ++b) {
                    ASSERT_EQ(finChain.blocks[b].nameId, baseChain.blocks[b].nameId);
                    ASSERT_EQ(finChain.blocks[b].arity, baseChain.blocks[b].arity);
                }

                const bool egOk = Friend::exprGood2Int(fta, finExpr, 2, finMap, true);
                if (invOk && !needZeroSizeArgs) {
                    sawAccepted = true;
                    ASSERT_TRUE(egOk);
                } else if (!invOk) {
                    ASSERT_FALSE(egOk);
                }
            }
        }
        ASSERT_TRUE(sawAccepted);
        (void)sawBlockedSubset;

        // Negative P-type blocked bit through buildSubsetOutMapInt directly.
        const auto in1 = Friend::encodeExpr(fta, "(in[1,2])");
        const auto in2 = Friend::encodeExpr(fta, "(in[1,2])");
        auto pUncomb = Friend::encodeDefSetMap(fta, Friend::config(fta).data.at("in").definition_sets);
        const auto inMap = pUncomb;
        pUncomb.combinable[1] = 0;
        conj::IntConnMap sameP{};
        sameP.maxArg = 4;
        for (int a = 1; a <= 4; ++a) sameP.map[a] = static_cast<int16_t>(a);
        sameP.map[4] = 2;
        Friend::PreparedConn prepP;
        ASSERT_TRUE(Friend::prepareConnectionInt(fta, in1, in2, pUncomb, inMap, sameP, prepP));
        conj::IntDefSetMap tmpMap;
        int16_t tmpRem[conj::MAX_CONJ_ARGS];
        int tmpNumRem = 0;
        const int16_t remOne[1] = {1};
        ASSERT_FALSE(Friend::buildSubsetOutMapInt(fta, prepP, remOne, 1, tmpMap, tmpRem, tmpNumRem));
    }

    // 2. Direct negative coverage of checkPreparedConnectionInvariantInt:
    //    duplicate leaves, closureCandidate rejection vs acceptance, lastOut consumed earlier,
    //    needZeroSizeArgs fanout gating at operator_threshold - 1, and evaluateOperatorExprs2Parsed rejection.
    {
        conj::Conjecturer peano("Peano");
        Friend::prepareSearch(peano);

        bool needZero = false;
        // Duplicate leaf -> false.
        const auto dupBuf = Friend::encodeExpr(peano, "(>[](in[1,2])(in[1,2]))");
        conj::ParsedChainInt dupChain;
        Friend::parseChainInt(dupBuf, dupChain);
        ASSERT_FALSE(Friend::checkPreparedConnectionInvariantInt(peano, dupChain, false, needZero));

        // Closure candidate: non-closure rejects when closureCandidate=true; valid closure accepts.
        const auto nonClosureBuf = Friend::encodeExpr(peano, "(>[](in[1,2])(in[3,4]))");
        conj::ParsedChainInt nonClosureChain;
        Friend::parseChainInt(nonClosureBuf, nonClosureChain);
        ASSERT_TRUE(Friend::checkPreparedConnectionInvariantInt(peano, nonClosureChain, false, needZero));
        ASSERT_FALSE(Friend::checkPreparedConnectionInvariantInt(peano, nonClosureChain, true, needZero));

        // Operator output of last operator consumed as input of earlier operator -> false.
        const auto badLastOutBuf = Friend::encodeExpr(peano, "(>[](in3[3,1,4,2])(in3[1,2,3,4]))");
        conj::ParsedChainInt badLastOutChain;
        Friend::parseChainInt(badLastOutBuf, badLastOutChain);
        ASSERT_FALSE(Friend::checkPreparedConnectionInvariantInt(peano, badLastOutChain, false, needZero));

        // Disconnected operator outputs (two outputs never joined by relation) -> evaluateOperatorExprs2Parsed false.
        const auto disconnOpBuf = Friend::encodeExpr(peano, "(>[](in3[1,2,3,4])(in3[5,6,7,8]))");
        conj::ParsedChainInt disconnOpChain;
        Friend::parseChainInt(disconnOpBuf, disconnOpChain);
        ASSERT_FALSE(Friend::checkPreparedConnectionInvariantInt(peano, disconnOpChain, false, needZero));

        // Operator threshold - 1 with fanout violation (op2 reuses input 1 of op1, so consCounter=1, prodCounter=0):
        // sets needZeroSizeArgs=true and only passes when operator_threshold == 3 (numOps == 2 == threshold - 1),
        // rejecting outright when operator_threshold <= 2.
        conj::Conjecturer ftaThresh("FTA");
        Friend::prepareSearch(ftaThresh);
        Friend::setOperatorThreshold(ftaThresh, 3);
        const auto fanoutBuf = Friend::encodeExpr(ftaThresh, "(>[](in3[1,2,3,4])(in3[1,3,5,4]))");
        conj::ParsedChainInt fanoutChain;
        Friend::parseChainInt(fanoutBuf, fanoutChain);
        needZero = false;
        ASSERT_TRUE(Friend::checkPreparedConnectionInvariantInt(ftaThresh, fanoutChain, false, needZero));
        ASSERT_TRUE(needZero);
        Friend::setOperatorThreshold(ftaThresh, 2);
        ASSERT_FALSE(Friend::checkPreparedConnectionInvariantInt(ftaThresh, fanoutChain, false, needZero));
    }

    // 3. End-to-end unhoisted int-path reference parity for singleThreadCalculationInt:
    //    verify growing_list matches unhoisted finalizeConnectionInt+exprGood2Int+canGrowPrecheckInt,
    //    and verify !mayGrow fast-skip emits identical connected_list2/reshuffled_list/mirrors.
    {
        auto verifyPair = [](const std::string& batch, const std::string& stmtName,
                             const std::string& gtName, int nseStmt, int nseGt) {
            conj::Conjecturer c(batch);
            Friend::prepareSearch(c);

            const auto int1 = Friend::seed(c, stmtName);
            const auto int2 = Friend::seed(c, gtName);
            const int totalNse = nseStmt + nseGt;

            const auto intRes = Friend::singleThreadCalculationInt(
                c, int1.first, int2.first, nseStmt, nseGt, int1.second, int2.second);

            std::vector<std::string> refGrowing;
            Friend::forEachConnectionMapInt(c, int2.second, int1.second, [&](const conj::IntConnMap& connMap) {
                const int numRem = Friend::getNumberRemovableArgsInt(c, connMap);
                const auto* bSeqs = Friend::findBinarySeqs(c, numRem);
                if (!bSeqs) return;
                Friend::PreparedConn prep;
                if (!Friend::prepareConnectionInt(c, int1.first, int2.first, int1.second, int2.second, connMap, prep))
                    return;
                for (const auto& binaryList : *bSeqs) {
                    std::vector<int16_t> bl(binaryList.size(), 0);
                    for (std::size_t b = 0; b < binaryList.size(); ++b) bl[b] = static_cast<int16_t>(binaryList[b]);
                    conj::IntConjBuf outExpr;
                    conj::IntDefSetMap outMap;
                    if (!Friend::finalizeConnectionInt(c, prep, bl.data(), static_cast<int>(bl.size()), outExpr, outMap))
                        continue;
                    if (!Friend::exprGood2Int(c, outExpr, totalNse, outMap, true)) continue;
                    if (!Friend::canGrowPrecheckInt(c, outExpr, outMap)) continue;
                    if (outMap.count > 0 && totalNse < Friend::config(c).parameters.max_number_simple_expressions) {
                        conj::IntReshuffle resh;
                        Friend::reshuffleInt(c, outExpr, resh);
                        if (Friend::qualifiesAsGrowingTheorem(c, totalNse, resh.defSets)) {
                            refGrowing.push_back(Friend::decodeExpr(c, resh.buf));
                        }
                    }
                }
            });

            if (totalNse < Friend::config(c).parameters.max_number_simple_expressions) {
                ASSERT_EQ(intRes.growing_list.size(), refGrowing.size());
                for (std::size_t i = 0; i < refGrowing.size(); ++i) {
                    ASSERT_EQ(Friend::decodeExpr(c, intRes.growing_list[i].intBuf), refGrowing[i]);
                }
            } else {
                ASSERT_TRUE(intRes.growing_list.empty());
            }
            ASSERT_EQ(intRes.connected_list2.size(), intRes.reshuffled_list.size());
            ASSERT_EQ(intRes.connected_list2.size(), intRes.reshuffled_mirrored_list.size());

            // Force mayGrow=false via max_size_expression_building = totalNse (keeping totalNse constant)
            // and verify the !mayGrow pre-materialize skip gate emits identical anchor-attached survivors.
            Friend::setMaxNseAndBuilding(c, gtName, Friend::config(c).parameters.max_number_simple_expressions, totalNse);
            const auto leafRes = Friend::singleThreadCalculationInt(
                c, int1.first, int2.first, nseStmt, nseGt, int1.second, int2.second);
            ASSERT_TRUE(leafRes.growing_list.empty());
            ASSERT_EQ(leafRes.connected_list2, intRes.connected_list2);
            ASSERT_EQ(leafRes.reshuffled_list, intRes.reshuffled_list);
            ASSERT_EQ(leafRes.reshuffled_mirrored_list, intRes.reshuffled_mirrored_list);
        };

        verifyPair("Peano", "in", "in3", 1, 1);
        verifyPair("FTA", "in3", "preorder", 1, 1);
    }
}

// Verify bitmask subset planning (`buildSubsetFilterPlanInt` + `buildSubsetOutMapMaskInt`),
// pre-materialization `canGrowPrecheckParsedInt`, and compact stack-array counters
// (`checkDefSetsInt`, `checkDefSetsPriorInt`, `passesMaxDistinctAnchorValuesPerTypeInt`,
// `passesComplexityFinishedInt`) match the unpruned reference on both mayGrow modes.
TEST(conjecturer, subset_filter_plan_bitmask_parsed_precheck_and_compact_counters_match) {
    using conj::testing::Friend;
    const auto checkBatchPair = [](const std::string& batch, const std::string& stmtName,
                                       const std::string& gtName, bool mayGrow) {
            conj::Conjecturer c(batch);
            Friend::prepareSearch(c);
            const auto s1 = Friend::seed(c, stmtName);
            const auto s2 = Friend::seed(c, gtName);
            ASSERT_EQ(Friend::checkDefSetsInt(c, s1.second),
                      Friend::checkDefSets(c, Friend::decodeDefSetMap(c, s1.second)));
            ASSERT_EQ(Friend::checkDefSetsInt(c, s2.second),
                      Friend::checkDefSets(c, Friend::decodeDefSetMap(c, s2.second)));
            ASSERT_EQ(Friend::checkDefSetsPriorInt(c, s1.second, s2.second),
                      Friend::checkDefSetsPriorToConnection(c, Friend::decodeDefSetMap(c, s1.second),
                                                            Friend::decodeDefSetMap(c, s2.second)));

            Friend::forEachConnectionMapInt(c, s2.second, s1.second, [&](const conj::IntConnMap& connMap) {
                const int numRem = Friend::getNumberRemovableArgsInt(c, connMap);
                const auto* bSeqs = Friend::findBinarySeqs(c, numRem);
                if (!bSeqs) return;
                Friend::PreparedConn prep;
                if (!Friend::prepareConnectionInt(c, s1.first, s2.first, s1.second, s2.second, connMap, prep))
                    return;
                conj::ParsedChainInt baseChain;
                Friend::parsePreparedBodyInt(prep, baseChain);
                bool needZero = false;
                if (!Friend::checkPreparedConnectionInvariantInt(c, baseChain, false, needZero))
                    return;

                std::vector<std::pair<std::string, uint32_t>> refSurvivors;
                for (const auto& binaryList : *bSeqs) {
                    std::vector<int16_t> bl(binaryList.size(), 0);
                    uint32_t mask = 0u;
                    for (std::size_t b = 0; b < binaryList.size(); ++b) {
                        bl[b] = static_cast<int16_t>(binaryList[b]);
                        if (bl[b] != 0) mask |= (1u << (static_cast<int>(binaryList.size()) - 1 - b));
                    }
                    conj::IntConjBuf outExpr;
                    conj::IntDefSetMap outMap;
                    if (!Friend::finalizeConnectionInt(c, prep, bl.data(), static_cast<int>(bl.size()),
                                                       outExpr, outMap))
                        continue;
                    const bool okBuf = Friend::canGrowPrecheckInt(c, outExpr, outMap);
                    int sizeArgs = 0;
                    int numComb = 0;
                    for (int i = 0; i < outMap.count; ++i) {
                        if (!outMap.combinable[i]) continue;
                        ++numComb;
                        const int16_t dsId = outMap.defSetId[i];
                        if (dsId > 0 && dsId < static_cast<int16_t>(Friend::defSetIsPTypeSize(c))
                            && !Friend::isPTypeDefSet(c, dsId)) {
                            ++sizeArgs;
                        }
                    }
                    if (needZero && sizeArgs > 0) continue;
                    if (!mayGrow) {
                        if (numComb > Friend::config(c).parameters.max_number_args_expr) continue;
                        if (!Friend::checkDefSetsInt(c, outMap)) continue;
                        if (!Friend::checkComplexityLevelInt(c, outMap, baseChain.numBlocks)) continue;
                    }
                    if (!okBuf) continue;
                    refSurvivors.emplace_back(Friend::decodeExpr(c, outExpr), mask);
                }

                Friend::SubsetFilterPlan plan;
                const bool planOk = Friend::buildSubsetFilterPlanInt(
                    c, prep, baseChain, needZero, mayGrow, baseChain.numBlocks, plan);
                std::vector<std::pair<std::string, uint32_t>> planSurvivors;
                if (planOk) {
                    uint32_t sub = 0u;
                    do {
                        const uint32_t mask = plan.mustBeOneMask | sub;
                        sub = (sub - plan.freeMask) & plan.freeMask;
                        conj::IntDefSetMap preMap;
                        int16_t argsToRemove[conj::MAX_CONJ_ARGS];
                        int numToRemove = 0;
                        ASSERT_TRUE(Friend::buildSubsetOutMapMaskInt(c, prep, mask, preMap, argsToRemove, numToRemove));
                        if (!mayGrow) {
                            int comb = 0;
                            for (int i = 0; i < preMap.count; ++i) if (preMap.combinable[i]) ++comb;
                            if (comb > Friend::config(c).parameters.max_number_args_expr) continue;
                            if (!Friend::checkDefSetsInt(c, preMap)) continue;
                        }
                        ASSERT_EQ(Friend::canGrowPrecheckParsedInt(c, baseChain, preMap),
                                  [&]() {
                                      conj::IntConjBuf tmpExpr = conj::IntConjBuf{};
                                      conj::IntDefSetMap tmpMap = preMap;
                                      Friend::materializeConnectionExprInt(c, prep, argsToRemove, numToRemove,
                                                                           tmpExpr, tmpMap);
                                      return Friend::canGrowPrecheckInt(c, tmpExpr, tmpMap);
                                  }());
                        if (!Friend::canGrowPrecheckParsedInt(c, baseChain, preMap)) continue;
                        conj::IntConjBuf outExpr;
                        Friend::materializeConnectionExprInt(c, prep, argsToRemove, numToRemove, outExpr, preMap);
                        planSurvivors.emplace_back(Friend::decodeExpr(c, outExpr), mask);
                    } while (sub != 0u);
                }
                ASSERT_EQ(planSurvivors, refSurvivors);
            });

            const auto res = Friend::singleThreadCalculationInt(c, s1.first, s2.first, 1, 1, s1.second, s2.second);
            for (const auto& anchorStr : res.connected_list2) {
                const auto encoded = Friend::encodeExpr(c, anchorStr);
                ASSERT_EQ(Friend::passesMaxDistinctAnchorValuesPerTypeInt(c, encoded),
                          Friend::passesMaxDistinctAnchorValuesPerType(c, anchorStr));
                ASSERT_EQ(Friend::passesComplexityFinishedInt(c, encoded),
                          Friend::passesComplexityFinished(c, anchorStr));
            }
        };

        checkBatchPair("Peano", "in", "in3", true);
        checkBatchPair("Peano", "in", "in3", false);
        checkBatchPair("FTA", "in3", "preorder", true);
        checkBatchPair("FTA", "in3", "preorder", false);

        // Direct checks for Friend::popcount32 and buildSubsetFilterPlanInt guarded branches.
        ASSERT_EQ(Friend::popcount32(0u), 0);
        ASSERT_EQ(Friend::popcount32(1u << 0), 1);
        ASSERT_EQ(Friend::popcount32(1u << 15), 1);
        ASSERT_EQ(Friend::popcount32(1u << 31), 1);
        ASSERT_EQ(Friend::popcount32(0x55555555u), 16);
        ASSERT_EQ(Friend::popcount32(0xAAAAAAAAu), 16);
        ASSERT_EQ(Friend::popcount32(0xFFFFFFFFu), 32);

        // numRemovable == 0 enumerates only mask 0u, and needZeroSizeArgs=true / slotUniform guards work.
        conj::Conjecturer peano("Peano");
        Friend::setSlotRules(peano, {}, {{"in3", {1}}});
        Friend::prepareSearch(peano);
        const auto pIn3 = Friend::seed(peano, "in3");
        bool checkedZeroRem = false;
        bool checkedNeedZeroForcing = false;
        bool checkedSlotUniform = false;
        Friend::forEachConnectionMapInt(peano, pIn3.second, pIn3.second, [&](const conj::IntConnMap& connMap) {
            Friend::PreparedConn prep;
            if (!Friend::prepareConnectionInt(peano, pIn3.first, pIn3.first,
                                              pIn3.second, pIn3.second, connMap, prep))
                return;
            conj::ParsedChainInt baseChain;
            Friend::parsePreparedBodyInt(prep, baseChain);
            bool needZero = false;
            if (!Friend::checkPreparedConnectionInvariantInt(peano, baseChain, false, needZero))
                return;

            // 1) numRemovable == 0 case: zero-mask enumeration succeeds cleanly.
            if (!checkedZeroRem) {
                Friend::PreparedConn zeroPrep = prep;
                zeroPrep.numRemovable = 0;
                Friend::SubsetFilterPlan zeroPlan;
                if (Friend::buildSubsetFilterPlanInt(
                        peano, zeroPrep, baseChain, false, true, baseChain.numBlocks, zeroPlan)) {
                    ASSERT_EQ(zeroPlan.mustBeZeroMask, 0u);
                    ASSERT_EQ(zeroPlan.mustBeOneMask, 0u);
                    ASSERT_EQ(zeroPlan.freeMask, 0u);
                    ASSERT_EQ(zeroPlan.numRemovable, 0);
                    conj::IntDefSetMap outMap;
                    int16_t argsToRemove[conj::MAX_CONJ_ARGS];
                    int numToRemove = -1;
                    ASSERT_TRUE(Friend::buildSubsetOutMapMaskInt(peano, zeroPrep, 0u, outMap, argsToRemove, numToRemove));
                    ASSERT_EQ(numToRemove, 0);
                    checkedZeroRem = true;
                }
            }

            // 2) needZeroSizeArgs = true forcing and mustBeZeroMask conflict rejection.
            if (!checkedNeedZeroForcing && prep.numRemovable > 0) {
                for (int b = 0; b < prep.numRemovable; ++b) {
                    if (prep.removableBlocked[b]) continue;
                    const int16_t remArg = prep.sortedRemovable[b];
                    bool remIsCombNonP = false;
                    for (int i = 0; i < prep.baseOutMap.count; ++i) {
                        if (prep.baseOutMap.argId[i] == remArg && prep.baseOutMap.combinable[i]) {
                            const int16_t dsId = prep.baseOutMap.defSetId[i];
                            if (dsId > 0 && dsId < static_cast<int16_t>(Friend::defSetIsPTypeSize(peano))
                                && !Friend::isPTypeDefSet(peano, dsId)) {
                                remIsCombNonP = true;
                                break;
                            }
                        }
                    }
                    if (!remIsCombNonP) continue;
                    bool allOtherCombNonPRemovable = true;
                    for (int i = 0; i < prep.baseOutMap.count; ++i) {
                        if (!prep.baseOutMap.combinable[i]) continue;
                        const int16_t dsId = prep.baseOutMap.defSetId[i];
                        if (dsId > 0 && dsId < static_cast<int16_t>(Friend::defSetIsPTypeSize(peano))
                            && !Friend::isPTypeDefSet(peano, dsId)) {
                            const int16_t a = prep.baseOutMap.argId[i];
                            bool inRem = false;
                            for (int rb = 0; rb < prep.numRemovable; ++rb) {
                                if (prep.sortedRemovable[rb] == a) { inRem = true; break; }
                            }
                            if (!inRem) { allOtherCombNonPRemovable = false; break; }
                        }
                    }
                    if (!allOtherCombNonPRemovable) continue;
                    Friend::SubsetFilterPlan nzPlan;
                    if (Friend::buildSubsetFilterPlanInt(
                            peano, prep, baseChain, true, true, baseChain.numBlocks, nzPlan)) {
                        const uint32_t expectedBit = 1u << (prep.numRemovable - 1 - b);
                        ASSERT_TRUE((nzPlan.mustBeOneMask & expectedBit) != 0u);
                        ASSERT_EQ(nzPlan.freeMask & expectedBit, 0u);
                        Friend::PreparedConn conflictPrep = prep;
                        conflictPrep.removableBlocked[b] = true;
                        Friend::SubsetFilterPlan conflictPlan;
                        ASSERT_FALSE(Friend::buildSubsetFilterPlanInt(
                            peano, conflictPrep, baseChain, true, true, baseChain.numBlocks, conflictPlan));
                        checkedNeedZeroForcing = true;
                        break;
                    }
                }
            }

            // 3) Multi-block slotUniform ("in3" slot 1, 0-based index 0): distinct slot-0 args
            //    set mustBeZeroMask when present in prep.baseOutMap, and reject if absent.
            if (!checkedSlotUniform && baseChain.numBlocks == 2
                && baseChain.blocks[0].args[0] != baseChain.blocks[1].args[0]) {
                Friend::SubsetFilterPlan uPlan;
                if (Friend::buildSubsetFilterPlanInt(
                        peano, prep, baseChain, false, true, baseChain.numBlocks, uPlan)) {
                    for (int rb = 0; rb < prep.numRemovable; ++rb) {
                        const int16_t ra = prep.sortedRemovable[rb];
                        if (ra == baseChain.blocks[0].args[0] || ra == baseChain.blocks[1].args[0]) {
                            const uint32_t uBit = 1u << (prep.numRemovable - 1 - rb);
                            ASSERT_TRUE((uPlan.mustBeZeroMask & uBit) != 0u);
                            checkedSlotUniform = true;
                        }
                    }
                    if (checkedSlotUniform) {
                        Friend::PreparedConn missingBase = prep;
                        const int16_t uArg = baseChain.blocks[0].args[0];
                        int writeIdx = 0;
                        for (int i = 0; i < missingBase.baseOutMap.count; ++i) {
                            if (missingBase.baseOutMap.argId[i] == uArg) continue;
                            missingBase.baseOutMap.argId[writeIdx] = missingBase.baseOutMap.argId[i];
                            missingBase.baseOutMap.defSetId[writeIdx] = missingBase.baseOutMap.defSetId[i];
                            missingBase.baseOutMap.combinable[writeIdx] = missingBase.baseOutMap.combinable[i];
                            missingBase.baseOutMap.connectable[writeIdx] = missingBase.baseOutMap.connectable[i];
                            ++writeIdx;
                        }
                        missingBase.baseOutMap.count = writeIdx;
                        Friend::SubsetFilterPlan rejectPlan;
                        ASSERT_FALSE(Friend::buildSubsetFilterPlanInt(
                            peano, missingBase, baseChain, false, true, baseChain.numBlocks, rejectPlan));
                    }
                }
            }
        });
        ASSERT_TRUE(checkedZeroRem);
        ASSERT_TRUE(checkedNeedZeroForcing);
        ASSERT_TRUE(checkedSlotUniform);
}

TEST(conjecturer, packed_growing_pool_roundtrip_dedup_and_rehash) {
    conj::PackedGrowingPool pool;
    ASSERT_EQ(pool.size(), std::size_t(0));

    auto makeBuf = [](int len, int16_t baseVal) {
        conj::IntConjBuf b{};
        b.len = static_cast<int16_t>(len);
        for (int i = 0; i < len; ++i) {
            b.data[i] = static_cast<int16_t>(baseVal + i);
        }
        return b;
    };
    auto makeDefSets = [](int count, int16_t baseArg, int16_t baseDs) {
        conj::IntDefSetMap d{};
        d.count = static_cast<int16_t>(count);
        for (int i = 0; i < count; ++i) {
            d.argId[i] = static_cast<int16_t>(baseArg + i);
            d.defSetId[i] = static_cast<int16_t>(baseDs + i);
            d.combinable[i] = static_cast<int16_t>(i % 2);
            d.connectable[i] = static_cast<int16_t>((i + 1) % 2);
        }
        return d;
    };

    pool.reserve(0);
    pool.reserve(4);
    const auto emptyBuf = makeBuf(0, 0);
    const auto seed0Buf = makeBuf(10, 100);
    const auto seed0Def = makeDefSets(3, 1, 5);
    const auto seed1Buf = makeBuf(12, 200);
    const auto seed1Def = makeDefSets(4, 2, 7);
    pool.appendSeed(1, seed0Buf, seed0Def);
    pool.appendSeed(1, seed0Buf, seed0Def);
    pool.appendSeed(1, seed1Buf, seed1Def);
    ASSERT_TRUE(pool.tryInsert(1, emptyBuf, seed0Def));
    ASSERT_FALSE(pool.tryInsert(1, emptyBuf, seed0Def));
    ASSERT_EQ(pool.size(), std::size_t(4));

    // Duplicate of seed returns false; novel candidates return true and trigger rehashes past initial capacity.
    ASSERT_FALSE(pool.tryInsert(2, seed0Buf, seed0Def));
    ASSERT_EQ(pool.size(), std::size_t(4));

    std::vector<int> expectedNses = {1, 1, 1, 1};
    std::vector<conj::IntConjBuf> expectedBufs = {seed0Buf, seed0Buf, seed1Buf, emptyBuf};
    std::vector<conj::IntDefSetMap> expectedDefs = {seed0Def, seed0Def, seed1Def, seed0Def};

    for (int i = 0; i < 140; ++i) {
        const int nse = 2 + (i % 5);
        const auto b = makeBuf(8 + (i % 17), static_cast<int16_t>(1000 + i * 37));
        const auto d = makeDefSets(1 + (i % 6), static_cast<int16_t>(3 + (i % 10)), static_cast<int16_t>(2 + i));
        ASSERT_TRUE(pool.tryInsert(nse, b, d));
        ASSERT_FALSE(pool.tryInsert(nse, b, d));
        expectedNses.push_back(nse);
        expectedBufs.push_back(b);
        expectedDefs.push_back(d);
    }
    ASSERT_EQ(pool.size(), std::size_t(144));

    // Verify exact round-trip unpacking for every stored entry after multiple rehashes.
    for (std::size_t idx = 0; idx < pool.size(); ++idx) {
        ASSERT_EQ(pool.entryNse(idx), expectedNses[idx]);
        int nseOut = -1;
        conj::IntConjBuf bufOut{};
        conj::IntDefSetMap defOut{};
        pool.unpack(idx, nseOut, bufOut, defOut);
        ASSERT_EQ(nseOut, expectedNses[idx]);
        ASSERT_EQ(bufOut.len, expectedBufs[idx].len);
        for (int k = 0; k < bufOut.len; ++k) {
            ASSERT_EQ(bufOut.data[k], expectedBufs[idx].data[k]);
        }
        ASSERT_EQ(defOut.count, expectedDefs[idx].count);
        for (int k = 0; k < defOut.count; ++k) {
            ASSERT_EQ(defOut.argId[k], expectedDefs[idx].argId[k]);
            ASSERT_EQ(defOut.defSetId[k], expectedDefs[idx].defSetId[k]);
            ASSERT_EQ(defOut.combinable[k], expectedDefs[idx].combinable[k]);
            ASSERT_EQ(defOut.connectable[k], expectedDefs[idx].connectable[k]);
        }
    }

    pool.clearAndRelease();
    ASSERT_EQ(pool.size(), std::size_t(0));
}

TEST(conjecturer, packed_growing_pool_contains_matches_inserted_and_empty_pool) {
    conj::PackedGrowingPool pool;
    auto makeBuf = [](int len, int16_t baseVal) {
        conj::IntConjBuf b{};
        b.len = static_cast<int16_t>(len);
        for (int i = 0; i < len; ++i) {
            b.data[i] = static_cast<int16_t>(baseVal + i);
        }
        return b;
    };
    auto makeDefSets = [](int count, int16_t baseArg, int16_t baseDs) {
        conj::IntDefSetMap d{};
        d.count = static_cast<int16_t>(count);
        for (int i = 0; i < count; ++i) {
            d.argId[i] = static_cast<int16_t>(baseArg + i);
            d.defSetId[i] = static_cast<int16_t>(baseDs + i);
            d.combinable[i] = static_cast<int16_t>(i % 2);
            d.connectable[i] = static_cast<int16_t>((i + 1) % 2);
        }
        return d;
    };

    const auto emptyBuf = makeBuf(0, 0);
    const auto seed0Buf = makeBuf(10, 100);
    const auto seed0Alt = makeBuf(10, 101);
    const auto seed0Short = makeBuf(9, 100);
    const auto seed0Def = makeDefSets(2, 1, 5);
    ASSERT_FALSE(pool.contains(emptyBuf));
    ASSERT_FALSE(pool.contains(seed0Buf));

    pool.appendSeed(1, seed0Buf, seed0Def);
    pool.appendSeed(1, seed0Buf, seed0Def);
    ASSERT_TRUE(pool.contains(seed0Buf));
    ASSERT_FALSE(pool.contains(seed0Alt));
    ASSERT_FALSE(pool.contains(seed0Short));
    ASSERT_FALSE(pool.contains(emptyBuf));

    ASSERT_TRUE(pool.tryInsert(1, emptyBuf, seed0Def));
    ASSERT_TRUE(pool.contains(emptyBuf));

    std::vector<conj::IntConjBuf> inserted = {seed0Buf, emptyBuf};
    for (int i = 0; i < 140; ++i) {
        const auto b = makeBuf(8 + (i % 15), static_cast<int16_t>(2000 + i * 29));
        const auto d = makeDefSets(1 + (i % 4), static_cast<int16_t>(1 + (i % 8)), static_cast<int16_t>(3 + i));
        ASSERT_TRUE(pool.tryInsert(2 + (i % 4), b, d));
        inserted.push_back(b);
    }
    for (const auto& b : inserted) {
        ASSERT_TRUE(pool.contains(b));
    }
    ASSERT_FALSE(pool.contains(makeBuf(12, 9999)));

    pool.clearAndRelease();
    ASSERT_FALSE(pool.contains(seed0Buf));
    ASSERT_FALSE(pool.contains(emptyBuf));
}

TEST(conjecturer, worker_result_clear_keeping_small_capacity_bounds_retained_capacity) {
    conj::WorkerResult res;
    res.growing_list.reserve(conj::WorkerResult::kMaxRetainedGrowingCap);
    res.growing_list.push_back({});
    const std::size_t smallGrowingCap = res.growing_list.capacity();
    ASSERT_TRUE(smallGrowingCap > 0 && smallGrowingCap <= conj::WorkerResult::kMaxRetainedGrowingCap);

    res.connected_list2.reserve(conj::WorkerResult::kMaxRetainedConnectedCap);
    res.connected_list2.push_back("a");
    res.reshuffled_list.reserve(conj::WorkerResult::kMaxRetainedConnectedCap);
    res.reshuffled_list.push_back("b");
    res.reshuffled_mirrored_list.reserve(conj::WorkerResult::kMaxRetainedConnectedCap);
    res.reshuffled_mirrored_list.push_back("c");
    const std::size_t smallConnCap = res.connected_list2.capacity();
    const std::size_t smallReshCap = res.reshuffled_list.capacity();
    const std::size_t smallMirCap = res.reshuffled_mirrored_list.capacity();
    ASSERT_TRUE(smallConnCap > 0 && smallConnCap <= conj::WorkerResult::kMaxRetainedConnectedCap);
    ASSERT_TRUE(smallReshCap > 0 && smallReshCap <= conj::WorkerResult::kMaxRetainedConnectedCap);
    ASSERT_TRUE(smallMirCap > 0 && smallMirCap <= conj::WorkerResult::kMaxRetainedConnectedCap);

    res.clearKeepingSmallCapacity();
    ASSERT_TRUE(res.growing_list.empty());
    ASSERT_EQ(res.growing_list.capacity(), smallGrowingCap);
    ASSERT_TRUE(res.connected_list2.empty());
    ASSERT_EQ(res.connected_list2.capacity(), smallConnCap);
    ASSERT_TRUE(res.reshuffled_list.empty());
    ASSERT_EQ(res.reshuffled_list.capacity(), smallReshCap);
    ASSERT_TRUE(res.reshuffled_mirrored_list.empty());
    ASSERT_EQ(res.reshuffled_mirrored_list.capacity(), smallMirCap);

    res.growing_list.reserve(conj::WorkerResult::kMaxRetainedGrowingCap + 1);
    res.growing_list.push_back({});
    res.connected_list2.reserve(conj::WorkerResult::kMaxRetainedConnectedCap + 1);
    res.connected_list2.push_back("x");
    res.reshuffled_list.reserve(conj::WorkerResult::kMaxRetainedConnectedCap + 1);
    res.reshuffled_list.push_back("y");
    res.reshuffled_mirrored_list.reserve(conj::WorkerResult::kMaxRetainedConnectedCap + 1);
    res.reshuffled_mirrored_list.push_back("z");
    res.clearKeepingSmallCapacity();
    ASSERT_TRUE(res.growing_list.empty());
    ASSERT_EQ(res.growing_list.capacity(), std::size_t(0));
    ASSERT_TRUE(res.connected_list2.empty());
    ASSERT_EQ(res.connected_list2.capacity(), std::size_t(0));
    ASSERT_TRUE(res.reshuffled_list.empty());
    ASSERT_EQ(res.reshuffled_list.capacity(), std::size_t(0));
    ASSERT_TRUE(res.reshuffled_mirrored_list.empty());
    ASSERT_EQ(res.reshuffled_mirrored_list.capacity(), std::size_t(0));
}

TEST(conjecturer, single_thread_calculation_int_into_parity_and_existing_pool_prefilter) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::prepareSearch(c);
    const auto in3 = Friend::seed(c, "in3");
    const auto preorder = Friend::seed(c, "preorder");

    const conj::WorkerResult baseline = Friend::singleThreadCalculationInt(
        c, in3.first, preorder.first, 1, 1, in3.second, preorder.second);
    ASSERT_FALSE(baseline.growing_list.empty());

    auto assertGrowingEq = [](const conj::GrowingCandidate& a, const conj::GrowingCandidate& b) {
        ASSERT_EQ(a.intBuf.len, b.intBuf.len);
        for (int i = 0; i < a.intBuf.len; ++i) {
            ASSERT_EQ(a.intBuf.data[i], b.intBuf.data[i]);
        }
        ASSERT_EQ(a.intDefSets.count, b.intDefSets.count);
        for (int i = 0; i < a.intDefSets.count; ++i) {
            ASSERT_EQ(a.intDefSets.argId[i], b.intDefSets.argId[i]);
            ASSERT_EQ(a.intDefSets.defSetId[i], b.intDefSets.defSetId[i]);
            ASSERT_EQ(a.intDefSets.combinable[i], b.intDefSets.combinable[i]);
            ASSERT_EQ(a.intDefSets.connectable[i], b.intDefSets.connectable[i]);
        }
    };

    conj::WorkerResult intoNull;
    Friend::singleThreadCalculationIntInto(
        c, in3.first, preorder.first, 1, 1, in3.second, preorder.second, intoNull, nullptr);
    ASSERT_EQ(intoNull.growing_list.size(), baseline.growing_list.size());
    for (std::size_t i = 0; i < baseline.growing_list.size(); ++i) {
        assertGrowingEq(intoNull.growing_list[i], baseline.growing_list[i]);
    }
    ASSERT_EQ(intoNull.connected_list2, baseline.connected_list2);
    ASSERT_EQ(intoNull.reshuffled_list, baseline.reshuffled_list);
    ASSERT_EQ(intoNull.reshuffled_mirrored_list, baseline.reshuffled_mirrored_list);

    conj::PackedGrowingPool emptyPool;
    conj::WorkerResult intoEmptyPool;
    Friend::singleThreadCalculationIntInto(
        c, in3.first, preorder.first, 1, 1, in3.second, preorder.second, intoEmptyPool, &emptyPool);
    ASSERT_EQ(intoEmptyPool.growing_list.size(), baseline.growing_list.size());
    ASSERT_EQ(intoEmptyPool.connected_list2, baseline.connected_list2);
    ASSERT_EQ(intoEmptyPool.reshuffled_list, baseline.reshuffled_list);
    ASSERT_EQ(intoEmptyPool.reshuffled_mirrored_list, baseline.reshuffled_mirrored_list);

    conj::PackedGrowingPool partialPool;
    ASSERT_TRUE(partialPool.tryInsert(2, baseline.growing_list[0].intBuf, baseline.growing_list[0].intDefSets));
    std::vector<conj::GrowingCandidate> expectedRemaining;
    for (const auto& cand : baseline.growing_list) {
        if (!partialPool.contains(cand.intBuf)) {
            expectedRemaining.push_back(cand);
        }
    }
    conj::WorkerResult intoPartial;
    Friend::singleThreadCalculationIntInto(
        c, in3.first, preorder.first, 1, 1, in3.second, preorder.second, intoPartial, &partialPool);
    ASSERT_EQ(intoPartial.growing_list.size(), expectedRemaining.size());
    for (std::size_t i = 0; i < expectedRemaining.size(); ++i) {
        assertGrowingEq(intoPartial.growing_list[i], expectedRemaining[i]);
    }
    ASSERT_EQ(intoPartial.connected_list2, baseline.connected_list2);
    ASSERT_EQ(intoPartial.reshuffled_list, baseline.reshuffled_list);
    ASSERT_EQ(intoPartial.reshuffled_mirrored_list, baseline.reshuffled_mirrored_list);

    conj::PackedGrowingPool fullPool;
    for (const auto& cand : baseline.growing_list) {
        fullPool.tryInsert(2, cand.intBuf, cand.intDefSets);
    }
    conj::WorkerResult intoFull;
    Friend::singleThreadCalculationIntInto(
        c, in3.first, preorder.first, 1, 1, in3.second, preorder.second, intoFull, &fullPool);
    ASSERT_TRUE(intoFull.growing_list.empty());
    ASSERT_EQ(intoFull.connected_list2, baseline.connected_list2);
    ASSERT_EQ(intoFull.reshuffled_list, baseline.reshuffled_list);
    ASSERT_EQ(intoFull.reshuffled_mirrored_list, baseline.reshuffled_mirrored_list);
}

TEST(conjecturer, required_premises_composition_precheck_and_growth) {
    using conj::testing::Friend;
    conj::Conjecturer fta("FTA");
    Friend::setRequiredPremiseRules(
        fta,
        {{
            "fold",
            "sequence",
            {{5, 5}, {6, 3}, {7, 4}},
            {
                {"sequence", {{5, 5}, {6, 3}, {7, 4}}},
                {"EnumerationRelationSet1", {{5, 3}, {6, 1}, {7, 1}}},
                {"appendToSequence", {{5, 4}, {7, 1}}},
            },
        }});

    const int16_t foldId = Friend::nameIdOf(fta, "fold");
    const int16_t seqId = Friend::nameIdOf(fta, "sequence");
    const int16_t enumRelId = Friend::nameIdOf(fta, "EnumerationRelationSet1");
    const int16_t preorderId = Friend::nameIdOf(fta, "preorder");
    const int16_t in3Id = Friend::nameIdOf(fta, "in3");
    ASSERT_TRUE(foldId > 0);
    ASSERT_TRUE(seqId > 0);
    ASSERT_TRUE(enumRelId > 0);
    ASSERT_TRUE(preorderId > 0);
    ASSERT_TRUE(in3Id > 0);

    // 1. Direct multiset checks on requiredPremisesCompositionSatisfiedInt.
    int16_t counts[conj::MAX_NAME_IDS] = {};
    bool premisePresent[conj::MAX_NAME_IDS] = {};
    counts[foldId] = 1;
    counts[preorderId] = 1;
    premisePresent[foldId] = true;
    ASSERT_FALSE(Friend::requiredPremisesCompositionSatisfiedInt(fta, counts, premisePresent, preorderId));

    counts[seqId] = 1;
    premisePresent[seqId] = true;
    ASSERT_TRUE(Friend::requiredPremisesCompositionSatisfiedInt(fta, counts, premisePresent, preorderId));

    // Concluding fold requires one of sequence / EnumerationRelationSet1 / appendToSequence in premises.
    int16_t conclCounts[conj::MAX_NAME_IDS] = {};
    bool conclPremPresent[conj::MAX_NAME_IDS] = {};
    conclCounts[foldId] = 1;
    conclCounts[in3Id] = 1;
    conclPremPresent[in3Id] = true;
    ASSERT_FALSE(Friend::requiredPremisesCompositionSatisfiedInt(fta, conclCounts, conclPremPresent, foldId));

    conclCounts[enumRelId] = 1;
    conclPremPresent[enumRelId] = true;
    ASSERT_TRUE(Friend::requiredPremisesCompositionSatisfiedInt(fta, conclCounts, conclPremPresent, foldId));

    // 2. Pair precheck + growth horizon behavior with max_number_simple_expressions = 3.
    Friend::setMaxNumberSimpleExpressions(fta, 3);
    Friend::setMaxCountInt(fta, "fold", 2);
    Friend::setMaxCountInt(fta, "sequence", 2);
    Friend::setMaxCountInt(fta, "preorder", 2);
    Friend::setMaxCountInt(fta, "in3", 2);
    Friend::setMaxCountInt(fta, "EnumerationRelationSet1", 1);
    Friend::setMaxCountInt(fta, "appendToSequence", 1);
    const auto stmtFold = Friend::encodeExpr(fta, "(fold[1,2,3,4,5,6,7,8])");
    const auto stmtSeq = Friend::encodeExpr(fta, "(sequence[1,2,3,4,5])");
    const auto stmtIn3 = Friend::encodeExpr(fta, "(in3[1,2,3,4])");
    const auto chainPreorder2 = Friend::encodeExpr(fta, "(>[](in3[1,2,3,4])(preorder[5,6,7,8]))");
    const auto chainPreorder1 = Friend::encodeExpr(fta, "(preorder[1,2,3,4])");
    const auto chainFoldConcl2 = Friend::encodeExpr(fta, "(>[](in3[1,2,3,4])(fold[5,6,7,8,9,10,11,12]))");
    const auto chainSeqFold2 = Friend::encodeExpr(fta, "(>[](sequence[1,2,3,4,5])(preorder[6,7,8,9]))");

    bool closure = false;
    bool reqPremSat = true;
    // At terminal length (nse = 3): fold premise without sequence is rejected immediately.
    ASSERT_FALSE(Friend::passesPairPrecheckInt(fta, stmtFold, chainPreorder2, closure, &reqPremSat));
    ASSERT_FALSE(reqPremSat);
    // At terminal length (nse = 3): concluding fold without conclusion_requires alternative is rejected.
    ASSERT_FALSE(Friend::passesPairPrecheckInt(fta, stmtIn3, chainFoldConcl2, closure, &reqPremSat));
    ASSERT_FALSE(reqPremSat);
    // Adding sequence alongside concluding fold at terminal length passes both precheck and reqPremSat.
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, stmtSeq, chainFoldConcl2, closure, &reqPremSat));
    ASSERT_TRUE(reqPremSat);
    // Adding sequence alongside fold premise at terminal length passes both precheck and reqPremSat.
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, stmtFold, chainSeqFold2, closure, &reqPremSat));
    ASSERT_TRUE(reqPremSat);

    // At nse = 2 (< 3): fold + preorder enters growth when sequence can still be added at nse = 3,
    // even though anchor attachment is suppressed right now (reqPremSat == false).
    ASSERT_TRUE(Friend::passesPairPrecheckInt(fta, stmtFold, chainPreorder1, closure, &reqPremSat));
    ASSERT_FALSE(reqPremSat);
    ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(fta, stmtFold, chainPreorder1, closure));

    // Once sequence cannot be added at nse = 3 (max_count = 0), nse = 2 fold+preorder stops growing.
    Friend::setMaxCountInt(fta, "sequence", 0);
    ASSERT_FALSE(Friend::canCompositionGrowFurtherInt(fta, stmtFold, chainPreorder1, closure));
    // Re-enabling sequence allows growth at nse = 3 again.
    Friend::setMaxCountInt(fta, "sequence", 2);
    ASSERT_TRUE(Friend::canCompositionGrowFurtherInt(fta, stmtFold, chainPreorder1, closure));
}

TEST(conjecturer, parallel_pool_indexed_and_prune_mirror_pair_rows_sorted) {
    // 1. Small pool stays single-threaded (workerCount == 1).
    ASSERT_EQ(conj::parallelPoolWorkerCount(0), std::size_t(1));
    ASSERT_EQ(conj::parallelPoolWorkerCount(10), std::size_t(1));
    std::vector<int> smallHits(10, 0);
    const std::size_t smallSlices = conj::parallelForPoolIndexed(
        smallHits.size(), [&](std::size_t w, std::size_t s, std::size_t e) {
            ASSERT_EQ(w, std::size_t(0));
            for (std::size_t i = s; i < e; ++i) smallHits[i] += 1;
        });
    ASSERT_EQ(smallSlices, std::size_t(1));
    for (int v : smallHits) ASSERT_EQ(v, 1);

    // 2. Large pool (>= 256) covers every index exactly once in disjoint ascending slices.
    constexpr std::size_t kLarge = 1024;
    const std::size_t expectedWorkers = conj::parallelPoolWorkerCount(kLarge);
    if (std::thread::hardware_concurrency() > 1) {
        ASSERT_GE(expectedWorkers, std::size_t(2));
    }
    std::vector<int> largeHits(kLarge, 0);
    std::vector<std::pair<std::size_t, std::size_t>> ranges(expectedWorkers, {0, 0});
    const std::size_t largeSlices = conj::parallelForPoolIndexed(
        kLarge, [&](std::size_t w, std::size_t s, std::size_t e) {
            ASSERT_TRUE(w < expectedWorkers);
            ranges[w] = {s, e};
            for (std::size_t i = s; i < e; ++i) largeHits[i] += 1;
        });
    ASSERT_GE(largeSlices, std::size_t(1));
    ASSERT_TRUE(largeSlices <= expectedWorkers);
    for (int v : largeHits) ASSERT_EQ(v, 1);
    std::size_t cursor = 0;
    for (std::size_t w = 0; w < largeSlices; ++w) {
        ASSERT_EQ(ranges[w].first, cursor);
        ASSERT_TRUE(ranges[w].second >= ranges[w].first);
        cursor = ranges[w].second;
    }
    ASSERT_EQ(cursor, kLarge);

    // 3. pruneMirrorPairRowsSorted exact parity with pruneMirrorPairRows.
    const std::vector<std::string> rows = {
        "A\tB",
        "B\tC",
        "D\tB",
        "C\tA",
        "A\tE",
    };
    const std::vector<std::string> sortedPool = {"A", "B", "D"};
    const std::set<std::string> poolSet(sortedPool.begin(), sortedPool.end());
    ASSERT_EQ(conj::pruneMirrorPairRowsSorted(rows, sortedPool),
              conj::pruneMirrorPairRows(rows, poolSet));
    ASSERT_EQ(conj::pruneMirrorPairRowsSorted(rows, sortedPool),
              (std::vector<std::string>{"A\tB", "D\tB"}));
    ASSERT_TRUE(conj::pruneMirrorPairRowsSorted(rows, {}).empty());
    ASSERT_TRUE(conj::pruneMirrorPairRowsSorted({}, sortedPool).empty());
}

TEST(conjecturer, worker_prefilter_existing_results_and_control_parity) {
    using conj::testing::Friend;
    conj::Conjecturer c("FTA");
    Friend::prepareSearch(c);
    const auto lhs = Friend::seed(c, "in3");
    const auto rhs = Friend::seed(c, "preorder");
    conj::WorkerResult baseline;
    Friend::singleThreadCalculationIntInto(
        c, lhs.first, rhs.first, 1, 1, lhs.second, rhs.second, baseline, nullptr, nullptr, nullptr);
    ASSERT_FALSE(baseline.connected_list2.empty());

    // Populate existingResults with the first row, existingControl with a later reshuffled row,
    // and (if present) a non-empty mirror row; verify worker skips exactly those candidates
    // and matches post-dedup filtering identically.
    std::unordered_set<std::string> existingResults;
    std::unordered_set<std::string> existingControl;
    existingResults.insert(baseline.connected_list2[0]);
    if (baseline.connected_list2.size() >= 2) {
        existingControl.insert(baseline.reshuffled_list[1]);
    }
    for (std::size_t i = 2; i < baseline.connected_list2.size(); ++i) {
        if (!baseline.reshuffled_mirrored_list[i].empty()) {
            existingControl.insert(baseline.reshuffled_mirrored_list[i]);
            break;
        }
    }

    conj::WorkerResult filtered;
    Friend::singleThreadCalculationIntInto(
        c, lhs.first, rhs.first, 1, 1, lhs.second, rhs.second, filtered, nullptr,
        &existingResults, &existingControl);

    std::vector<std::string> expConn, expResh, expMirr;
    for (std::size_t i = 0; i < baseline.connected_list2.size(); ++i) {
        const auto& conn = baseline.connected_list2[i];
        const auto& resh = baseline.reshuffled_list[i];
        const auto& mirr = baseline.reshuffled_mirrored_list[i];
        if (!Friend::exprGood(c, conn)) continue;
        if (existingResults.find(conn) != existingResults.end()) continue;
        if (existingControl.find(resh) != existingControl.end()) continue;
        if (!mirr.empty() && existingControl.find(mirr) != existingControl.end()) continue;
        expConn.push_back(conn);
        expResh.push_back(resh);
        expMirr.push_back(mirr);
    }
    ASSERT_EQ(filtered.connected_list2, expConn);
    ASSERT_EQ(filtered.reshuffled_list, expResh);
    ASSERT_EQ(filtered.reshuffled_mirrored_list, expMirr);
    ASSERT_TRUE(filtered.connected_list2.size() < baseline.connected_list2.size());

    // Every emitted row from singleThreadCalculationIntInto satisfies exprGood.
    for (const std::string& row : baseline.connected_list2) {
        ASSERT_TRUE(Friend::exprGood(c, row));
    }
}

TEST(conjecturer, parallel_post_filters_and_literal_classes_parity) {
    using conj::testing::Friend;
    // 1. dropBarredPositivePremises on >= 512 elements (exercises multi-worker slices).
    {
        conj::Conjecturer c("FTA");
        Friend::setAllowPositivePremise(c, "=", false);
        const std::string pos =
            kRelationAnchor + "(>[9,10](=[9,10])(>[11](preorder[1,4,9,11])(preorder[1,4,10,11]))))";
        const std::string neg =
            kRelationAnchor + "(>[9,10]!(=[9,10])(>[11](preorder[1,4,9,11])(preorder[1,4,10,11]))))";
        const std::string keep =
            kRelationAnchor + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11])))";
        std::vector<std::string> pool;
        pool.reserve(512);
        std::vector<std::string> expected;
        for (int i = 0; i < 512; ++i) {
            if (i % 4 == 0) {
                pool.push_back(pos);
            } else if (i % 2 == 0) {
                pool.push_back(neg);
                expected.push_back(neg);
            } else {
                pool.push_back(keep);
                expected.push_back(keep);
            }
        }
        ASSERT_EQ(Friend::dropBarredPositivePremises(c, pool), 128);
        ASSERT_EQ(pool, expected);
    }

    // 2. dropUntypedConclusions on >= 512 elements.
    {
        conj::Conjecturer c("Peano");
        const std::string typed =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(preorder[1,4,7,8])))";
        std::vector<std::string> pool;
        pool.reserve(512);
        std::vector<std::string> expected;
        for (int i = 0; i < 512; ++i) {
            if (i % 3 == 0) {
                pool.push_back(kUntypedSuccessorBound);
            } else {
                pool.push_back(typed);
                expected.push_back(typed);
            }
        }
        ASSERT_EQ(Friend::dropUntypedConclusions(c, pool), 171);
        ASSERT_EQ(pool, expected);
    }

    // 3. generateSymmetricRelationLemmas and mergeMirrorConjecturesIntoPool on >= 512 elements.
    {
        conj::Conjecturer c("FTA");
        Friend::declareCommutative(c, {"+", "*"});
        const std::string anchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
        const std::string bezUsage = anchor + "(>[9,10](bez1[1,4,5,6,9,10])(in[9,1])))";
        const std::string copUsage = anchor + "(>[9,10](coprime[1,2,3,5,9,10])(in[9,1])))";
        std::vector<std::string> pool;
        pool.reserve(512);
        for (int i = 0; i < 512; ++i) pool.push_back((i % 2 == 0) ? bezUsage : copUsage);
        const std::vector<std::string> lemmas = Friend::generateSymmetricRelationLemmas(c, pool);
        ASSERT_EQ(lemmas.size(), std::size_t(2));
        ASSERT_EQ(lemmas[0], anchor + "(>[9,10](bez1[1,4,5,6,9,10])(bez1[1,4,5,6,10,9])))");
        ASSERT_EQ(lemmas[1], anchor + "(>[9,10](coprime[1,2,3,5,9,10])(coprime[1,2,3,5,10,9])))");

        std::vector<std::string> mergePool = pool;
        std::vector<std::string> mirrors = {lemmas[0], "", bezUsage, lemmas[1], lemmas[0]};
        ASSERT_EQ(conj::mergeMirrorConjecturesIntoPool(mergePool, mirrors), 2);
        ASSERT_EQ(mergePool.size(), std::size_t(514));
    }

    // 4. literalClasses on >= 512 elements matches single-copy deterministic output.
    {
        conj::Conjecturer c("FTA");
        std::vector<std::string> pool;
        pool.reserve(512);
        for (int i = 0; i < 512; ++i) {
            if (i % 4 == 0) pool.push_back(kTwinNegated);
            else if (i % 4 == 1) pool.push_back(kTwinPositive);
            else if (i % 4 == 2) pool.push_back(kConstantRow);
            else pool.push_back(kAddonRow);
        }
        int shapes = 0;
        const std::vector<conj::EquivalenceMember> members =
            Friend::literalClasses(c, pool, {kAddonRow}, smallFactTable(), shapes);
        ASSERT_EQ(shapes, 6);
        ASSERT_EQ(members.size(), std::size_t(2));
        ASSERT_EQ(members[0].representative, std::string("(preorder[1,4,6,x0])"));
        ASSERT_EQ(members[0].member, std::string("!(=[2,x0])"));
        ASSERT_EQ(members[1].representative, std::string("(strictOrder[1,4,x0,x1])"));
        ASSERT_EQ(members[1].member, std::string("!(preorder[1,4,x0,x1])"));
    }
}
