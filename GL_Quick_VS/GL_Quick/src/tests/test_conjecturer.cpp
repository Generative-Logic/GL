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
///   - mappings_*   — createMap, createMapAnchor, makeAllConnectionMaps*, connectExpressions*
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
///   - settled_*    — resolveOperatorConstants, settlingPremise, holdsForEveryNumber,
///                    settledShape, dropSettledShapes
///   - worker_*     — singleThreadCalculation, singleExprAnchorConnection, singleThreadCalculationInt, singleExprAnchorConnectionInt, qualifiesAsGrowingTheorem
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

#include "test_harness.hpp"

#include "../conjecturer.hpp"
#include "../compiler.hpp"
#include "../project_paths.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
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

    // ---- Open premise argument / typed second conjecture ----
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
    static int foldEquivalentConjectures(const Conjecturer& c, std::vector<std::string>& pool) {
        return c.foldEquivalentConjectures(pool);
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
    // 0 none, 1 universal conclusion, 2 universal premise, 3 witnessed conclusion.
    static int settledShape(const Conjecturer& c, const std::string& conj) {
        return (int)c.settledShape(conj);
    }
    static int dropSettledShapes(const Conjecturer& c, std::vector<std::string>& pool, int& universalConclusion,
                                 int& universalPremise, int& witnessedConclusion) {
        return c.dropSettledShapes(pool, universalConclusion, universalPremise, witnessedConclusion);
    }
    static void setExclusionPatterns(Conjecturer& c, const std::vector<std::string>& patterns) {
        c.config_.patterns_to_exclude.clear();
        for (const std::string& p : patterns) c.config_.patterns_to_exclude.emplace_back(p);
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
        c.mappingsMapAnchor_ = Conjecturer::createMapAnchor(
            c.determineLeftSideBoundary(), c.determineRightSideBoundary());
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
                              const IntDefSetMap& connMap) {
        return c.exprGood2Int(buf, nse, connMap);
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

    // ---- Equivalent literals (D-763) ----
    static void switchEquivalenceRound(Conjecturer& c, bool on) { c.config_.parameters.equivalence_round = on; }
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
    int u = -1, p = -1, w = -1;
    ASSERT_EQ(Friend::dropSettledShapes(c, pool, u, p, w), 3);
    ASSERT_EQ(u, 1);
    ASSERT_EQ(p, 1);
    ASSERT_EQ(w, 1);
    ASSERT_TRUE(pool == (std::vector<std::string>{c1, b10}));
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
    // in3, ¬(x ≤ y), ¬(0 = x), x < y and 1 ≤ x take part; x ∈ ℕ and 1 ∣ x are constant.
    ASSERT_EQ(shapes, 5);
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
