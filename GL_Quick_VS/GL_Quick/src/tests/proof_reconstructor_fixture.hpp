/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../proof/proof_reconstructor.hpp"
#include <utility>
namespace gl::tests {
struct ProofReconstructorFixture {
using Settle = ProofReconstructor::ChapterSettle;
static bool goalsContain(const ExpressionWithValidity& goal) { return ProofReconstructor::g_chapterGoals.count(goal) != 0; }

template<class Owner, class... Args> static decltype(auto) contradictionLbHoldsRecord(Owner& target, Args&&... args) { return target.contradictionLbHoldsRecord(std::forward<Args>(args)...); }
/// The settled statements of one walk of @p conclusion in @p mb.
static Settle settle(ProofReconstructor& r, Memory& mb, const ExpressionWithValidity& conclusion, bool deeperScopes) { Settle s; r.settleChapter(mb, conclusion, deeperScopes, s); return s; }
/// The round @p key settled in; -1 when the history derives it in no round. Asserts the walk read it.
static int32_t round(const Settle& s, const ExpressionWithValidity& key) { const auto it = s.ids.find(key); assert(it != s.ids.end()); return s.statements[it->second].round; }
/// The tag of the line @p key settled with.
static std::string chosenTag(const Settle& s, const ExpressionWithValidity& key) { const auto& st = s.statements[s.ids.at(key)]; assert(st.chosen >= 0); return originTagName(st.lines[st.chosen].tag); }
static void parseScopeLiftSpans(StrSpan validity, std::vector<StrSpan>& ancestorsOut, std::size_t& orBarrierOut, std::vector<std::size_t>& contradictionIdxsOut) { ProofReconstructor::parseScopeLiftSpans(validity, ancestorsOut, orBarrierOut, contradictionIdxsOut); }
static bool citesAtOwnScopeTag(OriginTag tag, StrSpan prodExpr, StrSpan prodVal, const int64_t* depPks, std::size_t depCount, std::size_t index, const ValueInterner& oi) { return ProofReconstructor::citesAtOwnScopeTag(tag, prodExpr, prodVal, depPks, depCount, index, oi); }
static void emitSettled(const Settle& s, const ExpressionWithValidity& key, std::vector<std::vector<std::string>>& stack, std::set<ExpressionWithValidity>& covered) { ProofReconstructor::emitSettled(s, s.ids.at(key), stack, covered); }
static void emitDegraded(ProofReconstructor& r, Memory& mb, const Settle& s, const ExpressionWithValidity& key, std::vector<std::vector<std::string>>& stack, std::set<ExpressionWithValidity>& covered) { r.emitDegraded(mb, s, key, stack, covered); }
static bool walkBlock(ProofReconstructor& r, Memory& mb, const ExpressionWithValidity& proved, bool deeperScopes, std::vector<std::vector<std::string>>& stack, std::set<ExpressionWithValidity>& covered) { return r.walkBlock(mb, proved, deeperScopes, stack, covered); }
static std::vector<ExpressionWithValidity> originScopeAlternatives(const Memory& mb, const ExpressionWithValidity& v) { return ProofReconstructor::originScopeAlternatives(mb, v); }
static ExpressionWithValidity liftToShallowestOriginAncestor(const Memory& mb, const ExpressionWithValidity& v) { return ProofReconstructor::liftToShallowestOriginAncestor(mb, v); }
static bool citesAtOwnScope(const std::string& tag, const ExpressionWithValidity& product, const std::vector<ExpressionWithValidity>& dependencies, std::size_t index) { return ProofReconstructor::citesAtOwnScope(tag, product, dependencies, index); }
static bool implicationLiftsAllDepsAboveProduct(const Memory& mb, const ExpressionWithValidity& product, const std::vector<ExpressionWithValidity>& dependencies) { return ProofReconstructor::implicationLiftsAllDepsAboveProduct(mb, product, dependencies); }
static std::vector<ExpressionWithValidity> subproofPremiseElements(const Memory& mb, const ExpressionWithValidity& closedGoal, std::string* closedTemplateOut = nullptr) { return ProofReconstructor::subproofPremiseElements(mb, closedGoal, closedTemplateOut); }
static std::vector<ExpressionWithValidity> subproofPremiseElementsCached(const ProofReconstructor& r, const Memory& mb, const ExpressionWithValidity& closedGoal, std::string* closedTemplateOut = nullptr) { return r.subproofPremiseElementsCached(mb, closedGoal, closedTemplateOut); }
static std::size_t subproofPremiseCacheSize(const ProofReconstructor& r) { return r.subproofPremiseCache_.size(); }
};
}
