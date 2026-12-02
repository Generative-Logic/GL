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
static std::string chosenTag(const Settle& s, const ExpressionWithValidity& key) { const auto& st = s.statements[s.ids.at(key)]; assert(st.chosen >= 0); return st.lines[st.chosen].tag; }
static void emitSettled(const Settle& s, const ExpressionWithValidity& key, std::vector<std::vector<std::string>>& stack, std::set<ExpressionWithValidity>& covered) { ProofReconstructor::emitSettled(s, s.ids.at(key), stack, covered); }
static void emitDegraded(ProofReconstructor& r, Memory& mb, const Settle& s, const ExpressionWithValidity& key, std::vector<std::vector<std::string>>& stack, std::set<ExpressionWithValidity>& covered) { r.emitDegraded(mb, s, key, stack, covered); }
static bool walkBlock(ProofReconstructor& r, Memory& mb, const ExpressionWithValidity& proved, bool deeperScopes, std::vector<std::vector<std::string>>& stack, std::set<ExpressionWithValidity>& covered) { return r.walkBlock(mb, proved, deeperScopes, stack, covered); }
static std::vector<ExpressionWithValidity> originScopeAlternatives(const Memory& mb, const ExpressionWithValidity& v) { return ProofReconstructor::originScopeAlternatives(mb, v); }
static ExpressionWithValidity liftToShallowestOriginAncestor(const Memory& mb, const ExpressionWithValidity& v) { return ProofReconstructor::liftToShallowestOriginAncestor(mb, v); }
static bool citesAtOwnScope(const std::string& tag, const ExpressionWithValidity& product, const std::vector<ExpressionWithValidity>& dependencies, std::size_t index) { return ProofReconstructor::citesAtOwnScope(tag, product, dependencies, index); }
static std::vector<ExpressionWithValidity> subproofPremiseElements(const Memory& mb, const ExpressionWithValidity& closedGoal) { return ProofReconstructor::subproofPremiseElements(mb, closedGoal); }
};
}
