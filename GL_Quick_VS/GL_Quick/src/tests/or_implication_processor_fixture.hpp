/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/or_implication_processor.hpp"
#include <utility>
namespace gl::tests {
struct OrImplicationProcessorFixture {
static int32_t bindOrCanonicalView(OrImplicationProcessor& target, Memory& mb, OrImplicationMatchIndex& index, OrViewIdentity identity, NameId originalId) { return target.bindOrCanonicalView(mb, index, identity, originalId); }
template<class Owner, class... Args> static decltype(auto) bindOrSourceViews(Owner& target, Args&&... args) { return target.bindOrSourceViews(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) buildOrClassDirectory(Owner& target, Args&&... args) { return target.buildOrClassDirectory(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) ensureOrCanonicalCache(Owner& target, Args&&... args) { return target.ensureOrCanonicalCache(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) evaluateOrImplication(Owner& target, Args&&... args) { return target.evaluateOrImplication(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) materializeOrImplication(Owner& target, Args&&... args) { return target.materializeOrImplication(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) prepareOrImplicationMatches(Owner& target, Args&&... args) { return target.prepareOrImplicationMatches(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) projectOrCacheViews(Owner& target, Args&&... args) { return target.projectOrCacheViews(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) projectOrUser(Owner& target, Args&&... args) { return target.projectOrUser(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canonicalOrFormId(Owner& target, Args&&... args) { return target.canonicalOrFormId(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) rewriteLocalAt(Owner& target, Args&&... args) { return target.rewriteLocalAt(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) postOrViewTokens(Owner& target, Args&&... args) { return target.postOrViewTokens(std::forward<Args>(args)...); }
static void publishOrCanonicalCache(OrImplicationProcessor& target, Memory& mb, OrImplicationMatchIndex& index, int64_t key, OrCanonicalCache value) { target.publishOrCanonicalCache(mb, index, key, value); }
template<class Owner, class... Args> static decltype(auto) refreshOrCanonicalViews(Owner& target, Args&&... args) { return target.refreshOrCanonicalViews(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) retireDuplicateOrSources(Owner& target, Args&&... args) { return target.retireDuplicateOrSources(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) retireOrImplicationSource(Owner& target, Args&&... args) { return target.retireOrImplicationSource(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) selectOrImplication(Owner& target, Args&&... args) { return target.selectOrImplication(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) stageOrClassMember(Owner& target, Args&&... args) { return target.stageOrClassMember(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) drainRespelledOrSources(Owner& target, Args&&... args) { return target.drainRespelledOrSources(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) publishRespelledOrRefutations(Owner& target, Args&&... args) { return target.publishRespelledOrRefutations(std::forward<Args>(args)...); }
};
}
