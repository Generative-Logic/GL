/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/case_ledger.hpp"
#include <utility>
namespace gl::tests {
struct CaseLedgerFixture {
template<class Owner, class... Args> static decltype(auto) canonicalOrProcessingForm(Owner& target, Args&&... args) { return target.canonicalOrProcessingForm(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) ensureCanonicalOrMarkerUses(Owner& target, Args&&... args) { return target.ensureCanonicalOrMarkerUses(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) indexCanonicalOrMarker(Owner& target, Args&&... args) { return target.indexCanonicalOrMarker(std::forward<Args>(args)...); }
};
}
