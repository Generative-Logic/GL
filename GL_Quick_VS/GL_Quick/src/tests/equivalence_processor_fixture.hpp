/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/equivalence_processor.hpp"
#include <utility>
namespace gl::tests {
struct EquivalenceProcessorFixture {
template<class Owner, class... Args> static decltype(auto) applyEquiClassesCore(Owner& target, Args&&... args) { return target.applyEquiClassesCore(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) buildEquiClassTable(Owner& target, Args&&... args) { return target.buildEquiClassTable(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) collectEquiAffectedRows(Owner& target, Args&&... args) { return target.collectEquiAffectedRows(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) fillDeltaKeepLastFlags(Owner& target, Args&&... args) { return target.fillDeltaKeepLastFlags(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) indexCanonicalRecord(Owner& target, Args&&... args) { return target.indexCanonicalRecord(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) reduceEqClassIds(Owner& target, Args&&... args) { return target.reduceEqClassIds(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) selectCanonicalRecords(Owner& target, Args&&... args) { return target.selectCanonicalRecords(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) updateWeakVariables(Owner& target, Args&&... args) { return target.updateWeakVariables(std::forward<Args>(args)...); }
};
}
