/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "canonical_template_matcher.hpp"

#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <string_view>

namespace gl {

/// @brief Visit every deeper premise list of an integration root — the flat
///        variants of its definition tree (D-352).
///
/// @details
/// Walk over the read-only entity table @p table (children resolved by
/// first-match signature scan), the root always dissolved, per element:
/// - no matching entity (atomic operators, negated elements), or an entity
///   of category `atomic` / `implication` / `or`: a LEAF — the element
///   verbatim as a premise;
/// - category `existence` / `and` whose core is NOT a configured definition
///   (@p configured; the generated `and<N>` / `existence<N>` products):
///   always DISSOLVED — its elements are walked in place, never a choice;
/// - category `existence` / `and` whose core IS a configured definition: a
///   CHOICE — INTACT (the element as a premise) or EXTENDED (its direct
///   elements walked in place; compounds exposed there choose again).
/// Every choice combination is enumerated depth-first, intact before
/// extended at every choice: immutable stack-local frames resume the
/// parent's remaining elements when a child's run ends, so a nested choice
/// exists only under an extended parent and sibling choices cross-multiply.
/// A premise identical to one already on the current list is not added
/// again: two branches of the tree can reach the same expression (in
/// `hasPrimeFactorization`, the binder premise `sequence[…,k,P]` of the
/// inner existence and the first conjunct of the bundle `primeFactorSeq`),
/// and a rule that names one premise twice can never fire, since a match
/// uses each statement once. The construction uses that one premise for
/// both leaves; the verifier (`_flat_unfold_variants`) and the Lean export
/// (`build_flat_integration_plan`) collapse the same leaves.
/// A premise list whose multiset equals the root's own element list (the
/// one-level rule) or an already visited list is skipped. The dedup key is
/// the list's premise identities sorted ascending, four bytes each (the
/// identity of a premise is the first position of its text in @p table,
/// entity by entity in element order, so equal texts share it), in a
/// `ColdHashSet` on the gen-scratch page tier; a list of
/// `MAX_ADMISSION_KEY_ELEMENTS` premises gives a 256-byte key, whatever the
/// premise texts. The sink runs synchronously once per new list, with spans
/// into @p table that stay valid for the call.
///
/// A path is *extended* from the moment it replaces a configured compound by
/// its definition until the walk backs out of that choice; the one path that
/// never does is the definition's own flat rule (D-805, amended by
/// D-1107). On that path every premise is added,
/// up to the storage cap of a rule (`MAX_ADMISSION_KEY_ELEMENTS`, asserted).
/// An extended path holds at most `ExecutionParameters::MAX_EXPRESSIONS`
/// premises, the bound that keeps the family of extended variants small:
/// along one path the list only grows (a premise already on it is skipped,
/// never removed), so an extended path that would add one premise more ends
/// there, its extended choices, whose elements may all be on the list
/// already, still walked; and a list that already holds more than the bound
/// (only the own rule's path reaches that) replaces no compound. A supplied
/// or proved theorem is not limited by the bound.
///
/// Caller: the compile-time integration set
/// (`IntegrationRuleCompiler::compileIntegrationImplications`), whose flat
/// compacts the run time installs (D-503).
///
/// 0% heap: stack `StrSpan` and identity runs (caps
/// `MAX_ADMISSION_KEY_ELEMENTS` / `MAX_INSTRUCTION_ELEMENTS`, asserted), the
/// dedup set and its key bytes on the per-slot gen-scratch arena (byte-bump
/// rewound and pages released at exit).
///
/// @tparam Sink Callable `void(const StrSpan* premises, int32_t premiseCount)`.
/// @param table      The read-only entity table holding the root and every
///                   entity of its definition tree.
/// @param rootEntity Index of the root entity; category `existence` or `and`
///                   (asserted).
/// @param configured The configured definition names.
/// @param sink       Receives each new premise list.
/// @return Void.
/// @invariant Reads @p table only; the visiting order is a pure function of
///            the table and @p configured.
/// @see forEachOrIntroductionRule, IntegrationRuleCompiler::compileIntegrationFamily.
template <class Sink>
inline void forEachFlatIntegrationVariant(const WorkInstruction& table, int32_t rootEntity,
    const std::set<std::string, std::less<>>& configured, Sink&& sink) {
    assert(rootEntity >= 0 && rootEntity < table.entityCount()
        && "forEachFlatIntegrationVariant: root entity out of range");
    {
        const StrSpan rootCategory = table.category(rootEntity);
        assert((equalSpans(rootCategory, StrSpan("existence", 9))
                || equalSpans(rootCategory, StrSpan("and", 3)))
            && "forEachFlatIntegrationVariant: root must be existence or and");
    }

    ScratchArena& genArena = workerGenScratch();
    ScratchScope genScope(genArena);
    DirtyState seenDirty = DirtyState::Clean;
    ColdHashSet<BytesKeyStore> seen(&genArena, &seenDirty);

    // Identity of a premise: the first position of its text in the table,
    // entity by entity in element order. Every premise is an element of the
    // table, so the scan ends inside it.
    const auto premiseIdentity = [&](StrSpan premise) -> int32_t {
        int32_t position = 0;
        for (int32_t e = 0; ; ++e) {
            assert(e < table.entityCount() && "forEachFlatIntegrationVariant: a premise is an element of the table");
            const int32_t elemN = table.elemCount(e);
            for (int32_t j = 0; j < elemN; ++j, ++position)
                if (equalSpans(table.elemAt(e, j), premise)) return position;
        }
    };
    // Dedup key of a premise list: its premise identities sorted ascending,
    // four bytes each, on the gen byte-bump tier — order-free, so two
    // variants with the same premise multiset collapse, and at most 256
    // bytes long.
    const auto premiseKey = [&](const StrSpan* prem, int32_t n) -> StrSpan {
        assert(n > 0 && n <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
            && "forEachFlatIntegrationVariant: a premise list holds one to MAX_ADMISSION_KEY_ELEMENTS premises");
        int32_t identities[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        for (int32_t i = 0; i < n; ++i) identities[i] = premiseIdentity(prem[i]);
        std::sort(identities, identities + n);
        const int32_t total = n * static_cast<int32_t>(sizeof(int32_t));
        char* buf = reinterpret_cast<char*>(genArena.resolve(genArena.alloc(total, 1)));
        std::memcpy(buf, identities, static_cast<std::size_t>(total));
        return StrSpan(buf, total);
    };

    // Seed with the root's own element list, a repeated element named once
    // as on every variant: the one-level rule is not a flat variant.
    {
        StrSpan oneLevel[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        const int32_t ec = table.elemCount(rootEntity);
        assert(ec > 0 && ec <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
            && "forEachFlatIntegrationVariant: root element count exceeds cap");
        int32_t oneLevelN = 0;
        for (int32_t j = 0; j < ec; ++j) {
            const StrSpan elem = table.elemAt(rootEntity, j);
            bool onList = false;
            for (int32_t i = 0; i < oneLevelN && !onList; ++i) onList = equalSpans(oneLevel[i], elem);
            if (!onList) oneLevel[oneLevelN++] = elem;
        }
        seen.mint(premiseKey(oneLevel, oneLevelN));
    }

    enum class Kind { Leaf, Dissolve, Choice };
    const auto classify = [&](StrSpan elem, int32_t& child) -> Kind {
        child = -1;
        for (int32_t c = 0; c < table.entityCount(); ++c) {
            if (equalSpans(table.signature(c), elem)) { child = c; break; }
        }
        if (child < 0) return Kind::Leaf;
        const StrSpan cat = table.category(child);
        const bool container = equalSpans(cat, StrSpan("existence", 9))
            || equalSpans(cat, StrSpan("and", 3));
        if (!container) return Kind::Leaf;
        const StrSpan core = extractExpressionSpan(elem);
        const bool fromConfig = configured.find(
                std::string_view(core.ptr, static_cast<std::size_t>(core.len)))
            != configured.end();
        return fromConfig ? Kind::Choice : Kind::Dissolve;
    };

    static_assert(ExecutionParameters::MAX_EXPRESSIONS <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS,
        "an extended variant's premise list fits the stack run");
    StrSpan prem[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    int32_t premN = 0;
    // Configured compounds the current path has replaced by their
    // definitions; zero on the definition's own flat rule.
    int32_t extendedN = 0;
    const auto emitVariant = [&]() {
        assert((extendedN == 0 || premN <= ExecutionParameters::MAX_EXPRESSIONS)
            && "forEachFlatIntegrationVariant: an extended variant holds at most MAX_EXPRESSIONS premises");
        const StrSpan key = premiseKey(prem, premN);
        if (seen.lookup(key) != 0) return;
        seen.mint(key);
        sink(static_cast<const StrSpan*>(prem), premN);
    };

    struct ContNode {
        int32_t entity;
        int32_t next;
        int32_t parentIdx;
    };
    struct WalkFrame {
        int32_t entity;
        int32_t k;
        int32_t depth;
        int32_t contIdx;
        int32_t savedContSize;
        int32_t child;
        Kind kind;
        int32_t phase;
        bool pushedPrem;
    };

    DirtyState walkDirty = DirtyState::Clean;
    PagedVector<ContNode> contPool(&genArena, &walkDirty);
    PagedVector<WalkFrame> stack(&genArena, &walkDirty);
    stack.push_back(WalkFrame{ rootEntity, 0, 0, -1, 0, -1, Kind::Leaf, 0, false });

    while (!stack.empty()) {
        const int32_t top = stack.size() - 1;
        WalkFrame f = stack[top];
        if (f.phase == 0) {
            if (f.k == table.elemCount(f.entity)) {
                if (f.depth == 0) {
                    emitVariant();
                    contPool.truncate(f.savedContSize);
                    stack.truncate(top);
                } else {
                    assert(f.contIdx >= 0);
                    const ContNode c = contPool[f.contIdx];
                    stack.setAt(top, WalkFrame{
                        c.entity, c.next, f.depth - 1, c.parentIdx, f.savedContSize, -1, Kind::Leaf, 0, false
                    });
                }
                continue;
            }
            const StrSpan elem = table.elemAt(f.entity, f.k);
            int32_t child = -1;
            const Kind kind = classify(elem, child);
            f.child = child;
            f.kind = kind;
            f.phase = 1;
            f.pushedPrem = false;
            if (kind == Kind::Leaf || kind == Kind::Choice) {
                bool onList = false;
                for (int32_t i = 0; i < premN && !onList; ++i) onList = equalSpans(prem[i], elem);
                if (onList) {
                    stack.setAt(top, f);
                    stack.push_back(WalkFrame{
                        f.entity, f.k + 1, f.depth, f.contIdx, contPool.size(), -1, Kind::Leaf, 0, false
                    });
                } else if (extendedN == 0 || premN < ExecutionParameters::MAX_EXPRESSIONS) {
                    assert(premN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "forEachFlatIntegrationVariant: a definition's own flat rule exceeds the storage cap of a rule");
                    prem[premN++] = elem;
                    f.pushedPrem = true;
                    stack.setAt(top, f);
                    stack.push_back(WalkFrame{
                        f.entity, f.k + 1, f.depth, f.contIdx, contPool.size(), -1, Kind::Leaf, 0, false
                    });
                } else {
                    // One premise more on an extended path: every completion
                    // of this path is longer than an extended variant may be,
                    // so the path ends here.
                    stack.setAt(top, f);
                }
            } else {
                stack.setAt(top, f);
            }
        } else if (f.phase == 1) {
            if (f.pushedPrem) {
                --premN;
                f.pushedPrem = false;
            }
            if (f.kind == Kind::Choice && premN > ExecutionParameters::MAX_EXPRESSIONS) {
                // Only the own flat rule's path holds more premises than the
                // bound; replacing the compound would start an extended path
                // already longer than an extended variant may be.
                contPool.truncate(f.savedContSize);
                stack.truncate(top);
            } else if (f.kind == Kind::Dissolve || f.kind == Kind::Choice) {
                assert(f.depth < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                    && "forEachFlatIntegrationVariant: nesting depth exceeds cap");
                assert(f.child != f.entity && "forEachFlatIntegrationVariant: cyclic instruction");
                for (int32_t a = f.contIdx; a >= 0; a = contPool[a].parentIdx) {
                    assert(contPool[a].entity != f.child
                        && "forEachFlatIntegrationVariant: cyclic instruction");
                }
                const int32_t newContIdx = contPool.size();
                contPool.push_back(ContNode{ f.entity, f.k + 1, f.contIdx });
                if (f.kind == Kind::Choice) ++extendedN;
                f.phase = 2;
                stack.setAt(top, f);
                stack.push_back(WalkFrame{
                    f.child, 0, f.depth + 1, newContIdx, contPool.size(), -1, Kind::Leaf, 0, false
                });
            } else {
                contPool.truncate(f.savedContSize);
                stack.truncate(top);
            }
        } else {
            // The walk backs out of an extended choice: the path is no longer
            // extended by it.
            if (f.kind == Kind::Choice) --extendedN;
            contPool.truncate(f.savedContSize);
            stack.truncate(top);
        }
    }

    assert(premN == 0 && extendedN == 0);
    stack.clear();
    contPool.clear();
    seen.release();
}

} // namespace gl
