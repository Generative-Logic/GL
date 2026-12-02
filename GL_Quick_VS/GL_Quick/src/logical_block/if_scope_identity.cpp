/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "if_scope_identity.hpp"
#include <algorithm>
#include <cassert>
#include "../memory.hpp"
#include "../compiler.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../memory_infra/scratch_arena.hpp"
#include "../proof/worker_context.hpp"
#include "canonicalizer.hpp"
#include "cancellative_operation.hpp"
#include "scope_syntax.hpp"

namespace gl {

namespace {

// Premises of one firing (at most the producers' staging bound) plus its head.
constexpr int32_t kMaxIfElements = ExecutionParameters::MAX_EXPRESSIONS + 3;
// Argument tokens of two instances.
constexpr int32_t kMaxIfTokens = 2 * kMaxIfElements * ExecutionParameters::MAX_ARITY;

/// @brief One flat atom of an `_if_` payload in canonical form.
struct IfElement {
    bool negated = false;
    StrSpan core{};
    StrSpan args[ExecutionParameters::MAX_ARITY];
    int32_t argN = 0;
    // Cancellative operation slots, -1 when the atom is over no such operation.
    int32_t firstInput = -1;
    int32_t secondInput = -1;
    int32_t output = -1;
};

/// @brief The premises (first `premiseN` elements) and the head of one payload.
struct IfInstance {
    IfElement elements[kMaxIfElements];
    int32_t premiseN = 0;
    const IfElement& head() const { return elements[premiseN]; }
};

/// @brief A union of argument tokens by content, closed under the equalities
///        a cancellative operation implies.
struct TokenUnion {
    StrSpan tokens[kMaxIfTokens];
    int32_t parent[kMaxIfTokens];
    int32_t n = 0;

    int32_t idOf(StrSpan token) {
        for (int32_t i = 0; i < n; ++i)
            if (equalSpans(tokens[i], token)) return i;
        assert(n < kMaxIfTokens && "TokenUnion: more tokens than two instances hold");
        tokens[n] = token;
        parent[n] = n;
        return n++;
    }
    int32_t find(int32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    bool same(StrSpan a, StrSpan b) {
        return equalSpans(a, b) || find(idOf(a)) == find(idOf(b));
    }
    bool unite(StrSpan a, StrSpan b) {
        const int32_t ra = find(idOf(a));
        const int32_t rb = find(idOf(b));
        if (ra == rb) return false;
        parent[ra < rb ? rb : ra] = ra < rb ? ra : rb;
        return true;
    }
};

/// @brief Split a canonical flat atom `(core[args])` or `!(core[args])`.
void parseAtom(StrSpan text, IfElement& out) {
    out.negated = text.len > 0 && text.ptr[0] == '!';
    const int32_t open = out.negated ? 1 : 0;
    assert(text.len > open + 3 && text.ptr[open] == '(' && text.ptr[text.len - 1] == ')'
        && text.ptr[text.len - 2] == ']' && "IfScopeIdentity: an _if_ element is a flat atom");
    for (int32_t k = open + 1; k < text.len - 1; ++k)
        assert(text.ptr[k] != '(' && text.ptr[k] != ')' && "IfScopeIdentity: an _if_ element is a flat atom");
    out.core = extractExpressionSpan(text);
    assert(!out.core.empty() && "IfScopeIdentity: an _if_ element names its core");
    out.argN = getArgsSpans(text, out.args, ExecutionParameters::MAX_ARITY);
}

bool elementsMatch(const IfElement& x, const IfElement& y, TokenUnion& tokens) {
    if (x.negated != y.negated || x.argN != y.argN || !equalSpans(x.core, y.core)) return false;
    bool straight = true;
    for (int32_t i = 0; i < x.argN && straight; ++i)
        straight = tokens.same(x.args[i], y.args[i]);
    if (straight) return true;
    // An equality holds in either orientation.
    if (x.argN == 2 && equalSpans(x.core, StrSpan("=", 1)))
        return tokens.same(x.args[0], y.args[1]) && tokens.same(x.args[1], y.args[0]);
    return false;
}

bool premisesCovered(const IfInstance& a, const IfInstance& b, TokenUnion& tokens) {
    for (int32_t i = 0; i < a.premiseN; ++i) {
        bool found = false;
        for (int32_t j = 0; j < b.premiseN && !found; ++j)
            found = elementsMatch(a.elements[i], b.elements[j], tokens);
        if (!found) return false;
    }
    return true;
}

unsigned currentSlot(const ScratchArenaRegistry& registry) {
    return (WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(WorkerContext::coreId()) : registry.slotCount() - 1;
}

// Whether a scope or one of its ancestors is wiped or queued for the wipe.
bool closedOrQueued(const Memory& mb, NameId scope) {
    for (NameId s = scope; s != 0; s = mb.nameMap.parentOf(s))
        if (mb.intValidityNamesToFilter.contains(s) || mb.pendingWipeScopes.contains(s)) return true;
    return false;
}

} // namespace

IfScopeIdentity::IfScopeIdentity(Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions,
                                 const ProverParameters& parameters, const ce::AnchorInfo& anchorInfo)
    : canonicalizer(canonicalizer), definitions(definitions), parameters(parameters), anchorInfo(anchorInfo) {}

bool IfScopeIdentity::sameInstance(Memory& mb, NameId firingScope, StrSpan payloadA,
                                   StrSpan payloadB) const {
    assert(firingScope > 0 && "sameInstance: a minted firing scope");
    if (equalSpans(payloadA, payloadB)) return true;
    ScratchArena& strings = scratchArenas().forSlot(currentSlot(scratchArenas()));
    ScratchScope frame(strings);
    // The scope's name aliases the NameMap; nothing below mints (I-3).
    const StrSpan scopeName = mb.nameMap.decodeView(firingScope);

    const auto load = [&](StrSpan payload, IfInstance& instance) {
        StrSpan parts[kMaxIfElements];
        StrSpan head;
        instance.premiseN = ScopeSyntax::ifScopePayloadParts(payload, parts, kMaxIfElements - 1, head);
        parts[instance.premiseN] = head;
        for (int32_t i = 0; i <= instance.premiseN; ++i) {
            int32_t noLevels = 0;
            const CanonicalForm form = canonicalizer.canonicalFormAtScope(parts[i], scopeName, mb,
                strings, nullptr, noLevels, 0, /*rewriteEqualities=*/true, /*collectEvidence=*/false);
            parseAtom(form.text, instance.elements[i]);
        }
    };
    IfInstance a;
    IfInstance b;
    load(payloadA, a);
    load(payloadB, b);

    TokenUnion tokens;
    if (parameters.cancellativeAnchorPositionCount > 0) {
        StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
        const int32_t anchorN = ScopeSyntax::anchorArgumentSpans(mb, StrSpan(anchorInfo.name),
            anchorArgs, ExecutionParameters::MAX_ARITY);
        // The cancellative premises of both instances; every premise is a
        // fact at the firing scope, so any two of them close the union.
        const IfElement* facts[2 * kMaxIfElements];
        int32_t factN = 0;
        for (IfInstance* instance : { &a, &b }) {
            for (int32_t i = 0; i < instance->premiseN; ++i) {
                IfElement& e = instance->elements[i];
                if (e.negated) continue;
                // A compiled compact (`implication<N>`, `or<N>`) has no
                // operator configuration: a defined miss, never an operation.
                const ce::CoreExpressionConfig* cfg = definitions.coreConfig(e.core);
                if (cfg == nullptr) continue;
                if (cancellativeOperationSlots(*cfg, e.args, e.argN, anchorArgs, anchorN, parameters,
                        e.firstInput, e.secondInput, e.output))
                    facts[factN++] = &e;
            }
        }
        bool changed = factN >= 2;
        while (changed) {
            changed = false;
            for (int32_t i = 0; i < factN; ++i) {
                for (int32_t j = i + 1; j < factN; ++j) {
                    const IfElement& x = *facts[i];
                    const IfElement& y = *facts[j];
                    if (!equalSpans(x.core, y.core)) continue;
                    // The operation slot: the one argument that is neither an
                    // input nor the output.
                    bool sameOperation = true;
                    for (int32_t k = 0; k < x.argN && sameOperation; ++k)
                        if (k != x.firstInput && k != x.secondInput && k != x.output)
                            sameOperation = equalSpans(x.args[k], y.args[k]);
                    if (!sameOperation || !tokens.same(x.args[x.output], y.args[y.output])) continue;
                    if (tokens.same(x.args[x.firstInput], y.args[y.firstInput])
                        && tokens.unite(x.args[x.secondInput], y.args[y.secondInput]))
                        changed = true;
                    if (tokens.same(x.args[x.secondInput], y.args[y.secondInput])
                        && tokens.unite(x.args[x.firstInput], y.args[y.firstInput]))
                        changed = true;
                }
            }
        }
    }
    return premisesCovered(a, b, tokens) && premisesCovered(b, a, tokens)
        && elementsMatch(a.head(), b.head(), tokens);
}

void IfScopeIdentity::collectOpenIfScopes(const Memory& mb, PagedVector<NameId>& out) {
    const int32_t nameHighWater = mb.nameMap.nameCount();
    for (NameId id = 1; id <= nameHighWater; ++id) {
        if (mb.nameMap.parentOf(id) == 0 || !ScopeSyntax::isIfScope(mb.nameMap, id)) continue;
        if (closedOrQueued(mb, id)) continue;
        out.push_back(id);
    }
}

bool IfScopeIdentity::hasIdenticalOpenIfScope(Memory& mb, NameId firingScope, StrSpan payload,
                                              const PagedVector<NameId>& open) const {
    for (int32_t i = 0; i < open.size(); ++i) {
        const NameId scope = open[i];
        if (mb.nameMap.parentOf(scope) != firingScope) continue;
        const StrSpan other = mb.nameMap.decodeSubView(mb.nameMap.stackBack(scope));
        if (sameInstance(mb, firingScope, payload, other)) return true;
    }
    return false;
}

void IfScopeIdentity::retireDuplicateIfScopes(Memory& body) const {
    if (body.recursionAuxyImplId == 0 && body.recursionProductImplId == 0) return;
    ScratchArena& gen = genScratchArenas().forSlot(currentSlot(genScratchArenas()));
    ScratchScope genFrame(gen);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<NameId> open(&gen, &dirty);
    collectOpenIfScopes(body, open);
    const int32_t openN = open.size();
    if (openN < 2) return;

    const auto allocInts = [&](int32_t n) {
        return reinterpret_cast<int32_t*>(gen.resolve(gen.alloc(
            n * static_cast<int32_t>(sizeof(int32_t)), static_cast<int32_t>(alignof(int32_t)))));
    };
    // Scopes sorted by (firing scope, id): a run of one firing scope is a
    // candidate family.
    int32_t* order = allocInts(openN);
    for (int32_t i = 0; i < openN; ++i) order[i] = i;
    std::sort(order, order + openN, [&](int32_t x, int32_t y) {
        const NameId px = body.nameMap.parentOf(open[x]);
        const NameId py = body.nameMap.parentOf(open[y]);
        if (px != py) return px < py;
        return open[x] < open[y];
    });
    // group[i]: the position (in `order`) of the first scope of i's identity
    // group; a scope leads its own group when no earlier scope of its firing
    // scope names the same instance.
    int32_t* group = allocInts(openN);
    bool anyRepeat = false;
    for (int32_t start = 0; start < openN;) {
        const NameId parent = body.nameMap.parentOf(open[order[start]]);
        int32_t end = start + 1;
        while (end < openN && body.nameMap.parentOf(open[order[end]]) == parent) ++end;
        for (int32_t i = start; i < end; ++i) {
            group[i] = i;
            const StrSpan payload = body.nameMap.decodeSubView(body.nameMap.stackBack(open[order[i]]));
            for (int32_t j = start; j < i; ++j) {
                if (group[j] != j) continue;
                const StrSpan leader = body.nameMap.decodeSubView(body.nameMap.stackBack(open[order[j]]));
                if (sameInstance(body, parent, payload, leader)) {
                    group[i] = j;
                    anyRepeat = true;
                    break;
                }
            }
        }
        start = end;
    }
    if (!anyRepeat) return;

    // Statements per scope subtree, indexed like `open`: every statement
    // counts for the `_if_` scope on its chain (the hypothesis opens no
    // `_if_` scope at or below one, so a chain holds at most one). `open` is
    // ascending, so a binary search finds the scope's position.
    int32_t* count = allocInts(openN);
    for (int32_t i = 0; i < openN; ++i) count[i] = 0;
    for (int32_t s = 0; s < body.intEncodedStatements.size(); ++s) {
        for (NameId scope = body.intEncodedStatements[s].validityId; scope != 0;
             scope = body.nameMap.parentOf(scope)) {
            if (!ScopeSyntax::isIfScope(body.nameMap, scope)) continue;
            int32_t lo = 0;
            int32_t hi = openN;
            while (lo < hi) {
                const int32_t mid = (lo + hi) / 2;
                if (open[mid] < scope) lo = mid + 1; else hi = mid;
            }
            if (lo < openN && open[lo] == scope) ++count[lo];
            break;
        }
    }
    // Keeper of each group: the most statements, ties to the byte-lex
    // smaller scope name.
    for (int32_t i = 0; i < openN; ++i) {
        if (group[i] != i) continue;
        int32_t keeper = i;
        bool repeated = false;
        for (int32_t j = i + 1; j < openN; ++j) {
            if (group[j] != i) continue;
            repeated = true;
            const int32_t cj = count[order[j]];
            const int32_t ck = count[order[keeper]];
            if (cj > ck || (cj == ck && compareSpans(body.nameMap.decodeView(open[order[j]]),
                                                     body.nameMap.decodeView(open[order[keeper]])) < 0))
                keeper = j;
        }
        if (!repeated) continue;
        for (int32_t j = i; j < openN; ++j) {
            if (j != keeper && (j == i || group[j] == i))
                body.pendingWipeScopes.mint(open[order[j]]);
        }
    }
}

}
