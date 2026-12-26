/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "canonical_dependency_edges.hpp"
#include "infra/rt_tracker.hpp"
#include "scratch_string.hpp"
#include <limits>
#include <optional>

namespace gl {

/// @brief Index the names on which a scope-owned canonical record depends.
/// @details Stable logical record keys own reversible token postings. A record
/// replacement touches only its own postings; key synchronization preserves
/// existing edges and decodes only newly encountered records. The dependency
/// store also holds the live-record registry. This is derived state:
/// canonical release clears it and authoritative records rebuild it.
class CanonicalUseIndex {
    DirtyState dirty_ = DirtyState::Clean;
    ColdHashSet<BytesKeyStore> names_;
    CanonicalDependencyEdges edges_;
    TypedColdMap<int64_t, int32_t> revisions_;
    TypedColdMap<int64_t, int64_t> observed_;
    TypedColdSet<int64_t> modified_;
    int32_t revision_ = 0;
    int32_t sourceCount_ = -1;
    uint32_t sourceEpoch_ = 0;
    // The record a synchronize visit indexes and the tokens it received in
    // that visit. Up to 16 distinct tokens stay inline on stack/member state;
    // only a record exceeding 16 distinct tokens allocates a page-tier set.
    LbArena* freshScratch_ = nullptr;
    int64_t freshRecord_ = 0;
    int32_t freshRecordId_ = 0;
    bool freshActive_ = false;
    int64_t freshInline_[16]{};
    int32_t freshInlineCount_ = 0;
    bool freshHasOverflow_ = false;
    std::optional<ColdHashSet<PodKeyStore<int64_t>>> freshOverflow_;
    DirtyState freshDirty_ = DirtyState::Clean;

    /// @brief Run one synchronize visit of a record whose list is empty.
    ///
    /// @details
    /// The record is marked live with an empty dependency list (a new key, a
    /// retired key, or a modified key just erased). During the visit `add`
    /// tells a repeated token from a new one by an inline 16-entry scan first
    /// (spilling to a per-visit token set only beyond 16 distinct tokens).
    /// @tparam Visit Callback that indexes the record.
    /// @param key Stable logical record key.
    /// @param scratch Caller-owned scratch arena for the overflow token set.
    /// @param visit The synchronize callback.
    /// @return Nothing.
    /// @invariant No visit is nested in another; the record's list is empty
    ///            at entry (asserted).
    /// @see add, CanonicalDependencyEdges::insertFresh.
    template<class Visit>
    void visitFresh(int64_t key, LbArena& scratch, Visit& visit) {
        assert(!freshActive_ && "visitFresh: visits do not nest");
        const int32_t recordId = edges_.markRecord(key);
        assert(edges_.recordHasNoEdges(recordId) && "visitFresh: the visited record starts empty");
        ScratchScope frame(scratch);
        freshActive_ = true;
        freshScratch_ = &scratch;
        freshRecord_ = key;
        freshRecordId_ = recordId;
        freshInlineCount_ = 0;
        freshHasOverflow_ = false;
        visit(key);
        if (freshHasOverflow_) {
            freshOverflow_.reset();
            freshHasOverflow_ = false;
        }
        freshActive_ = false;
        freshScratch_ = nullptr;
    }
    /// @brief Read the authoritative container's monotonic insertion epoch.
    /// @details Dispatches between direct `ColdHashSet` (`insertEpoch()`) and cold maps
    /// exposing `inner().insertEpoch()` so `isSynced` and `synchronize` share one epoch read.
    /// @tparam Map Source map or set with stable logical keys.
    /// @param map Authoritative source container.
    /// @return Insertion epoch counter of @p map.
    template<class Map>
    static uint32_t mapInsertEpoch(const Map& map) {
        if constexpr (std::is_same_v<Map, ColdHashSet<PodKeyStore<int64_t>>>)
            return map.insertEpoch();
        else return map.inner().insertEpoch();
    }
public:
    /// @brief Bind empty dependency postings to a resident arena.
    /// @details No logical record or token is created by construction.
    /// @param arena Owning arena, which outlives this index.
    /// @return An empty dependency index.
    explicit CanonicalUseIndex(LbArena* arena)
        : names_(arena, &dirty_), edges_(arena, &dirty_),
          revisions_(arena, &dirty_), observed_(arena, &dirty_),
          modified_(arena, &dirty_) {}

    /// @brief Register one record's dependency on one visible name.
    /// @details Repeated edges are idempotent unless @p refreshExisting is true,
    /// in which case an existing edge moves to both list heads with a new
    /// revision so `select()` revisits @p record for incremental appends.
    /// @param record Stable logical key of the owning record.
    /// @param scope Exact scope where this dependency is interpreted.
    /// @param member Substitution token, interned privately without minting NameMap.
    /// @param refreshExisting True to bump and promote an already-present edge.
    /// @return Nothing.
    void add(int64_t record, NameId scope, StrSpan member, bool refreshExisting = false) {
        assert(scope != 0 && !member.empty());
        const int64_t token = packInt32Pair(names_.mint(member), scope);
        if (freshActive_) {
            assert(!refreshExisting && "CanonicalUseIndex::add: refreshExisting is invalid during visitFresh");
            // A synchronize visit: the record started empty, so a token is on
            // its list exactly when this visit added it.
            assert(record == freshRecord_ && "CanonicalUseIndex::add: a visit indexes its own record");
            if (!freshHasOverflow_) {
                for (int32_t i = 0; i < freshInlineCount_; ++i)
                    if (freshInline_[i] == token) return;
                if (freshInlineCount_ < 16) {
                    freshInline_[freshInlineCount_++] = token;
                } else {
                    freshDirty_ = DirtyState::Clean;
                    freshOverflow_.emplace(freshScratch_, &freshDirty_);
                    for (int32_t i = 0; i < 16; ++i) freshOverflow_->mint(freshInline_[i]);
                    freshHasOverflow_ = true;
                }
            }
            if (freshHasOverflow_) {
                const int32_t before = freshOverflow_->count();
                freshOverflow_->mint(token);
                if (freshOverflow_->count() == before) return;
            }
            edges_.insertFresh(token, freshRecordId_, revision_);
            revisions_.upsert(token, revision_);
            return;
        }
        if (edges_.insert(token, record, revision_, refreshExisting))
            revisions_.upsert(token, revision_);
    }

    /// @brief Remember a record with no current equality-name dependency.
    /// @details This prevents repeated decoding of unchanged token-free keys.
    /// @param record Stable logical record key.
    /// @return Nothing.
    void remember(int64_t record) { edges_.markRecord(record); }

    /// @brief Test whether a logical record is currently live in this index.
    ///
    /// @details Records with no token dependencies remain live after remember;
    /// erased records are absent even when their retired key is still allocated.
    /// This read neither creates records nor changes dependency revisions.
    /// @param record Stable logical record key, including its effective scope.
    /// @return True exactly when the record is registered and not retired.
    /// @invariant The owning consumer synchronizes its authoritative source first.
    bool contains(int64_t record) const { return edges_.liveRecord(record); }

    /// @brief Remove one record's old token edges before replacing its text.
    /// @details Snapshot the small reverse run before unlinking either index.
    /// Other records and their insertion order are untouched.
    /// @param record Stable key to remove; absence is a defined no-op.
    /// @param scratch Caller-owned page-tier scratch arena.
    /// @return Nothing.
    void erase(int64_t record, LbArena& scratch) {
        DirtyState dirty = DirtyState::Clean;
        PagedVector<int64_t> tokens(&scratch, &dirty);
        edges_.forEachWhile<false>(record, [&](int64_t token, int32_t) {
            tokens.push_back(token); return true;
        });
        for (int32_t i = 0; i < tokens.size(); ++i) {
            const bool removed = edges_.erase(tokens[i], record);
            assert(removed);
            assert(revision_ < INT32_MAX);
            revisions_.upsert(tokens[i], ++revision_);
        }
        edges_.maintain();
        edges_.retireRecord(record);
    }

    /// @brief Mark one authoritative value as requiring dependency refresh.
    /// @details Repeated writes coalesce at its stable logical key. The next
    /// synchronization decodes this record before any dependency query.
    /// @param record Written logical record key.
    /// @return Nothing.
    void changed(int64_t record) { modified_.mint(record); }

    /// @brief Test whether a logical record is queued for full dependency refresh.
    /// @details Reads `modified_` without creating entries or changing revisions.
    /// @param record Stable logical record key.
    /// @return True iff `changed(record)` marked @p record since the last `synchronize`.
    bool isPendingModified(int64_t record) const { return modified_.contains(record); }

    /// @brief Return whether this index is already synchronized with `map`.
    /// @details Compares source entry count, insertion epoch, and the empty
    /// state of the pending modified set in constant time without scanning keys.
    /// @tparam Map Source map with stable logical keys and an insertion epoch.
    /// @param map Authoritative source map.
    /// @return True when source count, insertion epoch, and modified set match.
    template<class Map>
    bool isSynced(const Map& map) const {
        return sourceCount_ == map.count() && sourceEpoch_ == mapInsertEpoch(map) && modified_.empty();
    }

    /// @brief Bring the index's logical keys into agreement with its source map.
    /// @details Unchanged count/epoch is constant time. Appends decode only new
    /// records; erasures unlink only absent keys and retain every live posting.
    /// Value-only updates are maintained explicitly by their writing doors.
    /// @tparam Map Source map with stable logical keys and an insertion epoch.
    /// @tparam Visit Callback that indexes one newly observed logical key.
    /// @param map Authoritative source map.
    /// @param scratch Caller-owned page-tier scratch for retired keys.
    /// @param visit Synchronous callback accepting the new key.
    /// @return Nothing.
    template<class Map, class Visit>
    void synchronize(const Map& map, LbArena& scratch, Visit&& visit) {
        if (isSynced(map)) return;
        const int32_t count = map.count();
        const uint32_t epoch = mapInsertEpoch(map);
        for (int32_t i = 1; i <= modified_.count(); ++i) {
            const int64_t key = modified_.keyAt(i);
            erase(key, scratch);
            if (map.lookup(key) != 0) visitFresh(key, scratch, visit);
        }
        modified_.resetToFresh();
        const bool appended = sourceCount_ >= 0 && count >= sourceCount_
            && epoch - sourceEpoch_ == static_cast<uint32_t>(count - sourceCount_);
        if (!appended) {
            RT_SCOPE_HERE("CANONICAL_SYNC_RESCAN");
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> retired(&scratch, &dirty);
            for (int32_t i = 1; i <= edges_.recordCount(); ++i) {
                const int64_t key = edges_.recordAt(i);
                if (edges_.liveRecordAt(i) && map.lookup(key) == 0) retired.push_back(key);
            }
            for (int32_t i = 0; i < retired.size(); ++i) erase(retired[i], scratch);
        }
        for (int32_t i = appended ? sourceCount_ + 1 : 1; i <= count; ++i) {
            const int64_t key = map.keyAt(i);
            if (edges_.liveRecord(key)) continue;
            visitFresh(key, scratch, visit);
        }
        sourceCount_ = count;
        sourceEpoch_ = epoch;
    }

    /// @brief Visit records depending on an exact member at an exact scope.
    /// @details Posting order is internal; proof-visible consumers sort selected
    /// logical keys before applying changes. The callback must not mutate this index.
    /// @tparam Sink Synchronous callback accepting a stable record key.
    /// @param scope Effective scope of the canonical record.
    /// @param member Name whose identity or equality metadata changed.
    /// @param sink Consumer of each distinct affected record.
    /// @return Nothing.
    template<class Sink>
    void forEach(NameId scope, StrSpan member, Sink&& sink) const {
        const int32_t name = names_.lookup(member);
        if (name == 0) return;
        edges_.forEachWhile<true>(packInt32Pair(name, scope), [&](int64_t record, int32_t) {
            sink(record); return true;
        });
    }

    /// @brief Select a token's dependent records only after a relevant change.
    /// @details Equality versions and posting revisions are compared exactly.
    /// An unchanged component with unchanged records performs no record visits.
    /// If only postings changed, visit the newly inserted prefix, including
    /// reinserted edges of replaced records. A changed equality version visits
    /// every live dependent. Revisions use logical edge keys, never node slots.
    /// @tparam Sink Synchronous callback receiving selected logical record keys.
    /// @param scope Effective comparison scope.
    /// @param member Original or canonical dependency name.
    /// @param version Current equality identity/evidence version for this member.
    /// @param sink Consumer that collects keys without mutating this index.
    /// @return Nothing.
    template<class Sink>
    void select(NameId scope, StrSpan member, int32_t version, Sink&& sink) {
        const int32_t name = names_.lookup(member);
        if (name == 0) return;
        const int64_t token = packInt32Pair(name, scope);
        const int32_t* revision = revisions_.find(token);
        if (revision == nullptr) return;
        const int64_t state = packInt32Pair(version, *revision);
        const int64_t* previous = observed_.find(token);
        if (previous != nullptr && *previous == state) return;
        const bool sameVersion = previous != nullptr
            && static_cast<int32_t>(uint64_t(*previous) >> 32) == version;
        const int32_t previousRevision = previous == nullptr ? 0 : static_cast<int32_t>(*previous);
        observed_.upsert(token, state);
        edges_.forEachWhile<true>(token, [&](int64_t record, int32_t inserted) {
            if (sameVersion && inserted <= previousRevision) return false;
            sink(record);
            return true;
        });
    }

    /// @brief Retire dependencies belonging to closed scopes.
    ///
    /// @details Every record and token carries its scope in the low half.
    /// Surviving edges retain their insertion and observation revisions. Source
    /// synchronization rechecks authoritative keys after the scope-map compaction.
    /// Private name identifiers remain stable until canonical release.
    /// @tparam Closed Predicate over already minted scope identifiers.
    /// @param closed True for each closing scope and its descendants.
    /// @return Nothing.
    template<class Closed>
    void eraseScopes(const Closed& closed) {
        const auto dead = [&](int64_t key) { return closed(static_cast<NameId>(uint64_t(key))); };
        modified_.eraseIf(dead);
        edges_.eraseIf([&](int64_t token, int64_t record) { return dead(token) || dead(record); });
        edges_.eraseKeys(dead);
        revisions_.eraseIf(dead);
        observed_.eraseIf(dead);
        sourceCount_ = -1;
        sourceEpoch_ = 0;
        dirty_ = DirtyState::Restructured;
    }

    /// @brief Release all derived edges at an owning lifecycle boundary.
    /// @details Authoritative records remain in their separate owning stores.
    /// @return Nothing.
    void clear() {
        names_.resetToFresh(); edges_.clear();
        sourceCount_ = -1; sourceEpoch_ = 0;
        revisions_.resetToFresh(); observed_.resetToFresh();
        modified_.resetToFresh(); revision_ = 0;
    }

    /// @brief Report derived mutations since the last raw image.
    /// @details Logical canonical images exclude these caches; raw images contain their pages.
    /// @return True when a raw snapshot must include changed cache storage.
    bool hasRawChanges() const { return dirty_ != DirtyState::Clean; }

    /// @brief Acknowledge a completed raw snapshot of this index.
    /// @details Call only once the owning arena image has been written successfully.
    /// @return Nothing.
    void markRawClean() { dirty_ = DirtyState::Clean; }

    /// @brief Account for all live and retained derived arena storage.
    /// @details Derived bytes are excluded from canonical deload facets.
    /// @return Allocated live-byte accounting for this index.
    int64_t liveBytes() const {
        return peak_snapshot::measure("names_", names_, [&] { return names_.liveBytes(); }) + peak_snapshot::measure("edges_", edges_, [&] { return edges_.liveBytes(); })
            + peak_snapshot::measure("revisions_", revisions_, [&] { if (peak_snapshot::active()) revisions_.liveBytes(); return revisions_.count(); }) * 12 + peak_snapshot::measure("observed_", observed_, [&] { if (peak_snapshot::active()) observed_.liveBytes(); return observed_.count(); }) * 16 + peak_snapshot::measure("modified_", modified_, [&] { if (peak_snapshot::active()) modified_.liveBytes(); return modified_.count(); }) * 8;
    }
};

/// @brief Cache marked-template comparisons at their effective target scopes.
/// @details Source records retain their original template and owner. Projection
/// keys are logical (template, target scope) pairs; equality dependencies select
/// only affected projections. The owning map always decides whether a result
/// still exists. These derived pages follow canonical release and raw eviction.
struct CanonicalTemplateIndex {
    DirtyState dirty = DirtyState::Clean;
    int64_t rebuildCount = 0;
    CanonicalUseIndex sources, uses;
    ColdHashSet<BytesKeyStore> labels;
    OrPostingIndex<int64_t> keysByShape, targetsByShape, scopesByShape, sourcesByTarget;
    TypedColdMap<int64_t, int32_t> forms;
    TypedColdMap<int32_t, int32_t> labelByOrig;
    OrPostingIndex<int64_t> pending;
    OrPostingIndex<int64_t> pendingByShape;
    OrPostingIndex<int64_t> matches;

    /// @brief Bind an empty comparison cache to its resident arena.
    /// @details No templates or proof records are minted by construction.
    /// @param arena Owning arena, which outlives this cache.
    /// @return An empty derived comparison index.
    explicit CanonicalTemplateIndex(LbArena* arena)
        : sources(arena), uses(arena), labels(arena, &dirty), keysByShape(arena), targetsByShape(arena), scopesByShape(arena),
          sourcesByTarget(arena), forms(arena, &dirty), labelByOrig(arena, &dirty), pending(arena), pendingByShape(arena), matches(arena) {}

    /// @brief Queue one original-expression projection at its effective scope.
    ///
    /// @details Repeated invalidations coalesce under the packed logical identity.
    /// Scope postings keep the per-scope membership view while `pendingByShape`
    /// lets a query drain only pending projections for its own head shape.
    /// The queue is derived arena state.
    /// @param identity Packed original-expression identifier and target scope.
    /// @param knownLabel Optional known shape label id for `identity`'s original text (0 resolves from `labelByOrig`).
    /// @return Nothing.
    /// @invariant Both packed identifiers are already minted and nonzero.
    void enqueueProjection(int64_t identity, int32_t knownLabel = 0) {
        const NameId scope = static_cast<NameId>(static_cast<uint64_t>(identity));
        const int32_t orig = static_cast<int32_t>(static_cast<uint64_t>(identity) >> 32);
        assert(scope > 0 && orig != 0);
        if (pending.insert(scope, identity)) {
            int32_t label = knownLabel;
            if (label == 0) {
                if (const int32_t* p = labelByOrig.find(orig)) label = *p;
            }
            pendingByShape.insert(packInt32Pair(label, scope), identity);
            dirty = DirtyState::Restructured;
        }
    }

    /// @brief Invalidate cached projections depending on one changed member and
    ///        promote newly affected Set-1 source keys into Set-2 projection.
    ///
    /// @details The complete-class writer calls this only when the normal
    /// representative changes or the member first acquires a representative.
    /// Already-projected entries in `forms` are invalidated through `uses`.
    /// When @p promoteSources is true (i.e. @p member is now non-canonical at
    /// @p scope), unprojected source keys in `sources` belonging to any active
    /// `(label, sourceScope) -> scope` pair are also queued so keys that just
    /// transitioned from unchanged (Set 1) to changed (Set 2) are projected
    /// before the next query of their shape.
    /// @param scope          Effective comparison scope whose representative changed.
    /// @param member         Concrete substitution token with the changed representative.
    /// @param promoteSources Whether unprojected Set-1 source keys touching @p member should be promoted.
    /// @return Nothing.
    /// @see enqueueProjection
    void invalidateMember(NameId scope, StrSpan member, bool promoteSources = true) {
        if (forms.count() != 0) {
            uses.forEach(scope, member, [&](int64_t identity) { enqueueProjection(identity); });
        }
        if (promoteSources && sourcesByTarget.size() != 0) {
            sourcesByTarget.forEach(scope, [&](int64_t sourceScope64) {
                const NameId sourceScope = static_cast<NameId>(sourceScope64);
                sources.forEach(sourceScope, member, [&](int64_t sourceKey) {
                    const StatementKey src = Codec<StatementKey>::decode(sourceKey);
                    const int64_t identity = packInt32Pair(src.orig, scope);
                    if (forms.lookup(identity) != 0) return;
                    const int32_t* labelPtr = labelByOrig.find(src.orig);
                    assert(labelPtr != nullptr
                        && "CanonicalTemplateIndex::invalidateMember: indexed source missing shape label");
                    if (!targetsByShape.contains(packInt32Pair(*labelPtr, sourceScope), scope)) return;
                    enqueueProjection(identity, *labelPtr);
                });
            });
        }
    }

    /// @brief Retire closed owners and target projections while retaining survivors.
    ///
    /// @details Source-shape postings contain owner scopes; comparison forms,
    /// dependencies, matches and pending entries contain target scopes. Closing
    /// an owner also closes every descendant target where it could be projected.
    /// Shared shape labels remain stable and authoritative maps still filter hits.
    /// @tparam Closed Predicate over already minted scope identifiers.
    /// @param closed True for each closing scope and its descendants.
    /// @return Nothing.
    template<class Closed>
    void eraseScopes(const Closed& closed) {
        const auto dead = [&](int64_t key) { return closed(static_cast<NameId>(uint64_t(key))); };
        sources.eraseScopes(closed);
        uses.eraseScopes(closed);
        forms.eraseIf(dead);
        keysByShape.eraseIf([&](int64_t shape, int64_t source) { return dead(shape) || dead(source); });
        targetsByShape.eraseIf([&](int64_t shape, int64_t target) { return dead(shape) || closed(static_cast<NameId>(target)); });
        scopesByShape.eraseIf([&](int64_t, int64_t source) { return closed(static_cast<NameId>(source)); });
        sourcesByTarget.eraseIf([&](int64_t target, int64_t source) {
            return closed(static_cast<NameId>(target)) || closed(static_cast<NameId>(source));
        });
        pending.eraseIf([&](int64_t target, int64_t identity) { return closed(static_cast<NameId>(target)) || dead(identity); });
        pendingByShape.eraseIf([&](int64_t labelTarget, int64_t identity) { return closed(static_cast<NameId>(uint64_t(labelTarget))) || dead(identity); });
        matches.eraseIf([&](int64_t identity, int64_t) { return dead(identity); });
        dirty = DirtyState::Restructured;
    }

    /// @brief Release projections at a canonical lifecycle boundary.
    /// @details The authoritative admission and rejected maps remain untouched.
    /// @return Nothing.
    void clear() {
        sources.clear(); uses.clear(); labels.resetToFresh(); keysByShape.clear(); targetsByShape.clear(); scopesByShape.clear();
        sourcesByTarget.clear(); forms.resetToFresh(); labelByOrig.resetToFresh(); pending.clear(); pendingByShape.clear(); matches.clear();
        rebuildCount = 0;
    }

    /// @brief Report changes to comparison projections or their dependencies.
    /// @details A cache-only warmup must not reuse a stale raw arena image.
    /// @return True when this cache changed since its last raw snapshot.
    bool hasRawChanges() const { return dirty != DirtyState::Clean || sources.hasRawChanges() || uses.hasRawChanges(); }

    /// @brief Acknowledge a completed raw snapshot of the comparison cache.
    /// @details Dependency and projection flags share the same snapshot boundary.
    /// @return Nothing.
    void markRawClean() { dirty = DirtyState::Clean; sources.markRawClean(); uses.markRawClean(); }

    /// @brief Include all derived projections in arena storage accounting.
    /// @details Raw eviction retains this state with its arena descriptors.
    /// @return Live bytes in this comparison cache.
    int64_t liveBytes() const {
        return peak_snapshot::measure("sources", sources, [&] { return sources.liveBytes(); }) + peak_snapshot::measure("uses", uses, [&] { return uses.liveBytes(); }) + peak_snapshot::measure("labels", labels, [&] { return labels.liveBytes(); }) + peak_snapshot::measure("keysByShape", keysByShape, [&] { return keysByShape.liveBytes(); }) + peak_snapshot::measure("targetsByShape", targetsByShape, [&] { return targetsByShape.liveBytes(); }) + peak_snapshot::measure("scopesByShape", scopesByShape, [&] { return scopesByShape.liveBytes(); })
            + peak_snapshot::measure("sourcesByTarget", sourcesByTarget, [&] { return sourcesByTarget.liveBytes(); })
            + peak_snapshot::measure("forms", forms, [&] { if (peak_snapshot::active()) forms.liveBytes(); return forms.count(); }) * 12
            + peak_snapshot::measure("labelByOrig", labelByOrig, [&] { if (peak_snapshot::active()) labelByOrig.liveBytes(); return labelByOrig.count(); }) * 8
            + peak_snapshot::measure("pending", pending, [&] { return pending.liveBytes(); })
            + peak_snapshot::measure("pendingByShape", pendingByShape, [&] { return pendingByShape.liveBytes(); })
            + peak_snapshot::measure("matches", matches, [&] { return matches.liveBytes(); });
    }
};

/// @brief Identity of one projection of a strict-ancestor compact carrier into
///        a descendant scope.
///
/// @details
/// `carrier` is the carrier's packed statement key (`packStatementKey` of its
/// NameMap id and of the strict-ancestor scope at which it is a statement-role
/// carrier); `target` is the descendant scope whose complete class view the
/// projection canonicalizes the carrier under. The explicit zero field makes
/// every byte of the cold key defined, so the key has a unique object
/// representation (D-1058).
/// @see AncestorProjectionMemo, CanonicalUseIndexes::ancestorProjections,
///      CompactRuleProcessor::installAncestorCanonicalCompacts.
struct AncestorProjectionKey { int64_t carrier; NameId target; int32_t reserved = 0; };
template<> struct Codec<AncestorProjectionKey> : IdentityKeyCodec<AncestorProjectionKey> {};

/// @brief The state of a target scope under which a projection's canonical
///        text was computed.
///
/// @details
/// `classVersion` is the highest `CanonicalUseIndexes::memberVersions` entry
/// of the members of the scope's complete class view, `classCount` the number
/// of classes in that view, `axedCount` the block's number of axed variables.
/// The complete-view rebuild (`Canonicalizer::rebuildCanonicalScope`) gives
/// every member of a class it writes anew a version above every earlier one,
/// so a change of the view raises `classVersion` or, when classes only leave,
/// lowers `classCount`: two different views of one scope never share a stamp
/// between two clears of the indexes. The weak variables are not in the stamp;
/// they only grow, and the hit test reads them for the representatives the
/// recorded canonical text holds (D-1058).
/// @see CompactRuleProcessor::ancestorProjectionStamp, AncestorProjectionMemo.
struct AncestorProjectionStamp {
    int32_t classVersion = 0;
    int32_t classCount = 0;
    int32_t axedCount = 0;

    /// @brief Whether two stamps describe the same state of a target scope.
    ///
    /// @details Field-wise equality of the three counters; equal stamps of one
    /// scope between two clears of the indexes mean the same class view and
    /// the same axed variables.
    /// @param other The stamp to compare with.
    /// @return True when all three fields are equal.
    bool operator==(const AncestorProjectionStamp& other) const {
        return classVersion == other.classVersion && classCount == other.classCount
            && axedCount == other.axedCount;
    }
};

/// @brief A done projection: the canonical compact it yielded and the stamp
///        of its target scope when it was computed.
///
/// @details Written only when the projection ended with its canonical compact
/// in place at the target scope (already a statement-role carrier there or
/// known at a strict ancestor, or installed now). `canonicalId` 0 marks an
/// entry dropped because a later full computation ended otherwise
/// (D-1058).
/// @see CompactRuleProcessor::ancestorProjectionHolds.
struct AncestorProjectionMemo {
    NameId canonicalId = 0;
    AncestorProjectionStamp stamp;
};

/// @brief Own canonical-record dependencies independently of application state.
/// @details Each store retains its own key domain. Pending replay postings map
/// one canonical source/scope to its actual raw queued carriers; the reverse map
/// supports exact replacement without scanning every receipt at the scope.
struct CanonicalUseIndexes {
    DirtyState dirty = DirtyState::Clean;
    CanonicalUseIndex statements, receipts, goals, algebraDemands, integrationDemands;
    CanonicalUseIndex algebraSources, integrationSources, ordis2Sources, ordis2Demands;
    CanonicalUseIndex processedOr, compacts, watches;
    OrPostingIndex<int64_t> pendingCarriers;
    TypedColdMap<int64_t, int64_t> pendingIdentity;
    TypedColdMap<int64_t, int32_t> memberVersions;
    int32_t version = 0;
    CanonicalTemplateIndex algebraMatches, integrationMatches, integrationSetMatches, integrationDoubleMatches;
    CanonicalTemplateIndex algebraParkMatches, integrationParkMatches, ordis2ParkMatches, ordis2Matches;
    CanonicalTemplateIndex preparedMatches, preparedMarkerMatches, statementMatches, subproofParkMatches;
    bool pendingBuilt = false, orLedgersBuilt = false, watchesBuilt = false;
    bool deferWakes = false;
    // Derived AEC_PASS2 clean-stamp (never deloaded): avoids sorting scopes and
    // walking 7 maps when canonical versions, scope bucket epoch, and all 7 maps
    // are unchanged since a zero-hit Pass 2.
    bool pass2Clean = false;
    int32_t pass2Version = -1;
    int32_t pass2ScopeCount = -1;
    uint32_t pass2ScopeEpoch = 0;
    TypedColdMap<int64_t, int32_t> wakeKinds;
    ColdHashSet<BytesKeyStore> algebraWakeParks, integrationWakeParks;
    // Done projections of strict-ancestor compact carriers into descendant
    // scopes, with the stamp of the target scope they were computed under
    // (D-1058).
    TypedColdMap<AncestorProjectionKey, AncestorProjectionMemo> ancestorProjections;

    /// @brief Bind all derived indexes to one logic block's arena.
    /// @details Empty indexes allocate no logical proof state.
    /// @param arena Owning main arena, which outlives these objects.
    /// @return An empty set of canonical dependency indexes.
    explicit CanonicalUseIndexes(LbArena* arena)
        : statements(arena), receipts(arena), goals(arena), algebraDemands(arena), integrationDemands(arena),
          algebraSources(arena), integrationSources(arena), ordis2Sources(arena), ordis2Demands(arena),
          processedOr(arena), compacts(arena), watches(arena), pendingCarriers(arena), pendingIdentity(arena, &dirty),
          memberVersions(arena, &dirty), algebraMatches(arena), integrationMatches(arena), integrationSetMatches(arena), integrationDoubleMatches(arena),
          algebraParkMatches(arena), integrationParkMatches(arena), ordis2ParkMatches(arena), ordis2Matches(arena), preparedMatches(arena), preparedMarkerMatches(arena), statementMatches(arena), subproofParkMatches(arena),
          wakeKinds(arena, &dirty), algebraWakeParks(arena, &dirty), integrationWakeParks(arena, &dirty),
          ancestorProjections(arena, &dirty) {}

    /// @brief Visit each of the twelve named `CanonicalUseIndex` caches in declaration order.
    /// @details Preserves the declaration and `peak_snapshot::measure` reporting
    /// order across all dependency indexes without adding member storage.
    /// @tparam Fn Callable `void(const char* name, CanonicalUseIndex& index)` (or const).
    /// @param fn Synchronous visitor callback.
    /// @return Nothing.
    template<class Fn>
    void forEachUseIndex(Fn&& fn) { forEachUseIndexImpl(*this, std::forward<Fn>(fn)); }
    /// @brief Const overload visiting each named `CanonicalUseIndex` in declaration order.
    /// @details Forwards every field name and const reference to `forEachUseIndexImpl`.
    /// @tparam Fn Callable `void(const char* name, const CanonicalUseIndex& index)`.
    /// @param fn Synchronous visitor callback.
    /// @return Nothing.
    template<class Fn>
    void forEachUseIndex(Fn&& fn) const { forEachUseIndexImpl(*this, std::forward<Fn>(fn)); }

    /// @brief Visit each of the twelve named `CanonicalTemplateIndex` caches in declaration order.
    /// @details Preserves the declaration and `peak_snapshot::measure` reporting
    /// order across all template-comparison indexes without adding member storage.
    /// @tparam Fn Callable `void(const char* name, CanonicalTemplateIndex& index)` (or const).
    /// @param fn Synchronous visitor callback.
    /// @return Nothing.
    template<class Fn>
    void forEachTemplateIndex(Fn&& fn) { forEachTemplateIndexImpl(*this, std::forward<Fn>(fn)); }
    /// @brief Const overload visiting each named `CanonicalTemplateIndex` in declaration order.
    /// @details Forwards every field name and const reference to `forEachTemplateIndexImpl`.
    /// @tparam Fn Callable `void(const char* name, const CanonicalTemplateIndex& index)`.
    /// @param fn Synchronous visitor callback.
    /// @return Nothing.
    template<class Fn>
    void forEachTemplateIndex(Fn&& fn) const { forEachTemplateIndexImpl(*this, std::forward<Fn>(fn)); }

    /// @brief Queue affected comparisons at a complete-class mutation boundary.
    ///
    /// @details Each comparison store retains its own expression identifier
    /// space and source ownership. The mutation only invalidates derived views;
    /// the next query rebuilds its scope in the existing decoded-expression order.
    /// No admission, statement, receipt or equality-evidence record is changed.
    /// @param scope          Exact effective scope whose normal representative changed.
    /// @param member         Concrete token with a new or changed normal representative.
    /// @param promoteSources Whether unprojected Set-1 source keys naming @p member should be promoted.
    /// @return Nothing.
    /// @see CanonicalTemplateIndex::invalidateMember
    void invalidateComparisonMember(NameId scope, StrSpan member, bool promoteSources = true) {
        forEachTemplateIndex([&](const char*, CanonicalTemplateIndex& index) {
            index.invalidateMember(scope, member, promoteSources);
        });
    }

    /// @brief Remove closed-scope canonical state without cooling surviving scopes.
    ///
    /// @details Scope closure cannot change an ancestor or sibling equality view.
    /// Retained dependency revisions, comparison forms and pending identities
    /// remain valid. Full release and canonical reload still use clear().
    /// @tparam Closed Predicate over already minted scope identifiers.
    /// @param closed True for each closing scope and its descendants.
    /// @return Nothing.
    /// @invariant Deferred canonical maintenance is settled before scope closure.
    template<class Closed>
    void eraseScopes(const Closed& closed) {
        assert(!deferWakes && wakeKinds.empty() && algebraWakeParks.empty() && integrationWakeParks.empty());
        forEachUseIndex([&](const char*, CanonicalUseIndex& index) { index.eraseScopes(closed); });
        forEachTemplateIndex([&](const char*, CanonicalTemplateIndex& index) { index.eraseScopes(closed); });
        const auto dead = [&](int64_t key) { return closed(static_cast<NameId>(uint64_t(key))); };
        pendingIdentity.eraseIf(dead);
        pendingCarriers.eraseIf([&](int64_t identity, int64_t carrier) { return dead(identity) || dead(carrier); });
        memberVersions.eraseIf(dead);
        ancestorProjections.eraseIf([&](const AncestorProjectionKey& key) {
            return closed(key.target) || dead(key.carrier);
        });
        pass2Clean = false;
        dirty = DirtyState::Restructured;
    }

    /// @brief Clear derived state before canonical release or scope replacement.
    /// @details Raw eviction retains these arena pages and descriptors.
    /// @return Nothing.
    void clear() {
        assert(!deferWakes && wakeKinds.empty() && algebraWakeParks.empty() && integrationWakeParks.empty());
        forEachUseIndex([](const char*, CanonicalUseIndex& index) { index.clear(); });
        pendingCarriers.clear(); pendingIdentity.resetToFresh();
        pendingBuilt = false; orLedgersBuilt = false; watchesBuilt = false;
        pass2Clean = false; pass2Version = -1; pass2ScopeCount = -1; pass2ScopeEpoch = 0;
        memberVersions.resetToFresh(); version = 0;
        ancestorProjections.resetToFresh();
        forEachTemplateIndex([](const char*, CanonicalTemplateIndex& index) { index.clear(); });
    }

    /// @brief Report whether deferred canonical maintenance is settled so these
    ///        derived caches may be dropped safely.
    ///
    /// @details Checks that wake deferral is inactive and all three deferred
    /// wake queues are empty; a resident block parked between bursts satisfies
    /// this predicate, while a block mid-equivalence-maintenance does not.
    /// @return True when `clearPreservingVersion()` is valid to call.
    /// @see clearPreservingVersion.
    bool canClear() const {
        return !deferWakes && wakeKinds.empty()
            && algebraWakeParks.empty() && integrationWakeParks.empty();
    }

    /// @brief Drop all derived canonical indexes under memory pressure while
    ///        advancing `version` monotonically and marking the raw image dirty.
    ///
    /// @details External caches (`admission_memory`, `integration_processor`,
    /// `or_implication_processor`, `watch_processor`, `rejected_source_memory`,
    /// `statement_memory`, and `equivalence_processor`) key validity on
    /// `canonicalUses.version` equality. Resetting `version` to `0` as `clear()`
    /// does would allow an old cache entry from before a trim to match again
    /// after later rebuilds. Advancing `version` to `prevVersion + 1` ensures
    /// every stale stamp misses, and setting `dirty = DirtyState::Restructured`
    /// prevents a subsequent raw dump from skipping over an untrimmed image.
    /// @return Nothing.
    /// @invariant `canClear()` holds and `version < INT32_MAX` (asserted).
    /// @see canClear, clear, hasRawChanges.
    void clearPreservingVersion() {
        assert(canClear()
            && "CanonicalUseIndexes::clearPreservingVersion: deferred wakes are pending");
        const int32_t prevVersion = version;
        assert(prevVersion < std::numeric_limits<int32_t>::max()
            && "CanonicalUseIndexes::clearPreservingVersion: version overflow");
        clear();
        version = prevVersion + 1;
        dirty = DirtyState::Restructured;
    }

    /// @brief Report cache mutations that require a new raw arena image.
    /// @details Canonical source state has its independent logical dirty flag.
    /// @return True when any derived canonical record has changed.
    bool hasRawChanges() const {
        if (dirty != DirtyState::Clean) return true;
        bool changed = false;
        const auto check = [&](const char*, const auto& index) {
            if (!changed && index.hasRawChanges()) changed = true;
        };
        forEachUseIndex(check);
        if (!changed) forEachTemplateIndex(check);
        return changed;
    }

    /// @brief Acknowledge all canonical caches after a successful raw snapshot.
    /// @details This leaves logical proof data and canonical deload eligibility unchanged.
    /// @return Nothing.
    void markRawClean() {
        dirty = DirtyState::Clean;
        forEachUseIndex([](const char*, CanonicalUseIndex& index) { index.markRawClean(); });
        forEachTemplateIndex([](const char*, CanonicalTemplateIndex& index) { index.markRawClean(); });
    }

    /// @brief Include every derived canonical index in arena compaction sizing.
    /// @details Canonical class and receipt storage is counted by its owning maps.
    /// @return Total live bytes in these derived indexes.
    int64_t liveBytes() const {
        int64_t total = 0;
        forEachUseIndex([&](const char* name, const CanonicalUseIndex& index) {
            total += peak_snapshot::measure(name, index, [&] { return index.liveBytes(); });
        });
        total += peak_snapshot::measure("pendingCarriers", pendingCarriers, [&] { return pendingCarriers.liveBytes(); })
            + peak_snapshot::measure("pendingIdentity", pendingIdentity, [&] { if (peak_snapshot::active()) pendingIdentity.liveBytes(); return pendingIdentity.count(); }) * (sizeof(int64_t) + sizeof(int64_t))
            + peak_snapshot::measure("memberVersions", memberVersions, [&] { if (peak_snapshot::active()) memberVersions.liveBytes(); return memberVersions.count(); }) * 12
            + peak_snapshot::measure("wakeKinds", wakeKinds, [&] { if (peak_snapshot::active()) wakeKinds.liveBytes(); return wakeKinds.count(); }) * 12
            + peak_snapshot::measure("algebraWakeParks", algebraWakeParks, [&] { return algebraWakeParks.liveBytes(); })
            + peak_snapshot::measure("integrationWakeParks", integrationWakeParks, [&] { return integrationWakeParks.liveBytes(); })
            + peak_snapshot::measure("ancestorProjections", ancestorProjections, [&] { if (peak_snapshot::active()) ancestorProjections.liveBytes(); return ancestorProjections.count(); })
                * static_cast<int64_t>(sizeof(AncestorProjectionKey) + sizeof(AncestorProjectionMemo));
        forEachTemplateIndex([&](const char* name, const CanonicalTemplateIndex& index) {
            total += peak_snapshot::measure(name, index, [&] { return index.liveBytes(); });
        });
        return total;
    }

private:
    /// @brief Shared const/mutable implementation enumerating all twelve dependency indexes.
    /// @details Visits each `CanonicalUseIndex` member with its string field name for
    /// uniform lifecycle traversal and `peak_snapshot::measure` instrumentation.
    /// @tparam Self `CanonicalUseIndexes` or `const CanonicalUseIndexes`.
    /// @tparam Fn Visitor callable receiving `(const char* name, index&)`.
    /// @param self Target indexes bundle.
    /// @param fn Synchronous visitor callback.
    /// @return Nothing.
    template<class Self, class Fn>
    static void forEachUseIndexImpl(Self& self, Fn&& fn) {
        fn("statements", self.statements); fn("receipts", self.receipts); fn("goals", self.goals);
        fn("algebraDemands", self.algebraDemands); fn("integrationDemands", self.integrationDemands);
        fn("algebraSources", self.algebraSources); fn("integrationSources", self.integrationSources);
        fn("ordis2Sources", self.ordis2Sources); fn("ordis2Demands", self.ordis2Demands);
        fn("processedOr", self.processedOr); fn("compacts", self.compacts); fn("watches", self.watches);
    }

    /// @brief Shared const/mutable implementation enumerating all twelve template comparison indexes.
    /// @details Visits each `CanonicalTemplateIndex` member with its string field name in
    /// declaration order without adding runtime storage.
    /// @tparam Self `CanonicalUseIndexes` or `const CanonicalUseIndexes`.
    /// @tparam Fn Visitor callable receiving `(const char* name, index&)`.
    /// @param self Target indexes bundle.
    /// @param fn Synchronous visitor callback.
    /// @return Nothing.
    template<class Self, class Fn>
    static void forEachTemplateIndexImpl(Self& self, Fn&& fn) {
        fn("algebraMatches", self.algebraMatches); fn("integrationMatches", self.integrationMatches);
        fn("integrationSetMatches", self.integrationSetMatches); fn("integrationDoubleMatches", self.integrationDoubleMatches);
        fn("algebraParkMatches", self.algebraParkMatches); fn("integrationParkMatches", self.integrationParkMatches);
        fn("ordis2ParkMatches", self.ordis2ParkMatches); fn("ordis2Matches", self.ordis2Matches);
        fn("preparedMatches", self.preparedMatches); fn("preparedMarkerMatches", self.preparedMarkerMatches);
        fn("statementMatches", self.statementMatches); fn("subproofParkMatches", self.subproofParkMatches);
    }
};
}
