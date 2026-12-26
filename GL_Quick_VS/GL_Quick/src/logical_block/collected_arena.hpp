/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "collected_record.hpp"
namespace gl {
namespace tests { struct DisintegrationProcessorFixture; struct RuntimeSupportFixture; }
class CaseProcessor;
class DisintegrationProcessor;
class Prover;

        /// @brief Transient append-only backing for `disintegrateExpr2`'s
        ///        `collected` keyed accumulator, off the malloc heap.
        ///
        /// @details
        /// Replaces the former
        /// `std::map<std::string, std::pair<std::set<ExpressionWithValidity>,
        /// std::set<std::string>>>` with a flat `PagedVector<CollectedRec>` on a
        /// per-slot `genScratchArenas` arena (released per task) — no
        /// `std::map`/`std::set` node heap, no per-element `std::string`. Records
        /// are appended raw, without dedup or sort. Duplicate records are not
        /// observable: the publish pass hands the records to the channels of
        /// `DisintProducts` (`DisintPairChannel`), which drop duplicates and
        /// are read in sorted order. The order of the keys is observable:
        /// `forEachKey` visits the keys in first-seen order, and
        /// `disintegrateExpr2` seeds its selected statements from the discovery
        /// collection in that order, which fixes the cascade order and through
        /// it the permanent witness numbers. A change of the discovery walk
        /// must therefore keep the keys' first-seen order. Strings are copied
        /// into the arena once on insert (@ref dup); the spans stay valid for the whole
        /// `disintegrateExpr2` call (the scratch arena never compacts mid-use).
        /// Each key's records are also chained in insertion order (`keyRecs`,
        /// `nextOfKey`), so a lookup by key walks only that key's records and
        /// the distinct-key walk is linear in the record count.
        ///
        /// @invariant Lives within a single `disintegrateExpr2` call; every span
        ///            it returns points into the `arena` it was constructed on.
        class CollectedArena {
private:
friend class CaseProcessor;
friend class DisintegrationProcessor;
friend class Prover;
friend struct tests::DisintegrationProcessorFixture;
friend struct tests::RuntimeSupportFixture;

            LbArena* arena;
            DirtyState dirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> strings;   ///< byte interner (page tier)
            PagedVector<CollectedRec> recs;       ///< id records (page tier)
            TypedColdSet<int32_t> orSourceKeyIds;
            TypedColdSet<int32_t> unconditionalOrdisKeyIds;
            /// Per key id: its first and last record index, packed
            /// (`packInt32Pair(first, last)`).
            TypedColdMap<int32_t, int64_t> keyRecs;
            /// Per record: the index of the next record of the same key, or -1.
            PagedVector<int32_t> nextOfKey;

            /// @brief Append one record and link it at the end of its key's
            ///        chain.
            ///
            /// @details Every record enters through here, so each key's chain
            /// lists exactly that key's records in ascending record index:
            /// a per-key walk visits the same records in the same order as a
            /// scan of all records filtered by key.
            /// @param rec The record (ids already minted by the caller).
            /// @return Nothing.
            /// @invariant `nextOfKey.size() == recs.size()` (asserted).
            void appendRec(const CollectedRec& rec) {
                const int32_t r = recs.size();
                assert(nextOfKey.size() == r && "CollectedArena::appendRec: one chain link per record");
                recs.push_back(rec);
                nextOfKey.push_back(-1);
                const int64_t* span = keyRecs.find(rec.keyId);
                if (span == nullptr) {
                    keyRecs.upsert(rec.keyId, packInt32Pair(r, r));
                    return;
                }
                const int32_t first = static_cast<int32_t>(static_cast<uint64_t>(*span) >> 32);
                const int32_t last = static_cast<int32_t>(static_cast<uint32_t>(*span));
                nextOfKey.setAt(last, r);
                keyRecs.upsert(rec.keyId, packInt32Pair(first, r));
            }

            /// @brief The first record index of a key id, or -1.
            ///
            /// @details The head of the key's chain in `keyRecs`; the id 0 that
            /// `strings.lookup` returns for a never-minted key has no records.
            /// @param keyId A key id of `strings` (0 for an absent key).
            /// @return The index of the key's first record, or -1 without one.
            int32_t firstRecOf(int32_t keyId) const {
                if (keyId == 0) return -1;
                const int64_t* span = keyRecs.find(keyId);
                return span == nullptr ? -1 : static_cast<int32_t>(static_cast<uint64_t>(*span) >> 32);
            }

public:

            /// @brief Bind to the per-slot scratch arena. The interner and the
            ///        records both ride its PAGE tier (ColdHashSet / PagedVector);
            ///        nothing uses the byte-bump tier, so there is no interference.
            /// @param a The arena; outlives this accumulator.
            explicit CollectedArena(LbArena* a)
                : arena(a), strings(a, &dirty), recs(a, &dirty),
                  orSourceKeyIds(a, &dirty), unconditionalOrdisKeyIds(a, &dirty),
                  keyRecs(a, &dirty), nextOfKey(a, &dirty) {}
            CollectedArena(const CollectedArena&) = delete;
            CollectedArena& operator=(const CollectedArena&) = delete;

            /// @brief Append an implication under @p key.
            /// @param key Statement key. @param original Implication expression.
            /// @param validity Implication validity name.
            void insertImpl(const StrSpan& key, const StrSpan& original,
                            const StrSpan& validity) {
                appendRec(CollectedRec{ strings.mint(key), strings.mint(original),
                                        strings.mint(validity), 0 });
            }
            /// @brief Intern @p s into the collection's string table and return its id.
            /// @details Allows replay callers that reuse the same template-local text across
            ///          multiple records to mint once and pass the resulting id to `*ById`.
            /// @param s String bytes to intern.
            /// @return Non-zero interned identifier valid for this `CollectedArena`.
            /// @see insertChildById, ensureKeyById, insertOrIntentById.
            int32_t mintString(const StrSpan& s) {
                return strings.mint(s);
            }
            /// @brief Append a child statement using pre-interned string identifiers.
            /// @details Identical semantics to `insertChild` without repeating hash lookups.
            /// @param keyId   Interned statement key identifier (> 0).
            /// @param childId Interned child statement identifier (> 0).
            /// @return Nothing.
            /// @see insertChild, mintString.
            void insertChildById(int32_t keyId, int32_t childId) {
                assert(keyId > 0 && keyId <= strings.count()
                    && childId > 0 && childId <= strings.count()
                    && "CollectedArena::insertChildById: identifiers must be minted");
                appendRec(CollectedRec{ keyId, childId, 0, 1 });
            }
            /// @brief Record that @p keyId exists using a pre-interned string identifier.
            /// @details Identical semantics to `ensureKey` without repeating hash lookups.
            /// @param keyId Interned statement key identifier (> 0).
            /// @return Nothing.
            /// @see ensureKey, mintString.
            void ensureKeyById(int32_t keyId) {
                assert(keyId > 0 && keyId <= strings.count()
                    && "CollectedArena::ensureKeyById: identifier must be minted");
                appendRec(CollectedRec{ keyId, 0, 0, 2 });
            }
            /// @brief Append an OR intent using pre-interned string identifiers.
            /// @details Identical semantics to `insertOrIntent` without repeating hash lookups.
            /// @param keyId           Interned current statement identifier (> 0).
            /// @param signatureId     Interned OR signature identifier (> 0).
            /// @param parentWitnessId Interned parent witness identifier, or `0` when absent.
            /// @return Nothing.
            /// @see insertOrIntent, mintString.
            void insertOrIntentById(int32_t keyId, int32_t signatureId, int32_t parentWitnessId) {
                assert(keyId > 0 && keyId <= strings.count()
                    && signatureId > 0 && signatureId <= strings.count()
                    && parentWitnessId >= 0 && parentWitnessId <= strings.count()
                    && "CollectedArena::insertOrIntentById: invalid identifiers");
                appendRec(CollectedRec{ keyId, signatureId, parentWitnessId, 3 });
            }
            /// @brief Append a child statement under @p key.
            /// @param key Statement key. @param child Child statement bytes.
            void insertChild(const StrSpan& key, const StrSpan& child) {
                appendRec(CollectedRec{ strings.mint(key), strings.mint(child), 0, 1 });
            }
            /// @brief Record that @p key exists even with no impls/children.
            /// @param key Statement key (the `collected[K];` ensure-exists).
            void ensureKey(const StrSpan& key) {
                appendRec(CollectedRec{ strings.mint(key), 0, 0, 2 });
            }

            /// @brief Whether `ensureKey` recorded a key.
            ///
            /// @details Walks the key's own chain for an ensure record, in place
            /// of a scan of every record.
            /// @param key Statement key bytes.
            /// @return True exactly when an ensure record of @p key exists.
            bool isEnsured(const StrSpan& key) const {
                for (int32_t r = firstRecOf(strings.lookup(key)); r >= 0; r = nextOfKey[r])
                    if (recs[r].kind == 2) return true;
                return false;
            }

            /// @brief Append the scratch intent of an OR met before its
            ///        enclosing existence passed admission (record kind 3).
            ///
            /// @details The ids are minted in the order key, signature, parent
            /// witness (the parent only when present).
            /// @param key The current statement.
            /// @param signature The OR's signature.
            /// @param parentWitness The enclosing witness, or an empty span.
            /// @return Nothing.
            void insertOrIntent(const StrSpan& key, const StrSpan& signature,
                                const StrSpan& parentWitness) {
                appendRec(CollectedRec{ strings.mint(key), strings.mint(signature),
                                        parentWitness.empty() ? 0 : strings.mint(parentWitness), 3 });
            }

            /// @brief Mark a collected positive OR for final source admission.
            /// @details Intent follows the key through the existing admission
            /// closure; collecting it alone does not create a live source.
            /// @param key Ground OR expression in the collection's key space.
            /// @return Void.
            void markOrSource(StrSpan key) {
                ensureKey(key);
                orSourceKeyIds.mint(strings.lookup(key));
            }

            /// @brief Test whether an admitted collection key has OR intent.
            /// @details Missing and ordinary statement keys are defined misses.
            /// @param key Exact collected expression bytes.
            /// @return True exactly when the key was marked as an OR source.
            bool isOrSource(StrSpan key) const {
                return orSourceKeyIds.contains(strings.lookup(key));
            }

            /// @brief Mark a collected OR as reached by unfolding a conjecture
            ///        premise.
            /// @details The publication walk marks an OR it consumes with the
            /// conjecture-premise permission; the deposit door stages each
            /// marked OR published at main for the unconditional-ordis mail
            /// flag, so every descendant with proof work opens its case split
            /// (D-528).
            /// The key must already be collected (`markOrSource` precedes this
            /// call in the same walk).
            /// @param key Ground OR expression in the collection's key space.
            /// @return Void.
            void markUnconditionalOrdis(StrSpan key) {
                const int32_t id = strings.lookup(key);
                assert(id != 0
                    && "markUnconditionalOrdis: the OR is collected before it is marked");
                unconditionalOrdisKeyIds.mint(id);
            }

            /// @brief Test whether a collection key was reached by unfolding a
            ///        conjecture premise.
            /// @details Missing and unmarked keys are defined misses.
            /// @param key Exact collected expression bytes.
            /// @return True exactly when `markUnconditionalOrdis` marked the key.
            bool isUnconditionalOrdis(StrSpan key) const {
                return unconditionalOrdisKeyIds.contains(strings.lookup(key));
            }
            /// @brief Invoke @p fn(original, validity) for each impl under @p key.
            /// @param key Statement key. @param fn Callback `(StrSpan, StrSpan)`.
            template <typename Fn> void forImpls(const StrSpan& key, Fn fn) const {
                const int32_t n = recs.size();
                for (int32_t i = firstRecOf(strings.lookup(key)); i >= 0 && i < n; i = nextOfKey[i]) {
                    const CollectedRec& r = recs[i];
                    if (r.kind == 0) fn(strings.decode(r.aId), strings.decode(r.bId));
                }
            }
            /// @brief Invoke @p fn(child) for each child under @p key.
            /// @param key Statement key. @param fn Callback `(StrSpan)`.
            template <typename Fn> void forChildren(const StrSpan& key, Fn fn) const {
                const int32_t n = recs.size();
                for (int32_t i = firstRecOf(strings.lookup(key)); i >= 0 && i < n; i = nextOfKey[i]) {
                    const CollectedRec& r = recs[i];
                    if (r.kind == 1) fn(strings.decode(r.aId));
                }
            }
            /// @brief Invoke @p fn(signature, parentWitness) for each OR intent under @p key.
            /// @details Walks @p key's insertion-order chain for kind-3 records, passing an
            ///          empty `StrSpan` when `bId == 0`.
            /// @param key Statement key bytes.
            /// @param fn  Callback `(StrSpan, StrSpan)`.
            /// @return Nothing.
            /// @see insertOrIntent, insertOrIntentById.
            template <typename Fn> void forOrIntents(const StrSpan& key, Fn fn) const {
                const int32_t n = recs.size();
                for (int32_t i = firstRecOf(strings.lookup(key)); i >= 0 && i < n; i = nextOfKey[i]) {
                    const CollectedRec& r = recs[i];
                    if (r.kind == 3) {
                        fn(strings.decode(r.aId),
                           r.bId != 0 ? strings.decode(r.bId) : StrSpan());
                    }
                }
            }
            /// @brief Invoke @p fn(key) once per DISTINCT key (any kind).
            /// @param fn Callback `(StrSpan)`; keys arrive in first-seen order.
            template <typename Fn> void forEachKey(Fn fn) const {
                const int32_t n = recs.size();
                for (int32_t i = 0; i < n; ++i)
                    if (firstRecOf(recs[i].keyId) == i) fn(strings.decode(recs[i].keyId));
            }
        };
}
