/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "../mail_log.hpp"
#include "../inference/join_firing.hpp"
#include "shared_fact_store.hpp"

#include <cstdint>

namespace gl {

    class Canonicalizer;

    /// @brief Phase 1 of a block below the incubator's anchor block in a
    ///        batch with shared anchor facts: decide which anchor facts the
    ///        block needs and deliver exactly those into its mail inbox.
    ///
    /// @details
    /// The anchor's facts are not mailed (`SharedFactStore`). A block needs
    /// a fact as a row of its own in three cases, and takes it in only then:
    /// 1. the fact is the negation of a statement the block knows (the
    ///    block's contradiction is read from two rows of its registry);
    /// 2. the fact is one of the block's goals;
    /// 3. a rule the block reads has a complete binding that holds the fact
    ///    and, for a rule that is not the block's own, one of the block's
    ///    local rows (the join's novelty conditions fire no other binding in
    ///    a block: a binding of anchor facts alone is the anchor's firing).
    /// A taken fact arrives like a mailed statement: its detached blob is
    /// decoded into the block's inbox (`MailLog::readBlobInto`) and the
    /// ordinary absorb registers it, canonical under the block's classes,
    /// with its history. Phase 2 then joins the block's own rows as before.
    ///
    /// The search for case 3 is a join over the block's rows chained with the
    /// store's rows, in the shared name space (`joinDescend` over a chain).
    /// A block whose classes rewrite a name reads every fact that names it in
    /// canonical form (a third table of rewritten rows) and none in its
    /// stated form, as its registry would hold it.
    ///
    /// Reads the block and the frozen store, writes the block's inbox and its
    /// `sharedFactsSeen`; scratch rides the worker's gen-scratch arena and is
    /// reclaimed at the end of the call.
    class SharedFactIntake {
    public:
        /// @brief Bind the intake to the batch's parameters, canonicalizer
        ///        and mail log.
        ///
        /// @param parameters    The prover parameters (the iteration cap of
        ///                      the rows).
        /// @param canonicalizer The door's representative rule, read for the
        ///                      block's classes.
        /// @param mailLog       The batch's mail log, which holds the facts'
        ///                      blobs.
        SharedFactIntake(const ProverParameters& parameters, const Canonicalizer& canonicalizer,
                         MailLog& mailLog);

        /// @brief Deliver the anchor facts one block needs into its inbox.
        ///
        /// @details
        /// Called in phase 1 after the mail pull and before the absorb, under
        /// the block's worker claim. Marks the facts of the three cases,
        /// leaves out every fact the block already knows (by its text, or by
        /// its canonical row among the block's rows) and decodes the blob of
        /// each remaining one into `body.mailIn`. Sets
        /// `body.sharedFactsSeen` to the store's fact count.
        ///
        /// A block that is as its last intake saw it (@p unchanged: its last
        /// burst changed nothing and it pulled no mail) has no binding left
        /// to find among what that intake read; only the facts and the store
        /// rules that came since are read (`newFactsOnly`), and the whole
        /// search runs only when one of them can join the block's rows.
        ///
        /// @param body      The block (`readsSharedFacts`, asserted).
        /// @param coreId    The worker's scratch slot.
        /// @param unchanged Whether the block is as its last intake saw it.
        /// @return How many facts were delivered.
        /// @invariant The store is not written during the call (parallel
        ///            phase); only this block's inbox is.
        /// @see SharedFactStore, joinDescend.
        int32_t run(Memory& body, unsigned coreId, bool unchanged = false);

    private:
        /// @brief The intake of a block that is as its last intake saw it:
        ///        read only the newer facts and the newer store rules.
        ///
        /// @details
        /// Every binding among the block's rows, the older facts and the
        /// older rules was found by the last intake, so a new delivery needs
        /// a newer fact or a newer rule. The call answers false, and the
        /// caller runs the whole search, when
        /// - the block's classes rewrite a name (it reads facts in canonical
        ///   form),
        /// - a newer store rule has two or more premises, or one premise on a
        ///   predicate of a local row of the block, or
        /// - a newer fact is a flat atom on a predicate, with its negation,
        ///   of a premise of a rule the block reads that can bind it together
        ///   with a row of the block: a rule of two or more premises, or a
        ///   local rule.
        /// Otherwise a newer fact matters only as the negation of something
        /// the block names or as one of its goals: those are delivered, each
        /// unless the block knows it at `main`.
        ///
        /// @param body         The block.
        /// @param coreId       The worker's scratch slot.
        /// @param factsBefore  The store's fact count at the last intake.
        /// @param rulesBefore  The theorem store's rule count at the last
        ///                     intake.
        /// @param delivered    Receives how many facts were delivered.
        /// @return True when the newer facts were handled; false when the
        ///         whole search has to run (nothing was delivered).
        /// @invariant Reads the block and the frozen stores; writes the
        ///            block's inbox only.
        /// @see run.
        bool newFactsOnly(Memory& body, unsigned coreId, int32_t factsBefore, int32_t rulesBefore,
                          int32_t& delivered);

        const ProverParameters& parameters;
        const Canonicalizer& canonicalizer;
        MailLog& mailLog;
    };

} // namespace gl
