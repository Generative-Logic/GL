/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "proof_reconstructor.hpp"
#include "../memory_infra/lb_deload.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../infra/join_mode.hpp"
namespace gl {

/// @brief Bind the proof reconstructor operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param simpleMapStore Borrowed SimpleMapStore interface or state; must outlive this component.
/// @param exportTheoremUsage Borrowed TheoremUsageGraph interface or state; must outlive this component.
/// @param exportCurrentChapterTheorem Borrowed std::string interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
ProofReconstructor::ProofReconstructor(SimpleMapStore& simpleMapStore, TheoremUsageGraph& exportTheoremUsage, std::string& exportCurrentChapterTheorem) : simpleMapStore(simpleMapStore), exportTheoremUsage(exportTheoremUsage), exportCurrentChapterTheorem(exportCurrentChapterTheorem) {}

/// @brief Probe whether a `__contradiction__` twin LB holds a record for
///        the walk's conclusion before the walk switches into it.
///
/// @details
/// Read-only reload (D-158), the conclusion lifted within the twin,
/// non-minting key probe, non-empty run. A twin that primed but never
/// converged holds no record and is not entered.
///
/// @param contraLB The `__contradiction__` twin candidate.
/// @param proved   The walk's conclusion.
/// @return true if the twin holds at least one origin record for
///         `proved`, lifted within the twin; false otherwise.
/// @invariant Non-minting (I-91).
/// @see walkBlock — the only caller.
bool ProofReconstructor::contradictionLbHoldsRecord(Memory& contraLB,
    const ExpressionWithValidity& proved) {
    contraLB.ensureLoadedForRead(lbdeload::kDeloadDirectory);
    const ExpressionWithValidity lifted = liftToShallowestOriginAncestor(contraLB, proved);
    int64_t pk = 0;
    if (!lookupOriginKey(contraLB.originInterner, lifted.original,
                         lifted.validityName, pk)) {
        return false;
    }
    const int32_t oid = contraLB.exprOriginMap.lookup(pk);
    return oid != 0 && contraLB.exprOriginMap.runLen(oid) > 0;
}

/// @brief Read every statement one chapter walk can reach in one block and
///        settle them bottom-up.
///
/// @details
/// Discovery starts at @p conclusion and reads each reached statement's
/// recorded lines in the order they were recorded: a `hypothesis` line is part of no proof and is skipped, a `theorem` line
/// is skipped when its theorem's chapter already reaches the chapter being
/// built (D-276), and a `broadcast` or `externally provided theorem` line
/// justifies without a row. Of the conclusion only the lines recorded
/// before the first line that cites the chapter's theorem are read: that
/// line and the ones after it were recorded after the proof
/// (D-715). Every other line's dependencies become
/// statements of the walk: at their own scope where `citesAtOwnScope`
/// says so (every dependency of a `zoom in`, `induction scope` or
/// `int scope` line, and the refuted scope's citation of a scope-carrying
/// contradiction line); otherwise at the shallowest origin-bearing scope
/// (I-39), or, in the deeper-scope walk, at each origin-bearing scope
/// shallowest first (`originScopeAlternatives`).
///
/// Then the statements settle in phases, and within a phase in rounds.
/// Phase k admits the first k + 1 lines of every statement. In a phase, a
/// statement not yet settled settles in the first round in which one of
/// its admitted lines has every dependency settled in an earlier round,
/// with the first such line; the `_integration_goal` markers settle in
/// round 0. In a batch that runs the join engine so does a cited
/// `(=[x,x])`, with or without records: it holds by reflexivity, where the
/// join bound both sides of an equality premise to one name or a
/// `!(=[x,x])` met its witness (D-864,
/// D-866); its recorded lines, if any, are not read.
/// A chapter goal never settles. So the chapter follows every
/// statement's first recorded derivation wherever those close, and a later
/// one only where every earlier one fails; every settled statement is
/// justified by a line citing only statements settled before it, so the
/// chosen lines form an acyclic derivation, found without search.
///
/// A reached statement without records in this block has no lines and
/// never settles, so no line citing it is chosen: a line may cite a
/// statement whose history another block holds, such as a rule the block
/// inherited from an ancestor block and composed with its own
/// (`implication composition`). The conclusion without records is
/// `walkBlock`'s to resolve; a degraded chapter that reaches a statement
/// without records asserts (`emitDegraded`).
///
/// @param mb           The block whose history is read.
/// @param conclusion   The walk's conclusion, already at the scope it is
///                     read at.
/// @param deeperScopes Whether dependencies may be cited at deeper
///                     origin-bearing scopes.
/// @param settle       Receives the statements; empty on entry.
/// @return No value.
/// @invariant A settled statement other than a marker settled with one of
///            its own recorded lines in this block.
/// @see emitSettled, emitDegraded, walkBlock.
void ProofReconstructor::settleChapter(Memory& mb, const ExpressionWithValidity& conclusion,
                                       bool deeperScopes, ChapterSettle& settle) {
    assert(settle.statements.empty() && "settleChapter: the settle starts empty");
    // Post-prove READ reload (D-158): the walk reads this LB's origin history
    // through its cold string tables; a pressure-drained LB — discharged ones
    // included — comes back here. Defined no-op when resident. This is the
    // sanctioned export-side entry of the reload touch-point list.
    mb.ensureLoadedForRead(lbdeload::kDeloadDirectory);

    const auto intern = [&](const ExpressionWithValidity& key) -> int32_t {
        const auto inserted = settle.ids.emplace(key,
            static_cast<int32_t>(settle.statements.size()));
        if (inserted.second) {
            WalkStatement statement;
            statement.key = key;
            settle.statements.push_back(std::move(statement));
        }
        return inserted.first->second;
    };
    // Cross-chapter admissibility (D-276): a `theorem` line cites its
    // statement as a proven theorem U, a foundation inside this chapter, so
    // nothing inside the chapter sees a cycle routed through U's own chapter.
    // The line is admissible only if U does not already reach the chapter's
    // theorem T in the committed usage graph (U == T included). An empty
    // exportCurrentChapterTheorem disables the check (findEnds and direct
    // unit-test callers).
    std::set<std::string> reaching;
    bool reachingRead = false;
    // A theorem published after the chapter's theorem was no rule when the
    // prover proved it: a line citing one is a later re-derivation, and a
    // chapter cites only theorems published before its own
    // (D-769). Without a publication
    // position for the chapter's theorem (a debug probe, a direct caller, a
    // unit test without an order) the reachability check stands alone.
    const auto admissible = [&](const std::string& theorem) {
        if (exportCurrentChapterTheorem.empty()) return true;
        if (!reachingRead) {
            reaching = exportTheoremUsage.theoremsReaching(exportCurrentChapterTheorem);
            reachingRead = true;
        }
        if (reaching.count(theorem) != 0) return false;
        if (!exportTheoremUsage.hasPublication(exportCurrentChapterTheorem)) return true;
        return exportTheoremUsage.publishedBefore(theorem, exportCurrentChapterTheorem);
    };

    // The conclusion's own lines end where its theorem comes back
    // (D-715). A proved theorem returns to its block as a
    // rule and derives the conclusion once more: that line cites the chapter's
    // theorem, and it and every line after it were recorded after the proof.
    // Such a line may rest on theorems proved later, which may rest on this
    // one, so the conclusion's discovery stops at the first of them. A
    // conclusion left without a line does not settle, and `walkBlock` takes
    // the reductio of its contradiction block (D-51). With no chapter theorem
    // and no chapter goal (findEnds, direct callers) every line is read.
    const auto citesChapterTheorem = [&](const std::vector<ExpressionWithValidity>& dependencies) {
        for (const ExpressionWithValidity& dependency : dependencies) {
            if (g_chapterGoals.count(dependency) != 0) return true;
            if (!exportCurrentChapterTheorem.empty()
                && dependency.original == exportCurrentChapterTheorem) return true;
        }
        return false;
    };

    intern(conclusion);
    // Discovery, breadth first: the vector grows while it is read.
    for (std::size_t i = 0; i < settle.statements.size(); ++i) {
        const ExpressionWithValidity key = settle.statements[i].key;
        // TRIPWIRE: sentinel validity used by disintegrateExprHypothetically.
        // Hypothetical disintegration products are throw-away structural
        // probes whose origin writes are suppressed; one never reaches a
        // chapter walk.
        if (ScopeSyntax::namesHypotheticalSentinel(StrSpan(key.validityName))) {
            std::cerr << "[buildStack] TRIPWIRE: hypothetical-disintegration sentinel "
                      << "reached buildStack: " << key.original
                      << " (v=" << key.validityName << ")\n";
            assert(false && "buildStack: hypothetical disintegration sentinel leaked into proof graph");
        }
        settle.statements[i].goal = g_chapterGoals.count(key) != 0;
        // In a join batch a cited `(=[x,x])` holds by reflexivity whatever its
        // records say: no block states it (D-864), but a
        // line of it may exist (a disintegration's product, a fired head the
        // door then refused), and such a line cites what the citing statement
        // rests on.
        if (i != 0 && gl::join_mode::enabled() && isReflexiveEquality(StrSpan(key.original))) {
            settle.statements[i].marker = true;
            continue;
        }
        int64_t pk = 0;
        int32_t oid = 0;
        if (lookupOriginKey(mb.originInterner, key.original, key.validityName, pk)) {
            oid = mb.exprOriginMap.lookup(pk);
        }
        if (oid == 0 || mb.exprOriginMap.runLen(oid) == 0) {
            // No derivation in this block's history: an `_integration_goal`
            // marker is justified without a row; any other statement has no
            // lines and never settles.
            settle.statements[i].marker =
                key.original.find("_integration_goal") != std::string::npos;
            continue;
        }
        std::vector<std::pair<std::string, std::vector<ExpressionWithValidity>>> origins;
        {
            const std::vector<IdOrigin> idOrigins = mb.exprOriginMap.recordsAt(oid);
            origins.reserve(idOrigins.size());
            for (const IdOrigin& o : idOrigins) {
                origins.push_back(decodeOrigin(o, mb.originInterner));
            }
        }
        std::vector<WalkLine> lines;
        for (std::size_t idx = 0; idx < origins.size(); ++idx) {
            const std::string& tag = origins[idx].first;
            // `hypothesis` provenance steers proof direction but is part of
            // no proof.
            if (tag == "hypothesis") continue;
            if (tag == "theorem" && !admissible(key.original)) continue;
            // The conclusion reads only the lines recorded before its own
            // theorem came back (D-715).
            if (i == 0 && citesChapterTheorem(origins[idx].second)) break;
            WalkLine line;
            line.tag = tag;
            line.record = static_cast<int32_t>(idx);
            // A theorem proved in a previous batch, or provided externally:
            // justified, no row.
            line.rowless = tag == "broadcast" || tag == "externally provided theorem";
            if (!line.rowless) {
                const std::vector<ExpressionWithValidity>& dependencies = origins[idx].second;
                for (std::size_t k = 0; k < dependencies.size(); ++k) {
                    const ExpressionWithValidity& dependency = dependencies[k];
                    std::vector<int32_t> slot;
                    if (citesAtOwnScope(tag, key, dependencies, k)) {
                        slot.push_back(intern(dependency));
                    } else if (!deeperScopes) {
                        slot.push_back(intern(liftToShallowestOriginAncestor(mb, dependency)));
                    } else {
                        for (const ExpressionWithValidity& scope : originScopeAlternatives(mb, dependency)) {
                            slot.push_back(intern(scope));
                        }
                    }
                    line.slots.push_back(std::move(slot));
                }
                // A closed subproof is written with its opening: the premise
                // elements its scope assumed, at that scope, cited or not.
                if (tag == "validity name") {
                    assert(origins[idx].second.size() == 1
                        && "settleChapter: a validity name cites the subproof's goal");
                    for (const ExpressionWithValidity& premise : subproofPremiseElements(
                            mb, origins[idx].second.front())) {
                        line.companions.push_back(intern(premise));
                    }
                }
            }
            lines.push_back(std::move(line));
        }
        settle.statements[i].lines = std::move(lines);
    }

    // Settle in rounds. `open` counts each line's slots without a settled
    // statement yet; `uses` lists, per statement, the slots it can fill.
    struct SlotUse {
        int32_t statement;
        int32_t line;
        int32_t slot;
    };
    const int32_t count = static_cast<int32_t>(settle.statements.size());
    std::vector<std::vector<SlotUse>> uses(count);
    std::vector<std::vector<int32_t>> open(count);
    std::vector<std::vector<std::vector<char>>> filled(count);
    for (int32_t s = 0; s < count; ++s) {
        const std::vector<WalkLine>& lines = settle.statements[s].lines;
        open[s].resize(lines.size());
        filled[s].resize(lines.size());
        for (std::size_t l = 0; l < lines.size(); ++l) {
            open[s][l] = static_cast<int32_t>(lines[l].slots.size());
            filled[s][l].assign(lines[l].slots.size(), 0);
            for (std::size_t k = 0; k < lines[l].slots.size(); ++k) {
                for (const int32_t alternative : lines[l].slots[k]) {
                    uses[alternative].push_back(SlotUse{ s,
                        static_cast<int32_t>(l), static_cast<int32_t>(k) });
                }
            }
        }
    }
    // A statement settles in `round` with its first line, among the first
    // `admitted`, whose slots are all filled.
    const auto settleIn = [&](int32_t s, int32_t round, std::size_t admitted) {
        WalkStatement& statement = settle.statements[s];
        if (statement.round >= 0 || statement.goal) return false;
        const std::size_t limit = std::min(admitted, statement.lines.size());
        for (std::size_t l = 0; l < limit; ++l) {
            if (open[s][l] == 0) {
                statement.round = round;
                statement.chosen = static_cast<int32_t>(l);
                return true;
            }
        }
        return false;
    };
    std::size_t phases = 1;
    for (const WalkStatement& statement : settle.statements) {
        phases = std::max(phases, statement.lines.size());
    }
    int32_t round = 0;
    std::vector<int32_t> settled;
    for (int32_t s = 0; s < count; ++s) {
        if (settle.statements[s].marker) {
            settle.statements[s].round = 0;
            settled.push_back(s);
        }
    }
    // No statement holds a settled round equal to `round` when a phase
    // starts, so the statements settling then cite only earlier rounds.
    for (std::size_t phase = 0; phase < phases; ++phase) {
        for (int32_t s = 0; s < count; ++s) {
            if (settleIn(s, round, phase + 1)) settled.push_back(s);
        }
        while (!settled.empty()) {
            ++round;
            std::vector<int32_t> completed;
            for (const int32_t a : settled) {
                for (const SlotUse& use : uses[a]) {
                    char& slotFilled = filled[use.statement][use.line][use.slot];
                    if (slotFilled != 0) continue;
                    slotFilled = 1;
                    if (--open[use.statement][use.line] == 0) completed.push_back(use.statement);
                }
            }
            settled.clear();
            for (const int32_t s : completed) {
                if (settleIn(s, round, phase + 1)) settled.push_back(s);
            }
        }
    }
}

/// @brief Write the chapter rows of a settled statement and of everything
///        its chosen line rests on.
///
/// @details
/// The statement's row cites, per slot of its chosen line, the first
/// statement settled before it; then each cited statement not yet
/// `covered` is written the same way. A marker or a rowless line writes
/// nothing.
///
/// @param settle  The settled walk.
/// @param id      Index of a settled statement.
/// @param stack   Receives the rows.
/// @param covered Statements already given a row in this chapter.
/// @return No value.
/// @invariant Every row cites only statements settled before its own.
/// @see settleChapter.
void ProofReconstructor::emitSettled(const ChapterSettle& settle, int32_t id,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    const WalkStatement& statement = settle.statements[id];
    assert(statement.round >= 0 && "emitSettled: the statement is settled");
    if (statement.marker) return;
    const WalkLine& line = statement.lines[statement.chosen];
    if (line.rowless) return;
    std::vector<int32_t> dependencies;
    dependencies.reserve(line.slots.size());
    std::vector<std::string> row;
    row.reserve(3 + line.slots.size() * 2);
    row.push_back(statement.key.original);
    row.push_back(statement.key.validityName);
    row.push_back(line.tag);
    for (const std::vector<int32_t>& slot : line.slots) {
        int32_t pick = -1;
        for (const int32_t alternative : slot) {
            const int32_t round = settle.statements[alternative].round;
            if (round >= 0 && round < statement.round) {
                pick = alternative;
                break;
            }
        }
        assert(pick >= 0 && "emitSettled: every slot of the chosen line holds an earlier statement");
        dependencies.push_back(pick);
        row.push_back(settle.statements[pick].key.original);
        row.push_back(settle.statements[pick].key.validityName);
    }
    stack.push_back(std::move(row));
    for (const int32_t dependency : dependencies) {
        if (covered.insert(settle.statements[dependency].key).second) {
            emitSettled(settle, dependency, stack, covered);
        }
    }
    for (const int32_t companion : line.companions) {
        assert(settle.statements[companion].round >= 0
            && "emitSettled: a closed subproof's premise elements are derived");
        if (covered.insert(settle.statements[companion].key).second) {
            emitSettled(settle, companion, stack, covered);
        }
    }
}

/// @brief Write the degraded chapter of a statement the history does not
///        derive.
///
/// @details
/// The statement's first recorded line is written anyway (a `broadcast` or
/// `externally provided theorem` line writes nothing), its dependencies
/// cited as the walk cites them (`citesAtOwnScope`, else lifted), and each
/// dependency not yet `covered` follows: a settled one through its
/// derivation, any other degraded in turn. The verifier flags such a
/// chapter.
///
/// The walk's conclusion is written with the first line the walk read for
/// it (`WalkStatement::lines`): its lines end at the first one citing the
/// chapter's theorem, recorded when the theorem came back as a rule
/// (D-715), and `hypothesis` lines and inadmissible `theorem` lines are no
/// lines of it. So a line from that cut on is never written, and a
/// conclusion with no line before the cut asserts.
///
/// @param mb      The block whose history is read.
/// @param settle  The walk's settle, consulted for settled statements.
/// @param key     The statement, at the scope it is read at.
/// @param stack   Receives the rows.
/// @param covered Statements already given a row in this chapter.
/// @return No value.
/// @invariant A statement without records that is not a marker asserts; so
///            does a walk's conclusion without a line before its own
///            theorem came back.
/// @see settleChapter, emitSettled, citesAtOwnScope.
void ProofReconstructor::emitDegraded(Memory& mb, const ChapterSettle& settle,
    const ExpressionWithValidity& key,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    const auto found = settle.ids.find(key);
    assert(found != settle.ids.end() && "emitDegraded: the walk read the statement");
    if (settle.statements[found->second].round >= 0) {
        emitSettled(settle, found->second, stack, covered);
        return;
    }
    int64_t pk = 0;
    const bool interned = lookupOriginKey(mb.originInterner, key.original,
                                          key.validityName, pk);
    assert(interned && "emitDegraded: the statement holds origin records");
    const int32_t oid = mb.exprOriginMap.lookup(pk);
    assert(oid != 0 && mb.exprOriginMap.runLen(oid) > 0
        && "emitDegraded: the statement holds origin records");
    // The walk's conclusion (index 0) is written with the first line the walk
    // read for it, never with a line from its own theorem's return on (D-715).
    const WalkStatement& statement = settle.statements[found->second];
    std::size_t record = 0;
    if (found->second == 0) {
        assert(!statement.lines.empty()
            && "emitDegraded: the conclusion has no line recorded before its own theorem came back (D-715)");
        record = static_cast<std::size_t>(statement.lines.front().record);
    }
    const std::vector<IdOrigin> records = mb.exprOriginMap.recordsAt(oid);
    assert(record < records.size() && "emitDegraded: the chosen line is one of the statement's records");
    const std::pair<std::string, std::vector<ExpressionWithValidity>> front =
        decodeOrigin(records[record], mb.originInterner);
    if (front.first == "broadcast" || front.first == "externally provided theorem") return;
    // `hypothesis` provenance is internal-only and never reaches a chapter.
    assert(front.first != "hypothesis"
        && "buildStack: internal-only hypothesis origin reached chapter emission");
    std::vector<ExpressionWithValidity> dependencies;
    dependencies.reserve(front.second.size());
    std::vector<std::string> row{ key.original, key.validityName, front.first };
    for (std::size_t k = 0; k < front.second.size(); ++k) {
        const ExpressionWithValidity& dependency = front.second[k];
        dependencies.push_back(citesAtOwnScope(front.first, key, front.second, k) ? dependency
            : liftToShallowestOriginAncestor(mb, dependency));
        row.push_back(dependencies.back().original);
        row.push_back(dependencies.back().validityName);
    }
    stack.push_back(std::move(row));
    for (const ExpressionWithValidity& dependency : dependencies) {
        if (covered.insert(dependency).second) {
            emitDegraded(mb, settle, dependency, stack, covered);
        }
    }
}

/// @brief One chapter walk in one block, with the switch into the
///        conclusion's own contradiction block.
///
/// @details
/// The conclusion is read at its shallowest origin-bearing scope and the
/// block's history settled (`settleChapter`). A settled conclusion is
/// written out. Otherwise, when a `__contradiction__` twin assumed the
/// conclusion's negation (the first one on the block's ancestor chain,
/// other than the block itself) and holds a record for it, the walk runs
/// in the twin instead: the reductio of the chapter's own conclusion
/// (D-51). Only the conclusion switches; a dependency is always justified
/// in the block of its walk. Without a twin, a conclusion without records
/// asserts and one without a derivation gets the degraded chapter.
///
/// @param memoryBlock  The block whose history justifies @p proved.
/// @param proved       The walk's conclusion.
/// @param deeperScopes Whether dependencies may be cited at deeper scopes.
/// @param stack        Receives the rows; empty on entry.
/// @param covered      Receives the statements given a row.
/// @return True when the rows are an acyclic derivation of the conclusion.
/// @see buildStack, buildChapterStack.
bool ProofReconstructor::walkBlock(Memory& memoryBlock, const ExpressionWithValidity& proved,
    bool deeperScopes,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    assert(!proved.original.empty() && "walkBlock: the conclusion is an expression");
    memoryBlock.ensureLoadedForRead(lbdeload::kDeloadDirectory);
    const ExpressionWithValidity conclusion = liftToShallowestOriginAncestor(memoryBlock, proved);
    ChapterSettle settle;
    settleChapter(memoryBlock, conclusion, deeperScopes, settle);
    // The conclusion's own row is the chapter's first; no row repeats it.
    covered.insert(conclusion);
    if (settle.statements[0].round >= 0) {
        emitSettled(settle, 0, stack, covered);
        return true;
    }

    // The reductio of the walk's own conclusion (D-51): the contradiction
    // block that assumed its negation holds the record — either polarity, a
    // negated head proved by a verbatim positive-seed block or a positive
    // head proved by a complement block (I-165).
    const std::string negated = conclusion.original[0] == '!'
        ? conclusion.original.substr(1)
        : "!" + conclusion.original;
    const std::string contraKey = "__contradiction__" + negated;
    Memory* twin = nullptr;
    for (Memory* anc = &memoryBlock; anc != nullptr && twin == nullptr; anc = anc->parentMemory) {
        twin = simpleMapStore.findChild(anc, contraKey);
    }
    if (twin != nullptr && twin != &memoryBlock && contradictionLbHoldsRecord(*twin, conclusion)) {
        const ExpressionWithValidity twinConclusion = liftToShallowestOriginAncestor(*twin, conclusion);
        ChapterSettle twinSettle;
        settleChapter(*twin, twinConclusion, deeperScopes, twinSettle);
        covered.insert(twinConclusion);
        if (twinSettle.statements[0].round >= 0) {
            emitSettled(twinSettle, 0, stack, covered);
            return true;
        }
        emitDegraded(*twin, twinSettle, twinConclusion, stack, covered);
        return false;
    }

    int64_t pk = 0;
    int32_t oid = 0;
    if (lookupOriginKey(memoryBlock.originInterner, conclusion.original,
                        conclusion.validityName, pk)) {
        oid = memoryBlock.exprOriginMap.lookup(pk);
    }
    if (oid == 0 || memoryBlock.exprOriginMap.runLen(oid) == 0) {
        std::cerr << "[buildStack] no origin for: " << conclusion.original
                  << " | validity=" << conclusion.validityName
                  << " | exprKey=" << memoryBlock.exprKey() << "\n";
        std::cerr << "[buildStack] theorem: " << exportCurrentChapterTheorem << "\n";
        std::cerr << "[buildStack] LB chain:";
        for (const Memory* p = &memoryBlock; p != nullptr; p = p->parentMemory) {
            std::cerr << " <- " << p->exprKey();
        }
        std::cerr << "\n";
        assert(false && "buildStack: no origin found");
    }
    emitDegraded(memoryBlock, settle, conclusion, stack, covered);
    return false;
}

/// @brief Emit one chapter's rows for `proved` from this block's history,
///        each dependency at its shallowest origin-bearing scope.
///
/// @details
/// The shallowest-scope walk of `walkBlock`: the block's statements are
/// settled bottom-up and the conclusion written out along the chosen lines,
/// with the switch into the conclusion's own contradiction block and the
/// degraded chapter when nothing derives it.
///
/// @param memoryBlock The LB whose origin records justify `proved`.
/// @param proved      The expression / validity to justify; read at its
///                    shallowest origin-bearing scope.
/// @param stack       Receives the chapter rows.
/// @param covered     Receives the statements given a row, so each
///                    `(expression, scope)` appears once.
/// @return True when an acyclic derivation was emitted; false for the
///         degraded chapter.
/// @see walkBlock, buildChapterStack.
bool ProofReconstructor::buildStack(Memory& memoryBlock,
    const ExpressionWithValidity& proved,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    return walkBlock(memoryBlock, proved, /*deeperScopes=*/false, stack, covered);
}


/// @brief Order expressions by descending proof-stack size.
/// @details Sorts index/value pairs and projects the original expressions in that order; mismatched lengths retain the existing invalid-argument failure.
/// @param expressions Expressions to order.
/// @param values Corresponding proof-stack sizes.
/// @return Expressions in descending size order.
std::vector<ExpressionWithValidity> ProofReconstructor::sortByValuesDesc(const std::vector<ExpressionWithValidity>& expressions,
    const std::vector<int>& values) {

    if (expressions.size() != values.size()) {
        throw std::invalid_argument("expressions and values must have the same size");
    }

    // Create pairs of (Value, OriginalIndex)
    std::vector<std::pair<int, std::size_t>> pairs;
    pairs.reserve(expressions.size());
    for (std::size_t i = 0; i < expressions.size(); ++i) {
        pairs.push_back(std::make_pair(values[i], i));
    }

    // Sort descending by value
    std::sort(pairs.begin(), pairs.end(),
        [](const std::pair<int, std::size_t>& a, const std::pair<int, std::size_t>& b) {
            return a.first > b.first;
        });

    // Reconstruct the sorted vector
    std::vector<ExpressionWithValidity> result;
    result.reserve(expressions.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        result.push_back(expressions[pairs[i].second]);
    }

    return result;
}
/// @brief Forget every chapter goal for a new export.
/// @details Clears the thread-local set of chapter goals at the export boundary.
/// @return No value.
void ProofReconstructor::clearChapterGoals() {
    g_chapterGoals.clear();
}

/// @brief Find the shallowest origin scope allowed by the lift barriers.
/// @details Uses the existing origin lookup. Two barriers bound the lift: an
/// OR-branch scope (`orint_` / `ordis_`), which keeps every statement inside
/// its conditional branch, and a contradiction scope, which keeps a statement
/// recorded at it or below it (its assumption and everything it derived)
/// inside the scope, so a proof by contradiction is cited as it derived its
/// contradiction. The deepest contradiction scope on the path that holds a
/// record of the statement sets that floor; a statement recorded only above
/// every contradiction scope lifts as before. The deeper of the two barriers
/// wins.
/// @param mb Logical block containing the origin records.
/// @param v Expression and initial validity.
/// @return The existing expression with its selected validity.
ExpressionWithValidity ProofReconstructor::liftToShallowestOriginAncestor(
        const Memory& mb,
        const ExpressionWithValidity& v) {
    int64_t exactKey = 0;
    if (lookupOriginKey(mb.originInterner, v.original, v.validityName, exactKey)) {
        const int32_t exactId = mb.exprOriginMap.lookup(exactKey);
        if (exactId != 0) {
            for (const IdOrigin& origin : mb.exprOriginMap.recordsAt(exactId)) {
                if (origin.first == OriginTag::zoomIn) return v;
            }
        }
    }
    const std::string& s = v.validityName;
    static const std::string sep = "_boundary_";
    std::vector<std::string> ancestors;
    ancestors.reserve(8);
    ancestors.push_back("main");
    if (s.size() > 4
        && s.compare(0, 4, "main") == 0
        && s.size() >= 4 + sep.size()
        && s.compare(4, sep.size(), sep) == 0) {
        std::size_t pos = 4 + sep.size();
        while (pos <= s.size()) {
            std::size_t next = s.find(sep, pos);
            if (next == std::string::npos) {
                ancestors.push_back(s);
                break;
            }
            ancestors.push_back(s.substr(0, next));
            pos = next + sep.size();
        }
    }
    std::size_t minLift = 0;
    std::vector<std::size_t> contradictionScopes;
    static const std::string kOrint = "orint_";
    static const std::string kOrdis = "ordis_";
    for (std::size_t i = 1; i < ancestors.size(); ++i) {
        const std::size_t payloadStart = ancestors[i - 1].size() + sep.size();
        if (payloadStart >= ancestors[i].size()) continue;
        const std::string& child = ancestors[i];
        const std::size_t payloadLen = child.size() - payloadStart;
        // A goal-carrying payload (`<goal>_subproof_orint_...`) is still an
        // OR-branch barrier — classify by the bare half via the single
        // payload-parsing choke point (I-170).
        const StrSpan bare = gl::ScopeSyntax::stripSubproofPrefixView(
            StrSpan(child.data() + payloadStart,
                    static_cast<int32_t>(payloadLen)));
        if ((bare.len >= static_cast<int32_t>(kOrint.size())
             && std::memcmp(bare.ptr, kOrint.data(), kOrint.size()) == 0)
            || (bare.len >= static_cast<int32_t>(kOrdis.size())
                && std::memcmp(bare.ptr, kOrdis.data(), kOrdis.size()) == 0)) {
            minLift = i;
        }
        const int32_t contradictionPrefixLength = static_cast<int32_t>(
            sizeof(gl::ScopeSyntax::kContradictionScopePrefix) - 1);
        if (bare.len > contradictionPrefixLength
            && std::memcmp(bare.ptr, gl::ScopeSyntax::kContradictionScopePrefix,
                           static_cast<std::size_t>(contradictionPrefixLength)) == 0) {
            contradictionScopes.push_back(i);
        }
    }
    std::vector<char> recorded(ancestors.size(), 0);
    for (std::size_t i = 0; i < ancestors.size(); ++i) {
        int64_t pk = 0;
        if (!lookupOriginKey(mb.originInterner, v.original, ancestors[i], pk)) continue;
        const int32_t oid = mb.exprOriginMap.lookup(pk);
        recorded[i] = oid != 0 && mb.exprOriginMap.runLen(oid) > 0;
    }
    // A contradiction scope is a barrier for everything recorded in it. The
    // scope `contradiction_<P>` assumes the negation of P (its `task
    // formulation`) and derives its contradiction from that assumption; citing
    // an ancestor's copy of the assumption or of a statement the scope derived
    // would leave the proof by contradiction without its premise (D-561,
    // D-693). The deepest contradiction scope on
    // the path that holds a record of the statement, at the scope or below it,
    // is the floor; a statement recorded only above every contradiction scope
    // lifts as before.
    for (std::size_t c = contradictionScopes.size(); c-- > 0;) {
        const std::size_t scope = contradictionScopes[c];
        bool holds = false;
        for (std::size_t i = scope; i < ancestors.size() && !holds; ++i) holds = recorded[i] != 0;
        if (holds) {
            minLift = std::max(minLift, scope);
            break;
        }
    }
    for (std::size_t i = minLift; i < ancestors.size(); ++i) {
        if (recorded[i]) return ExpressionWithValidity(v.original, ancestors[i]);
    }
    return v;
}

/// @brief Whether a recorded line cites one dependency at the dependency's
///        own scope instead of lifting it to its shallowest origin scope.
///
/// @details
/// A `zoom in`, `induction scope` or `int scope` line keeps the exact scope
/// of every dependency: the dependency is the same statement at another
/// scope, a goal deposited at an induction scope's root citing the goal at
/// the leaf (D-519) or a statement promoted from an int scope citing itself
/// at the scope (D-578), so lifting it would cite the row itself.
///
/// A scope-carrying contradiction line
/// (`GoalProcessor::dischargeContradictionScopes`) proves `P` at the parent
/// of the reductio scope `<parent>_boundary_contradiction_P` and cites first
/// the statement found at that scope, then its negation. The first citation
/// names the scope the row refutes, so it keeps that scope even when an
/// ancestor derives the same statement too (a contradictory parent): lifted,
/// the row would cite no scope, a layout `verifier.check_contradiction`
/// rejects. The second citation, and every dependency of any other line,
/// lifts (I-39); a statement recorded inside the scope keeps it through the
/// scope's lift barrier as well (D-561, D-693).
///
/// @param tag          The line's origin tag.
/// @param product      The statement the line derives, at the scope its
///                     records are read at.
/// @param dependencies The line's dependencies, in recorded order.
/// @param index        Position in @p dependencies of the dependency asked
///                     about.
/// @return True when the dependency is cited at its own scope.
/// @invariant @p index is a position in @p dependencies (asserted).
/// @see settleChapter, emitDegraded, liftToShallowestOriginAncestor.
bool ProofReconstructor::citesAtOwnScope(const std::string& tag,
        const ExpressionWithValidity& product,
        const std::vector<ExpressionWithValidity>& dependencies,
        std::size_t index) {
    assert(index < dependencies.size() && "citesAtOwnScope: the dependency is one of the line's");
    if (tag == "zoom in" || tag == "induction scope" || tag == "int scope") return true;
    if (tag != "contradiction" || dependencies.size() != 2 || index != 0) return false;
    return dependencies[0].validityName == product.validityName + "_boundary_"
        + ScopeSyntax::kContradictionScopePrefix + product.original;
}

/// @brief List every scope at which an expression carries origin records,
///        from the shallowest permitted ancestor down to its own scope.
///
/// @details
/// The first entry is the scope `liftToShallowestOriginAncestor` selects:
/// the shallowest of `main` and the `_boundary_` prefixes of
/// `v.validityName` whose `(expression, scope)` key holds an origin record,
/// at or below the lift barriers; `v` itself for an exact `zoom in` record or
/// an expression without records. The deeper prefixes, ending with the full
/// validity, follow in order whenever their own key holds a record. A first
/// entry equal to `v` leaves nothing deeper.
///
/// Only the deeper-scope walk of `buildChapterStack` reads the deeper
/// entries: a statement derived at main through the very implication a
/// subproof is proving can still be cited inside that subproof through its
/// own records.
///
/// @param mb Logical block holding the origin records.
/// @param v  Expression and the scope its citing record names.
/// @return The origin-bearing scopes, shallowest first; never empty.
/// @see liftToShallowestOriginAncestor, buildChapterStack.
std::vector<ExpressionWithValidity> ProofReconstructor::originScopeAlternatives(
        const Memory& mb,
        const ExpressionWithValidity& v) {
    std::vector<ExpressionWithValidity> scopes{ liftToShallowestOriginAncestor(mb, v) };
    // Continue the ancestor split below the shallowest scope. That scope is
    // at or below the lift barriers, so every deeper prefix is too.
    const std::string& s = v.validityName;
    static const std::string sep = "_boundary_";
    const std::size_t shallowest = scopes.front().validityName.size();
    if (shallowest >= s.size()
        || s.compare(0, 4, "main") != 0
        || s.compare(4, sep.size(), sep) != 0) {
        return scopes;
    }
    for (std::size_t pos = 4 + sep.size(); pos <= s.size();) {
        const std::size_t next = s.find(sep, pos);
        const std::size_t end = next == std::string::npos ? s.size() : next;
        if (end > shallowest) {
            const std::string scope = s.substr(0, end);
            int64_t pk = 0;
            if (lookupOriginKey(mb.originInterner, v.original, scope, pk)) {
                const int32_t oid = mb.exprOriginMap.lookup(pk);
                if (oid != 0 && mb.exprOriginMap.runLen(oid) > 0) {
                    scopes.emplace_back(v.original, scope);
                }
            }
        }
        if (next == std::string::npos) break;
        pos = next + sep.size();
    }
    return scopes;
}

/// @brief List the premise elements of the subproof opening a closing record
///        cites, read from the block's history.
///
/// @details
/// Opening an implication subproof records each premise of its template as a
/// `premise element` at the subproof's scope, with the template as its
/// dependency (`ImplicationSubproofs::openImplicationSubproof`); the
/// template's conclusion is the subproof's goal. A chapter that closes the
/// subproof (`validity name`, citing that goal at the subproof's scope)
/// states the opening even when the goal is derived without the assumption:
/// the subproof's context is defined by it, and the verifier's
/// `check_validity_name` and the Lean certificate read the template from it.
/// A scope closed and opened again under fresh names keeps every opening's
/// history at the same scope name, so only the premise elements whose
/// template concludes in the cited goal belong to the closed opening. They
/// are found by a scan of the block's origin map for keys at the goal's
/// scope, in key order (the order the opening recorded them).
///
/// @param mb         Logical block whose history holds the subproof.
/// @param closedGoal The goal the closing record cites, at the subproof's
///                   scope.
/// @return The closed opening's premise elements, in recording order; never
///         empty.
/// @invariant A closed subproof assumed at least one premise element in the
///            block that records its closing, and one template of that scope
///            concludes in the closed goal; otherwise the call asserts.
/// @see settleChapter, emitSettled.
std::vector<ExpressionWithValidity> ProofReconstructor::subproofPremiseElements(
        const Memory& mb,
        const ExpressionWithValidity& closedGoal) {
    const std::string& scope = closedGoal.validityName;
    const int32_t scopeId = mb.originInterner.lookup(scope);
    assert(scopeId != 0 && "subproofPremiseElements: the subproof scope holds history");
    static const std::string kGoalSuffix = "_integration_goal";
    std::vector<ExpressionWithValidity> premises;
    std::string closedTemplate;
    const int32_t keyCount = mb.exprOriginMap.count();
    for (int32_t id = 1; id <= keyCount; ++id) {
        const int64_t pk = mb.exprOriginMap.decodeKey(id);
        if (static_cast<int32_t>(static_cast<uint32_t>(pk & 0xFFFFFFFFLL)) != scopeId) continue;
        for (const IdOrigin& record : mb.exprOriginMap.recordsAt(id)) {
            if (record.first != OriginTag::premiseElement) continue;
            assert(record.second.size() == 1
                && "subproofPremiseElements: a premise element cites its template");
            const std::string templateGoal =
                decodeOriginKey(record.second.front(), mb.originInterner).first;
            assert(templateGoal.size() > kGoalSuffix.size()
                && templateGoal.compare(templateGoal.size() - kGoalSuffix.size(),
                       kGoalSuffix.size(), kGoalSuffix) == 0
                && "subproofPremiseElements: a premise element's template is an integration goal");
            const std::string implication =
                templateGoal.substr(0, templateGoal.size() - kGoalSuffix.size());
            StrSpan head;
            ce::disintegrateImplicationSpans(StrSpan(implication), head,
                [](StrSpan, const StrSpan*, int32_t) {});
            if (!equalSpans(head, StrSpan(closedGoal.original))) continue;
            assert((closedTemplate.empty() || closedTemplate == templateGoal)
                && "subproofPremiseElements: one template of the scope concludes in the closed goal");
            closedTemplate = templateGoal;
            premises.emplace_back(decodeOriginKey(pk, mb.originInterner).first, scope);
            break;
        }
    }
    assert(!premises.empty()
        && "subproofPremiseElements: a closed subproof assumed its premise elements");
    return premises;
}

thread_local std::set<ExpressionWithValidity> ProofReconstructor::g_chapterGoals;
/// @brief Mark a chapter goal for the walk that follows.
/// @details A chapter goal is never justified inside its own chapter, so
/// no line citing it is chosen.
/// @param goal Chapter expression and validity to mark or remove.
/// @return No value.
void ProofReconstructor::enterChapterGoal(const ExpressionWithValidity& goal) { g_chapterGoals.insert(goal); }
/// @brief Remove the chapter goal after its walk.
/// @details The export driver removes the same marker after the top-level walk.
/// @param goal Chapter expression and validity to mark or remove.
/// @return No value.
void ProofReconstructor::leaveChapterGoal(const ExpressionWithValidity& goal) { g_chapterGoals.erase(goal); }

/// @brief Emit one chapter's rows for `proved`: the shallowest-scope walk,
///        and a deeper-scope walk only when that one derives nothing.
///
/// @details
/// The first walk is `buildStack`: each dependency cited at its shallowest
/// origin-bearing scope (I-39). When it derives the conclusion, its rows
/// are the chapter.
///
/// Otherwise the walk is repeated with deeper scopes: a dependency may then
/// be cited at a deeper scope that holds its own records
/// (`originScopeAlternatives`). A statement that also holds at main,
/// derived there only through the implication a subproof is proving, is
/// then cited inside the subproof, where its own record derives it. Every
/// cited row is an origin record, so nothing is invented. A derivation
/// from the retry replaces the chapter; otherwise the first walk's
/// degraded rows stay.
///
/// @param memoryBlock The LB whose origin records justify `proved`.
/// @param proved      The chapter's head expression and validity.
/// @param stack       Receives the chapter rows; empty on entry.
/// @param covered     Receives the covered nodes of the emitted walk; empty
///                    on entry.
/// @return True when the emitted chapter is an acyclic derivation.
///
/// @invariant A chapter the first walk derives is identical to the
///            `buildStack` chapter.
/// @see buildStack, walkBlock, originScopeAlternatives.
bool ProofReconstructor::buildChapterStack(Memory& memoryBlock,
    const ExpressionWithValidity& proved,
    std::vector<std::vector<std::string>>& stack,
    std::set<ExpressionWithValidity>& covered) {
    assert(stack.empty() && covered.empty());
    if (walkBlock(memoryBlock, proved, /*deeperScopes=*/false, stack, covered)) return true;
    std::vector<std::vector<std::string>> retryStack;
    std::set<ExpressionWithValidity> retryCovered;
    if (!walkBlock(memoryBlock, proved, /*deeperScopes=*/true, retryStack, retryCovered)) return false;
    stack.swap(retryStack);
    covered.swap(retryCovered);
    return true;
}

}
