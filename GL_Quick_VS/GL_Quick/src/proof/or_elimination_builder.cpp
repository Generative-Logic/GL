/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "or_elimination_builder.hpp"
namespace gl {
/// @brief Bind the or elimination builder operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param fullTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param globalTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param orElimBuiltByPair Borrowed std::vector interface or state; must outlive this component.
/// @param orElimCitedOrByMerged Borrowed std::vector interface or state; must outlive this component.
/// @param orElimGuardIndex Borrowed std::vector interface or state; must outlive this component.
/// @param orElimInRunScannedRows Borrowed std::vector interface or state; must outlive this component.
/// @param orElimPendingPairs Borrowed std::vector interface or state; must outlive this component.
/// @param orElimProbeRecord Borrowed record of the last license probe; must outlive this component.
/// @param orRuleCompiler Borrowed OrRuleCompiler interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param theoremListMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param theoremPublisher Borrowed TheoremPublisher interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
OrEliminationBuilder::OrEliminationBuilder(const CompiledDefinitionRegistry& definitions, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& fullTheoremList, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& globalTheoremList, std::map<std::pair<std::string, std::string>, std::string>& orElimBuiltByPair, std::map<std::string, std::string>& orElimCitedOrByMerged, std::map<std::string, std::vector<std::pair<std::string, std::string>>>& orElimGuardIndex, std::unordered_set<std::string>& orElimInRunScannedRows, std::vector<std::array<std::string, 4>>& orElimPendingPairs, OrEliminationProbeRecord& orElimProbeRecord, OrRuleCompiler& orRuleCompiler, const ProverParameters& parameters, ProofHistory& proofHistory, std::mutex& theoremListMutex, TheoremPublisher& theoremPublisher) : definitions(definitions), fullTheoremList(fullTheoremList), globalTheoremList(globalTheoremList), orElimBuiltByPair(orElimBuiltByPair), orElimCitedOrByMerged(orElimCitedOrByMerged), orElimGuardIndex(orElimGuardIndex), orElimInRunScannedRows(orElimInRunScannedRows), orElimPendingPairs(orElimPendingPairs), orElimProbeRecord(orElimProbeRecord), orRuleCompiler(orRuleCompiler), parameters(parameters), proofHistory(proofHistory), theoremListMutex(theoremListMutex), theoremPublisher(theoremPublisher) {}

/// @brief Token-aligned variable unification of two compiled
/// expressions — the or-elimination license probe's comparator.
///
/// @details
/// Walks @p a and @p b as alternating delimiter runs and token runs
/// (`[A-Za-z0-9_]+`). Delimiter runs must match byte-for-byte —
/// this makes polarity literal (a `!` present on one side only
/// fails the walk, I-175). Token pairs: a numeric token with value
/// >= 9 is a bound non-anchor variable and binds through the
/// @p forward / @p reverse maps (a consistent bijection across the
/// whole call sequence — both maps are caller-owned and shared
/// across the two disjunct alignments and the side-premise images);
/// every other token — operator names, `u_` tokens, anchor-slot
/// numerals 1..8 — must be byte-equal (anchor slots are pinned by
/// the shared `Anchor<...>[1..8]` authoring convention).
///
/// Both verdicts are contractual: `true` = the bijection extends,
/// `false` = the expressions do not align (a defined mismatch the
/// caller skips, not a failure state).
///
/// @param a       First expression (or-theorem side).
/// @param b       Second expression (variant-guard side).
/// @param forward Accumulated a→b variable bindings (extended).
/// @param reverse Accumulated b→a variable bindings (extended).
/// @return True iff the walk completes with a consistent bijection.
/// @see `findOrEliminationLicense` — sole caller.
bool OrEliminationBuilder::alignOrEliminationExprs(const std::string& a,
                                                 const std::string& b,
                                                 std::map<std::string, std::string>& forward,
                                                 std::map<std::string, std::string>& reverse) {
    const auto isTokenChar = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
            || (c >= '0' && c <= '9') || c == '_';
    };
    const auto isBindableVar = [](const std::string& tok) {
        for (char c : tok) {
            if (c < '0' || c > '9') return false;
        }
        return !tok.empty() && (tok.size() > 1 || tok[0] > '8');
    };

    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        if (!isTokenChar(a[i]) || !isTokenChar(b[j])) {
            if (a[i] != b[j]) return false;
            ++i;
            ++j;
            continue;
        }
        std::size_t ie = i;
        std::size_t je = j;
        while (ie < a.size() && isTokenChar(a[ie])) ++ie;
        while (je < b.size() && isTokenChar(b[je])) ++je;
        const std::string ta = a.substr(i, ie - i);
        const std::string tb = b.substr(j, je - j);

        const bool bindA = isBindableVar(ta);
        const bool bindB = isBindableVar(tb);
        if (bindA != bindB) return false;
        if (bindA) {
            const auto fIt = forward.find(ta);
            if (fIt != forward.end()) {
                if (fIt->second != tb) return false;
            } else {
                if (reverse.count(tb)) return false;
                forward.emplace(ta, tb);
                reverse.emplace(tb, ta);
            }
        } else if (ta != tb) {
            return false;
        }
        i = ie;
        j = je;
    }
    return i == a.size() && j == b.size();
}

/// @brief The bucket key of a pair of expressions: both with their
/// bound variables masked, as an unordered pair.
///
/// @details
/// Masking walks the expression as `alignOrEliminationExprs` does —
/// delimiter characters and token runs (`[A-Za-z0-9_]+`) — and replaces
/// every token that comparator binds (all digits, value 9 or more) by
/// `#`; delimiters and every other token (operator names, `u_` tokens,
/// anchor slots 1 to 8) stay as they are. The two masks are joined in
/// byte order with the separator `\x1f`.
///
/// `alignOrEliminationExprs(a, b)` succeeds only when the delimiters and
/// unbound tokens of `a` and `b` agree position by position and bound
/// tokens face bound tokens, so aligned expressions have equal masks. A
/// candidate whose leaves align with two guards in either order therefore
/// has the guards' key: the key is a necessary condition of a license,
/// never a sufficient one (`(=[9,9])` and `(=[9,10])` share a key).
///
/// @param left  First expression.
/// @param right Second expression.
/// @return The masks of @p left and @p right in byte order, joined by `\x1f`.
/// @see `findOrEliminationLicense` — probes only the bucket of this key.
/// @see `alignOrEliminationExprs` — the comparator whose tokenization
///      and bound-variable rule the mask copies.
std::string OrEliminationBuilder::orEliminationPairKey(const std::string& left,
                                                       const std::string& right) {
    const auto isTokenChar = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
            || (c >= '0' && c <= '9') || c == '_';
    };
    const auto mask = [&isTokenChar](const std::string& expression) {
        std::string masked;
        masked.reserve(expression.size());
        std::size_t i = 0;
        while (i < expression.size()) {
            if (!isTokenChar(expression[i])) {
                masked.push_back(expression[i]);
                ++i;
                continue;
            }
            std::size_t end = i;
            bool digits = true;
            while (end < expression.size() && isTokenChar(expression[end])) {
                if (expression[end] < '0' || expression[end] > '9') digits = false;
                ++end;
            }
            // The bound-variable rule of alignOrEliminationExprs.
            const bool bindable = digits && (end - i > 1 || expression[i] > '8');
            if (bindable) {
                masked.push_back('#');
            } else {
                masked.append(expression, i, end - i);
            }
            i = end;
        }
        return masked;
    };
    std::string first = mask(left);
    std::string second = mask(right);
    if (second < first) std::swap(first, second);
    first.push_back('\x1f');
    first += second;
    return first;
}

/// @brief Extend a probe loop's candidate index by the rows appended to
/// `globalTheoremList` since its last extension.
///
/// @details
/// Reads the rows at positions `index.indexedRows` onwards under the
/// theorem-list mutex and advances `index.indexedRows` to the list size.
/// Each such row is disintegrated once; it is a candidate iff its head's
/// core resolves through `compiledEntity` to an or-category entity with
/// exactly two registry leaves (`flattenRegistryOrLeaves`) and the
/// signature and the head have equally many arguments. A candidate keeps
/// its row text, its premises and its two leaves instantiated with the
/// head's arguments, and joins the bucket of
/// `orEliminationPairKey(leaf0, leaf1)`; candidates and bucket entries
/// follow list order.
///
/// Within one probe loop rows are only appended (the vacuous retraction
/// runs earlier in the barrier), so the positions already indexed are
/// exactly the rows already examined.
///
/// @param index The probe loop's candidate index (extended in place).
/// @return Nothing.
/// @invariant `globalTheoremList` never shrinks below `index.indexedRows`
///            during one probe loop (asserted).
/// @see `findOrEliminationLicense` — the consumer.
void OrEliminationBuilder::indexOrEliminationCandidates(OrEliminationCandidateIndex& index) const {
    std::vector<std::string> rows;
    {
        std::lock_guard<std::mutex> lock(theoremListMutex);
        assert(globalTheoremList.size() >= index.indexedRows
            && "indexOrEliminationCandidates: rows left the list during a probe loop");
        rows.reserve(globalTheoremList.size() - index.indexedRows);
        for (std::size_t i = index.indexedRows; i < globalTheoremList.size(); ++i) {
            rows.push_back(std::get<0>(globalTheoremList[i]));
        }
        index.indexedRows = globalTheoremList.size();
    }

    for (const std::string& row : rows) {
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(row, chain, this->definitions.configurations());

        const LogicalEntity* le = this->definitions.compiledEntity(extractExpressionUniversalSpan(StrSpan(head)));
        if (le == nullptr || le->category != "or") continue;

        std::vector<std::string> uLeaves;
        orRuleCompiler.flattenRegistryOrLeaves(*le, uLeaves);
        if (uLeaves.size() != 2) continue;   // k=2 in the first build

        // Instantiate the registry-canonical leaves with the head's args.
        const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
        const std::vector<std::string> headArgs = ce::getArgs(head);
        if (sigArgs.size() != headArgs.size()) continue;
        std::map<std::string, std::string> subst;
        for (std::size_t k = 0; k < sigArgs.size(); ++k) subst[sigArgs[k]] = headArgs[k];

        OrEliminationCandidate candidate;
        candidate.row = row;
        candidate.premises.reserve(chain.size());
        for (const auto& link : chain) candidate.premises.push_back(std::get<0>(link));
        candidate.leaf0 = ce::replaceKeysInString(uLeaves[0], subst);
        candidate.leaf1 = ce::replaceKeysInString(uLeaves[1], subst);
        index.buckets[orEliminationPairKey(candidate.leaf0, candidate.leaf1)]
            .push_back(index.candidates.size());
        index.candidates.push_back(std::move(candidate));
    }
}

namespace {
/// @brief One flat atom `(core[args])` or `!(core[args])`, parsed.
///
/// @details
/// Fields: `negated` is true for the `!(...)` form; `core` is the
/// predicate name; `args` are the arguments in source order. Only flat
/// atoms are parsed (definition elements and premise atoms are flat).
struct FlatAtom {
    bool negated = false;
    std::string core;
    std::vector<std::string> args;
};

/// @brief Parse a flat atom.
///
/// @details
/// Reads the negation prefix, the core name (`ce::extractExpression`)
/// and the arguments (`ce::getArgs`, flat input only).
///
/// @param atom Flat canonical MPL atom, possibly negated.
/// @return The parsed atom.
/// @invariant The atom has a core name (asserted).
FlatAtom parseFlatAtom(const std::string& atom) {
    FlatAtom parsed;
    parsed.negated = !atom.empty() && atom[0] == '!';
    parsed.core = ce::extractExpression(atom);
    assert(!parsed.core.empty() && "parseFlatAtom: an atom has a core name");
    parsed.args = ce::getArgs(atom);
    return parsed;
}

/// @brief Instantiate one definition element with the arguments of the
///        atom it belongs to.
///
/// @details
/// A parameter `u_k` becomes the atom's k-th argument; any other token is
/// an element-local variable (an existence's witness, an implication's
/// universal) and becomes the fresh name `#<level>_<token>`, which no
/// caller variable can equal.
///
/// @param element Flat definition element over `u_k` parameters.
/// @param args    Arguments of the instantiated atom.
/// @param level   Unfold level, part of every fresh name.
/// @return The instantiated flat atom.
/// @invariant Every parameter index is within @p args (asserted).
std::string instantiateDefinitionElement(const std::string& element,
                                         const std::vector<std::string>& args,
                                         int level) {
    const FlatAtom parsed = parseFlatAtom(element);
    std::string out = parsed.negated ? "!(" : "(";
    out += parsed.core;
    out += '[';
    for (std::size_t i = 0; i < parsed.args.size(); ++i) {
        if (i > 0) out += ',';
        const std::string& token = parsed.args[i];
        if (gl::startsWith(token, "u_", 2)) {
            const std::size_t k = static_cast<std::size_t>(std::stoi(token.substr(2)));
            assert(k >= 1 && k <= args.size()
                && "instantiateDefinitionElement: parameter beyond the atom's arguments");
            out += args[k - 1];
        } else {
            out += '#';
            out += std::to_string(level);
            out += '_';
            out += token;
        }
    }
    out += "])";
    return out;
}

/// @brief One slot rule of an operator: every `in<arity+1>` fact of the
///        operator puts its argument at `slot` into `set`.
///
/// @details
/// Fields: `arity` is the operator's argument count before the operator
/// (2 for `in2`, 3 for `in3`); `op` the operator; `slot` the zero-based
/// argument position; `set` the set it types into.
struct SlotRule {
    std::size_t arity = 0;
    std::string op;
    std::size_t slot = 0;
    std::string set;
};

/// @brief Collect the slot rules an anchor premise unfolds to.
///
/// @details
/// Walks `and` definitions from @p atom down to two-element
/// implications `in3[x,y,z,f] ⇒ in[x_k,X]` / `in2[x,y,f] ⇒ in[x_k,X]`
/// whose premise arguments before the operator are element-local
/// variables; each such implication is a slot rule.
///
/// @param atom        The atom to unfold (the anchor premise first).
/// @param level       Current unfold level.
/// @param definitions The compiled definitions.
/// @param rules       Receives the slot rules.
/// @return Nothing.
void collectSlotRules(const std::string& atom, int level,
                      const CompiledDefinitionRegistry& definitions,
                      std::vector<SlotRule>& rules) {
    if (level > OrEliminationBuilder::kTypingUnfoldDepth) return;
    const FlatAtom parsed = parseFlatAtom(atom);
    if (parsed.negated) return;
    const LogicalEntity* entity = definitions.compiledEntity(StrSpan(parsed.core));
    if (entity == nullptr) return;
    if (entity->category == "and") {
        for (const std::string& element : entity->elements) {
            collectSlotRules(instantiateDefinitionElement(element, parsed.args, level),
                             level + 1, definitions, rules);
        }
        return;
    }
    if (entity->category != "implication" || entity->elements.size() != 2) return;
    const FlatAtom premise = parseFlatAtom(
        instantiateDefinitionElement(entity->elements[0], parsed.args, level));
    const FlatAtom conclusion = parseFlatAtom(
        instantiateDefinitionElement(entity->elements[1], parsed.args, level));
    if (premise.negated || conclusion.negated) return;
    if (premise.core != "in2" && premise.core != "in3") return;
    if (conclusion.core != "in" || conclusion.args.size() != 2) return;
    const std::size_t arity = premise.args.size() - 1;
    for (std::size_t k = 0; k < arity; ++k) {
        if (!gl::startsWith(premise.args[k], "#", 1)) return;
    }
    for (std::size_t k = 0; k < arity; ++k) {
        if (premise.args[k] == conclusion.args[0]) {
            rules.push_back(SlotRule{ arity, premise.args[arity], k, conclusion.args[1] });
        }
    }
}

/// @brief Whether one atom implies a membership through the definitions.
///
/// @details
/// The typing itself; an `in2` / `in3` atom holding the variable in a
/// slot a slot rule types into the set; an `and` or existence definition
/// with an element that implies it; an or definition all of whose
/// elements imply it. Negations and every other atom imply nothing.
///
/// @param atom        The atom.
/// @param variable    The variable to type.
/// @param set         The set.
/// @param rules       The anchor's slot rules.
/// @param definitions The compiled definitions.
/// @param level       Current unfold level.
/// @return True iff @p atom implies `(in[variable,set])`.
bool atomTypesVariable(const std::string& atom, const std::string& variable,
                       const std::string& set, const std::vector<SlotRule>& rules,
                       const CompiledDefinitionRegistry& definitions, int level) {
    if (level > OrEliminationBuilder::kTypingUnfoldDepth) return false;
    const FlatAtom parsed = parseFlatAtom(atom);
    if (parsed.negated) return false;
    if (parsed.core == "in") {
        return parsed.args.size() == 2 && parsed.args[0] == variable && parsed.args[1] == set;
    }
    if (parsed.core == "in2" || parsed.core == "in3") {
        const std::size_t arity = parsed.args.size() - 1;
        for (std::size_t k = 0; k < arity; ++k) {
            if (parsed.args[k] != variable) continue;
            for (const SlotRule& rule : rules) {
                if (rule.arity == arity && rule.op == parsed.args[arity]
                        && rule.slot == k && rule.set == set) {
                    return true;
                }
            }
        }
        return false;
    }
    const LogicalEntity* entity = definitions.compiledEntity(StrSpan(parsed.core));
    if (entity == nullptr) return false;
    if (entity->category == "and" || entity->category == "existence") {
        for (const std::string& element : entity->elements) {
            if (atomTypesVariable(instantiateDefinitionElement(element, parsed.args, level),
                                  variable, set, rules, definitions, level + 1)) {
                return true;
            }
        }
        return false;
    }
    if (entity->category == "or") {
        if (entity->elements.empty()) return false;
        for (const std::string& element : entity->elements) {
            if (!atomTypesVariable(instantiateDefinitionElement(element, parsed.args, level),
                                   variable, set, rules, definitions, level + 1)) {
                return false;
            }
        }
        return true;
    }
    return false;
}
}

/// @brief Whether a premise chain implies that a variable is a member
/// of a set, through the compiled definitions.
///
/// @details
/// A premise implies `variable ∈ set` when it is that typing itself
/// (`(in[variable,set])`); when it is an `in2` / `in3` premise of an
/// operator holding the variable in a slot the anchor's structure types
/// into the set (a slot rule `in3[1,2,3,f] ⇒ in[k,X]` or
/// `in2[1,2,f] ⇒ in[k,X]` among the implications the anchor premise
/// unfolds to, through its `and` definitions, as `NaturalNumbers` holds
/// `fXYZ` and `fXY`); when it is an `and` or existence definition one of
/// whose elements implies it (an existence's witness is fresh); or when it
/// is an or definition every element of which implies it. A negation, an
/// equality, an atomic relation and an implication imply no membership:
/// `(1)` is the universe and `N` a subset of it. Element-local digits of
/// a definition are fresh names, never the caller's variables. The unfold
/// depth is bounded by `kTypingUnfoldDepth`.
///
/// @param premises    Premise atoms, the anchor premise among them.
/// @param variable    The variable to type, in the premises' naming.
/// @param set         The set, in the premises' naming (e.g. `1` for N).
/// @param definitions The compiled definitions of the batch.
/// @return True iff some premise implies `(in[variable,set])`.
/// @invariant Pure: reads the registry only.
/// @see `findOrEliminationLicense` — the consumer.
bool OrEliminationBuilder::premisesTypeVariable(const std::vector<std::string>& premises,
                                                const std::string& variable,
                                                const std::string& set,
                                                const CompiledDefinitionRegistry& definitions) {
    std::vector<SlotRule> rules;
    for (const std::string& premise : premises) {
        const FlatAtom parsed = parseFlatAtom(premise);
        if (!parsed.negated && gl::startsWith(parsed.core, "Anchor", 6)) {
            collectSlotRules(premise, 0, definitions, rules);
        }
    }
    for (const std::string& premise : premises) {
        if (atomTypesVariable(premise, variable, set, rules, definitions, 0)) return true;
    }
    return false;
}

/// @brief Find a proved or theorem licensing the merge of two
/// guard premises; empty string = the defined no-license verdict.
///
/// @details
/// Probes the candidates in the bucket of
/// `orEliminationPairKey(guardA, guardB)` in list order (deterministic —
/// the first licensing row wins the citation). A candidate outside that
/// bucket cannot align with the guards, so the first licensing row of the
/// bucket is the first licensing row of the whole list. A candidate
/// licenses the pair iff its two instantiated leaves align with
/// (@p guardA, @p guardB) in either order under ONE variable bijection
/// (`alignOrEliminationExprs`), and every premise of the or-theorem row
/// is covered. Its image under the bijection is byte-present in
/// @p commonChain; or it is a typing `(in[v,X])` the common chain implies
/// through the compiled definitions (`premisesTypeVariable`); or it is a
/// typing known at `main` of a variant's goal block when the variant
/// registered (`TheoremPublisher::typingKnownAtGoalBlock`), which the merged
/// theorem then states as a premise in the dropped guard's place
/// (@p addedTypings). A variable that only occurs in a premise that types
/// nothing (`=`, a negation) is not typed by that occurrence: `(1)` is the
/// universe, of which `N` is a subset (D-684).
///
/// The empty return is a contractual verdict, not a failure
/// sentinel (the `headSwitchOne` precedent): a licenseless pair
/// parks and is re-probed when the probe runs again.
///
/// @param guardA       First guard premise (variant A's innermost).
/// @param guardB       Second guard premise (variant B's innermost).
/// @param commonChain  The variants' shared premise chain
///                     (root-first, guard excluded).
/// @param index        The probe loop's candidate index, extended to the
///                     current end of `globalTheoremList`.
/// @param variantA     Variant A's theorem row (its goal-block record is read).
/// @param variantB     Variant B's theorem row (its goal-block record is read).
/// @param addedTypings Receives, for the licensing row, the typings the
///                     merged theorem states in the guard's place, in
///                     or-theorem premise order; cleared first.
/// @return The licensing or-theorem row, or "" if none exists yet.
/// @see `constructOrEliminationInRun` — sole caller.
/// @see `indexOrEliminationCandidates` — builds @p index.
/// @see `alignOrEliminationExprs` — the comparator.
/// @see `premisesTypeVariable` — the implied typing.
std::string OrEliminationBuilder::findOrEliminationLicense(const std::string& guardA,
                                                         const std::string& guardB,
                                                         const std::vector<std::string>& commonChain,
                                                         const OrEliminationCandidateIndex& index,
                                                         const std::string& variantA,
                                                         const std::string& variantB,
                                                         std::vector<std::string>& addedTypings) {
    addedTypings.clear();
    const auto bucket = index.buckets.find(orEliminationPairKey(guardA, guardB));
    // No candidate shares the guards' shape: the defined no-license verdict.
    if (bucket == index.buckets.end()) return std::string();

    const std::set<std::string> commonSet(commonChain.begin(), commonChain.end());

    const auto isTokenChar = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
            || (c >= '0' && c <= '9') || c == '_';
    };
    const auto eachVarMapped = [&isTokenChar](const std::string& expr,
                                              const std::map<std::string, std::string>& forward) {
        std::size_t i = 0;
        while (i < expr.size()) {
            if (!isTokenChar(expr[i])) { ++i; continue; }
            std::size_t ie = i;
            while (ie < expr.size() && isTokenChar(expr[ie])) ++ie;
            const std::string tok = expr.substr(i, ie - i);
            bool numeric = true;
            for (char c : tok) {
                if (c < '0' || c > '9') { numeric = false; break; }
            }
            if (numeric && (tok.size() > 1 || tok[0] > '8') && !forward.count(tok)) {
                return false;
            }
            i = ie;
        }
        return true;
    };

    for (const std::size_t position : bucket->second) {
        const OrEliminationCandidate& candidate = index.candidates[position];
        for (int ordering = 0; ordering < 2; ++ordering) {
            const std::string& g0 = (ordering == 0) ? guardA : guardB;
            const std::string& g1 = (ordering == 0) ? guardB : guardA;
            std::map<std::string, std::string> forward;
            std::map<std::string, std::string> reverse;
            if (!alignOrEliminationExprs(candidate.leaf0, g0, forward, reverse)) continue;
            if (!alignOrEliminationExprs(candidate.leaf1, g1, forward, reverse)) continue;

            bool covered = true;
            std::vector<std::string> typings;
            for (const std::string& prem : candidate.premises) {
                if (!eachVarMapped(prem, forward)) { covered = false; break; }
                const std::string img = ce::replaceKeysInString(prem, forward);
                if (commonSet.count(img)) continue;
                if (gl::startsWith(img, "(in[", 4)) {
                    const std::vector<std::string> inArgs = ce::getArgs(img);
                    assert(inArgs.size() == 2 && "findOrEliminationLicense: a typing has two arguments");
                    if (premisesTypeVariable(commonChain, inArgs[0], inArgs[1], this->definitions)) continue;
                    if (theoremPublisher.typingKnownAtGoalBlock(variantA, img)
                            || theoremPublisher.typingKnownAtGoalBlock(variantB, img)) {
                        if (std::find(typings.begin(), typings.end(), img) == typings.end()) {
                            typings.push_back(img);
                        }
                        continue;
                    }
                }
                covered = false;
                break;
            }
            if (covered) {
                addedTypings = std::move(typings);
                return candidate.row;
            }
        }
    }
    return std::string();
}

/// @brief Whether the last license probe is still current: a new probe
/// loop would find no license for any parked pair.
///
/// @details
/// True iff a probe loop has run (`orElimProbeRecord.probed`), the
/// compiled-definition registry has the entry count it had at the start
/// of that loop, and every row text now in `globalTheoremList` was in
/// the list at the start of that loop (`orElimProbeRecord.rows`).
///
/// The caller also requires that no pair was filed since; then every
/// parked pair was probed in that loop and found no license. A license is
/// a row satisfying a predicate of the row text, the registry's or
/// entities and the pair alone, so with no new row text and an unchanged
/// registry no row satisfies it now: a row that left the list (vacuous
/// retraction) only removes a candidate, and the order of the rows does
/// not matter when none licenses. The registry only gains entries while
/// a batch proves, and an entry's category, signature and elements never
/// change after its insertion, so an unchanged count is an unchanged
/// registry for the probe. Both verdicts are contractual.
///
/// @return True iff the last probe is current.
/// @invariant The registry's entry count never falls below the recorded
///            one (asserted).
/// @see `constructOrEliminationInRun` — sole caller.
/// @see `OrEliminationProbeRecord` — the record it compares with.
bool OrEliminationBuilder::orEliminationProbeIsCurrent() const {
    if (!orElimProbeRecord.probed) return false;
    const std::size_t entries = this->definitions.entries().size();
    assert(entries >= orElimProbeRecord.registryEntries
        && "orEliminationProbeIsCurrent: the registry lost entries while the batch proves");
    if (entries != orElimProbeRecord.registryEntries) return false;
    std::lock_guard<std::mutex> lock(theoremListMutex);
    if (globalTheoremList.size() == orElimProbeRecord.listSize
        && theoremPublisher.nonAppendMutationEpoch() == orElimProbeRecord.epoch) {
        return true;
    }
    for (const auto& tpl : globalTheoremList) {
        if (orElimProbeRecord.rows.count(std::get<0>(tpl)) == 0) return false;
    }
    return true;
}

/// @brief In-run pre-split merge (or elimination): derive the
/// unguarded theorem from a proved guard-variant pair under a
/// proved or theorem.
///
/// @details
/// Runs on the phase-4 barrier of every `proveKernel` iteration,
/// single-threaded, immediately after `constructOrTheoremsInRun`
/// (so an or theorem minted this iteration can license a merge in
/// the same window) and before the deferred-compaction drain (so
/// the merged theorem's broadcast rides this iteration's drain).
///
/// Scan: `globalTheoremList` rows not yet in
/// `orElimInRunScannedRows` are disintegrated once; a row whose
/// innermost premise is binder-free files into `orElimGuardIndex`
/// under its common-part key. Two rows under one key with
/// different guards form a candidate pair, parked on
/// `orElimPendingPairs`. A lemma added only as a bridge
/// (`TheoremPublisher::bridgeOnlyConjectures`) never files: it is proved
/// for the equivalence merge alone (D-770).
///
/// Skip: when no pair was filed by this invocation's scan and
/// `orEliminationProbeIsCurrent` holds, the probe loop below is skipped
/// — it would find no license and change nothing
/// (D-685).
///
/// Merge: the loop records what it reads in `orElimProbeRecord`, then,
/// for each pending pair, `findOrEliminationLicense` looks
/// for a proved or theorem whose two disjuncts align with the two
/// guards under one variable bijection (literal polarity, I-175)
/// and whose side premises are covered by the common chain; it probes
/// only the candidates indexed under the guards' bucket key, the index
/// extended before each probe by the rows appended since. On a
/// license: the merged theorem is rebuilt canonically via
/// `reconstructImplicationFullBind(commonChain, head)` and lands as
/// a DERIVED row — `appendGlobalTheorem(merged, "or elimination",
/// variantA, variantB)`, one `fullTheoremList` mirror, the or
/// citation into `orElimCitedOrByMerged`, and the standard
/// deferred-compaction broadcast for implication-shaped results,
/// documented with the `("theorem", [])` origin at `main` through
/// `mergeTheoremOriginMailIntoRoot`. The merged theorem is never a
/// pool conjecture and no LB proof state is touched; the variants
/// stay first-class proved rows (never subsumed). In compressor mode
/// the seam is a defined no-op, exactly like the or seam.
///
/// @return Nothing.
/// @invariant Single-threaded seam — phase-4 barrier only. The
///            merge mints nothing into the operator registries; its
///            only writes are the theorem list, the seam ledgers,
///            the compaction queue, and the theorem-origin
///            documentation in the root's mailOut. The registry's
///            entry count is the same at the end of a probe loop as at
///            its start (asserted).
/// @see `findOrEliminationLicense` — the license probe.
/// @see `orEliminationProbeIsCurrent` — the skip predicate.
/// @see `constructOrTheoremsInRun` — the sibling seam this one
///      mirrors (and must follow in the window).
void OrEliminationBuilder::constructOrEliminationInRun() {
    // Same defined no-op as the or seam: the compressor's re-derivation
    // must stay byte-identical to the run it audits.
    if (parameters.compressor_mode) return;

    std::vector<std::string> newRows;
    {
        std::lock_guard<std::mutex> lock(theoremListMutex);
        const uint64_t epoch = theoremPublisher.nonAppendMutationEpoch();
        if (epoch != scannedEpoch_ || globalTheoremList.size() < scannedWatermark_) {
            scannedWatermark_ = 0;
            scannedEpoch_ = epoch;
        }
        for (std::size_t i = scannedWatermark_; i < globalTheoremList.size(); ++i) {
            const auto& tpl = globalTheoremList[i];
            const std::string& thm = std::get<0>(tpl);
            // A lemma added only as a bridge is proved for the equivalence
            // merge alone: no derived theorem rests on it
            // (D-770). Left unmarked, it is skipped again
            // at every scan.
            if (theoremPublisher.bridgeOnlyConjectures.count(thm) != 0) continue;
            if (orElimInRunScannedRows.insert(thm).second) newRows.push_back(thm);
        }
        scannedWatermark_ = globalTheoremList.size();
    }

    // File new rows into the guard index; a second guard under one common
    // key forms a candidate pair, parked for the license probe below.
    std::size_t filedPairs = 0;
    for (const std::string& thm : newRows) {
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(thm, chain, this->definitions.configurations());
        if (chain.size() < 2) continue;                    // a guard needs a shared premise before it
        if (!std::get<1>(chain.back()).empty()) continue;  // pre-split guards are binder-free

        const std::string& guard = std::get<0>(chain.back());
        std::string key;
        for (std::size_t k = 0; k + 1 < chain.size(); ++k) {
            key += std::get<0>(chain[k]);
            key += '\x01';
        }
        key += '\x02';
        key += head;

        std::vector<std::pair<std::string, std::string>>& entries = orElimGuardIndex[key];
        for (const std::pair<std::string, std::string>& other : entries) {
            if (other.second == guard) continue;
            orElimPendingPairs.push_back({other.first, other.second, thm, guard});
            ++filedPairs;
        }
        entries.emplace_back(thm, guard);
    }

    // Every parked pair was probed by the last probe loop and found no
    // license; when no row text is new to that loop and the registry is
    // unchanged, a new loop finds none again and changes nothing
    // (D-685).
    if (filedPairs == 0 && orEliminationProbeIsCurrent()) return;

    // This probe loop reads the rows and the registry as they are now.
    orElimProbeRecord.probed = true;
    orElimProbeRecord.registryEntries = this->definitions.entries().size();
    orElimProbeRecord.rows.clear();
    {
        std::lock_guard<std::mutex> lock(theoremListMutex);
        orElimProbeRecord.listSize = globalTheoremList.size();
        orElimProbeRecord.epoch = theoremPublisher.nonAppendMutationEpoch();
        for (const auto& tpl : globalTheoremList) orElimProbeRecord.rows.insert(std::get<0>(tpl));
    }
    OrEliminationCandidateIndex candidateIndex;

    // License probe over the parked pairs, insertion order. A pair leaves
    // only by merging (or the append door's string dedup); a licenseless
    // pair parks for a later iteration's or mints.
    std::vector<std::array<std::string, 4>> stillPending;
    stillPending.reserve(orElimPendingPairs.size());
    // Documentation mail for this seam's broadcasts (the or seam's idiom):
    // the ("theorem", []) origin at main for every broadcast merged theorem.
    Mail theoremOriginMail;
    for (const std::array<std::string, 4>& pending : orElimPendingPairs) {
        const std::string& variantA = pending[0];
        const std::string& guardA = pending[1];
        const std::string& variantB = pending[2];
        const std::string& guardB = pending[3];

        const std::pair<std::string, std::string> pairKey(
            std::min(variantA, variantB), std::max(variantA, variantB));
        if (orElimBuiltByPair.count(pairKey)) continue;

        // Rebuild the shared context from variant A — byte-identical on
        // variant B by the guard-index key construction.
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(variantA, chain, this->definitions.configurations());
        assert(chain.size() >= 2
            && "constructOrEliminationInRun: parked variant lost its guard chain");
        std::vector<std::string> commonChain;
        commonChain.reserve(chain.size() - 1);
        for (std::size_t k = 0; k + 1 < chain.size(); ++k) {
            commonChain.push_back(std::get<0>(chain[k]));
        }

        // The probe sees every row now in the list, merges of this loop
        // included, as a scan of the whole list would.
        indexOrEliminationCandidates(candidateIndex);
        std::vector<std::string> addedTypings;
        const std::string license = findOrEliminationLicense(guardA, guardB, commonChain, candidateIndex,
                                                             variantA, variantB, addedTypings);
        if (license.empty()) {
            stillPending.push_back(pending);
            continue;
        }

        // The typings the or theorem needs and the shared premises do not
        // imply take the dropped guard's place (D-684).
        std::vector<std::string> mergedChain = commonChain;
        mergedChain.insert(mergedChain.end(), addedTypings.begin(), addedTypings.end());
        const std::string merged = gl::ImplicationBuilder::reconstructImplicationFullBind(mergedChain, head);
        orElimBuiltByPair.emplace(pairKey, merged);

        // String dedup door: two different pre-split pairs can fold to one
        // merged theorem; the second registers and broadcasts nothing.
        if (!theoremPublisher.appendGlobalTheorem(merged, "or elimination", variantA, variantB)) continue;
        this->fullTheoremList.emplace_back(merged, "or elimination", variantA, variantB);
        orElimCitedOrByMerged.emplace(merged, license);
        std::cout << "OR elimination merged (in-run): " << merged << std::endl;

        // Broadcast like any proved implication via the deferred-compaction
        // drain that follows this seam (empty level set at the drain; a
        // premise-free result registers without broadcast). Respects per-MPL
        // incubator_broadcast = false.
        const bool incubatorBroadcastAllowed = !parameters.incubator_mode
            || this->definitions.allowsIncubatorBroadcast(mergedChain, head);
        if (gl::startsWith(merged, "(>[", 3) && incubatorBroadcastAllowed) {
            theoremPublisher.recordPendingCompaction(merged, /*kySize=*/0, /*coreId=*/-1);
            if (parameters.trackHistory) {
                proofHistory.addOrigin(theoremOriginMail.exprOriginMap,
                    ExpressionWithValidity(merged, "main"),
                    std::make_pair(std::string("theorem"),
                                   std::vector<ExpressionWithValidity>()),
                    parameters.max_origin_per_expr);
            }
        }
    }
    // The candidates were read from the registry of the loop's start.
    assert(this->definitions.entries().size() == orElimProbeRecord.registryEntries
        && "constructOrEliminationInRun: the registry changed during a probe loop");
    orElimPendingPairs.swap(stillPending);
    theoremPublisher.mergeTheoremOriginMailIntoRoot(theoremOriginMail);
}
}
