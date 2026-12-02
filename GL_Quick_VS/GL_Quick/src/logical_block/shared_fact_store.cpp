/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "shared_fact_store.hpp"

#include "../compiler/compiled_definition_registry.hpp"

#include <cstring>

namespace gl {

/// @brief The process's shared fact store.
///
/// @details
/// One store per process, like the mail string table: every batch runs in its
/// own process and resets the store before its grid is built.
///
/// @return The store.
SharedFactStore& sharedFactStore() {
    static SharedFactStore store;
    return store;
}

/// @brief Empty the store and switch it off.
///
/// @details
/// Called where a batch's mail log is cleared, before its grid is built.
/// Drops every fact, table and history line and the counters.
///
/// @return Nothing.
/// @invariant Single-threaded.
void SharedFactStore::reset() {
    active_ = false;
    facts_.clear();
    sorted_.clear();
    for (int32_t o = 0; o < kOrderCount; ++o) {
        orderIndex_[o].clear();
        orders_[o] = JoinRowOrder{};
    }
    factOfTextId_.clear();
    factsOfName_.clear();
    history_.clear();
    mailed_.clear();
    intakes.store(0, std::memory_order_relaxed);
    fullIntakes.store(0, std::memory_order_relaxed);
    newFactIntakes.store(0, std::memory_order_relaxed);
    unseenRowIntakes.store(0, std::memory_order_relaxed);
    wholeForNoRows.store(0, std::memory_order_relaxed);
    wholeForClasses.store(0, std::memory_order_relaxed);
    keptStatements = 0;
}

/// @brief The fact with a given text.
///
/// @details
/// Looks the text up in the mail string table without minting and maps its id
/// to the fact. Reads only; safe from the parallel phases, where the table is
/// frozen.
///
/// @param text The statement text, with its `!` when negated.
/// @return The fact's index, or -1 when no fact has that text.
int32_t SharedFactStore::factOfText(const StrSpan& text) const {
    const int32_t textId = mailInterner().lookup(text);
    if (textId <= 0 || textId >= static_cast<int32_t>(factOfTextId_.size())) return -1;
    return factOfTextId_[static_cast<std::size_t>(textId)] - 1;
}

/// @brief The facts that name a given argument.
///
/// @param name  A name's id in the mail string table.
/// @param count Receives how many facts name it.
/// @return The fact indices in ascending order (nullptr when none); a fact
///         naming it twice is listed once.
const int32_t* SharedFactStore::factsNaming(NameId name, int32_t& count) const {
    count = 0;
    if (name <= 0 || name >= static_cast<NameId>(factsOfName_.size())) return nullptr;
    const std::vector<int32_t>& list = factsOfName_[static_cast<std::size_t>(name)];
    if (list.empty()) return nullptr;
    count = static_cast<int32_t>(list.size());
    return list.data();
}

/// @brief Split a text into the parts of a flat atom.
///
/// @details
/// A flat atom is `(name[a1,...,an])` or `!(name[a1,...,an])` with one to
/// `MAX_ARITY` arguments, none of them empty and none holding a bracket, a
/// parenthesis or `!`. Every other text (a conjunction, a nested term) is no
/// flat atom. The spans point into @p text.
///
/// @param text     The statement text.
/// @param negation Receives 1 for a negated atom, else 0.
/// @param name     Receives the predicate name.
/// @param args     Receives the arguments (`MAX_ARITY` cells).
/// @param argCount Receives the argument count.
/// @return True when @p text is a flat atom; the outputs are then set,
///         otherwise undefined.
/// @invariant Pure.
bool SharedFactStore::flatAtom(const StrSpan& text, int32_t& negation, StrSpan& name,
                               StrSpan* args, int32_t& argCount) {
    StrSpan atom = text;
    negation = 0;
    if (atom.len > 0 && atom.ptr[0] == '!') {
        negation = 1;
        atom = StrSpan(atom.ptr + 1, atom.len - 1);
    }
    // The shortest flat atom is "(n[a])".
    if (atom.len < 6 || atom.ptr[0] != '(' || atom.ptr[atom.len - 1] != ')'
        || atom.ptr[atom.len - 2] != ']') return false;
    int32_t open = -1;
    for (int32_t i = 1; i < atom.len - 2; ++i) {
        const char c = atom.ptr[i];
        if (c == '[') { open = i; break; }
        if (c == '(' || c == ')' || c == ']' || c == ',' || c == '!') return false;
    }
    if (open < 2) return false;
    name = StrSpan(atom.ptr + 1, open - 1);
    const int32_t end = atom.len - 2;
    argCount = 0;
    int32_t start = open + 1;
    for (int32_t p = start; p <= end; ++p) {
        if (p == end || atom.ptr[p] == ',') {
            if (p == start || argCount == ExecutionParameters::MAX_ARITY) return false;
            args[argCount++] = StrSpan(atom.ptr + start, p - start);
            start = p + 1;
            continue;
        }
        const char c = atom.ptr[p];
        if (c == '(' || c == ')' || c == '[' || c == ']' || c == '!') return false;
    }
    return argCount > 0;
}

/// @brief Add one statement as a fact.
///
/// @details
/// A text the store already holds keeps its first entry. Otherwise the fact
/// gets the next index, its text id, its row when the text is a flat atom
/// (predicate and arguments minted into the mail string table), one posting
/// per distinct argument, and its detached blob: the statement with its
/// levels and the history it rests on.
///
/// @param key    The statement and its scope (`main`).
/// @param levels The statement's levels.
/// @param flag   The statement's packed relay flag, nullptr for none.
/// @param log    The mail log that receives the fact's blob.
/// @return Nothing.
void SharedFactStore::addFact(const ExpressionWithValidity& key, const std::set<int>& levels,
                              const int32_t* flag, MailLog& log) {
    const StrSpan text(key.original.data(), static_cast<int32_t>(key.original.size()));
    const int32_t textId = mailInterner().intern(text);
    assert(textId > 0 && "SharedFactStore::addFact: the mail string table mints positive ids");
    if (textId < static_cast<int32_t>(factOfTextId_.size())
        && factOfTextId_[static_cast<std::size_t>(textId)] != 0) return;

    const int32_t index = count();
    SharedFact fact;
    fact.textId = textId;
    fact.row.source = index;
    int32_t negation = 0;
    int32_t argCount = 0;
    StrSpan name;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    if (flatAtom(text, negation, name, args, argCount)) {
        fact.row.nameId = mailInterner().intern(name);
        if (name.len == 1 && name.ptr[0] == '=')
            fact.kind = negation != 0 ? SharedFact::kDisequality : SharedFact::kStated;
        else
            fact.kind = startsWithSpan(name, "Anchor", 6) ? SharedFact::kStated : SharedFact::kPlain;
        fact.row.negation = negation;
        fact.row.arity = argCount;
        for (int32_t k = 0; k < argCount; ++k) fact.row.arg[k] = mailInterner().intern(args[k]);
        for (int32_t k = 0; k < argCount; ++k) {
            const NameId argument = fact.row.arg[k];
            bool repeated = false;
            for (int32_t j = 0; j < k; ++j) repeated = repeated || fact.row.arg[j] == argument;
            if (repeated) continue;
            if (argument >= static_cast<NameId>(factsOfName_.size()))
                factsOfName_.resize(static_cast<std::size_t>(argument) + 1);
            factsOfName_[static_cast<std::size_t>(argument)].push_back(index);
        }
    }

    Mail one;
    one.statements.insert(std::make_pair(key, levels));
    collectHistory(key, one, /*oneDerivation=*/true);
    std::vector<char> bytes = Codec<Mail>::serialize(one);
    if (flag != nullptr) setMailBlobStatementFlags(bytes, MailStatementFlags{ { key, *flag } });
    const BlobRef blob = log.appendDetachedBlob(bytes);
    fact.blobStart = blob.start;
    fact.blobLen = blob.len;

    // Serializing the blob minted the history's texts, so the text id table
    // is sized afterwards.
    if (textId >= static_cast<int32_t>(factOfTextId_.size()))
        factOfTextId_.resize(static_cast<std::size_t>(textId) + 1, 0);
    factOfTextId_[static_cast<std::size_t>(textId)] = index + 1;
    facts_.push_back(fact);
}

/// @brief Copy the history a statement rests on into a batch.
///
/// @details
/// Walks from @p root through the dependencies of the recorded history
/// lines. Every expression reached contributes all its lines; the walk does
/// not continue through a mailed statement, whose own delivery carried its
/// history, and ends at an expression without lines (a premise). Lines
/// already in @p out are not repeated.
///
/// @param root The statement.
/// @param out  The batch whose history map receives the lines.
/// @return Nothing.
void SharedFactStore::collectHistory(const ExpressionWithValidity& root, Mail& out,
                                     bool oneDerivation) const {
    std::vector<ExpressionWithValidity> open{ root };
    std::set<ExpressionWithValidity> seen{ root };
    while (!open.empty()) {
        const ExpressionWithValidity key = open.back();
        open.pop_back();
        const auto recorded = history_.find(key);
        if (recorded == history_.end()) continue;
        std::vector<OriginLine>& lines = out.exprOriginMap[key];
        for (const OriginLine& line : recorded->second) {
            if (std::find(lines.begin(), lines.end(), line) == lines.end()) lines.push_back(line);
            for (const ExpressionWithValidity& dependency : line.second) {
                if (mailed_.count(dependency) != 0) continue;
                if (seen.insert(dependency).second) open.push_back(dependency);
            }
            // One derivation: the first line recorded for the expression,
            // which rests only on expressions that existed before it.
            if (oneDerivation) break;
        }
    }
}

/// @brief Rebuild the sorted row table from the facts.
///
/// @details
/// The table holds the row of every fact that is a flat atom, sorted by
/// `JoinRowTable::rowLess`; the fact index in `source` makes the order total.
///
/// @return Nothing.
void SharedFactStore::rebuildSorted() {
    sorted_.clear();
    for (const SharedFact& fact : facts_)
        if (fact.row.nameId != 0) sorted_.push_back(fact.row);
    std::sort(sorted_.begin(), sorted_.end(), JoinRowTable::rowLess);
    // One more order per argument position 1 to kOrderCount: predicate,
    // negation, arity, that argument, then the row number (buildJoinRowOrder).
    const int32_t rowCount = static_cast<int32_t>(sorted_.size());
    for (int32_t o = 0; o < kOrderCount; ++o) {
        const int32_t position = o + 1;
        std::vector<int32_t>& index = orderIndex_[o];
        index.resize(static_cast<std::size_t>(rowCount));
        buildJoinRowOrder(sorted_.data(), rowCount, position, index.data());
        orders_[o].position = position;
        orders_[o].index = index.empty() ? nullptr : index.data();
    }
}

/// @brief Read the relay flags of a serialized mail batch.
///
/// @details
/// Walks the blob's layout (statements, history, flags; every field a 32-bit
/// value) to its flag section and decodes each flagged statement through the
/// mail string table. The blob is consumed to its last byte (asserted).
///
/// @param blob A serialized batch (`Codec<Mail>::serialize`).
/// @return The flagged statements with their packed values.
/// @invariant Reads only.
/// @see setMailBlobStatementFlags.
MailStatementFlags mailBlobStatementFlags(const std::vector<char>& blob) {
    std::size_t at = 0;
    const auto next = [&]() {
        assert(at + sizeof(int32_t) <= blob.size() && "mailBlobStatementFlags: blob shorter than its layout");
        int32_t value = 0;
        std::memcpy(&value, blob.data() + at, sizeof(int32_t));
        at += sizeof(int32_t);
        return value;
    };
    const auto skip = [&](int32_t fields) {
        assert(fields >= 0 && "mailBlobStatementFlags: a negative count");
        at += static_cast<std::size_t>(fields) * sizeof(int32_t);
    };
    const int32_t statements = next();
    for (int32_t i = 0; i < statements; ++i) {
        skip(2);
        skip(next());
    }
    const int32_t histories = next();
    for (int32_t i = 0; i < histories; ++i) {
        skip(2);
        const int32_t lines = next();
        for (int32_t j = 0; j < lines; ++j) {
            skip(1);
            skip(2 * next());
        }
    }
    MailStatementFlags flags;
    const int32_t flagCount = next();
    for (int32_t f = 0; f < flagCount; ++f) {
        const int32_t expression = next();
        const int32_t scope = next();
        const int32_t packed = next();
        flags[ExpressionWithValidity(mailInterner().decodeString(expression),
                                     mailInterner().decodeString(scope))] = packed;
    }
    assert(at == blob.size() && "mailBlobStatementFlags: blob longer than its layout");
    return flags;
}

/// @brief Write the relay flags into a serialized mail batch that has none.
///
/// @details
/// A batch serialized from a heap `Mail` ends with an empty flag section
/// (asserted). The section is replaced by @p flags: the count, then per flag
/// the statement's and the scope's ids in the mail string table and the
/// packed value.
///
/// @param blob  The serialized batch; rewritten in place.
/// @param flags The flags to write (may be empty: the blob is unchanged).
/// @return Nothing.
/// @invariant Single-threaded seam (mints into the mail string table).
/// @see mailBlobStatementFlags.
void setMailBlobStatementFlags(std::vector<char>& blob, const MailStatementFlags& flags) {
    assert(blob.size() >= sizeof(int32_t) && "setMailBlobStatementFlags: a blob holds its flag count");
    int32_t count = 0;
    std::memcpy(&count, blob.data() + blob.size() - sizeof(int32_t), sizeof(int32_t));
    assert(count == 0 && "setMailBlobStatementFlags: the blob has no flags yet");
    if (flags.empty()) return;
    blob.resize(blob.size() - sizeof(int32_t));
    const auto put = [&blob](int32_t value) {
        const char* bytes = reinterpret_cast<const char*>(&value);
        blob.insert(blob.end(), bytes, bytes + sizeof(int32_t));
    };
    put(static_cast<int32_t>(flags.size()));
    for (const auto& flag : flags) {
        put(mailInterner().intern(StrSpan(flag.first.original.data(),
                                          static_cast<int32_t>(flag.first.original.size()))));
        put(mailInterner().intern(StrSpan(flag.first.validityName.data(),
                                          static_cast<int32_t>(flag.first.validityName.size()))));
        put(flag.second);
    }
}

/// @brief Whether a statement of the anchor block's mail stays ordinary mail
///        in a batch with shared anchor facts.
///
/// @details
/// Two kinds stay mail, because their arrival does work in the receiving
/// block that no later intake could repeat on demand: a positive statement of
/// an implication (the carrier a block installs its rule from) and a positive
/// equality (the block builds its class from it). Everything else is a fact.
///
/// @param key         The statement and its scope.
/// @param definitions The batch's compiled definitions.
/// @return True when the statement stays mail.
/// @invariant Pure.
bool anchorStatementStaysMailed(const ExpressionWithValidity& key,
                                const CompiledDefinitionRegistry& definitions) {
    const std::string& text = key.original;
    if (text.empty() || text[0] != '(') return false;
    const StrSpan name = extractExpressionSpan(StrSpan(text.data(), static_cast<int32_t>(text.size())));
    if (name.len == 0) return false;
    if (name.len == 1 && name.ptr[0] == '=') return true;
    const LogicalEntity* entity = definitions.compiledEntity(name);
    return entity != nullptr && entity->category == "implication";
}

/// @brief Commit the anchor block's outgoing mail in a batch with shared
///        anchor facts.
///
/// @details
/// Decodes the anchor's mailbox, moves its facts into the store
/// (`SharedFactStore::divert`) and commits what stays mail as the anchor's
/// batch; nothing is committed when nothing stays. The caller holds the
/// anchor's claim and clears the mailbox afterwards, as for every other
/// block. The relay flags of the mailbox's statements travel on: a fact's
/// flag in its blob, the flags of what stays mail in the committed batch.
///
/// @param anchor      The anchor block, resident and claimed.
/// @param log         The batch's mail log.
/// @param definitions The batch's compiled definitions.
/// @return Nothing.
/// @invariant Single-threaded seam.
/// @see SharedFactStore::divert, MailLog::commit.
void commitAnchorMailThroughStore(Memory& anchor, MailLog& log,
                                  const CompiledDefinitionRegistry& definitions) {
    SharedFactStore& store = sharedFactStore();
    assert(store.active() && "commitAnchorMailThroughStore: the batch does not share its anchor facts");
    const std::vector<char> bytes = Codec<Mail>::serialize(anchor.mailOut, anchor.mailOutInterner);
    const Mail all = Codec<Mail>::deserialize(bytes.data(), static_cast<int32_t>(bytes.size()));
    const MailStatementFlags flags = mailBlobStatementFlags(bytes);
    const Mail kept = store.divert(all, flags, log, [&definitions](const ExpressionWithValidity& key) {
        return anchorStatementStaysMailed(key, definitions);
    });
    if (kept.statements.empty() && kept.exprOriginMap.empty()) return;
    MailStatementFlags keptFlags;
    for (const auto& statement : kept.statements) {
        const auto flag = flags.find(statement.first);
        if (flag != flags.end()) keptFlags.insert(*flag);
    }
    std::vector<char> keptBytes = Codec<Mail>::serialize(kept);
    setMailBlobStatementFlags(keptBytes, keptFlags);
    log.commitBlob(&anchor, keptBytes);
}

} // namespace gl
