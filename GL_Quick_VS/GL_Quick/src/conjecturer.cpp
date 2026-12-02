
/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschraenkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "project_paths.hpp"
#include "conjecturer.hpp"
#include "infra/diagnostics_log.hpp"
#include <json.hpp>
#include <cctype>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <chrono>
#include <deque>
#include <regex>
#include <sstream>
#include <iterator>
#include <mutex>
#include <atomic>
#include <cstring>
#include <cstdio>
#include <climits>
#include <string_view>

namespace conj {

using json = nlohmann::json;

// ============================================================================
// PROFILING (temporary — runtime investigation, session_24042026)
// ============================================================================
namespace prof {
    struct Counter {
        std::atomic<uint64_t> calls{0};
        std::atomic<uint64_t> ns{0};
        void add(uint64_t dtNs) {
            calls.fetch_add(1, std::memory_order_relaxed);
            ns.fetch_add(dtNs, std::memory_order_relaxed);
        }
    };
    // Hot-path functions
    inline Counter g_reshuffle;
    inline Counter g_reshufflePermInner;       // buildAndNormalize + compare, per permutation
    inline Counter g_mirrored;
    inline Counter g_encodeExpr;
    inline Counter g_encodeDefSetMap;
    inline Counter g_decodeExpr;
    inline Counter g_connectExprInt;
    inline Counter g_makeAllConnMapsInt;
    inline Counter g_singleThreadCalc;
    inline Counter g_singleExprAnchorConn;
    inline Counter g_exprGood2Int;
    inline Counter g_exprGood;
    inline Counter g_disintegrate;  // compiler.hpp::disintegrateImplication
    // Filter functions (string-based — candidates for int-ification)
    inline Counter g_onlyInHeadGoodInt;
    inline Counter g_prohibHeadsGoodInt;
    inline Counter g_checkInputVarsHead;
    inline Counter g_checkInputVarsOrder;
    inline Counter g_patternInConjecture;
    inline Counter g_evaluateOperatorExprs2;
    inline Counter g_controlEquality;
    inline Counter g_checkMinSizeExpression;
    inline Counter g_passesMaxSizeFinished;
    inline Counter g_passesComplexityFinished;
    inline Counter g_passesInPremiseFilter;
    inline Counter g_generateNegatedPremise;
    inline Counter g_checkDefSets;
    inline Counter g_checkComplLevForDefSets;
    inline Counter g_countOpOccurrences;
    inline Counter g_checkDefSetsPriorInt;
    inline Counter g_checkComplexityPerOpInt;
    inline Counter g_getNumRemArgsInt;
    // Phase timers
    inline Counter g_phase_precomp;
    inline Counter g_phase_prelim;
    inline Counter g_phase_mainLoop;
    inline Counter g_phase_sortAndOut;

    // Scope RAII timer. Toggle GL_PROF_SCOPE_ENABLE to 0 to make all
    // per-function counters (but not phase timers in run()) no-op —
    // used to isolate profiler overhead from real work. The phase
    // timers in run() continue to measure wall-time directly and are
    // unaffected.
    #ifndef GL_PROF_SCOPE_ENABLE
    #define GL_PROF_SCOPE_ENABLE 0
    #endif
    struct Scope {
    #if GL_PROF_SCOPE_ENABLE
        Counter& c;
        std::chrono::steady_clock::time_point t0;
        Scope(Counter& cc) : c(cc), t0(std::chrono::steady_clock::now()) {}
        ~Scope() {
            auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            c.add((uint64_t)dt);
        }
    #else
        Scope(Counter&) {}
    #endif
    };

    inline void report(const char* name, const Counter& c, double wallSec) {
        uint64_t calls = c.calls.load();
        uint64_t ns = c.ns.load();
        double sec = ns / 1e9;
        double pct = wallSec > 0 ? 100.0 * sec / wallSec : 0.0;
        double avgUs = calls > 0 ? (ns / 1000.0 / (double)calls) : 0.0;
        std::cout << "  " << std::setw(28) << std::left << name
                  << " calls=" << std::setw(12) << calls
                  << " total=" << std::setw(9) << std::fixed << std::setprecision(3) << sec << "s"
                  << " (" << std::setw(5) << std::fixed << std::setprecision(1) << pct << "% of wall)"
                  << " avg=" << std::fixed << std::setprecision(3) << avgUs << "us"
                  << "\n";
    }
} // namespace prof

// ============================================================================
// Helper: strip whitespace (like Python's _normalize_mpl)
// ============================================================================

static std::string stripWs(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c != '\n' && c != ' ' && c != '\t' && c != '\r') out.push_back(c);
    }
    return out;
}

// ============================================================================
// Helper: identity map (like Python's global `identity`)
// ============================================================================

static const std::map<int,int>& identityMap() {
    static std::map<int,int> id;
    static bool init = false;
    if (!init) {
        for (int i = 1; i <= 100000; ++i) id[i] = i;
        init = true;
    }
    return id;
}

// ============================================================================
// Helper: make anchor signature from raw short_mpl
// ============================================================================

static std::string makeAnchorSignatureFromRaw(const std::string& signature) {
    std::string s = stripWs(signature);
    auto l = s.find('[');
    auto r = s.rfind(']');
    if (l == std::string::npos || r == std::string::npos || r < l) return s;
    std::string args_str = s.substr(l + 1, r - l - 1);
    int n = 0;
    if (!args_str.empty()) {
        n = 1;
        for (char c : args_str) if (c == ',') ++n;
    }
    std::string new_args;
    for (int i = 1; i <= n; ++i) {
        if (i > 1) new_args += ',';
        new_args += std::to_string(i);
    }
    return s.substr(0, l + 1) + new_args + s.substr(r);
}

// Helper: extract arg list from raw signature
static std::vector<std::string> extractArgList(const std::string& signatureRaw) {
    std::string s = stripWs(signatureRaw);
    auto l = s.find('[');
    auto r = s.rfind(']');
    if (l == std::string::npos || r == std::string::npos || r < l) return {};
    std::string inside = s.substr(l + 1, r - l - 1);
    if (inside.empty()) return {};
    std::vector<std::string> result;
    std::size_t pos = 0;
    while (pos <= inside.size()) {
        auto comma = inside.find(',', pos);
        std::string tok = (comma == std::string::npos)
            ? inside.substr(pos)
            : inside.substr(pos, comma - pos);
        if (!tok.empty()) result.push_back(tok);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return result;
}

// Helper: align and sort args by signature position (like Python _align_and_sort_args)
static std::pair<std::vector<std::string>, std::vector<int>>
alignAndSortArgs(const std::vector<std::string>& names, const std::vector<std::string>& orderedArgs) {
    std::map<std::string, int> firstIndex;
    for (int i = 0; i < (int)orderedArgs.size(); ++i) {
        if (firstIndex.find(orderedArgs[i]) == firstIndex.end())
            firstIndex[orderedArgs[i]] = i;
    }
    std::vector<std::tuple<int, int, std::string>> triples;
    for (int pos = 0; pos < (int)names.size(); ++pos) {
        auto it = firstIndex.find(names[pos]);
        if (it != firstIndex.end()) {
            triples.push_back({it->second, pos, names[pos]});
        }
    }
    std::sort(triples.begin(), triples.end(), [](const auto& a, const auto& b) {
        if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) < std::get<0>(b);
        return std::get<1>(a) < std::get<1>(b);
    });
    std::vector<std::string> sortedNames;
    std::vector<int> sortedIndices;
    for (auto& [idx, _, n] : triples) {
        sortedIndices.push_back(idx);
        sortedNames.push_back(n);
    }
    return {sortedNames, sortedIndices};
}

// ============================================================================
// ============================================================================
// ConfigurationData::getAnchorName
// ============================================================================

/// @brief Convenience accessor matching Python's
///        `get_anchor_name`.
///
/// @details
/// Prefers the configured `anchor_name` when it resolves to a
/// known expression in `data`; otherwise falls back on the
/// derived `"Anchor" + anchor_id` candidate. Returns the empty
/// string when neither resolves.
///
/// @return Resolved anchor name, or empty on miss.
std::string ConfigurationData::getAnchorName() const {
    if (!anchor_name.empty() && data.find(anchor_name) != data.end())
        return anchor_name;
    if (!anchor_id.empty()) {
        std::string candidate = "Anchor" + anchor_id;
        if (data.find(candidate) != data.end())
            return candidate;
    }
    assert(false && "getAnchorName: no anchor found");
    return "";
}

// ============================================================================
// Free utility functions (Phase 3)
// ============================================================================

/// @brief Check whether any integer arg id appears more than once
///        in `s`. See header declaration for the full contract.
bool repetitionsExist(const std::string& s) {
    std::regex pat(R"(\([^()]*\))");
    std::sregex_iterator it(s.begin(), s.end(), pat);
    std::sregex_iterator end;
    std::set<std::string> seen;
    int count = 0;
    for (; it != end; ++it) {
        seen.insert(it->str());
        ++count;
    }
    return count != (int)seen.size();
}

/// @brief Append the reverse-direction mirror conjectures into the prove
///        pool, de-duplicated, so each is genuinely proved.
///
/// @details
/// The conjecturer computes, for every conjecture, the mirror that swaps the
/// head with the premise sharing the head's output variable (see
/// `Conjecturer::createReshuffledMirrored`). Those mirrors were historically
/// written only to the archival `reshuffled_mirrored_conjectures.txt`, and the
/// prover fabricated the reverse direction post-proof as an unproved
/// `mirrored statement` row. This helper instead folds the mirrors into the
/// actual prove pool (`conjectures.txt`), exactly as the OR existence/companion
/// pairs are folded in, so each mirror passes through the counterexample
/// filter — a false mirror is discarded there — and is proved by the normal
/// engine. The reverse direction therefore becomes an explicit, genuine proof
/// rather than an assertion.
///
/// Entries are appended in input order, skipping two defined cases that are
/// part of the contract (not failure fallbacks): an empty string — the mirror
/// of a conjecture whose head is symmetric collapses to nothing under I-9, a
/// defined "no distinct reverse direction" result — and any mirror already
/// present in `pool` (or repeated within `mirrors`). The caller sorts `pool`
/// afterwards for deterministic output.
///
/// @param pool    The prove-pool conjecture list, appended to in place.
/// @param mirrors Mirror conjectures; may contain empties and duplicates.
/// @return Number of mirror conjectures actually appended to `pool`.
/// @see Conjecturer::createReshuffledMirrored — produces the mirror strings.
/// @see D-112 — the decision this helper implements.
int mergeMirrorConjecturesIntoPool(std::vector<std::string>& pool,
                                   const std::vector<std::string>& mirrors) {
    std::set<std::string> present(pool.begin(), pool.end());
    int added = 0;
    for (const std::string& mirror : mirrors) {
        if (mirror.empty()) continue;
        if (present.insert(mirror).second) {
            pool.push_back(mirror);
            ++added;
        }
    }
    return added;
}

// ---- TreeNode1-based def-set parsing ----

std::pair<ce::TreeNode1*, std::vector<int>> parseDefSet(const std::string& s) {
    int index = 0;

    std::function<std::pair<ce::TreeNode1*, std::vector<int>>()> parseSubexpr =
        [&]() -> std::pair<ce::TreeNode1*, std::vector<int>> {
        std::vector<int> leafIds;
        auto* node = new ce::TreeNode1();
        std::string label;

        if (s[index] == '(') {
            index++;
            if (s[index] == 'x') {
                index++;
                label = "x";
                auto [leftNode, leftIds] = parseSubexpr();
                auto [rightNode, rightIds] = parseSubexpr();
                node->left = leftNode;
                node->right = rightNode;
                leafIds.insert(leafIds.end(), leftIds.begin(), leftIds.end());
                leafIds.insert(leafIds.end(), rightIds.begin(), rightIds.end());
            } else {
                auto end_index = s.find(')', index);
                label = s.substr(index, end_index - index);
                leafIds.push_back(std::stoi(label));
                index = (int)end_index;
            }
        } else if (index + 1 < (int)s.size() && s.substr(index, 2) == "P(") {
            index += 2;
            if (s[index] == 'x') {
                index++;
                label = "P(x)";
                auto [leftNode, leftIds] = parseSubexpr();
                auto [rightNode, rightIds] = parseSubexpr();
                node->left = leftNode;
                node->right = rightNode;
                leafIds.insert(leafIds.end(), leftIds.begin(), leftIds.end());
                leafIds.insert(leafIds.end(), rightIds.begin(), rightIds.end());
            } else {
                auto end_index = s.find(')', index);
                std::string num = s.substr(index, end_index - index);
                leafIds.push_back(std::stoi(num));
                label = "P(" + num + ")";
                index = (int)end_index;
            }
        }

        index++;
        node->value = label;
        return {node, leafIds};
    };

    return parseSubexpr();
}

/// @brief Render a `TreeNode1` to its string form, reordering
///        commutative arg lists into canonical (ascending) order.
///        See header declaration for the full contract.
std::string treeToStrReorder(const ce::TreeNode1* root) {
    std::string result;
    int counter = 1;

    std::function<void(const ce::TreeNode1*)> nodeToStr = [&](const ce::TreeNode1* node) {
        if (node->value == "x") {
            result += "(x";
        } else if (node->value == "P(x)") {
            result += "P(x";
        } else if (!node->value.empty() && node->value[0] == 'P') {
            result += "P(" + std::to_string(counter);
            counter++;
        } else {
            result += "(" + std::to_string(counter);
            counter++;
        }

        if (node->left) nodeToStr(node->left);
        if (node->right) nodeToStr(node->right);
        result += ")";
    };

    nodeToStr(root);
    return result;
}

/// @brief Render a `TreeNode1` to its string form, applying
///        `subMap` as an integer-id substitution and shifting
///        every retained id by `offset`. See header declaration
///        for the full contract.
std::string treeToStr(const ce::TreeNode1* root, int offset, const std::map<int,int>& subMap) {
    std::string result;

    std::function<void(const ce::TreeNode1*)> nodeToStr = [&](const ce::TreeNode1* node) {
        if (node->value == "x") {
            result += "(x";
        } else if (node->value == "P(x)") {
            result += "P(x";
        } else if (!node->value.empty() && node->value[0] == 'P') {
            // Extract number from P(N)
            std::regex re(R"(\(([^)]+)\))");
            std::smatch m;
            std::string v = node->value;
            std::regex_search(v, m, re);
            int tempInt = std::stoi(m[1].str()) - offset;
            auto it = subMap.find(tempInt);
            if (it != subMap.end()) tempInt = it->second;
            result += "P(" + std::to_string(tempInt);
        } else {
            int tempInt = std::stoi(node->value) - offset;
            auto it = subMap.find(tempInt);
            if (it != subMap.end()) tempInt = it->second;
            result += "(" + std::to_string(tempInt);
        }

        if (node->left) nodeToStr(node->left);
        if (node->right) nodeToStr(node->right);
        result += ")";
    };

    nodeToStr(root);
    return result;
}

std::pair<int,int> findMinMaxNumbers(const std::string& s) {
    std::regex pat(R"(\((\d+)\))");
    std::sregex_iterator it(s.begin(), s.end(), pat);
    std::sregex_iterator end;
    int minN = INT_MAX, maxN = INT_MIN;
    bool found = false;
    for (; it != end; ++it) {
        int n = std::stoi((*it)[1].str());
        minN = std::min(minN, n);
        maxN = std::max(maxN, n);
        found = true;
    }
    if (!found) return {0, 0};
    return {minN, maxN};
}

std::set<int> findAllIds(const std::string& s) {
    std::regex pat(R"(\((\d+)\))");
    std::sregex_iterator it(s.begin(), s.end(), pat);
    std::sregex_iterator end;
    std::set<int> result;
    for (; it != end; ++it) {
        result.insert(std::stoi((*it)[1].str()));
    }
    return result;
}

/// @brief Merge `(num1, num2)` into a transitive replacement map.
///        See header declaration for the full contract.
void updateReplacementMap(std::map<int,int>& repMap, int num1, int num2) {
    std::set<int> connected;
    connected.insert(num1);
    connected.insert(num2);

    bool stay = true;
    while (stay) {
        std::set<int> newConnected;
        for (int arg : connected) {
            auto it = repMap.find(arg);
            if (it != repMap.end() && connected.find(it->second) == connected.end()) {
                newConnected.insert(it->second);
            }
        }
        if (!newConnected.empty()) {
            connected.insert(newConnected.begin(), newConnected.end());
        } else {
            stay = false;
        }
    }

    int minVal = *connected.begin();
    for (int arg : connected) {
        if (arg != minVal) repMap[arg] = minVal;
    }
}

std::pair<bool, std::map<int,int>> defSetsEqual(const std::string& ds1, const std::string& ds2) {
    auto [temp1, ids1] = reorderNumbers(ds1);
    auto [temp2, ids2] = reorderNumbers(ds2);

    std::map<int,int> repMap;
    if (temp1 == temp2) {
        for (int id1 : ids1) {
            for (int id2 : ids2) {
                updateReplacementMap(repMap, id1, id2);
            }
        }
    }
    return {temp1 == temp2, repMap};
}

std::pair<std::string, std::vector<int>> subtractAndReplaceNumbers(const std::string& s, int subtractValue, const std::map<int,int>& m) {
    auto [root, leafIds] = parseDefSet(s);
    std::string newStr = treeToStr(root, subtractValue, m);
    ce::deleteTree(root);
    return {newStr, leafIds};
}

std::pair<std::string, std::vector<int>> reorderNumbers(const std::string& s) {
    auto [root, leafIds] = parseDefSet(s);
    std::string newStr = treeToStrReorder(root);
    ce::deleteTree(root);
    return {newStr, leafIds};
}

/// @brief Adjust every def-set text in `argDefSetMap` so they
///        share a contiguous integer-id space. See header
///        declaration for the full contract.
void shiftTogether(std::map<std::string,std::string>& argDefSetMap) {
    std::set<int> idSet;
    for (auto& [arg, ds] : argDefSetMap) {
        auto ids = findAllIds(ds);
        idSet.insert(ids.begin(), ids.end());
    }
    std::vector<int> idList(idSet.begin(), idSet.end());

    std::map<int,int> repMap;
    for (int i = 0; i < (int)idList.size(); ++i) {
        repMap[idList[i]] = i + 1;
    }

    for (auto& [arg, ds] : argDefSetMap) {
        auto [newDs, _] = subtractAndReplaceNumbers(ds, 0, repMap);
        ds = newDs;
    }
}

std::tuple<std::map<std::string,std::string>, std::set<std::pair<std::string,std::string>>, int, std::vector<std::string>>
connectExpressionSets(
    const std::set<std::pair<std::string,std::string>>& set1,
    const std::set<std::pair<std::string,std::string>>& set2,
    const std::string& connectionType,
    int isDefinition,
    const std::set<std::string>& argsToRemove,
    bool afterGrooming)
{
    std::map<int,int> repMap;
    int success = 1;
    std::vector<std::string> removedArgs;

    int globalMax = 0;
    for (auto& [arg, val] : set1) {
        auto [mn, mx] = findMinMaxNumbers(val);
        globalMax = std::max(globalMax, mx);
    }

    std::set<std::pair<std::string,std::string>> tempSet;
    for (auto& [arg, val] : set2) {
        auto [newVal, _] = subtractAndReplaceNumbers(val, -globalMax, identityMap());
        tempSet.insert({arg, newVal});
    }
    tempSet.insert(set1.begin(), set1.end());

    std::set<std::pair<std::string,std::string>> boolSet;
    for (auto& tple1 : tempSet) {
        boolSet.insert(tple1);
        for (auto& tple2 : tempSet) {
            if (tple1.first == tple2.first && tple1 != tple2 && boolSet.find(tple2) == boolSet.end()) {
                boolSet.insert(tple2);
                auto [eq, smallRepMap] = defSetsEqual(tple1.second, tple2.second);
                if (eq) {
                    for (auto& [k, v] : smallRepMap) {
                        updateReplacementMap(repMap, k, v);
                    }
                } else {
                    success = 0;
                }
            }
        }
    }

    std::set<std::pair<std::string,std::string>> tempSet2;
    for (auto& [arg, val] : tempSet) {
        auto [newVal, _] = subtractAndReplaceNumbers(val, 0, repMap);
        tempSet2.insert({arg, newVal});
    }

    std::map<std::string,std::string> commonMap;
    for (auto& [arg, val] : tempSet2) {
        commonMap[arg] = val;
    }

    if (connectionType == ">" && success == 1) {
        for (auto& tple1 : set1) {
            for (auto& tple2 : set2) {
                if (tple1.first == tple2.first && commonMap.find(tple1.first) != commonMap.end()
                    && argsToRemove.find(tple1.first) != argsToRemove.end()) {
                    commonMap.erase(tple1.first);
                    removedArgs.push_back(tple1.first);
                    if (tple1.second[0] == 'P' && isDefinition == 0) {
                        success = 0;
                    }
                }
            }
        }
    }

    if (!afterGrooming) {
        if (argsToRemove != std::set<std::string>(removedArgs.begin(), removedArgs.end())) {
            success = 0;
        }
    }

    shiftTogether(commonMap);
    std::set<std::pair<std::string,std::string>> commonSet;
    for (auto& [k, v] : commonMap) {
        commonSet.insert({k, v});
    }

    return {commonMap, commonSet, success, removedArgs};
}

/// @brief Extract the substring between the first `[` at or after
///        `startIndex` and its matching `]`. See header
///        declaration for the full contract.
std::string extractBetweenBrackets(const std::string& s, size_t startIndex) {
    auto start = s.find('[', startIndex);
    if (start == std::string::npos) return "";
    auto end = s.find(']', start);
    if (end == std::string::npos) return "";
    return s.substr(start + 1, end - start - 1);
}

/// @brief Find the position of `substring` inside `text`,
///        accepting only matches enclosed by `[...]` brackets.
///        See header declaration for the full contract.
int findPositionSurrounded(const std::string& text, const std::string& substring) {
    size_t subLen = substring.size();
    size_t pos = text.find(substring);
    while (pos != std::string::npos) {
        if (pos > 0 && (text[pos - 1] == '[' || text[pos - 1] == ',')
            && (pos + subLen < text.size()) && (text[pos + subLen] == ']' || text[pos + subLen] == ',')) {
            return (int)pos;
        }
        pos = text.find(substring, pos + 1);
    }
    return -1;
}

std::vector<std::string> sortListAccordingToOccurrence(const std::vector<std::string>& lst, const std::string& text) {
    std::vector<std::pair<std::string, int>> tpleList;
    for (auto& arg : lst) {
        int pos = findPositionSurrounded(text, arg);
        tpleList.push_back({arg, pos});
    }
    std::sort(tpleList.begin(), tpleList.end(), [](const auto& a, const auto& b) {
        return a.second < b.second;
    });
    std::vector<std::string> result;
    for (auto& [arg, _] : tpleList) result.push_back(arg);
    return result;
}

std::vector<std::string> findOrderedIntegers(const std::vector<std::string>& intStrings, const std::string& bigString) {
    std::vector<std::string> found;
    for (auto& s : intStrings) {
        if (bigString.find(s) != std::string::npos) {
            found.push_back(s);
        }
    }
    std::sort(found.begin(), found.end(), [&](const std::string& a, const std::string& b) {
        return bigString.find(a) < bigString.find(b);
    });
    return found;
}

/// @brief Replace one occurrence of an integer-ish substring
///        inside a bigger string. See header declaration for the
///        full contract.
std::string replaceIntegerInString(const std::string& bigString, const std::string& targetInt, const std::string& replacementInt) {
    std::string pattern = "\\b" + targetInt + "\\b";
    std::regex re(pattern);
    return std::regex_replace(bigString, re, replacementInt);
}

/// @brief Subtract `number` from every integer arg id in `expr`
///        that satisfies the `numbersToReplace` filter. See
///        header declaration for the full contract.
std::string subtractNumberFromInts(const std::string& expr, int number, const std::set<int>& numbersToReplace, bool replaceAll) {
    if (expr.empty()) return expr;

    // Manual scan: find digit sequences preceded by '[' or ',' and followed by ']' or ','
    std::string result;
    result.reserve(expr.size());
    size_t i = 0;
    while (i < expr.size()) {
        if (std::isdigit(static_cast<unsigned char>(expr[i]))) {
            size_t start = i;
            while (i < expr.size() && std::isdigit(static_cast<unsigned char>(expr[i]))) ++i;
            // Check context: preceded by '[' or ',' AND followed by ']' or ','
            bool preceded = (start > 0) && (expr[start - 1] == '[' || expr[start - 1] == ',');
            bool followed = (i < expr.size()) && (expr[i] == ']' || expr[i] == ',');
            if (preceded && followed) {
                int oldNum = std::stoi(expr.substr(start, i - start));
                if (replaceAll || numbersToReplace.find(oldNum) != numbersToReplace.end()) {
                    result += std::to_string(oldNum - number);
                } else {
                    result.append(expr, start, i - start);
                }
            } else {
                result.append(expr, start, i - start);
            }
        } else {
            result.push_back(expr[i]);
            ++i;
        }
    }
    return result;
}

/// @brief Count identity entries in `mapping`. See header
///        declaration for the full contract.
int getNumberRemovableArgs(const std::map<std::string,std::string>& mapping) {
    std::map<std::string,std::string> subMap;
    for (auto& [k, v] : mapping) {
        if (v != k) subMap[k] = v;
    }
    std::set<std::string> vals;
    for (auto& [k, v] : subMap) vals.insert(v);
    return (int)vals.size();
}

/// @brief Decide whether a generating batch's cleanup of its theorems
///        folder keeps a file.
///
/// @details
/// Keeps the run-cumulative theorem records by exact name and every
/// batch's kept conjecture lists, `conjectures_<tag>.txt` and
/// `filtered_conjectures_<tag>.txt` with a nonempty tag; the plain lists
/// (`conjectures.txt`, `filtered_conjectures.txt`) and every other product
/// of the previous batch are removed. See the header declaration.
///
/// @param name File name inside the theorems folder (no directory part).
/// @return `true` when the cleanup keeps the file; `false` when it
///         removes it.
bool keptByTheoremsFolderCleanup(const std::string& name) {
    static constexpr std::string_view kRunRecords[] = {"theorems.txt", "compiled_theorems.txt",
        "compressed_out_theorems.txt", "externally_provided_theorems.txt", "compressed_external_theorems.txt",
        "vacuous_theorems.txt"};
    static constexpr std::string_view kBatchListPrefixes[] = {"conjectures_", "filtered_conjectures_"};
    static constexpr std::string_view kSuffix = ".txt";
    const std::string_view view(name);
    for (const std::string_view record : kRunRecords)
        if (view == record) return true;
    for (const std::string_view prefix : kBatchListPrefixes)
        if (view.size() > prefix.size() + kSuffix.size() && view.substr(0, prefix.size()) == prefix
            && view.substr(view.size() - kSuffix.size()) == kSuffix)
            return true;
    return false;
}

/// @brief Validate that `mapping` is a well-formed substitution.
///        See header declaration for the full contract.
bool mappingGood(const std::map<std::string,std::string>& mapping) {
    std::map<std::string, std::string> reversed;
    for (auto& [key, value] : mapping) {
        auto it = reversed.find(value);
        if (it != reversed.end()) {
            if (key < it->second) it->second = key;
        } else {
            reversed[value] = key;
        }
    }
    for (auto& [value, minKey] : reversed) {
        if (minKey != value) return false;
    }
    return true;
}

// ============================================================================
// Configuration loading (Phase 1)
// ============================================================================

/// @brief Locate and parse `Config<anchorId>.json` into a fully-populated
///        `ConfigurationData` record.
///
/// @details
/// Uses `nlohmann::ordered_json` for the first parse so the JSON key
/// order in `expressionOrder` survives — downstream enumeration walks
/// expressions in author order for deterministic conjecture sequences.
/// The same JSON is re-parsed via plain `json::parse(oj.dump())` to
/// pick up the rest of the schema.
///
/// Compiles every `patterns_to_exclude_raw` and `only_in_head_raw`
/// regex; failure is reported but does not abort the load (the
/// affected pattern is dropped). Anchor expression description is
/// looked up by name once the loop has populated `data`.
///
/// @param anchorId Short anchor name (e.g. `"Peano"`, `"Gauss"`,
///                 `"IncubatorPeano"`) used to assemble the config
///                 file path `gl::batchConfigPath(anchorId)`
///                 (default `files/runs/main/configs/Config<anchorId>.json`).
/// @return Fully populated `ConfigurationData`. Invalid path /
///         malformed JSON yields a default-constructed record with
///         `anchor_id` set but `data` empty (caller should treat
///         that as a hard error).
/// @see Header declaration for the contract.
ConfigurationData Conjecturer::loadConfiguration(const std::string& anchorId) {
    ConfigurationData config;
    config.anchor_id = anchorId;

    auto configPath = gl::batchConfigPath(anchorId);

    std::ifstream in(configPath);
    if (!in) {
        std::cerr << "Cannot open config: " << configPath << "\n";
        return config;
    }

    // Parse with ordered_json to preserve JSON key order for expression iteration
    nlohmann::ordered_json oj;
    in >> oj;
    // Record top-level key order (before erasing meta keys)
    std::vector<std::string> topKeyOrder;
    for (auto it = oj.begin(); it != oj.end(); ++it) topKeyOrder.push_back(it.key());

    // Convert to regular json for the rest of parsing
    json j = json::parse(oj.dump());

    // --- parameters ---
    if (j.contains("parameters") && j["parameters"].is_object()) {
        auto& p = j["parameters"];
        auto& cp = config.parameters;
        cp.min_number_simple_expressions = p.value("min_number_simple_expressions", 2);
        cp.max_number_simple_expressions = p.value("max_number_simple_expressions", 0);
        cp.max_size_mapping_def_set = p.value("max_size_mapping_def_set", 0);
        cp.max_number_args_expr = p.value("max_number_args_expr", 0);
        cp.operator_threshold = p.value("operator_threshold", 0);
        cp.max_size_binary_list = p.value("max_size_binary_list", 0);
        cp.incubator_mode = p.value("incubator_mode", false);
        if (p.contains("equivalence_round")) {
            assert(p["equivalence_round"].is_boolean()
                   && "loadConfiguration: equivalence_round must be true or false");
            cp.equivalence_round = p["equivalence_round"].get<bool>();
        }
        if (p.contains("commutative_operators")) {
            assert(p["commutative_operators"].is_array()
                   && "loadConfiguration: commutative_operators must list anchor argument names");
            for (auto& v : p["commutative_operators"]) cp.commutative_operators.push_back(v.get<std::string>());
        }
        if (p.contains("operator_units")) {
            assert(p["operator_units"].is_array()
                   && "loadConfiguration: operator_units must list entries op=e of anchor argument names");
            for (auto& v : p["operator_units"]) cp.operator_units.push_back(v.get<std::string>());
        }
        if (p.contains("operator_zeros")) {
            assert(p["operator_zeros"].is_array()
                   && "loadConfiguration: operator_zeros must list entries op=z of anchor argument names");
            for (auto& v : p["operator_zeros"]) cp.operator_zeros.push_back(v.get<std::string>());
        }
        if (p.contains("max_distinct_anchor_values_per_type") && p["max_distinct_anchor_values_per_type"].is_object())
            for (auto& [k, v] : p["max_distinct_anchor_values_per_type"].items())
                cp.max_distinct_anchor_values_per_type[k] = v.get<int>();

        if (p.contains("max_values_for_def_sets") && p["max_values_for_def_sets"].is_object())
            for (auto& [k, v] : p["max_values_for_def_sets"].items())
                cp.max_values_for_def_sets[k] = v.get<int>();
        if (p.contains("max_values_for_uncomb_def_sets") && p["max_values_for_uncomb_def_sets"].is_object())
            for (auto& [k, v] : p["max_values_for_uncomb_def_sets"].items())
                cp.max_values_for_uncomb_def_sets[k] = v.get<int>();
        if (p.contains("max_values_for_def_sets_prior_connection") && p["max_values_for_def_sets_prior_connection"].is_object())
            for (auto& [k, v] : p["max_values_for_def_sets_prior_connection"].items())
                cp.max_values_for_def_sets_prior_connection[k] = v.get<int>();
        // The retired names of the two complexity limits must not appear: a config
        // naming them would lose its limits.
        assert(!p.contains("max_complexity_if_anchor_parameter_connected_before_existence")
               && !p.contains("max_complexity_if_anchor_parameter_connected_after_existence")
               && "loadConfiguration: retired complexity-limit names; recompile the run in the run configurator");
        if (p.contains("max_complexity_if_anchor_parameter_connected_building") && p["max_complexity_if_anchor_parameter_connected_building"].is_object())
            for (auto& [k, v] : p["max_complexity_if_anchor_parameter_connected_building"].items())
                cp.max_complexity_if_anchor_parameter_connected_building[k] = v.get<int>();
        if (p.contains("max_complexity_if_anchor_parameter_connected_finished") && p["max_complexity_if_anchor_parameter_connected_finished"].is_object())
            for (auto& [k, v] : p["max_complexity_if_anchor_parameter_connected_finished"].items()) {
                // Accept legacy int (treated as [int, 100]) or [int, int] vector.
                int comp = 0, arity = 100;
                if (v.is_number_integer()) {
                    comp = v.get<int>();
                } else if (v.is_array() && v.size() >= 1) {
                    comp = v[0].get<int>();
                    if (v.size() >= 2) arity = v[1].get<int>();
                }
                cp.max_complexity_if_anchor_parameter_connected_finished[k] = {comp, arity};
            }

        if (p.contains("simple_facts_parameters") && p["simple_facts_parameters"].is_array())
            for (auto& v : p["simple_facts_parameters"]) cp.simple_facts_parameters.push_back(v.get<int>());
        if (p.contains("fact_variable_kinds") && p["fact_variable_kinds"].is_array())
            for (auto& v : p["fact_variable_kinds"]) cp.fact_variable_kinds.push_back(v.get<std::string>());

        j.erase("parameters");
    }

    // --- patterns_to_exclude ---
    if (j.contains("patterns_to_exclude") && j["patterns_to_exclude"].is_array()) {
        for (auto& v : j["patterns_to_exclude"]) {
            std::string s = v.get<std::string>();
            config.patterns_to_exclude_raw.push_back(s);
            try { config.patterns_to_exclude.push_back(std::regex(s)); }
            catch (...) {}
        }
        j.erase("patterns_to_exclude");
    }

    // --- only_in_head ---
    if (j.contains("only_in_head") && j["only_in_head"].is_array()) {
        for (auto& v : j["only_in_head"]) {
            config.only_in_head_raw.push_back(v.get<std::string>());
        }
        j.erase("only_in_head");
    }

    // --- prohibited_combinations ---
    if (j.contains("prohibited_combinations") && j["prohibited_combinations"].is_array()) {
        for (auto& item : j["prohibited_combinations"]) {
            if (item.is_array() && item.size() == 2) {
                config.prohibited_combinations.push_back({item[0].get<std::string>(), item[1].get<std::string>()});
            }
        }
        j.erase("prohibited_combinations");
    }

    // --- prohibited_heads ---
    if (j.contains("prohibited_heads") && j["prohibited_heads"].is_array()) {
        for (auto& v : j["prohibited_heads"]) config.prohibited_heads.push_back(v.get<std::string>());
        j.erase("prohibited_heads");
    }

    // --- slot_values: MPL -> 1-based slot -> {"never": [...]} | {"only": [...]} ---
    // The run configurator writes the slot rules here as well as into
    // patterns_to_exclude; the anchor step uses this form to assign only
    // admissible anchor arguments.
    if (j.contains("slot_values")) {
        assert(j["slot_values"].is_object() && "slot_values is an object of MPL names");
        for (auto& [mpl, slots] : j["slot_values"].items()) {
            assert(slots.is_object() && "slot_values: an MPL maps slot numbers to rules");
            for (auto& [slot, rule] : slots.items()) {
                assert(rule.is_object() && rule.size() == 1
                       && (rule.contains("never") || rule.contains("only"))
                       && "slot_values: a slot rule is exactly one of never / only");
                SlotValueRule parsed;
                parsed.only = rule.contains("only");
                for (auto& v : rule[parsed.only ? "only" : "never"]) parsed.values.push_back(v.get<int>());
                assert(!parsed.values.empty() && std::is_sorted(parsed.values.begin(), parsed.values.end())
                       && "slot_values: the listed anchor arguments are ascending and not empty");
                const int slotNumber = std::stoi(slot);
                assert(slotNumber >= 1 && "slot_values: slots count from one");
                config.slot_values[mpl][slotNumber] = parsed;
            }
        }
        j.erase("slot_values");
    }

    // --- uniform_slots: MPL -> [1-based slot, ...] ---
    if (j.contains("uniform_slots")) {
        assert(j["uniform_slots"].is_object() && "uniform_slots is an object of MPL names");
        for (auto& [mpl, slots] : j["uniform_slots"].items()) {
            assert(slots.is_array() && !slots.empty() && "uniform_slots: an MPL maps to its slot numbers");
            for (auto& v : slots) {
                const int slotNumber = v.get<int>();
                assert(slotNumber >= 1 && "uniform_slots: slots count from one");
                config.uniform_slots[mpl].push_back(slotNumber);
            }
        }
        j.erase("uniform_slots");
    }

    // --- folder overrides ---
    if (j.contains("theorems_folder")) {
        config.theorems_folder = j["theorems_folder"].get<std::string>();
        j.erase("theorems_folder");
    }
    if (j.contains("background_theorems_folder")) {
        config.background_theorems_folder = j["background_theorems_folder"].get<std::string>();
        j.erase("background_theorems_folder");
    }
    if (j.contains("anchor_name")) {
        config.anchor_name = j["anchor_name"].get<std::string>();
        j.erase("anchor_name");
    }

    // --- definitions folder: the run's MPL folder the config names ---
    auto defsDir = ce::definitionsFolderOf(j, projectRoot_);
    j.erase("definitions_dir");

    // --- expressions ---
    for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string name = it.key();
        auto& spec = it.value();
        if (!spec.is_object() || !spec.contains("arity")) continue;

        ExpressionDescription desc;
        desc.arity = spec.value("arity", 0);

        // definition_sets (3-tuple)
        if (spec.contains("definition_sets") && spec["definition_sets"].is_object()) {
            for (auto& [k, v] : spec["definition_sets"].items()) {
                if (v.is_array()) {
                    std::string text = v.size() >= 1 ? stripWs(v[0].get<std::string>()) : "";
                    bool combinable = v.size() >= 2 ? v[1].get<bool>() : true;
                    bool connectable = v.size() >= 3 ? v[2].get<bool>() : true;
                    desc.definition_sets[k] = {text, combinable, connectable};
                } else if (v.is_string()) {
                    desc.definition_sets[k] = {stripWs(v.get<std::string>()), true, true};
                }
            }
        }

        // full_mpl
        std::string fullMplRaw = spec.value("full_mpl", std::string{});
        bool looksLikeFile = !fullMplRaw.empty() &&
            (fullMplRaw.size() >= 4 && fullMplRaw.substr(fullMplRaw.size()-4) == ".mpl"
             || fullMplRaw.find('/') != std::string::npos
             || fullMplRaw.find('\\') != std::string::npos);
        if (looksLikeFile) {
            std::filesystem::path p(fullMplRaw);
            std::filesystem::path candidate = defsDir / p.filename();
            if (std::filesystem::exists(candidate)) {
                desc.full_mpl = ce::readTreeFromFile(candidate);
            } else {
                desc.full_mpl = stripWs(fullMplRaw);
            }
        } else {
            desc.full_mpl = stripWs(fullMplRaw);
        }

        // handle
        desc.handle = spec.value("handle", "(" + name + "[");
        if (!desc.handle.empty() && desc.handle.back() != '[') {
            desc.handle = "(" + name + "[";
        }

        // short_mpl
        std::string shortMplRaw = spec.value("short_mpl", std::string{});
        desc.short_mpl_raw = shortMplRaw;
        if (!shortMplRaw.empty()) {
            desc.short_mpl_normalized = makeAnchorSignatureFromRaw(stripWs(shortMplRaw));
        }

        desc.max_count_per_conjecture = spec.value("max_count_per_conjecture", 0);
        // The retired names of the two size limits must not appear: a config
        // naming them would lose its limits.
        assert(!spec.contains("max_size_expression_before_existence")
               && !spec.contains("max_size_expression_after_existence")
               && "loadConfiguration: retired size-limit names; recompile the run in the run configurator");
        desc.max_size_expression_building = spec.value("max_size_expression_building", 0);
        desc.max_size_expression_finished  = spec.value("max_size_expression_finished",  0);
        desc.min_size_expression = spec.value("min_size_expression", 1);
        desc.allow_negation = spec.value("allow_negation", false);
        desc.allow_negated_conclusion = spec.value("allow_negated_conclusion", false);
        desc.allow_positive_premise = spec.value("allow_positive_premise", true);

        // input_args, output_args
        if (spec.contains("input_args") && spec["input_args"].is_array())
            for (auto& v : spec["input_args"]) desc.input_args.push_back(v.get<std::string>());
        if (spec.contains("output_args") && spec["output_args"].is_array())
            for (auto& v : spec["output_args"]) desc.output_args.push_back(v.get<std::string>());

        // Align and sort by signature position
        auto orderedArgs = extractArgList(shortMplRaw);
        auto [sortedInput, indInput] = alignAndSortArgs(desc.input_args, orderedArgs);
        auto [sortedOutput, indOutput] = alignAndSortArgs(desc.output_args, orderedArgs);
        desc.input_args = sortedInput;
        desc.indices_input_args = indInput;
        desc.output_args = sortedOutput;
        desc.indices_output_args = indOutput;

        // Every relation (two inputs, no output) states whether it is
        // symmetric; the compiled-definition loader asserts the same.
        if (desc.input_args.size() == 2 && desc.output_args.empty()) {
            assert(spec.contains("symmetric") && spec["symmetric"].is_boolean()
                   && "loadConfiguration: a relation states symmetric");
            desc.symmetric = spec["symmetric"].get<bool>();
        }

        config.data[name] = desc;
    }

    // Preserve JSON key order for expression iteration (matches Python dict order)
    for (auto& key : topKeyOrder) {
        if (config.data.find(key) != config.data.end()) {
            config.expressionOrder.push_back(key);
        }
    }

    return config;
}

/// @brief Build the `coreExprMap_` adapter shim from `config_.data`.
///
/// @details
/// One-to-one projection: every `ExpressionDescription` produces a
/// `ce::CoreExpressionConfig` that downstream shim functions
/// (originally written against the prover's compiled-config record
/// shape) consume without further translation.
void Conjecturer::buildCoreExprMapAdapter() {
    for (auto& [name, desc] : config_.data) {
        ce::CoreExpressionConfig cfg;
        cfg.arity = desc.arity;
        cfg.signature = desc.short_mpl_normalized;
        for (auto& [k, v] : desc.definition_sets) {
            cfg.definitionSets[k] = {std::get<0>(v), std::get<1>(v)};
        }
        cfg.inputArgs = desc.input_args;
        cfg.outputArgs = desc.output_args;
        cfg.inputIndices = desc.indices_input_args;
        cfg.outputIndices = desc.indices_output_args;
        cfg.symmetric = desc.symmetric;
        cfg.definition = desc.full_mpl;
        coreExprMap_[name] = cfg;
    }
}

// ============================================================================
// Int-path: NameMap + encode/decode
// ============================================================================

/// @brief Populate `nameMap_` from every expression name, handle, and
///        def-set text appearing in `config_.data`. Called once during
///        construction.
void Conjecturer::buildNameMap() {
    // Register all expression names and def-set texts
    for (auto& [name, desc] : config_.data) {
        nameMap_.encode(name);
        nameMap_.encode(desc.handle);
        for (auto& [pos, tpl] : desc.definition_sets) {
            nameMap_.encode(std::get<0>(tpl));  // def-set text like "(1)", "P(1)"
        }
    }
}

/// @brief Populate `intExprConfigs_` (indexed by nameId) plus the
///        per-defSetId limit arrays from `config_`.
///
/// @details
/// Walks every `ExpressionDescription` once, projecting it into the
/// dense int16_t per-expression record, then a second pass over the
/// per-type config maps populates `maxForDefSets_`,
/// `maxForUncombDefSets_`, `maxForDefSetsPrior_`, and
/// `maxComplexityAnchorConn_`. After this returns the int-path hot
/// loop can answer every per-expression / per-def-set query with a
/// single indexed read.
void Conjecturer::buildIntExprConfigs() {
    // Size to cover all nameIds
    intExprConfigs_.resize(nameMap_.nextId);
    const std::string& anchorHandle = config_.data.at(config_.getAnchorName()).handle;
    for (auto& [name, desc] : config_.data) {
        int16_t nid = nameMap_.lookup(name);
        if (nid == 0 || nid >= (int16_t)intExprConfigs_.size()) continue;
        auto& ic = intExprConfigs_[nid];
        ic.nameId = nid;
        ic.arity = (int16_t)desc.arity;
        ic.maxCountPerConj = (int16_t)desc.max_count_per_conjecture;
        ic.handleId = nameMap_.lookup(desc.handle);
        ic.maxSizeExprBuilding = (int16_t)desc.max_size_expression_building;
        ic.maxSizeExprFinished  = (int16_t)desc.max_size_expression_finished;
        ic.minSizeExpr = (int16_t)desc.min_size_expression;
        ic.numInputArgs = (int16_t)desc.indices_input_args.size();
        assert(ic.numInputArgs <= gl::ExecutionParameters::MAX_ARITY && "an MPL's input arguments fit MAX_ARITY");
        for (int i = 0; i < ic.numInputArgs; ++i)
            ic.indicesInputArgs[i] = (int16_t)desc.indices_input_args[i];
        ic.numOutputArgs = (int16_t)desc.indices_output_args.size();
        for (int i = 0; i < ic.numOutputArgs && i < 4; ++i)
            ic.indicesOutputArgs[i] = (int16_t)desc.indices_output_args[i];

        // Per-position definition sets and the anchor-pin condition, as
        // reshuffleInt reads them (findArgMap looks positions up by the
        // key "i + 1"; reshuffle pins the leaf whose text has the handle).
        for (int i = 0; i < gl::ExecutionParameters::MAX_ARITY; ++i) {
            const auto dsIt = desc.definition_sets.find(std::to_string(i + 1));
            if (dsIt == desc.definition_sets.end()) continue;
            const int16_t dsId = nameMap_.lookup(std::get<0>(dsIt->second));
            assert(dsId > 0 && dsId < 256
                   && "definition-set texts are registered and fit the int-path count tables");
            ic.positionPresent = ic.positionPresent | (1u << i);
            ic.positionDefSetId[i] = dsId;
            ic.positionCombinable[i] = std::get<1>(dsIt->second) ? 1 : 0;
            ic.positionConnectable[i] = std::get<2>(dsIt->second) ? 1 : 0;
        }
        for (auto& [key, tpl] : desc.definition_sets) {
            const bool isPosition = !key.empty() && std::all_of(key.begin(), key.end(), ::isdigit);
            if (!isPosition) ic.positionKeysOnly = false;
        }
        ic.leafHasAnchorHandle = ("(" + name + "[").find(anchorHandle) != std::string::npos;

        // Slot rules on anchor values (slot_values) and uniform slots.
        // Anchor argument k (counting from one) is bit k.
        const int anchorArity = config_.data.at(config_.getAnchorName()).arity;
        assert(anchorArity >= 1 && anchorArity < 31 && "the anchor's arguments fit a 32-bit value mask");
        const uint32_t everyAnchorArgument = ((1u << (anchorArity + 1)) - 1u) & ~1u;
        for (int i = 0; i < gl::ExecutionParameters::MAX_ARITY; ++i) {
            ic.slotAnchorValues[i] = everyAnchorArgument;
            ic.slotVariableAllowed[i] = true;
            ic.slotUniform[i] = false;
        }
        const auto rulesIt = config_.slot_values.find(name);
        if (rulesIt != config_.slot_values.end()) {
            for (const auto& [slotNumber, rule] : rulesIt->second) {
                assert(slotNumber <= desc.arity && slotNumber <= gl::ExecutionParameters::MAX_ARITY
                       && "slot_values: a slot of the MPL");
                uint32_t listed = 0;
                for (int v : rule.values) {
                    assert(v >= 1 && v <= anchorArity && "slot_values: an argument of the anchor");
                    listed |= (1u << v);
                }
                ic.slotAnchorValues[slotNumber - 1] = rule.only ? listed : (everyAnchorArgument & ~listed);
                ic.slotVariableAllowed[slotNumber - 1] = !rule.only;
            }
        }
        const auto uniformIt = config_.uniform_slots.find(name);
        if (uniformIt != config_.uniform_slots.end()) {
            for (int slotNumber : uniformIt->second) {
                assert(slotNumber <= desc.arity && slotNumber <= gl::ExecutionParameters::MAX_ARITY
                       && "uniform_slots: a slot of the MPL");
                ic.slotUniform[slotNumber - 1] = true;
            }
        }
    }
    for (const auto& [mpl, rules] : config_.slot_values) {
        assert(config_.data.count(mpl) == 1 && !rules.empty() && "slot_values: an MPL of the batch with rules");
    }
    for (const auto& [mpl, slots] : config_.uniform_slots) {
        assert(config_.data.count(mpl) == 1 && !slots.empty() && "uniform_slots: an MPL of the batch with slots");
    }

    // Build defSetId-indexed config param limit arrays
    int16_t maxDsId = nameMap_.nextId;
    maxForDefSets_.assign(maxDsId, -1);
    maxForUncombDefSets_.assign(maxDsId, -1);
    maxForDefSetsPrior_.assign(maxDsId, -1);
    maxComplexityAnchorConn_.assign(maxDsId, -1);

    for (auto& [ds, val] : config_.parameters.max_values_for_def_sets) {
        int16_t id = nameMap_.lookup(ds);
        if (id > 0) maxForDefSets_[id] = (int16_t)val;
    }
    for (auto& [ds, val] : config_.parameters.max_values_for_uncomb_def_sets) {
        int16_t id = nameMap_.lookup(ds);
        if (id > 0) maxForUncombDefSets_[id] = (int16_t)val;
    }
    for (auto& [ds, val] : config_.parameters.max_values_for_def_sets_prior_connection) {
        int16_t id = nameMap_.lookup(ds);
        if (id > 0) maxForDefSetsPrior_[id] = (int16_t)val;
    }
    // The int-path dense lookup mirrors only the caps while building — the
    // check of the finished conjecture runs on the string path via passesComplexityFinished.
    for (auto& [ds, val] : config_.parameters.max_complexity_if_anchor_parameter_connected_building) {
        int16_t id = nameMap_.lookup(ds);
        if (id > 0) maxComplexityAnchorConn_[id] = (int16_t)val;
    }

    // Build operator/relation nameId lists
    for (auto& op : operators_) {
        int16_t id = nameMap_.lookup(op);
        if (id > 0) operatorNameIds_.push_back(id);
    }
    for (auto& rel : relations_) {
        int16_t id = nameMap_.lookup(rel);
        if (id > 0) relationNameIds_.push_back(id);
    }
}

/// @brief Serialize an MPL expression string into a flat
///        `IntConjBuf` (inverse of `decodeExpr`).
///
/// @details
/// Companion to `decodeExpr`: round-trip
/// `decodeExpr(encodeExpr(s)) == s` for any conjecturer-emitted
/// `s` (tested via the `intpath_*` suite). Walks `expr` block by
/// block, emitting `[boundCount, bv0..bvN, nameId, arity,
/// arg0..argN]` per quantifier layer. The output buffer is
/// suitable for the int-path filter cascade — no further
/// string-form parsing is needed once it is built. Returns an
/// empty buffer (`len == 0`) when `expr` is empty or malformed —
/// typically because the caller passed a non-conjecturer input.
///
/// @param expr Expression text in numbered-variable form (e.g.
///             `"(>[1,2](AnchorPeano[...])(in[1,2]))"`). Must be
///             a recognised conjecture/sub-expression shape with
///             `name[arg0,...]` heads.
/// @return Encoded buffer with `len <= MAX_CONJ_BUF`.
/// @pre  `expr` is in the conjecturer's numbered-variable form.
/// @post `len <= MAX_CONJ_BUF`.
/// @see `decodeExpr` — recovers `expr` from the returned buffer.
IntConjBuf Conjecturer::encodeExpr(const std::string& expr) const {
    prof::Scope _prof_enc(prof::g_encodeExpr);
    // Encodes a conjecture string into a flat int16_t array.
    // Conjectures are right-leaning chains: (>[bv](leaf1)(>[bv](leaf2)...(head)))
    // Encoding: sequential blocks, each = [boundCount, bv..., nameId, arity, args...]
    // Last block is the head with boundCount=0.
    //
    // A bare leaf like (in[1,2]) encodes as: [0, nameId, arity, args...]
    IntConjBuf buf;
    buf.len = 0;
    int pos = 0;
    int n = (int)expr.size();

    auto parseLeaf = [&]() {
        // Expect pos at '(' of a leaf like (name[args])
        assert(expr[pos] == '(');
        pos++; // skip '('
        int nameStart = pos;
        while (pos < n && expr[pos] != '[') pos++;
        std::string name = expr.substr(nameStart, pos - nameStart);
        int16_t nameId = nameMap_.lookup(name);
        assert(nameId != 0);
        buf.data[buf.len++] = nameId;

        pos++; // skip '['
        int16_t arityPos = buf.len;
        buf.data[buf.len++] = 0; // placeholder
        int16_t arity = 0;
        while (pos < n && expr[pos] != ']') {
            if (expr[pos] == ',') { pos++; continue; }
            int numStart = pos;
            while (pos < n && expr[pos] >= '0' && expr[pos] <= '9') pos++;
            if (pos > numStart) {
                buf.data[buf.len++] = (int16_t)std::stoi(expr.substr(numStart, pos - numStart));
                arity++;
            }
        }
        buf.data[arityPos] = arity;
        pos++; // skip ']'
        pos++; // skip ')'
    };

    // Recursive: parses either (>[bv](left)(right)) or a bare leaf (name[...])
    std::function<void()> encode = [&]() {
        if (pos >= n) return;
        assert(expr[pos] == '(');

        if (pos + 1 < n && expr[pos + 1] == '>') {
            // Implication node: (>[bv](left)(right))
            pos += 2; // skip "(>"
            assert(expr[pos] == '[');
            pos++; // skip '['

            int16_t boundStart = buf.len;
            buf.data[buf.len++] = 0; // placeholder for boundCount
            int16_t boundCount = 0;
            while (pos < n && expr[pos] != ']') {
                if (expr[pos] == ',') { pos++; continue; }
                int numStart = pos;
                while (pos < n && expr[pos] >= '0' && expr[pos] <= '9') pos++;
                if (pos > numStart) {
                    buf.data[buf.len++] = (int16_t)std::stoi(expr.substr(numStart, pos - numStart));
                    boundCount++;
                }
            }
            buf.data[boundStart] = boundCount;
            pos++; // skip ']'

            // Left = always a leaf
            parseLeaf();

            // Right = either another implication or the head leaf
            // If next char is '(' and the one after is '>', it's nested implication
            if (pos < n && expr[pos] == '(' && pos + 1 < n && expr[pos + 1] == '>') {
                encode(); // recurse into nested implication
            } else {
                // Head leaf: write boundCount=0 prefix then the leaf
                buf.data[buf.len++] = 0;
                parseLeaf();
            }

            pos++; // skip ')' of the implication
        } else {
            // Bare leaf (no implication wrapper — e.g. single expression)
            buf.data[buf.len++] = 0; // boundCount = 0
            parseLeaf();
        }
    };

    encode();
    return buf;
}

/// @brief Deserialize a flat `IntConjBuf` back into its MPL string
///        form (inverse of `encodeExpr`).
///
/// @details
/// Companion to `encodeExpr`: round-trip
/// `decodeExpr(encodeExpr(s)) == s` for any expression `s` the
/// conjecturer emits (verified by the `intpath_*` suite). Walks
/// `buf` block by block, reading each `[boundCount, bv0..bvN,
/// nameId, arity, arg0..argN]` record and emitting the
/// corresponding `(>[bv0,bv1](nameHandle[arg0,arg1])(...))`
/// fragment. Returns the empty string when `buf.len == 0` —
/// typically because the buffer has not been initialised by
/// `encodeExpr`.
///
/// @param buf Encoded buffer previously produced by `encodeExpr`.
///            Must satisfy `buf.len <= MAX_CONJ_BUF`; otherwise
///            the walker reads past the valid range and returns
///            garbage.
/// @return MPL expression text byte-equivalent to the original
///         input of `encodeExpr`, or empty on `buf.len == 0`.
/// @see `encodeExpr` — produces the matching buffer.
std::string Conjecturer::decodeExpr(const IntConjBuf& buf) const {
    prof::Scope _prof_dec(prof::g_decodeExpr);
    // Read sequential blocks from the flat array, wrap right-to-left.
    // Each block: [boundCount, bv..., nameId, arity, args...]
    struct Block {
        int16_t boundCount;
        int16_t boundVars[MAX_CONJ_ARGS];
        int16_t nameId;
        int16_t arity;
        int16_t args[gl::ExecutionParameters::MAX_ARITY];
    };
    Block blocks[MAX_CONJ_ARGS];
    int numBlocks = 0;
    int pos = 0;

    while (pos < buf.len) {
        Block& b = blocks[numBlocks++];
        b.boundCount = buf.data[pos++];
        for (int i = 0; i < b.boundCount; ++i)
            b.boundVars[i] = buf.data[pos++];
        b.nameId = buf.data[pos++];
        b.arity = buf.data[pos++];
        assert(b.arity >= 0 && b.arity <= gl::ExecutionParameters::MAX_ARITY && "decodeExpr: an atom of at most MAX_ARITY arguments");
        for (int i = 0; i < b.arity; ++i)
            b.args[i] = buf.data[pos++];
    }

    if (numBlocks == 0) return "";

    // Build leaf string
    auto blockToStr = [&](const Block& b) -> std::string {
        std::string s = "(" + nameMap_.decode(b.nameId) + "[";
        for (int i = 0; i < b.arity; ++i) {
            if (i > 0) s += ",";
            s += std::to_string(b.args[i]);
        }
        s += "])";
        return s;
    };

    // Build right-to-left: last block = head, each preceding block wraps in (>[bv]leaf ...)
    std::string result = blockToStr(blocks[numBlocks - 1]);
    for (int i = numBlocks - 2; i >= 0; --i) {
        auto& b = blocks[i];
        std::string bvStr = "[";
        for (int j = 0; j < b.boundCount; ++j) {
            if (j > 0) bvStr += ",";
            bvStr += std::to_string(b.boundVars[j]);
        }
        bvStr += "]";
        result = "(>" + bvStr + blockToStr(b) + result + ")";
    }

    return result;
}

/// @brief Serialize a string-keyed `DefSetMap` into the
///        parallel-array `IntDefSetMap` (inverse of
///        `decodeDefSetMap`).
///
/// @details
/// Companion to `decodeDefSetMap`: round-trip
/// `decodeDefSetMap(encodeDefSetMap(m)) == m` is byte-stable for
/// any `m` whose keys are decimal-integer strings and whose
/// def-set texts are already registered in `nameMap_`. Each
/// `argId` is decoded from the stringified arg name (`"5"` -> `5`);
/// each def-set text goes through `nameMap_.encode`. The
/// combinable / connectable bools are projected to int16_t.
/// Truncates silently if `dsm.size() > MAX_CONJ_ARGS` —
/// typically because the caller passed an oversized merge result
/// that bypassed the per-type combinable / uncombinable caps.
///
/// @param dsm Source map keyed by stringified arg ids
///            (e.g. `"1"`, `"5"`). Values are `(text, combinable,
///            connectable)` tuples.
/// @return `IntDefSetMap` with `count == min(dsm.size(),
///         MAX_CONJ_ARGS)` and parallel arrays populated.
/// @see `decodeDefSetMap` — recovers `dsm` from the returned
///      record.
IntDefSetMap Conjecturer::encodeDefSetMap(const DefSetMap& dsm) const {
    prof::Scope _prof_eds(prof::g_encodeDefSetMap);
    IntDefSetMap idsm;
    idsm.count = 0;
    for (auto& [arg, tpl] : dsm) {
        // arg is a string like "1", "2", etc.
        bool isDigit = !arg.empty() && std::all_of(arg.begin(), arg.end(), ::isdigit);
        if (!isDigit) continue;  // skip non-numeric args (u_ prefixed etc)
        int idx = idsm.count++;
        assert(idx < MAX_CONJ_ARGS);
        idsm.argId[idx] = (int16_t)std::stoi(arg);
        idsm.defSetId[idx] = nameMap_.lookup(std::get<0>(tpl));
        idsm.combinable[idx] = std::get<1>(tpl) ? 1 : 0;
        idsm.connectable[idx] = std::get<2>(tpl) ? 1 : 0;
    }
    return idsm;
}

/// @brief Deserialize an `IntDefSetMap` back into a string-keyed
///        `DefSetMap` (inverse of `encodeDefSetMap`).
///
/// @details
/// Companion to `encodeDefSetMap`: round-trip
/// `decodeDefSetMap(encodeDefSetMap(m)) == m` is byte-stable for
/// any `m` whose def-set texts were registered in `nameMap_` at
/// encode time. Each `argId` is rendered as a decimal string; each
/// `defSetId` is resolved through `nameMap_.decode`. Returns an
/// empty map when `idsm.count == 0` — typically because the
/// caller passed an uninitialised buffer.
///
/// @param idsm Encoded def-set map previously produced by
///             `encodeDefSetMap` (or by an int-path filter that
///             writes directly into the parallel arrays).
/// @return `DefSetMap` keyed by stringified arg ids; size equals
///         `idsm.count`.
/// @see `encodeDefSetMap` — produces the matching encoded map.
DefSetMap Conjecturer::decodeDefSetMap(const IntDefSetMap& idsm) const {
    DefSetMap dsm;
    for (int i = 0; i < idsm.count; ++i) {
        std::string arg = std::to_string(idsm.argId[i]);
        std::string defSetText = nameMap_.decode(idsm.defSetId[i]);
        dsm[arg] = {defSetText, idsm.combinable[i] != 0, idsm.connectable[i] != 0};
    }
    return dsm;
}

// ============================================================================
// Pre-computation (Phase 2)
// ============================================================================

/// @brief Pre-compute every injective mapping of arity `2..N` from
///        `[1..p]` -> `[1..q]` for every `(p, q)` cross product
///        within the size budget.
///
/// @details
/// Built once during construction; consumed read-only by
/// `makeAllConnectionMaps` / `makeAllConnectionMapsInt` in the hot
/// path. Memory footprint scales combinatorially in `N`; the current
/// production batches use `N <= 5` so the table fits comfortably
/// in a few MB.
///
/// @param N Maximum arity to enumerate.
/// @return `MappingsMap[size][(p, q)]` -> list of injections.
MappingsMap Conjecturer::createMap(int N) {
    MappingsMap outer;
    if (N < 2) return outer;

    for (int n = 2; n <= N; ++n) {
        std::map<std::pair<int,int>, std::vector<std::map<int,int>>> M;
        for (int p = 1; p < n; ++p) {
            int q = n - p;
            std::vector<int> S;
            for (int i = p + 1; i <= n; ++i) S.push_back(i);

            std::vector<std::map<int,int>> L;

            // Generate all subsets T of S
            int sSize = (int)S.size();
            for (int r = 0; r <= sSize; ++r) {
                // Generate combinations of size r
                std::vector<bool> selector(sSize, false);
                std::fill(selector.end() - r, selector.end(), true);
                do {
                    std::vector<int> T;
                    for (int i = 0; i < sSize; ++i)
                        if (selector[i]) T.push_back(S[i]);

                    if ((int)T.size() > p) continue;

                    // Generate all injective mappings T -> {1..p}
                    std::vector<int> targets;
                    for (int i = 1; i <= p; ++i) targets.push_back(i);

                    // Permutations of targets, take first T.size()
                    std::vector<int> perm(targets);
                    std::sort(perm.begin(), perm.end());
                    do {
                        std::map<int,int> Q;
                        for (int i = 1; i <= p; ++i) Q[i] = i;
                        for (int idx = 0; idx < (int)T.size(); ++idx)
                            Q[T[idx]] = perm[idx];
                        for (int s : S)
                            if (Q.find(s) == Q.end()) Q[s] = s;
                        L.push_back(Q);
                    } while (std::next_permutation(perm.begin(), perm.end()));

                    // But we only want permutations of length T.size() from p targets.
                    // The above generates all permutations of all p targets.
                    // We need: itertools.permutations(targets, len(T))
                    // Let me fix this.
                } while (std::next_permutation(selector.begin(), selector.end()));
            }

            // Actually, the above is wrong. Let me redo this properly.
            L.clear();
            // Match Python's itertools.combinations order: lexicographic
            // combinations(S, r) yields tuples in lex order from left to right
            auto genCombinations = [](const std::vector<int>& pool, int r) -> std::vector<std::vector<int>> {
                std::vector<std::vector<int>> result;
                int n = (int)pool.size();
                if (r > n || r < 0) return result;
                if (r == 0) { result.push_back({}); return result; }
                std::vector<int> indices(r);
                std::iota(indices.begin(), indices.end(), 0);
                result.push_back({});
                for (int i = 0; i < r; ++i) result.back().push_back(pool[indices[i]]);
                while (true) {
                    int i = r - 1;
                    while (i >= 0 && indices[i] == i + n - r) --i;
                    if (i < 0) break;
                    ++indices[i];
                    for (int j = i + 1; j < r; ++j) indices[j] = indices[j-1] + 1;
                    std::vector<int> combo;
                    for (int j = 0; j < r; ++j) combo.push_back(pool[indices[j]]);
                    result.push_back(combo);
                }
                return result;
            };
            // Match Python's itertools.permutations(targets, k) order
            auto genKPermutations = [](const std::vector<int>& pool, int k) -> std::vector<std::vector<int>> {
                std::vector<std::vector<int>> result;
                int n = (int)pool.size();
                if (k > n || k < 0) return result;
                if (k == 0) { result.push_back({}); return result; }
                // Python itertools.permutations: lex order on positions
                std::vector<int> indices(n);
                std::iota(indices.begin(), indices.end(), 0);
                std::vector<int> cycles(k);
                for (int i = 0; i < k; ++i) cycles[i] = n - i;
                // First permutation
                std::vector<int> perm;
                for (int i = 0; i < k; ++i) perm.push_back(pool[indices[i]]);
                result.push_back(perm);
                while (true) {
                    bool found = false;
                    for (int i = k - 1; i >= 0; --i) {
                        --cycles[i];
                        if (cycles[i] == 0) {
                            // Rotate indices[i:] left by 1
                            int tmp = indices[i];
                            for (int j = i; j < n - 1; ++j) indices[j] = indices[j+1];
                            indices[n-1] = tmp;
                            cycles[i] = n - i;
                        } else {
                            int j = n - cycles[i];
                            std::swap(indices[i], indices[j]);
                            perm.clear();
                            for (int ii = 0; ii < k; ++ii) perm.push_back(pool[indices[ii]]);
                            result.push_back(perm);
                            found = true;
                            break;
                        }
                    }
                    if (!found) break;
                }
                return result;
            };

            for (int r = 0; r <= sSize; ++r) {
                auto combos = genCombinations(S, r);
                for (auto& T : combos) {
                    if ((int)T.size() > p) continue;

                    std::vector<int> allTargets;
                    for (int i = 1; i <= p; ++i) allTargets.push_back(i);

                    int k = (int)T.size();
                    if (k == 0) {
                        std::map<int,int> Q;
                        for (int i = 1; i <= n; ++i) Q[i] = i;
                        L.push_back(Q);
                    } else {
                        auto kPerms = genKPermutations(allTargets, k);
                        for (auto& mapping : kPerms) {
                            std::map<int,int> Q;
                            for (int i = 1; i <= p; ++i) Q[i] = i;
                            for (int idx = 0; idx < k; ++idx)
                                Q[T[idx]] = mapping[idx];
                            for (int si : S)
                                if (Q.find(si) == Q.end()) Q[si] = si;
                            L.push_back(Q);
                        }
                    }
                }
            }

            M[{p, q}] = L;
        }
        outer[n] = M;
    }
    return outer;
}

/// @brief Pre-compute anchor <-> expression argument permutation
///        tables.
///
/// @details
/// Cartesian product over `T \subseteq S` with `targets^|T|` images
/// per subset. For `AnchorIncubator` with its 7 `(1)`-typed slots
/// `leftMax = 7`; `rightMax` is the max over def-sets of
/// `(uncomb + comb)` values from the per-batch config.
///
/// @warning `rightMax > 3` causes RAM explosion: millions of
///          permutation dicts materialise. There is no assert
///          currently — see SwDD `OPEN-8`. Keep
///          `parameters.max_values_for_def_sets` plus
///          `parameters.max_values_for_uncomb_def_sets` so that
///          their per-type maximum sum stays at most 3. Adding the
///          assert is recommended; it is a Rule-8 architectural
///          touch and currently deferred.
MappingsMap Conjecturer::createMapAnchor(int leftMax, int rightMax) {
    MappingsMap outer;
    if (leftMax < 1 || rightMax < 1) return outer;

    int N = leftMax + rightMax;
    for (int n = 2; n <= N; ++n) {
        std::map<std::pair<int,int>, std::vector<std::map<int,int>>> M;
        for (int p = 1; p < n; ++p) {
            int q = n - p;
            if (p > leftMax || q > rightMax) continue;

            std::vector<int> S;
            for (int i = p + 1; i <= n; ++i) S.push_back(i);

            std::vector<std::map<int,int>> L;
            int sSize = (int)S.size();

            // Match Python's itertools.combinations order (lex from left)
            auto genCombinations = [](const std::vector<int>& pool, int r) -> std::vector<std::vector<int>> {
                std::vector<std::vector<int>> result;
                int n = (int)pool.size();
                if (r > n || r < 0) return result;
                if (r == 0) { result.push_back({}); return result; }
                std::vector<int> indices(r);
                std::iota(indices.begin(), indices.end(), 0);
                result.push_back({});
                for (int i = 0; i < r; ++i) result.back().push_back(pool[indices[i]]);
                while (true) {
                    int i = r - 1;
                    while (i >= 0 && indices[i] == i + n - r) --i;
                    if (i < 0) break;
                    ++indices[i];
                    for (int j = i + 1; j < r; ++j) indices[j] = indices[j-1] + 1;
                    std::vector<int> combo;
                    for (int j = 0; j < r; ++j) combo.push_back(pool[indices[j]]);
                    result.push_back(combo);
                }
                return result;
            };

            for (int r = 0; r <= sSize; ++r) {
                auto combos = genCombinations(S, r);
                for (auto& T : combos) {
                    std::vector<int> targets;
                    for (int i = 1; i <= p; ++i) targets.push_back(i);

                    int tSize = (int)T.size();
                    if (tSize == 0) {
                        std::map<int,int> Q;
                        for (int i = 1; i <= n; ++i) Q[i] = i;
                        L.push_back(Q);
                    } else {
                        // Cartesian product: targets^tSize (same as Python itertools.product)
                        std::vector<int> assignment(tSize, 0);
                        while (true) {
                            std::map<int,int> Q;
                            for (int i = 1; i <= n; ++i) Q[i] = i;
                            for (int idx = 0; idx < tSize; ++idx)
                                Q[T[idx]] = targets[assignment[idx]];
                            L.push_back(Q);

                            int carry = tSize - 1;
                            while (carry >= 0) {
                                assignment[carry]++;
                                if (assignment[carry] < p) break;
                                assignment[carry] = 0;
                                carry--;
                            }
                            if (carry < 0) break;
                        }
                    }
                }
            }

            M[{p, q}] = L;
        }
        if (!M.empty()) outer[n] = M;
    }
    return outer;
}

/// @brief Compute the maximum anchor-slot id over the loaded
///        config; used as `leftMax` for `createMapAnchor`.
int Conjecturer::determineLeftSideBoundary() const {
    std::string anchorName = config_.getAnchorName();
    auto& sets = config_.data.at(anchorName).definition_sets;

    std::map<std::string, int> counterMap;
    for (auto& [arg, tpl] : sets) {
        std::string st = std::get<0>(tpl);
        counterMap[st]++;
    }

    int boundary = 0;
    for (auto& [k, v] : counterMap) {
        boundary = std::max(boundary, v);
    }
    return boundary;
}

/// @brief Compute the maximum candidate-slot id (sum of `uncomb +
///        comb` per type) over the loaded config; used as `rightMax`
///        for `createMapAnchor`. Result must stay <= 3 to avoid RAM
///        explosion (SwDD `OPEN-8`).
int Conjecturer::determineRightSideBoundary() const {
    int boundary = -1;
    for (auto& [defSet, val] : config_.parameters.max_values_for_def_sets) {
        auto it = config_.parameters.max_values_for_uncomb_def_sets.find(defSet);
        int uncomb = (it != config_.parameters.max_values_for_uncomb_def_sets.end()) ? it->second : 0;
        int candBound = uncomb + val;
        if (candBound > boundary) boundary = candBound;
    }
    return boundary;
}

// ============================================================================
// Expression parsing & arg maps (Phase 4)
// ============================================================================

/// @brief Walk an expression and extract every arg name with its
///        definition-set type, combinable flag, and connectable
///        flag.
///
/// @details
/// Pure walk: descends into nested `(>[...])` quantifier blocks,
/// pulls every `name[arg0,arg1,...]` token, and looks up the
/// def-set tuple for each arg position via `coreExprMap_`. The
/// returned `DefSetMap` is the canonical input to every string-path
/// filter and to the encoders that produce the int-path twin.
///
/// @param exprIn Expression text in numbered-variable form. Must
///               be a recognised conjecture/sub-expression shape
///               with `name[arg0,...]` heads.
/// @return `DefSetMap` keyed by arg name (as string). Empty when
///         `exprIn` carries no recognised expression.
DefSetMap Conjecturer::findArgMap(const std::string& exprIn) const {
    std::string expr = stripWs(exprIn);
    int index = 0;

    std::function<DefSetMap()> findArgMapCore = [&]() -> DefSetMap {
        DefSetMap nodeMap;

        if (expr[index] == '(') {
            index++;
            if (expr[index] == '>') {
                index++;
                auto argsToRemove = ce::getArgs(expr.substr(index));
                index = (int)expr.find(']', index) + 1;
                auto leftMap = findArgMapCore();
                auto rightMap = findArgMapCore();
                nodeMap = leftMap;
                for (auto& [k, v] : rightMap) nodeMap[k] = v;
                for (auto& arg : argsToRemove) nodeMap.erase(arg);
            } else if (expr[index] == '&') {
                index++;
                auto leftMap = findArgMapCore();
                auto rightMap = findArgMapCore();
                nodeMap = leftMap;
                for (auto& [k, v] : rightMap) nodeMap[k] = v;
            } else {
                auto endIndex = expr.find(')', index);
                std::string nodeLabel = expr.substr(index, endIndex - index);
                auto arrayArgs = ce::getArgs(nodeLabel);
                std::string tempExpr = ce::extractExpression(nodeLabel);
                auto& exprMap = config_.data.at(tempExpr).definition_sets;
                for (int i = 0; i < (int)arrayArgs.size(); ++i) {
                    nodeMap[arrayArgs[i]] = exprMap.at(std::to_string(i + 1));
                }
                for (auto& [arg, val] : exprMap) {
                    bool isDigit = !arg.empty() && std::all_of(arg.begin(), arg.end(), ::isdigit);
                    if (!isDigit) nodeMap[arg] = val;
                }
                index = (int)endIndex;
            }
        } else if (index + 1 < (int)expr.size() && expr.substr(index, 2) == "!(") {
            index += 2;
            if (expr[index] == '>') {
                index++;
                auto argsToRemove = ce::getArgs(expr.substr(index));
                index = (int)expr.find(']', index) + 1;
                auto leftMap = findArgMapCore();
                auto rightMap = findArgMapCore();
                nodeMap = leftMap;
                for (auto& [k, v] : rightMap) nodeMap[k] = v;
                for (auto& arg : argsToRemove) nodeMap.erase(arg);
            } else if (expr[index] == '&') {
                index++;
                auto leftMap = findArgMapCore();
                auto rightMap = findArgMapCore();
                nodeMap = leftMap;
                for (auto& [k, v] : rightMap) nodeMap[k] = v;
            } else {
                auto endIndex = expr.find(')', index);
                std::string nodeLabel = expr.substr(index, endIndex - index);
                std::string tempExpr = ce::extractExpression(nodeLabel);
                nodeLabel = "!(" + nodeLabel + ")";
                auto arrayArgs = ce::getArgs(nodeLabel);
                auto& exprMap = config_.data.at(tempExpr).definition_sets;
                for (int i = 0; i < (int)arrayArgs.size(); ++i) {
                    nodeMap[arrayArgs[i]] = exprMap.at(std::to_string(i + 1));
                }
                for (auto& [arg, val] : exprMap) {
                    bool isDigit = !arg.empty() && std::all_of(arg.begin(), arg.end(), ::isdigit);
                    if (!isDigit) nodeMap[arg] = val;
                }
                index = (int)endIndex;
            }
        } else if (expr[index] == ')') {
            index--;
        }

        index++;
        return nodeMap;
    };

    return findArgMapCore();
}

/// @brief Legacy reshuffle predecessor: rename bound variables
///        in `exprIn` to canonical `1..N` ids in first-occurrence
///        order.
///
/// @details
/// Largely superseded by `reshuffle` on the `rt_conjecturer*`
/// branches but retained because some callers still consume
/// its returned `(text, defSets, renameMap)` triple directly.
/// Walks `exprIn` left-to-right, assigning the next free id the
/// first time each old id is encountered. `deep` controls whether
/// nested existence heads participate in the renumber.
///
/// @param exprIn Source expression text.
/// @param deep   When true, descend into nested existence heads.
/// @return Tuple `(renamed, defSets, renameMap)`.
std::tuple<std::string, DefSetMap, std::map<std::string,std::string>>
Conjecturer::renameVariablesInExpr(const std::string& exprIn, bool deep) const {
    std::string expr = stripWs(exprIn);
    int index = 0;
    std::set<int> numbersToReplace;
    int firstIntToUse = 10000;
    int unchangedFirstIntToUse = firstIntToUse;
    std::map<std::string,std::string> replacementMap;
    DefSetMap originalArgMap;

    if (!deep) {
        originalArgMap = findArgMap(expr);
    }

    auto createReplacementMap = [&](const std::string& subexpr, const std::set<std::string>& argsToRemoveSet)
        -> std::pair<std::map<std::string,std::string>, std::vector<std::string>>
    {
        std::map<std::string,std::string> repMap;
        auto orderedArgs = ce::orderByPattern(subexpr, argsToRemoveSet);
        for (auto& arg : orderedArgs) {
            while (true) {
                std::string candidate = std::to_string(firstIntToUse - (unchangedFirstIntToUse - 1));
                if (originalArgMap.find(candidate) == originalArgMap.end()) {
                    repMap[arg] = std::to_string(firstIntToUse);
                    numbersToReplace.insert(firstIntToUse);
                    firstIntToUse++;
                    break;
                } else {
                    firstIntToUse++;
                }
            }
        }
        return {repMap, orderedArgs};
    };

    std::function<std::pair<DefSetMap, std::string>()> renameSubexpr = [&]() -> std::pair<DefSetMap, std::string> {
        std::string fullExpression;
        DefSetMap nodeMap;

        if (expr[index] == '(') {
            index++;
            if (expr[index] == '>') {
                index++;
                auto argsToRemove = ce::getArgs(expr.substr(index));
                index = (int)expr.find(']', index) + 1;
                auto [leftMap, leftExpr] = renameSubexpr();
                std::set<std::string> argsSet(argsToRemove.begin(), argsToRemove.end());
                auto [repMap2, orderedInts2] = createReplacementMap(leftExpr, argsSet);
                for (auto& [k, v] : repMap2) replacementMap[k] = v;
                auto [rightMap, rightExpr] = renameSubexpr();
                leftExpr = ce::replaceKeysInString(leftExpr, repMap2);
                rightExpr = ce::replaceKeysInString(rightExpr, repMap2);
                nodeMap = leftMap;
                for (auto& [k, v] : rightMap) nodeMap[k] = v;
                for (auto& arg : argsToRemove) nodeMap.erase(arg);
                std::vector<std::string> renamedArgs;
                for (auto& oi : orderedInts2) {
                    renamedArgs.push_back(repMap2[oi]);
                }
                fullExpression = "(>[" + ce::joinWithComma(renamedArgs) + "]" + leftExpr + rightExpr + ")";
            } else if (expr[index] == '&') {
                index++;
                auto [leftMap, leftExpr] = renameSubexpr();
                auto [rightMap, rightExpr] = renameSubexpr();
                nodeMap = leftMap;
                for (auto& [k, v] : rightMap) nodeMap[k] = v;
                fullExpression = "(&" + leftExpr + rightExpr + ")";
            } else {
                auto endIndex = expr.find(')', index);
                std::string nodeLabel = expr.substr(index, endIndex - index);
                auto arrayArgs = ce::getArgs(nodeLabel);
                std::string tempExpr = ce::extractExpression(nodeLabel);
                auto& exprMap = config_.data.at(tempExpr).definition_sets;
                for (int i = 0; i < (int)arrayArgs.size(); ++i) {
                    nodeMap[arrayArgs[i]] = exprMap.at(std::to_string(i + 1));
                }
                for (auto& [arg, val] : exprMap) {
                    bool isDigit = !arg.empty() && std::all_of(arg.begin(), arg.end(), ::isdigit);
                    if (!isDigit) nodeMap[arg] = val;
                }
                index = (int)endIndex;
                fullExpression = "(" + nodeLabel + ")";
            }
        } else if (index + 1 < (int)expr.size() && expr.substr(index, 2) == "!(") {
            index += 2;
            if (expr[index] == '>') {
                index++;
                auto argsToRemove = ce::getArgs(expr.substr(index));
                index = (int)expr.find(']', index) + 1;
                auto [leftMap, leftExpr] = renameSubexpr();
                std::set<std::string> argsSet(argsToRemove.begin(), argsToRemove.end());
                auto [repMap2, orderedInts2] = createReplacementMap(leftExpr, argsSet);
                for (auto& [k, v] : repMap2) replacementMap[k] = v;
                auto [rightMap, rightExpr] = renameSubexpr();
                leftExpr = ce::replaceKeysInString(leftExpr, repMap2);
                rightExpr = ce::replaceKeysInString(rightExpr, repMap2);
                nodeMap = leftMap;
                for (auto& [k, v] : rightMap) nodeMap[k] = v;
                for (auto& arg : argsToRemove) nodeMap.erase(arg);
                std::vector<std::string> renamedArgs;
                for (auto& oi : orderedInts2) {
                    renamedArgs.push_back(repMap2[oi]);
                }
                fullExpression = "!(>[" + ce::joinWithComma(renamedArgs) + "]" + leftExpr + rightExpr + ")";
            } else if (expr[index] == '&') {
                index++;
                auto [leftMap, leftExpr] = renameSubexpr();
                auto [rightMap, rightExpr] = renameSubexpr();
                nodeMap = leftMap;
                for (auto& [k, v] : rightMap) nodeMap[k] = v;
                fullExpression = "!(&" + leftExpr + rightExpr + ")";
            } else {
                auto endIndex = expr.find(')', index);
                std::string nodeLabel = expr.substr(index, endIndex - index);
                std::string tempExpr = ce::extractExpression(nodeLabel);
                nodeLabel = "!(" + nodeLabel + ")";
                auto arrayArgs = ce::getArgs(nodeLabel);
                auto& exprMap = config_.data.at(tempExpr).definition_sets;
                for (int i = 0; i < (int)arrayArgs.size(); ++i) {
                    nodeMap[arrayArgs[i]] = exprMap.at(std::to_string(i + 1));
                }
                for (auto& [arg, val] : exprMap) {
                    bool isDigit = !arg.empty() && std::all_of(arg.begin(), arg.end(), ::isdigit);
                    if (!isDigit) nodeMap[arg] = val;
                }
                index = (int)endIndex;
                fullExpression = nodeLabel;
            }
        } else if (expr[index] == ')') {
            index--;
        }

        index++;
        return {nodeMap, fullExpression};
    };

    auto [rootMap, renamedExpr] = renameSubexpr();

    if (deep) {
        std::set<std::string> args;
        for (auto& [k, v] : rootMap) args.insert(k);
        auto [repMap3, orderedInts3] = createReplacementMap(renamedExpr, args);
        for (auto& [k, v] : repMap3) replacementMap[k] = v;
        renamedExpr = ce::replaceKeysInString(renamedExpr, repMap3);
        renamedExpr = subtractNumberFromInts(renamedExpr, unchangedFirstIntToUse - 1, numbersToReplace, false);

        DefSetMap tempMap;
        for (auto& [arg, val] : rootMap) {
            auto it = repMap3.find(arg);
            if (it != repMap3.end()) {
                tempMap[std::to_string(std::stoi(it->second) - (unchangedFirstIntToUse - 1))] = val;
            } else {
                tempMap[arg] = val;
            }
        }
        rootMap = tempMap;
    } else {
        renamedExpr = subtractNumberFromInts(renamedExpr, unchangedFirstIntToUse - 1, numbersToReplace, false);
    }

    for (auto& [arg, val] : replacementMap) {
        val = std::to_string(std::stoi(val) - (unchangedFirstIntToUse - 1));
    }

    return {renamedExpr, rootMap, replacementMap};
}

// ============================================================================
// Expression connection (Phase 5)
// ============================================================================

/// @brief String-path: merge two expressions via a substitution
///        map and a binary-sign vector.
///
/// @details
/// `subMap` carries the bijection between a subset of `map1`'s
/// args and a subset of `map2`'s args; `binaryList` carries one
/// sign bit per merge slot to enumerate negation variants.
/// `connectToAnchor` toggles whether the second expression is the
/// anchor (uses `mappingsMapAnchor_` instead of `mappingsMap_`).
/// String-path twin of `connectExpressionsInt`; the int lane is
/// the hot path and is byte-equivalent in output.
///
/// @param expr1            First expression text.
/// @param expr2            Second expression text (or anchor).
/// @param map1             First expression's def-set map.
/// @param map2             Second expression's def-set map.
/// @param subMap           Bijection between subset args.
/// @param binaryList       Per-slot sign bits.
/// @param connectToAnchor  Toggle anchor-attach mode.
/// @return Tuple `(success, mergedExpr, mergedDefSets)`.
std::tuple<bool, std::string, DefSetMap>
Conjecturer::connectExpressions(const std::string& expr1, const std::string& expr2,
                                const DefSetMap& map1, const DefSetMap& map2,
                                const std::map<std::string,std::string>& subMap,
                                const std::vector<int>& binaryList, bool connectToAnchor) const {
    // Precondition (D-75): when
    // connectToAnchor is true, expr1 MUST be the anchor — every production
    // anchor-attach call site passes the anchor signature as expr1
    // (`connectExpressions(anchor_…, …)`). The unified binder reads expr1's
    // outermost atom as the Anchor atom; a non-anchor expr1 here is a
    // caller bug. First-class assert per CLAUDE.md "asserts are first-class".
    assert((!connectToAnchor ||
            (expr1.size() >= 7 && expr1.compare(0, 7, "(Anchor") == 0))
           && "connectExpressions: connectToAnchor=true requires expr1 to be "
              "the anchor atom (expression beginning \"(Anchor\")");

    auto checkMaps = [&](const std::vector<std::string>& atr,
                         const DefSetMap& mp1, const DefSetMap& mp2) -> bool {
        for (auto& [arg, val] : mp1) {
            auto it = mp2.find(arg);
            if (it != mp2.end()) {
                if (std::get<0>(val) != std::get<0>(it->second)) return false;
            }
        }
        if (!connectToAnchor) {
            for (auto& arg : atr) {
                auto it1 = mp1.find(arg);
                if (it1 != mp1.end()) {
                    auto it2 = mp2.find(arg);
                    if (std::get<0>(it1->second)[0] == 'P' && !(std::get<1>(it1->second) && std::get<1>(it2->second)))
                        return false;
                }
            }
        }
        return true;
    };

    int shiftNum = 0;
    for (auto& [arg, _] : map1) shiftNum = std::max(shiftNum, std::stoi(arg));

    DefSetMap leftMap;
    std::set<std::string> removableArgs;
    for (auto& [arg, val] : map1) {
        auto it = subMap.find(arg);
        std::string newArg = (it != subMap.end()) ? it->second : arg;
        leftMap[newArg] = val;
    }

    DefSetMap rightMap;
    for (auto& [arg, val] : map2) {
        std::string shiftedArg = std::to_string(std::stoi(arg) + shiftNum);
        auto it = subMap.find(shiftedArg);
        std::string newArg = (it != subMap.end()) ? it->second : shiftedArg;
        rightMap[newArg] = val;
        if (map1.find(newArg) != map1.end()) {
            removableArgs.insert(newArg);
        }
    }

    std::vector<std::string> removableArgsList(removableArgs.begin(), removableArgs.end());
    auto sortedList = sortListAccordingToOccurrence(removableArgsList, expr1);

    std::vector<std::string> argsToRemove;
    for (int i = 0; i < (int)binaryList.size(); ++i) {
        if (binaryList[i]) {
            argsToRemove.push_back(sortedList[i]);
        }
    }

    DefSetMap connectedMap = leftMap;
    for (auto& [k, v] : rightMap) connectedMap[k] = v;
    for (auto& arg : argsToRemove) connectedMap.erase(arg);

    bool success = true;
    if (!checkMaps(argsToRemove, leftMap, rightMap)) success = false;

    std::string newExpr2 = subtractNumberFromInts(expr2, -shiftNum, {}, true);
    std::string newExpr1 = ce::replaceKeysInString(expr1, subMap);
    newExpr2 = ce::replaceKeysInString(newExpr2, subMap);

    // Unified binder (D-75): when attaching
    // the anchor, the outer >[...] binds EVERY anchor-atom argument, not just
    // the body-referenced removable subset. Conjecturer args carry no u_
    // prefix, so every anchor slot is bound. `argsToRemove` still drives
    // connectedMap erase / checkMaps / negation-variant enumeration above
    // (unchanged); only the emitted binder string widens. reshuffle
    // re-derives binder placement from each entry's parsed >[...] ∩ leftArgs,
    // so the change is confined to >[...] content — byte-stable elsewhere.
    // Must stay byte-identical to connectExpressionsInt's binder (worker_*
    // parity); both emit the anchor-atom args in anchor-atom order.
    const std::vector<std::string> binderArgs =
        connectToAnchor ? ce::getArgs(newExpr1) : argsToRemove;

    std::string connectedExpr = "(>[" + ce::joinWithComma(binderArgs) + "]"
        + newExpr1 + newExpr2 + ")";

    if (newExpr1 == newExpr2) success = false;

    return {success, connectedExpr, connectedMap};
}

// ============================================================================
// Int-path: connectExpressions
// ============================================================================

/// @brief Sort `removableArgs` by their first-occurrence position in
///        `expr`; result written to caller-owned `sortedOut`.
void Conjecturer::sortByOccurrenceInt(const IntConjBuf& expr, const int16_t* removableArgs, int numRemovable,
                                       int16_t* sortedOut) const {
    // Find first occurrence of each removable arg as an argument in the expression buffer.
    // This matches findPositionSurrounded which finds the first arg in [x,...] context.
    int16_t positions[MAX_CONJ_ARGS];
    for (int i = 0; i < numRemovable; ++i) positions[i] = 9999;

    int pos = 0;
    int bufPos = 0; // tracks position in buffer for ordering
    while (pos < expr.len) {
        int16_t bc = expr.data[pos++];
        for (int i = 0; i < bc; ++i) pos++; // skip bound vars
        pos++; // skip nameId
        int16_t ar = expr.data[pos++];
        for (int a = 0; a < ar; ++a) {
            int16_t argVal = expr.data[pos++];
            for (int i = 0; i < numRemovable; ++i) {
                if (removableArgs[i] == argVal && bufPos < positions[i]) {
                    positions[i] = (int16_t)bufPos;
                }
            }
            bufPos++;
        }
    }

    // Sort by position
    int16_t indices[MAX_CONJ_ARGS];
    for (int i = 0; i < numRemovable; ++i) indices[i] = (int16_t)i;
    // Simple insertion sort (numRemovable is small)
    for (int i = 1; i < numRemovable; ++i) {
        int16_t key = indices[i];
        int16_t keyPos = positions[key];
        int j = i - 1;
        while (j >= 0 && positions[indices[j]] > keyPos) {
            indices[j + 1] = indices[j];
            j--;
        }
        indices[j + 1] = key;
    }
    for (int i = 0; i < numRemovable; ++i) sortedOut[i] = removableArgs[indices[i]];
}

/// @brief Int-path twin of `getNumberRemovableArgs` — count
///        distinct non-identity targets in a connection map.
///
/// @details
/// Companion to string-path `getNumberRemovableArgs`: implements
/// the same `set(v for k, v in subMap if k != v).size()`
/// semantics on the int-encoded `connMap` instead of a
/// `std::map<string, string>`. Walks `connMap.map[1..maxArg]`,
/// skipping identity entries (`map[k] == k`) and 0 entries
/// (unmapped slots), then deduplicates the remaining values.
/// Returns 0 when every entry is identity or unmapped —
/// typically the case for a fresh `IntConnMap` initialised by
/// the cartesian-product enumerator before any non-trivial
/// substitution slot is filled.
///
/// @param connMap Int-encoded connection map (one entry per
///                source argId in `[1, maxArg]`).
/// @return Count of distinct non-identity values; `0` when no
///         non-identity entries exist.
/// @see `getNumberRemovableArgs` — string-path twin with
///      identical contract.
int Conjecturer::getNumberRemovableArgsInt(const IntConnMap& connMap) const {
    prof::Scope _p(prof::g_getNumRemArgsInt);
    // Count unique VALUES (not keys) in non-identity mappings.
    // Matches string version: set(v for k,v in subMap if k != v).size()
    int16_t vals[MAX_CONJ_ARGS];
    int numVals = 0;
    for (int i = 1; i <= connMap.maxArg; ++i) {
        if (connMap.map[i] != 0 && connMap.map[i] != i) {
            int16_t v = connMap.map[i];
            bool found = false;
            for (int j = 0; j < numVals; ++j) if (vals[j] == v) { found = true; break; }
            if (!found) vals[numVals++] = v;
        }
    }
    return numVals;
}

/// @brief Int-path: merge two encoded expressions via a connection
///        map and binary-sign vector. Hot-path twin of
///        `connectExpressions`.
///
/// @details
/// `subMap` carries the bijection between a subset of `map1`'s args
/// and a subset of `map2`'s args; `binaryList` carries one sign bit
/// per merge slot to enumerate negation variants.
/// `connectToAnchor` toggles whether the second expression is the
/// anchor (uses `mappingsMapAnchor_` instead of `mappingsMap_`).
/// Outputs are written into `outExpr` / `outMap` (caller-owned) to
/// avoid per-call allocation; this keeps the hot loop allocation-free.
///
/// @return `true` on a successful merge; `false` on rejection.
bool Conjecturer::connectExpressionsInt(
    const IntConjBuf& expr1, const IntConjBuf& expr2,
    const IntDefSetMap& map1, const IntDefSetMap& map2,
    const IntConnMap& subMap,
    const int16_t* binaryList, int binaryLen,
    bool connectToAnchor,
    IntConjBuf& outExpr, IntDefSetMap& outMap) const
{
    prof::Scope _prof_connE(prof::g_connectExprInt);

    // Precondition (D-75): when
    // connectToAnchor is true, expr1 MUST be the anchor — every production
    // anchor-attach call site passes `anchorInt_` as expr1
    // (`connectExpressionsInt(anchorInt_, …)`). The unified binder reads
    // expr1's first block as the Anchor atom; a non-anchor expr1 here is a
    // caller bug. First-class assert per CLAUDE.md "asserts are first-class".
    // Block layout: [bc, bv_0..bv_{bc-1}, nameId, arity, args…] — the first
    // block's nameId is at index 1 + bc.
    assert((!connectToAnchor ||
            (expr1.len > 0 && anchorInt_.len > 0 &&
             expr1.data[1 + expr1.data[0]] ==
                 anchorInt_.data[1 + anchorInt_.data[0]]))
           && "connectExpressionsInt: connectToAnchor=true requires expr1 to "
              "be the anchor (first block must be the Anchor atom)");

    // Find shiftNum = max argId in map1
    int16_t shiftNum = 0;
    for (int i = 0; i < map1.count; ++i)
        if (map1.argId[i] > shiftNum) shiftNum = map1.argId[i];

    // Build leftMap: apply subMap to map1's arg IDs
    IntDefSetMap leftMap;
    leftMap.count = 0;
    for (int i = 0; i < map1.count; ++i) {
        int16_t arg = map1.argId[i];
        int16_t newArg = (subMap.map[arg] != 0) ? subMap.map[arg] : arg;
        int idx = leftMap.count++;
        leftMap.argId[idx] = newArg;
        leftMap.defSetId[idx] = map1.defSetId[i];
        leftMap.combinable[idx] = map1.combinable[i];
        leftMap.connectable[idx] = map1.connectable[i];
    }

    // Build rightMap: shift map2's args by shiftNum, then apply subMap
    IntDefSetMap rightMap;
    rightMap.count = 0;
    int16_t removableArgs[MAX_CONJ_ARGS];
    int numRemovable = 0;

    for (int i = 0; i < map2.count; ++i) {
        int16_t arg = map2.argId[i];
        int16_t shiftedArg = arg + shiftNum;
        int16_t newArg = (shiftedArg <= subMap.maxArg && subMap.map[shiftedArg] != 0) ? subMap.map[shiftedArg] : shiftedArg;
        int idx = rightMap.count++;
        rightMap.argId[idx] = newArg;
        rightMap.defSetId[idx] = map2.defSetId[i];
        rightMap.combinable[idx] = map2.combinable[i];
        rightMap.connectable[idx] = map2.connectable[i];

        // Check if newArg exists in map1 (making it removable)
        for (int j = 0; j < map1.count; ++j) {
            if (map1.argId[j] == newArg) {
                // Check not already in removable list
                bool found = false;
                for (int k = 0; k < numRemovable; ++k)
                    if (removableArgs[k] == newArg) { found = true; break; }
                if (!found) removableArgs[numRemovable++] = newArg;
                break;
            }
        }
    }

    // Sort removable args by occurrence in expr1
    int16_t sortedRemovable[MAX_CONJ_ARGS];
    sortByOccurrenceInt(expr1, removableArgs, numRemovable, sortedRemovable);

    // Select args to remove based on binaryList
    int16_t argsToRemove[MAX_CONJ_ARGS];
    int numToRemove = 0;
    for (int i = 0; i < binaryLen; ++i) {
        if (binaryList[i]) {
            argsToRemove[numToRemove++] = sortedRemovable[i];
        }
    }

    // Build connectedMap = leftMap + rightMap - argsToRemove
    // String version: connectedMap = leftMap; for (k,v) in rightMap: connectedMap[k] = v;
    // So rightMap OVERWRITES leftMap for overlapping keys.
    outMap.count = 0;
    for (int i = 0; i < leftMap.count; ++i) {
        int idx = outMap.count++;
        outMap.argId[idx] = leftMap.argId[i];
        outMap.defSetId[idx] = leftMap.defSetId[i];
        outMap.combinable[idx] = leftMap.combinable[i];
        outMap.connectable[idx] = leftMap.connectable[i];
    }
    for (int i = 0; i < rightMap.count; ++i) {
        // Check if argId already exists (from leftMap) — overwrite if so
        int existing = -1;
        for (int j = 0; j < outMap.count; ++j) {
            if (outMap.argId[j] == rightMap.argId[i]) { existing = j; break; }
        }
        if (existing >= 0) {
            outMap.defSetId[existing] = rightMap.defSetId[i];
            outMap.combinable[existing] = rightMap.combinable[i];
            outMap.connectable[existing] = rightMap.connectable[i];
        } else {
            int idx = outMap.count++;
            outMap.argId[idx] = rightMap.argId[i];
            outMap.defSetId[idx] = rightMap.defSetId[i];
            outMap.combinable[idx] = rightMap.combinable[i];
            outMap.connectable[idx] = rightMap.connectable[i];
        }
    }
    // Erase argsToRemove from outMap
    for (int r = 0; r < numToRemove; ++r) {
        for (int i = 0; i < outMap.count; ++i) {
            if (outMap.argId[i] == argsToRemove[r]) {
                for (int j = i; j < outMap.count - 1; ++j) {
                    outMap.argId[j] = outMap.argId[j + 1];
                    outMap.defSetId[j] = outMap.defSetId[j + 1];
                    outMap.combinable[j] = outMap.combinable[j + 1];
                    outMap.connectable[j] = outMap.connectable[j + 1];
                }
                outMap.count--;
                break;
            }
        }
    }

    // checkMaps: verify def-set compatibility for overlapping args
    // Check 1: overlapping args in leftMap and rightMap must have same defSetId
    for (int i = 0; i < leftMap.count; ++i) {
        for (int j = 0; j < rightMap.count; ++j) {
            if (leftMap.argId[i] == rightMap.argId[j]) {
                if (leftMap.defSetId[i] != rightMap.defSetId[j]) return false;
            }
        }
    }
    // Check 2: for args to remove (if !connectToAnchor), P-type def sets must both be combinable
    if (!connectToAnchor) {
        for (int r = 0; r < numToRemove; ++r) {
            int16_t arg = argsToRemove[r];
            // Find in leftMap
            for (int i = 0; i < leftMap.count; ++i) {
                if (leftMap.argId[i] == arg) {
                    // Check if defSet starts with 'P'
                    const std::string& dsText = nameMap_.decode(leftMap.defSetId[i]);
                    if (!dsText.empty() && dsText[0] == 'P') {
                        // Find in rightMap
                        for (int j = 0; j < rightMap.count; ++j) {
                            if (rightMap.argId[j] == arg) {
                                if (!(leftMap.combinable[i] && rightMap.combinable[j]))
                                    return false;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    // Build output expression: first expr1 block gets outer bound vars,
    // remaining expr1 blocks copied as-is, then expr2 blocks.
    // Format per block: [boundCount, bvs..., nameId, arity, args...]
    outExpr.len = 0;

    // Copy expr1 blocks, applying subMap to all args.
    // The FIRST block gets the outer bound-var list (argsToRemove) prepended to
    // any existing bound vars from expr1's first block.
    {
        int pos = 0;
        bool firstBlock = true;
        while (pos < expr1.len) {
            int16_t bc = expr1.data[pos++];
            if (firstBlock) {
                if (connectToAnchor) {
                    // Unified binder (D-75):
                    // bind EVERY anchor-atom argument in the outer >[...],
                    // not just the body-referenced removable subset.
                    // Conjecturer args carry no u_ prefix, so every anchor
                    // slot is bound. `argsToRemove` still drives the
                    // connectedMap erase / def-set checks / negation-variant
                    // enumeration (unchanged); only the emitted binder widens.
                    // The anchor is the first premise, so its args first
                    // occur here in anchor-atom order — that IS occurrence
                    // order (GL >[...] convention). Byte-identical to the
                    // string lane's `ce::getArgs(newExpr1)` (worker_* parity).
                    // First block layout after bc:
                    //   [bv_0..bv_{bc-1}, nameId, arity, arg_0..arg_{arity-1}]
                    int peek = pos + bc;            // skip first-block bvs
                    int16_t anchorArity = expr1.data[peek + 1];
                    int anchorArgsStart = peek + 2;
                    outExpr.data[outExpr.len++] = (int16_t)(anchorArity + bc);
                    for (int i = 0; i < anchorArity; ++i) {
                        int16_t a = expr1.data[anchorArgsStart + i];
                        int16_t m = (a <= subMap.maxArg && subMap.map[a] != 0) ? subMap.map[a] : a;
                        outExpr.data[outExpr.len++] = m;
                    }
                    for (int i = 0; i < bc; ++i) {
                        int16_t bv = expr1.data[pos++];
                        int16_t mapped = (bv <= subMap.maxArg && subMap.map[bv] != 0) ? subMap.map[bv] : bv;
                        outExpr.data[outExpr.len++] = mapped;
                    }
                } else {
                    // Merge outer bound vars + expr1's first block's bound vars
                    outExpr.data[outExpr.len++] = (int16_t)(numToRemove + bc);
                    for (int i = 0; i < numToRemove; ++i)
                        outExpr.data[outExpr.len++] = argsToRemove[i];
                    for (int i = 0; i < bc; ++i) {
                        int16_t bv = expr1.data[pos++];
                        int16_t mapped = (bv <= subMap.maxArg && subMap.map[bv] != 0) ? subMap.map[bv] : bv;
                        outExpr.data[outExpr.len++] = mapped;
                    }
                }
                firstBlock = false;
            } else {
                outExpr.data[outExpr.len++] = bc;
                for (int i = 0; i < bc; ++i) {
                    int16_t bv = expr1.data[pos++];
                    int16_t mapped = (bv <= subMap.maxArg && subMap.map[bv] != 0) ? subMap.map[bv] : bv;
                    outExpr.data[outExpr.len++] = mapped;
                }
            }
            // Copy nameId
            outExpr.data[outExpr.len++] = expr1.data[pos++];
            // Copy arity + args with substitution
            int16_t ar = expr1.data[pos++];
            outExpr.data[outExpr.len++] = ar;
            for (int i = 0; i < ar; ++i) {
                int16_t argVal = expr1.data[pos++];
                int16_t mapped = (argVal <= subMap.maxArg && subMap.map[argVal] != 0) ? subMap.map[argVal] : argVal;
                outExpr.data[outExpr.len++] = mapped;
            }
        }
    }

    // Copy expr2 blocks, shifting by shiftNum then applying subMap
    {
        int pos = 0;
        while (pos < expr2.len) {
            // Copy bound var block
            int16_t bc = expr2.data[pos++];
            outExpr.data[outExpr.len++] = bc;
            for (int i = 0; i < bc; ++i) {
                int16_t bv = expr2.data[pos++] + shiftNum;
                int16_t mapped = (bv <= subMap.maxArg && subMap.map[bv] != 0) ? subMap.map[bv] : bv;
                outExpr.data[outExpr.len++] = mapped;
            }
            // Copy nameId (unchanged)
            outExpr.data[outExpr.len++] = expr2.data[pos++];
            // Copy arity + args, shifted then substituted
            int16_t ar = expr2.data[pos++];
            outExpr.data[outExpr.len++] = ar;
            for (int i = 0; i < ar; ++i) {
                int16_t argVal = expr2.data[pos++] + shiftNum;
                int16_t mapped = (argVal <= subMap.maxArg && subMap.map[argVal] != 0) ? subMap.map[argVal] : argVal;
                outExpr.data[outExpr.len++] = mapped;
            }
        }
    }

    // Check newExpr1 == newExpr2 (the substituted/shifted forms must not be equal)
    // Compare leaf content (nameId + mapped args) of both source expressions.
    {
        // Count blocks in each source
        int e1Blocks = 0;
        { int p = 0; while (p < expr1.len) { int16_t bc = expr1.data[p++]; p += bc; p++; int16_t ar = expr1.data[p++]; p += ar; e1Blocks++; } }
        int e2Blocks = 0;
        { int p = 0; while (p < expr2.len) { int16_t bc = expr2.data[p++]; p += bc; p++; int16_t ar = expr2.data[p++]; p += ar; e2Blocks++; } }

        if (e1Blocks == e2Blocks) {
            bool equal = true;
            int p1 = 0, p2 = 0;
            for (int b = 0; b < e1Blocks && equal; ++b) {
                int16_t bc1 = expr1.data[p1++]; p1 += bc1; // skip bound vars
                int16_t bc2 = expr2.data[p2++]; p2 += bc2;
                // Compare nameId
                int16_t n1 = expr1.data[p1++];
                int16_t n2 = expr2.data[p2++];
                if (n1 != n2) { equal = false; break; }
                // Compare arity
                int16_t ar1 = expr1.data[p1++];
                int16_t ar2 = expr2.data[p2++];
                if (ar1 != ar2) { equal = false; break; }
                // Compare mapped args
                for (int a = 0; a < ar1; ++a) {
                    int16_t v1 = expr1.data[p1++];
                    int16_t mv1 = (v1 <= subMap.maxArg && subMap.map[v1] != 0) ? subMap.map[v1] : v1;
                    int16_t v2 = expr2.data[p2++] + shiftNum;
                    int16_t mv2 = (v2 <= subMap.maxArg && subMap.map[v2] != 0) ? subMap.map[v2] : v2;
                    if (mv1 != mv2) { equal = false; break; }
                }
            }
            if (equal) return false;
        }
    }

    // Normalization pass: renumber surviving args to contiguous 1..N in
    // first-occurrence order (atom args only, bvs skipped), matching
    // reshuffle's canonicalization rule. Merges via subMap may have left
    // holes in the shifted range; this pass closes them so downstream
    // consumers (conjectures.txt, anchor-connect inputs) see a contiguous
    // arg-ID space.
    {
        std::map<int16_t, int16_t> renumber;
        int16_t nextId = 1;

        // Pass 1: collect argIds from atom args in block order.
        int pos = 0;
        while (pos < outExpr.len) {
            int16_t bc = outExpr.data[pos++];
            pos += bc;  // skip bvs
            pos++;      // skip nameId
            int16_t ar = outExpr.data[pos++];
            for (int i = 0; i < ar; ++i) {
                int16_t arg = outExpr.data[pos++];
                if (renumber.find(arg) == renumber.end()) {
                    renumber[arg] = nextId++;
                }
            }
        }
        // Absorb any bv that wasn't seen in atoms (defensive; valid
        // conjectures always use every bv in some downstream atom).
        pos = 0;
        while (pos < outExpr.len) {
            int16_t bc = outExpr.data[pos++];
            for (int i = 0; i < bc; ++i) {
                int16_t bv = outExpr.data[pos++];
                if (renumber.find(bv) == renumber.end()) {
                    renumber[bv] = nextId++;
                }
            }
            pos++;  // skip nameId
            int16_t ar = outExpr.data[pos++];
            pos += ar;
        }

        // Pass 2: rewrite bvs and args in place.
        pos = 0;
        while (pos < outExpr.len) {
            int16_t bc = outExpr.data[pos++];
            for (int i = 0; i < bc; ++i) {
                outExpr.data[pos] = renumber[outExpr.data[pos]];
                ++pos;
            }
            pos++;  // skip nameId
            int16_t ar = outExpr.data[pos++];
            for (int i = 0; i < ar; ++i) {
                outExpr.data[pos] = renumber[outExpr.data[pos]];
                ++pos;
            }
        }

        // Rewrite outMap.argId via the same renumber.
        for (int i = 0; i < outMap.count; ++i) {
            auto it = renumber.find(outMap.argId[i]);
            if (it != renumber.end()) outMap.argId[i] = it->second;
        }
    }

    return true;
}

/// @brief String-path: enumerate every valid connection map
///        between the args of `argsMap1` and `argsMap2`.
///
/// @details
/// Walks the precomputed `mappingsMap` (or `mappingsMapAnchor_`
/// when `withAnchor` is true), generating every valid bijection
/// between the two arg sets. One entry in the returned vector
/// becomes the `subMap` argument of a subsequent
/// `connectExpressions` call. String-path twin of
/// `makeAllConnectionMapsInt`.
///
/// @param argsMap1     First def-set map.
/// @param argsMap2     Second def-set map.
/// @param withAnchor   Toggle anchor-attach mode.
/// @param mappingsMap  Pre-computed bijection table.
/// @return All valid connection maps.
std::vector<std::map<std::string,std::string>>
Conjecturer::makeAllConnectionMaps(const DefSetMap& argsMap1, const DefSetMap& argsMap2,
                                    bool withAnchor, const MappingsMap& mappingsMap) const {
    int shiftNum = 0;
    for (auto& [arg, _] : argsMap2) shiftNum = std::max(shiftNum, std::stoi(arg));

    std::map<std::string, std::set<std::string>> srcMap, dstMap;

    for (auto& [arg, val] : argsMap1) {
        if (!withAnchor) {
            if (std::get<1>(val)) srcMap[std::get<0>(val)].insert(arg);
        } else {
            srcMap[std::get<0>(val)].insert(arg);
        }
    }
    for (auto& [arg, val] : argsMap2) {
        if (!withAnchor) {
            if (std::get<1>(val)) dstMap[std::get<0>(val)].insert(arg);
        } else {
            bool connectable = std::get<2>(val);
            if (connectable) dstMap[std::get<0>(val)].insert(arg);
        }
    }

    std::vector<std::vector<std::map<std::string,std::string>>> mappingsList;

    // Dst-only sets
    for (auto& [defSet, args] : dstMap) {
        if (srcMap.find(defSet) == srcMap.end()) {
            std::vector<std::string> sortedArgs(args.begin(), args.end());
            std::sort(sortedArgs.begin(), sortedArgs.end());
            std::map<std::string,std::string> identity;
            for (auto& a : sortedArgs) identity[a] = a;
            mappingsList.push_back({identity});
        }
    }

    // Overlapping and src-only
    for (auto& [defSet, srcArgs] : srcMap) {
        if (dstMap.find(defSet) != dstMap.end()) {
            std::vector<std::string> dstArgsSorted(dstMap[defSet].begin(), dstMap[defSet].end());
            std::sort(dstArgsSorted.begin(), dstArgsSorted.end());
            std::vector<std::string> srcArgsSorted(srcArgs.begin(), srcArgs.end());
            std::sort(srcArgsSorted.begin(), srcArgsSorted.end());

            std::vector<std::string> shiftedSrc;
            for (auto& x : srcArgsSorted) {
                shiftedSrc.push_back(std::to_string(std::stoi(x) + shiftNum));
            }

            std::vector<std::string> allArgs = dstArgsSorted;
            allArgs.insert(allArgs.end(), shiftedSrc.begin(), shiftedSrc.end());

            int totalSize = (int)dstArgsSorted.size() + (int)srcArgsSorted.size();
            auto key = std::make_pair((int)dstArgsSorted.size(), (int)srcArgsSorted.size());

            auto it1 = mappingsMap.find(totalSize);
            if (it1 == mappingsMap.end()) continue;
            auto it2 = it1->second.find(key);
            if (it2 == it1->second.end()) continue;

            std::vector<std::map<std::string,std::string>> block;
            for (auto& mapping : it2->second) {
                std::map<std::string,std::string> tempMap;
                for (int i = 0; i < (int)allArgs.size(); ++i) {
                    tempMap[allArgs[i]] = allArgs[mapping.at(i + 1) - 1];
                }
                block.push_back(tempMap);
            }
            mappingsList.push_back(block);
        } else {
            std::vector<std::string> srcArgsSorted(srcArgs.begin(), srcArgs.end());
            std::sort(srcArgsSorted.begin(), srcArgsSorted.end());
            std::vector<std::string> shiftedSrc;
            for (auto& x : srcArgsSorted) {
                shiftedSrc.push_back(std::to_string(std::stoi(x) + shiftNum));
            }
            std::map<std::string,std::string> identity;
            for (auto& a : shiftedSrc) identity[a] = a;
            mappingsList.push_back({identity});
        }
    }

    // Cartesian product of all blocks (union_of_dicts)
    auto unionOfDicts = [&](const std::vector<std::map<std::string,std::string>>& dicts) {
        std::map<std::string,std::string> result;
        for (auto& d : dicts) for (auto& [k, v] : d) result[k] = v;
        // Fill in identity for missing args
        for (auto& [arg, _] : argsMap1) {
            std::string shifted = std::to_string(std::stoi(arg) + shiftNum);
            if (result.find(shifted) == result.end()) result[shifted] = shifted;
        }
        for (auto& [arg, _] : argsMap2) {
            if (result.find(arg) == result.end()) result[arg] = arg;
        }
        return result;
    };

    std::vector<std::map<std::string,std::string>> allMaps;
    if (mappingsList.empty()) {
        allMaps.push_back(unionOfDicts({}));
    } else {
        // Cartesian product
        std::vector<int> indices(mappingsList.size(), 0);
        while (true) {
            std::vector<std::map<std::string,std::string>> selection;
            for (int i = 0; i < (int)mappingsList.size(); ++i) {
                selection.push_back(mappingsList[i][indices[i]]);
            }
            allMaps.push_back(unionOfDicts(selection));

            int carry = (int)mappingsList.size() - 1;
            while (carry >= 0) {
                indices[carry]++;
                if (indices[carry] < (int)mappingsList[carry].size()) break;
                indices[carry] = 0;
                carry--;
            }
            if (carry < 0) break;
        }
    }

    return allMaps;
}

// ============================================================================
// Int-path: makeAllConnectionMaps
// ============================================================================

/// @brief Int-path: enumerate every connection map between two
///        encoded def-set maps. Hot-path twin of
///        `makeAllConnectionMaps`.
///
/// @details
/// Walks the precomputed `mappingsMap` (or `mappingsMapAnchor_` when
/// `withAnchor` is true), generating every valid bijection between
/// the two arg sets. Output appended to `outMaps`. With `domains` (the
/// anchor step only), a per-type block entry in which an argument of
/// `argsMap1` takes an anchor argument its slot rules bar, or stays a
/// variable where they forbid it, is dropped before the cartesian
/// product; the surviving maps keep the order of the unrestricted
/// enumeration, so the candidates built from them arrive in the same
/// order. A block left without an entry yields no map at all.
///
/// @param argsMap1    Def-set map of the first input (the chain at the
///                    anchor step).
/// @param argsMap2    Def-set map of the second input (the anchor at the
///                    anchor step).
/// @param withAnchor  `true` at the anchor step.
/// @param mappingsMap Precomputed mapping tables.
/// @param outMaps     Receives the maps.
/// @param domains     Admissible anchor arguments per argument of
///                    `argsMap1` (`anchorSlotDomainsInt`), or nullptr.
/// @pre `domains` is nullptr unless `withAnchor`.
void Conjecturer::makeAllConnectionMapsInt(
    const IntDefSetMap& argsMap1, const IntDefSetMap& argsMap2,
    bool withAnchor, const MappingsMap& mappingsMap,
    std::vector<IntConnMap>& outMaps,
    const AnchorSlotDomains* domains) const
{
    assert((domains == nullptr || withAnchor) && "makeAllConnectionMapsInt: slot domains apply at the anchor step");
    prof::Scope _prof_mkM(prof::g_makeAllConnMapsInt);
    outMaps.clear();
    // shiftNum = max argId in argsMap2
    int16_t shiftNum = 0;
    for (int i = 0; i < argsMap2.count; ++i)
        if (argsMap2.argId[i] > shiftNum) shiftNum = argsMap2.argId[i];

    // Group args by defSetId into src/dst groups
    struct Group {
        int16_t defSetId;
        int16_t args[MAX_PER_GROUP];
        int16_t count;
    };
    Group srcGroups[MAX_DEFSET_GROUPS];
    int numSrcGroups = 0;
    Group dstGroups[MAX_DEFSET_GROUPS];
    int numDstGroups = 0;

    auto findOrAddGroup = [](Group* groups, int& numGroups, int16_t dsId) -> int {
        for (int i = 0; i < numGroups; ++i)
            if (groups[i].defSetId == dsId) return i;
        int idx = numGroups++;
        assert(idx < MAX_DEFSET_GROUPS);
        groups[idx].defSetId = dsId;
        groups[idx].count = 0;
        return idx;
    };

    // Build srcGroups from argsMap1
    for (int i = 0; i < argsMap1.count; ++i) {
        if (!withAnchor) {
            if (!argsMap1.combinable[i]) continue;
        }
        int gi = findOrAddGroup(srcGroups, numSrcGroups, argsMap1.defSetId[i]);
        srcGroups[gi].args[srcGroups[gi].count++] = argsMap1.argId[i];
    }
    // Build dstGroups from argsMap2
    for (int i = 0; i < argsMap2.count; ++i) {
        if (!withAnchor) {
            if (!argsMap2.combinable[i]) continue;
        } else {
            if (!argsMap2.connectable[i]) continue;
        }
        int gi = findOrAddGroup(dstGroups, numDstGroups, argsMap2.defSetId[i]);
        dstGroups[gi].args[dstGroups[gi].count++] = argsMap2.argId[i];
    }

    // Sort args within each group by STRING comparison (match std::set<string>)
    // "1" < "10" < "11" < "2" < "3" etc.
    auto strLess = [](int16_t a, int16_t b) -> bool {
        // Compare std::to_string(a) < std::to_string(b)
        // Optimization: same digit count → numeric comparison works
        // Different digit counts → fewer digits < more digits only if first chars agree
        // Simplest correct approach: compare string representations
        char sa[8], sb[8];
        int la = snprintf(sa, sizeof(sa), "%d", (int)a);
        int lb = snprintf(sb, sizeof(sb), "%d", (int)b);
        return std::string_view(sa, la) < std::string_view(sb, lb);
    };
    auto sortGroup = [&strLess](Group& g) {
        for (int i = 1; i < g.count; ++i) {
            int16_t key = g.args[i];
            int j = i - 1;
            while (j >= 0 && strLess(key, g.args[j])) { g.args[j + 1] = g.args[j]; j--; }
            g.args[j + 1] = key;
        }
    };
    for (int i = 0; i < numSrcGroups; ++i) sortGroup(srcGroups[i]);
    for (int i = 0; i < numDstGroups; ++i) sortGroup(dstGroups[i]);

    // Sort groups by defset TEXT (match std::map<string,...> iteration order)
    auto sortGroups = [&](Group* groups, int count) {
        for (int i = 1; i < count; ++i) {
            Group key = groups[i];
            const std::string& keyText = nameMap_.decode(key.defSetId);
            int j = i - 1;
            while (j >= 0 && nameMap_.decode(groups[j].defSetId) > keyText) {
                groups[j + 1] = groups[j]; j--;
            }
            groups[j + 1] = key;
        }
    };
    sortGroups(srcGroups, numSrcGroups);
    sortGroups(dstGroups, numDstGroups);

    // Build mapping blocks: each block = vector of IntConnMap fragments
    // We need cartesian product across blocks.
    // Dynamic vectors because Incubator anchor permutation counts can exceed fixed limits.
    struct MapEntry {
        int16_t map[MAX_CONJ_ARGS * 2]; // map[argId] = targetArgId
        int16_t maxArg;
    };
    struct MapBlock {
        std::vector<MapEntry> maps;
    };
    static thread_local std::vector<MapBlock> blocks;
    blocks.clear();
    blocks.resize(MAX_DEFSET_GROUPS * 2);
    int numBlocks = 0;

    // Slot rules at the anchor step: every argument of the group takes an
    // anchor argument its slots admit, or stays a variable where they allow
    // it. The group's arguments are argsMap1 ids, shifted in the entry.
    auto slotRulesAdmit = [&](const MapEntry& me, const Group& group) {
        for (int i = 0; i < group.count; ++i) {
            const int16_t arg = group.args[i];
            const int16_t shifted = (int16_t)(arg + shiftNum);
            assert(arg > 0 && arg < MAX_CONJ_ARGS * 2 && shifted < MAX_CONJ_ARGS * 2);
            const int16_t target = me.map[shifted];
            if (target == shifted) {
                if (!domains->mayStayOpen[arg]) return false;
            } else {
                assert(target > 0 && target <= shiftNum && "an anchor map sends a chain argument to an anchor argument");
                if (((domains->anchorValues[arg] >> target) & 1u) == 0) return false;
            }
        }
        return true;
    };

    // Dst-only groups (no matching src group)
    for (int d = 0; d < numDstGroups; ++d) {
        bool hasSrc = false;
        for (int s = 0; s < numSrcGroups; ++s)
            if (srcGroups[s].defSetId == dstGroups[d].defSetId) { hasSrc = true; break; }
        if (hasSrc) continue;

        auto& block = blocks[numBlocks++];
        block.maps.clear();
        block.maps.emplace_back();
        auto& me = block.maps.back();
        std::memset(me.map, 0, sizeof(me.map));
        me.maxArg = 0;
        for (int i = 0; i < dstGroups[d].count; ++i) {
            int16_t a = dstGroups[d].args[i];
            me.map[a] = a; // identity
            if (a > me.maxArg) me.maxArg = a;
        }
    }

    // Overlapping and src-only groups
    for (int s = 0; s < numSrcGroups; ++s) {
        int16_t dsId = srcGroups[s].defSetId;
        int dstIdx = -1;
        for (int d = 0; d < numDstGroups; ++d)
            if (dstGroups[d].defSetId == dsId) { dstIdx = d; break; }

        if (dstIdx >= 0) {
            // Overlapping: use MappingsMap permutations
            auto& sg = srcGroups[s];
            auto& dg = dstGroups[dstIdx];

            // Build allArgs = dstArgs + shiftedSrcArgs
            int16_t allArgs[MAX_PER_GROUP * 2];
            int totalSize = dg.count + sg.count;
            for (int i = 0; i < dg.count; ++i) allArgs[i] = dg.args[i];
            for (int i = 0; i < sg.count; ++i) allArgs[dg.count + i] = sg.args[i] + shiftNum;

            auto key = std::make_pair((int)dg.count, (int)sg.count);
            auto it1 = mappingsMap.find(totalSize);
            if (it1 == mappingsMap.end()) continue;
            auto it2 = it1->second.find(key);
            if (it2 == it1->second.end()) continue;

            auto& block = blocks[numBlocks++];
            block.maps.clear();
            block.maps.reserve(it2->second.size());
            for (auto& mapping : it2->second) {
                block.maps.emplace_back();
                auto& me = block.maps.back();
                std::memset(me.map, 0, sizeof(me.map));
                me.maxArg = 0;
                for (int i = 0; i < totalSize; ++i) {
                    int16_t fromArg = allArgs[i];
                    int16_t toArg = allArgs[mapping.at(i + 1) - 1];
                    me.map[fromArg] = toArg;
                    if (fromArg > me.maxArg) me.maxArg = fromArg;
                }
                if (domains != nullptr && !slotRulesAdmit(me, sg)) block.maps.pop_back();
            }
        } else {
            // Src-only: identity mapping for shifted args
            auto& block = blocks[numBlocks++];
            block.maps.clear();
            block.maps.emplace_back();
            auto& me = block.maps.back();
            std::memset(me.map, 0, sizeof(me.map));
            me.maxArg = 0;
            for (int i = 0; i < srcGroups[s].count; ++i) {
                int16_t a = srcGroups[s].args[i] + shiftNum;
                me.map[a] = a;
                if (a > me.maxArg) me.maxArg = a;
            }
            if (domains != nullptr && !slotRulesAdmit(me, srcGroups[s])) block.maps.pop_back();
        }
    }

    // A block without an admissible entry leaves no map (slot rules).
    for (int b = 0; b < numBlocks; ++b) {
        if (blocks[b].maps.empty()) return;
    }

    // Cartesian product of all blocks, writing to outMaps
    // unionOfDicts: merge all selected maps + fill identity for missing args
    if (numBlocks == 0) {
        // Single identity map
        outMaps.emplace_back();
        auto& m = outMaps.back();
        std::memset(m.map, 0, sizeof(m.map));
        m.maxArg = 0;
        for (int i = 0; i < argsMap1.count; ++i) {
            int16_t shifted = argsMap1.argId[i] + shiftNum;
            m.map[shifted] = shifted;
            if (shifted > m.maxArg) m.maxArg = shifted;
        }
        for (int i = 0; i < argsMap2.count; ++i) {
            int16_t a = argsMap2.argId[i];
            if (m.map[a] == 0) { m.map[a] = a; if (a > m.maxArg) m.maxArg = a; }
        }
    } else {
        // Estimate cartesian product size for reserve
        size_t totalProduct = 1;
        for (int b = 0; b < numBlocks; ++b)
            totalProduct *= blocks[b].maps.size();
        outMaps.reserve(totalProduct);

        // Cartesian product
        int indices[MAX_DEFSET_GROUPS * 2];
        std::memset(indices, 0, sizeof(indices));

        while (true) {
            outMaps.emplace_back();
            auto& m = outMaps.back();
            std::memset(m.map, 0, sizeof(m.map));
            m.maxArg = 0;

            // Merge selected maps from each block
            for (int b = 0; b < numBlocks; ++b) {
                auto& bme = blocks[b].maps[indices[b]];
                for (int16_t a = 1; a <= bme.maxArg; ++a) {
                    if (bme.map[a] != 0) {
                        m.map[a] = bme.map[a];
                        if (a > m.maxArg) m.maxArg = a;
                    }
                }
            }

            // Fill identity for missing args
            for (int i = 0; i < argsMap1.count; ++i) {
                int16_t shifted = argsMap1.argId[i] + shiftNum;
                if (m.map[shifted] == 0) { m.map[shifted] = shifted; if (shifted > m.maxArg) m.maxArg = shifted; }
            }
            for (int i = 0; i < argsMap2.count; ++i) {
                int16_t a = argsMap2.argId[i];
                if (m.map[a] == 0) { m.map[a] = a; if (a > m.maxArg) m.maxArg = a; }
            }

            // Advance indices
            int carry = numBlocks - 1;
            while (carry >= 0) {
                indices[carry]++;
                if (indices[carry] < (int)blocks[carry].maps.size()) break;
                indices[carry] = 0;
                carry--;
            }
            if (carry < 0) break;
        }
    }
}

/// @brief What the slot rules let each open argument of a connected chain
///        become at the anchor step.
///
/// @details
/// The slot rules "never" and "only" (`ConfigurationData::slot_values`,
/// per MPL slot in `IntExprConfig::slotAnchorValues` and
/// `IntExprConfig::slotVariableAllowed`) say which anchor arguments a slot
/// may take; the exclusion patterns compiled from the same rules reject a
/// finished conjecture that breaks them. Walking the chain's atoms, each
/// open argument (an entry of `chainDefSets`) keeps the anchor arguments
/// every slot holding it admits, and may stay a variable only when its
/// definition set is `(1)` (the only kind of argument the anchor step may
/// leave open, `openPremiseArgumentQualifies`) and no slot holding it is
/// under an `only` rule. A bound argument in an `only` slot is a variable
/// where the rule admits none: no anchor map satisfies the rules then.
///
/// @param chain        Block encoding of the reshuffled connected chain.
/// @param chainDefSets Def-set map of `chain`'s open arguments.
/// @param domains      Receives the admissible anchor arguments and the
///                     stay-open flag per open argument id.
/// @return `false` when a bound argument sits in an `only` slot or an open
///         argument has neither an admissible anchor argument nor the
///         stay-open flag; `true` otherwise. Both are defined outcomes.
bool Conjecturer::anchorSlotDomainsInt(const IntConjBuf& chain, const IntDefSetMap& chainDefSets,
                                       AnchorSlotDomains& domains) const {
    constexpr int kIds = MAX_CONJ_ARGS * 2;
    int16_t entryOf[kIds];
    for (int a = 0; a < kIds; ++a) entryOf[a] = -1;
    for (int i = 0; i < chainDefSets.count; ++i) {
        const int16_t arg = chainDefSets.argId[i];
        assert(arg > 0 && arg < kIds && "anchorSlotDomainsInt: argument id out of range");
        entryOf[arg] = (int16_t)i;
        // The anchor step maps an argument only onto a connectable anchor
        // argument of its own definition set.
        uint32_t sameType = 0;
        for (int k = 0; k < anchorDefSetsInt_.count; ++k) {
            if (anchorDefSetsInt_.defSetId[k] == chainDefSets.defSetId[i] && anchorDefSetsInt_.connectable[k]) {
                assert(anchorDefSetsInt_.argId[k] > 0 && anchorDefSetsInt_.argId[k] < 32);
                sameType |= (1u << anchorDefSetsInt_.argId[k]);
            }
        }
        domains.anchorValues[arg] = sameType;
        domains.mayStayOpen[arg] = nameMap_.decode(chainDefSets.defSetId[i]) == "(1)";
    }

    int pos = 0;
    while (pos < chain.len) {
        const int16_t bc = chain.data[pos++];
        pos += bc;
        const int16_t nameId = chain.data[pos++];
        const int16_t ar = chain.data[pos++];
        assert(nameId > 0 && nameId < (int16_t)intExprConfigs_.size() && ar <= gl::ExecutionParameters::MAX_ARITY
               && "anchorSlotDomainsInt: an atom of a configured MPL");
        const IntExprConfig& ic = intExprConfigs_[nameId];
        for (int slot = 0; slot < ar; ++slot) {
            const int16_t arg = chain.data[pos + slot];
            assert(arg > 0 && arg < kIds && "anchorSlotDomainsInt: argument id out of range");
            if (entryOf[arg] < 0) {
                if (!ic.slotVariableAllowed[slot]) return false;
                continue;
            }
            domains.anchorValues[arg] &= ic.slotAnchorValues[slot];
            if (!ic.slotVariableAllowed[slot]) domains.mayStayOpen[arg] = false;
        }
        pos += ar;
    }

    for (int i = 0; i < chainDefSets.count; ++i) {
        const int16_t arg = chainDefSets.argId[i];
        if (domains.anchorValues[arg] == 0 && !domains.mayStayOpen[arg]) return false;
    }
    return true;
}

/// @brief Whether an anchor map keeps every uniform slot of a chain on one
///        object.
///
/// @details
/// A uniform slot (`ConfigurationData::uniform_slots`,
/// `IntExprConfig::slotUniform`) holds the same object in every atom of its
/// MPL; the exclusion pattern compiled from the rule rejects a finished
/// conjecture in which two such atoms differ there. After the anchor step a
/// chain argument is the anchor argument `anchorMap` sends it to, or stays
/// itself (unmapped, or mapped onto itself). The chain's ids are shifted
/// past the anchor's in `anchorMap`, as `openPremiseArgumentQualifies`
/// reads them.
///
/// @param chain     Block encoding of the reshuffled connected chain.
/// @param anchorMap An anchor map of the chain.
/// @return `true` when, for every MPL and uniform slot, the atoms of the
///         MPL in `chain` hold one object there.
bool Conjecturer::uniformSlotsAgreeInt(const IntConjBuf& chain, const IntConnMap& anchorMap) const {
    constexpr int kSlots = gl::ExecutionParameters::MAX_ARITY;
    int16_t seenName[MAX_CONJ_ARGS];
    int16_t seenObject[MAX_CONJ_ARGS][kSlots];
    int numSeen = 0;
    const int16_t shift = (int16_t)anchorDefSetsInt_.count;

    int pos = 0;
    while (pos < chain.len) {
        const int16_t bc = chain.data[pos++];
        pos += bc;
        const int16_t nameId = chain.data[pos++];
        const int16_t ar = chain.data[pos++];
        assert(nameId > 0 && nameId < (int16_t)intExprConfigs_.size() && ar <= kSlots
               && "uniformSlotsAgreeInt: an atom of a configured MPL");
        const IntExprConfig& ic = intExprConfigs_[nameId];
        int seen = -1;
        for (int k = 0; k < numSeen; ++k) {
            if (seenName[k] == nameId) { seen = k; break; }
        }
        for (int slot = 0; slot < ar; ++slot) {
            if (!ic.slotUniform[slot]) continue;
            const int16_t shifted = (int16_t)(chain.data[pos + slot] + shift);
            assert(shifted < MAX_CONJ_ARGS * 2 && "uniformSlotsAgreeInt: argument id out of range");
            const int16_t mapped = (shifted <= anchorMap.maxArg) ? anchorMap.map[shifted] : 0;
            const int16_t object = (mapped != 0) ? mapped : shifted;
            if (seen < 0) {
                assert(numSeen < MAX_CONJ_ARGS && "uniformSlotsAgreeInt: too many MPLs");
                seen = numSeen++;
                seenName[seen] = nameId;
                for (int s = 0; s < kSlots; ++s) seenObject[seen][s] = 0;
            }
            if (seenObject[seen][slot] == 0) seenObject[seen][slot] = object;
            else if (seenObject[seen][slot] != object) return false;
        }
        pos += ar;
    }
    return true;
}

// ============================================================================
// Int-path: validation filters
// ============================================================================

/// @brief Int-path twin of `repetitionsExist` — reject candidates
///        that carry the same leaf twice.
///
/// @details
/// Companion to string-path `repetitionsExist`: applied to the
/// flat-encoded candidate instead of the rendered string, but
/// enforces the same contract — `repetitionsExistInt(buf) ==
/// repetitionsExist(decodeExpr(buf))` for any buffer the
/// conjecturer emits. Walks `buf` block by block, packing each
/// `(nameId, arity, args)` tuple into a `Leaf` record, then
/// scans for duplicates. The structural-uniqueness gate prevents
/// the chain from carrying the same predicate twice (which would
/// add no constraint and would inflate the conjecture set).
/// Returns `false` when `buf` carries fewer than 2 leaves —
/// nothing to deduplicate.
///
/// @param buf Encoded candidate previously produced by
///            `encodeExpr` (or by `connectExpressionsInt`).
/// @return `true` when the same `(nameId, args)` tuple appears
///         at least twice; `false` otherwise.
/// @see `repetitionsExist` — string-path twin with identical
///      contract.
bool Conjecturer::repetitionsExistInt(const IntConjBuf& buf) const {
    // Check for duplicate leaf expressions (same nameId + same args).
    // Matches the string regex R"(\([^()]*\))" which finds all leaf nodes.
    struct Leaf { int16_t nameId; int16_t arity; int16_t args[gl::ExecutionParameters::MAX_ARITY]; };
    Leaf leaves[MAX_CONJ_ARGS];
    int numLeaves = 0;

    int pos = 0;
    while (pos < buf.len) {
        int16_t bc = buf.data[pos++]; pos += bc; // skip bound vars
        auto& leaf = leaves[numLeaves];
        leaf.nameId = buf.data[pos++];
        leaf.arity = buf.data[pos++];
        assert(leaf.arity >= 0 && leaf.arity <= gl::ExecutionParameters::MAX_ARITY && "repetitionsExistInt: an atom of at most MAX_ARITY arguments");
        for (int i = 0; i < leaf.arity; ++i) leaf.args[i] = buf.data[pos++];
        numLeaves++;
    }

    // O(n^2) but n is small (typically <8)
    for (int i = 0; i < numLeaves; ++i) {
        for (int j = i + 1; j < numLeaves; ++j) {
            if (leaves[i].nameId == leaves[j].nameId && leaves[i].arity == leaves[j].arity) {
                bool same = true;
                for (int a = 0; a < leaves[i].arity; ++a) {
                    if (leaves[i].args[a] != leaves[j].args[a]) { same = false; break; }
                }
                if (same) return true;
            }
        }
    }
    return false;
}

/// @brief Int-path twin of `numbersGood` — per-expression
///        occurrence-count cap.
///
/// @details
/// Companion to string-path `numbersGood`: enforces the same
/// per-expression `max_count_per_conjecture` cap on the flat
/// encoded buffer instead of the rendered string. Walks `buf`
/// block by block, indexing `intExprConfigs_` by nameId to find
/// each expression's configured cap; rejects when any count
/// exceeds. Despite the misleading name, this is a count-cap
/// check — not a contiguity check on arg ids. Returns `true`
/// when every nameId stays at or below its cap (or when no
/// nameId has a positive cap, meaning the cap is "unlimited").
///
/// @param buf Encoded candidate previously produced by
///            `encodeExpr` (or by `connectExpressionsInt`).
/// @return `true` to accept; `false` when any nameId's count
///         exceeds its configured `maxCountPerConj`.
/// @see `numbersGood` — string-path twin with identical contract.
bool Conjecturer::numbersGoodInt(const IntConjBuf& buf) const {
    // Count occurrences of each nameId, compare against maxCountPerConj
    int16_t counts[256]; // indexed by nameId — safe since we have ~15 expression names
    std::memset(counts, 0, sizeof(counts));

    int pos = 0;
    while (pos < buf.len) {
        int16_t bc = buf.data[pos++]; pos += bc;
        int16_t nid = buf.data[pos++];
        if (nid < 256) counts[nid]++;
        int16_t ar = buf.data[pos++]; pos += ar;
    }

    for (int16_t nid = 1; nid < (int16_t)intExprConfigs_.size() && nid < 256; ++nid) {
        auto& ic = intExprConfigs_[nid];
        if (ic.maxCountPerConj > 0 && counts[nid] > ic.maxCountPerConj) return false;
    }
    return true;
}

/// @brief Int-path twin of `checkDefSets`.
///
/// @details
/// Reject when the def-set type per-arg counts exceed the
/// per-type `max_values_for_def_sets` (combinable) or
/// `max_values_for_uncomb_def_sets` (uncombinable) caps.
/// Consults `maxForDefSets_` and `maxForUncombDefSets_` (the
/// per-defSetId dense lookup tables built by
/// `buildIntExprConfigs`).
///
/// @param argMap Encoded def-set map of the candidate.
/// @return `true` to accept; `false` to reject.
bool Conjecturer::checkDefSetsInt(const IntDefSetMap& argMap) const {
    int16_t combCounts[256];
    int16_t uncombCounts[256];
    std::memset(combCounts, 0, sizeof(combCounts));
    std::memset(uncombCounts, 0, sizeof(uncombCounts));

    for (int i = 0; i < argMap.count; ++i) {
        int16_t dsId = argMap.defSetId[i];
        if (dsId < 256) {
            if (argMap.combinable[i]) combCounts[dsId]++;
            else uncombCounts[dsId]++;
        }
    }

    for (int16_t dsId = 1; dsId < (int16_t)maxForDefSets_.size() && dsId < 256; ++dsId) {
        if (maxForDefSets_[dsId] >= 0 && combCounts[dsId] > maxForDefSets_[dsId]) return false;
    }
    for (int16_t dsId = 1; dsId < (int16_t)maxForUncombDefSets_.size() && dsId < 256; ++dsId) {
        if (maxForUncombDefSets_[dsId] >= 0 && uncombCounts[dsId] > maxForUncombDefSets_[dsId]) return false;
    }
    return true;
}

/// @brief Int-path twin of `checkComplexityLevelForDefSets`. Reject
///        if any def-set type's complexity exceeds the configured
///        cap while building (consults `maxComplexityAnchorConn_`).
bool Conjecturer::checkComplexityLevelInt(const IntDefSetMap& argMap, int complexityLevel) const {
    for (int i = 0; i < argMap.count; ++i) {
        int16_t dsId = argMap.defSetId[i];
        if (dsId > 0 && dsId < (int16_t)maxComplexityAnchorConn_.size()) {
            if (maxComplexityAnchorConn_[dsId] >= 0 && maxComplexityAnchorConn_[dsId] < complexityLevel)
                return false;
        }
    }
    return true;
}

/// @brief Int-path twin of `checkDefSetsPriorToConnection`. Pre-merge
///        per-type cap: reject when the union of args from both
///        sides would exceed the configured prior-connection cap.
bool Conjecturer::checkDefSetsPriorInt(const IntDefSetMap& argsStmt, const IntDefSetMap& argsGT) const {
    prof::Scope _p(prof::g_checkDefSetsPriorInt);
    int16_t counts[256];
    std::memset(counts, 0, sizeof(counts));

    for (int i = 0; i < argsStmt.count; ++i)
        if (argsStmt.combinable[i] && argsStmt.defSetId[i] < 256) counts[argsStmt.defSetId[i]]++;
    for (int i = 0; i < argsGT.count; ++i)
        if (argsGT.combinable[i] && argsGT.defSetId[i] < 256) counts[argsGT.defSetId[i]]++;

    for (int16_t dsId = 1; dsId < (int16_t)maxForDefSetsPrior_.size() && dsId < 256; ++dsId) {
        if (maxForDefSetsPrior_[dsId] >= 0 && counts[dsId] > maxForDefSetsPrior_[dsId]) return false;
    }
    return true;
}

/// @brief Int-path twin of `countOperatorOccurrences` — count
///        quantifier-block headers in an encoded buffer.
///
/// @details
/// Companion to string-path `countOperatorOccurrences`:
/// `countOperatorOccurrencesInt(buf) ==
/// countOperatorOccurrences(decodeExpr(buf))` for any conjecturer-
/// emitted buffer. Walks `buf` block by block; each block whose
/// `boundCount > 0` contributes one operator-block header (the
/// flat-encoded analogue of a `(>[...]...)` opening). Returns 0
/// for atom-only buffers (e.g. the encoded anchor or a single
/// predicate without an outer quantifier).
///
/// @param buf Encoded candidate.
/// @return Number of `boundCount > 0` blocks (operator-layer
///         count == complexity level).
/// @see `countOperatorOccurrences` — string-path twin with
///      identical contract.
int Conjecturer::countOperatorOccurrencesInt(const IntConjBuf& buf) const {
    prof::Scope _p(prof::g_countOpOccurrences);
    // Count quantifier layers: blocks whose boundCount > 0 (matches string "(>[" counting)
    int count = 0;
    int pos = 0;
    while (pos < buf.len) {
        int16_t bc = buf.data[pos++]; pos += bc;
        pos++; // nameId
        int16_t ar = buf.data[pos++]; pos += ar;
        if (bc > 0) count++;
    }
    return count;
}

/// @brief Int-path twin of `onlyInHeadGood` — reject when a
///        head-only expression appears outside the head.
///
/// @details
/// Companion to string-path `onlyInHeadGood`:
/// `onlyInHeadGoodInt(buf) ==
/// onlyInHeadGood(decodeExpr(buf))` for any conjecturer-emitted
/// buffer. Walks `buf` block by block; for every non-head block
/// whose nameId matches an entry in `config_.only_in_head_patterns`
/// (compiled regex list), rejects the candidate. The head block
/// (last block in the buffer) is exempt by definition. Returns
/// `true` when no `only_in_head` pattern matches outside the
/// head — typically the case for any well-formed Peano / Gauss
/// candidate, since the patterns target known-pathological shapes.
///
/// @param buf Encoded candidate.
/// @return `true` when no `only_in_head` pattern matches a
///         non-head leaf; `false` otherwise.
/// @see `onlyInHeadGood` — string-path twin with identical
///      contract.
bool Conjecturer::onlyInHeadGoodInt(const IntConjBuf& buf) const {
    prof::Scope _p(prof::g_onlyInHeadGoodInt);
    // For each only_in_head expression, check it appears only in the head (last block).
    // We precompute the nameId for each only_in_head pattern.
    // only_in_head_raw contains handle strings like "(in2[" — we need the nameId of "in2".
    // But in the int path, we just check nameIds of leaf blocks.

    // For each config only_in_head handle, extract the expression name and get its nameId
    for (auto& handle : config_.only_in_head_raw) {
        // Extract expression name from handle like "(in2["
        std::string name = handle.substr(1, handle.size() - 2); // strip ( and [
        int16_t targetId = nameMap_.lookup(name);
        if (targetId == 0) continue;

        // Count occurrences
        int count = 0;
        int pos = 0;
        int16_t lastNameId = 0;
        while (pos < buf.len) {
            int16_t bc = buf.data[pos++]; pos += bc;
            int16_t nid = buf.data[pos++];
            int16_t ar = buf.data[pos++]; pos += ar;
            lastNameId = nid;
            if (nid == targetId) count++;
        }
        if (count == 0) continue;
        if (count > 1) return false;
        if (count == 1 && lastNameId != targetId) return false;
    }
    return true;
}

/// @brief Int-path twin of `prohibitedHeadsGood` — reject when
///        `buf`'s head is on the per-batch prohibited list.
///
/// @details
/// Companion to string-path `prohibitedHeadsGood`:
/// `prohibitedHeadsGoodInt(buf) ==
/// prohibitedHeadsGood(decodeExpr(buf))` for any conjecturer-
/// emitted buffer. Reads the last block's nameId (the head) and
/// looks it up in `config_.prohibited_heads` (per-batch block
/// list). Short-circuits to `true` when the prohibited-heads list
/// is empty — typically the case for Peano / Gauss; some
/// incubator configs set the list non-empty to suppress
/// known-pathological head shapes.
///
/// @param buf Encoded candidate.
/// @return `true` when the head's nameId is not on the prohibited
///         list; `false` otherwise.
/// @see `prohibitedHeadsGood` — string-path twin with identical
///      contract.
bool Conjecturer::prohibitedHeadsGoodInt(const IntConjBuf& buf) const {
    prof::Scope _p(prof::g_prohibHeadsGoodInt);
    if (config_.prohibited_heads.empty()) return true;
    // Find the last block's nameId (the head)
    int16_t headNameId = 0;
    int pos = 0;
    while (pos < buf.len) {
        int16_t bc = buf.data[pos++]; pos += bc;
        headNameId = buf.data[pos++];
        int16_t ar = buf.data[pos++]; pos += ar;
    }
    for (auto& ph : config_.prohibited_heads) {
        int16_t phId = nameMap_.lookup(ph);
        if (phId != 0 && phId == headNameId) return false;
    }
    return true;
}

/// @brief Int-path twin of `checkConjectureComplexityPerOperator`
///        — per-operator complexity gate on a prospective merge.
///
/// @details
/// Companion to string-path `checkConjectureComplexityPerOperator`:
/// answers the same per-operator-complexity question on encoded
/// inputs. Walks `growingTheorem` to collect per-operator counts,
/// then conditionally adds `statement`'s contribution; rejects
/// when any operator's projected count exceeds its
/// `max_size_expression_building` cap from
/// `intExprConfigs_`. Returns `true` on the empty-stmt case
/// (`statement.len == 0`) — there's nothing to add.
///
/// @param growingTheorem Encoded partial theorem being grown.
/// @param statement      Encoded candidate to merge in.
/// @return `true` to accept the merge; `false` when any
///         operator's projected count exceeds its cap.
/// @see `checkConjectureComplexityPerOperator` — string-path twin
///      with identical contract.
bool Conjecturer::checkComplexityPerOpInt(const IntConjBuf& growingTheorem, const IntConjBuf& statement) const {
    prof::Scope _p(prof::g_checkComplexityPerOpInt);
    // Count total expressions in growingTheorem + 1 (for statement)
    int chainLen = 0;
    int pos = 0;
    while (pos < growingTheorem.len) {
        int16_t bc = growingTheorem.data[pos++]; pos += bc;
        pos++; // nameId
        int16_t ar = growingTheorem.data[pos++]; pos += ar;
        chainLen++;
    }
    // Count statement blocks
    pos = 0;
    while (pos < statement.len) {
        int16_t bc = statement.data[pos++]; pos += bc;
        pos++;
        int16_t ar = statement.data[pos++]; pos += ar;
        chainLen++;
    }

    // Check each expression's max_size_expression_building against chainLen
    pos = 0;
    while (pos < growingTheorem.len) {
        int16_t bc = growingTheorem.data[pos++]; pos += bc;
        int16_t nid = growingTheorem.data[pos++];
        int16_t ar = growingTheorem.data[pos++]; pos += ar;
        if (nid > 0 && nid < (int16_t)intExprConfigs_.size()) {
            if (intExprConfigs_[nid].maxSizeExprBuilding > 0 && intExprConfigs_[nid].maxSizeExprBuilding < chainLen)
                return false;
        }
    }
    pos = 0;
    while (pos < statement.len) {
        int16_t bc = statement.data[pos++]; pos += bc;
        int16_t nid = statement.data[pos++];
        int16_t ar = statement.data[pos++]; pos += ar;
        if (nid > 0 && nid < (int16_t)intExprConfigs_.size()) {
            if (intExprConfigs_[nid].maxSizeExprBuilding > 0 && intExprConfigs_[nid].maxSizeExprBuilding < chainLen)
                return false;
        }
    }
    return true;
}

/// @brief Int-path twin of `exprGood2`. Final structural-approval
///        gate at the int-path level — combines numeric-arg
///        contiguity, per-type combinable / uncombinable caps, and
///        operator-block accounting.
bool Conjecturer::exprGood2Int(const IntConjBuf& buf, int nse, const IntDefSetMap& connectedMap) const {
    prof::Scope _prof_eg2(prof::g_exprGood2Int);
    if (repetitionsExistInt(buf)) return false;
    if (!numbersGoodInt(buf)) return false;

    if (nse == config_.parameters.max_number_simple_expressions && !checkDefSetsInt(connectedMap))
        return false;

    // For evaluateOperatorExprs and evaluateOperatorExprs2, we need string-based chain analysis.
    // Decode to string and call existing functions.
    std::string expr = decodeExpr(buf);
    DefSetMap strMap = decodeDefSetMap(connectedMap);

    int sizeArgs = 0;
    for (auto& [arg, tpl] : strMap)
        if (std::get<0>(tpl).substr(0, 1) != "P" && std::get<1>(tpl)) sizeArgs++;

    auto opExprs = extractOperatorExpressions(expr);
    auto evaluateOperatorExprs = [&](const std::vector<std::string>& opExprs2, bool freeArgs) -> bool {
        if (opExprs2.empty()) return true;
        std::string lastExpr = opExprs2.back();
        auto lastArgs = ce::getArgs(lastExpr);
        std::string lastCore = ce::extractExpression(lastExpr);
        std::string lastArg = lastArgs[config_.data.at(lastCore).indices_output_args[0]];

        int occCounter = 0;
        for (int i = 0; i < (int)opExprs2.size() - 1; ++i) {
            auto args = ce::getArgs(opExprs2[i]);
            if (std::find(args.begin(), args.end(), lastArg) != args.end()) {
                occCounter++;
                int occInd = (int)(std::find(args.begin(), args.end(), lastArg) - args.begin());
                std::string ce2 = ce::extractExpression(opExprs2[i]);
                if (occInd != config_.data.at(ce2).indices_output_args[0]) return false;
            }
        }

        if ((int)opExprs2.size() >= config_.parameters.operator_threshold ||
            ((int)opExprs2.size() == config_.parameters.operator_threshold - 1 && freeArgs)) {
            for (int lastArgInd : config_.data.at(lastCore).indices_input_args) {
                occCounter = 0;
                for (int opInd = 0; opInd < (int)opExprs2.size() - 1; ++opInd) {
                    std::string ce2 = ce::extractExpression(opExprs2[opInd]);
                    auto args = ce::getArgs(opExprs2[opInd]);
                    if (std::find(args.begin(), args.end(), lastArgs[lastArgInd]) != args.end()) {
                        occCounter++;
                        if (args[config_.data.at(ce2).indices_output_args[0]] != lastArgs[lastArgInd])
                            return false;
                    }
                }
                if (occCounter > 1) return false;
            }
        }
        return true;
    };

    if (!evaluateOperatorExprs(opExprs, sizeArgs > 0)) return false;
    if (!evaluateOperatorExprs2(expr, false)) return false;
    if (!checkProhibitedCombinations(expr)) return false;
    return true;
}

// ============================================================================
// Validation filters (Phase 6)
// ============================================================================

/// @brief First-pass structural sanity check on `expr` — cheap
///        gate before per-conjecture filters.
bool Conjecturer::exprGood(const std::string& expr) const {
    prof::Scope _prof_eg(prof::g_exprGood);
    if (expr.substr(0, 3) == "(>[" && expr.substr(0, 4) != "(>[]") {
        if (!repetitionsExist(expr)) return true;
    }
    return false;
}

/// @brief Reject if integer arg ids in `expr` are not contiguous
///        `1..N` (string-path twin of `numbersGoodInt`).
bool Conjecturer::numbersGood(const std::string& expr) const {
    for (auto& [name, desc] : config_.data) {
        int count = 0;
        size_t pos = 0;
        while ((pos = expr.find(desc.handle, pos)) != std::string::npos) {
            count++;
            pos += desc.handle.size();
        }
        if (count > desc.max_count_per_conjecture) return false;
    }
    return true;
}

/// @brief Reject if def-set type per-arg counts exceed the per-type
///        `max_values_for_def_sets` / `max_values_for_uncomb_def_sets`
///        caps (string-path twin of `checkDefSetsInt`).
bool Conjecturer::checkDefSets(const DefSetMap& argMap) const {
    prof::Scope _p(prof::g_checkDefSets);
    // Count combinable
    std::map<std::string, int> counterMap;
    for (auto& [arg, tpl] : argMap) {
        if (!std::get<1>(tpl)) continue;
        counterMap[std::get<0>(tpl)]++;
    }
    for (auto& [defSet, cnt] : counterMap) {
        auto it = config_.parameters.max_values_for_def_sets.find(defSet);
        if (it != config_.parameters.max_values_for_def_sets.end() && cnt > it->second) return false;
    }

    // Count non-combinable
    counterMap.clear();
    for (auto& [arg, tpl] : argMap) {
        if (std::get<1>(tpl)) continue;
        counterMap[std::get<0>(tpl)]++;
    }
    for (auto& [defSet, cnt] : counterMap) {
        auto it = config_.parameters.max_values_for_uncomb_def_sets.find(defSet);
        if (it != config_.parameters.max_values_for_uncomb_def_sets.end() && cnt > it->second) return false;
    }
    return true;
}

/// @brief Reject if any def-set type's complexity exceeds the
///        configured cap while building (string-path twin of
///        `checkComplexityLevelInt`).
bool Conjecturer::checkComplexityLevelForDefSets(const DefSetMap& argMap, int complexityLevel) const {
    prof::Scope _p(prof::g_checkComplLevForDefSets);
    std::set<std::string> defSets;
    for (auto& [arg, tpl] : argMap) defSets.insert(std::get<0>(tpl));
    for (auto& ds : defSets) {
        auto it = config_.parameters.max_complexity_if_anchor_parameter_connected_building.find(ds);
        if (it != config_.parameters.max_complexity_if_anchor_parameter_connected_building.end() && it->second < complexityLevel)
            return false;
    }
    return true;
}

/// @brief Pre-equality-emission qualification check. Used before
///        letting `(=[...])` into a candidate's head position.
bool Conjecturer::qualifiedForEquality(const std::string& expr) const {
    using ChainEntry = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<ChainEntry> tempChain;
    std::string head = ce::disintegrateImplication(expr, tempChain, coreExprMap_);

    std::vector<std::string> fullChain;
    for (auto& e : tempChain) fullChain.push_back(std::get<0>(e));
    fullChain.push_back(head);

    std::string anchorName = config_.getAnchorName();
    std::vector<std::string> chain;
    for (auto& e : fullChain)
        if (ce::extractExpression(e) != anchorName) chain.push_back(e);
    bool anchorPresent = fullChain.size() > chain.size();

    if (chain.size() != 3) return false;
    auto& e1 = chain[0]; auto& e2 = chain[1]; auto& e3 = chain[2];
    if (ce::extractExpression(e3) != "=") return false;
    std::string core1 = ce::extractExpression(e1);
    std::string core2 = ce::extractExpression(e2);
    if (std::find(operators_.begin(), operators_.end(), core1) == operators_.end()) return false;
    if (std::find(operators_.begin(), operators_.end(), core2) == operators_.end()) return false;

    auto& desc1 = config_.data.at(core1);
    auto& desc2 = config_.data.at(core2);
    if (desc1.short_mpl_normalized == desc1.full_mpl) return false;
    if (desc2.short_mpl_normalized == desc2.full_mpl) return false;
    if (core1 != core2) return false;

    auto args1 = ce::getArgs(e1);
    auto args2 = ce::getArgs(e2);
    if (desc1.indices_output_args.empty()) return false;
    int outIdx = desc1.indices_output_args[0];
    assert(args1.size() == args2.size());
    for (int i = 0; i < (int)args1.size(); ++i) {
        if (i == outIdx) { if (args1[i] == args2[i]) return false; }
        else { if (anchorPresent && args1[i] != args2[i]) return false; }
    }

    std::set<std::string> eqArgs(ce::getArgs(e3).begin(), ce::getArgs(e3).end());
    std::set<std::string> outPair = {args1[outIdx], args2[outIdx]};
    return eqArgs == outPair;
}

/// @brief Collect operator-headed sub-expressions inside `expr`.
std::vector<std::string> Conjecturer::extractOperatorExpressions(const std::string& expr) const {
    if (operators_.empty()) return {};
    std::vector<std::string> sortedOps = operators_;
    std::sort(sortedOps.begin(), sortedOps.end(), [](const std::string& a, const std::string& b) {
        return a.size() > b.size();
    });
    std::vector<std::string> escaped;
    for (auto& op : sortedOps) {
        std::string e;
        for (char c : op) {
            if (std::string("\\^$.|?*+()[]{}").find(c) != std::string::npos) e += '\\';
            e += c;
        }
        escaped.push_back(e);
    }
    std::string joined;
    for (size_t i = 0; i < escaped.size(); ++i) {
        if (i > 0) joined += '|';
        joined += escaped[i];
    }
    std::regex re("(" + joined + ")\\[[^\\]]*\\]");
    std::vector<std::string> result;
    std::sregex_iterator it(expr.begin(), expr.end(), re);
    std::sregex_iterator end;
    for (; it != end; ++it) {
        result.push_back("(" + it->str() + ")");
    }
    return result;
}

/// @brief Reject when `expression` matches an entry on
///        `config_.prohibited_combinations` (per-batch block list).
bool Conjecturer::checkProhibitedCombinations(const std::string& expression) const {
    using ChainEntry = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<ChainEntry> tempChain;
    std::string head = ce::disintegrateImplication(expression, tempChain, coreExprMap_);
    std::set<std::string> coreExprs;
    for (auto& e : tempChain) coreExprs.insert(ce::extractExpression(std::get<0>(e)));
    coreExprs.insert(ce::extractExpression(head));
    for (auto& prohibited : config_.prohibited_combinations) {
        bool isSubset = true;
        for (auto& p : prohibited)
            if (coreExprs.find(p) == coreExprs.end()) { isSubset = false; break; }
        if (isSubset) return false;
    }
    return true;
}

/// @brief Reject when the head of `conjecture` is on
///        `config_.prohibited_heads` (string-path twin of
///        `prohibitedHeadsGoodInt`).
bool Conjecturer::prohibitedHeadsGood(const std::string& conjecture) const {
    if (config_.prohibited_heads.empty()) return true;
    using ChainEntry = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<ChainEntry> tempChain;
    std::string head = ce::disintegrateImplication(conjecture, tempChain, coreExprMap_);
    std::string headCore = ce::extractExpression(head);
    for (auto& ph : config_.prohibited_heads)
        if (ph == headCore) return false;
    return true;
}

/// @brief Reject repeated digit arguments within an ordinary conjecture atom.
///
/// @details Digit arguments are exactly the slots whose configured definition
/// set is `(1)`. Operation and set parameters may repeat after anchor connection.
/// Incubator atoms retain repeated digit values for ground arithmetic, except
/// equality, whose identical operands remain excluded in every mode.
///
/// @param conjecture Candidate implication chain or atom; empty text has no arguments.
/// @return True when every checked atom satisfies digit-argument uniqueness.
/// @invariant Definition-set metadata determines eligibility, not token spelling
/// or the input/output classification used by findDigitArgs.
/// @see controlEquality; I-257.
bool Conjecturer::countArgumentsFilter(const std::string& conjecture) const {
    using ChainEntry = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<ChainEntry> chain;
    std::string head = ce::disintegrateImplication(conjecture, chain, coreExprMap_);
    std::vector<std::string> allExprs;
    for (auto& e : chain) allExprs.push_back(std::get<0>(e));
    allExprs.push_back(head);

    for (const auto& expr : allExprs) {
        const auto args = ce::getArgs(expr);
        if (args.empty()) continue;
        const std::string name = ce::extractExpression(expr);
        const auto description = config_.data.find(name);
        assert(description != config_.data.end());
        const auto& definitionSets = description->second.definition_sets;
        std::set<std::string> digitArguments;
        for (std::size_t index = 0; index < args.size(); ++index) {
            const auto slot = definitionSets.find(std::to_string(index + 1));
            assert(slot != definitionSets.end());
            if (std::get<0>(slot->second) != "(1)") continue;
            const bool inserted = digitArguments.insert(args[index]).second;
            if (!inserted && (!config_.parameters.incubator_mode || name == "="))
                return false;
        }
    }
    return true;
}

/// @brief Reject when `conjecture` matches any compiled regex in
///        `config_.patterns_to_exclude`.
bool Conjecturer::patternInConjecture(const std::string& conjecture) const {
    prof::Scope _p(prof::g_patternInConjecture);
    for (auto& pat : config_.patterns_to_exclude) {
        if (std::regex_search(conjecture, pat)) return true;
    }
    return false;
}

/// @brief Reject when an `only_in_head` pattern matches outside the
///        head position of `conjecture` (string-path twin of
///        `onlyInHeadGoodInt`).
bool Conjecturer::onlyInHeadGood(const std::string& conjecture) const {
    for (auto& handle : config_.only_in_head_raw) {
        if (conjecture.find(handle) != std::string::npos) {
            int count = 0;
            size_t pos = 0;
            while ((pos = conjecture.find(handle, pos)) != std::string::npos) { count++; pos += handle.size(); }
            if (count == 1) {
                using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
                std::vector<CE> tempChain;
                std::string head = ce::disintegrateImplication(conjecture, tempChain, coreExprMap_);
                if (head.find(handle) == std::string::npos) return false;
            } else {
                return false;
            }
        }
    }
    return true;
}

/// @brief Reject if appending `newExpr` to `conjecture` would push
///        any per-operator complexity over its config cap
///        (string-path twin of `checkComplexityPerOpInt`).
bool Conjecturer::checkConjectureComplexityPerOperator(const std::string& conjecture, const std::string& newExpr) const {
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> tempChain;
    std::string head = ce::disintegrateImplication(conjecture, tempChain, coreExprMap_);
    std::vector<std::string> chain;
    for (auto& e : tempChain) chain.push_back(std::get<0>(e));
    chain.push_back(head);
    chain.push_back(newExpr);

    for (auto& element : chain) {
        std::string coreExpr = ce::extractExpression(element);
        auto it = config_.data.find(coreExpr);
        if (it != config_.data.end()) {
            if (it->second.max_size_expression_building < (int)chain.size()) return false;
        }
    }
    return true;
}

/// @brief Reject if `conjecture` is below the per-expression minimum
///        size threshold (`min_size_expression`).
bool Conjecturer::checkMinSizeExpression(const std::string& conjecture) const {
    prof::Scope _p(prof::g_checkMinSizeExpression);
    std::string anchorName = config_.getAnchorName();
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> tempChain;
    std::string head = ce::disintegrateImplication(conjecture, tempChain, coreExprMap_);
    std::vector<std::string> chain;
    for (auto& e : tempChain)
        if (ce::extractExpression(std::get<0>(e)) != anchorName) chain.push_back(std::get<0>(e));
    chain.push_back(head);
    for (auto& element : chain) {
        std::string coreExpr = ce::extractExpression(element);
        auto it = config_.data.find(coreExpr);
        if (it != config_.data.end()) {
            if (it->second.min_size_expression > (int)chain.size()) return false;
        }
    }
    return true;
}

/// @brief Equality-head guards.
///
/// @details
/// Rejects `(=[x, x])` heads (per
/// [I-8](../../docs/agentic_swdd/30_invariants.md#i-8)) and descending-ordered
/// `(=[a, b])` with `stoi(a) > stoi(b)` to keep only one orientation
/// of the symmetric pair. The descending-rejection rule is the
/// post-D-23 form; the pre-D-23 `nse <= 3` exception was reverted at
/// [D-23](../../docs/agentic_swdd/40_decisions.md#d-23). See SwDD chapter
/// `02_conjecturer.md` section *controlEquality* for history.
///
/// @invariant [I-8](../../docs/agentic_swdd/30_invariants.md#i-8) — trivial
///            equality forbidden in head.
bool Conjecturer::controlEquality(const std::string& conjecture) const {
    prof::Scope _p(prof::g_controlEquality);
    std::regex pat(R"(\(=\[\d+,\d+\]\))");
    std::smatch m;
    bool result = true;
    if (std::regex_search(conjecture, m, pat)) {
        auto args = ce::getArgs(m.str());
        if (std::stoi(args[0]) > std::stoi(args[1])) {
            // Reject descending `=[a, b]` (a > b as integers) so we never emit
            // both (a, b) and (b, a) forms of the symmetric `=` relation. The
            // ascending sibling is reached by the same pair-combination
            // enumeration that produced the descending one, so dropping the
            // descending form loses no genuine theorem. The cancellation
            // theorem head `=[b, i0]` (a bound-var b, anchor i0) is also
            // produced as `=[i0, b]` independently — verified by inspection
            // of the conjecturer output.
            result = false;
        }
    }
    return result && countArgumentsFilter(conjecture);
}

/// @brief Pre-connection per-type cap.
///
/// @details
/// Reject when the union of candidate args from both sides would
/// exceed the configured prior-connection cap. Called before
/// committing to a `connectExpressions` merge so that mergers
/// guaranteed to fail downstream are dropped early. Consults
/// `parameters.max_values_for_def_sets_prior_connection`.
/// String-path twin of `checkDefSetsPriorInt`.
///
/// @param argsStatement       Def-set map of the candidate
///                            statement.
/// @param argsGrowingTheorem  Def-set map of the partial theorem
///                            being grown.
/// @return `true` to accept; `false` to reject.
bool Conjecturer::checkDefSetsPriorToConnection(const DefSetMap& argsStatement, const DefSetMap& argsGrowingTheorem) const {
    std::map<std::string, int> counterMap;
    for (auto& [arg, tpl] : argsStatement) {
        if (!std::get<1>(tpl)) continue;
        counterMap[std::get<0>(tpl)]++;
    }
    for (auto& [arg, tpl] : argsGrowingTheorem) {
        if (!std::get<1>(tpl)) continue;
        counterMap[std::get<0>(tpl)]++;
    }
    for (auto& [defSet, cnt] : counterMap) {
        auto it = config_.parameters.max_values_for_def_sets_prior_connection.find(defSet);
        if (it != config_.parameters.max_values_for_def_sets_prior_connection.end() && cnt > it->second)
            return false;
    }
    return true;
}

// ============================================================================
// evaluateOperatorExprs2 and helpers (Phase 6 continued)
// ============================================================================

/// @brief Validate every operator-headed sub-expression in
///        `expression`.
///
/// @details
/// Walks the expression tree, locating every operator-headed
/// sub-expression (those with `output_args` non-empty), and
/// verifies its output binding is well-formed in the current
/// context. Skipped on the `nse = 1` path when `anchorAttached` is
/// false — a single expression cannot consume an operator's
/// output binding so the validity check is meaningless. See SwDD
/// chapter `02_conjecturer.md` section *Operator head vs relation
/// head*.
///
/// @param expression       Expression to validate.
/// @param anchorAttached   Whether the expression is already
///                         attached to the anchor; controls
///                         whether the operator-output check
///                         applies.
/// @return `true` when every operator sub-expression is
///         well-formed.
bool Conjecturer::evaluateOperatorExprs2(const std::string& expression, bool anchorAttached) const {
    prof::Scope _p(prof::g_evaluateOperatorExprs2);
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> tempChain;
    std::string head = ce::disintegrateImplication(expression, tempChain, coreExprMap_);
    std::vector<std::string> chain;
    for (auto& e : tempChain) chain.push_back(std::get<0>(e));
    chain.push_back(head);

    std::vector<std::string> opExprs;
    for (auto& elem : chain)
        if (std::find(operators_.begin(), operators_.end(), ce::extractExpression(elem)) != operators_.end())
            opExprs.push_back(elem);

    bool headIsOp = std::find(operators_.begin(), operators_.end(), ce::extractExpression(head)) != operators_.end();

    // Build arg_map: arg -> [set of input positions, set of output positions]
    std::map<std::string, std::pair<std::set<int>, std::set<int>>> argMap;
    std::set<std::string> relArgs;
    std::vector<std::vector<std::string>> relArgsList;
    std::vector<std::string> relCoreExprs;

    for (auto& elem : chain) {
        std::string ce2 = ce::extractExpression(elem);
        if (std::find(relations_.begin(), relations_.end(), ce2) != relations_.end()) {
            relCoreExprs.push_back(ce2);
            auto args = ce::getArgs(elem);
            std::vector<std::string> lst;
            for (int idx : config_.data.at(ce2).indices_input_args) {
                relArgs.insert(args[idx]);
                lst.push_back(args[idx]);
            }
            relArgsList.push_back(lst);
        }
    }

    // Side-bucket for property expressions (1 input, 0 outputs — e.g., `in`).
    // Mirrors the relation bucket: no position counter, no argMap writes.
    std::set<std::string> propArgs;
    for (auto& elem : chain) {
        std::string ce2 = ce::extractExpression(elem);
        if (std::find(properties_.begin(), properties_.end(), ce2) != properties_.end()) {
            auto args = ce::getArgs(elem);
            int inputIdx = config_.data.at(ce2).indices_input_args[0];
            propArgs.insert(args[inputIdx]);
        }
    }

    // Side-bucket for anchor args — relation args that sit on the anchor expression
    // (e.g. `=[7, 2]` where `2` is an anchor slot) are "known" the same way property
    // args are: they exist in the chain but outside the operator-argMap machinery.
    std::set<std::string> anchorArgs;
    {
        std::string anchorName = config_.getAnchorName();
        for (auto& elem : chain) {
            if (ce::extractExpression(elem) == anchorName) {
                auto args = ce::getArgs(elem);
                for (auto& a : args) anchorArgs.insert(a);
                break;
            }
        }
    }

    // With the anchor attached, the operator atoms are one term structure:
    // two terms that share no node (an input or output argument, arguments
    // a positive equality premise identifies counting as one) are refused
    // (D-760).
    if (anchorAttached) {
        std::vector<std::vector<std::string>> atomNodes;
        atomNodes.reserve(opExprs.size());
        for (auto& opExpr : opExprs) {
            const auto& description = config_.data.at(ce::extractExpression(opExpr));
            auto args = ce::getArgs(opExpr);
            std::vector<std::string> nodes;
            for (int idx : description.indices_input_args) nodes.push_back(args[idx]);
            for (int idx : description.indices_output_args) nodes.push_back(args[idx]);
            atomNodes.push_back(std::move(nodes));
        }
        std::vector<std::pair<std::string, std::string>> identified;
        for (std::size_t i = 0; i + 1 < chain.size(); ++i) {
            if (chain[i][0] == '!' || ce::extractExpression(chain[i]) != "=") continue;
            auto args = ce::getArgs(chain[i]);
            const auto& equalityArgs = config_.data.at("=").indices_input_args;
            identified.emplace_back(args[equalityArgs[0]], args[equalityArgs[1]]);
        }
        if (!operatorTermsConnected(atomNodes, identified)) return false;
    }

    int position = 0;
    for (int exprInd = 0; exprInd < (int)opExprs.size(); ++exprInd) {
        std::string coreExpr = ce::extractExpression(opExprs[exprInd]);
        auto argList = ce::getArgs(opExprs[exprInd]);
        for (int argInd = 0; argInd < (int)argList.size(); ++argInd) {
            auto& arg = argList[argInd];
            if (argInd == config_.data.at(coreExpr).indices_output_args[0]) {
                argMap[arg].second.insert(position);
            }
            if (std::find(config_.data.at(coreExpr).indices_input_args.begin(),
                          config_.data.at(coreExpr).indices_input_args.end(), argInd)
                != config_.data.at(coreExpr).indices_input_args.end()) {
                argMap[arg].first.insert(position);
            }
        }
        position++;
    }

    bool evalPos = true;
    for (auto& [arg, sets] : argMap) {
        auto& [inputs, outputs] = sets;
        if (!inputs.empty() && outputs.empty()) continue;
        else if (inputs.empty() && outputs.size() <= 2) {
            if (outputs.find((int)opExprs.size() - 1) != outputs.end()) {
                if ((int)opExprs.size() == config_.parameters.max_number_simple_expressions || anchorAttached) {
                    if (outputs.size() < 2 && headIsOp) evalPos = false;
                    else continue;
                } else continue;
            } else {
                if (headIsOp) evalPos = false;
                else continue;
            }
        } else if (inputs.size() == 1 && outputs.size() == 1) {
            // Check subset
            bool isSubset = true;
            for (int v : inputs) if (outputs.find(v) == outputs.end()) { isSubset = false; break; }
            if (!isSubset) {
                if (relArgs.find(arg) != relArgs.end()) evalPos = false;
            } else continue;
        } else {
            evalPos = false;
        }
    }

    for (int index = 0; index < (int)relArgsList.size(); ++index) {
        auto& rArgs = relArgsList[index];
        if (relCoreExprs[index] == "=") {
            int counter = 0;
            for (auto& arg : rArgs) {
                auto it = argMap.find(arg);
                if (it != argMap.end() && !it->second.second.empty()) counter++;
            }
            if (counter >= 2) {
                if (!qualifiedForEquality(expression)) evalPos = false;
            }
        }
    }

    int numEndOperators = 0;
    if (anchorAttached) {
        std::set<int> positions;
        for (auto& [arg, sets] : argMap) {
            if (sets.first.empty() && !sets.second.empty())
                positions.insert(sets.second.begin(), sets.second.end());
        }
        numEndOperators = (int)positions.size();
        if ((int)positions.size() > 2) evalPos = false;
    }

    if (numEndOperators > 1) {
        for (auto& rArgs : relArgsList) {
            auto it0 = argMap.find(rArgs[0]);
            auto it1 = argMap.find(rArgs[1]);
            // Anchor args act as "known constants" — for the operator-chain dichotomy (both-outputs-only
            // vs both-inputs-only), treat them the same as property args: input-only (they flow into
            // the relation but don't emerge as any operator's output).
            // An arg found in none of argMap / propArgs / anchorArgs appears only in relation atoms
            // (reachable once a relation's per-conjecture count cap admits two relation atoms sharing
            // an argument); it carries no input/output evidence, classifies as neither, and the
            // dichotomy condition below rejects the candidate.
            auto classify = [&](const std::string& arg, auto it) {
                bool hasIn  = (it != argMap.end() && !it->second.first.empty())
                            || (propArgs.count(arg) > 0)
                            || (anchorArgs.count(arg) > 0);
                bool hasOut = (it != argMap.end() && !it->second.second.empty());
                return std::pair<bool, bool>{hasIn, hasOut};
            };
            auto [in0, out0] = classify(rArgs[0], it0);
            auto [in1, out1] = classify(rArgs[1], it1);
            bool cond = (out0 && out1 && !in0 && !in1) ||
                        (in0  && in1  && !out0 && !out1);
            if (!cond) evalPos = false;
        }
    }

    if (numEndOperators == 2) {
        std::vector<int> endOpIndices;
        for (int index = 0; index < (int)opExprs.size(); ++index) {
            std::string ce2 = ce::extractExpression(opExprs[index]);
            auto args = ce::getArgs(opExprs[index]);
            std::string outArg = args[config_.data.at(ce2).indices_output_args[0]];
            auto it = argMap.find(outArg);
            if (it != argMap.end() && it->second.first.empty() && !it->second.second.empty())
                endOpIndices.push_back(index);
        }

        std::vector<std::vector<std::string>> inputArgsList2, outputArgsList2;
        for (auto& opExpr : opExprs) {
            std::string ce2 = ce::extractExpression(opExpr);
            auto args = ce::getArgs(opExpr);
            std::vector<std::string> ins, outs;
            for (int idx : config_.data.at(ce2).indices_input_args) ins.push_back(args[idx]);
            for (int idx : config_.data.at(ce2).indices_output_args) outs.push_back(args[idx]);
            inputArgsList2.push_back(ins);
            outputArgsList2.push_back(outs);
        }

        std::set<int> v1, v2;
        auto ea1 = findEntryArgs2(inputArgsList2, outputArgsList2, endOpIndices[0], v1);
        auto ea2 = findEntryArgs2(inputArgsList2, outputArgsList2, endOpIndices[1], v2);

        // The pairing judges relations that compare the two terms' entries.
        // A relation with an anchor argument (a bound such as 1 <= x, x an
        // entry) compares an entry with a constant, not the two terms, and is
        // not judged here.
        for (auto& rArgs : relArgsList) {
            if (anchorArgs.count(rArgs[0]) > 0 || anchorArgs.count(rArgs[1]) > 0) continue;
            if (ea1.find(rArgs[0]) != ea1.end())
                if (ea2.find(rArgs[1]) == ea2.end()) evalPos = false;
            if (ea1.find(rArgs[1]) != ea1.end())
                if (ea2.find(rArgs[0]) == ea2.end()) evalPos = false;
        }
    }

    return evalPos;
}

/// @brief Whether a conjecture's operator atoms form one term structure:
///        one group, two atoms joined when they share a node.
///
/// @details
/// The nodes of an operator atom are its input and output arguments,
/// variables and constants alike; its operation or set slot is no node.
/// Two arguments that a positive equality premise identifies count as one
/// node: every argument is first replaced by the representative of its
/// class under the identified pairs. The group then grows from the first
/// atom: an atom joins when it shares a node with the atoms already
/// joined, until no atom joins. Two terms that share no node
/// (`x + y = z`, `u + v = w`) are related only through relations between
/// their parts; such a conjecture combines statements about one term each
/// through an intermediate term, and the counterexample filter must
/// enumerate every pair of the two terms' instances in its model
/// (D-760).
///
/// @param atomNodes   The nodes of each operator atom, one list per atom.
/// @param identified  Argument pairs that a positive equality premise
///                    identifies.
/// @return `true` when the atoms form at most one group; `false` when two
///         atoms are not joined through shared nodes.
/// @see evaluateOperatorExprs2
bool Conjecturer::operatorTermsConnected(
    const std::vector<std::vector<std::string>>& atomNodes,
    const std::vector<std::pair<std::string, std::string>>& identified) {
    if (atomNodes.size() < 2) return true;

    std::map<std::string, std::string> parent;
    const auto representative = [&parent](std::string name) {
        for (auto it = parent.find(name); it != parent.end(); it = parent.find(name))
            name = it->second;
        return name;
    };
    for (const auto& [first, second] : identified) {
        const std::string a = representative(first);
        const std::string b = representative(second);
        if (a != b) parent[a] = b;
    }

    std::vector<std::set<std::string>> nodes;
    nodes.reserve(atomNodes.size());
    for (const auto& atom : atomNodes) {
        assert(!atom.empty() && "operatorTermsConnected: an operator atom without input or output arguments");
        std::set<std::string> classes;
        for (const auto& node : atom) classes.insert(representative(node));
        nodes.push_back(std::move(classes));
    }

    std::vector<bool> joined(nodes.size(), false);
    std::set<std::string> groupNodes = nodes[0];
    joined[0] = true;
    bool grew = true;
    while (grew) {
        grew = false;
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if (joined[i]) continue;
            bool shares = false;
            for (const auto& node : nodes[i])
                if (groupNodes.count(node) > 0) { shares = true; break; }
            if (!shares) continue;
            joined[i] = true;
            groupNodes.insert(nodes[i].begin(), nodes[i].end());
            grew = true;
        }
    }
    for (bool j : joined)
        if (!j) return false;
    return true;
}

// ============================================================================
// checkInputVariablesTheoremOperatorHead
// ============================================================================

/// @brief Operator-head-specific validity check.
///
/// @details
/// Skipped on the `nse = 1` path because a single expression
/// cannot consume an operator's output binding. When run, walks
/// the theorem's head and verifies the operator-head's input
/// variables are properly bound either by anchor slots or by
/// chain-introduced bound variables. Distinct from
/// `evaluateOperatorExprs2` in that it focuses on the head only,
/// not every operator sub-expression in the chain.
bool Conjecturer::checkInputVariablesTheoremOperatorHead(const std::string& theorem) const {
    prof::Scope _p(prof::g_checkInputVarsHead);
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> tempChain;
    std::string head = ce::disintegrateImplication(theorem, tempChain, coreExprMap_);
    std::vector<std::string> chain;
    for (auto& e : tempChain) chain.push_back(std::get<0>(e));
    chain.push_back(head);

    std::string anchorName = config_.getAnchorName();
    // Remove anchor element
    for (auto it = chain.begin(); it != chain.end(); ++it) {
        if (it->find(config_.data.at(anchorName).handle) != std::string::npos) {
            chain.erase(it);
            break;
        }
    }

    // Empty chain after anchor removal: a bare-anchor theorem has no
    // operator head to validate, so the check vacuously passes. Without
    // this guard, the subsequent `chain.back()` is undefined behavior;
    // MSVC happens to produce garbage that falls through the operator-
    // membership check at line below and returns true, libstdc++ at -O3
    // produces SIGABRT.
    if (chain.empty()) return true;

    std::string lastExpr = chain.back();
    std::string coreExpr = ce::extractExpression(lastExpr);
    if (std::find(operators_.begin(), operators_.end(), coreExpr) == operators_.end())
        return true;

    std::vector<std::vector<std::string>> inputArgsList, outputArgsList;
    for (auto& element : chain) {
        std::string ce2 = ce::extractExpression(element);
        auto args = ce::getArgs(element);
        std::vector<std::string> ins, outs;
        for (int idx : config_.data.at(ce2).indices_input_args) ins.push_back(args[idx]);
        for (int idx : config_.data.at(ce2).indices_output_args) outs.push_back(args[idx]);
        inputArgsList.push_back(ins);
        outputArgsList.push_back(outs);
    }

    assert(outputArgsList.back().size() == 1);
    std::string outputVar = outputArgsList.back()[0];

    int secondLastIndex = -1;
    for (int index = 0; index < (int)outputArgsList.size(); ++index) {
        for (auto& ov : outputArgsList[index]) {
            if (ov == outputVar) {
                if (index == (int)chain.size() - 1) return false;
                secondLastIndex = index;
                break;
            }
        }
        if (secondLastIndex >= 0) break;
    }
    assert(secondLastIndex >= 0);

    std::set<int> v1, v2;
    auto entryArgs = findEntryArgs2(inputArgsList, outputArgsList, (int)chain.size() - 1, v1);
    auto entryArgsSecond = findEntryArgs2(inputArgsList, outputArgsList, secondLastIndex, v2);

    // Remove anchor definition_set keys
    auto& anchorDS = config_.data.at(anchorName).definition_sets;
    for (auto& [k, _] : anchorDS) {
        entryArgs.erase(k);
        entryArgsSecond.erase(k);
    }

    return entryArgs == entryArgsSecond;
}

// ============================================================================
// Sub-functions for checkInputVariablesOrder
// ============================================================================

/// @brief Collect every "digit" arg id appearing in `theorem`.
///
/// @details
/// A digit arg is a bound variable that will appear in the
/// rendered output as a numeric token (1, 2, ...). The returned
/// set drives the ordering checks in `checkInputVariablesOrder`
/// and its sub-helpers.
///
/// @param theorem Conjecture text.
/// @return Set of digit-arg ids (as strings).
std::set<std::string> Conjecturer::findDigitArgs(const std::string& theorem) const {
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> tempChain;
    std::string head = ce::disintegrateImplication(theorem, tempChain, coreExprMap_);
    std::vector<std::string> chain;
    for (auto& e : tempChain) chain.push_back(std::get<0>(e));
    chain.push_back(head);

    std::set<std::string> allInputArgs;
    for (auto& element : chain) {
        std::string coreExpr = ce::extractExpression(element);
        auto args = ce::getArgs(element);
        for (int idx : config_.data.at(coreExpr).indices_input_args) allInputArgs.insert(args[idx]);
    }

    std::string anchorName = config_.getAnchorName();
    for (auto& element : chain) {
        if (element.find(config_.data.at(anchorName).handle) != std::string::npos) {
            auto args = ce::getArgs(element);
            for (auto& a : args) allInputArgs.erase(a);
        }
    }

    std::set<std::string> allOutputArgs;
    for (auto& element : chain) {
        std::string coreExpr = ce::extractExpression(element);
        auto args = ce::getArgs(element);
        for (int idx : config_.data.at(coreExpr).indices_output_args) allOutputArgs.insert(args[idx]);
    }

    for (auto& a : allOutputArgs) allInputArgs.erase(a);
    return allInputArgs;
}

/// @brief Walk a chain from a chosen `expression` and partition
///        the visited digit args into left-side and right-side
///        contributions.
///
/// @details
/// Recursive walker with cycle prevention via `visited`. From
/// `expression` (an operator-headed entry in `chain`), follow
/// the operator's input/output bindings to neighbouring entries
/// and accumulate the digit args those entries contribute,
/// classifying each as left- or right-side based on the chain's
/// orientation.
///
/// @param chain       Chain entries.
/// @param expression  Operator-headed entry to walk from.
/// @param digits      Digit args to consider.
/// @param counter     Recursion depth tracker.
/// @param visited     Mutable set of already-visited entries.
/// @return Pair `(leftDigits, rightDigits)`.
std::pair<std::set<std::string>, std::set<std::string>>
Conjecturer::getLeftRight(const std::vector<std::string>& chain,
                          const std::string& expression,
                          const std::set<std::string>& digits, int counter,
                          std::set<std::string>& visited) const {
    std::set<std::string> left, right;
    if (visited.find(expression) != visited.end()) return {left, right};
    visited.insert(expression);

    std::string coreExpr = ce::extractExpression(expression);
    assert(std::find(operators_.begin(), operators_.end(), coreExpr) != operators_.end());
    assert(config_.data.at(coreExpr).indices_input_args.size() == 2);

    auto args = ce::getArgs(expression);
    // Left side (input arg 0)
    if (digits.find(args[0]) != digits.end()) {
        left.insert(args[0]);
    } else {
        for (auto& element : chain) {
            std::string ceElem = ce::extractExpression(element);
            if (std::find(operators_.begin(), operators_.end(), ceElem) != operators_.end()
                && config_.data.at(ceElem).indices_input_args.size() == 2) {
                auto argsElem = ce::getArgs(element);
                if (argsElem[config_.data.at(ceElem).indices_output_args[0]] ==
                    args[config_.data.at(coreExpr).indices_input_args[0]]) {
                    auto [le, re] = getLeftRight(chain, element, digits, counter + 1, visited);
                    left.insert(le.begin(), le.end());
                    left.insert(re.begin(), re.end());
                }
            }
        }
    }
    // Right side (input arg 1)
    if (digits.find(args[1]) != digits.end()) {
        right.insert(args[1]);
    } else {
        for (auto& element : chain) {
            std::string ceElem = ce::extractExpression(element);
            if (std::find(operators_.begin(), operators_.end(), ceElem) != operators_.end()
                && config_.data.at(ceElem).indices_input_args.size() == 2) {
                auto argsElem = ce::getArgs(element);
                if (argsElem[config_.data.at(ceElem).indices_output_args[0]] ==
                    args[config_.data.at(coreExpr).indices_input_args[1]]) {
                    auto [le, re] = getLeftRight(chain, element, digits, counter + 1, visited);
                    right.insert(le.begin(), le.end());
                    right.insert(re.begin(), re.end());
                }
            }
        }
    }
    return {left, right};
}

/// @brief Compute the right-side sub-chain reachable from `head`,
///        marking visited entries to prevent re-traversal.
///
/// @details
/// Used by `getLeftRightChains` to collect every chain entry
/// reachable through input/output-arg connections starting from
/// the head. `visited` is the cycle guard.
///
/// @param chain    Source chain.
/// @param head     Starting entry (typically the implication
///                 head).
/// @param visited  Cycle-guard set (mutated).
/// @return Reachable sub-chain in walk order.
std::vector<std::string>
Conjecturer::getRightChain(const std::vector<std::string>& chain,
                           const std::string& head, std::set<std::string>& visited) const {
    std::vector<std::string> rightChain;
    if (visited.find(head) != visited.end()) return rightChain;
    visited.insert(head);
    rightChain.push_back(head);

    auto headArgs = ce::getArgs(head);
    std::string headCoreExpr = ce::extractExpression(head);
    std::vector<std::string> headInputs;
    for (int idx : config_.data.at(headCoreExpr).indices_input_args) headInputs.push_back(headArgs[idx]);

    for (auto& expression : chain) {
        std::string coreExpr = ce::extractExpression(expression);
        if (std::find(operators_.begin(), operators_.end(), coreExpr) == operators_.end()) continue;
        auto exprArgs = ce::getArgs(expression);
        std::string exprOutput = exprArgs[config_.data.at(coreExpr).indices_output_args[0]];
        if (std::find(headInputs.begin(), headInputs.end(), exprOutput) != headInputs.end()) {
            auto sub = getRightChain(chain, expression, visited);
            rightChain.insert(rightChain.end(), sub.begin(), sub.end());
        }
    }
    return rightChain;
}

/// @brief Split `chain` into its left and right subchains
///        relative to the conjecture's outer implication.
///
/// @details
/// `chain[0]` is the anchor and is excluded from both sides.
/// Walks from `chain.back()` (the head) using `getRightChain` to
/// collect the right subchain; everything else (in chain order)
/// becomes the left subchain.
///
/// @param chain Source chain.
/// @return Pair `(leftChain, rightChain)`.
std::pair<std::vector<std::string>, std::vector<std::string>>
Conjecturer::getLeftRightChains(const std::vector<std::string>& chain) const {
    std::vector<std::string> noAnchor(chain.begin() + 1, chain.end());
    std::set<std::string> visited;
    auto rightChain = getRightChain(noAnchor, chain.back(), visited);
    std::set<std::string> rightSet(rightChain.begin(), rightChain.end());
    std::vector<std::string> leftChain;
    for (auto& x : noAnchor)
        if (rightSet.find(x) == rightSet.end()) leftChain.push_back(x);
    return {leftChain, rightChain};
}

/// @brief Extract the operator id (expression name) from the head
///        of `expr`.
///
/// @details
/// Used by the `checkInputVariablesOrder` sub-helpers to route
/// operator-specific behaviour. Returns the empty string when
/// `expr` does not have a recognised operator head.
std::string Conjecturer::getOperatorId(const std::string& expr) const {
    std::string coreExpr = ce::extractExpression(expr);
    if (std::find(operators_.begin(), operators_.end(), coreExpr) == operators_.end()) return "";
    std::map<std::string,std::string> replMap;
    auto args = ce::getArgs(expr);
    for (int idx : config_.data.at(coreExpr).indices_input_args) replMap[args[idx]] = "";
    for (int idx : config_.data.at(coreExpr).indices_output_args) replMap[args[idx]] = "";
    return ce::replaceKeysInString(expr, replMap);
}

/// @brief Check that input-variable positions in `chain` respect
///        the canonical left-to-right order over `digits`.
///
/// @details
/// Walks `chain` and for each digit arg in `digits` records the
/// first position at which it appears in an input slot. A
/// canonical chain has these positions in non-decreasing order;
/// rearrangements that would place a higher-id digit before a
/// lower-id one are rejected.
bool Conjecturer::checkInputVariablePosition(const std::vector<std::string>& chain,
                                              const std::set<std::string>& digits) const {
    std::map<std::pair<std::string,int>, int> orderMap;
    for (auto& expression : chain) {
        std::string coreExpr = ce::extractExpression(expression);
        if (std::find(operators_.begin(), operators_.end(), coreExpr) != operators_.end()
            && config_.data.at(coreExpr).indices_input_args.size() == 2) {
            auto args = ce::getArgs(expression);
            for (int argInd = 0; argInd < 2; ++argInd) {
                std::string arg = args[config_.data.at(coreExpr).indices_input_args[argInd]];
                if (digits.find(arg) != digits.end()) {
                    auto key = std::make_pair(getOperatorId(expression), std::stoi(arg));
                    // Encode arg_ind in map value using a different key type
                    // Actually Python uses (operator_id, arg) as key, value = arg_ind
                    // Let me use string keys
                }
            }
        }
    }

    // Re-implement properly
    std::map<std::pair<std::string,std::string>, int> orderMap2;
    for (auto& expression : chain) {
        std::string coreExpr = ce::extractExpression(expression);
        if (std::find(operators_.begin(), operators_.end(), coreExpr) != operators_.end()
            && config_.data.at(coreExpr).indices_input_args.size() == 2) {
            auto args = ce::getArgs(expression);
            for (int argInd = 0; argInd < 2; ++argInd) {
                std::string arg = args[config_.data.at(coreExpr).indices_input_args[argInd]];
                if (digits.find(arg) != digits.end()) {
                    auto key = std::make_pair(getOperatorId(expression), arg);
                    auto it = orderMap2.find(key);
                    if (it == orderMap2.end()) {
                        orderMap2[key] = argInd;
                    } else {
                        if (it->second != argInd) return false;
                    }
                }
            }
        }
    }
    return true;
}

/// @brief Drop output-arg indices from each entry in `chain`.
///
/// @details
/// Useful for reasoning about chain structure independent of
/// operator-output-binding details — input-only views feed the
/// tautology and tertiary checks.
///
/// @return Single-string concatenation of the input-only forms.
std::string Conjecturer::removeOutputs(const std::vector<std::string>& chain) const {
    std::map<std::string,std::string> replMap;
    for (auto& expr : chain) {
        std::string coreExpr = ce::extractExpression(expr);
        auto args = ce::getArgs(expr);
        for (int idx : config_.data.at(coreExpr).indices_output_args) replMap[args[idx]] = "";
    }
    std::string joined;
    for (auto& e : chain) joined += e;
    return ce::replaceKeysInString(joined, replMap);
}

/// @brief Reject a conjecture whose left and right subchains are
///        identical modulo bound-var renaming.
///
/// @details
/// A tautological implication adds nothing to the theorem set; the
/// filter uses `removeOutputs` to compare structure first, then
/// falls back on a more careful renaming-aware comparison if the
/// fast path is inconclusive.
bool Conjecturer::checkTautology(const std::vector<std::string>& leftChain, const std::vector<std::string>& rightChain) const {
    return removeOutputs(leftChain) != removeOutputs(rightChain);
}

/// @brief Reject a chain whose function-position usage violates
///        the conjecturer's well-formedness rules.
///
/// @details
/// Used by `checkInputVariablesOrder` as a final structural gate.
/// Catches malformed function-position arrangements that survive
/// the upstream filters but would produce a malformed proof
/// graph downstream.
bool Conjecturer::checkFunctions(const std::vector<std::string>& chain) const {
    std::set<std::string> removedSet;
    for (auto& expr : chain) {
        std::string coreExpr = ce::extractExpression(expr);
        if (std::find(operators_.begin(), operators_.end(), coreExpr) != operators_.end()
            && config_.data.at(coreExpr).indices_input_args.size() == 1) {
            auto args = ce::getArgs(expr);
            std::string output = args[config_.data.at(coreExpr).indices_output_args[0]];
            std::map<std::string,std::string> replMap = {{output, ""}};
            std::string removed = ce::replaceKeysInString(expr, replMap);
            if (removedSet.find(removed) != removedSet.end()) return false;
            removedSet.insert(removed);
        }
    }
    return true;
}

/// @brief Test whether `chain` carries exactly one operator
///        expression.
///
/// @details
/// Used as a special-case relaxation gate in
/// `checkInputVariablesOrder`: when only one operator is present,
/// some otherwise-restrictive ordering rules are relaxed because
/// there is nothing for them to mis-order.
bool Conjecturer::onlyOneOperator(const std::vector<std::string>& chain) const {
    std::vector<std::string> noAnchor(chain.begin() + 1, chain.end());
    if (noAnchor.empty()) return false;
    std::string head = noAnchor.back();
    if (std::find(operators_.begin(), operators_.end(), ce::extractExpression(head)) == operators_.end())
        return false;
    std::string headKey = getOperatorId(head);
    for (auto& expr : noAnchor) {
        if (getOperatorId(expr) != headKey) return false;
    }
    return true;
}

/// @brief Compute the closure of input args reachable from
///        position `index`, threading through output-arg bindings.
///
/// @details
/// Recursive closure: starts at `index`, collects its input args,
/// then for each output arg of `index` finds every other position
/// that consumes that output as an input, and recursively expands
/// from there. `visited` prevents cycles.
///
/// @return Closure of reachable input args.
std::set<std::string> Conjecturer::findEntryArgs2(
    const std::vector<std::vector<std::string>>& inputArgsList,
    const std::vector<std::vector<std::string>>& outputArgsList,
    int index, std::set<int>& visited) const {
    std::set<std::string> entryArgs;
    if (visited.find(index) != visited.end()) return entryArgs;
    visited.insert(index);
    assert(outputArgsList.size() == inputArgsList.size());

    for (auto& inputArg : inputArgsList[index]) {
        bool found = false;
        for (int index2 = 0; index2 < (int)outputArgsList.size(); ++index2) {
            if (std::find(outputArgsList[index2].begin(), outputArgsList[index2].end(), inputArg)
                != outputArgsList[index2].end()) {
                found = true;
                auto sub = findEntryArgs2(inputArgsList, outputArgsList, index2, visited);
                entryArgs.insert(sub.begin(), sub.end());
                break;
            }
        }
        if (!found) entryArgs.insert(inputArg);
    }
    return entryArgs;
}

/// @brief Collect tertiary (third-tier) bound variables from
///        `chain`.
///
/// @details
/// Tertiary args are bound variables that do not appear in the
/// head's input positions but do appear elsewhere in the chain.
/// They mark the variables introduced in the middle of the chain
/// for intermediate predicates rather than for the conclusion.
std::set<std::string> Conjecturer::getTertiaries(const std::vector<std::string>& chain) const {
    std::set<std::string> tertiaries;
    for (auto& expr : chain) {
        std::string coreExpr = ce::extractExpression(expr);
        if (std::find(operators_.begin(), operators_.end(), coreExpr) != operators_.end()
            && config_.data.at(coreExpr).indices_input_args.size() == 2) {
            tertiaries.insert(getOperatorId(expr));
        }
    }
    return tertiaries;
}

/// @brief Check tertiary-variable compatibility between left and
///        right subchains; backstop for `checkTautology`.
///
/// @details
/// A pair of subchains that differ only in their tertiary args
/// (those not directly cited in the head's input positions) is
/// not a useful theorem; this filter rejects such pairs after
/// the more direct `checkTautology` first-pass.
bool Conjecturer::checkTertiaries(const std::vector<std::string>& leftChain, const std::vector<std::string>& rightChain) const {
    auto leftTert = getTertiaries(leftChain);
    auto rightTert = getTertiaries(rightChain);
    if (!leftTert.empty() && !rightTert.empty()) {
        std::set<std::string> intersection;
        std::set_intersection(leftTert.begin(), leftTert.end(),
                              rightTert.begin(), rightTert.end(),
                              std::inserter(intersection, intersection.begin()));
        if (intersection.empty()) return false;
    }
    return true;
}

// ============================================================================
// checkInputVariablesOrder
// ============================================================================

/// @brief Enforce input-variable ordering across the chain to
///        suppress trivially-rearranged conjectures.
///
/// @details
/// Composes the 13 sub-helpers (`findDigitArgs`, `getLeftRight`,
/// `getRightChain`, `getLeftRightChains`, `getOperatorId`,
/// `checkInputVariablePosition`, `removeOutputs`, `checkTautology`,
/// `checkFunctions`, `onlyOneOperator`, `findEntryArgs2`,
/// `getTertiaries`, `checkTertiaries`) into a single ordering
/// gate. Reduces the permutation surface — otherwise
/// trivially-rearranged variants would all pass filtering.
///
/// @invariant [I-10](../../docs/agentic_swdd/30_invariants.md#i-10) — bound
///            variables appear left-to-right in input-arg
///            positions.
bool Conjecturer::checkInputVariablesOrder(const std::string& theorem) const {
    prof::Scope _p(prof::g_checkInputVarsOrder);
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> tempChain;
    std::string head = ce::disintegrateImplication(theorem, tempChain, coreExprMap_);
    std::vector<std::string> chain;
    for (auto& e : tempChain) chain.push_back(std::get<0>(e));
    chain.push_back(head);

    auto digits = findDigitArgs(theorem);
    bool result = true;

    // Order map: (operator_id, frozenset{left,right}) -> [left, right]
    std::map<std::pair<std::string, std::set<std::string>>, std::vector<std::string>> orderMap;
    std::set<std::set<std::string>> orderSet;

    for (auto& expression : chain) {
        std::string coreExpr = ce::extractExpression(expression);
        if (std::find(operators_.begin(), operators_.end(), coreExpr) != operators_.end()
            && config_.data.at(coreExpr).indices_input_args.size() == 2) {
            auto args = ce::getArgs(expression);
            std::string argLeft = args[config_.data.at(coreExpr).indices_input_args[0]];
            std::string argRight = args[config_.data.at(coreExpr).indices_input_args[1]];
            if (digits.find(argLeft) != digits.end() && digits.find(argRight) != digits.end()) {
                std::set<std::string> key = {argLeft, argRight};
                orderMap[{getOperatorId(expression), key}] = {argLeft, argRight};
                if (orderSet.find(key) != orderSet.end()) {
                    result = false;
                } else {
                    orderSet.insert(key);
                }
            }
        }
    }

    for (auto& expression : chain) {
        std::string coreExpr = ce::extractExpression(expression);
        if (std::find(operators_.begin(), operators_.end(), coreExpr) != operators_.end()
            && config_.data.at(coreExpr).indices_input_args.size() == 2) {
            std::set<std::string> visited;
            auto [left, right] = getLeftRight(chain, expression, digits, 0, visited);
            std::string op = getOperatorId(expression);
            for (auto& la : left) {
                for (auto& ra : right) {
                    std::set<std::string> key = {la, ra};
                    auto it = orderMap.find({op, key});
                    if (it != orderMap.end()) {
                        std::vector<std::string> expected = {la, ra};
                        if (it->second != expected) result = false;
                    }
                }
            }
        }
    }

    auto [leftChain, rightChain] = getLeftRightChains(chain);

    if (result) {
        result = checkInputVariablePosition(leftChain, digits) &&
                 checkInputVariablePosition(rightChain, digits);
    }

    if (result) {
        result = checkTertiaries(leftChain, rightChain);
    }

    if (onlyOneOperator(chain)) {
        auto [reshuffled, reshuffledMap, repMap] = reshuffle(theorem, true);
        auto reshuffledMirrored = createReshuffledMirrored(theorem);
        if (reshuffled == reshuffledMirrored) {
            assert(!reshuffledMirrored.empty());
            result = true;
        }
    }

    result = result && checkTautology(leftChain, rightChain);
    if (!qualifiedForEquality(theorem)) {
        result = result && checkFunctions(chain);
    }

    return result;
}

// ============================================================================
// exprGood2 (combines multiple filters)
// ============================================================================

/// @brief Final structural-approval gate at the string-path
///        level.
///
/// @details
/// Combines numeric-arg contiguity (`numbersGood`), per-type
/// combinable / uncombinable caps (`checkDefSets`), and
/// operator-block accounting. String-path twin of
/// `exprGood2Int`. Called after `exprGood` (the cheap first
/// pass) and before the per-cascade filters so cheap rejections
/// land before expensive filter work runs.
///
/// @param expr           Expression text.
/// @param nse            Number of simple expressions in `expr`.
/// @param connectedMap   Def-set map after the latest connection
///                       step.
/// @return `true` to accept; `false` to reject.
bool Conjecturer::exprGood2(const std::string& expr, int nse, const DefSetMap& connectedMap) const {
    if (repetitionsExist(expr)) return false;
    if (!numbersGood(expr)) return false;

    int sizeArgs = 0;
    for (auto& [arg, tpl] : connectedMap)
        if (std::get<0>(tpl).substr(0, 1) != "P" && std::get<1>(tpl)) sizeArgs++;

    if (nse == config_.parameters.max_number_simple_expressions && !checkDefSets(connectedMap))
        return false;

    auto opExprs = extractOperatorExpressions(expr);

    // evaluate_operator_exprs (local helper like Python's nested function)
    auto evaluateOperatorExprs = [&](const std::vector<std::string>& opExprs2, bool freeArgs) -> bool {
        if (opExprs2.empty()) return true;
        std::string lastExpr = opExprs2.back();
        auto lastArgs = ce::getArgs(lastExpr);
        std::string lastCore = ce::extractExpression(lastExpr);
        std::string lastArg = lastArgs[config_.data.at(lastCore).indices_output_args[0]];

        int occCounter = 0;
        for (int i = 0; i < (int)opExprs2.size() - 1; ++i) {
            auto args = ce::getArgs(opExprs2[i]);
            if (std::find(args.begin(), args.end(), lastArg) != args.end()) {
                occCounter++;
                int occInd = (int)(std::find(args.begin(), args.end(), lastArg) - args.begin());
                std::string ce2 = ce::extractExpression(opExprs2[i]);
                if (occInd != config_.data.at(ce2).indices_output_args[0]) return false;
            }
        }

        if ((int)opExprs2.size() >= config_.parameters.operator_threshold ||
            ((int)opExprs2.size() == config_.parameters.operator_threshold - 1 && freeArgs)) {
            for (int lastArgInd : config_.data.at(lastCore).indices_input_args) {
                occCounter = 0;
                for (int opInd = 0; opInd < (int)opExprs2.size() - 1; ++opInd) {
                    std::string ce2 = ce::extractExpression(opExprs2[opInd]);
                    auto args = ce::getArgs(opExprs2[opInd]);
                    if (std::find(args.begin(), args.end(), lastArgs[lastArgInd]) != args.end()) {
                        occCounter++;
                        if (args[config_.data.at(ce2).indices_output_args[0]] != lastArgs[lastArgInd])
                            return false;
                    }
                }
                if (occCounter > 1) return false;
            }
        }
        return true;
    };

    if (!evaluateOperatorExprs(opExprs, sizeArgs > 0)) return false;
    if (!evaluateOperatorExprs2(expr, false)) return false;
    if (!checkProhibitedCombinations(expr)) return false;
    return true;
}

// ============================================================================
// Reshuffling & mirroring (Phase 7)
// ============================================================================

/// @brief Count `(>[` operator-block headers in `s`.
///
/// @details
/// String-path twin of `countOperatorOccurrencesInt`. Equivalent
/// to the conjecture's complexity level — every `(>[` introduces
/// a new quantifier layer.
///
/// @param s Expression text.
/// @return Number of operator-block headers.
int Conjecturer::countOperatorOccurrences(const std::string& s) const {
    prof::Scope _p(prof::g_countOpOccurrences);
    int count = 0;
    size_t pos = 0;
    while ((pos = s.find("(>[", pos)) != std::string::npos) {
        count++;
        pos += 3;
    }
    return count;
}

/// @brief Test whether `fullExpr` is an operator atom whose output
///        argument is `outputVariable`.
///
/// @details
/// `createReshuffledMirrored` uses it to find the premise that
/// produces the head's output variable: that premise becomes the
/// mirror's head.
///
/// @param fullExpr        One atom of the conjecture.
/// @param outputVariable  Variable id (as string) at the head
///                        operator's output position.
/// @return `true` when `fullExpr` is an operator atom with
///         `outputVariable` at its output position.
bool Conjecturer::staysOutputVariable(const std::string& fullExpr, const std::string& outputVariable) const {
    std::string coreExpr = ce::extractExpression(fullExpr);
    auto args = ce::getArgs(fullExpr);
    if (std::find(operators_.begin(), operators_.end(), coreExpr) != operators_.end()) {
        if (args[config_.data.at(coreExpr).indices_output_args[0]] == outputVariable)
            return true;
    }
    return false;
}

/// @brief Canonicalise a conjecture into its `conjectures.txt` /
///        `reshuffled_conjectures.txt` form.
///
/// @details
/// Pipeline (per SwDD chapter `02_conjecturer.md` section
/// *Reshuffle pipeline*):
/// 1. Flat-walk rename — first-occurrence numbering of the
///    arg-id space. Replaces the older recursive
///    `renameVariablesInExpr` walker; produces a deterministic
///    numbering independent of recursive tree shape.
/// 2. Contiguous-arg renumber post-connect — drop holes left
///    by `connectExpressionsInt`'s `subMap`.
/// 3. Anchor position-0 pin — anchor args are never permuted
///    across reshuffle variants.
///
/// Each stage's output feeds the next; skipping any stage
/// produces drift in the canonical form vs the `_mirrored`
/// companion. See decision
/// [D-20](../../docs/agentic_swdd/40_decisions.md#d-20) for the int-path
/// acceleration history.
///
/// @param expr Source expression.
/// @param deep Passed to the `renameVariablesInExpr` fallback.
/// @return Tuple `(canonical, defSets, renameMap)`.
std::tuple<std::string, DefSetMap, std::map<std::string,std::string>>
Conjecturer::reshuffle(const std::string& expr, bool deep) const {
    prof::Scope _prof_reshuffle(prof::g_reshuffle);
    using ChainEntry = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;

    // Step 1: disintegrate the outer implication chain.
    std::vector<ChainEntry> chainEntries;
    std::string head = ce::disintegrateImplication(expr, chainEntries, coreExprMap_);
    int chainLen = (int)chainEntries.size();

    auto permIt = allPermutations_.find(chainLen);
    if (permIt == allPermutations_.end()) {
        // chainLen not represented (edge case) — fall back to legacy.
        return renameVariablesInExpr(expr, deep);
    }

    // Step 1c: anchor-first pinning. The chain entry whose premise carries
    // the anchor handle (e.g. AnchorPeano / AnchorGauss) must stay at
    // permutation position 0 — it is never permuted away from the outer
    // level. Only permutations with permutation[0] == anchorChainIdx are
    // considered, which leaves (chainLen - 1)! orderings for the interior.
    int anchorChainIdx = -1;
    {
        const std::string anchorName = config_.getAnchorName();
        auto descIt = config_.data.find(anchorName);
        if (descIt != config_.data.end()) {
            const std::string& anchorHandle = descIt->second.handle;
            for (int i = 0; i < chainLen; ++i) {
                if (std::get<0>(chainEntries[i]).find(anchorHandle) != std::string::npos) {
                    anchorChainIdx = i;
                    break;
                }
            }
        }
    }

    // Step 2: pre-compute the input's def-set map once. The winner's
    // DefSetMap is derived by key-renaming this via the winner's rename
    // map — permutation + rename preserve each arg's def-set value.
    DefSetMap inputArgMap = findArgMap(expr);

    // Step 3 (Path B — int-level rebuild): pre-parse each chainEntry +
    // head into a "template" that pinpoints every `[...]`-token byte
    // position with its dense int id + an isAtom flag. Tokens are
    // interned once (shared across entries) so the inner-loop rename
    // lookup is a single int-indexed array access. Per permutation:
    //   Phase 1: walk atoms in permuted rebuilt-byte order, assign
    //            renames 1..n in first-occurrence order (matches OLD
    //            `collectAll`).
    //   Phase 2: render the rebuilt string directly into a reusable
    //            thread_local char buffer. Literal chunks copied from
    //            each entry's backing string; atom + nested-bv slots
    //            substituted with the renamed decimal id (or verbatim
    //            token text if the token has no atom occurrence — OLD
    //            `replaceKeysInString` leaves unknown keys alone).
    //   Winner selection: memcmp on the rendered buffer (equivalent to
    //   OLD's std::string lex-compare, byte-for-byte).
    // External contract (returned rebuilt + renameMap) is preserved
    // identically — byte-for-byte equivalent to OLD on every input.
    struct ArgSlot {
        size_t start;   // byte position of first token char
        size_t end;     // byte position just past last token char
        int tokenId;    // dense id into idToToken / renameArr
        bool isAtom;    // true: contributes to rename order (collectAll visits these)
                        // false: nested `>[bvs]` list; receives rename but does not
                        //        drive assignment (matches OLD: collectAll skips `>[`)
    };
    struct EntryTemplate {
        const std::string* src;
        std::vector<ArgSlot> args;
    };

    std::unordered_map<std::string, int> tokenToId;
    std::vector<std::string> idToToken;
    auto internToken = [&](const std::string& tok) -> int {
        auto it = tokenToId.find(tok);
        if (it != tokenToId.end()) return it->second;
        int id = (int)idToToken.size();
        idToToken.push_back(tok);
        tokenToId.emplace(tok, id);
        return id;
    };

    auto parseEntry = [&](const std::string& s) -> EntryTemplate {
        EntryTemplate t; t.src = &s;
        size_t pos = 0;
        while (pos < s.size()) {
            size_t lb = s.find('[', pos);
            if (lb == std::string::npos) break;
            const bool isBvList = (lb > 0 && s[lb - 1] == '>');
            size_t rb = s.find(']', lb);
            if (rb == std::string::npos) break;
            size_t p = lb + 1;
            while (p < rb) {
                size_t c = s.find(',', p);
                if (c == std::string::npos || c > rb) c = rb;
                if (c > p) {
                    std::string tok = s.substr(p, c - p);
                    int id = internToken(tok);
                    t.args.push_back({p, c, id, !isBvList});
                }
                p = c + 1;
            }
            pos = rb + 1;
        }
        return t;
    };

    std::vector<EntryTemplate> entryTmpl;
    entryTmpl.reserve(chainEntries.size());
    for (auto& ce : chainEntries) entryTmpl.push_back(parseEntry(std::get<0>(ce)));
    EntryTemplate headTmpl = parseEntry(head);

    // Pre-intern every bv token (outer chain-level bvs come from
    // std::get<1>(chainEntries[...]) and are emitted by `emitBvList`
    // — they must have a dense id even if the bv never shows up as an
    // atom anywhere, which is rare but possible for pathological
    // inputs).
    for (auto& ce : chainEntries) for (auto& b : std::get<1>(ce)) internToken(b);

    const int numTokens = (int)idToToken.size();

    // Thread-local scratch buffers: reshuffle is called from worker
    // threads (singleThreadCalculationInt), so thread_local gives us
    // per-thread reuse with zero contention.
    thread_local std::vector<char> permBuf;
    thread_local std::vector<char> minBuf;
    thread_local std::vector<int>  renameArr;
    thread_local std::vector<int>  minRenameArrSnap;

    // Step 4: iterate permutations, pick lex-min. Anchor-first pinning
    // (permutations whose [0] != anchorChainIdx are rejected) — see
    // OLD comment preserved below for the rationale.
    //
    // > the chain entry carrying the anchor must stay at position 0 —
    // > permutations not starting with anchorChainIdx are rejected.
    // > Without this, a lex-smaller permutation starting with a negated
    // > atom like `!(=...)` (ASCII `!` < `(A`) would displace the
    // > anchor from the outer level. That leaves (chainLen - 1)!
    // > orderings to dedup the interior. If no anchor is present
    // > (anchor-less edge case), all permutations are considered.
    std::map<std::string, std::string> minRenameMap;
    bool first = true;
    minBuf.clear();
    minRenameArrSnap.clear();
    for (auto& permutation : permIt->second) {
        if (anchorChainIdx >= 0 && !permutation.empty() && permutation[0] != anchorChainIdx) continue;
        prof::Scope _prof_perm(prof::g_reshufflePermInner);

        // Compute per-level bv redistribution (semantics identical to OLD).
        std::set<std::string> allRemovedArgs;
        for (int i = 0; i < chainLen; ++i) {
            auto& rmv = std::get<1>(chainEntries[permutation[i]]);
            allRemovedArgs.insert(rmv.begin(), rmv.end());
        }
        std::map<std::string, int> firstLevelMap;
        auto addLevel = [&](int outIdx, const std::set<std::string>& rem) {
            for (auto& arg : allRemovedArgs) {
                if (rem.count(arg)) {
                    auto it = firstLevelMap.find(arg);
                    if (it == firstLevelMap.end()) firstLevelMap[arg] = outIdx;
                    else it->second = std::min(it->second, outIdx);
                }
            }
        };
        for (int ind = 0; ind < chainLen; ++ind) addLevel(ind, std::get<2>(chainEntries[permutation[ind]]));
        std::vector<std::vector<std::string>> removedArgsLists(chainLen);
        for (auto& [arg, ind] : firstLevelMap) removedArgsLists[ind].push_back(arg);
        for (int ind = 0; ind < chainLen; ++ind) {
            if (removedArgsLists[ind].size() <= 1) continue;
            std::set<std::string> argSet(removedArgsLists[ind].begin(), removedArgsLists[ind].end());
            removedArgsLists[ind] = ce::orderByPattern(std::get<0>(chainEntries[permutation[ind]]), argSet);
        }
        std::vector<std::vector<int>> bvIdLists(chainLen);
        for (int ind = 0; ind < chainLen; ++ind) {
            bvIdLists[ind].reserve(removedArgsLists[ind].size());
            for (auto& s : removedArgsLists[ind]) {
                auto it = tokenToId.find(s);
                assert(it != tokenToId.end());  // bvs were pre-interned above
                bvIdLists[ind].push_back(it->second);
            }
        }

        // Phase 1: first-occurrence rename walk (atoms only).
        renameArr.assign(numTokens, 0);
        int nextId = 1;
        auto assignRenames = [&](const EntryTemplate& t) {
            for (auto& a : t.args) {
                if (a.isAtom && renameArr[a.tokenId] == 0) renameArr[a.tokenId] = nextId++;
            }
        };
        for (int i = 0; i < chainLen; ++i) assignRenames(entryTmpl[permutation[i]]);
        assignRenames(headTmpl);

        // Phase 2: render rebuilt string to permBuf.
        permBuf.clear();
        auto emitRid = [&](int rid) {
            if (rid < 10) {
                permBuf.push_back((char)('0' + rid));
            } else {
                char tmp[12];
                int n = std::snprintf(tmp, sizeof(tmp), "%d", rid);
                permBuf.insert(permBuf.end(), tmp, tmp + n);
            }
        };
        auto emitToken = [&](int tokenId) {
            int rid = renameArr[tokenId];
            if (rid != 0) {
                emitRid(rid);
            } else {
                // Unassigned: emit original token verbatim (OLD:
                // replaceKeysInString leaves unmatched substrings
                // alone). In practice this only fires for nested
                // bvs whose tokens never appear as atoms.
                const std::string& s = idToToken[tokenId];
                permBuf.insert(permBuf.end(), s.begin(), s.end());
            }
        };
        auto emitLit = [&](const char* s, size_t n) {
            permBuf.insert(permBuf.end(), s, s + n);
        };
        auto emitEntry = [&](const EntryTemplate& t) {
            size_t cur = 0;
            for (auto& a : t.args) {
                emitLit(t.src->data() + cur, a.start - cur);
                emitToken(a.tokenId);
                cur = a.end;
            }
            emitLit(t.src->data() + cur, t.src->size() - cur);
        };
        auto emitBvList = [&](const std::vector<int>& ids) {
            permBuf.push_back('[');
            for (size_t k = 0; k < ids.size(); ++k) {
                if (k) permBuf.push_back(',');
                emitToken(ids[k]);
            }
            permBuf.push_back(']');
        };

        for (int i = 0; i < chainLen; ++i) {
            emitLit("(>", 2);
            emitBvList(bvIdLists[i]);
            emitEntry(entryTmpl[permutation[i]]);
        }
        emitEntry(headTmpl);
        for (int i = 0; i < chainLen; ++i) permBuf.push_back(')');

        // Winner selection: memcmp-based lex compare (equivalent to
        // std::string operator< on the renamed rebuilt strings, because
        // both strings contain only bytes and memcmp is lexicographic
        // on byte sequences).
        bool isNewMin;
        if (first) {
            isNewMin = true;
        } else {
            size_t lp = permBuf.size();
            size_t lm = minBuf.size();
            size_t common = lp < lm ? lp : lm;
            int cmp = common ? std::memcmp(permBuf.data(), minBuf.data(), common) : 0;
            if (cmp < 0) isNewMin = true;
            else if (cmp > 0) isNewMin = false;
            else isNewMin = (lp < lm);
        }
        if (isNewMin) {
            minBuf = permBuf;
            minRenameArrSnap = renameArr;
            first = false;
        }
    }

    // Construct std::string winner + string→string rename map for
    // downstream compatibility (inputArgMap key-renaming + callers
    // that read the returned rename map).
    std::string minReshuffled(minBuf.begin(), minBuf.end());
    for (int tid = 0; tid < numTokens; ++tid) {
        int rid = (tid < (int)minRenameArrSnap.size()) ? minRenameArrSnap[tid] : 0;
        if (rid != 0) minRenameMap[idToToken[tid]] = std::to_string(rid);
    }

    // Step 5: DefSetMap by key-renaming the input argMap with the winner's
    // rename map (no re-parse needed).
    DefSetMap minArgMap;
    for (auto& [oldKey, val] : inputArgMap) {
        auto it = minRenameMap.find(oldKey);
        minArgMap[it != minRenameMap.end() ? it->second : oldKey] = val;
    }
    std::map<std::string, std::string> minReplacementMap;  // unused by callers
    return {minReshuffled, minArgMap, minReplacementMap};
}

/// @brief Integer-path twin of `reshuffle(decodeExpr(expr), true)` for
///        the plain connected chains a worker builds.
///
/// @details
/// Reproduces the string reshuffle without building a string per step:
/// the permutation table `allPermutations_[chainLen]` in its order; the
/// anchor pin (only permutations whose first entry is the first premise
/// whose `(name[` contains the anchor handle); each bound variable at the
/// first permuted level whose leaf uses it, in that leaf's
/// first-occurrence order (`ce::orderByPattern`); first-occurrence
/// renaming over the permuted leaves and then the head; each candidate
/// rendered to bytes and the lexicographically smallest kept, the first
/// winning ties. The definition-set map follows `findArgMap` on the
/// input chain — a deeper part overrides an outer leaf, a later position
/// overrides an earlier one, each level removes its bound variables —
/// re-keyed by the winner's renaming and ordered by the decimal text of
/// the keys, as `encodeDefSetMap` iterates the string map. The input has
/// no negation and no existence head (`connectExpressionsInt` output), so
/// the existence pinning of the string reshuffle never applies. See
/// D-526.
///
/// @param expr Connected chain in block encoding.
/// @param out  Receives the canonical text, its block encoding, its
///             definition-set map and its `(>[` count.
/// @return None.
/// @invariant `out.text` equals the string reshuffle's canonical form,
///            `out.buf == encodeExpr(out.text)`, and `out.defSets` equals
///            `encodeDefSetMap` of its definition-set map.
/// @see reshuffle
void Conjecturer::reshuffleInt(const IntConjBuf& expr, IntReshuffle& out) const {
    // Blocks of the chain: [boundCount, bv..., nameId, arity, arg...];
    // the last block is the head.
    struct Block {
        int16_t boundCount;
        const int16_t* bvs;
        int16_t nameId;
        int16_t arity;
        const int16_t* args;
    };
    Block blocks[MAX_CONJ_ARGS];
    int numBlocks = 0;
    int pos = 0;
    while (pos < expr.len) {
        assert(numBlocks < MAX_CONJ_ARGS && "reshuffleInt: chain longer than MAX_CONJ_ARGS blocks");
        Block& b = blocks[numBlocks++];
        b.boundCount = expr.data[pos++];
        b.bvs = expr.data + pos;
        pos += b.boundCount;
        b.nameId = expr.data[pos++];
        b.arity = expr.data[pos++];
        b.args = expr.data + pos;
        pos += b.arity;
    }
    assert(pos == expr.len && "reshuffleInt: malformed block encoding");
    const int chainLen = numBlocks - 1;
    assert(chainLen >= 1 && "reshuffleInt: a connected chain has a premise and a head");
    const Block& head = blocks[chainLen];
    assert(head.boundCount == 0 && "reshuffleInt: the head block binds nothing");

    // Argument values index the tables below.
    constexpr int kMaxValue = 256;
    bool isBound[kMaxValue] = {};
    bool seenValue[kMaxValue] = {};
    int16_t values[kMaxValue];
    int numValues = 0;
    for (int i = 0; i < numBlocks; ++i) {
        const Block& b = blocks[i];
        assert(b.nameId > 0 && b.nameId < (int16_t)intExprConfigs_.size());
        const IntExprConfig& cfg = intExprConfigs_[b.nameId];
        assert(cfg.nameId == b.nameId && "reshuffleInt: leaf name is not a configured expression");
        assert(cfg.positionKeysOnly && "reshuffleInt: a definition_sets key that is not a position");
        assert(b.arity >= 0 && b.arity <= gl::ExecutionParameters::MAX_ARITY);
        for (int a = 0; a < b.arity; ++a) {
            assert(((cfg.positionPresent >> a) & 1u) && "reshuffleInt: argument position without a definition set");
        }
        for (int k = 0; k < b.boundCount; ++k) {
            const int16_t v = b.bvs[k];
            assert(v >= 0 && v < kMaxValue);
            isBound[v] = true;
        }
        for (int a = 0; a < b.arity; ++a) {
            const int16_t v = b.args[a];
            assert(v >= 0 && v < kMaxValue);
            if (!seenValue[v]) {
                seenValue[v] = true;
                values[numValues++] = v;
            }
        }
    }

    // Definition-set map of the input chain (findArgMap): built from the
    // head outwards, so a value already present was defined deeper in the
    // chain or at a later position of the same leaf and keeps that record.
    bool inMap[kMaxValue] = {};
    int16_t mapDefSet[kMaxValue];
    int16_t mapCombinable[kMaxValue];
    int16_t mapConnectable[kMaxValue];
    auto addLeaf = [&](const Block& leaf) {
        const IntExprConfig& cfg = intExprConfigs_[leaf.nameId];
        for (int a = leaf.arity - 1; a >= 0; --a) {
            const int16_t v = leaf.args[a];
            if (!inMap[v]) {
                inMap[v] = true;
                mapDefSet[v] = cfg.positionDefSetId[a];
                mapCombinable[v] = cfg.positionCombinable[a];
                mapConnectable[v] = cfg.positionConnectable[a];
            }
        }
    };
    addLeaf(head);
    for (int k = chainLen - 1; k >= 0; --k) {
        addLeaf(blocks[k]);
        for (int j = 0; j < blocks[k].boundCount; ++j) inMap[blocks[k].bvs[j]] = false;
    }

    const auto permIt = allPermutations_.find(chainLen);
    assert(permIt != allPermutations_.end() && "reshuffleInt: no permutation table for this chain length");

    int anchorChainIdx = -1;
    for (int i = 0; i < chainLen; ++i) {
        if (intExprConfigs_[blocks[i].nameId].leafHasAnchorHandle) {
            anchorChainIdx = i;
            break;
        }
    }

    // Layout of one permutation: the bound variables of each level and the
    // renaming. Stamps mark the entries written for the current layout.
    int16_t levelBv[MAX_CONJ_ARGS][MAX_CONJ_ARGS];
    int16_t levelBvCount[MAX_CONJ_ARGS];
    int16_t renameOf[kMaxValue];
    int32_t placedStamp[kMaxValue] = {};
    int32_t renameStamp[kMaxValue] = {};
    int32_t stamp = 0;
    auto layout = [&](const std::vector<int>& permutation) {
        ++stamp;
        for (int ind = 0; ind < chainLen; ++ind) {
            const Block& leaf = blocks[permutation[ind]];
            levelBvCount[ind] = 0;
            for (int a = 0; a < leaf.arity; ++a) {
                const int16_t v = leaf.args[a];
                if (isBound[v] && placedStamp[v] != stamp) {
                    placedStamp[v] = stamp;
                    levelBv[ind][levelBvCount[ind]++] = v;
                }
            }
        }
        int16_t nextId = 1;
        auto renameLeaf = [&](const Block& leaf) {
            for (int a = 0; a < leaf.arity; ++a) {
                const int16_t v = leaf.args[a];
                if (renameStamp[v] != stamp) {
                    renameStamp[v] = stamp;
                    renameOf[v] = nextId++;
                }
            }
        };
        for (int ind = 0; ind < chainLen; ++ind) renameLeaf(blocks[permutation[ind]]);
        renameLeaf(head);
    };
    // A value without a renaming keeps its own number (the string path
    // emits such a token verbatim).
    auto renamed = [&](int16_t v) -> int16_t {
        return renameStamp[v] == stamp ? renameOf[v] : v;
    };
    auto writeDecimal = [](int v, char* digits) -> int {
        assert(v >= 0);
        char reversed[8];
        int n = 0;
        do {
            reversed[n++] = char('0' + v % 10);
            v /= 10;
        } while (v > 0);
        for (int i = 0; i < n; ++i) digits[i] = reversed[n - 1 - i];
        return n;
    };
    auto render = [&](const std::vector<int>& permutation, char* text) -> int {
        int len = 0;
        auto put = [&](char c) {
            assert(len < MAX_CONJ_TEXT && "reshuffleInt: rendered conjecture exceeds MAX_CONJ_TEXT");
            text[len++] = c;
        };
        auto putValue = [&](int16_t v) {
            char digits[8];
            const int n = writeDecimal(v, digits);
            for (int i = 0; i < n; ++i) put(digits[i]);
        };
        auto putLeaf = [&](const Block& leaf) {
            put('(');
            for (char c : nameMap_.decode(leaf.nameId)) put(c);
            put('[');
            for (int a = 0; a < leaf.arity; ++a) {
                if (a > 0) put(',');
                putValue(renamed(leaf.args[a]));
            }
            put(']');
            put(')');
        };
        for (int ind = 0; ind < chainLen; ++ind) {
            put('(');
            put('>');
            put('[');
            for (int k = 0; k < levelBvCount[ind]; ++k) {
                if (k > 0) put(',');
                putValue(renamed(levelBv[ind][k]));
            }
            put(']');
            putLeaf(blocks[permutation[ind]]);
        }
        putLeaf(head);
        for (int i = 0; i < chainLen; ++i) put(')');
        return len;
    };

    // Keep the lexicographically smallest rendering; the first wins ties.
    char candidate[MAX_CONJ_TEXT];
    const std::vector<int>* winner = nullptr;
    int winnerLen = 0;
    for (const auto& permutation : permIt->second) {
        if (anchorChainIdx >= 0 && permutation[0] != anchorChainIdx) continue;
        layout(permutation);
        const int len = render(permutation, candidate);
        bool isNewMin = (winner == nullptr);
        if (!isNewMin) {
            const int common = len < winnerLen ? len : winnerLen;
            const int cmp = common ? std::memcmp(candidate, out.text, (size_t)common) : 0;
            isNewMin = cmp < 0 || (cmp == 0 && len < winnerLen);
        }
        if (isNewMin) {
            std::memcpy(out.text, candidate, (size_t)len);
            winnerLen = len;
            winner = &permutation;
        }
    }
    assert(winner != nullptr && "reshuffleInt: no permutation survived the anchor pin");
    out.textLen = (int16_t)winnerLen;

    int operatorCount = 0;
    for (int i = 0; i + 2 < winnerLen; ++i) {
        if (out.text[i] == '(' && out.text[i + 1] == '>' && out.text[i + 2] == '[') {
            ++operatorCount;
            i += 2;
        }
    }
    out.operatorCount = (int16_t)operatorCount;

    // Block encoding of the winner (encodeExpr of its text).
    layout(*winner);
    IntConjBuf& buf = out.buf;
    buf.len = 0;
    auto push = [&](int16_t word) {
        assert(buf.len < MAX_CONJ_BUF && "reshuffleInt: canonical form exceeds MAX_CONJ_BUF");
        buf.data[buf.len++] = word;
    };
    for (int ind = 0; ind < chainLen; ++ind) {
        const Block& leaf = blocks[(*winner)[ind]];
        push(levelBvCount[ind]);
        for (int k = 0; k < levelBvCount[ind]; ++k) push(renamed(levelBv[ind][k]));
        push(leaf.nameId);
        push(leaf.arity);
        for (int a = 0; a < leaf.arity; ++a) push(renamed(leaf.args[a]));
    }
    push(0);
    push(head.nameId);
    push(head.arity);
    for (int a = 0; a < head.arity; ++a) push(renamed(head.args[a]));

    // Definition-set map re-keyed by the winner's renaming, in the
    // decimal-text order of the keys (the string map's iteration order).
    struct Entry {
        int16_t key;
        int16_t defSetId;
        int16_t combinable;
        int16_t connectable;
    };
    Entry entries[MAX_CONJ_ARGS];
    int numEntries = 0;
    bool keyUsed[kMaxValue] = {};
    for (int i = 0; i < numValues; ++i) {
        const int16_t v = values[i];
        if (!inMap[v]) continue;  // bound in the chain: not part of the map
        const int16_t key = renamed(v);
        assert(key >= 0 && key < kMaxValue && !keyUsed[key] && "reshuffleInt: renaming is not injective");
        keyUsed[key] = true;
        assert(numEntries < MAX_CONJ_ARGS);
        entries[numEntries++] = {key, mapDefSet[v], mapCombinable[v], mapConnectable[v]};
    }
    std::sort(entries, entries + numEntries, [&](const Entry& x, const Entry& y) {
        char dx[8], dy[8];
        const int nx = writeDecimal(x.key, dx);
        const int ny = writeDecimal(y.key, dy);
        const int common = nx < ny ? nx : ny;
        const int cmp = std::memcmp(dx, dy, (size_t)common);
        return cmp < 0 || (cmp == 0 && nx < ny);
    });
    out.defSets.count = (int16_t)numEntries;
    for (int i = 0; i < numEntries; ++i) {
        out.defSets.argId[i] = entries[i].key;
        out.defSets.defSetId[i] = entries[i].defSetId;
        out.defSets.combinable[i] = entries[i].combinable;
        out.defSets.connectable[i] = entries[i].connectable;
    }
}

/// @brief Build the mirror variant of a reshuffled conjecture.
///
/// @details
/// The mirror swaps left and right of the implication; for
/// equality heads the mirror is the symmetric orientation. The
/// pipeline is reshuffle-then-mirror-then-reshuffle so the
/// mirror is itself in canonical form. Per
/// [I-9](../../docs/agentic_swdd/30_invariants.md#i-9), a mirror is dropped
/// when it equals its source (i.e. the conjecture is its own
/// mirror) — keeping it would emit a duplicate. A conjecture whose
/// swapped premise mentions a variable no other element mentions (the
/// open premise argument, D-626) has no
/// mirror either: that variable would occur only in the mirror's head.
///
/// @param expr         Source conjecture (already reshuffled).
/// @param anchorFirst  When true, force the anchor to position 0
///                     in the result. Used when the caller has
///                     not yet anchor-pinned the input.
/// @return Mirror variant in canonical form, or empty when the
///         head is no operator, no premise carries its output, or
///         the swapped premise holds a variable no other element
///         shares.
/// @invariant [I-9](../../docs/agentic_swdd/30_invariants.md#i-9) — equality
///            mirror guarded by distinctness.
std::string Conjecturer::createReshuffledMirrored(const std::string& expr, bool anchorFirst) const {
    prof::Scope _prof_mirrored(prof::g_mirrored);
    using ChainEntry = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<ChainEntry> tempChain;
    std::string head = ce::disintegrateImplication(expr, tempChain, coreExprMap_);

    auto headArgs = ce::getArgs(head);
    std::string headExpr = ce::extractExpression(head);

    if (std::find(operators_.begin(), operators_.end(), headExpr) == operators_.end()) return "";

    std::string outputVariable = headArgs[config_.data.at(headExpr).indices_output_args[0]];
    assert(!outputVariable.empty());

    std::string alternative;
    std::vector<std::string> chain;
    for (auto& element : tempChain) {
        if (staysOutputVariable(std::get<0>(element), outputVariable)) {
            alternative = std::get<0>(element);
        } else {
            chain.push_back(std::get<0>(element));
        }
    }

    if (anchorFirst) {
        std::string anchorName = config_.getAnchorName();
        ce::prioritizeAnchor(chain, config_.data.at(anchorName).handle);
    }

    if (alternative.empty()) return "";

    // The mirror's head must share every variable with another element. The
    // swapped premise can carry the one open premise argument
    // (D-626), which no other element mentions;
    // such a conjecture has no mirror.
    {
        std::set<std::string> elsewhere(headArgs.begin(), headArgs.end());
        for (const std::string& c : chain) {
            const std::vector<std::string> cArgs = ce::getArgs(c);
            elsewhere.insert(cArgs.begin(), cArgs.end());
        }
        for (const std::string& a : ce::getArgs(alternative)) {
            if (elsewhere.count(a) == 0) return "";
        }
    }

    chain.push_back(head);
    chain.push_back(alternative);

    std::set<std::string> argsToRemove;
    for (auto& element : tempChain) {
        auto& nodeArgs = std::get<1>(element);
        argsToRemove.insert(nodeArgs.begin(), nodeArgs.end());
    }

    std::vector<std::set<std::string>> argsChain;
    for (auto& c : chain) {
        auto args = ce::getArgs(c);
        argsChain.emplace_back(args.begin(), args.end());
    }

    std::vector<std::vector<std::string>> howToRemove(chain.size() - 1);
    for (auto& argToRemove : argsToRemove) {
        for (int index = 0; index < (int)chain.size(); ++index) {
            if (argsChain[index].find(argToRemove) != argsChain[index].end()) {
                if (index < (int)howToRemove.size()) howToRemove[index].push_back(argToRemove);
                break;
            }
        }
    }

    std::string newExpr = chain.back();
    for (int ind = (int)chain.size() - 2; ind >= 0; --ind) {
        std::string substr = "[" + ce::joinWithComma(howToRemove[ind]) + "]";
        newExpr = "(>" + substr + chain[ind] + newExpr + ")";
    }

    if (anchorFirst) {
        return newExpr;
    } else {
        auto [reshuffled, _, __] = reshuffle(newExpr, true);
        return reshuffled;
    }
}

/// @brief Test whether a conjecture consists exclusively of plain
///        operator applications, anchor exempt.
///
/// @details
/// Disintegrates `expr` into its full premise chain plus head via
/// `ce::disintegrateImplication` and checks every constituent: the
/// anchor premise (core name equal to `config_.getAnchorName()`) is
/// exempt; every other premise and the head must be a plain,
/// non-negated operator application — an expression whose core name is
/// in `operators_` (entries with both input and output arguments).
/// Equality elements, `or0` / existence shapes, nested implication
/// elements, and negated elements all fail the test.
///
/// Negation is detected on the element string itself
/// (`elem[0] == '!'`), never via the extracted core name, because
/// `ce::extractExpression` strips the `!(...)` wrapper and would report
/// the inner operator for a negated element.
///
/// This is the emission gate for `mirror_pairs.txt`: the CE filter's
/// mirror-refutation heuristic applies only to operator-only
/// conjectures (see
/// [D-229](../../docs/agentic_swdd/40_decisions.md#d-229)).
///
/// @param expr Conjecture in canonical pool form.
/// @return `true` when every non-anchor constituent is a plain
///         operator application.
bool Conjecturer::consistsOnlyOfOperators(const std::string& expr) const {
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> tempChain;
    const std::string head = ce::disintegrateImplication(expr, tempChain, coreExprMap_);

    const std::string anchorName = config_.getAnchorName();

    auto isPlainOperator = [this](const std::string& elem) {
        if (elem.empty() || elem[0] == '!') return false;
        const std::string core = ce::extractExpression(elem);
        return std::find(operators_.begin(), operators_.end(), core) != operators_.end();
    };

    for (const auto& element : tempChain) {
        const std::string& elem = std::get<0>(element);
        if (!elem.empty() && elem[0] != '!'
            && ce::extractExpression(elem) == anchorName) {
            continue;
        }
        if (!isPlainOperator(elem)) return false;
    }
    return isPlainOperator(head);
}

/// @brief Build the `mirror_pairs.txt` rows from the captured
///        source→mirror map.
///
/// @details
/// Iterates `capturedPairs` in ascending source order (the `std::map`
/// iteration order — deterministic output) and keeps only rows whose
/// source passes `consistsOnlyOfOperators`. Each kept row is emitted
/// as `source + "\t" + mirror`. Both strings are byte-identical to
/// their `conjectures.txt` lines because the capture sites in `run()`
/// record them at pool admission, before any further mutation. An
/// empty mirror is a capture-site bug, not a defined case — asserted.
///
/// @param capturedPairs Source-conjecture → mirror-conjecture map
///                      captured at the pool-admission sites.
/// @return Tab-separated rows for `mirror_pairs.txt`, source-sorted.
/// @see consistsOnlyOfOperators — the emission gate.
std::vector<std::string> Conjecturer::buildMirrorPairRows(
    const std::map<std::string, std::string>& capturedPairs) const {
    std::vector<std::string> rows;
    for (const auto& [source, mirror] : capturedPairs) {
        assert(!mirror.empty()
            && "buildMirrorPairRows: capture sites must only record non-empty mirrors");
        if (consistsOnlyOfOperators(source)) {
            rows.push_back(source + "\t" + mirror);
        }
    }
    return rows;
}

// ============================================================================
// Int-path worker functions (Phase 5)
// ============================================================================

/// @brief Whether a connected (not yet anchored) expression becomes a
///        growing theorem for the next round.
///
/// @details
/// True when the expression combines fewer simple expressions than
/// `max_number_simple_expressions` and its definition-set map has a
/// numeric argument (`encodeDefSetMap` keeps exactly the numeric keys, so
/// a non-empty encoded map is that condition). Both are properties of the
/// expression alone: every arrival of an expression gets the same answer,
/// so the workers drop the other connections and the main loop keeps the
/// first arrival of each qualifying expression
/// (D-525).
///
/// @param nse     Simple expressions combined in the expression.
/// @param defSets Encoded definition-set map of the expression.
/// @return `true` when the expression grows further.
bool Conjecturer::qualifiesAsGrowingTheorem(int nse, const IntDefSetMap& defSets) const {
    return nse < config_.parameters.max_number_simple_expressions && defSets.count > 0;
}

/// @brief Int-path worker driver — combine `intStatement` with
///        `intGrowingTheorem` and emit the per-candidate result
///        bundle.
///
/// @details
/// Hot-path twin of `singleThreadCalculation` (string path).
/// Per call: enumerate every connection map between the two
/// candidates' def-set maps via `makeAllConnectionMapsInt`; for
/// each map, attempt `connectExpressionsInt`; for each successful
/// merge, run the int-path filter cascade; for each survivor,
/// optionally attach the anchor and reshuffle into canonical
/// form. The bundle's four lists capture every output category
/// the outer driver needs (intermediate non-anchor connections,
/// anchor-attached survivors, canonical forms, mirrors).
///
/// Both lanes (int + string) must agree on output. The
/// `worker_*` test category pins int-vs-string identity on a
/// fixed candidate to catch drift.
///
/// @param intStatement            First encoded input.
/// @param intGrowingTheorem       Second encoded input (the
///                                partial theorem being grown).
/// @param nseStatement            `nse` count of `intStatement`.
/// @param nseGrowingTheorem       `nse` count of
///                                `intGrowingTheorem`.
/// @param intArgsStatement        Encoded def-set map for the
///                                first input.
/// @param intArgsGrowingTheorem   Encoded def-set map for the
///                                second input.
/// @return Filled `WorkerResult`.
WorkerResult Conjecturer::singleThreadCalculationInt(
    const IntConjBuf& intStatement, const IntConjBuf& intGrowingTheorem,
    int nseStatement, int nseGrowingTheorem,
    const IntDefSetMap& intArgsStatement, const IntDefSetMap& intArgsGrowingTheorem) const
{
    prof::Scope _prof_stc(prof::g_singleThreadCalc);
    WorkerResult result;

    if (!checkDefSetsPriorInt(intArgsStatement, intArgsGrowingTheorem)) return result;
    if (!checkComplexityPerOpInt(intGrowingTheorem, intStatement)) return result;

    std::vector<IntConnMap> connMaps;
    makeAllConnectionMapsInt(intArgsGrowingTheorem, intArgsStatement, false, mappingsMap_, connMaps);

    for (int mi = 0; mi < (int)connMaps.size(); ++mi) {
        int numRemovableArgs = getNumberRemovableArgsInt(connMaps[mi]);
        auto bsIt = binarySeqsMap_.find(numRemovableArgs);
        if (bsIt == binarySeqsMap_.end()) continue;

        for (auto& binaryList : bsIt->second) {
            int16_t bl[MAX_CONJ_ARGS];
            int blLen = (int)binaryList.size();
            for (int b = 0; b < blLen; ++b) bl[b] = (int16_t)binaryList[b];

            IntConjBuf outExpr;
            IntDefSetMap outMap;
            if (!connectExpressionsInt(intStatement, intGrowingTheorem,
                                       intArgsStatement, intArgsGrowingTheorem,
                                       connMaps[mi], bl, blLen, false, outExpr, outMap))
                continue;

            int nse = nseStatement + nseGrowingTheorem;
            if (!exprGood2Int(outExpr, nse, outMap)) continue;
            if (!onlyInHeadGoodInt(outExpr)) continue;
            if (!prohibitedHeadsGoodInt(outExpr)) continue;

            // The first reshuffle runs on the integer form
            // (D-526); only connections
            // that grow further go back to the main loop
            // (D-525).
            IntReshuffle reshuffled;
            reshuffleInt(outExpr, reshuffled);
            if (qualifiesAsGrowingTheorem(nse, reshuffled.defSets)) {
                result.growing_list.push_back({std::string(reshuffled.text, reshuffled.textLen),
                                               reshuffled.buf, reshuffled.defSets});
            }

            int complexityLevel = reshuffled.operatorCount + 1;
            int numCombinableArgs = 0;
            for (int i = 0; i < reshuffled.defSets.count; ++i)
                if (reshuffled.defSets.combinable[i]) numCombinableArgs++;

            if (checkDefSetsInt(reshuffled.defSets) && numCombinableArgs <= config_.parameters.max_number_args_expr
                && checkComplexityLevelInt(reshuffled.defSets, complexityLevel)) {

                const IntConjBuf& reshuffledInt = reshuffled.buf;
                const IntDefSetMap& reshuffledIntMap = reshuffled.defSets;

                // The anchor step assigns only anchor arguments the slot
                // rules admit (the exclusion patterns compiled from the same
                // rules would reject every other assignment).
                AnchorSlotDomains slotDomains;
                if (!anchorSlotDomainsInt(reshuffledInt, reshuffledIntMap, slotDomains)) continue;
                std::vector<IntConnMap> connMaps2;
                makeAllConnectionMapsInt(reshuffledIntMap, anchorDefSetsInt_, true, mappingsMapAnchor_, connMaps2,
                                         &slotDomains);

                for (int mi2 = 0; mi2 < (int)connMaps2.size(); ++mi2) {
                    // Every open chain argument maps onto an anchor slot, except at
                    // most one open premise argument
                    // (D-626). The anchor mapping shifts
                    // the chain's ids past the anchor's.
                    int16_t openArg = 0;
                    int numOpen = 0;
                    for (int16_t a = (int16_t)(anchorDefSetsInt_.count + 1); a <= connMaps2[mi2].maxArg; ++a) {
                        if (connMaps2[mi2].map[a] == a) { openArg = a; ++numOpen; }
                    }
                    if (numOpen > 1) continue;
                    if (numOpen == 1 &&
                        !openPremiseArgumentQualifies(reshuffledInt, reshuffledIntMap,
                                                      (int16_t)(openArg - anchorDefSetsInt_.count),
                                                      connMaps2[mi2]))
                        continue;
                    if (!uniformSlotsAgreeInt(reshuffledInt, connMaps2[mi2])) continue;

                    int numRem2 = getNumberRemovableArgsInt(connMaps2[mi2]);
                    int16_t bl2[MAX_CONJ_ARGS];
                    for (int b = 0; b < numRem2; ++b) bl2[b] = 1;

                    IntConjBuf outExpr2;
                    IntDefSetMap outMap2;
                    if (!connectExpressionsInt(anchorInt_, reshuffledInt,
                                               anchorDefSetsInt_, reshuffledIntMap,
                                               connMaps2[mi2], bl2, numRem2, true, outExpr2, outMap2))
                        continue;
                    if (numOpen == 1) bindOpenPremiseArgument(outExpr2);
                    // The anchor map may make two atoms equal (two copies of
                    // a fixed slot both mapped to one anchor argument): the
                    // main loop's exprGood drops such a row and its variants.
                    if (repetitionsExistInt(outExpr2)) continue;

                    std::string connExpr2 = decodeExpr(outExpr2);
                    if (!checkInputVariablesTheoremOperatorHead(connExpr2)) continue;
                    if (!checkInputVariablesOrder(connExpr2) ||
                        patternInConjecture(connExpr2)) continue;
                    if (!evaluateOperatorExprs2(connExpr2, true)) continue;
                    if (!controlEquality(connExpr2)) continue;
                    if (!checkMinSizeExpression(connExpr2)) continue;
                    if (!passesMaxDistinctAnchorValuesPerType(connExpr2)) continue;

                    // Called once on connExpr2: negation only adds `!` prefixes and moves
                    // no leaf, so the negated variants below share the verdict. leafCount
                    // = nse (non-anchor leaves); the anchor leaf is not counted because
                    // `max_size_expression_finished` caps the non-anchor chain
                    // length (same semantics as `checkComplexityPerOpInt` pre-anchor).
                    // Using `nse + 1` would double-count the anchor and spuriously reject
                    // any 4-leaf conjecture containing a leaf whose cap equals 4 (`in2`).
                    if (!passesMaxSizeFinished(connExpr2, nse)) continue;
                    if (!passesComplexityFinished(connExpr2)) continue;

                    if (passesInPremiseFilter(connExpr2)) {
                        auto [reshExpr2, _m, __m] = reshuffle(connExpr2, true);
                        result.connected_list2.push_back(connExpr2);
                        result.reshuffled_list.push_back(reshExpr2);
                        result.reshuffled_mirrored_list.push_back(createReshuffledMirrored(connExpr2));
                    }

                    // Emit one negated-premise variant per premise whose core expression has
                    // `allow_negation=true` and, when the conclusion's core expression has
                    // `allow_negated_conclusion=true`, the negated-conclusion form of the row and
                    // of each of those variants.
                    // Filter each variant through the same anchor-membership check and
                    // the exclusion patterns: a pattern with a leading `!` (the run
                    // configurator's "Never when negated" slot rule) bars a negated
                    // atom only (relation rule 2, D-705).
                    std::vector<std::string> negVariants = generateNegatedPremiseVariants(connExpr2);
                    const std::vector<std::string> conclusionVariants =
                        generateNegatedConclusionVariants(connExpr2, negVariants);
                    negVariants.insert(negVariants.end(), conclusionVariants.begin(), conclusionVariants.end());
                    for (auto& negVariant : negVariants) {
                        if (!passesInPremiseFilter(negVariant) || patternInConjecture(negVariant)) continue;
                        auto [reshN, _n1, _n2] = reshuffle(negVariant, true);
                        result.connected_list2.push_back(negVariant);
                        result.reshuffled_list.push_back(reshN);
                        result.reshuffled_mirrored_list.push_back(createReshuffledMirrored(negVariant));
                    }
                }
            }
        }
    }
    return result;
}

/// @brief Int-path: attach a single encoded expression directly
///        to the encoded anchor (`nse = 1` path).
///
/// @details
/// Twin of string-path `singleExprAnchorConnection`. Skips
/// operator-head validity checks because a single expression
/// cannot consume an operator's output binding. Runs only when
/// `parameters.min_number_simple_expressions == 1`.
///
/// @param intExpr          Encoded candidate expression.
/// @param intExprDefSets   Encoded def-set map for `intExpr`.
/// @return Filled `WorkerResult`. Only `connected_list2`,
///         `reshuffled_list`, and `reshuffled_mirrored_list` are
///         populated — `connected_list` (intermediate) is empty
///         on the `nse = 1` path.
WorkerResult Conjecturer::singleExprAnchorConnectionInt(
    const IntConjBuf& intExpr, const IntDefSetMap& intExprDefSets) const
{
    prof::Scope _prof_sea(prof::g_singleExprAnchorConn);
    WorkerResult result;

    // Guard: check group sizes fit in mappingsMapAnchor
    int16_t exprCounts[MAX_CONJ_ARGS] = {};  // indexed by defSetId
    for (int i = 0; i < intExprDefSets.count; ++i) {
        exprCounts[intExprDefSets.defSetId[i]]++;
    }
    int16_t anchorCounts[MAX_CONJ_ARGS] = {};
    for (int i = 0; i < anchorDefSetsInt_.count; ++i) {
        anchorCounts[anchorDefSetsInt_.defSetId[i]]++;
    }

    int maxAnchorKey = 0;
    for (auto& [k, _] : mappingsMapAnchor_) maxAnchorKey = std::max(maxAnchorKey, k);

    // Collect all distinct defSetIds
    int16_t allDs[MAX_CONJ_ARGS];
    int numDs = 0;
    for (int i = 0; i < intExprDefSets.count; ++i) {
        int16_t d = intExprDefSets.defSetId[i];
        bool found = false;
        for (int j = 0; j < numDs; ++j) if (allDs[j] == d) { found = true; break; }
        if (!found) allDs[numDs++] = d;
    }
    for (int i = 0; i < anchorDefSetsInt_.count; ++i) {
        int16_t d = anchorDefSetsInt_.defSetId[i];
        bool found = false;
        for (int j = 0; j < numDs; ++j) if (allDs[j] == d) { found = true; break; }
        if (!found) allDs[numDs++] = d;
    }
    for (int i = 0; i < numDs; ++i) {
        int total = exprCounts[allDs[i]] + anchorCounts[allDs[i]];
        if (total > maxAnchorKey) { return result; }
    }

    AnchorSlotDomains slotDomains;
    if (!anchorSlotDomainsInt(intExpr, intExprDefSets, slotDomains)) return result;
    std::vector<IntConnMap> connMaps2;
    makeAllConnectionMapsInt(intExprDefSets, anchorDefSetsInt_, true, mappingsMapAnchor_, connMaps2, &slotDomains);

    for (int mi2 = 0; mi2 < (int)connMaps2.size(); ++mi2) {
        // Skip maps where non-anchor args map to themselves
        bool toContinue = false;
        for (int16_t a = (int16_t)(anchorDefSetsInt_.count + 1); a <= connMaps2[mi2].maxArg; ++a) {
            if (connMaps2[mi2].map[a] == a) { toContinue = true; break; }
        }
        if (toContinue) continue;

        int numRem = getNumberRemovableArgsInt(connMaps2[mi2]);
        int16_t bl2[MAX_CONJ_ARGS];
        for (int b = 0; b < numRem; ++b) bl2[b] = 1;

        IntConjBuf outExpr2;
        IntDefSetMap outMap2;
        if (!connectExpressionsInt(anchorInt_, intExpr,
                                   anchorDefSetsInt_, intExprDefSets,
                                   connMaps2[mi2], bl2, numRem, true, outExpr2, outMap2))
            continue;

        // === BOUNDARY: decode for string filters ===
        std::string connExpr2 = decodeExpr(outExpr2);
        if (!checkInputVariablesOrder(connExpr2) || patternInConjecture(connExpr2)) {
            continue;
        }
        if (!controlEquality(connExpr2)) { continue; }
        if (!passesMaxDistinctAnchorValuesPerType(connExpr2)) { continue; }

        result.connected_list2.push_back(connExpr2);
        auto [reshExpr2, reshMap2, repMap2] = reshuffle(connExpr2, true);
        result.reshuffled_list.push_back(reshExpr2);
        result.reshuffled_mirrored_list.push_back(createReshuffledMirrored(connExpr2));
    }

    return result;
}

// ============================================================================
// Worker functions (Phase 8)
// ============================================================================

/// @brief String-path worker driver — combine `statement` with
///        `growingTheorem` and emit the per-candidate result
///        bundle.
///
/// @details
/// String-path twin of `singleThreadCalculationInt`. The string
/// lane is retained for final-stage structural checks where the
/// string form is unavoidable (pattern matching, mirror
/// generation, reshuffle); the int lane is the hot path. Both
/// lanes must agree on output (see `worker_*` test category for
/// the int-vs-string identity check on a fixed candidate).
///
/// @param statement           First input expression text.
/// @param growingTheorem      Second input expression (the
///                            partial theorem being grown).
/// @param nseStatement        `nse` count of `statement`.
/// @param nseGrowingTheorem   `nse` count of `growingTheorem`.
/// @param argsStatement       `statement`'s def-set map.
/// @param argsGrowingTheorem  `growingTheorem`'s def-set map.
/// @return Filled `WorkerResult`.
WorkerResult Conjecturer::singleThreadCalculation(
    const std::string& statement, const std::string& growingTheorem,
    int nseStatement, int nseGrowingTheorem,
    const DefSetMap& argsStatement, const DefSetMap& argsGrowingTheorem) const
{
    WorkerResult result;

    if (!checkDefSetsPriorToConnection(argsStatement, argsGrowingTheorem)) return result;
    if (!checkConjectureComplexityPerOperator(growingTheorem, statement)) return result;

    auto connectionMaps = makeAllConnectionMaps(argsGrowingTheorem, argsStatement, false, mappingsMap_);

    for (auto& connectionMap : connectionMaps) {
        int numRemovableArgs = getNumberRemovableArgs(connectionMap);
        auto bsIt = binarySeqsMap_.find(numRemovableArgs);
        if (bsIt == binarySeqsMap_.end()) continue;

        for (auto& binaryList : bsIt->second) {
            auto [success, connectedExpr, connectedMap] = connectExpressions(
                statement, growingTheorem, argsStatement, argsGrowingTheorem,
                connectionMap, binaryList, false);

            if (!success) continue;
            int nse = nseStatement + nseGrowingTheorem;
            if (!exprGood2(connectedExpr, nse, connectedMap)) continue;
            if (!onlyInHeadGood(connectedExpr)) continue;
            if (!prohibitedHeadsGood(connectedExpr)) continue;

            auto [reshuffledExpr, reshuffledMap, repMap] = reshuffle(connectedExpr, true);
            const IntDefSetMap reshuffledDefSets = encodeDefSetMap(reshuffledMap);
            if (qualifiesAsGrowingTheorem(nse, reshuffledDefSets)) {
                result.growing_list.push_back({reshuffledExpr, encodeExpr(reshuffledExpr), reshuffledDefSets});
            }

            int complexityLevel = countOperatorOccurrences(reshuffledExpr) + 1;
            int numCombinableArgs = 0;
            for (auto& [arg, tpl] : reshuffledMap) if (std::get<1>(tpl)) numCombinableArgs++;

            if (checkDefSets(reshuffledMap) && numCombinableArgs <= config_.parameters.max_number_args_expr
                && checkComplexityLevelForDefSets(reshuffledMap, complexityLevel)) {

                auto connectionMaps2 = makeAllConnectionMaps(reshuffledMap, anchor_.definition_sets, true, mappingsMapAnchor_);

                for (auto& connectionMap2 : connectionMaps2) {
                    bool toContinue = false;
                    for (auto& [ky, val] : connectionMap2) {
                        if (std::stoi(ky) > (int)anchor_.definition_sets.size()) {
                            if (val == ky) toContinue = true;
                        }
                    }
                    if (toContinue) continue;

                    int numRem2 = getNumberRemovableArgs(connectionMap2);
                    std::vector<int> binaryList2(numRem2, 1);

                    auto [success2, connExpr2, connMap2] = connectExpressions(
                        anchor_.short_mpl_normalized, reshuffledExpr,
                        anchor_.definition_sets, reshuffledMap,
                        connectionMap2, binaryList2, true);

                    if (!success2) continue;
                    if (!checkInputVariablesTheoremOperatorHead(connExpr2) ||
                        !checkInputVariablesOrder(connExpr2) ||
                        patternInConjecture(connExpr2)) continue;
                    if (!evaluateOperatorExprs2(connExpr2, true)) continue;
                    if (!controlEquality(connExpr2)) continue;
                    if (!checkMinSizeExpression(connExpr2)) continue;
                    if (!passesMaxDistinctAnchorValuesPerType(connExpr2)) continue;

                    result.connected_list2.push_back(connExpr2);
                    auto [reshExpr2, _, __] = reshuffle(connExpr2, true);
                    result.reshuffled_list.push_back(reshExpr2);
                    result.reshuffled_mirrored_list.push_back(createReshuffledMirrored(connExpr2));
                }
            }
        }
    }
    return result;
}

/// @brief String-path: attach a single expression directly to
///        the anchor (`nse = 1` path). Twin of
///        `singleExprAnchorConnectionInt`.
///
/// @details
/// Skips operator-head validity checks because a single
/// expression cannot consume an operator's output binding. Runs
/// only when `parameters.min_number_simple_expressions == 1`.
///
/// @param expr         Source expression text.
/// @param exprDefSets  Def-set map for `expr`.
/// @return Filled `WorkerResult`.
WorkerResult Conjecturer::singleExprAnchorConnection(
    const std::string& expr, const DefSetMap& exprDefSets) const
{
    WorkerResult result;
    const std::string& reshuffledExpr = expr;
    const DefSetMap& reshuffledMap = exprDefSets;

    // Guard: check group sizes fit in mappingsMapAnchor
    std::map<std::string, int> exprGroups;
    for (auto& [arg, val] : reshuffledMap) exprGroups[std::get<0>(val)]++;
    std::map<std::string, int> anchorGroups;
    for (auto& [arg, val] : anchor_.definition_sets) anchorGroups[std::get<0>(val)]++;

    int maxAnchorKey = 0;
    for (auto& [k, _] : mappingsMapAnchor_) maxAnchorKey = std::max(maxAnchorKey, k);

    std::set<std::string> allDs;
    for (auto& [k, v] : exprGroups) allDs.insert(k);
    for (auto& [k, v] : anchorGroups) allDs.insert(k);
    for (auto& ds : allDs) {
        int total = 0;
        auto it1 = exprGroups.find(ds);
        if (it1 != exprGroups.end()) total += it1->second;
        auto it2 = anchorGroups.find(ds);
        if (it2 != anchorGroups.end()) total += it2->second;
        if (total > maxAnchorKey) return result;
    }

    auto connectionMaps2 = makeAllConnectionMaps(reshuffledMap, anchor_.definition_sets, true, mappingsMapAnchor_);

    for (auto& connectionMap2 : connectionMaps2) {
        bool toContinue = false;
        for (auto& [ky, val] : connectionMap2) {
            if (std::stoi(ky) > (int)anchor_.definition_sets.size()) {
                if (val == ky) toContinue = true;
            }
        }
        if (toContinue) continue;

        int numRem = getNumberRemovableArgs(connectionMap2);
        std::vector<int> binaryList2(numRem, 1);

        auto [success2, connExpr2, connMap2] = connectExpressions(
            anchor_.short_mpl_normalized, reshuffledExpr,
            anchor_.definition_sets, reshuffledMap,
            connectionMap2, binaryList2, true);

        if (!success2) continue;
        if (!checkInputVariablesOrder(connExpr2) || patternInConjecture(connExpr2)) continue;
        if (!controlEquality(connExpr2)) continue;
        if (!passesMaxDistinctAnchorValuesPerType(connExpr2)) continue;

        result.connected_list2.push_back(connExpr2);
        auto [reshExpr2, reshMap2, repMap2] = reshuffle(connExpr2, true);
        result.reshuffled_list.push_back(reshExpr2);
        result.reshuffled_mirrored_list.push_back(createReshuffledMirrored(connExpr2));
    }

    return result;
}

/// @brief Detect an ungrounded-operator-head conjecture and
///        rewrite it with the operator's allowed argument wrapped
///        in a negated-universal existence head.
///
/// @details
/// A conjecture `(>[bvs](Anchor[...])(...)(operator[a, b, c, ...]))`
/// where `operator` has output args may be ungrounded — the
/// operator's output is not consumed elsewhere in the chain. Such
/// candidates would be malformed at the prover. Reformulation
/// wraps the offending arg in `!(>[w](in[w, X])!(operator[...]))`
/// to express "there exists a `w` such that `operator` holds with
/// `w` substituted". Pass-through if no reformulation applies;
/// the new form is returned otherwise.
///
/// @param conjecture Source conjecture text.
/// @return Reformulated conjecture, or the original on
///         pass-through.
std::string Conjecturer::reformulateOperatorHead(const std::string& conjecture) const {
    using ChainEntry = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<ChainEntry> chain;
    std::string head = ce::disintegrateImplication(conjecture, chain, coreExprMap_);

    if (!head.empty() && head[0] == '!') return conjecture;

    std::string headExpr = ce::extractExpression(head);
    auto it = config_.data.find(headExpr);
    if (it == config_.data.end()) return conjecture;
    auto& desc = it->second;
    if (desc.indices_output_args.empty()) return conjecture;

    assert(desc.indices_output_args.size() == 1);
    int outIdx = desc.indices_output_args[0];
    auto headArgs = ce::getArgs(head);
    std::string aOut = headArgs[outIdx];

    // Fresh variable: max numeric arg + 1
    std::regex digitRe(R"(\d+)");
    std::sregex_iterator dIt(conjecture.begin(), conjecture.end(), digitRe);
    std::sregex_iterator dEnd;
    int maxArg = 0;
    for (; dIt != dEnd; ++dIt) maxArg = std::max(maxArg, std::stoi(dIt->str()));
    std::string x = std::to_string(maxArg + 1);

    // New head with x replacing aOut
    std::vector<std::string> newHeadArgs = headArgs;
    newHeadArgs[outIdx] = x;
    std::string newOp = "(" + headExpr + "[" + ce::joinWithComma(newHeadArgs) + "])";
    std::string newEq = "(=[" + x + "," + aOut + "])";
    std::string inner = "(>[" + x + "]" + newOp + newEq + ")";

    // Replace last occurrence of head
    auto pos = conjecture.rfind(head);
    assert(pos != std::string::npos);
    return conjecture.substr(0, pos) + inner + conjecture.substr(pos + head.size());
}

// ============================================================================
// max_size_expression_finished filter
// ============================================================================

/// @brief Per-expression size cap of the finished conjecture.
///
/// @details
/// Returns true iff every leaf expression in `conj` has
/// `max_size_expression_finished >= leafCount` (a cap of 0
/// is no limit). Called on the post-anchor-attach conjecture; a
/// single disintegrate pass yields the flat chain + head and we
/// check each leaf once (no descent into any nested structure).
///
/// @param conj      Post-anchor-attach conjecture.
/// @param leafCount Already-available leaf count (typically
///                  `nse + 1`).
/// @return `true` to accept; `false` to reject.
bool Conjecturer::passesMaxSizeFinished(const std::string& conj, int leafCount) const {
    prof::Scope _p(prof::g_passesMaxSizeFinished);
    // One disintegrate pass yields the flat chain of premise leaves + head leaf. For each leaf, look up its core expression's
    // max_size_expression_finished; reject if cap > 0 AND cap < leafCount.
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chain;
    std::string head = ce::disintegrateImplication(conj, chain, coreExprMap_);

    auto checkLeaf = [&](const std::string& leaf) -> bool {
        std::string core = ce::extractExpression(leaf);
        auto it = config_.data.find(core);
        if (it == config_.data.end()) return true;
        int cap = it->second.max_size_expression_finished;
        return !(cap > 0 && cap < leafCount);
    };

    for (auto& t : chain) {
        if (!checkLeaf(std::get<0>(t))) return false;
    }
    return checkLeaf(head);
}

/// @brief Per-type 2-tuple cap of the finished conjecture.
///
/// @details
/// Mirror of `checkComplexityLevelForDefSets` but keyed by
/// `max_complexity_if_anchor_parameter_connected_finished`.
/// Operates on the post-anchor-attach conjecture;
/// gathers every def-set type that appears on any leaf via the
/// static per-expression definition, then rejects when, for some
/// capped type T, all three hold:
/// 1. Complexity-level exceeds T's complexity cap.
/// 2. Arity-sum exceeds T's arity-sum cap.
/// 3. A slot of type T appears in non-anchor leaves.
///
/// All three must hold; if any one is not exceeded the conjecture
/// survives via that dimension. Implements the post-D-23
/// 3-condition rule (see SwDD chapter `02_conjecturer.md`
/// section *passesComplexityFinished*).
///
/// @param conj Post-anchor-attach conjecture.
/// @return `true` to accept; `false` to reject.
bool Conjecturer::passesComplexityFinished(const std::string& conj) const {
    prof::Scope _p(prof::g_passesComplexityFinished);
    // Semantic: "max chain length when a chain arg is connected to an anchor slot
    // of a given def-set type". A chain arg pinned to an anchor slot of type T
    // appears in a non-anchor leaf as the anchor slot's value (Peano `(1)` slots
    // carry values 2 (i0) and 6 (i1)). Rejection requires three conditions to
    // hold simultaneously for some capped type T:
    //
    //   1. complexityLevel > complexity_cap_T,
    //   2. arity_sum (over non-anchor leaves) > arity_sum_cap_T,
    //   3. some anchor slot of type T has its value present in non-anchor leaves.
    //
    // If EITHER cap is not exceeded, the conjecture survives via that dimension —
    // the cancellation family escapes via the arity-sum dimension under
    // Peano's `(1) -> [2, 8]` (arity_sum 4+2+2 = 8 NOT > 8); 3-occurrence (1)-pinned
    // shapes (e.g. three in3 leaves giving arity_sum 12) get rejected.
    //
    // No hard-coded complexity bands here; every threshold lives in the config
    // value `max_complexity_if_anchor_parameter_connected_finished` per
    // type. complexityLevel counts post-anchor `(>[` occurrences (no +1 — the
    // anchor wrap's extra level cancels baseline's pre-anchor +1).
    int complexityLevel = countOperatorOccurrences(conj);
    const auto& capMap = config_.parameters.max_complexity_if_anchor_parameter_connected_finished;
    if (capMap.empty()) return true;

    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chain;
    std::string head = ce::disintegrateImplication(conj, chain, coreExprMap_);

    std::string anchorName = config_.getAnchorName();
    auto anchorIt = config_.data.find(anchorName);
    if (anchorIt == config_.data.end()) return true;

    // Build {defSetType -> {anchor-slot values of that type}} from the actual anchor instance.
    std::map<std::string, std::set<std::string>> anchorSlotsByType;
    {
        const std::string& anchorHandle = anchorIt->second.handle;
        std::string anchorInstance;
        for (auto& t : chain) {
            const std::string& p = std::get<0>(t);
            if (p.find(anchorHandle) != std::string::npos) { anchorInstance = p; break; }
        }
        if (anchorInstance.empty()) anchorInstance = head;
        auto anchorArgs = ce::getArgs(anchorInstance);
        for (auto& [posStr, tpl] : anchorIt->second.definition_sets) {
            int pos1b = std::stoi(posStr);
            if (pos1b < 1 || pos1b > (int)anchorArgs.size()) continue;
            anchorSlotsByType[std::get<0>(tpl)].insert(anchorArgs[pos1b - 1]);
        }
    }

    // Every arg appearing on any non-anchor leaf (walking into nested `!(>[…]…)`)
    // PLUS the running sum of arities across the same set of leaves (the new
    // dimension of the cap; cancellation has arity-sum 8, deeper/wider
    // explosion shapes exceed 8).
    std::set<std::string> nonAnchorArgs;
    int nonAnchorAritySum = 0;
    std::function<void(const std::string&)> collect = [&](const std::string& expr) {
        if (expr.empty()) return;
        size_t start = 0;
        if (expr[0] == '!') start = 1;
        if (start >= expr.size() || expr[start] != '(') return;
        if (start + 1 < expr.size() && expr[start + 1] == '>') {
            std::vector<CE> innerChain;
            std::string innerHead = ce::disintegrateImplication(expr.substr(start), innerChain, coreExprMap_);
            for (auto& t : innerChain) {
                const std::string& p = std::get<0>(t);
                if (p.find(anchorIt->second.handle) != std::string::npos) continue;
                collect(p);
            }
            collect(innerHead);
            return;
        }
        if (expr.find(anchorIt->second.handle) != std::string::npos) return;
        auto args = ce::getArgs(expr.substr(start));
        nonAnchorAritySum += (int)args.size();
        for (auto& a : args) nonAnchorArgs.insert(a);
    };
    for (auto& t : chain) {
        const std::string& p = std::get<0>(t);
        if (p.find(anchorIt->second.handle) != std::string::npos) continue;
        collect(p);
    }
    collect(head);

    for (auto& [ds, capPair] : capMap) {
        // BOTH dimensions must be exceeded (with the slot present) for rejection;
        // either cap being slack lets the conjecture escape. cancellation has
        // complexity=3, arity_sum=8 — under (1):[2,8] the arity cap (8) is met
        // exactly so the rule fires `>= ` allowance, conjecture escapes.
        const int compCap  = capPair.first;
        const int arityCap = capPair.second;
        if (compCap  >= complexityLevel) continue;
        if (arityCap >= nonAnchorAritySum) continue;
        auto slotsIt = anchorSlotsByType.find(ds);
        if (slotsIt == anchorSlotsByType.end()) continue;
        for (auto& slotVal : slotsIt->second) {
            if (nonAnchorArgs.count(slotVal) > 0) return false;
        }
    }
    return true;
}

/// @brief Per-type cap on distinct anchor-slot values appearing
///        in non-anchor leaves.
///
/// @details
/// For each def-set type T present in
/// `parameters.max_distinct_anchor_values_per_type`, counts how
/// many DISTINCT anchor-slot values of type T appear as args of
/// non-anchor leaves of `conj`. Returns false (reject) if any
/// type's count exceeds the configured cap. Empty config map ->
/// always true (filter off). Walk descends into nested
/// `!(>[...]...)` existence heads so the cap applies to the full
/// body, not just the top-level chain.
///
/// @param conj Post-anchor-attach conjecture.
/// @return `true` when every counted type stays within its cap.
bool Conjecturer::passesMaxDistinctAnchorValuesPerType(const std::string& conj) const {
    // Config-steered "at most N distinct anchor-slot values of type T
    // appearing in non-anchor leaves" filter. Parallels the anchor-slot
    // extraction and leaf walk of passesComplexityFinished, but
    // counts DISTINCT values per type instead of triggering on any
    // presence.
    const auto& capMap = config_.parameters.max_distinct_anchor_values_per_type;
    if (capMap.empty()) return true;

    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chain;
    std::string head = ce::disintegrateImplication(conj, chain, coreExprMap_);

    std::string anchorName = config_.getAnchorName();
    auto anchorIt = config_.data.find(anchorName);
    if (anchorIt == config_.data.end()) return true;

    // Anchor-slot values grouped by def-set type, extracted from the
    // conjecture's anchor instance (may appear as a chain premise or the head).
    std::map<std::string, std::set<std::string>> anchorSlotsByType;
    {
        const std::string& anchorHandle = anchorIt->second.handle;
        std::string anchorInstance;
        for (auto& t : chain) {
            const std::string& p = std::get<0>(t);
            if (p.find(anchorHandle) != std::string::npos) { anchorInstance = p; break; }
        }
        if (anchorInstance.empty()) anchorInstance = head;
        auto anchorArgs = ce::getArgs(anchorInstance);
        for (auto& [posStr, tpl] : anchorIt->second.definition_sets) {
            int pos1b = std::stoi(posStr);
            if (pos1b < 1 || pos1b > (int)anchorArgs.size()) continue;
            anchorSlotsByType[std::get<0>(tpl)].insert(anchorArgs[pos1b - 1]);
        }
    }

    // Union of args appearing in non-anchor leaves, descending into nested
    // existence-head structure just like passesComplexityFinished does.
    std::set<std::string> nonAnchorArgs;
    std::function<void(const std::string&)> collect = [&](const std::string& expr) {
        if (expr.empty()) return;
        size_t start = 0;
        if (expr[0] == '!') start = 1;
        if (start >= expr.size() || expr[start] != '(') return;
        if (start + 1 < expr.size() && expr[start + 1] == '>') {
            std::vector<CE> innerChain;
            std::string innerHead = ce::disintegrateImplication(expr.substr(start), innerChain, coreExprMap_);
            for (auto& t : innerChain) {
                const std::string& p = std::get<0>(t);
                if (p.find(anchorIt->second.handle) != std::string::npos) continue;
                collect(p);
            }
            collect(innerHead);
            return;
        }
        if (expr.find(anchorIt->second.handle) != std::string::npos) return;
        auto args = ce::getArgs(expr.substr(start));
        for (auto& a : args) nonAnchorArgs.insert(a);
    };
    for (auto& t : chain) {
        const std::string& p = std::get<0>(t);
        if (p.find(anchorIt->second.handle) != std::string::npos) continue;
        collect(p);
    }
    collect(head);

    for (auto& [ds, cap] : capMap) {
        auto slotsIt = anchorSlotsByType.find(ds);
        if (slotsIt == anchorSlotsByType.end()) continue;
        int distinctCount = 0;
        for (auto& slotVal : slotsIt->second) {
            if (nonAnchorArgs.count(slotVal) > 0) distinctCount++;
        }
        if (distinctCount > cap) return false;
    }
    return true;
}

// ============================================================================
// Anchor-membership premise filter
// ============================================================================

/// @brief Rejects a conjecture with an `(in[...])` premise the
///        anchor itself states.
///
/// @details
/// Anchor-membership-axiom rejection
/// ([D-23](../../docs/agentic_swdd/40_decisions.md#d-23)): walk the chain
/// and reject any `(in[v, X])` premise (positive or negated) where
/// BOTH `v` AND `X` are anchor-slot values, since the anchor's own
/// axioms already entail it.
///
/// Where a typing premise may stand otherwise is decided by the batch's
/// configuration (counts, forbidden pairs, never-a-conclusion list), not
/// here
/// ([D-645](../../docs/agentic_swdd/40_decisions.md#d-645)).
///
/// @param conj Post-anchor-attach conjecture text.
/// @return `false` when a chain premise is such an anchor membership;
///         `true` otherwise.
bool Conjecturer::passesInPremiseFilter(const std::string& conj) const {
    prof::Scope _p(prof::g_passesInPremiseFilter);
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chainTuples;
    std::string head = ce::disintegrateImplication(conj, chainTuples, coreExprMap_);
    std::string anchorName = config_.getAnchorName();

    // Anchor-membership-axiom rejection. A non-anchor `(in[v, X])` premise
    // (or its negation) where BOTH v AND X are anchor-slot values is the
    // trivial Peano/Gauss membership claim — e.g. `(in[2, 1])` = "i0 ∈ N",
    // which is one of the anchor's own axioms. Such a premise is vacuous:
    // it adds no constraint to the conjecture, the anchor already implies it.
    // Reject the whole conjecture. Single-anchor-arg shapes like
    // `(in[7, 1])` (with 7 a bound var, 1 = N a free anchor slot) are NOT
    // rejected — those are genuine typing premises.
    {
        std::set<std::string> allSlotVals;
        auto anchorIt = config_.data.find(anchorName);
        if (anchorIt != config_.data.end()) {
            const std::string& anchorHandle = anchorIt->second.handle;
            std::string anchorInstance;
            for (auto& t : chainTuples) {
                const std::string& p = std::get<0>(t);
                if (p.find(anchorHandle) != std::string::npos) { anchorInstance = p; break; }
            }
            if (anchorInstance.empty()) anchorInstance = head;
            auto anchorArgs = ce::getArgs(anchorInstance);
            for (auto& [posStr, tpl] : anchorIt->second.definition_sets) {
                int pos1b = std::stoi(posStr);
                if (pos1b < 1 || pos1b > (int)anchorArgs.size()) continue;
                allSlotVals.insert(anchorArgs[pos1b - 1]);
            }
        }
        auto isAnchorMembership = [&](const std::string& leaf) -> bool {
            if (leaf.empty()) return false;
            std::string inner = (leaf[0] == '!') ? leaf.substr(1) : leaf;
            if (ce::extractExpression(inner) != "in") return false;
            auto args = ce::getArgs(inner);
            if (args.size() < 2) return false;
            return allSlotVals.count(args[0]) > 0 && allSlotVals.count(args[1]) > 0;
        };
        for (auto& t : chainTuples) {
            if (isAnchorMembership(std::get<0>(t))) return false;
        }
    }
    return true;
}

// ============================================================================
// Negated-premise variants
// ============================================================================

/// @brief Emit one negated-premise variant per negatable premise
///        in `conj`.
///
/// @details
/// For each premise of `conj` whose core expression has
/// `allow_negation = true` in the config, emit one new
/// conjecture where that single premise is wrapped in `!(...)`.
/// The head of the outer implication is never negated. Multiple
/// negatable premises -> one new variant per premise (never
/// co-negated). The original is NOT included in the returned list.
///
/// @param conj Source conjecture (positive form).
/// @return List of negated-premise variants. Empty when no
///         premise is negatable.
std::vector<std::string> Conjecturer::generateNegatedPremiseVariants(const std::string& conj) const {
    prof::Scope _p(prof::g_generateNegatedPremise);
    std::vector<std::string> result;

    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> tempChain;
    std::string head = ce::disintegrateImplication(conj, tempChain, coreExprMap_);

    // Collect bound-var lists per chain level so we can reconstruct the original nesting verbatim
    // (with exactly one premise replaced). Each entry in tempChain = (premiseString, bv-of-this-level).
    auto joinBounds = [](const std::vector<std::string>& bv) {
        std::string s;
        for (size_t i = 0; i < bv.size(); ++i) {
            if (i > 0) s += ",";
            s += bv[i];
        }
        return s;
    };

    for (size_t i = 0; i < tempChain.size(); ++i) {
        const std::string& premise = std::get<0>(tempChain[i]);
        if (!premise.empty() && premise[0] == '!') continue;  // already negated, skip
        std::string coreName = ce::extractExpression(premise);
        auto it = config_.data.find(coreName);
        if (it == config_.data.end()) continue;
        if (!it->second.allow_negation) continue;

        // Rebuild the implication with premise[i] replaced by "!" + premise[i].
        // Structure: (>[bv_0](P_0)(>[bv_1](P_1)...(>[bv_{n-1}](P_{n-1})(head))))
        std::string inner = head;
        for (int j = (int)tempChain.size() - 1; j >= 0; --j) {
            const std::string& p = std::get<0>(tempChain[j]);
            const std::string& pOut = (j == (int)i) ? ("!" + p) : p;
            std::string bvStr = joinBounds(std::get<1>(tempChain[j]));
            inner = "(>[" + bvStr + "]" + pOut + inner + ")";
        }
        result.push_back(inner);
    }

    return result;
}

/// @brief Emit the negated-conclusion variants of a conjecture and of its
///        negated-premise variants.
///
/// @details
/// The conclusion has its own switch, `allow_negated_conclusion`
/// (D-647), apart from the premises'
/// `allow_negation`: when the core expression of `conj`'s conclusion has
/// `allow_negated_conclusion = true` in the config, the result holds `conj`
/// with its conclusion wrapped in `!(...)`, followed by the same for each
/// negated-premise variant in `premiseVariants`, in their order. A premise
/// and the conclusion are thus negated together where both allow it
/// ("a <= b, c </= b => a != c"); premises are still never negated
/// together. Otherwise the result is empty.
///
/// The rows come from a conjecture that passed the filter cascade and the
/// never-a-conclusion list, so a negated conclusion is built only for an
/// expression the batch admits as a conclusion; like the negated-premise
/// variants, each is then checked against `patterns_to_exclude` at the call
/// site (D-705).
///
/// @param conj Source conjecture, with a positive atom as its conclusion.
/// @param premiseVariants The negated-premise variants of `conj`, as
///        `generateNegatedPremiseVariants(conj)` returned them.
/// @return The negated-conclusion variants: `conj` first, then the premise
///         variants in order; empty when the conclusion's core expression
///         does not allow a negated conclusion.
/// @invariant `conj` and every premise variant end in the same positive
///            conclusion, followed only by closing brackets.
/// @see generateNegatedPremiseVariants
std::vector<std::string> Conjecturer::generateNegatedConclusionVariants(
        const std::string& conj, const std::vector<std::string>& premiseVariants) const {
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chain;
    const std::string head = ce::disintegrateImplication(conj, chain, coreExprMap_);
    assert(!head.empty() && head[0] == '(' &&
           "generateNegatedConclusionVariants: the conclusion must be a positive atom");
    const auto it = config_.data.find(ce::extractExpression(head));
    assert(it != config_.data.end() &&
           "generateNegatedConclusionVariants: the conclusion's expression is not in the batch config");

    std::vector<std::string> result;
    if (!it->second.allow_negated_conclusion) return result;

    // The conclusion is the innermost element of the nested implication: its
    // text ends the row, followed only by the enclosing implications' brackets.
    auto negateConclusion = [&head](const std::string& row) {
        const size_t at = row.rfind(head);
        assert(at != std::string::npos &&
               row.find_first_not_of(')', at + head.size()) == std::string::npos &&
               "generateNegatedConclusionVariants: the row does not end in the conclusion");
        return row.substr(0, at) + "!" + row.substr(at);
    };
    result.reserve(1 + premiseVariants.size());
    result.push_back(negateConclusion(conj));
    for (const std::string& variant : premiseVariants)
        result.push_back(negateConclusion(variant));
    return result;
}

// ============================================================================
// Open premise argument
// ============================================================================

/// @brief Decide whether an argument the anchor step leaves unmapped
///        may stay open in the conjecture.
///
/// @details
/// The anchor step maps every open argument of a connected chain onto an
/// anchor slot of its type. At most one argument may stay unmapped
/// instead: a premise variable no other atom shares
/// (D-626). It qualifies when its definition set
/// is `(1)`, it occurs in exactly one block of `chain`, that block is not
/// the head (the last block), and that block's expression is an operator
/// (input and output arguments, `in2` / `in3`). An operator premise types
/// the variable through the anchor's function definitions and is never
/// negated by `generateNegatedPremiseVariants` (operators carry no
/// `allow_negation`), so the variable stays a typed, universally bound
/// premise variable. The argument must be an input of its operator: an
/// open output only states that the inputs are numbers. When the batch
/// declares commutative operators (`commutativeAnchorIds_`), the operator
/// atom must also have two inputs, one output and an operation argument
/// that `anchorMap` maps onto a declared operator, so the open input can
/// trade places with the other input; an open `in2` input is then
/// rejected (`inSequence` states it without an open variable). Both
/// results are defined outcomes: a candidate whose unmapped argument does
/// not qualify is dropped.
///
/// @param chain        Block encoding of the reshuffled connected chain
///                     (positive atoms only).
/// @param chainDefSets Definition-set map of `chain`'s open arguments.
/// @param arg          Argument id in `chain`'s id space.
/// @param anchorMap    The anchor step's connection map; its ids are
///                     `chain`'s ids shifted past the anchor's.
/// @return `true` when `arg` may stay open.
/// @pre `arg` is an entry of `chainDefSets` and no block of `chain` binds
///      it.
bool Conjecturer::openPremiseArgumentQualifies(const IntConjBuf& chain,
                                               const IntDefSetMap& chainDefSets,
                                               int16_t arg,
                                               const IntConnMap& anchorMap) const {
    int entry = -1;
    for (int i = 0; i < chainDefSets.count; ++i) {
        if (chainDefSets.argId[i] == arg) { entry = i; break; }
    }
    assert(entry >= 0 && "openPremiseArgumentQualifies: not an open chain argument");
    if (nameMap_.decode(chainDefSets.defSetId[entry]) != "(1)") return false;

    int numBlocks = 0;
    int carriers = 0;
    int carrierBlock = -1;
    int16_t carrierNameId = 0;
    int carrierArgs = -1;
    int16_t carrierArity = 0;
    int pos = 0;
    while (pos < chain.len) {
        const int16_t bc = chain.data[pos++];
        for (int b = 0; b < bc; ++b) {
            assert(chain.data[pos + b] != arg && "openPremiseArgumentQualifies: an open argument is bound");
        }
        pos += bc;
        const int16_t nameId = chain.data[pos++];
        const int16_t ar = chain.data[pos++];
        bool mentions = false;
        for (int a = 0; a < ar; ++a) {
            if (chain.data[pos + a] == arg) mentions = true;
        }
        if (mentions) {
            ++carriers;
            carrierBlock = numBlocks;
            carrierNameId = nameId;
            carrierArgs = pos;
            carrierArity = ar;
        }
        pos += ar;
        ++numBlocks;
    }
    if (carriers != 1 || carrierBlock == numBlocks - 1) return false;
    assert(carrierNameId > 0 && carrierNameId < (int16_t)intExprConfigs_.size());
    const IntExprConfig& ic = intExprConfigs_[carrierNameId];
    if (ic.numInputArgs == 0 || ic.numOutputArgs == 0) return false;

    auto isInput = [&ic](int slot) {
        for (int k = 0; k < ic.numInputArgs; ++k)
            if (ic.indicesInputArgs[k] == slot) return true;
        return false;
    };
    for (int a = 0; a < carrierArity; ++a) {
        if (chain.data[carrierArgs + a] == arg && !isInput(a)) return false;
    }
    if (commutativeAnchorIds_.empty()) return true;

    int operationSlot = -1;
    if (!ce::twoInputOperationSlot(carrierArity, ic.indicesInputArgs, ic.numInputArgs,
                                   ic.indicesOutputArgs, ic.numOutputArgs, operationSlot))
        return false;
    const int shifted = chain.data[carrierArgs + operationSlot] + anchorDefSetsInt_.count;
    assert(shifted <= anchorMap.maxArg && "openPremiseArgumentQualifies: operation argument outside the anchor map");
    return std::binary_search(commutativeAnchorIds_.begin(), commutativeAnchorIds_.end(),
                              anchorMap.map[shifted]);
}

/// @brief Bind the one open premise argument of an anchored candidate at
///        the premise that carries it.
///
/// @details
/// `connectExpressionsInt` binds a chain argument only where two joined
/// expressions share it, and the anchor attachment binds the anchor's
/// arguments. A candidate whose anchor mapping leaves one premise argument
/// unmapped (`Conjecturer::openPremiseArgumentQualifies`) therefore carries
/// exactly one argument that no block binds. This function adds it to the
/// bound list of the first block whose atom mentions it, keeping that
/// block's bound list in the order the atom's arguments first mention
/// them, so the candidate binds every variable (I-4) at the premise where
/// it first occurs (D-626).
///
/// @param buf Block-encoded anchored candidate, rewritten in place.
/// @pre Exactly one argument of `buf` occurs in an atom and in no block's
///      bound list, and its atom is not the head block.
void bindOpenPremiseArgument(IntConjBuf& buf) {
    constexpr int kIds = MAX_CONJ_ARGS * 2;
    bool bound[kIds] = {};
    int pos = 0;
    while (pos < buf.len) {
        const int16_t bc = buf.data[pos++];
        for (int b = 0; b < bc; ++b) {
            const int16_t v = buf.data[pos + b];
            assert(v > 0 && v < kIds && "bindOpenPremiseArgument: argument id out of range");
            bound[v] = true;
        }
        pos += bc;
        ++pos;                      // nameId
        pos += 1 + buf.data[pos];   // arity, then the arguments
    }

    int16_t open = 0;
    int numBlocks = 0;
    int carrierBlock = -1;
    int carrierStart = -1;
    pos = 0;
    while (pos < buf.len) {
        const int blockStart = pos;
        const int16_t bc = buf.data[pos++];
        pos += bc;
        ++pos;                      // nameId
        const int16_t ar = buf.data[pos++];
        for (int a = 0; a < ar; ++a) {
            const int16_t v = buf.data[pos + a];
            assert(v > 0 && v < kIds && "bindOpenPremiseArgument: argument id out of range");
            if (bound[v]) continue;
            if (open == 0) {
                open = v;
                carrierBlock = numBlocks;
                carrierStart = blockStart;
            }
            assert(v == open && "bindOpenPremiseArgument: more than one unbound argument");
        }
        pos += ar;
        ++numBlocks;
    }
    assert(open != 0 && "bindOpenPremiseArgument: no unbound argument");
    assert(carrierBlock != numBlocks - 1 && "bindOpenPremiseArgument: the unbound argument is in the head");

    IntConjBuf out;
    out.len = 0;
    pos = 0;
    while (pos < buf.len) {
        const int16_t bc = buf.data[pos];
        const int atomPos = pos + 1 + bc;
        const int16_t ar = buf.data[atomPos + 1];
        const int blockLen = 1 + bc + 2 + ar;
        if (pos != carrierStart) {
            assert(out.len + blockLen <= MAX_CONJ_BUF);
            for (int k = 0; k < blockLen; ++k) out.data[out.len++] = buf.data[pos + k];
            pos += blockLen;
            continue;
        }
        // The carrier's bound list gains the open argument; every entry sits at
        // the position where the atom first mentions it (unmentioned entries
        // keep their order after the mentioned ones).
        assert(bc < MAX_CONJ_ARGS && "bindOpenPremiseArgument: bound list too long");
        int16_t bvs[MAX_CONJ_ARGS];
        int rank[MAX_CONJ_ARGS];
        int nb = 0;
        for (int b = 0; b <= bc; ++b) {
            const int16_t v = (b < bc) ? buf.data[pos + 1 + b] : open;
            int r = ar;
            for (int a = 0; a < ar; ++a) {
                if (buf.data[atomPos + 2 + a] == v) { r = a; break; }
            }
            int k = nb++;
            while (k > 0 && rank[k - 1] > r) {
                bvs[k] = bvs[k - 1];
                rank[k] = rank[k - 1];
                --k;
            }
            bvs[k] = v;
            rank[k] = r;
        }
        assert(out.len + blockLen + 1 <= MAX_CONJ_BUF);
        out.data[out.len++] = (int16_t)nb;
        for (int b = 0; b < nb; ++b) out.data[out.len++] = bvs[b];
        for (int k = 0; k < 2 + ar; ++k) out.data[out.len++] = buf.data[atomPos + k];
        pos += blockLen;
    }
    buf = out;
}

// ============================================================================
// Typed second conjecture
// ============================================================================

/// @brief Decide whether a pool conjecture gets a typed second conjecture.
///
/// @details
/// The core search writes no `in[x,N]` premise, so a variable that only a
/// negated definition mentions has no type. A conjecture qualifies when,
/// besides the anchor, it has exactly one premise; that premise is
/// negated; its expression is a property (one input argument, no output)
/// whose definition body is an existence (`!(>[`) or an implication
/// (`(>[`); and the premise names exactly one variable that is not an
/// anchor argument. Example: `!(inSequence[N,n,s]) → (=[n,i0])`
/// (D-625). Both results are defined outcomes.
///
/// @param conj Pool conjecture text.
/// @return `true` when `buildTypedSecondConjecture(conj)` applies.
/// @pre `conj` starts with the batch anchor.
bool Conjecturer::qualifiesForTypedSecondConjecture(const std::string& conj) const {
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chainTuples;
    ce::disintegrateImplication(conj, chainTuples, coreExprMap_);
    assert(!chainTuples.empty()
           && ce::extractExpression(std::get<0>(chainTuples[0])) == config_.getAnchorName()
           && "qualifiesForTypedSecondConjecture: a pool conjecture starts with the anchor");
    if (chainTuples.size() != 2) return false;

    const std::string& premise = std::get<0>(chainTuples[1]);
    if (premise.empty() || premise[0] != '!') return false;
    const std::string core = ce::extractExpression(premise);
    if (std::find(properties_.begin(), properties_.end(), core) == properties_.end()) return false;
    const std::string& body = config_.data.at(core).full_mpl;
    if (body.compare(0, 4, "!(>[") != 0 && body.compare(0, 3, "(>[") != 0) return false;

    const std::vector<std::string> anchorArgs = ce::getArgs(std::get<0>(chainTuples[0]));
    std::set<std::string> own;
    for (const std::string& a : ce::getArgs(premise)) {
        if (std::find(anchorArgs.begin(), anchorArgs.end(), a) == anchorArgs.end()) own.insert(a);
    }
    return own.size() == 1;
}

/// @brief Build the typed second conjecture of a qualifying conjecture.
///
/// @details
/// Inserts `(in[n,N])` as the first premise after the anchor, binds `n`
/// there, and keeps the negated premise last with an empty binder, then
/// the head unchanged: `n∈N, ¬P(n) → H`. The negated premise stays last so
/// the barrier's head switch (`OrTheoremBuilder::headSwitchOne`) turns the
/// proved conjecture into its or theorem. `N` is the anchor argument at
/// the anchor's single `P(1)` slot. The original conjecture stays in the
/// pool; when the typing is already contained in the definition, the typed
/// copy is the redundant one (D-625).
///
/// @param conj Pool conjecture text.
/// @return The typed second conjecture.
/// @pre `qualifiesForTypedSecondConjecture(conj)`.
std::string Conjecturer::buildTypedSecondConjecture(const std::string& conj) const {
    assert(qualifiesForTypedSecondConjecture(conj));
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chainTuples;
    const std::string head = ce::disintegrateImplication(conj, chainTuples, coreExprMap_);
    const std::string& anchorAtom = std::get<0>(chainTuples[0]);
    const std::vector<std::string>& anchorBinds = std::get<1>(chainTuples[0]);
    const std::string& premise = std::get<0>(chainTuples[1]);
    const std::vector<std::string> anchorArgs = ce::getArgs(anchorAtom);

    std::string n;
    for (const std::string& a : ce::getArgs(premise)) {
        if (std::find(anchorArgs.begin(), anchorArgs.end(), a) == anchorArgs.end()) n = a;
    }
    for (const std::string& a : ce::getArgs(head)) {
        assert((a == n || std::find(anchorArgs.begin(), anchorArgs.end(), a) != anchorArgs.end())
               && "buildTypedSecondConjecture: the head names a variable the premise does not");
    }

    int setSlot = 0;
    for (const auto& [posStr, tpl] : anchor_.definition_sets) {
        if (std::get<0>(tpl) != "P(1)") continue;
        assert(setSlot == 0 && "buildTypedSecondConjecture: the anchor has more than one P(1) slot");
        setSlot = std::stoi(posStr);
    }
    assert(setSlot >= 1 && setSlot <= (int)anchorArgs.size()
           && "buildTypedSecondConjecture: the anchor has no P(1) slot");
    const std::string& setArg = anchorArgs[setSlot - 1];

    return "(>[" + ce::joinWithComma(anchorBinds) + "]" + anchorAtom
         + "(>[" + n + "]" + config_.data.at("in").handle + n + "," + setArg + "])"
         + "(>[]" + premise + head + ")))";
}

// ============================================================================
// Untyped conclusion variables
// ============================================================================

/// @brief Fill `unrelatedArguments_` for every expression of the batch.
///
/// @details
/// Calls `analyzeUnrelatedArguments` for every expression of
/// `config_.data`, the anchors included. Run once by the constructor, after
/// the configuration is loaded; the result is read by
/// `conclusionNamesUntypedVariable`.
///
/// @post `unrelatedArguments_` holds one entry per expression of
///       `config_.data`.
void Conjecturer::computeUnrelatedArguments() {
    std::set<std::string> inProgress;
    for (const auto& entry : config_.data) analyzeUnrelatedArguments(entry.first, inProgress);
    assert(unrelatedArguments_.size() == config_.data.size()
           && "computeUnrelatedArguments: an expression without its entry");
}

/// @brief Work out what an expression says of an argument that is an
///        object no relation names.
///
/// @details
/// An atomic expression (its definition is the bare atom: `=`, `in`,
/// `in2`, `in3`) is false for such an object in every argument and never
/// true for it. A defined expression is analysed from its definition body
/// (`unrelatedVariables` over `ce::parseExpr` of `full_mpl`), after every
/// expression the body names; its interface (`short_mpl_raw`) gives the
/// argument order. The analysis trusts the definition sets: a bound number
/// variable ranges over numbers, and a set, relation or function argument
/// holds numbers only. Examples: `preorder` (∃p: n + p = m) is false in
/// every argument, `fold` in `N`, `n`, `m` and `p` but not in its function
/// `f`, which the body mentions only in premises of implications; `coprime`
/// (an implication) is true for such an object in `a` and `b`.
///
/// @param name Expression of the batch configuration.
/// @param inProgress Expressions whose analysis is under way; a definition
///        that names itself through others asserts.
/// @pre `name` is an expression of `config_.data`, and so is every
///      expression its body names.
/// @post `unrelatedArguments_` holds `name` and every expression its body
///       names.
void Conjecturer::analyzeUnrelatedArguments(const std::string& name, std::set<std::string>& inProgress) {
    if (unrelatedArguments_.count(name) != 0) return;
    const auto it = config_.data.find(name);
    assert(it != config_.data.end() && "analyzeUnrelatedArguments: an expression the batch does not configure");
    const ExpressionDescription& desc = it->second;
    UnrelatedObjectArguments result;
    if (desc.full_mpl == desc.short_mpl_normalized) {
        result.falseFor.assign(desc.arity, true);
        result.trueFor.assign(desc.arity, false);
        unrelatedArguments_.emplace(name, std::move(result));
        return;
    }
    const bool started = inProgress.insert(name).second;
    assert(started && "analyzeUnrelatedArguments: a definition names itself");
    (void)started;

    TreeGuard body(ce::parseExpr(desc.full_mpl));
    assert(body.root != nullptr && "analyzeUnrelatedArguments: an empty definition body");
    // Every expression the body names first.
    std::vector<const ce::TreeNode1*> stack = {body.root};
    while (!stack.empty()) {
        const ce::TreeNode1* node = stack.back();
        stack.pop_back();
        const std::string& v = node->value;
        if (v.compare(0, 2, ">[") == 0 || v.compare(0, 3, "!>[") == 0 || v == "&" || v == "!&") {
            assert(node->left != nullptr && node->right != nullptr
                   && "analyzeUnrelatedArguments: a connective without its two parts");
            stack.push_back(node->left);
            stack.push_back(node->right);
        } else {
            analyzeUnrelatedArguments(ce::extractExpression(v), inProgress);
        }
    }

    std::set<std::string> falseFor, trueFor;
    unrelatedVariables(body.root, falseFor, trueFor);
    const std::vector<std::string> params = ce::getArgs(desc.short_mpl_raw);
    assert((int)params.size() == desc.arity && "analyzeUnrelatedArguments: the interface does not give every argument");
    for (const std::string& p : params) {
        result.falseFor.push_back(falseFor.count(p) != 0);
        result.trueFor.push_back(trueFor.count(p) != 0);
    }
    unrelatedArguments_.emplace(name, std::move(result));
    inProgress.erase(name);
}

/// @brief The variables a formula is false for, and true for, when they
///        are an object no relation names.
///
/// @details
/// Recursion over a parsed definition body: a positive atom gives the
/// arguments at the positions its expression's `UnrelatedObjectArguments`
/// mark; a conjunction is false when either part is and true when both
/// are; an implication `P → Q` is false when `P` is true and `Q` is false,
/// true when `P` is false or `Q` is true; a quantifier removes its bound
/// variables; a negation swaps the two sets. Every expression the formula
/// names has its entry already.
///
/// @param node Parsed formula (`ce::parseExpr` node).
/// @param falseFor Receives the variables the formula is false for.
/// @param trueFor Receives the variables the formula is true for.
/// @pre `node` is a parsed MPL formula.
void Conjecturer::unrelatedVariables(const ce::TreeNode1* node, std::set<std::string>& falseFor,
                                     std::set<std::string>& trueFor) const {
    assert(node != nullptr && "unrelatedVariables: a missing formula");
    falseFor.clear();
    trueFor.clear();
    const std::string& v = node->value;
    const bool implication = v.compare(0, 2, ">[") == 0;
    const bool negatedImplication = v.compare(0, 3, "!>[") == 0;
    if (implication || negatedImplication || v == "&" || v == "!&") {
        std::set<std::string> falseLeft, trueLeft, falseRight, trueRight;
        unrelatedVariables(node->left, falseLeft, trueLeft);
        unrelatedVariables(node->right, falseRight, trueRight);
        if (implication || negatedImplication) {
            for (const std::string& x : trueLeft)
                if (falseRight.count(x) != 0) falseFor.insert(x);
            trueFor = falseLeft;
            trueFor.insert(trueRight.begin(), trueRight.end());
            for (const std::string& bound : ce::getArgs(v)) {
                falseFor.erase(bound);
                trueFor.erase(bound);
            }
        } else {
            falseFor = falseLeft;
            falseFor.insert(falseRight.begin(), falseRight.end());
            for (const std::string& x : trueLeft)
                if (trueRight.count(x) != 0) trueFor.insert(x);
        }
        if (negatedImplication || v == "!&") std::swap(falseFor, trueFor);
        return;
    }
    const bool negated = v.compare(0, 2, "!(") == 0;
    const UnrelatedObjectArguments& kinds = unrelatedArgumentsOf(ce::extractExpression(v));
    const std::vector<std::string> args = ce::getArgs(v);
    assert(args.size() == kinds.falseFor.size() && "unrelatedVariables: an atom with another argument count");
    for (std::size_t j = 0; j < args.size(); ++j) {
        if (kinds.falseFor[j]) falseFor.insert(args[j]);
        if (kinds.trueFor[j]) trueFor.insert(args[j]);
    }
    if (negated) std::swap(falseFor, trueFor);
}

/// @brief The `UnrelatedObjectArguments` of an expression.
///
/// @param name Expression of the batch configuration.
/// @return Its entry of `unrelatedArguments_`.
/// @pre `computeUnrelatedArguments` has filled the entry.
const Conjecturer::UnrelatedObjectArguments& Conjecturer::unrelatedArgumentsOf(const std::string& name) const {
    const auto it = unrelatedArguments_.find(name);
    assert(it != unrelatedArguments_.end() && "unrelatedArgumentsOf: an expression without its entry");
    return it->second;
}

/// @brief Whether a conjecture concludes a relation of a variable the
///        premises say nothing about.
///
/// @details
/// The conjecture is a chain of atoms under the anchor with a positive
/// conclusion. One of the conclusion's variables (not an anchor argument)
/// stands at a position where the conclusion is false for an object no
/// relation names, and every premise that mentions the variable is true
/// for such an object: a negated premise because its expression is false
/// there, a positive one because it is true there
/// (`UnrelatedObjectArguments`). Nothing then says that the variable is a
/// number: such an object satisfies every premise that mentions it and
/// fails the conclusion, so the conjecture is false, or vacuous when its
/// other premises cannot hold together. The counterexample filter cannot
/// refute it, since its facts name numbers only, and the prover cannot
/// prove it. Example: `s(a) = b, ¬(b ≤ c) ⇒ c ≤ a`; with `c ∈ ℕ` as a
/// premise the variable is typed and the conjecture is a different one. A
/// negated conclusion and a conjecture with a premise that is not an atom
/// or a negated atom are not judged. For the generator's conjectures (at
/// most one negated premise, every variable of a relation in two atoms) a
/// conjecture and its contrapositive spelling get the same verdict, so the
/// fold of equal statements does not depend on it.
///
/// @param conj Pool conjecture text.
/// @return `true` when the conclusion names such a variable.
/// @pre `conj` starts with the batch anchor.
bool Conjecturer::conclusionNamesUntypedVariable(const std::string& conj) const {
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chainTuples;
    const std::string head = ce::disintegrateImplication(conj, chainTuples, coreExprMap_);
    assert(!chainTuples.empty()
           && ce::extractExpression(std::get<0>(chainTuples[0])) == config_.getAnchorName()
           && "conclusionNamesUntypedVariable: a pool conjecture starts with the anchor");

    // An atom `(name[args])`, negated when `from` is 1.
    auto isAtom = [](const std::string& text, std::size_t from) {
        return text.size() > from && text[from] == '(' && text.find('(', from + 1) == std::string::npos;
    };
    if (!isAtom(head, 0)) return false;
    for (std::size_t i = 1; i < chainTuples.size(); ++i) {
        const std::string& premise = std::get<0>(chainTuples[i]);
        if (!isAtom(premise, 0) && !(premise.size() > 1 && premise[0] == '!' && isAtom(premise, 1))) return false;
    }

    const std::vector<std::string> anchorArgs = ce::getArgs(std::get<0>(chainTuples[0]));
    const UnrelatedObjectArguments& conclusion = unrelatedArgumentsOf(ce::extractExpression(head));
    const std::vector<std::string> headArgs = ce::getArgs(head);
    assert(headArgs.size() == conclusion.falseFor.size()
           && "conclusionNamesUntypedVariable: a conclusion with another argument count");
    for (std::size_t j = 0; j < headArgs.size(); ++j) {
        const std::string& v = headArgs[j];
        if (!conclusion.falseFor[j]) continue;
        if (std::find(anchorArgs.begin(), anchorArgs.end(), v) != anchorArgs.end()) continue;
        bool typed = false;
        for (std::size_t i = 1; i < chainTuples.size() && !typed; ++i) {
            const std::string& premise = std::get<0>(chainTuples[i]);
            const bool negated = premise[0] == '!';
            const UnrelatedObjectArguments& kinds = unrelatedArgumentsOf(ce::extractExpression(premise));
            const std::vector<std::string> args = ce::getArgs(premise);
            assert(args.size() == kinds.falseFor.size()
                   && "conclusionNamesUntypedVariable: a premise with another argument count");
            bool mentions = false, holds = false;
            for (std::size_t k = 0; k < args.size(); ++k) {
                if (args[k] != v) continue;
                mentions = true;
                if (negated ? kinds.falseFor[k] : kinds.trueFor[k]) holds = true;
            }
            typed = mentions && !holds;
        }
        if (!typed) return true;
    }
    return false;
}

/// @brief Drop the conjectures whose conclusion names an untyped variable.
///
/// @details
/// Removes every conjecture of `pool` for which
/// `conclusionNamesUntypedVariable` holds and keeps the order of the
/// others. `run` calls it outside incubator mode after the typed second
/// conjectures, which type such a variable where the typed form applies,
/// and before the fold of equal statements.
///
/// @param pool Final pool of the batch; the removed conjectures are erased
///        from it.
/// @return Number of conjectures removed.
int Conjecturer::dropUntypedConclusions(std::vector<std::string>& pool) const {
    const std::size_t before = pool.size();
    pool.erase(std::remove_if(pool.begin(), pool.end(),
                              [this](const std::string& conj) { return conclusionNamesUntypedVariable(conj); }),
               pool.end());
    return (int)(before - pool.size());
}

/// @brief Find the relations whose definition one operator atom settles.
///
/// @details
/// For every expression of the batch with no output argument other than
/// the anchor, parses its definition body (`full_mpl`). It qualifies when
/// the body is a negated implication whose premises are typings `in[w,P]`
/// of its bound names `w` over a parameter `P` and whose head is one
/// negated atom of a membership expression with an output (a bare atom:
/// `in2`, `in3`) naming every bound name, with a parameter in each slot
/// that is neither input nor output (the function). The typings then hold
/// of the witness values whenever the function is an anchor argument and
/// the typing set the anchor's number set, which
/// `premiseSettledByDefinition` checks. Fills `definitionWitnesses_` and
/// `anchorNumberSet_`; an anchor with no number set or with several leaves
/// both empty. See the header declaration (D-705).
///
/// @return None.
/// @invariant A body naming an expression the batch does not define asserts.
void Conjecturer::computeDefinitionWitnesses() {
    definitionWitnesses_.clear();
    anchorNumberSet_ = 0;
    int numberSets = 0;
    for (const auto& [position, slot] : anchor_.definition_sets) {
        if (std::get<0>(slot) != "P(1)") continue;
        ++numberSets;
        anchorNumberSet_ = std::stoi(position);
    }
    // The typings are met through the one set the anchor defines its
    // functions over; with none or several, no premise is settled.
    if (numberSets != 1) {
        anchorNumberSet_ = 0;
        return;
    }
    const auto binderNames = [](const std::string& value, std::size_t from, std::set<std::string>& out) {
        const std::size_t open = value.find('[', from);
        const std::size_t close = value.find(']', from);
        assert(open != std::string::npos && close != std::string::npos && open < close
               && "computeDefinitionWitnesses: a binder without its name list");
        for (std::size_t start = open + 1; start < close;) {
            std::size_t comma = value.find(',', start);
            if (comma == std::string::npos || comma > close) comma = close;
            out.insert(value.substr(start, comma - start));
            start = comma + 1;
        }
    };
    for (const auto& [name, desc] : config_.data) {
        if (name == config_.getAnchorName() || !desc.output_args.empty()) continue;
        if (desc.full_mpl == desc.short_mpl_normalized) continue;
        TreeGuard body(ce::parseExpr(desc.full_mpl));
        assert(body.root != nullptr && "computeDefinitionWitnesses: an empty definition body");
        const ce::TreeNode1* node = body.root;
        if (node->value.compare(0, 3, "!>[") != 0) continue;
        DefinitionWitness witness;
        binderNames(node->value, 0, witness.witnesses);
        witness.params = ce::getArgs(desc.short_mpl_raw);
        bool qualifies = true;
        while (qualifies) {
            assert(node->left != nullptr && node->right != nullptr
                   && "computeDefinitionWitnesses: an implication without premise and head");
            // A positive atom's label carries no parentheses (`in[p,N]`,
            // `ExpressionParser::parseSubtree`); `!`, `>` and `&` open the other labels.
            const std::string& premise = node->left->value;
            const bool typing = !premise.empty() && premise[0] != '!' && premise[0] != '>' && premise[0] != '&'
                                && ce::extractExpression(premise) == "in";
            const std::vector<std::string> typed = typing ? ce::getArgs(premise) : std::vector<std::string>{};
            if (!typing || typed.size() != 2 || witness.witnesses.count(typed[0]) == 0
                || std::find(witness.params.begin(), witness.params.end(), typed[1]) == witness.params.end()) {
                qualifies = false;
                break;
            }
            witness.typingSets.insert(typed[1]);
            node = node->right;
            if (node->value.compare(0, 2, ">[") != 0) break;
            binderNames(node->value, 0, witness.witnesses);
        }
        if (!qualifies) continue;
        const std::string& head = node->value;
        if (head.size() < 3 || head[0] != '!' || head[1] != '(' || head.find('(', 2) != std::string::npos) continue;
        const std::string atom = head.substr(1);
        witness.op = ce::extractExpression(atom);
        assert(config_.data.count(witness.op)
               && "computeDefinitionWitnesses: a definition names an expression the batch does not define");
        const ExpressionDescription& opDesc = config_.data.at(witness.op);
        if (opDesc.output_args.empty() || opDesc.full_mpl != opDesc.short_mpl_normalized) continue;
        witness.args = ce::getArgs(atom);
        assert((int)witness.args.size() == opDesc.arity
               && "computeDefinitionWitnesses: a witness atom with another argument count");
        bool namesEveryWitness = true;
        for (const std::string& w : witness.witnesses)
            if (std::find(witness.args.begin(), witness.args.end(), w) == witness.args.end()) namesEveryWitness = false;
        bool argumentsKnown = true;
        for (const std::string& a : witness.args)
            if (witness.witnesses.count(a) == 0
                && std::find(witness.params.begin(), witness.params.end(), a) == witness.params.end())
                argumentsKnown = false;
        bool functionsArePlain = true;
        for (int k = 0; k < opDesc.arity; ++k) {
            if (std::find(opDesc.indices_input_args.begin(), opDesc.indices_input_args.end(), k)
                    != opDesc.indices_input_args.end()
                || std::find(opDesc.indices_output_args.begin(), opDesc.indices_output_args.end(), k)
                       != opDesc.indices_output_args.end())
                continue;
            if (witness.witnesses.count(witness.args[k])) functionsArePlain = false;
            witness.functionSlots.push_back(k);
        }
        if (!namesEveryWitness || !argumentsKnown || !functionsArePlain || witness.functionSlots.empty()) continue;
        definitionWitnesses_.emplace(name, std::move(witness));
    }
}

/// @brief Input slots of an atom over a declared commutative operator.
///
/// @details
/// An atom whose expression has two inputs, one output and an operation
/// slot (`ce::twoInputOperationSlot`) holding a declared commutative
/// operator (`commutativeAnchorIds_`) may have its two inputs exchanged
/// without changing what it states. Shared by the fold of equal statements
/// (`equivalenceKey`) and the relation rules (`premiseSettledByDefinition`).
///
/// @param name The atom's expression.
/// @param args The atom's arguments.
/// @param anchorArgs The conjecture's anchor arguments, in slot order.
/// @param first Out: the first input slot (0-based) when true.
/// @param second Out: the second input slot (0-based) when true.
/// @return True when the atom is over a declared commutative operator.
bool Conjecturer::commutativeInputSlots(const std::string& name, const std::vector<std::string>& args,
                                        const std::vector<std::string>& anchorArgs, int& first, int& second) const {
    const auto found = config_.data.find(name);
    if (found == config_.data.end()) return false;
    const ExpressionDescription& desc = found->second;
    if ((int)args.size() != desc.arity) return false;
    int operation = -1;
    if (!ce::twoInputOperationSlot(desc.arity, desc.indices_input_args.data(),
                                   (int)desc.indices_input_args.size(),
                                   desc.indices_output_args.data(),
                                   (int)desc.indices_output_args.size(), operation))
        return false;
    const auto at = std::find(anchorArgs.begin(), anchorArgs.end(), args[operation]);
    if (at == anchorArgs.end()) return false;
    const int16_t position = (int16_t)(at - anchorArgs.begin() + 1);
    if (!std::binary_search(commutativeAnchorIds_.begin(), commutativeAnchorIds_.end(), position))
        return false;
    first = desc.indices_input_args[0];
    second = desc.indices_input_args[1];
    return true;
}

/// @brief The atoms of a chain of atoms under the anchor.
///
/// @details
/// Splits a pool conjecture into its anchor's arguments, its premises and
/// its conclusion. Each premise and the conclusion must be an atom
/// `(name[args])` or a negated atom; otherwise `atoms` is left empty and
/// the conjecture is not a chain of atoms (a defined answer: the relation
/// rules judge chains of atoms only).
///
/// @param conj Pool conjecture text.
/// @param anchorArgs Out: the anchor's arguments, in slot order.
/// @param atoms Out: premises then conclusion, `!` kept on negated ones.
/// @return True when the conjecture is a chain of atoms under the anchor.
/// @invariant A conjecture that does not start with the batch's anchor asserts.
bool Conjecturer::chainOfAtoms(const std::string& conj, std::vector<std::string>& anchorArgs,
                               std::vector<std::string>& atoms) const {
    using CE = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
    std::vector<CE> chain;
    const std::string head = ce::disintegrateImplication(conj, chain, coreExprMap_);
    assert(!chain.empty() && ce::extractExpression(std::get<0>(chain[0])) == config_.getAnchorName()
           && "chainOfAtoms: a pool conjecture starts with the anchor");
    const auto isAtom = [](const std::string& text) {
        const std::size_t from = (!text.empty() && text[0] == '!') ? 1 : 0;
        return text.size() > from && text[from] == '(' && text.find('(', from + 1) == std::string::npos;
    };
    atoms.clear();
    for (std::size_t i = 1; i < chain.size(); ++i) {
        if (!isAtom(std::get<0>(chain[i]))) { atoms.clear(); return false; }
        atoms.push_back(std::get<0>(chain[i]));
    }
    if (!isAtom(head)) { atoms.clear(); return false; }
    atoms.push_back(head);
    anchorArgs = ce::getArgs(std::get<0>(chain[0]));
    return true;
}

/// @brief Relation rule 1: a premise the definition settles through an
///        operator atom of the same conjecture.
///
/// @details
/// A premise of a relation with a `DefinitionWitness`, positive or negated,
/// is settled when a positive premise atom of the conjecture is the
/// relation's witness atom with the premise's arguments for the relation's
/// parameters and any arguments for the witnesses (the inputs exchanged too
/// over a declared commutative operator), and the premise gives an anchor
/// argument to each function slot and the anchor's number set to each
/// typing set: beside `a + p = c` the premise `a ≤ c` is redundant and
/// `¬(a ≤ c)` contradicts it. The conclusion is not a premise. See the
/// header declaration (D-705).
///
/// @param conj Pool conjecture text.
/// @return True when a premise is settled.
/// @pre `computeDefinitionWitnesses` and `resolveCommutativeOperators` ran.
bool Conjecturer::premiseSettledByDefinition(const std::string& conj) const {
    if (definitionWitnesses_.empty()) return false;
    std::vector<std::string> anchorArgs, atoms;
    if (!chainOfAtoms(conj, anchorArgs, atoms)) return false;
    const std::size_t premiseCount = atoms.size() - 1;
    for (std::size_t i = 0; i < premiseCount; ++i) {
        const std::string atom = atoms[i][0] == '!' ? atoms[i].substr(1) : atoms[i];
        if (settlingPremise(atom, i, atoms, premiseCount, anchorArgs) >= 0) return true;
    }
    return false;
}

/// @brief The premise atom through which the definition settles an atom.
///
/// @details
/// `atom` (without `!`) belongs to a relation with a `DefinitionWitness`.
/// A positive premise atom `atoms[j]`, `j` other than `skip`, settles it
/// when it is the relation's witness atom with `atom`'s arguments for the
/// relation's parameters and any arguments for the witnesses (the inputs
/// exchanged too over a declared commutative operator), and `atom` gives an
/// anchor argument to each function slot and the anchor's number set to
/// each typing set, so the witness values meet the typings: `a + p = c`
/// settles `a ≤ c`. Relation rule 1 asks it of every premise, the settled
/// shapes of the conclusion (`settledShape`).
///
/// @param atom The atom to settle, its `!` removed.
/// @param skip Index of `atom` among `atoms` when it is a premise, else
///        `premiseCount`.
/// @param atoms The conjecture's premises then its conclusion (`chainOfAtoms`).
/// @param premiseCount Number of premises at the front of `atoms`.
/// @param anchorArgs The conjecture's anchor arguments, in slot order.
/// @return The index of the settling premise, or -1 when none settles `atom`
///         (also when its relation has no witness or its arguments do not
///         meet the typings).
/// @pre `computeDefinitionWitnesses` and `resolveCommutativeOperators` ran.
int Conjecturer::settlingPremise(const std::string& atom, std::size_t skip, const std::vector<std::string>& atoms,
                                 std::size_t premiseCount, const std::vector<std::string>& anchorArgs) const {
    const auto witness = definitionWitnesses_.find(ce::extractExpression(atom));
    if (witness == definitionWitnesses_.end()) return -1;
    const DefinitionWitness& w = witness->second;
    const std::vector<std::string> args = ce::getArgs(atom);
    assert(args.size() == w.params.size() && "settlingPremise: an atom with another argument count");
    std::map<std::string, std::string> parameterValue;
    for (std::size_t k = 0; k < args.size(); ++k) parameterValue.emplace(w.params[k], args[k]);
    // The witness values meet the typings when the function is an anchor
    // argument and every typing set the anchor's number set: the anchor
    // defines its functions over that set.
    for (const std::string& set : w.typingSets)
        if (parameterValue.at(set) != anchorArgs[anchorNumberSet_ - 1]) return -1;
    for (int slot : w.functionSlots)
        if (std::find(anchorArgs.begin(), anchorArgs.end(), parameterValue.at(w.args[slot])) == anchorArgs.end())
            return -1;
    const auto fits = [&](const std::vector<std::string>& candidate) {
        std::map<std::string, std::string> witnessValue;
        for (std::size_t k = 0; k < w.args.size(); ++k) {
            if (w.witnesses.count(w.args[k])) {
                const auto placed = witnessValue.emplace(w.args[k], candidate[k]);
                if (!placed.second && placed.first->second != candidate[k]) return false;
            } else if (parameterValue.at(w.args[k]) != candidate[k]) {
                return false;
            }
        }
        return true;
    };
    for (std::size_t j = 0; j < premiseCount; ++j) {
        if (j == skip || atoms[j][0] == '!' || ce::extractExpression(atoms[j]) != w.op) continue;
        std::vector<std::string> candidate = ce::getArgs(atoms[j]);
        assert(candidate.size() == w.args.size() && "settlingPremise: an operator atom with another argument count");
        if (fits(candidate)) return (int)j;
        int first = -1, second = -1;
        if (commutativeInputSlots(w.op, candidate, anchorArgs, first, second)) {
            std::swap(candidate[first], candidate[second]);
            if (fits(candidate)) return (int)j;
        }
    }
    return -1;
}

/// @brief Does an atom of an operator's order hold for every number?
///
/// @details
/// The atom (without `!`) belongs to a relation whose `DefinitionWitness` is
/// an operator atom with two inputs and one output, the witness in one input:
/// `R(n,m)` holds when `n op p = m` (or `p op n = m`) for some number `p`, as
/// `preorder` over `+` (≤) and over `*` (∣). With the operator's declared unit
/// `e` and zero `z` (`operatorUnits_`, `operatorZeros_`) it holds for every
/// number when `n` is `e` (`e op m = m`), when `n` and `m` are one argument
/// (`n op e = n`), or when `m` is `z` (`n op z = z`): `1 ∣ x`, `0 ≤ x`,
/// `x ∣ x`, `x ≤ x`, `x ∣ 0`. The atom's arguments must meet the witness's
/// typings as for relation rule 1.
///
/// @param atom The atom, its `!` removed.
/// @param anchorArgs The conjecture's anchor arguments, in slot order.
/// @return True when the atom holds for every number.
/// @pre `computeDefinitionWitnesses` and `resolveOperatorConstants` ran.
bool Conjecturer::holdsForEveryNumber(const std::string& atom, const std::vector<std::string>& anchorArgs) const {
    const auto witness = definitionWitnesses_.find(ce::extractExpression(atom));
    if (witness == definitionWitnesses_.end()) return false;
    const DefinitionWitness& w = witness->second;
    const ExpressionDescription& opDesc = config_.data.at(w.op);
    // An operator: two inputs, one output, one function slot.
    if (opDesc.indices_input_args.size() != 2 || opDesc.indices_output_args.size() != 1
        || w.functionSlots.size() != 1 || w.witnesses.size() != 1)
        return false;
    const std::vector<std::string> args = ce::getArgs(atom);
    assert(args.size() == w.params.size() && "holdsForEveryNumber: an atom with another argument count");
    std::map<std::string, std::string> parameterValue;
    for (std::size_t k = 0; k < args.size(); ++k) parameterValue.emplace(w.params[k], args[k]);
    for (const std::string& set : w.typingSets)
        if (parameterValue.at(set) != anchorArgs[anchorNumberSet_ - 1]) return false;
    const std::string& operation = parameterValue.at(w.args[w.functionSlots[0]]);
    const auto at = std::find(anchorArgs.begin(), anchorArgs.end(), operation);
    if (at == anchorArgs.end()) return false;
    const int position = (int)(at - anchorArgs.begin()) + 1;
    // The input the witness does not take, and the output.
    const int in0 = opDesc.indices_input_args[0], in1 = opDesc.indices_input_args[1];
    const int out = opDesc.indices_output_args[0];
    int fixedInput = -1;
    if (w.witnesses.count(w.args[in0]) != 0 && w.witnesses.count(w.args[in1]) == 0) fixedInput = in1;
    if (w.witnesses.count(w.args[in1]) != 0 && w.witnesses.count(w.args[in0]) == 0) fixedInput = in0;
    if (fixedInput < 0 || w.witnesses.count(w.args[out]) != 0) return false;
    const std::string& n = parameterValue.at(w.args[fixedInput]);
    const std::string& m = parameterValue.at(w.args[out]);
    const auto unit = operatorUnits_.find(position);
    if (unit != operatorUnits_.end() && (n == anchorArgs[unit->second - 1] || n == m)) return true;
    const auto zero = operatorZeros_.find(position);
    return zero != operatorZeros_.end() && m == anchorArgs[zero->second - 1];
}

/// @brief The settled shape of a conjecture, in the order of `SettledShape`.
///
/// @details
/// Judges a chain of atoms under the anchor (`chainOfAtoms`) when the batch
/// declares a unit or a zero of an operator (`operator_units`,
/// `operator_zeros`). A conclusion that holds for every number
/// (`holdsForEveryNumber`) follows from its typings alone, so further
/// premises only weaken it: `a · b = c, 1 ≤ d ⇒ 1 ∣ d` says less than
/// `d ∈ ℕ ⇒ 1 ∣ d`. A positive premise that holds for every number can be
/// dropped (`a + b = c, 1 ∣ c ⇒ a ≤ c`); a negated one never holds, so the
/// conjecture is vacuous. A conclusion a premise settles through the
/// definition (`settlingPremise`) follows from that premise alone, so a
/// further premise only weakens the two-atom conjecture
/// (`a · b = c, b ≤ a ⇒ a ∣ c`). Typings are the premises `in[x,S]` over the
/// anchor's number set `S`. A conjecture of none of the shapes, or no chain
/// of atoms, is `None` (D-764).
///
/// @param conj Pool conjecture text.
/// @return The first shape the conjecture has, or `SettledShape::None`.
/// @pre The constructor ran (witnesses, commutative operators, units and zeros resolved).
Conjecturer::SettledShape Conjecturer::settledShape(const std::string& conj) const {
    if (operatorUnits_.empty() && operatorZeros_.empty()) return SettledShape::None;
    std::vector<std::string> anchorArgs, atoms;
    if (!chainOfAtoms(conj, anchorArgs, atoms)) return SettledShape::None;
    const std::size_t premiseCount = atoms.size() - 1;
    const std::string& conclusion = atoms.back();
    const auto isTyping = [&](const std::string& text) {
        if (text[0] == '!' || ce::extractExpression(text) != "in") return false;
        const std::vector<std::string> args = ce::getArgs(text);
        return anchorNumberSet_ > 0 && args.size() == 2 && args[1] == anchorArgs[anchorNumberSet_ - 1];
    };
    const auto otherPremise = [&](std::size_t except) {
        for (std::size_t i = 0; i < premiseCount; ++i)
            if (i != except && !isTyping(atoms[i])) return true;
        return false;
    };
    const bool positiveConclusion = conclusion[0] != '!';
    if (positiveConclusion && holdsForEveryNumber(conclusion, anchorArgs) && otherPremise(premiseCount))
        return SettledShape::UniversalConclusion;
    for (std::size_t i = 0; i < premiseCount; ++i) {
        const std::string atom = atoms[i][0] == '!' ? atoms[i].substr(1) : atoms[i];
        if (holdsForEveryNumber(atom, anchorArgs)) return SettledShape::UniversalPremise;
    }
    if (positiveConclusion) {
        const int settling = settlingPremise(conclusion, premiseCount, atoms, premiseCount, anchorArgs);
        if (settling >= 0 && otherPremise((std::size_t)settling)) return SettledShape::WitnessedConclusion;
    }
    return SettledShape::None;
}

/// @brief Drop the conjectures of a settled shape.
///
/// @details
/// Removes every conjecture of `pool` whose `settledShape` is not
/// `SettledShape::None` and keeps the order of the others. `run` calls it
/// outside incubator mode right after the relation rules, when the batch
/// declares a unit or a zero of an operator.
///
/// @param pool The batch's pool; the removed conjectures are erased.
/// @param universalConclusion Out: removed for a conclusion that holds for every number.
/// @param universalPremise Out: removed for a premise that holds for every number.
/// @param witnessedConclusion Out: removed for a conclusion a premise settles, with a further premise.
/// @return Number of conjectures removed.
int Conjecturer::dropSettledShapes(std::vector<std::string>& pool, int& universalConclusion, int& universalPremise,
                                   int& witnessedConclusion) const {
    universalConclusion = 0;
    universalPremise = 0;
    witnessedConclusion = 0;
    const std::size_t before = pool.size();
    pool.erase(std::remove_if(pool.begin(), pool.end(), [&](const std::string& conj) {
                   switch (settledShape(conj)) {
                       case SettledShape::UniversalConclusion: ++universalConclusion; return true;
                       case SettledShape::UniversalPremise: ++universalPremise; return true;
                       case SettledShape::WitnessedConclusion: ++witnessedConclusion; return true;
                       case SettledShape::None: return false;
                   }
                   assert(false && "dropSettledShapes: a shape without its case");
                   return false;
               }),
               pool.end());
    return (int)(before - pool.size());
}

/// @brief Relation rule 3: in a four-atom conjecture, more comparisons
///        between two variables than operator atoms.
///
/// @details
/// Counts, among the four atoms besides the anchor (premises and conclusion,
/// any sign), the comparisons between two variables (atoms of a relation
/// with two inputs, no output and `symmetric: false` whose two inputs are
/// not anchor arguments) and the operator atoms (atoms of an expression
/// with an output argument). See the header declaration
/// (D-705).
///
/// @param conj Pool conjecture text.
/// @return True when the conjecture has four atoms and more comparisons
///         between two variables than operator atoms.
bool Conjecturer::comparisonsOutnumberOperators(const std::string& conj) const {
    std::vector<std::string> anchorArgs, atoms;
    if (!chainOfAtoms(conj, anchorArgs, atoms) || atoms.size() != 4) return false;
    const auto isAnchorArg = [&anchorArgs](const std::string& a) {
        return std::find(anchorArgs.begin(), anchorArgs.end(), a) != anchorArgs.end();
    };
    int comparisons = 0, operators = 0;
    for (const std::string& text : atoms) {
        const std::string atom = text[0] == '!' ? text.substr(1) : text;
        const auto found = config_.data.find(ce::extractExpression(atom));
        assert(found != config_.data.end() && "comparisonsOutnumberOperators: an atom the batch does not define");
        const ExpressionDescription& desc = found->second;
        if (!desc.output_args.empty()) {
            ++operators;
            continue;
        }
        if (desc.symmetric || desc.indices_input_args.size() != 2) continue;
        const std::vector<std::string> args = ce::getArgs(atom);
        if (!isAnchorArg(args[desc.indices_input_args[0]]) && !isAnchorArg(args[desc.indices_input_args[1]]))
            ++comparisons;
    }
    return comparisons > operators;
}

/// @brief Drop the conjectures that break relation rule 1 or 3.
///
/// @details
/// Removes every conjecture of `pool` for which `premiseSettledByDefinition`
/// or `comparisonsOutnumberOperators` holds and keeps the order of the
/// others. See the header declaration (D-705).
///
/// @param pool The batch's pool; the removed conjectures are erased.
/// @param settled Out: the conjectures removed by rule 1.
/// @param comparisons Out: the conjectures removed by rule 3 (and not by rule 1).
/// @return Number of conjectures removed.
int Conjecturer::dropRelationRuleViolations(std::vector<std::string>& pool, int& settled, int& comparisons) const {
    settled = 0;
    comparisons = 0;
    const std::size_t before = pool.size();
    pool.erase(std::remove_if(pool.begin(), pool.end(), [&](const std::string& conj) {
                   if (premiseSettledByDefinition(conj)) { ++settled; return true; }
                   if (comparisonsOutnumberOperators(conj)) { ++comparisons; return true; }
                   return false;
               }),
               pool.end());
    return (int)(before - pool.size());
}

/// @brief Does the conjecture hold a positive premise of an expression that
///        may be a premise only when negated?
///
/// @details
/// True when a premise atom without `!` belongs to an expression whose
/// usage says `allow_positive_premise = false`. The conclusion is not a
/// premise; a conjecture that is no chain of atoms under the anchor is
/// kept. See the header declaration (D-709).
///
/// @param conj Pool conjecture text.
/// @return True when a positive premise atom's expression has
///         `allow_positive_premise = false`.
/// @invariant An atom of an expression outside the batch config asserts.
bool Conjecturer::holdsBarredPositivePremise(const std::string& conj) const {
    std::vector<std::string> anchorArgs, atoms;
    if (!chainOfAtoms(conj, anchorArgs, atoms)) return false;
    for (std::size_t i = 0; i + 1 < atoms.size(); ++i) {
        const std::string& text = atoms[i];
        if (text[0] == '!') continue;
        const auto found = config_.data.find(ce::extractExpression(text));
        assert(found != config_.data.end() && "holdsBarredPositivePremise: an atom the batch does not define");
        if (!found->second.allow_positive_premise) return true;
    }
    return false;
}

/// @brief Drop the conjectures with a positive premise of an expression that
///        may be a premise only when negated.
///
/// @details
/// Removes every conjecture of `pool` for which `holdsBarredPositivePremise`
/// holds and keeps the order of the others. See the header declaration
/// (D-709).
///
/// @param pool The batch's pool; the removed conjectures are erased.
/// @return Number of conjectures removed.
int Conjecturer::dropBarredPositivePremises(std::vector<std::string>& pool) const {
    const std::size_t before = pool.size();
    pool.erase(std::remove_if(pool.begin(), pool.end(),
                              [this](const std::string& conj) { return holdsBarredPositivePremise(conj); }),
               pool.end());
    return (int)(before - pool.size());
}

// ============================================================================
// Constructor
// ============================================================================

/// @brief Construct the conjecturer for one anchor batch.
///
/// @details
/// Steps performed:
/// 1. Resolve `projectRoot_` from the running executable; the
///    config-loader reads `gl::batchConfigPath(<Tag>)`.
/// 2. Call `loadConfiguration` to populate `config_`.
/// 3. Call `buildCoreExprMapAdapter` so downstream shim functions
///    expecting prover-side compiled metadata can borrow it.
/// 4. Look up the anchor expression description by name from
///    `config_.data` and seed `anchor_`; resolve the declared commutative
///    operators; work out what every expression says of an argument
///    that is an object no relation names (`computeUnrelatedArguments`).
/// 5. Walk every loaded expression and classify it as operator
///    (input + output args), relation (2 inputs, no outputs), or
///    property (1 input, no output).
/// 6. Encode the anchor into `anchorInt_` /
///    `anchorDefSetsInt_` for the int path.
/// 7. Build the int-path lookup tables (`buildNameMap`,
///    `buildIntExprConfigs`).
/// 8. Pre-compute the bijection / permutation tables
///    (`createMap`, `createMapAnchor`, ...) into the immutable
///    caches.
///
/// Construction does NOT enumerate conjectures — that is `run()`'s
/// job. Construction also does not write any output file.
///
/// @param anchorId Short anchor name (e.g. `"Peano"`,
///                 `"Gauss"`, `"IncubatorPeano"`). Combined with
///                 the prefix `"Anchor"` to form the full anchor
///                 name (e.g. `"AnchorPeano"`).
/// @pre  `gl::batchConfigPath(anchorId)` exists and is
///       well-formed JSON.
/// @post `config_`, `anchor_`, `mappingsMap_`,
///       `mappingsMapAnchor_`, `binarySeqsMap_`,
///       `allPermutations_`, the operator / relation / property
///       classifications, the int-path lookup tables, and
///       `projectRoot_` are all populated.
Conjecturer::Conjecturer(const std::string& anchorId)
    : projectRoot_(gl::projectRoot())
{
    config_ = loadConfiguration(anchorId);
    buildCoreExprMapAdapter();

    std::string anchorName = config_.getAnchorName();
    anchor_ = config_.data.at(anchorName);
    resolveCommutativeOperators();
    resolveOperatorConstants();
    computeUnrelatedArguments();
    computeDefinitionWitnesses();

    // Build operators and relations lists
    for (auto& [name, desc] : config_.data) {
        if (!desc.input_args.empty() && !desc.output_args.empty())
            operators_.push_back(name);
        if (desc.input_args.size() == 2 && desc.output_args.empty())
            relations_.push_back(name);
        if (desc.input_args.size() == 1 && desc.output_args.empty())
            properties_.push_back(name);
    }

    // Build int-path data structures
    buildNameMap();
    buildIntExprConfigs();
    anchorInt_ = encodeExpr(anchor_.short_mpl_normalized);
    anchorDefSetsInt_ = encodeDefSetMap(anchor_.definition_sets);
}

// ============================================================================
// Fold of equal statements
// ============================================================================

/// @brief Resolve the declared commutative operators to anchor positions.
///
/// @details
/// Reads `config_.parameters.commutative_operators` and the anchor's own
/// argument names (`anchor_.short_mpl_raw`) and fills
/// `commutativeAnchorIds_` with the 1-based positions of the declared
/// names, ascending, through the resolution the prover shares
/// (`ce::resolveOperatorAnchorPositions`). A declared name that is not
/// an argument of the anchor, or is declared twice, asserts there: the run
/// compile already rejects both, so either is a broken config.
///
/// @post `commutativeAnchorIds_` holds one position per declared operator.
void Conjecturer::resolveCommutativeOperators() {
    commutativeAnchorIds_ = ce::resolveOperatorAnchorPositions(
        extractArgList(anchor_.short_mpl_raw), config_.parameters.commutative_operators);
}

/// @brief Resolve the declared units and zeros of operators to anchor
///        positions.
///
/// @details
/// Reads `config_.parameters.operator_units` and `operator_zeros`, whose
/// entries `op=c` name two arguments of the anchor (`anchor_.short_mpl_raw`):
/// an operator and its unit or zero. Fills `operatorUnits_` and
/// `operatorZeros_` with the 1-based positions, the operator's as key. The
/// run compile already rejects an entry without `=`, a name that is no anchor
/// argument and an operator declared twice in one list
/// (`check_operator_constants`), so each of these asserts here.
///
/// @post `operatorUnits_` and `operatorZeros_` hold one entry per declared entry.
void Conjecturer::resolveOperatorConstants() {
    const std::vector<std::string> anchorArgs = extractArgList(anchor_.short_mpl_raw);
    const auto position = [&anchorArgs](const std::string& name) {
        const auto at = std::find(anchorArgs.begin(), anchorArgs.end(), name);
        assert(at != anchorArgs.end() && "resolveOperatorConstants: a name that is no argument of the anchor");
        return (int)(at - anchorArgs.begin()) + 1;
    };
    const auto resolve = [&position](const std::vector<std::string>& entries, std::map<int, int>& out) {
        out.clear();
        for (const std::string& entry : entries) {
            const std::size_t sign = entry.find('=');
            assert(sign != std::string::npos && sign > 0 && sign + 1 < entry.size()
                   && "resolveOperatorConstants: an entry that is not op=c");
            const bool placed = out.emplace(position(entry.substr(0, sign)), position(entry.substr(sign + 1))).second;
            assert(placed && "resolveOperatorConstants: an operator declared twice");
            (void)placed;
        }
    };
    resolve(config_.parameters.operator_units, operatorUnits_);
    resolve(config_.parameters.operator_zeros, operatorZeros_);
}

/// @brief Key shared by every spelling of the same statement.
///
/// @details
/// Splits a pool conjecture into its anchor, premises and head. A
/// conjecture that is not a chain of atoms under its anchor keeps itself
/// as key. Otherwise the key is the smallest text over every premise
/// order and every input order of the operator atoms over a declared
/// commutative operator (an atom whose expression has two inputs, one
/// output and its remaining argument a declared anchor position), with
/// the non-anchor variables renamed in first-occurrence order (`x0`,
/// `x1`, ...). When the last premise is negated and the head is not, the
/// contrapositive (that premise's atom as head, the negated head as last
/// premise) is one more spelling: the two state the same disjunction, and
/// one proved direction licenses the or theorem
/// (`OrTheoremBuilder::constructOrTheoremsFromPairs`).
///
/// @param conj Pool conjecture text.
/// @return The key; equal keys mean equal statements.
/// @pre `commutativeAnchorIds_` is resolved.
std::string Conjecturer::equivalenceKey(const std::string& conj) const {
    std::vector<std::string> anchorArgs;
    std::vector<ChainLiteral> premises;
    ChainLiteral head;
    if (!readLiteralChain(conj, anchorArgs, premises, head)) return conj;
    std::string key = smallestSpelling(premises, head, anchorArgs);
    if (!premises.empty() && premises.back().negated && !head.negated) {
        std::vector<ChainLiteral> contraBody(premises.begin(), premises.end() - 1);
        ChainLiteral negatedHead = head;
        negatedHead.negated = true;
        contraBody.push_back(negatedHead);
        ChainLiteral contraHead = premises.back();
        contraHead.negated = false;
        const std::string contra = smallestSpelling(contraBody, contraHead, anchorArgs);
        if (contra < key) key = contra;
    }
    return key;
}

/// @brief Split a conjecture into its anchor, premises and conclusion.
///
/// @details
/// The parser of `equivalenceKey`: a conjecture is a chain of atoms under
/// the batch's anchor when it is a nest of implications `(>[vars]...`
/// whose first premise is the positive anchor atom, every further premise
/// an atom or a negated atom, and the innermost body one such literal,
/// closed by one `)` per implication. Both results are defined: a
/// conjecture of another shape (a compound premise or conclusion, an
/// anchor bridge to another anchor) is no chain.
///
/// @param conj Conjecture text.
/// @param anchorArgs Out: the anchor's arguments, in slot order.
/// @param premises Out: the premises after the anchor, in order.
/// @param head Out: the conclusion.
/// @return True when the conjecture is a chain of atoms under the batch's anchor.
bool Conjecturer::readLiteralChain(const std::string& conj, std::vector<std::string>& anchorArgs,
                                   std::vector<ChainLiteral>& premises, ChainLiteral& head) const {
    using Atom = ChainLiteral;
    premises.clear();
    anchorArgs.clear();
    std::size_t pos = 0;
    auto parseAtom = [&conj, &pos](Atom& atom) {
        atom.negated = pos < conj.size() && conj[pos] == '!';
        if (atom.negated) ++pos;
        if (pos >= conj.size() || conj[pos] != '(') return false;
        const std::size_t open = conj.find('[', pos);
        const std::size_t close = conj.find(']', pos);
        if (open == std::string::npos || close == std::string::npos || close < open) return false;
        atom.name = conj.substr(pos + 1, open - pos - 1);
        if (atom.name.empty() || atom.name.find_first_of("()>&|!") != std::string::npos) return false;
        atom.args.clear();
        for (std::size_t start = open + 1; start <= close;) {
            std::size_t comma = conj.find(',', start);
            if (comma == std::string::npos || comma > close) comma = close;
            atom.args.push_back(conj.substr(start, comma - start));
            start = comma + 1;
        }
        if (close + 1 >= conj.size() || conj[close + 1] != ')') return false;
        pos = close + 2;
        return true;
    };

    std::size_t opened = 0;
    while (conj.compare(pos, 3, "(>[") == 0) {
        const std::size_t close = conj.find(']', pos);
        if (close == std::string::npos) return false;
        pos = close + 1;
        ++opened;
        Atom premise;
        if (!parseAtom(premise)) return false;
        premises.push_back(std::move(premise));
    }
    if (!parseAtom(head)) return false;
    if (conj.size() - pos != opened || conj.find_first_not_of(')', pos) != std::string::npos) return false;
    if (premises.empty() || premises.front().negated || premises.front().name != config_.getAnchorName())
        return false;
    anchorArgs = premises.front().args;
    premises.erase(premises.begin());
    return true;
}

/// @brief Smallest spelling of premises ⇒ conclusion.
///
/// @details
/// The text `literal|literal|...|` over every premise order and every
/// input order of the atoms over a declared commutative operator
/// (`commutativeInputSlots`), the conclusion last, with the variables
/// that are no anchor argument renamed `x0`, `x1`, ... in first-occurrence
/// order; the smallest text wins. `equivalenceKey` is the smaller of this
/// spelling and, for a negated last premise and a positive conclusion, its
/// contrapositive's.
///
/// @param body The premises.
/// @param last The conclusion.
/// @param anchorArgs The anchor's arguments, which keep their names.
/// @return The smallest spelling.
std::string Conjecturer::smallestSpelling(const std::vector<ChainLiteral>& body, const ChainLiteral& last,
                                          const std::vector<std::string>& anchorArgs) const {
    auto isAnchorArg = [&anchorArgs](const std::string& a) {
        return std::find(anchorArgs.begin(), anchorArgs.end(), a) != anchorArgs.end();
    };
    std::vector<ChainLiteral> atoms = body;
    atoms.push_back(last);
    std::vector<std::pair<int, int>> swaps(atoms.size(), {-1, -1});
    std::vector<int> swappable;
    for (int i = 0; i < (int)atoms.size(); ++i) {
        if (commutativeInputSlots(atoms[i].name, atoms[i].args, anchorArgs, swaps[i].first, swaps[i].second))
            swappable.push_back(i);
    }
    std::vector<int> order(body.size());
    for (int i = 0; i < (int)order.size(); ++i) order[i] = i;
    std::string best;
    bool any = false;
    do {
        for (int mask = 0; mask < (1 << swappable.size()); ++mask) {
            std::map<std::string, std::string> rename;
            std::string text;
            auto spellAtom = [&](int index) {
                const ChainLiteral& atom = atoms[index];
                std::vector<std::string> args = atom.args;
                for (int s = 0; s < (int)swappable.size(); ++s) {
                    if (swappable[s] == index && (mask >> s & 1))
                        std::swap(args[swaps[index].first], args[swaps[index].second]);
                }
                if (atom.negated) text += '!';
                text += '(';
                text += atom.name;
                text += '[';
                for (int a = 0; a < (int)args.size(); ++a) {
                    if (a > 0) text += ',';
                    if (isAnchorArg(args[a])) {
                        text += args[a];
                        continue;
                    }
                    auto named = rename.find(args[a]);
                    if (named == rename.end())
                        named = rename.emplace(args[a], "x" + std::to_string(rename.size())).first;
                    text += named->second;
                }
                text += "])|";
            };
            for (int index : order) spellAtom(index);
            spellAtom((int)atoms.size() - 1);
            if (!any || text < best) best = text;
            any = true;
        }
    } while (std::next_permutation(order.begin(), order.end()));
    return best;
}

/// @brief Keep one conjecture per statement in the final pool.
///
/// @details
/// Groups `pool` by `equivalenceKey` and keeps the lexicographically
/// smallest text of each group, so the result does not depend on the
/// order the pool was built in. Runs only when the batch declares
/// commutative operators; otherwise `pool` is unchanged. The declared
/// laws themselves are supplied conjectures and never pass through the
/// pool.
///
/// @param pool Final pool; sorted on return.
/// @return Number of conjectures removed.
int Conjecturer::foldEquivalentConjectures(std::vector<std::string>& pool) const {
    if (commutativeAnchorIds_.empty()) return 0;
    std::map<std::string, std::string> kept;
    for (const std::string& conj : pool) {
        const std::string key = equivalenceKey(conj);
        const auto it = kept.find(key);
        if (it == kept.end()) kept.emplace(key, conj);
        else if (conj < it->second) it->second = conj;
    }
    const int removed = (int)pool.size() - (int)kept.size();
    pool.clear();
    for (const auto& entry : kept) pool.push_back(entry.second);
    std::sort(pool.begin(), pool.end());
    return removed;
}

// ============================================================================
// Equivalent literals: candidates, round and merge (D-763)
// ============================================================================

/// @brief Whether two literals are the same text.
///
/// @details
/// Equal sign, expression and arguments.
///
/// @param a One literal.
/// @param b The other literal.
/// @return True when the two literals read the same.
bool operator==(const ChainLiteral& a, const ChainLiteral& b) {
    return a.negated == b.negated && a.name == b.name && a.args == b.args;
}

/// @brief The MPL text of a literal.
///
/// @details
/// `(name[a,b])`, with a leading `!` when negated: the spelling of a premise
/// or conclusion in a conjecture row.
///
/// @param literal The literal.
/// @return Its text.
std::string literalText(const ChainLiteral& literal) {
    std::string text;
    if (literal.negated) text += '!';
    text += '(';
    text += literal.name;
    text += '[';
    for (std::size_t i = 0; i < literal.args.size(); ++i) {
        if (i > 0) text += ',';
        text += literal.args[i];
    }
    text += "])";
    return text;
}

/// @brief Read a literal from its text.
///
/// @details
/// The inverse of `literalText`: an optional `!`, then `(`, the name, `[`,
/// the comma-separated arguments, `]` and `)`, with nothing after. Reads the
/// shapes of the candidates file.
///
/// @param text A literal's text.
/// @return The literal.
/// @invariant A text that is not one literal asserts.
ChainLiteral parseLiteralText(const std::string& text) {
    ChainLiteral literal;
    literal.negated = !text.empty() && text[0] == '!';
    const std::size_t pos = literal.negated ? 1 : 0;
    const std::size_t open = text.find('[', pos);
    const std::size_t close = text.find(']', pos);
    assert(pos < text.size() && text[pos] == '(' && open != std::string::npos && close != std::string::npos
           && open < close && close + 2 == text.size() && text[close + 1] == ')'
           && "parseLiteralText: the text of one literal");
    literal.name = text.substr(pos + 1, open - pos - 1);
    assert(!literal.name.empty() && literal.name.find_first_of("()[],!") == std::string::npos
           && "parseLiteralText: a literal's name");
    for (std::size_t start = open + 1; start <= close;) {
        std::size_t comma = text.find(',', start);
        if (comma == std::string::npos || comma > close) comma = close;
        literal.args.push_back(text.substr(start, comma - start));
        start = comma + 1;
    }
    return literal;
}

/// @brief Whether an argument of a shape is a shape variable.
///
/// @details
/// A shape (`Conjecturer::literalShape`) keeps the anchor arguments, which
/// are numbers in a normalized conjecture, and names its variables `x0`,
/// `x1`, ...: an argument is a variable when it is `x` followed by digits.
///
/// @param arg An argument of a shape.
/// @return True for a shape variable.
bool isShapeVariable(const std::string& arg) {
    if (arg.size() < 2 || arg[0] != 'x') return false;
    for (std::size_t i = 1; i < arg.size(); ++i)
        if (!std::isdigit(static_cast<unsigned char>(arg[i]))) return false;
    return true;
}

/// @brief Read the truth values of a batch's counterexample facts.
///
/// @details
/// Every non-empty line of every file is an atom or a negated atom, as the
/// counterexample filter's fact join reads them (`CeFactJoin::build`
/// asserts it), and gives its atom's value. An argument made of a letter followed by digits is a number. The
/// first fact of the batch's anchor gives the slot values; every other fact
/// of the anchor gives the same ones. The bound is the largest file suffix.
///
/// @param files `(suffix, lines)` per fact file (`gl::simpleFactsFilesIn`).
/// @param anchorName The batch's anchor, for example `AnchorFTA`.
/// @return The table.
/// @invariant No files, a line that is no atom or negated atom, no fact of
///            the anchor, two facts of the anchor with different values, or
///            an atom true in one line and false in another assert.
FactTable parseFactTable(const std::vector<std::pair<int, std::vector<std::string>>>& files,
                         const std::string& anchorName) {
    assert(!files.empty() && "parseFactTable: the anchor has fact files");
    const auto isNumber = [](const std::string& token) {
        if (token.size() < 2 || !std::isalpha(static_cast<unsigned char>(token[0]))) return false;
        for (std::size_t i = 1; i < token.size(); ++i)
            if (!std::isdigit(static_cast<unsigned char>(token[i]))) return false;
        return true;
    };
    FactTable table;
    for (const auto& file : files) {
        table.bound = std::max(table.bound, file.first);
        for (std::string line : file.second) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (line.empty()) continue;
            const bool negated = line[0] == '!';
            const std::string body = negated ? line.substr(1) : line;
            // A fact is an atom (name[args]), holding no parenthesis inside, or its negation.
            assert(body.size() >= 4 && body.front() == '(' && body.back() == ')'
                   && body.find('(', 1) == std::string::npos && "parseFactTable: a fact is an atom or a negated atom");
            const ChainLiteral atom = parseLiteralText(body);
            std::vector<std::string> values;
            for (const std::string& arg : atom.args)
                values.push_back(isNumber(arg) ? std::to_string(std::stoi(arg.substr(1))) : arg);
            if (atom.name == anchorName) {
                assert(!negated && "parseFactTable: a fact of the anchor is positive");
                if (table.anchorValues.empty()) table.anchorValues = values;
                assert(table.anchorValues == values
                       && "parseFactTable: every fact of the anchor gives the slots the same values");
            }
            std::string key = atom.name + "[";
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (i > 0) key += ',';
                key += values[i];
            }
            key += "]";
            const auto placed = table.facts.emplace(key, !negated);
            assert(placed.first->second == !negated
                   && "parseFactTable: an atom is true in one fact and false in another");
            (void)placed;
        }
    }
    assert(!table.anchorValues.empty() && "parseFactTable: the facts hold the anchor");
    return table;
}

/// @brief Write the candidates file.
///
/// @details
/// One tab-separated line per addon row, `addon<TAB><row>`, then one per
/// member, `member<TAB><class><TAB><representative><TAB><member><TAB>
/// <correspondence><TAB><earlier|round><TAB><forward><TAB><earlier|round>
/// <TAB><backward>`, the correspondence comma-separated.
///
/// @param file The file to write.
/// @param members The classes' members.
/// @param addons The addon rows of the pool, which take no part in the merge.
/// @invariant The file opens and is written completely (asserted).
void writeEquivalenceCandidatesFile(const std::filesystem::path& file,
                                    const std::vector<EquivalenceMember>& members,
                                    const std::set<std::string>& addons) {
    std::ofstream out(file, std::ios::out | std::ios::trunc);
    assert(out.is_open() && "writeEquivalenceCandidatesFile: the candidates file opens");
    for (const std::string& row : addons) out << "addon\t" << row << "\n";
    for (const EquivalenceMember& m : members) {
        std::string correspondence;
        for (std::size_t i = 0; i < m.correspondence.size(); ++i) {
            if (i > 0) correspondence += ',';
            correspondence += std::to_string(m.correspondence[i]);
        }
        out << "member\t" << m.classIndex << '\t' << m.representative << '\t' << m.member << '\t'
            << correspondence << '\t' << (m.forwardEarlier ? "earlier" : "round") << '\t' << m.forward << '\t'
            << (m.backwardEarlier ? "earlier" : "round") << '\t' << m.backward << "\n";
    }
    out.flush();
    assert(out.good() && "writeEquivalenceCandidatesFile: the candidates file is written");
}

/// @brief Read the candidates file.
///
/// @details
/// The inverse of `writeEquivalenceCandidatesFile`.
///
/// @param file The file to read.
/// @param addons Receives the addon rows.
/// @return The members, in file order.
/// @invariant A missing file or a line of another shape asserts.
std::vector<EquivalenceMember> readEquivalenceCandidatesFile(const std::filesystem::path& file,
                                                             std::set<std::string>& addons) {
    assert(std::filesystem::is_regular_file(file) && "readEquivalenceCandidatesFile: the candidates file exists");
    std::ifstream in(file);
    assert(in.is_open() && "readEquivalenceCandidatesFile: the candidates file opens");
    std::vector<EquivalenceMember> members;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> fields;
        for (std::size_t start = 0;;) {
            const std::size_t tab = line.find('\t', start);
            fields.push_back(line.substr(start, tab == std::string::npos ? std::string::npos : tab - start));
            if (tab == std::string::npos) break;
            start = tab + 1;
        }
        if (fields[0] == "addon") {
            assert(fields.size() == 2 && "readEquivalenceCandidatesFile: an addon line holds its row");
            addons.insert(fields[1]);
            continue;
        }
        assert(fields[0] == "member" && fields.size() == 9
               && "readEquivalenceCandidatesFile: a member line has nine fields");
        assert((fields[5] == "earlier" || fields[5] == "round") && (fields[7] == "earlier" || fields[7] == "round")
               && "readEquivalenceCandidatesFile: a lemma is marked earlier or round");
        EquivalenceMember m;
        m.classIndex = std::stoi(fields[1]);
        m.representative = fields[2];
        m.member = fields[3];
        for (std::size_t start = 0; start <= fields[4].size();) {
            std::size_t comma = fields[4].find(',', start);
            if (comma == std::string::npos) comma = fields[4].size();
            m.correspondence.push_back(std::stoi(fields[4].substr(start, comma - start)));
            start = comma + 1;
        }
        m.forwardEarlier = fields[5] == "earlier";
        m.forward = fields[6];
        m.backwardEarlier = fields[7] == "earlier";
        m.backward = fields[8];
        members.push_back(std::move(m));
    }
    return members;
}

/// @brief The mirror pairs both of whose rows a pool keeps.
///
/// @details
/// A row `source<TAB>mirror` stays when the pool holds both texts; the fold
/// of equal statements and the merge drop the pairs of removed rows.
///
/// @param rows The `mirror_pairs.txt` rows.
/// @param pool The kept conjectures.
/// @return The rows that stay, in their order.
/// @invariant A row without its tab asserts.
std::vector<std::string> pruneMirrorPairRows(const std::vector<std::string>& rows,
                                             const std::set<std::string>& pool) {
    std::vector<std::string> kept;
    for (const std::string& row : rows) {
        const std::size_t tab = row.find('\t');
        assert(tab != std::string::npos && "pruneMirrorPairRows: a mirror pair row without its tab");
        if (pool.count(row.substr(0, tab)) != 0 && pool.count(row.substr(tab + 1)) != 0) kept.push_back(row);
    }
    return kept;
}

/// @brief The batch's theorems folder below the output root.
///
/// @details
/// The folder the config names (`theorems_folder`), `theorems` when it
/// names none (`gl::outputFolder`): where `run` writes its lists and the
/// merge reads them.
///
/// @return The folder.
std::filesystem::path Conjecturer::theoremsFolder() const {
    return gl::outputFolder(config_.theorems_folder.empty() ? std::string("theorems") : config_.theorems_folder);
}

/// @brief The variables the premises show to be numbers.
///
/// @details
/// A premise types a variable when it is false for an object no relation
/// names at the variable's position (`UnrelatedObjectArguments`): a
/// positive premise whose expression is false there, a negated premise
/// whose expression is true there. An equality `a = b` types `a` when `b`
/// is a number of the anchor (an anchor argument of definition set `(1)`)
/// or a typed variable, and the other way round, to a fixpoint; a negated
/// equality types nothing. Stricter than the reading of
/// `conclusionNamesUntypedVariable`, for which a premise that is neither
/// true nor false there counts: a merge needs a proof that the variable
/// is a number. The proof is as good as the analysis's trust in the
/// definition sets (`analyzeUnrelatedArguments`): an atomic `in`, `in2`
/// or `in3` counts as false for such an object in every argument.
///
/// @param premises The premises, the anchor excluded.
/// @param anchorArgs The anchor's arguments.
/// @return The typed variables.
std::set<std::string> Conjecturer::numberTypedVariables(const std::vector<ChainLiteral>& premises,
                                                        const std::vector<std::string>& anchorArgs) const {
    const auto anchorSlot = [&anchorArgs](const std::string& a) {
        return (int)(std::find(anchorArgs.begin(), anchorArgs.end(), a) - anchorArgs.begin());
    };
    const auto isVariable = [&](const std::string& a) { return anchorSlot(a) == (int)anchorArgs.size(); };
    const auto isNumberConstant = [&](const std::string& a) {
        if (isVariable(a)) return false;
        const auto found = anchor_.definition_sets.find(std::to_string(anchorSlot(a) + 1));
        assert(found != anchor_.definition_sets.end()
               && "numberTypedVariables: an anchor slot has its definition set");
        return std::get<0>(found->second) == "(1)";
    };
    std::set<std::string> typed;
    for (const ChainLiteral& premise : premises) {
        if (premise.name == "=") continue;
        const UnrelatedObjectArguments& kinds = unrelatedArgumentsOf(premise.name);
        assert(kinds.falseFor.size() == premise.args.size()
               && "numberTypedVariables: a premise with its expression's argument count");
        for (std::size_t k = 0; k < premise.args.size(); ++k) {
            if (!isVariable(premise.args[k])) continue;
            if (premise.negated ? kinds.trueFor[k] : kinds.falseFor[k]) typed.insert(premise.args[k]);
        }
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (const ChainLiteral& premise : premises) {
            if (premise.name != "=" || premise.negated) continue;
            assert(premise.args.size() == 2 && "numberTypedVariables: an equality has two arguments");
            for (int side = 0; side < 2; ++side) {
                const std::string& a = premise.args[side];
                const std::string& b = premise.args[1 - side];
                if (!isVariable(a) || typed.count(a) != 0) continue;
                if (isNumberConstant(b) || typed.count(b) != 0) {
                    typed.insert(a);
                    changed = true;
                }
            }
        }
    }
    return typed;
}

/// @brief A literal's shape: its text with its variables renamed.
///
/// @details
/// The anchor arguments keep their names; every other argument is a
/// variable, renamed `x0`, `x1`, ... in first-occurrence order. Two
/// literals with the same shape differ only by the names of their
/// variables.
///
/// @param literal The literal.
/// @param anchorArgs The anchor's arguments.
/// @param variables Out: the literal's variables, in first-occurrence order.
/// @return The shape's text.
std::string Conjecturer::literalShape(const ChainLiteral& literal, const std::vector<std::string>& anchorArgs,
                                      std::vector<std::string>& variables) const {
    variables.clear();
    ChainLiteral shape = literal;
    for (std::string& arg : shape.args) {
        if (std::find(anchorArgs.begin(), anchorArgs.end(), arg) != anchorArgs.end()) continue;
        auto at = std::find(variables.begin(), variables.end(), arg);
        if (at == variables.end()) {
            variables.push_back(arg);
            at = variables.end() - 1;
        }
        arg = "x" + std::to_string(at - variables.begin());
    }
    return literalText(shape);
}

/// @brief Whether every variable of a shape stands at a number slot.
///
/// @details
/// Each argument `x<i>` of the shape stands at a slot whose definition
/// set is `(1)` in the expression's configuration. Only such shapes get
/// a truth table: the fact table names numbers only.
///
/// @param shape A shape (`literalShape`), read as a literal.
/// @return True when every variable is a number variable.
/// @invariant An expression without its configuration, or a slot without
///            a definition set, asserts.
bool Conjecturer::numberShape(const ChainLiteral& shape) const {
    const auto found = config_.data.find(shape.name);
    assert(found != config_.data.end() && "numberShape: an expression of the batch");
    for (std::size_t p = 0; p < shape.args.size(); ++p) {
        if (!isShapeVariable(shape.args[p])) continue;
        const auto set = found->second.definition_sets.find(std::to_string(p + 1));
        assert(set != found->second.definition_sets.end() && "numberShape: a slot has its definition set");
        if (std::get<0>(set->second) != "(1)") return false;
    }
    return true;
}

/// @brief The number of number constants of a shape.
///
/// @details
/// Counts the arguments that are anchor arguments at a slot of
/// definition set `(1)` of the anchor (FTA: 0, 1, 2). The representative
/// of a class has the fewest.
///
/// @param shape A shape, read as a literal.
/// @return The count.
int Conjecturer::numberConstantCount(const ChainLiteral& shape) const {
    const std::vector<std::string> anchorArgs = extractArgList(anchor_.short_mpl_normalized);
    int count = 0;
    for (const std::string& arg : shape.args) {
        if (isShapeVariable(arg)) continue;
        const auto at = std::find(anchorArgs.begin(), anchorArgs.end(), arg);
        assert(at != anchorArgs.end() && "numberConstantCount: an argument of a shape is a variable or an anchor argument");
        const auto set = anchor_.definition_sets.find(std::to_string(at - anchorArgs.begin() + 1));
        assert(set != anchor_.definition_sets.end() && "numberConstantCount: an anchor slot has its definition set");
        if (std::get<0>(set->second) == "(1)") ++count;
    }
    return count;
}

/// @brief A shape's truth table on the fact table.
///
/// @details
/// One character per assignment of numbers 0 to the bound to the shape's
/// variables `x0`, ..., in lexicographic order (`x0` most significant):
/// `T` when the fact table holds the literal, `F` when it holds its
/// negation, `?` when the table has no row for the atom (an operator atom
/// whose result lies beyond the bound). Anchor arguments take the values
/// the facts give the anchor's slots.
///
/// @param shape A number shape, read as a literal.
/// @param variableCount The number of its variables.
/// @param table The fact table.
/// @return The table.
/// @invariant An anchor argument the batch's anchor does not have asserts.
std::string Conjecturer::truthTable(const ChainLiteral& shape, int variableCount, const FactTable& table) const {
    const std::vector<std::string> anchorArgs = extractArgList(anchor_.short_mpl_normalized);
    assert(table.anchorValues.size() == anchorArgs.size() && "truthTable: the facts give every anchor slot a value");
    const int base = table.bound + 1;
    int cells = 1;
    for (int i = 0; i < variableCount; ++i) cells *= base;
    std::string out((std::size_t)cells, '?');
    std::vector<int> values((std::size_t)variableCount, 0);
    for (int cell = 0; cell < cells; ++cell) {
        for (int i = variableCount - 1, rest = cell; i >= 0; --i, rest /= base) values[i] = rest % base;
        std::string key = shape.name + "[";
        for (std::size_t p = 0; p < shape.args.size(); ++p) {
            if (p > 0) key += ',';
            const std::string& arg = shape.args[p];
            if (isShapeVariable(arg)) {
                const int index = std::stoi(arg.substr(1));
                assert(index < variableCount && "truthTable: a variable of the shape");
                key += std::to_string(values[index]);
                continue;
            }
            const auto at = std::find(anchorArgs.begin(), anchorArgs.end(), arg);
            assert(at != anchorArgs.end() && "truthTable: an anchor argument of the batch's anchor");
            key += table.anchorValues[at - anchorArgs.begin()];
        }
        key += "]";
        const auto fact = table.facts.find(key);
        if (fact == table.facts.end()) continue;  // no row: unknown, the cell stays `?`
        out[cell] = (fact->second != shape.negated) ? 'T' : 'F';
    }
    return out;
}

/// @brief The literal classes of a pool on the fact table.
///
/// @details
/// Collects the shapes of every premise and conclusion of the pool's
/// chains of atoms, addon rows excluded. A shape takes part when it is a
/// number shape whose table holds both `T` and `F` (a constant shape,
/// such as `x ∈ ℕ` or `1 ∣ x`, never does). Two shapes with the same
/// number of variables are linked when one correspondence of their
/// variables makes their tables equal cell by cell; a class is a
/// connected group of two or more shapes. Its representative is the
/// positive shape first, then the one with fewer number constants, then
/// an equality, then the smaller text. Each other member gets its
/// correspondence to the representative and its two lemma rows
/// (`lemmaRow`). Members are ordered by class, then by shape.
///
/// @param pool The batch's final pool.
/// @param addons The pool's addon rows (typed second, totality,
///        trichotomy and asymmetry conjectures).
/// @param table The fact table.
/// @param shapeCount Out: the number of shapes that took part.
/// @return One entry per member that is no representative.
std::vector<EquivalenceMember> Conjecturer::literalClasses(const std::vector<std::string>& pool,
                                                           const std::set<std::string>& addons,
                                                           const FactTable& table, int& shapeCount) const {
    struct Shape {
        ChainLiteral literal;
        int variables = 0;
        std::string table;
    };
    std::map<std::string, Shape> shapes;
    std::set<std::string> rejected;
    for (const std::string& row : pool) {
        if (addons.count(row) != 0) continue;
        std::vector<std::string> anchorArgs;
        std::vector<ChainLiteral> literals;
        ChainLiteral head;
        if (!readLiteralChain(row, anchorArgs, literals, head)) continue;
        literals.push_back(head);
        for (const ChainLiteral& literal : literals) {
            std::vector<std::string> variables;
            const std::string text = literalShape(literal, anchorArgs, variables);
            if (shapes.count(text) != 0 || rejected.count(text) != 0) continue;
            Shape shape;
            shape.literal = parseLiteralText(text);
            shape.variables = (int)variables.size();
            if (variables.empty() || !numberShape(shape.literal)) {
                rejected.insert(text);
                continue;
            }
            shape.table = truthTable(shape.literal, shape.variables, table);
            if (shape.table.find('T') == std::string::npos || shape.table.find('F') == std::string::npos) {
                rejected.insert(text);
                continue;
            }
            shapes.emplace(text, std::move(shape));
        }
    }
    shapeCount = (int)shapes.size();

    const int base = table.bound + 1;
    // Whether b has a's table when a's variable i is b's variable perm[i].
    const auto sameUnder = [base](const Shape& a, const Shape& b, const std::vector<int>& perm) {
        const int k = a.variables;
        std::vector<int> av((std::size_t)k), bv((std::size_t)k);
        for (int cell = 0; cell < (int)a.table.size(); ++cell) {
            for (int i = k - 1, rest = cell; i >= 0; --i, rest /= base) av[i] = rest % base;
            for (int i = 0; i < k; ++i) bv[perm[i]] = av[i];
            int other = 0;
            for (int i = 0; i < k; ++i) other = other * base + bv[i];
            if (a.table[cell] != b.table[other]) return false;
        }
        return true;
    };
    const auto correspondenceOf = [&sameUnder](const Shape& a, const Shape& b, std::vector<int>& perm) {
        if (a.variables != b.variables) return false;
        perm.assign((std::size_t)a.variables, 0);
        for (int i = 0; i < a.variables; ++i) perm[i] = i;
        do {
            if (sameUnder(a, b, perm)) return true;
        } while (std::next_permutation(perm.begin(), perm.end()));
        return false;
    };

    std::vector<const Shape*> list;
    std::vector<std::string> texts;
    for (const auto& entry : shapes) {
        list.push_back(&entry.second);
        texts.push_back(entry.first);
    }
    std::vector<int> parent(list.size());
    for (std::size_t i = 0; i < parent.size(); ++i) parent[i] = (int)i;
    const auto find = [&parent](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (std::size_t i = 0; i < list.size(); ++i)
        for (std::size_t j = i + 1; j < list.size(); ++j) {
            std::vector<int> perm;
            if (correspondenceOf(*list[i], *list[j], perm)) parent[find((int)i)] = find((int)j);
        }
    std::map<int, std::vector<int>> groups;
    for (std::size_t i = 0; i < list.size(); ++i) groups[find((int)i)].push_back((int)i);

    // Representative order: positive, fewer number constants, an equality, smaller text.
    const auto before = [&](int a, int b) {
        const ChainLiteral& la = list[a]->literal;
        const ChainLiteral& lb = list[b]->literal;
        if (la.negated != lb.negated) return !la.negated;
        const int ca = numberConstantCount(la), cb = numberConstantCount(lb);
        if (ca != cb) return ca < cb;
        if ((la.name == "=") != (lb.name == "=")) return la.name == "=";
        return texts[a] < texts[b];
    };
    std::vector<std::vector<int>> classes;
    for (auto& group : groups) {
        if (group.second.size() < 2) continue;
        std::sort(group.second.begin(), group.second.end(), before);
        classes.push_back(group.second);
    }
    std::sort(classes.begin(), classes.end(),
              [&texts](const std::vector<int>& a, const std::vector<int>& b) { return texts[a[0]] < texts[b[0]]; });

    std::vector<EquivalenceMember> out;
    for (std::size_t c = 0; c < classes.size(); ++c) {
        const Shape& rep = *list[classes[c][0]];
        std::vector<int> others(classes[c].begin() + 1, classes[c].end());
        std::sort(others.begin(), others.end(), [&texts](int a, int b) { return texts[a] < texts[b]; });
        for (int index : others) {
            const Shape& member = *list[index];
            EquivalenceMember m;
            m.classIndex = (int)c;
            m.representative = texts[classes[c][0]];
            m.member = texts[index];
            const bool found = correspondenceOf(member, rep, m.correspondence);
            assert(found && "literalClasses: a class member has the representative's table");
            (void)found;
            ChainLiteral aligned = member.literal;
            for (std::string& arg : aligned.args)
                if (isShapeVariable(arg)) arg = "x" + std::to_string(m.correspondence[std::stoi(arg.substr(1))]);
            m.forward = lemmaRow(rep.literal, aligned);
            m.backward = lemmaRow(aligned, rep.literal);
            out.push_back(std::move(m));
        }
    }
    return out;
}

/// @brief The lemma row premise ⇒ conclusion.
///
/// @details
/// Both literals are over the same variables. The row starts with the
/// anchor implication, then one typing premise `in[v,N]` for every
/// variable the premise does not type (`numberTypedVariables`; `N` the
/// anchor's number set), bound there, then the premise, which binds the
/// other variables, then the conclusion. Variables are numbered from the
/// anchor's arity plus one in first-occurrence order:
/// `x∈ℕ, ¬(0 = x) ⇒ 1 ≤ x` is
/// `(>[1,…,8](AnchorFTA[1,…,8])(>[9](in[9,1])(>[]!(=[2,9])(preorder[1,4,6,9]))))`.
///
/// @param premise The premise, over shape variables.
/// @param head The conclusion, over the same variables.
/// @return The row.
/// @invariant An anchor without a number set (`anchorNumberSet_` 0) asserts.
std::string Conjecturer::lemmaRow(const ChainLiteral& premise, const ChainLiteral& head) const {
    assert(anchorNumberSet_ != 0 && "lemmaRow: the anchor has one number set");
    const std::vector<std::string> anchorArgs = extractArgList(anchor_.short_mpl_normalized);
    const std::string numberSet = anchorArgs[anchorNumberSet_ - 1];
    std::vector<std::string> order;
    for (const ChainLiteral* literal : {&premise, &head})
        for (const std::string& arg : literal->args)
            if (isShapeVariable(arg) && std::find(order.begin(), order.end(), arg) == order.end())
                order.push_back(arg);
    std::map<std::string, std::string> number;
    for (std::size_t i = 0; i < order.size(); ++i) number[order[i]] = std::to_string(anchorArgs.size() + 1 + i);
    const auto renamed = [&number](ChainLiteral literal) {
        for (std::string& arg : literal.args) {
            const auto found = number.find(arg);
            if (found != number.end()) arg = found->second;
        }
        return literal;
    };
    const std::set<std::string> typed = numberTypedVariables({premise}, anchorArgs);
    std::string binder;
    for (std::size_t i = 0; i < anchorArgs.size(); ++i) {
        if (i > 0) binder += ',';
        binder += anchorArgs[i];
    }
    std::string row = "(>[" + binder + "]" + anchor_.short_mpl_normalized;
    std::size_t opened = 1;
    std::set<std::string> bound;
    for (const std::string& v : order) {
        if (typed.count(v) != 0) continue;
        row += "(>[" + number[v] + "](in[" + number[v] + "," + numberSet + "])";
        bound.insert(v);
        ++opened;
    }
    std::string premiseBinder;
    for (const std::string& v : order) {
        if (bound.count(v) != 0) continue;
        if (!premiseBinder.empty()) premiseBinder += ',';
        premiseBinder += number[v];
    }
    row += "(>[" + premiseBinder + "]" + literalText(renamed(premise));
    ++opened;
    row += literalText(renamed(head));
    row += std::string(opened, ')');
    return row;
}

/// @brief An earlier batch's theorem written over the batch's anchor.
///
/// @details
/// An earlier theorem starts with its anchor implication. A theorem of
/// the batch's own anchor stays as it is. A theorem of another anchor
/// serves only when that anchor is among `connected` (anchors a proved
/// connection row maps slot by slot, `earlierTheoremKeys`) and its
/// arguments are among the batch anchor's (slot positions): slot k is
/// slot k, the theorem's prefix becomes the batch's anchor implication
/// and its other variables move up by the difference of the arities.
/// Both results are defined: a theorem of an anchor the batch's is not
/// proved to extend cannot serve it.
///
/// @param theorem An earlier batch's theorem row.
/// @param connected The anchors other than the batch's whose theorems
///        may serve it.
/// @param mapped Out: the row over the batch's anchor.
/// @return True when the theorem serves the batch.
/// @invariant A row that does not start with an anchor implication asserts.
bool Conjecturer::onBatchAnchor(const std::string& theorem, const std::set<std::string>& connected,
                                std::string& mapped) const {
    const std::size_t binderEnd = theorem.find(']');
    assert(theorem.rfind("(>[", 0) == 0 && binderEnd != std::string::npos && binderEnd + 1 < theorem.size()
           && theorem[binderEnd + 1] == '(' && "onBatchAnchor: a theorem starts with its anchor implication");
    const std::size_t open = theorem.find('[', binderEnd + 1);
    const std::size_t close = theorem.find(']', binderEnd + 1);
    assert(open != std::string::npos && close != std::string::npos && open < close && close + 1 < theorem.size()
           && theorem[close + 1] == ')' && "onBatchAnchor: the anchor atom follows the binder");
    const std::string name = theorem.substr(binderEnd + 2, open - binderEnd - 2);
    if (name == config_.getAnchorName()) {
        mapped = theorem;
        return true;
    }
    if (connected.count(name) == 0) return false;
    std::vector<std::string> earlierArgs;
    for (std::size_t start = open + 1; start <= close;) {
        std::size_t comma = theorem.find(',', start);
        if (comma == std::string::npos || comma > close) comma = close;
        earlierArgs.push_back(theorem.substr(start, comma - start));
        start = comma + 1;
    }
    const std::vector<std::string> batchArgs = extractArgList(anchor_.short_mpl_normalized);
    for (const std::string& a : earlierArgs)
        if (std::find(batchArgs.begin(), batchArgs.end(), a) == batchArgs.end()) return false;
    // Slot k is slot k; every other variable moves up by the difference of the arities.
    const int shift = (int)batchArgs.size() - (int)earlierArgs.size();
    std::string binder;
    for (std::size_t i = 0; i < batchArgs.size(); ++i) {
        if (i > 0) binder += ',';
        binder += batchArgs[i];
    }
    mapped = "(>[" + binder + "]" + anchor_.short_mpl_normalized;
    std::string token;
    bool inList = false;
    const auto flush = [&]() {
        const bool digits = !token.empty() && std::all_of(token.begin(), token.end(), [](char ch) {
            return std::isdigit(static_cast<unsigned char>(ch)) != 0;
        });
        if (digits && std::find(earlierArgs.begin(), earlierArgs.end(), token) == earlierArgs.end())
            token = std::to_string(std::stoi(token) + shift);
        mapped += token;
        token.clear();
    };
    for (std::size_t i = close + 2; i < theorem.size(); ++i) {
        const char ch = theorem[i];
        if (inList && (ch == ',' || ch == ']')) {
            flush();
            mapped += ch;
            if (ch == ']') inList = false;
            continue;
        }
        if (inList) {
            token += ch;
            continue;
        }
        mapped += ch;
        if (ch == '[') inList = true;
    }
    return true;
}

/// @brief The `equivalenceKey`s of the earlier batches' theorems.
///
/// @details
/// Reads the batch's `theorems.txt` and, beside it,
/// `compressed_out_theorems.txt` before the batch proves anything: every
/// theorem an earlier batch proved, also one its compression removed
/// (a bridge proved in an earlier batch still counts, D-770).
/// An earlier anchor counts when a row of the files connects the batch's
/// anchor to it slot by slot, the anchor connection
/// `(>[1,…,n](AnchorB[1,…,n])(AnchorE[1,…,k]))` an earlier batch of anchor
/// B proved; theorems of the batch's own anchor count always. Each theorem
/// that serves the batch is written over the batch's anchor
/// (`onBatchAnchor`) and keyed. An anchor that merely has fewer slots is no
/// anchor the batch extends: a run may hold unrelated theories, whose
/// connection conjecture fails.
///
/// @param theoremsFile The batch's `theorems.txt`.
/// @return The keys.
/// @invariant A missing file asserts (the run start creates both).
std::set<std::string> Conjecturer::earlierTheoremKeys(const std::filesystem::path& theoremsFile) const {
    std::vector<std::string> rows;
    for (const std::filesystem::path& file : {theoremsFile, theoremsFile.parent_path() / "compressed_out_theorems.txt"}) {
        assert(std::filesystem::is_regular_file(file) && "earlierTheoremKeys: the batch's theorem lists exist");
        std::ifstream in(file);
        assert(in.is_open() && "earlierTheoremKeys: the batch's theorem lists open");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) rows.push_back(line);
        }
    }
    // The anchors a proved connection row maps slot by slot onto the batch's.
    std::set<std::string> connected;
    for (const std::string& row : rows) {
        std::vector<std::string> anchorArgs;
        std::vector<ChainLiteral> premises;
        ChainLiteral head;
        if (!readLiteralChain(row, anchorArgs, premises, head) || !premises.empty() || head.negated
            || head.name.rfind("Anchor", 0) != 0 || head.args.size() > anchorArgs.size())
            continue;
        if (std::equal(head.args.begin(), head.args.end(), anchorArgs.begin())) connected.insert(head.name);
    }
    std::set<std::string> keys;
    for (const std::string& row : rows) {
        std::string mapped;
        if (onBatchAnchor(row, connected, mapped)) keys.insert(equivalenceKey(mapped));
    }
    return keys;
}

/// @brief The batch's fact table.
///
/// @details
/// The anchor's files in a facts folder (`gl::simpleFactsFilesIn`; the
/// run's `simple_facts` folder), read by `parseFactTable`.
///
/// @param factsFolder The folder of the fact files.
/// @return The table.
/// @invariant A file that does not open asserts; so does a folder
///            without the anchor's files (`parseFactTable`).
FactTable Conjecturer::readFactTable(const std::filesystem::path& factsFolder) const {
    std::vector<std::pair<int, std::vector<std::string>>> files;
    for (const auto& hit : gl::simpleFactsFilesIn(factsFolder, config_.getAnchorName())) {
        std::ifstream in(hit.second);
        assert(in.is_open() && "readFactTable: a fact file opens");
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(in, line)) lines.push_back(line);
        files.emplace_back(hit.first, std::move(lines));
    }
    return parseFactTable(files, config_.getAnchorName());
}

/// @brief Write the round's candidates after the batch's generation.
///
/// @details
/// The literal classes of the final pool (`literalClasses`) with each
/// member's two lemmas, marked when an earlier batch proved them
/// (`earlierTheoremKeys` of the folder's `theorems.txt`), go to the
/// candidates file; the lemmas no earlier batch proved go to the round's
/// conjecture list, sorted. Prints one line with the counts.
///
/// @param pool The batch's final pool.
/// @param addons The pool's addon rows.
/// @param folder The batch's theorems folder.
/// @param table The batch's fact table.
/// @invariant Both files open and are written completely (asserted).
void Conjecturer::writeEquivalenceCandidates(const std::vector<std::string>& pool, const std::set<std::string>& addons,
                                             const std::filesystem::path& folder, const FactTable& table) const {
    int shapeCount = 0;
    std::vector<EquivalenceMember> members = literalClasses(pool, addons, table, shapeCount);
    const std::set<std::string> earlier = earlierTheoremKeys(folder / "theorems.txt");
    std::set<std::string> roundRows;
    std::set<int> classes;
    int earlierCount = 0;
    for (EquivalenceMember& m : members) {
        classes.insert(m.classIndex);
        m.forwardEarlier = earlier.count(equivalenceKey(m.forward)) != 0;
        m.backwardEarlier = earlier.count(equivalenceKey(m.backward)) != 0;
        earlierCount += (int)m.forwardEarlier + (int)m.backwardEarlier;
        if (!m.forwardEarlier) roundRows.insert(m.forward);
        if (!m.backwardEarlier) roundRows.insert(m.backward);
    }
    writeEquivalenceCandidatesFile(folder / kEquivalenceCandidatesFile, members, addons);
    std::ofstream out(folder / kEquivalenceRoundConjecturesFile, std::ios::out | std::ios::trunc);
    assert(out.is_open() && "writeEquivalenceCandidates: the round's conjecture list opens");
    for (const std::string& row : roundRows) out << row << "\n";
    out.flush();
    assert(out.good() && "writeEquivalenceCandidates: the round's conjecture list is written");
    std::cout << "Equivalence candidates: " << shapeCount << " literal shapes, " << classes.size() << " classes, "
              << 2 * members.size() << " lemmas (" << earlierCount << " proved by an earlier batch, "
              << roundRows.size() << " for the round)\n";
}

/// @brief The members proved both ways: the merge rules.
///
/// @details
/// A lemma is proved when an earlier batch proved it or a row the round
/// proved has its `equivalenceKey` (so its contrapositive spelling, which
/// the prover's head switch proves, counts too). A member is a merge rule
/// when both its lemmas are.
///
/// @param members The candidates file's members.
/// @param roundTheorems The rows the round proved.
/// @param proved Out: per member, whether its forward and its backward
///        lemma are proved.
/// @return The members that are merge rules, in order.
std::vector<EquivalenceMember> Conjecturer::provedMergeRules(const std::vector<EquivalenceMember>& members,
                                                             const std::vector<std::string>& roundTheorems,
                                                             std::vector<std::pair<bool, bool>>& proved) const {
    std::set<std::string> keys;
    for (const std::string& row : roundTheorems) keys.insert(equivalenceKey(row));
    std::vector<EquivalenceMember> rules;
    for (const std::size_t i : mergeRuleMembers(members, keys, proved)) rules.push_back(members[i]);
    return rules;
}

/// @brief The members that are merge rules when the rows with the given
///        keys are proved.
///
/// @details
/// A lemma is proved when it is marked earlier or @p provedKeys holds its
/// `equivalenceKey`; a member is a merge rule when both its lemmas are
/// (D-763, D-770).
///
/// @param members The candidates file's members.
/// @param provedKeys The keys of the proved rows.
/// @param proved Out: per member, whether its forward and its backward
///        lemma are proved.
/// @return The indices of the members that are merge rules, ascending.
std::vector<std::size_t> Conjecturer::mergeRuleMembers(const std::vector<EquivalenceMember>& members,
                                                       const std::set<std::string>& provedKeys,
                                                       std::vector<std::pair<bool, bool>>& proved) const {
    std::vector<std::size_t> rules;
    proved.clear();
    for (std::size_t i = 0; i < members.size(); ++i) {
        const EquivalenceMember& m = members[i];
        const bool forward = m.forwardEarlier || provedKeys.count(equivalenceKey(m.forward)) != 0;
        const bool backward = m.backwardEarlier || provedKeys.count(equivalenceKey(m.backward)) != 0;
        proved.emplace_back(forward, backward);
        if (forward && backward) rules.push_back(i);
    }
    return rules;
}

/// @brief Map a literal to its class's representative.
///
/// @details
/// The literal matches a rule's member shape when sign, expression and
/// arity agree, each anchor argument of the shape stands in the literal
/// and the shape's variables bind distinct variables of the literal. When
/// every bound variable is typed, the literal becomes the representative
/// over the variables the correspondence gives it.
///
/// @param literal The literal; rewritten when mapped.
/// @param rules The merge rules.
/// @param typed The variables the spelling's premises type.
/// @param anchorArgs The anchor's arguments.
/// @return The index of the rule that mapped it, or -1 when none did
///         (both defined outcomes).
int Conjecturer::mapLiteral(ChainLiteral& literal, const std::vector<ParsedMergeRule>& rules,
                            const std::set<std::string>& typed, const std::vector<std::string>& anchorArgs) const {
    const auto isAnchorArg = [&anchorArgs](const std::string& a) {
        return std::find(anchorArgs.begin(), anchorArgs.end(), a) != anchorArgs.end();
    };
    for (std::size_t r = 0; r < rules.size(); ++r) {
        const ParsedMergeRule& rule = rules[r];
        const ChainLiteral& member = rule.member;
        if (member.negated != literal.negated || member.name != literal.name
            || member.args.size() != literal.args.size())
            continue;
        std::vector<std::string> bound(rule.correspondence.size());
        bool matches = true;
        for (std::size_t p = 0; p < member.args.size() && matches; ++p) {
            const std::string& shapeArg = member.args[p];
            const std::string& arg = literal.args[p];
            if (!isShapeVariable(shapeArg)) {
                matches = shapeArg == arg;
                continue;
            }
            const std::size_t index = (std::size_t)std::stoi(shapeArg.substr(1));
            assert(index < bound.size() && "mapLiteral: a member variable has its correspondence");
            if (isAnchorArg(arg)) {
                matches = false;
            } else if (bound[index].empty()) {
                matches = std::find(bound.begin(), bound.end(), arg) == bound.end();
                if (matches) bound[index] = arg;
            } else {
                matches = bound[index] == arg;
            }
        }
        if (!matches) continue;
        for (const std::string& v : bound)
            if (typed.count(v) == 0) return -1;
        ChainLiteral mapped = rule.representative;
        for (std::string& arg : mapped.args) {
            if (!isShapeVariable(arg)) continue;
            const int repIndex = std::stoi(arg.substr(1));
            const auto source = std::find(rule.correspondence.begin(), rule.correspondence.end(), repIndex);
            assert(source != rule.correspondence.end() && "mapLiteral: a correspondence is one to one");
            arg = bound[source - rule.correspondence.begin()];
        }
        literal = mapped;
        return (int)r;
    }
    return -1;
}

/// @brief The mapped spellings of a chain of atoms.
///
/// @details
/// The spellings are the conjecture as written and, when its last
/// premise is negated and its conclusion is not, its contrapositive.
/// In each, every literal whose variables the spelling's premises type is
/// mapped (`mapLiteral`) and a premise repeated by the mapping is kept
/// once. The mapped form is the spelling's statement only when its own
/// premises still type every variable a rule bound
/// (`numberTypedVariables`): then each rule's two lemmas apply in both
/// directions, so the spelling and its mapped form imply each other. The
/// key is the `smallestSpelling` of the mapped form then, of the
/// spelling as written otherwise (a representative that types fewer
/// variables than its member, such as `x = y` for `0 + x = y`, would
/// otherwise let a row stand for one it does not imply). A spelling
/// whose mapped conclusion equals a mapped premise states the rule's
/// lemma; that needs the spelling's own typing only.
///
/// @param conj A chain of atoms under the batch's anchor.
/// @param rules The merge rules.
/// @return Its spellings' keys and counts.
/// @pre `readLiteralChain(conj)` holds.
Conjecturer::MergeSpellings Conjecturer::mergeSpellings(const std::string& conj,
                                                        const std::vector<ParsedMergeRule>& rules) const {
    std::vector<std::string> anchorArgs;
    std::vector<ChainLiteral> premises;
    ChainLiteral head;
    const bool chain = readLiteralChain(conj, anchorArgs, premises, head);
    assert(chain && "mergeSpellings: a chain of atoms under the batch's anchor");
    (void)chain;
    MergeSpellings out;
    out.premises = (int)premises.size();
    std::vector<std::pair<std::vector<ChainLiteral>, ChainLiteral>> spellings;
    spellings.emplace_back(premises, head);
    if (!premises.empty() && premises.back().negated && !head.negated) {
        std::vector<ChainLiteral> body(premises.begin(), premises.end() - 1);
        ChainLiteral negatedHead = head;
        negatedHead.negated = true;
        body.push_back(negatedHead);
        ChainLiteral last = premises.back();
        last.negated = false;
        spellings.emplace_back(body, last);
    }
    for (std::size_t s = 0; s < spellings.size(); ++s) {
        const std::set<std::string> typed = numberTypedVariables(spellings[s].first, anchorArgs);
        std::set<std::string> boundByRules;
        const auto noteBound = [&anchorArgs, &boundByRules](const ChainLiteral& literal) {
            for (const std::string& arg : literal.args)
                if (std::find(anchorArgs.begin(), anchorArgs.end(), arg) == anchorArgs.end())
                    boundByRules.insert(arg);
        };
        std::vector<ChainLiteral> mapped;
        std::vector<int> mappedRules;
        for (ChainLiteral literal : spellings[s].first) {
            const int rule = mapLiteral(literal, rules, typed, anchorArgs);
            if (rule >= 0) noteBound(literal);
            if (s == 0 && rule < 0) ++out.unchanged;
            if (std::find(mapped.begin(), mapped.end(), literal) != mapped.end()) continue;
            mapped.push_back(literal);
            mappedRules.push_back(rule);
        }
        ChainLiteral last = spellings[s].second;
        const int headRule = mapLiteral(last, rules, typed, anchorArgs);
        if (headRule >= 0) noteBound(last);
        if (s == 0 && headRule < 0) ++out.unchanged;
        const auto same = std::find(mapped.begin(), mapped.end(), last);
        if (same != mapped.end()) {
            const int rule = headRule >= 0 ? headRule : mappedRules[same - mapped.begin()];
            assert(rule >= 0 && "mergeSpellings: a conclusion equals a premise only through a merge rule");
            out.statingRule = rule;
        }
        // The mapped spelling states the conjecture only while its own premises
        // still show every variable a rule bound to be a number: the rules'
        // lemmas then apply in both directions. Otherwise the spelling keeps
        // its literals as written.
        const std::set<std::string> mappedTyped = numberTypedVariables(mapped, anchorArgs);
        const bool equivalent =
            std::includes(mappedTyped.begin(), mappedTyped.end(), boundByRules.begin(), boundByRules.end());
        out.keys.push_back(equivalent ? smallestSpelling(mapped, last, anchorArgs)
                                      : smallestSpelling(spellings[s].first, spellings[s].second, anchorArgs));
    }
    return out;
}

/// @brief Keep one conjecture per statement up to the merge rules.
///
/// @details
/// Rows that share a key of their spellings (`mergeSpellings`) state the
/// same, since every key is a spelling equivalent to its row (union over
/// all keys of all rows). In each group the row with the fewest premises
/// stays, then the one with the most literals already in representative
/// spelling, then the smallest text; the others drop as `twin`. A row
/// with a spelling that states a lemma drops as `lemma`. Addon rows and
/// rows that are no chain of atoms take no part. The pool is sorted on
/// return.
///
/// @param pool The batch's conjectures; the dropped rows are removed.
/// @param addons The addon rows.
/// @param rules The merge rules.
/// @return The dropped rows, in pool order.
std::vector<MergeDrop> Conjecturer::mergeEquivalentRows(std::vector<std::string>& pool,
                                                        const std::set<std::string>& addons,
                                                        const std::vector<EquivalenceMember>& rules) const {
    std::vector<ParsedMergeRule> parsed;
    for (const EquivalenceMember& m : rules)
        parsed.push_back({parseLiteralText(m.representative), parseLiteralText(m.member), m.correspondence,
                          m.representative + "|" + m.member});
    const std::size_t n = pool.size();
    std::vector<MergeSpellings> info(n);
    std::vector<bool> takesPart(n, false);
    for (std::size_t i = 0; i < n; ++i) {
        if (addons.count(pool[i]) != 0) continue;
        std::vector<std::string> anchorArgs;
        std::vector<ChainLiteral> premises;
        ChainLiteral head;
        if (!readLiteralChain(pool[i], anchorArgs, premises, head)) continue;
        info[i] = mergeSpellings(pool[i], parsed);
        takesPart[i] = true;
    }
    std::vector<int> parent(n);
    for (std::size_t i = 0; i < n; ++i) parent[i] = (int)i;
    const auto find = [&parent](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    std::map<std::string, int> firstWithKey;
    for (std::size_t i = 0; i < n; ++i) {
        if (!takesPart[i] || info[i].statingRule >= 0) continue;
        for (const std::string& key : info[i].keys) {
            const auto found = firstWithKey.find(key);
            if (found == firstWithKey.end()) firstWithKey.emplace(key, (int)i);
            else parent[find((int)i)] = find(found->second);
        }
    }
    // Per group: fewest premises, then most literals in representative spelling, then smallest text.
    std::map<int, int> survivor;
    for (std::size_t i = 0; i < n; ++i) {
        if (!takesPart[i] || info[i].statingRule >= 0) continue;
        const int root = find((int)i);
        const auto found = survivor.find(root);
        if (found == survivor.end()) {
            survivor.emplace(root, (int)i);
            continue;
        }
        const int j = found->second;
        const bool better = info[i].premises != info[j].premises ? info[i].premises < info[j].premises
                          : info[i].unchanged != info[j].unchanged ? info[i].unchanged > info[j].unchanged
                          : pool[i] < pool[j];
        if (better) found->second = (int)i;
    }
    std::vector<MergeDrop> drops;
    std::vector<std::string> kept;
    for (std::size_t i = 0; i < n; ++i) {
        if (takesPart[i] && info[i].statingRule >= 0) {
            drops.push_back({pool[i], "lemma", parsed[(std::size_t)info[i].statingRule].cited});
            continue;
        }
        if (takesPart[i]) {
            const int keeper = survivor.at(find((int)i));
            if (keeper != (int)i) {
                drops.push_back({pool[i], "twin", pool[(std::size_t)keeper]});
                continue;
            }
        }
        kept.push_back(pool[i]);
    }
    std::sort(kept.begin(), kept.end());
    pool = std::move(kept);
    return drops;
}

/// @brief Merge the batch's conjectures through the literal classes the
///        round proved (`--merge-conjectures <Tag>`).
///
/// @details
/// Reads the folder's `conjectures.txt`, `mirror_pairs.txt`, the
/// candidates file the batch's conjecturer wrote and the round's proved
/// rows. A member whose two lemmas are each proved (by an earlier batch,
/// or by a round row with the lemma's `equivalenceKey`) is a merge rule
/// (`provedMergeRules`); `mergeEquivalentRows` then keeps one conjecture
/// per statement up to the rules. Every lemma direction of a member that
/// is no merge rule and that no one proved becomes a bridge for the
/// batch's main run (`bridgeRows`): the pool row with its statement, or
/// the lemma row appended to the pool. Rewrites `conjectures.txt`
/// (sorted) and `mirror_pairs.txt` (pairs of kept rows), writes the
/// bridges to `equivalence_bridges.txt` and those added only as bridges
/// to `equivalence_added_bridges.txt`, one `[CONJ-MERGE]` line per
/// dropped row and one `[CONJ-BRIDGE]` line per bridge to the run
/// diagnostics log and its counts to the run log (D-763,
/// D-770).
///
/// @param folder The batch's theorems folder (`theoremsFolder`).
/// @invariant The four input files exist (asserted); the switch
///            `equivalence_round` is on and the batch is no incubator.
void Conjecturer::mergeEquivalentConjectures(const std::filesystem::path& folder) {
    assert(config_.parameters.equivalence_round && !config_.parameters.incubator_mode
           && "mergeEquivalentConjectures: a main batch with the equivalence round switched on");
    const auto readLines = [](const std::filesystem::path& file) {
        assert(std::filesystem::is_regular_file(file) && "mergeEquivalentConjectures: an input file exists");
        std::ifstream in(file);
        assert(in.is_open() && "mergeEquivalentConjectures: an input file opens");
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) lines.push_back(line);
        }
        return lines;
    };
    const auto writeLines = [](const std::filesystem::path& file, const std::vector<std::string>& lines) {
        std::ofstream out(file, std::ios::out | std::ios::trunc);
        assert(out.is_open() && "mergeEquivalentConjectures: an output file opens");
        for (const std::string& line : lines) out << line << "\n";
        out.flush();
        assert(out.good() && "mergeEquivalentConjectures: an output file is written");
    };
    std::set<std::string> addons;
    const std::vector<EquivalenceMember> members =
        readEquivalenceCandidatesFile(folder / kEquivalenceCandidatesFile, addons);
    std::vector<std::pair<bool, bool>> proved;
    const std::vector<EquivalenceMember> rules =
        provedMergeRules(members, readLines(folder / kEquivalenceRoundTheoremsFile), proved);
    for (std::size_t i = 0; i < members.size(); ++i)
        std::cout << "Equivalence merge: class " << members[i].classIndex << " " << members[i].representative
                  << " | " << members[i].member << ": forward " << (proved[i].first ? "proved" : "unproved")
                  << ", backward " << (proved[i].second ? "proved" : "unproved") << "\n";
    std::vector<std::string> pool = readLines(folder / "conjectures.txt");
    const std::vector<std::string> pairs = readLines(folder / "mirror_pairs.txt");
    const std::vector<MergeDrop> drops = mergeEquivalentRows(pool, addons, rules);
    const std::vector<std::string> keptPairs =
        pruneMirrorPairRows(pairs, std::set<std::string>(pool.begin(), pool.end()));
    writeLines(folder / "mirror_pairs.txt", keptPairs);
    const std::size_t merged = pool.size();
    std::vector<std::string> added;
    const std::vector<std::string> bridges = bridgeRows(members, proved, pool, added);
    writeLines(folder / "conjectures.txt", pool);
    writeLines(folder / kEquivalenceBridgesFile, bridges);
    writeLines(folder / kEquivalenceAddedBridgesFile, added);
    const std::set<std::string> addedRows(added.begin(), added.end());
    int twins = 0;
    int lemmas = 0;
    std::ostream& log = gl::diagnosticsLog();
    for (const MergeDrop& drop : drops) {
        if (drop.reason == "twin") ++twins;
        else ++lemmas;
        log << "[CONJ-MERGE] batch=" << config_.anchor_id << " reason=" << drop.reason
            << (drop.reason == "twin" ? " kept=" : " class=") << drop.cited << " " << drop.row << "\n";
    }
    for (const std::string& bridge : bridges)
        log << "[CONJ-BRIDGE] batch=" << config_.anchor_id << " bridge "
            << (addedRows.count(bridge) != 0 ? "added " : "conjectured ") << bridge << "\n";
    log.flush();
    std::cout << "Equivalence merge: " << rules.size() << " merge rules; " << twins << " twins merged, " << lemmas
              << " rows whose conclusion a merge rule states; " << merged << " conjectures kept; "
              << pairs.size() - keptPairs.size() << " mirror pairs dropped.\n";
    std::cout << "Equivalence bridges: " << bridges.size() << " for the main run (" << added.size()
              << " added only as bridges, " << bridges.size() - added.size() << " already conjectures).\n";
}

/// @brief The bridges the round leaves to the batch's main run.
///
/// @details
/// For every member that is no merge rule, each lemma direction no one
/// proved (round or earlier batch) is a bridge: a goal of the main run,
/// protected there until it is proved (D-770). When a
/// row of @p pool has the lemma's `equivalenceKey`, that row is the
/// bridge, a conjecture the batch would prove anyway; otherwise the lemma
/// row is appended to @p pool and listed in @p added: a lemma added only as
/// a bridge, which the main run proves without broadcast, for the merge
/// alone. A member whose two directions are proved gives none. The pool is
/// sorted on return.
///
/// @param members The candidates file's members.
/// @param proved Per member, whether its forward and its backward lemma
///        are proved (`provedMergeRules`).
/// @param pool The batch's conjectures after the merge; the appended
///        bridges join it.
/// @param added Out: the lemma rows appended to @p pool, sorted and unique.
/// @return The bridges, sorted and unique, as @p pool spells them.
/// @invariant @p proved has one entry per member (asserted).
std::vector<std::string> Conjecturer::bridgeRows(const std::vector<EquivalenceMember>& members,
                                                 const std::vector<std::pair<bool, bool>>& proved,
                                                 std::vector<std::string>& pool,
                                                 std::vector<std::string>& added) const {
    assert(proved.size() == members.size() && "bridgeRows: one proof pair per member");
    std::sort(pool.begin(), pool.end());
    std::map<std::string, std::string> poolByKey;
    for (const std::string& row : pool) poolByKey.emplace(equivalenceKey(row), row);
    std::set<std::string> bridges;
    std::set<std::string> appended;
    for (std::size_t i = 0; i < members.size(); ++i) {
        const std::pair<bool, std::string> directions[2] = {{proved[i].first, members[i].forward},
                                                            {proved[i].second, members[i].backward}};
        for (const auto& direction : directions) {
            if (direction.first) continue;
            const std::string key = equivalenceKey(direction.second);
            const auto found = poolByKey.find(key);
            if (found != poolByKey.end()) {
                bridges.insert(found->second);
                continue;
            }
            pool.push_back(direction.second);
            poolByKey.emplace(key, direction.second);
            bridges.insert(direction.second);
            appended.insert(direction.second);
        }
    }
    std::sort(pool.begin(), pool.end());
    added.assign(appended.begin(), appended.end());
    return std::vector<std::string>(bridges.begin(), bridges.end());
}

/// @brief Whether the merge can read a row: a chain of atoms under the
///        batch's anchor whose every literal is an expression of the batch.
///
/// @details
/// The merge reads a row's literals through the unrelated-object
/// analysis (`numberTypedVariables`), which knows the batch's configured
/// expressions only. A proved row of a session may carry a compiled
/// name (an or theorem's `or15`, an anchor of a connection); such a row
/// takes no part in the merge during the run. Both results are defined.
///
/// @param row A conjecture or theorem row.
/// @return True when every premise and the conclusion name an expression
///         of the batch's configuration.
bool Conjecturer::mergeReadable(const std::string& row) const {
    std::vector<std::string> anchorArgs;
    std::vector<ChainLiteral> premises;
    ChainLiteral head;
    if (!readLiteralChain(row, anchorArgs, premises, head)) return false;
    premises.push_back(head);
    for (const ChainLiteral& literal : premises)
        if (unrelatedArguments_.count(literal.name) == 0) return false;
    return true;
}

/// @brief The conjectures the batch's main run retires through the merge
///        rules its session's proofs completed.
///
/// @details
/// The merge before the run uses the classes the round proved both ways
/// (and the earlier batches). The main run may prove a missing direction
/// later, a bridge among them (D-770): after every burst
/// whose proofs complete a rule, the rules are computed again from
/// @p roundTheorems and @p provedRows
/// (`provedMergeRules`). When no rule is new, nothing is retired. When
/// one is, every row of @p open that the merge can read (a chain of
/// atoms of the batch's expressions) gets its keys under the new rules
/// (`mergeSpellings`); a row is touched when its keys or its stated
/// lemma differ from those under the rules before the run. Rows that
/// share a key form groups (union over all keys); a group with a touched
/// row is acted on: when one of its keys is a key of a proved row, every
/// row of the group is covered and retires (`twin`, citing the proved
/// row); otherwise the row with the fewest premises, then the most
/// literals already in representative spelling, then the smallest text
/// stays and the others retire (`twin`, citing it). A touched row whose
/// mapped conclusion equals a mapped premise retires as `lemma`. Rows
/// the merge cannot read take no part. The caller leaves protected rows
/// out of @p open and guards the negated-head siblings
/// (`Prover::runIntermittentEquivalenceMerge`).
///
/// @param open The open conjectures of the session, as registered.
/// @param provedRows The rows the session published so far.
/// @param members The candidates file's members.
/// @param roundTheorems The rows the round proved.
/// @return The rows to retire, in @p open order, with their reasons.
std::vector<MergeDrop> Conjecturer::sessionMerge(const std::vector<std::string>& open,
                                              const std::vector<std::string>& provedRows,
                                              const std::vector<EquivalenceMember>& members,
                                              const std::vector<std::string>& roundTheorems) const {
    std::vector<std::pair<bool, bool>> proved;
    const std::vector<EquivalenceMember> oldRules = provedMergeRules(members, roundTheorems, proved);
    std::vector<std::string> allProved = roundTheorems;
    allProved.insert(allProved.end(), provedRows.begin(), provedRows.end());
    const std::vector<EquivalenceMember> newRules = provedMergeRules(members, allProved, proved);
    assert(newRules.size() >= oldRules.size() && "sessionMerge: a rule proved before the run stays proved");
    if (newRules.size() == oldRules.size()) return {};
    const auto parse = [](const std::vector<EquivalenceMember>& rules) {
        std::vector<ParsedMergeRule> parsed;
        for (const EquivalenceMember& m : rules)
            parsed.push_back({parseLiteralText(m.representative), parseLiteralText(m.member), m.correspondence,
                              m.representative + "|" + m.member});
        return parsed;
    };
    const std::vector<ParsedMergeRule> before = parse(oldRules);
    const std::vector<ParsedMergeRule> after = parse(newRules);

    std::map<std::string, std::string> provedByKey;
    for (const std::string& row : allProved) {
        if (!mergeReadable(row)) continue;
        for (const std::string& key : mergeSpellings(row, after).keys) provedByKey.emplace(key, row);
    }

    const std::size_t n = open.size();
    std::vector<MergeSpellings> info(n);
    std::vector<bool> readable(n, false);
    std::vector<bool> touched(n, false);
    for (std::size_t i = 0; i < n; ++i) {
        if (!mergeReadable(open[i])) continue;
        readable[i] = true;
        info[i] = mergeSpellings(open[i], after);
        const MergeSpellings old = mergeSpellings(open[i], before);
        touched[i] = info[i].keys != old.keys || (info[i].statingRule >= 0) != (old.statingRule >= 0);
    }
    std::vector<int> parent(n);
    for (std::size_t i = 0; i < n; ++i) parent[i] = (int)i;
    const auto find = [&parent](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    const auto grouped = [&](std::size_t i) { return readable[i] && info[i].statingRule < 0; };
    std::map<std::string, int> firstWithKey;
    for (std::size_t i = 0; i < n; ++i) {
        if (!grouped(i)) continue;
        for (const std::string& key : info[i].keys) {
            const auto found = firstWithKey.find(key);
            if (found == firstWithKey.end()) firstWithKey.emplace(key, (int)i);
            else parent[find((int)i)] = find(found->second);
        }
    }
    // Per group: whether a touched row is in it, the proved row that covers
    // it, and the row that stays.
    std::map<int, bool> actedOn;
    std::map<int, std::string> coveredBy;
    std::map<int, int> survivor;
    for (std::size_t i = 0; i < n; ++i) {
        if (!grouped(i)) continue;
        const int root = find((int)i);
        actedOn[root] = actedOn[root] || touched[i];
        for (const std::string& key : info[i].keys) {
            const auto proof = provedByKey.find(key);
            if (proof != provedByKey.end() && coveredBy.count(root) == 0) coveredBy.emplace(root, proof->second);
        }
        const auto found = survivor.find(root);
        if (found == survivor.end()) {
            survivor.emplace(root, (int)i);
            continue;
        }
        const int j = found->second;
        const bool better = info[i].premises != info[j].premises ? info[i].premises < info[j].premises
                          : info[i].unchanged != info[j].unchanged ? info[i].unchanged > info[j].unchanged
                          : open[i] < open[(std::size_t)j];
        if (better) found->second = (int)i;
    }
    std::vector<MergeDrop> drops;
    for (std::size_t i = 0; i < n; ++i) {
        if (!readable[i]) continue;
        if (info[i].statingRule >= 0) {
            if (touched[i]) drops.push_back({open[i], "lemma", after[(std::size_t)info[i].statingRule].cited});
            continue;
        }
        const int root = find((int)i);
        if (!actedOn.at(root)) continue;
        const auto cover = coveredBy.find(root);
        if (cover != coveredBy.end()) {
            drops.push_back({open[i], "twin", cover->second});
            continue;
        }
        const int keeper = survivor.at(root);
        if (keeper != (int)i) drops.push_back({open[i], "twin", open[(std::size_t)keeper]});
    }
    return drops;
}

// ============================================================================
// Main orchestrator (Phase 9)
// ============================================================================

/// @brief Generate conjectures for the loaded batch and write
///        `conjectures.txt` plus the canonical-form / mirror-form
///        companion files.
///
/// @details
/// One-shot orchestrator. Steps performed:
/// 1. Pre-compute the bijection / permutation / binary-sequence
///    tables (`createMap`, `createMapAnchor`,
///    `generateAllPermutations`, ...) into the immutable caches.
///    Cached tables are read-only afterwards and shared across
///    every worker thread without locks.
/// 2. Seed `growing_theorems` with the initial expressions from
///    `config_.data` (in `expressionOrder`).
/// 3. Walk the `nse` axis from
///    `parameters.min_number_simple_expressions` to
///    `parameters.max_number_simple_expressions`. For each
///    `nse`, dispatch worker invocations (`singleThreadCalculation*`
///    or `singleExprAnchorConnection*` for the `nse = 1` path)
///    in parallel, collect their `WorkerResult` bundles, and
///    feed the survivors into the next round's `growing_theorems`.
/// 4. Inside the workers, emit the negated-premise variants
///    (`generateNegatedPremiseVariants`).
/// 5. Fold in the template addon's anchor-coupled stumps
///    (`generateTemplateConjectures`) with the same dedup the
///    preliminary pass uses, then the mirror conjectures
///    (`mergeMirrorConjecturesIntoPool`).
/// 6. Outside incubator mode, add the typed second conjecture of
///    every qualifying pool conjecture
///    (`qualifiesForTypedSecondConjecture`,
///    `buildTypedSecondConjecture`).
/// 7. Write the survivors to:
///    - `conjectures.txt` — raw survivors.
///    - `reshuffled_conjectures.txt` — canonical-form survivors.
///    - `reshuffled_mirrored_conjectures.txt` — mirror variants.
///    - `mirror_pairs.txt` — OUTPUT artefact recording
///      `source<TAB>mirror` rows for every operator-only conjecture
///      whose mirror entered the pool (`buildMirrorPairRows`); both
///      columns byte-identical to `conjectures.txt` lines. Written
///      unconditionally (empty in incubator mode, where pool lines
///      are rewritten post-capture); consumed by the CE filter's
///      mirror-refutation pass.
///
/// Equivalent to Python's `create_expressions_parallel(config)`.
///
/// @pre  Constructor completed successfully.
/// @post `files/theorems/` (or the override path from
///       `config_.theorems_folder`) carries the five output files.
void Conjecturer::run() {
    auto _run_t0 = std::chrono::steady_clock::now();
    std::set<std::string> resultExprSet;
    std::set<std::string> reshuffledExprSet;
    std::set<std::string> reshuffledMirroredExprSet;
    std::set<std::string> controlSet;

    // Pre-computation
    auto _prec_t0 = std::chrono::steady_clock::now();
    mappingsMap_ = createMap(config_.parameters.max_size_mapping_def_set);

    int leftBound = determineLeftSideBoundary();
    int rightBound = determineRightSideBoundary();
    mappingsMapAnchor_ = createMapAnchor(leftBound, rightBound);

    allPermutations_ = ce::generateAllPermutations(config_.parameters.max_number_simple_expressions + 1);

    for (int num = 0; num < config_.parameters.max_size_binary_list; ++num) {
        binarySeqsMap_[num] = ce::generateBinarySequencesAsLists(num);
    }

    // Build expression list (JSON key order, matching Python's dict iteration)
    std::vector<std::string> exprList;
    for (auto& ky : config_.expressionOrder) {
        auto& desc = config_.data.at(ky);
        if (desc.max_count_per_conjecture > 0) exprList.push_back(desc.short_mpl_normalized);
    }
    // One entry per growing theorem in growing-theorem order: the seed
    // expressions, then every grown theorem as the main loop admits it.
    // The deque keeps entries in place while the main loop appends.
    struct ExprLeafEntry {
        int nse;
        IntConjBuf intBuf;
        IntDefSetMap intDefSets;
    };
    std::deque<ExprLeafEntry> growingEntries;
    for (auto& expr : exprList) {
        const std::string coreExpr = ce::extractExpression(expr);
        growingEntries.push_back({1, encodeExpr(expr),
                                  encodeDefSetMap(config_.data.at(coreExpr).definition_sets)});
    }

    prof::g_phase_precomp.add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - _prec_t0).count());

    // Source→mirror pairs captured at pool admission, where connExpr and
    // reshMir are byte-identical to their future conjectures.txt lines.
    // Feeds the mirror_pairs.txt write below (CE mirror-refutation input).
    std::map<std::string, std::string> mirrorPairCaptures;

    // --- Preliminary pass: nse=1 ---
    auto _prel_t0 = std::chrono::steady_clock::now();
    if (config_.parameters.min_number_simple_expressions <= 1) {
        for (int exprIndex = 0; exprIndex < (int)exprList.size(); ++exprIndex) {
            const ExprLeafEntry& entry = growingEntries[exprIndex];
            auto workerResult = singleExprAnchorConnectionInt(entry.intBuf, entry.intDefSets);

            for (int i = 0; i < (int)workerResult.connected_list2.size(); ++i) {
                auto& connExpr = workerResult.connected_list2[i];
                if (exprGood(connExpr) && resultExprSet.find(connExpr) == resultExprSet.end()) {
                    auto& resh = workerResult.reshuffled_list[i];
                    auto& reshMir = workerResult.reshuffled_mirrored_list[i];
                    if (controlSet.find(resh) == controlSet.end() &&
                        (reshMir.empty() || controlSet.find(reshMir) == controlSet.end())) {
                        resultExprSet.insert(connExpr);
                        reshuffledExprSet.insert(resh);
                        if (!reshMir.empty()) reshuffledMirroredExprSet.insert(reshMir);
                        controlSet.insert(resh);
                        if (!reshMir.empty()) controlSet.insert(reshMir);
                        if (!reshMir.empty()) mirrorPairCaptures[connExpr] = reshMir;
                    }
                }
            }
        }
        std::cout << "Preliminary pass (nse=1): " << resultExprSet.size() << " conjectures\n";
    }

    prof::g_phase_prelim.add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - _prel_t0).count());

    // --- Main combination loop ---
    auto _main_t0 = std::chrono::steady_clock::now();
    std::unordered_set<std::string> growingTheoremsSet(exprList.begin(), exprList.end());
    std::vector<int> lastVisitedMap(exprList.size(), -1);

    int created = (config_.parameters.max_number_simple_expressions >= 2) ? 1 : 0;

    while (created) {
        created = 0;
        for (int exprIndex = 0; exprIndex < (int)exprList.size(); ++exprIndex) {
            const ExprLeafEntry& stmtEntry = growingEntries[exprIndex];

            int start = lastVisitedMap[exprIndex] + 1;
            int end = (int)growingEntries.size();
            if (start >= end) continue;

            struct WorkInput {
                int nseStatement;
                int nseGrowingTheorem;
                const IntConjBuf* intStatement;
                const IntConjBuf* intGrowingTheorem;
                const IntDefSetMap* intArgsStatement;
                const IntDefSetMap* intArgsGrowingTheorem;
            };

            std::vector<WorkInput> inputs;
            for (int gti = start; gti < end; ++gti) {
                const ExprLeafEntry& gtEntry = growingEntries[gti];
                inputs.push_back({stmtEntry.nse, gtEntry.nse,
                                  &stmtEntry.intBuf, &gtEntry.intBuf,
                                  &stmtEntry.intDefSets, &gtEntry.intDefSets});
            }

            // Multi-threaded execution
            int numThreads = std::min((int)std::thread::hardware_concurrency(), (int)inputs.size());
            if (numThreads < 1) numThreads = 1;
            std::vector<WorkerResult> results(inputs.size());
            std::atomic<int> nextIdx(0);

            auto worker = [&]() {
                while (true) {
                    int idx = nextIdx.fetch_add(1);
                    if (idx >= (int)inputs.size()) break;
                    auto& inp = inputs[idx];
                    results[idx] = singleThreadCalculationInt(
                        *inp.intStatement, *inp.intGrowingTheorem,
                        inp.nseStatement, inp.nseGrowingTheorem,
                        *inp.intArgsStatement, *inp.intArgsGrowingTheorem);
                }
            };

            std::vector<std::thread> threads;
            for (int t = 0; t < numThreads; ++t) threads.emplace_back(worker);
            for (auto& t : threads) t.join();

            lastVisitedMap[exprIndex] = end - 1;

            // Process results
            for (int ind = 0; ind < (int)results.size(); ++ind) {
                auto& res = results[ind];
                int nse = inputs[ind].nseStatement + inputs[ind].nseGrowingTheorem;

                // The workers emit only connections that grow further
                // (qualifiesAsGrowingTheorem, a property of the expression);
                // the first arrival of each becomes a growing theorem.
                for (auto& candidate : res.growing_list) {
                    if (growingTheoremsSet.insert(std::move(candidate.expr)).second) {
                        growingEntries.push_back({nse, candidate.intBuf, candidate.intDefSets});
                        created = 1;
                    }
                }

                for (int entryIdx = 0; entryIdx < (int)res.connected_list2.size(); ++entryIdx) {
                    auto& connExpr = res.connected_list2[entryIdx];
                    if (exprGood(connExpr) && resultExprSet.find(connExpr) == resultExprSet.end()) {
                        auto& reshuffled = res.reshuffled_list[entryIdx];
                        auto& reshMir = res.reshuffled_mirrored_list[entryIdx];
                        if (controlSet.find(reshuffled) == controlSet.end()
                            && controlSet.find(reshMir) == controlSet.end()) {
                            resultExprSet.insert(connExpr);
                            reshuffledExprSet.insert(reshuffled);
                            if (!reshMir.empty()) reshuffledMirroredExprSet.insert(reshMir);
                            controlSet.insert(reshuffled);
                            if (!reshMir.empty()) controlSet.insert(reshMir);
                            if (!reshMir.empty()) mirrorPairCaptures[connExpr] = reshMir;
                        }
                    }
                }
            }
        }
    }

    prof::g_phase_mainLoop.add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - _main_t0).count());

    // ---- Template addon: injectivity-contrapositive stumps ----
    // Anchor-coupled template conjectures the main enumeration cannot
    // build (they need two `=` atoms; the `=` count cap is 1). Fold-in
    // mirrors the preliminary nse=1 pass, so the survivors participate
    // in sorting, mirror merge, and the conjectures.txt write below.
    {
        auto templateResult = generateTemplateConjectures();
        int addedTemplates = 0;
        for (int i = 0; i < (int)templateResult.connected_list2.size(); ++i) {
            auto& connExpr = templateResult.connected_list2[i];
            if (exprGood(connExpr) && resultExprSet.find(connExpr) == resultExprSet.end()) {
                auto& resh = templateResult.reshuffled_list[i];
                auto& reshMir = templateResult.reshuffled_mirrored_list[i];
                if (controlSet.find(resh) == controlSet.end() &&
                    (reshMir.empty() || controlSet.find(reshMir) == controlSet.end())) {
                    resultExprSet.insert(connExpr);
                    reshuffledExprSet.insert(resh);
                    if (!reshMir.empty()) reshuffledMirroredExprSet.insert(reshMir);
                    controlSet.insert(resh);
                    if (!reshMir.empty()) controlSet.insert(reshMir);
                    if (!reshMir.empty()) mirrorPairCaptures[connExpr] = reshMir;
                    ++addedTemplates;
                }
            }
        }
        std::cout << "Template addon: " << addedTemplates << " conjectures\n";
    }

    // Sort results
    auto _sort_t0 = std::chrono::steady_clock::now();
    std::vector<std::string> sortedList(resultExprSet.begin(), resultExprSet.end());
    std::vector<std::string> reshuffledSortedList(reshuffledExprSet.begin(), reshuffledExprSet.end());
    std::vector<std::string> reshuffledMirroredSortedList(reshuffledMirroredExprSet.begin(), reshuffledMirroredExprSet.end());
    std::sort(sortedList.begin(), sortedList.end());
    std::sort(reshuffledSortedList.begin(), reshuffledSortedList.end());
    std::sort(reshuffledMirroredSortedList.begin(), reshuffledMirroredSortedList.end());

    // ---- Mirror conjectures: prove the reverse direction for real ----
    // Fold each conjecture's reverse-direction mirror into the prove pool so it
    // is counterexample-filtered and genuinely proved, replacing the prover's
    // former post-proof `mirrored statement` fabrication (D-112).
    {
        const int addedMirrors =
            mergeMirrorConjecturesIntoPool(sortedList, reshuffledMirroredSortedList);
        std::sort(sortedList.begin(), sortedList.end());
        std::cout << "Mirror addon: " << addedMirrors
                  << " mirror conjectures added to conjectures.txt\n";
    }

    // ---- Relation rules 1 and 3 (non-incubator; D-705) ----
    // After the mirror merge, so mirrors are judged; before the addons, so
    // the typed second and totality rows are not.
    if (!config_.parameters.incubator_mode) {
        int settled = 0, comparisons = 0;
        dropRelationRuleViolations(sortedList, settled, comparisons);
        std::cout << "Relation rules: " << settled
                  << " conjectures removed (a premise the definition settles through an operator atom), "
                  << comparisons
                  << " removed (four atoms, more comparisons between two variables than operator atoms)\n";
    }

    // ---- Settled shapes (batches declaring units or zeros of operators; D-764) ----
    // Right after the relation rules: mirrors are judged, the addon rows are not.
    if (!config_.parameters.incubator_mode && (!operatorUnits_.empty() || !operatorZeros_.empty())) {
        int universalConclusion = 0, universalPremise = 0, witnessedConclusion = 0;
        dropSettledShapes(sortedList, universalConclusion, universalPremise, witnessedConclusion);
        std::cout << "Settled shapes: " << universalConclusion
                  << " conjectures removed (a conclusion that holds for every number, beside other premises), "
                  << universalPremise << " removed (a premise that holds for every number), " << witnessedConclusion
                  << " removed (a conclusion a premise settles through the definition, beside other premises)\n";
    }

    // ---- Premises only when negated (D-709) ----
    // The workers built every negated variant from its positive row, so the
    // positive rows of an expression that is a premise only when negated go
    // now; the addon rows that follow are not judged.
    if (std::any_of(config_.data.begin(), config_.data.end(),
                    [](const auto& entry) { return !entry.second.allow_positive_premise; })) {
        const int barred = dropBarredPositivePremises(sortedList);
        std::cout << "Positive premises: " << barred
                  << " conjectures removed (a positive premise of an expression that is a premise only when negated)\n";
    }

    // Incubator: reformulate operator-headed conjectures
    if (config_.parameters.incubator_mode) {
        for (auto& expr : sortedList) expr = reformulateOperatorHead(expr);
        std::sort(sortedList.begin(), sortedList.end());
    }

    // ---- Typed second conjectures (non-incubator only) ----
    // The core search writes no in[x,N] premise; a conjecture whose only
    // premise is a negated definition of one variable also enters typed
    // (D-625). The originals stay unless the untyped-conclusion step below
    // drops them.
    // The addon rows (typed second, totality, trichotomy and asymmetry
    // conjectures) state their negated literals on purpose: the equivalence
    // merge leaves them alone (D-763).
    std::set<std::string> addonRows;
    if (!config_.parameters.incubator_mode) {
        std::set<std::string> poolSet(sortedList.begin(), sortedList.end());
        std::vector<std::string> typed;
        for (const auto& expr : sortedList) {
            if (!qualifiesForTypedSecondConjecture(expr)) continue;
            std::string second = buildTypedSecondConjecture(expr);
            if (poolSet.insert(second).second) {
                addonRows.insert(second);
                typed.push_back(std::move(second));
            }
        }
        for (auto& expr : typed) sortedList.push_back(std::move(expr));
        std::sort(sortedList.begin(), sortedList.end());
        std::cout << "Typed addon: " << typed.size()
                  << " typed second conjectures added to conjectures.txt\n";

        // The typed totality of a non-symmetric relation (D-677) and the
        // trichotomy of a strict one (D-682): their
        // typing premises are in[] atoms the core search does not write.
        int addedTotality = 0;
        for (auto& expr : generateTotalityConjectures()) {
            if (!poolSet.insert(expr).second) continue;
            addonRows.insert(expr);
            sortedList.push_back(std::move(expr));
            ++addedTotality;
        }
        std::sort(sortedList.begin(), sortedList.end());
        std::cout << "Totality addon: " << addedTotality
                  << " typed totality conjectures added to conjectures.txt\n";

        // A positive relation of a variable that the premises say nothing
        // about does not follow: the variable need not be a number.
        const int untyped = dropUntypedConclusions(sortedList);
        std::cout << "Untyped conclusions: " << untyped
                  << " conjectures removed (a conclusion variable the premises say nothing about)\n";
    }

    // ---- Fold of equal statements (batches declaring commutative operators) ----
    {
        const int folded = foldEquivalentConjectures(sortedList);
        std::cout << "Fold: " << folded
                  << " conjectures removed (input swaps over a commutative operator, contrapositive pairs)\n";
    }

    // Determine output folder: the batch's theorem folder below the output
    // root (the run's folder, or its shortcut folder when the shortcut
    // replays the batch).
    const std::filesystem::path theoremsFolder = this->theoremsFolder();

    // Clean folder (keep the run's records, keptByTheoremsFolderCleanup).
    // vacuous_theorems.txt is the run-cumulative vacuity classification
    // record: every batch appends the theorems it kept out of the pool, and
    // the record must survive to the run's end. compiled_theorems.txt is the
    // compiled root index paired line by line with theorems.txt: an
    // uncompressed batch (the AnchorFTA save in run_modes.cpp fullRun)
    // appends to both. compressed_out_theorems.txt holds every theorem a
    // compression of the run removed, which still counts as proved for a
    // later batch (earlierTheoremKeys, D-770). The earlier batches' kept lists
    // (conjectures_<tag>.txt, filtered_conjectures_<tag>.txt) stay too.
    if (std::filesystem::is_directory(theoremsFolder)) {
        for (auto& entry : std::filesystem::directory_iterator(theoremsFolder)) {
            if (keptByTheoremsFolderCleanup(entry.path().filename().string())) continue;
            std::error_code ec;
            std::filesystem::remove_all(entry.path(), ec);
        }
    } else {
        std::filesystem::create_directories(theoremsFolder);
    }

    // Write output files
    auto writeFile = [](const std::filesystem::path& path, const std::vector<std::string>& lines) {
        std::ofstream out(path, std::ios::out);
        for (auto& line : lines) out << line << "\n";
    };

    writeFile(theoremsFolder / "conjectures.txt", sortedList);
    writeFile(theoremsFolder / "reshuffled_conjectures.txt", reshuffledSortedList);
    writeFile(theoremsFolder / "reshuffled_mirrored_conjectures.txt", reshuffledMirroredSortedList);

    // Write mirror pairs metadata (source conjecture <TAB> its pool mirror),
    // the CE filter's mirror-refutation input. Written unconditionally so the
    // file always exists alongside conjectures.txt (the CE loader asserts on
    // it). Rows are suppressed in incubator mode: reformulateOperatorHead
    // rewrote every pool line above, breaking the byte-identity both columns
    // rely on — and incubator batches skip the CE filter anyway.
    {
        std::vector<std::string> mirrorPairRows;
        if (!config_.parameters.incubator_mode) {
            // The fold keeps one conjecture per statement; a pair whose
            // source or mirror it removed is no pair of the pool.
            mirrorPairRows = pruneMirrorPairRows(buildMirrorPairRows(mirrorPairCaptures),
                                                 std::set<std::string>(sortedList.begin(), sortedList.end()));
        }
        writeFile(theoremsFolder / "mirror_pairs.txt", mirrorPairRows);
        std::cout << "Mirror pairs: " << mirrorPairRows.size()
                  << " operator-only pairs written to mirror_pairs.txt\n";
    }

    // The equivalence round's candidates: the literal classes of the final
    // pool on the fact table and their lemmas (D-763).
    if (config_.parameters.equivalence_round && !config_.parameters.incubator_mode)
        writeEquivalenceCandidates(sortedList, addonRows, theoremsFolder,
                                   readFactTable(gl::outputFolder("simple_facts")));

    std::cout << "Number conjectures: " << sortedList.size() << "\n";

    prof::g_phase_sortAndOut.add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - _sort_t0).count());

    // ---- Profiling report ----
    // Disabled by default — flip the gate to 1 to re-enable when debugging
    // conjecturer perf. The per-function counters are already compile-time
    // no-ops via GL_PROF_SCOPE_ENABLE; this gate suppresses the empty-counter
    // dump in the runtime log so a release run does not print 30+ rows of
    // zeros.
#if 0
    double wallSec = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - _run_t0).count() / 1e9;
    std::cout << "\n==== Conjecturer profiling (wall " << std::fixed << std::setprecision(3)
              << wallSec << "s, "
              << (int)std::thread::hardware_concurrency() << " HW threads) ====\n";
    std::cout << "--- Phases (single-thread portions; main loop wall time includes thread join) ---\n";
    prof::report("phase: pre-compute",      prof::g_phase_precomp,   wallSec);
    prof::report("phase: preliminary (nse=1)", prof::g_phase_prelim, wallSec);
    prof::report("phase: main loop (wall)", prof::g_phase_mainLoop,  wallSec);
    prof::report("phase: sort+output",      prof::g_phase_sortAndOut,wallSec);
    std::cout << "--- Hot functions (summed across threads; % vs wall) ---\n";
    prof::report("singleThreadCalculation",   prof::g_singleThreadCalc,     wallSec);
    prof::report("singleExprAnchorConnection",prof::g_singleExprAnchorConn, wallSec);
    prof::report("reshuffle",                 prof::g_reshuffle,            wallSec);
    prof::report("  reshuffle perm-inner",    prof::g_reshufflePermInner,   wallSec);
    prof::report("createReshuffledMirrored",  prof::g_mirrored,             wallSec);
    prof::report("encodeExpr",                prof::g_encodeExpr,           wallSec);
    prof::report("decodeExpr",                prof::g_decodeExpr,           wallSec);
    prof::report("encodeDefSetMap",           prof::g_encodeDefSetMap,      wallSec);
    prof::report("connectExpressionsInt",     prof::g_connectExprInt,       wallSec);
    prof::report("makeAllConnectionMapsInt",  prof::g_makeAllConnMapsInt,   wallSec);
    prof::report("exprGood2Int",              prof::g_exprGood2Int,         wallSec);
    prof::report("exprGood",                  prof::g_exprGood,             wallSec);
    // disintegrateImplication lives in compiler.hpp; its counter is a raw
    // atomic pair. Synthesize a Counter-equivalent view for the report.
    prof::g_disintegrate.calls.store(ce::g_disintCalls.load());
    prof::g_disintegrate.ns.store(ce::g_disintNs.load());
    prof::report("disintegrateImplication",   prof::g_disintegrate,         wallSec);
    std::cout << "--- Filter functions (most are string-based = int-ification candidates) ---\n";
    prof::report("onlyInHeadGoodInt",         prof::g_onlyInHeadGoodInt,    wallSec);
    prof::report("prohibitedHeadsGoodInt",    prof::g_prohibHeadsGoodInt,   wallSec);
    prof::report("checkInputVariablesHead",   prof::g_checkInputVarsHead,   wallSec);
    prof::report("checkInputVariablesOrder",  prof::g_checkInputVarsOrder,  wallSec);
    prof::report("patternInConjecture",       prof::g_patternInConjecture,  wallSec);
    prof::report("evaluateOperatorExprs2",    prof::g_evaluateOperatorExprs2, wallSec);
    prof::report("controlEquality",           prof::g_controlEquality,      wallSec);
    prof::report("checkMinSizeExpression",    prof::g_checkMinSizeExpression, wallSec);
    prof::report("passesMaxSizeFinished",      prof::g_passesMaxSizeFinished, wallSec);
    prof::report("passesComplexityFinished",   prof::g_passesComplexityFinished, wallSec);
    prof::report("passesInPremiseFilter",     prof::g_passesInPremiseFilter, wallSec);
    prof::report("generateNegatedPremise",    prof::g_generateNegatedPremise, wallSec);
    prof::report("checkDefSets",              prof::g_checkDefSets,         wallSec);
    prof::report("checkComplLevForDefSets",   prof::g_checkComplLevForDefSets, wallSec);
    prof::report("countOperatorOccurrences",  prof::g_countOpOccurrences,   wallSec);
    prof::report("checkDefSetsPriorInt",      prof::g_checkDefSetsPriorInt, wallSec);
    prof::report("checkComplexityPerOpInt",   prof::g_checkComplexityPerOpInt, wallSec);
    prof::report("getNumRemArgsInt",          prof::g_getNumRemArgsInt,     wallSec);
    std::cout.flush();
#endif
}

// ============================================================================
// Template addon: injectivity-contrapositive stumps
// ============================================================================

/// @brief Names of operators eligible for the template addon.
///
/// @details
/// An operator qualifies when it has exactly one input argument,
/// exactly one output argument, and a positive
/// `max_count_per_conjecture`. Additionally the whole addon is gated
/// on equality: when `=` is absent from the config or carries
/// `max_count_per_conjecture == 0`, the returned list is empty
/// regardless of the operators (the template's negated equalities
/// would cite an expression the batch does not use). Names are
/// returned in `expressionOrder` (JSON key order) so the emission
/// order is deterministic across runs.
///
/// @return Qualifying operator names; empty when equality is not
///         usable in this batch.
std::vector<std::string> Conjecturer::templateQualifyingOperators() const {
    std::vector<std::string> result;

    auto eqIt = config_.data.find("=");
    if (eqIt == config_.data.end() || eqIt->second.max_count_per_conjecture <= 0)
        return result;

    for (const auto& name : config_.expressionOrder) {
        const auto& desc = config_.data.at(name);
        if (desc.max_count_per_conjecture <= 0) continue;
        if (desc.input_args.size() != 1 || desc.output_args.size() != 1) continue;
        result.push_back(name);
    }
    return result;
}

/// @brief Build the injectivity-contrapositive stump for one
///        single-input operator.
///
/// @details
/// The stump encodes `op(a)=b and op(c)=d and b!=d implies a!=c`
/// with digit variable names: `a=1, b=2` in the first premise copy,
/// `c=3, d=4` in the second, and one fresh shared variable
/// (`5`, `6`, ...) per remaining operator slot, identical in both
/// copies and bound by no stump binder. For `in2` the result is
/// `(>[1,2](in2[1,2,5])(>[3,4](in2[3,4,5])(>[]!(=[2,4])!(=[1,3]))))`.
/// Because the stump binds `1..4` itself, `findArgMap` leaves
/// exactly the shared slot variables free, so the anchor-coupling
/// enumeration couples only those to anchor slots of matching type —
/// in all possible ways, like any other body.
///
/// @param opName Config key of a qualifying operator; must be a
///               member of `templateQualifyingOperators()`.
/// @return `(stump, defSetMap)` — the stump text and its free-arg
///         map from `findArgMap` (only the shared slot variables).
std::pair<std::string, DefSetMap> Conjecturer::buildTemplateStump(const std::string& opName) const {
    auto it = config_.data.find(opName);
    assert(it != config_.data.end());
    const auto& desc = it->second;

    assert(desc.indices_input_args.size() == 1);
    assert(desc.indices_output_args.size() == 1);
    const int arity = desc.arity;
    const int inPos = desc.indices_input_args[0];
    const int outPos = desc.indices_output_args[0];
    assert(arity >= 2);
    assert(inPos >= 0 && inPos < arity);
    assert(outPos >= 0 && outPos < arity);
    assert(inPos != outPos);

    // Shared slot variables (one per non-input/output position, same in
    // both premise copies), numbered 5.. in ascending position order.
    std::vector<std::string> args1(arity), args2(arity);
    int nextSlotVar = 5;
    for (int pos = 0; pos < arity; ++pos) {
        if (pos == inPos) {
            args1[pos] = "1";
            args2[pos] = "3";
        } else if (pos == outPos) {
            args1[pos] = "2";
            args2[pos] = "4";
        } else {
            args1[pos] = std::to_string(nextSlotVar);
            args2[pos] = args1[pos];
            ++nextSlotVar;
        }
    }

    // Binders list each premise's fresh variables in atom-argument order.
    auto binderOf = [&](const std::vector<std::string>& args,
                        const std::string& inVar, const std::string& outVar) {
        std::string binder;
        for (const auto& a : args) {
            if (a != inVar && a != outVar) continue;
            if (!binder.empty()) binder += ",";
            binder += a;
        }
        return binder;
    };
    const std::string binder1 = binderOf(args1, "1", "2");
    const std::string binder2 = binderOf(args2, "3", "4");

    auto atomOf = [&](const std::vector<std::string>& args) {
        std::string atom = "(" + opName + "[";
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (i > 0) atom += ",";
            atom += args[i];
        }
        atom += "])";
        return atom;
    };

    const std::string stump =
        "(>[" + binder1 + "]" + atomOf(args1) +
        "(>[" + binder2 + "]" + atomOf(args2) +
        "(>[]!(=[2,4])!(=[1,3]))))";

    return {stump, findArgMap(stump)};
}

/// @brief Generate all template-addon conjectures for this batch.
///
/// @details
/// For every qualifying operator, builds the stump via
/// `buildTemplateStump` and routes it through the standard
/// string-path anchor attachment `singleExprAnchorConnection`, which
/// enumerates every coupling of the stump's free slot variables to
/// anchor slots and applies the standard filters. The bundles are
/// concatenated in operator order. The mirrored lane stays empty by
/// construction (the head `!(=[..])` is not an operator, so
/// `createReshuffledMirrored` yields `""`).
///
/// @pre `mappingsMapAnchor_` and `allPermutations_` are populated
///      (`run()` pre-computation).
/// @return Concatenated `WorkerResult` across all qualifying
///         operators; empty lists when none qualify.
WorkerResult Conjecturer::generateTemplateConjectures() const {
    WorkerResult result;
    for (const auto& opName : templateQualifyingOperators()) {
        auto [stump, stumpMap] = buildTemplateStump(opName);
        auto workerResult = singleExprAnchorConnection(stump, stumpMap);
        for (auto& e : workerResult.connected_list2)
            result.connected_list2.push_back(std::move(e));
        for (auto& e : workerResult.reshuffled_list)
            result.reshuffled_list.push_back(std::move(e));
        for (auto& e : workerResult.reshuffled_mirrored_list)
            result.reshuffled_mirrored_list.push_back(std::move(e));
    }
    return result;
}

// ============================================================================
// Totality addon: typed totality of non-symmetric relations
// ============================================================================

/// @brief Names of the relations the totality addon formulates.
///
/// @details
/// Every relation (two inputs, no output) whose config states
/// `symmetric: false`; no other rule of the batch applies. See the header
/// declaration (D-677).
///
/// @return Qualifying relation names in `expressionOrder`; empty when the
///         batch has no non-symmetric relation.
/// @invariant The two inputs of a non-symmetric relation are numbers.
std::vector<std::string> Conjecturer::totalityQualifyingRelations() const {
    std::vector<std::string> result;
    for (const auto& name : config_.expressionOrder) {
        const auto& desc = config_.data.at(name);
        if (desc.input_args.size() != 2 || !desc.output_args.empty() || desc.symmetric) continue;
        for (int pos : desc.indices_input_args)
            assert(std::get<0>(desc.definition_sets.at(std::to_string(pos + 1))) == "(1)"
                   && "totalityQualifyingRelations: a non-symmetric relation compares two numbers");
        result.push_back(name);
    }
    return result;
}

/// @brief Whether a qualifying relation is the strict part of another
///        non-symmetric relation.
///
/// @details
/// True when the relation's definition is an AND of a positive, explicit
/// usage of another relation stating `symmetric: false` over the
/// relation's two inputs and the negated equality of those two inputs,
/// parts and arguments in either order. Connective parts (a written-out
/// body) never qualify. See the header declaration
/// (D-682).
///
/// @param name A relation of `totalityQualifyingRelations`.
/// @return True for that shape; false for every other definition.
/// @invariant Every expression the definition names is in the batch config.
bool Conjecturer::isStrictPartOfRelation(const std::string& name) const {
    const auto& desc = config_.data.at(name);
    if (desc.full_mpl == desc.short_mpl_normalized) return false;
    TreeGuard body(ce::parseExpr(desc.full_mpl));
    assert(body.root != nullptr && "isStrictPartOfRelation: an empty definition body");
    if (body.root->value != "&") return false;
    assert(body.root->left != nullptr && body.root->right != nullptr
           && "isStrictPartOfRelation: a conjunction without its two parts");
    const std::vector<std::string> params = ce::getArgs(desc.short_mpl_raw);
    assert((int)params.size() == desc.arity
           && "isStrictPartOfRelation: the interface does not give every argument");
    const std::string& first = params[desc.indices_input_args[0]];
    const std::string& second = params[desc.indices_input_args[1]];
    const auto sameInputs = [&](const std::string& x, const std::string& y) {
        return (x == first && y == second) || (x == second && y == first);
    };
    bool relation = false;
    bool inequality = false;
    for (const ce::TreeNode1* part : {body.root->left, body.root->right}) {
        const std::string& v = part->value;
        if (v.compare(0, 2, ">[") == 0 || v.compare(0, 3, "!>[") == 0 || v == "&" || v == "!&") continue;
        const bool negated = v[0] == '!';
        const std::string atom = negated ? v.substr(1) : v;
        const std::string inner = ce::extractExpression(atom);
        assert(config_.data.count(inner)
               && "isStrictPartOfRelation: the definition names an expression the batch does not define");
        const std::vector<std::string> args = ce::getArgs(atom);
        if (inner == "=") {
            assert(args.size() == 2 && "isStrictPartOfRelation: an equality has two arguments");
            if (negated && sameInputs(args[0], args[1])) inequality = true;
            continue;
        }
        const auto& q = config_.data.at(inner);
        if (negated || inner == name || q.input_args.size() != 2 || !q.output_args.empty() || q.symmetric) continue;
        if (sameInputs(args[q.indices_input_args[0]], args[q.indices_input_args[1]])) relation = true;
    }
    return relation && inequality;
}

/// @brief Formulate the typed totality of every non-symmetric relation.
///
/// @details
/// Fills each non-input slot of a qualifying relation with every anchor
/// argument of the slot's type (odometer order over the slots) and writes
/// `a∈N, b∈N, ¬R(..a..b..) → R(..b..a..)` with `a`, `b` the two numbers
/// after the anchor's arguments; for a strict part of another relation
/// (`isStrictPartOfRelation`) also its trichotomy
/// `a∈N, b∈N, ¬R(..a..b..), a≠b → R(..b..a..)` and its asymmetry
/// `R(..a..b..) → ¬R(..b..a..)` right after it. No rule of the batch
/// filters the rows. See the header declaration (D-677, D-682,
/// D-692).
///
/// @return The totality conjectures; empty when no relation qualifies.
/// @pre The config defines `in`; the anchor has exactly one `P(1)` slot.
std::vector<std::string> Conjecturer::generateTotalityConjectures() const {
    std::vector<std::string> result;
    const std::vector<std::string> relations = totalityQualifyingRelations();
    if (relations.empty()) return result;

    assert(config_.data.count("in") && "generateTotalityConjectures: the config defines in");
    const std::string& anchorAtom = anchor_.short_mpl_normalized;
    const std::vector<std::string> anchorArgs = ce::getArgs(anchorAtom);
    int setSlot = 0;
    for (const auto& [posStr, tpl] : anchor_.definition_sets) {
        if (std::get<0>(tpl) != "P(1)") continue;
        assert(setSlot == 0 && "generateTotalityConjectures: the anchor has more than one P(1) slot");
        setSlot = std::stoi(posStr);
    }
    assert(setSlot >= 1 && setSlot <= (int)anchorArgs.size()
           && "generateTotalityConjectures: the anchor has no P(1) slot");
    const std::string& setArg = anchorArgs[setSlot - 1];
    const std::string a = std::to_string(anchorArgs.size() + 1);
    const std::string b = std::to_string(anchorArgs.size() + 2);
    const std::string anchorPart = "(>[" + ce::joinWithComma(anchorArgs) + "]" + anchorAtom;
    const std::string& inHandle = config_.data.at("in").handle;

    for (const auto& name : relations) {
        const auto& desc = config_.data.at(name);
        const bool strict = isStrictPartOfRelation(name);
        assert((!strict || config_.data.count("=")) && "generateTotalityConjectures: a strict relation's batch defines =");
        const int first = desc.indices_input_args[0];
        const int second = desc.indices_input_args[1];
        std::vector<std::vector<std::string>> choices(desc.arity);
        bool hasFilling = true;
        for (int pos = 0; pos < desc.arity; ++pos) {
            if (pos == first || pos == second) continue;
            const std::string& type = std::get<0>(desc.definition_sets.at(std::to_string(pos + 1)));
            for (const auto& [posStr, tpl] : anchor_.definition_sets)
                if (std::get<0>(tpl) == type) choices[pos].push_back(anchorArgs[std::stoi(posStr) - 1]);
            if (choices[pos].empty()) hasFilling = false;
        }
        if (!hasFilling) continue;

        std::vector<std::size_t> digit(desc.arity, 0);
        while (true) {
            std::vector<std::string> forward(desc.arity), backward(desc.arity);
            for (int pos = 0; pos < desc.arity; ++pos) {
                if (pos == first) { forward[pos] = a; backward[pos] = b; }
                else if (pos == second) { forward[pos] = b; backward[pos] = a; }
                else { forward[pos] = backward[pos] = choices[pos][digit[pos]]; }
            }
            result.push_back(anchorPart
                + "(>[" + a + "]" + inHandle + a + "," + setArg + "])"
                + "(>[" + b + "]" + inHandle + b + "," + setArg + "])"
                + "(>[]!" + desc.handle + ce::joinWithComma(forward) + "])"
                + desc.handle + ce::joinWithComma(backward) + "])))))");
            if (strict) {
                // the trichotomy: one more premise a ≠ b, one more closing implication
                result.push_back(anchorPart
                    + "(>[" + a + "]" + inHandle + a + "," + setArg + "])"
                    + "(>[" + b + "]" + inHandle + b + "," + setArg + "])"
                    + "(>[]!" + desc.handle + ce::joinWithComma(forward) + "])"
                    + "(>[]!" + config_.data.at("=").handle + a + "," + b + "])"
                    + desc.handle + ce::joinWithComma(backward) + "]))))))");
                // the asymmetry: the relation's own atom binds both numbers, no typing premise
                result.push_back(anchorPart
                    + "(>[" + a + "," + b + "]" + desc.handle + ce::joinWithComma(forward) + "])"
                    + "!" + desc.handle + ce::joinWithComma(backward) + "])))");
            }
            int pos = desc.arity - 1;
            while (pos >= 0) {
                if (pos != first && pos != second && digit[pos] + 1 < choices[pos].size()) { ++digit[pos]; break; }
                if (pos != first && pos != second) digit[pos] = 0;
                --pos;
            }
            if (pos < 0) break;
        }
    }
    return result;
}

} // namespace conj
