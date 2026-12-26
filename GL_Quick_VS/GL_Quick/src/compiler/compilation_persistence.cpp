/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "compilation_persistence.hpp"
#include "compilation_reuse.hpp"
#include "../compiler.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <fstream>
#include <string_view>

namespace gl {
namespace {

    /// @brief Append a JSON-escaped string (with enclosing quotes) matching
    ///        `nlohmann::json::dump(2)` byte-for-byte.
    /// @details Escapes `"`, `\`, `\b`, `\f`, `\n`, `\r`, `\t`, and ASCII control
    ///          bytes `< 0x20` as `\u00xx` lowercase hex; UTF-8 bytes `>= 0x80`
    ///          pass through raw.
    /// @param out Destination buffer appended in place.
    /// @param text Unescaped UTF-8 input bytes.
    /// @return None.
    void appendJsonString(std::string& out, std::string_view text) {
        static constexpr char kHex[] = "0123456789abcdef";
        out.push_back('"');
        std::size_t runStart = 0;
        for (std::size_t i = 0; i < text.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (c >= 0x20 && c != '"' && c != '\\') continue;
            if (i > runStart) out.append(text.data() + runStart, i - runStart);
            switch (c) {
            case '"':  out.append("\\\"", 2); break;
            case '\\': out.append("\\\\", 2); break;
            case '\b': out.append("\\b", 2);  break;
            case '\f': out.append("\\f", 2);  break;
            case '\n': out.append("\\n", 2);  break;
            case '\r': out.append("\\r", 2);  break;
            case '\t': out.append("\\t", 2);  break;
            default: {
                char esc[6] = { '\\', 'u', '0', '0', kHex[(c >> 4) & 0xF], kHex[c & 0xF] };
                out.append(esc, 6);
                break;
            }
            }
            runStart = i + 1;
        }
        if (text.size() > runStart) out.append(text.data() + runStart, text.size() - runStart);
        out.push_back('"');
    }

    /// @brief Append a JSON array of strings formatted at `indent` to match
    ///        `nlohmann::json::dump(2)`.
    /// @details Emits `[]` when @p items is empty, otherwise one quoted item per
    ///          line indented by `indent` plus two spaces.
    /// @param out Destination buffer appended in place.
    /// @param items String elements to format.
    /// @param indent Leading indentation at the enclosing key/bracket level.
    /// @return None.
    void appendJsonStringArray(std::string& out, const std::vector<std::string>& items, std::string_view indent) {
        if (items.empty()) {
            out.append("[]", 2);
            return;
        }
        out.append("[\n", 2);
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (i > 0) out.append(",\n", 2);
            out.append(indent);
            out.append("  ", 2);
            appendJsonString(out, items[i]);
        }
        out.push_back('\n');
        out.append(indent);
        out.push_back(']');
    }

    /// @brief Streaming SAX consumer building `LogicalEntity` records without
    ///        allocating an intermediate `nlohmann::json` DOM tree.
    /// @details Preserves all `loadGlBinary` defaults, missing-field assertions,
    ///          non-object/parse-error handling, and unknown-field skipping.
    struct GlBinarySaxHandler : public nlohmann::json_sax<nlohmann::json> {
        /// @brief Parser cursor states across nested `GL_binary_*.json` schemas.
        enum class State {
            BeforeRoot,
            TopObject,
            EntryObject,
            ElementsArray,
            ImplicationsArray,
            IntegrationArray,
            IntegrationObj,
            ConjRefObj,
            ConjRefRules,
            ConjRefPair,
            SupImplObj,
            SupRulesArray,
            SupComposedArray,
            ContraObj,
            ContraRules,
            ContraRuleObj,
            ContraSourcesArray,
            SkippingContainer
        };

        /// @brief Scratch record for one integration rule while streaming.
        struct IntegrationDraft {
            bool hasCompact = false;
            bool hasKind = false;
            bool hasCites = false;
            std::string compact;
            IntegrationRuleKind kind = IntegrationRuleKind::OneLevel;
            int32_t cites = 0;
        };

        /// @brief Scratch record for one contraposition template while streaming.
        struct ContraRuleDraft {
            bool hasSources = false;
            bool hasSource = false;
            bool hasReverse = false;
            ContrapositionTemplate rule;
        };

        /// @brief Scratch record for the active top-level operator entry.
        struct EntryDraft {
            std::string name;
            std::string category = "atomic";
            std::string signature;
            int arity = 0;
            std::string definedSet;
            std::vector<std::string> elements;
            bool hasImplications = false;
            std::vector<std::string> implications;
            bool hasIntegration = false;
            std::vector<IntegrationImplication> integrationImplications;
            bool hasCaseTable = false;
            bool caseTable = false;
            bool hasConjRef = false;
            bool hasConjRefVersion = false;
            int conjRefVersion = 0;
            bool hasConjRefPrepared = false;
            bool conjRefPrepared = false;
            bool hasConjRefRules = false;
            std::vector<std::pair<std::string, std::string>> conjRefRules;
            bool hasSup = false;
            bool hasSupVersion = false;
            int supVersion = 0;
            bool hasSupPrepared = false;
            bool supPrepared = false;
            bool hasSupAuxiliary = false;
            bool supAuxiliary = false;
            bool hasSupRules = false;
            std::vector<std::string> supRules;
            bool hasSupComposed = false;
            std::vector<std::string> supComposed;
            bool hasContra = false;
            bool hasContraVersion = false;
            int contraVersion = 0;
            bool hasContraPrepared = false;
            bool contraPrepared = false;
            bool hasContraAuxiliary = false;
            bool contraAuxiliary = false;
            bool hasContraRules = false;
            std::vector<ContrapositionTemplate> contraRules;
        };

        const std::filesystem::path& sourcePath;
        bool rootIsObject = true;
        bool parseFailed = false;
        State state = State::BeforeRoot;
        State skipReturnState = State::BeforeRoot;
        int skipDepth = 0;
        std::string currentKey;
        std::string entryKey;
        std::string subKey;
        std::string ruleKey;
        EntryDraft cur;
        IntegrationDraft curIntegration;
        ContraRuleDraft curContraRule;
        std::vector<std::string> curPair;
        std::vector<std::pair<std::string, LogicalEntity>> entries;

        /// @brief Bind the source file path for parse-error diagnostics.
        /// @details Stores only a reference to the caller's path for error logging.
        /// @param path Input JSON path reported on malformed syntax.
        /// @return Constructed SAX handler.
        explicit GlBinarySaxHandler(const std::filesystem::path& path)
            : sourcePath(path) {}

        /// @brief Begin skipping an unhandled nested object or array.
        /// @details Enters `SkippingContainer` at depth 1 and returns to @p returnState once balanced.
        /// @param returnState State restored when matching closing bracket fires.
        /// @return None.
        void beginSkipContainer(State returnState) {
            skipReturnState = returnState;
            skipDepth = 1;
            state = State::SkippingContainer;
        }

        /// @brief Record a non-object JSON root so `loadGlBinary` exits cleanly.
        /// @details Preserves DOM `if (!root.is_object()) return;` behavior without logging a parse error.
        /// @return Always true so SAX parsing completes without spurious error output.
        bool acceptNonObjectRoot() {
            rootIsObject = false;
            return true;
        }

        /// @brief Whether the current parser cursor requires a JSON string token.
        /// @details Covers string metadata fields and string-array element positions.
        /// @return True when any non-string token violates the schema contract.
        bool expectsStringToken() const {
            return (state == State::EntryObject
                    && (entryKey == "category" || entryKey == "signature" || entryKey == "definedSet"))
                || (state == State::IntegrationObj && (subKey == "compact" || subKey == "kind"))
                || (state == State::ContraRuleObj && (ruleKey == "source" || ruleKey == "reverse"))
                || state == State::ImplicationsArray
                || state == State::SupRulesArray
                || state == State::SupComposedArray
                || state == State::ContraSourcesArray
                || state == State::ConjRefPair;
        }

        /// @brief Whether the current parser cursor requires a JSON integer token.
        /// @details Covers integer metadata fields `arity`, `cites`, and `version`.
        /// @return True when a non-integer token violates the schema contract.
        bool expectsIntToken() const {
            return (state == State::EntryObject && entryKey == "arity")
                || (state == State::IntegrationObj && subKey == "cites")
                || ((state == State::ConjRefObj || state == State::SupImplObj || state == State::ContraObj)
                    && subKey == "version");
        }

        /// @brief Whether the current parser cursor requires a JSON Boolean token.
        /// @details Covers Boolean schema fields (`case_table`, `prepared`, `auxiliary`).
        /// @return True when a non-Boolean token violates the schema contract.
        bool expectsBoolToken() const {
            return (state == State::EntryObject && entryKey == "case_table")
                || (state == State::ConjRefObj && subKey == "prepared")
                || ((state == State::SupImplObj || state == State::ContraObj)
                    && (subKey == "prepared" || subKey == "auxiliary"));
        }

        /// @brief Whether the current parser cursor requires a JSON array token.
        /// @details Covers strict array fields (`implications`, `integration_implications`,
        ///          `rules`, `composed_rules`, `sources`) and `ConjRefRules` pair items.
        /// @return True when a non-array token violates the schema contract.
        bool expectsArrayToken() const {
            return (state == State::EntryObject
                    && (entryKey == "implications" || entryKey == "integration_implications"))
                || ((state == State::ConjRefObj || state == State::ContraObj) && subKey == "rules")
                || (state == State::SupImplObj && (subKey == "rules" || subKey == "composed_rules"))
                || (state == State::ContraRuleObj && ruleKey == "sources")
                || state == State::ConjRefRules;
        }

        /// @brief Whether the current parser cursor requires a JSON object token.
        /// @details Covers nested auxiliary sections (`conjunction_refutations`,
        ///          `supporting_implications`, `contraposition`) and element objects in
        ///          `IntegrationArray` and `ContraRules`.
        /// @return True when a non-object token violates the schema contract.
        bool expectsObjectToken() const {
            return (state == State::EntryObject
                    && (entryKey == "conjunction_refutations"
                        || entryKey == "supporting_implications"
                        || entryKey == "contraposition"))
                || state == State::IntegrationArray
                || state == State::ContraRules;
        }

        /// @brief Validate and finalize the active entry into `entries`.
        /// @details Asserts exact presence of `implications`, `integration_implications`,
        ///          `case_table`, and prepared auxiliary schemas before constructing `LogicalEntity`.
        /// @return None.
        void finalizeEntry() {
            const bool carriesDisintegrationSet =
                cur.category == "or" || cur.category == "existence";
            assert(cur.hasImplications == carriesDisintegrationSet
                && "loadGlBinary: \"implications\" present exactly for or and existence entries");
            const bool carriesIntegrationSet =
                cur.category == "and" || cur.category == "existence";
            assert(cur.hasIntegration == carriesIntegrationSet
                && "loadGlBinary: \"integration_implications\" present exactly for and and existence entries");

            LogicalEntity le(cur.category, cur.elements, cur.signature, cur.arity, cur.definedSet);
            le.implications = std::move(cur.implications);
            le.integrationImplications = std::move(cur.integrationImplications);
            if (cur.hasCaseTable) {
                assert(cur.category == "or" && "loadGlBinary: \"case_table\" on an entry that is no or");
                le.caseTable = cur.caseTable;
            }
            if (cur.hasConjRef) {
                assert(cur.hasConjRefVersion && cur.conjRefVersion == 1);
                assert(cur.hasConjRefPrepared);
                assert(cur.hasConjRefRules);
                le.conjunctionRefutationsPrepared = cur.conjRefPrepared;
                le.conjunctionRefutations = std::move(cur.conjRefRules);
            }
            if (cur.hasSup) {
                assert(cur.hasSupVersion && (cur.supVersion == 1 || cur.supVersion == 2));
                assert(cur.hasSupPrepared && cur.hasSupAuxiliary && cur.hasSupRules);
                le.supportingImplicationsPrepared = (cur.supVersion == 2) && cur.supPrepared;
                le.supportingImplicationAuxiliary = cur.supAuxiliary;
                le.supportingImplications = std::move(cur.supRules);
                if (cur.supVersion == 2) {
                    assert(cur.hasSupComposed);
                    le.composedSupportingImplications = std::move(cur.supComposed);
                }
                assert(le.composedSupportingImplications.empty()
                    || le.composedSupportingImplications.size() == le.supportingImplications.size());
            }
            if (cur.hasContra) {
                assert(cur.hasContraVersion && cur.contraVersion == 1);
                assert(cur.hasContraPrepared && cur.hasContraAuxiliary && cur.hasContraRules);
                le.contrapositionPrepared = cur.contraPrepared;
                le.contrapositionAuxiliary = cur.contraAuxiliary;
                le.contrapositives = std::move(cur.contraRules);
            }
            entries.emplace_back(std::move(cur.name), std::move(le));
        }

        /// @brief Consume a JSON `null` token in the active schema state.
        /// @details Fails on typed schema slots and treats top-level non-object roots cleanly.
        /// @return True to continue SAX parsing.
        bool null() override {
            assert(!expectsStringToken() && !expectsIntToken() && !expectsBoolToken()
                && !expectsArrayToken() && !expectsObjectToken()
                && "loadGlBinary: unexpected null token");
            if (state == State::BeforeRoot) return acceptNonObjectRoot();
            return true;
        }

        /// @brief Consume a JSON Boolean token in the active schema state.
        /// @details Assigns `case_table`, `prepared`, or `auxiliary` flags and asserts against wrong-type slots.
        /// @param val Parsed Boolean value.
        /// @return True to continue SAX parsing.
        bool boolean(bool val) override {
            assert(!expectsStringToken() && !expectsIntToken()
                && !expectsArrayToken() && !expectsObjectToken()
                && "loadGlBinary: unexpected boolean token");
            if (state == State::BeforeRoot) return acceptNonObjectRoot();
            if (state == State::EntryObject && entryKey == "case_table") {
                cur.hasCaseTable = true;
                cur.caseTable = val;
            } else if (state == State::ConjRefObj && subKey == "prepared") {
                cur.hasConjRefPrepared = true;
                cur.conjRefPrepared = val;
            } else if (state == State::SupImplObj) {
                if (subKey == "prepared") { cur.hasSupPrepared = true; cur.supPrepared = val; }
                else if (subKey == "auxiliary") { cur.hasSupAuxiliary = true; cur.supAuxiliary = val; }
            } else if (state == State::ContraObj) {
                if (subKey == "prepared") { cur.hasContraPrepared = true; cur.contraPrepared = val; }
                else if (subKey == "auxiliary") { cur.hasContraAuxiliary = true; cur.contraAuxiliary = val; }
            }
            return true;
        }

        /// @brief Assign a signed or unsigned integer token into the active schema field.
        /// @details Populates `arity`, `cites`, or auxiliary `version` after verifying the active cursor expects an integer.
        /// @param val Parsed 64-bit integer value.
        /// @return True to continue SAX parsing.
        bool handleInt(int64_t val) {
            assert(!expectsStringToken() && !expectsBoolToken()
                && !expectsArrayToken() && !expectsObjectToken()
                && "loadGlBinary: unexpected integer token");
            if (state == State::BeforeRoot) return acceptNonObjectRoot();
            if (state == State::EntryObject && entryKey == "arity") {
                cur.arity = static_cast<int>(val);
            } else if (state == State::IntegrationObj && subKey == "cites") {
                curIntegration.hasCites = true;
                curIntegration.cites = static_cast<int32_t>(val);
            } else if (state == State::ConjRefObj && subKey == "version") {
                cur.hasConjRefVersion = true;
                cur.conjRefVersion = static_cast<int>(val);
            } else if (state == State::SupImplObj && subKey == "version") {
                cur.hasSupVersion = true;
                cur.supVersion = static_cast<int>(val);
            } else if (state == State::ContraObj && subKey == "version") {
                cur.hasContraVersion = true;
                cur.contraVersion = static_cast<int>(val);
            }
            return true;
        }

        /// @brief Consume a signed JSON integer token via `handleInt`.
        /// @details Delegates directly to `handleInt` with schema checks intact.
        /// @param val Parsed signed integer token.
        /// @return True to continue SAX parsing.
        bool number_integer(number_integer_t val) override {
            return handleInt(static_cast<int64_t>(val));
        }

        /// @brief Consume an unsigned JSON integer token via `handleInt`.
        /// @details Delegates directly to `handleInt` with schema checks intact.
        /// @param val Parsed unsigned integer token.
        /// @return True to continue SAX parsing.
        bool number_unsigned(number_unsigned_t val) override {
            return handleInt(static_cast<int64_t>(val));
        }

        /// @brief Consume a floating-point JSON token in the active schema state.
        /// @details Fails on typed schema slots and marks non-object roots cleanly.
        /// @return True to continue SAX parsing.
        bool number_float(number_float_t, const string_t&) override {
            assert(!expectsStringToken() && !expectsIntToken() && !expectsBoolToken()
                && !expectsArrayToken() && !expectsObjectToken()
                && "loadGlBinary: unexpected float token");
            if (state == State::BeforeRoot) return acceptNonObjectRoot();
            return true;
        }

        /// @brief Consume a JSON string token into the active entry, array, or rule field.
        /// @details Moves string contents directly into scratch `EntryDraft` vectors/fields after schema verification.
        /// @param val Parsed mutable string value.
        /// @return True to continue SAX parsing.
        bool string(string_t& val) override {
            assert(!expectsIntToken() && !expectsBoolToken()
                && !expectsArrayToken() && !expectsObjectToken()
                && "loadGlBinary: unexpected string token");
            if (state == State::BeforeRoot) return acceptNonObjectRoot();
            switch (state) {
            case State::EntryObject:
                if (entryKey == "category") cur.category = std::move(val);
                else if (entryKey == "signature") cur.signature = std::move(val);
                else if (entryKey == "definedSet") cur.definedSet = std::move(val);
                break;
            case State::ElementsArray:
                cur.elements.push_back(std::move(val));
                break;
            case State::ImplicationsArray:
                cur.implications.push_back(std::move(val));
                break;
            case State::IntegrationObj:
                if (subKey == "compact") {
                    curIntegration.hasCompact = true;
                    curIntegration.compact = std::move(val);
                } else if (subKey == "kind") {
                    curIntegration.hasKind = true;
                    curIntegration.kind = integrationRuleKindFromName(val);
                }
                break;
            case State::ConjRefPair:
                curPair.push_back(std::move(val));
                break;
            case State::SupRulesArray:
                cur.supRules.push_back(std::move(val));
                break;
            case State::SupComposedArray:
                cur.supComposed.push_back(std::move(val));
                break;
            case State::ContraRuleObj:
                if (ruleKey == "source") {
                    curContraRule.hasSource = true;
                    curContraRule.rule.sourceRule = std::move(val);
                } else if (ruleKey == "reverse") {
                    curContraRule.hasReverse = true;
                    curContraRule.rule.reverseRule = std::move(val);
                }
                break;
            case State::ContraSourcesArray:
                curContraRule.rule.sources.push_back(std::move(val));
                break;
            default:
                break;
            }
            return true;
        }

        /// @brief Consume a JSON binary token in the active schema state.
        /// @details Fails on typed schema slots and marks non-object roots cleanly.
        /// @return True to continue SAX parsing.
        bool binary(binary_t&) override {
            assert(!expectsStringToken() && !expectsIntToken() && !expectsBoolToken()
                && !expectsArrayToken() && !expectsObjectToken()
                && "loadGlBinary: unexpected binary token");
            if (state == State::BeforeRoot) return acceptNonObjectRoot();
            return true;
        }

        /// @brief Transition state at the opening brace of a JSON object.
        /// @details Enters root, entry, auxiliary sub-object, rule-item, or unknown-container skipping state.
        /// @return True to continue SAX parsing.
        bool start_object(std::size_t) override {
            assert(!expectsStringToken() && !expectsIntToken()
                && !expectsBoolToken() && !expectsArrayToken()
                && "loadGlBinary: unexpected object token");
            switch (state) {
            case State::BeforeRoot:
                state = State::TopObject;
                return true;
            case State::TopObject:
                cur = EntryDraft{};
                cur.name = std::move(currentKey);
                state = State::EntryObject;
                return true;
            case State::EntryObject:
                if (entryKey == "conjunction_refutations") {
                    cur.hasConjRef = true;
                    state = State::ConjRefObj;
                } else if (entryKey == "supporting_implications") {
                    cur.hasSup = true;
                    state = State::SupImplObj;
                } else if (entryKey == "contraposition") {
                    cur.hasContra = true;
                    state = State::ContraObj;
                } else {
                    beginSkipContainer(State::EntryObject);
                }
                return true;
            case State::IntegrationArray:
                curIntegration = IntegrationDraft{};
                state = State::IntegrationObj;
                return true;
            case State::ContraRules:
                curContraRule = ContraRuleDraft{};
                state = State::ContraRuleObj;
                return true;
            case State::SkippingContainer:
                ++skipDepth;
                return true;
            default:
                beginSkipContainer(state);
                return true;
            }
        }

        /// @brief Record the active object key in the current parser cursor.
        /// @details Stores top-level operator names, entry field keys, sub-object keys, or contraposition-rule keys.
        /// @param val Parsed object key string.
        /// @return True to continue SAX parsing.
        bool key(string_t& val) override {
            switch (state) {
            case State::TopObject:          currentKey = std::move(val); break;
            case State::EntryObject:        entryKey = std::move(val); break;
            case State::IntegrationObj:
            case State::ConjRefObj:
            case State::SupImplObj:
            case State::ContraObj:          subKey = std::move(val); break;
            case State::ContraRuleObj:      ruleKey = std::move(val); break;
            default: break;
            }
            return true;
        }

        /// @brief Transition state at the closing brace of a JSON object.
        /// @details Finalizes top-level entries, integration items, contraposition rows, or decrements container skip depth.
        /// @return True to continue SAX parsing.
        bool end_object() override {
            switch (state) {
            case State::TopObject:
                state = State::BeforeRoot;
                return true;
            case State::EntryObject:
                finalizeEntry();
                state = State::TopObject;
                return true;
            case State::IntegrationObj:
                assert(curIntegration.hasCompact && curIntegration.hasKind && curIntegration.hasCites
                    && "loadGlBinary: integration_implications item missing field");
                cur.integrationImplications.push_back(IntegrationImplication{
                    std::move(curIntegration.compact), curIntegration.kind, curIntegration.cites });
                state = State::IntegrationArray;
                return true;
            case State::ConjRefObj:
                state = State::EntryObject;
                return true;
            case State::SupImplObj:
                state = State::EntryObject;
                return true;
            case State::ContraObj:
                state = State::EntryObject;
                return true;
            case State::ContraRuleObj:
                assert(curContraRule.hasSources && curContraRule.hasSource && curContraRule.hasReverse);
                assert(!curContraRule.rule.sources.empty());
                cur.contraRules.push_back(std::move(curContraRule.rule));
                state = State::ContraRules;
                return true;
            case State::SkippingContainer:
                if (--skipDepth == 0) state = skipReturnState;
                return true;
            default:
                return true;
            }
        }

        /// @brief Transition state at the opening bracket of a JSON array.
        /// @details Enters element, implication, integration, auxiliary rule, or unknown-container skipping state after schema verification.
        /// @return True to continue SAX parsing.
        bool start_array(std::size_t) override {
            assert(!expectsStringToken() && !expectsIntToken()
                && !expectsBoolToken() && !expectsObjectToken()
                && "loadGlBinary: unexpected array token");
            switch (state) {
            case State::BeforeRoot:
                rootIsObject = false;
                beginSkipContainer(State::BeforeRoot);
                return true;
            case State::EntryObject:
                if (entryKey == "elements") state = State::ElementsArray;
                else if (entryKey == "implications") {
                    cur.hasImplications = true;
                    state = State::ImplicationsArray;
                } else if (entryKey == "integration_implications") {
                    cur.hasIntegration = true;
                    state = State::IntegrationArray;
                } else {
                    beginSkipContainer(State::EntryObject);
                }
                return true;
            case State::ConjRefObj:
                if (subKey == "rules") {
                    cur.hasConjRefRules = true;
                    state = State::ConjRefRules;
                } else {
                    beginSkipContainer(State::ConjRefObj);
                }
                return true;
            case State::ConjRefRules:
                curPair.clear();
                state = State::ConjRefPair;
                return true;
            case State::SupImplObj:
                if (subKey == "rules") {
                    cur.hasSupRules = true;
                    state = State::SupRulesArray;
                } else if (subKey == "composed_rules") {
                    cur.hasSupComposed = true;
                    state = State::SupComposedArray;
                } else {
                    beginSkipContainer(State::SupImplObj);
                }
                return true;
            case State::ContraObj:
                if (subKey == "rules") {
                    cur.hasContraRules = true;
                    state = State::ContraRules;
                } else {
                    beginSkipContainer(State::ContraObj);
                }
                return true;
            case State::ContraRuleObj:
                if (ruleKey == "sources") {
                    curContraRule.hasSources = true;
                    state = State::ContraSourcesArray;
                } else {
                    beginSkipContainer(State::ContraRuleObj);
                }
                return true;
            case State::SkippingContainer:
                ++skipDepth;
                return true;
            default:
                beginSkipContainer(state);
                return true;
            }
        }

        /// @brief Transition state at the closing bracket of a JSON array.
        /// @details Validates two-string pairs in `ConjRefPair`, pops back to enclosing schema state, or decrements container skip depth.
        /// @return True to continue SAX parsing.
        bool end_array() override {
            switch (state) {
            case State::ElementsArray:
            case State::ImplicationsArray:
            case State::IntegrationArray:
                state = State::EntryObject;
                return true;
            case State::ConjRefRules:
                state = State::ConjRefObj;
                return true;
            case State::ConjRefPair:
                assert(curPair.size() == 2 && "loadGlBinary: conjunction_refutations rule must be a pair");
                cur.conjRefRules.emplace_back(std::move(curPair[0]), std::move(curPair[1]));
                state = State::ConjRefRules;
                return true;
            case State::SupRulesArray:
            case State::SupComposedArray:
                state = State::SupImplObj;
                return true;
            case State::ContraRules:
                state = State::ContraObj;
                return true;
            case State::ContraSourcesArray:
                state = State::ContraRuleObj;
                return true;
            case State::SkippingContainer:
                if (--skipDepth == 0) state = skipReturnState;
                return true;
            default:
                return true;
            }
        }

        /// @brief Log syntax failures identically to DOM `loadGlBinary` and abort SAX parse cleanly.
        /// @details Records `parseFailed = true` so `loadGlBinary` returns without mutating `definitions`.
        /// @param ex Exception raised by `nlohmann::json::sax_parse`.
        /// @return False to stop parsing at first syntax error.
        bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception& ex) override {
            std::cerr << "[loadGlBinary] failed to parse " << sourcePath
                      << ": " << ex.what() << std::endl;
            parseFailed = true;
            return false;
        }
    };

} // namespace

/// @brief Bind the cooperating compilation components.
/// @details Construction stores references only; all bound objects outlive this component.
/// @param definitions Borrowed definitions component.
/// @param compilationReuse Borrowed compilationReuse component.
/// @param anchorID_ Borrowed anchorID_ component.
/// @return Constructed compilation component.
CompilationPersistence::CompilationPersistence(CompiledDefinitionRegistry& definitions, CompilationReuse& compilationReuse, const std::string& anchorID_)
    : definitions(definitions), compilationReuse(compilationReuse), anchorID_(anchorID_) {}
/// @brief Perform loadGlBinary using the registered definitions.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param jsonPath Input to this compilation operation.
/// @return None.
void CompilationPersistence::loadGlBinary(const std::filesystem::path& jsonPath) {
    namespace fs = std::filesystem;
    if (!fs::exists(jsonPath)) {
        return;  // first batch on a clean run; nothing to load.
    }

    std::string buffer;
    {
        std::ifstream f(jsonPath, std::ios::binary | std::ios::ate);
        if (!f.is_open()) {
            return;
        }
        const std::streamoff size = f.tellg();
        if (size > 0) {
            buffer.resize(static_cast<std::size_t>(size));
            f.seekg(0);
            f.read(buffer.data(), size);
            if (!f) return;
        }
    }

    GlBinarySaxHandler handler(jsonPath);
    nlohmann::json::sax_parse(buffer, &handler);
    if (handler.parseFailed || !handler.rootIsObject) {
        return;
    }

    const auto byName = [](const auto& a, const auto& b) { return a.first < b.first; };
    if (!std::is_sorted(handler.entries.begin(), handler.entries.end(), byName)) {
        std::stable_sort(handler.entries.begin(), handler.entries.end(), byName);
    }

    int loadedSpontaneous = 0;
    int loadedTotal = 0;
    int maxImpl = -1, maxExist = -1, maxAnd = -1, maxOr = -1;
    std::vector<std::string> loadedNamed;
    std::vector<std::string> loadedNumbered;

    auto hint = definitions.compiledExpressions.begin();
    for (std::size_t i = 0; i < handler.entries.size(); ++i) {
        if (i + 1 < handler.entries.size() && handler.entries[i + 1].first == handler.entries[i].first) {
            continue;  // DOM object parsing keeps the last value per duplicate key.
        }
        auto& kv = handler.entries[i];
        const std::string& name = kv.first;
        LogicalEntity& le = kv.second;
        const std::string category = le.category;

        // Always populate compiledExpressions so any read-side path
        // (e.g. encoded-expression resolution) sees the entry.
        hint = definitions.compiledExpressions.insert_or_assign(hint, name, std::move(le));
        ++hint;
        ++loadedTotal;

        // Logical categories participate in reuse; only generated spellings
        // seed numbered counters. Atomic predicates have no compound body.
        const bool isSpontaneous =
            (category == "implication") || (category == "existence")
            || (category == "or") || (category == "and");
        if (!isSpontaneous) continue;

        // Public logical predicates need the same normalized reuse identities
        // as fresh forced-name compilation, independently of counter seeding.
        if (!isNumberedCompilationName(name, category)) {
            loadedNamed.push_back(name);
            continue;
        }

        // Identify the prefix that matches the category and parse the
        // trailing integer. Names that don't fit (e.g. an anchor
        // mis-categorised to "and") are skipped for counter-seeding but
        // still appear in compiledExpressions.
        const std::string& prefix = category;  // implication / existence / or / and
        if (name.size() <= prefix.size() ||
            name.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        int n = -1;
        try {
            n = std::stoi(name.substr(prefix.size()));
        } catch (...) {
            continue;
        }
        if (n < 0) continue;

        if      (category == "implication" && n > maxImpl)  maxImpl  = n;
        else if (category == "existence"   && n > maxExist) maxExist = n;
        else if (category == "and"         && n > maxAnd)   maxAnd   = n;
        else if (category == "or"          && n > maxOr)    maxOr    = n;

        loadedNumbered.push_back(name);
        ++loadedSpontaneous;
    }

    if (maxImpl  >= 0) definitions.implCounter      = std::max(definitions.implCounter,      maxImpl  + 1);
    if (maxExist >= 0) definitions.existenceCounter = std::max(definitions.existenceCounter, maxExist + 1);
    if (maxAnd   >= 0) definitions.andCounter       = std::max(definitions.andCounter,       maxAnd   + 1);
    if (maxOr    >= 0) definitions.orCounter        = std::max(definitions.orCounter,        maxOr    + 1);

    loadCompilationState(jsonPath);
    // Install all definitions before deriving public reuse and retirement:
    // an existence key reads the numbered entities its chain applies, and a
    // key reads an alias application as its winner's. The public names
    // register first, each after the public names its body applies, which
    // decides every alias; then each numbered entry is keyed like a fresh
    // registration, by its body as the registry reads it under its category
    // (an implication and an existence with the same elements keep distinct
    // names), its canonical slots mapped to its own u_<i> signature slots.
    // Shared files omit atomic entries; splitCompilationKey uses source arities.
    compilationReuse.registerLoadedNamedCompilations(loadedNamed);
    for (const auto& name : loadedNumbered) compilationReuse.registerStoredCompilation(name, false);
    compilationReuse.finalizeCompilationReplacements();
    definitions.rebuildCompiledOrIndex();
    definitions.markCompiledExpressionsDirty();
    definitions.markStaticImageDirty();

#if 0
    std::cout << "[loadGlBinary] loaded " << loadedTotal << " entries ("
              << loadedSpontaneous << " spontaneous) from " << jsonPath
              << " — counters seeded: implCounter=" << definitions.implCounter
              << " existenceCounter=" << definitions.existenceCounter
              << " andCounter=" << definitions.andCounter
              << " orCounter=" << definitions.orCounter << std::endl;
#endif
}

/// @brief Serialize compiled definitions and their compilation-state sidecar.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param outDir Output directory for the batch registry.
/// @return None.
void CompilationPersistence::exportCompiledExpressionsJSON(const std::filesystem::path& outDir) {
    namespace fs = std::filesystem;
    fs::create_directories(outDir);

    fs::path outPath = outDir / ("GL_binary_" + anchorID_ + ".json");
    std::string out;
    if (definitions.compiledExpressions.empty()) {
        out = "{}";
    } else {
        out.reserve(definitions.compiledExpressions.size() * 640u + 64u);
        out += "{\n";
        bool firstEntry = true;
        for (const auto& kv : definitions.compiledExpressions) {
            const std::string& coreName = kv.first;
            const auto& compExpr = kv.second;
            if (!firstEntry) out += ",\n";
            firstEntry = false;

            out += "  ";
            appendJsonString(out, coreName);
            out += ": {\n    \"arity\": ";
            out += std::to_string(compExpr.arity);

            if (compExpr.caseTable) {
                assert(compExpr.category == "or"
                    && "exportCompiledExpressionsJSON: a case table that is no or");
                out += ",\n    \"case_table\": true";
            }

            out += ",\n    \"category\": ";
            appendJsonString(out, compExpr.category);

            if (compExpr.conjunctionRefutationsPrepared) {
                out += ",\n    \"conjunction_refutations\": {\n      \"prepared\": ";
                out += (compExpr.conjunctionRefutationsPrepared ? "true" : "false");
                out += ",\n      \"rules\": ";
                if (compExpr.conjunctionRefutations.empty()) {
                    out += "[]";
                } else {
                    out += "[\n";
                    for (std::size_t i = 0; i < compExpr.conjunctionRefutations.size(); ++i) {
                        if (i > 0) out += ",\n";
                        out += "        [\n          ";
                        appendJsonString(out, compExpr.conjunctionRefutations[i].first);
                        out += ",\n          ";
                        appendJsonString(out, compExpr.conjunctionRefutations[i].second);
                        out += "\n        ]";
                    }
                    out += "\n      ]";
                }
                out += ",\n      \"version\": 1\n    }";
            }

            if (compExpr.contrapositionPrepared || compExpr.contrapositionAuxiliary
                || !compExpr.contrapositives.empty()) {
                out += ",\n    \"contraposition\": {\n      \"auxiliary\": ";
                out += (compExpr.contrapositionAuxiliary ? "true" : "false");
                out += ",\n      \"prepared\": ";
                out += (compExpr.contrapositionPrepared ? "true" : "false");
                out += ",\n      \"rules\": ";
                if (compExpr.contrapositives.empty()) {
                    out += "[]";
                } else {
                    out += "[\n";
                    for (std::size_t i = 0; i < compExpr.contrapositives.size(); ++i) {
                        if (i > 0) out += ",\n";
                        const auto& row = compExpr.contrapositives[i];
                        out += "        {\n          \"reverse\": ";
                        appendJsonString(out, row.reverseRule);
                        out += ",\n          \"source\": ";
                        appendJsonString(out, row.sourceRule);
                        out += ",\n          \"sources\": ";
                        appendJsonStringArray(out, row.sources, "          ");
                        out += "\n        }";
                    }
                    out += "\n      ]";
                }
                out += ",\n      \"version\": 1\n    }";
            }

            out += ",\n    \"definedSet\": ";
            appendJsonString(out, compExpr.definedSet);

            out += ",\n    \"elements\": ";
            appendJsonStringArray(out, compExpr.elements, "    ");

            if (compExpr.category == "or" || compExpr.category == "existence") {
                out += ",\n    \"implications\": ";
                appendJsonStringArray(out, compExpr.implications, "    ");
            } else {
                assert(compExpr.implications.empty()
                    && "exportCompiledExpressionsJSON: a disintegration set outside or and existence");
            }

            if (compExpr.category == "and" || compExpr.category == "existence") {
                out += ",\n    \"integration_implications\": ";
                if (compExpr.integrationImplications.empty()) {
                    out += "[]";
                } else {
                    out += "[\n";
                    for (std::size_t i = 0; i < compExpr.integrationImplications.size(); ++i) {
                        if (i > 0) out += ",\n";
                        const IntegrationImplication& record = compExpr.integrationImplications[i];
                        out += "      {\n        \"cites\": ";
                        out += std::to_string(record.cites);
                        out += ",\n        \"compact\": ";
                        appendJsonString(out, record.compact);
                        out += ",\n        \"kind\": ";
                        appendJsonString(out, integrationRuleKindName(record.kind));
                        out += "\n      }";
                    }
                    out += "\n    ]";
                }
            } else {
                assert(compExpr.integrationImplications.empty()
                    && "exportCompiledExpressionsJSON: an integration set outside and and existence");
            }

            out += ",\n    \"signature\": ";
            appendJsonString(out, compExpr.signature);

            if (compExpr.supportingImplicationsPrepared || compExpr.supportingImplicationAuxiliary) {
                out += ",\n    \"supporting_implications\": {\n      \"auxiliary\": ";
                out += (compExpr.supportingImplicationAuxiliary ? "true" : "false");
                out += ",\n      \"composed_rules\": ";
                appendJsonStringArray(out, compExpr.composedSupportingImplications, "      ");
                out += ",\n      \"prepared\": ";
                out += (compExpr.supportingImplicationsPrepared ? "true" : "false");
                out += ",\n      \"rules\": ";
                appendJsonStringArray(out, compExpr.supportingImplications, "      ");
                out += ",\n      \"version\": 2\n    }";
            }

            out += "\n  }";
        }
        out += "\n}";
    }

    std::ofstream f(outPath.string().c_str());
    if (f.is_open()) {
        f.write(out.data(), static_cast<std::streamsize>(out.size()));
        f.close();
    }
    exportCompilationState(outDir);
}

/// @brief Restore monotone compiler counters and replacement metadata.
        ///
        /// @details A missing sidecar denotes the original registry format;
        /// registry-derived counters remain valid for that format. Present
        /// sidecars are strictly validated before their state is applied.
        /// @param registryPath Compiled registry whose sibling state is loaded.
        /// @return None.
void CompilationPersistence::loadCompilationState(const std::filesystem::path& registryPath) {
    const std::string filename = registryPath.filename().string();
    assert(filename.rfind("GL_binary_", 0) == 0);
    const auto path = registryPath.parent_path() / ("GL_compilation_state_" + filename.substr(10));
    if (!std::filesystem::exists(path)) return;
    std::ifstream input(path);
    assert(input.is_open());
    nlohmann::json state;
    input >> state;
    assert(state.is_object() && state.size() == 3);
    assert(state.at("schema").is_number_integer() && state.at("schema") == 1);
    assert(state.at("next_counters").is_object() && state.at("next_counters").size() == 4);
    assert(state.at("replacements").is_object());
    int* counters[] = {&definitions.implCounter, &definitions.existenceCounter, &definitions.andCounter, &definitions.orCounter};
    const char* categories[] = {"implication", "existence", "and", "or"};
    for (int index = 0; index < 4; ++index) {
        const auto& number = state.at("next_counters").at(categories[index]);
        assert(number.is_number_integer() && number.get<int>() >= 0);
        *counters[index] = std::max(*counters[index], number.get<int>());
    }
    for (const auto& item : state.at("replacements").items()) {
        const auto& record = item.value();
        assert(record.is_object() && record.size() == 2);
        assert(record.at("target").is_string() && !record.at("target").get<std::string>().empty());
        assert(record.at("arguments").is_array());
        assert(std::any_of(std::begin(categories), std::end(categories),
            [&](const char* category) { return isNumberedCompilationName(item.key(), category); }));
        for (const auto& position : record.at("arguments"))
            assert(position.is_number_integer() && position.get<int>() > 0);
        CompilationReplacement replacement{record.at("target").get<std::string>(),
                                           record.at("arguments").get<std::vector<int>>()};
        compilationReuse.restoreReplacement(item.key(), replacement);
    }
}

/// @brief Save the compiled registry's migration state and next counters.
        ///
        /// @details Emits schema 1 beside the existing unchanged registry JSON.
        /// Counters remain above all issued names, including removed names.
        /// @param outDir Registry output directory.
        /// @return None.
void CompilationPersistence::exportCompilationState(const std::filesystem::path& outDir) {
    nlohmann::json state = {{"schema", 1},
        {"next_counters", {{"implication", definitions.implCounter}, {"existence", definitions.existenceCounter},
                           {"and", definitions.andCounter}, {"or", definitions.orCounter}}},
        {"replacements", nlohmann::json::object()}};
    for (const auto& [name, replacement] : compilationReuse.replacements()) {
        state["replacements"][name] = {{"target", replacement.target}, {"arguments", replacement.arguments}};
    }
    std::ofstream output(outDir / ("GL_compilation_state_" + anchorID_ + ".json"));
    assert(output.is_open());
    output << state.dump(2) << '\n';
    output.flush();
    assert(output.good());
}

} // namespace gl
