/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "hardware_compiler.hpp"

#include "../compiler.hpp"
#include "../json.hpp"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <memory>
#include <set>
#include <system_error>

namespace gl {
namespace hardware {

/// @brief Whether a name is a reserved SystemVerilog keyword.
///
/// @details
/// Looks the name up in the keyword set of IEEE 1800-2017 Annex B, plus
/// `untyped` of IEEE 1800-2023, so that a name that is a keyword of either
/// edition is refused.
///
/// @param name The candidate name.
/// @return True when `name` is a keyword.
bool isSystemVerilogKeyword(const std::string& name) {
    static const std::set<std::string> keywords = {
        "accept_on", "alias", "always", "always_comb", "always_ff", "always_latch", "and", "assert",
        "assign", "assume", "automatic", "before", "begin", "bind", "bins", "binsof", "bit", "break",
        "buf", "bufif0", "bufif1", "byte", "case", "casex", "casez", "cell", "chandle", "checker",
        "class", "clocking", "cmos", "config", "const", "constraint", "context", "continue", "cover",
        "covergroup", "coverpoint", "cross", "deassign", "default", "defparam", "design", "disable",
        "dist", "do", "edge", "else", "end", "endcase", "endchecker", "endclass", "endclocking",
        "endconfig", "endfunction", "endgenerate", "endgroup", "endinterface", "endmodule",
        "endpackage", "endprimitive", "endprogram", "endproperty", "endspecify", "endsequence",
        "endtable", "endtask", "enum", "event", "eventually", "expect", "export", "extends", "extern",
        "final", "first_match", "for", "force", "foreach", "forever", "fork", "forkjoin", "function",
        "generate", "genvar", "global", "highz0", "highz1", "if", "iff", "ifnone", "ignore_bins",
        "illegal_bins", "implements", "implies", "import", "incdir", "include", "initial", "inout",
        "input", "inside", "instance", "int", "integer", "interconnect", "interface", "intersect",
        "join", "join_any", "join_none", "large", "let", "liblist", "library", "local", "localparam",
        "logic", "longint", "macromodule", "matches", "medium", "modport", "module", "nand",
        "negedge", "nettype", "new", "nexttime", "nmos", "nor", "noshowcancelled", "not", "notif0",
        "notif1", "null", "or", "output", "package", "packed", "parameter", "pmos", "posedge",
        "primitive", "priority", "program", "property", "protected", "pull0", "pull1", "pulldown",
        "pullup", "pulsestyle_ondetect", "pulsestyle_onevent", "pure", "rand", "randc", "randcase",
        "randsequence", "rcmos", "real", "realtime", "ref", "reg", "reject_on", "release", "repeat",
        "restrict", "return", "rnmos", "rpmos", "rtran", "rtranif0", "rtranif1", "s_always",
        "s_eventually", "s_nexttime", "s_until", "s_until_with", "scalared", "sequence", "shortint",
        "shortreal", "showcancelled", "signed", "small", "soft", "solve", "specify", "specparam",
        "static", "string", "strong", "strong0", "strong1", "struct", "super", "supply0", "supply1",
        "sync_accept_on", "sync_reject_on", "table", "tagged", "task", "this", "throughout", "time",
        "timeprecision", "timeunit", "tran", "tranif0", "tranif1", "tri", "tri0", "tri1", "triand",
        "trior", "trireg", "type", "typedef", "union", "unique", "unique0", "unsigned", "until",
        "until_with", "untyped", "use", "uwire", "var", "vectored", "virtual", "void", "wait",
        "wait_order", "wand", "weak", "weak0", "weak1", "while", "wildcard", "wire", "with",
        "within", "wor", "xnor", "xor"};
    return keywords.count(name) != 0;
}

/// @brief Whether a name has the form of a SystemVerilog simple identifier.
///
/// @details
/// The first character is an ASCII letter or `_`; every further character is
/// a letter, a digit, `_` or `$`. Keywords are not excluded here.
///
/// @param name The candidate name.
/// @return True when `name` is a simple identifier.
bool isSystemVerilogIdentifier(const std::string& name) {
    if (name.empty()) return false;
    const auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    if (!letter(name[0]) && name[0] != '_') return false;
    for (const char c : name) {
        if (!letter(c) && !(c >= '0' && c <= '9') && c != '_' && c != '$') return false;
    }
    return true;
}

/// @brief Whether an MPL name is `i0` or `i1`.
///
/// @details The anchor's names for 0 and 1; as definition parameters they are
/// the bit constants.
///
/// @param name An MPL name.
/// @return True for `i0` and `i1`.
bool isBitConstantName(const std::string& name) {
    return name == "i0" || name == "i1";
}

/// @brief The bit `i0` or `i1` stands for.
///
/// @details Asserts that the name is a bit constant name.
///
/// @param name `i0` or `i1`.
/// @return 0 for `i0`, 1 for `i1`.
int bitConstantValue(const std::string& name) {
    assert(isBitConstantName(name) && "bitConstantValue: i0 or i1");
    return name == "i1" ? 1 : 0;
}

/// @brief Whether a parsed node is a positive atom `name[args]`.
///
/// @details
/// `ce::parseExpr` stores an atom `(p[a,b])` as a leaf whose value is
/// `p[a,b]`; a negated atom's value starts with `!(`, a conjunction is `&`,
/// an implication starts with `>`, a negated conjunction or implication with
/// `!`.
///
/// @param node A node of a tree built by `ce::parseExpr`.
/// @return True for a leaf holding a positive atom.
bool isAtomNode(const ce::TreeNode1& node) {
    const std::string& value = node.value;
    return node.left == nullptr && node.right == nullptr && !value.empty() && value[0] != '!'
           && value[0] != '>' && value != "&";
}

/// @brief Whether a parsed node is a negated atom `!(name[args])`.
///
/// @details `ce::parseExpr` keeps the negated atom's full text, `!(p[a,b])`,
/// as the leaf's value.
///
/// @param node A node of a tree built by `ce::parseExpr`.
/// @return True for a leaf holding a negated atom.
bool isNegatedAtomNode(const ce::TreeNode1& node) {
    return node.left == nullptr && node.right == nullptr && node.value.rfind("!(", 0) == 0;
}

/// @brief The leaves of a conjunction tree, left to right.
///
/// @details
/// Descends through `&` nodes only; every other node is a leaf. A node that
/// is not a conjunction is its own single leaf.
///
/// @param node The tree's root.
/// @return The leaves in MPL order.
std::vector<const ce::TreeNode1*> conjunctionLeaves(const ce::TreeNode1& node) {
    if (node.value != "&") return {&node};
    assert(node.left != nullptr && node.right != nullptr && "conjunctionLeaves: a conjunction has two children");
    std::vector<const ce::TreeNode1*> leaves = conjunctionLeaves(*node.left);
    const std::vector<const ce::TreeNode1*> right = conjunctionLeaves(*node.right);
    leaves.insert(leaves.end(), right.begin(), right.end());
    return leaves;
}

/// @brief The positive MPL text of an atom or a negated atom.
///
/// @details
/// `(p[a,b])` for the atom `p[a,b]` and for the negated atom `!(p[a,b])`
/// alike: a structure's closing negation and a truth table's one-equality row
/// both state the positive atom.
///
/// @param node An atom or negated atom leaf (asserted).
/// @return The atom's text in parentheses.
std::string positiveAtomText(const ce::TreeNode1& node) {
    if (isAtomNode(node)) return "(" + node.value + ")";
    assert(isNegatedAtomNode(node) && "positiveAtomText: an atom or a negated atom");
    return "(" + node.value.substr(2, node.value.size() - 3) + ")";
}

// The MPL that types a word: (sequence[N,+,i0,n,W]) gives W one value at every index from i0 to n.
static const char* const kWordTyping = "sequence";
// The atomic MPL of a function value: (in2[x,y,f]) says f(x) = y.
static const char* const kFunctionValue = "in2";

/// @brief Whether a parsed body is an array: a conjunction with a universal
///        implication among its leaves.
///
/// @details
/// A structure's conjunction holds applications only; an array's holds word
/// typings and the cell clause, which is a universal implication
/// `(>[i,a]...)`. The first such leaf decides.
///
/// @param root A parsed definition body.
/// @return True for a conjunction root one of whose leaves starts with `>`.
/// @see HardwareCompiler::compileArray, conjunctionLeaves.
bool isArrayBody(const ce::TreeNode1& root) {
    if (root.value != "&") return false;
    for (const ce::TreeNode1* leaf : conjunctionLeaves(root)) {
        if (leaf->value.rfind(">", 0) == 0) return true;
    }
    return false;
}

/// @brief Read a definition file's interface-line parameters and its body.
///
/// @details
/// Reads line 1 and checks it with `ce::isMplInterfaceLine` (I-353), drops
/// its whitespace and splits the parameters with `ce::getArgs`; the body
/// comes from `ce::readTreeFromFile`, which checks the line again and strips
/// whitespace. Asserts on a missing file, a bad interface line and an empty
/// or repeated parameter.
///
/// @param folder The MPL folder.
/// @param name   The file stem.
/// @return Name, parameters and body.
MplDefinition readMplDefinition(const std::filesystem::path& folder, const std::string& name) {
    const std::filesystem::path path = folder / (name + ".mpl");
    std::ifstream in(path, std::ios::binary);
    assert(in.is_open() && "readMplDefinition: the definition file of an MPL of the folder opens");
    std::string firstLine;
    std::getline(in, firstLine);
    assert(ce::isMplInterfaceLine(firstLine, name)
           && "readMplDefinition: a definition file starts with its own interface line (I-353)");
    std::string compact;
    for (const char c : firstLine) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') compact.push_back(c);
    }
    MplDefinition definition;
    definition.name = name;
    definition.parameters = ce::getArgs(compact);
    const std::set<std::string> distinct(definition.parameters.begin(), definition.parameters.end());
    assert(distinct.size() == definition.parameters.size() && distinct.count(std::string()) == 0
           && "readMplDefinition: the interface line names distinct, nonempty parameters");
    definition.body = ce::readTreeFromFile(path);
    return definition;
}

/// @brief Read `interfaces.json` into one entry per MPL.
///
/// @details
/// Parses the file with nlohmann JSON, asserts format `gl-interfaces-1` and
/// one entry per MPL name, and keeps each slot's name, role and unique flag
/// and each entry's atomic flag (absent: not atomic).
///
/// @param folder The MPL folder.
/// @return The entries keyed by MPL name.
std::map<std::string, InterfaceEntry> readInterfaceTable(const std::filesystem::path& folder) {
    std::ifstream in(folder / "interfaces.json", std::ios::binary);
    assert(in.is_open() && "readInterfaceTable: the MPL folder has its interfaces.json");
    const nlohmann::json document = nlohmann::json::parse(in);
    assert(document.at("format") == "gl-interfaces-1" && "readInterfaceTable: interfaces.json has format gl-interfaces-1");
    std::map<std::string, InterfaceEntry> table;
    for (const nlohmann::json& item : document.at("interfaces")) {
        InterfaceEntry entry;
        entry.name = item.at("name").get<std::string>();
        entry.atomic = item.contains("atomic") && item.at("atomic").get<bool>();
        for (const nlohmann::json& arg : item.at("args")) {
            entry.slots.push_back(InterfaceSlot{arg.at("name").get<std::string>(), arg.at("role").get<std::string>(),
                                                arg.at("unique").get<bool>()});
        }
        const bool inserted = table.emplace(entry.name, entry).second;
        assert(inserted && "readInterfaceTable: interfaces.json has one entry per MPL");
        (void)inserted;
    }
    return table;
}

/// @brief Bind the compiler to its MPL folder and read the interface table.
///
/// @details Definition files are read later, on demand.
///
/// @param mplFolder The MPL folder.
HardwareCompiler::HardwareCompiler(const std::filesystem::path& mplFolder)
    : folder_(mplFolder),
      interfaces_(readInterfaceTable(mplFolder)),
      design_(),
      compiled_(),
      parameters_(),
      inProgress_(),
      used_(false) {
}

/// @brief Compile the top definition; catch the one exception type that
///        carries an unsupported construction.
///
/// @details
/// The design is returned only when every definition compiled. A
/// `HardwareCompileError` becomes the error result; nothing else is caught,
/// so a broken folder or a compiler bug still stops the process.
///
/// @param top The definition to compile.
/// @return The design or the error.
HardwareCompileResult HardwareCompiler::compile(const std::string& top) {
    assert(!used_ && "HardwareCompiler::compile: one compiler object compiles one top definition");
    used_ = true;
    const auto entry = interfaces_.find(top);
    assert(entry != interfaces_.end() && "HardwareCompiler::compile: the top definition is an MPL of the folder");
    design_.mplFolder = folder_.generic_u8string();
    design_.top = top;
    if (entry->second.atomic) {
        return HardwareCompileResult{false, HardwareDesign(), top,
                                     top + " is an atomic MPL, which has no hardware form"};
    }
    try {
        compileDefinition(top);
    } catch (const HardwareCompileError& error) {
        return HardwareCompileResult{false, HardwareDesign(), error.definition, error.message};
    }
    return HardwareCompileResult{true, design_, std::string(), std::string()};
}

/// @brief Compile one definition once, after its callees.
///
/// @details
/// A compiled definition returns its index (a cache hit; computing is the
/// other defined branch). Otherwise: module name check, `readMplDefinition`,
/// `ce::parseExpr` of the body (freed by `ce::deleteTree`); an array body
/// (`isArrayBody`) is compiled by `compileArray`, which chooses its ports
/// itself; any other body that applies an atomic MPL other than the equality
/// (`statementApplications`) is a specification and refused as no circuit,
/// naming the first such application; any other body gets `portsOf` (at
/// least one output), the
/// classification by the root node and the shape's compile; the module is
/// appended after its callees. `inProgress_` holds the chain
/// of definitions being compiled, which `instantiate` reads to refuse a cycle
/// of definitions before it calls this function.
///
/// @param name A non-atomic MPL of the folder.
/// @return The module's index in the design.
std::size_t HardwareCompiler::compileDefinition(const std::string& name) {
    const auto done = compiled_.find(name);
    if (done != compiled_.end()) return done->second;
    assert(std::find(inProgress_.begin(), inProgress_.end(), name) == inProgress_.end()
           && "compileDefinition: instantiate refuses a cycle of definitions before compiling its callee");
    if (!isSystemVerilogIdentifier(name)) {
        throw HardwareCompileError{name, "the module name " + name + " is not a SystemVerilog identifier"};
    }
    if (isSystemVerilogKeyword(name)) {
        throw HardwareCompileError{name, "the module name " + name + " is a SystemVerilog keyword"};
    }
    inProgress_.push_back(name);
    const MplDefinition definition = readMplDefinition(folder_, name);
    parameters_[name] = definition.parameters;
    HardwareModule module;
    module.name = name;
    module.kind = ModuleKind::Structural;
    const std::unique_ptr<ce::TreeNode1, void (*)(ce::TreeNode1*)> root(ce::parseExpr(definition.body), &ce::deleteTree);
    assert(root != nullptr && "compileDefinition: a definition body parses into a tree");
    const std::string& value = root->value;
    const bool array = isArrayBody(*root);
    if (!array) {
        const std::vector<std::string> statements = statementApplications(*root);
        if (!statements.empty()) {
            const std::string atomic = ce::extractExpression(statements.front());
            throw HardwareCompileError{name, name + " is a specification, a statement about circuits, not a circuit: its body "
                                                    "applies the atomic MPL " + atomic + " in " + statements.front()
                                                    + ", and a circuit applies MPLs of bits only; nothing is compiled to"
                                                      " hardware"};
        }
        module.ports = portsOf(definition);
        const bool hasOutput = std::any_of(module.ports.begin(), module.ports.end(),
                                           [](const HardwarePort& port) { return port.direction == PortDirection::Output; });
        if (!hasOutput) {
            throw HardwareCompileError{name, name + " has no output port; a module needs a parameter with the unique flag"};
        }
    }
    if (array) {
        module.kind = ModuleKind::Array;
        compileArray(definition, *root, module);
    } else if (value == "!&") {
        module.kind = ModuleKind::TruthTable;
        compileTruthTable(definition, *root, module);
    } else if (value.rfind("!>", 0) == 0 || value == "&" || isAtomNode(*root)) {
        module.kind = ModuleKind::Structural;
        compileStructure(definition, *root, module);
        checkConnectivity(name, module);
    } else {
        throw HardwareCompileError{name, "the body " + ce::treeToExpr(root.get())
                                             + " is neither a truth table (a disjunction of rows of equalities with i0 and i1)"
                                               " nor a structure (a conjunction of applications or an existence chain)"};
    }
    assert(!inProgress_.empty() && inProgress_.back() == name && "compileDefinition: the chain of open definitions nests");
    inProgress_.pop_back();
    design_.modules.push_back(module);
    compiled_[name] = design_.modules.size() - 1;
    return design_.modules.size() - 1;
}

/// @brief The applications of atomic MPLs other than the equality in a body,
///        in MPL order.
///
/// @details
/// Walks the parsed body depth first, left before right, and keeps the
/// positive text (`positiveAtomText`) of every atom or negated atom leaf
/// whose MPL the interface table marks atomic, except the equality `=`, the
/// one atomic MPL a circuit states: a truth table's rows are equalities of
/// ports with `i0` and `i1`. Membership, function values and arithmetic
/// (`in`, `in2`, `in3`) are statements about numbers or sets, which no gate
/// computes. A leaf naming an MPL the table lacks is not kept; `instantiate`
/// reports it. Binder nodes and connectives contribute only their children;
/// a child the parser left empty holds no application.
///
/// @param root A parsed definition body.
/// @return The applications, `(in3[a,b,t,+])` and the like, in MPL order;
///         empty when the body applies none.
/// @see compileDefinition — a non-array body with such an application is a
///      specification, not a circuit.
std::vector<std::string> HardwareCompiler::statementApplications(const ce::TreeNode1& root) const {
    std::vector<std::string> found;
    if (root.left == nullptr && root.right == nullptr) {
        if (!isAtomNode(root) && !isNegatedAtomNode(root)) return found;
        const std::string text = positiveAtomText(root);
        const std::string atom = ce::extractExpression(text);
        const auto entry = interfaces_.find(atom);
        if (entry != interfaces_.end() && entry->second.atomic && atom != "=") found.push_back(text);
        return found;
    }
    for (const ce::TreeNode1* child : {root.left, root.right}) {
        if (child == nullptr) continue;
        const std::vector<std::string> below = statementApplications(*child);
        found.insert(found.end(), below.begin(), below.end());
    }
    return found;
}

/// @brief Choose each parameter's port direction from the interface table.
///
/// @details
/// Asserts that the folder's interface entry names exactly the definition's
/// parameters (I-353). Skips `i0` / `i1`. For every other parameter the
/// direction comes first (role `input`; else the unique flag with role
/// `output` or none; else an unsupported construction), then the name
/// checks (identifier, no keyword).
///
/// @param definition A definition of the folder.
/// @return Its ports in parameter order.
std::vector<HardwarePort> HardwareCompiler::portsOf(const MplDefinition& definition) const {
    const auto entry = interfaces_.find(definition.name);
    assert(entry != interfaces_.end() && "portsOf: every MPL of the folder has its interfaces.json entry (I-353)");
    const std::vector<InterfaceSlot>& slots = entry->second.slots;
    assert(slots.size() == definition.parameters.size()
           && "portsOf: interfaces.json names exactly the interface line's parameters (I-353)");
    std::vector<HardwarePort> ports;
    for (std::size_t k = 0; k < slots.size(); ++k) {
        const std::string& parameter = definition.parameters[k];
        assert(slots[k].name == parameter && "portsOf: interfaces.json names exactly the interface line's parameters (I-353)");
        if (isBitConstantName(parameter)) continue;
        const std::string& role = slots[k].role;
        PortDirection direction = PortDirection::Input;
        if (role == "input") {
            direction = PortDirection::Input;
        } else if (slots[k].unique && (role == "output" || role.empty())) {
            direction = PortDirection::Output;
        } else {
            throw HardwareCompileError{definition.name,
                                       "the parameter " + parameter + " is no port: role " + (role.empty() ? std::string("none") : role)
                                           + ", unique " + (slots[k].unique ? "true" : "false")
                                           + "; an input port has role input, an output port the unique flag with role output or none"};
        }
        if (!isSystemVerilogIdentifier(parameter)) {
            throw HardwareCompileError{definition.name, "the port name " + parameter + " is not a SystemVerilog identifier"};
        }
        if (isSystemVerilogKeyword(parameter)) {
            throw HardwareCompileError{definition.name, "the port name " + parameter + " is a SystemVerilog keyword"};
        }
        ports.push_back(HardwarePort{parameter, direction});
    }
    return ports;
}

/// @brief Read the rows of a truth table and check that they form a total
///        function of the inputs.
///
/// @details
/// The rows are the conjunction-tree leaves of both children of the negated
/// conjunction root. A row is a negated conjunction (its leaves are its
/// elements) or a negated atom (its one element). Each element must be
/// `(=[p,K])` / `(=[K,p])` with exactly one side a constant parameter; the
/// other side must be a port, valued once per row. Then duplicate input
/// patterns and, when fewer than 2^n rows remain, the smallest missing input
/// pattern are reported.
///
/// @param definition The definition.
/// @param root       The parsed body, `!&`.
/// @param module     Receives the rows.
void HardwareCompiler::compileTruthTable(const MplDefinition& definition, const ce::TreeNode1& root,
                                         HardwareModule& module) const {
    assert(root.value == "!&" && root.left != nullptr && root.right != nullptr
           && "compileTruthTable: the root is a negated conjunction with two children");
    const std::string& name = definition.name;
    std::map<std::string, std::size_t> portPosition;
    std::vector<std::size_t> inputPositions;
    std::vector<std::size_t> outputPositions;
    for (std::size_t k = 0; k < module.ports.size(); ++k) {
        portPosition[module.ports[k].name] = k;
        if (module.ports[k].direction == PortDirection::Input) {
            inputPositions.push_back(k);
        } else {
            outputPositions.push_back(k);
        }
    }
    if (inputPositions.empty()) {
        throw HardwareCompileError{name, "a truth table needs at least one input port"};
    }
    const auto isConstantParameter = [&definition](const std::string& argument) {
        return isBitConstantName(argument)
               && std::find(definition.parameters.begin(), definition.parameters.end(), argument) != definition.parameters.end();
    };
    const auto inputText = [&module, &inputPositions](const std::vector<int>& values) {
        std::string text;
        for (std::size_t k = 0; k < inputPositions.size(); ++k) {
            if (k > 0) text += ", ";
            text += module.ports[inputPositions[k]].name + "=" + std::to_string(values[k]);
        }
        return text;
    };

    std::vector<const ce::TreeNode1*> rowNodes = conjunctionLeaves(*root.left);
    const std::vector<const ce::TreeNode1*> moreRows = conjunctionLeaves(*root.right);
    rowNodes.insert(rowNodes.end(), moreRows.begin(), moreRows.end());
    for (const ce::TreeNode1* rowNode : rowNodes) {
        const std::string rowText = ce::treeToExpr(rowNode);
        std::vector<std::string> elements;
        if (rowNode->value == "!&") {
            assert(rowNode->left != nullptr && rowNode->right != nullptr && "compileTruthTable: a conjunction has two children");
            std::vector<const ce::TreeNode1*> leaves = conjunctionLeaves(*rowNode->left);
            const std::vector<const ce::TreeNode1*> right = conjunctionLeaves(*rowNode->right);
            leaves.insert(leaves.end(), right.begin(), right.end());
            for (const ce::TreeNode1* leaf : leaves) {
                if (!isAtomNode(*leaf)) {
                    throw HardwareCompileError{name, "the row " + rowText + " holds " + ce::treeToExpr(leaf)
                                                         + ", which is not an equality of a parameter with i0 or i1"};
                }
                elements.push_back(positiveAtomText(*leaf));
            }
        } else if (isNegatedAtomNode(*rowNode)) {
            elements.push_back(positiveAtomText(*rowNode));
        } else {
            throw HardwareCompileError{name, "the disjunct " + rowText
                                                 + " of the truth table is not a negated row of equalities"};
        }
        std::vector<int> values(module.ports.size(), -1);
        for (const std::string& element : elements) {
            const std::string core = ce::extractExpression(element);
            const std::vector<std::string> arguments = ce::getArgs(element);
            if (core != "=" || arguments.size() != 2
                || isConstantParameter(arguments[0]) == isConstantParameter(arguments[1])) {
                throw HardwareCompileError{name, "the row " + rowText + " holds " + element
                                                     + ", which is not an equality of a parameter with i0 or i1"};
            }
            const bool constantFirst = isConstantParameter(arguments[0]);
            const std::string& port = constantFirst ? arguments[1] : arguments[0];
            const std::string& constant = constantFirst ? arguments[0] : arguments[1];
            const auto position = portPosition.find(port);
            if (position == portPosition.end()) {
                throw HardwareCompileError{name, "the row " + rowText + " holds " + element + ", but " + port
                                                     + " is not a port of " + name};
            }
            if (values[position->second] != -1) {
                throw HardwareCompileError{name, "the row " + rowText + " gives " + port + " two values"};
            }
            values[position->second] = bitConstantValue(constant);
        }
        TruthTableRow row;
        for (std::size_t k = 0; k < module.ports.size(); ++k) {
            if (values[k] == -1) {
                throw HardwareCompileError{name, "the row " + rowText + " gives no value to " + module.ports[k].name};
            }
        }
        for (const std::size_t position : inputPositions) row.inputs.push_back(values[position]);
        for (const std::size_t position : outputPositions) row.outputs.push_back(values[position]);
        row.mpl = rowText;
        module.rows.push_back(row);
    }

    std::map<std::vector<int>, std::size_t> seen;
    for (std::size_t r = 0; r < module.rows.size(); ++r) {
        const auto found = seen.find(module.rows[r].inputs);
        if (found != seen.end()) {
            throw HardwareCompileError{name, "the rows " + module.rows[found->second].mpl + " and " + module.rows[r].mpl
                                                 + " have the same inputs " + inputText(module.rows[r].inputs)};
        }
        seen.emplace(module.rows[r].inputs, r);
    }
    const std::size_t inputCount = inputPositions.size();
    const bool complete = inputCount < 64 && module.rows.size() == (std::size_t{1} << inputCount);
    if (!complete) {
        // Fewer than 2^n distinct rows: one of the patterns 0 .. rows leaves a gap.
        for (std::size_t pattern = 0; pattern <= module.rows.size(); ++pattern) {
            std::vector<int> bits(inputCount, 0);
            for (std::size_t j = 0; j < inputCount && j < 64; ++j) {
                bits[inputCount - 1 - j] = static_cast<int>((pattern >> j) & 1u);
            }
            if (seen.count(bits) == 0) {
                throw HardwareCompileError{name, "no row gives the inputs " + inputText(bits)
                                                     + "; a truth table gives every input combination one row"};
            }
        }
        assert(false && "compileTruthTable: fewer than 2^n distinct rows leave an input pattern out");
    }
}

/// @brief Collect a structure's witnesses and applications in MPL order and
///        instantiate each application.
///
/// @details
/// Walks the existence chain iteratively: at each implication node the binder
/// adds at most one witness (checked: not `i0` / `i1`, not a parameter, not
/// bound before, a legal non-keyword name), the premise adds its
/// applications, and the conclusion either continues the chain (`>`), closes
/// it with a negated conjunction or a negated application, or is an
/// unsupported construction. A root that is a conjunction tree or one
/// application has no witnesses. Every application remembers how many
/// witnesses are bound above it. After instantiation an instance name equal
/// to a port or wire is refused.
///
/// @param definition The definition.
/// @param root       The parsed body.
/// @param module     Receives wires and instances.
void HardwareCompiler::compileStructure(const MplDefinition& definition, const ce::TreeNode1& root,
                                        HardwareModule& module) {
    const std::string& name = definition.name;
    std::vector<std::pair<std::string, std::size_t>> applications;
    std::vector<std::string>& wires = module.wires;
    const auto addApplications = [&](const ce::TreeNode1& tree) {
        for (const ce::TreeNode1* leaf : conjunctionLeaves(tree)) {
            if (!isAtomNode(*leaf)) {
                throw HardwareCompileError{name, ce::treeToExpr(leaf) + " is not a positive application of an MPL"};
            }
            applications.emplace_back(positiveAtomText(*leaf), wires.size());
        }
    };
    const auto addWitness = [&](const std::string& binder) {
        const std::vector<std::string> bound = ce::getArgs(binder);
        if (bound.size() > 1) {
            throw HardwareCompileError{name, "the binder " + binder + " binds " + std::to_string(bound.size())
                                                 + " witnesses; an existence binds at most one witness per binder"};
        }
        if (bound.empty()) return;
        const std::string& witness = bound[0];
        if (isBitConstantName(witness)) {
            throw HardwareCompileError{name, "the witness " + witness + " has the name of a bit constant"};
        }
        if (std::find(definition.parameters.begin(), definition.parameters.end(), witness) != definition.parameters.end()) {
            throw HardwareCompileError{name, "the witness " + witness + " is also a parameter"};
        }
        if (std::find(wires.begin(), wires.end(), witness) != wires.end()) {
            throw HardwareCompileError{name, "the witness " + witness + " is bound twice"};
        }
        if (!isSystemVerilogIdentifier(witness)) {
            throw HardwareCompileError{name, "the wire name " + witness + " is not a SystemVerilog identifier"};
        }
        if (isSystemVerilogKeyword(witness)) {
            throw HardwareCompileError{name, "the wire name " + witness + " is a SystemVerilog keyword"};
        }
        wires.push_back(witness);
    };

    if (root.value.rfind("!>", 0) == 0) {
        const ce::TreeNode1* node = &root;
        while (true) {
            assert(node->left != nullptr && node->right != nullptr
                   && "compileStructure: an implication has a premise and a conclusion");
            addWitness(node->value);
            addApplications(*node->left);
            const ce::TreeNode1& rest = *node->right;
            if (rest.value.rfind(">", 0) == 0) {
                node = &rest;
                continue;
            }
            if (rest.value == "!&") {
                assert(rest.left != nullptr && rest.right != nullptr && "compileStructure: a conjunction has two children");
                addApplications(*rest.left);
                addApplications(*rest.right);
                break;
            }
            if (isNegatedAtomNode(rest)) {
                applications.emplace_back(positiveAtomText(rest), wires.size());
                break;
            }
            throw HardwareCompileError{name, "the existence chain continues with " + ce::treeToExpr(&rest)
                                                 + ", which is neither an implication (>[w](A)...)"
                                                   " nor the closing negation !(...) of applications"};
        }
    } else {
        addApplications(root);
    }

    std::map<std::string, int> instanceCounts;
    for (const auto& application : applications) {
        const std::vector<std::string> visibleWires(wires.begin(),
                                                    wires.begin() + static_cast<std::ptrdiff_t>(application.second));
        module.instances.push_back(instantiate(definition, visibleWires, application.first, instanceCounts));
    }
    for (const HardwareInstance& instance : module.instances) {
        const bool portName = std::any_of(module.ports.begin(), module.ports.end(),
                                          [&instance](const HardwarePort& port) { return port.name == instance.name; });
        if (portName || std::find(wires.begin(), wires.end(), instance.name) != wires.end()) {
            throw HardwareCompileError{name, "the instance " + instance.name + " of " + instance.mpl
                                                 + " has the name of a port or wire"};
        }
    }
}

/// @brief Compile an array definition: words typed by `sequence` and one
///        cell per index.
///
/// @details
/// The body is a conjunction whose leaves are, in any order:
/// - word typings `(sequence[N,+,i0,n,W])`: the parameter W is a word with
///   one bit at every index 0..n, n the top index parameter;
/// - long typings `(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))`: W reaches
///   one index further, 0..n+1, s the successor function;
/// - exactly one cell clause, a chain of implications whose premises are
///   function values: `(in2[i,a,W])` reads the word W at the cell's index
///   i (the first premise names the index), `(in2[i,j,s])` names the next
///   index j, `(in2[j,y,W])` reads W there; its conclusion applies one
///   module of bits to these values and to `i0` / `i1`.
/// The cell module is compiled first. A word the cell's outputs never
/// drive is an input word; a word driven at the cell's index over its
/// whole range 0..n is an output word; a word of range 0..n+1 driven at
/// the next index is split into the input bit `<W>_0` and the output word
/// of the indices 1..n+1. Every other pattern (two driving outputs, an
/// element outside the range, an element no cell drives, a cell reading
/// the element it drives, an unconnected word) is an unsupported
/// construction. A parameter must be a word, the top index, a constant
/// or one of the names the typings and the clause use for the number set,
/// the addition and the successor function.
///
/// @param definition The definition (its parameters).
/// @param root       The parsed body (`isArrayBody`).
/// @param module     Receives the ports, the words, the top index, the
///                   index variable and the cell.
/// @invariant The folder's interface entry names exactly the definition's
///            parameters (I-353, asserted).
/// @see isArrayBody, emitArrayBody.
void HardwareCompiler::compileArray(const MplDefinition& definition, const ce::TreeNode1& root,
                                    HardwareModule& module) {
    const std::string& name = definition.name;
    const auto entry = interfaces_.find(name);
    assert(entry != interfaces_.end() && "compileArray: every MPL of the folder has its interfaces.json entry (I-353)");
    assert(entry->second.slots.size() == definition.parameters.size()
           && "compileArray: interfaces.json names exactly the interface line's parameters (I-353)");
    (void)entry;
    const auto isParameter = [&definition](const std::string& text) {
        return std::find(definition.parameters.begin(), definition.parameters.end(), text) != definition.parameters.end();
    };
    // The number structure and the top index as the body names them; empty until first named.
    std::string setName;
    std::string plusName;
    std::string successorName;
    std::string top;
    const auto agree = [&name, &isParameter](std::string& held, const std::string& given, const std::string& what,
                                              const std::string& where) {
        if (!isParameter(given) || isBitConstantName(given)) {
            throw HardwareCompileError{name, where + " names " + given + " as " + what + ", which is no parameter for it"};
        }
        if (held.empty()) held = given;
        if (held != given) {
            throw HardwareCompileError{name, where + " names " + given + " as " + what + "; an earlier element names "
                                                 + held};
        }
    };
    std::map<std::string, int> highOf;  // word -> its last index minus the top index
    // A typing atom (sequence[N,+,i0,last,W]); `last` is the top index (bound empty) or the bound next index.
    const auto addTyping = [&](const std::string& atom, const std::string& bound, int high) {
        const std::vector<std::string> a = ce::getArgs(atom);
        if (a.size() != 5) {
            throw HardwareCompileError{name, "the typing " + atom + " has " + std::to_string(a.size())
                                                 + " arguments; a word typing is (sequence[N,+,i0,n,W])"};
        }
        agree(setName, a[0], "the number set", "the typing " + atom);
        agree(plusName, a[1], "the addition", "the typing " + atom);
        if (!isBitConstantName(a[2]) || bitConstantValue(a[2]) != 0 || !isParameter(a[2])) {
            throw HardwareCompileError{name, "the typing " + atom + " starts the word at " + a[2]
                                                 + "; a word starts at the index i0"};
        }
        if (bound.empty()) {
            agree(top, a[3], "the top index", "the typing " + atom);
        } else if (a[3] != bound) {
            throw HardwareCompileError{name, "the typing " + atom + " ends the word at " + a[3] + ", not at the bound index "
                                                 + bound};
        }
        const std::string& word = a[4];
        if (!isParameter(word) || isBitConstantName(word)) {
            throw HardwareCompileError{name, "the typing " + atom + " types " + word + ", which is no parameter"};
        }
        if (!highOf.emplace(word, high).second) {
            throw HardwareCompileError{name, "the word " + word + " is typed twice"};
        }
    };
    const ce::TreeNode1* clause = nullptr;
    for (const ce::TreeNode1* leaf : conjunctionLeaves(root)) {
        if (isAtomNode(*leaf)) {
            const std::string atom = positiveAtomText(*leaf);
            if (ce::extractExpression(atom) != kWordTyping) {
                throw HardwareCompileError{name, atom + " is neither a word typing (sequence[N,+,i0,n,W]) nor the cell clause"};
            }
            addTyping(atom, std::string(), 0);
            continue;
        }
        if (leaf->value.rfind(">", 0) != 0) {
            throw HardwareCompileError{name, ce::treeToExpr(leaf)
                                                 + " is neither a word typing (sequence[N,+,i0,n,W]) nor the cell clause"};
        }
        assert(leaf->left != nullptr && leaf->right != nullptr && "compileArray: an implication has a premise and a conclusion");
        if (isAtomNode(*leaf->right) && ce::extractExpression(positiveAtomText(*leaf->right)) == kWordTyping) {
            // (>[m](in2[n,m,s])(sequence[N,+,i0,m,W])): a word that reaches the index after the top index.
            const std::vector<std::string> bound = ce::getArgs(leaf->value);
            const std::string premise = isAtomNode(*leaf->left) ? positiveAtomText(*leaf->left) : std::string();
            const std::vector<std::string> p = premise.empty() ? std::vector<std::string>() : ce::getArgs(premise);
            if (bound.size() != 1 || premise.empty() || ce::extractExpression(premise) != kFunctionValue || p.size() != 3
                || p[1] != bound[0]) {
                throw HardwareCompileError{name, "the typing " + ce::treeToExpr(leaf)
                                                     + " is not (>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))"};
            }
            agree(top, p[0], "the top index", "the typing " + ce::treeToExpr(leaf));
            agree(successorName, p[2], "the successor function", "the typing " + ce::treeToExpr(leaf));
            addTyping(positiveAtomText(*leaf->right), bound[0], 1);
            continue;
        }
        if (clause != nullptr) {
            throw HardwareCompileError{name, "the array has two cell clauses; the second is " + ce::treeToExpr(leaf)};
        }
        clause = leaf;
    }
    assert(clause != nullptr && "compileArray: an array body holds a universal implication (isArrayBody)");
    if (highOf.empty()) {
        throw HardwareCompileError{name, "the array types no word; a word typing is (sequence[N,+,i0,n,W])"};
    }
    if (top.empty()) {
        throw HardwareCompileError{name, "no word of the array ends at the top index; one typing is (sequence[N,+,i0,n,W])"};
    }

    // The cell clause: index variables with their offset from the cell's index, value variables with their element.
    std::map<std::string, int> indexOffset;
    std::map<std::string, std::pair<std::string, int>> valueOf;
    std::set<std::string> boundNames;
    std::string cellApplication;
    const ce::TreeNode1* node = clause;
    while (true) {
        assert(node->left != nullptr && node->right != nullptr && "compileArray: an implication has a premise and a conclusion");
        for (const std::string& variable : ce::getArgs(node->value)) {
            if (isParameter(variable) || isBitConstantName(variable)) {
                throw HardwareCompileError{name, "the cell clause binds " + variable + ", which is a parameter"};
            }
            if (!boundNames.insert(variable).second) {
                throw HardwareCompileError{name, "the cell clause binds " + variable + " twice"};
            }
        }
        const std::string premise = isAtomNode(*node->left) ? positiveAtomText(*node->left) : std::string();
        const std::vector<std::string> a = premise.empty() ? std::vector<std::string>() : ce::getArgs(premise);
        if (premise.empty() || ce::extractExpression(premise) != kFunctionValue || a.size() != 3) {
            throw HardwareCompileError{name, "the premise " + ce::treeToExpr(node->left)
                                                 + " of the cell clause is not one function value (in2[i,v,W])"};
        }
        const std::string& at = a[0];
        const std::string& result = a[1];
        const std::string& function = a[2];
        if (boundNames.count(result) == 0 || result == at || indexOffset.count(result) != 0 || valueOf.count(result) != 0) {
            throw HardwareCompileError{name, "the premise " + premise + " gives no new bound variable its value"};
        }
        if (highOf.count(function) != 0) {
            if (indexOffset.empty()) {
                if (boundNames.count(at) == 0) {
                    throw HardwareCompileError{name, "the premise " + premise + " reads the word at " + at
                                                         + ", which the clause does not bind"};
                }
                indexOffset[at] = 0;
                module.indexVariable = at;
            }
            const auto index = indexOffset.find(at);
            if (index == indexOffset.end()) {
                throw HardwareCompileError{name, "the premise " + premise + " reads " + function + " at " + at
                                                     + ", which is neither the cell's index nor the next index"};
            }
            valueOf[result] = std::make_pair(function, index->second);
        } else {
            const auto index = indexOffset.find(at);
            if (index == indexOffset.end()) {
                throw HardwareCompileError{name, "the premise " + premise + " applies " + function + " to " + at
                                                     + ", which is no index of the cell; " + function
                                                     + " is no word either"};
            }
            agree(successorName, function, "the successor function", "the premise " + premise);
            if (index->second != 0) {
                throw HardwareCompileError{name, "the premise " + premise
                                                     + " reaches past the next index; a cell reads its own index and the next one"};
            }
            indexOffset[result] = 1;
        }
        const ce::TreeNode1& rest = *node->right;
        if (rest.value.rfind(">", 0) == 0) {
            node = &rest;
            continue;
        }
        if (!isAtomNode(rest)) {
            throw HardwareCompileError{name, "the cell clause ends with " + ce::treeToExpr(&rest)
                                                 + ", which is not one application of a module"};
        }
        cellApplication = positiveAtomText(rest);
        break;
    }

    // The cell: one application of a module of bits.
    const std::string callee = ce::extractExpression(cellApplication);
    const std::vector<std::string> arguments = ce::getArgs(cellApplication);
    const auto calleeEntry = interfaces_.find(callee);
    if (calleeEntry == interfaces_.end()) {
        throw HardwareCompileError{name, "the cell " + cellApplication + " applies " + callee
                                             + ", which is not an MPL of the folder"};
    }
    if (calleeEntry->second.atomic) {
        throw HardwareCompileError{name, "the cell " + cellApplication + " applies the atomic MPL " + callee
                                             + ", which has no hardware form"};
    }
    const auto open = std::find(inProgress_.begin(), inProgress_.end(), callee);
    if (open != inProgress_.end()) {
        std::string chain;
        for (auto it = open; it != inProgress_.end(); ++it) chain += *it + " -> ";
        chain += callee;
        throw HardwareCompileError{name, "the cell " + cellApplication + " closes a cycle of definitions " + chain};
    }
    if (arguments.size() != calleeEntry->second.slots.size()) {
        throw HardwareCompileError{name, "the cell " + cellApplication + " has " + std::to_string(arguments.size())
                                             + " arguments; " + callee + " has "
                                             + std::to_string(calleeEntry->second.slots.size()) + " parameters"};
    }
    const std::size_t calleeIndex = compileDefinition(callee);
    const HardwareModule calleeModule = design_.modules[calleeIndex];
    if (calleeModule.kind == ModuleKind::Array) {
        throw HardwareCompileError{name, "the cell " + cellApplication + " is itself an array; a cell is a module of bits"};
    }
    const std::vector<std::string>& calleeParameters = parameters_.at(callee);
    assert(calleeParameters.size() == arguments.size() && "compileArray: the interface entry names the cell's parameters");
    std::size_t portIndex = 0;
    for (std::size_t j = 0; j < arguments.size(); ++j) {
        const std::string& slot = calleeParameters[j];
        const std::string& argument = arguments[j];
        if (isBitConstantName(slot)) {
            if (argument != slot) {
                throw HardwareCompileError{name, "the cell " + cellApplication + " gives the constant slot " + slot + " of "
                                                     + callee + " the argument " + argument
                                                     + "; a constant slot receives the same constant"};
            }
            continue;
        }
        assert(portIndex < calleeModule.ports.size() && calleeModule.ports[portIndex].name == slot
               && "compileArray: the cell's ports are its parameters without the constants");
        const HardwarePort& port = calleeModule.ports[portIndex++];
        ArrayConnection connection{port.name, port.direction, std::string(), 0, -1};
        const auto value = valueOf.find(argument);
        if (value != valueOf.end()) {
            connection.word = value->second.first;
            connection.offset = value->second.second;
        } else if (isParameter(argument) && isBitConstantName(argument)) {
            if (port.direction == PortDirection::Output) {
                throw HardwareCompileError{name, "the cell " + cellApplication + " connects the constant " + argument
                                                     + " to the output " + slot + " of " + callee};
            }
            connection.constant = bitConstantValue(argument);
        } else {
            throw HardwareCompileError{name, "the argument " + argument + " of the cell " + cellApplication
                                                 + " is neither a word's value the clause reads nor a constant i0 or i1"};
        }
        module.cell.push_back(connection);
    }
    assert(portIndex == calleeModule.ports.size() && "compileArray: every port of the cell is connected");
    module.cellModule = callee;
    module.cellMpl = cellApplication;
    module.indexParameter = top;

    // The words in parameter order, with the direction the cell gives each.
    for (const std::string& parameter : definition.parameters) {
        const auto typed = highOf.find(parameter);
        if (typed == highOf.end()) {
            if (isBitConstantName(parameter) || parameter == setName || parameter == plusName
                || parameter == successorName || parameter == top) {
                continue;
            }
            throw HardwareCompileError{name, "the parameter " + parameter
                                                 + " is neither a word (typed by sequence), the top index, a constant i0 or i1,"
                                                   " nor a name of the number set, the addition or the successor function"};
        }
        const int high = typed->second;
        std::vector<int> driven;
        std::set<int> read;
        for (const ArrayConnection& connection : module.cell) {
            if (connection.word != parameter) continue;
            if (connection.direction == PortDirection::Output) {
                driven.push_back(connection.offset);
            } else {
                read.insert(connection.offset);
            }
        }
        if (driven.empty() && read.empty()) {
            throw HardwareCompileError{name, "the word " + parameter + " is not connected to the cell"};
        }
        if (driven.size() > 1) {
            throw HardwareCompileError{name, "the word " + parameter + " is driven by two outputs of the cell"};
        }
        if (read.count(1) != 0 && high == 0) {
            throw HardwareCompileError{name, "the cell reads " + parameter + " at the index after " + top
                                                 + ", outside the word's indices 0.." + top};
        }
        HardwareWord word{parameter, high, PortDirection::Input, false};
        if (!driven.empty()) {
            const int offset = driven[0];
            if (read.count(offset) != 0) {
                throw HardwareCompileError{name, "the cell reads the element of " + parameter + " that it drives"};
            }
            if (offset == 1 && high == 0) {
                throw HardwareCompileError{name, "the cell drives " + parameter + " at the index after " + top
                                                     + ", outside the word's indices 0.." + top};
            }
            if (offset == 0 && high == 1) {
                throw HardwareCompileError{name, "the element of " + parameter + " after " + top + " is driven by no cell"};
            }
            word.direction = PortDirection::Output;
            word.split = offset == 1;
        }
        module.words.push_back(word);
    }

    // SystemVerilog names: the parameter, the ports, the whole words of split words, the genvar, the loop's label.
    std::set<std::string> names;
    const auto claim = [&name, &names](const std::string& text, const std::string& what) {
        if (!isSystemVerilogIdentifier(text)) {
            throw HardwareCompileError{name, "the " + what + " name " + text + " is not a SystemVerilog identifier"};
        }
        if (isSystemVerilogKeyword(text)) {
            throw HardwareCompileError{name, "the " + what + " name " + text + " is a SystemVerilog keyword"};
        }
        if (!names.insert(text).second) {
            throw HardwareCompileError{name, "the " + what + " name " + text + " is used twice in the module"};
        }
    };
    claim(top, "parameter");
    const auto range = [&top](int high, int low) {
        return "[" + top + (high == 1 ? "+1" : "") + ":" + std::to_string(low) + "]";
    };
    for (const HardwareWord& word : module.words) {
        if (word.split) {
            claim(word.name + "_0", "port");
            claim(word.name, "port");
            claim(word.name + "_word", "wire");
            module.ports.push_back(HardwarePort{word.name + "_0", PortDirection::Input, std::string()});
            module.ports.push_back(HardwarePort{word.name, PortDirection::Output, range(1, 1)});
        } else {
            claim(word.name, "port");
            module.ports.push_back(HardwarePort{word.name, word.direction, range(word.high, 0)});
        }
    }
    claim(module.indexVariable, "index");
    claim("gen_" + callee, "label");
    const bool hasOutput = std::any_of(module.ports.begin(), module.ports.end(),
                                       [](const HardwarePort& port) { return port.direction == PortDirection::Output; });
    if (!hasOutput) {
        throw HardwareCompileError{name, name + " has no output word; the cell drives no word"};
    }
}

/// @brief Build one instance from one application.
///
/// @details
/// Checks, in this order: the callee is an MPL of the folder and not atomic,
/// it is not a definition still being compiled (a cycle of definitions,
/// named along the open chain), and the argument count equals its parameter
/// count. Then it compiles the callee and connects its slots: each argument
/// must be a caller port, a caller constant `i0` / `i1` or a visible witness;
/// a constant slot takes the same constant and stays unconnected; a constant
/// argument may reach an input port only.
///
/// @param caller         The instantiating definition.
/// @param visibleWires   The witnesses bound above the application.
/// @param application    `(callee[args])`.
/// @param instanceCounts Applications per callee so far.
/// @return The instance.
HardwareInstance HardwareCompiler::instantiate(const MplDefinition& caller, const std::vector<std::string>& visibleWires,
                                               const std::string& application, std::map<std::string, int>& instanceCounts) {
    const std::string& name = caller.name;
    const std::string callee = ce::extractExpression(application);
    const std::vector<std::string> arguments = ce::getArgs(application);
    const auto entry = interfaces_.find(callee);
    if (entry == interfaces_.end()) {
        throw HardwareCompileError{name, "the application " + application + " applies " + callee
                                             + ", which is not an MPL of the folder"};
    }
    if (entry->second.atomic) {
        throw HardwareCompileError{name, "the application " + application + " applies the atomic MPL " + callee
                                             + ", which has no hardware form"};
    }
    const auto open = std::find(inProgress_.begin(), inProgress_.end(), callee);
    if (open != inProgress_.end()) {
        std::string chain;
        for (auto it = open; it != inProgress_.end(); ++it) chain += *it + " -> ";
        chain += callee;
        throw HardwareCompileError{name, "the application " + application + " closes a cycle of definitions " + chain};
    }
    if (arguments.size() != entry->second.slots.size()) {
        throw HardwareCompileError{name, "the application " + application + " has " + std::to_string(arguments.size())
                                             + " arguments; " + callee + " has "
                                             + std::to_string(entry->second.slots.size()) + " parameters"};
    }
    const std::size_t index = compileDefinition(callee);
    const HardwareModule& calleeModule = design_.modules[index];
    if (calleeModule.kind == ModuleKind::Array) {
        throw HardwareCompileError{name, "the application " + application + " applies the array " + callee
                                             + "; a structure instantiates modules of bits only"};
    }
    const std::vector<std::string>& calleeParameters = parameters_.at(callee);
    assert(calleeParameters.size() == arguments.size() && "instantiate: the interface entry names the callee's parameters");

    HardwareInstance instance;
    instance.module = callee;
    instance.mpl = application;
    instance.name = callee + "_" + std::to_string(++instanceCounts[callee]);
    std::size_t portIndex = 0;
    for (std::size_t j = 0; j < arguments.size(); ++j) {
        const std::string& slot = calleeParameters[j];
        const std::string& argument = arguments[j];
        const bool callerParameter =
            std::find(caller.parameters.begin(), caller.parameters.end(), argument) != caller.parameters.end();
        const bool constant = callerParameter && isBitConstantName(argument);
        const bool wire = std::find(visibleWires.begin(), visibleWires.end(), argument) != visibleWires.end();
        if (!callerParameter && !wire) {
            throw HardwareCompileError{name, "the argument " + argument + " of " + application
                                                 + " is neither a port, a constant i0 or i1, nor a witness bound above it"};
        }
        if (isBitConstantName(slot)) {
            if (argument != slot) {
                throw HardwareCompileError{name, "the application " + application + " gives the constant slot " + slot
                                                     + " of " + callee + " the argument " + argument
                                                     + "; a constant slot receives the same constant"};
            }
            continue;
        }
        assert(portIndex < calleeModule.ports.size() && calleeModule.ports[portIndex].name == slot
               && "instantiate: the callee's ports are its parameters without the constants");
        const HardwarePort& port = calleeModule.ports[portIndex++];
        HardwareConnection connection{port.name, port.direction, std::string(), -1};
        if (constant) {
            if (port.direction == PortDirection::Output) {
                throw HardwareCompileError{name, "the application " + application + " connects the constant " + argument
                                                     + " to the output " + slot + " of " + callee};
            }
            connection.constant = bitConstantValue(argument);
        } else {
            connection.net = argument;
        }
        instance.connections.push_back(connection);
    }
    assert(portIndex == calleeModule.ports.size() && "instantiate: every callee port is connected");
    return instance;
}

/// @brief Check drivers, readers and combinational cycles of a structure.
///
/// @details
/// Collects, per net, the instances driving it (output connections) and
/// reading it (input connections), refusing an instance output on a module
/// input. Then checks exactly one driver for every output port and every
/// wire, and a reader for every wire. Finally an iterative depth-first walk
/// over the instances in order (successors: the readers of each output net,
/// in connection and reader order) finds the first cycle and names it along
/// the walk's path.
///
/// @param definition The definition name for the error.
/// @param module     The structural module.
void HardwareCompiler::checkConnectivity(const std::string& definition, const HardwareModule& module) {
    std::set<std::string> inputs;
    for (const HardwarePort& port : module.ports) {
        if (port.direction == PortDirection::Input) inputs.insert(port.name);
    }
    std::map<std::string, std::vector<std::size_t>> drivers;
    std::map<std::string, std::vector<std::size_t>> readers;
    for (std::size_t i = 0; i < module.instances.size(); ++i) {
        const HardwareInstance& instance = module.instances[i];
        for (const HardwareConnection& connection : instance.connections) {
            if (connection.net.empty()) continue;
            if (connection.direction == PortDirection::Output) {
                if (inputs.count(connection.net) != 0) {
                    throw HardwareCompileError{definition, "the input " + connection.net + " is driven by "
                                                               + instance.name + " " + instance.mpl};
                }
                drivers[connection.net].push_back(i);
            } else {
                readers[connection.net].push_back(i);
            }
        }
    }
    const auto instanceList = [&module](const std::vector<std::size_t>& list) {
        std::string text;
        for (std::size_t k = 0; k < list.size(); ++k) {
            if (k > 0) text += (k + 1 == list.size()) ? " and " : ", ";
            text += module.instances[list[k]].name;
        }
        return text;
    };
    const auto checkDriven = [&](const std::string& kind, const std::string& net) {
        const auto found = drivers.find(net);
        if (found == drivers.end()) {
            throw HardwareCompileError{definition, "the " + kind + " " + net + " is driven by no instance"};
        }
        if (found->second.size() > 1) {
            throw HardwareCompileError{definition, "the " + kind + " " + net + " is driven by " + instanceList(found->second)};
        }
    };
    for (const HardwarePort& port : module.ports) {
        if (port.direction == PortDirection::Output) checkDriven("output", port.name);
    }
    for (const std::string& wire : module.wires) {
        checkDriven("wire", wire);
        if (readers.count(wire) == 0) {
            throw HardwareCompileError{definition, "the wire " + wire + " is never read"};
        }
    }

    const std::size_t count = module.instances.size();
    std::vector<std::vector<std::size_t>> successors(count);
    for (std::size_t i = 0; i < count; ++i) {
        for (const HardwareConnection& connection : module.instances[i].connections) {
            if (connection.direction != PortDirection::Output || connection.net.empty()) continue;
            const auto found = readers.find(connection.net);
            if (found == readers.end()) continue;
            successors[i].insert(successors[i].end(), found->second.begin(), found->second.end());
        }
    }
    std::vector<int> state(count, 0);  // 0 unvisited, 1 on the walk's path, 2 finished
    std::vector<std::size_t> nextSuccessor(count, 0);
    for (std::size_t start = 0; start < count; ++start) {
        if (state[start] != 0) continue;
        std::vector<std::size_t> path{start};
        state[start] = 1;
        while (!path.empty()) {
            const std::size_t node = path.back();
            if (nextSuccessor[node] == successors[node].size()) {
                state[node] = 2;
                path.pop_back();
                continue;
            }
            const std::size_t next = successors[node][nextSuccessor[node]++];
            if (state[next] == 1) {
                std::string cycle;
                for (auto it = std::find(path.begin(), path.end(), next); it != path.end(); ++it) {
                    cycle += module.instances[*it].name + " -> ";
                }
                cycle += module.instances[next].name;
                throw HardwareCompileError{definition, "the instances form a combinational cycle " + cycle};
            }
            if (state[next] == 0) {
                state[next] = 1;
                path.push_back(next);
            }
        }
    }
}

/// @brief The design compiled so far.
///
/// @return The design.
const HardwareDesign& HardwareCompiler::design() const {
    return design_;
}

/// @brief Compile a top definition with a fresh compiler.
///
/// @param mplFolder The MPL folder.
/// @param top       The definition.
/// @return The design or the error.
HardwareCompileResult compileHardware(const std::filesystem::path& mplFolder, const std::string& top) {
    HardwareCompiler compiler(mplFolder);
    return compiler.compile(top);
}

/// @brief One port declaration line.
///
/// @param port The port.
/// @param last Whether it is the last port (no comma).
/// @return The line.
std::string emitPortDeclaration(const HardwarePort& port, bool last) {
    const char* direction = port.direction == PortDirection::Input ? "input  logic " : "output logic ";
    return std::string("    ") + direction + (port.range.empty() ? std::string() : port.range + " ") + port.name
           + (last ? "" : ",") + "\n";
}

/// @brief The module's introducing comment line.
///
/// @param module The module.
/// @return The line.
std::string emitModuleComment(const HardwareModule& module) {
    if (module.kind == ModuleKind::TruthTable) {
        return "// " + module.name + ".mpl: truth table, one case item per MPL row\n";
    }
    if (module.kind == ModuleKind::Array) {
        return "// " + module.name + ".mpl: array; one " + module.cellModule + " per index 0.." + module.indexParameter
               + ", the words are the MPL sequences\n";
    }
    return "// " + module.name + ".mpl: structure; wires are the MPL witnesses, instances the MPL applications in order\n";
}

/// @brief The module header with its ports.
///
/// @param module The module.
/// @return The header lines.
std::string emitModuleOpening(const HardwareModule& module) {
    std::string text = "module " + module.name + " ";
    if (module.kind == ModuleKind::Array) text += "#(\n    parameter int " + module.indexParameter + " = 0\n) ";
    text += "(\n";
    for (std::size_t k = 0; k < module.ports.size(); ++k) {
        text += emitPortDeclaration(module.ports[k], k + 1 == module.ports.size());
    }
    text += ");\n";
    return text;
}

/// @brief One case item: input pattern label and output assignments.
///
/// @param module The truth-table module.
/// @param row    The row.
/// @return The line.
std::string emitCaseItem(const HardwareModule& module, const TruthTableRow& row) {
    std::string text = "            " + std::to_string(row.inputs.size()) + "'b";
    for (const int bit : row.inputs) text += bit == 1 ? "1" : "0";
    text += ": ";
    std::vector<std::string> assignments;
    std::size_t outputIndex = 0;
    for (const HardwarePort& port : module.ports) {
        if (port.direction != PortDirection::Output) continue;
        assert(outputIndex < row.outputs.size() && "emitCaseItem: one output value per output port");
        assignments.push_back(port.name + " = 1'b" + (row.outputs[outputIndex++] == 1 ? "1" : "0") + ";");
    }
    assert(outputIndex == row.outputs.size() && "emitCaseItem: one output value per output port");
    if (assignments.size() == 1) {
        text += assignments[0];
    } else {
        text += "begin";
        for (const std::string& assignment : assignments) text += " " + assignment;
        text += " end";
    }
    return text + "\n";
}

/// @brief The always_comb case statement of a truth table.
///
/// @param module A truth-table module.
/// @return The body lines.
std::string emitTruthTableBody(const HardwareModule& module) {
    std::string selector;
    for (const HardwarePort& port : module.ports) {
        if (port.direction != PortDirection::Input) continue;
        if (!selector.empty()) selector += ", ";
        selector += port.name;
    }
    std::string text = "    always_comb\n        case ({" + selector + "})\n";
    for (const TruthTableRow& row : module.rows) text += emitCaseItem(module, row);
    text += "        endcase\n";
    return text;
}

/// @brief One wire declaration line.
///
/// @param wire The wire.
/// @return The line.
std::string emitWireDeclaration(const std::string& wire) {
    return "    logic " + wire + ";\n";
}

/// @brief One instance line with named connections.
///
/// @param instance The instance.
/// @return The line.
std::string emitInstance(const HardwareInstance& instance) {
    std::string text = "    " + instance.module + " " + instance.name + " (";
    for (std::size_t k = 0; k < instance.connections.size(); ++k) {
        const HardwareConnection& connection = instance.connections[k];
        if (k > 0) text += ", ";
        text += "." + connection.port + "(";
        text += connection.constant == -1 ? connection.net : (connection.constant == 1 ? "1'b1" : "1'b0");
        text += ")";
    }
    return text + ");\n";
}

/// @brief The body of an array module: the whole word of every split word,
///        then one generate loop with the cell.
///
/// @details
/// A split word W gets `logic [n+1:0] W_word;`, `assign W_word[0] = W_0;`
/// and `assign W = W_word[n+1:1];`, then a blank line. The loop is
/// `for (genvar i = 0; i <= n; i++) begin : gen_<cell>` with the one instance
/// `<cell> <cell>_1 (...)`, each port connected to `W[i]` or `W[i + 1]` (the
/// whole word of a split word) or to `1'b0` / `1'b1`, and `end`.
///
/// @param module An array module.
/// @return The body lines.
/// @see emitModule, HardwareCompiler::compileArray.
std::string emitArrayBody(const HardwareModule& module) {
    assert(module.kind == ModuleKind::Array && "emitArrayBody: an array module");
    const std::string& top = module.indexParameter;
    const std::string& index = module.indexVariable;
    std::string text;
    std::map<std::string, std::string> wordText;
    bool split = false;
    for (const HardwareWord& word : module.words) {
        wordText[word.name] = word.split ? word.name + "_word" : word.name;
        if (!word.split) continue;
        const std::string whole = word.name + "_word";
        text += "    logic [" + top + "+1:0] " + whole + ";\n";
        text += "    assign " + whole + "[0] = " + word.name + "_0;\n";
        text += "    assign " + word.name + " = " + whole + "[" + top + "+1:1];\n";
        split = true;
    }
    if (split) text += "\n";
    text += "    for (genvar " + index + " = 0; " + index + " <= " + top + "; " + index + "++) begin : gen_"
            + module.cellModule + "\n";
    text += "        " + module.cellModule + " " + module.cellModule + "_1 (";
    for (std::size_t k = 0; k < module.cell.size(); ++k) {
        const ArrayConnection& connection = module.cell[k];
        if (k > 0) text += ", ";
        text += "." + connection.port + "(";
        if (connection.constant != -1) {
            text += connection.constant == 1 ? "1'b1" : "1'b0";
        } else {
            const auto found = wordText.find(connection.word);
            assert(found != wordText.end() && "emitArrayBody: a cell connection names a word of the module");
            text += found->second + "[" + index + (connection.offset == 1 ? " + 1" : "") + "]";
        }
        text += ")";
    }
    text += ");\n    end\n";
    return text;
}

/// @brief One complete module.
///
/// @param module The module.
/// @return The module text.
std::string emitModule(const HardwareModule& module) {
    std::string text = emitModuleComment(module) + emitModuleOpening(module);
    if (module.kind == ModuleKind::TruthTable) {
        text += emitTruthTableBody(module);
    } else if (module.kind == ModuleKind::Array) {
        text += emitArrayBody(module);
    } else {
        for (const std::string& wire : module.wires) text += emitWireDeclaration(wire);
        if (!module.wires.empty()) text += "\n";
        for (const HardwareInstance& instance : module.instances) text += emitInstance(instance);
    }
    return text + "endmodule\n";
}

/// @brief The SystemVerilog file of a design.
///
/// @param design The design.
/// @return The file text.
std::string emitSystemVerilog(const HardwareDesign& design) {
    std::string text = "// Generated by gl_quick.exe --compile-hardware from the MPL folder " + design.mplFolder + "\n";
    for (const HardwareModule& module : design.modules) text += "\n" + emitModule(module);
    return text;
}

/// @brief The `gl-hardware-1` JSON file of a design.
///
/// @details Built as an `nlohmann::ordered_json` so the keys keep the
/// documented order; dumped with an indent of two.
///
/// @param design The design.
/// @return The file text.
std::string emitHardwareJson(const HardwareDesign& design) {
    nlohmann::ordered_json root;
    root["format"] = "gl-hardware-1";
    root["mpl_folder"] = design.mplFolder;
    root["top"] = design.top;
    root["modules"] = nlohmann::ordered_json::array();
    for (const HardwareModule& module : design.modules) {
        nlohmann::ordered_json entry;
        entry["name"] = module.name;
        entry["kind"] = module.kind == ModuleKind::TruthTable ? "truth_table"
                        : module.kind == ModuleKind::Array ? "array" : "structural";
        if (module.kind == ModuleKind::Array) entry["parameter"] = module.indexParameter;
        entry["ports"] = nlohmann::ordered_json::array();
        for (const HardwarePort& port : module.ports) {
            nlohmann::ordered_json portEntry;
            portEntry["name"] = port.name;
            portEntry["direction"] = port.direction == PortDirection::Input ? "input" : "output";
            if (!port.range.empty()) portEntry["range"] = port.range;
            entry["ports"].push_back(portEntry);
        }
        if (module.kind == ModuleKind::TruthTable) {
            entry["rows"] = nlohmann::ordered_json::array();
            for (const TruthTableRow& row : module.rows) {
                nlohmann::ordered_json inputs = nlohmann::ordered_json::object();
                nlohmann::ordered_json outputs = nlohmann::ordered_json::object();
                std::size_t inputIndex = 0;
                std::size_t outputIndex = 0;
                for (const HardwarePort& port : module.ports) {
                    if (port.direction == PortDirection::Input) {
                        inputs[port.name] = row.inputs[inputIndex++];
                    } else {
                        outputs[port.name] = row.outputs[outputIndex++];
                    }
                }
                nlohmann::ordered_json rowEntry;
                rowEntry["inputs"] = inputs;
                rowEntry["outputs"] = outputs;
                rowEntry["mpl"] = row.mpl;
                entry["rows"].push_back(rowEntry);
            }
        } else if (module.kind == ModuleKind::Array) {
            entry["index"] = module.indexVariable;
            entry["words"] = nlohmann::ordered_json::array();
            for (const HardwareWord& word : module.words) {
                nlohmann::ordered_json wordEntry;
                wordEntry["name"] = word.name;
                wordEntry["high"] = word.high;
                wordEntry["direction"] = word.direction == PortDirection::Input ? "input" : "output";
                wordEntry["split"] = word.split;
                entry["words"].push_back(wordEntry);
            }
            nlohmann::ordered_json connections = nlohmann::ordered_json::object();
            for (const ArrayConnection& connection : module.cell) {
                if (connection.constant != -1) {
                    connections[connection.port] = connection.constant;
                } else {
                    nlohmann::ordered_json element;
                    element["word"] = connection.word;
                    element["offset"] = connection.offset;
                    connections[connection.port] = element;
                }
            }
            nlohmann::ordered_json cellEntry;
            cellEntry["module"] = module.cellModule;
            cellEntry["connections"] = connections;
            cellEntry["mpl"] = module.cellMpl;
            entry["cell"] = cellEntry;
        } else {
            entry["wires"] = nlohmann::ordered_json::array();
            for (const std::string& wire : module.wires) entry["wires"].push_back(wire);
            entry["instances"] = nlohmann::ordered_json::array();
            for (const HardwareInstance& instance : module.instances) {
                nlohmann::ordered_json connections = nlohmann::ordered_json::object();
                for (const HardwareConnection& connection : instance.connections) {
                    if (connection.constant == -1) {
                        connections[connection.port] = connection.net;
                    } else {
                        connections[connection.port] = connection.constant;
                    }
                }
                nlohmann::ordered_json instanceEntry;
                instanceEntry["name"] = instance.name;
                instanceEntry["module"] = instance.module;
                instanceEntry["connections"] = connections;
                instanceEntry["mpl"] = instance.mpl;
                entry["instances"].push_back(instanceEntry);
            }
        }
        root["modules"].push_back(entry);
    }
    return root.dump(2) + "\n";
}

/// @brief Run the command: compile, then write both files and print the
///        result line, or print the error line.
///
/// @details
/// Nothing is written unless the whole design compiled. The output folder is
/// created when missing; a file that does not open or write asserts.
///
/// @param mplFolder    The MPL folder.
/// @param name         The definition.
/// @param outputFolder The output folder.
/// @param out          Receives the result line.
/// @return 0 or 2.
int compileHardwareRun(const std::string& mplFolder, const std::string& name,
                       const std::string& outputFolder, std::ostream& out) {
    const HardwareCompileResult result = compileHardware(std::filesystem::path(mplFolder), name);
    if (!result.compiled) {
        out << "[compile-hardware] error " << result.errorDefinition << ": " << result.errorMessage << std::endl;
        return 2;
    }
    const std::string systemVerilog = emitSystemVerilog(result.design);
    const std::string json = emitHardwareJson(result.design);
    const std::filesystem::path folder(outputFolder);
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    assert(!error && "compileHardwareRun: the output folder exists or can be created");
    const auto writeFile = [](const std::filesystem::path& path, const std::string& text) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        assert(file.is_open() && "compileHardwareRun: an output file opens");
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.close();
        assert(file.good() && "compileHardwareRun: an output file is written completely");
    };
    const std::filesystem::path systemVerilogPath = folder / (name + ".sv");
    writeFile(systemVerilogPath, systemVerilog);
    writeFile(folder / (name + ".hw.json"), json);
    const std::size_t count = result.design.modules.size();
    out << "[compile-hardware] " << name << ": " << count << (count == 1 ? " module" : " modules") << " -> "
        << systemVerilogPath.generic_u8string() << std::endl;
    return 0;
}

}  // namespace hardware
}  // namespace gl
