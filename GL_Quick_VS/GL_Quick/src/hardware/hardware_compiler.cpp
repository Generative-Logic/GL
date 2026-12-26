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

// The atomic MPLs of membership and arithmetic, and the MPLs of order and residue classes:
// (in[x,N]) types x in N, (in3[a,b,c,+]) says a + b = c, (strictOrder[N,+,a,b]) a < b,
// (preorder[N,+,a,b]) a <= b, (preorder[N,*,e,i]) e | i, and (lowerInClass[N,+,*,k,e,i]) k <= i & e | (i - k).
static const char* const kMembership = "in";
static const char* const kArithmetic = "in3";
static const char* const kStrictOrder = "strictOrder";
static const char* const kPreorder = "preorder";
static const char* const kLowerInClass = "lowerInClass";

/// @brief Whether an array body is a wiring array: every clause ends in a
///        function value, a word element written.
///
/// @details
/// The leaves of the conjunction that start with `>` and are no long typing
/// are the clauses; each clause's chain of implications is followed to its
/// conclusion, which must be an atom of `in2`. At least one clause is
/// required.
///
/// @param root A parsed definition body.
/// @return True for a wiring body.
bool isWiringBody(const ce::TreeNode1& root) {
    if (!isArrayBody(root)) return false;
    bool clause = false;
    for (const ce::TreeNode1* leaf : conjunctionLeaves(root)) {
        if (leaf->value.rfind(">", 0) != 0 || leaf->right == nullptr) continue;
        if (isAtomNode(*leaf->right) && ce::extractExpression(positiveAtomText(*leaf->right)) == kWordTyping) continue;
        const ce::TreeNode1* node = leaf;
        while (node->right != nullptr && node->right->value.rfind(">", 0) == 0) node = node->right;
        if (node->right == nullptr || !isAtomNode(*node->right)
            || ce::extractExpression(positiveAtomText(*node->right)) != kFunctionValue) {
            return false;
        }
        clause = true;
    }
    return clause;
}

/// @brief Whether an array body is a guarded array: a non-wiring array body
///        containing at least one order or divisibility guard premise.
///
/// @details
/// Walks the non-long-typing universal implication clauses of an array body
/// that is not a wiring array (`isWiringBody` false). Returns true when any
/// clause carries a premise naming `strictOrder`, `preorder`, or
/// `lowerInClass`. Plain single- or multi-clause unguarded arrays return false
/// so `compileArray` keeps its exact diagnostics.
///
/// @param root A parsed definition body.
/// @return True for a guarded array body.
bool isGuardedArrayBody(const ce::TreeNode1& root) {
    if (!isArrayBody(root) || isWiringBody(root)) return false;
    for (const ce::TreeNode1* leaf : conjunctionLeaves(root)) {
        if (leaf->value.rfind(">", 0) != 0 || leaf->right == nullptr) continue;
        if (isAtomNode(*leaf->right) && ce::extractExpression(positiveAtomText(*leaf->right)) == kWordTyping) continue;
        const ce::TreeNode1* node = leaf;
        while (node != nullptr && node->value.rfind(">", 0) == 0) {
            if (node->left != nullptr && isAtomNode(*node->left)) {
                const std::string what = ce::extractExpression(positiveAtomText(*node->left));
                if (what == kStrictOrder || what == kPreorder || what == kLowerInClass) return true;
            }
            node = node->right;
        }
    }
    return false;
}

/// @brief What a module kind is called in an error line.
///
/// @param kind The kind.
/// @return The words with their article.
std::string moduleKindText(ModuleKind kind) {
    if (kind == ModuleKind::TruthTable) return "a truth table";
    if (kind == ModuleKind::Structural) return "a structure";
    if (kind == ModuleKind::Array) return "an array";
    if (kind == ModuleKind::ArrayStructure) return "a structure of arrays";
    if (kind == ModuleKind::GuardedArray) return "a guarded array";
    assert(kind == ModuleKind::Wiring && "moduleKindText: every module kind has its words");
    return "a wiring array";
}

/// @brief The definition of an MPL the compiler reads by name.
///
/// @details The texts are the definitions of `files/definitions`; a native
/// unit test reads them from there and compares.
///
/// @param name `sequence`, `strictOrder`, `preorder` or `lowerInClass`.
/// @return The parameters and the body without whitespace.
std::pair<std::vector<std::string>, std::string> namedDefinition(const std::string& name) {
    if (name == kWordTyping) {
        return {{"N", "+", "n", "m", "seq"}, "!(>[I](interval[N,+,n,m,I])!(fXY[seq,I,N]))"};
    }
    if (name == kStrictOrder) return {{"N", "+", "n", "m"}, "(&(preorder[N,+,n,m])!(=[n,m]))"};
    if (name == kLowerInClass) return {{"N", "+", "*", "k", "e", "i"}, "!(>[l](in3[l,k,i,+])!(preorder[N,*,e,l]))"};
    assert(name == kPreorder && "namedDefinition: the compiler reads sequence, strictOrder, preorder and lowerInClass by name");
    return {{"N", "+", "n", "m"}, "!(>[p](in[p,N])!(in3[n,p,m,+]))"};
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
      wordModules_(),
      statementMpls_(),
      cellHelperMpls_(),
      namedChecked_(),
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
/// (`isArrayBody`) is compiled by `compileWiring` when its clauses write word
/// elements (`isWiringBody`), by `compileGuardedArray` when its clauses carry
/// guards (`isGuardedArrayBody`), else by `compileArray`, each choosing its
/// ports itself; a body of the structure shape that applies a module of words
/// (`appliesWordModule`) is checked by `noCircuitApplications` and compiled as
/// a structure of arrays (`compileArrayStructure`, then `checkConnectivity`),
/// which chooses its ports itself too; any other body that applies an atomic
/// MPL other than the equality (`statementApplications`) is a specification and
/// refused as no circuit, naming the first such application; any other body
/// gets `portsOf` (at least one output), the classification by the root node
/// and the shape's compile; the module is appended after its callees.
/// `inProgress_` holds the chain of definitions being compiled, which
/// `instantiate` reads to refuse a cycle of definitions before it calls this
/// function.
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
    const bool structureShape = !array && (value.rfind("!>", 0) == 0 || value == "&" || isAtomNode(*root));
    const bool arrayStructure = structureShape && appliesWordModule(*root);
    if (!array && !arrayStructure) {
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
    if (arrayStructure) {
        const std::vector<std::string> statements = noCircuitApplications(*root);
        if (!statements.empty()) {
            const std::string mpl = ce::extractExpression(statements.front());
            const bool atomic = interfaces_.at(mpl).atomic;
            throw HardwareCompileError{name, name + " is a specification, a statement about circuits, not a circuit: its body "
                                                    "applies " + (atomic ? "the atomic MPL " : "") + mpl + " in "
                                                    + statements.front() + (atomic ? "" : ", which states no circuit")
                                                    + ", beside its modules of words; nothing is compiled to hardware"};
        }
    }
    if (array && isWiringBody(*root)) {
        module.kind = ModuleKind::Wiring;
        compileWiring(definition, *root, module);
    } else if (array && isGuardedArrayBody(*root)) {
        module.kind = ModuleKind::GuardedArray;
        compileGuardedArray(definition, *root, module);
    } else if (array) {
        module.kind = ModuleKind::Array;
        compileArray(definition, *root, module);
    } else if (arrayStructure) {
        module.kind = ModuleKind::ArrayStructure;
        compileArrayStructure(definition, *root, module);
        checkConnectivity(name, module);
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

/// @brief Whether a body of the structure shape applies a module of words.
///
/// @details
/// Depth first over the body's leaves: an atom or negated atom naming a
/// non-atomic MPL of the folder that is not being compiled is looked up in
/// `wordModules_`, else its body is read and parsed: an array body, or a body
/// of the structure shape that applies a module of words in turn, makes it
/// a module of words. The entry is set to false while the callee's body is
/// walked, so a cycle of definitions ends the walk.
///
/// @param root A parsed body.
/// @return True when an application of the body is a module of words.
bool HardwareCompiler::appliesWordModule(const ce::TreeNode1& root) {
    if (root.left == nullptr && root.right == nullptr) {
        if (!isAtomNode(root) && !isNegatedAtomNode(root)) return false;
        const std::string callee = ce::extractExpression(positiveAtomText(root));
        const auto entry = interfaces_.find(callee);
        if (entry == interfaces_.end() || entry->second.atomic) return false;
        if (std::find(inProgress_.begin(), inProgress_.end(), callee) != inProgress_.end()) return false;
        const auto known = wordModules_.find(callee);
        if (known != wordModules_.end()) return known->second;
        wordModules_[callee] = false;
        const MplDefinition definition = readMplDefinition(folder_, callee);
        const std::unique_ptr<ce::TreeNode1, void (*)(ce::TreeNode1*)> body(ce::parseExpr(definition.body), &ce::deleteTree);
        assert(body != nullptr && "appliesWordModule: a definition body parses into a tree");
        const std::string& value = body->value;
        const bool shape = value.rfind("!>", 0) == 0 || value == "&" || isAtomNode(*body);
        const bool words = isArrayBody(*body) || (shape && appliesWordModule(*body));
        wordModules_[callee] = words;
        return words;
    }
    for (const ce::TreeNode1* child : {root.left, root.right}) {
        if (child != nullptr && appliesWordModule(*child)) return true;
    }
    return false;
}

/// @brief The applications in a body that state no circuit, in MPL order.
///
/// @details An array body is judged by the parts a circuit has: a top-level
/// atom must be a word typing, a clause's conclusion an element written or
/// an MPL that is a circuit; long typings and the clauses' premises are the
/// array's own. Any other body is judged leaf by leaf: the equality, the
/// element-0 statement `(in2[i0,K,W])` and the MPLs that are circuits are a
/// circuit's; every other application states none. A leaf naming an MPL
/// the table lacks is not judged; `instantiate` and `compileArrayStructure`
/// report it.
///
/// @param root A parsed body.
/// @return The applications' texts in MPL order.
std::vector<std::string> HardwareCompiler::noCircuitApplications(const ce::TreeNode1& root) {
    std::vector<std::string> found;
    const bool guardedArray = isGuardedArrayBody(root);
    std::set<std::string> boundWitnesses;
    if (root.value.rfind("!>", 0) == 0) {
        const ce::TreeNode1* node = &root;
        while (node != nullptr && (node->value.rfind("!>", 0) == 0 || node->value.rfind(">", 0) == 0)) {
            for (const std::string& v : ce::getArgs(node->value)) boundWitnesses.insert(v);
            node = node->right;
        }
    }
    const auto judge = [this, &found, guardedArray, &boundWitnesses](const std::string& text, bool written) {
        const std::string mpl = ce::extractExpression(text);
        const auto entry = interfaces_.find(mpl);
        if (entry == interfaces_.end()) return;
        if (!entry->second.atomic) {
            if (!written && mpl == kWordTyping) {
                const std::vector<std::string> a = ce::getArgs(text);
                if (a.size() == 5 && boundWitnesses.count(a[4]) != 0) return;
            }
            if (written && guardedArray && isCellHelperMpl(mpl)) return;
            if (isStatementMpl(mpl)) found.push_back(text);
            return;
        }
        if (mpl == "=" && !written) return;
        if (mpl == kFunctionValue) {
            const std::vector<std::string> a = ce::getArgs(text);
            if (written) return;
            if (a.size() == 3 && a[0] == "i0") return;
            if (a.size() == 3 && boundWitnesses.count(a[1]) != 0 && a[0] != a[1] && a[2] != a[0] && a[2] != a[1]) return;
        }
        if (!written && mpl == kMembership) {
            const std::vector<std::string> a = ce::getArgs(text);
            if (a.size() == 2 && boundWitnesses.count(a[0]) != 0) return;
        }
        if (!written && mpl == kArithmetic) {
            const std::vector<std::string> a = ce::getArgs(text);
            if (a.size() == 4 && a[0] == a[1] && a[0] != a[2] && a[3] != a[0] && a[3] != a[2]) return;
        }
        found.push_back(text);
    };
    if (isArrayBody(root)) {
        for (const ce::TreeNode1* leaf : conjunctionLeaves(root)) {
            if (isAtomNode(*leaf) || isNegatedAtomNode(*leaf)) {
                const std::string text = positiveAtomText(*leaf);
                if (ce::extractExpression(text) != kWordTyping) found.push_back(text);
                continue;
            }
            if (leaf->value.rfind(">", 0) != 0) continue;
            const ce::TreeNode1* node = leaf;
            while (node->right != nullptr && node->right->value.rfind(">", 0) == 0) node = node->right;
            if (node->right == nullptr || !isAtomNode(*node->right)) continue;
            const std::string conclusion = positiveAtomText(*node->right);
            if (ce::extractExpression(conclusion) == kWordTyping) continue;
            judge(conclusion, true);
        }
        return found;
    }
    std::vector<const ce::TreeNode1*> stack{&root};
    while (!stack.empty()) {
        const ce::TreeNode1* node = stack.back();
        stack.pop_back();
        if (node->left == nullptr && node->right == nullptr) {
            if (isAtomNode(*node) || isNegatedAtomNode(*node)) judge(positiveAtomText(*node), false);
            continue;
        }
        if (node->right != nullptr) stack.push_back(node->right);
        if (node->left != nullptr) stack.push_back(node->left);
    }
    return found;
}

/// @brief Whether an MPL of the folder has the single-index cell-helper shape.
///
/// @details
/// Structural check cached in `cellHelperMpls_`: non-atomic MPL whose body is
/// an existential chain `!>[...]` binding at most one shifted index via
/// `(in3[l,k,i,+])` and zero or more word elements via `(in2[idx,v,W])`,
/// closing in one or more bit-level circuit applications (optionally alongside
/// a `(preorder[N,*,e,l])` divisibility check on the shifted index).
///
/// @param mpl An MPL of the folder.
/// @return True when `mpl` has the cell-helper shape.
bool HardwareCompiler::isCellHelperMpl(const std::string& mpl) {
    const auto entry = interfaces_.find(mpl);
    assert(entry != interfaces_.end() && "isCellHelperMpl: the MPL has its interfaces.json entry (I-353)");
    if (entry->second.atomic) return false;
    const auto known = cellHelperMpls_.find(mpl);
    if (known != cellHelperMpls_.end()) return known->second;
    cellHelperMpls_[mpl] = false;
    const MplDefinition definition = readMplDefinition(folder_, mpl);
    const std::unique_ptr<ce::TreeNode1, void (*)(ce::TreeNode1*)> body(ce::parseExpr(definition.body), &ce::deleteTree);
    assert(body != nullptr && "isCellHelperMpl: a definition body parses into a tree");
    if (body->value.rfind("!>", 0) != 0) return false;
    const ce::TreeNode1* node = body.get();
    std::set<std::string> bound;
    std::string shiftedIndex;
    std::vector<std::string> closing;
    while (true) {
        if (node->left == nullptr || node->right == nullptr || !isAtomNode(*node->left)) return false;
        const std::vector<std::string> vars = ce::getArgs(node->value);
        if (vars.size() != 1 || isBitConstantName(vars[0])
            || std::find(definition.parameters.begin(), definition.parameters.end(), vars[0]) != definition.parameters.end()
            || !bound.insert(vars[0]).second) {
            return false;
        }
        const std::string premise = positiveAtomText(*node->left);
        const std::string what = ce::extractExpression(premise);
        const std::vector<std::string> a = ce::getArgs(premise);
        if (what == kArithmetic && a.size() == 4 && a[0] == vars[0] && shiftedIndex.empty()) {
            shiftedIndex = vars[0];
        } else if (what == kFunctionValue && a.size() == 3 && a[1] == vars[0]) {
            // Word read at the outer index or shifted index.
        } else {
            return false;
        }
        const ce::TreeNode1& rest = *node->right;
        if (rest.value.rfind(">", 0) == 0) {
            node = &rest;
            continue;
        }
        if (rest.value == "!&") {
            if (rest.left == nullptr || rest.right == nullptr) return false;
            std::vector<const ce::TreeNode1*> leaves = conjunctionLeaves(*rest.left);
            const std::vector<const ce::TreeNode1*> right = conjunctionLeaves(*rest.right);
            leaves.insert(leaves.end(), right.begin(), right.end());
            for (const ce::TreeNode1* leaf : leaves) {
                if (!isAtomNode(*leaf)) return false;
                closing.push_back(positiveAtomText(*leaf));
            }
            break;
        }
        if (isNegatedAtomNode(rest)) {
            closing.push_back(positiveAtomText(rest));
            break;
        }
        return false;
    }
    int circuitCalls = 0;
    for (const std::string& text : closing) {
        const std::string callee = ce::extractExpression(text);
        if (callee == kPreorder) {
            const std::vector<std::string> a = ce::getArgs(text);
            if (a.size() != 4 || shiftedIndex.empty() || a[3] != shiftedIndex) return false;
            continue;
        }
        const auto calleeEntry = interfaces_.find(callee);
        if (calleeEntry == interfaces_.end() || calleeEntry->second.atomic) return false;
        if (isStatementMpl(callee)) return false;
        ++circuitCalls;
    }
    const bool ok = circuitCalls > 0;
    cellHelperMpls_[mpl] = ok;
    return ok;
}

/// @brief Whether an MPL states no circuit.
///
/// @details An atomic MPL other than the equality states none; a non-atomic
/// one is read from its body (`noCircuitApplications`) once, the answer kept
/// in `statementMpls_`. While its body is read the MPL counts as a circuit,
/// so a cycle of definitions ends; the compile refuses the cycle.
///
/// @param mpl An MPL of the folder.
/// @return True for a statement.
bool HardwareCompiler::isStatementMpl(const std::string& mpl) {
    const auto entry = interfaces_.find(mpl);
    assert(entry != interfaces_.end() && "isStatementMpl: the MPL has its interfaces.json entry (I-353)");
    if (entry->second.atomic) return mpl != "=";
    const auto known = statementMpls_.find(mpl);
    if (known != statementMpls_.end()) return known->second;
    statementMpls_[mpl] = false;
    const MplDefinition definition = readMplDefinition(folder_, mpl);
    const std::unique_ptr<ce::TreeNode1, void (*)(ce::TreeNode1*)> body(ce::parseExpr(definition.body), &ce::deleteTree);
    assert(body != nullptr && "isStatementMpl: a definition body parses into a tree");
    const bool statement = !noCircuitApplications(*body).empty();
    statementMpls_[mpl] = statement;
    return statement;
}

/// @brief Refuse a folder whose definition of an MPL read by name differs.
///
/// @details The folder's file is read as every definition is
/// (`readMplDefinition`) and compared with `namedDefinition`; each name is
/// checked once per compile.
///
/// @param name `sequence`, `strictOrder`, `preorder` or `lowerInClass`.
/// @param user The definition that applies it.
void HardwareCompiler::checkNamedDefinition(const std::string& name, const std::string& user) {
    if (namedChecked_.count(name) != 0) return;
    const std::pair<std::vector<std::string>, std::string> expected = namedDefinition(name);
    const auto written = [&name](const std::vector<std::string>& parameters, const std::string& body) {
        std::string text = "(" + name + "[";
        for (std::size_t j = 0; j < parameters.size(); ++j) text += (j == 0 ? "" : ",") + parameters[j];
        return text + "]) := " + body;
    };
    if (interfaces_.find(name) == interfaces_.end()) {
        throw HardwareCompileError{name, user + " applies " + name + ", which the folder does not define; the hardware"
                                                " compiler reads " + name + " as " + written(expected.first, expected.second)};
    }
    const MplDefinition definition = readMplDefinition(folder_, name);
    if (definition.parameters != expected.first || definition.body != expected.second) {
        throw HardwareCompileError{name, user + " applies " + name + ", which the folder defines as "
                                             + written(definition.parameters, definition.body)
                                             + "; the hardware compiler reads " + name + " as "
                                             + written(expected.first, expected.second)};
    }
    namedChecked_.insert(name);
}

/// @brief Collect a structure's witnesses and applications in MPL order.
///
/// @details
/// Walks the existence chain iteratively: at each implication node the binder
/// adds at most one witness (checked: not `i0` / `i1`, not a parameter, not
/// bound before, a legal non-keyword name), the premise adds its
/// applications, and the conclusion either continues the chain (`>`), closes
/// it with a negated conjunction or a negated application, or is an
/// unsupported construction. A root that is a conjunction tree or one
/// application has no witnesses. Every application remembers how many
/// witnesses are bound above it.
///
/// @param definition   The definition.
/// @param root         The parsed body.
/// @param witnesses    Receives the witnesses.
/// @param applications Receives the applications with the count of witnesses bound above each.
void HardwareCompiler::collectStructure(const MplDefinition& definition, const ce::TreeNode1& root,
                                        std::vector<std::string>& witnesses,
                                        std::vector<std::pair<std::string, std::size_t>>& applications) const {
    const std::string& name = definition.name;
    std::vector<std::string>& wires = witnesses;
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
                   && "collectStructure: an implication has a premise and a conclusion");
            addWitness(node->value);
            addApplications(*node->left);
            const ce::TreeNode1& rest = *node->right;
            if (rest.value.rfind(">", 0) == 0) {
                node = &rest;
                continue;
            }
            if (rest.value == "!&") {
                assert(rest.left != nullptr && rest.right != nullptr && "collectStructure: a conjunction has two children");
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
}

/// @brief Collect a structure's witnesses and applications in MPL order and
///        instantiate each application.
///
/// @details
/// `collectStructure` gives the witnesses, which become the wires, and the
/// applications; each application becomes an instance with the witnesses
/// bound above it visible. After instantiation an instance name equal to a
/// port or wire is refused.
///
/// @param definition The definition.
/// @param root       The parsed body.
/// @param module     Receives wires and instances.
void HardwareCompiler::compileStructure(const MplDefinition& definition, const ce::TreeNode1& root,
                                        HardwareModule& module) {
    const std::string& name = definition.name;
    std::vector<std::pair<std::string, std::size_t>> applications;
    std::vector<std::string>& wires = module.wires;
    collectStructure(definition, root, wires, applications);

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

/// @brief Read the word typings and the clauses of a body of words.
///
/// @details
/// Walks the conjunction's leaves: a word typing, a long typing in its
/// for-all or its existence form (`addLongTyping`: the word reaches the
/// index m after the top index, s(n) = m; both forms state the same word,
/// since the successor is a function), or a universal implication, which is
/// a clause. `agree` keeps one name for the number set, the addition, the
/// top index and the successor function. A body without a typed word, or
/// without a word that ends at the top index, is an unsupported
/// construction.
///
/// @param definition The definition.
/// @param root       The parsed body.
/// @return The typings and the clauses.
WordTypings HardwareCompiler::readWordTypings(const MplDefinition& definition, const ce::TreeNode1& root) {
    const std::string& name = definition.name;
    const auto isParameter = [&definition](const std::string& text) {
        return std::find(definition.parameters.begin(), definition.parameters.end(), text) != definition.parameters.end();
    };
    WordTypings typings;
    std::string& setName = typings.set;
    std::string& plusName = typings.plus;
    std::string& successorName = typings.successor;
    std::string& top = typings.top;
    std::map<std::string, int>& highOf = typings.highOf;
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
    // A typing atom (sequence[N,+,i0,last,W]); `last` is the top index (bound empty) or the bound next index.
    const auto addTyping = [&](const std::string& atom, const std::string& bound, int high) {
        const std::vector<std::string> a = ce::getArgs(atom);
        if (a.size() != 5) {
            throw HardwareCompileError{name, "the typing " + atom + " has " + std::to_string(a.size())
                                                 + " arguments; a word typing is (sequence[N,+,i0,n,W])"};
        }
        checkNamedDefinition(kWordTyping, name);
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
    // A long typing: the word reaches the index m after the top index, s(n) = m. The for-all form
    // (>[m](in2[n,m,s])(sequence[N,+,i0,m,W])) and the existence form !(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))
    // state the same word, since the successor is a function.
    const auto addLongTyping = [&](const ce::TreeNode1& leaf, bool existence) {
        const std::vector<std::string> bound = ce::getArgs(leaf.value);
        const std::string premise = isAtomNode(*leaf.left) ? positiveAtomText(*leaf.left) : std::string();
        const std::vector<std::string> p = premise.empty() ? std::vector<std::string>() : ce::getArgs(premise);
        if (bound.size() != 1 || premise.empty() || ce::extractExpression(premise) != kFunctionValue || p.size() != 3
            || p[1] != bound[0]) {
            throw HardwareCompileError{name, "the typing " + ce::treeToExpr(&leaf) + " is not "
                                                 + (existence ? "!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))"
                                                              : "(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))")};
        }
        agree(top, p[0], "the top index", "the typing " + ce::treeToExpr(&leaf));
        agree(successorName, p[2], "the successor function", "the typing " + ce::treeToExpr(&leaf));
        addTyping(positiveAtomText(*leaf.right), bound[0], 1);
    };
    for (const ce::TreeNode1* leaf : conjunctionLeaves(root)) {
        if (isAtomNode(*leaf)) {
            const std::string atom = positiveAtomText(*leaf);
            if (ce::extractExpression(atom) != kWordTyping) {
                throw HardwareCompileError{name, atom + " is neither a word typing (sequence[N,+,i0,n,W]) nor the cell clause"};
            }
            addTyping(atom, std::string(), 0);
            continue;
        }
        if (leaf->value.rfind("!>", 0) == 0 && leaf->left != nullptr && leaf->right != nullptr
            && isNegatedAtomNode(*leaf->right) && ce::extractExpression(positiveAtomText(*leaf->right)) == kWordTyping) {
            addLongTyping(*leaf, true);
            continue;
        }
        if (leaf->value.rfind(">", 0) != 0) {
            throw HardwareCompileError{name, ce::treeToExpr(leaf)
                                                 + " is neither a word typing (sequence[N,+,i0,n,W]) nor the cell clause"};
        }
        assert(leaf->left != nullptr && leaf->right != nullptr && "readWordTypings: an implication has a premise and a conclusion");
        if (isAtomNode(*leaf->right) && ce::extractExpression(positiveAtomText(*leaf->right)) == kWordTyping) {
            addLongTyping(*leaf, false);
            continue;
        }
        typings.clauses.push_back(leaf);
    }
    assert(!typings.clauses.empty() && "readWordTypings: an array body holds a universal implication (isArrayBody)");
    if (highOf.empty()) {
        throw HardwareCompileError{name, "the array types no word; a word typing is (sequence[N,+,i0,n,W])"};
    }
    if (top.empty()) {
        throw HardwareCompileError{name, "no word of the array ends at the top index; one typing is (sequence[N,+,i0,n,W])"};
    }

    return typings;
}

/// @brief Compile an array definition: words typed by `sequence` and one
///        cell per index.
///
/// @details
/// The body is a conjunction whose leaves are, in any order:
/// - word typings `(sequence[N,+,i0,n,W])`: the parameter W is a word with
///   one bit at every index 0..n, n the top index parameter;
/// - long typings `(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))`, or the same
///   as an existence `!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))`: W
///   reaches one index further, 0..n+1, s the successor function;
/// - exactly one cell clause, a chain of implications whose premises are
///   function values: `(in2[i,a,W])` reads the word W at the cell's index
///   i (the first premise names the index), `(in2[i,j,s])` names the next
///   index j, `(in2[j,y,W])` reads W there; its conclusion applies one
///   module of bits to these values, to `i0` / `i1` and to one-bit
///   parameters every cell reads.
/// The cell module is compiled first. A word the cell's outputs never
/// drive is an input word; a word driven at the cell's index over its
/// whole range 0..n is an output word; a word of range 0..n+1 driven at
/// the next index is split into the input bit `<W>_0` and the output word
/// of the indices 1..n+1; a one-bit parameter the cell reads is an input
/// port every cell receives. Every other pattern (two driving outputs, an
/// element outside the range, an element no cell drives, a cell reading
/// the element it drives, an unconnected word, a shared bit on an output)
/// is an unsupported construction. A parameter must be a word, a bit the
/// cell reads, the top index, a constant or one of the names the typings
/// and the clause use for the number set, the addition and the successor
/// function. The ports follow the parameters' order.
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
    WordTypings typings = readWordTypings(definition, root);
    std::map<std::string, int>& highOf = typings.highOf;
    const std::string& setName = typings.set;
    const std::string& plusName = typings.plus;
    std::string& successorName = typings.successor;
    const std::string& top = typings.top;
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
    if (typings.clauses.size() > 1) {
        throw HardwareCompileError{name, "the array has two cell clauses; the second is " + ce::treeToExpr(typings.clauses[1])};
    }
    const ce::TreeNode1* clause = typings.clauses[0];

    // Pre-scan which bound variables are used as an index of a later function value: distinguishes a read-only
    // untyped input word (such as sumWord's C) from the successor function s.
    std::set<std::string> usedAsIndex;
    for (const ce::TreeNode1* scan = clause; scan != nullptr && scan->value.rfind(">", 0) == 0; scan = scan->right) {
        if (scan->left != nullptr && isAtomNode(*scan->left)) {
            const std::string p = positiveAtomText(*scan->left);
            if (ce::extractExpression(p) == kFunctionValue) {
                const std::vector<std::string> pa = ce::getArgs(p);
                if (pa.size() == 3) usedAsIndex.insert(pa[0]);
            }
        }
    }

    // The cell clause: index variables with their offset from the cell's index, value variables with their element.
    std::map<std::string, int> indexOffset;
    std::map<std::string, std::pair<std::string, int>> valueOf;
    std::set<std::string> untypedWords;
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
        const bool isTypedWord = highOf.count(function) != 0;
        const bool isUntypedWord = !isTypedWord && usedAsIndex.count(result) == 0 && isParameter(function)
                                   && !isBitConstantName(function) && function != setName && function != plusName
                                   && function != top && function != successorName;
        if (isTypedWord || isUntypedWord) {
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
            if (isUntypedWord) untypedWords.insert(function);
            valueOf[result] = std::make_pair(function, index->second);
        } else {
            const auto index = indexOffset.find(at);
            if (index == indexOffset.end()) {
                throw HardwareCompileError{name, "the premise " + premise + " applies " + function + " to " + at
                                                     + ", which is no index of the cell; " + function
                                                     + " is no word either"};
            }
            agree(successorName, function, "the successor function", "the premise " + premise);
            if (untypedWords.count(function) != 0) {
                throw HardwareCompileError{name, "the premise " + premise + " uses " + function
                                                     + " as the successor function; an earlier premise uses it as an untyped"
                                                       " word"};
            }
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
    if (calleeModule.kind != ModuleKind::TruthTable && calleeModule.kind != ModuleKind::Structural) {
        throw HardwareCompileError{name, "the cell " + cellApplication + " is itself " + moduleKindText(calleeModule.kind)
                                             + "; a cell is a module of bits"};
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
        const bool structureName = argument == top || argument == setName || argument == plusName
                                   || argument == successorName || highOf.count(argument) != 0
                                   || untypedWords.count(argument) != 0;
        if (value != valueOf.end()) {
            connection.word = value->second.first;
            connection.offset = value->second.second;
        } else if (isParameter(argument) && isBitConstantName(argument)) {
            if (port.direction == PortDirection::Output) {
                throw HardwareCompileError{name, "the cell " + cellApplication + " connects the constant " + argument
                                                     + " to the output " + slot + " of " + callee};
            }
            connection.constant = bitConstantValue(argument);
        } else if (isParameter(argument) && !structureName) {
            // A one-bit parameter of the array: every cell reads the same bit (a multiplexer's select).
            if (port.direction == PortDirection::Output) {
                throw HardwareCompileError{name, "the cell " + cellApplication + " connects the parameter " + argument
                                                     + " to the output " + slot + " of " + callee
                                                     + "; a bit every cell shares is an input of the cells"};
            }
            connection.bit = argument;
        } else {
            throw HardwareCompileError{name, "the argument " + argument + " of the cell " + cellApplication
                                                 + " is neither a word's value the clause reads, a constant i0 or i1, nor a"
                                                   " one-bit parameter every cell reads"};
        }
        module.cell.push_back(connection);
    }
    assert(portIndex == calleeModule.ports.size() && "compileArray: every port of the cell is connected");
    module.cellModule = callee;
    module.cellMpl = cellApplication;
    module.indexParameter = top;

    // The words and the shared bits in parameter order, with the direction the cell gives each word.
    for (const std::string& parameter : definition.parameters) {
        const auto typed = highOf.find(parameter);
        const bool isTypedWord = typed != highOf.end();
        const bool isUntypedWord = !isTypedWord && untypedWords.count(parameter) != 0;
        if (!isTypedWord && !isUntypedWord) {
            if (isBitConstantName(parameter) || parameter == setName || parameter == plusName
                || parameter == successorName || parameter == top) {
                continue;
            }
            const bool shared = std::any_of(module.cell.begin(), module.cell.end(),
                                            [&parameter](const ArrayConnection& c) { return c.bit == parameter; });
            if (shared) {
                module.bits.push_back(parameter);
                continue;
            }
            throw HardwareCompileError{name, "the parameter " + parameter
                                                 + " is neither a word (typed by sequence), a bit the cell reads, the top"
                                                   " index, a constant i0 or i1, nor a name of the number set, the addition"
                                                   " or the successor function"};
        }
        const int high = isTypedWord ? typed->second : 0;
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
        word.typed = isTypedWord;
        if (!driven.empty()) {
            if (!isTypedWord) {
                throw HardwareCompileError{name, "the output word " + parameter
                                                     + " is not typed by sequence; only read-only input words may omit sequence"};
            }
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
    for (const std::string& parameter : definition.parameters) {
        if (std::find(module.bits.begin(), module.bits.end(), parameter) != module.bits.end()) {
            claim(parameter, "port");
            module.ports.push_back(HardwarePort{parameter, PortDirection::Input, std::string()});
            continue;
        }
        const auto found = std::find_if(module.words.begin(), module.words.end(),
                                        [&parameter](const HardwareWord& w) { return w.name == parameter; });
        if (found == module.words.end()) continue;
        const HardwareWord& word = *found;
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
    for (const std::string& parameter : definition.parameters) {
        const bool bit = std::find(module.bits.begin(), module.bits.end(), parameter) != module.bits.end();
        const bool isWord = highOf.count(parameter) != 0 || untypedWords.count(parameter) != 0;
        module.parameterRoles.push_back(isBitConstantName(parameter) ? "constant"
                                        : isWord                       ? "word"
                                        : bit                          ? "bit"
                                        : parameter == top             ? "top"
                                        : parameter == setName         ? "set"
                                        : parameter == plusName        ? "plus"
                                                                       : "successor");
    }
}

/// @brief Compile a wiring array: word elements assigned under index
///        conditions.
///
/// @details
/// `readWordTypings` gives the words, every one over 0..n. Each clause is
/// walked premise by premise: `indexShift` keeps each index variable as the
/// loop index plus a number of shift amounts, `valueWord` each value variable
/// with the word it reads. The first index a premise needs becomes the loop
/// index. A step `(in3[x,k,y,+])` defines y = x + k from x, or x = y - k from
/// y, which adds the condition k <= y (the natural number x exists); the
/// order MPLs add their conditions; the conclusion's write ends the clause.
/// The shift amount is the one parameter that is no word, no constant, no
/// part of the number structure and no top index; steps and conditions name
/// it alike. The bounded evaluation then runs every clause at every loop
/// index 0..n + k + 2 for n = 0..3 and k = 0..5 (k = 0 only without a shift
/// amount) and checks the loop's range, the written indices and that every
/// element of every output word is written exactly once.
///
/// @param definition The definition.
/// @param root       The parsed body.
/// @param module     Receives ports, words, clauses, parameters and roles.
void HardwareCompiler::compileWiring(const MplDefinition& definition, const ce::TreeNode1& root, HardwareModule& module) {
    const std::string& name = definition.name;
    const auto entry = interfaces_.find(name);
    assert(entry != interfaces_.end() && entry->second.slots.size() == definition.parameters.size()
           && "compileWiring: interfaces.json names exactly the interface line's parameters (I-353)");
    (void)entry;
    const auto isParameter = [&definition](const std::string& text) {
        return std::find(definition.parameters.begin(), definition.parameters.end(), text) != definition.parameters.end();
    };
    const WordTypings typings = readWordTypings(definition, root);
    const std::string& top = typings.top;
    for (const auto& typed : typings.highOf) {
        if (typed.second != 0) {
            throw HardwareCompileError{name, "the word " + typed.first + " reaches past the top index " + top
                                                 + "; the words of a wiring array are typed over 0.." + top};
        }
    }
    std::string shift;
    const auto shiftName = [&](const std::string& given, const std::string& where) {
        if (!isParameter(given) || isBitConstantName(given) || given == top || given == typings.set || given == typings.plus
            || typings.highOf.count(given) != 0) {
            throw HardwareCompileError{name, where + " names " + given + " as the shift amount, which is no parameter for it"};
        }
        if (shift.empty()) shift = given;
        if (shift != given) {
            throw HardwareCompileError{name, where + " names " + given + " as the shift amount; an earlier element names "
                                                 + shift};
        }
    };
    std::set<std::string> read;
    std::set<std::string> written;
    for (const ce::TreeNode1* leaf : typings.clauses) {
        WiringClause clause{std::string(), {}, std::string(), 0, std::string(), 0, -1, ce::treeToExpr(leaf)};
        std::map<std::string, int> indexShift;
        std::map<std::string, std::string> valueWord;
        std::set<std::string> bound;
        const auto isNew = [&](const std::string& variable) {
            return bound.count(variable) != 0 && indexShift.count(variable) == 0 && valueWord.count(variable) == 0;
        };
        const auto startLoop = [&](const std::string& variable) {
            clause.index = variable;
            indexShift[variable] = 0;
        };
        // An operand of an order condition: an index the clause defines, the top index or the shift amount.
        const auto term = [&](const std::string& operand, const std::string& where) {
            if (operand == top) return WiringTerm{operand, 0};
            const auto known = indexShift.find(operand);
            if (known != indexShift.end()) return WiringTerm{std::string(), known->second};
            if (clause.index.empty() && isNew(operand)) {
                startLoop(operand);
                return WiringTerm{std::string(), 0};
            }
            if (bound.count(operand) != 0) {
                throw HardwareCompileError{name, where + " names " + operand
                                                     + ", which no premise before it defines as an index"};
            }
            shiftName(operand, where);
            return WiringTerm{operand, 0};
        };
        const ce::TreeNode1* node = leaf;
        while (true) {
            assert(node->left != nullptr && node->right != nullptr && "compileWiring: an implication has a premise and a conclusion");
            for (const std::string& variable : ce::getArgs(node->value)) {
                if (isParameter(variable) || isBitConstantName(variable)) {
                    throw HardwareCompileError{name, "the clause binds " + variable + ", which is a parameter"};
                }
                if (!bound.insert(variable).second) {
                    throw HardwareCompileError{name, "the clause binds " + variable + " twice"};
                }
            }
            const std::string premise = isAtomNode(*node->left) ? positiveAtomText(*node->left) : std::string();
            const std::string what = premise.empty() ? std::string() : ce::extractExpression(premise);
            const std::vector<std::string> a = premise.empty() ? std::vector<std::string>() : ce::getArgs(premise);
            const std::string where = "the premise " + (premise.empty() ? ce::treeToExpr(node->left) : premise);
            if (what == kFunctionValue && a.size() == 3 && typings.highOf.count(a[2]) != 0) {
                if (clause.index.empty() && isNew(a[0])) startLoop(a[0]);
                const auto at = indexShift.find(a[0]);
                if (at == indexShift.end() || at->second != 0) {
                    throw HardwareCompileError{name, where + " reads " + a[2] + " at " + a[0]
                                                         + "; a clause reads a word at its loop index only"};
                }
                if (!isNew(a[1])) {
                    throw HardwareCompileError{name, where + " gives no new bound variable its value"};
                }
                valueWord[a[1]] = a[2];
                read.insert(a[2]);
            } else if (what == kArithmetic && a.size() == 4) {
                if (a[3] != typings.plus) {
                    throw HardwareCompileError{name, where + " is no step with the addition " + typings.plus};
                }
                shiftName(a[1], where);
                const bool from = indexShift.count(a[0]) != 0;
                const bool to = indexShift.count(a[2]) != 0;
                if (!from && !to && clause.index.empty() && isNew(a[0]) && isNew(a[2])) {
                    startLoop(a[0]);
                    indexShift[a[2]] = 1;
                } else if (from && !to && isNew(a[2])) {
                    indexShift[a[2]] = indexShift[a[0]] + 1;
                } else if (!from && to && isNew(a[0])) {
                    indexShift[a[0]] = indexShift[a[2]] - 1;
                    clause.conditions.push_back(
                        WiringCondition{WiringTerm{shift, 0}, "<=", WiringTerm{std::string(), indexShift[a[2]]}, premise});
                } else {
                    throw HardwareCompileError{name, where + " defines no new index from one the clause defines before it"};
                }
                if (indexShift[a[0]] < -1 || indexShift[a[0]] > 1 || indexShift[a[2]] < -1 || indexShift[a[2]] > 1) {
                    throw HardwareCompileError{name, where + " reaches more than one shift amount from the loop index"};
                }
            } else if ((what == kStrictOrder || what == kPreorder) && a.size() == 4) {
                checkNamedDefinition(what, name);
                if (a[0] != typings.set || a[1] != typings.plus) {
                    throw HardwareCompileError{name, where + " orders by other than the number set " + typings.set
                                                         + " and the addition " + typings.plus};
                }
                const WiringTerm left = term(a[2], where);
                const WiringTerm right = term(a[3], where);
                clause.conditions.push_back(WiringCondition{left, what == kStrictOrder ? "<" : "<=", right, premise});
            } else {
                throw HardwareCompileError{name, where + " of the clause is no read (in2[i,a,W]) of a word, no step"
                                                         " (in3[i,k,j,+]) and no order (strictOrder[N,+,a,b]) or"
                                                         " (preorder[N,+,a,b])"};
            }
            const ce::TreeNode1& rest = *node->right;
            if (rest.value.rfind(">", 0) == 0) {
                node = &rest;
                continue;
            }
            assert(isAtomNode(rest) && ce::extractExpression(positiveAtomText(rest)) == kFunctionValue
                   && "compileWiring: a clause ends in a function value (isWiringBody)");
            const std::string conclusion = positiveAtomText(rest);
            const std::vector<std::string> c = ce::getArgs(conclusion);
            if (c.size() != 3 || typings.highOf.count(c[2]) == 0) {
                throw HardwareCompileError{name, "the clause ends with " + conclusion + ", which writes no word"};
            }
            const auto at = indexShift.find(c[0]);
            if (at == indexShift.end()) {
                throw HardwareCompileError{name, "the conclusion " + conclusion + " writes " + c[2] + " at " + c[0]
                                                     + ", which is no index the clause defines"};
            }
            clause.target = c[2];
            clause.targetShift = at->second;
            const auto value = valueWord.find(c[1]);
            if (value != valueWord.end()) {
                clause.source = value->second;
            } else if (isParameter(c[1]) && isBitConstantName(c[1])) {
                clause.constant = bitConstantValue(c[1]);
            } else {
                throw HardwareCompileError{name, "the conclusion " + conclusion + " writes " + c[1]
                                                     + ", which is neither a value the clause reads nor a constant i0 or i1"};
            }
            written.insert(c[2]);
            break;
        }
        module.clauses.push_back(clause);
    }
    for (const std::string& word : read) {
        if (written.count(word) != 0) {
            throw HardwareCompileError{name, "the word " + word + " is read and written by the clauses"};
        }
    }

    // The clauses at small top indices and shift amounts: the loop covers them, they write inside their words, once.
    for (int n = 0; n <= kWiringCheckTopIndex; ++n) {
        for (int k = 0; k <= (shift.empty() ? 0 : n + 2); ++k) {
            const std::string at = " (" + top + " = " + std::to_string(n) + (shift.empty() ? std::string() : ", " + shift
                                   + " = " + std::to_string(k)) + ")";
            std::map<std::pair<std::string, int>, int> writes;
            for (const WiringClause& clause : module.clauses) {
                for (int loop = 0; loop <= n + k + 2; ++loop) {
                    const auto valueOf = [&](const WiringTerm& t) {
                        return t.parameter.empty() ? loop + t.shift * k : (t.parameter == top ? n : k);
                    };
                    bool holds = clause.source.empty() || loop <= n;
                    for (const WiringCondition& condition : clause.conditions) {
                        const int left = valueOf(condition.left);
                        const int right = valueOf(condition.right);
                        holds = holds && (condition.relation == "<" ? left < right : left <= right);
                    }
                    if (!holds) continue;
                    if (loop > n) {
                        throw HardwareCompileError{name, "the clause " + clause.mpl + " holds at " + clause.index + " = "
                                                             + std::to_string(loop) + at + ", beyond the loop over 0.." + top
                                                             + "; a premise must keep " + clause.index + " within 0.." + top};
                    }
                    const int element = loop + clause.targetShift * k;
                    if (element < 0 || element > n) {
                        throw HardwareCompileError{name, "the clause " + clause.mpl + " writes " + clause.target
                                                             + " at the index " + std::to_string(element) + at
                                                             + ", outside the word; a condition must keep the element"
                                                               " within 0.." + top};
                    }
                    ++writes[std::make_pair(clause.target, element)];
                }
            }
            for (const std::string& word : written) {
                for (int element = 0; element <= n; ++element) {
                    const int count = writes[std::make_pair(word, element)];
                    if (count != 1) {
                        throw HardwareCompileError{name, "the element " + word + "[" + std::to_string(element) + "]" + at
                                                             + " is written by " + (count == 0 ? std::string("no clause")
                                                             : std::to_string(count) + " clauses")
                                                             + "; a wiring array writes every element of an output word once"};
                    }
                }
            }
        }
    }

    // The ports and the parameters' roles; SystemVerilog names once each.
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
    if (!shift.empty()) claim(shift, "parameter");
    for (const std::string& parameter : definition.parameters) {
        if (isBitConstantName(parameter)) {
            module.parameterRoles.push_back("constant");
        } else if (parameter == typings.set) {
            module.parameterRoles.push_back("set");
        } else if (parameter == typings.plus) {
            module.parameterRoles.push_back("plus");
        } else if (parameter == top) {
            module.parameterRoles.push_back("top");
        } else if (parameter == shift) {
            module.parameterRoles.push_back("shift");
        } else if (typings.highOf.count(parameter) != 0) {
            if (read.count(parameter) == 0 && written.count(parameter) == 0) {
                throw HardwareCompileError{name, "the word " + parameter + " meets no clause"};
            }
            module.parameterRoles.push_back("word");
            const PortDirection direction = written.count(parameter) != 0 ? PortDirection::Output : PortDirection::Input;
            module.words.push_back(HardwareWord{parameter, 0, direction, false});
            claim(parameter, "port");
            module.ports.push_back(HardwarePort{parameter, direction, "[" + top + ":0]"});
        } else {
            throw HardwareCompileError{name, "the parameter " + parameter + " is neither a word (typed by sequence), the top"
                                                 " index, the shift amount, a constant i0 or i1, nor a name of the number"
                                                 " set or the addition"};
        }
    }
    for (std::size_t c = 0; c < module.clauses.size(); ++c) {
        const std::string& index = module.clauses[c].index;
        if (!isSystemVerilogIdentifier(index) || isSystemVerilogKeyword(index) || names.count(index) != 0) {
            throw HardwareCompileError{name, "the loop index " + index + " of the clause " + module.clauses[c].mpl
                                                 + " is no SystemVerilog name of its own"};
        }
        claim("gen_" + module.clauses[c].target + "_" + std::to_string(c + 1), "label");
    }
    if (written.empty()) {
        throw HardwareCompileError{name, name + " has no output word; no clause writes a word"};
    }
    module.indexParameter = top;
    module.shiftParameter = shift;
}

/// @brief Compile a guarded array: guarded generate clauses over typed words
///        instantiating bit-level cells or direct assignments.
///
/// @details
/// Reads typed `0..n` words via `readWordTypings`. Each universal clause walks
/// its premises (`in2` word bindings, `in` index typing, `strictOrder` /
/// `preorder` over `+`, `preorder` over `*` for divisibility, and
/// `lowerInClass`) and either records a direct word-element equality or
/// unfolds a single-index cell helper (`isCellHelperMpl`) — or a direct
/// bit-level module application — into bit-level instances over `W[i]` and
/// `W[i - k]`. Resolves direct-equality direction from the cell-driven word
/// set, checks bounded single-driver and in-bounds invariants over
/// `0..kWiringCheckTopIndex`, claims all SystemVerilog names, and populates
/// ports and `parameterRoles`.
///
/// @param definition The definition (its parameters).
/// @param root       The parsed body (`isGuardedArrayBody`).
/// @param module     Receives ports, words, guarded clauses, parameters and roles.
void HardwareCompiler::compileGuardedArray(const MplDefinition& definition, const ce::TreeNode1& root,
                                           HardwareModule& module) {
    const std::string& name = definition.name;
    const auto entry = interfaces_.find(name);
    assert(entry != interfaces_.end() && entry->second.slots.size() == definition.parameters.size()
           && "compileGuardedArray: interfaces.json names exactly the interface line's parameters (I-353)");
    (void)entry;
    const auto isParameter = [&definition](const std::string& text) {
        return std::find(definition.parameters.begin(), definition.parameters.end(), text) != definition.parameters.end();
    };
    const WordTypings typings = readWordTypings(definition, root);
    const std::string& top = typings.top;
    for (const auto& entryWord : typings.highOf) {
        if (entryWord.second != 0) {
            throw HardwareCompileError{name, "the word " + entryWord.first + " of the guarded array reaches past " + top
                                                 + "; every word of a guarded array has indices 0.." + top};
        }
    }
    std::string shift;
    std::string times;
    std::string modulus;
    const auto agreeParam = [&](std::string& held, const std::string& given, const std::string& what,
                                const std::string& where) {
        if (!isParameter(given) || isBitConstantName(given) || given == typings.set || given == typings.plus
            || given == top || typings.highOf.count(given) != 0) {
            throw HardwareCompileError{name, where + " names " + given + " as " + what + ", which is no parameter for it"};
        }
        if ((&held != &shift && given == shift) || (&held != &times && given == times)
            || (&held != &modulus && given == modulus)) {
            throw HardwareCompileError{name, where + " names " + given + " as " + what
                                                 + ", which already has another parameter role"};
        }
        if (held.empty()) held = given;
        if (held != given) {
            throw HardwareCompileError{name, where + " names " + given + " as " + what + "; an earlier element names " + held};
        }
    };

    struct PendingAssign {
        std::size_t clauseIndex;
        std::string wordA;
        int shiftA;
        std::string wordB;
        int shiftB;
    };
    std::vector<PendingAssign> pendingAssigns;
    std::set<std::string> cellDriven;
    std::set<std::string> cellRead;
    std::set<std::string> directWritten;
    std::set<std::string> sharedBits;
    std::vector<bool> clauseReadsWord;
    std::vector<bool> clauseNeedsShifted;

    for (const ce::TreeNode1* leaf : typings.clauses) {
        GuardedClause clause;
        clause.mpl = ce::treeToExpr(leaf);
        std::set<std::string> bound;
        std::map<std::string, int> indexShift;
        std::map<std::string, std::pair<std::string, int>> valueOf;
        bool hasLowerDiv = false;
        bool hasWordPremise = false;
        bool needsShifted = false;
        const auto isNew = [&](const std::string& v) {
            return bound.count(v) != 0 && indexShift.count(v) == 0 && valueOf.count(v) == 0;
        };
        const auto startLoop = [&](const std::string& v) {
            clause.index = v;
            indexShift[v] = 0;
        };
        const auto orderTerm = [&](const std::string& operand, const std::string& where) {
            if (operand == top) return WiringTerm{operand, 0};
            const auto known = indexShift.find(operand);
            if (known != indexShift.end()) return WiringTerm{std::string(), known->second};
            if (clause.index.empty() && isNew(operand)) {
                startLoop(operand);
                return WiringTerm{std::string(), 0};
            }
            if (bound.count(operand) != 0) {
                throw HardwareCompileError{name, where + " names " + operand
                                                     + ", which no premise before it defines as an index"};
            }
            agreeParam(shift, operand, "the shift amount", where);
            return WiringTerm{operand, 0};
        };

        const ce::TreeNode1* node = leaf;
        while (true) {
            assert(node->left != nullptr && node->right != nullptr
                   && "compileGuardedArray: an implication has a premise and a conclusion");
            for (const std::string& variable : ce::getArgs(node->value)) {
                if (isParameter(variable) || isBitConstantName(variable)) {
                    throw HardwareCompileError{name, "the clause binds " + variable + ", which is a parameter"};
                }
                if (!bound.insert(variable).second) {
                    throw HardwareCompileError{name, "the clause binds " + variable + " twice"};
                }
            }
            const std::string premise = isAtomNode(*node->left) ? positiveAtomText(*node->left) : std::string();
            const std::string what = premise.empty() ? std::string() : ce::extractExpression(premise);
            const std::vector<std::string> a = premise.empty() ? std::vector<std::string>() : ce::getArgs(premise);
            const std::string where = "the premise " + (premise.empty() ? ce::treeToExpr(node->left) : premise);

            if (what == kFunctionValue && a.size() == 3 && typings.highOf.count(a[2]) != 0) {
                if (clause.index.empty() && isNew(a[0])) startLoop(a[0]);
                const auto at = indexShift.find(a[0]);
                if (at == indexShift.end() || at->second != 0) {
                    throw HardwareCompileError{name, where + " reads " + a[2] + " at " + a[0]
                                                         + "; a guarded clause binds words at its loop index only"};
                }
                if (!isNew(a[1])) {
                    throw HardwareCompileError{name, where + " gives no new bound variable its value"};
                }
                valueOf[a[1]] = std::make_pair(a[2], 0);
                hasWordPremise = true;
            } else if (what == kMembership && a.size() == 2) {
                if (a[1] != typings.set) {
                    throw HardwareCompileError{name, where + " types membership in " + a[1] + ", not the number set "
                                                         + typings.set};
                }
                if (clause.index.empty() && isNew(a[0])) startLoop(a[0]);
                if (a[0] != clause.index) {
                    throw HardwareCompileError{name, where + " types " + a[0] + ", not the loop index " + clause.index};
                }
            } else if (what == kStrictOrder && a.size() == 4) {
                checkNamedDefinition(kStrictOrder, name);
                if (a[0] != typings.set || a[1] != typings.plus) {
                    throw HardwareCompileError{name, where + " orders by other than the number set " + typings.set
                                                         + " and the addition " + typings.plus};
                }
                const WiringTerm left = orderTerm(a[2], where);
                const WiringTerm right = orderTerm(a[3], where);
                clause.conditions.push_back(GuardedCondition{"<", left, right, std::string(), std::string(), premise});
            } else if (what == kPreorder && a.size() == 4) {
                checkNamedDefinition(kPreorder, name);
                if (a[0] != typings.set) {
                    throw HardwareCompileError{name, where + " orders by other than the number set " + typings.set};
                }
                if (a[1] == typings.plus) {
                    const WiringTerm left = orderTerm(a[2], where);
                    const WiringTerm right = orderTerm(a[3], where);
                    clause.conditions.push_back(GuardedCondition{"<=", left, right, std::string(), std::string(), premise});
                } else {
                    agreeParam(times, a[1], "the multiplication", where);
                    agreeParam(modulus, a[2], "the modulus", where);
                    if (clause.index.empty() && isNew(a[3])) startLoop(a[3]);
                    if (a[3] != clause.index) {
                        throw HardwareCompileError{name, where + " tests divisibility of " + a[3] + ", not the loop index "
                                                             + clause.index};
                    }
                    clause.conditions.push_back(
                        GuardedCondition{"div", WiringTerm{}, WiringTerm{}, std::string(), modulus, premise});
                }
            } else if (what == kLowerInClass && a.size() == 6) {
                checkNamedDefinition(kLowerInClass, name);
                if (a[0] != typings.set || a[1] != typings.plus) {
                    throw HardwareCompileError{name, where + " names " + a[0] + " and " + a[1]
                                                         + ", not the number set " + typings.set + " and the addition "
                                                         + typings.plus};
                }
                agreeParam(times, a[2], "the multiplication", where);
                agreeParam(shift, a[3], "the shift amount", where);
                agreeParam(modulus, a[4], "the modulus", where);
                if (clause.index.empty() && isNew(a[5])) startLoop(a[5]);
                if (a[5] != clause.index) {
                    throw HardwareCompileError{name, where + " tests " + a[5] + ", not the loop index " + clause.index};
                }
                hasLowerDiv = true;
                clause.conditions.push_back(
                    GuardedCondition{"lower_div", WiringTerm{}, WiringTerm{}, shift, modulus, premise});
            } else {
                throw HardwareCompileError{name, where + " is not a supported premise of a guarded array clause"};
            }

            const ce::TreeNode1& rest = *node->right;
            if (rest.value.rfind(">", 0) == 0) {
                node = &rest;
                continue;
            }
            if (!isAtomNode(rest)) {
                throw HardwareCompileError{name, "the guarded clause ends with " + ce::treeToExpr(&rest)
                                                     + ", which is not a positive atom"};
            }
            const std::string conclusion = positiveAtomText(rest);
            const std::string callee = ce::extractExpression(conclusion);
            const std::vector<std::string> cArgs = ce::getArgs(conclusion);
            if (clause.index.empty()) {
                throw HardwareCompileError{name, "the guarded clause " + clause.mpl + " binds no loop index"};
            }

            if (callee == kFunctionValue) {
                if (cArgs.size() != 3 || typings.highOf.count(cArgs[2]) == 0) {
                    throw HardwareCompileError{name, "the clause ends with " + conclusion + ", which names no typed word"};
                }
                const auto at = indexShift.find(cArgs[0]);
                if (at == indexShift.end()) {
                    throw HardwareCompileError{name, "the conclusion " + conclusion + " indexes " + cArgs[2] + " at "
                                                         + cArgs[0] + ", which is no index the clause defines"};
                }
                clause.isAssign = true;
                const auto val = valueOf.find(cArgs[1]);
                if (val != valueOf.end()) {
                    pendingAssigns.push_back(PendingAssign{module.guardedClauses.size(), val->second.first,
                                                           val->second.second, cArgs[2], at->second});
                } else if (isParameter(cArgs[1]) && isBitConstantName(cArgs[1])) {
                    clause.target = cArgs[2];
                    clause.targetShift = at->second;
                    clause.constant = bitConstantValue(cArgs[1]);
                    directWritten.insert(cArgs[2]);
                } else {
                    throw HardwareCompileError{name, "the conclusion " + conclusion + " assigns " + cArgs[1]
                                                         + ", which is neither a bound word element nor a constant i0 or i1"};
                }
                break;
            }

            const auto calleeEntry = interfaces_.find(callee);
            if (calleeEntry == interfaces_.end()) {
                throw HardwareCompileError{name, "the clause conclusion " + conclusion + " applies " + callee
                                                     + ", which is not an MPL of the folder"};
            }
            if (calleeEntry->second.atomic) {
                throw HardwareCompileError{name, "the clause conclusion " + conclusion + " applies the atomic MPL " + callee
                                                     + ", which has no hardware form"};
            }
            if (cArgs.size() != calleeEntry->second.slots.size()) {
                throw HardwareCompileError{name, "the clause conclusion " + conclusion + " has "
                                                     + std::to_string(cArgs.size()) + " arguments; " + callee + " has "
                                                     + std::to_string(calleeEntry->second.slots.size()) + " parameters"};
            }

            std::map<std::string, int> clauseCallCounts;
            const auto addBitCall = [&](const std::string& callText,
                                        const std::map<std::string, std::string>& sub,
                                        const std::map<std::string, std::pair<std::string, int>>& localVals) {
                const std::string bitCallee = ce::extractExpression(callText);
                const std::vector<std::string> bitArgs = ce::getArgs(callText);
                const auto bitEntry = interfaces_.find(bitCallee);
                if (bitEntry == interfaces_.end() || bitEntry->second.atomic) {
                    throw HardwareCompileError{name, "the cell call " + callText + " applies " + bitCallee
                                                         + ", which is not a non-atomic MPL of the folder"};
                }
                const auto open = std::find(inProgress_.begin(), inProgress_.end(), bitCallee);
                if (open != inProgress_.end()) {
                    std::string chain;
                    for (auto it = open; it != inProgress_.end(); ++it) chain += *it + " -> ";
                    chain += bitCallee;
                    throw HardwareCompileError{name, "the cell call " + callText + " closes a cycle of definitions " + chain};
                }
                if (bitArgs.size() != bitEntry->second.slots.size()) {
                    throw HardwareCompileError{name, "the cell call " + callText + " has " + std::to_string(bitArgs.size())
                                                         + " arguments; " + bitCallee + " has "
                                                         + std::to_string(bitEntry->second.slots.size()) + " parameters"};
                }
                const std::size_t bitIndex = compileDefinition(bitCallee);
                const HardwareModule bitModule = design_.modules[bitIndex];
                if (bitModule.kind != ModuleKind::TruthTable && bitModule.kind != ModuleKind::Structural) {
                    throw HardwareCompileError{name, "the cell call " + callText + " applies " + bitCallee + ", "
                                                         + moduleKindText(bitModule.kind)
                                                         + "; a guarded array instantiates modules of bits only"};
                }
                const std::vector<std::string>& bitParams = parameters_.at(bitCallee);
                GuardedCellCall call;
                call.module = bitCallee;
                call.name = bitCallee + "_" + std::to_string(++clauseCallCounts[bitCallee]);
                call.mpl = callText;
                std::size_t portIndex = 0;
                for (std::size_t j = 0; j < bitArgs.size(); ++j) {
                    const std::string& slot = bitParams[j];
                    const std::string& rawArg = bitArgs[j];
                    const auto subIt = sub.find(rawArg);
                    const std::string mapped = subIt != sub.end() ? subIt->second : rawArg;
                    if (isBitConstantName(slot)) {
                        if (mapped != slot || !isParameter(mapped)) {
                            throw HardwareCompileError{name, "the cell call " + callText + " gives the constant slot " + slot
                                                                 + " of " + bitCallee + " the argument " + mapped
                                                                 + "; a constant slot receives the same constant"};
                        }
                        continue;
                    }
                    assert(portIndex < bitModule.ports.size() && bitModule.ports[portIndex].name == slot
                           && "compileGuardedArray: bit-module ports match parameters without constants");
                    const HardwarePort& port = bitModule.ports[portIndex++];
                    GuardedConnection conn{port.name, port.direction, std::string(), 0, -1};
                    const auto localIt = localVals.find(rawArg);
                    const auto outerIt = valueOf.find(mapped);
                    const bool structureName = mapped == top || mapped == typings.set || mapped == typings.plus
                                               || mapped == times || mapped == shift || mapped == modulus
                                               || typings.highOf.count(mapped) != 0;
                    if (localIt != localVals.end()) {
                        conn.word = localIt->second.first;
                        conn.shift = localIt->second.second;
                    } else if (outerIt != valueOf.end()) {
                        conn.word = outerIt->second.first;
                        conn.shift = outerIt->second.second;
                    } else if (isParameter(mapped) && isBitConstantName(mapped)) {
                        if (port.direction == PortDirection::Output) {
                            throw HardwareCompileError{name, "the cell call " + callText + " connects the constant " + mapped
                                                                 + " to the output " + slot + " of " + bitCallee};
                        }
                        conn.constant = bitConstantValue(mapped);
                    } else if (isParameter(mapped) && !structureName) {
                        if (port.direction == PortDirection::Output) {
                            throw HardwareCompileError{name, "the cell call " + callText + " connects the parameter " + mapped
                                                                 + " to the output " + slot + " of " + bitCallee};
                        }
                        conn.bit = mapped;
                        sharedBits.insert(mapped);
                    } else {
                        throw HardwareCompileError{name, "the argument " + mapped + " of " + callText
                                                             + " is neither a word element, a constant i0 or i1, nor a shared"
                                                               " one-bit input"};
                    }
                    if (!conn.word.empty()) {
                        if (port.direction == PortDirection::Output) {
                            cellDriven.insert(conn.word);
                        } else {
                            cellRead.insert(conn.word);
                        }
                    }
                    call.connections.push_back(conn);
                }
                assert(portIndex == bitModule.ports.size() && "compileGuardedArray: every port of the cell call is connected");
                clause.calls.push_back(call);
            };

            if (isCellHelperMpl(callee)) {
                const MplDefinition helperDef = readMplDefinition(folder_, callee);
                assert(helperDef.parameters.size() == cArgs.size()
                       && "compileGuardedArray: helper arguments match helper parameters");
                std::map<std::string, std::string> sub;
                for (std::size_t j = 0; j < cArgs.size(); ++j) sub[helperDef.parameters[j]] = cArgs[j];
                const std::unique_ptr<ce::TreeNode1, void (*)(ce::TreeNode1*)> helperBody(ce::parseExpr(helperDef.body),
                                                                                          &ce::deleteTree);
                assert(helperBody != nullptr && helperBody->value.rfind("!>", 0) == 0
                       && "compileGuardedArray: a cell helper body is an existential chain (isCellHelperMpl)");
                const ce::TreeNode1* hNode = helperBody.get();
                std::string shiftedVar;
                std::map<std::string, std::pair<std::string, int>> localVals;
                std::vector<std::string> closing;
                const auto resolveSub = [&sub](const std::string& token) {
                    const auto it = sub.find(token);
                    return it != sub.end() ? it->second : token;
                };
                while (true) {
                    const std::vector<std::string> vars = ce::getArgs(hNode->value);
                    assert(vars.size() == 1 && "compileGuardedArray: cell helper binds one variable per binder");
                    const std::string& var = vars[0];
                    const std::string hPrem = positiveAtomText(*hNode->left);
                    const std::string hWhat = ce::extractExpression(hPrem);
                    const std::vector<std::string> hArgs = ce::getArgs(hPrem);
                    const std::string hWhere = "the helper " + callee + " premise " + hPrem;
                    if (hWhat == kArithmetic && hArgs.size() == 4) {
                        if (hArgs[0] != var || resolveSub(hArgs[3]) != typings.plus || resolveSub(hArgs[2]) != clause.index) {
                            throw HardwareCompileError{name, hWhere + " does not define a shifted index l + k = " + clause.index};
                        }
                        agreeParam(shift, resolveSub(hArgs[1]), "the shift amount", hWhere);
                        shiftedVar = var;
                        needsShifted = true;
                    } else if (hWhat == kFunctionValue && hArgs.size() == 3) {
                        const std::string word = resolveSub(hArgs[2]);
                        if (typings.highOf.count(word) == 0) {
                            throw HardwareCompileError{name, hWhere + " reads " + word + ", which is not a typed word of " + name};
                        }
                        int elemShift = 0;
                        if (hArgs[0] == shiftedVar && !shiftedVar.empty()) {
                            elemShift = -1;
                        } else if (resolveSub(hArgs[0]) == clause.index) {
                            elemShift = 0;
                        } else {
                            throw HardwareCompileError{name, hWhere + " reads " + word + " at " + hArgs[0]
                                                                 + ", not at " + clause.index + " or the shifted index"};
                        }
                        localVals[var] = std::make_pair(word, elemShift);
                    } else {
                        assert(false && "compileGuardedArray: isCellHelperMpl allows only in3 and in2 premises");
                    }
                    const ce::TreeNode1& hRest = *hNode->right;
                    if (hRest.value.rfind(">", 0) == 0) {
                        hNode = &hRest;
                        continue;
                    }
                    if (hRest.value == "!&") {
                        std::vector<const ce::TreeNode1*> leaves = conjunctionLeaves(*hRest.left);
                        const std::vector<const ce::TreeNode1*> right = conjunctionLeaves(*hRest.right);
                        leaves.insert(leaves.end(), right.begin(), right.end());
                        for (const ce::TreeNode1* l : leaves) closing.push_back(positiveAtomText(*l));
                        break;
                    }
                    assert(isNegatedAtomNode(hRest) && "compileGuardedArray: helper closes with negated conjunction or atom");
                    closing.push_back(positiveAtomText(hRest));
                    break;
                }
                for (const std::string& leafText : closing) {
                    if (ce::extractExpression(leafText) == kPreorder) {
                        checkNamedDefinition(kPreorder, name);
                        const std::vector<std::string> pArgs = ce::getArgs(leafText);
                        if (pArgs.size() != 4 || resolveSub(pArgs[0]) != typings.set || resolveSub(pArgs[1]) != times
                            || resolveSub(pArgs[2]) != modulus || pArgs[3] != shiftedVar || !hasLowerDiv) {
                            throw HardwareCompileError{name, "the helper " + callee + " states " + leafText
                                                                 + ", which is not implied by the clause's lowerInClass guard"};
                        }
                        continue;
                    }
                    addBitCall(leafText, sub, localVals);
                }
            } else {
                addBitCall(conclusion, {}, {});
            }
            break;
        }
        module.guardedClauses.push_back(clause);
        clauseReadsWord.push_back(hasWordPremise);
        clauseNeedsShifted.push_back(needsShifted);
    }

    for (const std::string& bit : sharedBits) {
        if ((!times.empty() && bit == times) || (!shift.empty() && bit == shift)
            || (!modulus.empty() && bit == modulus)) {
            throw HardwareCompileError{name, "the parameter " + bit
                                                 + " is used both as a shared one-bit input and as an integer parameter"};
        }
    }

    // Resolve direction of direct word-equality clauses from cell outputs and reads.
    std::set<std::string> written = cellDriven;
    written.insert(directWritten.begin(), directWritten.end());
    std::set<std::string> read = cellRead;
    for (const PendingAssign& pa : pendingAssigns) {
        if (pa.wordA == pa.wordB) {
            throw HardwareCompileError{name, "the clause " + module.guardedClauses[pa.clauseIndex].mpl
                                                 + " equates the word " + pa.wordA + " with itself"};
        }
        const bool aDriven = written.count(pa.wordA) != 0;
        const bool bDriven = written.count(pa.wordB) != 0;
        if (aDriven && bDriven) {
            throw HardwareCompileError{name, "the clause " + module.guardedClauses[pa.clauseIndex].mpl
                                                 + " equates two output words, " + pa.wordA + " and " + pa.wordB};
        }
        GuardedClause& clause = module.guardedClauses[pa.clauseIndex];
        const bool aIsTarget = aDriven || (!bDriven && read.count(pa.wordB) != 0 && read.count(pa.wordA) == 0);
        if (aIsTarget) {
            clause.target = pa.wordA;
            clause.targetShift = pa.shiftA;
            clause.source = pa.wordB;
            clause.sourceShift = pa.shiftB;
        } else {
            clause.target = pa.wordB;
            clause.targetShift = pa.shiftB;
            clause.source = pa.wordA;
            clause.sourceShift = pa.shiftA;
        }
        written.insert(clause.target);
        read.insert(clause.source);
    }
    for (const std::string& w : read) {
        if (written.count(w) != 0) {
            throw HardwareCompileError{name, "the word " + w + " is both read and driven by the guarded clauses"};
        }
    }
    if (written.empty()) {
        throw HardwareCompileError{name, name + " has no output word; no guarded clause drives a word"};
    }

    // Bounded verification: every clause reads and writes inside 0..n and drives each output element at most once
    // (and exactly once when there is no modulus parameter).
    const auto evalGuard = [&](const GuardedClause& clause, int loop, int n, int k, int e) {
        const auto termVal = [&](const WiringTerm& t) {
            return t.parameter.empty() ? loop + t.shift * k : (t.parameter == top ? n : k);
        };
        for (const GuardedCondition& cond : clause.conditions) {
            if (cond.kind == "<") {
                if (!(termVal(cond.left) < termVal(cond.right))) return false;
            } else if (cond.kind == "<=") {
                if (!(termVal(cond.left) <= termVal(cond.right))) return false;
            } else if (cond.kind == "div") {
                if (e <= 0 || (loop % e) != 0) return false;
            } else {
                assert(cond.kind == "lower_div" && "compileGuardedArray: known guarded condition kind");
                if (e <= 0 || loop < k || ((loop - k) % e) != 0) return false;
            }
        }
        return true;
    };

    const auto checkPoint = [&](int n, int k, int e) {
        const std::string at = " (" + top + " = " + std::to_string(n)
                               + (shift.empty() ? std::string() : ", " + shift + " = " + std::to_string(k))
                               + (modulus.empty() ? std::string() : ", " + modulus + " = " + std::to_string(e)) + ")";
        std::map<std::pair<std::string, int>, int> writes;
        for (std::size_t ci = 0; ci < module.guardedClauses.size(); ++ci) {
            const GuardedClause& clause = module.guardedClauses[ci];
            const int maxLoop = (clause.isAssign && clause.source.empty() && !clauseReadsWord[ci])
                                    ? (n + std::max(k, e) + 2)
                                    : n;
            for (int loop = 0; loop <= maxLoop; ++loop) {
                if (!evalGuard(clause, loop, n, k, e)) continue;
                if (loop > n) {
                    throw HardwareCompileError{name, "the clause " + clause.mpl + " holds at " + clause.index + " = "
                                                         + std::to_string(loop) + at + ", beyond the loop over 0.." + top
                                                         + "; a premise must keep " + clause.index + " within 0.." + top};
                }
                if (clauseNeedsShifted[ci] && loop < k) {
                    throw HardwareCompileError{name, "the clause " + clause.mpl + " requires a shifted index below 0 at "
                                                         + clause.index + " = " + std::to_string(loop) + at
                                                         + ", outside the word 0.." + top};
                }
                if (clause.isAssign) {
                    const int dst = loop + clause.targetShift * k;
                    if (dst < 0 || dst > n) {
                        throw HardwareCompileError{name, "the clause " + clause.mpl + " writes " + clause.target
                                                             + " at the index " + std::to_string(dst) + at
                                                             + ", outside the word 0.." + top};
                    }
                    if (!clause.source.empty()) {
                        const int src = loop + clause.sourceShift * k;
                        if (src < 0 || src > n) {
                            throw HardwareCompileError{name, "the clause " + clause.mpl + " reads " + clause.source
                                                                 + " at the index " + std::to_string(src) + at
                                                                 + ", outside the word 0.." + top};
                        }
                    }
                    ++writes[std::make_pair(clause.target, dst)];
                } else {
                    for (const GuardedCellCall& call : clause.calls) {
                        for (const GuardedConnection& conn : call.connections) {
                            if (conn.word.empty()) continue;
                            const int idx = loop + conn.shift * k;
                            if (idx < 0 || idx > n) {
                                throw HardwareCompileError{name, "the clause " + clause.mpl + " "
                                                                     + (conn.direction == PortDirection::Output ? "drives "
                                                                                                                : "reads ")
                                                                     + conn.word + " at the index " + std::to_string(idx) + at
                                                                     + ", outside the word 0.." + top};
                            }
                            if (conn.direction == PortDirection::Output) ++writes[std::make_pair(conn.word, idx)];
                        }
                    }
                }
            }
        }
        for (const std::string& word : written) {
            for (int element = 0; element <= n; ++element) {
                const int count = writes[std::make_pair(word, element)];
                if (count > 1) {
                    throw HardwareCompileError{name, "the element " + word + "[" + std::to_string(element) + "]" + at
                                                         + " is driven by " + std::to_string(count)
                                                         + " clauses; a guarded array drives every element at most once"};
                }
                if (modulus.empty() && count == 0) {
                    throw HardwareCompileError{name, "the element " + word + "[" + std::to_string(element) + "]" + at
                                                         + " is driven by no clause; a guarded array without a modulus drives"
                                                           " every element of an output word once"};
                }
            }
        }
    };

    for (int n = 0; n <= kWiringCheckTopIndex; ++n) {
        if (modulus.empty()) {
            for (int k = 0; k <= (shift.empty() ? 0 : n + 2); ++k) checkPoint(n, k, 0);
        } else {
            const int maxE = std::min(n + 2, 12);
            for (int e = 2; e <= maxE; ++e) {
                if (shift.empty()) {
                    checkPoint(n, 0, e);
                } else {
                    for (int k = 1; k < e; ++k) checkPoint(n, k, e);
                }
            }
        }
    }

    // Ports, parameter roles and SystemVerilog names.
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
    if (!shift.empty()) claim(shift, "parameter");
    if (!modulus.empty()) claim(modulus, "parameter");
    for (const std::string& parameter : definition.parameters) {
        if (isBitConstantName(parameter)) {
            module.parameterRoles.push_back("constant");
        } else if (parameter == typings.set) {
            module.parameterRoles.push_back("set");
        } else if (parameter == typings.plus) {
            module.parameterRoles.push_back("plus");
        } else if (!times.empty() && parameter == times) {
            module.parameterRoles.push_back("times");
        } else if (parameter == top) {
            module.parameterRoles.push_back("top");
        } else if (!shift.empty() && parameter == shift) {
            module.parameterRoles.push_back("shift");
        } else if (!modulus.empty() && parameter == modulus) {
            module.parameterRoles.push_back("modulus");
        } else if (sharedBits.count(parameter) != 0) {
            module.parameterRoles.push_back("bit");
            module.bits.push_back(parameter);
            claim(parameter, "port");
            module.ports.push_back(HardwarePort{parameter, PortDirection::Input, std::string()});
        } else if (typings.highOf.count(parameter) != 0) {
            if (read.count(parameter) == 0 && written.count(parameter) == 0) {
                throw HardwareCompileError{name, "the word " + parameter + " meets no guarded clause"};
            }
            module.parameterRoles.push_back("word");
            const PortDirection direction = written.count(parameter) != 0 ? PortDirection::Output : PortDirection::Input;
            module.words.push_back(HardwareWord{parameter, 0, direction, false});
            claim(parameter, "port");
            module.ports.push_back(HardwarePort{parameter, direction, "[" + top + ":0]"});
        } else {
            throw HardwareCompileError{name, "the parameter " + parameter + " has no role in the guarded array " + name};
        }
    }
    for (std::size_t c = 0; c < module.guardedClauses.size(); ++c) {
        GuardedClause& clause = module.guardedClauses[c];
        if (!isSystemVerilogIdentifier(clause.index) || isSystemVerilogKeyword(clause.index)
            || names.count(clause.index) != 0) {
            throw HardwareCompileError{name, "the loop index " + clause.index + " of the clause " + clause.mpl
                                                 + " is no SystemVerilog name of its own"};
        }
        std::string labelStem = clause.target;
        if (labelStem.empty()) {
            for (const GuardedCellCall& call : clause.calls) {
                for (const GuardedConnection& conn : call.connections) {
                    if (conn.direction == PortDirection::Output && !conn.word.empty()) {
                        labelStem = conn.word;
                        break;
                    }
                }
                if (!labelStem.empty()) break;
            }
        }
        if (labelStem.empty()) labelStem = "clause";
        clause.label = "gen_" + labelStem + "_" + std::to_string(c + 1);
        claim(clause.label, "label");
    }
    module.indexParameter = top;
    module.shiftParameter = shift;
    module.shiftDefault = 1;
    module.modulusParameter = modulus;
    module.modulusDefault = 2;
}

/// @brief Compile a structure of arrays: instances of modules of words over
///        word parameters and witness words.
///
/// @details
/// `collectStructure` gives the witnesses and the applications. A pass over
/// the applications sorts out the statements `(in2[i0,K,W])` and compiles
/// each other callee, which must be an array or a structure of arrays; each
/// argument takes its callee slot's role (`HardwareModule::parameterRoles`),
/// one role per parameter of the definition, one name per role of the
/// number structure, the top index and the shift amount. Then the statements
/// tie element 0 of split words, each word gets its range, direction and
/// split from the callee words it meets, the ports follow the parameters'
/// order, the inner words the witnesses', and every instance connects its
/// callee's ports: a word or a bit by name, element 0 of a split callee word
/// to the caller's input bit `<W>_0` or to the tied constant. Names are
/// checked as SystemVerilog names, once each in the module.
///
/// @param definition The definition.
/// @param root       The parsed body.
/// @param module     Receives ports, words, bits, wires, instances, facts, parameters and roles.
void HardwareCompiler::compileArrayStructure(const MplDefinition& definition, const ce::TreeNode1& root,
                                             HardwareModule& module) {
    const std::string& name = definition.name;
    const auto entry = interfaces_.find(name);
    assert(entry != interfaces_.end() && entry->second.slots.size() == definition.parameters.size()
           && "compileArrayStructure: interfaces.json names exactly the interface line's parameters (I-353)");
    (void)entry;
    const auto isParameter = [&definition](const std::string& text) {
        return std::find(definition.parameters.begin(), definition.parameters.end(), text) != definition.parameters.end();
    };
    std::vector<std::pair<std::string, std::size_t>> applications;
    std::vector<std::string> witnesses;
    collectStructure(definition, root, witnesses, applications);

    // One role per parameter; one name for the number set, addition, multiplication, successor, top, shift, modulus,
    // and computed integer span.
    std::map<std::string, std::string> roleOf;
    std::map<std::string, std::string> heldName;
    const auto describe = [](const std::string& role) {
        return role == "set" ? std::string("the number set") : role == "plus" ? std::string("the addition")
               : role == "times" ? std::string("the multiplication")
               : role == "successor" ? std::string("the successor function") : role == "top" ? std::string("the top index")
               : role == "shift" ? std::string("the shift amount") : role == "modulus" ? std::string("the modulus")
               : role == "computed_int" ? std::string("the computed span") : "a " + role;
    };
    const auto take = [&](const std::string& parameter, const std::string& role, const std::string& where) {
        const auto found = roleOf.find(parameter);
        if (found != roleOf.end() && found->second != role) {
            throw HardwareCompileError{name, where + " uses the parameter " + parameter + " as " + describe(role)
                                                 + "; an earlier element uses it as " + describe(found->second)};
        }
        roleOf[parameter] = role;
        if (role == "word" || role == "bit") return;
        std::string& held = heldName[role];
        if (held.empty()) held = parameter;
        if (held != parameter) {
            throw HardwareCompileError{name, where + " names " + parameter + " as " + describe(role)
                                                 + "; an earlier element names " + held};
        }
    };

    struct Pending {
        HardwareInstance instance;
        HardwareModule callee;
        std::vector<std::string> arguments;
        std::size_t visibleCount = 0;
        int topOffset = 0;
        std::string shiftArg;
        std::string computedIntArg;
    };
    struct IntTyping {
        std::string witness;
        std::string setName;
        std::string text;
        std::size_t visibleCount;
    };
    struct WitnessWordTyping {
        std::string setName;
        std::string plusName;
        std::string start;
        std::string topArg;
        std::string witness;
        std::string text;
        std::size_t visibleCount;
    };
    struct SuccFact {
        std::string base;
        std::string target;
        std::string succ;
        std::string text;
        std::size_t visibleCount;
    };
    struct DoublingFact {
        std::string src;
        std::string dst;
        std::string plus;
        std::string text;
        std::size_t visibleCount;
    };
    struct WordUse {
        std::size_t instance;
        HardwareWord word;
        int topOffset;
    };

    std::vector<Pending> pending;
    std::vector<std::string> statements;
    std::vector<IntTyping> intTypings;
    std::vector<WitnessWordTyping> witnessWordTypings;
    std::vector<SuccFact> succFacts;
    std::vector<DoublingFact> doublingFacts;
    std::map<std::string, int> instanceCounts;
    const auto isVisible = [&witnesses](const std::string& token, std::size_t count) {
        return std::find(witnesses.begin(), witnesses.begin() + static_cast<std::ptrdiff_t>(count), token)
               != witnesses.begin() + static_cast<std::ptrdiff_t>(count);
    };

    // Pass 1: partition auxiliary facts and compile every word-module callee.
    for (const auto& application : applications) {
        const std::string& text = application.first;
        const std::size_t vis = application.second;
        const std::string callee = ce::extractExpression(text);
        const std::vector<std::string> arguments = ce::getArgs(text);
        const auto calleeEntry = interfaces_.find(callee);
        if (calleeEntry == interfaces_.end()) {
            throw HardwareCompileError{name, "the application " + text + " applies " + callee
                                                 + ", which is not an MPL of the folder"};
        }
        if (calleeEntry->second.atomic) {
            if (callee == kMembership && arguments.size() == 2) {
                intTypings.push_back(IntTyping{arguments[0], arguments[1], text, vis});
                continue;
            }
            if (callee == kFunctionValue && arguments.size() == 3) {
                if (arguments[0] == "i0") {
                    statements.push_back(text);
                } else {
                    succFacts.push_back(SuccFact{arguments[0], arguments[1], arguments[2], text, vis});
                }
                continue;
            }
            if (callee == kArithmetic && arguments.size() == 4 && arguments[0] == arguments[1]
                && arguments[0] != arguments[2]) {
                doublingFacts.push_back(DoublingFact{arguments[0], arguments[2], arguments[3], text, vis});
                continue;
            }
            assert(false && "compileArrayStructure: another atomic MPL makes the body a specification (compileDefinition)");
        }
        if (callee == kWordTyping && arguments.size() == 5) {
            checkNamedDefinition(kWordTyping, name);
            witnessWordTypings.push_back(
                WitnessWordTyping{arguments[0], arguments[1], arguments[2], arguments[3], arguments[4], text, vis});
            continue;
        }
        const auto open = std::find(inProgress_.begin(), inProgress_.end(), callee);
        if (open != inProgress_.end()) {
            std::string chain;
            for (auto it = open; it != inProgress_.end(); ++it) chain += *it + " -> ";
            chain += callee;
            throw HardwareCompileError{name, "the application " + text + " closes a cycle of definitions " + chain};
        }
        if (arguments.size() != calleeEntry->second.slots.size()) {
            throw HardwareCompileError{name, "the application " + text + " has " + std::to_string(arguments.size())
                                                 + " arguments; " + callee + " has "
                                                 + std::to_string(calleeEntry->second.slots.size()) + " parameters"};
        }
        const std::size_t calleeIndex = compileDefinition(callee);
        Pending item{HardwareInstance(), design_.modules[calleeIndex], arguments, vis, 0, std::string(), std::string()};
        if (item.callee.kind != ModuleKind::Array && item.callee.kind != ModuleKind::ArrayStructure
            && item.callee.kind != ModuleKind::Wiring && item.callee.kind != ModuleKind::GuardedArray) {
            throw HardwareCompileError{name, "the application " + text + " applies the module of bits " + callee
                                                 + "; a structure of arrays applies modules of words only"};
        }
        item.instance.module = callee;
        item.instance.mpl = text;
        item.instance.name = callee + "_" + std::to_string(++instanceCounts[callee]);
        pending.push_back(item);
    }
    assert(!pending.empty() && "compileArrayStructure: a structure of arrays applies a module of words (appliesWordModule)");

    // Pass 2: resolve integer witnesses, roles, affine compile-time spans and localparams.
    std::set<std::string> intWitnesses;
    for (const IntTyping& it : intTypings) {
        if (!isVisible(it.witness, it.visibleCount) || !isParameter(it.setName) || isBitConstantName(it.setName)) {
            throw HardwareCompileError{name, "the typing " + it.text + " does not type a bound witness in the number set"};
        }
        take(it.setName, "set", "the typing " + it.text);
        intWitnesses.insert(it.witness);
    }
    std::string succWitness;
    std::string succMpl;
    for (const SuccFact& sf : succFacts) {
        if (!succWitness.empty()) {
            throw HardwareCompileError{name, "the statement " + sf.text + " defines a second successor index witness"};
        }
        if (!isVisible(sf.target, sf.visibleCount) || !isParameter(sf.base) || isBitConstantName(sf.base)
            || !isParameter(sf.succ) || isBitConstantName(sf.succ)) {
            throw HardwareCompileError{name, "the statement " + sf.text + " is not (in2[n,m,s]) for a bound index witness"};
        }
        take(sf.base, "top", "the statement " + sf.text);
        take(sf.succ, "successor", "the statement " + sf.text);
        succWitness = sf.target;
        succMpl = sf.text;
        intWitnesses.insert(sf.target);
    }
    for (const DoublingFact& df : doublingFacts) {
        if (!isParameter(df.plus) || isBitConstantName(df.plus)) {
            throw HardwareCompileError{name, "the statement " + df.text + " names " + df.plus + ", which is no addition parameter"};
        }
        take(df.plus, "plus", "the statement " + df.text);
        if (isVisible(df.dst, df.visibleCount)) {
            intWitnesses.insert(df.dst);
        } else if (isParameter(df.dst) && !isBitConstantName(df.dst)) {
            take(df.dst, "computed_int", "the statement " + df.text);
        } else {
            throw HardwareCompileError{name, "the statement " + df.text + " writes " + df.dst
                                                 + ", which is neither a parameter nor a bound witness"};
        }
        if (isParameter(df.src) && !isBitConstantName(df.src)) {
            take(df.src, "shift", "the statement " + df.text);
        } else if (!(df.src == "i1" && isParameter("i1")) && !isVisible(df.src, df.visibleCount)) {
            throw HardwareCompileError{name, "the statement " + df.text + " doubles " + df.src
                                                 + ", which is neither i1, a parameter nor a bound witness"};
        }
    }

    std::map<std::string, std::vector<WordUse>> uses;
    for (std::size_t idx = 0; idx < pending.size(); ++idx) {
        Pending& item = pending[idx];
        const std::vector<std::string>& calleeParameters = parameters_.at(item.instance.module);
        assert(calleeParameters.size() == item.arguments.size() && item.callee.parameterRoles.size() == item.arguments.size()
               && "compileArrayStructure: a module of words has one role per parameter");
        const std::string where = "the application " + item.instance.mpl;
        // Identify this instance's top offset first so WordUse records carry the caller-coordinate high.
        for (std::size_t j = 0; j < item.arguments.size(); ++j) {
            if (item.callee.parameterRoles[j] != "top") continue;
            const std::string& arg = item.arguments[j];
            if (!succWitness.empty() && arg == succWitness && isVisible(arg, item.visibleCount)) {
                item.topOffset = 1;
            }
        }
        for (std::size_t j = 0; j < item.arguments.size(); ++j) {
            const std::string& slot = calleeParameters[j];
            const std::string& argument = item.arguments[j];
            const std::string& role = item.callee.parameterRoles[j];
            if (role == "constant") {
                if (argument != slot || !isParameter(argument)) {
                    throw HardwareCompileError{name, where + " gives the constant slot " + slot + " of " + item.instance.module
                                                         + " the argument " + argument
                                                         + "; a constant slot receives the same constant"};
                }
                continue;
            }
            const bool witness = isVisible(argument, item.visibleCount);
            if (role == "word") {
                if (!witness && (!isParameter(argument) || isBitConstantName(argument))) {
                    throw HardwareCompileError{name, "the argument " + argument + " of " + item.instance.mpl
                                                         + " is neither a word parameter nor a witness bound above it"};
                }
                if (witness && intWitnesses.count(argument) != 0) {
                    throw HardwareCompileError{name, "the argument " + argument + " of " + item.instance.mpl
                                                         + " is an integer witness used as a word"};
                }
                if (!witness) take(argument, role, where);
                const auto word = std::find_if(item.callee.words.begin(), item.callee.words.end(),
                                               [&slot](const HardwareWord& w) { return w.name == slot; });
                assert(word != item.callee.words.end() && "compileArrayStructure: a word slot names a word of the callee");
                uses[argument].push_back(WordUse{idx, *word, item.topOffset});
                continue;
            }
            if (role == "top") {
                if (!succWitness.empty() && argument == succWitness && witness) {
                    item.instance.parameters.emplace_back(item.callee.indexParameter, argument);
                } else {
                    if (!isParameter(argument) || isBitConstantName(argument)) {
                        throw HardwareCompileError{name, where + " gives the slot " + slot + " of " + item.instance.module
                                                             + ", " + describe(role) + ", the argument " + argument
                                                             + ", which is no parameter"};
                    }
                    take(argument, role, where);
                    item.instance.parameters.emplace_back(item.callee.indexParameter, argument);
                }
                continue;
            }
            if (role == "shift") {
                item.shiftArg = argument;
                if (argument == "i1" && isParameter("i1")) {
                    item.instance.parameters.emplace_back(item.callee.shiftParameter, "1");
                } else if (witness) {
                    intWitnesses.insert(argument);
                    item.instance.parameters.emplace_back(item.callee.shiftParameter, argument);
                } else if (isParameter(argument) && !isBitConstantName(argument)) {
                    const auto existing = roleOf.find(argument);
                    if (existing == roleOf.end() || existing->second != "computed_int") take(argument, role, where);
                    item.instance.parameters.emplace_back(item.callee.shiftParameter, argument);
                } else {
                    throw HardwareCompileError{name, where + " gives the slot " + slot + " of " + item.instance.module
                                                         + ", " + describe(role) + ", the argument " + argument
                                                         + ", which is no parameter"};
                }
                continue;
            }
            if (role == "modulus") {
                if (witness) {
                    intWitnesses.insert(argument);
                    item.instance.parameters.emplace_back(item.callee.modulusParameter, argument);
                } else if (isParameter(argument) && !isBitConstantName(argument)) {
                    const auto existing = roleOf.find(argument);
                    if (existing == roleOf.end() || existing->second != "computed_int") take(argument, role, where);
                    item.instance.parameters.emplace_back(item.callee.modulusParameter, argument);
                } else {
                    throw HardwareCompileError{name, where + " gives the slot " + slot + " of " + item.instance.module
                                                         + ", " + describe(role) + ", the argument " + argument
                                                         + ", which is no parameter"};
                }
                continue;
            }
            if (role == "computed_int") {
                item.computedIntArg = argument;
                if (witness) {
                    intWitnesses.insert(argument);
                } else if (isParameter(argument) && !isBitConstantName(argument)) {
                    take(argument, "computed_int", where);
                } else {
                    throw HardwareCompileError{name, where + " gives the slot " + slot + " of " + item.instance.module
                                                         + ", " + describe(role) + ", the argument " + argument
                                                         + ", which is neither a parameter nor a bound witness"};
                }
                continue;
            }
            if (!isParameter(argument) || isBitConstantName(argument)) {
                throw HardwareCompileError{name, where + " gives the slot " + slot + " of " + item.instance.module + ", "
                                                     + describe(role) + ", the argument " + argument
                                                     + ", which is no parameter"};
            }
            take(argument, role, where);
        }
    }
    const std::string top = heldName["top"];
    const std::string shift = heldName.count("shift") != 0 ? heldName["shift"] : std::string();
    const std::string modulus = heldName.count("modulus") != 0 ? heldName["modulus"] : std::string();
    assert(!top.empty() && "compileArrayStructure: every module of words has a top index");

    for (const WitnessWordTyping& wt : witnessWordTypings) {
        const std::string where = "the typing " + wt.text;
        if (!isParameter(wt.setName) || isBitConstantName(wt.setName) || !isParameter(wt.plusName)
            || isBitConstantName(wt.plusName) || wt.start != "i0" || !isParameter("i0")
            || (wt.topArg != top && (succWitness.empty() || wt.topArg != succWitness))
            || !isVisible(wt.witness, wt.visibleCount) || intWitnesses.count(wt.witness) != 0) {
            throw HardwareCompileError{name, where + " does not type a bound inner word over 0.." + top};
        }
        take(wt.setName, "set", where);
        take(wt.plusName, "plus", where);
    }

    // Resolve affine compile-time integer values (scale * shift + constant) and build localParams in dependency order.
    std::set<std::string> usedAsInstanceParam;
    for (const Pending& item : pending) {
        for (const auto& param : item.instance.parameters) usedAsInstanceParam.insert(param.second);
    }
    struct AffineInt {
        int scale = 0;
        int constant = 0;
    };
    std::map<std::string, AffineInt> affine;
    affine["i1"] = AffineInt{0, 1};
    if (!shift.empty()) affine[shift] = AffineInt{1, 0};
    if (!succWitness.empty()) module.localParams.push_back(LocalParam{succWitness, top + " + 1", succMpl});

    bool progress = true;
    while (progress) {
        progress = false;
        for (const DoublingFact& df : doublingFacts) {
            const auto srcIt = affine.find(df.src);
            if (srcIt == affine.end() || affine.count(df.dst) != 0) continue;
            affine[df.dst] = AffineInt{srcIt->second.scale * 2, srcIt->second.constant * 2};
            const std::string expr = df.src == "i1" ? std::string("1 + 1") : (df.src + " + " + df.src);
            module.localParams.push_back(LocalParam{df.dst, expr, df.text});
            progress = true;
        }
        for (const Pending& item : pending) {
            if (item.callee.computedIntParam.empty() || item.computedIntArg.empty()) continue;
            if (affine.count(item.computedIntArg) != 0) continue;
            AffineInt shiftVal{0, 0};
            if (item.callee.computedIntScale != 0) {
                const auto sIt = affine.find(item.shiftArg);
                if (sIt == affine.end()) continue;
                shiftVal = sIt->second;
            }
            const AffineInt val{item.callee.computedIntScale * shiftVal.scale,
                                item.callee.computedIntScale * shiftVal.constant + item.callee.computedIntConst};
            affine[item.computedIntArg] = val;
            if (intWitnesses.count(item.computedIntArg) != 0
                || usedAsInstanceParam.count(item.computedIntArg) != 0) {
                std::string expr;
                if (val.scale == 0) {
                    expr = std::to_string(val.constant);
                } else {
                    expr = std::to_string(val.scale) + " * " + shift
                           + (val.constant != 0 ? " + " + std::to_string(val.constant) : std::string());
                }
                module.localParams.push_back(LocalParam{item.computedIntArg, expr, item.instance.mpl});
            }
            progress = true;
        }
    }
    for (const std::string& iw : intWitnesses) {
        if (iw != succWitness && affine.count(iw) == 0) {
            throw HardwareCompileError{name, "the integer witness " + iw + " has no compile-time value"};
        }
    }
    for (const DoublingFact& df : doublingFacts) {
        const auto sIt = affine.find(df.src);
        const auto dIt = affine.find(df.dst);
        if (sIt == affine.end() || dIt == affine.end() || dIt->second.scale != sIt->second.scale * 2
            || dIt->second.constant != sIt->second.constant * 2) {
            throw HardwareCompileError{name, "the doubling statement " + df.text + " disagrees with other span values"};
        }
    }
    for (const Pending& item : pending) {
        if (item.callee.computedIntParam.empty() || item.computedIntArg.empty()) continue;
        AffineInt shiftVal{0, 0};
        if (item.callee.computedIntScale != 0) {
            const auto sIt = affine.find(item.shiftArg);
            if (sIt == affine.end()) {
                throw HardwareCompileError{name, "the shift argument " + item.shiftArg + " of " + item.instance.mpl
                                                     + " has no compile-time value"};
            }
            shiftVal = sIt->second;
        }
        const AffineInt expected{item.callee.computedIntScale * shiftVal.scale,
                                 item.callee.computedIntScale * shiftVal.constant + item.callee.computedIntConst};
        const auto got = affine.find(item.computedIntArg);
        if (got == affine.end() || got->second.scale != expected.scale || got->second.constant != expected.constant) {
            throw HardwareCompileError{name, "the computed span " + item.computedIntArg + " of " + item.instance.mpl
                                                 + " disagrees with other span values"};
        }
    }
    if (heldName.count("computed_int") != 0) {
        module.computedIntParam = heldName["computed_int"];
        const auto it = affine.find(module.computedIntParam);
        assert(it != affine.end() && "compileArrayStructure: computed_int parameter has an affine value");
        module.computedIntScale = it->second.scale;
        module.computedIntConst = it->second.constant;
    }

    // The statements (in2[i0,v,W]): element 0 of a word that an instance splits is a constant or a one-bit input port.
    std::map<std::string, int> tied;
    std::map<std::string, std::string> tiedBit;
    for (const std::string& text : statements) {
        const std::vector<std::string> a = ce::getArgs(text);
        const bool isConstVal = a.size() == 3 && isBitConstantName(a[1]) && isParameter(a[1]);
        const bool isBitPortVal = a.size() == 3 && !isConstVal && isParameter(a[1])
                                  && (roleOf.count(a[1]) == 0 || roleOf.at(a[1]) == "bit");
        if (a.size() != 3 || a[0] != "i0" || !isParameter(a[0]) || (!isConstVal && !isBitPortVal)) {
            throw HardwareCompileError{name, "the statement " + text + " is not (in2[i0,K,W]) with K the constant i0 or"
                                                 " i1 or a one-bit input; a structure of arrays states only element 0 of a word"};
        }
        const auto use = uses.find(a[2]);
        const bool split = use != uses.end() && std::any_of(use->second.begin(), use->second.end(),
                                                            [](const WordUse& u) { return u.word.split; });
        if (!split) {
            throw HardwareCompileError{name, "the statement " + text + " gives element 0 of " + a[2]
                                                 + ", which is no input bit of a word an array splits"};
        }
        for (const WordUse& u : use->second) {
            if (u.word.split && u.word.zero >= 0) {
                throw HardwareCompileError{name, "the statement " + text + " gives element 0 of " + a[2] + ", which "
                                                     + pending[u.instance].instance.name + " ties to i"
                                                     + std::to_string(u.word.zero) + " inside "
                                                     + pending[u.instance].instance.module
                                                     + "; element 0 of a word is stated once"};
            }
        }
        if (tied.count(a[2]) != 0 || tiedBit.count(a[2]) != 0) {
            throw HardwareCompileError{name, "the statement " + text + " gives element 0 of " + a[2] + " a second value"};
        }
        if (isConstVal) {
            tied[a[2]] = bitConstantValue(a[1]);
            module.facts.push_back(WordFact{a[2], bitConstantValue(a[1]), text, std::string()});
        } else {
            take(a[1], "bit", "the statement " + text);
            tiedBit[a[2]] = a[1];
            module.facts.push_back(WordFact{a[2], -1, text, a[1]});
        }
    }

    // The words: their range, split and direction from the callee words they meet.
    const auto wordOf = [&](const std::string& word, bool inner) {
        const std::vector<WordUse>& list = uses.at(word);
        int maxHigh = 0;
        for (const WordUse& use : list) {
            const int effHigh = use.word.high + use.topOffset;
            if (effHigh > 1) {
                throw HardwareCompileError{name, "the word " + word + " reaches index " + top + "+"
                                                     + std::to_string(effHigh) + "; a word reaches at most " + top + "+1"};
            }
            if (effHigh > maxHigh) maxHigh = effHigh;
        }
        HardwareWord result{word, maxHigh, PortDirection::Input, false};
        result.inner = inner;
        std::size_t drivers = 0;
        for (const WordUse& use : list) {
            const int effHigh = use.word.high + use.topOffset;
            if (effHigh != result.high) {
                if (!(effHigh == 0 && result.high == 1 && !use.word.typed && use.word.direction == PortDirection::Input)) {
                    throw HardwareCompileError{name, "the word " + word + " meets words of two ranges, 0.." + top + " and 0.."
                                                         + top + "+1"};
                }
            }
            if (use.word.split) {
                if (inner) {
                    if (tied.count(word) == 0 && tiedBit.count(word) == 0) {
                        throw HardwareCompileError{name, "the witness " + word + " meets the split word " + use.word.name
                                                             + " of " + pending[use.instance].instance.module
                                                             + "; a witness word meets whole words only"};
                    }
                    // Inner split witness with explicit (in2[i0, v, word]) is declared whole [n+1:0].
                } else {
                    if (list.size() > 1) {
                        throw HardwareCompileError{name, "the word " + word + " meets the split word " + use.word.name + " of "
                                                             + pending[use.instance].instance.module
                                                             + " and another word; a split word meets one instance only"};
                    }
                    result.split = true;
                    if (use.word.zero >= 0) result.zero = use.word.zero;
                }
            }
            if (use.word.direction == PortDirection::Output) ++drivers;
        }
        if (drivers != 0) result.direction = PortDirection::Output;
        const auto zero = tied.find(word);
        if (zero != tied.end()) result.zero = zero->second;
        const auto zeroBitIt = tiedBit.find(word);
        if (zeroBitIt != tiedBit.end()) result.zeroBit = zeroBitIt->second;
        return result;
    };

    // SystemVerilog names: parameters, localparams, ports, inner words and instances, once each.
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
    if (!shift.empty()) claim(shift, "parameter");
    if (!modulus.empty()) claim(modulus, "parameter");
    for (const LocalParam& lp : module.localParams) claim(lp.name, "localparam");

    const auto range = [&top](int high, int low) {
        return "[" + top + (high == 1 ? "+1" : "") + ":" + std::to_string(low) + "]";
    };
    std::map<std::string, HardwareWord> wordByName;
    for (const std::string& parameter : definition.parameters) {
        if (isBitConstantName(parameter)) {
            module.parameterRoles.push_back("constant");
            continue;
        }
        const auto role = roleOf.find(parameter);
        if (role == roleOf.end()) {
            throw HardwareCompileError{name, "the parameter " + parameter + " is used by no application"};
        }
        module.parameterRoles.push_back(role->second);
        if (role->second == "bit") {
            claim(parameter, "port");
            module.bits.push_back(parameter);
            module.ports.push_back(HardwarePort{parameter, PortDirection::Input, std::string()});
            continue;
        }
        if (role->second != "word") continue;
        const HardwareWord word = wordOf(parameter, false);
        module.words.push_back(word);
        wordByName.emplace(word.name, word);
        if (word.split) {
            if (word.zero == -1 && word.zeroBit.empty()) {
                claim(word.name + "_0", "port");
                module.ports.push_back(HardwarePort{word.name + "_0", PortDirection::Input, std::string()});
            }
            claim(word.name, "port");
            module.ports.push_back(HardwarePort{word.name, PortDirection::Output, range(1, 1)});
        } else {
            claim(word.name, "port");
            module.ports.push_back(HardwarePort{word.name, word.direction, range(word.high, 0)});
        }
    }
    for (const std::string& witness : witnesses) {
        if (intWitnesses.count(witness) != 0) continue;
        if (uses.count(witness) == 0) {
            throw HardwareCompileError{name, "the witness " + witness + " meets no application"};
        }
        claim(witness, "inner word");
        const HardwareWord word = wordOf(witness, true);
        module.words.push_back(word);
        wordByName.emplace(word.name, word);
        module.wires.push_back(witness);
        if (word.zero != -1) {
            module.wordZeroAssigns.emplace_back(word.name, word.zero == 1 ? std::string("1'b1") : std::string("1'b0"));
        } else if (!word.zeroBit.empty()) {
            module.wordZeroAssigns.emplace_back(word.name, word.zeroBit);
        }
    }

    // The instances: every callee port connected, with slices for inner split words and untyped shorter input ports.
    for (Pending& item : pending) {
        const std::vector<std::string>& calleeParameters = parameters_.at(item.instance.module);
        const auto argumentOf = [&](const std::string& slot) {
            const auto at = std::find(calleeParameters.begin(), calleeParameters.end(), slot);
            assert(at != calleeParameters.end() && "compileArrayStructure: a callee port is a callee parameter");
            return item.arguments[static_cast<std::size_t>(at - calleeParameters.begin())];
        };
        for (const HardwarePort& port : item.callee.ports) {
            HardwareConnection connection{port.name, port.direction, std::string(), -1};
            if (std::find(item.callee.bits.begin(), item.callee.bits.end(), port.name) != item.callee.bits.end()) {
                connection.net = argumentOf(port.name);
            } else {
                const auto zero = std::find_if(item.callee.words.begin(), item.callee.words.end(),
                                               [&port](const HardwareWord& w) { return w.split && w.name + "_0" == port.name; });
                if (zero != item.callee.words.end()) {
                    const std::string word = argumentOf(zero->name);
                    const auto value = tied.find(word);
                    const auto bitVal = tiedBit.find(word);
                    if (value != tied.end()) {
                        connection.constant = value->second;
                    } else if (bitVal != tiedBit.end()) {
                        connection.net = bitVal->second;
                    } else {
                        connection.net = word + "_0";
                    }
                } else {
                    const std::string word = argumentOf(port.name);
                    const auto calleeWordIt = std::find_if(item.callee.words.begin(), item.callee.words.end(),
                                                           [&port](const HardwareWord& w) { return w.name == port.name; });
                    assert(calleeWordIt != item.callee.words.end()
                           && "compileArrayStructure: a callee word port names a callee word");
                    const HardwareWord& callerWord = wordByName.at(word);
                    const int effHigh = calleeWordIt->high + item.topOffset;
                    if (calleeWordIt->split && callerWord.inner) {
                        connection.net = word + "[" + top + "+1:1]";
                    } else if (effHigh < callerWord.high) {
                        connection.net = word + "[" + top + ":0]";
                    } else {
                        connection.net = word;
                    }
                }
            }
            item.instance.connections.push_back(connection);
        }
        claim(item.instance.name, "instance");
        module.instances.push_back(item.instance);
    }
    module.indexParameter = top;
    module.shiftParameter = shift;
    module.modulusParameter = modulus;
    if (!shift.empty()) {
        const bool needsOne = !doublingFacts.empty()
                              || std::any_of(pending.begin(), pending.end(), [&shift](const Pending& p) {
                                     return p.shiftArg == shift && p.callee.shiftDefault == 1;
                                 });
        module.shiftDefault = needsOne ? 1 : 0;
    }
    const bool hasOutput = std::any_of(module.ports.begin(), module.ports.end(),
                                       [](const HardwarePort& port) { return port.direction == PortDirection::Output; });
    if (!hasOutput) {
        throw HardwareCompileError{name, name + " has no output word; no instance drives a word parameter"};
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
    if (calleeModule.kind != ModuleKind::TruthTable && calleeModule.kind != ModuleKind::Structural) {
        throw HardwareCompileError{name, "the application " + application + " applies " + callee + ", "
                                             + moduleKindText(calleeModule.kind)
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
    const auto baseNetName = [](const std::string& net) {
        const std::size_t bracket = net.find('[');
        return bracket == std::string::npos ? net : net.substr(0, bracket);
    };
    std::set<std::string> inputs;
    std::set<std::string> outputs;
    for (const HardwarePort& port : module.ports) {
        if (port.direction == PortDirection::Input) {
            inputs.insert(port.name);
        } else {
            outputs.insert(port.name);
        }
    }
    std::map<std::string, std::vector<std::size_t>> drivers;
    std::map<std::string, std::vector<std::size_t>> readers;
    for (std::size_t i = 0; i < module.instances.size(); ++i) {
        const HardwareInstance& instance = module.instances[i];
        for (const HardwareConnection& connection : instance.connections) {
            if (connection.net.empty()) continue;
            const std::string base = baseNetName(connection.net);
            if (connection.direction == PortDirection::Output) {
                if (inputs.count(base) != 0) {
                    throw HardwareCompileError{definition, "the input " + base + " is driven by "
                                                               + instance.name + " " + instance.mpl};
                }
                drivers[base].push_back(i);
            } else {
                readers[base].push_back(i);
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
            bool siblingLive = false;
            if (module.kind == ModuleKind::ArrayStructure) {
                const HardwareInstance& driver = module.instances[drivers.at(wire)[0]];
                for (const HardwareConnection& conn : driver.connections) {
                    if (conn.direction != PortDirection::Output || conn.net.empty()) continue;
                    const std::string other = baseNetName(conn.net);
                    if (other == wire) continue;
                    if (outputs.count(other) != 0 || readers.count(other) != 0) {
                        siblingLive = true;
                        break;
                    }
                }
            }
            if (!siblingLive) {
                throw HardwareCompileError{definition, "the wire " + wire + " is never read"};
            }
        }
    }

    const std::size_t count = module.instances.size();
    std::vector<std::vector<std::size_t>> successors(count);
    for (std::size_t i = 0; i < count; ++i) {
        for (const HardwareConnection& connection : module.instances[i].connections) {
            if (connection.direction != PortDirection::Output || connection.net.empty()) continue;
            const auto found = readers.find(baseNetName(connection.net));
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
    if (module.kind == ModuleKind::ArrayStructure) {
        return "// " + module.name
               + ".mpl: structure of arrays; inner words are the MPL witnesses, instances the MPL applications in order\n";
    }
    if (module.kind == ModuleKind::Wiring) {
        return "// " + module.name
               + ".mpl: wiring; each clause assigns word elements under its index conditions, the words are the MPL"
                 " sequences\n";
    }
    if (module.kind == ModuleKind::GuardedArray) {
        return "// " + module.name
               + ".mpl: guarded array; each clause instantiates cells or assigns elements under its conditions, the words"
                 " are the MPL sequences\n";
    }
    return "// " + module.name + ".mpl: structure; wires are the MPL witnesses, instances the MPL applications in order\n";
}

/// @brief The module header with its ports.
///
/// @param module The module.
/// @return The header lines.
std::string emitModuleOpening(const HardwareModule& module) {
    std::string text = "module " + module.name + " ";
    if (module.kind == ModuleKind::Array || module.kind == ModuleKind::ArrayStructure || module.kind == ModuleKind::Wiring
        || module.kind == ModuleKind::GuardedArray) {
        text += "#(\n    parameter int " + module.indexParameter + " = 0";
        if (!module.shiftParameter.empty()) {
            text += ",\n    parameter int " + module.shiftParameter + " = " + std::to_string(module.shiftDefault);
        }
        if (!module.modulusParameter.empty()) {
            text += ",\n    parameter int " + module.modulusParameter + " = " + std::to_string(module.modulusDefault);
        }
        text += "\n) ";
    }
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

/// @brief One wire or inner word declaration line.
///
/// @details A structure's wire is `logic <wire>;`, a structure of arrays'
/// inner word `logic [n:0] <word>;` with the range its callee word gives
/// it; the line is indented by four spaces.
///
/// @param wire  The wire or inner word.
/// @param range The word's range, empty for one bit.
/// @return The line.
std::string emitWireDeclaration(const std::string& wire, const std::string& range) {
    return "    logic " + (range.empty() ? std::string() : range + " ") + wire + ";\n";
}

/// @brief One instance line with named connections.
///
/// @param instance The instance.
/// @return The line.
std::string emitInstance(const HardwareInstance& instance) {
    std::string text = "    " + instance.module + " ";
    if (!instance.parameters.empty()) {
        text += "#(";
        for (std::size_t k = 0; k < instance.parameters.size(); ++k) {
            if (k > 0) text += ", ";
            text += "." + instance.parameters[k].first + "(" + instance.parameters[k].second + ")";
        }
        text += ") ";
    }
    text += instance.name + " (";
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
/// whole word of a split word), to a one-bit parameter every cell shares or
/// to `1'b0` / `1'b1`, and `end`.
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
        } else if (!connection.bit.empty()) {
            text += connection.bit;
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

/// @brief The generate loops of a wiring array.
///
/// @details One loop per clause over its loop index 0..n, labelled
/// `gen_<word>_<clause number>`; the conditions joined by `&&` in one `if`
/// when the clause has any; the assign sets the element at the loop index
/// plus the clause's shift amounts to the element read or to the constant.
///
/// @param module A wiring module.
/// @return The body lines.
std::string emitWiringBody(const HardwareModule& module) {
    assert(module.kind == ModuleKind::Wiring && "emitWiringBody: a wiring module");
    const std::string& top = module.indexParameter;
    const std::string& k = module.shiftParameter;
    std::string text;
    for (std::size_t c = 0; c < module.clauses.size(); ++c) {
        const WiringClause& clause = module.clauses[c];
        const auto index = [&clause, &k](int shift) {
            assert((shift == 0 || !k.empty()) && "emitWiringBody: an index beside the loop index needs the shift amount");
            return clause.index + (shift == 1 ? " + " + k : shift == -1 ? " - " + k : std::string());
        };
        const auto side = [&index](const WiringTerm& term) { return term.parameter.empty() ? index(term.shift) : term.parameter; };
        text += "    for (genvar " + clause.index + " = 0; " + clause.index + " <= " + top + "; " + clause.index
                + "++) begin : gen_" + clause.target + "_" + std::to_string(c + 1) + "\n";
        std::string indent = "        ";
        if (!clause.conditions.empty()) {
            text += "        if (";
            for (std::size_t j = 0; j < clause.conditions.size(); ++j) {
                if (j > 0) text += " && ";
                text += side(clause.conditions[j].left) + " " + clause.conditions[j].relation + " "
                        + side(clause.conditions[j].right);
            }
            text += ") begin\n";
            indent = "            ";
        }
        const std::string value = clause.source.empty() ? (clause.constant == 1 ? std::string("1'b1") : std::string("1'b0"))
                                                        : clause.source + "[" + index(clause.sourceShift) + "]";
        text += indent + "assign " + clause.target + "[" + index(clause.targetShift) + "] = " + value + ";\n";
        if (!clause.conditions.empty()) text += "        end\n";
        text += "    end\n";
    }
    return text;
}

/// @brief The generate loops of a guarded array: one loop per clause, each
///        with its guard `if` and either direct `assign` or bit-level cell
///        instances.
///
/// @details
/// Emits `for (genvar <i> = 0; <i> <= <n>; <i>++) begin : <label>`, opens
/// `if (<conditions joined by &&>) begin` when the clause carries guards, and
/// writes either `assign <target>[<i>] = <source or constant>;` or one
/// named-port instance line per `GuardedCellCall`.
///
/// @param module A guarded array module (`ModuleKind::GuardedArray`).
/// @return The body lines.
std::string emitGuardedArrayBody(const HardwareModule& module) {
    assert(module.kind == ModuleKind::GuardedArray && "emitGuardedArrayBody: a guarded array module");
    const std::string& top = module.indexParameter;
    const std::string& k = module.shiftParameter;
    std::string text;
    for (const GuardedClause& clause : module.guardedClauses) {
        const auto indexExpr = [&clause, &k](int shift) {
            assert((shift == 0 || !k.empty()) && "emitGuardedArrayBody: a shifted index needs the shift parameter");
            return clause.index + (shift == 1 ? " + " + k : shift == -1 ? " - " + k : std::string());
        };
        const auto side = [&indexExpr](const WiringTerm& term) {
            return term.parameter.empty() ? indexExpr(term.shift) : term.parameter;
        };
        text += "    for (genvar " + clause.index + " = 0; " + clause.index + " <= " + top + "; " + clause.index
                + "++) begin : " + clause.label + "\n";
        std::string indent = "        ";
        if (!clause.conditions.empty()) {
            text += "        if (";
            for (std::size_t j = 0; j < clause.conditions.size(); ++j) {
                if (j > 0) text += " && ";
                const GuardedCondition& cond = clause.conditions[j];
                if (cond.kind == "div") {
                    text += "((" + clause.index + " % " + cond.modulus + ") == 0)";
                } else if (cond.kind == "lower_div") {
                    text += "(" + cond.shift + " <= " + clause.index + ") && (((" + clause.index + " - " + cond.shift
                            + ") % " + cond.modulus + ") == 0)";
                } else {
                    text += side(cond.left) + " " + cond.kind + " " + side(cond.right);
                }
            }
            text += ") begin\n";
            indent = "            ";
        }
        if (clause.isAssign) {
            const std::string value = clause.source.empty()
                                          ? (clause.constant == 1 ? std::string("1'b1") : std::string("1'b0"))
                                          : clause.source + "[" + indexExpr(clause.sourceShift) + "]";
            text += indent + "assign " + clause.target + "[" + indexExpr(clause.targetShift) + "] = " + value + ";\n";
        } else {
            for (const GuardedCellCall& call : clause.calls) {
                text += indent + call.module + " " + call.name + " (";
                for (std::size_t j = 0; j < call.connections.size(); ++j) {
                    const GuardedConnection& conn = call.connections[j];
                    if (j > 0) text += ", ";
                    text += "." + conn.port + "(";
                    if (conn.constant != -1) {
                        text += conn.constant == 1 ? "1'b1" : "1'b0";
                    } else if (!conn.bit.empty()) {
                        text += conn.bit;
                    } else {
                        text += conn.word + "[" + indexExpr(conn.shift) + "]";
                    }
                    text += ")";
                }
                text += ");\n";
            }
        }
        if (!clause.conditions.empty()) text += "        end\n";
        text += "    end\n";
    }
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
    } else if (module.kind == ModuleKind::Wiring) {
        text += emitWiringBody(module);
    } else if (module.kind == ModuleKind::GuardedArray) {
        text += emitGuardedArrayBody(module);
    } else if (module.kind == ModuleKind::ArrayStructure) {
        if (!module.localParams.empty()) {
            for (const LocalParam& lp : module.localParams) {
                text += "    localparam int " + lp.name + " = " + lp.expression + ";\n";
            }
            text += "\n";
        }
        bool inner = false;
        for (const HardwareWord& word : module.words) {
            if (!word.inner) continue;
            text += emitWireDeclaration(word.name, "[" + module.indexParameter + (word.high == 1 ? "+1" : "") + ":0]");
            inner = true;
        }
        if (inner) text += "\n";
        if (!module.wordZeroAssigns.empty()) {
            for (const auto& assign : module.wordZeroAssigns) {
                text += "    assign " + assign.first + "[0] = " + assign.second + ";\n";
            }
            text += "\n";
        }
        for (const HardwareInstance& instance : module.instances) text += emitInstance(instance);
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
        entry["kind"] = module.kind == ModuleKind::TruthTable       ? "truth_table"
                        : module.kind == ModuleKind::Array          ? "array"
                        : module.kind == ModuleKind::ArrayStructure ? "array_structure"
                        : module.kind == ModuleKind::Wiring         ? "wiring"
                        : module.kind == ModuleKind::GuardedArray   ? "guarded_array"
                                                                    : "structural";
        if (module.kind == ModuleKind::Array || module.kind == ModuleKind::ArrayStructure
            || module.kind == ModuleKind::Wiring || module.kind == ModuleKind::GuardedArray) {
            entry["parameter"] = module.indexParameter;
        }
        if (!module.shiftParameter.empty()) {
            entry["shift"] = module.shiftParameter;
            if (module.shiftDefault != 0) entry["shift_default"] = module.shiftDefault;
        }
        if (!module.modulusParameter.empty()) entry["modulus"] = module.modulusParameter;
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
                if (!word.typed) wordEntry["typed"] = false;
                entry["words"].push_back(wordEntry);
            }
            if (!module.bits.empty()) {
                entry["bits"] = nlohmann::ordered_json::array();
                for (const std::string& bit : module.bits) entry["bits"].push_back(bit);
            }
            nlohmann::ordered_json connections = nlohmann::ordered_json::object();
            for (const ArrayConnection& connection : module.cell) {
                if (connection.constant != -1) {
                    connections[connection.port] = connection.constant;
                } else if (!connection.bit.empty()) {
                    connections[connection.port] = connection.bit;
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
        } else if (module.kind == ModuleKind::Wiring) {
            entry["words"] = nlohmann::ordered_json::array();
            for (const HardwareWord& word : module.words) {
                nlohmann::ordered_json wordEntry;
                wordEntry["name"] = word.name;
                wordEntry["high"] = word.high;
                wordEntry["direction"] = word.direction == PortDirection::Input ? "input" : "output";
                wordEntry["split"] = word.split;
                if (!word.typed) wordEntry["typed"] = false;
                entry["words"].push_back(wordEntry);
            }
            const auto term = [](const WiringTerm& t) {
                if (!t.parameter.empty()) return nlohmann::ordered_json(t.parameter);
                nlohmann::ordered_json index;
                index["shift"] = t.shift;
                return index;
            };
            entry["clauses"] = nlohmann::ordered_json::array();
            for (const WiringClause& clause : module.clauses) {
                nlohmann::ordered_json clauseEntry;
                clauseEntry["index"] = clause.index;
                clauseEntry["conditions"] = nlohmann::ordered_json::array();
                for (const WiringCondition& condition : clause.conditions) {
                    nlohmann::ordered_json conditionEntry;
                    conditionEntry["left"] = term(condition.left);
                    conditionEntry["relation"] = condition.relation;
                    conditionEntry["right"] = term(condition.right);
                    conditionEntry["mpl"] = condition.mpl;
                    clauseEntry["conditions"].push_back(conditionEntry);
                }
                nlohmann::ordered_json target;
                target["word"] = clause.target;
                target["shift"] = clause.targetShift;
                clauseEntry["target"] = target;
                if (clause.source.empty()) {
                    clauseEntry["value"] = clause.constant;
                } else {
                    nlohmann::ordered_json source;
                    source["word"] = clause.source;
                    source["shift"] = clause.sourceShift;
                    clauseEntry["value"] = source;
                }
                clauseEntry["mpl"] = clause.mpl;
                entry["clauses"].push_back(clauseEntry);
            }
        } else if (module.kind == ModuleKind::GuardedArray) {
            entry["words"] = nlohmann::ordered_json::array();
            for (const HardwareWord& word : module.words) {
                nlohmann::ordered_json wordEntry;
                wordEntry["name"] = word.name;
                wordEntry["high"] = word.high;
                wordEntry["direction"] = word.direction == PortDirection::Input ? "input" : "output";
                wordEntry["split"] = word.split;
                entry["words"].push_back(wordEntry);
            }
            if (!module.bits.empty()) {
                entry["bits"] = nlohmann::ordered_json::array();
                for (const std::string& bit : module.bits) entry["bits"].push_back(bit);
            }
            const auto term = [](const WiringTerm& t) {
                if (!t.parameter.empty()) return nlohmann::ordered_json(t.parameter);
                nlohmann::ordered_json index;
                index["shift"] = t.shift;
                return index;
            };
            entry["clauses"] = nlohmann::ordered_json::array();
            for (const GuardedClause& clause : module.guardedClauses) {
                nlohmann::ordered_json clauseEntry;
                clauseEntry["index"] = clause.index;
                clauseEntry["label"] = clause.label;
                clauseEntry["conditions"] = nlohmann::ordered_json::array();
                for (const GuardedCondition& cond : clause.conditions) {
                    nlohmann::ordered_json condEntry;
                    condEntry["kind"] = cond.kind;
                    if (cond.kind == "<" || cond.kind == "<=") {
                        condEntry["left"] = term(cond.left);
                        condEntry["right"] = term(cond.right);
                    } else if (cond.kind == "div") {
                        condEntry["modulus"] = cond.modulus;
                    } else {
                        condEntry["shift"] = cond.shift;
                        condEntry["modulus"] = cond.modulus;
                    }
                    condEntry["mpl"] = cond.mpl;
                    clauseEntry["conditions"].push_back(condEntry);
                }
                if (clause.isAssign) {
                    nlohmann::ordered_json target;
                    target["word"] = clause.target;
                    target["shift"] = clause.targetShift;
                    clauseEntry["target"] = target;
                    if (clause.source.empty()) {
                        clauseEntry["value"] = clause.constant;
                    } else {
                        nlohmann::ordered_json source;
                        source["word"] = clause.source;
                        source["shift"] = clause.sourceShift;
                        clauseEntry["value"] = source;
                    }
                } else {
                    clauseEntry["calls"] = nlohmann::ordered_json::array();
                    for (const GuardedCellCall& call : clause.calls) {
                        nlohmann::ordered_json callEntry;
                        callEntry["name"] = call.name;
                        callEntry["module"] = call.module;
                        nlohmann::ordered_json connections = nlohmann::ordered_json::object();
                        for (const GuardedConnection& conn : call.connections) {
                            if (conn.constant != -1) {
                                connections[conn.port] = conn.constant;
                            } else if (!conn.bit.empty()) {
                                connections[conn.port] = conn.bit;
                            } else {
                                nlohmann::ordered_json elem;
                                elem["word"] = conn.word;
                                elem["shift"] = conn.shift;
                                connections[conn.port] = elem;
                            }
                        }
                        callEntry["connections"] = connections;
                        callEntry["mpl"] = call.mpl;
                        clauseEntry["calls"].push_back(callEntry);
                    }
                }
                clauseEntry["mpl"] = clause.mpl;
                entry["clauses"].push_back(clauseEntry);
            }
        } else if (module.kind == ModuleKind::ArrayStructure) {
            if (!module.localParams.empty()) {
                entry["localparams"] = nlohmann::ordered_json::array();
                for (const LocalParam& lp : module.localParams) {
                    nlohmann::ordered_json lpEntry;
                    lpEntry["name"] = lp.name;
                    lpEntry["expression"] = lp.expression;
                    lpEntry["mpl"] = lp.mpl;
                    entry["localparams"].push_back(lpEntry);
                }
            }
            if (!module.computedIntParam.empty()) {
                nlohmann::ordered_json ci;
                ci["parameter"] = module.computedIntParam;
                ci["scale"] = module.computedIntScale;
                ci["constant"] = module.computedIntConst;
                entry["computed_int"] = ci;
            }
            entry["words"] = nlohmann::ordered_json::array();
            for (const HardwareWord& word : module.words) {
                nlohmann::ordered_json wordEntry;
                wordEntry["name"] = word.name;
                wordEntry["high"] = word.high;
                wordEntry["direction"] = word.direction == PortDirection::Input ? "input" : "output";
                wordEntry["split"] = word.split;
                wordEntry["inner"] = word.inner;
                if (word.zero != -1) wordEntry["zero"] = word.zero;
                if (!word.zeroBit.empty()) wordEntry["zero_bit"] = word.zeroBit;
                entry["words"].push_back(wordEntry);
            }
            if (!module.bits.empty()) {
                entry["bits"] = nlohmann::ordered_json::array();
                for (const std::string& bit : module.bits) entry["bits"].push_back(bit);
            }
            entry["instances"] = nlohmann::ordered_json::array();
            for (const HardwareInstance& instance : module.instances) {
                nlohmann::ordered_json parameters = nlohmann::ordered_json::object();
                for (const auto& parameter : instance.parameters) parameters[parameter.first] = parameter.second;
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
                instanceEntry["parameters"] = parameters;
                instanceEntry["connections"] = connections;
                instanceEntry["mpl"] = instance.mpl;
                entry["instances"].push_back(instanceEntry);
            }
            entry["facts"] = nlohmann::ordered_json::array();
            for (const WordFact& fact : module.facts) {
                nlohmann::ordered_json factEntry;
                factEntry["word"] = fact.word;
                if (!fact.bit.empty()) {
                    factEntry["value"] = fact.bit;
                } else {
                    factEntry["value"] = fact.value;
                }
                factEntry["mpl"] = fact.mpl;
                entry["facts"].push_back(factEntry);
            }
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
