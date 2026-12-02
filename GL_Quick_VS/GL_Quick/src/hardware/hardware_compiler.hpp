/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <ostream>
#include <string>
#include <vector>

namespace ce {
struct TreeNode1;
}

namespace gl {
namespace hardware {

/// @brief The direction of a hardware port: driven from outside the module
///        or by the module itself.
///
/// @details
/// The MPL editor's interface table decides it: a parameter whose role is
/// `input` is an input port; a parameter with the unique flag and role
/// `output` or none is an output port (`HardwareCompiler::portsOf`). The bit
/// constants `i0` and `i1` are never ports.
///
/// @see HardwareCompiler::portsOf — the only place a direction is chosen.
enum class PortDirection { Input, Output };

/// @brief One port of a compiled module: an MPL parameter that is not a bit
///        constant.
///
/// @details
/// Ports keep the MPL parameter's name verbatim and the MPL parameter order.
///
/// @see HardwareCompiler::portsOf.
struct HardwarePort {
    /// The parameter name, emitted unchanged.
    std::string name;
    /// Input or output.
    PortDirection direction;
    /// A word's index range as SystemVerilog writes it (`[n:0]`, `[n+1:1]`);
    /// empty for one bit.
    std::string range;
};

/// @brief One word of an array module: an MPL sequence of bits.
///
/// @details
/// The word has one bit at every index from 0 to the top index plus `high`
/// (0 or 1). `direction` is Input when no cell drives it. A split word
/// (range 0..n+1, driven at the index after the cell's) is emitted as the
/// input bit `<name>_0` and the output word of the indices 1..n+1.
///
/// @see HardwareCompiler::compileArray, emitArrayBody.
struct HardwareWord {
    /// The MPL parameter.
    std::string name;
    /// The last index minus the top index: 0 or 1.
    int high;
    /// Input, or Output when the cells drive it.
    PortDirection direction;
    /// Element 0 is an input bit, the elements from 1 are driven.
    bool split;
};

/// @brief One connection of an array's cell: a port of the cell module and
///        the word element it meets.
///
/// @details
/// `offset` 0 is the element at the cell's index, 1 the element at the next
/// index. A constant on an input port has an empty `word` and `constant` 0
/// or 1; `constant` is -1 otherwise.
///
/// @see HardwareCompiler::compileArray, emitArrayBody.
struct ArrayConnection {
    /// The cell module's port.
    std::string port;
    /// The port's direction.
    PortDirection direction;
    /// The word, empty for a constant.
    std::string word;
    /// 0: the cell's index; 1: the next index.
    int offset;
    /// -1, or the constant 0 / 1.
    int constant;
};

/// @brief One row of a truth-table module: the values one negated row of the
///        MPL disjunction gives every port.
///
/// @details
/// `inputs` holds one value (0 or 1) per input port and `outputs` one value
/// per output port, both in port order. `mpl` is the row exactly as the MPL
/// states it, whitespace removed (`!(&(=[a,i0])(&(=[b,i0])(=[c,i0])))`).
///
/// @see HardwareCompiler::compileTruthTable, emitCaseItem.
struct TruthTableRow {
    /// Input values in input-port order.
    std::vector<int> inputs;
    /// Output values in output-port order.
    std::vector<int> outputs;
    /// The row's MPL text.
    std::string mpl;
};

/// @brief The connection of one port of an instantiated module.
///
/// @details
/// `port` names the callee's port and `direction` repeats its direction. The
/// connected value is either a net of the instantiating module (a port or a
/// wire, `net`, with `constant` -1) or a bit constant (`constant` 0 or 1,
/// `net` empty), which only an input port can receive. The callee's constant
/// slots `i0` / `i1` are not connected and have no connection record.
///
/// @see HardwareCompiler::instantiate, emitInstance.
struct HardwareConnection {
    /// The callee's port name.
    std::string port;
    /// The callee port's direction.
    PortDirection direction;
    /// The connected port or wire of the instantiating module; empty for a constant.
    std::string net;
    /// -1 for a net, otherwise the constant bit 0 or 1.
    int constant;
};

/// @brief One instance of a structural module: one MPL application.
///
/// @details
/// `name` is `<callee>_<k>`, k counting the callee's applications in MPL order
/// from 1. `connections` follows the callee's port order. `mpl` is the
/// application as the MPL states it (`(xorGate[i0,i1,a,b,t])`).
///
/// @see HardwareCompiler::instantiate, emitInstance.
struct HardwareInstance {
    /// `<callee>_<k>`.
    std::string name;
    /// The applied definition, a module of the same design.
    std::string module;
    /// One connection per callee port, in the callee's port order.
    std::vector<HardwareConnection> connections;
    /// The application's MPL text.
    std::string mpl;
};

/// @brief The two shapes of definition the hardware compiler translates.
///
/// @details
/// A truth table is an MPL disjunction of rows of equalities with `i0` and
/// `i1`; a structure is a conjunction of applications, possibly under an
/// existence chain whose witnesses become wires.
///
/// @see HardwareCompiler::compileDefinition — the classification.
enum class ModuleKind { TruthTable, Structural, Array };

/// @brief One compiled module: the hardware form of one MPL definition.
///
/// @details
/// `rows` is filled for a truth table, `wires` and `instances` for a
/// structure; the other fields stay empty. Every field keeps MPL order.
///
/// @see emitModule, emitHardwareJson.
struct HardwareModule {
    /// The definition name, emitted as the module name.
    std::string name;
    /// Truth table or structure.
    ModuleKind kind;
    /// Ports in MPL parameter order, the bit constants left out.
    std::vector<HardwarePort> ports;
    /// Truth table only: one row per MPL row, in MPL order.
    std::vector<TruthTableRow> rows;
    /// Structure only: one wire per existence witness, in MPL order.
    std::vector<std::string> wires;
    /// Structure only: one instance per application, in MPL order.
    std::vector<HardwareInstance> instances;
    /// Array only: the top index parameter; the cells stand at 0..top.
    std::string indexParameter;
    /// Array only: the cell clause's index variable, emitted as the genvar.
    std::string indexVariable;
    /// Array only: the words in MPL parameter order.
    std::vector<HardwareWord> words;
    /// Array only: the module every cell instantiates.
    std::string cellModule;
    /// Array only: the cell's connections in the cell module's port order.
    std::vector<ArrayConnection> cell;
    /// Array only: the cell clause's application, whitespace removed.
    std::string cellMpl;
};

/// @brief A compiled design: a top definition and every definition it applies.
///
/// @details
/// `modules` lists each module once, every module after the modules it
/// instantiates (the top last). `mplFolder` is the folder as the caller named
/// it, with forward slashes.
///
/// @see emitSystemVerilog, emitHardwareJson.
struct HardwareDesign {
    /// The MPL folder, as named by the caller.
    std::string mplFolder;
    /// The top definition.
    std::string top;
    /// Every module, dependencies first.
    std::vector<HardwareModule> modules;
};

/// @brief The result of one compilation: a design, or the one construction
///        the compiler does not support.
///
/// @details
/// Both outcomes are defined results of the command. When `compiled` is
/// false, `errorDefinition` names the definition holding the unsupported
/// construction and `errorMessage` says what it is and where, quoting the MPL
/// element; `design` is then empty.
///
/// @see HardwareCompiler::compile, compileHardwareRun.
struct HardwareCompileResult {
    /// Whether the design compiled.
    bool compiled;
    /// The design (empty unless compiled).
    HardwareDesign design;
    /// The definition the error belongs to (empty when compiled).
    std::string errorDefinition;
    /// What is unsupported and where (empty when compiled).
    std::string errorMessage;
};

/// @brief The exception that carries an unsupported construction from the
///        place it is found to `HardwareCompiler::compile`.
///
/// @details
/// Thrown only by the compiler's own checks and caught only by
/// `HardwareCompiler::compile`, which turns it into a `HardwareCompileResult`.
/// It never stands for a broken MPL folder or a compiler bug: those assert.
///
/// @see HardwareCompiler::compile.
struct HardwareCompileError {
    /// The definition holding the construction.
    std::string definition;
    /// What is unsupported and where.
    std::string message;
};

/// @brief One definition file of an MPL folder: its parameters from the
///        interface line and its body.
///
/// @see readMplDefinition.
struct MplDefinition {
    /// The definition name, the file stem.
    std::string name;
    /// The interface line's parameters, in slot order.
    std::vector<std::string> parameters;
    /// The body without whitespace.
    std::string body;
};

/// @brief The interface settings of one slot, read from `interfaces.json`.
///
/// @see readInterfaceTable.
struct InterfaceSlot {
    /// The slot's parameter name.
    std::string name;
    /// `input`, `output` or empty (none).
    std::string role;
    /// The uniquely definable flag.
    bool unique;
};

/// @brief One MPL's entry in `interfaces.json`.
///
/// @see readInterfaceTable.
struct InterfaceEntry {
    /// The MPL name.
    std::string name;
    /// Whether it is one of the atomic MPLs (`in`, `=`, `in2`, `in3`), which have no file.
    bool atomic;
    /// One entry per slot, in slot order.
    std::vector<InterfaceSlot> slots;
};

/// @brief Whether a name is a reserved keyword of SystemVerilog
///        (IEEE 1800-2017, Annex B, and `untyped` of IEEE 1800-2023).
///
/// @details
/// A port, wire or module may not carry a keyword as its name; the gate
/// primitives `and`, `or`, `xor`, `not`, `buf` are keywords too, which is why
/// the ladder's gates are named `andGate`, `orGate`, `xorGate`.
///
/// @param name The candidate name.
/// @return True when `name` is a keyword.
/// @see isSystemVerilogIdentifier — the other half of the name check.
bool isSystemVerilogKeyword(const std::string& name);

/// @brief Whether a name has the form of a SystemVerilog simple identifier.
///
/// @details
/// A simple identifier starts with a letter or `_` and continues with
/// letters, digits, `_` and `$`. The compiler emits names verbatim and never
/// escapes them, so a name of another form (`+`, `2x`) cannot become a port,
/// wire or module. Keywords pass this test; `isSystemVerilogKeyword` rejects
/// them.
///
/// @param name The candidate name.
/// @return True when `name` is a simple identifier.
/// @see isSystemVerilogKeyword.
bool isSystemVerilogIdentifier(const std::string& name);

/// @brief Whether an MPL name is one of the anchor's names for the bits 0 and 1.
///
/// @details
/// `i0` and `i1` are the anchor's names for 0 and 1. A definition parameter
/// with one of these names is the constant `1'b0` or `1'b1`, never a port.
///
/// @param name An MPL name.
/// @return True for `i0` and `i1`.
/// @see bitConstantValue.
bool isBitConstantName(const std::string& name);

/// @brief The bit a constant name stands for.
///
/// @details Companion to `isBitConstantName`: `bitConstantValue("i0") == 0`,
/// `bitConstantValue("i1") == 1`.
///
/// @param name `i0` or `i1` (asserted).
/// @return 0 or 1.
/// @see isBitConstantName.
int bitConstantValue(const std::string& name);

/// @brief Whether a node of a tree built by `ce::parseExpr` is a positive
///        atom such as `(xorGate[i0,i1,a,b,t])`.
///
/// @details
/// The parser stores an atom `(p[a,b])` as a leaf with value `p[a,b]`. Every
/// other node kind is recognisable by its value: `&` a conjunction, `!&` a
/// negated conjunction, `>[...]` an implication, `!>[...]` a negated
/// implication, `!(p[a,b])` a negated atom.
///
/// @param node A parsed node.
/// @return True for a positive atom leaf.
/// @see isNegatedAtomNode, positiveAtomText.
bool isAtomNode(const ce::TreeNode1& node);

/// @brief Whether a parsed node is a negated atom such as `!(=[c,i1])`.
///
/// @details Companion to `isAtomNode`: the parser keeps the negated atom's
/// whole text, `!(p[a,b])`, as the leaf's value.
///
/// @param node A parsed node.
/// @return True for a negated atom leaf.
/// @see isAtomNode.
bool isNegatedAtomNode(const ce::TreeNode1& node);

/// @brief The leaves of a binary conjunction tree, left to right.
///
/// @details
/// Descends through `&` nodes and stops at every other node, so the leaves
/// come in MPL order whatever the nesting: `(&(A)(&(B)(C)))` and
/// `(&(&(A)(B))(C))` both give A, B, C. A node that is not a conjunction is
/// its own single leaf.
///
/// @param node The root of the tree.
/// @return Pointers into the tree, valid while the tree lives.
/// @see HardwareCompiler::compileTruthTable, HardwareCompiler::compileStructure.
std::vector<const ce::TreeNode1*> conjunctionLeaves(const ce::TreeNode1& node);

/// @brief The positive text `(p[a,b])` of an atom or a negated atom leaf.
///
/// @details
/// An existence chain may close with one negated application, `!(p[a,b])`,
/// and a truth-table row may be one negated equality; both state the
/// positive atom, which is the element the compiler works with.
/// `positiveAtomText` of the atom `p[a,b]` and of the negated atom `!(p[a,b])`
/// are both `(p[a,b])`.
///
/// @param node An atom or negated atom leaf (asserted).
/// @return The atom in parentheses.
/// @see isAtomNode, isNegatedAtomNode.
std::string positiveAtomText(const ce::TreeNode1& node);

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
bool isArrayBody(const ce::TreeNode1& root);

/// @brief Read one definition file of an MPL folder: its interface line's
///        parameters and its body.
///
/// @details
/// Reads `<folder>/<name>.mpl`. Line 1 is the interface line
/// `(<name>[<parameters>]) :=` ([I-353](../../../../docs/agentic_swdd/30_invariants.md#i-353));
/// `ce::isMplInterfaceLine` checks it and `ce::getArgs` splits its parameters,
/// and `ce::readTreeFromFile` returns the body without whitespace. A missing
/// file, a missing or foreign interface line, or an empty or repeated
/// parameter is a broken MPL folder and asserts.
///
/// @param folder The MPL folder.
/// @param name   The definition name, the file stem.
/// @return The definition's name, parameters and body.
/// @invariant I-353: the file starts with its own interface line.
/// @see readInterfaceTable — the slot settings of the same parameters.
MplDefinition readMplDefinition(const std::filesystem::path& folder, const std::string& name);

/// @brief Read an MPL folder's `interfaces.json` into one entry per MPL.
///
/// @details
/// The file has format `gl-interfaces-1`: an `interfaces` list of
/// `{name, atomic?, args: [{name, type, combinable, role, unique, ...}]}`.
/// Only the fields the hardware compiler uses are kept: each slot's name, role
/// and unique flag, and whether the MPL is atomic (an absent `atomic` key
/// means it is not). A missing file, another format or a repeated MPL name is
/// a broken MPL folder and asserts.
///
/// @param folder The MPL folder.
/// @return The entries keyed by MPL name.
/// @see readMplDefinition, HardwareCompiler::portsOf.
std::map<std::string, InterfaceEntry> readInterfaceTable(const std::filesystem::path& folder);

/// @brief The hardware compiler: translates one MPL definition and every
///        definition it applies into modules.
///
/// @details
/// The translation stays close to the MPL so that the MPL steers the
/// SystemVerilog: a definition becomes a module of the same name, its
/// parameters ports of the same names in the same order, an existence witness
/// a wire of the same name, an application an instance `<callee>_<k>` with
/// named connections, a truth-table row one `case` item in MPL row order.
///
/// Two definition shapes are supported. A **truth table** is a disjunction in
/// MPL's encoding, a negated conjunction tree whose leaves are negated rows,
/// each row a conjunction of equalities of one port with `i0` or `i1`; its
/// rows must give every input combination exactly once. A **structure** is a
/// conjunction tree of applications or an existence chain
/// `!(>[w](A)(>[w2](A2)...!(C)))` with at most one witness per binder; its
/// nets must each have exactly one driver, no input may be driven, every wire
/// must be read and the instances must form no combinational cycle.
///
/// Anything else is an unsupported construction: the compiler stops at the
/// first one with a `HardwareCompileError`, which `compile` returns as a
/// defined result. A broken MPL folder or a compiler bug asserts.
///
/// **Lifetime.** One object compiles one top definition (`compile` asserts it
/// runs once).
///
/// **Heap.** A cold command-line builder outside the prover: it uses `std`
/// containers and the heap parser `ce::parseExpr`, like the definition
/// compiler and the conjecturer (D-193).
///
/// @see compileHardwareRun — the command `gl_quick.exe --compile-hardware`.
class HardwareCompiler {
public:
    /// @brief Bind the compiler to an MPL folder and read its `interfaces.json`.
    ///
    /// @details The folder's definition files are read on demand, when
    /// `compileDefinition` reaches them.
    ///
    /// @param mplFolder The MPL folder, as the caller names it.
    /// @see readInterfaceTable.
    explicit HardwareCompiler(const std::filesystem::path& mplFolder);

    /// @brief Compile a top definition and every definition it applies.
    ///
    /// @details
    /// The top must be an MPL of the folder (asserted); an atomic MPL is an
    /// unsupported construction. Runs `compileDefinition(top)` and returns its
    /// design, or, when a construction is unsupported, the error the
    /// compilation stopped at. Only `HardwareCompileError` is caught.
    ///
    /// @param top The definition to compile.
    /// @return The design or the error.
    /// @pre Called once per object (asserted).
    /// @see compileHardwareRun.
    HardwareCompileResult compile(const std::string& top);

    /// @brief Compile one definition after the definitions it applies, once.
    ///
    /// @details
    /// A definition compiled before returns its module index at once.
    /// Otherwise the module name is checked, the file is read
    /// (`readMplDefinition`) and the body parsed with `ce::parseExpr`. A body
    /// that is no array (`isArrayBody`) and applies an atomic MPL other than
    /// the equality (`statementApplications`) is a specification, a statement
    /// about circuits, and is refused as no circuit before its ports are
    /// read. Then its ports are taken from the interface table (`portsOf`; at
    /// least one output is required) and the body is classified: a negated
    /// conjunction root is a truth
    /// table (`compileTruthTable`); an existence chain root `!(>[...]`, a
    /// conjunction or a single application is a structure
    /// (`compileStructure`, then `checkConnectivity`); any other root is an
    /// unsupported construction. The finished module is appended to the
    /// design after every module it instantiates.
    ///
    /// @param name A non-atomic MPL of the folder.
    /// @return The module's index in the design.
    /// @see compile.
    std::size_t compileDefinition(const std::string& name);

    /// @brief The applications of atomic MPLs other than the equality in a
    ///        body, in MPL order.
    ///
    /// @details
    /// Walks the parsed body depth first, left before right, and keeps the
    /// positive text of every atom or negated atom leaf whose MPL the
    /// interface table marks atomic, except the equality `=`, the one atomic
    /// MPL a circuit states (a truth table's rows). Membership, function
    /// values and arithmetic (`in`, `in2`, `in3`) are statements about
    /// numbers or sets, which no gate computes. A leaf naming an MPL the
    /// table lacks is not kept (`instantiate` reports it).
    ///
    /// @param root A parsed definition body.
    /// @return The applications, `(in3[a,b,t,+])` and the like, in MPL order;
    ///         empty when the body applies none.
    /// @see compileDefinition — a body that is no array and holds such an
    ///      application is a specification, not a circuit.
    std::vector<std::string> statementApplications(const ce::TreeNode1& root) const;

    /// @brief The ports of a definition: its parameters without the bit
    ///        constants, with the direction the interface table gives.
    ///
    /// @details
    /// The interface entry must name exactly the definition's parameters
    /// (I-353, asserted). For each parameter that is not `i0` / `i1`: the
    /// name must be a SystemVerilog identifier and no keyword; role `input`
    /// makes an input port; the unique flag with role `output` or none makes
    /// an output port; anything else is an unsupported construction naming
    /// the parameter.
    ///
    /// @param definition A definition of the folder.
    /// @return The ports in parameter order.
    /// @see compileDefinition.
    std::vector<HardwarePort> portsOf(const MplDefinition& definition) const;

    /// @brief Translate a truth-table body into the module's rows.
    ///
    /// @details
    /// The root is a negated conjunction; the leaves of the conjunction tree
    /// below it are the negated rows (a negated conjunction tree of
    /// equalities, or one negated equality). Each equality is `(=[p,K])` or
    /// `(=[K,p])` with p a port and K a constant parameter `i0` / `i1`; each
    /// port appears exactly once per row. The rows' inputs must be pairwise
    /// distinct and cover all 2^n input combinations. At least one input port
    /// is required. Every violation is an unsupported construction quoting the
    /// row or element.
    ///
    /// @param definition The definition (its parameters).
    /// @param root       The parsed body, a negated conjunction.
    /// @param module     The module with its ports; receives the rows.
    /// @see emitTruthTableBody.
    void compileTruthTable(const MplDefinition& definition, const ce::TreeNode1& root,
                           HardwareModule& module) const;

    /// @brief Translate a structural body into the module's wires and
    ///        instances, compiling every applied definition first.
    ///
    /// @details
    /// The root is a conjunction tree of applications, or an existence chain
    /// `!(>[w](A)REST)` whose REST is another `(>[w2](A2)REST2)` (an empty
    /// binder `>[]` allowed), or the closing negation `!(C)` of a conjunction
    /// tree of applications. Each binder binds at most one witness; each
    /// witness becomes a wire (MPL order) and must be a new, legal name that is
    /// neither a parameter nor `i0` / `i1`. The premises A are conjunction
    /// trees of positive applications. Each application becomes an instance
    /// (`instantiate`), with the witnesses bound above it visible.
    ///
    /// @param definition The definition (its parameters).
    /// @param root       The parsed body.
    /// @param module     The module with its ports; receives wires and instances.
    /// @see checkConnectivity — the net checks that follow.
    void compileStructure(const MplDefinition& definition, const ce::TreeNode1& root,
                          HardwareModule& module);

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
    void compileArray(const MplDefinition& definition, const ce::TreeNode1& root, HardwareModule& module);

    /// @brief Turn one application into an instance, compiling its callee
    ///        first.
    ///
    /// @details
    /// The callee must be a non-atomic MPL of the folder, must not be a
    /// definition still being compiled (a cycle of definitions), and must
    /// receive one argument per parameter. The callee is compiled
    /// (`compileDefinition`). Each callee constant slot `i0` / `i1` must
    /// receive the same constant and stays unconnected. Each callee port
    /// receives a port of the caller, a visible witness, or the caller's
    /// constant `i0` / `i1` (input ports only). The instance is named
    /// `<callee>_<k>` from `instanceCounts`.
    ///
    /// @param caller          The instantiating definition.
    /// @param visibleWires    The witnesses bound above the application.
    /// @param application     The application's MPL text, `(callee[args])`.
    /// @param instanceCounts  Applications per callee so far; incremented.
    /// @return The instance, connections in the callee's port order.
    /// @see compileStructure.
    HardwareInstance instantiate(const MplDefinition& caller, const std::vector<std::string>& visibleWires,
                                 const std::string& application, std::map<std::string, int>& instanceCounts);

    /// @brief Check the nets of a structural module.
    ///
    /// @details
    /// In this order: no instance output drives an input port of the module;
    /// every output port, then every wire, is driven by exactly one instance
    /// output; every wire is read by an instance input; the instances form no
    /// combinational cycle (a depth-first walk in instance order, edges from a
    /// net's driver to its readers). The first violation is an unsupported
    /// construction of `definition`.
    ///
    /// @param definition The definition the module comes from.
    /// @param module     A structural module with its ports, wires and instances.
    /// @see compileStructure.
    static void checkConnectivity(const std::string& definition, const HardwareModule& module);

    /// @brief The design compiled so far.
    ///
    /// @return Every module finished so far, dependencies first.
    const HardwareDesign& design() const;

private:
    std::filesystem::path folder_;
    std::map<std::string, InterfaceEntry> interfaces_;
    HardwareDesign design_;
    std::map<std::string, std::size_t> compiled_;
    std::map<std::string, std::vector<std::string>> parameters_;
    std::vector<std::string> inProgress_;
    bool used_;
};

/// @brief Compile a top definition of an MPL folder into a design.
///
/// @details Convenience over a fresh `HardwareCompiler`:
/// `compileHardware(folder, top)` equals `HardwareCompiler(folder).compile(top)`.
///
/// @param mplFolder The MPL folder.
/// @param top       The definition to compile.
/// @return The design or the unsupported construction.
/// @see HardwareCompiler::compile.
HardwareCompileResult compileHardware(const std::filesystem::path& mplFolder, const std::string& top);

/// @brief One port declaration of a module header.
///
/// @details `    input  logic a,` or `    output logic c` (the last port
/// without a comma), one line; a word has its range before its name,
/// `    input  logic [n:0] A,`.
///
/// @param port The port.
/// @param last Whether it is the module's last port.
/// @return The line, ending in a line break.
/// @see emitModuleOpening.
std::string emitPortDeclaration(const HardwarePort& port, bool last);

/// @brief The comment line that introduces a module and names its MPL source.
///
/// @details
/// `// <Def>.mpl: truth table, one case item per MPL row` or
/// `// <Def>.mpl: structure; wires are the MPL witnesses, instances the MPL
/// applications in order`, or `// <Def>.mpl: array; one <cell> per index
/// 0..<n>, the words are the MPL sequences`.
///
/// @param module The module.
/// @return The line, ending in a line break.
/// @see emitModule.
std::string emitModuleComment(const HardwareModule& module);

/// @brief The module header: `module <name> (`, one port per line, `);`.
///
/// @details An array's header has its top index first:
/// `module <name> #(`, `    parameter int <n> = 0`, `) (`.
///
/// @param module The module.
/// @return The header lines.
/// @see emitPortDeclaration.
std::string emitModuleOpening(const HardwareModule& module);

/// @brief One `case` item of a truth table: the row's input pattern and its
///        output assignments.
///
/// @details
/// `            2'b01: c = 1'b1;` — the label is the input values as a binary
/// literal, the first input the most significant bit. With several outputs
/// the assignments are grouped: `begin x = 1'b1; y = 1'b0; end`.
///
/// @param module The truth-table module (its ports).
/// @param row    The row.
/// @return The line, ending in a line break.
/// @see emitTruthTableBody.
std::string emitCaseItem(const HardwareModule& module, const TruthTableRow& row);

/// @brief The body of a truth-table module: one `always_comb` `case` over the
///        input concatenation, one item per row in MPL order.
///
/// @param module A truth-table module.
/// @return The body lines.
/// @see emitCaseItem.
std::string emitTruthTableBody(const HardwareModule& module);

/// @brief The declaration of one wire: `    logic <wire>;`.
///
/// @param wire The wire (an MPL witness).
/// @return The line, ending in a line break.
/// @see emitModule.
std::string emitWireDeclaration(const std::string& wire);

/// @brief One instance line with named connections:
///        `    xorGate xorGate_1 (.a(a), .b(b), .c(t));`.
///
/// @details A constant connection is written `1'b0` / `1'b1`.
///
/// @param instance The instance.
/// @return The line, ending in a line break.
/// @see emitModule.
std::string emitInstance(const HardwareInstance& instance);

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
std::string emitArrayBody(const HardwareModule& module);

/// @brief One complete module: comment, header, body, `endmodule`.
///
/// @details
/// A truth table's body is `emitTruthTableBody`; a structure's body is one
/// `emitWireDeclaration` per wire, a blank line when there are wires, and one
/// `emitInstance` per instance; an array's body is `emitArrayBody`.
///
/// @param module The module.
/// @return The module text.
/// @see emitSystemVerilog.
std::string emitModule(const HardwareModule& module);

/// @brief The `<Name>.sv` text of a design.
///
/// @details One header comment line naming the command and the MPL folder,
/// then each module after a blank line, dependencies first.
///
/// @param design A compiled design.
/// @return The file text.
/// @see emitModule, emitHardwareJson.
std::string emitSystemVerilog(const HardwareDesign& design);

/// @brief The `<Name>.hw.json` text of a design (format `gl-hardware-1`).
///
/// @details
/// `{"format", "mpl_folder", "top", "modules": [...]}` with modules in
/// emission order; each module has `name`, `kind` (`truth_table` /
/// `structural`), `ports` (`name`, `direction`) and either `rows`
/// (`inputs` and `outputs` objects of 0/1 values keyed by port, `mpl`) or
/// `wires` and `instances` (`name`, `module`, `connections` keyed by callee
/// port, valued by the connected port or wire name or the constant 0 / 1,
/// `mpl`). Keys keep this order; the text is indented by two spaces and ends
/// with a line break.
///
/// @param design A compiled design.
/// @return The file text.
/// @see emitSystemVerilog.
std::string emitHardwareJson(const HardwareDesign& design);

/// @brief The command `gl_quick.exe --compile-hardware <MPL folder> <Name>
///        <output folder>`.
///
/// @details
/// Compiles `<Name>` of the folder. On success it writes `<output>/<Name>.sv`
/// and `<output>/<Name>.hw.json` (creating the output folder), prints
/// `[compile-hardware] <Name>: <k> modules -> <sv path>` (`1 module` for a
/// single module) and returns 0. On an unsupported construction it prints one
/// line `[compile-hardware] error <Definition>: <message>`, writes no file and
/// returns 2.
///
/// @param mplFolder    The MPL folder, absolute or relative to the working folder.
/// @param name         The definition to compile.
/// @param outputFolder The folder the two files go to.
/// @param out          Receives the one result line.
/// @return The process exit code, 0 or 2.
/// @see HardwareCompiler.
int compileHardwareRun(const std::string& mplFolder, const std::string& name,
                       const std::string& outputFolder, std::ostream& out);

}  // namespace hardware
}  // namespace gl
