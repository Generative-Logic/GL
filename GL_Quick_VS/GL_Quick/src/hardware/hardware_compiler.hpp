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
#include <set>
#include <string>
#include <utility>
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

/// @brief One word of a module of words: an MPL sequence of bits.
///
/// @details
/// The word has one bit at every index from 0 to the top index plus `high`
/// (0 or 1). `direction` is Input when no cell or instance drives it. A
/// split word (range 0..n+1, driven from index 1 on) is emitted as the input
/// bit `<name>_0` and the output word of the indices 1..n+1; in a structure
/// of arrays a statement `(in2[i0,K,W])` ties its element 0 to a constant
/// (`zero` 0 or 1), and the input bit is then no port. An inner word of a
/// structure of arrays (`inner`) is an MPL witness.
///
/// @see HardwareCompiler::compileArray, HardwareCompiler::compileArrayStructure, emitArrayBody.
struct HardwareWord {
    /// The MPL parameter or witness.
    std::string name;
    /// The last index minus the top index: 0 or 1.
    int high;
    /// Input, or Output when the cells drive it.
    PortDirection direction;
    /// Element 0 is an input bit, the elements from 1 are driven.
    bool split;
    /// A structure of arrays only: the word is a witness, declared inside the module.
    bool inner = false;
    /// A structure of arrays only: -1, or the constant 0 / 1 a statement gives element 0 of a split word.
    int zero = -1;
    /// Whether the MPL types this word with `sequence`; false for an untyped read-only input word (`sumWord`'s C).
    bool typed = true;
    /// A structure of arrays only: input bit port name tied to element 0 of a split word (`(in2[i0,c,U])`); empty otherwise.
    std::string zeroBit = std::string();
};

/// @brief One connection of an array's cell: a port of the cell module and
///        the word element it meets.
///
/// @details
/// `offset` 0 is the element at the cell's index, 1 the element at the next
/// index. A constant on an input port has an empty `word` and `constant` 0
/// or 1; `constant` is -1 otherwise. A bit every cell shares (a one-bit
/// parameter of the array, such as a multiplexer's select) has an empty
/// `word` and its parameter in `bit`.
///
/// @see HardwareCompiler::compileArray, emitArrayBody.
struct ArrayConnection {
    /// The cell module's port.
    std::string port;
    /// The port's direction.
    PortDirection direction;
    /// The word, empty for a constant or a shared bit.
    std::string word;
    /// 0: the cell's index; 1: the next index.
    int offset;
    /// -1, or the constant 0 / 1.
    int constant;
    /// The one-bit parameter every cell reads on this port; empty otherwise.
    std::string bit = std::string();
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
/// application as the MPL states it (`(xorGate[i0,i1,a,b,t])`). An instance
/// of a module of words in a structure of arrays passes the top index and
/// the shift amount on: `parameters` pairs the callee's parameter with the
/// caller's (`#(.n(n))`).
///
/// @see HardwareCompiler::instantiate, HardwareCompiler::compileArrayStructure, emitInstance.
struct HardwareInstance {
    /// `<callee>_<k>`.
    std::string name;
    /// The applied definition, a module of the same design.
    std::string module;
    /// One connection per callee port, in the callee's port order.
    std::vector<HardwareConnection> connections;
    /// The application's MPL text.
    std::string mpl;
    /// A structure of arrays only: (callee parameter, caller parameter) of the top index and the shift amount.
    std::vector<std::pair<std::string, std::string>> parameters = {};
};

/// @brief A statement `(in2[i0,v,W])` of a structure of arrays: element 0 of
///        the word W is the constant `i0` / `i1` or a one-bit input port.
///
/// @see HardwareCompiler::compileArrayStructure.
struct WordFact {
    /// The word.
    std::string word;
    /// The constant 0 or 1, or -1 when tied to an input bit port.
    int value;
    /// The statement's MPL text.
    std::string mpl;
    /// The one-bit input port tied to element 0; empty for a constant.
    std::string bit = std::string();
};

/// @brief A compile-time integer `localparam` of a structure of arrays.
///
/// @details Derived from `(in2[n,m,s])` (`m = n + 1`), `(in3[a,a,c,+])`
/// (`c = a + a`), or a callee's computed integer span (`d = 2`, `4`, …).
///
/// @see HardwareCompiler::compileArrayStructure, emitModule.
struct LocalParam {
    /// The parameter or witness name emitted as `localparam int <name> = <expression>;`.
    std::string name;
    /// The SystemVerilog constant expression (`n + 1`, `1 + 1`, `d + d`, `k + k`, `2`).
    std::string expression;
    /// The MPL atom that fixes this value.
    std::string mpl;
};

/// @brief One side of an index condition, or the index of a word element, in
///        a wiring or guarded array clause.
///
/// @details Either a parameter of the module (the top index or the shift
/// amount, `parameter` its name) or the clause's loop index plus `shift`
/// times the shift amount (`parameter` empty, `shift` -1, 0 or 1).
///
/// @see WiringClause, GuardedCondition, HardwareCompiler::compileWiring, HardwareCompiler::compileGuardedArray.
struct WiringTerm {
    /// The parameter, empty for the loop index.
    std::string parameter;
    /// For the loop index: the multiples of the shift amount added, -1, 0 or 1.
    int shift;
};

/// @brief One guard condition of a guarded array clause: `<`, `<=`,
///        divisibility `(i % e) == 0`, or shifted divisibility
///        `(k <= i) && (((i - k) % e) == 0)`.
///
/// @see GuardedClause, HardwareCompiler::compileGuardedArray, emitGuardedArrayBody.
struct GuardedCondition {
    /// `"<"`, `"<="`, `"div"`, or `"lower_div"`.
    std::string kind;
    /// Left operand for `"<"` and `"<="`.
    WiringTerm left;
    /// Right operand for `"<"` and `"<="`.
    WiringTerm right;
    /// Shift parameter name for `"lower_div"`; empty otherwise.
    std::string shift;
    /// Modulus parameter name for `"div"` and `"lower_div"`; empty otherwise.
    std::string modulus;
    /// The MPL premise text.
    std::string mpl;
};

/// @brief One port connection of a bit-level cell instance inside a guarded
///        array clause.
///
/// @see GuardedCellCall, HardwareCompiler::compileGuardedArray, emitGuardedArrayBody.
struct GuardedConnection {
    /// Callee port name.
    std::string port;
    /// Callee port direction.
    PortDirection direction;
    /// Word name; empty for a constant or shared bit.
    std::string word;
    /// Multiples of the shift parameter added to the loop index (`0` for `[i]`, `-1` for `[i - k]`).
    int shift;
    /// Bit constant `0` or `1`, or `-1` for a word element or shared bit.
    int constant;
    /// Shared one-bit input port; empty otherwise.
    std::string bit = std::string();
};

/// @brief One bit-level cell instance inside a guarded array clause.
///
/// @see GuardedClause, HardwareCompiler::compileGuardedArray, emitGuardedArrayBody.
struct GuardedCellCall {
    /// Instance name `<callee>_<k>` within the clause.
    std::string name;
    /// Callee bit-level module name.
    std::string module;
    /// Connections in the callee's port order.
    std::vector<GuardedConnection> connections;
    /// The bit-level application MPL text.
    std::string mpl;
};

/// @brief One clause of a guarded array: under its loop and guard conditions,
///        either a direct word-element assignment or one or more bit-level
///        cell instances unfolded from a cell helper.
///
/// @see HardwareCompiler::compileGuardedArray, emitGuardedArrayBody.
struct GuardedClause {
    /// Loop index variable emitted as `genvar`.
    std::string index;
    /// Guard conditions in MPL order.
    std::vector<GuardedCondition> conditions;
    /// True for a direct `assign target[i] = source[i]` clause; false for cell calls.
    bool isAssign = false;
    /// Direct assign target word.
    std::string target;
    /// Direct assign target shift (`0`).
    int targetShift = 0;
    /// Direct assign source word; empty for a bit constant.
    std::string source;
    /// Direct assign source shift (`0`).
    int sourceShift = 0;
    /// Direct assign constant `0` or `1`, or `-1`.
    int constant = -1;
    /// Bit-level cell instances emitted inside the clause when `!isAssign`.
    std::vector<GuardedCellCall> calls;
    /// Generate block label (`gen_<words>_<clause>`).
    std::string label;
    /// The clause's MPL text.
    std::string mpl;
};

/// @brief One condition of a wiring clause: `left < right` or `left <= right`.
///
/// @see WiringClause.
struct WiringCondition {
    /// The left side.
    WiringTerm left;
    /// `<` or `<=`.
    std::string relation;
    /// The right side.
    WiringTerm right;
    /// The MPL premise it comes from; for the condition that an index j - k
    /// exists, the step `(in3[i,k,j,+])` that defines it.
    std::string mpl;
};

/// @brief One clause of a wiring array: for every loop index 0..n that meets
///        the conditions, one word element is another word's element or a
///        constant.
///
/// @see HardwareCompiler::compileWiring, emitWiringBody.
struct WiringClause {
    /// The loop variable, the clause's first bound index.
    std::string index;
    /// The conditions in MPL order.
    std::vector<WiringCondition> conditions;
    /// The word written.
    std::string target;
    /// The element written: the loop index plus this many shift amounts.
    int targetShift;
    /// The word read; empty for a constant.
    std::string source;
    /// The element read: the loop index plus this many shift amounts (0: the clause reads at its loop index).
    int sourceShift;
    /// -1, or the constant 0 / 1 written.
    int constant;
    /// The clause's MPL text.
    std::string mpl;
};

/// @brief The word typings and the clauses of a body of words, as
///        `HardwareCompiler::readWordTypings` reads them.
///
/// @see HardwareCompiler::readWordTypings.
struct WordTypings {
    /// Each typed word and its last index minus the top index, 0 or 1.
    std::map<std::string, int> highOf;
    /// The number set.
    std::string set;
    /// The addition.
    std::string plus;
    /// The successor function; empty when no typing names it.
    std::string successor;
    /// The top index.
    std::string top;
    /// The universal implications that are no long typing, in MPL order.
    std::vector<const ce::TreeNode1*> clauses;
};

/// @brief The shapes of definition the hardware compiler translates.
///
/// @details
/// A truth table is an MPL disjunction of rows of equalities with `i0` and
/// `i1`; a structure is a conjunction of applications, possibly under an
/// existence chain whose witnesses become wires; an array is one cell per
/// index over words; a wiring array assigns word elements under index
/// conditions, with no cell; a guarded array instantiates bit-level cells or
/// assigns word elements under index and divisibility conditions; a structure
/// of arrays is a structure whose applications are modules of words and whose
/// witnesses are words or compile-time integer parameters.
///
/// @see HardwareCompiler::compileDefinition — the classification.
enum class ModuleKind { TruthTable, Structural, Array, ArrayStructure, Wiring, GuardedArray };

/// @brief The largest top index at which the hardware compiler evaluates a
///        wiring array's clauses.
///
/// @details
/// Whether a wiring array's clauses write every output element exactly once
/// depends on the top index n and the shift amount k; the compiler evaluates
/// them for every n from 0 to this bound and every k from 0 to n + 2. The
/// bound is the editor's hardware view's widest drawing (`MOST_CELLS`, 32
/// cells, top index 31) and one beyond; a Python test asserts that the two
/// agree. Above it the check proves nothing.
///
/// @see HardwareCompiler::compileWiring.
constexpr int kWiringCheckTopIndex = 32;

/// @brief What a module kind is called in an error line.
///
/// @details
/// "a truth table", "a structure", "an array", "a structure of arrays",
/// "a wiring array" or "a guarded array": the words the compiler's error lines
/// use where a module of one kind stands where another is due (a cell or a part
/// that is a module of words).
///
/// @param kind The kind.
/// @return The words with their article.
std::string moduleKindText(ModuleKind kind);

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
    /// Array only: the one-bit parameters every cell reads, in MPL parameter order.
    std::vector<std::string> bits;
    /// Array only: the module every cell instantiates.
    std::string cellModule;
    /// Array only: the cell's connections in the cell module's port order.
    std::vector<ArrayConnection> cell;
    /// Array only: the cell clause's application, whitespace removed.
    std::string cellMpl;
    /// Modules of words: the role of each MPL parameter, in parameter order: `set`, `plus`, `times`, `successor`,
    /// `constant`, `top`, `shift`, `modulus`, `computed_int`, `word` or `bit`.
    std::vector<std::string> parameterRoles;
    /// Modules of words: the shift amount parameter, empty when the module has none.
    std::string shiftParameter;
    /// Default value of `shiftParameter` in the emitted module header (0 for wiring/shift structures, 1 for guarded/doubled).
    int shiftDefault = 0;
    /// Guarded arrays only: the divisibility modulus parameter (`e`), empty when none.
    std::string modulusParameter;
    /// Default value of `modulusParameter` in the emitted module header (2 when used).
    int modulusDefault = 2;
    /// A structure of arrays only: the statements that tie element 0 of a split word, in MPL order.
    std::vector<WordFact> facts;
    /// A structure of arrays only: compile-time integer `localparam`s in dependency order.
    std::vector<LocalParam> localParams;
    /// A structure of arrays only: `(word, rhs)` pairs for `assign <word>[0] = <rhs>;` on split inner witness words.
    std::vector<std::pair<std::string, std::string>> wordZeroAssigns;
    /// A structure of arrays only: computed integer span parameter name (`e` or `t`), empty when none.
    std::string computedIntParam;
    /// Linear coefficient of `shiftParameter` in `computedIntParam` (`2^L` for `bkL`, `0` for `ksL`).
    int computedIntScale = 0;
    /// Constant term in `computedIntParam` (`2^L` for `ksL`/`ksAdderL`/`bkAdderL`, `0` for `bkL`).
    int computedIntConst = 0;
    /// A wiring array only: its clauses in MPL order.
    std::vector<WiringClause> clauses;
    /// A guarded array only: its clauses in MPL order.
    std::vector<GuardedClause> guardedClauses;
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

/// @brief Whether an array body is a wiring array: every clause writes a
///        word element instead of applying a cell.
///
/// @details
/// The body is an array body (`isArrayBody`); each universal implication
/// among its leaves that is no long typing (whose conclusion is no word
/// typing) is a clause, and each clause's chain of implications ends in a
/// function value `(in2[x,v,W])`: the element x of the word W is v. A cell
/// clause ends in an application of a module of bits instead.
///
/// @param root A parsed definition body.
/// @return True for an array body whose every clause ends in a function value.
/// @see isArrayBody, HardwareCompiler::compileWiring.
bool isWiringBody(const ce::TreeNode1& root);

/// @brief Whether an array body is a guarded array: a non-wiring array body
///        whose clauses carry index or divisibility guards or unfold cell
///        helpers across one or more clauses.
///
/// @details
/// Returns true when `isArrayBody(root)` holds, `isWiringBody(root)` is false,
/// and either there are two or more non-long-typing clauses or the single
/// clause contains a guard premise (`strictOrder`, `preorder`, `lowerInClass`).
/// Plain single-clause arrays (`rippleCarry`, `notWord`, `sumWord`,
/// `generateWord`, `propagateWord`) return false.
///
/// @param root A parsed definition body.
/// @return True for a guarded array body.
/// @see isArrayBody, isWiringBody, HardwareCompiler::compileGuardedArray.
bool isGuardedArrayBody(const ce::TreeNode1& root);

/// @brief The definition of an MPL the hardware compiler reads by its name,
///        as it reads it.
///
/// @details
/// The word typing `sequence`, the orders `strictOrder` and `preorder`, and
/// the residue-class guard `lowerInClass` are recognized in a body by name;
/// their meaning is the definition of `files/definitions` (parameters and body
/// without whitespace, as `readMplDefinition` reads a body). The reverse
/// compiler holds the same set (`NAMED_DEFINITIONS`).
///
/// @param name `sequence`, `strictOrder`, `preorder` or `lowerInClass`.
/// @return The parameters and the body.
/// @invariant Any other name asserts.
/// @see HardwareCompiler::checkNamedDefinition.
std::pair<std::vector<std::string>, std::string> namedDefinition(const std::string& name);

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
    /// (`readMplDefinition`) and the body parsed with `ce::parseExpr`. An
    /// array body (`isArrayBody`) is compiled by `compileWiring` when its
    /// clauses write word elements (`isWiringBody`), by `compileGuardedArray`
    /// when it carries guarded clauses (`isGuardedArrayBody`), or otherwise by
    /// `compileArray`. A structure-shaped body that applies a module of words
    /// (`appliesWordModule`) is checked by `noCircuitApplications` and compiled
    /// by `compileArrayStructure` then `checkConnectivity`. Any other body
    /// that applies an atomic MPL other than the equality
    /// (`statementApplications`) is refused as a specification before its
    /// ports are read. Otherwise ports come from `portsOf` (at least one
    /// output is required), and the body is compiled as a truth table
    /// (`compileTruthTable`) or a bit-level structure (`compileStructure`,
    /// then `checkConnectivity`). The finished module is appended to the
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
    /// - long typings `(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))`, or the same
    ///   as an existence `!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))`: W
    ///   reaches one index further, 0..n+1, s the successor function (both
    ///   forms state one word, the successor being a function);
    /// - exactly one cell clause, a chain of implications whose premises are
    ///   function values: `(in2[i,a,W])` reads the word W at the cell's index
    ///   i (the first premise names the index), `(in2[i,j,s])` names the next
    ///   index j, `(in2[j,y,W])` reads W there; its conclusion applies one
    ///   module of bits to these values, to `i0` / `i1` and to one-bit
    ///   parameters every cell reads (a multiplexer's select).
    /// The cell module is compiled first. A word the cell's outputs never
    /// drive is an input word; a word driven at the cell's index over its
    /// whole range 0..n is an output word; a word of range 0..n+1 driven at
    /// the next index is split into the input bit `<W>_0` and the output word
    /// of the indices 1..n+1. A one-bit parameter the cell reads is an input
    /// port every cell receives. Every other pattern (two driving outputs, an
    /// element outside the range, an element no cell drives, a cell reading
    /// the element it drives, an unconnected word, a shared bit on an output
    /// of the cell) is an unsupported construction. A parameter must be a
    /// word, a bit the cell reads, the top index, a constant or one of the
    /// names the typings and the clause use for the number set, the addition
    /// and the successor function.
    ///
    /// @param definition The definition (its parameters).
    /// @param root       The parsed body (`isArrayBody`).
    /// @param module     Receives the ports, the words, the top index, the
    ///                   index variable and the cell.
    /// @invariant The folder's interface entry names exactly the definition's
    ///            parameters (I-353, asserted).
    /// @see isArrayBody, emitArrayBody.
    void compileArray(const MplDefinition& definition, const ce::TreeNode1& root, HardwareModule& module);

    /// @brief Read the word typings and the clauses of a body of words.
    ///
    /// @details
    /// The body is a conjunction whose leaves are word typings
    /// `(sequence[N,+,i0,n,W])`, long typings in either form (the for-all
    /// `(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))` or the existence
    /// `!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))`) and universal
    /// implications, the clauses. All typings name one number set, one
    /// addition, one top index and one successor function and start at
    /// `i0`; no word is typed twice; at least one word ends at the top
    /// index. Any other leaf, and every violation, is an unsupported
    /// construction quoting the element. The folder's `sequence` must be the
    /// one the compiler reads (`checkNamedDefinition`).
    ///
    /// @param definition The definition (its parameters).
    /// @param root       The parsed body (`isArrayBody`).
    /// @return The words with their ranges, the names of the number structure and the top index, and the clauses.
    /// @see compileArray, compileWiring.
    WordTypings readWordTypings(const MplDefinition& definition, const ce::TreeNode1& root);

    /// @brief Compile a wiring array: clauses that assign word elements under
    ///        index conditions, with no cell.
    ///
    /// @details
    /// The words come from `readWordTypings`; every word is typed over
    /// 0..n. Each clause is a chain of implications; its first bound index
    /// variable is the loop index. A premise is a read `(in2[i,a,W])` of a
    /// word at the loop index, a step `(in3[x,k,y,+])` that defines one index
    /// from the other with the shift amount k (y = x + k, or x = y - k, which
    /// exists when k <= y), or an order condition `(strictOrder[N,+,a,b])`
    /// (a < b) or `(preorder[N,+,a,b])` (a <= b) between indices and the
    /// parameters n and k; the conclusion `(in2[x,v,W])` writes the element x
    /// of W: the value read, or a constant `i0` / `i1`. An index is the loop
    /// index plus at most one shift amount either way. Words read are inputs,
    /// words written outputs. The clauses are then evaluated for every top
    /// index 0..kWiringCheckTopIndex and shift amount 0..n + 2 (and loop indices beyond n): a clause
    /// must not hold beyond the loop's range 0..n, must write inside its
    /// word, and every element of an output word must be written by exactly
    /// one clause. Every violation is an unsupported construction naming the
    /// element.
    ///
    /// @param definition The definition (its parameters).
    /// @param root       The parsed body (`isWiringBody`).
    /// @param module     Receives the ports, the words, the clauses, the parameters and their roles.
    /// @invariant The folder's interface entry names exactly the definition's parameters (I-353, asserted).
    /// @see isWiringBody, emitWiringBody.
    void compileWiring(const MplDefinition& definition, const ce::TreeNode1& root, HardwareModule& module);

    /// @brief Compile a guarded array: guarded generate clauses over typed
    ///        words instantiating bit-level cells or direct assignments.
    ///
    /// @details
    /// Reads typed `0..n` words via `readWordTypings`. Each universal clause
    /// walks its premises (`in2` word bindings, `in` index typing,
    /// `strictOrder`/`preorder` over `+`, `preorder` over `*` for divisibility,
    /// and `lowerInClass`) and either resolves a direct word-element equality
    /// (`assign H[i] = G[i];`) or structurally unfolds a cell-helper definition
    /// (`loCell`, `loAndCell`, `hiCell`, `finCell`) into bit-level module
    /// instances over `W[i]` and `W[i - k]`. Evaluates every clause over
    /// `0..kWiringCheckTopIndex` to verify in-bounds reads and single-driver
    /// discipline (complete exact cover without a modulus parameter; disjoint
    /// at-most-one cover over `1 <= k < e` when a modulus parameter is present).
    ///
    /// @param definition The definition (its parameters).
    /// @param root       The parsed body (`isGuardedArrayBody`).
    /// @param module     Receives ports, words, guarded clauses, parameters and roles.
    /// @invariant The folder's interface entry names exactly the definition's
    ///            parameters (I-353, asserted).
    /// @see isGuardedArrayBody, emitGuardedArrayBody.
    void compileGuardedArray(const MplDefinition& definition, const ce::TreeNode1& root, HardwareModule& module);

    /// @brief Whether an MPL of the folder is a valid single-index cell helper
    ///        used inside a guarded array clause.
    ///
    /// @details
    /// Checks purely by body structure: a non-atomic MPL whose body is an
    /// existential chain binding at most one shifted index via `(in3[l,k,i,+])`
    /// and zero or more word reads via `(in2[idx,v,W])`, closing in one or more
    /// bit-level circuit applications (optionally alongside a divisibility
    /// guard `(preorder[N,*,e,l])`). Standalone compilation still refuses cell
    /// helpers as specifications because they contain `in2`/`in3` outside an
    /// array body.
    ///
    /// @param mpl An MPL of the folder.
    /// @return True when `mpl` has the cell-helper shape.
    /// @invariant The MPL has its interfaces.json entry (asserted).
    /// @see noCircuitApplications, compileGuardedArray.
    bool isCellHelperMpl(const std::string& mpl);

    /// @brief Whether a body of the structure shape applies a module of
    ///        words: then it is a structure of arrays.
    ///
    /// @details
    /// Looks at every positive application in the body (atoms, depth first).
    /// An application of a non-atomic MPL of the folder whose own body is an
    /// array (`isArrayBody`), or a structure that itself applies a module of
    /// words, is a module of words. The callees' bodies are read and parsed,
    /// not compiled, so the decision raises no error of a callee; each answer
    /// is kept for the compiler's lifetime, and a definition already on the
    /// walk counts as no module of words (a cycle is reported later by
    /// `instantiate`).
    ///
    /// @param root A parsed definition body of the structure shape.
    /// @return True when one of its applications is a module of words.
    /// @see compileDefinition, compileArrayStructure.
    bool appliesWordModule(const ce::TreeNode1& root);

    /// @brief The applications in a body that state no circuit, in MPL order.
    ///
    /// @details
    /// What no circuit computes: an atomic MPL other than the equality `=`,
    /// except the statement `(in2[i0,K,W])` (K the constant `i0` or `i1`)
    /// that ties element 0 of a word; and a non-atomic MPL that states no
    /// circuit itself (`isStatementMpl`). In an array body only the parts a
    /// circuit has are looked at: a top-level atom that is no word typing,
    /// and the conclusion of a clause (an atomic MPL other than `in2`, or an
    /// MPL that states no circuit); the clauses' premises, which read words
    /// and state indices, are a circuit's own.
    ///
    /// @param root A parsed body.
    /// @return The applications' texts; empty when the body states only circuits.
    /// @see isStatementMpl, compileDefinition.
    std::vector<std::string> noCircuitApplications(const ce::TreeNode1& root);

    /// @brief Whether an MPL of the folder states no circuit: a statement
    ///        about numbers or circuits, not a module.
    ///
    /// @details
    /// An atomic MPL other than `=` states no circuit; a non-atomic one does
    /// when its body has an application that states none
    /// (`noCircuitApplications`). Read from the bodies, not compiled; each
    /// answer is kept, and a definition met again while it is being read
    /// counts as a circuit (a cycle of definitions is refused where it is
    /// compiled).
    ///
    /// @param mpl An MPL of the folder.
    /// @return True for a statement.
    /// @invariant The MPL has its interfaces.json entry (asserted).
    bool isStatementMpl(const std::string& mpl);

    /// @brief Refuse a folder that defines an MPL the compiler reads by name
    ///        otherwise than the compiler reads it.
    ///
    /// @details
    /// The folder's definition of `name` (`readMplDefinition`: parameters and
    /// body without whitespace) must be `namedDefinition(name)`. Checked once
    /// per name and compile.
    ///
    /// @param name `sequence`, `strictOrder`, `preorder` or `lowerInClass`.
    /// @param user The definition being compiled, which applies it (named in the error line).
    /// @throws HardwareCompileError naming the MPL when the folder lacks it or defines it otherwise.
    void checkNamedDefinition(const std::string& name, const std::string& user);

    /// @brief The witnesses and the applications of a body of the structure
    ///        shape, in MPL order.
    ///
    /// @details
    /// Walks the existence chain: at each implication node the binder adds
    /// at most one witness (checked: not `i0` / `i1`, not a parameter, not
    /// bound before, a legal non-keyword name), the premise adds its
    /// applications, and the conclusion either continues the chain (`>`),
    /// closes it with a negated conjunction or a negated application, or is
    /// an unsupported construction. A root that is a conjunction tree or one
    /// application has no witnesses. Each application is paired with the
    /// number of witnesses bound above it. A structure of bits and a
    /// structure of arrays share this walk.
    ///
    /// @param definition   The definition (its parameters).
    /// @param root         The parsed body.
    /// @param witnesses    Receives the witnesses in MPL order.
    /// @param applications Receives each application's text and the count of witnesses bound above it.
    /// @see compileStructure, compileArrayStructure.
    void collectStructure(const MplDefinition& definition, const ce::TreeNode1& root, std::vector<std::string>& witnesses,
                          std::vector<std::pair<std::string, std::size_t>>& applications) const;

    /// @brief Compile a structure of arrays: a structure whose applications
    ///        are modules of words and whose witnesses are words.
    ///
    /// @details
    /// The body has the structure shape (`collectStructure`). Each
    /// application of a non-atomic MPL becomes an instance of a module of
    /// words (an array or another structure of arrays, compiled first); a
    /// module of bits is refused. Each argument plays the role its callee's
    /// slot has (`HardwareModule::parameterRoles`): a constant slot takes the
    /// same constant, the number set, the addition and the successor function
    /// one name each across the body, the top index one parameter of the
    /// definition, which becomes the module's parameter and is passed on to
    /// every instance (`#(.n(n))`), likewise the shift amount; a word slot
    /// takes a word parameter or a witness bound above, a bit slot a bit
    /// parameter. Every other atomic application must be a statement
    /// `(in2[i0,K,W])`, K a constant parameter `i0` / `i1`: element 0 of the
    /// word W, which an instance splits, is the constant, and W has no input
    /// bit `W_0` at the ports. A word takes its range from the callee words
    /// it meets; a word driven by an instance is an output, every other word
    /// parameter an input; a witness is an inner word. The nets are then
    /// checked as a structure's (`checkConnectivity`). Every violation is an
    /// unsupported construction naming the element.
    ///
    /// @param definition The definition (its parameters).
    /// @param root       The parsed body of the structure shape.
    /// @param module     Receives the ports, the words, the instances, the facts, the parameters and their roles.
    /// @invariant The folder's interface entry names exactly the definition's parameters (I-353, asserted).
    /// @see appliesWordModule, emitModule.
    void compileArrayStructure(const MplDefinition& definition, const ce::TreeNode1& root, HardwareModule& module);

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
    std::map<std::string, bool> wordModules_;
    std::map<std::string, bool> statementMpls_;
    std::map<std::string, bool> cellHelperMpls_;
    std::set<std::string> namedChecked_;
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
/// 0..<n>, the words are the MPL sequences`, or `// <Def>.mpl: structure of
/// arrays; inner words are the MPL witnesses, instances the MPL applications
/// in order`.
///
/// @param module The module.
/// @return The line, ending in a line break.
/// @see emitModule.
std::string emitModuleComment(const HardwareModule& module);

/// @brief The module header: `module <name> (`, one port per line, `);`.
///
/// @details An array's and a structure of arrays' header has its top index
/// first, and the shift amount after it when the module has one:
/// `module <name> #(`, `    parameter int <n> = 0,`, `    parameter int <k> = 0`, `) (`.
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

/// @brief The declaration of one wire: `    logic <wire>;`, or of an inner
///        word: `    logic [n:0] <word>;`.
///
/// @param wire  The wire (an MPL witness).
/// @param range The word's index range as SystemVerilog writes it; empty for one bit.
/// @return The line, ending in a line break.
/// @see emitModule.
std::string emitWireDeclaration(const std::string& wire, const std::string& range = std::string());

/// @brief One instance line with named connections:
///        `    xorGate xorGate_1 (.a(a), .b(b), .c(t));`.
///
/// @details A constant connection is written `1'b0` / `1'b1`. An instance
/// with parameters passes them on by name before its own name:
/// `    notWord #(.n(n)) notWord_1 (.A(B), .B(E));`.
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
/// whole word of a split word), to a one-bit parameter every cell shares or
/// to `1'b0` / `1'b1`, and `end`.
///
/// @param module An array module.
/// @return The body lines.
/// @see emitModule, HardwareCompiler::compileArray.
std::string emitArrayBody(const HardwareModule& module);

/// @brief The body of a wiring array: one generate loop per clause.
///
/// @details
/// Clause c is `for (genvar i = 0; i <= n; i++) begin : gen_<W>_<c>`, then,
/// when it has conditions, `if (<conditions joined by &&>) begin`, the line
/// `assign W[<index>] = <V[<index>] or 1'b0 / 1'b1>;` and the closing `end`
/// lines. An index is `i`, `i + k` or `i - k`; a condition `a < b` or
/// `a <= b`; the condition that `j - k` exists is `k <= j`.
///
/// @param module A wiring module.
/// @return The body lines.
/// @see emitModule, HardwareCompiler::compileWiring.
std::string emitWiringBody(const HardwareModule& module);

/// @brief The generate loops of a guarded array: one loop per clause, each
///        with its guard `if` and either direct `assign` or bit-level cell
///        instances.
///
/// @details
/// Emits `for (genvar <i> = 0; <i> <= <n>; <i>++) begin : <label>`, opens
/// `if (<conditions joined by &&>) begin` when the clause carries guards
/// (`i < k`, `k <= i`, `(i % e) == 0`, `(k <= i) && (((i - k) % e) == 0)`),
/// and writes either `assign <target>[<i>] = <source or constant>;` or one
/// named-port instance line per `GuardedCellCall` inside the clause.
///
/// @param module A guarded array module (`ModuleKind::GuardedArray`).
/// @return The body lines.
/// @see emitModule, HardwareCompiler::compileGuardedArray.
std::string emitGuardedArrayBody(const HardwareModule& module);

/// @brief One complete module: comment, header, body, `endmodule`.
///
/// @details
/// A truth table's body is `emitTruthTableBody`; a structure's body is one
/// `emitWireDeclaration` per wire, a blank line when there are wires, and one
/// `emitInstance` per instance; an array's body is `emitArrayBody`; a
/// structure of arrays' body is one `emitWireDeclaration` with its range per
/// inner word, a blank line when there are inner words, and one
/// `emitInstance` per instance.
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
