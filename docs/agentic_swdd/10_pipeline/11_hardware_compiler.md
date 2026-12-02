<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Hardware compiler — MPL to SystemVerilog `[DRAFT]`

> **Command:** `gl_quick.exe --compile-hardware <MPL folder> <Name> <output folder>`.
> **Input:** `<folder>/<Name>.mpl`, every definition it applies (same folder, recursively), `<folder>/interfaces.json`.
> **Output:** `<output>/<Name>.sv` (restricted SystemVerilog) and `<output>/<Name>.hw.json` (format `gl-hardware-1`).
> **Code:** [`hardware/hardware_compiler.hpp`](../../../GL_Quick_VS/GL_Quick/src/hardware/hardware_compiler.hpp), [`hardware/hardware_compiler.cpp`](../../../GL_Quick_VS/GL_Quick/src/hardware/hardware_compiler.cpp); entry in [`main.cpp`](../../../GL_Quick_VS/GL_Quick/src/main.cpp) (`--compile-hardware`).

## Purpose

The hardware compiler turns an MPL definition into hardware. It is the compile step of the HWD route ([`strategy/math_exploration/HWD/hwd_ladder.md`](../../../strategy/math_exploration/HWD/hwd_ladder.md), Part C): a component is described in MPL, GL proves properties of the same definitions, and the compiled SystemVerilog is checked by external hardware tools against the proved theorems. The compiler is not a stage of a pipeline run; the MPL editor's hardware view ([`04_configs.md`](../04_configs.md#runs-mpl-folders-and-the-run-configurator), *The hardware view*: `configurator/hardware.py`, `compile_design`) and the external checks call it on demand.

The translation stays close to the MPL, so that the MPL steers the SystemVerilog (maintainer, 2026-11-16). A definition becomes a module of the same name; its parameters become ports of the same names in the same order; an existence witness becomes a wire of the same name; an application of another definition becomes an instance `<callee>_<k>` with named connections; a truth-table row becomes one `case` item, in MPL row order. Pragmas in the MPL text may later steer the emission more closely; every element is therefore emitted by its own function ([The emission seam](#the-emission-seam)). No pragma exists yet.

The supported constructions are the ones the HWD ladder's rungs need so far: gates as truth tables (`xorGate`, `andGate`, `orGate`, rung 1.1), the full adder as a gate netlist (`fullAdder`, rung 1.2) and the ripple carry as an array of full adders over words (`rippleCarry`, rung 1.6; [D-896](../40_decisions.md#d-896)). Decisions: [D-827](../40_decisions.md#d-827), [D-828](../40_decisions.md#d-828), [D-829](../40_decisions.md#d-829), [D-830](../40_decisions.md#d-830), [D-831](../40_decisions.md#d-831), [D-832](../40_decisions.md#d-832), [D-833](../40_decisions.md#d-833).

## The command

```text
gl_quick.exe --compile-hardware <MPL folder> <Name> <output folder>
```

- Paths are absolute or relative to the working folder. `<Name>` must be an MPL of the folder (asserted).
- On success the command writes `<Name>.sv` and `<Name>.hw.json` into the output folder (created when missing), prints `[compile-hardware] <Name>: <k> modules -> <path of the .sv file>` (`1 module` for a single module) and exits with code 0.
- On an unsupported construction it prints one line `[compile-hardware] error <Definition>: <what is unsupported and where, quoting the MPL element>`, writes no file and exits with code 2. `<Definition>` is the definition holding the construction, which may be a definition the top applies.
- A broken MPL folder or a compiler bug asserts (Rule 19): a missing definition file or `interfaces.json`, a definition without its interface line ([I-353](../30_invariants.md#i-353)), an `interfaces.json` entry that does not name exactly the interface line's parameters, malformed JSON or MPL.
- The mimalloc banner stays silent for this mode (`main.cpp`, `isCompileHardware`), so the result line is the command's only output.

`gl::hardware::compileHardwareRun` is the command; `gl::hardware::compileHardware` (equal to `HardwareCompiler(folder).compile(top)`) compiles without writing.

## Inputs

**Definition files.** `readMplDefinition` reads `<folder>/<name>.mpl`: line 1 is the interface line `(<name>[<parameters>]):=` ([I-353](../30_invariants.md#i-353)), checked by `ce::isMplInterfaceLine` and split by `ce::getArgs` on its whitespace-free form; the body comes from `ce::readTreeFromFile` and is parsed with the existing parser `ce::parseExpr` (`ExpressionParser::parse`). No new MPL parser exists.

**Interfaces.** `readInterfaceTable` reads `<folder>/interfaces.json` (format `gl-interfaces-1`, [configuration reference](../04_configs.md)) and keeps, per MPL, whether it is atomic and, per slot, its name, role (`input`, `output` or empty) and unique flag. Type labels and combinable flags are not read.

**Bit constants.** A parameter named `i0` or `i1`, the anchor's names for 0 and 1 (the names the common notation already reads as 0 and 1), is the constant `1'b0` or `1'b1` and never a port. In a body, `i0` / `i1` mean the constants only when they are parameters of the definition; otherwise they are unknown names.

## Ports

`HardwareCompiler::portsOf` takes the ports from the interface table, in parameter order, leaving out `i0` and `i1`:

| Interface slot | Port |
|---|---|
| role `input` (unique flag either way) | `input logic` |
| unique flag, role `output` or none | `output logic` |
| anything else (role `output` or none without the unique flag, an unknown role) | unsupported construction naming the parameter |

A definition of the array shape takes its ports from its body instead ([Array definitions](#array-definitions)). The ladder's full adder has outputs `x`, `y` with the unique flag and no role (design choice C4 of the ladder), so they are output ports. A port name must be a SystemVerilog simple identifier (`[A-Za-z_][A-Za-z0-9_$]*`) and not a keyword; the direction is decided first, so an operator slot such as `+` is reported as "no port" rather than as a bad name. Every module needs at least one output port. Port types are not checked: a port of a truth table or a structure is one bit.

**A specification is no circuit.** Before the ports are read, a body that is no array and applies an atomic MPL other than the equality — membership `in`, a function value `in2`, arithmetic `in3` — is refused as a specification, a statement about circuits (`HardwareCompiler::statementApplications`, the applications in MPL order; `compileDefinition` names the first). The ladder's `adderEq` and `adderSpec` are such definitions; their first parameters (`+`, `N`) have no port role, so a check of the ports first would call one parameter "no port" where the definition as a whole is no circuit. The equality stays the truth table's own atomic MPL: a structure that applies `(=[a,b])` keeps its own message. The decision reads the body's shape, never the definition's name. The MPL editor reads the same words from the compiler's line: its top-bar status after Compile to hardware says that the MPL is a specification, or that it uses one (`static/hardware.js`, `hwCompileStatus`), and the Check card says that there is no circuit to check (`configurator/hardware.py`, `check_view`, `SPECIFICATION`); any other refusal points to the compiler's line.

## Truth-table definitions

**Shape.** The body is a disjunction in MPL's encoding: a negated conjunction tree whose leaves are negated rows, `!(&!(R1)(&!(R2)...))`, with any binary nesting. A row is a negated conjunction tree of equalities, or one negated equality. Each equality is `(=[p,K])` or `(=[K,p])`, with p a port and K a constant parameter `i0` / `i1`; every port appears exactly once per row (`HardwareCompiler::compileTruthTable`).

**Totality.** The rows' input parts must be pairwise distinct and cover all 2^n input combinations, so the table is a total function of its inputs. A duplicate names both rows; a gap names the smallest missing input pattern (`no row gives the inputs a=1, b=1`). At least one input port is required.

**Emission.**

```text
// xorGate.mpl: truth table, one case item per MPL row
module xorGate (
    input  logic a,
    input  logic b,
    output logic c
);
    always_comb
        case ({a, b})
            2'b00: c = 1'b0;
            2'b01: c = 1'b1;
            2'b10: c = 1'b1;
            2'b11: c = 1'b0;
        endcase
endmodule
```

The selector is the concatenation of the inputs in port order, the first input the most significant bit; the items follow MPL row order. With several outputs an item groups its assignments: `2'b01: begin s = 1'b1; k = 1'b0; end`.

**No latch.** The `case` has no `default`: its items cover every value of the selector and every item assigns every output. Yosys 0.71 confirms it (`prep` reports `No latch inferred` for every gate and `stat` lists no `$dlatch`, 2026-11-16), so the emission stays as the MPL states it.

## Structural definitions

**Shape** (`HardwareCompiler::compileStructure`). The body is

- a conjunction tree of applications (one application alone is the one-leaf tree), or
- an existence chain `!(>[w](A)REST)`, where REST is another `(>[w2](A2)REST2)`, an empty-binder `(>[](A2)REST2)`, or the closing negation `!(C)` of a conjunction tree of applications (one negated application alone is the one-leaf closing). The premises A are conjunction trees of positive applications. This is exactly the form of `fullAdder` (ladder B.3), which unfolds to `∃t,u,v: xor(a,b,t) ∧ and(a,b,u) ∧ and(t,c,v) ∧ xor(t,c,x) ∧ or(u,v,y)`.

Any other root (a universal implication `(>[x]...)` alone, a negated application, a negated existence inside the chain, a chain that continues with a positive atom) is an unsupported construction. A conjunction that holds a universal implication is an array ([Array definitions](#array-definitions)).

**Wires.** Each binder binds at most one witness; each witness becomes a `logic` wire of the same name, in MPL order. A witness may not be `i0` / `i1`, a parameter, a witness bound before, or a non-identifier or keyword.

**Instances** (`HardwareCompiler::instantiate`). Each application becomes an instance `<callee>_<k>`, k counting the callee's applications from 1 in MPL order. The callee must be a non-atomic MPL of the folder; it is compiled first (`compileDefinition`, once per definition, dependencies first), and a definition that reaches itself again is a cycle of definitions, named along the chain (`ping -> pong -> ping`). The argument count must equal the callee's parameter count. Connections are named, in the callee's port order:

- a callee constant slot `i0` / `i1` must receive the same constant and stays unconnected (`(xorGate[i1,i0,...])` is refused);
- a callee port receives a port of the caller, a witness bound above the application, or a constant `i0` / `i1` of the caller, which becomes the literal `1'b0` / `1'b1` and may reach an input port only.

**Checks** (`HardwareCompiler::checkConnectivity`, in this order): no instance output drives an input port of the module; every output port, then every wire, is driven by exactly one instance output; every wire is read by an instance input; the instances form no combinational cycle (a depth-first walk over instances in MPL order, an edge from a net's driver to each of its readers; the error names the cycle, `andGate_1 -> orGate_1 -> andGate_1`). An instance name equal to a port or wire name is refused.

**Emission.**

```text
// fullAdder.mpl: structure; wires are the MPL witnesses, instances the MPL applications in order
module fullAdder (
    input  logic a,
    input  logic b,
    input  logic c,
    output logic x,
    output logic y
);
    logic t;
    logic u;
    logic v;

    xorGate xorGate_1 (.a(a), .b(b), .c(t));
    andGate andGate_1 (.a(a), .b(b), .c(u));
    andGate andGate_2 (.a(t), .b(c), .c(v));
    xorGate xorGate_2 (.a(t), .b(c), .c(x));
    orGate orGate_1 (.a(u), .b(v), .c(y));
endmodule
```

## Array definitions

**Shape** (`isArrayBody`, `HardwareCompiler::compileArray`). The body is a conjunction tree with a universal implication among its leaves: word typings and exactly one cell clause. This is the form of `rippleCarry` (ladder rung 1.6): "for every index i, `fullAdder(A(i), B(i), C(i), S(i), C(i+1))`". The width is not fixed: the top index `n` stays a parameter of the module, and nothing is expanded bit by bit ([D-896](../40_decisions.md#d-896)).

- **Word typing.** `(sequence[N,+,i0,n,W])` types the word `W` over the indices 0..n; `(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))` types it over 0..n+1, m the index after n. The typing is recognized by the MPL name `sequence` (`kWordTyping`); the function value by the atomic `in2` (`kFunctionValue`). All typings name the same number set, addition, successor function and top index, and start at `i0`.
- **Cell clause.** A chain of universal implications. Each premise is `(in2[i,v,W])`, the element of the word W at the cell's index i with the new bound variable v, or `(in2[i,j,s])`, the next index j; after it `(in2[j,v,W])` reads a word at the next index. The conclusion is one positive application of a module of bits (a truth table or a structure, never an atomic MPL or another array), its arguments the bound element variables and the constants.
- **Parameters.** Every parameter is the number set, the addition, the successor function, a bit constant, the top index or a typed word; any other parameter is refused by name. The interface roles are not read for an array.

**Words and directions.** A word the cell's output drives is an output, every other word an input. A word is driven at one offset by one output of the cell, and the cell does not read the element it drives. A word of the indices 0..n is read or driven at the cell's index only. A word of the indices 0..n+1 that the cell drives at the next index is **split**: its element 0 is the input bit `<W>_0`, its elements 1..n+1 the output word `<W>[n+1:1]`; inside the module `<W>_word[n+1:0]` joins both. The ripple carry's carry word is such a word: carry in, the inner carries and carry out are its elements, all visible at the ports as the MPL states them.

**Emission** (`emitArrayBody`).

```text
// rippleCarry.mpl: array; one fullAdder per index 0..n, the words are the MPL sequences
module rippleCarry #(
    parameter int n = 0
) (
    input  logic [n:0] A,
    input  logic [n:0] B,
    input  logic C_0,
    output logic [n+1:1] C,
    output logic [n:0] S
);
    logic [n+1:0] C_word;
    assign C_word[0] = C_0;
    assign C = C_word[n+1:1];

    for (genvar i = 0; i <= n; i++) begin : gen_fullAdder
        fullAdder fullAdder_1 (.a(A[i]), .b(B[i]), .c(C_word[i]), .x(S[i]), .y(C_word[i + 1]));
    end
endmodule
```

The parameter is the MPL's top index under its own name, the loop variable the cell clause's index variable, the ports the word parameters in parameter order. A structure does not instantiate an array (`applies the array X; a structure instantiates modules of bits only`): an array is a top module for now.

## Output files

**`<Name>.sv`** (`emitSystemVerilog`): one header line `// Generated by gl_quick.exe --compile-hardware from the MPL folder <folder>` (the folder as named, forward slashes), then every module after a blank line, each module once, every module after the modules it instantiates (the top last). This order is a contract with the external check, the reverse compiler's round trip and the fixtures; the MPL editor's listing shows the top first without changing the file (`hwSvListing`, [`04_configs.md`](../04_configs.md#runs-mpl-folders-and-the-run-configurator), *The hardware view*). Each module starts with its comment line, `// <Def>.mpl: truth table, one case item per MPL row`, `// <Def>.mpl: structure; wires are the MPL witnesses, instances the MPL applications in order` or `// <Def>.mpl: array; one <cell> per index 0..<n>, the words are the MPL sequences`. For the ladder's full adder the modules are `xorGate`, `andGate`, `orGate`, `fullAdder`.

**`<Name>.hw.json`** (`emitHardwareJson`), format `gl-hardware-1`, keys in this order, indented by two spaces:

```text
{"format": "gl-hardware-1", "mpl_folder": <folder>, "top": <Name>,
 "modules": [                                           (emission order)
   {"name", "kind": "truth_table", "ports": [{"name", "direction"}],
    "rows": [{"inputs": {port: 0|1}, "outputs": {port: 0|1}, "mpl": <row text>}]},
   {"name", "kind": "structural", "ports": [...], "wires": [<witness>],
    "instances": [{"name", "module", "connections": {callee port: <port or wire name> | 0 | 1},
                   "mpl": <application text>}]},
   {"name", "kind": "array", "parameter": <top index>,
    "ports": [{"name", "direction", "range": "[n:0]" | "[n+1:1]"}], (no range: the input bit of a split word)
    "index": <the cell clause's index variable>,
    "words": [{"name", "high": 0 | 1, "direction", "split": true | false}],
    "cell": {"module", "connections": {callee port: {"word", "offset": 0 | 1} | 0 | 1},
             "mpl": <application text>}}]}
```

`high` is 0 for a word of the indices 0..n and 1 for one of 0..n+1. The format id stays `gl-hardware-1`: an array adds keys, it changes none.

A connection's value is the connected port or wire name as a string, or the constant as the number 0 or 1; the callee's constant slots are absent. `mpl` is the element as the MPL states it without whitespace (`!(&(=[a,i0])(&(=[b,i0])(=[c,i0])))`, `(xorGate[i0,i1,a,b,t])`); a closing negated application is given in its positive form.

## Errors and asserts

An unsupported construction is a defined result, not a crash ([D-831](../40_decisions.md#d-831)). The checks throw one exception type, `HardwareCompileError` (definition, message), where the problem is found; `HardwareCompiler::compile` alone catches it and returns it as the result; no other exception is caught. The compilation stops at the first unsupported construction. Messages quote the MPL element:

| Situation | Message (after `<Definition>: `) |
|---|---|
| specification | `adderEq is a specification, a statement about circuits, not a circuit: its body applies the atomic MPL in3 in (in3[a,b,t,+]), and a circuit applies MPLs of bits only; nothing is compiled to hardware` |
| port role | `the parameter c is no port: role output, unique false; an input port has role input, an output port the unique flag with role output or none` |
| keyword or bad name | `the module name xor is a SystemVerilog keyword`, `the port name wire is...`, `the wire name reg is...`, `... is not a SystemVerilog identifier` |
| no output | `sink has no output port; a module needs a parameter with the unique flag` |
| table gap | `no row gives the inputs a=1, b=1; a truth table gives every input combination one row` |
| table duplicate | `the rows <row> and <row> have the same inputs a=1, b=0` |
| row content | `the row <row> gives no value to c`, `... gives a two values`, `... holds (=[a,b]), which is not an equality of a parameter with i0 or i1`, `... holds (=[z,i0]), but z is not a port of xorGate` |
| body shape | `the body <body> is neither a truth table (...) nor a structure (...)`, `the existence chain continues with <element>, which is neither an implication (>[w](A)...) nor the closing negation!(...) of applications`, `<element> is not a positive application of an MPL`, `the binder!>[t,u] binds 2 witnesses;...` |
| witness | `the witness a is also a parameter`, `... is bound twice`, `... has the name of a bit constant` |
| application | `the application (=[a,b]) applies the atomic MPL =, which has no hardware form`, `... applies foo, which is not an MPL of the folder`, `... has 4 arguments; xorGate has 5 parameters`, `... closes a cycle of definitions ping -> pong -> ping` |
| connection | `the application (xorGate[i1,i0,a,b,t]) gives the constant slot i0 of xorGate the argument i1; a constant slot receives the same constant`, `the argument u of <application> is neither a port, a constant i0 or i1, nor a witness bound above it`, `the application <application> connects the constant i1 to the output c of xorGate` |
| nets | `the input a is driven by xorGate_1 (xorGate[i0,i1,a,b,a])`, `the output c is driven by xorGate_1 and andGate_1`, `the output d is driven by no instance`, `the wire t is never read`, `the instances form a combinational cycle andGate_1 -> orGate_1 -> andGate_1` |
| top | `in3 is an atomic MPL, which has no hardware form` |
| array: elements | `<element> is neither a word typing (sequence[N,+,i0,n,W]) nor the cell clause`, `the array has two cell clauses; the second is <clause>`, `the array types no word;...`, `no word of the array ends at the top index;...`, `the word A is typed twice`, `the typing <typing> types Z, which is no parameter` |
| array: one structure | `<element> names M as the number set; an earlier element names N` (also for the addition, the successor function and the top index) |
| array: cell clause | `the cell clause binds a twice`, `the premise <premise> gives no new bound variable its value`, `the premise <premise> reads the word at k...`, `the cell clause ends with <element>...` |
| array: cell | `the cell <application> applies the atomic MPL in3...`, `the cell <application> is itself an array; a cell is a module of bits`, `the cell <application> connects the constant i1 to the output c of andGate`, `the argument u of the cell <application>...` |
| array: words | `the word B is not connected to the cell`, `the word S is driven by two outputs of the cell`, `the cell reads the element of C that it drives`, `the element of C after n is driven by no cell`, `the parameter k...` (a parameter that is no word and no part of the number structure) |
| array as a part | `the application <application> applies the array rippleCarry; a structure instantiates modules of bits only` |

## The emission seam

Each element is emitted by its own function, so that a later pragma layer can steer one element without touching the others: `emitPortDeclaration`, `emitModuleComment`, `emitModuleOpening`, `emitCaseItem`, `emitTruthTableBody`, `emitWireDeclaration`, `emitInstance`, `emitArrayBody`, `emitModule`, `emitSystemVerilog`, and `emitHardwareJson` for the circuit description. The compiled form between the MPL and the text is explicit (`HardwareDesign` → `HardwareModule` → `HardwarePort`, `TruthTableRow`, `HardwareInstance`, `HardwareConnection`, and for an array `HardwareWord`, `ArrayConnection`), the "explicit circuit representation" of the ladder's Part C.5.

## Memory: a cold builder

The compiler runs once per command, outside the prover: no logic block, arena or pool is touched, and it is not in the `standardProcessing` tree or `performElem1/2/3`. Like the definition compiler, the configuration loader and the conjecturer, which keep their heap `ce::` functions ([D-193](../40_decisions.md#d-193)), it uses `std` containers and the heap parser `ce::parseExpr` / `TreeNode1` (freed by `ce::deleteTree`). The statification bar (Rule 28, [D-192](../40_decisions.md#d-192)) concerns the prover's per-burst paths and is not affected ([D-833](../40_decisions.md#d-833)).

## Tests

[`tests/test_hardware_compiler.cpp`](../../../GL_Quick_VS/GL_Quick/src/tests/test_hardware_compiler.cpp), suite `hardware_compiler`, part of `gl_quick.exe --unit-tests`. Every test that reads files writes its own scratch MPL folder below the test tree's  (Rule 40 allows scratch folders written by tests).

- Positive: `full_adder_compiles_to_the_exact_system_verilog_and_json` (the ladder's four definitions; exact `.sv` text and JSON), `a_gate_compiles_alone_to_one_module`, `a_truth_table_with_two_outputs_groups_its_assignments`, `a_constant_argument_reaches_an_input_port_as_a_literal`, `an_empty_binder_and_a_single_closing_application_compile`.
- Negative: incomplete and duplicated rows, a row's values, port roles, keyword names, no output, swapped constant, double driver, undriven output, combinational cycle, unused wire, driven input, constant output, unbound arguments, atomic and unknown applications, wrong arity, cycle of definitions, unsupported bodies and binders, atomic top, a specification (`a_specification_is_no_circuit`; `statement_applications_are_the_atomic_ones_but_the_equality_in_mpl_order` tests the walk directly).
- Direct tests of every step and emission function, and of the command (`the_command_writes_both_files_and_prints_one_line`, `the_command_writes_no_file_for_an_unsupported_construction`).
- Arrays: `the_ripple_carry_compiles_to_an_array_module` (exact `.sv` text and JSON), `an_array_of_one_gate_has_whole_words_and_a_constant`, `an_array_body_is_a_conjunction_with_a_universal_implication`, and the refusals (`array_elements_other_than_typings_and_one_cell_clause_are_refused`, `array_cell_clauses_read_function_values_and_apply_one_module_of_bits`, `array_words_are_driven_exactly_within_their_indices`, `an_array_parameter_is_a_word_the_top_index_a_constant_or_the_number_structure`, `a_structure_does_not_instantiate_an_array`), and `emit_word_ports_array_headers_and_array_bodies`.

The external check of the emitted SystemVerilog (Yosys, netlistsvg, SymbiYosys) is recorded in the branch ledger `ledger/hwd_ladder1_compiler_ledger.md`.

## Weaknesses

### Known & tracked

- **Words only as the ports of an array.** A port of a truth table or a structure and every wire are one bit. A word exists as a port of an array, with the top index as the module's parameter; an array has one cell clause, its cell is a module of bits, and no structure instantiates an array yet. There are no registers, clocks, memories or Fold realizations; they come with the later ladders (K1, L2).
- **Port types are not checked.** The interface type label (`(1)`, `P(1)`,...) is not read; a set-typed slot with role `input` would compile as a one-bit port. The MPL editor's Compile computes types; the hardware compiler trusts the folder.
- **A truth table grows with 2^n.** Every input combination is one MPL row and one `case` item; a wide function belongs in a structure.
- **First error only.** The compilation stops at the first unsupported construction, also when a definition holds several.

### Suspected fragility

- **The parser's limits pass through.** `ce::parseExpr` does not support every textual form (a double negation `!(!(...))` parses into a meaningless leaf); such a body is reported as an unsupported construction quoting the parser's text, not the author's.
- **Flat arguments only.** Applications are split with `ce::getArgs`, which is not bracket-balanced; MPL applications have flat arguments, so this holds for every current definition.
- **Keyword list.** IEEE 1800-2017 Annex B plus `untyped`; a keyword of a later edition would pass until the list is extended.
- **Path text.** The folder in the header line and in `mpl_folder` is the path as the caller named it (UTF-8, forward slashes), so the same folder named relatively and absolutely gives two different first lines.

### Not exercised by tests

- **The `main.cpp` dispatch.** The argument count assert and the silent banner are exercised by the external smoke check, not by a unit test.
- **Broken folders.** The asserts for a missing file, a missing interface line or a disagreeing `interfaces.json` cannot run inside the unit-test process.

---

## Open questions

- Where pragmas stand in the MPL text, and which elements they steer first (sequential versus unrolled Fold, shared operations).
- Whether an instance should be able to carry a name given in the MPL instead of `<callee>_<k>`.
- Whether the compiler should check port types against the interface type labels once words exist.

---

## See also

- [`strategy/math_exploration/HWD/hwd_ladder.md`](../../../strategy/math_exploration/HWD/hwd_ladder.md) — the HWD ladder; B.2 and B.3 hold the gates and the full adder, Part C the workflow and the compiler architecture.
- [`03_mpl.md`](../03_mpl.md) and [`03b_mpl_cookbook.md`](../03b_mpl_cookbook.md) — the MPL forms the compiler reads.
- [`04_configs.md`](../04_configs.md) — MPL folders and `interfaces.json`.
- [I-353](../30_invariants.md#i-353) — every definition file starts with its own interface line.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
