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

The hardware compiler turns an MPL definition into hardware. It is the compile step of the HWD route ([`strategy/math_exploration/HWD/hwd_ladder.md`](../../../strategy/math_exploration/HWD/hwd_ladder.md), Part C): a component is described in MPL, GL proves properties of the same definitions, and the compiled SystemVerilog is checked by external hardware tools against the proved theorems and reverse-compiled back through GL's own compiler. The MPL editor's hardware view ([`04_configs.md`](../04_configs.md#runs-mpl-folders-and-the-run-configurator), *The hardware view*: `configurator/hardware.py`, `compile_design`) and the external checks call it on demand, and every full tree run (`run_modes.full_run` with `branch is None`) runs full forward compilation and reverse-compilation identity verification across every hardware circuit in the run's MPL folder (`hardware_roundtrip.verify_run_hardware`, [D-1209](../40_decisions.md#d-1209)).

The translation stays close to the MPL, so that the MPL steers the SystemVerilog (maintainer, 2026-11-16). A definition becomes a module of the same name; its parameters become ports of the same names in the same order; an existence witness becomes a wire of the same name; an application of another definition becomes an instance `<callee>_<k>` with named connections; a truth-table row becomes one `case` item, in MPL row order. Pragmas in the MPL text may later steer the emission more closely; every element is therefore emitted by its own function ([The emission seam](#the-emission-seam)). No pragma exists yet.

The supported constructions are the ones the HWD ladders' rungs need so far: gates as truth tables (`xorGate`, `andGate`, `orGate`, rung 1.1), the full adder as a gate netlist (`fullAdder`, rung 1.2) and the ripple carry as an array of full adders over words (`rippleCarry`, rung 1.6; [D-896](../40_decisions.md#d-896)); from ladder 2, the multiplexer word, an array whose cells share one select bit ([D-1116](../40_decisions.md#d-1116)), the AND chain, whose long word is typed as an existence ([D-1117](../40_decisions.md#d-1117)), the structures of arrays built from them, the incrementer, the subtractor and the equality comparator ([D-1108](../40_decisions.md#d-1108)), and the wiring arrays, the left and right shifts, with the barrel-shifter stage over the left shift ([D-1109](../40_decisions.md#d-1109)); from ladder 3, arrays with an untyped read-only input word (`sumWord`, [D-1210](../40_decisions.md#d-1210)), guarded multi-clause arrays over order and divisibility predicates (`prefixLevel`, `classLevel`, `downLevel`, [D-1211](../40_decisions.md#d-1211)), and prefix-tree structures of arrays with compile-time integer parameters, split inner witness words, untyped-input slices and live sibling wires (`ks1`..`ks6`, `ksAdder3`..`ksAdder6`, `bk1`..`bk6`, `bkAdder3`..`bkAdder6`, [D-1212](../40_decisions.md#d-1212); 48 compiled circuits in `files/definitions`). Decisions: [D-827](../40_decisions.md#d-827), [D-828](../40_decisions.md#d-828), [D-829](../40_decisions.md#d-829), [D-830](../40_decisions.md#d-830), [D-831](../40_decisions.md#d-831), [D-832](../40_decisions.md#d-832), [D-833](../40_decisions.md#d-833).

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

**A specification is no circuit.** Before the ports are read, a body that is no array and no structure of arrays ([Structures of arrays](#structures-of-arrays)) and applies an atomic MPL other than the equality — membership `in`, a function value `in2`, arithmetic `in3` — is refused as a specification, a statement about circuits (`HardwareCompiler::statementApplications`, the applications in MPL order; `compileDefinition` names the first). The ladder's `adderEq` and `adderSpec` are such definitions; their first parameters (`+`, `N`) have no port role, so a check of the ports first would call one parameter "no port" where the definition as a whole is no circuit. The equality stays the truth table's own atomic MPL: a structure that applies `(=[a,b])` keeps its own message. The decision reads the body's shape, never the definition's name. The MPL editor reads the same words from the compiler's line: its top-bar status after Compile to hardware says that the MPL is a specification, or that it uses one (`static/hardware.js`, `hwCompileStatus`), and the Check card says that there is no circuit to check (`configurator/hardware.py`, `check_view`, `SPECIFICATION`); any other refusal points to the compiler's line.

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

- **Word typing.** `(sequence[N,+,i0,n,W])` types the word `W` over the indices 0..n; `(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))` types it over 0..n+1, m the index after n, and so does the existence `!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))` (`andChain`): the successor is a function, so "for the m after n, W runs to m" and "there is an m after n to which W runs" state one word, and both compile alike (`addLongTyping` in `compileArray`). The typing is recognized by the MPL name `sequence` (`kWordTyping`); the function value by the atomic `in2` (`kFunctionValue`). All typings name the same number set, addition, successor function and top index, and start at `i0`.
- **Cell clause.** A chain of universal implications. Each premise is `(in2[i,v,W])`, the element of the word W at the cell's index i with the new bound variable v, or `(in2[i,j,s])`, the next index j; after it `(in2[j,v,W])` reads a word at the next index. The conclusion is one positive application of a module of bits (a truth table or a structure, never an atomic MPL or a module of words: an array, a wiring array or a structure of arrays is refused with `the cell <application> is itself a wiring array; a cell is a module of bits`, `moduleKindText` naming the kind), its arguments the bound element variables, the constants and one-bit parameters every cell reads. A structure of bits refuses a module of words as a part the same way (`instantiate`).
- **Parameters.** Every parameter is the number set, the addition, the successor function, a bit constant, the top index, a typed word or a bit the cell reads; any other parameter is refused by name. The interface roles are not read for an array.

**Words and directions.** A word the cell's output drives is an output, every other word an input. A word is driven at one offset by one output of the cell, and the cell does not read the element it drives. A word of the indices 0..n is read or driven at the cell's index only. A read-only input word over 0..n may omit its `(sequence[N,+,i0,n,W])` typing (`HardwareWord::typed = false`, [D-1210](../40_decisions.md#d-1210)): this is the form of ladder 3's `sumWord`, whose carry word `C` accepts an `[n+1:0]` carry vector sliced to `[n:0]` in fast adders; untyped output words and untyped next-index reads remain refused, and a parameter read at the cell's index is distinguished from the successor function `s` by whether the bound value is used as an index of a later `in2`. A word of the indices 0..n+1 that the cell drives at the next index is **split**: its element 0 is the input bit `<W>_0`, its elements 1..n+1 the output word `<W>[n+1:1]`; inside the module `<W>_word[n+1:0]` joins both. The ripple carry's carry word is such a word: carry in, the inner carries and carry out are its elements, all visible at the ports as the MPL states them.

**Shared bits.** A parameter that the cell's application receives and that is no word, no constant and no part of the number structure is a bit every cell reads: one input port of one bit, connected to the same port of every cell (`ArrayConnection::bit`, `HardwareModule::bits`). The multiplexer word's select `q` is such a bit: `(muxGate[i0,i1,q,a,b,c])` selects A or B at every index by the same q. A shared bit on an output of the cell would have n+1 drivers and is refused. The ports keep the parameters' order, shared bits among the words.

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

The parameter is the MPL's top index under its own name, the loop variable the cell clause's index variable, the ports the word parameters in parameter order. A structure of bits does not instantiate an array: a body of the structure shape that applies a module of words is a structure of arrays ([Structures of arrays](#structures-of-arrays)).

```text
// muxWord.mpl: array; one muxGate per index 0..n, the words are the MPL sequences
module muxWord #(
    parameter int n = 0
) (
    input  logic q,
    input  logic [n:0] A,
    input  logic [n:0] B,
    output logic [n:0] C
);
    for (genvar i = 0; i <= n; i++) begin : gen_muxGate
        muxGate muxGate_1 (.q(q), .a(A[i]), .b(B[i]), .c(C[i]));
    end
endmodule
```

The select `q` is the MPL's parameter under its own name and stands first, where the MPL lists it; every cell receives it. The AND chain's module has the same form as the ripple carry's: its word E over 0..n+1 is split into `E_0` and `E[n+1:1]`, whichever form of the long typing the MPL uses.

## Wiring arrays

**Shape** (`isWiringBody`, `HardwareCompiler::compileWiring`). An array body whose every clause ends in a word element written, `(in2[x,v,W])`, instead of a cell's application is a wiring array: no cell module, only wires and constants. This is the form of ladder 2's `shiftLeft` and `shiftRight`.

- **Words** (`HardwareCompiler::readWordTypings`, shared with `compileArray`): every word typed `(sequence[N,+,i0,n,W])`, over 0..n; a word that reaches past the top index is refused. Words written are outputs, words read inputs; one word both read and written is refused.
- **Clauses.** Each clause is a chain of implications. Its first index variable that a premise needs is the loop index. A premise is one of: a read `(in2[i,a,W])` of a word at the loop index; a step `(in3[x,k,y,+])` that defines one index from the other with the shift amount k (y = x + k from x; or x = y - k from y, which exists when k <= y, so that condition is the step's own); an order `(strictOrder[N,+,a,b])`, a < b, or `(preorder[N,+,a,b])`, a <= b, between indices and the parameters n and k. The order MPLs are recognized by their names, as the word typing `sequence` is; the folder's definitions of all three must be the ones the compiler reads (`namedDefinition`, the definitions of `files/definitions`; `HardwareCompiler::checkNamedDefinition` compares parameters and body as `readMplDefinition` reads them and refuses a folder that defines one otherwise, naming the MPL). Every index is the loop index plus at most one shift amount either way. The conclusion writes the element: the value read, or a constant `i0` / `i1`.
- **The shift amount** is the one parameter that is none of the words, the constants, the number set, the addition and the top index; a step and an order condition name it alike, and two names for it are refused. It is the module's second `parameter int` beside the top index.
- **Bounded check.** The clauses are evaluated at every top index 0..`kWiringCheckTopIndex` (32: the hardware view's widest drawing, `MOST_CELLS` = 32 cells or top index 31, and one beyond; a Python test asserts that the two agree) and every shift amount 0..n + 2 (0 alone without a shift amount), the loop index running past n: a clause must hold only within the loop 0..n (a clause with a constant needs a premise that bounds its index), must write inside its word, and every element of every output word must be written by exactly one clause. This is where an MPL whose conditions leave an element unwritten, write it twice or write past the word is refused, with the element and the values at which it happens (a four-clause counterexample of the review that covers every point up to n = 3, k = 5 is refused at `the element S[4] (n = 4, k = 1) is written by no clause`). It is still a bounded check: beyond n = 32 nothing is proved.

**Emission** (`emitWiringBody`): one generate loop per clause, labelled `gen_<W>_<clause number>`, its conditions in one `if`:

```text
// shiftLeft.mpl: wiring; each clause assigns word elements under its index conditions, the words are the MPL sequences
module shiftLeft #(
    parameter int n = 0,
    parameter int k = 0
) (
    input  logic [n:0] A,
    output logic [n:0] S
);
    for (genvar i = 0; i <= n; i++) begin : gen_S_1
        if (i < k && i <= n) begin
            assign S[i] = 1'b0;
        end
    end
    for (genvar i = 0; i <= n; i++) begin : gen_S_2
        if (i + k <= n) begin
            assign S[i + k] = A[i];
        end
    end
endmodule
```

The right shift's second clause, `(>[j,a](in2[j,a,A])(>[i](in3[i,k,j,+])(in2[i,a,R])))`, defines i = j - k from j, so its loop runs over j and its condition is the existence of j - k: `if (k <= j) begin assign R[j - k] = A[j]; end`. Its first clause writes the zeros where `n < i + k`.

## Guarded arrays

**Shape** (`isGuardedArrayBody`, `HardwareCompiler::compileGuardedArray`, [D-1211](../40_decisions.md#d-1211)). An array body whose clauses are universal implications over index guards that either assign word elements directly or apply single-index cell helpers (`isCellHelperMpl`: an existence reading word elements at `i` and/or `i - k` and applying bit modules) is a guarded array (`ModuleKind::GuardedArray`, `.hw.json` kind `"guarded_array"`). This is the form of ladder 3's `prefixLevel`, `classLevel` and `downLevel`.

- **Words and parameters.** Every word is typed `(sequence[N,+,i0,n,W])` over `0..n`. Parameters hold the number set `N`, addition `+`, optional multiplication `*`, bit constants `i0`/`i1`, top index `n`, optional shift amount `k` (`default 1` when stride modulus or `k`-doubling applies), optional stride modulus `e`, and the word ports.
- **Guards.** Each clause accepts `<` (`strictOrder`), `<=` (`preorder[N,+,...]`), divisibility `(preorder[N,*,e,i])` (`(i % e) == 0`), and `(lowerInClass[N,+,*,k,e,i])` (`(k <= i) && (((i - k) % e) == 0)`), plus optional `(in[i,N])` index typing. `lowerInClass` is verified by `HardwareCompiler::checkNamedDefinition` (`namedDefinition("lowerInClass")`) alongside `sequence`, `strictOrder` and `preorder`.
- **Cell-helper unfolding.** Single-index cell helpers (`loCell`, `loAndCell`, `hiCell`, `finCell`) remain refused when compiled standalone, and are structurally unfolded inside the guarded array's generate blocks into named bit-module instances without synthesizing default assignments for uncovered indices.
- **Bounded check.** Evaluates all clauses over `0..kWiringCheckTopIndex` (`32`): every active access must stay within `0..n` and every element of every output word is driven by at most one clause (and by exactly one clause when no stride modulus restricts the active residue classes; with a stride modulus, tested over all `1 <= k < e`).

**Emission** (`emitGuardedArrayBody`): one `for (genvar i = 0; i <= n; i++)` generate loop per clause with its `if (...)` guard holding either a continuous `assign` or the unfolded bit-module instances.

## Structures of arrays

**Shape** (`HardwareCompiler::appliesWordModule`, `HardwareCompiler::compileArrayStructure`, [D-1212](../40_decisions.md#d-1212)). A body of the structure shape (a conjunction tree of applications, or an existence chain, read by `collectStructure` as for a structure of bits) that applies a module of words — an array, a wiring array, a guarded array or another structure of arrays — is a structure of arrays. `appliesWordModule` decides it from the callees' bodies, read and parsed but not compiled. **A specification beside arrays.** Before any callee is compiled, `noCircuitApplications` lists the body's applications that state no circuit: an atomic MPL other than `=` (except element-0 statements, successor/doubling `localparam` steps and `(in[w,N])` integer-witness typings) and a non-atomic MPL that states none itself (`isStatementMpl`, read from its body transitively). The first one makes the definition a specification, refusing `bsStageBy`, `shifter`, `shifterR` and all ladder 3 specification definitions cleanly. This is the form of ladder 2's `incrementer`, `subtractor`, `eqComparator` and `bsStage`, and ladder 3's Kogge–Stone and Brent–Kung prefix networks and fast adders (`ks1`..`ks6`, `ksAdder3`..`ksAdder6`, `bk1`..`bk6`, `bkAdder3`..`bkAdder6`).

- **Applications and integer `localparam`s.** Every application of a non-atomic MPL is an instance of a module of words, compiled first (aside from redundant `(sequence[N,+,i0,n,W])` typings on inner witness words); a module of bits is refused. Each argument takes the role its callee's slot has (`HardwareModule::parameterRoles`: `set`, `plus`, `times`, `successor`, `constant`, `top`, `shift`, `modulus`, `computed_int`, `word`, `bit`). Compile-time integer witnesses introduce SystemVerilog `localparam int` declarations: `(in2[n,m,s])` emits `localparam int m = n + 1;`, `(in3[a,a,c,+])` emits `localparam int c = a + a;` (and `1 + 1` for `i1`), and affine callee `"computed_int"` spans (`scale * k + constant`) bind integer witnesses (`localparam int d = 2;`) or export as the caller's own `"computed_int"` parameter. Constant `i1` passes `.k(1)` onto a callee `"shift"` slot; modules whose span doubles `k` or carries a stride modulus default `k = 1`.
- **Statements and split inner witnesses.** `(in2[i0,v,W])` ties element 0 of a split word `W` to constant `i0`/`i1` or to a one-bit input port `c`. When `W` is an output port `[n+1:1]`, the instance's `<W>_0` receives `v` and the caller has no `<W>_0` port. When `W` is an inner witness word (`logic [n+1:0] W;`, such as `U` and `V` in `ksAdder3..6` and `bkAdder3..6`), the compiler emits `assign W[0] = v;` and connects `.W_0(v)` and `.W(W[n+1:1])`; a split inner witness without an explicit `(in2[i0,v,W])` statement remains refused.
- **Words, slices and sibling wires.** A word takes its range from the callee words it meets; a longer word `[n+1:0]` feeding an untyped (`!typed`) input word port connects as the slice `W[n:0]` (such as `.C(H[n:0])` into `sumWord`). A witness is an inner word `logic [n:0] W;` (or `logic [n+1:0] W;` when split), driven once; an unread inner witness wire is allowed in `ArrayStructure` only when its driving instance drives at least one other output or read net (`baseNetName` in `checkConnectivity`, covering unused sibling propagate word `Q` in `ksAdder3..6`).
- **Parameters and nets.** Top index, shift amount and stride modulus are module parameters passed by name to every instance (`#(.n(n),...)`). `checkConnectivity` checks single drivers, no driven input, live witness reads and zero combinational cycles.

**Emission.**

```text
// subtractor.mpl: structure of arrays; inner words are the MPL witnesses, instances the MPL applications in order
module subtractor #(
    parameter int n = 0
) (
    input  logic [n:0] A,
    input  logic [n:0] B,
    output logic [n+1:1] C,
    output logic [n:0] D
);
    logic [n:0] E;

    notWord #(.n(n)) notWord_1 (.A(B), .B(E));
    rippleCarry #(.n(n)) rippleCarry_1 (.A(A), .B(E), .C_0(1'b1), .C(C), .S(D));
endmodule
```

The witness E is an inner word of the range notWord's output gives it; the statement `(in2[i0,i1,C])` is the constant at the ripple carry's `C_0`, so C is an output word from index 1 on, as the array's carry word is. Without the statement the module would have the input `C_0` as well, passed to the instance.

A callee with a shift amount passes it on with the top index, and a bit a callee's cells share is a one-bit input of the structure. Ladder 2's barrel-shifter stage `!(>[S](shiftLeft[N,+,i0,n,k,A,S])!(muxWord[N,+,i0,i1,n,q,A,S,T]))`:

```text
module bsStage #(
    parameter int n = 0,
    parameter int k = 0
) (
    input  logic q,
    input  logic [n:0] A,
    output logic [n:0] T
);
    logic [n:0] S;

    shiftLeft #(.n(n), .k(k)) shiftLeft_1 (.A(A), .S(S));
    muxWord #(.n(n)) muxWord_1 (.q(q), .A(A), .B(S), .C(T));
endmodule
```

## Output files

**`<Name>.sv`** (`emitSystemVerilog`): one header line `// Generated by gl_quick.exe --compile-hardware from the MPL folder <folder>` (the folder as named, forward slashes), then every module after a blank line, each module once, every module after the modules it instantiates (the top last). This order is a contract with the external check, the reverse compiler's round trip and the fixtures; the MPL editor's listing shows the top first without changing the file (`hwSvListing`, [`04_configs.md`](../04_configs.md#runs-mpl-folders-and-the-run-configurator), *The hardware view*). Each module starts with its comment line, `// <Def>.mpl: truth table, one case item per MPL row`, `// <Def>.mpl: structure; wires are the MPL witnesses, instances the MPL applications in order`, `// <Def>.mpl: array; one <cell> per index 0..<n>, the words are the MPL sequences`, `// <Def>.mpl: wiring; each clause assigns word elements under its index conditions, the words are the MPL sequences`, `// <Def>.mpl: guarded array; each clause instantiates cells or assigns elements under its conditions, the words are the MPL sequences` or `// <Def>.mpl: structure of arrays; inner words are the MPL witnesses, instances the MPL applications in order`. For the ladder's full adder the modules are `xorGate`, `andGate`, `orGate`, `fullAdder`.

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
    "words": [{"name", "high": 0 | 1, "direction", "split": true | false, ["typed": false]}],
    "bits": [<shared bit>],                                 (only when the cells share a bit)
    "cell": {"module", "connections": {callee port: {"word", "offset": 0 | 1} | <shared bit> | 0 | 1},
             "mpl": <application text>}},
   {"name", "kind": "wiring", "parameter": <top index>, ["shift": <shift amount>, ["shift_default": <default>,]]
    "ports": [...], "words": [{"name", "high": 0, "direction", "split": false, ["typed": false]}],
    "clauses": [{"index": <loop variable>,
                 "conditions": [{"left": <term>, "relation": "<" | "<=", "right": <term>, "mpl": <premise>}],
                 "target": {"word", "shift": -1 | 0 | 1}, "value": {"word", "shift"} | 0 | 1, "mpl": <clause>}]},
                                                        (<term>: {"shift": -1 | 0 | 1}, the loop index plus shifts, or a parameter's name)
   {"name", "kind": "guarded_array", "parameter": <top index>, ["shift": <shift>, ["shift_default": <default>,]] ["modulus": <modulus>,]
    "ports": [...], "words": [{"name", "high": 0, "direction", "split": false}], ["bits": [<shared bit>],]
    "clauses": [{"index": <loop variable>, "label": <label>, "conditions": [...], "target" / "calls": [...], "mpl": <clause>}]},
   {"name", "kind": "array_structure", "parameter": <top index>, ["shift": <shift amount>, ["shift_default": <default>,]] ["modulus": <modulus>,]
    "ports": [...],
    ["localparams": [{"name", "expression", "mpl"}],]
    ["computed_int": {"parameter", "scale", "constant"},]
    "words": [{"name", "high", "direction", "split", "inner": true | false, ["zero": 0 | 1], ["zero_bit": <bit>]}],
    ["bits": [<bit parameter>],]
    "instances": [{"name", "module", "parameters": {callee parameter: caller parameter | 0 | 1},
                   "connections": {callee port: <word, slice, bit or <W>_0 port name> | 0 | 1}, "mpl"}],
    "facts": [{"word", "value": 0 | 1 | <bit>, "mpl": <statement text>}]}]}
```

`high` is 0 for a word of the indices 0..n and 1 for one of 0..n+1. A cell connection to a bit every cell reads is the bit's name as a string, as a structure's connection names its net. A structure of arrays lists its words with the inner words (`inner`, the witnesses) and gives a split word that a statement ties its constant (`zero`); `shift` appears on a module of words with a shift amount. The format id stays `gl-hardware-1`: an array and a structure of arrays add keys, they change none.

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
| array: elements | `<element> is neither a word typing (sequence[N,+,i0,n,W]) nor the cell clause`, `the array has two cell clauses; the second is <clause>`, `the array types no word;...`, `no word of the array ends at the top index;...`, `the word A is typed twice`, `the typing <typing> types Z, which is no parameter`, `the typing <typing> is not!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))` (and the for-all form), `the typing (sequence[N,+,i0,n,E]) ends the word at n, not at the bound index m` |
| array: one structure | `<element> names M as the number set; an earlier element names N` (also for the addition, the successor function and the top index) |
| array: cell clause | `the cell clause binds a twice`, `the premise <premise> gives no new bound variable its value`, `the premise <premise> reads the word at k...`, `the cell clause ends with <element>...` |
| array: cell | `the cell <application> applies the atomic MPL in3...`, `the cell <application> is itself an array; a cell is a module of bits` (or `a wiring array`, `a structure of arrays`), `the cell <application> connects the constant i1 to the output c of andGate`, `the cell <application> connects the parameter q to the output c of muxGate; a bit every cell shares is an input of the cells`, `the argument n of the cell <application> is neither a word's value the clause reads, a constant i0 or i1, nor a one-bit parameter every cell reads` |
| array: words | `the word B is not connected to the cell`, `the word S is driven by two outputs of the cell`, `the cell reads the element of C that it drives`, `the element of C after n is driven by no cell`, `the parameter z is neither a word (typed by sequence), a bit the cell reads,...` (a parameter that is no word, no shared bit and no part of the number structure) |
| named MPLs | `sequence: rippleCarry applies sequence, which the folder defines as (sequence[N,+,n,seq,m]):=...; the hardware compiler reads sequence as (sequence[N,+,n,m,seq]):=!(>[I](interval[N,+,n,m,I])!(fXY[seq,I,N]))` (also `strictOrder`, `preorder`, and `... which the folder does not define`) |
| wiring array | `the word S reaches past the top index n; the words of a wiring array are typed over 0..n`, `the premise (in2[j,a,A]) reads A at j; a clause reads a word at its loop index only`, `the premise (in3[j,k,l,+]) reaches more than one shift amount from the loop index`, `the premise (in3[i,n,j,+]) names n as the shift amount, which is no parameter for it`, `the premise (in[a,N]) of the clause is no read (in2[i,a,W]) of a word, no step (in3[i,k,j,+]) and no order (strictOrder[N,+,a,b]) or (preorder[N,+,a,b])`, `the word S is read and written by the clauses`, `the clause <clause> holds at i = 1 (n = 0, k = 2), beyond the loop over 0..n; a premise must keep i within 0..n`, `the clause <clause> writes S at the index 1 (n = 0, k = 1), outside the word;...`, `the element S[0] (n = 0, k = 0) is written by 2 clauses` (or `by no clause`)`; a wiring array writes every element of an output word once`, `<Def> has no output word; no clause writes a word` |
| structure of arrays | `<Def> is a specification, a statement about circuits, not a circuit: its body applies the atomic MPL in3 in (in3[A,B,D,+]), beside its modules of words; nothing is compiled to hardware` (also an `in2` at another element, and a non-atomic MPL: `... applies strictOrder in (strictOrder[N,+,q,i2]), which states no circuit,...`), `the application (xorGate[i0,i1,a,b,c]) applies the module of bits xorGate; a structure of arrays applies modules of words only`, `the statement (in2[i0,K,C]) is not (in2[i0,K,W]) with K the constant i0 or i1;...` (K no parameter), `the statement (in2[i0,i0,C]) gives element 0 of C, which incrementer_1 ties to i1 inside incrementer; element 0 of a word is stated once`, `the statement (in2[i0,i1,A]) gives element 0 of A, which is no input bit of a word an array splits`, `... gives element 0 of C a second value`, `the application <application> names n as the top index; an earlier element names A` (also the number set, the addition, the successor function, the shift amount), `the application <application> uses the parameter n as a word; an earlier element uses it as the top index`, `the parameter D is used by no application`, `the witness E meets the split word C of rippleCarry; a witness word meets whole words only`, `the word C meets the split word C of rippleCarry and another word; a split word meets one instance only`, `the word W meets words of two ranges,...`, `the witness E meets no application`, `<Def> has no output word; no instance drives a word parameter`, and the net checks of a structure (`the output D is driven by rippleCarry_1 and notWord_2`) |

## The emission seam

Each element is emitted by its own function, so that a later pragma layer can steer one element without touching the others: `emitPortDeclaration`, `emitModuleComment`, `emitModuleOpening`, `emitCaseItem`, `emitTruthTableBody`, `emitWireDeclaration` (with a range: an inner word), `emitInstance` (with `#(...)` when the instance passes parameters on), `emitArrayBody`, `emitWiringBody`, `emitGuardedArrayBody`, `emitModule`, `emitSystemVerilog`, and `emitHardwareJson` for the circuit description. The compiled form between the MPL and the text is explicit (`HardwareDesign` → `HardwareModule` → `HardwarePort`, `TruthTableRow`, `HardwareInstance`, `HardwareConnection`, for an array `HardwareWord`, `ArrayConnection`, for a wiring or guarded array `WiringClause`, `WiringCondition`, `WiringTerm`, `GuardedClause`, `GuardedCondition`, `GuardedCellCall`, `GuardedConnection`, and for a structure of arrays `WordFact`, `LocalParam`), the "explicit circuit representation" of the ladder's Part C.5.

## Memory: a cold builder

The compiler runs once per command, outside the prover: no logic block, arena or pool is touched, and it is not in the `standardProcessing` tree or `performElem1/2/3`. Like the definition compiler, the configuration loader and the conjecturer, which keep their heap `ce::` functions ([D-193](../40_decisions.md#d-193)), it uses `std` containers and the heap parser `ce::parseExpr` / `TreeNode1` (freed by `ce::deleteTree`). The statification bar (Rule 28, [D-192](../40_decisions.md#d-192)) concerns the prover's per-burst paths and is not affected ([D-833](../40_decisions.md#d-833)).

## Tests

[`tests/test_hardware_compiler.cpp`](../../../GL_Quick_VS/GL_Quick/src/tests/test_hardware_compiler.cpp), suite `hardware_compiler`, part of `gl_quick.exe --unit-tests`. Every test that reads files writes its own scratch MPL folder below the test tree's  (Rule 40 allows scratch folders written by tests).

- Positive: `full_adder_compiles_to_the_exact_system_verilog_and_json` (the ladder's four definitions; exact `.sv` text and JSON), `a_gate_compiles_alone_to_one_module`, `a_truth_table_with_two_outputs_groups_its_assignments`, `a_constant_argument_reaches_an_input_port_as_a_literal`, `an_empty_binder_and_a_single_closing_application_compile`.
- Negative: incomplete and duplicated rows, a row's values, port roles, keyword names, no output, swapped constant, double driver, undriven output, combinational cycle, unused wire, driven input, constant output, unbound arguments, atomic and unknown applications, wrong arity, cycle of definitions, unsupported bodies and binders, atomic top, a specification (`a_specification_is_no_circuit`; `statement_applications_are_the_atomic_ones_but_the_equality_in_mpl_order` tests the walk directly).
- Direct tests of every step and emission function, and of the command (`the_command_writes_both_files_and_prints_one_line`, `the_command_writes_no_file_for_an_unsupported_construction`).
- Arrays: `the_ripple_carry_compiles_to_an_array_module` (exact `.sv` text and JSON), `an_array_of_one_gate_has_whole_words_and_a_constant`, `an_array_body_is_a_conjunction_with_a_universal_implication`, `a_long_word_typed_as_an_existence_compiles_like_the_for_all_form` (ladder 2's AND chain, exact `.sv` text, the same module as the for-all form), `a_bit_every_cell_reads_is_one_input_port_of_the_array` (ladder 2's multiplexer word, exact `.sv` text and JSON), and the refusals (`an_existence_typing_must_type_the_word_up_to_the_bound_index`, `a_shared_bit_drives_no_cell_output`, `array_elements_other_than_typings_and_one_cell_clause_are_refused`, `array_cell_clauses_read_function_values_and_apply_one_module_of_bits`, `array_words_are_driven_exactly_within_their_indices`, `an_array_parameter_is_a_word_the_top_index_a_constant_or_the_number_structure`), and `emit_word_ports_array_headers_and_array_bodies`.
- Structures of arrays: `a_structure_of_arrays_passes_the_top_index_on_and_ties_element_zero` (ladder 2's subtractor, exact `.sv` text, roles and JSON), `a_structure_of_arrays_without_a_witness_and_an_untied_split_word` (the incrementer; a chain whose carry in stays an input, under other parameter names), `a_structure_of_arrays_refuses_what_has_no_word_level_form`, `a_structure_of_arrays_applies_modules_of_words_only`, the direct tests `applies_word_module_reads_the_callees_bodies` and `collect_structure_gives_witnesses_and_applications_in_mpl_order`, `emit_inner_words_instance_parameters_and_two_module_parameters`, and `a_structure_of_arrays_passes_the_shift_amount_and_a_shared_bit_on` (ladder 2's barrel-shifter stage, exact `.sv` text; a second shift amount refused).
- Round 2: `module_kind_text_names_every_kind`, `a_cell_or_a_part_that_is_a_module_of_words_is_refused` (a wiring array and a structure of arrays as cells, three kinds as parts through `instantiate`), `the_wiring_check_covers_the_views_widths_and_every_shift_amount_up_to_two_beyond` (the review's counterexample), `a_definition_that_states_numbers_beside_its_arrays_is_a_specification` (`bsStageBy`; `noCircuitApplications` and `isStatementMpl` directly), `the_non_circuits_of_ladder_two_keep_their_refusal_lines` (the exact lines of `bsStageBy`, `shifter`, `shifterR`, `shlCell`, `zeroAbove`, `muxCell`, read from `files/definitions`), `a_word_a_callee_ties_inside_is_no_port_and_takes_no_second_tie`, `the_named_mpls_are_the_folders_today_and_a_folder_that_differs_is_refused` (each of the three names, and a folder without `sequence`).
- Wiring arrays: `the_shifts_compile_to_wiring_arrays` (ladder 2's shifts: exact `.sv` text of the left shift, the right shift's loops, roles and JSON), the refusals `a_wiring_array_covers_every_element_once_within_its_loop` (beyond the loop, outside the word, written twice, not written) and `a_wiring_clause_reads_at_its_loop_index_and_steps_once` (a read elsewhere, two steps, a second shift amount, another premise, a word read and written), the direct tests `is_wiring_body_and_read_word_typings_tell_the_clauses` and `emit_wiring_body_writes_one_loop_per_clause`.

- Ladder 3: `guarded_array_helpers_and_classification_match_body_shape`, `ladder_three_sum_word_and_guarded_arrays_emit_expected_systemverilog`, `guarded_array_refuses_overlap_and_out_of_bounds_reads`, `every_circuit_in_definitions_compiles_and_ladder_three_non_circuits_are_refused`, and `review_edge_cases_refuse_invalid_ranges_role_collisions_and_allow_renamed_plus` (verifies exact compilation of all 48 circuits in `files/definitions` — 20 HWD1+HWD2 + 28 HWD3 — and clean exit-code-2 refusal of all non-circuit specifications and single-index cell helpers, plus negative checks for untyped output words, untyped-word/successor conflicts, ungrounded split inner witnesses, `effHigh > 1` ranges, parameter-role collisions, conflicting/unbounded guarded-array clauses, renamed addition parameters, and callee-inherited `computed_int` `localparam` emission).

## Weaknesses

### Known & tracked

- **Words in arrays, guarded arrays, wiring arrays and structures of arrays only.** A port of a truth table or a structure of bits and every wire are one bit. A word exists in an array, guarded array, wiring array or structure of arrays, with the top index as the module's parameter; an array has one cell clause (an untyped read-only input word is allowed at offset 0); a guarded array supports `<`, `<=`, modulo-zero and `lowerInClass` guards checked up to top index 32; a structure of arrays applies modules of words only (with `localparam` arithmetic, split inner witness words driven at element 0, `[n:0]` slices of `[n+1:0]` words into untyped inputs, and live-sibling inner wires). Registers, clocks, memories and sequential Fold realizations come with later ladders.
- **The editor's Check does not run for modules of words.** Its flipped copies (truth-table mutants caught by the theorems and by the round trip) are made for modules of bits only; for an array, a wiring array or a structure of arrays the round trip of Compile to hardware is the only product check. The reverse compiler's tests mutate the shifts (`LadderTwoRoundTripTest.test_mutated_wiring_circuits_fail_the_round_trip`: a read at `i + k` and at `j - k` instead of the loop index, a changed condition, a changed offset in a condition, two loops' targets swapped), and every mutant fails the round trip; a mutation they do not make (another word read, a changed constant) is not covered by a test. There are no registers, clocks, memories or Fold realizations; they come with the later ladders (K1, L2).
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
