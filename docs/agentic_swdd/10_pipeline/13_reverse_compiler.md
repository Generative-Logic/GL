<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Reverse compiler `[DRAFT]`

## Purpose

[`reverse_compiler.py`](../../../python/reverse_compiler.py) turns a circuit back into GL. The hardware compiler ([chapter 11](11_hardware_compiler.md)) goes from MPL to SystemVerilog; the external check ([chapter 12](12_hardware_check.md)) checks GL's theorems on the emitted design with outside tools; the reverse compiler is GL's own check of a circuit: it reads the circuit, produces GL binary entities through GL's own compiler, and names every module by the definition GL already holds, or mints a numbered entity and writes an MPL for it. On a circuit GL emitted, every module must come back as the definition of its own name (the round trip). Decisions: [D-834](../40_decisions.md#d-834), [D-808](../40_decisions.md#d-808), [D-835](../40_decisions.md#d-835), [D-885](../40_decisions.md#d-885).

## Data flow

```mermaid
flowchart LR
    SV["SystemVerilog (any source)"] -->|"Yosys: hierarchy kept, own logic as AND and NOT"| C["circuit (Yosys JSON)"]
    SV -->|"slang: syntax tree, nothing elaborated"| A["arrays: parameter, words, loop"]
    C --> R["recovery: truth tables, netlists"]
    A -->|"statement; the circuit checked against it"| R
    R -->|"expressions GL compiles"| N["gl_quick.exe --reverse-names<br/>batch config + run's GL binary"]
    N -->|"existing name"| E["the existing MPL"]
    N -->|"numbered entity"| B["exported GL binary"]
    B --> W["MPL writer: MPL, interface, automatic notation"]
```

Outputs in the output folder: ``source/`` (with ``--sv``: slang's syntax tree ``<design>.cst.json`` and its log), ``circuit/`` (with ``--sv``: the copied design, ``<top>.circuit.json`` and Yosys's log; the round trip of an array also ``circuit_0/``, ``circuit_1/``), the native calls' files (``definitions.*``, ``names_<level>.*``: expressions, answers, log), ``binary/GL_binary_<Tag>.json`` (the exported binary), ``mpl/`` (a copy of the source MPL folder without its conjectures files, plus the written MPLs and their interface entries) and ``reverse_compilation.json`` (the report, format ``gl-reverse-compilation-2``).

## The circuit

`load_circuit` reads a Yosys JSON netlist: ports (input or output) of one bit or words (several bits, or a range that does not start at 0, with Yosys's `offset` as the first index), gate cells and instances of the circuit's own modules; `$scopeinfo` cells are left out; visible net names are kept for readable witness names only. `circuit_from_sv` makes the circuit from SystemVerilog with the script ``read_verilog -sv; hierarchy -check -top <top> [-chparam <name> <value>]; proc; opt_clean; techmap; aigmap; opt_clean; write_json`` (the tools come from the OSS CAD Suite, `hardware_check.suite_environment`); a top module with a parameter, an array's top index, is elaborated at a given value and keeps its name. `source_tree` has slang parse the same file without elaborating it (``slang --parse-only --cst-json <file> --cst-json-mode simple-tokens``): every construct is a JSON object with its ``kind``, every token its text, so a parameter stays a name, a range an expression and a generate loop one loop. Names never decide what a module is: a module is recognized by what it computes or how it is built.

## Recovery

- **Table modules** (gate cells only, `module_kind`): `truth_table` evaluates the gates on every input row in three values. Yosys leaves don't-care bits (``x``) in a full ``case``: an unknown value may only reach gates whose output it cannot change; an output that stays unknown on a row is unsupported. Inputs in port order, the first input the most significant bit, rows ascending (at most `MAX_TABLE_INPUTS`, 3: GL compiles an or of at most 8 rows, `kMaxReducedOrLeaves`).
- **Netlist modules** (instances only, `netlist`): each internal net is a witness driven by exactly one instance output; constant bits are ``i0`` / ``i1``; an instance that drives witnesses is a binder, the others are finals, ordered by the first output port they drive.
- **Array modules** (a module with a parameter; `source_arrays`, `source_array`) are read from the source, not from a circuit: the statement "for every index" is the loop itself, so it holds for every width and no width is guessed from ([D-885](../40_decisions.md#d-885)). The reader takes: one parameter n (the top index); ports of one bit or words ``[n:0]``, ``[n+1:0]``, and an output ``[n+1:1]``; inner words from index 0; continuous assigns that give element 0 of an inner word an input bit or a constant, give an output bit a word's element 0, n or n+1, or show an inner word's elements from 1 on as an output word; one loop ``for (genvar i = 0; i <= n; i++)`` with one instance of a module of bits whose named connections are ``W[i]``, ``W[i + 1]`` or a bit constant. Every other construction is unsupported, quoting it.
- **The statement** (`array_statement`): a word at a port is a parameter. An inner word whose element 0 is an input bit and whose other elements are an output word is a parameter too, under the output word's name (the split carry word the hardware compiler emits); with a constant element 0 it is a parameter with a fact. Any other inner word is a witness, the word-level form of a netlist's inner wire; what the assigns say about elements are the facts. One witness word per module: GL binds one witness per existence.
- **The circuit against the loop** (`array_instance`): Yosys builds the module at one width; its cells must be the cell module, each word must have the elements its range gives, and every pin of every cell must meet the element the loop names, the elements of an inner word being the nets the cells share. A cell is placed by a pin that meets a word element the ports show, so cell names decide nothing. The assigns must hold on the same nets. One cell is checked like any other number. A deviation asserts: the source and the circuit are two readings of one file.
- A module of words that the source does not read as an array (a circuit without its source, words of a fixed width) is unsupported: its statement needs a concrete top index.
- Modules are recovered callees first (`callees_first`) and named level by level: a module's level is one more than its deepest callee's.

## Expressions GL compiles

- `table_body`: the disjunction of the rows, each row the conjunction of ``(=[port,i0|i1])`` over the ports in declaration order — exactly the MPL shape of the gates (``xorGate.mpl``).
- `chain_body`: the existence chain ``!(>[w1]A1(>[w2]A2 …!(&F1 F2)))``: each binder introduces its witnesses with its application as the premise, the finals close the chain. `application_text` applies the name GL gave the callee, with the callee's compact supplying the argument order.
- `array_body`: the conjunction of the word typings (``(sequence[N,+,i0,n,W])``, the words of the indices 0..n in port order, then ``(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))`` for the longer ones), the cell clause, a chain of implications whose premises read the words in the cell module's port order (``(in2[i,a,W])`` at the cell's index, after ``(in2[i,j,s])`` at the next one) and whose conclusion applies the name GL gave the cell module, and the facts (`fact_text`: ``(in2[i0,v,W])``, ``(in2[n,v,W])``, ``(>[m](in2[n,m,s])(in2[m,v,W]))``). For the emitted ripple carry this is the body of ``rippleCarry.mpl`` character for character. GL's reuse key holds it whatever the bound names, the order of the typings and the order of the premises (measured on batch HWD1, 2026-11-30).
- `witness_body`: an array with an inner word is named in two steps. First its cells' part over all its words is offered (`array_body` without the facts); then the module is ``!(>[W]PART!(FACTS))`` with the compact GL gave the part. An adder that hides its carries is so the existence of the carry word over ``rippleCarry``: ``!(>[C](rippleCarry[N,s,+,i0,i1,n,A,B,C,S])!(&(in2[i0,cin,C])(>[m](in2[n,m,s])(in2[m,cout,C]))))``.
- **One chain order.** GL's reuse key ([`10_pipeline/01_mpl_definitions.md`](01_mpl_definitions.md), canonical reuse key) does not depend on the order of the witnesses of an existence chain ([D-808](../40_decisions.md#d-808)), so `chain_order` writes one order: at every step the first binder in (callee, cell position) order whose dependencies are placed (a binder after the binders whose witnesses it reads). For GL's own full adder that order binds ``u`` before ``t``, the reverse of the MPL's.

## Naming through GL: `gl_quick.exe --reverse-names`

```text
gl_quick.exe --reverse-names <Tag> <GL binary | -> <expressions file> <report file> [<export folder>]
```

The native mode builds the batch prover from ``Config<Tag>.json`` of ``GL_CONFIG_DIR`` with the given GL binary loaded (``-``: none, numbering from empty), runs the batch's definition compile (`Prover::checkDefinitionCompile`), and compiles each expression with `StructuralCompiler::compileExpression` (`Prover::reverseNames`). GL's reuse key returns the compact of a definition GL already holds — the public name wins (I-226, I-323) — or mints a numbered entity with its complete rule lists. Each answer is one line ``<k>\t<existing|new>\t<compact>``: ``existing`` when the name was compiled before the expressions. With an export folder the mode writes the resulting GL binary there. Expressions may apply names GL returned for earlier lines of the same call.

`native_names` is the Python side. `reverse_compile` calls it once per level with every module's expression so far (a caller applies the names GL gave its callees); the last level's call exports the binary. Each call reloads the batch (about 0.6 s for HWD1).

## Synonyms: one entity, several names

The gates take the bit constants as parameters: ``orGate``'s body is ``andGate``'s with ``i0`` and ``i1`` exchanged, so GL holds both as one entity and answers ``(andGate[i1,i0,a,b,c])`` for an OR table (the first public registration wins, I-226). GL's reuse key reads an application of ``orGate`` as the application of ``andGate`` it stands for ([D-808](../40_decisions.md#d-808)), so a full adder written with ``andGate[i1,i0,u,v,y]``, as the reverse compiler writes it, is GL's ``fullAdder``, whose MPL applies ``orGate[i0,i1,u,v,y]``. The reverse compiler still has GL compile every hardware definition of the batch (`hardware_definitions` of `batch_mpls`: ``i0``, ``i1`` first, every other slot an input or a unique output) as an expression of its own parameters (`definition_compacts`, the ``definitions.*`` call), to name a module by its definitions: `definition_matches` lists the definitions whose own compact, their parameters read as the bit constants and the module's ports, is exactly the module's compact; the round trip passes a module when its own name is among them, and the module takes that MPL. The batch's definitions of the array shape take part too (`array_definition`: the number set, the addition, the successor function, the top index and the words are read from the definition's own body, so no parameter name decides). `array_matches`: a definition matches a statement when both compacts name one entity and the definition's parameters read as the statement's arguments so that the roles agree and words go to words, one for one; for a module the definition's words must be the module's ports in order, for the cells' part of a module with an inner word any order will do.

## MPL writer

`write_mpl`: a module whose GL name is a public name with an MPL in the source folder takes that MPL. Every other module — a new entity, or one GL holds under a numbered name — gets an MPL written from its entry in the exported binary (`entity_mpl`): ``and`` is a conjunction, ``or`` a disjunction, ``existence`` a chain level ``!(>[w]P!(rest))``; numbered parts are expanded, parts that are written modules are applied under their MPL names in the MPL's slot order, public names stay applications. The MPL name is the circuit module's own name when no MPL of the folder has it, else ``rc`` and the numbered name (``rcOr58``) (`public_name`); the interface entry has ``i0``, ``i1`` and the ports (inputs with role ``input``, outputs with role ``output`` and the unique flag, every slot ``(1)``) and the automatic notation (`automatic_notation`: ``{c} = \operatorname{name}({a}, {b})``, or ``\operatorname{name}({a}, {b}) = ({x}, {y})`` for several outputs). A new array or a new existence of a word gets its MPL the same way: `entity_mpl` writes an ``implication`` as a chain of implications over its premises with its last element as the conclusion, each bound variable bound where it first stands; the MPL's parameters are the statement's parameters that GL's compact names (`mpl_parameters`); the interface entry (`word_interface_entry`) takes the types of the number set, the addition, an index and a word from the folder's ``sequence`` entry and the successor's from ``in2``, and the automatic notation has the top index first. An exchanged ripple carry so comes back as a new array whose written MPL the hardware compiler compiles again, and that circuit comes back as that MPL. The editor's checker must accept the written MPLs (`mpl_check.check_saved_folder`, asserted), and every module's definition is read in common notation (`notation.definition_reading`) into the report. The project's MPL folder is never written (Rule 40).

## Part of every hardware compile

The round trip runs wherever GL compiles to hardware, so the hardware compiler and the reverse compiler test each other at every compile (maintainer, 2026-11-20: reverse compilation is part of the regular compilation process): `round_trip_design` makes the circuit of the emitted SystemVerilog, compiles a batch of the MPL folder's own definitions (`folder_batch`: the editor's native-check batch with the folder's first anchor that compiles, the top MPL and every MPL it uses; `configurator.compiler.native_check_batch`, `compile_batch`) and reverse-compiles the circuit against it with no run binary. The source is read first (`source_tree`, `source_arrays`). For an array top Yosys builds the circuit at the top index `ROUND_TRIP_TOP_INDEX`, 3, for the recovery of its modules of bits, and at the top indices `ROUND_TRIP_WIDTHS`, 0 and 1; each of the three circuits is checked against the loop (`array_instance`), and the round trip line names the cell counts ("read from its loop; Yosys's circuit agrees at 1, 2, 4 cells").

- The MPL editor's **Compile to hardware** (`configurator/hardware.py`, `_compile`) runs it after the drawings whenever the hardware tools are there; the view shows the verdict (`hw-round-trip`). The round trip reads an array at its own widths (`ROUND_TRIP_TOP_INDEX` and `ROUND_TRIP_WIDTHS`) whatever width the view's control draws it at.
- The **external check** (`hardware_check.check_design`, the editor's Check and the command line) runs it on the design and on every flipped copy; `summary` passes only when the design comes back as itself and every flipped copy does not. For an array the editor's Check answers that the check of proved theorems reads modules of bits only (`check_view`); the round trip of Compile to hardware is the array's test.

## Round trip

``--verify``: every module must come back ``existing`` under the MPL of its own name (`round_trip`); the command exits 1 otherwise. A rewired connection or a flipped truth-table row therefore fails the round trip, and the report names what the circuit is instead.

## Command line

```text
python python/reverse_compiler.py (--sv <file> | --circuit <Yosys JSON>) --top <module> --tag <Tag>
    --config-dir files/runs/<run>/configs [--binary files/runs/<run>/<Tag>/GL_binaries/GL_binary_<Tag>.json]
    --mpl-folder <the run's MPL folder> --out <folder> [--executable <gl_quick.exe>] [--suite <OSS CAD Suite>] [--verify]
    [--chparam <name>=<value>]
```

`--chparam n=7` (with `--sv`) is the value Yosys builds a parametric top at (default: four cells); the statement is read from the loop all the same.

Run from the project folder (the native mode's working folder). A batch's GL binary lies in its own subfolder of the run, `files/runs/<run>/<Tag>/GL_binaries/`, where the batch wrote it; the view of a branch (`files/runs/<run>/proof_graphs/<tip>/GL_binaries/`) holds the binaries of the branch's batches as the later batches of the path migrated them.

## Weaknesses

### Known & tracked

- **Tables up to 3 inputs, one witness per instance, at most 16 variables, no registers.** GL compiles an or of at most 8 rows (`kMaxReducedOrLeaves`), the reverse compiler writes an entity of at most 16 arguments (`MAX_VARIABLES` in `python/reverse_compiler.py`; GL's `MAX_ARITY` is 21), and GL binds one witness per existence level; wider tables, instances with several inner outputs and sequential circuits (registers over clock cycles) are a defined unsupported result.
- **Words of a fixed width are not read.** A circuit whose words have a number as their top index (an 8-bit adder without a parameter, or any circuit that comes without its source) is the same definition at a concrete top index; GL's reverse compiler does not write concrete numbers yet (ladder K1).
- **The array forms the source reader takes.** One parameter, one loop with one cell, one inner word as a witness, the three assign forms. An instance of an array inside another module, two loops, two inner words and procedural code are a defined unsupported result.
- **Syntactic recognition.** A module is recognized when GL's reuse key matches: an equal function built differently (a commuted gate input, an optimized netlist) comes back as a numbered entity. Showing such an entity equal to a known one is a proof task for GL (planned with an optimizing compiler).
- **A netlist needs an application after its last witness.** A module in which every instance drives a witness is unsupported.

### Suspected fragility

- The native calls reload the batch each time; a batch whose definition compile becomes slow makes reverse compilation slow.

### Not exercised by tests

- Circuits from outside GL in other HDLs or as synthesized netlists with hidden names; the tests drive hand-written SystemVerilog arrays (an adder that hides its carries, an array with a constant carry in), no foreign tool's output.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
