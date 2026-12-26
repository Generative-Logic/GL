// Generative Logic: A deterministic reasoning and knowledge generation engine.
// Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
// Licensed under the Business Source License 1.1 — see the LICENSE file.
// Production use requires a commercial license — see https://generative-logic.com/license.
// Contributions require CLA — see CONTRIBUTING.md.

// Unit tests of the hardware view's evaluation functions (python/configurator/static/hardware.js), which touch no page:
// the design evaluated from its circuit description, the gate netlist evaluated by bit, the SystemVerilog paired with
// its MPL elements, an element found in its MPL. Run by tests/test_configurator_hardware.py (node tests/hardware_view_test.js).
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const hw = require(path.join(root, "python", "configurator", "static", "hardware.js"));
const fixtures = path.join(root, "tests", "fixtures", "hardware");
const read = (name) => fs.readFileSync(path.join(fixtures, name), "utf8").replace(/\r\n/g, "\n");
const design = JSON.parse(read("fullAdder.hw.json"));
const systemverilog = read("fullAdder.sv");
const texts = Object.fromEntries(["xorGate", "andGate", "orGate", "fullAdder"].map((n) => [n, read(`${n}.mpl`)]));
const copy = (x) => JSON.parse(JSON.stringify(x));
// The ladder's ripple carry as the compiler writes it: an array of full adders over words.
const arrayDesign = JSON.parse(read("rippleCarry.hw.json"));
const arraySv = read("rippleCarry.sv");
const arrayTexts = Object.assign({ rippleCarry: fs.readFileSync(path.join(root, "files", "definitions", "rippleCarry.mpl"), "utf8")
  .replace(/\r\n/g, "\n") }, texts);
const rows = (k) => ({ a: (k >> 2) & 1, b: (k >> 1) & 1, c: k & 1 });
// Yosys's gate netlist of the full adder (synth -flatten; abc -g AND,OR,XOR), as hardware_check.synthesize writes it.
const gates = { modules: { fullAdder: {
  ports: { a: { direction: "input", bits: [2] }, b: { direction: "input", bits: [3] }, c: { direction: "input", bits: [4] },
    x: { direction: "output", bits: [5] }, y: { direction: "output", bits: [6] } },
  cells: {
    g0: { type: "$_AND_", port_directions: { A: "input", B: "input", Y: "output" }, connections: { A: [3], B: [2], Y: [7] } },
    g1: { type: "$_XOR_", port_directions: { A: "input", B: "input", Y: "output" }, connections: { A: [3], B: [2], Y: [8] } },
    g2: { type: "$_AND_", port_directions: { A: "input", B: "input", Y: "output" }, connections: { A: [4], B: [8], Y: [9] } },
    g3: { type: "$_OR_", port_directions: { A: "input", B: "input", Y: "output" }, connections: { A: [7], B: [9], Y: [6] } },
    g4: { type: "$_XOR_", port_directions: { A: "input", B: "input", Y: "output" }, connections: { A: [4], B: [8], Y: [5] } } },
  netnames: { a: { bits: [2] }, b: { bits: [3] }, c: { bits: [4] }, x: { bits: [5] }, y: { bits: [6] } } } } };

const tests = [];
const test = (name, body) => tests.push([name, body]);

test("hwEvaluate: the full adder gives a + b + c = x + 2y on every row, with its wires and active rows", () => {
  for (let k = 0; k < 8; k++) {
    const { a, b, c } = rows(k), result = hw.hwEvaluate(design, { a, b, c });
    assert.equal(a + b + c, result.outputs.x + 2 * result.outputs.y);
    assert.deepEqual([result.nets.t, result.nets.u, result.nets.v], [a ^ b, a & b, (a ^ b) & c]);
    assert.equal(result.row, null);
    assert.equal(result.instances.xorGate_1.row, 2 * a + b);
    assert.deepEqual(result.instances.orGate_1.inputs, { a: a & b, b: (a ^ b) & c });
  }
});

test("hwEvaluateModule: a truth table on its own gives its row, its nets and no instances", () => {
  const result = hw.hwEvaluateModule(hw.hwModuleMap(design), "xorGate", { a: 1, b: 0 });
  assert.deepEqual([result.outputs, result.row, result.nets, result.instances], [{ c: 1 }, 2, { a: 1, b: 0, c: 1 }, null]);
});

test("hwEvaluate: an input without a value, a missing row and instances waiting on each other throw", () => {
  assert.throws(() => hw.hwEvaluate(design, { a: 1, b: 0 }), /the input c has no value/);
  const gap = copy(design);
  gap.modules[0].rows.pop();
  assert.throws(() => hw.hwEvaluate(gap, { a: 1, b: 1, c: 0 }), /xorGate has no row for a=1, b=1/);
  const loop = copy(design);
  loop.modules[3].instances[0].connections.a = "v";
  assert.throws(() => hw.hwEvaluate(loop, rows(5)), /wait on each other/);
});

test("hwNetBits: the bits of named nets, and a name without one bit throws", () => {
  assert.deepEqual(hw.hwNetBits(gates, "fullAdder", ["a", "y"]), { a: 2, y: 6 });
  assert.throws(() => hw.hwNetBits(gates, "fullAdder", ["t"]), /no one-bit net t/);
  assert.throws(() => hw.hwNetBits(gates, "halfAdder", ["a"]), /no module halfAdder/);
});

test("hwEvaluateGates: the gate netlist gives the design's outputs on every row", () => {
  for (let k = 0; k < 8; k++) {
    const values = hw.hwEvaluateGates(gates, "fullAdder", rows(k));
    assert.equal(values.unsupported, null);
    assert.deepEqual(values.outputs, hw.hwEvaluate(design, rows(k)).outputs);
    assert.equal(values.bits.get(8), rows(k).a ^ rows(k).b);
  }
});

test("hwEvaluateGates: a foreign cell is reported, a loop of gates and a missing input throw", () => {
  const foreign = copy(gates);
  foreign.modules.fullAdder.cells.g1.type = "$dff";
  assert.equal(hw.hwEvaluateGates(foreign, "fullAdder", rows(0)).unsupported, "$dff");
  const loop = copy(gates);
  loop.modules.fullAdder.cells.g1.connections.A = [9];
  assert.throws(() => hw.hwEvaluateGates(loop, "fullAdder", rows(3)), /wait on each other/);
  assert.throws(() => hw.hwEvaluateGates(gates, "fullAdder", { a: 1, b: 1 }), /input c has no one-bit value/);
});

test("hwRowBits: a row as input bits, an arrow and output bits", () => {
  assert.equal(hw.hwRowBits(design.modules[0], design.modules[0].rows[1]), "01→1");
});

test("hwSvRows: every line of the SystemVerilog stands beside the MPL element it comes from", () => {
  const paired = hw.hwSvRows(systemverilog, design, texts);
  assert.equal(paired.length, systemverilog.replace(/\n+$/, "").split("\n").length);
  const find = (line) => paired.find((r) => r.sv.trim() === line);
  assert.deepEqual(Object.values(find("xorGate xorGate_1 (.a(a), .b(b), .c(t));")),
    ["    xorGate xorGate_1 (.a(a), .b(b), .c(t));", "instance", "(xorGate[i0,i1,a,b,t])", "fullAdder", "(xorGate[i0,i1,a,b,t])"]);
  assert.deepEqual([find("2'b01: c = 1'b1;").mpl, find("2'b01: c = 1'b1;").file], ["!(&(=[a,i0])(&(=[b,i1])(=[c,i1])))", "xorGate"]);
  assert.deepEqual([find("module fullAdder (").kind, find("module fullAdder (").mpl], ["module", "(fullAdder[i0,i1,a,b,c,x,y]) :="]);
  assert.deepEqual([find("logic t;").kind, find("logic t;").element], ["wire", "(>[t]"]);
  assert.deepEqual([find("output logic y").kind, find("output logic y").file], ["port", "fullAdder"]);
  assert.equal(find("// fullAdder.mpl: structure; wires are the MPL witnesses, instances the MPL applications in order").file, "fullAdder");
  assert.equal(paired.filter((r) => r.kind === "row").length, 12);
  assert.equal(paired.filter((r) => r.kind === "instance").length, 5);
  assert.equal(paired[0].kind, null);
});

test("hwSvRows: a case item without its row and an instance the description lacks throw", () => {
  const extra = systemverilog.replace("2'b11: c = 1'b0;\n", "2'b11: c = 1'b0;\n            2'b11: c = 1'b0;\n");
  assert.throws(() => hw.hwSvRows(extra, design, texts), /more case items than rows/);
  const stranger = systemverilog.replace("orGate orGate_1", "orGate orGate_9");
  assert.throws(() => hw.hwSvRows(stranger, design, texts), /no instance orGate_9/);
});

test("hwFindElement: an element is found whitespace aside, and an element the text lacks is null", () => {
  const spaced = "(f[a,b,t]) :=\n(&\n\t( xorGate [i0,\n i1,a,b,t])\n\t(x[a])\n)\n";
  const place = hw.hwFindElement(spaced, "(xorGate[i0,i1,a,b,t])");
  assert.equal(spaced.slice(place.start, place.end), "( xorGate [i0,\n i1,a,b,t])");
  const row = hw.hwFindElement(texts.xorGate, "!(&(=[a,i1])(&(=[b,i1])(=[c,i0])))");
  assert.equal(texts.xorGate.slice(row.start, row.end), "!(&(=[a,i1])(&(=[b,i1])(=[c,i0])))");
  assert.equal(hw.hwFindElement(texts.fullAdder, "(orGate[i0,i1,a,b,y])"), null);
  assert.equal(hw.hwFindElement(texts.fullAdder, ""), null);
});

test("hwErrorPlace: an error line leads to its definition and the longest element it quotes there", () => {
  const swapped = texts.fullAdder.replace("(fullAdder[", "(swappedAdder[").replace("(xorGate[i0,i1,a,b,t])", "(xorGate[i1,i0,a,b,t])");
  const line = "[compile-hardware] error swappedAdder: the application (xorGate[i1,i0,a,b,t]) gives the constant slot i0 of " +
    "xorGate the argument i1; a constant slot receives the same constant";
  assert.deepEqual(hw.hwErrorPlace(line, { swappedAdder: swapped }), { file: "swappedAdder", element: "(xorGate[i1,i0,a,b,t])" });
  const twice = "[compile-hardware] error xorGate: the rows !(&(=[a,i0])(&(=[b,i0])(=[c,i0]))) and " +
    "!(&(=[a,i1])(&(=[b,i1])(=[c,i0]))) have the same inputs a=0, b=0";
  assert.deepEqual(hw.hwErrorPlace(twice, texts), { file: "xorGate", element: "!(&(=[a,i0])(&(=[b,i0])(=[c,i0])))" });
  const sink = "[compile-hardware] error sink: sink has no output port; a module needs a parameter with the unique flag";
  assert.deepEqual(hw.hwErrorPlace(sink, { sink: "(sink[a]) :=\n(in[a,a])\n" }), { file: "sink", element: null });
  assert.equal(hw.hwErrorPlace("[compile-hardware] fullAdder: 4 modules -> fullAdder.sv", texts), null);
  assert.equal(hw.hwErrorPlace("[compile-hardware] error ghost: the body (x[a]) is neither …", texts), null);
});

test("hwSvRows: an array's top index, words, loop and cell stand beside the MPL", () => {
  const paired = hw.hwSvRows(arraySv, arrayDesign, arrayTexts);
  assert.equal(paired.length, arraySv.replace(/\n+$/, "").split("\n").length);
  const find = (line) => paired.find((r) => r.sv.trim() === line);
  assert.deepEqual([find("module rippleCarry #(").kind, find("module rippleCarry #(").mpl],
    ["module", "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S]) :="]);
  assert.equal(find("parameter int n = 0").mpl, "parameter n, the top index: one cell for each of 0..n");
  assert.equal(find("input  logic [n:0] A,").mpl, "parameter A, an input word: its elements n:0");
  assert.equal(find("input  logic C_0,").mpl, "element 0 of the parameter C, an input");
  assert.equal(find("output logic [n+1:1] C,").mpl, "parameter C, an output word: its elements n+1:1");
  assert.equal(find("output logic [n:0] S").file, "rippleCarry");
  const loop = find("for (genvar i = 0; i <= n; i++) begin : gen_fullAdder");
  assert.deepEqual([loop.kind, loop.element], ["wire", "(>[i,"]);
  const cell = find("fullAdder fullAdder_1 (.a(A[i]), .b(B[i]), .c(C_word[i]), .x(S[i]), .y(C_word[i + 1]));");
  assert.deepEqual([cell.kind, cell.mpl, cell.file], ["instance", "(fullAdder[i0,i1,a,b,c,x,y])", "rippleCarry"]);
  assert.notEqual(hw.hwFindElement(arrayTexts.rippleCarry, cell.element), null);
  assert.notEqual(hw.hwFindElement(arrayTexts.rippleCarry, loop.element), null);
  assert.equal(find("logic [n+1:0] C_word;").kind, null);
  assert.equal(find(") (").kind, null);
  // The modules of bits in the same file keep their rows and instances.
  assert.equal(paired.filter((r) => r.kind === "row").length, 12);
  assert.equal(paired.filter((r) => r.kind === "instance").length, 6);
});

test("hwEvaluateArray: the ripple carry adds at four cells and at one, with every carry and every cell", () => {
  const modules = hw.hwModuleMap(arrayDesign), top = modules.get("rippleCarry");
  assert.deepEqual(hw.hwArrayInputs(top, 1), ["A[0]", "A[1]", "B[0]", "B[1]", "C[0]"]);
  for (const [a, b, c] of [[0, 0, 0], [5, 3, 0], [15, 15, 1], [9, 6, 1], [7, 1, 0]]) {
    const inputs = { "C[0]": c };
    for (let k = 0; k < 4; k++) { inputs[`A[${k}]`] = (a >> k) & 1; inputs[`B[${k}]`] = (b >> k) & 1; }
    const result = hw.hwEvaluateArray(modules, "rippleCarry", 3, inputs);
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += result.values[`S[${k}]`] << k;
    assert.equal(a + b + c, sum + 16 * result.values["C[4]"], `${a} + ${b} + ${c}`);
    assert.equal(result.cells.length, 4);
    result.cells.forEach((cell, k) => {
      assert.equal(cell.inputs.a + cell.inputs.b + cell.inputs.c, cell.outputs.x + 2 * cell.outputs.y);
      assert.deepEqual([cell.inputs.a, cell.inputs.c, cell.outputs.y, cell.row],
        [(a >> k) & 1, result.values[`C[${k}]`], result.values[`C[${k + 1}]`], null]);
    });
    assert.equal(hw.hwWordBits(top.words.find((w) => w.name === "S"), 3, result.values), sum.toString(2).padStart(4, "0"));
    assert.equal(hw.hwWordBits(top.words.find((w) => w.name === "C"), 3, result.values).length, 5);
  }
  const one = hw.hwEvaluateArray(modules, "rippleCarry", 0, { "A[0]": 1, "B[0]": 1, "C[0]": 0 });
  assert.deepEqual([one.values["S[0]"], one.values["C[1]"], one.cells.length], [0, 1, 1]);
});

test("hwEvaluateArray: a module of bits, a missing input and cells that wait on each other throw", () => {
  const modules = hw.hwModuleMap(arrayDesign);
  assert.throws(() => hw.hwEvaluateArray(modules, "fullAdder", 3, {}), /fullAdder is no array in the circuit description/);
  assert.throws(() => hw.hwEvaluateArray(modules, "rippleCarry", 3, {}), /rippleCarry: the input A\[0\] has no value 0 or 1/);
  const backwards = copy(arrayDesign);
  const array = backwards.modules.find((m) => m.name === "rippleCarry");
  array.cell.connections.c = { word: "C", offset: 1 };
  array.cell.connections.y = { word: "C", offset: 0 };
  const inputs = { "C[0]": 0 };
  for (let k = 0; k < 2; k++) { inputs[`A[${k}]`] = 0; inputs[`B[${k}]`] = 0; }
  assert.throws(() => hw.hwEvaluateArray(hw.hwModuleMap(backwards), "rippleCarry", 1, inputs), /the cells 0, 1 wait on each other/);
  array.cell.module = "ghost";
  assert.throws(() => hw.hwEvaluateArray(hw.hwModuleMap(backwards), "rippleCarry", 1, inputs), /the cell ghost has no module/);
});

test("hwSvRows: an array port that is no word throws; hwEvaluate computes no array", () => {
  const stranger = arraySv.replace("input  logic C_0,", "input  logic D_0,");
  assert.throws(() => hw.hwSvRows(stranger, arrayDesign, arrayTexts),
    /the port D_0 is no word, no element 0 of a word and no bit of the cells/);
  assert.throws(() => hw.hwEvaluate(arrayDesign, {}), /rippleCarry is a module of words; the live view computes modules of bits/);
  assert.deepEqual(hw.hwEvaluateModule(hw.hwModuleMap(arrayDesign), "fullAdder", { a: 1, b: 1, c: 0 }).outputs, { x: 0, y: 1 });
});

test("hwSvListing: the MPL's own module first, the modules it uses after it, each line once with its file line", () => {
  const rows = hw.hwSvRows(systemverilog, design, texts), listing = hw.hwSvListing(rows, "fullAdder");
  assert.equal(listing.length, rows.length);
  assert.deepEqual(listing.map((e) => e.line).slice().sort((x, y) => x - y), rows.map((_, k) => k + 1));
  assert.deepEqual(listing.slice(0, 2).map((e) => [e.part, e.line]), [["header", 1], ["header", 2]]);
  const own = listing.filter((e) => e.part === "own");
  assert.equal(own[0].row.file, "fullAdder");
  assert.equal(own[0].row.kind, "file");
  assert.equal(own[1].row.sv, "module fullAdder (");
  assert.equal(own[own.length - 1].row.sv, "endmodule");
  assert.equal(listing.indexOf(own[0]), 2, "the own module follows the header at once");
  const used = listing.filter((e) => e.part === "used");
  assert.deepEqual(used.filter((e) => e.row.kind === "module").map((e) => e.row.sv),
    ["module xorGate (", "module andGate (", "module orGate ("]);
  assert.ok(listing.findIndex((e) => e.part === "used") > listing.indexOf(own[own.length - 1]));
  assert.equal(listing[2].line, rows.findIndex((r) => r.kind === "file" && r.file === "fullAdder") + 1);
  // An array: its own module first as well; a design of one module has nothing after it.
  const arrayListing = hw.hwSvListing(hw.hwSvRows(arraySv, arrayDesign, arrayTexts), "rippleCarry");
  assert.equal(arrayListing.find((e) => e.part === "own" && e.row.kind === "module").row.sv, "module rippleCarry #(");
  const alone = hw.hwSvListing(rows.slice(0, 16), "xorGate");
  assert.equal(alone.filter((e) => e.part === "used").length, 0);
  assert.throws(() => hw.hwSvListing(rows, "nand"), /holds 0 modules of nand, not one/);
});

test("hwCellIndexes: every cell box of an array's structure with its index; another cell throws", () => {
  const cells = { "gen_fullAdder[0].fullAdder_1": { type: "fullAdder" }, "gen_fullAdder[1].fullAdder_1": { type: "fullAdder" },
    "gen_fullAdder[10].fullAdder_1": { type: "fullAdder" }, "$scopeinfo$gen_fullAdder[0]": { type: "$scopeinfo" } };
  assert.deepEqual(hw.hwCellIndexes({ modules: { rippleCarry: { cells } } }, "rippleCarry", "fullAdder"),
    { "gen_fullAdder[0].fullAdder_1": 0, "gen_fullAdder[1].fullAdder_1": 1, "gen_fullAdder[10].fullAdder_1": 10 });
  const stranger = { modules: { rippleCarry: { cells: { andGate_1: { type: "andGate" } } } } };
  assert.throws(() => hw.hwCellIndexes(stranger, "rippleCarry", "fullAdder"), /a cell andGate_1 \(andGate\) that is no cell/);
  assert.throws(() => hw.hwCellIndexes(stranger, "nand", "fullAdder"), /has no module nand/);
});

test("hwWordStarts, hwWordLabel: the drawings name a word's bits by its own indexes, the carry's output part from 1", () => {
  const top = arrayDesign.modules.find((m) => m.name === "rippleCarry");
  const netlist = { modules: { rippleCarry: { ports: { A: { bits: [2, 3, 4, 5] }, B: { bits: [6, 7, 8, 9] }, C_0: { bits: [10] },
    C: { bits: [11, 12, 13, 14] }, S: { bits: [15, 16, 17, 18] } } } } };
  assert.deepEqual([...hw.hwWordStarts(netlist, top)], [[",2,3,4,5,", 0], [",6,7,8,9,", 0], [",11,12,13,14,", 1],
    [",15,16,17,18,", 0]]);
  assert.deepEqual(["0", "3", "0:1", " 2 "].map((l) => hw.hwWordLabel(l, 1)), ["1", "4", "1:2", "3"]);
  assert.equal(hw.hwWordLabel("2", 0), "2");
  assert.throws(() => hw.hwWordLabel("A", 1), /names no bit of a word/);
  assert.throws(() => hw.hwWordStarts({ modules: {} }, top), /has no module rippleCarry/);
  assert.throws(() => hw.hwWordStarts({ modules: { rippleCarry: { ports: { A: { bits: [2] } } } } }, top), /has no port B/);
});

test("hwWidthProblem: a whole number of cells within the range is drawn, any other value refused with the range", () => {
  const range = { least: 1, most: 16 };
  for (const width of ["1", "4", " 8 ", "16"]) assert.equal(hw.hwWidthProblem(width, range), null, width);
  for (const width of ["0", "17", "40", "2.5", "-3", "four", ""]) {
    assert.match(hw.hwWidthProblem(width, range), /refused: the view draws an array at 1 to 16 cells, a whole number/, width);
  }
  assert.match(hw.hwWidthProblem("", range), /^Width \(empty\) refused/);
});

test("hwPickRun: the run the run page shows, else main, else the first run", () => {
  assert.equal(hw.hwPickRun(["cpu", "hwd", "main", "no_history"], null), "main");
  assert.equal(hw.hwPickRun(["alpha", "main", "zeta"], "zeta"), "zeta");
  assert.equal(hw.hwPickRun(["alpha", "main"], "deleted"), "main");
  assert.equal(hw.hwPickRun(["alpha", "beta"], null), "alpha");
  assert.equal(hw.hwPickRun([], "main"), null);
});

test("hwCompileStatus: a specification is said to be one, read from the compiler's line, not from the MPL's name", () => {
  const refused = (line) => ({ compiled: false, line, design: null, width: null, tools: { ready: true } });
  const specification = "[compile-hardware] error adderSpec: adderSpec is a specification, a statement about circuits, " +
    "not a circuit: its body applies the atomic MPL in2 in (in2[k,m,s]), and a circuit applies MPLs of bits only; " +
    "nothing is compiled to hardware";
  assert.deepEqual(hw.hwCompileStatus("adderSpec", refused(specification)), ["adderSpec is a specification, a statement " +
    "about circuits, not a circuit: there is nothing to compile to hardware", "error"]);
  // An MPL that applies a specification: the line names the specification.
  assert.deepEqual(hw.hwCompileStatus("useSpec", refused(specification)), ["useSpec does not compile to hardware: it " +
    "uses adderSpec, which is a specification, a statement about circuits, not a circuit", "error"]);
  // Any other refusal, whatever the MPL is called, points to the compiler's line.
  for (const [name, line] of [["sink", "[compile-hardware] error sink: sink has no output port; a module needs a " +
      "parameter with the unique flag"], ["adderSpec", "[compile-hardware] error adderSpec: the parameter c is no port: role " +
      "output, unique false"]]) {
    assert.deepEqual(hw.hwCompileStatus(name, refused(line)),
      [`${name} does not compile to hardware: the compiler's line says why`, "error"], name);
  }
  assert.throws(() => hw.hwCompileStatus("x", refused("[compile-hardware] x: 1 module")), /is no error line/);
  const compiled = (modules, width, ready) => ({ compiled: true, line: "[compile-hardware] x: …",
    design: { modules: Array(modules).fill({}) }, width, tools: { ready } });
  assert.deepEqual(hw.hwCompileStatus("fullAdder", compiled(4, null, true)),
    ["Compiled fullAdder to hardware: 4 modules", "ok"]);
  assert.deepEqual(hw.hwCompileStatus("rippleCarry", compiled(1, 4, true)),
    ["Compiled rippleCarry to hardware: 1 module, drawn at 4 cells", "ok"]);
  assert.deepEqual(hw.hwCompileStatus("xorGate", compiled(1, null, false)),
    ["Compiled xorGate to hardware: 1 module — the drawings need the tools named below", "error"]);
});

// Ladder 2's multiplexer word as the compiler writes it: a muxGate per index, its select q one input every cell reads.
const muxDesign = JSON.parse(read("muxWord.hw.json"));
const muxSv = read("muxWord.sv");
const muxTexts = Object.fromEntries(["muxGate", "muxWord"].map((n) => [n, fs.readFileSync(path.join(root, "files",
  "definitions", `${n}.mpl`), "utf8").replace(/\r\n/g, "\n")]));

test("hwArrayEntries, hwArrayInputs: the select q stands in port order before the words, once", () => {
  const top = hw.hwModuleMap(muxDesign).get("muxWord");
  assert.deepEqual(hw.hwArrayEntries(top).map((e) => e.bit || e.word.name), ["q", "A", "B", "C"]);
  assert.deepEqual(hw.hwArrayInputs(top, 1), ["q", "A[0]", "A[1]", "B[0]", "B[1]"]);
  const ripple = hw.hwModuleMap(arrayDesign).get("rippleCarry");
  assert.deepEqual(hw.hwArrayEntries(ripple).map((e) => e.bit || e.word.name), ["A", "B", "C", "S"]);
  const stranger = copy(top);
  stranger.ports.push({ name: "z", direction: "input" });
  assert.throws(() => hw.hwArrayEntries(stranger), /muxWord: the port z is no word and no bit of the array/);
});

test("hwEvaluateArray: every cell of the multiplexer word reads the one select q", () => {
  const modules = hw.hwModuleMap(muxDesign);
  for (let k = 0; k < 32; k++) {
    const inputs = { q: (k >> 4) & 1, "A[0]": (k >> 3) & 1, "A[1]": (k >> 2) & 1, "B[0]": (k >> 1) & 1, "B[1]": k & 1 };
    const result = hw.hwEvaluateArray(modules, "muxWord", 1, inputs);
    for (const i of [0, 1]) assert.equal(result.values[`C[${i}]`], inputs.q ? inputs[`B[${i}]`] : inputs[`A[${i}]`]);
    assert.deepEqual(result.cells.map((state) => state.inputs.q), [inputs.q, inputs.q]);
  }
  assert.throws(() => hw.hwEvaluateArray(modules, "muxWord", 0, { "A[0]": 0, "B[0]": 1 }), /muxWord: the input q has no value 0 or 1/);
});

test("hwSvRows: the multiplexer word's select stands beside its parameter, the cell beside its application", () => {
  const rows = hw.hwSvRows(muxSv, muxDesign, muxTexts).filter((r) => r.file === "muxWord");
  assert.equal(rows.find((r) => /^\s+input  logic q,$/.test(r.sv)).mpl, "parameter q, an input bit every cell reads");
  assert.equal(rows.find((r) => /muxGate muxGate_1 \(\.q\(q\)/.test(r.sv)).mpl, "(muxGate[i0,i1,q,a,b,c])");
  // The gate's own select is a port of a module of bits, read as such.
  const gate = hw.hwSvRows(muxSv, muxDesign, muxTexts).filter((r) => r.file === "muxGate");
  assert.equal(gate.find((r) => /^\s+input  logic q,$/.test(r.sv)).mpl, "parameter q, an input");
});

// Ladder 2's subtractor as the compiler writes it: a structure of arrays, NOT B into the inner word E, then the ripple
// carry of A and E with its carry in tied to 1.
const subDesign = JSON.parse(read("subtractor.hw.json"));
const subSv = read("subtractor.sv");
const subTexts = Object.fromEntries(["subtractor", "notWord", "notGate", "rippleCarry", "fullAdder", "xorGate", "andGate",
  "orGate"].map((n) => [n, fs.readFileSync(path.join(root, "files", "definitions", `${n}.mpl`), "utf8").replace(/\r\n/g, "\n")]));

test("hwEvaluateWords: the subtractor gives A - B and its carry out, through its inner word", () => {
  const modules = hw.hwModuleMap(subDesign), top = modules.get("subtractor");
  assert.ok(hw.hwWordModule(top) && hw.hwWordModule(modules.get("notWord")) && !hw.hwWordModule(modules.get("notGate")));
  // The carry in, element 0 of C, is tied to 1: no switch.
  assert.deepEqual(hw.hwArrayInputs(top, 1), ["A[0]", "A[1]", "B[0]", "B[1]"]);
  for (let a = 0; a < 4; a++) {
    for (let b = 0; b < 4; b++) {
      const inputs = { "A[0]": a & 1, "A[1]": a >> 1, "B[0]": b & 1, "B[1]": b >> 1 };
      const result = hw.hwEvaluateWords(modules, "subtractor", 1, inputs);
      assert.equal(result.values["D[0]"] + 2 * result.values["D[1]"], (a - b + 4) % 4, `${a} - ${b}`);
      assert.equal(result.values["C[2]"], a >= b ? 1 : 0, `${a} >= ${b}`);
      assert.deepEqual([result.values["E[0]"], result.values["E[1]"], result.values["C[0]"]], [1 - (b & 1), 1 - (b >> 1), 1]);
      assert.deepEqual(Object.keys(result.instances), ["notWord_1", "rippleCarry_1"]);
      assert.equal(result.cells, null);
    }
  }
  const array = hw.hwEvaluateWords(modules, "rippleCarry", 0, { "A[0]": 1, "B[0]": 1, "C[0]": 1 });
  assert.deepEqual([array.values["S[0]"], array.values["C[1]"], array.instances], [1, 1, null]);
  assert.throws(() => hw.hwEvaluateWords(modules, "notGate", 1, {}), /notGate is no module of words/);
  assert.throws(() => hw.hwEvaluateWords(modules, "subtractor", 1, { "A[0]": 0 }), /subtractor: the input A\[1\] has no value/);
  const stuck = copy(subDesign);
  stuck.modules.find((m) => m.name === "subtractor").instances[0].connections.A = "E";
  const inputs = { "A[0]": 0, "A[1]": 0, "B[0]": 0, "B[1]": 0 };
  assert.throws(() => hw.hwEvaluateWords(hw.hwModuleMap(stuck), "subtractor", 1, inputs), /the instances notWord_1, rippleCarry_1 wait/);
});

test("hwSvRows: a structure of arrays' top index, inner word and instances stand beside the MPL", () => {
  const rows = hw.hwSvRows(subSv, subDesign, subTexts).filter((r) => r.file === "subtractor");
  assert.equal(rows.find((r) => /parameter int n = 0/.test(r.sv)).mpl, "parameter n, the top index, passed on to every instance");
  assert.equal(rows.find((r) => /logic \[n:0\] E;/.test(r.sv)).element, "(>[E]");
  assert.equal(rows.find((r) => /rippleCarry #\(\.n\(n\)\) rippleCarry_1/.test(r.sv)).mpl, "(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])");
  assert.equal(rows.find((r) => /output logic \[n\+1:1\] C,/.test(r.sv)).mpl, "parameter C, an output word: its elements n+1:1");
  const ghost = subSv.replace("notWord_1 (", "notWord_9 (");
  assert.throws(() => hw.hwSvRows(ghost, subDesign, subTexts), /subtractor has no instance notWord_9/);
});

// Ladder 2's left shift and barrel-shifter stage as the compiler writes them: a wiring array, and a structure of the
// shift and the multiplexer word.
const bsDesign = JSON.parse(read("bsStage.hw.json"));
const bsSv = read("bsStage.sv");
const bsTexts = Object.fromEntries(["bsStage", "shiftLeft", "muxWord", "muxGate"].map((n) =>
  [n, fs.readFileSync(path.join(root, "files", "definitions", `${n}.mpl`), "utf8").replace(/\r\n/g, "\n")]));

test("hwEvaluateWiring: the left shift moves A up by k and fills zeros, at every shift amount", () => {
  const modules = hw.hwModuleMap(bsDesign), shift = modules.get("shiftLeft");
  assert.ok(hw.hwWordModule(shift));
  assert.deepEqual(hw.hwArrayInputs(shift, 3), ["A[0]", "A[1]", "A[2]", "A[3]"]);
  for (let k = 0; k <= 5; k++) {
    for (let a = 0; a < 16; a++) {
      const inputs = Object.fromEntries([0, 1, 2, 3].map((j) => [`A[${j}]`, (a >> j) & 1]));
      const result = hw.hwEvaluateWords(modules, "shiftLeft", 3, inputs, k);
      const s = [0, 1, 2, 3].reduce((sum, j) => sum + (result.values[`S[${j}]`] << j), 0);
      assert.equal(s, (a << k) & 15, `${a} << ${k}`);
      assert.equal(result.clauses.length, 2);
    }
  }
  const one = hw.hwEvaluateWiring(modules, "shiftLeft", 3, 1, { "A[0]": 1, "A[1]": 0, "A[2]": 0, "A[3]": 1 });
  assert.deepEqual(one.clauses, [["S[0] = 0"], ["S[1] = A[0]", "S[2] = A[1]", "S[3] = A[2]"]]);
  assert.throws(() => hw.hwEvaluateWiring(modules, "muxWord", 3, 1, {}), /muxWord is no wiring array/);
  const twice = copy(bsDesign);
  twice.modules.find((m) => m.name === "shiftLeft").clauses[0].conditions = [];
  assert.throws(() => hw.hwEvaluateWiring(hw.hwModuleMap(twice), "shiftLeft", 3, 1, one.values), /S\[1\] is set twice/);
});

test("hwEvaluateWords: the barrel-shifter stage gives A or A << k by its select q", () => {
  const modules = hw.hwModuleMap(bsDesign), top = modules.get("bsStage");
  assert.deepEqual(hw.hwArrayInputs(top, 3), ["q", "A[0]", "A[1]", "A[2]", "A[3]"]);
  for (const q of [0, 1]) {
    for (let a = 0; a < 16; a++) {
      const inputs = Object.assign({ q }, Object.fromEntries([0, 1, 2, 3].map((j) => [`A[${j}]`, (a >> j) & 1])));
      const result = hw.hwEvaluateWords(modules, "bsStage", 3, inputs, 2);
      const t = [0, 1, 2, 3].reduce((sum, j) => sum + (result.values[`T[${j}]`] << j), 0);
      const muxGate = modules.get("muxGate");
      const shifted = (a << 2) & 15;
      // The multiplexer word's cells give, per element, a when q is 0 and b when q is 1 (its truth table decides).
      const pick = hw.hwEvaluateModule(modules, "muxGate", { q: 1, a: 0, b: 1 }).outputs.c;
      assert.equal(t, (q === pick ? shifted : a), `q = ${q}, A = ${a}`);
      assert.ok(muxGate && result.instances.shiftLeft_1 && result.instances.muxWord_1);
    }
  }
});

test("hwSvRows: a wiring array's loops, conditions and assigns stand beside its clauses", () => {
  const rows = hw.hwSvRows(bsSv, bsDesign, bsTexts).filter((r) => r.file === "shiftLeft");
  const clauses = bsDesign.modules.find((m) => m.name === "shiftLeft").clauses;
  assert.equal(rows.find((r) => /parameter int k = 0/.test(r.sv)).mpl, "parameter k, the shift amount");
  assert.equal(rows.find((r) => /parameter int n = 0/.test(r.sv)).mpl, "parameter n, the top index: each clause's loop runs over 0..n");
  assert.equal(rows.find((r) => /gen_S_2$/.test(r.sv)).mpl, clauses[1].mpl);
  assert.equal(rows.find((r) => /if \(i \+ k <= n\) begin/.test(r.sv)).mpl, "(preorder[N,+,j,n])");
  assert.equal(rows.find((r) => /assign S\[i\] = 1'b0;/.test(r.sv)).mpl, "(in2[i,i0,S])");
  assert.equal(rows.find((r) => /assign S\[i \+ k\] = A\[i\];/.test(r.sv)).element, "(in2[j,a,S])");
  const ghost = bsSv.replace("gen_S_2", "gen_S_7");
  assert.throws(() => hw.hwSvRows(ghost, bsDesign, bsTexts), /shiftLeft has no clause 7/);
});

test("hwLabelInstances: each instance box of the structure drawing shows its module and its MPL", () => {
  const top = hw.hwModuleMap(bsDesign).get("bsStage");
  global.document = { createElementNS: (ns, tag) => ({ tag, attrs: {}, textContent: "",
    setAttribute(k, v) { this.attrs[k] = v; } }) };
  try {
    const boxes = {};
    for (const instance of top.instances) {
      const label = { textContent: "$paramod$0a1b\\" + instance.module };
      boxes[`cell_${instance.name}`] = { attrs: {}, children: [], label,
        querySelector: (selector) => selector === "text.nodelabel" ? label : null,
        setAttribute(k, v) { this.attrs[k] = v; }, prepend(element) { this.children.unshift(element); } };
    }
    const svg = { querySelector: (selector) => boxes[/^\[id="(.*)"\]$/.exec(selector)[1]] || null };
    hw.hwLabelInstances(svg, top);
    assert.equal(boxes.cell_shiftLeft_1.label.textContent, "shiftLeft");
    assert.equal(boxes.cell_muxWord_1.attrs["data-id"], "hw-instancebox-muxWord_1");
    assert.equal(boxes.cell_shiftLeft_1.children[0].textContent, "shiftLeft_1: (shiftLeft[N,+,i0,n,k,A,S])");
    assert.throws(() => hw.hwLabelInstances({ querySelector: () => null }, top), /has no box shiftLeft_1/);
  } finally {
    delete global.document;
  }
});

test("hwWordModule and hwEvaluateGuardedArray: guarded arrays evaluate clauses with div and lower_div", () => {
  assert.equal(hw.hwWordModule({ kind: "guarded_array" }), true);
  const guardedDesign = {
    top: "downLevel",
    modules: [
      design.modules[1], // andGate
      design.modules[2], // orGate
      {
        name: "carryCell", kind: "structural",
        ports: [{ name: "g", direction: "input" }, { name: "p", direction: "input" },
          { name: "c", direction: "input" }, { name: "y", direction: "output" }],
        wires: ["t"],
        instances: [
          { name: "andGate_1", module: "andGate", connections: { a: "p", b: "c", c: "t" }, mpl: "(andGate[i0,i1,p,c,t])" },
          { name: "orGate_1", module: "orGate", connections: { a: "g", b: "t", c: "y" }, mpl: "(orGate[i0,i1,g,t,y])" },
        ],
      },
      {
        name: "downLevel", kind: "guarded_array", parameter: "n", shift: "k", modulus: "e",
        ports: [{ name: "X", direction: "input", range: "[n:0]" }, { name: "Z", direction: "input", range: "[n:0]" },
          { name: "G", direction: "input", range: "[n:0]" }, { name: "H", direction: "output", range: "[n:0]" }],
        words: [{ name: "X", high: 0, direction: "input", split: false }, { name: "Z", high: 0, direction: "input", split: false },
          { name: "G", high: 0, direction: "input", split: false }, { name: "H", high: 0, direction: "output", split: false }],
        clauses: [
          { index: "i", label: "gen_H_1", conditions: [{ kind: "div", modulus: "e", mpl: "(preorder[N,*,e,i])" }],
            target: { word: "H", shift: 0 }, value: { word: "G", shift: 0 }, mpl: "(>[i,h](in2[i,h,H])(>[](in[i,N])(>[](preorder[N,*,e,i])(in2[i,h,G]))))" },
          { index: "i", label: "gen_H_2", conditions: [{ kind: "lower_div", shift: "k", modulus: "e", mpl: "(lowerInClass[N,+,*,k,e,i])" }],
            calls: [{ name: "carryCell_1", module: "carryCell",
              connections: { g: { word: "X", shift: 0 }, p: { word: "Z", shift: 0 }, c: { word: "G", shift: -1 }, y: { word: "H", shift: 0 } },
              mpl: "(carryCell[i0,i1,x,z,g,h])" }],
            mpl: "(>[i,h](in2[i,h,H])(>[](lowerInClass[N,+,*,k,e,i])(finCell[N,i0,i1,+,*,k,e,i,X,Z,G,h])))" },
        ],
      },
    ],
  };
  const inputs = { "X[0]": 0, "X[1]": 0, "X[2]": 1, "X[3]": 0, "Z[0]": 1, "Z[1]": 1, "Z[2]": 0, "Z[3]": 1,
    "G[0]": 1, "G[1]": 0, "G[2]": 1, "G[3]": 0 };
  const result = hw.hwEvaluateWords(hw.hwModuleMap(guardedDesign), "downLevel", 3, inputs, 1, 2);
  // i=0 (div 2): H[0]=G[0]=1; i=1 (lower_div): carryCell(X[1]=0, Z[1]=1, G[0]=1)=1; i=2: H[2]=G[2]=1; i=3: carryCell(0, 1, 1)=1
  assert.deepEqual([result.values["H[0]"], result.values["H[1]"], result.values["H[2]"], result.values["H[3]"]], [1, 1, 1, 1]);
  assert.equal(result.clauses[0].length, 2);
  assert.equal(result.clauses[1].length, 2);
});

test("hwEvaluateWords, hwWordBits, hwSvRows: ladder 3 prefix networks and fast adders (ks1, ksAdder3, classLevel, bk2, bkAdder3)", () => {
  const { execFileSync } = require("node:child_process");
  const os = require("node:os");
  const defs = path.join(root, "files", "definitions");
  const exeWin = path.join(root, "GL_Quick_VS", "GL_Quick", "gl_quick.exe");
  const exe = fs.existsSync(exeWin) ? exeWin : path.join(root, "GL_Quick_VS", "GL_Quick", "gl_quick");
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "gl_hw_view_l3_"));
  try {
    const compile = (name) => {
      const out = path.join(tmp, name);
      execFileSync(exe, ["--compile-hardware", defs, name, out], { cwd: root });
      return {
        design: JSON.parse(fs.readFileSync(path.join(out, `${name}.hw.json`), "utf8")),
        sv: fs.readFileSync(path.join(out, `${name}.sv`), "utf8").replace(/\r\n/g, "\n"),
      };
    };

    // ks1: localparam int e = 1 + 1 must parse cleanly as 2 (never NaN).
    const ks1 = compile("ks1");
    const ks1In = Object.fromEntries([0, 1, 2, 3].flatMap((j) => [[`X[${j}]`, j === 0 ? 1 : 0], [`Z[${j}]`, 1]]));
    const ks1Res = hw.hwEvaluateWords(hw.hwModuleMap(ks1.design), "ks1", 3, ks1In);
    assert.equal(ks1Res.values["H[0]"], 1);
    assert.equal(ks1Res.values["H[1]"], 1);

    // classLevel: partial coverage produces undefined bits that hwWordBits renders as "-".
    const cls = compile("classLevel");
    const clsMap = hw.hwModuleMap(cls.design);
    const clsIn = Object.fromEntries([0, 1, 2, 3].flatMap((j) => [[`X[${j}]`, j & 1], [`Z[${j}]`, 1]]));
    const clsRes = hw.hwEvaluateWords(clsMap, "classLevel", 3, clsIn, 1, 2);
    assert.equal(clsRes.values["H[1]"], undefined);
    assert.equal(hw.hwWordBits(clsMap.get("classLevel").words.find((w) => w.name === "H"), 3, clsRes.values), "-1-0");

    // bk2: multi-stage Brent-Kung network with partial inner words schedules cleanly without waiting-cycle error.
    const bk2 = compile("bk2");
    const bk2In = Object.fromEntries([0, 1, 2, 3].flatMap((j) => [[`X[${j}]`, j === 0 ? 1 : 0], [`Z[${j}]`, 1], [`G[${j}]`, j === 0 ? 1 : 0]]));
    const bk2Res = hw.hwEvaluateWords(hw.hwModuleMap(bk2.design), "bk2", 3, bk2In, 1);
    assert.deepEqual([0, 1, 2, 3].map((j) => bk2Res.values[`H[${j}]`]), [1, 1, 1, 1]);

    // ksAdder3/6 and bkAdder3/6: exact arithmetic A + B + c == T + 2^(n+1) * H[n+1] across n=3 and sample inputs.
    for (const adderName of ["ksAdder3", "bkAdder3", "ksAdder6", "bkAdder6"]) {
      const compiled = compile(adderName);
      const map = hw.hwModuleMap(compiled.design);
      const stageName = adderName.startsWith("ks") ? `ks${adderName.slice(-1)}_1` : `bk${adderName.slice(-1)}_1`;
      for (const [a, b, c] of [[0, 0, 0], [5, 7, 0], [13, 11, 1], [15, 15, 1], [9, 6, 1]]) {
        const inputs = { c };
        for (let j = 0; j < 4; j++) {
          inputs[`A[${j}]`] = (a >> j) & 1;
          inputs[`B[${j}]`] = (b >> j) & 1;
        }
        const res = hw.hwEvaluateWords(map, adderName, 3, inputs);
        const s = [0, 1, 2, 3].reduce((acc, j) => {
          const bit = res.values[`T[${j}]`];
          assert.ok(bit === 0 || bit === 1, `${adderName}: T[${j}] = ${bit}`);
          return acc + (bit << j);
        }, 0);
        const carryOut = res.values["H[4]"];
        assert.ok(carryOut === 0 || carryOut === 1, `${adderName}: H[4] = ${carryOut}`);
        assert.equal(s + 16 * carryOut, a + b + c, `${adderName}: ${a} + ${b} + ${c}`);
        // Inner prefix stage stores its own top m = n + 1 = 4 so hwPaintArray displays all 5 bits.
        const stageInst = res.instances[stageName];
        assert.equal(stageInst.top, 4);
      }
      // hwSvRows links assign U[0] = c and assign V[0] = 1'b0 to their MPL facts.
      const mplTexts = Object.fromEntries(compiled.design.modules.map((m) => [
        m.name, fs.readFileSync(path.join(defs, `${m.name}.mpl`), "utf8").replace(/\r\n/g, "\n"),
      ]));
      const svRows = hw.hwSvRows(compiled.sv, compiled.design, mplTexts).filter((r) => r.file === adderName);
      assert.equal(svRows.find((r) => /assign U\[0\] = c;/.test(r.sv)).mpl, "(in2[i0,c,U])");
      assert.equal(svRows.find((r) => /assign V\[0\] = 1'b0;/.test(r.sv)).mpl, "(in2[i0,i0,V])");
    }

    // Unrecognized localparam expression throws rather than silently yielding NaN.
    const badLp = copy(ks1.design);
    badLp.modules.find((m) => m.name === "ks1").localparams[0].expression = "foo - bar";
    assert.throws(() => hw.hwEvaluateWords(hw.hwModuleMap(badLp), "ks1", 3, ks1In), /unsupported localparam expression/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

let failed = 0;
for (const [name, body] of tests) {
  try {
    body();
    console.log(`ok ${name}`);
  } catch (error) {
    failed += 1;
    console.log(`FAIL ${name}: ${error.stack}`);
  }
}
console.log(`${tests.length - failed} of ${tests.length} tests passed`);
process.exit(failed ? 1 : 0);
