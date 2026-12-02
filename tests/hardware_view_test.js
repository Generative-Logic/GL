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
  assert.throws(() => hw.hwSvRows(stranger, arrayDesign, arrayTexts), /the port D_0 is no word and no element 0 of a word/);
  assert.throws(() => hw.hwEvaluate(arrayDesign, {}), /rippleCarry is an array of cells over words/);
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
