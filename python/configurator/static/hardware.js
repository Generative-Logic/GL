/*
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.

GL MPL editor: the hardware view of the MPL shown. Compile to hardware has the server compile the MPL with
gl_quick.exe --compile-hardware and draw it with Yosys and netlistsvg (configurator/hardware.py). The view shows the
SystemVerilog beside the MPL element each line comes from, the structure and the gate drawings as a live view (a click
on an input switches it between 0 and 1, every wire shows its value, every box its active truth-table row), and the
check of the design against the theorems a run proved. The evaluation functions at the top touch no page: the node
test tests/hardware_view_test.js runs them.
*/
"use strict";

// ---------------------------------------------------------------- evaluation (no page needed)
// The modules of a gl-hardware-1 circuit description by name.
function hwModuleMap(design) { return new Map(design.modules.map((m) => [m.name, m])); }

// One module evaluated on its input values (0 or 1 each); an array of cells over words has no such values and throws.
// A truth table gives the outputs of the row whose inputs match;
// a structure evaluates its instances in the order their inputs become known, each by its own module. The compiler
// guarantees a total table and an acyclic, fully driven structure, so a missing row, an undriven output or instances
// waiting on each other throw. Returns {outputs, row (the truth table's row index, else null), nets (every port and
// wire by name), instances (per instance of a structure: module, inputs, outputs, row; null for a truth table)}.
function hwEvaluateModule(modules, name, inputs) {
  const module = modules.get(name);
  if (!module) throw new Error(`the circuit description has no module ${name}`);
  if (hwWordModule(module)) throw new Error(`${name} is a module of words; the live view computes modules of bits`);
  const ports = (direction) => module.ports.filter((p) => p.direction === direction).map((p) => p.name);
  for (const port of ports("input")) {
    if (inputs[port] !== 0 && inputs[port] !== 1) throw new Error(`${name}: the input ${port} has no value 0 or 1`);
  }
  if (module.kind === "truth_table") {
    const row = module.rows.findIndex((r) => ports("input").every((p) => r.inputs[p] === inputs[p]));
    if (row < 0) throw new Error(`${name} has no row for ${ports("input").map((p) => `${p}=${inputs[p]}`).join(", ")}`);
    const outputs = Object.assign({}, module.rows[row].outputs);
    const nets = {};
    for (const port of ports("input")) nets[port] = inputs[port];
    Object.assign(nets, outputs);
    return { outputs, row, nets, instances: null };
  }
  if (module.kind !== "structural") throw new Error(`${name}: unknown module kind ${module.kind}`);
  const nets = {};
  for (const port of ports("input")) nets[port] = inputs[port];
  const value = (connection) => (typeof connection === "number" ? connection : nets[connection]);
  const callee = (instance) => {
    const found = modules.get(instance.module);
    if (!found) throw new Error(`${name}: the instance ${instance.name} applies ${instance.module}, which has no module`);
    return found;
  };
  const instances = {};
  const pending = module.instances.slice();
  while (pending.length) {
    const index = pending.findIndex((instance) => callee(instance).ports.every((p) =>
      p.direction !== "input" || value(instance.connections[p.name]) !== undefined));
    if (index < 0) throw new Error(`${name}: the instances ${pending.map((i) => i.name).join(", ")} wait on each other`);
    const instance = pending.splice(index, 1)[0], used = callee(instance), given = {};
    for (const p of used.ports) if (p.direction === "input") given[p.name] = value(instance.connections[p.name]);
    const result = hwEvaluateModule(modules, instance.module, given);
    for (const p of used.ports) if (p.direction === "output") nets[instance.connections[p.name]] = result.outputs[p.name];
    instances[instance.name] = { module: instance.module, inputs: given, outputs: result.outputs, row: result.row };
  }
  const outputs = {};
  for (const port of ports("output")) {
    if (nets[port] === undefined) throw new Error(`${name}: no instance drives the output ${port}`);
    outputs[port] = nets[port];
  }
  for (const wire of module.wires) if (nets[wire] === undefined) throw new Error(`${name}: no instance drives the wire ${wire}`);
  return { outputs, row: null, nets, instances };
}

// The top module of a circuit description evaluated on its input values (hwEvaluateModule).
function hwEvaluate(design, inputs) { return hwEvaluateModule(hwModuleMap(design), design.top, inputs); }

// Whether a module of the circuit description is a module of words, with the top index as its parameter: an array of
// cells, a wiring array, a guarded array or a structure of arrays.
function hwWordModule(module) { return ["array", "wiring", "guarded_array", "array_structure"].includes(module.kind); }

// The ports of an array in port order as the live view lists them: {bit} for a one-bit input every cell reads (a
// multiplexer's select), {word} for a word (once, also when it has two ports: the input bit of its element 0 and the
// output word from index 1 on).
function hwArrayEntries(module) {
  const entries = [], seen = new Set(), bits = module.bits || [];
  for (const port of module.ports) {
    if (bits.includes(port.name)) { entries.push({ bit: port.name }); continue; }
    const word = module.words.find((w) => w.name === port.name || (w.split && `${w.name}_0` === port.name));
    if (!word) throw new Error(`${module.name}: the port ${port.name} is no word and no bit of the array`);
    if (!seen.has(word.name)) { seen.add(word.name); entries.push({ word }); }
  }
  return entries;
}

// The inputs of an array at a top index, in port order: every one-bit input the cells share by its name ("q"), every
// element of an input word, and element 0 of a word the cells drive from index 1 on, each named as its word element,
// "A[2]".
function hwArrayInputs(module, top) {
  const names = [];
  for (const entry of hwArrayEntries(module)) {
    if (entry.bit) { names.push(entry.bit); continue; }
    const word = entry.word;
    if (word.split) { if (word.zero === undefined) names.push(`${word.name}[0]`); }
    else if (word.direction === "input") for (let k = 0; k <= top + word.high; k++) names.push(`${word.name}[${k}]`);
  }
  return names;
}

// An array of cells over words evaluated at a top index on its inputs (0 or 1 each, hwArrayInputs). The cells are
// evaluated in the order their inputs become known, each by its own module (hwEvaluateModule); a cell's input is a word's
// element, a bit every cell reads or a constant, its output the element of its word at the cell's index or at the next
// one. Returns {values (every word element by name), cells (per
// index: inputs, outputs, row)}; a module that is no array, a missing input and cells waiting on each other throw.
function hwEvaluateArray(modules, name, top, inputs) {
  const module = modules.get(name);
  if (!module || module.kind !== "array") throw new Error(`${name} is no array in the circuit description`);
  const cell = modules.get(module.cell.module);
  if (!cell) throw new Error(`${name}: the cell ${module.cell.module} has no module`);
  const values = {};
  for (const element of hwArrayInputs(module, top)) {
    if (inputs[element] !== 0 && inputs[element] !== 1) throw new Error(`${name}: the input ${element} has no value 0 or 1`);
    values[element] = inputs[element];
  }
  const pin = (index, port) => {
    const connection = module.cell.connections[port.name];
    if (typeof connection === "number") return connection;
    if (typeof connection === "string") return values[connection];
    return values[`${connection.word}[${index + connection.offset}]`];
  };
  const cells = [], pending = [];
  for (let index = 0; index <= top; index++) pending.push(index);
  while (pending.length) {
    const at = pending.findIndex((index) => cell.ports.every((p) => p.direction !== "input" || pin(index, p) !== undefined));
    if (at < 0) throw new Error(`${name}: the cells ${pending.join(", ")} wait on each other`);
    const index = pending.splice(at, 1)[0], given = {};
    for (const p of cell.ports) if (p.direction === "input") given[p.name] = pin(index, p);
    const result = hwEvaluateModule(modules, module.cell.module, given);
    for (const p of cell.ports) {
      if (p.direction !== "output") continue;
      const connection = module.cell.connections[p.name];
      values[`${connection.word}[${index + connection.offset}]`] = result.outputs[p.name];
    }
    cells[index] = { inputs: given, outputs: result.outputs, row: result.row };
  }
  return { values, cells };
}

// A wiring array evaluated at a top index and a shift amount on its inputs (0 or 1 each, hwArrayInputs): every clause
// runs its loop over 0..top, and where its conditions hold it sets the element of its word to the element it reads or to
// its constant. An index is the loop index plus clause shift times the shift amount; a condition's side is such an index
// or a parameter, the top index or the shift amount. Returns {values (every word element by name), clauses (per clause
// the elements it set, ["S[1] = A[0]", ...])}; a module that is no wiring array, a missing input, an element set twice or
// left unset, and an element read or set outside its word throw.
function hwEvaluateWiring(modules, name, top, shift, inputs) {
  const module = modules.get(name);
  if (!module || module.kind !== "wiring") throw new Error(`${name} is no wiring array in the circuit description`);
  const values = {};
  for (const element of hwArrayInputs(module, top)) {
    if (inputs[element] !== 0 && inputs[element] !== 1) throw new Error(`${name}: the input ${element} has no value 0 or 1`);
    values[element] = inputs[element];
  }
  const clauses = module.clauses.map((clause) => {
    const set = [];
    for (let loop = 0; loop <= top; loop++) {
      const at = (term) => typeof term === "string" ? (term === module.parameter ? top : shift) : loop + term.shift * shift;
      if (!clause.conditions.every((c) => c.relation === "<" ? at(c.left) < at(c.right) : at(c.left) <= at(c.right))) continue;
      const element = at(clause.target), key = `${clause.target.word}[${element}]`;
      if (element < 0 || element > top) throw new Error(`${name}: a clause sets ${key}, outside the word`);
      if (key in values) throw new Error(`${name}: ${key} is set twice`);
      let from = clause.value;
      if (typeof clause.value === "number") values[key] = clause.value;
      else {
        from = `${clause.value.word}[${at(clause.value)}]`;
        if (!(from in values)) throw new Error(`${name}: a clause reads ${from}, outside the word`);
        values[key] = values[from];
      }
      set.push(`${key} = ${from}`);
    }
    return set;
  });
  for (const word of module.words) {
    if (word.direction !== "output") continue;
    for (let k = 0; k <= top; k++) if (!(`${word.name}[${k}]` in values)) throw new Error(`${name}: no clause sets ${word.name}[${k}]`);
  }
  return { values, clauses };
}

// A guarded array evaluated at a top index, shift amount and optional stride modulus on its inputs.
// When `allowPartial` is true (sub-instance driven by a partially covered inner word), only bits actually read by
// active clauses must be 0 or 1; top-level evaluation still validates every input bit up front.
function hwEvaluateGuardedArray(modules, name, top, shift, modulus, inputs, allowPartial = false) {
  const module = modules.get(name);
  if (!module || module.kind !== "guarded_array") throw new Error(`${name} is no guarded array in the circuit description`);
  const values = {};
  for (const element of hwArrayInputs(module, top)) {
    const val = inputs[element];
    if (val === 0 || val === 1) values[element] = val;
    else if (!allowPartial) throw new Error(`${name}: the input ${element} has no value 0 or 1`);
  }
  const driven = new Set();
  const clauses = module.clauses.map((clause) => {
    const active = [];
    for (let loop = 0; loop <= top; loop++) {
      const at = (term) => typeof term === "string" ? (term === module.parameter ? top : shift) : loop + term.shift * shift;
      const holds = clause.conditions.every((c) => {
        if (c.kind === "<") return at(c.left) < at(c.right);
        if (c.kind === "<=") return at(c.left) <= at(c.right);
        if (c.kind === "div") return modulus > 0 && (loop % modulus) === 0;
        if (c.kind === "lower_div") return shift <= loop && modulus > 0 && ((loop - shift) % modulus) === 0;
        throw new Error(`${name}: unknown guarded condition ${c.kind}`);
      });
      if (!holds) continue;
      if (clause.target) {
        const element = at(clause.target), key = `${clause.target.word}[${element}]`;
        if (element < 0 || element > top) throw new Error(`${name}: a clause sets ${key}, outside the word`);
        if (driven.has(key)) throw new Error(`${name}: ${key} is set twice`);
        driven.add(key);
        if (typeof clause.value === "number") {
          values[key] = clause.value;
          active.push(`${key} = ${clause.value}`);
        } else {
          const srcIdx = at(clause.value), from = `${clause.value.word}[${srcIdx}]`;
          if (srcIdx < 0 || srcIdx > top) throw new Error(`${name}: a clause reads ${from}, outside the word`);
          if (values[from] !== 0 && values[from] !== 1) throw new Error(`${name}: the input ${from} has no value 0 or 1`);
          values[key] = values[from];
          active.push(`${key} = ${from}`);
        }
      } else {
        for (const call of clause.calls) {
          const callee = modules.get(call.module);
          if (!callee) throw new Error(`${name}: the cell ${call.module} has no module`);
          const given = {};
          for (const p of callee.ports) {
            if (p.direction !== "input") continue;
            const conn = call.connections[p.name];
            if (typeof conn === "number") {
              given[p.name] = conn;
            } else if (typeof conn === "string") {
              if (values[conn] !== 0 && values[conn] !== 1) throw new Error(`${name}: the input ${conn} has no value 0 or 1`);
              given[p.name] = values[conn];
            } else {
              const srcIdx = at(conn), from = `${conn.word}[${srcIdx}]`;
              if (srcIdx < 0 || srcIdx > top) throw new Error(`${name}: a clause reads ${from}, outside the word`);
              if (values[from] !== 0 && values[from] !== 1) throw new Error(`${name}: the input ${from} has no value 0 or 1`);
              given[p.name] = values[from];
            }
          }
          const result = hwEvaluateModule(modules, call.module, given);
          for (const p of callee.ports) {
            if (p.direction !== "output") continue;
            const conn = call.connections[p.name];
            const dstIdx = at(conn), key = `${conn.word}[${dstIdx}]`;
            if (dstIdx < 0 || dstIdx > top) throw new Error(`${name}: a clause sets ${key}, outside the word`);
            if (driven.has(key)) throw new Error(`${name}: ${key} is set twice`);
            driven.add(key);
            values[key] = result.outputs[p.name];
            active.push(`${key} = ${call.module}(${loop})`);
          }
        }
      }
    }
    return active;
  });
  return { values, clauses };
}

// A module of words evaluated at a top index (and a shift amount / modulus) on its inputs (0 or 1 each, hwArrayInputs).
function hwEvaluateWords(modules, name, top, inputs, shift = 0, modulus = 0, allowPartial = false) {
  const module = modules.get(name);
  if (!module || !hwWordModule(module)) throw new Error(`${name} is no module of words in the circuit description`);
  if (module.kind === "array") return Object.assign(hwEvaluateArray(modules, name, top, inputs), { clauses: null, instances: null });
  if (module.kind === "wiring") return Object.assign(hwEvaluateWiring(modules, name, top, shift, inputs), { cells: null, instances: null });
  if (module.kind === "guarded_array") return Object.assign(hwEvaluateGuardedArray(modules, name, top, shift, modulus, inputs, allowPartial), { cells: null, instances: null });
  const values = {};
  for (const element of hwArrayInputs(module, top)) {
    const val = inputs[element];
    if (val === 0 || val === 1) values[element] = val;
    else if (!allowPartial) throw new Error(`${name}: the input ${element} has no value 0 or 1`);
  }
  const paramVals = { [module.parameter]: top };
  if (module.shift) paramVals[module.shift] = shift;
  if (module.modulus) paramVals[module.modulus] = modulus;
  for (const lp of module.localparams || []) {
    const expr = lp.expression.trim();
    let m;
    if (/^\d+$/.test(expr)) paramVals[lp.name] = Number(expr);
    else if (/^1\s*\+\s*1$/.test(expr)) paramVals[lp.name] = 2;
    else if ((m = /^([A-Za-z_]\w*)\s*\+\s*1$/.exec(expr))) paramVals[lp.name] = paramVals[m[1]] + 1;
    else if ((m = /^([A-Za-z_]\w*)\s*\+\s*([A-Za-z_]\w*)$/.exec(expr))) paramVals[lp.name] = paramVals[m[1]] + paramVals[m[2]];
    else if ((m = /^(\d+)\s*\*\s*([A-Za-z_]\w*)(?:\s*\+\s*(\d+))?$/.exec(expr))) {
      paramVals[lp.name] = Number(m[1]) * paramVals[m[2]] + (m[3] ? Number(m[3]) : 0);
    } else {
      throw new Error(`${name}: unsupported localparam expression ${lp.name} = ${lp.expression}`);
    }
    if (!Number.isFinite(paramVals[lp.name])) throw new Error(`${name}: localparam ${lp.name} = ${lp.expression} evaluated to ${paramVals[lp.name]}`);
  }
  for (const word of module.words) {
    if (word.zero !== undefined) values[`${word.name}[0]`] = word.zero;
    if (word.zero_bit !== undefined) values[`${word.name}[0]`] = values[word.zero_bit];
  }
  const splitBit = new Map(module.words.filter((w) => w.split).map((w) => [`${w.name}_0`, `${w.name}[0]`]));
  const baseNet = (conn) => typeof conn === "string" ? conn.replace(/\[.*\]$/, "") : conn;
  const resolveParam = (val) => {
    const out = /^\d+$/.test(String(val)) ? Number(val) : paramVals[val];
    if (!Number.isFinite(out)) throw new Error(`${name}: unresolved instance parameter value ${val}`);
    return out;
  };
  const instParams = (callee, instance) => {
    const p = instance.parameters || {};
    const cTop = p[callee.parameter] !== undefined ? resolveParam(p[callee.parameter]) : top;
    const cShift = callee.shift ? (p[callee.shift] !== undefined ? resolveParam(p[callee.shift]) : shift) : 0;
    const cMod = callee.modulus ? (p[callee.modulus] !== undefined ? resolveParam(p[callee.modulus]) : modulus) : 0;
    return [cTop, cShift, cMod];
  };
  const pinValue = (callee, instance, element) => {
    const m = /^(\w+)\[(\d+)\]$/.exec(element);
    if (!m) {
      const connection = instance.connections[element];
      return typeof connection === "number" ? connection : values[connection];
    }
    const word = callee.words.find((w) => w.name === m[1]);
    if (word.split && Number(m[2]) === 0) {
      const connection = instance.connections[`${m[1]}_0`];
      if (typeof connection === "number") return connection;
      return values[splitBit.get(connection) || connection];
    }
    return values[`${baseNet(instance.connections[m[1]])}[${m[2]}]`];
  };
  const innerNames = new Set(module.words.filter((w) => w.inner).map((w) => w.name));
  const driverOf = new Map();
  for (const instance of module.instances) {
    const callee = modules.get(instance.module);
    if (!callee) throw new Error(`${name}: the instance ${instance.name} applies ${instance.module}, which has no module`);
    for (const word of callee.words) {
      if (word.direction === "output" && !word.inner) {
        const target = baseNet(instance.connections[word.name]);
        if (innerNames.has(target)) driverOf.set(target, instance.name);
      }
    }
  }
  const instanceReads = (callee, instance) => {
    const deps = new Set();
    for (const word of callee.words) {
      if (word.inner) continue;
      if (word.direction === "input") {
        const src = baseNet(instance.connections[word.name]);
        if (driverOf.has(src)) deps.add(driverOf.get(src));
      } else if (word.split && word.zero === undefined && word.zero_bit === undefined) {
        const z = instance.connections[`${word.name}_0`];
        const src = typeof z === "string" ? baseNet(splitBit.get(z) || z) : null;
        if (src && driverOf.has(src)) deps.add(driverOf.get(src));
      }
    }
    return deps;
  };
  const instances = {}, done = new Set(), pending = module.instances.slice();
  while (pending.length) {
    const at = pending.findIndex((instance) => {
      const callee = modules.get(instance.module);
      for (const dep of instanceReads(callee, instance)) if (!done.has(dep)) return false;
      return true;
    });
    if (at < 0) throw new Error(`${name}: the instances ${pending.map((i) => i.name).join(", ")} wait on each other`);
    const instance = pending.splice(at, 1)[0], callee = modules.get(instance.module), given = {};
    const [cTop, cShift, cMod] = instParams(callee, instance);
    for (const element of hwArrayInputs(callee, cTop)) given[element] = pinValue(callee, instance, element);
    const result = hwEvaluateWords(modules, callee.name, cTop, given, cShift, cMod, true);
    for (const word of callee.words) {
      if (word.direction !== "output" || word.inner) continue;
      const target = baseNet(instance.connections[word.name]);
      for (let k = word.split ? 1 : 0; k <= cTop + word.high; k++) {
        values[`${target}[${k}]`] = result.values[`${word.name}[${k}]`];
      }
    }
    done.add(instance.name);
    instances[instance.name] = { module: instance.module, top: cTop, values: result.values };
  }
  return { values, cells: null, clauses: null, instances };
}

// A word of an array at a top index as its bits, the highest index first; uncovered bits of partial-cover guarded
// arrays show as "-".
function hwWordBits(word, top, values) {
  let bits = "";
  for (let k = top + word.high; k >= 0; k--) {
    const v = values[`${word.name}[${k}]`];
    bits += v === undefined ? "-" : String(v);
  }
  return bits;
}

// The Yosys bit of each named net of a netlist's top module (Yosys JSON: the ports and the MPL's witnesses keep their
// names in netnames). Throws for a name without exactly one bit.
function hwNetBits(netlist, top, names) {
  const module = netlist.modules[top];
  if (!module) throw new Error(`Yosys's netlist has no module ${top}`);
  const bits = {};
  for (const name of names) {
    const entry = module.netnames[name];
    if (!entry || entry.bits.length !== 1) throw new Error(`Yosys's netlist has no one-bit net ${name} in ${top}`);
    bits[name] = entry.bits[0];
  }
  return bits;
}

// The one-bit gates of Yosys's cell library, each a function of its input ports.
const HW_GATES = {
  $_BUF_: (p) => p.A, $_NOT_: (p) => 1 - p.A, $_AND_: (p) => p.A & p.B, $_NAND_: (p) => 1 - (p.A & p.B),
  $_OR_: (p) => p.A | p.B, $_NOR_: (p) => 1 - (p.A | p.B), $_XOR_: (p) => p.A ^ p.B, $_XNOR_: (p) => 1 - (p.A ^ p.B),
  $_ANDNOT_: (p) => p.A & (1 - p.B), $_ORNOT_: (p) => p.A | (1 - p.B), $_MUX_: (p) => (p.S ? p.B : p.A),
  $_NMUX_: (p) => 1 - (p.S ? p.B : p.A),
};

// A gate netlist (Yosys JSON of `synth -flatten; abc -g AND,OR,XOR`) evaluated on the top module's input values: every
// bit's value by propagation from the input ports, the constant bits "0" and "1" as themselves. A cell type outside
// HW_GATES is a defined answer (`unsupported`, no values); a loop of cells or an undriven output throws. Returns {bits
// (Map bit -> value), outputs (port -> value, null when unsupported), unsupported (the cell type or null)}.
function hwEvaluateGates(netlist, top, inputs) {
  const module = netlist.modules[top];
  if (!module) throw new Error(`the gate netlist has no module ${top}`);
  const bits = new Map();
  const value = (bit) => (bit === "0" ? 0 : bit === "1" ? 1 : bits.get(bit));
  for (const [name, port] of Object.entries(module.ports)) {
    if (port.direction !== "input") continue;
    if (port.bits.length !== 1 || (inputs[name] !== 0 && inputs[name] !== 1)) throw new Error(`the gate netlist's input ${name} has no one-bit value`);
    bits.set(port.bits[0], inputs[name]);
  }
  const cells = Object.entries(module.cells);
  const foreign = cells.find(([, cell]) => !(cell.type in HW_GATES));
  if (foreign) return { bits, outputs: null, unsupported: foreign[1].type };
  let pending = cells;
  while (pending.length) {
    const waiting = [];
    for (const [cellName, cell] of pending) {
      const given = {};
      let ready = true;
      for (const [port, connection] of Object.entries(cell.connections)) {
        if (cell.port_directions[port] !== "input") continue;
        given[port] = value(connection[0]);
        if (given[port] === undefined) { ready = false; break; }
      }
      if (!ready) { waiting.push([cellName, cell]); continue; }
      const result = HW_GATES[cell.type](given);
      for (const [port, connection] of Object.entries(cell.connections)) {
        if (cell.port_directions[port] === "output") bits.set(connection[0], result);
      }
    }
    if (waiting.length === pending.length) throw new Error(`the gate netlist's cells ${waiting.map(([n]) => n).join(", ")} wait on each other`);
    pending = waiting;
  }
  const outputs = {};
  for (const [name, port] of Object.entries(module.ports)) {
    if (port.direction !== "output") continue;
    outputs[name] = value(port.bits[0]);
    if (outputs[name] === undefined) throw new Error(`no gate drives the output ${name}`);
  }
  return { bits, outputs, unsupported: null };
}

// A truth-table row in bits, the inputs in port order, an arrow, the outputs: 01→1.
function hwRowBits(module, row) {
  const bits = (direction, values) => module.ports.filter((p) => p.direction === direction).map((p) => values[p.name]).join("");
  return `${bits("input", row.inputs)}→${bits("output", row.outputs)}`;
}

// The SystemVerilog line by line, each with the MPL element it comes from: a module's comment and header with its MPL
// file and interface line, a port with its parameter, a wire with the binder of its witness, a case item with its
// truth-table row and an instance with its application; of an array, the top index parameter, a word with its
// parameter (the input bit of a word the cells drive from index 1 on with that word's element 0), the loop with the
// cell clause's index and the cell with its application. The compiler keeps the MPL's names and order, and the circuit
// description the MPL text of every row, instance and cell, so the pairing is exact; a line that breaks it throws. `texts`
// holds the MPL files by name (line 1 the interface line). Each row: {sv, kind (file, module, port, wire, row, instance
// or null), mpl (the text shown beside the line, or null), file (the MPL the line comes from, or null), element (the MPL
// text to find in that file, or null)}.
function hwSvRows(systemverilog, design, texts) {
  const modules = hwModuleMap(design), rows = [];
  let module = null, items = 0, clause = null;
  const close = () => {
    if (module && module.kind === "truth_table" && items !== module.rows.length) {
      throw new Error(`${module.name} has ${module.rows.length} rows and ${items} case items`);
    }
  };
  for (const sv of systemverilog.replace(/\n+$/, "").split("\n")) {
    const row = { sv, kind: null, mpl: null, file: null, element: null };
    let m;
    if ((m = /^\/\/ ([A-Za-z_][A-Za-z0-9_]*)\.mpl: /.exec(sv))) {
      Object.assign(row, { kind: "file", mpl: `${m[1]}.mpl`, file: m[1] });
    } else if ((m = /^module (\w+) (?:#\(|\()$/.exec(sv))) {
      close();
      module = modules.get(m[1]);
      items = 0;
      clause = null;
      if (!module) throw new Error(`the SystemVerilog has a module ${m[1]} its circuit description lacks`);
      const line = (texts[m[1]] || "").split("\n", 1)[0].trim();
      Object.assign(row, { kind: "module", mpl: line || `${m[1]}.mpl`, file: m[1] });
    } else if (module && hwWordModule(module) && (m = /^\s+parameter int (\w+) = \d+,?$/.exec(sv))) {
      const what = m[1] === module.shift ? "the shift amount" : m[1] === module.modulus ? "the stride modulus" :
        module.kind === "array" ? `the top index: one cell for each of 0..${m[1]}` :
        (module.kind === "wiring" || module.kind === "guarded_array") ?
        `the top index: each clause's loop runs over 0..${m[1]}` : "the top index, passed on to every instance";
      Object.assign(row, { kind: "port", mpl: `parameter ${m[1]}, ${what}`, file: module.name });
    } else if (module && hwWordModule(module) && (m = /^\s+(input|output)\s+logic (?:\[([^\]]+)\] )?(\w+),?$/.exec(sv))) {
      const kind = m[1] === "input" ? "an input" : "an output";
      const split = module.words.find((w) => w.split && `${w.name}_0` === m[3]);
      const shared = (module.bits || []).includes(m[3]);
      if (!m[2] && !split && !shared) throw new Error(`${module.name}: the port ${m[3]} is no word, no element 0 of a word and no bit of the cells`);
      Object.assign(row, { kind: "port", file: module.name, mpl: m[2] ? `parameter ${m[3]}, ${kind} word: its elements ${m[2]}` :
        shared ? `parameter ${m[3]}, ${kind} bit every cell reads` : `element 0 of the parameter ${split.name}, ${kind}` });
    } else if (module && module.kind === "array" && (m = /^\s+for \(genvar (\w+) = 0; /.exec(sv))) {
      Object.assign(row, { kind: "wire", mpl: `for every index (>[${m[1]},`, file: module.name, element: `(>[${m[1]},` });
    } else if (module && module.kind === "array" && /^\s+(\w+) (\w+) \(.*\);$/.test(sv)) {
      Object.assign(row, { kind: "instance", mpl: module.cell.mpl, file: module.name, element: module.cell.mpl });
    } else if (module && (module.kind === "wiring" || module.kind === "guarded_array") && (m = /^\s+for \(genvar \w+ = 0; .* begin : gen_\w+_(\d+)$/.exec(sv))) {
      clause = module.clauses[Number(m[1]) - 1];
      if (!clause) throw new Error(`${module.name} has no clause ${m[1]} in its circuit description`);
      Object.assign(row, { kind: "wire", mpl: clause.mpl, file: module.name, element: clause.mpl });
    } else if (module && (module.kind === "wiring" || module.kind === "guarded_array") && clause && /^\s+if \(.*\) begin$/.test(sv)) {
      Object.assign(row, { kind: "wire", mpl: clause.conditions.map((c) => c.mpl).join(" "), file: module.name,
        element: clause.conditions[0].mpl });
    } else if (module && (module.kind === "wiring" || module.kind === "guarded_array") && clause && /^\s+assign \w+\[/.test(sv)) {
      const written = /\(in2\[[^\]]*\]\)(?=\)*$)/.exec(clause.mpl)[0];
      Object.assign(row, { kind: "row", mpl: written, file: module.name, element: written });
    } else if (module && module.kind === "guarded_array" && clause && (m = /^\s+(\w+) (\w+) \(.*\);$/.exec(sv))) {
      const call = (clause.calls || []).find((c) => c.name === m[2]);
      if (!call) throw new Error(`${module.name} has no guarded call ${m[2]} in its circuit description`);
      Object.assign(row, { kind: "instance", mpl: call.mpl, file: module.name, element: call.mpl });
    } else if (module && module.kind === "array_structure" && (m = /^\s+localparam int (\w+) =/.exec(sv))) {
      const lp = (module.localparams || []).find((p) => p.name === m[1]);
      if (lp) Object.assign(row, { kind: "wire", mpl: lp.mpl, file: module.name, element: lp.mpl });
    } else if (module && module.kind === "array_structure" && (m = /^\s+assign (\w+)\[0\] = /.exec(sv))) {
      const fact = (module.facts || []).find((f) => f.word === m[1]);
      if (fact) Object.assign(row, { kind: "row", mpl: fact.mpl, file: module.name, element: fact.mpl });
    } else if (module && module.kind === "array_structure" && (m = /^\s+logic \[[^\]]+\] (\w+);$/.exec(sv))) {
      Object.assign(row, { kind: "wire", mpl: `witness (>[${m[1]}]`, file: module.name, element: `(>[${m[1]}]` });
    } else if (module && module.kind === "array_structure" && (m = /^\s+(\w+) (?:#\(.*\) )?(\w+) \(.*\);$/.exec(sv))) {
      const instance = module.instances.find((i) => i.name === m[2]);
      if (!instance) throw new Error(`${module.name} has no instance ${m[2]} in its circuit description`);
      Object.assign(row, { kind: "instance", mpl: instance.mpl, file: module.name, element: instance.mpl });
    } else if (module && (m = /^\s+(input|output)\s+logic (\w+),?$/.exec(sv))) {
      Object.assign(row, { kind: "port", mpl: `parameter ${m[2]}, ${m[1] === "input" ? "an input" : "an output"}`, file: module.name });
    } else if (module && module.kind === "structural" && (m = /^\s+logic (\w+);$/.exec(sv))) {
      Object.assign(row, { kind: "wire", mpl: `witness (>[${m[1]}]`, file: module.name, element: `(>[${m[1]}]` });
    } else if (module && module.kind === "truth_table" && /^\s+\d+'b[01]+:/.test(sv)) {
      if (items >= module.rows.length) throw new Error(`${module.name} has more case items than rows`);
      const text = module.rows[items++].mpl;
      Object.assign(row, { kind: "row", mpl: text, file: module.name, element: text });
    } else if (module && module.kind === "structural" && (m = /^\s+(\w+) (\w+) \(.*\);$/.exec(sv))) {
      const instance = module.instances.find((i) => i.name === m[2]);
      if (!instance) throw new Error(`${module.name} has no instance ${m[2]} in its circuit description`);
      Object.assign(row, { kind: "instance", mpl: instance.mpl, file: module.name, element: instance.mpl });
    } else if (/^endmodule$/.test(sv)) {
      close();
      module = null;
      clause = null;
    }
    rows.push(row);
  }
  close();
  return rows;
}

// The SystemVerilog's lines (hwSvRows) in the order the view lists them: the file's header, then the module of the MPL
// compiled (the design's top), then the modules it uses, in the file's order. The file holds every module after the
// modules it instantiates, so the top comes last there; the view moves whole modules only, each from its comment line
// to the line before the next module's comment. Returns [{row, line (its line in the file, from 1), part ("header",
// "own" or "used")}]; a listing without exactly one module of the top throws.
function hwSvListing(rows, top) {
  const header = [], blocks = [];
  let block = null;
  rows.forEach((row, k) => {
    if (row.kind === "file") { block = { file: row.file, entries: [] }; blocks.push(block); }
    (block ? block.entries : header).push({ row, line: k + 1 });
  });
  const own = blocks.filter((b) => b.file === top);
  if (own.length !== 1) throw new Error(`the SystemVerilog holds ${own.length} modules of ${top}, not one`);
  const part = (entries, name) => entries.map((entry) => Object.assign(entry, { part: name }));
  return [...part(header, "header"), ...part(own[0].entries, "own"),
    ...part(blocks.filter((b) => b !== own[0]).flatMap((b) => b.entries), "used")];
}

// The cells of an array in Yosys's structure netlist: every instance of the cell module, which Yosys's for-generate
// names `<block>[<index>].<instance>`, with its index; the empty $scopeinfo cells Yosys keeps for a generate block
// carry no logic. Returns {cell name: index}; another cell of the top throws.
function hwCellIndexes(netlist, top, cellModule) {
  const module = netlist.modules[top];
  if (!module) throw new Error(`Yosys's structure has no module ${top}`);
  const indexes = {};
  for (const [name, cell] of Object.entries(module.cells)) {
    if (cell.type === "$scopeinfo") continue;
    const m = /\[(\d+)\]\.[^.[\]]+$/.exec(name);
    if (cell.type !== cellModule || !m) throw new Error(`Yosys's structure of ${top} has a cell ${name} (${cell.type}) that is no cell of the array`);
    indexes[name] = Number(m[1]);
  }
  return indexes;
}

// The first index of every word port of an array in a Yosys netlist, by the word's bits as netlistsvg names its splits
// and joins (",11,12,13,14,"): the low end of the port's range, 0 for a word of the indices 0..n ("[n:0]"), 1 for the
// output part of a word the cells drive from index 1 on ("[n+1:1]"). Returns a Map from the bits to the first index.
function hwWordStarts(netlist, module) {
  const ports = netlist.modules[module.name] && netlist.modules[module.name].ports;
  if (!ports) throw new Error(`the netlist has no module ${module.name}`);
  const starts = new Map();
  for (const port of module.ports) {
    if (!port.range) continue;   // the input bit of a split word is one bit, no word
    const low = /:(\d+)\]$/.exec(port.range);
    if (!low) throw new Error(`${module.name}: the range ${port.range} of ${port.name} has no low index`);
    if (!ports[port.name]) throw new Error(`the netlist has no port ${port.name} of ${module.name}`);
    starts.set(`,${ports[port.name].bits.join(",")},`, Number(low[1]));
  }
  return starts;
}

// A split's or join's label as an index of its word: netlistsvg counts a word's bits from 0 ("2", "0:1"); a word whose
// first index is `start` names them from there ("3", "1:2" for start 1).
function hwWordLabel(label, start) {
  const m = /^(\d+)(?::(\d+))?$/.exec(label.trim());
  if (!m) throw new Error(`netlistsvg's label ${label} names no bit of a word`);
  return m[2] === undefined ? String(Number(m[1]) + start) : `${Number(m[1]) + start}:${Number(m[2]) + start}`;
}

// The width an array is drawn at, as typed into the width control: a whole number of cells from range.least to
// range.most. Returns the reason a text is refused, or null for a width the view draws.
function hwWidthProblem(text, range) {
  const value = String(text).trim();
  if (/^\d+$/.test(value) && Number(value) >= range.least && Number(value) <= range.most) return null;
  return `Width ${value || "(empty)"} refused: the view draws an array at ${range.least} to ${range.most} cells, a whole ` +
    "number. Nothing was compiled.";
}

// The run whose theorems the check reads at first, chosen as the run page chooses its first run: the run the run page
// shows (`remembered`) when it works on this folder, else run main when it does, else the first in the page's order;
// null without a run.
function hwPickRun(runs, remembered) {
  if (runs.includes(remembered)) return remembered;
  return runs.includes("main") ? "main" : (runs.length ? runs[0] : null);
}

// The place of an MPL element in a file's text, whitespace aside: the element as the circuit description quotes it
// (without whitespace) searched in the text with its whitespace taken out. Returns {start, end} offsets into the text, or
// null when the text no longer holds it (the MPL changed since the compile).
function hwFindElement(text, element) {
  const offsets = [];
  let stripped = "";
  for (let i = 0; i < text.length; i++) {
    if (!/\s/.test(text[i])) { stripped += text[i]; offsets.push(i); }
  }
  const at = stripped.indexOf(element);
  if (!element || at < 0) return null;
  return { start: offsets[at], end: offsets[at + element.length - 1] + 1 };
}

// The place in the MPL an error line of the compiler names: its definition (`error <Definition>: …`) and the longest
// MPL element the message quotes that the definition's text holds (an application, a row, a body); the definition alone
// when it quotes none it holds. Returns {file, element (or null)}, or null when the line names no MPL of `texts`.
function hwErrorPlace(line, texts) {
  const m = /^\[compile-hardware\] error ([A-Za-z_][A-Za-z0-9_]*): (.*)$/.exec(line);
  if (!m || !(m[1] in texts)) return null;
  const message = m[2], quoted = [];
  for (let i = 0; i < message.length; i++) {
    if (message[i] !== "(") continue;
    for (let j = i, depth = 0; j < message.length; j++) {
      if (message[j] === "(") depth += 1;
      else if (message[j] === ")" && --depth === 0) { quoted.push(message.slice(message[i - 1] === "!" ? i - 1 : i, j + 1)); break; }
    }
  }
  quoted.sort((x, y) => y.length - x.length);
  const element = quoted.find((text) => text.includes("[") && hwFindElement(texts[m[1]], text));
  return { file: m[1], element: element || null };
}

// The top bar's status after Compile to hardware of the MPL `name`, from the compile's answer (`out`, as
// /api/hardware/compile gives it): [text, kind]. A compiled design names its modules and its width. A refused one is
// read from the compiler's line (`[compile-hardware] error <Definition>: <message>`): a specification is said to be one,
// a statement about circuits and no circuit, so there is nothing to compile (the MPL itself, or an MPL it uses); any
// other refusal points to the compiler's line, which the view shows.
const HW_SPECIFICATION = "is a specification, a statement about circuits, not a circuit";
function hwCompileStatus(name, out) {
  if (out.compiled) {
    const count = out.design.modules.length;
    return [`Compiled ${name} to hardware: ${count} module${count === 1 ? "" : "s"}` +
      (out.width === null ? "" : `, drawn at ${out.width} cells`) +
      (out.tools.ready ? "" : " — the drawings need the tools named below"), out.tools.ready ? "ok" : "error"];
  }
  const m = /^\[compile-hardware\] error ([A-Za-z_][A-Za-z0-9_]*): (.*)$/.exec(out.line);
  if (!m) throw new Error(`hwCompileStatus: the compiler's line of ${name} is no error line: ${out.line}`);
  const [, refused, message] = m;
  if (message.startsWith(`${refused} ${HW_SPECIFICATION}`)) {
    return [refused === name ? `${name} ${HW_SPECIFICATION}: there is nothing to compile to hardware` :
      `${name} does not compile to hardware: it uses ${refused}, which ${HW_SPECIFICATION}`, "error"];
  }
  return [`${name} does not compile to hardware: the compiler's line says why`, "error"];
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { hwModuleMap, hwEvaluateModule, hwEvaluate, hwWordModule, hwArrayEntries, hwArrayInputs, hwEvaluateArray,
    hwEvaluateWiring, hwEvaluateGuardedArray, hwEvaluateWords, hwWordBits, hwNetBits,
    hwEvaluateGates, hwRowBits, hwSvRows, hwSvListing, hwCellIndexes, hwWordStarts, hwWordLabel, hwWidthProblem, hwPickRun,
    hwFindElement, hwErrorPlace, hwCompileStatus, hwLabelInstances };
}

// ---------------------------------------------------------------- the view's state
// Per MPL: whether its hardware view is shown, the last compile's answer, the live view's inputs, the width an array
// is drawn at (the width control's), the last check.
const HW = { views: {}, tools: null, toolsAsked: false, toolsError: null, busy: 0, timer: null };
const HW_NS = "http://www.w3.org/2000/svg";
const HW_NETLISTSVG = "https://github.com/nturley/netlistsvg";
const HW_SCALE = 1.7;   // the drawings at 1.7 times netlistsvg's size, within the card's width

function hwState(name) {
  if (!HW.views[name]) {
    HW.views[name] = { shown: false, result: null, error: null, inputs: {}, check: null, checkError: null,
      compiling: false, checking: false, started: 0, run: null, snapshot: "", dom: null,
      width: E.lib.array_widths.default, widthError: null };
  }
  return HW.views[name];
}
const hwShown = (name) => !!(HW.views[name] && HW.views[name].shown);
function hwShow(name, shown) { hwState(name).shown = shown; }
// The texts of the MPLs a compile read (its design's modules): the view is stale once one of them changes.
function hwSnapshot(names) { return JSON.stringify(names.map((n) => [n, E.files[n] === undefined ? null : E.files[n]])); }
function hwModuleNames(result) { return result.compiled ? result.design.modules.map((m) => m.name) : [result.name]; }
const hwStale = (view) => !!view.result && hwSnapshot(hwModuleNames(view.result)) !== view.snapshot;
// The run whose theorems the check reads at first (hwPickRun): the run the run page shows, else main, else the first.
function hwDefaultRun() {
  let wanted = null;
  try { wanted = localStorage.getItem("gl-run"); } catch (e) { /* private window */ }
  return hwPickRun(E.runs, wanted);
}

// ---------------------------------------------------------------- help
const HW_HELP = { text: [
  "Compile to hardware turns the MPL shown into SystemVerilog, the language hardware tools read: the MPL becomes a " +
  "module of the same name, each row of a truth table one case item, each existence witness a wire, each application of " +
  "another MPL an instance. The names and their order stay as the MPL writes them, so every line of the SystemVerilog " +
  "stands beside the MPL element it comes from; a click on that element shows it in the code. An MPL the compiler cannot " +
  "translate shows the compiler's one line saying what and where instead.",
  "Yosys then draws the design twice: its structure, one box per instance as the MPL wires them, and its gates, the same " +
  "logic as AND, OR and XOR gates. In the live view a click on an input of either drawing switches it between 0 and 1; " +
  "every wire shows its value, 1 in orange and 0 in blue, and every box the row of its truth table that is active.",
  "Check runs the theorems a run proved about the design as checks of the SystemVerilog. Compile to hardware and Check " +
  "save the changes first, as Compile does. Their files go to files/hardware in the GL folder, never into the MPL folder."],
examples: ["fullAdder compiles to four modules, xorGate, andGate, orGate and fullAdder; the line xorGate xorGate_1 " +
  "(.a(a), .b(b), .c(t)); stands beside the application (xorGate[i0,i1,a,b,t]) it comes from.",
  "An application that swaps the constants, (xorGate[i1,i0,a,b,t]), shows the line [compile-hardware] error … : the " +
  "application gives the constant slot i0 of xorGate the argument i1."] };
const HW_TOOLS_HELP = { text: [
  "GL draws and checks hardware with free tools installed apart from GL: the OSS CAD Suite (Yosys, SymbiYosys, Icarus " +
  "Verilog), from https://github.com/YosysHQ/oss-cad-suite-build/releases, and netlistsvg (npm install -g netlistsvg, " +
  "with Node.js from https://nodejs.org).",
  "The suite's folder is a setting of this GL folder on this computer: Change… chooses it, an empty folder clears it. " +
  "Without the setting GL takes the folder the environment variable GL_OSS_CAD_SUITE names, else the folder of the yosys " +
  "found on the PATH. netlistsvg is found on the PATH; after installing it, start the GUI again."],
examples: ["The folder C:\\tools\\oss-cad-suite, which holds bin\\yosys.exe, bin\\sby.exe, bin\\iverilog.exe, bin\\vvp.exe and bin\\slang.exe."] };
const HW_SV_HELP = { text: [
  "The SystemVerilog the compiler wrote, read-only, each line beside the MPL element it comes from: the module header " +
  "beside the MPL's interface line, a port beside its parameter (an input port from the role input, an output port from " +
  "the unique flag), a wire beside the binder of its witness, a case item beside its row and an instance beside its " +
  "application. The constants i0 and i1 are the bits 0 and 1, never ports. A click on an MPL element shows it in the code.",
  "The MPL's own module comes first, the modules it uses follow. The file itself holds every module after the modules it " +
  "instantiates, so the MPL's own module is its last; each line keeps its number in the file."],
examples: ["The case item 2'b01: c = 1'b1; of xorGate stands beside its row !(&(=[a,i0])(&(=[b,i1])(=[c,i1]))): a = 0, " +
  "b = 1 give c = 1."] };
const HW_LIVE_HELP = { text: [
  "The page computes the design as the MPL states it: each truth table gives the outputs of the row its inputs choose, " +
  "each structure passes the values along its wires. A click on an input port of a drawing, or on an input button, " +
  "switches that input between 0 and 1; every wire then shows its value — 1 in orange, 0 in blue, with a label — the " +
  "outputs show theirs, and every box of the structure shows its active row as input bits → output bits, with the row's " +
  "MPL in the table below. The gate drawing follows the same inputs through Yosys's gates and must agree.",
  "An array, such as a ripple-carry adder, has one cell for every index of its words, whatever their width. The view " +
  "draws it at the width its Width field gives (4 cells at first): Draw at this width, or Enter, compiles it again at " +
  "that width, and the drawings, the switches and the cells follow. Each cell's box in the structure drawing carries its " +
  "index, and the drawings list the bits of every word from 0 upwards."],
examples: ["fullAdder with a = 1, b = 1, c = 0: t = 0, u = 1, v = 0, so x = 0 and y = 1, and 1 + 1 + 0 = 0 + 2 · 1.",
  "rippleCarry at width 8: the words A and B have the elements 0 to 7, the carry C the elements 1 to 8, and the boxes " +
  "fullAdder 0 to fullAdder 7 add them bit by bit."] };
const HW_CHECK_HELP = { text: [
  "Check translates every theorem the chosen run proved about this design into a check of the SystemVerilog and runs " +
  "it: SymbiYosys proves it for every input, Icarus Verilog runs it on every input row. SymbiYosys then proves the gate " +
  "drawing's netlist equivalent to the SystemVerilog, and every truth-table output is flipped once, in a copy of the " +
  "design, to see that some check catches it. A theorem that says something else than a fact about single bits of this " +
  "design, for example one about words, is listed as not checked, with the reason; it does not count against the design.",
  "The theorems come from the run's theorems files: theorems.txt in the view of every branch of the run's tree " +
  "(files/runs/<run>/proof_graphs/<tip>/), which the run writes when it finishes the branch, each theorem once. They " +
  "are proved about the MPLs as they were when the run ran; only a run on this MPL folder proves theorems about these " +
  "definitions. At first the run the run page shows is chosen, else run main, else the first run on this folder. A " +
  "theorem's proof link opens its page in the run's proof " +
  "book; a branch that is out of date is in no book, so its theorems have no link. A check takes from half a minute to a few minutes."],
examples: ["fullAdder with run main's theorems: those about single bits pass SymbiYosys and Icarus, the others are listed as not " +
  "checked, the netlist is equivalent, 12 of 12 flipped rows are caught."] };

// ---------------------------------------------------------------- actions
// Compile to hardware: save the changes (as Compile does), have the server compile the MPL and draw it, show the view.
async function compileToHardware(name) {
  if (!name || isConj(name) || isAtomicTab(name)) { setStatus("Open an MPL to compile it to hardware", "error"); return; }
  const view = hwState(name);
  view.shown = true;
  if (unsaved() && !(await save())) { render(); return; }
  view.compiling = true; view.error = null; HW.busy += 1;
  render();
  try {
    const out = await api("POST", "/api/hardware/compile", { path: E.path, name, width: view.width });
    hwTakeCompile(view, out);
    view.check = null; view.checkError = null;   // a check belongs to the compile it made
    setStatus(...hwCompileStatus(name, out));
  } catch (e) {
    view.error = e.message;
    setStatus("Not compiled to hardware: " + e.message, "error");
  }
  view.compiling = false; HW.busy -= 1;
  render();
}
// A compile's answer becomes the view's: its snapshot, the width an array was drawn at, and the inputs kept by name
// (new inputs start at 0).
function hwTakeCompile(view, out) {
  view.result = out; view.error = null; view.snapshot = hwSnapshot(hwModuleNames(out)); HW.tools = out.tools;
  if (out.width !== null) view.width = out.width;
  const inputs = {};
  if (out.compiled) {
    const top = hwModuleMap(out.design).get(out.design.top);
    for (const element of hwWordModule(top) ? hwArrayInputs(top, out.parameters[top.parameter]) : []) {
      inputs[element] = view.inputs[element] === 1 ? 1 : 0;
    }
    for (const port of hwWordModule(top) ? [] : top.ports) {
      if (port.direction === "input") inputs[port.name] = view.inputs[port.name] === 1 ? 1 : 0;
    }
  }
  view.inputs = inputs;
}
// Check: save, compile again and check the design against the chosen run's theorems (server: hardware.check_view).
async function checkHardware(name) {
  const view = hwState(name);
  if (!view.run) return;
  if (unsaved() && !(await save())) { render(); return; }
  view.checking = true; view.checkError = null; view.started = Date.now(); HW.busy += 1;
  render();
  clearInterval(HW.timer);
  HW.timer = setInterval(() => {
    const button = document.querySelector("[data-id=hw-check-button]");
    if (button) button.textContent = `Checking… ${Math.round((Date.now() - view.started) / 1000)} s`;
  }, 1000);
  try {
    const out = await api("POST", "/api/hardware/check", { path: E.path, name, run: view.run, width: view.width });
    hwTakeCompile(view, out.compiled);
    view.check = out;
    setStatus(out.message ? `Not checked: ${out.message}` : out.passed ? `Checked ${name} against run ${out.run}: everything checked passes` :
      `Checked ${name} against run ${out.run}: not everything passes — see the check`, out.passed ? "ok" : "error");
  } catch (e) {
    view.checkError = e.message;
    setStatus("Not checked: " + e.message, "error");
  }
  clearInterval(HW.timer); HW.timer = null;
  view.checking = false; HW.busy -= 1;
  render();
}
// The live view's input switch: one input flips, the drawings and tables follow.
function hwToggle(name, port) {
  const view = hwState(name);
  view.inputs[port] = view.inputs[port] === 1 ? 0 : 1;
  hwPaint(name);
}
// The width control of an array: a whole number of cells within the range compiles the array again at that width, and
// the drawings, the switches and the cells follow; any other value is refused in the page with the reason (hwWidthProblem)
// and nothing is compiled.
async function hwSetWidth(name, text) {
  const view = hwState(name), problem = hwWidthProblem(text, E.lib.array_widths);
  view.widthError = problem;
  if (problem) { setStatus(problem, "error"); render(); return; }
  view.width = Number(String(text).trim());
  await compileToHardware(name);
}
// A click on an MPL element beside the SystemVerilog: the MPL's code, the element selected.
function hwShowElement(file, element) {
  hwShow(file, false);
  if (!(file in E.files)) { setStatus(`${file}.mpl is not in this folder any more`, "error"); return; }
  if (!element) { openTab(file, 1, 1); return; }
  const place = hwFindElement(E.files[file], element);
  if (!place) { openTab(file); setStatus(`${file}.mpl no longer holds ${element}: Compile to hardware again`, "error"); return; }
  const before = E.files[file].slice(0, place.start), line = before.split("\n").length;
  openTab(file, line, place.start - before.lastIndexOf("\n"));
  editor.ta.setSelectionRange(place.start, place.end);
  paint();
}
// Change… of the OSS CAD Suite folder: saved as this GL folder's setting (server: hardware.set_suite_folder); a view with
// a compiled design compiles again so its drawings come.
function hwToolsDialog() {
  const f = folderField("hw-suite-folder", (HW.tools && HW.tools.suite.source === "setting" && HW.tools.suite.folder) || "", false);
  dialog("OSS CAD Suite folder", [f.row, explainBlock(HW_TOOLS_HELP, "hardware-tools-dialog")], async () => {
    try {
      HW.tools = await api("POST", "/api/hardware/tools", { suite: f.field.value });
      HW.toolsError = null;
      setStatus(HW.tools.suite.problem ? "The OSS CAD Suite setting is cleared" : `The OSS CAD Suite is ${HW.tools.suite.folder}`,
        HW.tools.suite.problem ? "error" : "ok");
    } catch (e) {
      HW.toolsError = e.message;
      setStatus("Not set: " + e.message, "error");
      render();
      return;
    }
    const name = E.active;
    if (name && hwShown(name) && HW.views[name].result && HW.views[name].result.compiled) await compileToHardware(name);
    else render();
  }, { label: "Use this folder", cls: "primary" });
}

// ---------------------------------------------------------------- the view
// The hardware view of one MPL: its head (the compiler's line, the files, the tools), then, for a compiled design, the
// SystemVerilog beside its MPL, the live view and the check.
function hardwareView(name) {
  const view = hwState(name);
  if (!view.run || !E.runs.includes(view.run)) view.run = hwDefaultRun();
  if (!HW.tools && !HW.toolsAsked) {
    HW.toolsAsked = true;
    api("GET", "/api/hardware/tools").then((tools) => { if (!HW.tools) { HW.tools = tools; if (hwShown(E.active)) render(); } })
      .catch((e) => setStatus(e.message, "error"));
  }
  const parts = [hwHead(name, view)];
  if (view.result && view.result.compiled) parts.push(hwSvCard(name, view), hwLiveCard(name, view), hwCheckCard(name, view));
  const root = h("div", { class: "hw-view", "data-id": "hardware-view" }, ...parts);
  if (view.result && view.result.compiled && view.dom) hwPaint(name);
  return root;
}
// A message's addresses as links (the tools' download pages).
function hwLinked(text) {
  return text.split(/(https:\/\/[^\s),]+)/).map((part, k) => (k % 2 ? h("a", { href: part, target: "_blank", rel: "noopener" }, part) : part));
}
function hwHead(name, view) {
  const result = view.result, tools = (result && result.tools) || HW.tools;
  // The definition in common notation, as its Definition view shows it, above the circuit it compiles to.
  const items = [...headed("h3", `Hardware of ${name}`, HW_HELP, "hardware-intro"),
    commonNotation(`hw-common-${name}`, E.check && E.check.mpls[name] ? E.check.mpls[name].common : null, notationPending(name))];
  if (view.compiling) items.push(h("p", { class: "muted", "data-id": "hw-compiling" }, "Compiling to hardware…"));
  if (view.error) items.push(h("div", { class: "error-box", "data-id": "hw-failure" }, view.error));
  if (!result && !view.compiling && !view.error) {
    items.push(h("p", { class: "lead", "data-id": "hw-prompt" }, `Compile to hardware compiles ${name} into SystemVerilog and ` +
      "draws it; the live view and the check against the proved theorems follow."));
  }
  if (result && result.compiled) {
    items.push(h("p", { class: "hw-line mono", "data-id": "hw-line" }, result.line),
      h("p", { class: "muted small-text", "data-id": "hw-output" }, "Files: ", h("code", {}, result.output)));
    if (result.round_trip) items.push(hwRoundTrip(result.round_trip));
  } else if (result) {
    const place = hwErrorPlace(result.line, E.files);
    items.push(h("div", { class: "error-box mono", "data-id": "hw-error" }, result.line), place ? h("p", { class: "small-text" },
      h("a", { "data-id": "hw-error-place", onclick: () => hwShowElement(place.file, place.element) },
        place.element ? `Show ${place.element} in ${place.file}.mpl` : `Show ${place.file}.mpl`)) : null);
  }
  if (result) {
    if (hwStale(view)) {
      items.push(h("p", { class: "load-notice", "data-id": "hw-stale" }, `${name} or an MPL it uses changed since this ` +
        "compile: Compile to hardware again."));
    }
  }
  items.push(hwToolsLine(tools));
  return h("div", { class: "card hw-head" }, ...items);
}
// The reverse compilation of the compiled circuit: it must come back, through GL's own compiler, as the
// definitions of its own names; otherwise one line per module says what it came back as.
function hwRoundTrip(trip) {
  if (trip.passed) {
    return h("p", { class: "hw-summary pass small-text", "data-id": "hw-round-trip", "data-passed": "true" },
      "Reverse compilation: the circuit comes back as these definitions, module by module.");
  }
  return h("div", { class: "error-box", "data-id": "hw-round-trip", "data-passed": "false" },
    h("p", {}, "Reverse compilation: the circuit does not come back as these definitions."),
    ...trip.lines.map((line) => h("p", { class: "mono small-text" }, line)));
}
function hwToolsLine(tools) {
  const change = h("button", { type: "button", class: "small", "data-id": "hw-tools-change", onclick: hwToolsDialog }, "Change…");
  if (!tools) return h("p", { class: "muted", "data-id": "hw-tools" }, "Looking for the hardware tools… ", change);
  const suite = tools.suite, svg = tools.netlistsvg, e = explanation(HW_TOOLS_HELP.text, HW_TOOLS_HELP.examples, "hardware-tools");
  return h("div", { class: "hw-tools-box" },
    h("p", { class: "hw-tools", "data-id": "hw-tools" }, "OSS CAD Suite: ",
      suite.folder ? h("code", { "data-id": "hw-suite-folder-shown" }, suite.folder) : h("span", { class: "muted" }, "not set"),
      suite.from ? ` (${suite.from})` : "", " · netlistsvg: ",
      svg.program ? h("code", {}, svg.program) : h("span", { class: "muted" }, "not installed"), " ", change, " ", e.button),
    e.box,
    suite.problem ? h("div", { class: "error-box", "data-id": "hw-suite-problem" }, ...hwLinked(suite.problem)) : null,
    svg.problem ? h("div", { class: "error-box", "data-id": "hw-netlistsvg-problem" }, ...hwLinked(svg.problem)) : null,
    HW.toolsError ? h("div", { class: "error-box", "data-id": "hw-tools-error" }, HW.toolsError) : null);
}
// The SystemVerilog beside its MPL: the MPL's own module first, the modules it uses after it (hwSvListing); each line
// keeps its number in the file.
function hwSvCard(name, view) {
  const result = view.result, top = result.design.top;
  const listing = hwSvListing(hwSvRows(result.systemverilog, result.design, E.files), top);
  const used = listing.some((entry) => entry.part === "used");
  const body = [];
  listing.forEach(({ row, line, part }, k) => {
    if (part === "used" && listing[k - 1].part !== "used") {
      body.push(h("tr", { class: "hw-sv-part" }, h("td", { colspan: "3", "data-id": "hw-sv-used" },
        `The modules ${top} uses, which the file holds before it, each after the modules it instantiates`)));
    }
    body.push(hwSvLine(row, line, k));
  });
  return h("div", { class: "card", "data-id": "hw-sv-card" }, ...headed("h3", "SystemVerilog beside its MPL", HW_SV_HELP, "hardware-sv"),
    used ? h("p", { class: "muted small-text", "data-id": "hw-sv-order" }, `${top}'s own module comes first; the file ` +
      `${top}.sv holds it last, after the modules it uses. The numbers are the lines of the file.`) : null,
    h("div", { class: "hw-sv-scroll" }, h("table", { class: "hw-sv", "data-id": "hw-sv" },
      h("colgroup", {}, h("col", { class: "ln" }), h("col", { class: "sv" }), h("col", { class: "mpl" })),
      h("tr", {}, h("th", {}, ""), h("th", {}, "SystemVerilog (read-only)"), h("th", {}, "From the MPL")), ...body)));
}
// One line of the listing, the k-th shown: its number in the file, its SystemVerilog and the MPL element it comes from.
function hwSvLine(row, line, k) {
  return h("tr", { class: row.kind ? `hw-sv-${row.kind}` : null, "data-id": `hw-sv-${k + 1}`, "data-line": String(line) },
    h("td", { class: "ln" }, String(line)),
    h("td", { class: "sv mono" }, row.sv || " "),
    h("td", { class: "mpl mono" }, row.mpl === null ? null : row.file ? h("a", { "data-id": `hw-mpl-${k + 1}`,
      title: `Show it in ${row.file}.mpl`, onclick: () => hwShowElement(row.file, row.element) }, row.mpl) : row.mpl));
}
// The live view of a module of words: an array, or a structure of arrays. It has its top index as parameter, so the
// view shows it at the width the width control chose, the top index the answer names (`parameters`): every element of
// an input word is a switch, the output words follow (and a structure's inner words), and a table gives each cell's
// inputs, outputs and active row, or each instance's words (hwPaintArray). The drawings show the same width, each
// cell's box with its index (hwLabelCells) or each instance's box with its MPL (hwLabelInstances); their wires are not
// coloured.
function hwArrayCard(name, view, top) {
  const result = view.result, index = result.parameters[top.parameter], cells = index + 1;
  const structure = top.kind === "array_structure", wiring = top.kind === "wiring", guarded = top.kind === "guarded_array";
  const claused = wiring || guarded;
  view.dom = { array: true, toggles: {}, outputs: {}, words: {}, rows: h("tbody", {}) };
  const entries = hwArrayEntries(top).concat(structure ? top.words.filter((w) => w.inner).map((word) => ({ word })) : []);
  const lines = entries.map(({ bit, word }) => {
    if (bit) {
      return h("p", { class: "hw-io", "data-id": `hw-bit-${bit}` }, h("b", {}, `${bit} `),
        (view.dom.toggles[bit] = h("button", { type: "button", class: "small hw-toggle", "data-id": `hw-in-${bit}`,
          title: `Switch ${bit} between 0 and 1: every cell reads it`, onclick: () => hwToggle(name, bit) }, `${bit} = 0`)),
        h("span", { class: "muted" }, " every cell reads this bit"));
    }
    const elements = [];
    for (let k = index + word.high; k >= 0; k--) {
      const key = `${word.name}[${k}]`, id = `${word.name}-${k}`;
      const input = word.split ? k === 0 && word.zero === undefined && word.zero_bit === undefined : word.direction === "input";
      elements.push(input ? (view.dom.toggles[key] = h("button", { type: "button", class: "small hw-toggle", "data-id": `hw-in-${id}`,
        title: `Switch ${key} between 0 and 1`, onclick: () => hwToggle(name, key) }, `${key} = 0`))
        : (view.dom.outputs[key] = h("span", { class: "hw-out", "data-id": `hw-out-${id}` }, `${key} = 0`)));
    }
    return h("p", { class: "hw-io", "data-id": `hw-word-${word.name}` }, h("b", {}, `${word.name} `),
      word.inner ? h("span", { class: "muted" }, "(inner word) ") : null, ...elements,
      (view.dom.words[word.name] = h("span", { class: "muted mono", "data-id": `hw-word-value-${word.name}` }, "")));
  });
  const range = E.lib.array_widths;
  const field = h("input", { type: "number", class: "hw-width", min: String(range.least), max: String(range.most), step: "1",
    value: String(view.width), "data-id": "hw-width", "aria-label": `Width of ${name} in cells`, disabled: HW.busy > 0,
    onkeydown: (e) => { if (e.key === "Enter") { e.preventDefault(); hwSetWidth(name, e.target.value); } } });
  const widthBar = h("p", { class: "hw-io hw-width-bar", "data-id": "hw-width-bar" },
    h("label", {}, h("b", {}, "Width "), field, ` cells (${range.least} to ${range.most})`),
    h("button", { type: "button", class: "small", "data-id": "hw-width-apply", disabled: HW.busy > 0,
      title: "Compile the array again at this width: the drawings, the switches and the cells follow",
      onclick: () => hwSetWidth(name, field.value) }, "Draw at this width"),
    view.widthError ? h("span", { class: "error-text", "data-id": "hw-width-error" }, view.widthError) : null);
  const extraParams = [top.shift, top.modulus].filter(Boolean);
  const what = structure ? `a structure of arrays: ${top.instances.map((i) => i.module).join(", ")} over words of the ` +
    `indices 0..${top.parameter} and more, whatever ${top.parameter} is` : wiring ? `a wiring array: each of its ` +
    `${top.clauses.length} clauses sets elements of a word, for every index 0..${top.parameter} that meets its ` +
    `conditions, to an element of another word or to a constant, whatever ${top.parameter}` +
    (top.shift ? ` and ${top.shift} are` : " is") : guarded ? `a guarded array: each of its ${top.clauses.length} ` +
    `clauses instantiates cells or assigns elements for every index 0..${top.parameter} that meets its conditions, ` +
    `whatever ${[top.parameter, ...extraParams].join(", ")} ${extraParams.length ? "are" : "is"}` :
    `an array: one ${top.cell.module} for every index 0..${top.parameter}, whatever ${top.parameter} is`;
  const parts_ = structure ? "instances" : claused ? "clauses" : "cells";
  const table = structure ? h("table", { class: "grid hw-rows", "data-id": "hw-instances" },
    h("thead", {}, h("tr", {}, h("th", {}, "Instance"), h("th", {}, "MPL"), h("th", {}, "Its words"))), view.dom.rows) :
    claused ? h("table", { class: "grid hw-rows", "data-id": "hw-clauses" },
      h("thead", {}, h("tr", {}, h("th", {}, "Clause"), h("th", {}, "MPL"), h("th", {}, "Elements it sets"))), view.dom.rows) :
    h("table", { class: "grid hw-rows", "data-id": "hw-cells" },
      h("thead", {}, h("tr", {}, h("th", {}, "Index"), h("th", {}, "MPL"), h("th", {}, "Inputs"), h("th", {}, "Outputs"),
        h("th", {}, "Active row"))), view.dom.rows);
  const paramNote = (top.shift ? ` and ${top.shift} = ${result.parameters[top.shift]}` : "") +
    (top.modulus ? ` and ${top.modulus} = ${result.parameters[top.modulus]}` : "") +
    (extraParams.length ? " (the values the view shows; the round trip reads several)" : "");
  const parts = [...headed("h3", "Live view", HW_LIVE_HELP, "hardware-live"), h("p", { "data-id": "hw-array-note" },
    `${name} is ${what}. The view shows it with ${top.parameter} = ${cells - 1} (${cells} cells)` + paramNote + ", the width chosen below: a click " +
    `switches an element of an input word, the ${parts_} and the output words follow. Each ` +
    "word is also read as a number, its highest index first."), widthBar,
    ...lines, h("h4", {}, structure ? "The instances" : claused ? "The clauses" : "The cells"), table];
  if (result.diagrams) {
    const drawing = hwSvg(result.diagrams.structure_svg, `Structure of ${name}`);
    const gates = hwSvg(result.diagrams.gates_svg, `Gates of ${name}`);
    if (structure) hwLabelInstances(drawing, top);
    else if (!claused) hwLabelCells(drawing, hwCellIndexes(result.diagrams.structure, top.name, top.cell.module), top.cell.module);
    hwLabelWords(drawing, hwWordStarts(result.diagrams.structure, top));
    hwLabelWords(gates, hwWordStarts(result.diagrams.gates, top));
    parts.push(h("h4", {}, structure ? `Structure: one box per instance, each an array of ${cells} cells (the wires are not coloured)` :
      wiring ? `Structure: wires and constants only, no cell, at ${cells} elements per word (the wires are not coloured)` :
      guarded ? `Structure: guarded clauses at ${cells} elements per word (the wires are not coloured)` :
      `Structure: one box per cell, ${cells} cells, each with its index (the wires of an array are not coloured)`),
      h("div", { class: "hw-diagram", "data-id": "hw-structure" }, drawing),
      h("h4", {}, "Gates: the same logic as Yosys maps it to AND, OR and XOR"),
      h("div", { class: "hw-diagram", "data-id": "hw-gates" }, gates));
  } else {
    parts.push(h("p", { class: "muted", "data-id": "hw-no-drawings" }, "The drawings need the hardware tools named above; " +
      "the words above and the cells follow the inputs all the same."));
  }
  return h("div", { class: "card", "data-id": "hw-live-card" }, ...parts);
}
// The live view of a module of words after an input element changed: the switches, the output elements, each word as a
// number and the cells' or the instances' table.
function hwPaintArray(name) {
  const view = HW.views[name], result = view.result, dom = view.dom;
  const modules = hwModuleMap(result.design), top = modules.get(result.design.top), index = result.parameters[top.parameter];
  const evaluation = hwEvaluateWords(modules, top.name, index, view.inputs,
    top.shift ? result.parameters[top.shift] : 0, top.modulus ? result.parameters[top.modulus] : 0);
  for (const [key, button] of Object.entries(dom.toggles)) {
    button.textContent = `${key} = ${view.inputs[key]}`;
    button.classList.toggle("hw-on", view.inputs[key] === 1);
  }
  for (const [key, span] of Object.entries(dom.outputs)) {
    const val = evaluation.values[key];
    span.textContent = `${key} = ${val === undefined ? "-" : val}`;
    span.classList.toggle("hw-on", val === 1);
  }
  for (const word of top.words) {
    const bits = hwWordBits(word, index, evaluation.values);
    dom.words[word.name].textContent = bits.includes("-") ? ` ${bits}` : ` ${bits} (${parseInt(bits, 2)})`;
  }
  if (evaluation.clauses) {
    dom.rows.replaceChildren(...top.clauses.map((clause, k) => h("tr", { "data-id": `hw-clause-${k + 1}` },
      h("td", { class: "mono" }, String(k + 1)), h("td", { class: "mono" }, clause.mpl),
      h("td", { class: "mono" }, evaluation.clauses[k].length ? evaluation.clauses[k].join(", ") :
        h("span", { class: "muted" }, "none at this width")))));
    return;
  }
  if (evaluation.instances) {
    dom.rows.replaceChildren(...top.instances.map((instance) => {
      const callee = modules.get(instance.module), state = evaluation.instances[instance.name];
      const words = callee.words.filter((w) => !w.inner).map((w) => `${w.name} = ${hwWordBits(w, state.top, state.values)}`);
      return h("tr", { "data-id": `hw-instance-${instance.name}` }, h("td", { class: "mono" }, instance.name),
        h("td", { class: "mono" }, instance.mpl), h("td", { class: "mono" }, words.join(", ")));
    }));
    return;
  }
  const cell = modules.get(top.cell.module);
  const listed = (values) => Object.entries(values).map(([p, v]) => `${p} = ${v}`).join(", ");
  dom.rows.replaceChildren(...evaluation.cells.map((state, k) => h("tr", { "data-id": `hw-cell-${k}` },
    h("td", { class: "mono" }, String(k)), h("td", { class: "mono" }, top.cell.module), h("td", {}, listed(state.inputs)),
    h("td", {}, listed(state.outputs)),
    h("td", {}, state.row === null ? h("span", { class: "muted" }, "a structure: its own boxes") :
      `row ${state.row + 1}: ${cell.rows[state.row].mpl}`))));
}
function hwLiveCard(name, view) {
  const result = view.result, top = hwModuleMap(result.design).get(result.design.top);
  if (hwWordModule(top)) return hwArrayCard(name, view, top);
  const ports = (direction) => top.ports.filter((p) => p.direction === direction).map((p) => p.name);
  view.dom = { toggles: {}, outputs: {}, kinds: {}, rows: null, gatesNote: null };
  const bar = h("p", { class: "hw-io" }, h("b", {}, "Inputs "),
    ...ports("input").map((p) => (view.dom.toggles[p] = h("button", { type: "button", class: "small hw-toggle", "data-id": `hw-in-${p}`,
      title: `Switch ${p} between 0 and 1`, onclick: () => hwToggle(name, p) }, `${p} = 0`))),
    h("b", { class: "hw-out-label" }, "Outputs "),
    ...ports("output").map((p) => (view.dom.outputs[p] = h("span", { class: "hw-out", "data-id": `hw-out-${p}` }, `${p} = 0`))));
  const parts = [...headed("h3", "Live view", HW_LIVE_HELP, "hardware-live"), bar];
  const diagrams = result.diagrams;
  if (diagrams) {
    for (const kind of ["structure", "gates"]) {
      const svg = hwSvg(diagrams[`${kind}_svg`], kind === "structure" ? `Structure of ${name}` : `Gates of ${name}`);
      view.dom.kinds[kind] = hwDecorate(svg, name, view, kind);
    }
    view.dom.gatesNote = h("div", { "data-id": "hw-gates-note" });
    parts.push(h("h4", {}, "Structure: one box per instance, as the MPL wires them"),
      h("div", { class: "hw-diagram", "data-id": "hw-structure" }, view.dom.kinds.structure.svg),
      h("h4", {}, "Gates: the same logic as Yosys maps it to AND, OR and XOR"),
      h("div", { class: "hw-diagram", "data-id": "hw-gates" }, view.dom.kinds.gates.svg), view.dom.gatesNote);
  } else {
    parts.push(h("p", { class: "muted", "data-id": "hw-no-drawings" }, "The drawings need the hardware tools named above; " +
      "the inputs and outputs above and the rows below follow the inputs all the same."));
  }
  view.dom.rows = h("tbody", {});
  parts.push(h("h4", {}, "Active truth-table rows"), h("table", { class: "grid hw-rows", "data-id": "hw-rows" },
    h("thead", {}, h("tr", {}, h("th", {}, "Instance"), h("th", {}, "MPL"), h("th", {}, "Inputs"), h("th", {}, "Outputs"),
      h("th", {}, "Active row"))), view.dom.rows));
  return h("div", { class: "card", "data-id": "hw-live-card" }, ...parts);
}
// One SVG element with attributes and text.
function hwSvgElement(tag, attrs, text) {
  const el = document.createElementNS(HW_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = text;
  return el;
}
const hwById = (svg, id) => svg.querySelector(`[id="${id.replace(/["\\]/g, "\\$&")}"]`);
// netlistsvg's drawing as an element of the page: its own style block and inline colours dropped (the page's theme
// colours it, light or dark), scaled through a view box.
function hwSvg(text, label) {
  const root = new DOMParser().parseFromString(text, "image/svg+xml").documentElement;
  if (root.nodeName !== "svg") throw new Error(`netlistsvg's drawing "${label}" is no SVG`);
  const svg = document.importNode(root, true);
  for (const style of svg.querySelectorAll("style")) style.remove();
  for (const el of svg.querySelectorAll("[style]")) el.removeAttribute("style");
  const width = Number(svg.getAttribute("width")), height = Number(svg.getAttribute("height"));
  svg.setAttribute("viewBox", `0 0 ${width} ${height + 14}`);   // room for the row labels under the lowest box
  svg.removeAttribute("width"); svg.removeAttribute("height");
  svg.style.width = `${Math.round(width * HW_SCALE)}px`;
  svg.classList.add("hw-svg");
  svg.setAttribute("role", "img"); svg.setAttribute("aria-label", label);
  return svg;
}
// The cell boxes of an array's structure drawing labelled with their indexes: netlistsvg names each box after its
// module only ("fullAdder"); the label becomes "fullAdder 0", "fullAdder 1", ... (`indexes` from hwCellIndexes), with
// the cell's index in a tooltip. A box or label the drawing lacks throws.
function hwLabelCells(svg, indexes, cellModule) {
  for (const [cellName, index] of Object.entries(indexes)) {
    const cell = hwById(svg, `cell_${cellName}`);
    if (!cell) throw new Error(`netlistsvg's structure drawing has no box ${cellName}`);
    const label = cell.querySelector("text.nodelabel");
    if (!label) throw new Error(`netlistsvg's box ${cellName} has no label`);
    label.textContent = `${cellModule} ${index}`;
    cell.setAttribute("data-id", `hw-cellbox-${index}`);
    cell.prepend(hwSvgElement("title", {}, `the cell at index ${index}: ${cellModule}, instance ${cellName}`));
  }
}
// The instance boxes of a structure of arrays in its structure drawing labelled with their MPLs: Yosys names the module
// of an array it built at one width `$paramod...`, which netlistsvg shows; the label becomes the module's name, the
// tooltip the instance's MPL application. A box or label the drawing lacks throws.
function hwLabelInstances(svg, module) {
  for (const instance of module.instances) {
    const cell = hwById(svg, `cell_${instance.name}`);
    if (!cell) throw new Error(`netlistsvg's structure drawing has no box ${instance.name}`);
    const label = cell.querySelector("text.nodelabel");
    if (!label) throw new Error(`netlistsvg's box ${instance.name} has no label`);
    label.textContent = instance.module;
    cell.setAttribute("data-id", `hw-instancebox-${instance.name}`);
    cell.prepend(hwSvgElement("title", {}, `${instance.name}: ${instance.mpl}`));
  }
}
// The splits and joins of an array's drawing labelled with the indexes of their word (hwWordStarts, hwWordLabel):
// netlistsvg counts every word from 0, so the carry's output part C[n+1:1] read 0, 1, 2, … for C[1], C[2], C[3], …. A
// split or join of an inner net, which no port names, keeps netlistsvg's labels.
function hwLabelWords(svg, starts) {
  for (const group of svg.querySelectorAll('g[id^="cell_$split$"], g[id^="cell_$join$"]')) {
    const start = starts.get(group.id.replace(/^cell_\$(split|join)\$/, ""));
    if (!start) continue;   // a word from index 0, or no port's word
    for (const label of group.querySelectorAll(":scope > g > text")) label.textContent = hwWordLabel(label.textContent, start);
  }
}
// The label of a net, at the middle of its longest segment, or null for a net drawn without a segment.
function hwNetLabel(svg, bit) {
  let best = null, length = -1;
  for (const line of svg.querySelectorAll(`line.net_${bit}`)) {
    const [x1, y1, x2, y2] = ["x1", "y1", "x2", "y2"].map((a) => Number(line.getAttribute(a)));
    const l = Math.hypot(x2 - x1, y2 - y1);
    if (l > length) { best = { x1, y1, x2, y2 }; length = l; }
  }
  if (!best) return null;
  const vertical = best.x1 === best.x2;
  const label = hwSvgElement("text", { class: "hw-net-label", "data-bit": bit, x: (best.x1 + best.x2) / 2 + (vertical ? 4 : 0),
    y: (best.y1 + best.y2) / 2 + (vertical ? 3 : -3), "text-anchor": vertical ? "start" : "middle" }, "");
  svg.append(label);
  return label;
}
// The live parts of a drawing: its ports (inputs clickable, a value inside each port), the label of every net and, for
// the structure, a row label and a tooltip under every instance box.
function hwDecorate(svg, name, view, kind) {
  const result = view.result, top = hwModuleMap(result.design).get(result.design.top);
  const netlist = result.diagrams[kind], module = netlist.modules[result.design.top];
  const parts = { svg, ports: {}, nets: [], instances: {} };
  for (const port of top.ports) {
    const cell = hwById(svg, `cell_${port.name}`);
    if (!cell) throw new Error(`netlistsvg's ${kind} drawing has no port ${port.name}`);
    const input = port.direction === "input";
    const width = Number(cell.getAttributeNS(HW_NETLISTSVG, "width")), height = Number(cell.getAttributeNS(HW_NETLISTSVG, "height"));
    cell.classList.add("hw-port", input ? "hw-input" : "hw-output");
    cell.setAttribute("data-id", `hw-${kind}-port-${port.name}`);
    const value = hwSvgElement("text", { class: "hw-port-value", x: width * (input ? 0.4 : 0.6), y: height * 0.72, "text-anchor": "middle" }, "0");
    cell.append(value);
    if (input) {
      cell.setAttribute("tabindex", "0"); cell.setAttribute("role", "button");
      cell.setAttribute("aria-label", `input ${port.name}: a click switches it between 0 and 1`);
      cell.prepend(hwSvgElement("title", {}, `input ${port.name}: a click switches it between 0 and 1`));
      cell.addEventListener("click", () => hwToggle(name, port.name));
      cell.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); hwToggle(name, port.name); } });
    }
    parts.ports[port.name] = { cell, value };
  }
  if (kind === "structure") {
    const names = top.ports.map((p) => p.name).concat(top.kind === "structural" ? top.wires : []);
    const bits = hwNetBits(netlist, result.design.top, names);
    for (const net of names) parts.nets.push({ name: net, bit: bits[net], label: hwNetLabel(svg, bits[net]) });
    for (const instance of top.kind === "structural" ? top.instances : []) {
      const cell = hwById(svg, `cell_${instance.name}`);
      if (!cell) throw new Error(`netlistsvg's structure drawing has no box ${instance.name}`);
      const width = Number(cell.getAttributeNS(HW_NETLISTSVG, "width")), height = Number(cell.getAttributeNS(HW_NETLISTSVG, "height"));
      const label = hwSvgElement("text", { class: "hw-row-label", x: width / 2, y: height + 11, "text-anchor": "middle" }, "");
      const title = hwSvgElement("title", {}, "");
      cell.classList.add("hw-instance");
      cell.setAttribute("data-id", `hw-box-${instance.name}`);
      cell.prepend(title);
      cell.append(label);
      parts.instances[instance.name] = { cell, label, title };
    }
  } else {
    const bits = [...new Set(Object.values(module.netnames).map((n) => n.bits[0]).filter((b) => typeof b === "number"))];
    for (const bit of bits) parts.nets.push({ name: null, bit, label: hwNetLabel(svg, bit) });
  }
  return parts;
}
// One net's colour: the class hw-v1 or hw-v0 on its segments and junctions.
function hwPaintBit(svg, bit, value) {
  for (const el of svg.querySelectorAll(`.net_${bit}`)) {
    el.classList.toggle("hw-v1", value === 1);
    el.classList.toggle("hw-v0", value === 0);
  }
}
// The live view after an input changed: the inputs and outputs, both drawings and the active rows.
function hwPaint(name) {
  const view = HW.views[name], result = view.result, dom = view.dom;
  if (dom.array) { hwPaintArray(name); return; }
  const modules = hwModuleMap(result.design), top = modules.get(result.design.top);
  const evaluation = hwEvaluate(result.design, view.inputs);
  for (const [port, button] of Object.entries(dom.toggles)) {
    button.textContent = `${port} = ${view.inputs[port]}`;
    button.classList.toggle("hw-on", view.inputs[port] === 1);
  }
  for (const [port, span] of Object.entries(dom.outputs)) {
    span.textContent = `${port} = ${evaluation.outputs[port]}`;
    span.classList.toggle("hw-on", evaluation.outputs[port] === 1);
  }
  const ports = (parts, values) => {
    for (const [port, item] of Object.entries(parts.ports)) {
      item.value.textContent = String(values[port]);
      item.cell.classList.toggle("hw-v1", values[port] === 1);
      item.cell.classList.toggle("hw-v0", values[port] === 0);
    }
  };
  const structure = dom.kinds.structure;
  if (structure) {
    for (const net of structure.nets) {
      hwPaintBit(structure.svg, net.bit, evaluation.nets[net.name]);
      if (net.label) net.label.textContent = `${net.name}=${evaluation.nets[net.name]}`;
    }
    ports(structure, evaluation.nets);
    for (const [instance, item] of Object.entries(structure.instances)) {
      const state = evaluation.instances[instance], module = modules.get(state.module);
      item.label.textContent = state.row === null ? `→${Object.values(state.outputs).join("")}` : hwRowBits(module, module.rows[state.row]);
      item.title.textContent = state.row === null ? `${instance}: a structure of ${state.module}` :
        `${instance}: row ${state.row + 1} of ${state.module}, ${module.rows[state.row].mpl}`;
    }
  }
  const gates = dom.kinds.gates;
  if (gates) {
    const values = hwEvaluateGates(result.diagrams.gates, result.design.top, view.inputs);
    const differing = values.unsupported ? [] : Object.keys(evaluation.outputs).filter((p) => values.outputs[p] !== evaluation.outputs[p]);
    dom.gatesNote.replaceChildren(...(values.unsupported ? [h("p", { class: "muted" }, `The gate drawing holds a ${values.unsupported} ` +
      "cell, which the live view does not compute; its wires stay uncoloured.")] : differing.length ? [h("div", { class: "error-box",
      "data-id": "hw-gates-mismatch" }, `The gates give ${differing.map((p) => `${p} = ${values.outputs[p]}`).join(", ")} where the ` +
      `design gives ${differing.map((p) => `${p} = ${evaluation.outputs[p]}`).join(", ")}: a fault of the drawing's netlist; Check ` +
      "proves the two equivalent.")] : []));
    if (!values.unsupported) {
      for (const net of gates.nets) {
        const value = values.bits.get(net.bit);
        hwPaintBit(gates.svg, net.bit, value);
        if (net.label) net.label.textContent = value === undefined ? "" : String(value);
      }
      ports(gates, Object.assign({}, view.inputs, values.outputs));
    }
  }
  const link = (file, text) => h("a", { class: "mono", title: `Show it in ${file}.mpl`, onclick: () => hwShowElement(file, text) }, text);
  const words = (values) => Object.entries(values).map(([p, v]) => `${p} = ${v}`).join(", ");
  const rows = top.kind === "truth_table" ? [[result.design.top, top.name, view.inputs, evaluation.outputs, evaluation.row]]
    : top.instances.map((i) => [i.name, i.module, evaluation.instances[i.name].inputs, evaluation.instances[i.name].outputs,
      evaluation.instances[i.name].row]);
  dom.rows.replaceChildren(...rows.map(([instance, module, inputs, outputs, row]) => h("tr", { "data-id": `hw-row-${instance}` },
    h("td", { class: "mono" }, instance), h("td", { class: "mono" }, module), h("td", {}, words(inputs)), h("td", {}, words(outputs)),
    h("td", {}, row === null ? h("span", { class: "muted" }, "a structure: its own boxes") :
      [`row ${row + 1}: `, link(module, modules.get(module).rows[row].mpl)]))));
}
// The verdict of one tool on one theorem; the tool's own words and its log file in the tooltip, the rows Icarus ran
// (`showDetail`) in the cell.
function hwVerdict(result, id, showDetail) {
  return h("td", { class: `hw-verdict ${result.status}`, "data-id": id, "data-status": result.status, title: `${result.detail}\nlog: ${result.log}` },
    h("b", {}, result.status), h("span", { class: "muted" }, `${showDetail ? ` ${result.detail}` : ""} · ${result.seconds}\u00a0s`));
}
function hwCheckCard(name, view) {
  const parts = [...headed("h3", "Check against the proved theorems", HW_CHECK_HELP, "hardware-check")];
  if (!E.runs.length) {
    parts.push(h("p", { class: "muted", "data-id": "hw-no-run" }, "No run works on this MPL folder, so no run has proved theorems " +
      "about its definitions. A run on it (the run page's Menu → New run…) proves them; they are then checked here."));
  } else {
    const select = h("select", { "data-id": "hw-run", "aria-label": "Run", disabled: view.checking,
      onchange: (e) => { view.run = e.target.value; } }, ...E.runs.map((r) => h("option", { value: r, selected: r === view.run }, r)));
    const button = h("button", { type: "button", class: "primary", "data-id": "hw-check-button", disabled: HW.busy > 0,
      onclick: () => checkHardware(name) }, view.checking ? `Checking… ${Math.round((Date.now() - view.started) / 1000)} s` : "Check");
    parts.push(h("p", { class: "hw-check-bar" }, h("label", {}, "Theorems proved by run ", select), " ", button));
  }
  if (view.checkError) parts.push(h("div", { class: "error-box", "data-id": "hw-check-error" }, view.checkError));
  const check = view.check;
  if (!check) return h("div", { class: "card", "data-id": "hw-check-card" }, ...parts);
  parts.push(h("p", { class: "muted small-text", "data-id": "hw-check-of" }, `Run ${check.run}` +
    (check.files.length ? `, theorems from ${check.files.join(", ")}` : "") + (check.seconds ? `, checked in ${check.seconds} s` : "")));
  if (check.message) {
    parts.push(h("p", { class: "load-notice", "data-id": "hw-check-message" }, check.message));
    return h("div", { class: "card", "data-id": "hw-check-card" }, ...parts);
  }
  if (check.changed.length) {
    parts.push(h("p", { class: "load-notice", "data-id": "hw-changed" }, `${check.changed.map((n) => `${n}.mpl`).join(", ")} changed ` +
      `after run ${check.run} proved its theorems: they are about the MPLs as they were then. Run it again to prove them about ` +
      "the MPLs as they are."));
  }
  const rows = check.theorems.map((t, k) => h("tr", { "data-id": `hw-theorem-${k + 1}` },
    h("td", {}, String(k + 1)),
    h("td", {}, t.common ? h("div", { class: "reading", html: t.common }) : null, h("div", { class: "mono small-text hw-mpl" }, t.named)),
    ...(t.status === "unsupported" ? [h("td", { colspan: "2", class: "hw-verdict unsupported", "data-id": `hw-unsupported-${k + 1}` },
      h("b", {}, "not checked"), " ", t.reason)] : [hwVerdict(t.symbiyosys, `hw-sby-${k + 1}`, false),
      hwVerdict(t.icarus, `hw-icarus-${k + 1}`, true)]),
    h("td", {}, t.page ? h("a", { href: t.page, target: "_blank", rel: "noopener", "data-id": `hw-proof-${k + 1}`,
      title: "Its proof in the run's proof book" }, "proof") : h("span", { class: "muted" }, "no book"))));
  parts.push(h("table", { class: "grid hw-theorems", "data-id": "hw-theorems" },
    h("tr", {}, h("th", {}, "#"), h("th", {}, "Theorem"), h("th", {}, "SymbiYosys"), h("th", {}, "Icarus Verilog"), h("th", {}, "Proof")),
    ...rows));
  const equivalence = check.equivalence, mutants = check.mutants;
  parts.push(h("p", { "data-id": "hw-equivalence", "data-status": equivalence.status }, "Netlist equivalence (the gate drawing's " +
    "netlist against the SystemVerilog, SymbiYosys): ", h("b", { class: `hw-verdict ${equivalence.status}` }, equivalence.status),
    h("span", { class: "muted" }, ` ${equivalence.detail} · ${equivalence.seconds} s`)));
  parts.push(h("p", { "data-id": "hw-check-round-trip", "data-passed": String(check.round_trip.passed) },
    "Reverse compilation (the circuit back through GL's own compiler): ",
    h("b", { class: `hw-verdict ${check.round_trip.passed ? "pass" : "fail"}` },
      check.round_trip.passed ? "every module comes back as itself" : "fail"),
    check.round_trip.passed ? "" : ` — ${check.round_trip.lines.join("; ")}`));
  parts.push(h("p", { "data-id": "hw-mutants", "data-caught": String(mutants.caught), "data-total": String(mutants.total) },
    "Flipped truth-table rows caught by a check: ", h("b", { class: `hw-verdict ${mutants.caught === mutants.total ? "pass" : "fail"}` },
      `${mutants.caught} of ${mutants.total}`), mutants.missed.length ? ` — not caught: ${mutants.missed.join("; ")}` : ""));
  parts.push(h("p", { "data-id": "hw-mutants-reverse", "data-caught": String(mutants.reverse_caught),
    "data-total": String(mutants.total) }, "Flipped truth-table rows caught by reverse compilation: ",
    h("b", { class: `hw-verdict ${mutants.reverse_caught === mutants.total ? "pass" : "fail"}` },
      `${mutants.reverse_caught} of ${mutants.total}`),
    mutants.reverse_missed.length ? ` — not caught: ${mutants.reverse_missed.join("; ")}` : ""));
  const unread = check.theorems.filter((t) => t.status === "unsupported").length, read = check.theorems.length - unread;
  const readPass = !unread ? "Every theorem passes both tools" :
    `${read === 1 ? "The one theorem the tools can read passes" : `The ${read} theorems the tools can read pass`} both of them ` +
    `(${unread} ${unread === 1 ? "other is" : "others are"} marked not checked above)`;
  parts.push(h("p", { class: `hw-summary ${check.passed ? "pass" : "fail"}`, "data-id": "hw-verdict", "data-passed": String(check.passed) },
    check.passed ? readPass + ", the netlist is equivalent, the circuit reverse-compiles to these definitions and every flipped row is caught." :
      `Not everything passes: ${check.summary.join("; ")}`));
  parts.push(h("p", { class: "muted small-text", "data-id": "hw-report" }, "Report: ", h("code", {}, check.report)));
  return h("div", { class: "card", "data-id": "hw-check-card" }, ...parts);
}
// The head of an MPL's tab: the switch between its definition and its hardware view, and Compile to hardware.
function hwHeadControls(name) {
  const shown = hwShown(name);
  // Another view of the MPL starts with an empty status: the status names the last action, taken in the other view.
  const pick = (hardware) => () => { if (hwShown(name) !== hardware) { hwShow(name, hardware); setStatus(""); render(); } };
  return h("span", { class: "hw-head-controls" },
    h("span", { class: "hw-switch", role: "tablist", "aria-label": "Definition or hardware" },
      h("button", { type: "button", class: "small" + (shown ? "" : " active"), role: "tab", "aria-selected": String(!shown),
        "data-id": "view-definition", onclick: pick(false) }, "Definition"),
      h("button", { type: "button", class: "small" + (shown ? " active" : ""), role: "tab", "aria-selected": String(shown),
        "data-id": "view-hardware", onclick: pick(true) }, "Hardware")),
    h("button", { type: "button", class: "small compile-hardware", "data-id": "hardware-compile", disabled: HW.busy > 0,
      title: "Save the changes, then compile this MPL to SystemVerilog and draw it", onclick: () => compileToHardware(name) },
    "⚙ Compile to hardware"));
}
