/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "test_harness.hpp"
#include "../hardware/hardware_compiler.hpp"
#include "../compiler.hpp"
#include "../json.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// The hardware compiler (`gl_quick.exe --compile-hardware`): MPL truth tables
// and structures to SystemVerilog and the gl-hardware-1 JSON. Every test that
// reads files writes its own scratch MPL folder below the test tree's .debug
// folder (the working folder of the unit tests is the test tree's root).

namespace fs = std::filesystem;
using namespace gl::hardware;

namespace {

// One slot of a scratch interfaces.json entry.
struct Slot {
    std::string name;
    std::string role;
    bool unique;
};

using Files = std::vector<std::pair<std::string, std::string>>;
using Interfaces = std::vector<std::pair<std::string, std::vector<Slot>>>;
using Tree = std::unique_ptr<ce::TreeNode1, void (*)(ce::TreeNode1*)>;

// The slots of the ladder's gates (hwd_ladder.md B.2): constants i0, i1;
// inputs a, b; the unique output c.
std::vector<Slot> gateSlots() {
    return {{"i0", "", false}, {"i1", "", false}, {"a", "input", false}, {"b", "input", false}, {"c", "output", true}};
}

// The slots of the ladder's full adder (B.3): x and y unique without a role.
std::vector<Slot> fullAdderSlots() {
    return {{"i0", "", false}, {"i1", "", false}, {"a", "input", false}, {"b", "input", false},
            {"c", "input", false}, {"x", "", true}, {"y", "", true}};
}

// A two-input gate in the ladder's layout; bits[k] is c for a = k / 2, b = k % 2.
std::string gateMpl(const std::string& name, const std::array<int, 4>& bits) {
    const auto row = [&bits](int k) {
        return "!(&(=[a,i" + std::to_string(k / 2) + "])(&(=[b,i" + std::to_string(k % 2) + "])(=[c,i"
               + std::to_string(bits[static_cast<std::size_t>(k)]) + "])))";
    };
    return "(" + name + "[i0,i1,a,b,c]) :=\n!(&\n\t" + row(0) + "\n\t(&\n\t\t" + row(1) + "\n\t\t(&\n\t\t\t" + row(2)
           + "\n\t\t\t" + row(3) + "\n\t\t)\n\t)\n)\n";
}

const std::array<int, 4> kXorBits{{0, 1, 1, 0}};
const std::array<int, 4> kAndBits{{0, 0, 0, 1}};
const std::array<int, 4> kOrBits{{0, 1, 1, 1}};

// The ladder's full adder (B.3) verbatim.
const std::string kFullAdderMpl =
    "(fullAdder[i0,i1,a,b,c,x,y]) :=\n"
    "!(>[t]\n"
    "\t(xorGate[i0,i1,a,b,t])\n"
    "\t(>[u]\n"
    "\t\t(andGate[i0,i1,a,b,u])\n"
    "\t\t(>[v]\n"
    "\t\t\t(andGate[i0,i1,t,c,v])\n"
    "\t\t\t!(&(xorGate[i0,i1,t,c,x])(orGate[i0,i1,u,v,y]))\n"
    "\t\t)\n"
    "\t)\n"
    ")\n";

// The ladder's four definitions.
Files ladderFiles() {
    return {{"xorGate", gateMpl("xorGate", kXorBits)},
            {"andGate", gateMpl("andGate", kAndBits)},
            {"orGate", gateMpl("orGate", kOrBits)},
            {"fullAdder", kFullAdderMpl}};
}

Interfaces ladderInterfaces() {
    return {{"xorGate", gateSlots()}, {"andGate", gateSlots()}, {"orGate", gateSlots()}, {"fullAdder", fullAdderSlots()}};
}

// The ladder plus one more definition with its slots.
fs::path writeLadderWith(const std::string& test, const std::string& name, const std::string& text,
                         const std::vector<Slot>& slots);

// Write a scratch MPL folder: one file per definition and an interfaces.json
// with the atomic MPLs = and in3 first.
fs::path writeFolder(const std::string& test, const Files& files, const Interfaces& interfaces) {
    const fs::path folder = fs::path(".debug") / "hardware_compiler_tests" / test;
    std::error_code error;
    fs::remove_all(folder, error);
    fs::create_directories(folder);
    for (const auto& file : files) {
        std::ofstream out(folder / (file.first + ".mpl"), std::ios::binary | std::ios::trunc);
        out.write(file.second.data(), static_cast<std::streamsize>(file.second.size()));
    }
    nlohmann::ordered_json list = nlohmann::ordered_json::array();
    const auto add = [&list](const std::string& name, bool atomic, const std::vector<Slot>& slots) {
        nlohmann::ordered_json entry;
        entry["name"] = name;
        if (atomic) entry["atomic"] = true;
        nlohmann::ordered_json args = nlohmann::ordered_json::array();
        for (const Slot& slot : slots) {
            nlohmann::ordered_json arg;
            arg["name"] = slot.name;
            arg["type"] = "(1)";
            arg["combinable"] = true;
            arg["role"] = slot.role;
            arg["unique"] = slot.unique;
            args.push_back(arg);
        }
        entry["args"] = args;
        list.push_back(entry);
    };
    add("=", true, {{"1", "input", false}, {"2", "input", false}});
    add("in3", true, {{"1", "input", false}, {"2", "input", false}, {"3", "output", true}, {"4", "", false}});
    for (const auto& entry : interfaces) add(entry.first, false, entry.second);
    nlohmann::ordered_json document;
    document["format"] = "gl-interfaces-1";
    document["description"] = "Interfaces of the MPLs in this folder.";
    document["interfaces"] = list;
    const std::string text = document.dump(2);
    std::ofstream out(folder / "interfaces.json", std::ios::binary | std::ios::trunc);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    return folder;
}

fs::path writeLadderWith(const std::string& test, const std::string& name, const std::string& text,
                         const std::vector<Slot>& slots) {
    Files files = ladderFiles();
    files.emplace_back(name, text);
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back(name, slots);
    return writeFolder(test, files, interfaces);
}

// "definition: message" of a failed compilation, "compiled" otherwise.
std::string compileError(const fs::path& folder, const std::string& top) {
    const HardwareCompileResult result = compileHardware(folder, top);
    if (result.compiled) return "compiled";
    return result.errorDefinition + ": " + result.errorMessage;
}

// "definition: message" of a HardwareCompileError a call throws, "no error" otherwise.
template <typename Call>
std::string thrownError(Call call) {
    try {
        call();
    } catch (const HardwareCompileError& error) {
        return error.definition + ": " + error.message;
    }
    return "no error";
}

Tree parse(const std::string& text) {
    return Tree(ce::parseExpr(text), &ce::deleteTree);
}

// Compare two texts; on a difference print both and the first differing offset.
void assertText(const std::string& actual, const std::string& expected) {
    if (actual == expected) return;
    std::size_t offset = 0;
    while (offset < actual.size() && offset < expected.size() && actual[offset] == expected[offset]) ++offset;
    std::cerr << "[hardware_compiler] text differs at offset " << offset << "\n--- actual ---\n" << actual
              << "\n--- expected ---\n" << expected << "\n";
    ASSERT_EQ(actual, expected);
}

// The expected JSON of a ladder gate, in compact form.
std::string gateJson(const std::string& name, const std::array<int, 4>& bits) {
    std::string rows;
    for (int k = 0; k < 4; ++k) {
        if (k > 0) rows += ",";
        const std::string a = std::to_string(k / 2);
        const std::string b = std::to_string(k % 2);
        const std::string c = std::to_string(bits[static_cast<std::size_t>(k)]);
        rows += "{\"inputs\":{\"a\":" + a + ",\"b\":" + b + "},\"outputs\":{\"c\":" + c + "},\"mpl\":\"!(&(=[a,i" + a
                + "])(&(=[b,i" + b + "])(=[c,i" + c + "])))\"}";
    }
    return "{\"name\":\"" + name + "\",\"kind\":\"truth_table\",\"ports\":[{\"name\":\"a\",\"direction\":\"input\"},"
           "{\"name\":\"b\",\"direction\":\"input\"},{\"name\":\"c\",\"direction\":\"output\"}],\"rows\":["
           + rows + "]}";
}

const std::string kExpectedFullAdderSv =
    "// Generated by gl_quick.exe --compile-hardware from the MPL folder .debug/hardware_compiler_tests/full_adder\n"
    "\n"
    "// xorGate.mpl: truth table, one case item per MPL row\n"
    "module xorGate (\n"
    "    input  logic a,\n"
    "    input  logic b,\n"
    "    output logic c\n"
    ");\n"
    "    always_comb\n"
    "        case ({a, b})\n"
    "            2'b00: c = 1'b0;\n"
    "            2'b01: c = 1'b1;\n"
    "            2'b10: c = 1'b1;\n"
    "            2'b11: c = 1'b0;\n"
    "        endcase\n"
    "endmodule\n"
    "\n"
    "// andGate.mpl: truth table, one case item per MPL row\n"
    "module andGate (\n"
    "    input  logic a,\n"
    "    input  logic b,\n"
    "    output logic c\n"
    ");\n"
    "    always_comb\n"
    "        case ({a, b})\n"
    "            2'b00: c = 1'b0;\n"
    "            2'b01: c = 1'b0;\n"
    "            2'b10: c = 1'b0;\n"
    "            2'b11: c = 1'b1;\n"
    "        endcase\n"
    "endmodule\n"
    "\n"
    "// orGate.mpl: truth table, one case item per MPL row\n"
    "module orGate (\n"
    "    input  logic a,\n"
    "    input  logic b,\n"
    "    output logic c\n"
    ");\n"
    "    always_comb\n"
    "        case ({a, b})\n"
    "            2'b00: c = 1'b0;\n"
    "            2'b01: c = 1'b1;\n"
    "            2'b10: c = 1'b1;\n"
    "            2'b11: c = 1'b1;\n"
    "        endcase\n"
    "endmodule\n"
    "\n"
    "// fullAdder.mpl: structure; wires are the MPL witnesses, instances the MPL applications in order\n"
    "module fullAdder (\n"
    "    input  logic a,\n"
    "    input  logic b,\n"
    "    input  logic c,\n"
    "    output logic x,\n"
    "    output logic y\n"
    ");\n"
    "    logic t;\n"
    "    logic u;\n"
    "    logic v;\n"
    "\n"
    "    xorGate xorGate_1 (.a(a), .b(b), .c(t));\n"
    "    andGate andGate_1 (.a(a), .b(b), .c(u));\n"
    "    andGate andGate_2 (.a(t), .b(c), .c(v));\n"
    "    xorGate xorGate_2 (.a(t), .b(c), .c(x));\n"
    "    orGate orGate_1 (.a(u), .b(v), .c(y));\n"
    "endmodule\n";

std::string expectedFullAdderJson() {
    const std::string adder =
        "{\"name\":\"fullAdder\",\"kind\":\"structural\",\"ports\":["
        "{\"name\":\"a\",\"direction\":\"input\"},{\"name\":\"b\",\"direction\":\"input\"},"
        "{\"name\":\"c\",\"direction\":\"input\"},{\"name\":\"x\",\"direction\":\"output\"},"
        "{\"name\":\"y\",\"direction\":\"output\"}],"
        "\"wires\":[\"t\",\"u\",\"v\"],\"instances\":["
        "{\"name\":\"xorGate_1\",\"module\":\"xorGate\",\"connections\":{\"a\":\"a\",\"b\":\"b\",\"c\":\"t\"},"
        "\"mpl\":\"(xorGate[i0,i1,a,b,t])\"},"
        "{\"name\":\"andGate_1\",\"module\":\"andGate\",\"connections\":{\"a\":\"a\",\"b\":\"b\",\"c\":\"u\"},"
        "\"mpl\":\"(andGate[i0,i1,a,b,u])\"},"
        "{\"name\":\"andGate_2\",\"module\":\"andGate\",\"connections\":{\"a\":\"t\",\"b\":\"c\",\"c\":\"v\"},"
        "\"mpl\":\"(andGate[i0,i1,t,c,v])\"},"
        "{\"name\":\"xorGate_2\",\"module\":\"xorGate\",\"connections\":{\"a\":\"t\",\"b\":\"c\",\"c\":\"x\"},"
        "\"mpl\":\"(xorGate[i0,i1,t,c,x])\"},"
        "{\"name\":\"orGate_1\",\"module\":\"orGate\",\"connections\":{\"a\":\"u\",\"b\":\"v\",\"c\":\"y\"},"
        "\"mpl\":\"(orGate[i0,i1,u,v,y])\"}]}";
    const std::string compact = "{\"format\":\"gl-hardware-1\",\"mpl_folder\":\".debug/hardware_compiler_tests/full_adder\","
                                "\"top\":\"fullAdder\",\"modules\":["
                                + gateJson("xorGate", kXorBits) + "," + gateJson("andGate", kAndBits) + ","
                                + gateJson("orGate", kOrBits) + "," + adder + "]}";
    return nlohmann::ordered_json::parse(compact).dump(2) + "\n";
}

// A hand-built gate module: inputs a, b, output c.
HardwareModule gateModule(const std::string& name) {
    HardwareModule module;
    module.name = name;
    module.kind = ModuleKind::TruthTable;
    module.ports = {{"a", PortDirection::Input}, {"b", PortDirection::Input}, {"c", PortDirection::Output}};
    return module;
}

HardwareConnection net(const std::string& port, PortDirection direction, const std::string& name) {
    return HardwareConnection{port, direction, name, -1};
}

}  // namespace

// ---------------------------------------------------------------------------
// Names and constants
// ---------------------------------------------------------------------------

TEST(hardware_compiler, identifiers_are_simple_system_verilog_names) {
    ASSERT_TRUE(isSystemVerilogIdentifier("xorGate"));
    ASSERT_TRUE(isSystemVerilogIdentifier("_t$1"));
    ASSERT_TRUE(isSystemVerilogIdentifier("xor"));
    ASSERT_FALSE(isSystemVerilogIdentifier(""));
    ASSERT_FALSE(isSystemVerilogIdentifier("2x"));
    ASSERT_FALSE(isSystemVerilogIdentifier("+"));
    ASSERT_FALSE(isSystemVerilogIdentifier("a-b"));
    ASSERT_FALSE(isSystemVerilogIdentifier("$a"));
}

TEST(hardware_compiler, keywords_include_the_gate_primitives) {
    for (const char* keyword : {"and", "or", "xor", "not", "buf", "logic", "wire", "input", "output", "module",
                                "always_comb", "endcase", "untyped", "accept_on", "xnor"}) {
        ASSERT_TRUE(isSystemVerilogKeyword(keyword));
    }
    for (const char* name : {"andGate", "xorGate", "t", "a", "fullAdder", "i0"}) {
        ASSERT_FALSE(isSystemVerilogKeyword(name));
    }
}

TEST(hardware_compiler, bit_constants_are_i0_and_i1) {
    ASSERT_TRUE(isBitConstantName("i0"));
    ASSERT_TRUE(isBitConstantName("i1"));
    ASSERT_FALSE(isBitConstantName("i2"));
    ASSERT_FALSE(isBitConstantName("I0"));
    ASSERT_FALSE(isBitConstantName("a"));
    ASSERT_EQ(bitConstantValue("i0"), 0);
    ASSERT_EQ(bitConstantValue("i1"), 1);
}

// ---------------------------------------------------------------------------
// Parsed-node helpers
// ---------------------------------------------------------------------------

TEST(hardware_compiler, node_predicates_tell_atoms_from_other_nodes) {
    const Tree row = parse("!(&!(=[c,i1])(&(=[a,i0])(=[b,i1])))");
    ASSERT_FALSE(isAtomNode(*row));
    ASSERT_FALSE(isNegatedAtomNode(*row));
    ASSERT_TRUE(isNegatedAtomNode(*row->left));
    ASSERT_FALSE(isAtomNode(*row->left));
    ASSERT_FALSE(isAtomNode(*row->right));
    ASSERT_TRUE(isAtomNode(*row->right->left));
    ASSERT_FALSE(isNegatedAtomNode(*row->right->left));
    const Tree chain = parse("!(>[t](xorGate[i0,i1,a,b,t])(>[u](andGate[i0,i1,a,b,u])!(orGate[i0,i1,t,u,c])))");
    ASSERT_FALSE(isAtomNode(*chain));
    ASSERT_FALSE(isNegatedAtomNode(*chain));
    ASSERT_FALSE(isAtomNode(*chain->right));
    ASSERT_TRUE(isNegatedAtomNode(*chain->right->right));
}

TEST(hardware_compiler, conjunction_leaves_come_in_mpl_order_for_any_nesting) {
    const Tree right = parse("(&(p[a])(&(q[b])(r[c])))");
    const Tree left = parse("(&(&(p[a])(q[b]))(r[c]))");
    for (const Tree* tree : {&right, &left}) {
        const std::vector<const ce::TreeNode1*> leaves = conjunctionLeaves(**tree);
        ASSERT_EQ(leaves.size(), std::size_t(3));
        ASSERT_EQ(leaves[0]->value, std::string("p[a]"));
        ASSERT_EQ(leaves[1]->value, std::string("q[b]"));
        ASSERT_EQ(leaves[2]->value, std::string("r[c]"));
    }
    const Tree single = parse("(p[a])");
    const std::vector<const ce::TreeNode1*> leaves = conjunctionLeaves(*single);
    ASSERT_EQ(leaves.size(), std::size_t(1));
    ASSERT_TRUE(leaves[0] == single.get());
}

TEST(hardware_compiler, positive_atom_text_of_an_atom_and_of_a_negated_atom) {
    const Tree tree = parse("(&(xorGate[i0,i1,a,b,t])!(andGate[i0,i1,t,c,v]))");
    ASSERT_EQ(positiveAtomText(*tree->left), std::string("(xorGate[i0,i1,a,b,t])"));
    ASSERT_EQ(positiveAtomText(*tree->right), std::string("(andGate[i0,i1,t,c,v])"));
}

// ---------------------------------------------------------------------------
// Reading the MPL folder
// ---------------------------------------------------------------------------

TEST(hardware_compiler, read_mpl_definition_splits_interface_line_and_body) {
    const fs::path folder = writeFolder("read_definition",
                                        {{"xorGate", "( xorGate[ i0, i1, a, b, c ] ) :=\r\n!(&\r\n\t!(&(=[a,i0])(=[c,i0]))"
                                                     "\r\n\t!(&(=[a,i1])(=[c,i1]))\r\n)\r\n"}},
                                        {});
    const MplDefinition definition = readMplDefinition(folder, "xorGate");
    ASSERT_EQ(definition.name, std::string("xorGate"));
    ASSERT_EQ(definition.parameters, std::vector<std::string>({"i0", "i1", "a", "b", "c"}));
    ASSERT_EQ(definition.body, std::string("!(&!(&(=[a,i0])(=[c,i0]))!(&(=[a,i1])(=[c,i1])))"));
}

TEST(hardware_compiler, read_interface_table_keeps_roles_unique_flags_and_atomic) {
    const fs::path folder = writeFolder("read_interfaces", {}, {{"fullAdder", fullAdderSlots()}});
    const std::map<std::string, InterfaceEntry> table = readInterfaceTable(folder);
    ASSERT_EQ(table.size(), std::size_t(3));
    ASSERT_TRUE(table.at("=").atomic);
    ASSERT_TRUE(table.at("in3").atomic);
    const InterfaceEntry& adder = table.at("fullAdder");
    ASSERT_FALSE(adder.atomic);
    ASSERT_EQ(adder.slots.size(), std::size_t(7));
    ASSERT_EQ(adder.slots[2].name, std::string("a"));
    ASSERT_EQ(adder.slots[2].role, std::string("input"));
    ASSERT_FALSE(adder.slots[2].unique);
    ASSERT_EQ(adder.slots[5].name, std::string("x"));
    ASSERT_EQ(adder.slots[5].role, std::string(""));
    ASSERT_TRUE(adder.slots[5].unique);
}

// ---------------------------------------------------------------------------
// Positive compilations
// ---------------------------------------------------------------------------

// The acceptance case of the ladder: four modules in dependency order, the
// wires t, u, v and the five instances, exact SystemVerilog and JSON.
TEST(hardware_compiler, full_adder_compiles_to_the_exact_system_verilog_and_json) {
    const fs::path folder = writeFolder("full_adder", ladderFiles(), ladderInterfaces());
    const HardwareCompileResult result = compileHardware(folder, "fullAdder");
    ASSERT_TRUE(result.compiled);
    ASSERT_EQ(result.design.top, std::string("fullAdder"));
    ASSERT_EQ(result.design.mplFolder, std::string(".debug/hardware_compiler_tests/full_adder"));
    ASSERT_EQ(result.design.modules.size(), std::size_t(4));
    ASSERT_EQ(result.design.modules[0].name, std::string("xorGate"));
    ASSERT_EQ(result.design.modules[1].name, std::string("andGate"));
    ASSERT_EQ(result.design.modules[2].name, std::string("orGate"));
    ASSERT_EQ(result.design.modules[3].name, std::string("fullAdder"));
    const HardwareModule& adder = result.design.modules[3];
    ASSERT_TRUE(adder.kind == ModuleKind::Structural);
    ASSERT_EQ(adder.wires, std::vector<std::string>({"t", "u", "v"}));
    ASSERT_EQ(adder.instances.size(), std::size_t(5));
    ASSERT_EQ(adder.instances[2].name, std::string("andGate_2"));
    ASSERT_EQ(adder.instances[2].connections[1].net, std::string("c"));
    assertText(emitSystemVerilog(result.design), kExpectedFullAdderSv);
    assertText(emitHardwareJson(result.design), expectedFullAdderJson());
}

TEST(hardware_compiler, a_gate_compiles_alone_to_one_module) {
    const fs::path folder = writeFolder("one_gate", ladderFiles(), ladderInterfaces());
    const HardwareCompileResult result = compileHardware(folder, "andGate");
    ASSERT_TRUE(result.compiled);
    ASSERT_EQ(result.design.modules.size(), std::size_t(1));
    const HardwareModule& gate = result.design.modules[0];
    ASSERT_TRUE(gate.kind == ModuleKind::TruthTable);
    ASSERT_EQ(gate.rows.size(), std::size_t(4));
    ASSERT_EQ(gate.rows[3].inputs, std::vector<int>({1, 1}));
    ASSERT_EQ(gate.rows[3].outputs, std::vector<int>({1}));
    ASSERT_EQ(gate.rows[3].mpl, std::string("!(&(=[a,i1])(&(=[b,i1])(=[c,i1])))"));
}

// Two outputs, a reversed equality and another nesting of a row.
TEST(hardware_compiler, a_truth_table_with_two_outputs_groups_its_assignments) {
    const std::string halfAdder =
        "(halfAdder[i0,i1,a,b,s,k]) :=\n"
        "!(&\n"
        "\t!(&(=[i0,a])(&(=[b,i0])(&(=[s,i0])(=[k,i0]))))\n"
        "\t(&\n"
        "\t\t!(&(&(=[a,i0])(=[b,i1]))(&(=[s,i1])(=[k,i0])))\n"
        "\t\t(&\n"
        "\t\t\t!(&(=[a,i1])(&(=[b,i0])(&(=[s,i1])(=[k,i0]))))\n"
        "\t\t\t!(&(=[a,i1])(&(=[b,i1])(&(=[s,i0])(=[k,i1]))))\n"
        "\t\t)\n"
        "\t)\n"
        ")\n";
    const fs::path folder = writeFolder("half_adder_table", {{"halfAdder", halfAdder}},
                                        {{"halfAdder", {{"i0", "", false}, {"i1", "", false}, {"a", "input", false},
                                                        {"b", "input", false}, {"s", "output", true}, {"k", "", true}}}});
    const HardwareCompileResult result = compileHardware(folder, "halfAdder");
    ASSERT_TRUE(result.compiled);
    assertText(emitModule(result.design.modules[0]),
               "// halfAdder.mpl: truth table, one case item per MPL row\n"
               "module halfAdder (\n"
               "    input  logic a,\n"
               "    input  logic b,\n"
               "    output logic s,\n"
               "    output logic k\n"
               ");\n"
               "    always_comb\n"
               "        case ({a, b})\n"
               "            2'b00: begin s = 1'b0; k = 1'b0; end\n"
               "            2'b01: begin s = 1'b1; k = 1'b0; end\n"
               "            2'b10: begin s = 1'b1; k = 1'b0; end\n"
               "            2'b11: begin s = 1'b0; k = 1'b1; end\n"
               "        endcase\n"
               "endmodule\n");
    ASSERT_EQ(result.design.modules[0].rows[1].mpl, std::string("!(&(&(=[a,i0])(=[b,i1]))(&(=[s,i1])(=[k,i0])))"));
}

// A constant at an input port becomes the literal; the JSON holds the number.
TEST(hardware_compiler, a_constant_argument_reaches_an_input_port_as_a_literal) {
    const fs::path folder = writeLadderWith("constant_input", "buffer", "(buffer[i0,i1,a,c]) :=\n(andGate[i0,i1,a,i1,c])\n",
                                            {{"i0", "", false}, {"i1", "", false}, {"a", "input", false}, {"c", "output", true}});
    const HardwareCompileResult result = compileHardware(folder, "buffer");
    ASSERT_TRUE(result.compiled);
    ASSERT_EQ(result.design.modules.size(), std::size_t(2));
    const HardwareModule& buffer = result.design.modules[1];
    ASSERT_TRUE(buffer.wires.empty());
    assertText(emitInstance(buffer.instances[0]), "    andGate andGate_1 (.a(a), .b(1'b1), .c(c));\n");
    const nlohmann::ordered_json json = nlohmann::ordered_json::parse(emitHardwareJson(result.design));
    const nlohmann::ordered_json& connections = json["modules"][1]["instances"][0]["connections"];
    ASSERT_EQ(connections.dump(), std::string("{\"a\":\"a\",\"b\":1,\"c\":\"c\"}"));
}

// A chain with an empty binder and a closing single negated application.
TEST(hardware_compiler, an_empty_binder_and_a_single_closing_application_compile) {
    const fs::path folder = writeLadderWith(
        "empty_binder", "pair",
        "(pair[i0,i1,a,b,c,d]) :=\n!(>[t](xorGate[i0,i1,a,b,t])(>[](orGate[i0,i1,a,b,d])!(andGate[i0,i1,t,b,c])))\n",
        {{"i0", "", false}, {"i1", "", false}, {"a", "input", false}, {"b", "input", false}, {"c", "output", true},
         {"d", "output", true}});
    const HardwareCompileResult result = compileHardware(folder, "pair");
    ASSERT_TRUE(result.compiled);
    const HardwareModule& pair = result.design.modules.back();
    ASSERT_EQ(pair.wires, std::vector<std::string>({"t"}));
    ASSERT_EQ(pair.instances.size(), std::size_t(3));
    assertText(emitInstance(pair.instances[1]), "    orGate orGate_1 (.a(a), .b(b), .c(d));\n");
    assertText(emitInstance(pair.instances[2]), "    andGate andGate_1 (.a(t), .b(b), .c(c));\n");
    ASSERT_EQ(pair.instances[2].mpl, std::string("(andGate[i0,i1,t,b,c])"));
}

// ---------------------------------------------------------------------------
// Unsupported constructions: truth tables and ports
// ---------------------------------------------------------------------------

TEST(hardware_compiler, an_incomplete_truth_table_is_refused) {
    const std::string threeRows =
        "(xorGate[i0,i1,a,b,c]) :=\n"
        "!(&\n"
        "\t!(&(=[a,i0])(&(=[b,i0])(=[c,i0])))\n"
        "\t(&\n"
        "\t\t!(&(=[a,i0])(&(=[b,i1])(=[c,i1])))\n"
        "\t\t!(&(=[a,i1])(&(=[b,i0])(=[c,i1])))\n"
        "\t)\n"
        ")\n";
    const fs::path folder = writeFolder("incomplete_rows", {{"xorGate", threeRows}}, {{"xorGate", gateSlots()}});
    ASSERT_EQ(compileError(folder, "xorGate"),
              std::string("xorGate: no row gives the inputs a=1, b=1; a truth table gives every input combination one row"));
}

TEST(hardware_compiler, a_duplicated_truth_table_row_is_refused) {
    const std::string duplicated =
        "(xorGate[i0,i1,a,b,c]) :=\n"
        "!(&\n"
        "\t!(&(=[a,i0])(&(=[b,i0])(=[c,i0])))\n"
        "\t(&\n"
        "\t\t!(&(=[a,i0])(&(=[b,i1])(=[c,i1])))\n"
        "\t\t(&\n"
        "\t\t\t!(&(=[a,i1])(&(=[b,i0])(=[c,i1])))\n"
        "\t\t\t!(&(=[a,i1])(&(=[b,i0])(=[c,i0])))\n"
        "\t\t)\n"
        "\t)\n"
        ")\n";
    const fs::path folder = writeFolder("duplicated_rows", {{"xorGate", duplicated}}, {{"xorGate", gateSlots()}});
    ASSERT_EQ(compileError(folder, "xorGate"),
              std::string("xorGate: the rows !(&(=[a,i1])(&(=[b,i0])(=[c,i1]))) and !(&(=[a,i1])(&(=[b,i0])(=[c,i0])))"
                          " have the same inputs a=1, b=0"));
}

TEST(hardware_compiler, a_row_must_give_every_port_exactly_one_value) {
    const auto table = [](const std::string& firstRow) {
        return "(xorGate[i0,i1,a,b,c]) :=\n!(&" + firstRow
               + "(&!(&(=[a,i0])(&(=[b,i1])(=[c,i1])))(&!(&(=[a,i1])(&(=[b,i0])(=[c,i1])))"
                 "!(&(=[a,i1])(&(=[b,i1])(=[c,i0]))))))\n";
    };
    const fs::path missing = writeFolder("row_missing_value", {{"xorGate", table("!(&(=[a,i0])(=[b,i0]))")}},
                                         {{"xorGate", gateSlots()}});
    ASSERT_EQ(compileError(missing, "xorGate"), std::string("xorGate: the row !(&(=[a,i0])(=[b,i0])) gives no value to c"));
    const fs::path twice = writeFolder("row_two_values", {{"xorGate", table("!(&(=[a,i0])(&(=[a,i1])(=[c,i0])))")}},
                                       {{"xorGate", gateSlots()}});
    ASSERT_EQ(compileError(twice, "xorGate"),
              std::string("xorGate: the row !(&(=[a,i0])(&(=[a,i1])(=[c,i0]))) gives a two values"));
    const fs::path noConstant = writeFolder("row_no_constant", {{"xorGate", table("!(&(=[a,b])(=[c,i0]))")}},
                                            {{"xorGate", gateSlots()}});
    ASSERT_EQ(compileError(noConstant, "xorGate"),
              std::string("xorGate: the row !(&(=[a,b])(=[c,i0])) holds (=[a,b]), which is not an equality of a"
                          " parameter with i0 or i1"));
    const fs::path stranger = writeFolder("row_unknown_name", {{"xorGate", table("!(&(=[a,i0])(&(=[z,i0])(=[c,i0])))")}},
                                          {{"xorGate", gateSlots()}});
    ASSERT_EQ(compileError(stranger, "xorGate"),
              std::string("xorGate: the row !(&(=[a,i0])(&(=[z,i0])(=[c,i0]))) holds (=[z,i0]), but z is not a port of"
                          " xorGate"));
}

TEST(hardware_compiler, an_unknown_port_role_is_refused) {
    std::vector<Slot> slots = gateSlots();
    slots[4] = {"c", "output", false};
    const fs::path folder = writeFolder("unknown_role", {{"xorGate", gateMpl("xorGate", kXorBits)}}, {{"xorGate", slots}});
    ASSERT_EQ(compileError(folder, "xorGate"),
              std::string("xorGate: the parameter c is no port: role output, unique false; an input port has role input,"
                          " an output port the unique flag with role output or none"));
    slots[4] = {"c", "", false};
    const fs::path none = writeFolder("no_role", {{"xorGate", gateMpl("xorGate", kXorBits)}}, {{"xorGate", slots}});
    ASSERT_EQ(compileError(none, "xorGate"),
              std::string("xorGate: the parameter c is no port: role none, unique false; an input port has role input,"
                          " an output port the unique flag with role output or none"));
}

TEST(hardware_compiler, keyword_names_are_refused) {
    const fs::path module = writeFolder("keyword_module", {{"xor", "(xor[i0,i1,a,b,c]) :=\n(andGate[i0,i1,a,b,c])\n"}},
                                        {{"xor", gateSlots()}});
    ASSERT_EQ(compileError(module, "xor"), std::string("xor: the module name xor is a SystemVerilog keyword"));
    const fs::path port = writeLadderWith("keyword_port", "buffer", "(buffer[i0,i1,a,wire]) :=\n(andGate[i0,i1,a,a,wire])\n",
                                          {{"i0", "", false}, {"i1", "", false}, {"a", "input", false}, {"wire", "output", true}});
    ASSERT_EQ(compileError(port, "buffer"), std::string("buffer: the port name wire is a SystemVerilog keyword"));
    const fs::path wire = writeLadderWith(
        "keyword_wire", "chain", "(chain[i0,i1,a,b,c]) :=\n!(>[reg](xorGate[i0,i1,a,b,reg])!(andGate[i0,i1,reg,b,c]))\n",
        gateSlots());
    ASSERT_EQ(compileError(wire, "chain"), std::string("chain: the wire name reg is a SystemVerilog keyword"));
}

TEST(hardware_compiler, a_module_needs_an_output_port) {
    const fs::path folder = writeLadderWith("no_output", "sink", "(sink[i0,i1,a,b]) :=\n(andGate[i0,i1,a,b,a])\n",
                                            {{"i0", "", false}, {"i1", "", false}, {"a", "input", false}, {"b", "input", false}});
    ASSERT_EQ(compileError(folder, "sink"),
              std::string("sink: sink has no output port; a module needs a parameter with the unique flag"));
}

// ---------------------------------------------------------------------------
// Unsupported constructions: structures
// ---------------------------------------------------------------------------

TEST(hardware_compiler, a_swapped_constant_is_refused) {
    std::string swapped = kFullAdderMpl;
    swapped.replace(swapped.find("(xorGate[i0,i1,a,b,t])"), 22, "(xorGate[i1,i0,a,b,t])");
    Files files = ladderFiles();
    files[3].second = swapped;
    const fs::path folder = writeFolder("swapped_constant", files, ladderInterfaces());
    ASSERT_EQ(compileError(folder, "fullAdder"),
              std::string("fullAdder: the application (xorGate[i1,i0,a,b,t]) gives the constant slot i0 of xorGate the"
                          " argument i1; a constant slot receives the same constant"));
}

TEST(hardware_compiler, a_double_driver_is_refused) {
    const fs::path folder = writeLadderWith("double_driver", "twoDrivers",
                                            "(twoDrivers[i0,i1,a,b,c]) :=\n(&(xorGate[i0,i1,a,b,c])(andGate[i0,i1,a,b,c]))\n",
                                            gateSlots());
    ASSERT_EQ(compileError(folder, "twoDrivers"),
              std::string("twoDrivers: the output c is driven by xorGate_1 and andGate_1"));
}

TEST(hardware_compiler, an_undriven_output_is_refused) {
    const fs::path folder = writeLadderWith("undriven_output", "oneOutput",
                                            "(oneOutput[i0,i1,a,b,c,d]) :=\n(xorGate[i0,i1,a,b,c])\n",
                                            {{"i0", "", false}, {"i1", "", false}, {"a", "input", false},
                                             {"b", "input", false}, {"c", "output", true}, {"d", "output", true}});
    ASSERT_EQ(compileError(folder, "oneOutput"), std::string("oneOutput: the output d is driven by no instance"));
}

TEST(hardware_compiler, a_combinational_cycle_is_refused) {
    const fs::path folder = writeLadderWith(
        "cycle", "loop",
        "(loop[i0,i1,a,b,c]) :=\n!(>[t]\n\t(xorGate[i0,i1,a,b,c])\n\t(>[u]\n\t\t(andGate[i0,i1,t,b,u])\n"
        "\t\t!(orGate[i0,i1,a,u,t])\n\t)\n)\n",
        gateSlots());
    ASSERT_EQ(compileError(folder, "loop"),
              std::string("loop: the instances form a combinational cycle andGate_1 -> orGate_1 -> andGate_1"));
}

TEST(hardware_compiler, unused_wires_driven_inputs_and_constant_outputs_are_refused) {
    const fs::path unused = writeLadderWith("unused_wire", "unusedWire",
                                            "(unusedWire[i0,i1,a,b,c]) :=\n!(>[t](xorGate[i0,i1,a,b,t])!(andGate[i0,i1,a,b,c]))\n",
                                            gateSlots());
    ASSERT_EQ(compileError(unused, "unusedWire"), std::string("unusedWire: the wire t is never read"));
    const fs::path driven = writeLadderWith("driven_input", "drivenInput",
                                            "(drivenInput[i0,i1,a,b,c]) :=\n(&(xorGate[i0,i1,a,b,a])(andGate[i0,i1,a,b,c]))\n",
                                            gateSlots());
    ASSERT_EQ(compileError(driven, "drivenInput"),
              std::string("drivenInput: the input a is driven by xorGate_1 (xorGate[i0,i1,a,b,a])"));
    const fs::path constant = writeLadderWith(
        "constant_output", "constantOutput",
        "(constantOutput[i0,i1,a,b,c]) :=\n(&(xorGate[i0,i1,a,b,i1])(andGate[i0,i1,a,b,c]))\n", gateSlots());
    ASSERT_EQ(compileError(constant, "constantOutput"),
              std::string("constantOutput: the application (xorGate[i0,i1,a,b,i1]) connects the constant i1 to the output c"
                          " of xorGate"));
}

TEST(hardware_compiler, arguments_must_be_ports_constants_or_witnesses_bound_above) {
    const fs::path unknown = writeLadderWith("unknown_argument", "stray",
                                             "(stray[i0,i1,a,b,c]) :=\n(xorGate[i0,i1,a,z,c])\n", gateSlots());
    ASSERT_EQ(compileError(unknown, "stray"),
              std::string("stray: the argument z of (xorGate[i0,i1,a,z,c]) is neither a port, a constant i0 or i1, nor a"
                          " witness bound above it"));
    const fs::path early = writeLadderWith(
        "witness_before_binder", "early",
        "(early[i0,i1,a,b,c]) :=\n!(>[t](xorGate[i0,i1,a,u,t])(>[u](andGate[i0,i1,a,b,u])!(orGate[i0,i1,t,u,c])))\n",
        gateSlots());
    ASSERT_EQ(compileError(early, "early"),
              std::string("early: the argument u of (xorGate[i0,i1,a,u,t]) is neither a port, a constant i0 or i1, nor a"
                          " witness bound above it"));
}

TEST(hardware_compiler, applications_must_name_compilable_mpls_of_the_folder) {
    const fs::path atomic = writeLadderWith("atomic_application", "withEquality",
                                            "(withEquality[i0,i1,a,b,c]) :=\n(&(xorGate[i0,i1,a,b,c])(=[a,b]))\n", gateSlots());
    ASSERT_EQ(compileError(atomic, "withEquality"),
              std::string("withEquality: the application (=[a,b]) applies the atomic MPL =, which has no hardware form"));
    const fs::path stranger = writeLadderWith("unknown_mpl", "foreign", "(foreign[i0,i1,a,b,c]) :=\n(foo[a,b,c])\n",
                                              gateSlots());
    ASSERT_EQ(compileError(stranger, "foreign"),
              std::string("foreign: the application (foo[a,b,c]) applies foo, which is not an MPL of the folder"));
    const fs::path arity = writeLadderWith("wrong_arity", "short", "(short[i0,i1,a,b,c]) :=\n(xorGate[i0,i1,a,b])\n",
                                           gateSlots());
    ASSERT_EQ(compileError(arity, "short"),
              std::string("short: the application (xorGate[i0,i1,a,b]) has 4 arguments; xorGate has 5 parameters"));
}

namespace {

// The ladder's adderEq (a + b + c = x + 2y as arithmetic): a specification, whose first parameter + has no port
// role; the body's shape decides that it is no circuit, before its ports are read.
const std::string kAdderEqMpl =
    "(adderEq[+,*,a,b,c,x,y,w]) :=\n!(>[t](in3[a,b,t,+])(>[l](in3[t,c,l,+])!(mac[+,*,x,y,w,l])))\n";

std::vector<Slot> adderEqSlots() {
    return {{"+", "", false}, {"*", "", false}, {"a", "input", false}, {"b", "input", false},
            {"c", "input", false}, {"x", "input", false}, {"y", "input", false}, {"w", "input", false}};
}

}  // namespace

TEST(hardware_compiler, a_specification_is_no_circuit) {
    const fs::path folder = writeLadderWith("specification", "adderEq", kAdderEqMpl, adderEqSlots());
    ASSERT_EQ(compileError(folder, "adderEq"),
              std::string("adderEq: adderEq is a specification, a statement about circuits, not a circuit: its body"
                          " applies the atomic MPL in3 in (in3[a,b,t,+]), and a circuit applies MPLs of bits only;"
                          " nothing is compiled to hardware"));
    // Ports that are all well formed do not make a body of arithmetic a circuit.
    const fs::path ported = writeLadderWith(
        "specification_with_ports", "sumOf", "(sumOf[a,b,c]) :=\n(in3[a,b,c,a])\n",
        {{"a", "input", false}, {"b", "input", false}, {"c", "output", true}});
    ASSERT_EQ(compileError(ported, "sumOf"),
              std::string("sumOf: sumOf is a specification, a statement about circuits, not a circuit: its body applies"
                          " the atomic MPL in3 in (in3[a,b,c,a]), and a circuit applies MPLs of bits only; nothing is"
                          " compiled to hardware"));
}

TEST(hardware_compiler, statement_applications_are_the_atomic_ones_but_the_equality_in_mpl_order) {
    const fs::path folder = writeLadderWith("statement_applications", "adderEq", kAdderEqMpl, adderEqSlots());
    HardwareCompiler compiler(folder);
    const Tree specification = parse(readMplDefinition(folder, "adderEq").body);
    const std::vector<std::string> found = compiler.statementApplications(*specification);
    ASSERT_EQ(found.size(), std::size_t(2));
    ASSERT_EQ(found[0], std::string("(in3[a,b,t,+])"));
    ASSERT_EQ(found[1], std::string("(in3[t,c,l,+])"));
    const Tree negated = parse("(&(xorGate[i0,i1,a,b,c])!(in3[a,b,c,+]))");
    const std::vector<std::string> closing = compiler.statementApplications(*negated);
    ASSERT_EQ(closing.size(), std::size_t(1));
    ASSERT_EQ(closing[0], std::string("(in3[a,b,c,+])"));
    // A truth table's equalities, a structure's applications and an equality in a structure are no statements.
    const Tree table = parse(readMplDefinition(folder, "xorGate").body);
    ASSERT_TRUE(compiler.statementApplications(*table).empty());
    const Tree adder = parse(readMplDefinition(folder, "fullAdder").body);
    ASSERT_TRUE(compiler.statementApplications(*adder).empty());
    const Tree equality = parse("(&(xorGate[i0,i1,a,b,c])(=[a,b]))");
    ASSERT_TRUE(compiler.statementApplications(*equality).empty());
    // An MPL the folder lacks is left to instantiate, which names it.
    const Tree stranger = parse("(&(foo[a,b,c])(xorGate[i0,i1,a,b,c]))");
    ASSERT_TRUE(compiler.statementApplications(*stranger).empty());
}

TEST(hardware_compiler, a_cycle_of_definitions_is_refused) {
    const fs::path folder = writeFolder("definition_cycle",
                                        {{"ping", "(ping[i0,i1,a,b,c]) :=\n(pong[i0,i1,a,b,c])\n"},
                                         {"pong", "(pong[i0,i1,a,b,c]) :=\n(ping[i0,i1,a,b,c])\n"}},
                                        {{"ping", gateSlots()}, {"pong", gateSlots()}});
    ASSERT_EQ(compileError(folder, "ping"),
              std::string("pong: the application (ping[i0,i1,a,b,c]) closes a cycle of definitions ping -> pong -> ping"));
}

TEST(hardware_compiler, unsupported_bodies_and_binders_are_refused) {
    const fs::path universal = writeLadderWith(
        "universal_body", "universal", "(universal[i0,i1,a,b,c]) :=\n(>[t](xorGate[i0,i1,a,b,t])(andGate[i0,i1,t,b,c]))\n",
        gateSlots());
    ASSERT_EQ(compileError(universal, "universal"),
              std::string("universal: the body (>[t](xorGate[i0,i1,a,b,t])(andGate[i0,i1,t,b,c])) is neither a truth table"
                          " (a disjunction of rows of equalities with i0 and i1) nor a structure (a conjunction of"
                          " applications or an existence chain)"));
    const fs::path open = writeLadderWith(
        "open_chain", "openChain", "(openChain[i0,i1,a,b,c]) :=\n!(>[t](xorGate[i0,i1,a,b,t])(andGate[i0,i1,t,b,c]))\n",
        gateSlots());
    ASSERT_EQ(compileError(open, "openChain"),
              std::string("openChain: the existence chain continues with (andGate[i0,i1,t,b,c]), which is neither an"
                          " implication (>[w](A)...) nor the closing negation !(...) of applications"));
    const fs::path twoWitnesses = writeLadderWith(
        "two_witnesses", "twoWitnesses",
        "(twoWitnesses[i0,i1,a,b,c]) :=\n!(>[t,u](xorGate[i0,i1,a,b,t])!(andGate[i0,i1,t,b,c]))\n", gateSlots());
    ASSERT_EQ(compileError(twoWitnesses, "twoWitnesses"),
              std::string("twoWitnesses: the binder !>[t,u] binds 2 witnesses; an existence binds at most one witness per"
                          " binder"));
    const fs::path shadow = writeLadderWith(
        "witness_parameter", "shadow", "(shadow[i0,i1,a,b,c]) :=\n!(>[a](xorGate[i0,i1,a,b,c])!(andGate[i0,i1,a,b,c]))\n",
        gateSlots());
    ASSERT_EQ(compileError(shadow, "shadow"), std::string("shadow: the witness a is also a parameter"));
    const fs::path negated = writeLadderWith(
        "negated_application", "negated", "(negated[i0,i1,a,b,c]) :=\n(&(xorGate[i0,i1,a,b,c])!(andGate[i0,i1,a,b,c]))\n",
        gateSlots());
    ASSERT_EQ(compileError(negated, "negated"),
              std::string("negated: !(andGate[i0,i1,a,b,c]) is not a positive application of an MPL"));
}

TEST(hardware_compiler, an_atomic_top_is_refused) {
    const fs::path folder = writeFolder("atomic_top", {}, {});
    ASSERT_EQ(compileError(folder, "in3"), std::string("in3: in3 is an atomic MPL, which has no hardware form"));
}

// ---------------------------------------------------------------------------
// The compiler's steps, called directly
// ---------------------------------------------------------------------------

TEST(hardware_compiler, ports_follow_the_input_role_and_the_unique_flag) {
    const fs::path folder = writeFolder("ports", ladderFiles(), ladderInterfaces());
    HardwareCompiler compiler(folder);
    const std::vector<HardwarePort> ports = compiler.portsOf(readMplDefinition(folder, "fullAdder"));
    ASSERT_EQ(ports.size(), std::size_t(5));
    ASSERT_EQ(ports[0].name, std::string("a"));
    ASSERT_TRUE(ports[0].direction == PortDirection::Input);
    ASSERT_EQ(ports[2].name, std::string("c"));
    ASSERT_TRUE(ports[2].direction == PortDirection::Input);
    ASSERT_EQ(ports[3].name, std::string("x"));
    ASSERT_TRUE(ports[3].direction == PortDirection::Output);
    ASSERT_TRUE(ports[4].direction == PortDirection::Output);
}

TEST(hardware_compiler, compile_definition_compiles_each_definition_once_after_its_callees) {
    const fs::path folder = writeFolder("compile_once", ladderFiles(), ladderInterfaces());
    HardwareCompiler compiler(folder);
    ASSERT_EQ(compiler.compileDefinition("fullAdder"), std::size_t(3));
    ASSERT_EQ(compiler.compileDefinition("xorGate"), std::size_t(0));
    ASSERT_EQ(compiler.compileDefinition("fullAdder"), std::size_t(3));
    ASSERT_EQ(compiler.design().modules.size(), std::size_t(4));
}

TEST(hardware_compiler, compile_truth_table_reads_rows_in_mpl_order) {
    const fs::path folder = writeFolder("truth_table_direct", ladderFiles(), ladderInterfaces());
    HardwareCompiler compiler(folder);
    const MplDefinition definition = readMplDefinition(folder, "orGate");
    HardwareModule module = gateModule("orGate");
    const Tree root = parse(definition.body);
    compiler.compileTruthTable(definition, *root, module);
    ASSERT_EQ(module.rows.size(), std::size_t(4));
    ASSERT_EQ(module.rows[1].inputs, std::vector<int>({0, 1}));
    ASSERT_EQ(module.rows[1].outputs, std::vector<int>({1}));
    ASSERT_EQ(module.rows[0].mpl, std::string("!(&(=[a,i0])(&(=[b,i0])(=[c,i0])))"));
    HardwareModule noInputs = gateModule("orGate");
    noInputs.ports = {{"c", PortDirection::Output}};
    ASSERT_EQ(thrownError([&] { compiler.compileTruthTable(definition, *root, noInputs); }),
              std::string("orGate: a truth table needs at least one input port"));
}

TEST(hardware_compiler, compile_structure_collects_wires_and_instances) {
    const fs::path folder = writeFolder("structure_direct", ladderFiles(), ladderInterfaces());
    HardwareCompiler compiler(folder);
    const MplDefinition definition = readMplDefinition(folder, "fullAdder");
    HardwareModule module;
    module.name = "fullAdder";
    module.kind = ModuleKind::Structural;
    module.ports = compiler.portsOf(definition);
    const Tree root = parse(definition.body);
    compiler.compileStructure(definition, *root, module);
    ASSERT_EQ(module.wires, std::vector<std::string>({"t", "u", "v"}));
    ASSERT_EQ(module.instances.size(), std::size_t(5));
    ASSERT_EQ(module.instances[4].name, std::string("orGate_1"));
    ASSERT_EQ(module.instances[4].mpl, std::string("(orGate[i0,i1,u,v,y])"));
    ASSERT_EQ(compiler.design().modules.size(), std::size_t(3));
}

TEST(hardware_compiler, instantiate_connects_ports_wires_and_constants) {
    const fs::path folder = writeFolder("instantiate_direct", ladderFiles(), ladderInterfaces());
    HardwareCompiler compiler(folder);
    const MplDefinition adder = readMplDefinition(folder, "fullAdder");
    std::map<std::string, int> counts;
    const HardwareInstance first = compiler.instantiate(adder, {"t"}, "(xorGate[i0,i1,a,b,t])", counts);
    ASSERT_EQ(first.name, std::string("xorGate_1"));
    ASSERT_EQ(first.module, std::string("xorGate"));
    ASSERT_EQ(first.connections.size(), std::size_t(3));
    ASSERT_EQ(first.connections[2].port, std::string("c"));
    ASSERT_TRUE(first.connections[2].direction == PortDirection::Output);
    ASSERT_EQ(first.connections[2].net, std::string("t"));
    const HardwareInstance second = compiler.instantiate(adder, {"t"}, "(xorGate[i0,i1,t,i0,x])", counts);
    ASSERT_EQ(second.name, std::string("xorGate_2"));
    ASSERT_EQ(second.connections[1].constant, 0);
    ASSERT_EQ(second.connections[1].net, std::string(""));
    ASSERT_EQ(thrownError([&] { compiler.instantiate(adder, {}, "(xorGate[i0,i1,a,b,t])", counts); }),
              std::string("fullAdder: the argument t of (xorGate[i0,i1,a,b,t]) is neither a port, a constant i0 or i1,"
                          " nor a witness bound above it"));
}

TEST(hardware_compiler, check_connectivity_names_drivers_readers_and_cycles) {
    HardwareModule module;
    module.name = "m";
    module.kind = ModuleKind::Structural;
    module.ports = {{"a", PortDirection::Input}, {"y", PortDirection::Output}};
    module.wires = {"w"};
    HardwareInstance first{"g_1", "g", {net("a", PortDirection::Input, "a"), net("c", PortDirection::Output, "w")}, "(g[a,w])"};
    HardwareInstance second{"g_2", "g", {net("a", PortDirection::Input, "w"), net("c", PortDirection::Output, "y")}, "(g[w,y])"};
    module.instances = {first, second};
    ASSERT_EQ(thrownError([&] { HardwareCompiler::checkConnectivity("m", module); }), std::string("no error"));

    HardwareModule doubled = module;
    doubled.instances.push_back(HardwareInstance{"g_3", "g", {net("a", PortDirection::Input, "a"),
                                                              net("c", PortDirection::Output, "w")}, "(g[a,w])"});
    ASSERT_EQ(thrownError([&] { HardwareCompiler::checkConnectivity("m", doubled); }),
              std::string("m: the wire w is driven by g_1 and g_3"));

    HardwareModule tripled = doubled;
    tripled.instances.push_back(HardwareInstance{"g_4", "g", {net("a", PortDirection::Input, "a"),
                                                              net("c", PortDirection::Output, "w")}, "(g[a,w])"});
    ASSERT_EQ(thrownError([&] { HardwareCompiler::checkConnectivity("m", tripled); }),
              std::string("m: the wire w is driven by g_1, g_3 and g_4"));

    HardwareModule selfLoop = module;
    selfLoop.instances[0].connections[0].net = "w";
    ASSERT_EQ(thrownError([&] { HardwareCompiler::checkConnectivity("m", selfLoop); }),
              std::string("m: the instances form a combinational cycle g_1 -> g_1"));
}

// ---------------------------------------------------------------------------
// Emission, element by element
// ---------------------------------------------------------------------------

TEST(hardware_compiler, emit_port_declarations_align_the_directions) {
    assertText(emitPortDeclaration({"a", PortDirection::Input}, false), "    input  logic a,\n");
    assertText(emitPortDeclaration({"c", PortDirection::Output}, true), "    output logic c\n");
}

TEST(hardware_compiler, emit_module_comment_and_opening) {
    HardwareModule gate = gateModule("xorGate");
    assertText(emitModuleComment(gate), "// xorGate.mpl: truth table, one case item per MPL row\n");
    assertText(emitModuleOpening(gate),
               "module xorGate (\n    input  logic a,\n    input  logic b,\n    output logic c\n);\n");
    gate.kind = ModuleKind::Structural;
    assertText(emitModuleComment(gate),
               "// xorGate.mpl: structure; wires are the MPL witnesses, instances the MPL applications in order\n");
}

TEST(hardware_compiler, emit_case_items_and_the_truth_table_body) {
    HardwareModule gate = gateModule("andGate");
    gate.rows = {TruthTableRow{{0, 1}, {0}, "r1"}, TruthTableRow{{1, 1}, {1}, "r2"}};
    assertText(emitCaseItem(gate, gate.rows[0]), "            2'b01: c = 1'b0;\n");
    assertText(emitTruthTableBody(gate),
               "    always_comb\n        case ({a, b})\n            2'b01: c = 1'b0;\n            2'b11: c = 1'b1;\n"
               "        endcase\n");
    HardwareModule one;
    one.name = "inverter";
    one.kind = ModuleKind::TruthTable;
    one.ports = {{"a", PortDirection::Input}, {"x", PortDirection::Output}, {"y", PortDirection::Output}};
    assertText(emitCaseItem(one, TruthTableRow{{0}, {1, 0}, "r"}), "            1'b0: begin x = 1'b1; y = 1'b0; end\n");
}

TEST(hardware_compiler, emit_wires_instances_and_whole_modules) {
    assertText(emitWireDeclaration("t"), "    logic t;\n");
    const HardwareInstance instance{"andGate_2", "andGate",
                                    {net("a", PortDirection::Input, "t"), HardwareConnection{"b", PortDirection::Input, "", 0},
                                     net("c", PortDirection::Output, "v")},
                                    "(andGate[i0,i1,t,i0,v])"};
    assertText(emitInstance(instance), "    andGate andGate_2 (.a(t), .b(1'b0), .c(v));\n");
    HardwareModule structure;
    structure.name = "wrap";
    structure.kind = ModuleKind::Structural;
    structure.ports = {{"t", PortDirection::Input}, {"v", PortDirection::Output}};
    structure.instances = {instance};
    assertText(emitModule(structure),
               "// wrap.mpl: structure; wires are the MPL witnesses, instances the MPL applications in order\n"
               "module wrap (\n    input  logic t,\n    output logic v\n);\n"
               "    andGate andGate_2 (.a(t), .b(1'b0), .c(v));\nendmodule\n");
}

TEST(hardware_compiler, emit_system_verilog_and_json_of_a_hand_built_design) {
    HardwareDesign design;
    design.mplFolder = "C:/mpl";
    design.top = "andGate";
    HardwareModule gate = gateModule("andGate");
    gate.rows = {TruthTableRow{{0, 0}, {0}, "r0"}, TruthTableRow{{0, 1}, {0}, "r1"}, TruthTableRow{{1, 0}, {0}, "r2"},
                 TruthTableRow{{1, 1}, {1}, "r3"}};
    design.modules = {gate};
    const std::string sv = emitSystemVerilog(design);
    ASSERT_EQ(sv.rfind("// Generated by gl_quick.exe --compile-hardware from the MPL folder C:/mpl\n\n// andGate.mpl:", 0),
              std::size_t(0));
    ASSERT_EQ(sv.substr(sv.size() - 10), std::string("endmodule\n"));
    const std::string json = emitHardwareJson(design);
    const nlohmann::ordered_json parsed = nlohmann::ordered_json::parse(json);
    ASSERT_EQ(json, parsed.dump(2) + "\n");
    ASSERT_EQ(parsed.dump(),
              std::string("{\"format\":\"gl-hardware-1\",\"mpl_folder\":\"C:/mpl\",\"top\":\"andGate\",\"modules\":[{"
                          "\"name\":\"andGate\",\"kind\":\"truth_table\",\"ports\":[{\"name\":\"a\",\"direction\":\"input\"},"
                          "{\"name\":\"b\",\"direction\":\"input\"},{\"name\":\"c\",\"direction\":\"output\"}],\"rows\":["
                          "{\"inputs\":{\"a\":0,\"b\":0},\"outputs\":{\"c\":0},\"mpl\":\"r0\"},"
                          "{\"inputs\":{\"a\":0,\"b\":1},\"outputs\":{\"c\":0},\"mpl\":\"r1\"},"
                          "{\"inputs\":{\"a\":1,\"b\":0},\"outputs\":{\"c\":0},\"mpl\":\"r2\"},"
                          "{\"inputs\":{\"a\":1,\"b\":1},\"outputs\":{\"c\":1},\"mpl\":\"r3\"}]}]}"));
}

// ---------------------------------------------------------------------------
// The command
// ---------------------------------------------------------------------------

TEST(hardware_compiler, the_command_writes_both_files_and_prints_one_line) {
    const fs::path folder = writeFolder("run_writes_files", ladderFiles(), ladderInterfaces());
    const fs::path output = folder / "out";
    std::ostringstream out;
    ASSERT_EQ(compileHardwareRun(folder.generic_string(), "fullAdder", output.generic_string(), out), 0);
    ASSERT_EQ(out.str(), std::string("[compile-hardware] fullAdder: 4 modules -> "
                                     ".debug/hardware_compiler_tests/run_writes_files/out/fullAdder.sv\n"));
    const HardwareCompileResult result = compileHardware(folder, "fullAdder");
    const auto readText = [](const fs::path& path) {
        std::ifstream in(path, std::ios::binary);
        std::ostringstream text;
        text << in.rdbuf();
        return text.str();
    };
    assertText(readText(output / "fullAdder.sv"), emitSystemVerilog(result.design));
    assertText(readText(output / "fullAdder.hw.json"), emitHardwareJson(result.design));
    std::ostringstream single;
    ASSERT_EQ(compileHardwareRun(folder.generic_string(), "xorGate", output.generic_string(), single), 0);
    ASSERT_EQ(single.str(), std::string("[compile-hardware] xorGate: 1 module -> "
                                        ".debug/hardware_compiler_tests/run_writes_files/out/xorGate.sv\n"));
}

TEST(hardware_compiler, the_command_writes_no_file_for_an_unsupported_construction) {
    const fs::path folder = writeLadderWith("run_refuses", "twoDrivers",
                                            "(twoDrivers[i0,i1,a,b,c]) :=\n(&(xorGate[i0,i1,a,b,c])(andGate[i0,i1,a,b,c]))\n",
                                            gateSlots());
    const fs::path output = folder / "out";
    std::ostringstream out;
    ASSERT_EQ(compileHardwareRun(folder.generic_string(), "twoDrivers", output.generic_string(), out), 2);
    ASSERT_EQ(out.str(), std::string("[compile-hardware] error twoDrivers: the output c is driven by xorGate_1 and andGate_1\n"));
    ASSERT_FALSE(fs::exists(output));
}

// ---------------------------------------------------------------------------
// Arrays: words typed by `sequence` and one cell per index (the ladder's
// ripple-carry structure, hwd_ladder.md B.7).

namespace {

// The MPL conjunction of parts, nested to the right.
std::string conjunctionOf(const std::vector<std::string>& parts) {
    std::string text = parts.back();
    for (std::size_t k = parts.size() - 1; k-- > 0;) text = "(&" + parts[k] + text + ")";
    return text;
}

std::string wordTyping(const std::string& word) { return "(sequence[N,+,i0,n," + word + "])"; }

const std::string kLongCarryTyping = "(>[m](in2[n,m,s])(sequence[N,+,i0,m,C]))";

// The ladder's cell clause: a full adder at every index, its carry out at the next index.
const std::string kCellClause =
    "(>[i,a](in2[i,a,A])(>[b](in2[i,b,B])(>[c](in2[i,c,C])(>[x](in2[i,x,S])(>[j](in2[i,j,s])"
    "(>[y](in2[j,y,C])(fullAdder[i0,i1,a,b,c,x,y])))))))";

std::vector<Slot> rippleCarrySlots() {
    return {{"N", "", false}, {"s", "", false}, {"+", "", false}, {"i0", "", false}, {"i1", "", false},
            {"n", "", false}, {"A", "", false}, {"B", "", false}, {"C", "", false}, {"S", "", false}};
}

// The ladder with an array definition `rippleCarry` of the given body.
fs::path writeArray(const std::string& test, const std::string& body) {
    return writeLadderWith(test, "rippleCarry", "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S]) :=\n" + body + "\n",
                           rippleCarrySlots());
}

std::string rippleCarryBody() {
    return conjunctionOf({wordTyping("A"), wordTyping("B"), wordTyping("S"), kLongCarryTyping, kCellClause});
}

const char* const kExpectedRippleCarrySv =
    "// rippleCarry.mpl: array; one fullAdder per index 0..n, the words are the MPL sequences\n"
    "module rippleCarry #(\n"
    "    parameter int n = 0\n"
    ") (\n"
    "    input  logic [n:0] A,\n"
    "    input  logic [n:0] B,\n"
    "    input  logic C_0,\n"
    "    output logic [n+1:1] C,\n"
    "    output logic [n:0] S\n"
    ");\n"
    "    logic [n+1:0] C_word;\n"
    "    assign C_word[0] = C_0;\n"
    "    assign C = C_word[n+1:1];\n"
    "\n"
    "    for (genvar i = 0; i <= n; i++) begin : gen_fullAdder\n"
    "        fullAdder fullAdder_1 (.a(A[i]), .b(B[i]), .c(C_word[i]), .x(S[i]), .y(C_word[i + 1]));\n"
    "    end\n"
    "endmodule\n";

}  // namespace

TEST(hardware_compiler, an_array_body_is_a_conjunction_with_a_universal_implication) {
    const Tree array(ce::parseExpr(rippleCarryBody()), &ce::deleteTree);
    ASSERT_TRUE(isArrayBody(*array));
    const Tree structure(ce::parseExpr("(&(xorGate[i0,i1,a,b,t])(andGate[i0,i1,a,b,c]))"), &ce::deleteTree);
    ASSERT_FALSE(isArrayBody(*structure));
    const Tree universal(ce::parseExpr("(>[t](xorGate[i0,i1,a,b,t])(andGate[i0,i1,t,b,c]))"), &ce::deleteTree);
    ASSERT_FALSE(isArrayBody(*universal));
    const Tree chain(ce::parseExpr("!(>[t](xorGate[i0,i1,a,b,t])!(andGate[i0,i1,t,b,c]))"), &ce::deleteTree);
    ASSERT_FALSE(isArrayBody(*chain));
}

TEST(hardware_compiler, the_ripple_carry_compiles_to_an_array_module) {
    const fs::path folder = writeArray("ripple_carry", rippleCarryBody());
    const HardwareCompileResult result = compileHardware(folder, "rippleCarry");
    ASSERT_TRUE(result.compiled);
    ASSERT_EQ(result.design.modules.size(), std::size_t(5));
    const HardwareModule& array = result.design.modules[4];
    ASSERT_EQ(array.name, std::string("rippleCarry"));
    ASSERT_TRUE(array.kind == ModuleKind::Array);
    ASSERT_EQ(array.indexParameter, std::string("n"));
    ASSERT_EQ(array.indexVariable, std::string("i"));
    ASSERT_EQ(array.cellModule, std::string("fullAdder"));
    ASSERT_EQ(array.cellMpl, std::string("(fullAdder[i0,i1,a,b,c,x,y])"));
    ASSERT_EQ(array.words.size(), std::size_t(4));
    ASSERT_EQ(array.words[0].name, std::string("A"));
    ASSERT_TRUE(array.words[0].direction == PortDirection::Input && array.words[0].high == 0 && !array.words[0].split);
    ASSERT_EQ(array.words[2].name, std::string("C"));
    ASSERT_TRUE(array.words[2].direction == PortDirection::Output && array.words[2].high == 1 && array.words[2].split);
    ASSERT_EQ(array.words[3].name, std::string("S"));
    ASSERT_TRUE(array.words[3].direction == PortDirection::Output && array.words[3].high == 0 && !array.words[3].split);
    ASSERT_EQ(array.cell.size(), std::size_t(5));
    ASSERT_EQ(array.cell[2].port, std::string("c"));
    ASSERT_TRUE(array.cell[2].word == "C" && array.cell[2].offset == 0 && array.cell[2].direction == PortDirection::Input);
    ASSERT_TRUE(array.cell[4].word == "C" && array.cell[4].offset == 1 && array.cell[4].direction == PortDirection::Output);
    ASSERT_EQ(array.ports.size(), std::size_t(5));
    ASSERT_EQ(array.ports[2].name, std::string("C_0"));
    ASSERT_EQ(array.ports[3].range, std::string("[n+1:1]"));
    assertText(emitModule(array), kExpectedRippleCarrySv);
    const nlohmann::ordered_json json = nlohmann::ordered_json::parse(emitHardwareJson(result.design));
    const nlohmann::ordered_json& entry = json["modules"][4];
    ASSERT_EQ(entry["kind"].get<std::string>(), std::string("array"));
    ASSERT_EQ(entry["parameter"].get<std::string>(), std::string("n"));
    ASSERT_EQ(entry["index"].get<std::string>(), std::string("i"));
    ASSERT_EQ(entry["ports"][3]["range"].get<std::string>(), std::string("[n+1:1]"));
    ASSERT_TRUE(entry["words"][2]["split"].get<bool>());
    ASSERT_EQ(entry["cell"]["module"].get<std::string>(), std::string("fullAdder"));
    ASSERT_EQ(entry["cell"]["connections"]["y"]["word"].get<std::string>(), std::string("C"));
    ASSERT_EQ(entry["cell"]["connections"]["y"]["offset"].get<int>(), 1);
}

TEST(hardware_compiler, an_array_of_one_gate_has_whole_words_and_a_constant) {
    // c(i) = a(i) AND 1 at every index: no next index, no split word, a constant on an input port.
    const std::string body = conjunctionOf(
        {wordTyping("A"), wordTyping("S"), "(>[i,a](in2[i,a,A])(>[x](in2[i,x,S])(andGate[i0,i1,a,i1,x])))"});
    const fs::path folder = writeLadderWith(
        "gate_array", "maskWord", "(maskWord[N,+,i0,i1,n,A,S]) :=\n" + body + "\n",
        {{"N", "", false}, {"+", "", false}, {"i0", "", false}, {"i1", "", false}, {"n", "", false}, {"A", "", false},
         {"S", "", false}});
    const HardwareCompileResult result = compileHardware(folder, "maskWord");
    ASSERT_TRUE(result.compiled);
    const HardwareModule& array = result.design.modules.back();
    assertText(emitModule(array),
               "// maskWord.mpl: array; one andGate per index 0..n, the words are the MPL sequences\n"
               "module maskWord #(\n    parameter int n = 0\n) (\n    input  logic [n:0] A,\n    output logic [n:0] S\n);\n"
               "    for (genvar i = 0; i <= n; i++) begin : gen_andGate\n"
               "        andGate andGate_1 (.a(A[i]), .b(1'b1), .c(S[i]));\n"
               "    end\nendmodule\n");
}

TEST(hardware_compiler, array_elements_other_than_typings_and_one_cell_clause_are_refused) {
    const fs::path stray = writeArray("array_stray", conjunctionOf({wordTyping("A"), wordTyping("B"), wordTyping("S"),
                                                                    kLongCarryTyping, "(fullAdder[i0,i1,n,n,n,n,n])",
                                                                    kCellClause}));
    ASSERT_EQ(compileError(stray, "rippleCarry"),
              std::string("rippleCarry: (fullAdder[i0,i1,n,n,n,n,n]) is neither a word typing (sequence[N,+,i0,n,W]) nor"
                          " the cell clause"));
    const fs::path twice = writeArray("array_two_clauses", conjunctionOf({wordTyping("A"), wordTyping("B"), wordTyping("S"),
                                                                          kLongCarryTyping, kCellClause, kCellClause}));
    ASSERT_EQ(compileError(twice, "rippleCarry"),
              std::string("rippleCarry: the array has two cell clauses; the second is ") + kCellClause);
    const fs::path typedTwice = writeArray(
        "array_typed_twice", conjunctionOf({wordTyping("A"), wordTyping("A"), wordTyping("B"), wordTyping("S"),
                                            kLongCarryTyping, kCellClause}));
    ASSERT_EQ(compileError(typedTwice, "rippleCarry"), std::string("rippleCarry: the word A is typed twice"));
    const fs::path start = writeArray("array_start", conjunctionOf({"(sequence[N,+,i1,n,A])", wordTyping("B"),
                                                                    wordTyping("S"), kLongCarryTyping, kCellClause}));
    ASSERT_EQ(compileError(start, "rippleCarry"),
              std::string("rippleCarry: the typing (sequence[N,+,i1,n,A]) starts the word at i1; a word starts at the"
                          " index i0"));
    const fs::path untyped = writeArray("array_untyped",
                                        conjunctionOf({wordTyping("A"), wordTyping("S"), kLongCarryTyping, kCellClause}));
    ASSERT_EQ(compileError(untyped, "rippleCarry"),
              std::string("rippleCarry: the premise (in2[i,b,B]) names B as the successor function; an earlier element"
                          " names s"));
}

TEST(hardware_compiler, array_cell_clauses_read_function_values_and_apply_one_module_of_bits) {
    const auto clause = [](const std::string& text) {
        return conjunctionOf({wordTyping("A"), wordTyping("B"), wordTyping("S"), kLongCarryTyping, text});
    };
    const fs::path premise = writeArray(
        "array_premise", clause("(>[i,a](in[a,N])(>[b](in2[i,b,B])(fullAdder[i0,i1,a,b,a,b,a])))"));
    ASSERT_EQ(compileError(premise, "rippleCarry"),
              std::string("rippleCarry: the premise (in[a,N]) of the cell clause is not one function value (in2[i,v,W])"));
    const fs::path own = writeArray(
        "array_own_index", clause("(>[i](in2[i,i,A])(>[b](in2[i,b,B])(fullAdder[i0,i1,i,b,i,b,i])))"));
    ASSERT_EQ(compileError(own, "rippleCarry"),
              std::string("rippleCarry: the premise (in2[i,i,A]) gives no new bound variable its value"));
    const fs::path atomic = writeArray(
        "array_atomic_cell", clause("(>[i,a](in2[i,a,A])(>[b](in2[i,b,B])(in3[a,b,a,+])))"));
    ASSERT_EQ(compileError(atomic, "rippleCarry"),
              std::string("rippleCarry: the cell (in3[a,b,a,+]) applies the atomic MPL in3, which has no hardware form"));
    const fs::path argument = writeArray(
        "array_argument",
        clause("(>[i,a](in2[i,a,A])(>[b](in2[i,b,B])(>[c](in2[i,c,C])(>[x](in2[i,x,S])(fullAdder[i0,i1,a,b,c,x,n])))))"));
    ASSERT_EQ(compileError(argument, "rippleCarry"),
              std::string("rippleCarry: the argument n of the cell (fullAdder[i0,i1,a,b,c,x,n]) is neither a word's value"
                          " the clause reads nor a constant i0 or i1"));
    const fs::path far = writeArray(
        "array_far_index",
        clause("(>[i,a](in2[i,a,A])(>[j](in2[i,j,s])(>[k](in2[j,k,s])(>[y](in2[k,y,C])(fullAdder[i0,i1,a,a,a,y,y])))))"));
    ASSERT_EQ(compileError(far, "rippleCarry"),
              std::string("rippleCarry: the premise (in2[j,k,s]) reaches past the next index; a cell reads its own index"
                          " and the next one"));
}

TEST(hardware_compiler, array_words_are_driven_exactly_within_their_indices) {
    const auto withTypings = [](const std::vector<std::string>& typings, const std::string& text) {
        std::vector<std::string> parts = typings;
        parts.push_back(text);
        return conjunctionOf(parts);
    };
    // The carry word typed 0..n but driven at the next index.
    const fs::path outside = writeArray("array_outside", withTypings({wordTyping("A"), wordTyping("B"), wordTyping("S"),
                                                                      wordTyping("C")}, kCellClause));
    ASSERT_EQ(compileError(outside, "rippleCarry"),
              std::string("rippleCarry: the cell drives C at the index after n, outside the word's indices 0..n"));
    // The carry word typed 0..n+1 but driven at the cell's own index: its last element has no driver.
    const std::string ownIndex =
        "(>[i,a](in2[i,a,A])(>[b](in2[i,b,B])(>[x](in2[i,x,S])(>[y](in2[i,y,C])(fullAdder[i0,i1,a,b,a,x,y])))))";
    const fs::path undriven = writeArray("array_undriven", withTypings({wordTyping("A"), wordTyping("B"), wordTyping("S"),
                                                                        kLongCarryTyping}, ownIndex));
    ASSERT_EQ(compileError(undriven, "rippleCarry"),
              std::string("rippleCarry: the element of C after n is driven by no cell"));
    // The sum word driven by both outputs.
    const std::string twoDrivers =
        "(>[i,a](in2[i,a,A])(>[b](in2[i,b,B])(>[c](in2[i,c,C])(>[x](in2[i,x,S])(>[y](in2[i,y,S])"
        "(fullAdder[i0,i1,a,b,c,x,y]))))))";
    const fs::path doubled = writeArray("array_two_drivers", withTypings({wordTyping("A"), wordTyping("B"), wordTyping("S"),
                                                                          kLongCarryTyping}, twoDrivers));
    ASSERT_EQ(compileError(doubled, "rippleCarry"), std::string("rippleCarry: the word S is driven by two outputs of the cell"));
    // A typed word the cell never touches.
    const std::string noB =
        "(>[i,a](in2[i,a,A])(>[c](in2[i,c,C])(>[x](in2[i,x,S])(>[j](in2[i,j,s])(>[y](in2[j,y,C])"
        "(fullAdder[i0,i1,a,a,c,x,y]))))))";
    const fs::path loose = writeArray("array_loose_word", withTypings({wordTyping("A"), wordTyping("B"), wordTyping("S"),
                                                                       kLongCarryTyping}, noB));
    ASSERT_EQ(compileError(loose, "rippleCarry"), std::string("rippleCarry: the word B is not connected to the cell"));
    // The cell reads the element it drives.
    const std::string own =
        "(>[i,a](in2[i,a,A])(>[b](in2[i,b,B])(>[x](in2[i,x,S])(>[j](in2[i,j,s])(>[y](in2[j,y,C])"
        "(fullAdder[i0,i1,a,b,x,x,y]))))))";
    const fs::path cycle = writeArray("array_own_element", withTypings({wordTyping("A"), wordTyping("B"), wordTyping("S"),
                                                                        kLongCarryTyping}, own));
    ASSERT_EQ(compileError(cycle, "rippleCarry"), std::string("rippleCarry: the cell reads the element of S that it drives"));
}

TEST(hardware_compiler, an_array_parameter_is_a_word_the_top_index_a_constant_or_the_number_structure) {
    std::vector<Slot> slots = rippleCarrySlots();
    slots.push_back({"z", "input", false});
    const fs::path folder = writeLadderWith("array_parameter", "rippleCarry",
                                            "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S,z]) :=\n" + rippleCarryBody() + "\n", slots);
    ASSERT_EQ(compileError(folder, "rippleCarry"),
              std::string("rippleCarry: the parameter z is neither a word (typed by sequence), the top index, a constant i0"
                          " or i1, nor a name of the number set, the addition or the successor function"));
}

TEST(hardware_compiler, a_structure_does_not_instantiate_an_array) {
    Files files = ladderFiles();
    files.emplace_back("rippleCarry", "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S]) :=\n" + rippleCarryBody() + "\n");
    files.emplace_back("user", "(user[i0,i1,a,b,c]) :=\n(&(xorGate[i0,i1,a,b,c])(rippleCarry[a,a,a,i0,i1,a,a,a,a,a]))\n");
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("rippleCarry", rippleCarrySlots());
    interfaces.emplace_back("user", gateSlots());
    const fs::path folder = writeFolder("array_instance", files, interfaces);
    ASSERT_EQ(compileError(folder, "user"),
              std::string("user: the application (rippleCarry[a,a,a,i0,i1,a,a,a,a,a]) applies the array rippleCarry; a"
                          " structure instantiates modules of bits only"));
}

TEST(hardware_compiler, emit_word_ports_array_headers_and_array_bodies) {
    assertText(emitPortDeclaration({"A", PortDirection::Input, "[n:0]"}, false), "    input  logic [n:0] A,\n");
    assertText(emitPortDeclaration({"C", PortDirection::Output, "[n+1:1]"}, true), "    output logic [n+1:1] C\n");
    HardwareModule array;
    array.name = "pass";
    array.kind = ModuleKind::Array;
    array.indexParameter = "top";
    array.indexVariable = "k";
    array.cellModule = "andGate";
    array.cellMpl = "(andGate[i0,i1,a,b,c])";
    array.words = {{"A", 0, PortDirection::Input, false}, {"Q", 1, PortDirection::Output, true}};
    array.ports = {{"A", PortDirection::Input, "[top:0]"}, {"Q_0", PortDirection::Input, ""},
                   {"Q", PortDirection::Output, "[top+1:1]"}};
    array.cell = {{"a", PortDirection::Input, "A", 0, -1}, {"b", PortDirection::Input, "Q", 0, -1},
                  {"c", PortDirection::Output, "Q", 1, -1}};
    assertText(emitModuleComment(array), "// pass.mpl: array; one andGate per index 0..top, the words are the MPL sequences\n");
    assertText(emitModuleOpening(array),
               "module pass #(\n    parameter int top = 0\n) (\n    input  logic [top:0] A,\n    input  logic Q_0,\n"
               "    output logic [top+1:1] Q\n);\n");
    assertText(emitArrayBody(array),
               "    logic [top+1:0] Q_word;\n    assign Q_word[0] = Q_0;\n    assign Q = Q_word[top+1:1];\n\n"
               "    for (genvar k = 0; k <= top; k++) begin : gen_andGate\n"
               "        andGate andGate_1 (.a(A[k]), .b(Q_word[k]), .c(Q_word[k + 1]));\n    end\n");
}
