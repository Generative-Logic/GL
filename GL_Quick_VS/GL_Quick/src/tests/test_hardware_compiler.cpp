/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "test_harness.hpp"
#include "../hardware/hardware_compiler.hpp"
#include "../compiler.hpp"
#include "../json.hpp"
#include "../project_paths.hpp"

#include <algorithm>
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
// with the atomic MPLs =, in2 and in3 first. A folder whose definitions type
// words also gets the atomic `in` and the MPLs the compiler reads by name
// (`sequence`, `strictOrder`, `preorder`, as files/definitions defines them)
// that the test does not write itself.
fs::path writeFolder(const std::string& test, const Files& given, const Interfaces& givenInterfaces) {
    const fs::path folder = fs::path(".debug") / "hardware_compiler_tests" / test;
    std::error_code error;
    fs::remove_all(folder, error);
    fs::create_directories(folder);
    Files files = given;
    Interfaces interfaces = givenInterfaces;
    const bool words = std::any_of(files.begin(), files.end(),
                                   [](const auto& file) { return file.second.find("(sequence[") != std::string::npos; });
    if (words) {
        for (const std::string name : {"sequence", "strictOrder", "preorder"}) {
            const bool own = std::any_of(files.begin(), files.end(), [&name](const auto& file) { return file.first == name; });
            if (own) continue;
            const std::pair<std::vector<std::string>, std::string> definition = namedDefinition(name);
            std::string line = "(" + name + "[";
            std::vector<Slot> slots;
            for (std::size_t j = 0; j < definition.first.size(); ++j) {
                line += (j == 0 ? "" : ",") + definition.first[j];
                slots.push_back({definition.first[j], "", false});
            }
            files.emplace_back(name, line + "]) :=\n" + definition.second + "\n");
            interfaces.emplace_back(name, slots);
        }
    }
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
    add("in2", true, {{"1", "input", false}, {"2", "output", true}, {"3", "", false}});
    add("in3", true, {{"1", "input", false}, {"2", "input", false}, {"3", "output", true}, {"4", "", false}});
    if (words) add("in", true, {{"1", "input", false}, {"2", "", false}});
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
    ASSERT_EQ(table.size(), std::size_t(4));
    ASSERT_TRUE(table.at("=").atomic);
    ASSERT_TRUE(table.at("in2").atomic);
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
    // An untyped read-only input word (like sumWord's C) compiles with typed = false;
    // an untyped output word is refused, and a conflicting successor name is refused.
    const fs::path untypedInput = writeArray("array_untyped_input",
                                             conjunctionOf({wordTyping("A"), wordTyping("S"), kLongCarryTyping, kCellClause}));
    const HardwareCompileResult untypedOk = compileHardware(untypedInput, "rippleCarry");
    ASSERT_TRUE(untypedOk.compiled);
    const auto bWord = std::find_if(untypedOk.design.modules.back().words.begin(),
                                    untypedOk.design.modules.back().words.end(),
                                    [](const HardwareWord& w) { return w.name == "B"; });
    ASSERT_TRUE(bWord != untypedOk.design.modules.back().words.end() && !bWord->typed
                && bWord->direction == PortDirection::Input);
    const fs::path untypedOutput = writeArray("array_untyped_output",
                                              conjunctionOf({wordTyping("A"), wordTyping("B"), kLongCarryTyping, kCellClause}));
    ASSERT_EQ(compileError(untypedOutput, "rippleCarry"),
              std::string("rippleCarry: the output word S is not typed by sequence; only read-only input words may omit sequence"));
    std::string badSuccessorClause = kCellClause;
    badSuccessorClause.replace(badSuccessorClause.find("(in2[i,j,s])"), std::string("(in2[i,j,s])").size(), "(in2[i,j,B])");
    const fs::path badSuccessor = writeArray("array_bad_successor",
                                             conjunctionOf({wordTyping("A"), wordTyping("S"), kLongCarryTyping,
                                                            badSuccessorClause}));
    ASSERT_EQ(compileError(badSuccessor, "rippleCarry"),
              std::string("rippleCarry: the premise (in2[i,j,B]) names B as the successor function; an earlier element"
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
                          " the clause reads, a constant i0 or i1, nor a one-bit parameter every cell reads"));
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
              std::string("rippleCarry: the parameter z is neither a word (typed by sequence), a bit the cell reads, the top"
                          " index, a constant i0 or i1, nor a name of the number set, the addition or the successor"
                          " function"));
}

TEST(hardware_compiler, a_structure_of_arrays_applies_modules_of_words_only) {
    Files files = ladderFiles();
    files.emplace_back("rippleCarry", "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S]) :=\n" + rippleCarryBody() + "\n");
    files.emplace_back("user", "(user[i0,i1,a,b,c]) :=\n(&(xorGate[i0,i1,a,b,c])(rippleCarry[a,a,a,i0,i1,a,a,a,a,a]))\n");
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("rippleCarry", rippleCarrySlots());
    interfaces.emplace_back("user", gateSlots());
    const fs::path folder = writeFolder("array_instance", files, interfaces);
    ASSERT_EQ(compileError(folder, "user"),
              std::string("user: the application (xorGate[i0,i1,a,b,c]) applies the module of bits xorGate; a structure of"
                          " arrays applies modules of words only"));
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

namespace {

// The ladder's multiplexer gate (HWD ladder 2): c = a when q = 0, c = b when q = 1; eight rows in MPL row order.
std::string muxGateMpl() {
    std::string rows;
    for (int k = 0; k < 8; ++k) {
        const int q = k / 4, a = (k / 2) % 2, b = k % 2;
        const int c = q == 0 ? a : b;
        rows += "!(&(=[q,i" + std::to_string(q) + "])(&(=[a,i" + std::to_string(a) + "])(&(=[b,i" + std::to_string(b)
                + "])(=[c,i" + std::to_string(c) + "]))))";
    }
    // A disjunction of the eight negated rows, nested to the right.
    std::vector<std::string> parts;
    for (std::size_t start = 0; start < rows.size();) {
        std::size_t depth = 0, end = start;
        for (; end < rows.size(); ++end) {
            if (rows[end] == '(') ++depth;
            if (rows[end] == ')' && --depth == 0) break;
        }
        parts.push_back(rows.substr(start, end + 1 - start));
        start = end + 1;
    }
    std::string text = parts.back();
    for (std::size_t k = parts.size() - 1; k-- > 0;) text = "(&" + parts[k] + text + ")";
    return "(muxGate[i0,i1,q,a,b,c]) :=\n!" + text + "\n";
}

std::vector<Slot> muxGateSlots() {
    return {{"i0", "", false}, {"i1", "", false}, {"q", "input", false}, {"a", "input", false},
            {"b", "input", false}, {"c", "output", true}};
}

std::vector<Slot> wordSlots(const std::vector<std::string>& names) {
    std::vector<Slot> slots;
    for (const std::string& name : names) slots.push_back({name, "", false});
    return slots;
}

// The ladder's multiplexer word: C = A when q = 0, C = B when q = 1, one multiplexer gate per index, q shared by all.
const std::string kMuxWordBody =
    "(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,B])(&(sequence[N,+,i0,n,C])"
    "(>[i,a](in2[i,a,A])(>[b](in2[i,b,B])(>[c](in2[i,c,C])(muxGate[i0,i1,q,a,b,c])))))))";

// The ladder's AND chain: E(i+1) = E(i) AND X(i), the word E over 0..n+1 typed as an existence.
const std::string kAndChainBody =
    "(&(sequence[N,+,i0,n,X])(&!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,E]))"
    "(>[i,x](in2[i,x,X])(>[e](in2[i,e,E])(>[j](in2[i,j,s])(>[f](in2[j,f,E])(andGate[i0,i1,e,x,f])))))))";

fs::path writeMuxWord(const std::string& test, const std::string& body) {
    Files files = ladderFiles();
    files.emplace_back("muxGate", muxGateMpl());
    files.emplace_back("muxWord", "(muxWord[N,+,i0,i1,n,q,A,B,C]) :=\n" + body + "\n");
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("muxGate", muxGateSlots());
    interfaces.emplace_back("muxWord", wordSlots({"N", "+", "i0", "i1", "n", "q", "A", "B", "C"}));
    return writeFolder(test, files, interfaces);
}

fs::path writeAndChain(const std::string& test, const std::string& body) {
    return writeLadderWith(test, "andChain", "(andChain[N,s,+,i0,i1,n,X,E]) :=\n" + body + "\n",
                           wordSlots({"N", "s", "+", "i0", "i1", "n", "X", "E"}));
}

}  // namespace

TEST(hardware_compiler, a_long_word_typed_as_an_existence_compiles_like_the_for_all_form) {
    const fs::path existence = writeAndChain("and_chain_existence", kAndChainBody);
    const HardwareCompileResult result = compileHardware(existence, "andChain");
    ASSERT_TRUE(result.compiled);
    const HardwareModule& array = result.design.modules.back();
    ASSERT_TRUE(array.kind == ModuleKind::Array);
    ASSERT_EQ(array.words.size(), std::size_t(2));
    ASSERT_TRUE(array.words[1].name == "E" && array.words[1].high == 1 && array.words[1].split);
    assertText(emitModule(array),
               "// andChain.mpl: array; one andGate per index 0..n, the words are the MPL sequences\n"
               "module andChain #(\n    parameter int n = 0\n) (\n    input  logic [n:0] X,\n    input  logic E_0,\n"
               "    output logic [n+1:1] E\n);\n"
               "    logic [n+1:0] E_word;\n    assign E_word[0] = E_0;\n    assign E = E_word[n+1:1];\n\n"
               "    for (genvar i = 0; i <= n; i++) begin : gen_andGate\n"
               "        andGate andGate_1 (.a(E_word[i]), .b(X[i]), .c(E_word[i + 1]));\n    end\nendmodule\n");
    // The for-all form of the same word gives the same module.
    std::string forAll = kAndChainBody;
    forAll.replace(forAll.find("!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,E]))"),
                   std::string("!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,E]))").size(),
                   "(>[m](in2[n,m,s])(sequence[N,+,i0,m,E]))");
    const HardwareCompileResult same = compileHardware(writeAndChain("and_chain_for_all", forAll), "andChain");
    ASSERT_TRUE(same.compiled);
    assertText(emitModule(same.design.modules.back()), emitModule(array));
}

TEST(hardware_compiler, an_existence_typing_must_type_the_word_up_to_the_bound_index) {
    std::string end = kAndChainBody;
    end.replace(end.find("!(sequence[N,+,i0,m,E])"), std::string("!(sequence[N,+,i0,m,E])").size(),
                "!(sequence[N,+,i0,n,E])");
    ASSERT_EQ(compileError(writeAndChain("and_chain_end", end), "andChain"),
              std::string("andChain: the typing (sequence[N,+,i0,n,E]) ends the word at n, not at the bound index m"));
    std::string premise = kAndChainBody;
    premise.replace(premise.find("!(>[m](in2[n,m,s])"), std::string("!(>[m](in2[n,m,s])").size(), "!(>[m](in2[m,n,s])");
    ASSERT_EQ(compileError(writeAndChain("and_chain_premise", premise), "andChain"),
              std::string("andChain: the typing !(>[m](in2[m,n,s])!(sequence[N,+,i0,m,E])) is not"
                          " !(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))"));
}

TEST(hardware_compiler, a_bit_every_cell_reads_is_one_input_port_of_the_array) {
    const HardwareCompileResult result = compileHardware(writeMuxWord("mux_word", kMuxWordBody), "muxWord");
    ASSERT_TRUE(result.compiled);
    const HardwareModule& array = result.design.modules.back();
    ASSERT_EQ(array.bits, std::vector<std::string>{"q"});
    ASSERT_EQ(array.ports.size(), std::size_t(4));
    ASSERT_TRUE(array.ports[0].name == "q" && array.ports[0].direction == PortDirection::Input && array.ports[0].range.empty());
    ASSERT_TRUE(array.cell[0].bit == "q" && array.cell[0].word.empty() && array.cell[0].constant == -1);
    assertText(emitModule(array),
               "// muxWord.mpl: array; one muxGate per index 0..n, the words are the MPL sequences\n"
               "module muxWord #(\n    parameter int n = 0\n) (\n    input  logic q,\n    input  logic [n:0] A,\n"
               "    input  logic [n:0] B,\n    output logic [n:0] C\n);\n"
               "    for (genvar i = 0; i <= n; i++) begin : gen_muxGate\n"
               "        muxGate muxGate_1 (.q(q), .a(A[i]), .b(B[i]), .c(C[i]));\n    end\nendmodule\n");
    const nlohmann::ordered_json json = nlohmann::ordered_json::parse(emitHardwareJson(result.design));
    const nlohmann::ordered_json& entry = json["modules"].back();
    ASSERT_EQ(entry["bits"][0].get<std::string>(), std::string("q"));
    ASSERT_EQ(entry["cell"]["connections"]["q"].get<std::string>(), std::string("q"));
    ASSERT_EQ(entry["cell"]["connections"]["a"]["word"].get<std::string>(), std::string("A"));
}

TEST(hardware_compiler, a_shared_bit_drives_no_cell_output) {
    std::string output = kMuxWordBody;
    output.replace(output.find("(muxGate[i0,i1,q,a,b,c])"), std::string("(muxGate[i0,i1,q,a,b,c])").size(),
                   "(muxGate[i0,i1,c,a,b,q])");
    ASSERT_EQ(compileError(writeMuxWord("mux_word_output", output), "muxWord"),
              std::string("muxWord: the cell (muxGate[i0,i1,c,a,b,q]) connects the parameter q to the output c of muxGate;"
                          " a bit every cell shares is an input of the cells"));
}

namespace {

// Ladder 2's NOT gate and NOT word, its subtractor A - B = A + NOT B + 1 over the ripple carry, and its incrementer
// over the half adder chain (files/definitions, whitespace removed).
const std::string kNotGateMpl = "(notGate[i0,i1,a,c]) :=\n!(&!(&(=[a,i0])(=[c,i1]))!(&(=[a,i1])(=[c,i0])))\n";
const std::string kNotWordMpl =
    "(notWord[N,+,i0,i1,n,A,B]) :=\n(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,B])"
    "(>[i,a](in2[i,a,A])(>[b](in2[i,b,B])(notGate[i0,i1,a,b])))))\n";
const std::string kHalfAdderMpl = "(halfAdder[i0,i1,a,c,x,y]) :=\n(&(xorGate[i0,i1,a,c,x])(andGate[i0,i1,a,c,y]))\n";
const std::string kHalfAdderChainMpl =
    "(halfAdderChain[N,s,+,i0,i1,n,A,C,S]) :=\n(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,S])(&(>[m](in2[n,m,s])"
    "(sequence[N,+,i0,m,C]))(>[i,a](in2[i,a,A])(>[c](in2[i,c,C])(>[x](in2[i,x,S])(>[j](in2[i,j,s])(>[y](in2[j,y,C])"
    "(halfAdder[i0,i1,a,c,x,y])))))))))\n";
const std::string kSubtractorBody =
    "!(>[E](notWord[N,+,i0,i1,n,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])(in2[i0,i1,C])))";

// The ladder's gates, the full adder, the ripple carry, the NOT gate and word, the half adder and its chain, and one
// more definition `name` with the word slots `slots`.
fs::path writeWordLadder(const std::string& test, const std::string& name, const std::string& text,
                         const std::vector<std::string>& slots) {
    Files files = ladderFiles();
    files.emplace_back("rippleCarry", "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S]) :=\n" + rippleCarryBody() + "\n");
    files.emplace_back("notGate", kNotGateMpl);
    files.emplace_back("notWord", kNotWordMpl);
    files.emplace_back("halfAdder", kHalfAdderMpl);
    files.emplace_back("halfAdderChain", kHalfAdderChainMpl);
    files.emplace_back(name, text);
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("rippleCarry", rippleCarrySlots());
    interfaces.emplace_back("notGate",
                            std::vector<Slot>{{"i0", "", false}, {"i1", "", false}, {"a", "input", false}, {"c", "output", true}});
    interfaces.emplace_back("notWord", wordSlots({"N", "+", "i0", "i1", "n", "A", "B"}));
    interfaces.emplace_back("halfAdder", std::vector<Slot>{{"i0", "", false}, {"i1", "", false}, {"a", "input", false},
                                                           {"c", "input", false}, {"x", "", true}, {"y", "", true}});
    interfaces.emplace_back("halfAdderChain", wordSlots({"N", "s", "+", "i0", "i1", "n", "A", "C", "S"}));
    interfaces.emplace_back(name, wordSlots(slots));
    return writeFolder(test, files, interfaces);
}

fs::path writeSubtractor(const std::string& test, const std::string& body) {
    return writeWordLadder(test, "subtractor", "(subtractor[N,s,+,i0,i1,n,A,B,C,D]) :=\n" + body + "\n",
                           {"N", "s", "+", "i0", "i1", "n", "A", "B", "C", "D"});
}

const char* const kExpectedSubtractorSv =
    "// subtractor.mpl: structure of arrays; inner words are the MPL witnesses, instances the MPL applications in order\n"
    "module subtractor #(\n"
    "    parameter int n = 0\n"
    ") (\n"
    "    input  logic [n:0] A,\n"
    "    input  logic [n:0] B,\n"
    "    output logic [n+1:1] C,\n"
    "    output logic [n:0] D\n"
    ");\n"
    "    logic [n:0] E;\n"
    "\n"
    "    notWord #(.n(n)) notWord_1 (.A(B), .B(E));\n"
    "    rippleCarry #(.n(n)) rippleCarry_1 (.A(A), .B(E), .C_0(1'b1), .C(C), .S(D));\n"
    "endmodule\n";

}  // namespace

TEST(hardware_compiler, a_structure_of_arrays_passes_the_top_index_on_and_ties_element_zero) {
    const HardwareCompileResult result = compileHardware(writeSubtractor("subtractor", kSubtractorBody), "subtractor");
    ASSERT_TRUE(result.compiled);
    const HardwareModule& top = result.design.modules.back();
    ASSERT_TRUE(top.kind == ModuleKind::ArrayStructure);
    ASSERT_EQ(top.indexParameter, std::string("n"));
    ASSERT_TRUE(top.shiftParameter.empty());
    ASSERT_EQ(top.parameterRoles, (std::vector<std::string>{"set", "successor", "plus", "constant", "constant", "top", "word",
                                                            "word", "word", "word"}));
    ASSERT_EQ(top.wires, std::vector<std::string>{"E"});
    ASSERT_EQ(top.facts.size(), std::size_t(1));
    ASSERT_TRUE(top.facts[0].word == "C" && top.facts[0].value == 1 && top.facts[0].mpl == "(in2[i0,i1,C])");
    ASSERT_EQ(top.words.size(), std::size_t(5));
    ASSERT_TRUE(top.words[2].name == "C" && top.words[2].split && top.words[2].zero == 1 && top.words[2].high == 1);
    ASSERT_TRUE(top.words[4].name == "E" && top.words[4].inner && top.words[4].direction == PortDirection::Output);
    assertText(emitModule(top), kExpectedSubtractorSv);
    const nlohmann::ordered_json json = nlohmann::ordered_json::parse(emitHardwareJson(result.design));
    const nlohmann::ordered_json& entry = json["modules"].back();
    ASSERT_EQ(entry["kind"].get<std::string>(), std::string("array_structure"));
    ASSERT_EQ(entry["parameter"].get<std::string>(), std::string("n"));
    ASSERT_FALSE(entry.contains("shift"));
    ASSERT_EQ(entry["instances"][1]["parameters"]["n"].get<std::string>(), std::string("n"));
    ASSERT_EQ(entry["instances"][1]["connections"]["C_0"].get<int>(), 1);
    ASSERT_EQ(entry["instances"][1]["connections"]["B"].get<std::string>(), std::string("E"));
    ASSERT_EQ(entry["facts"][0]["mpl"].get<std::string>(), std::string("(in2[i0,i1,C])"));
    ASSERT_TRUE(entry["words"][4]["inner"].get<bool>());
    ASSERT_EQ(entry["words"][2]["zero"].get<int>(), 1);
}

TEST(hardware_compiler, a_structure_of_arrays_without_a_witness_and_an_untied_split_word) {
    // The incrementer: one array and the carry in tied to 1.
    const fs::path incrementer = writeWordLadder(
        "incrementer", "incrementer",
        "(incrementer[N,s,+,i0,i1,n,A,C,S]) :=\n(&(halfAdderChain[N,s,+,i0,i1,n,A,C,S])(in2[i0,i1,C]))\n",
        {"N", "s", "+", "i0", "i1", "n", "A", "C", "S"});
    const HardwareCompileResult tied = compileHardware(incrementer, "incrementer");
    ASSERT_TRUE(tied.compiled);
    assertText(emitModule(tied.design.modules.back()),
               "// incrementer.mpl: structure of arrays; inner words are the MPL witnesses, instances the MPL applications"
               " in order\nmodule incrementer #(\n    parameter int n = 0\n) (\n    input  logic [n:0] A,\n"
               "    output logic [n+1:1] C,\n    output logic [n:0] S\n);\n"
               "    halfAdderChain #(.n(n)) halfAdderChain_1 (.A(A), .C_0(1'b1), .C(C), .S(S));\nendmodule\n");
    // Without the statement the carry in stays an input bit, as in the array, and the top index may have any name.
    const fs::path open = writeWordLadder("open_carry", "chain",
                                          "(chain[M,f,p,i0,i1,k,X,Y,Z]) :=\n(halfAdderChain[M,f,p,i0,i1,k,X,Y,Z])\n",
                                          {"M", "f", "p", "i0", "i1", "k", "X", "Y", "Z"});
    const HardwareCompileResult untied = compileHardware(open, "chain");
    ASSERT_TRUE(untied.compiled);
    assertText(emitModule(untied.design.modules.back()),
               "// chain.mpl: structure of arrays; inner words are the MPL witnesses, instances the MPL applications in"
               " order\nmodule chain #(\n    parameter int k = 0\n) (\n    input  logic [k:0] X,\n    input  logic Y_0,\n"
               "    output logic [k+1:1] Y,\n    output logic [k:0] Z\n);\n"
               "    halfAdderChain #(.n(k)) halfAdderChain_1 (.A(X), .C_0(Y_0), .C(Y), .S(Z));\nendmodule\n");
}

TEST(hardware_compiler, a_structure_of_arrays_refuses_what_has_no_word_level_form) {
    const auto error = [](const std::string& test, const std::string& body) {
        return compileError(writeSubtractor(test, body), "subtractor");
    };
    ASSERT_EQ(error("soa_atomic", "!(>[E](notWord[N,+,i0,i1,n,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])(in3[A,B,D,+])))"),
              std::string("subtractor: subtractor is a specification, a statement about circuits, not a circuit: its body"
                          " applies the atomic MPL in3 in (in3[A,B,D,+]), beside its modules of words; nothing is compiled"
                          " to hardware"));
    ASSERT_EQ(error("soa_index", "!(>[E](notWord[N,+,i0,i1,n,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])(in2[n,i1,C])))"),
              std::string("subtractor: subtractor is a specification, a statement about circuits, not a circuit: its body"
                          " applies the atomic MPL in2 in (in2[n,i1,C]), beside its modules of words; nothing is compiled"
                          " to hardware"));
    ASSERT_EQ(error("soa_whole", "!(>[E](notWord[N,+,i0,i1,n,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])(in2[i0,i1,A])))"),
              std::string("subtractor: the statement (in2[i0,i1,A]) gives element 0 of A, which is no input bit of a word an"
                          " array splits"));
    ASSERT_EQ(error("soa_twice", "!(>[E](notWord[N,+,i0,i1,n,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])"
                                 "(&(in2[i0,i1,C])(in2[i0,i0,C]))))"),
              std::string("subtractor: the statement (in2[i0,i0,C]) gives element 0 of C a second value"));
    ASSERT_EQ(error("soa_top", "!(>[E](notWord[N,+,i0,i1,A,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])(in2[i0,i1,C])))"),
              std::string("subtractor: the application (rippleCarry[N,s,+,i0,i1,n,A,E,C,D]) names n as the top index; an"
                          " earlier element names A"));
    ASSERT_EQ(error("soa_role", "!(>[E](notWord[N,+,i0,i1,n,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,n,E,C,D])(in2[i0,i1,C])))"),
              std::string("subtractor: the application (rippleCarry[N,s,+,i0,i1,n,n,E,C,D]) uses the parameter n as a word;"
                          " an earlier element uses it as the top index"));
    ASSERT_EQ(error("soa_unused", "!(>[E](notWord[N,+,i0,i1,n,B,E])!(rippleCarry[N,s,+,i0,i1,n,A,E,C,A]))"),
              std::string("subtractor: the parameter D is used by no application"));
    ASSERT_EQ(error("soa_split_witness", "!(>[E](rippleCarry[N,s,+,i0,i1,n,A,B,E,D])!(notWord[N,+,i0,i1,n,A,C]))"),
              std::string("subtractor: the witness E meets the split word C of rippleCarry; a witness word meets whole words"
                          " only"));
    ASSERT_EQ(error("soa_constant", "!(>[E](notWord[N,+,i1,i0,n,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])(in2[i0,i1,C])))"),
              std::string("subtractor: the application (notWord[N,+,i1,i0,n,B,E]) gives the constant slot i0 of notWord the"
                          " argument i1; a constant slot receives the same constant"));
    ASSERT_EQ(error("soa_driven", "!(>[E](notWord[N,+,i0,i1,n,B,E])!(&(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])"
                                  "(&(notWord[N,+,i0,i1,n,A,D])(in2[i0,i1,C]))))"),
              std::string("subtractor: the output D is driven by rippleCarry_1 and notWord_2"));
}

TEST(hardware_compiler, applies_word_module_reads_the_callees_bodies) {
    const fs::path folder = writeSubtractor("applies_word_module", kSubtractorBody);
    HardwareCompiler compiler(folder);
    ASSERT_TRUE(compiler.appliesWordModule(*parse(kSubtractorBody)));
    ASSERT_TRUE(compiler.appliesWordModule(*parse("(&(xorGate[i0,i1,a,b,c])(notWord[N,+,i0,i1,n,A,B]))")));
    ASSERT_FALSE(compiler.appliesWordModule(*parse("!(>[t](xorGate[i0,i1,a,b,t])!(andGate[i0,i1,t,b,c]))")));
    ASSERT_FALSE(compiler.appliesWordModule(*parse("(&(in2[i0,i1,C])(ghost[a,b]))")));
    // A structure of arrays is a module of words in turn.
    ASSERT_TRUE(compiler.appliesWordModule(*parse("(subtractor[N,s,+,i0,i1,n,A,B,C,D])")));
}

TEST(hardware_compiler, collect_structure_gives_witnesses_and_applications_in_mpl_order) {
    const fs::path folder = writeSubtractor("collect_structure", kSubtractorBody);
    HardwareCompiler compiler(folder);
    const MplDefinition definition = readMplDefinition(folder, "subtractor");
    std::vector<std::string> witnesses;
    std::vector<std::pair<std::string, std::size_t>> applications;
    compiler.collectStructure(definition, *parse(kSubtractorBody), witnesses, applications);
    ASSERT_EQ(witnesses, std::vector<std::string>{"E"});
    ASSERT_EQ(applications.size(), std::size_t(3));
    // A binder's witness is visible to its own premise, which defines it.
    ASSERT_TRUE(applications[0].first == "(notWord[N,+,i0,i1,n,B,E])" && applications[0].second == 1);
    ASSERT_TRUE(applications[1].first == "(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])" && applications[1].second == 1);
    ASSERT_TRUE(applications[2].first == "(in2[i0,i1,C])" && applications[2].second == 1);
    std::vector<std::string> none;
    std::vector<std::pair<std::string, std::size_t>> two;
    ASSERT_EQ(thrownError([&] {
                  compiler.collectStructure(definition, *parse("!(>[A](notWord[N,+,i0,i1,n,B,A])!(notWord[N,+,i0,i1,n,A,D]))"),
                                            none, two);
              }),
              std::string("subtractor: the witness A is also a parameter"));
}

TEST(hardware_compiler, emit_inner_words_instance_parameters_and_two_module_parameters) {
    assertText(emitWireDeclaration("E", "[n:0]"), "    logic [n:0] E;\n");
    assertText(emitWireDeclaration("t"), "    logic t;\n");
    HardwareInstance instance;
    instance.module = "shiftLeft";
    instance.name = "shiftLeft_1";
    instance.parameters = {{"n", "n"}, {"k", "k"}};
    instance.connections = {{"A", PortDirection::Input, "A", -1}, {"S", PortDirection::Output, "S", -1}};
    assertText(emitInstance(instance), "    shiftLeft #(.n(n), .k(k)) shiftLeft_1 (.A(A), .S(S));\n");
    HardwareModule module;
    module.name = "stage";
    module.kind = ModuleKind::ArrayStructure;
    module.indexParameter = "n";
    module.shiftParameter = "k";
    module.ports = {{"A", PortDirection::Input, "[n:0]"}, {"T", PortDirection::Output, "[n:0]"}};
    assertText(emitModuleOpening(module),
               "module stage #(\n    parameter int n = 0,\n    parameter int k = 0\n) (\n    input  logic [n:0] A,\n"
               "    output logic [n:0] T\n);\n");
}

namespace {

// Ladder 2's shifts (files/definitions, whitespace removed): S = A << k and R = A >> k on 0..n, zeros shifted in.
const std::string kShiftLeftClause1 = "(>[i](strictOrder[N,+,i,k])(>[](preorder[N,+,i,n])(in2[i,i0,S])))";
const std::string kShiftLeftClause2 = "(>[i,a](in2[i,a,A])(>[j](in3[i,k,j,+])(>[](preorder[N,+,j,n])(in2[j,a,S]))))";
const std::string kShiftRightBody =
    "(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,R])(&(>[i,j](in3[i,k,j,+])(>[](strictOrder[N,+,n,j])"
    "(>[](preorder[N,+,i,n])(in2[i,i0,R]))))(>[j,a](in2[j,a,A])(>[i](in3[i,k,j,+])(in2[i,a,R]))))))";

std::string shiftLeftBody(const std::string& first, const std::string& second) {
    return "(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,S])(&" + first + second + ")))";
}

fs::path writeShift(const std::string& test, const std::string& name, const std::string& body, const std::string& output) {
    return writeWordLadder(test, name, "(" + name + "[N,+,i0,n,k,A," + output + "]) :=\n" + body + "\n",
                           {"N", "+", "i0", "n", "k", "A", output});
}

const char* const kExpectedShiftLeftSv =
    "// shiftLeft.mpl: wiring; each clause assigns word elements under its index conditions, the words are the MPL"
    " sequences\n"
    "module shiftLeft #(\n"
    "    parameter int n = 0,\n"
    "    parameter int k = 0\n"
    ") (\n"
    "    input  logic [n:0] A,\n"
    "    output logic [n:0] S\n"
    ");\n"
    "    for (genvar i = 0; i <= n; i++) begin : gen_S_1\n"
    "        if (i < k && i <= n) begin\n"
    "            assign S[i] = 1'b0;\n"
    "        end\n"
    "    end\n"
    "    for (genvar i = 0; i <= n; i++) begin : gen_S_2\n"
    "        if (i + k <= n) begin\n"
    "            assign S[i + k] = A[i];\n"
    "        end\n"
    "    end\n"
    "endmodule\n";

}  // namespace

TEST(hardware_compiler, the_shifts_compile_to_wiring_arrays) {
    const fs::path left = writeShift("shift_left", "shiftLeft", shiftLeftBody(kShiftLeftClause1, kShiftLeftClause2), "S");
    const HardwareCompileResult result = compileHardware(left, "shiftLeft");
    ASSERT_TRUE(result.compiled);
    ASSERT_EQ(result.design.modules.size(), std::size_t(1));
    const HardwareModule& shift = result.design.modules[0];
    ASSERT_TRUE(shift.kind == ModuleKind::Wiring);
    ASSERT_EQ(shift.indexParameter, std::string("n"));
    ASSERT_EQ(shift.shiftParameter, std::string("k"));
    ASSERT_EQ(shift.parameterRoles,
              (std::vector<std::string>{"set", "plus", "constant", "top", "shift", "word", "word"}));
    ASSERT_EQ(shift.clauses.size(), std::size_t(2));
    ASSERT_TRUE(shift.clauses[0].constant == 0 && shift.clauses[0].source.empty() && shift.clauses[0].targetShift == 0);
    ASSERT_TRUE(shift.clauses[1].source == "A" && shift.clauses[1].targetShift == 1);
    assertText(emitModule(shift), kExpectedShiftLeftSv);
    const nlohmann::ordered_json json = nlohmann::ordered_json::parse(emitHardwareJson(result.design));
    const nlohmann::ordered_json& entry = json["modules"][0];
    ASSERT_EQ(entry["kind"].get<std::string>(), std::string("wiring"));
    ASSERT_EQ(entry["shift"].get<std::string>(), std::string("k"));
    ASSERT_EQ(entry["clauses"][0]["conditions"][0]["left"]["shift"].get<int>(), 0);
    ASSERT_EQ(entry["clauses"][0]["conditions"][0]["right"].get<std::string>(), std::string("k"));
    ASSERT_EQ(entry["clauses"][0]["value"].get<int>(), 0);
    ASSERT_EQ(entry["clauses"][1]["target"]["shift"].get<int>(), 1);
    ASSERT_EQ(entry["clauses"][1]["value"]["word"].get<std::string>(), std::string("A"));
    // The right shift: an index the step defines downwards, j - k, exists when k <= j.
    const HardwareCompileResult right = compileHardware(writeShift("shift_right", "shiftRight", kShiftRightBody, "R"),
                                                        "shiftRight");
    ASSERT_TRUE(right.compiled);
    assertText(emitWiringBody(right.design.modules[0]),
               "    for (genvar i = 0; i <= n; i++) begin : gen_R_1\n"
               "        if (n < i + k && i <= n) begin\n            assign R[i] = 1'b0;\n        end\n    end\n"
               "    for (genvar j = 0; j <= n; j++) begin : gen_R_2\n"
               "        if (k <= j) begin\n            assign R[j - k] = A[j];\n        end\n    end\n");
    ASSERT_EQ(right.design.modules[0].clauses[1].conditions[0].mpl, std::string("(in3[i,k,j,+])"));
}

TEST(hardware_compiler, a_wiring_array_covers_every_element_once_within_its_loop) {
    const auto error = [](const std::string& test, const std::string& first, const std::string& second) {
        return compileError(writeShift(test, "shiftLeft", shiftLeftBody(first, second), "S"), "shiftLeft");
    };
    ASSERT_EQ(error("wiring_beyond", "(>[i](strictOrder[N,+,i,k])(in2[i,i0,S]))", kShiftLeftClause2),
              std::string("shiftLeft: the clause (>[i](strictOrder[N,+,i,k])(in2[i,i0,S])) holds at i = 1 (n = 0, k = 2),"
                          " beyond the loop over 0..n; a premise must keep i within 0..n"));
    ASSERT_EQ(error("wiring_outside", kShiftLeftClause1, "(>[i,a](in2[i,a,A])(>[j](in3[i,k,j,+])(in2[j,a,S])))"),
              std::string("shiftLeft: the clause (>[i,a](in2[i,a,A])(>[j](in3[i,k,j,+])(in2[j,a,S]))) writes S at the index"
                          " 1 (n = 0, k = 1), outside the word; a condition must keep the element within 0..n"));
    ASSERT_EQ(error("wiring_twice", "(>[i](preorder[N,+,i,k])(>[](preorder[N,+,i,n])(in2[i,i0,S])))", kShiftLeftClause2),
              std::string("shiftLeft: the element S[0] (n = 0, k = 0) is written by 2 clauses; a wiring array writes every"
                          " element of an output word once"));
    ASSERT_EQ(error("wiring_gap", "(>[i](strictOrder[N,+,k,i])(>[](preorder[N,+,i,n])(in2[i,i0,S])))", kShiftLeftClause2),
              std::string("shiftLeft: the element S[0] (n = 0, k = 1) is written by no clause; a wiring array writes every"
                          " element of an output word once"));
}

TEST(hardware_compiler, a_wiring_clause_reads_at_its_loop_index_and_steps_once) {
    const auto error = [](const std::string& test, const std::string& second) {
        return compileError(writeShift(test, "shiftLeft", shiftLeftBody(kShiftLeftClause1, second), "S"), "shiftLeft");
    };
    ASSERT_EQ(error("wiring_read", "(>[i](preorder[N,+,i,n])(>[j](in3[i,k,j,+])(>[a](in2[j,a,A])(in2[i,a,S]))))"),
              std::string("shiftLeft: the premise (in2[j,a,A]) reads A at j; a clause reads a word at its loop index only"));
    ASSERT_EQ(error("wiring_far", "(>[i,a](in2[i,a,A])(>[j](in3[i,k,j,+])(>[l](in3[j,k,l,+])(in2[l,a,S]))))"),
              std::string("shiftLeft: the premise (in3[j,k,l,+]) reaches more than one shift amount from the loop index"));
    ASSERT_EQ(error("wiring_two_shifts", "(>[i,a](in2[i,a,A])(>[j](in3[i,n,j,+])(>[](preorder[N,+,j,n])(in2[j,a,S]))))"),
              std::string("shiftLeft: the premise (in3[i,n,j,+]) names n as the shift amount, which is no parameter for it"));
    ASSERT_EQ(error("wiring_premise", "(>[i,a](in2[i,a,A])(>[](in[a,N])(in2[i,a,S])))"),
              std::string("shiftLeft: the premise (in[a,N]) of the clause is no read (in2[i,a,W]) of a word, no step"
                          " (in3[i,k,j,+]) and no order (strictOrder[N,+,a,b]) or (preorder[N,+,a,b])"));
    ASSERT_EQ(error("wiring_both", "(>[i,a](in2[i,a,S])(>[j](in3[i,k,j,+])(>[](preorder[N,+,j,n])(in2[j,a,S]))))"),
              std::string("shiftLeft: the word S is read and written by the clauses"));
}

TEST(hardware_compiler, is_wiring_body_and_read_word_typings_tell_the_clauses) {
    ASSERT_TRUE(isWiringBody(*parse(shiftLeftBody(kShiftLeftClause1, kShiftLeftClause2))));
    ASSERT_TRUE(isWiringBody(*parse(kShiftRightBody)));
    ASSERT_FALSE(isWiringBody(*parse(rippleCarryBody())));
    ASSERT_FALSE(isWiringBody(*parse(kSubtractorBody)));
    const fs::path folder = writeShift("read_word_typings", "shiftRight", kShiftRightBody, "R");
    HardwareCompiler compiler(folder);
    const WordTypings typings = compiler.readWordTypings(readMplDefinition(folder, "shiftRight"), *parse(kShiftRightBody));
    ASSERT_EQ(typings.highOf.size(), std::size_t(2));
    ASSERT_TRUE(typings.set == "N" && typings.plus == "+" && typings.top == "n" && typings.successor.empty());
    ASSERT_EQ(typings.clauses.size(), std::size_t(2));
    const WordTypings carry = compiler.readWordTypings(readMplDefinition(folder, "rippleCarry"), *parse(rippleCarryBody()));
    ASSERT_TRUE(carry.highOf.at("C") == 1 && carry.successor == "s" && carry.clauses.size() == 1);
}

TEST(hardware_compiler, emit_wiring_body_writes_one_loop_per_clause) {
    HardwareModule module;
    module.name = "copy";
    module.kind = ModuleKind::Wiring;
    module.indexParameter = "m";
    WiringClause clause{"t", {}, "Y", 0, "X", 0, -1, "(>[t,a](in2[t,a,X])(in2[t,a,Y]))"};
    module.clauses.push_back(clause);
    assertText(emitWiringBody(module), "    for (genvar t = 0; t <= m; t++) begin : gen_Y_1\n        assign Y[t] = X[t];\n"
                                       "    end\n");
}

namespace {

// Ladder 2's barrel-shifter stage: T = A when q = 0, T = A << k when q = 1, the shifted word S a witness.
const std::string kBsStageBody = "!(>[S](shiftLeft[N,+,i0,n,k,A,S])!(muxWord[N,+,i0,i1,n,q,A,S,T]))";

fs::path writeBsStage(const std::string& test, const std::string& body) {
    Files files = ladderFiles();
    files.emplace_back("muxGate", muxGateMpl());
    files.emplace_back("muxWord", "(muxWord[N,+,i0,i1,n,q,A,B,C]) :=\n" + kMuxWordBody + "\n");
    files.emplace_back("shiftLeft", "(shiftLeft[N,+,i0,n,k,A,S]) :=\n" + shiftLeftBody(kShiftLeftClause1, kShiftLeftClause2)
                                        + "\n");
    files.emplace_back("bsStage", "(bsStage[N,+,i0,i1,n,k,q,A,T]) :=\n" + body + "\n");
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("muxGate", muxGateSlots());
    interfaces.emplace_back("muxWord", wordSlots({"N", "+", "i0", "i1", "n", "q", "A", "B", "C"}));
    interfaces.emplace_back("shiftLeft", wordSlots({"N", "+", "i0", "n", "k", "A", "S"}));
    interfaces.emplace_back("bsStage", wordSlots({"N", "+", "i0", "i1", "n", "k", "q", "A", "T"}));
    return writeFolder(test, files, interfaces);
}

}  // namespace

TEST(hardware_compiler, a_structure_of_arrays_passes_the_shift_amount_and_a_shared_bit_on) {
    const HardwareCompileResult result = compileHardware(writeBsStage("bs_stage", kBsStageBody), "bsStage");
    ASSERT_TRUE(result.compiled);
    const HardwareModule& stage = result.design.modules.back();
    ASSERT_TRUE(stage.kind == ModuleKind::ArrayStructure);
    ASSERT_EQ(stage.shiftParameter, std::string("k"));
    ASSERT_EQ(stage.parameterRoles,
              (std::vector<std::string>{"set", "plus", "constant", "constant", "top", "shift", "bit", "word", "word"}));
    assertText(emitModule(stage),
               "// bsStage.mpl: structure of arrays; inner words are the MPL witnesses, instances the MPL applications in"
               " order\n"
               "module bsStage #(\n    parameter int n = 0,\n    parameter int k = 0\n) (\n"
               "    input  logic q,\n    input  logic [n:0] A,\n    output logic [n:0] T\n);\n"
               "    logic [n:0] S;\n\n"
               "    shiftLeft #(.n(n), .k(k)) shiftLeft_1 (.A(A), .S(S));\n"
               "    muxWord #(.n(n)) muxWord_1 (.q(q), .A(A), .B(S), .C(T));\n"
               "endmodule\n");
    // The shift amount is one parameter: an application that names another one is refused.
    const std::string twoShifts = "!(>[S](shiftLeft[N,+,i0,n,k,A,S])!(&(muxWord[N,+,i0,i1,n,q,A,S,T])"
                                  "(shiftLeft[N,+,i0,n,q,A,S])))";
    ASSERT_EQ(compileError(writeBsStage("bs_stage_two_shifts", twoShifts), "bsStage"),
              std::string("bsStage: the application (shiftLeft[N,+,i0,n,q,A,S]) uses the parameter q as the shift amount;"
                          " an earlier element uses it as a bit"));
}

namespace {

// The reviewer's wiring that passes every point n <= 3, k <= 5 and leaves S[4] undriven at n = 4, k = 1: the zeros
// below k, then S[i + k] = A[i] for i < k, for k <= i <= 2k, and (only when k = 0) for k < i.
const std::string kGapClause2 =
    "(>[i,a](in2[i,a,A])(>[j](in3[i,k,j,+])(>[](strictOrder[N,+,i,k])(>[](preorder[N,+,j,n])(in2[j,a,S])))))";
const std::string kGapClause3 =
    "(>[i,a](in2[i,a,A])(>[j](in3[i,k,j,+])(>[h](in3[h,k,i,+])(>[](preorder[N,+,h,k])(>[](preorder[N,+,j,n])"
    "(in2[j,a,S]))))))";
const std::string kGapClause4 =
    "(>[i,a](in2[i,a,A])(>[j](in3[i,k,j,+])(>[](preorder[N,+,j,i])(>[](strictOrder[N,+,k,i])(in2[j,a,S])))))";

const std::string kIncrementerMpl =
    "(incrementer[N,s,+,i0,i1,n,A,C,S]) :=\n(&(halfAdderChain[N,s,+,i0,i1,n,A,C,S])(in2[i0,i1,C]))\n";

// The word ladder with the incrementer and one more definition over it.
fs::path writeOverIncrementer(const std::string& test, const std::string& name, const std::string& body) {
    Files files = ladderFiles();
    files.emplace_back("rippleCarry", "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S]) :=\n" + rippleCarryBody() + "\n");
    files.emplace_back("halfAdder", kHalfAdderMpl);
    files.emplace_back("halfAdderChain", kHalfAdderChainMpl);
    files.emplace_back("incrementer", kIncrementerMpl);
    files.emplace_back(name, "(" + name + "[N,s,+,i0,i1,n,A,C,S]) :=\n" + body + "\n");
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("rippleCarry", rippleCarrySlots());
    interfaces.emplace_back("halfAdder", std::vector<Slot>{{"i0", "", false}, {"i1", "", false}, {"a", "input", false},
                                                           {"c", "input", false}, {"x", "", true}, {"y", "", true}});
    interfaces.emplace_back("halfAdderChain", wordSlots({"N", "s", "+", "i0", "i1", "n", "A", "C", "S"}));
    interfaces.emplace_back("incrementer", wordSlots({"N", "s", "+", "i0", "i1", "n", "A", "C", "S"}));
    interfaces.emplace_back(name, wordSlots({"N", "s", "+", "i0", "i1", "n", "A", "C", "S"}));
    return writeFolder(test, files, interfaces);
}

// The text of a definition of files/definitions with its interface line, the named MPL `name` in it replaced.
std::string withNamed(const std::string& name, const std::string& line, const std::string& body) {
    return "(" + name + "[" + line + "]) :=\n" + body + "\n";
}

}  // namespace

TEST(hardware_compiler, module_kind_text_names_every_kind) {
    ASSERT_EQ(moduleKindText(ModuleKind::TruthTable), std::string("a truth table"));
    ASSERT_EQ(moduleKindText(ModuleKind::Structural), std::string("a structure"));
    ASSERT_EQ(moduleKindText(ModuleKind::Array), std::string("an array"));
    ASSERT_EQ(moduleKindText(ModuleKind::ArrayStructure), std::string("a structure of arrays"));
    ASSERT_EQ(moduleKindText(ModuleKind::Wiring), std::string("a wiring array"));
}

TEST(hardware_compiler, a_cell_or_a_part_that_is_a_module_of_words_is_refused) {
    // An array whose cell is the left shift, and one whose cell is the barrel-shifter stage.
    const std::string shiftCell = "(&(sequence[N,+,i0,n,X])(&(sequence[N,+,i0,n,Y])"
                                  "(>[i,a](in2[i,a,X])(>[b](in2[i,b,Y])(shiftLeft[N,+,i0,n,k,a,b])))))";
    Files files = ladderFiles();
    files.emplace_back("muxGate", muxGateMpl());
    files.emplace_back("muxWord", "(muxWord[N,+,i0,i1,n,q,A,B,C]) :=\n" + kMuxWordBody + "\n");
    files.emplace_back("shiftLeft", "(shiftLeft[N,+,i0,n,k,A,S]) :=\n" + shiftLeftBody(kShiftLeftClause1, kShiftLeftClause2)
                                        + "\n");
    files.emplace_back("bsStage", "(bsStage[N,+,i0,i1,n,k,q,A,T]) :=\n" + kBsStageBody + "\n");
    files.emplace_back("shiftCells", "(shiftCells[N,+,i0,i1,n,k,X,Y]) :=\n" + shiftCell + "\n");
    files.emplace_back("stageCells", "(stageCells[N,+,i0,i1,n,k,X,Y]) :=\n"
                                         "(&(sequence[N,+,i0,n,X])(&(sequence[N,+,i0,n,Y])(>[i,a](in2[i,a,X])(>[b]"
                                         "(in2[i,b,Y])(bsStage[N,+,i0,i1,n,k,a,X,Y])))))\n");
    files.emplace_back("bitsOverShift", "(bitsOverShift[i0,i1,a,c]) :=\n(shiftLeft[N,+,i0,n,k,a,c])\n");
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("muxGate", muxGateSlots());
    interfaces.emplace_back("muxWord", wordSlots({"N", "+", "i0", "i1", "n", "q", "A", "B", "C"}));
    interfaces.emplace_back("shiftLeft", wordSlots({"N", "+", "i0", "n", "k", "A", "S"}));
    interfaces.emplace_back("bsStage", wordSlots({"N", "+", "i0", "i1", "n", "k", "q", "A", "T"}));
    interfaces.emplace_back("shiftCells", wordSlots({"N", "+", "i0", "i1", "n", "k", "X", "Y"}));
    interfaces.emplace_back("stageCells", wordSlots({"N", "+", "i0", "i1", "n", "k", "X", "Y"}));
    interfaces.emplace_back("bitsOverShift",
                            std::vector<Slot>{{"i0", "", false}, {"i1", "", false}, {"a", "input", false}, {"c", "output", true}});
    const fs::path folder = writeFolder("cell_of_words", files, interfaces);
    ASSERT_EQ(compileError(folder, "shiftCells"),
              std::string("shiftCells: the cell (shiftLeft[N,+,i0,n,k,a,b]) is itself a wiring array; a cell is a module of"
                          " bits"));
    ASSERT_EQ(compileError(folder, "stageCells"),
              std::string("stageCells: the cell (bsStage[N,+,i0,i1,n,k,a,X,Y]) is itself a structure of arrays; a cell is a"
                          " module of bits"));
    // instantiate, as a structure of bits calls it, refuses every module of words.
    HardwareCompiler compiler(folder);
    const MplDefinition caller = readMplDefinition(folder, "bitsOverShift");
    std::map<std::string, int> counts;
    ASSERT_EQ(thrownError([&] { compiler.instantiate(caller, {}, "(shiftLeft[N,+,i0,n,k,a,c])", counts); }),
              std::string("bitsOverShift: the application (shiftLeft[N,+,i0,n,k,a,c]) applies shiftLeft, a wiring array;"
                          " a structure instantiates modules of bits only"));
    ASSERT_EQ(thrownError([&] { compiler.instantiate(caller, {}, "(bsStage[N,+,i0,i1,n,k,a,X,c])", counts); }),
              std::string("bitsOverShift: the application (bsStage[N,+,i0,i1,n,k,a,X,c]) applies bsStage, a structure of"
                          " arrays; a structure instantiates modules of bits only"));
    ASSERT_EQ(thrownError([&] { compiler.instantiate(caller, {}, "(muxWord[N,+,i0,i1,n,a,X,X,c])", counts); }),
              std::string("bitsOverShift: the application (muxWord[N,+,i0,i1,n,a,X,X,c]) applies muxWord, an array; a"
                          " structure instantiates modules of bits only"));
}

TEST(hardware_compiler, the_wiring_check_covers_the_views_widths_and_every_shift_amount_up_to_two_beyond) {
    const std::string body = "(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,S])(&" + kShiftLeftClause1 + "(&" + kGapClause2
                             + "(&" + kGapClause3 + kGapClause4 + ")))))";
    ASSERT_EQ(compileError(writeShift("wiring_gap_beyond_three", "shiftLeft", body, "S"), "shiftLeft"),
              std::string("shiftLeft: the element S[4] (n = 4, k = 1) is written by no clause; a wiring array writes every"
                          " element of an output word once"));
    ASSERT_EQ(kWiringCheckTopIndex, 32);
}

TEST(hardware_compiler, a_definition_that_states_numbers_beside_its_arrays_is_a_specification) {
    // ladder 2's bsStageBy: the stage, and q < 2 and m = q * k; strictOrder states no circuit.
    const std::string body = "(&(bsStage[N,+,i0,i1,n,k,q,A,T])(&(strictOrder[N,+,q,i2])(in3[q,k,m,*])))";
    Files files = ladderFiles();
    files.emplace_back("muxGate", muxGateMpl());
    files.emplace_back("muxWord", "(muxWord[N,+,i0,i1,n,q,A,B,C]) :=\n" + kMuxWordBody + "\n");
    files.emplace_back("shiftLeft", "(shiftLeft[N,+,i0,n,k,A,S]) :=\n" + shiftLeftBody(kShiftLeftClause1, kShiftLeftClause2)
                                        + "\n");
    files.emplace_back("bsStage", "(bsStage[N,+,i0,i1,n,k,q,A,T]) :=\n" + kBsStageBody + "\n");
    files.emplace_back("bsStageBy", "(bsStageBy[N,+,*,i0,i1,i2,n,k,q,m,A,T]) :=\n" + body + "\n");
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("muxGate", muxGateSlots());
    interfaces.emplace_back("muxWord", wordSlots({"N", "+", "i0", "i1", "n", "q", "A", "B", "C"}));
    interfaces.emplace_back("shiftLeft", wordSlots({"N", "+", "i0", "n", "k", "A", "S"}));
    interfaces.emplace_back("bsStage", wordSlots({"N", "+", "i0", "i1", "n", "k", "q", "A", "T"}));
    interfaces.emplace_back("bsStageBy", wordSlots({"N", "+", "*", "i0", "i1", "i2", "n", "k", "q", "m", "A", "T"}));
    const fs::path folder = writeFolder("bs_stage_by", files, interfaces);
    ASSERT_EQ(compileError(folder, "bsStageBy"),
              std::string("bsStageBy: bsStageBy is a specification, a statement about circuits, not a circuit: its body"
                          " applies strictOrder in (strictOrder[N,+,q,i2]), which states no circuit, beside its modules of"
                          " words; nothing is compiled to hardware"));
    HardwareCompiler compiler(folder);
    ASSERT_EQ(compiler.noCircuitApplications(*parse(body)),
              (std::vector<std::string>{"(strictOrder[N,+,q,i2])", "(in3[q,k,m,*])"}));
    ASSERT_TRUE(compiler.isStatementMpl("strictOrder") && compiler.isStatementMpl("preorder") && compiler.isStatementMpl("in3"));
    ASSERT_FALSE(compiler.isStatementMpl("=") || compiler.isStatementMpl("bsStage") || compiler.isStatementMpl("shiftLeft")
                 || compiler.isStatementMpl("muxWord") || compiler.isStatementMpl("muxGate"));
    ASSERT_EQ(compiler.noCircuitApplications(*parse(kSubtractorBody)), std::vector<std::string>());
    ASSERT_EQ(compiler.noCircuitApplications(*parse("(&(sequence[N,+,i0,n,W])(&(in2[i0,i1,W])(>[k,x](in2[k,x,W])"
                                                    "(in3[x,x,x,*]))))")),
              (std::vector<std::string>{"(in2[i0,i1,W])", "(in3[x,x,x,*])"}));
}

TEST(hardware_compiler, the_non_circuits_of_ladder_two_keep_their_refusal_lines) {
    const fs::path definitions = gl::projectRoot() / "files" / "definitions";
    const std::string specification = " is a specification, a statement about circuits, not a circuit: its body applies ";
    ASSERT_EQ(compileError(definitions, "bsStageBy"),
              "bsStageBy: bsStageBy" + specification + "strictOrder in (strictOrder[N,+,q,i2]), which states no circuit,"
              " beside its modules of words; nothing is compiled to hardware");
    ASSERT_EQ(compileError(definitions, "shifter"),
              "shifter: shifter" + specification + "weights in (weights[N,s,+,*,i0,i1,i2,n,W]), which states no circuit,"
              " beside its modules of words; nothing is compiled to hardware");
    ASSERT_EQ(compileError(definitions, "shifterR"),
              "shifterR: shifterR" + specification + "weights in (weights[N,s,+,*,i0,i1,i2,n,W]), which states no circuit,"
              " beside its modules of words; nothing is compiled to hardware");
    ASSERT_EQ(compileError(definitions, "shlCell"),
              std::string("shlCell: the array types no word; a word typing is (sequence[N,+,i0,n,W])"));
    ASSERT_EQ(compileError(definitions, "zeroAbove"),
              "zeroAbove: zeroAbove" + specification + "the atomic MPL in2 in (in2[i,i0,S]), and a circuit applies MPLs of"
              " bits only; nothing is compiled to hardware");
    ASSERT_EQ(compileError(definitions, "muxCell"),
              "muxCell: muxCell" + specification + "the atomic MPL in2 in (in2[i,a,A]), and a circuit applies MPLs of bits"
              " only; nothing is compiled to hardware");
}

TEST(hardware_compiler, a_word_a_callee_ties_inside_is_no_port_and_takes_no_second_tie) {
    const HardwareCompileResult wrap =
        compileHardware(writeOverIncrementer("inc_wrap", "incWrap", "(incrementer[N,s,+,i0,i1,n,A,C,S])"), "incWrap");
    ASSERT_TRUE(wrap.compiled);
    const HardwareModule& module = wrap.design.modules.back();
    std::vector<std::string> ports;
    for (const HardwarePort& port : module.ports) ports.push_back(port.name + " " + port.range);
    ASSERT_EQ(ports, (std::vector<std::string>{"A [n:0]", "C [n+1:1]", "S [n:0]"}));
    const auto carry = std::find_if(module.words.begin(), module.words.end(), [](const HardwareWord& w) { return w.name == "C"; });
    ASSERT_TRUE(carry != module.words.end() && carry->split && carry->zero == 1);
    ASSERT_EQ(module.instances.size(), std::size_t(1));
    for (const HardwareConnection& connection : module.instances[0].connections) {
        ASSERT_TRUE(connection.port != "C_0");
    }
    assertText(emitModule(module).substr(emitModule(module).find("    incrementer #")),
               "    incrementer #(.n(n)) incrementer_1 (.A(A), .C(C), .S(S));\nendmodule\n");
    ASSERT_EQ(compileError(writeOverIncrementer("inc_tie", "incTie", "(&(incrementer[N,s,+,i0,i1,n,A,C,S])(in2[i0,i0,C]))"),
                           "incTie"),
              std::string("incTie: the statement (in2[i0,i0,C]) gives element 0 of C, which incrementer_1 ties to i1 inside"
                          " incrementer; element 0 of a word is stated once"));
}

TEST(hardware_compiler, the_named_mpls_are_the_folders_today_and_a_folder_that_differs_is_refused) {
    const fs::path definitions = gl::projectRoot() / "files" / "definitions";
    for (const std::string name : {"sequence", "strictOrder", "preorder", "lowerInClass"}) {
        const MplDefinition own = readMplDefinition(definitions, name);
        ASSERT_EQ(own.parameters, namedDefinition(name).first);
        ASSERT_EQ(own.body, namedDefinition(name).second);
    }
    // sequence with its last two parameters exchanged, as the typing of rippleCarry meets it.
    Files files = ladderFiles();
    files.emplace_back("rippleCarry", "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S]) :=\n" + rippleCarryBody() + "\n");
    files.emplace_back("sequence", withNamed("sequence", "N,+,n,seq,m", "!(>[I](interval[N,+,n,m,I])!(fXY[seq,I,N]))"));
    Interfaces interfaces = ladderInterfaces();
    interfaces.emplace_back("rippleCarry", rippleCarrySlots());
    interfaces.emplace_back("sequence", wordSlots({"N", "+", "n", "seq", "m"}));
    ASSERT_EQ(compileError(writeFolder("named_sequence", files, interfaces), "rippleCarry"),
              std::string("sequence: rippleCarry applies sequence, which the folder defines as (sequence[N,+,n,seq,m]) :="
                          " !(>[I](interval[N,+,n,m,I])!(fXY[seq,I,N])); the hardware compiler reads sequence as"
                          " (sequence[N,+,n,m,seq]) := !(>[I](interval[N,+,n,m,I])!(fXY[seq,I,N]))"));
    // strictOrder as the preorder itself, and preorder with its order reversed, as the left shift meets them.
    const auto shift = [](const std::string& test, const std::string& name, const std::string& body) {
        Files f = ladderFiles();
        f.emplace_back("shiftLeft", "(shiftLeft[N,+,i0,n,k,A,S]) :=\n" + shiftLeftBody(kShiftLeftClause1, kShiftLeftClause2)
                                        + "\n");
        f.emplace_back(name, withNamed(name, "N,+,n,m", body));
        Interfaces i = ladderInterfaces();
        i.emplace_back("shiftLeft", wordSlots({"N", "+", "i0", "n", "k", "A", "S"}));
        i.emplace_back(name, wordSlots({"N", "+", "n", "m"}));
        return compileError(writeFolder(test, f, i), "shiftLeft");
    };
    ASSERT_EQ(shift("named_strict", "strictOrder", "(preorder[N,+,n,m])"),
              std::string("strictOrder: shiftLeft applies strictOrder, which the folder defines as (strictOrder[N,+,n,m]) :="
                          " (preorder[N,+,n,m]); the hardware compiler reads strictOrder as (strictOrder[N,+,n,m]) :="
                          " (&(preorder[N,+,n,m])!(=[n,m]))"));
    ASSERT_EQ(shift("named_preorder", "preorder", "!(>[p](in[p,N])!(in3[m,p,n,+]))"),
              std::string("preorder: shiftLeft applies preorder, which the folder defines as (preorder[N,+,n,m]) :="
                          " !(>[p](in[p,N])!(in3[m,p,n,+])); the hardware compiler reads preorder as (preorder[N,+,n,m]) :="
                          " !(>[p](in[p,N])!(in3[n,p,m,+]))"));
    // A folder without sequence.
    HardwareCompiler bits(writeFolder("named_missing", ladderFiles(), ladderInterfaces()));
    ASSERT_EQ(thrownError([&] { bits.checkNamedDefinition("sequence", "rippleCarry"); }),
              std::string("sequence: rippleCarry applies sequence, which the folder does not define; the hardware compiler"
                          " reads sequence as (sequence[N,+,n,m,seq]) := !(>[I](interval[N,+,n,m,I])!(fXY[seq,I,N]))"));
}

TEST(hardware_compiler, guarded_array_helpers_and_classification_match_body_shape) {
    const fs::path definitions = gl::projectRoot() / "files" / "definitions";
    HardwareCompiler compiler(definitions);
    ASSERT_TRUE(compiler.isCellHelperMpl("loCell"));
    ASSERT_TRUE(compiler.isCellHelperMpl("loAndCell"));
    ASSERT_TRUE(compiler.isCellHelperMpl("hiCell"));
    ASSERT_TRUE(compiler.isCellHelperMpl("finCell"));
    ASSERT_FALSE(compiler.isCellHelperMpl("carryCell"));
    ASSERT_FALSE(compiler.isCellHelperMpl("lowerInClass"));
    ASSERT_FALSE(compiler.isCellHelperMpl("in2"));
    ASSERT_FALSE(compiler.isCellHelperMpl("prefixLevel"));

    ASSERT_TRUE(isGuardedArrayBody(*parse(readMplDefinition(definitions, "prefixLevel").body)));
    ASSERT_TRUE(isGuardedArrayBody(*parse(readMplDefinition(definitions, "classLevel").body)));
    ASSERT_TRUE(isGuardedArrayBody(*parse(readMplDefinition(definitions, "downLevel").body)));
    ASSERT_FALSE(isGuardedArrayBody(*parse(readMplDefinition(definitions, "sumWord").body)));
    ASSERT_FALSE(isGuardedArrayBody(*parse(readMplDefinition(definitions, "shiftLeft").body)));
    ASSERT_FALSE(isGuardedArrayBody(*parse(readMplDefinition(definitions, "ks1").body)));
    ASSERT_EQ(moduleKindText(ModuleKind::GuardedArray), std::string("a guarded array"));
}

TEST(hardware_compiler, ladder_three_sum_word_and_guarded_arrays_emit_expected_systemverilog) {
    const fs::path definitions = gl::projectRoot() / "files" / "definitions";

    const HardwareCompileResult sumRes = compileHardware(definitions, "sumWord");
    ASSERT_TRUE(sumRes.compiled);
    const HardwareModule& sumMod = sumRes.design.modules.back();
    ASSERT_TRUE(sumMod.kind == ModuleKind::Array);
    ASSERT_EQ(sumMod.words.size(), std::size_t(4));
    ASSERT_TRUE(sumMod.words[2].name == "C" && !sumMod.words[2].typed && sumMod.words[2].direction == PortDirection::Input);
    const nlohmann::ordered_json sumJson = nlohmann::ordered_json::parse(emitHardwareJson(sumRes.design));
    ASSERT_FALSE(sumJson["modules"].back()["words"][2]["typed"].get<bool>());

    const HardwareCompileResult prefRes = compileHardware(definitions, "prefixLevel");
    ASSERT_TRUE(prefRes.compiled);
    const HardwareModule& pref = prefRes.design.modules.back();
    ASSERT_TRUE(pref.kind == ModuleKind::GuardedArray);
    ASSERT_EQ(pref.shiftParameter, std::string("k"));
    ASSERT_EQ(pref.shiftDefault, 1);
    ASSERT_TRUE(pref.modulusParameter.empty());
    assertText(emitGuardedArrayBody(pref),
               "    for (genvar i = 0; i <= n; i++) begin : gen_H_1\n"
               "        if (i < k) begin\n"
               "            carryCell carryCell_1 (.g(X[i]), .p(Z[i]), .c(1'b0), .y(H[i]));\n"
               "        end\n"
               "    end\n"
               "    for (genvar i = 0; i <= n; i++) begin : gen_Q_2\n"
               "        if (i < k) begin\n"
               "            andGate andGate_1 (.a(Z[i]), .b(1'b0), .c(Q[i]));\n"
               "        end\n"
               "    end\n"
               "    for (genvar i = 0; i <= n; i++) begin : gen_H_3\n"
               "        if (k <= i) begin\n"
               "            carryCell carryCell_1 (.g(X[i]), .p(Z[i]), .c(X[i - k]), .y(H[i]));\n"
               "            andGate andGate_1 (.a(Z[i]), .b(Z[i - k]), .c(Q[i]));\n"
               "        end\n"
               "    end\n");

    const HardwareCompileResult clsRes = compileHardware(definitions, "classLevel");
    ASSERT_TRUE(clsRes.compiled);
    const HardwareModule& cls = clsRes.design.modules.back();
    ASSERT_TRUE(cls.kind == ModuleKind::GuardedArray);
    ASSERT_EQ(cls.modulusParameter, std::string("e"));
    ASSERT_EQ(cls.modulusDefault, 2);

    const HardwareCompileResult downRes = compileHardware(definitions, "downLevel");
    ASSERT_TRUE(downRes.compiled);
    const HardwareModule& down = downRes.design.modules.back();
    ASSERT_TRUE(down.kind == ModuleKind::GuardedArray);
    assertText(emitGuardedArrayBody(down),
               "    for (genvar i = 0; i <= n; i++) begin : gen_H_1\n"
               "        if (((i % e) == 0)) begin\n"
               "            assign H[i] = G[i];\n"
               "        end\n"
               "    end\n"
               "    for (genvar i = 0; i <= n; i++) begin : gen_H_2\n"
               "        if ((k <= i) && (((i - k) % e) == 0)) begin\n"
               "            carryCell carryCell_1 (.g(X[i]), .p(Z[i]), .c(G[i - k]), .y(H[i]));\n"
               "        end\n"
               "    end\n");
}

TEST(hardware_compiler, guarded_array_refuses_overlap_and_out_of_bounds_reads) {
    const fs::path definitions = gl::projectRoot() / "files" / "definitions";
    Files files = ladderFiles();
    Interfaces interfaces = ladderInterfaces();
    for (const std::string dep : {"carryCell", "loCell", "loAndCell", "hiCell", "finCell", "lowerInClass"}) {
        const MplDefinition def = readMplDefinition(definitions, dep);
        std::string header = "(" + dep + "[";
        for (std::size_t j = 0; j < def.parameters.size(); ++j) header += (j == 0 ? "" : ",") + def.parameters[j];
        files.emplace_back(dep, header + "]) :=\n" + def.body + "\n");
    }
    const std::map<std::string, InterfaceEntry> liveIf = readInterfaceTable(definitions);
    for (const std::string dep : {"carryCell", "loCell", "loAndCell", "hiCell", "finCell", "lowerInClass"}) {
        std::vector<Slot> s;
        for (const InterfaceSlot& sl : liveIf.at(dep).slots) s.push_back({sl.name, sl.role, sl.unique});
        interfaces.emplace_back(dep, s);
    }
    // Overlapping guards on prefixLevel (<= instead of < on loCell) drive H[k] twice.
    std::string overlapBody = readMplDefinition(definitions, "prefixLevel").body;
    overlapBody.replace(overlapBody.find("(strictOrder[N,+,i,k])"), std::string("(strictOrder[N,+,i,k])").size(),
                        "(preorder[N,+,i,k])");
    Files fOverlap = files;
    Interfaces iOverlap = interfaces;
    fOverlap.emplace_back("badOverlap", "(badOverlap[N,+,i0,i1,n,k,X,Z,H,Q]) :=\n" + overlapBody + "\n");
    iOverlap.emplace_back("badOverlap", wordSlots({"N", "+", "i0", "i1", "n", "k", "X", "Z", "H", "Q"}));
    ASSERT_TRUE(compileError(writeFolder("guarded_overlap", fOverlap, iOverlap), "badOverlap")
                    .find("is driven by 2 clauses") != std::string::npos);

    // Out-of-bounds read: hiCell guarded by i <= n instead of k <= i reads X[i - k] at negative index when k = 1, i = 0.
    std::string oobBody = readMplDefinition(definitions, "prefixLevel").body;
    oobBody.replace(oobBody.find("(preorder[N,+,k,i])"), std::string("(preorder[N,+,k,i])").size(),
                    "(preorder[N,+,i,n])");
    Files fOob = files;
    Interfaces iOob = interfaces;
    fOob.emplace_back("badOob", "(badOob[N,+,i0,i1,n,k,X,Z,H,Q]) :=\n" + oobBody + "\n");
    iOob.emplace_back("badOob", wordSlots({"N", "+", "i0", "i1", "n", "k", "X", "Z", "H", "Q"}));
    ASSERT_TRUE(compileError(writeFolder("guarded_oob", fOob, iOob), "badOob")
                    .find("outside the word 0..n") != std::string::npos);
}

TEST(hardware_compiler, every_circuit_in_definitions_compiles_and_ladder_three_non_circuits_are_refused) {
    const fs::path definitions = gl::projectRoot() / "files" / "definitions";
    const std::set<std::string> expectedCircuits = {
        // HWD 1 + HWD 2 (20 circuits)
        "andGate", "orGate", "xorGate", "notGate", "muxGate", "xnorGate", "halfAdder", "fullAdder",
        "notWord", "muxWord", "xnorWord", "andChain", "halfAdderChain", "rippleCarry",
        "shiftLeft", "shiftRight", "eqComparator", "incrementer", "subtractor", "bsStage",
        // HWD 3 (28 circuits)
        "carryCell", "sumBit", "generateWord", "propagateWord", "sumWord",
        "prefixLevel", "classLevel", "downLevel",
        "ks1", "ks2", "ks3", "ks4", "ks5", "ks6",
        "ksAdder3", "ksAdder4", "ksAdder5", "ksAdder6",
        "bk1", "bk2", "bk3", "bk4", "bk5", "bk6",
        "bkAdder3", "bkAdder4", "bkAdder5", "bkAdder6"
    };
    std::set<std::string> compiledCircuits;
    for (const auto& entry : readInterfaceTable(definitions)) {
        if (entry.second.atomic) continue;
        const HardwareCompileResult res = compileHardware(definitions, entry.first);
        if (res.compiled) {
            compiledCircuits.insert(entry.first);
            ASSERT_FALSE(emitSystemVerilog(res.design).empty());
            ASSERT_FALSE(emitHardwareJson(res.design).empty());
        }
    }
    ASSERT_EQ(compiledCircuits, expectedCircuits);
    // Check ksAdder3 and bkAdder3 key structural properties (localparam m = n + 1, U/V zero assigns, H[n:0] slice).
    const HardwareCompileResult ksA3 = compileHardware(definitions, "ksAdder3");
    ASSERT_TRUE(ksA3.compiled);
    const std::string ksA3Sv = emitModule(ksA3.design.modules.back());
    ASSERT_TRUE(ksA3Sv.find("localparam int m = n + 1;") != std::string::npos);
    ASSERT_TRUE(ksA3Sv.find("assign U[0] = c;") != std::string::npos);
    ASSERT_TRUE(ksA3Sv.find("assign V[0] = 1'b0;") != std::string::npos);
    ASSERT_TRUE(ksA3Sv.find(".U_0(c), .U(U[n+1:1])") != std::string::npos);
    ASSERT_TRUE(ksA3Sv.find(".C(H[n:0])") != std::string::npos);

    const HardwareCompileResult bkA3 = compileHardware(definitions, "bkAdder3");
    ASSERT_TRUE(bkA3.compiled);
    const std::string bkA3Sv = emitModule(bkA3.design.modules.back());
    ASSERT_TRUE(bkA3Sv.find("bk3 #(.n(m), .k(1)) bk3_1 (.X(U), .Z(V), .G(U), .H(H));") != std::string::npos);
    ASSERT_TRUE(bkA3Sv.find(".C(H[n:0])") != std::string::npos);

    // Every HWD3 non-circuit / cell helper / specification stays refused standalone.
    for (const std::string& nonCircuit : {"loCell", "loAndCell", "hiCell", "finCell", "lowerInClass",
                                          "sumRun", "rcTop", "rcOut", "carrySpan", "classSpan",
                                          "carryRun", "adderFrame", "sumAt", "carryAt"}) {
        const HardwareCompileResult res = compileHardware(definitions, nonCircuit);
        ASSERT_FALSE(res.compiled);
    }
}

TEST(hardware_compiler, review_edge_cases_refuse_invalid_ranges_role_collisions_and_allow_renamed_plus) {
    const fs::path definitions = gl::projectRoot() / "files" / "definitions";
    Files baseFiles = ladderFiles();
    Interfaces baseIf = ladderInterfaces();
    const std::map<std::string, InterfaceEntry> liveIf = readInterfaceTable(definitions);
    for (const std::string dep : {"sequence", "strictOrder", "preorder", "rippleCarry", "carryCell", "loCell",
                                  "loAndCell", "hiCell", "finCell", "lowerInClass", "prefixLevel", "ks1"}) {
        const MplDefinition def = readMplDefinition(definitions, dep);
        std::string header = "(" + dep + "[";
        for (std::size_t j = 0; j < def.parameters.size(); ++j) header += (j == 0 ? "" : ",") + def.parameters[j];
        baseFiles.emplace_back(dep, header + "]) :=\n" + def.body + "\n");
        std::vector<Slot> s;
        for (const InterfaceSlot& sl : liveIf.at(dep).slots) s.push_back({sl.name, sl.role, sl.unique});
        baseIf.emplace_back(dep, s);
    }

    // 1. effHigh > 1: rippleCarry (high=1) instantiated at successor m = n + 1 (topOffset=1) reaches n+2 -> refused.
    {
        Files f = baseFiles;
        Interfaces ifs = baseIf;
        f.emplace_back("badHigh2", "(badHigh2[N,s,+,i0,i1,n,A,B,C,S]) :=\n"
                                   "!(>[m](in2[n,m,s])!(rippleCarry[N,s,+,i0,i1,m,A,B,C,S]))\n");
        ifs.emplace_back("badHigh2", wordSlots({"N", "s", "+", "i0", "i1", "n", "A", "B", "C", "S"}));
        ASSERT_TRUE(compileError(writeFolder("review_eff_high_2", f, ifs), "badHigh2")
                        .find("reaches index n+2") != std::string::npos);
    }

    // 2. Guarded array parameter role collision: times == shift -> refused.
    {
        Files f = baseFiles;
        Interfaces ifs = baseIf;
        std::string clsBody = readMplDefinition(definitions, "classLevel").body;
        // Replace * with k so times collides with shift.
        for (std::size_t pos = 0; (pos = clsBody.find(",*,", pos)) != std::string::npos; pos += 3) {
            clsBody.replace(pos, 3, ",k,");
        }
        f.emplace_back("badRoleCol", "(badRoleCol[N,+,i0,i1,n,k,e,X,Z,H,Q]) :=\n" + clsBody + "\n");
        ifs.emplace_back("badRoleCol", wordSlots({"N", "+", "i0", "i1", "n", "k", "e", "X", "Z", "H", "Q"}));
        ASSERT_TRUE(compileError(writeFolder("review_guarded_role_col", f, ifs), "badRoleCol")
                        .find("already has another parameter role") != std::string::npos);
    }

    // 3. Array untyped word used later as successor function -> refused.
    {
        Files f = baseFiles;
        Interfaces ifs = baseIf;
        f.emplace_back("badUntypedSucc",
                       "(badUntypedSucc[N,+,i0,i1,n,A,S,C]) :=\n"
                       "(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,S])"
                       "(>[i,a](in2[i,a,A])(>[c](in2[i,c,C])(>[j](in2[i,j,C])(>[y](in2[j,y,A])"
                       "(>[s](in2[i,s,S])(xorGate[i0,i1,a,c,s]))))))))\n");
        ifs.emplace_back("badUntypedSucc", wordSlots({"N", "+", "i0", "i1", "n", "A", "S", "C"}));
        ASSERT_TRUE(compileError(writeFolder("review_untyped_succ", f, ifs), "badUntypedSucc")
                        .find("as an untyped word") != std::string::npos);
    }

    // 4. Guarded array constant-assign clause unbounded beyond 0..n -> refused.
    {
        Files f = baseFiles;
        Interfaces ifs = baseIf;
        f.emplace_back("badUnboundedConst",
                       "(badUnboundedConst[N,+,i0,i1,n,k,X,Z,H,Q]) :=\n"
                       "(&(sequence[N,+,i0,n,X])(&(sequence[N,+,i0,n,Z])(&(sequence[N,+,i0,n,H])(&(sequence[N,+,i0,n,Q])"
                       "(&(>[i](strictOrder[N,+,i,k])(in2[i,i0,H]))"
                       "(&(>[i](strictOrder[N,+,i,k])(in2[i,i0,Q]))"
                       "(>[i,h](in2[i,h,H])(>[q](in2[i,q,Q])(>[](preorder[N,+,k,i])(hiCell[i0,i1,+,k,i,X,Z,h,q]))))))))))\n");
        ifs.emplace_back("badUnboundedConst", wordSlots({"N", "+", "i0", "i1", "n", "k", "X", "Z", "H", "Q"}));
        ASSERT_TRUE(compileError(writeFolder("review_unbounded_const", f, ifs), "badUnboundedConst")
                        .find("beyond the loop over 0..n") != std::string::npos);
    }

    // 5. Structure of arrays with renamed addition parameter (`add`), doubling fact, and callee-inherited computed_int.
    {
        Files f = baseFiles;
        Interfaces ifs = baseIf;
        f.emplace_back("renamedPlusDoubling",
                       "(renamedPlusDoubling[N,add,i0,i1,n,X,Z,H,Q,e]) :=\n"
                       "(&(prefixLevel[N,add,i0,i1,n,i1,X,Z,H,Q])(in3[i1,i1,e,add]))\n");
        ifs.emplace_back("renamedPlusDoubling", wordSlots({"N", "add", "i0", "i1", "n", "X", "Z", "H", "Q", "e"}));
        f.emplace_back("renamedPlusStruct",
                       "(renamedPlusStruct[N,add,i0,i1,n,X,Z,H,Q,e]) :=\n"
                       "!(>[W1](sequence[N,add,i0,n,W1])(>[W2](renamedPlusDoubling[N,add,i0,i1,n,X,Z,W1,W2,e])"
                       "!(prefixLevel[N,add,i0,i1,n,e,W1,W2,H,Q])))\n");
        ifs.emplace_back("renamedPlusStruct", wordSlots({"N", "add", "i0", "i1", "n", "X", "Z", "H", "Q", "e"}));
        const HardwareCompileResult res = compileHardware(writeFolder("review_renamed_plus", f, ifs), "renamedPlusStruct");
        ASSERT_TRUE(res.compiled);
        const std::string sv = emitModule(res.design.modules.back());
        ASSERT_TRUE(sv.find("localparam int e = 2;") != std::string::npos);
        ASSERT_TRUE(sv.find("prefixLevel #(.n(n), .k(e))") != std::string::npos);
    }
}
