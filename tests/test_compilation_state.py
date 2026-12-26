# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import compilation_state as compiler


class CompilationStateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / "files/GL_binaries"
        self.directory.mkdir(parents=True)
        self.replacements = {"existence16": {"target": "preorder", "arguments": [1, 4, 2, 3]}}
        self.state = {"schema": 1, "next_counters": dict.fromkeys(compiler.CATEGORIES, 0),
                      "replacements": self.replacements}
        self.state["next_counters"]["existence"] = 30
        self.named = {"category": "existence", "arity": 4,
                      "signature": "(preorder[u_1,u_2,u_3,u_4])", "definedSet": "",
                      "elements": ["(in[1,u_1])", "(in3[u_3,1,u_4,u_2])"]}
        self.numbered = {"category": "existence", "arity": 4,
                         "signature": "(existence16[u_1,u_2,u_3,u_4])", "definedSet": "",
                         "elements": ["(in[1,u_1])", "(in3[u_2,1,u_3,u_4])"]}
        self.atoms = {name: {"category": "atomic", "elements": [""], "arity": arity,
                             "signature": f"({name}[{','.join(f'u_{i}' for i in range(1, arity + 1))}])"}
                      for name, arity in (("in", 2), ("in3", 4))}
        self.source = {**self.atoms, "preorder": self.named}

    def write(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) if isinstance(value, dict) else value, encoding="utf-8")
        return path

    def test_application_rewrite_preserves_scope_and_reference_structure(self):
        text = "!(existence16[1,6,2,4])\tmain_boundary_((existence16[a,a,b,c]))\texpansion\t(>[existence16](p[existence16])(q[]))\r\n"
        expected = "!(preorder[1,4,6,2])\tmain_boundary_((preorder[a,c,a,b]))\texpansion\t(>[existence16](p[existence16])(q[]))\r\n"
        self.assertEqual(compiler.rewrite_references(text, self.replacements), expected)
        self.assertEqual(compiler.rewrite_references(expected, self.replacements), expected)

    def test_composition_zero_arity_and_unrelated_names(self):
        replacements = {"or0": {"target": "truth", "arguments": []},
                        "and0": {"target": "and1", "arguments": [2, 1]},
                        "and1": {"target": "pair", "arguments": [2, 1]}}
        self.assertEqual(compiler.rewrite_references("(or0[])\t(and0[a,b])\t(and10[a,b])", replacements),
                         "(truth[])\t(pair[a,b])\t(and10[a,b])")
        self.assertEqual(compiler.rewrite_references("unchanged", {}), "unchanged")

    def test_invalid_arity_permutation_cycle_and_schema_assert(self):
        with self.assertRaises(AssertionError):
            compiler.rewrite_references("(existence16[a,b])", self.replacements)
        with self.assertRaises(AssertionError):
            compiler.rewrite_references("(existence16[a,b,c,d]", self.replacements)
        for replacement in ({"target": "p", "arguments": [1, 1]},
                            {"target": "existence16", "arguments": [1, 2]}):
            with self.assertRaises(AssertionError):
                compiler.rewrite_references("(existence16[a,b])", {"existence16": replacement})
        for field, value in (("schema", 2), ("schema", True), ("next_counters", {})):
            state = deepcopy(self.state)
            state[field] = value
            with self.assertRaises(AssertionError):
                compiler.validate_state(state)
        state = deepcopy(self.state)
        state["next_counters"]["or"] = -1
        with self.assertRaises(AssertionError):
            compiler.validate_state(state)

    def test_original_registry_counter_derivation_and_sidecar_seed(self):
        self.write("files/GL_binaries/GL_binary_shared.json", {"existence16": self.numbered})
        legacy = compiler.read_state(self.directory, "shared")
        self.assertEqual(legacy["next_counters"]["existence"], 17)
        self.assertEqual(legacy["replacements"], {})
        self.write("files/GL_binaries/GL_compilation_state_shared.json", self.state)
        compiler.seed_state(self.root / "files", "FTA")
        self.assertEqual(compiler.read_state(self.directory, "FTA"), self.state)

    def test_retired_application_needs_its_complete_prefix(self):
        replacements = {"and1": {"target": "pair", "arguments": [2, 1]}}
        self.assertTrue(compiler.names_retired_operator("!(and1[a,b])", replacements))
        self.assertFalse(compiler.names_retired_operator("(and10[a,b])\t(>[and1](p[and1])(q[]))", replacements))
        self.assertFalse(compiler.names_retired_operator("(and1[a,b])", {}))

    def test_texts_without_retired_applications_skip_the_pattern_scan(self):
        unrelated = "(in[1,u_1])\t(preorder[a,b,c,d])\t(>[existence16](p[existence16])(q[]))"
        refusing = mock.Mock(sub=mock.Mock(side_effect=AssertionError("pattern scanned")))
        with mock.patch.object(compiler, "ATOM", refusing):
            self.assertIs(compiler.rewrite_references(unrelated, self.replacements), unrelated)
        self.assertEqual(compiler.rewrite_references("(existence16[a,b,c,d])", self.replacements),
                         "(preorder[a,d,b,c])")

    def test_registry_entries_without_retired_names_are_carried_over_uncopied(self):
        holder = {"category": "and", "signature": "(holder[u_1,u_2,u_3,u_4])",
                  "elements": ["(existence16[u_1,u_3,u_4,u_2])"]}
        old = {"existence16": self.numbered, "preorder": self.named, "holder": holder, **self.atoms}
        before = deepcopy(old)
        migrated = compiler.rewrite_registry(old, self.source, self.replacements)
        self.assertIs(migrated["preorder"], old["preorder"])
        self.assertIs(migrated["in"], old["in"])
        self.assertIsNot(migrated["holder"], old["holder"])
        self.assertEqual(migrated["holder"]["elements"], ["(preorder[u_1,u_2,u_3,u_4])"])
        self.assertEqual(old, before)
        self.assertNotIn("existence16", migrated)

    def test_registry_removes_numbered_definition_and_imports_public_dependencies(self):
        old = {"existence16": self.numbered,
               "holder": {"category": "and", "signature": "(holder[u_1,u_2,u_3,u_4])",
                          "elements": ["(existence16[u_1,u_3,u_4,u_2])"],
                          "implications": ["!(existence16[u_1,u_3,u_4,u_2])"]}}
        migrated = compiler.rewrite_registry(old, self.source, self.replacements)
        self.assertNotIn("existence16", migrated)
        self.assertEqual(migrated["holder"]["elements"], ["(preorder[u_1,u_2,u_3,u_4])"])
        self.assertEqual(migrated["holder"]["implications"], ["!(preorder[u_1,u_2,u_3,u_4])"])
        self.assertTrue({"preorder", "in", "in3"} <= migrated.keys())
        self.assertIn("existence16", old)
        with self.assertRaises(AssertionError):
            compiler.rewrite_registry(old, {}, self.replacements)
        migrated_empty = compiler.rewrite_registry({}, self.source, self.replacements)
        self.assertTrue({"preorder", "in", "in3"} <= migrated_empty.keys())

    def test_integration_compacts_migrate_and_import_their_dependency_closure(self):
        rule = {"category": "implication", "arity": 4, "signature": "(rule1[u_1,u_2,u_3,u_4])",
                "elements": ["(preorder[u_1,u_3,u_4,u_2])", "(holder[u_1,u_2,u_3,u_4])"]}
        holder = {"category": "and", "arity": 4, "signature": "(holder[u_1,u_2,u_3,u_4])",
                  "elements": ["(in3[u_1,u_2,u_3,u_4])"],
                  "integration_implications": [
                      {"compact": "(existence16[u_1,u_2,u_3,u_4])", "kind": "one_level", "cites": -1},
                      {"compact": "(rule1[u_1,u_2,u_3,u_4])", "kind": "flat", "cites": -1}]}
        migrated = compiler.rewrite_registry({"holder": holder}, {**self.source, "rule1": rule},
                                             self.replacements)
        records = migrated["holder"]["integration_implications"]
        self.assertEqual(records[0], {"compact": "(preorder[u_1,u_4,u_2,u_3])", "kind": "one_level", "cites": -1})
        self.assertEqual(records[1], {"compact": "(rule1[u_1,u_2,u_3,u_4])", "kind": "flat", "cites": -1})
        self.assertIn("rule1", migrated)
        self.assertIn("preorder", migrated)
        self.assertNotIn("existence16", migrated)
        self.assertEqual(holder["integration_implications"][0]["compact"], "(existence16[u_1,u_2,u_3,u_4])")

    def test_auxiliary_references_migrate_and_import_their_dependency_closure(self):
        old_atom = "!(existence16[a,b,c,d])"
        new_atom = "!(preorder[a,d,b,c])"
        entity = {"supporting_implications": {"version": 1, "prepared": True, "auxiliary": False,
                    "rules": [old_atom]},
                  "conjunction_refutations": {"version": 1, "prepared": True,
                    "rules": [[old_atom, old_atom]]},
                  "contraposition": {"version": 1, "prepared": True, "auxiliary": False,
                    "rules": [{"sources": [old_atom], "source": old_atom, "reverse": old_atom}]}}
        self.assertEqual(compiler.rewrite_auxiliary_references(entity, self.replacements), [new_atom] * 6)
        self.assertTrue(entity["supporting_implications"]["prepared"])
        self.assertFalse(entity["supporting_implications"]["auxiliary"])
        composed = {"supporting_implications": {"version": 2, "prepared": True,
                    "auxiliary": False, "rules": [old_atom], "composed_rules": [old_atom]}}
        self.assertEqual(compiler.rewrite_auxiliary_references(composed, self.replacements), [new_atom] * 2)
        self.assertEqual(composed["supporting_implications"]["composed_rules"], [new_atom])
        wrong = deepcopy(composed); wrong["supporting_implications"]["composed_rules"] *= 2
        with self.assertRaises(AssertionError):
            compiler.rewrite_auxiliary_references(wrong, self.replacements)
        malformed = deepcopy(entity); malformed["supporting_implications"]["version"] = 3
        with self.assertRaises(AssertionError):
            compiler.rewrite_auxiliary_references(malformed, self.replacements)
        self.assertEqual(compiler.rewrite_auxiliary_references({}, self.replacements), [])
        holder = {"category": "atomic", "arity": 0, "signature": "(holder[])", "elements": [],
                  "supporting_implications": {"version": 1, "prepared": True, "auxiliary": False,
                                             "rules": ["(helper[a,b,c,d])"]}}
        helper = {"category": "implication", "arity": 4, "signature": "(helper[u_1,u_2,u_3,u_4])",
                  "elements": [], "supporting_implications": {"version": 1, "prepared": True,
                    "auxiliary": True, "rules": [old_atom]}}
        migrated = compiler.rewrite_registry({"holder": holder}, {**self.source, "helper": helper}, self.replacements)
        self.assertEqual(migrated["helper"]["supporting_implications"]["rules"], [new_atom])
        self.assertIn("preorder", migrated)
        self.assertNotIn("existence16", migrated)

    def test_batch_migration_changes_active_references_and_preserves_archives(self):
        self.write("files/GL_binaries/GL_binary_shared.json", {**self.atoms, "existence16": self.numbered})
        self.write("files/GL_binaries/GL_binary_Peano.json", {**self.atoms, "existence16": self.numbered})
        self.write("files/GL_binaries/GL_binary_FTA.json", self.source)
        self.write("files/GL_binaries/GL_compilation_state_FTA.json", self.state)
        proof = self.write("files/raw_proof_graph/chapter.txt", "!(existence16[1,6,2,4])\tmain\texpansion\n")
        theorem = self.write("files/incubator/theorems/compiled_theorems.txt", "(existence16[a,b,c,d])\t(original[])\n")
        archive = self.write(".debug/prior/chapter.txt", proof.read_text())
        before = archive.read_bytes()
        result = compiler.migrate_batch(self.root / "files", "FTA")
        self.assertEqual(result["retired"], 1)
        self.assertEqual(proof.read_text(), "!(preorder[1,4,6,2])\tmain\texpansion\n")
        self.assertEqual(theorem.read_text(), "(preorder[a,d,b,c])\t(original[])\n")
        self.assertEqual(archive.read_bytes(), before)
        for suffix in ("shared", "Peano", "FTA"):
            registry = json.loads((self.directory / f"GL_binary_{suffix}.json").read_text())
            self.assertNotIn("existence16", registry)
            self.assertEqual(compiler.read_state(self.directory, suffix)["next_counters"]["existence"], 30)
        self.assertEqual(compiler.migrate_batch(self.root / "files", "FTA"), {"retired": 0, "rewritten_files": 0})

    def test_a_batch_migrates_only_its_own_subfolder(self):
        # A batch's output root is its own subfolder; a precursor's subfolder keeps its texts and registries.
        self.write("files/runs/demo/Peano/GL_binaries/GL_binary_shared.json", {**self.atoms, "existence16": self.numbered})
        self.write("files/runs/demo/FTA/GL_binaries/GL_binary_shared.json", {**self.atoms, "existence16": self.numbered})
        self.write("files/runs/demo/FTA/GL_binaries/GL_binary_FTA.json", self.source)
        self.write("files/runs/demo/FTA/GL_binaries/GL_compilation_state_FTA.json", self.state)
        precursor = self.write("files/runs/demo/Peano/raw_proof_graph/chapter.txt", "(existence16[a,b,c,d])")
        own = self.write("files/runs/demo/FTA/raw_proof_graph/chapter.txt", precursor.read_text())
        compiler.migrate_batch(self.root / "files/runs/demo/FTA", "FTA")
        self.assertEqual(own.read_text(), "(preorder[a,d,b,c])")
        self.assertEqual(precursor.read_text(), "(existence16[a,b,c,d])")
        self.assertIn("existence16", json.loads(
            (self.root / "files/runs/demo/Peano/GL_binaries/GL_binary_shared.json").read_text()))


    def test_batch_migration_also_rewrites_the_folders_the_run_names(self):
        # A batch with a theorems or raw proof-graph folder of its own keeps its active lists there.
        self.write("files/GL_binaries/GL_binary_shared.json", {**self.atoms, "existence16": self.numbered})
        self.write("files/GL_binaries/GL_binary_FTA.json", self.source)
        self.write("files/GL_binaries/GL_compilation_state_FTA.json", self.state)
        compiled = self.write("files/own/theorems/compiled_theorems.txt", "(existence16[a,b,c,d])\n")
        chapter = self.write("files/own/raw/0_single_chapter_proof.txt", "!(existence16[1,6,2,4])\tmain\texpansion\n")
        unnamed = self.write("files/other/compiled_theorems.txt", "(existence16[a,b,c,d])\n")
        result = compiler.migrate_batch(self.root / "files", "FTA",
                                        folders=[self.root / "files/own/theorems", self.root / "files/own/raw"])
        self.assertEqual(result["retired"], 1)
        self.assertEqual(compiled.read_text(), "(preorder[a,d,b,c])\n")
        self.assertEqual(chapter.read_text(), "!(preorder[1,4,6,2])\tmain\texpansion\n")
        self.assertEqual(unnamed.read_text(), "(existence16[a,b,c,d])\n")

    def test_write_registry_json_matches_json_dump_and_isolates_cache(self):
        empty_std = self.root / "empty_std.json"
        empty_fast = self.root / "empty_fast.json"
        empty_std.write_text(json.dumps({}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        compiler.write_registry_json(empty_fast, {})
        self.assertEqual(empty_fast.read_bytes(), empty_std.read_bytes())

        sample = {
            "existence16": {
                "category": "existence",
                "elements": ["(implication1[u_1,u_2])"],
                "note": "café → β",
                "supporting_implications": {"version": 1, "rules": ["(and1[u_1,u_2])"]},
            },
            "a_entry": {"category": "atomic", "signature": "(a_entry[u_1])"},
        }
        std_path = self.root / "std.json"
        fast_path = self.root / "fast.json"
        std_path.write_text(json.dumps(sample, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        compiler.write_registry_json(fast_path, sample)
        self.assertEqual(fast_path.read_bytes(), std_path.read_bytes())

        # Caller mutation after caching must not poison cache hits or updated writes.
        sample["existence16"]["elements"].append("(or1[u_1])")
        std_path.write_text(json.dumps(sample, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        compiler.write_registry_json(fast_path, sample)
        self.assertEqual(fast_path.read_bytes(), std_path.read_bytes())

    def test_value_mentions_any_and_collect_auxiliary_references(self):
        entity = {
            "supporting_implications": {"version": 2, "rules": ["(a[1])"], "composed_rules": ["(b[2])"]},
            "conjunction_refutations": {"version": 1, "rules": [["(c[1])", "(d[2])"]]},
            "contraposition": {"version": 1, "rules": [{"sources": ["(e[1])"], "source": "(f[1])", "reverse": "(g[1])"}]},
        }
        self.assertTrue(compiler._value_mentions_any(entity, ("(d[",)))
        self.assertFalse(compiler._value_mentions_any(entity, ("(existence16[",)))
        self.assertEqual(
            compiler._collect_auxiliary_references(entity),
            ["(a[1])", "(b[2])", "(c[1])", "(d[2])", "(e[1])", "(f[1])", "(g[1])"],
        )

    def test_collect_entity_atoms_and_auxiliary_schema_invariants(self):
        entity = {
            "elements": ["(in[1,2])", "(eq[u_1,u_2])"],
            "implications": ["(implication1[a,b])"],
            "integration_implications": [{"compact": "(existence7[x,y])"}],
            "supporting_implications": {"version": 1, "rules": ["(and3[p,q])"]},
        }
        collected = set()
        compiler._collect_entity_atoms(entity, compiler._collect_auxiliary_references(entity), collected)
        self.assertEqual(collected, {"in", "eq", "implication1", "existence7", "and3"})

        bad_cases = (
            {"supporting_implications": {"version": 3, "rules": []}},
            {"supporting_implications": {"version": 1, "rules": "not_a_list"}},
            {"supporting_implications": {"version": 2, "rules": ["(a[1])"], "composed_rules": ["(b[1])", "(c[2])"]}},
            {"conjunction_refutations": {"version": 1, "rules": [["(only_one[1])"]]}},
            {"contraposition": {"version": 1, "rules": [{"sources": [], "source": "(a[1])", "reverse": "(b[1])"}]}},
        )
        for malformed in bad_cases:
            with self.subTest(malformed=malformed):
                with self.assertRaises(AssertionError):
                    compiler._collect_auxiliary_references(malformed)

    def test_same_json_value_distinguishes_bool_int_float_in_registry_cache(self):
        self.assertFalse(compiler._same_json_value({"flag": True}, {"flag": 1}))
        self.assertFalse(compiler._same_json_value([False], [0]))
        self.assertFalse(compiler._same_json_value({"v": 1}, {"v": 1.0}))
        self.assertTrue(compiler._same_json_value({"flag": True, "xs": [1, 2]}, {"flag": True, "xs": [1, 2]}))

        target = self.root / "typed_cache.json"
        for val in (True, 1, False, 0, 1.0):
            payload = {"typed_cache_key": {"category": "atomic", "val": val}}
            expected = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            std = self.root / "typed_std.json"
            std.write_text(expected, encoding="utf-8")
            compiler.write_registry_json(target, payload)
            self.assertEqual(target.read_bytes(), std.read_bytes())

if __name__ == "__main__":
    unittest.main()
