# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A copy of a copy renders as its first source in whatever order the certificate lists the copies."""

import unittest

from proof_export.lean import _chapter_copy_sources, _chapter_replacements, _identity_root, lean_name


def _alias(source: str, copied: str) -> dict:
    return {"action": "variable_alias", "variable_alias": {"source": source, "alias": copied}}


class CopyChainTests(unittest.TestCase):
    def test_a_copy_of_a_copy_listed_first_renders_as_the_first_source(self):
        # ENT1's base case of a bezGcd induction: the certificate listed a_copy_copy = a_copy before a = a_copy,
        # and a_copy_copy was rendered as the unbound name a_copy (Lean: unknown identifier).
        for steps in ([_alias("a_copy", "a_copy_copy"), _alias("a", "a_copy")],
                      [_alias("a", "a_copy"), _alias("a_copy", "a_copy_copy")]):
            chapter = {"steps": steps}
            self.assertEqual(_chapter_copy_sources(chapter), {"a_copy": "a", "a_copy_copy": "a"})
            replacements = _chapter_replacements(chapter)
            self.assertEqual(replacements["a_copy"], lean_name("a"))
            self.assertEqual(replacements["a_copy_copy"], lean_name("a"))

    def test_identity_root_follows_a_chain_and_stops_at_a_cycle(self):
        identities = {"x_copy_copy": "x_copy", "x_copy": "x"}
        self.assertEqual(_identity_root(identities, "x_copy_copy"), "x")
        self.assertEqual(_identity_root(identities, "y"), "y")
        with self.assertRaises(AssertionError):
            _identity_root({"p": "q", "q": "p"}, "p")


if __name__ == "__main__":
    unittest.main()
