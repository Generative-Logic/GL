"""Cross-consumer citation precedence and exact scope identity."""

import unittest
from proof_export.citation_policy import is_reflexive_equality_text, resolve_citation_source


class CitationPolicyTests(unittest.TestCase):
    def resolve(
        self,
        tag="implication",
        exact=None,
        aliases=None,
        produced=(),
        registered=False,
        template=False,
        optional=False,
        key=("fact", "main", "ordinary"),
        alias=("alpha", "main", "ordinary"),
        reflexive=False,
    ):
        return resolve_citation_source(
            tag,
            key,
            alias,
            exact or {},
            aliases or {},
            set(produced),
            registered,
            template,
            optional,
            reflexive,
        )

    def test_exact_zero_source_precedes_theorem_alias(self):
        exact = {("fact", "main", "ordinary"): 0}
        aliases = {("alpha", "main", "ordinary"): 4}
        self.assertEqual(
            self.resolve(exact=exact, aliases=aliases, registered=True), ("local", 0)
        )
        self.assertEqual(self.resolve(aliases=aliases), ("local", 4))
        self.assertEqual(self.resolve("zoom in", aliases=aliases), ("pending", None))

    def test_pending_producer_blocks_external_fallback(self):
        produced = [("fact", "main", "ordinary")]
        self.assertEqual(
            self.resolve(produced=produced, registered=True, template=True),
            ("pending", None),
        )
        self.assertEqual(
            self.resolve("or theorem", produced=produced, optional=True),
            ("pending", None),
        )
        self.assertEqual(
            self.resolve("compilation", produced=produced, registered=True),
            ("theorem", None),
        )

    def test_compilation_prefers_registered_theorem_to_local_copy(self):
        exact = {("fact", "main", "ordinary"): 0}
        self.assertEqual(
            self.resolve("compilation", exact=exact, registered=True), ("theorem", None)
        )
        self.assertEqual(self.resolve("compilation", exact=exact), ("local", 0))

    def test_external_template_and_optional_dispositions_remain_distinct(self):
        self.assertEqual(
            self.resolve(registered=True, template=True), ("theorem", None)
        )
        self.assertEqual(self.resolve(template=True), ("template", None))
        self.assertEqual(self.resolve("or theorem", optional=True), ("optional", None))
        self.assertEqual(self.resolve("or theorem"), ("pending", None))
        with self.assertRaises(AssertionError):
            self.resolve(optional=True)

    def test_namespace_and_proof_scope_do_not_alias(self):
        exact = {
            ("fact", "main_boundary_sibling", "ordinary"): 0,
            ("fact", "main", "integration_goal"): 1,
        }
        aliases = {("alpha", "main_boundary_sibling", "ordinary"): 2}
        self.assertEqual(self.resolve(exact=exact, aliases=aliases), ("pending", None))
        self.assertEqual(
            self.resolve(
                exact=exact, aliases=aliases, key=("fact", "main", "integration_goal")
            ),
            ("local", 1),
        )

    def test_reflexive_equality_holds_without_a_source(self):
        self.assertEqual(self.resolve(reflexive=True), ("reflexivity", None))
        exact = {("fact", "main", "ordinary"): 3}
        self.assertEqual(self.resolve(exact=exact, reflexive=True), ("local", 3))
        produced = [("fact", "main", "ordinary")]
        self.assertEqual(self.resolve(produced=produced, reflexive=True), ("pending", None))
        self.assertEqual(self.resolve(registered=True, reflexive=True), ("theorem", None))
        self.assertEqual(self.resolve(template=True, reflexive=True), ("template", None))

    def test_reflexive_equality_text_is_one_name_equal_to_itself(self):
        self.assertTrue(is_reflexive_equality_text("(=[a,a])"))
        self.assertTrue(is_reflexive_equality_text("(=[u_9,u_9])"))
        for text in ("(=[a,b])", "!(=[a,a])", "(=[a,a,a])", "(=[,])", "(in[a,a])",
                     "(=[a,a])_integration_goal", "(=[(f[a]),(f[a])])", "(>[](=[a,a])(P[a]))"):
            self.assertFalse(is_reflexive_equality_text(text), text)


if __name__ == "__main__":
    unittest.main()
