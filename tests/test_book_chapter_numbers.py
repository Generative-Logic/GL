"""Book chapter numbers: one consecutive number per theorem, whatever its method (D-591)."""
import unittest
from unittest import mock

import generate_full_proof_graph as gen


class BookChapterNumbersTest(unittest.TestCase):
    def test_an_induction_theorem_takes_one_number(self):
        theorems = [("(A)", "single chapter proof", ""), ("(B)", "induction", "v1"),
                    ("(C)", "strong induction", "v1"), ("(D)", "reformulated statement", "")]
        self.assertEqual(gen.book_chapter_numbers(theorems), [0, 1, 2, 3])

    def test_an_empty_book_has_no_chapters(self):
        self.assertEqual(gen.book_chapter_numbers([]), [])

    def test_a_record_tuple_instead_of_a_list_is_refused(self):
        with self.assertRaises(AssertionError):
            gen.book_chapter_numbers(("(A)", "induction", "v1"))

    def test_used_by_names_book_chapters(self):
        theorems = [("(A)", "induction", "v1"), ("(B)", "single chapter proof", "")]
        with mock.patch.object(gen, "read_stack", return_value=[["(A)", "x", "theorem"]]), \
                mock.patch.object(gen.os.path, "exists", return_value=True):
            used_by = gen._build_used_by(theorems, {"(B)": ["b.txt"]}, gen.book_chapter_numbers(theorems))
        # Chapter 1 cites chapter 0; file numbering would have made the citing chapter 3.
        self.assertEqual(used_by, {0: {1}})

    def test_used_by_requires_one_number_per_record(self):
        with self.assertRaises(AssertionError):
            gen._build_used_by([("(A)", "induction", "v1")], {}, [0, 1])

    def test_a_tree_books_used_by_names_the_books_numbers(self):
        # A branch's graph whose two rows are the book's chapters 4 and 9: chapter 9 cites chapter 4.
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "global_theorem_list.txt").write_text(
                "(A)\tsingle chapter proof\t-1\n(B)\tsingle chapter proof\t-1\n", encoding="utf-8")
            (folder / "0_single_chapter_proof.txt").write_text("(A)\tmain\ttask formulation\n", encoding="utf-8")
            (folder / "1_single_chapter_proof.txt").write_text("(B)\tmain\tpremise\n(A)\tmain\ttheorem\n",
                                                                encoding="utf-8")
            with mock.patch.object(gen.expression_utils, "set_configuration"):
                self.assertEqual(gen.tree_used_by(None, folder, (4, 9)), {4: {9}})
            with self.assertRaises(AssertionError):
                gen.tree_used_by(None, folder, (4,))


class TreeIndexTest(unittest.TestCase):
    """A tree book's index: one section per batch, every chapter's entry once, every part's popups."""

    def part(self, entries, total=3):
        sections = [{"batch": "A", "start": 0, "count": 2, "heading": "<h2>1. A</h2>"},
                    {"batch": "B", "start": 2, "count": 1, "heading": "<h2>2. B</h2>"}]
        return gen.BookPart(numbers=(0, 1, 2), rows=frozenset(), total=total, used_by={}, sections=("A", "A", "B"),
                            binaries_dir=None, lean_folder=None, branch="B",
                            index={"figure": "", "sections": sections, "entries": entries, "lean": [],
                                   "definitions": {"Def": {"signature": "s", "mpl": "m"}}, "popups": {}})

    def test_the_index_lists_every_section_with_its_chapters_in_book_order(self):
        import tempfile
        from pathlib import Path
        head = "<html><script>/*GL_PAGE_DEFINITIONS*/</script><body><div id='theorem-list'>"
        tail = "</div></body></html>"
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(gen, "_readable_form_for_render", mock.Mock(common_popups={})):
                path = gen.write_tree_index(directory, head, tail, self.part({0: ["<li>0.</li>"], 1: ["<li>1.</li>"]}),
                                            {2: ['<li data-parts="Def">2.</li>']}, {}, {})
            page = Path(path).read_text(encoding="utf-8")
        self.assertLess(page.index("id='section-A'"), page.index("<li>1.</li>"))
        self.assertLess(page.index("<li>1.</li>"), page.index("id='section-B'"))
        self.assertLess(page.index("id='section-B'"), page.index("2.</li>"))
        self.assertIn('"Def"', page)
        self.assertNotIn("/*GL_PAGE_DEFINITIONS*/", page)

    def test_a_missing_or_doubled_entry_asserts(self):
        with self.assertRaisesRegex(AssertionError, "cover 2 of its 3 chapters"):
            gen.write_tree_index(".", "", "", self.part({0: ["<li>0.</li>"]}), {1: ["<li>1.</li>"]}, {}, {})
        with self.assertRaisesRegex(AssertionError, "two parts wrote an entry"):
            gen.write_tree_index(".", "", "", self.part({0: ["<li>0.</li>"]}), {0: ["<li>0.</li>"]}, {}, {})


if __name__ == "__main__":
    unittest.main()
