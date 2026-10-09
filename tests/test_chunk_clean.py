import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.chunk import make_chunks
from rag.clean import normalize_text, strip_headers_footers

wc = lambda t: len(t.split())


class T(unittest.TestCase):
    def test_chunk_size_overlap_pages_deterministic(self):
        blocks = [(1 + i // 5, " ".join(f"w{i}_{j}" for j in range(40)), (0, 0, 1, 1)) for i in range(100)]
        a = make_chunks(blocks, wc, 500, 0.2, 25)
        b = make_chunks(blocks, wc, 500, 0.2, 25)
        self.assertEqual(a, b)
        self.assertTrue(all(c["n_tokens"] <= 500 for c in a))
        # overlap: consecutive chunks share text
        self.assertTrue(set(a[0]["text"].split()) & set(a[1]["text"].split()))
        self.assertEqual(a[0]["page_start"], 1)
        self.assertGreater(a[-1]["page_end"], 10)

    def test_long_block_split(self):
        c = make_chunks([(1, " ".join(["x"] * 2000), None)], wc, 500, 0.2, 25)
        self.assertGreaterEqual(len(c), 4)
        self.assertTrue(all(x["n_tokens"] <= 500 for x in c))

    def test_header_footer(self):
        pages = [{"page": i, "blocks": [("ACME Report 2024", None), (f"unique body text number {i} " * 5, None),
                                         (f"Page {i}", None)]} for i in range(1, 21)]
        pages, removed = strip_headers_footers(pages)
        self.assertEqual(removed, 40)
        self.assertTrue(all(len(p["blocks"]) == 1 for p in pages))

    def test_normalize(self):
        self.assertEqual(normalize_text("infor-\nmation  ﬁne"), "information fine")


if __name__ == "__main__":
    unittest.main()
