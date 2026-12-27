"""Run with: python -m unittest"""

import unittest

from rag import build_prompt, build_store, chunk_document


class RagTest(unittest.TestCase):
    def setUp(self):
        self.store = build_store()

    def test_chunks_keep_title_and_source(self):
        chunks = chunk_document("a.md", "# Title\n\nFirst.\n\nSecond.")
        self.assertEqual([c.text for c in chunks], ["Title\nFirst.", "Title\nSecond."])
        self.assertEqual(chunks[0].source, "a.md")

    def test_best_chunk_answers_the_question(self):
        cases = {
            "How many vacation days do I get each year?": "24 days",
            "What temperature for green tea?": "80 degrees",
            "Are shipping fees refunded?": "Shipping fees",
            "When do I need a doctor's note?": "doctor's note",
        }
        for question, expected in cases.items():
            with self.subTest(question):
                _, best = self.store.search(question)[0]
                self.assertIn(expected, best.text)

    def test_scores_are_sorted_and_limited(self):
        scores = [score for score, _ in self.store.search("green tea", top_k=2)]
        self.assertEqual(len(scores), 2)
        self.assertGreaterEqual(scores[0], scores[1])

    def test_unknown_words_retrieve_nothing(self):
        self.assertEqual(self.store.search("quantum physics"), [])

    def test_prompt_contains_passage_source_and_question(self):
        question = "What temperature for green tea?"
        prompt = build_prompt(question, self.store.search(question))
        for part in ("80 degrees", "brewing_guide.md", question):
            self.assertIn(part, prompt)


if __name__ == "__main__":
    unittest.main()
