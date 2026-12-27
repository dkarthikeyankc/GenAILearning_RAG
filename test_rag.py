"""Run with: python -m unittest"""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import rag
from rag import build_prompt, build_store, chunk_document, not_covered


class RagTest(unittest.TestCase):
    def setUp(self):
        self.store = build_store()

    def test_one_chunk_per_section_with_its_heading(self):
        text = "# Title\n\nIntro.\n\n## One\n\nFirst.\n\n## Two\n\nSecond.\n"
        chunks = chunk_document("a.md", text)
        self.assertEqual([c.text for c in chunks], ["One\nFirst.", "Two\nSecond."])
        self.assertEqual(chunks[0].source, "a.md > One")

    def test_best_section_answers_the_question(self):
        cases = {
            "What is my total leave available?": "38 days",
            "How many days of annual leave do I get?": "Annual leave\n",
            "How much vacation do I get?": "Annual leave\n",
            "My father died, how many days can I take?": "Bereavement leave\n",
            "Can I cancel my leave?": "How to cancel leave\n",
            "How many sick days do I get?": "12 days",
            "What is my sick total leave available?": "Sick leave\n",
            "I become a father do i get the maternity leave?": "Paternity leave\n",
            "Do I need a medical certificate?": "more than 2 working days",
            "Can I carry forward unused leave?": "up to 8",
            "How long is maternity leave?": "26 weeks",
            "Who approves unpaid leave?": "your manager and HR",
            "What if my manager does not reply to my request?": "contact HR",
        }
        for question, expected in cases.items():
            with self.subTest(question):
                _, best = self.store.search(question)[0]
                self.assertIn(expected, best.text)

    def test_edited_policy_changes_the_result(self):
        with tempfile.TemporaryDirectory() as folder:
            policy = Path(folder) / "policy.md"
            for days in ("12 days", "15 days"):
                policy.write_text(f"## Sick leave\n\nYou get {days}.\n", encoding="utf-8")
                _, best = build_store(Path(folder)).search("sick leave")[0]
                self.assertIn(days, best.text)

    def test_scores_are_sorted_and_limited(self):
        scores = [score for score, _ in self.store.search("annual leave", top_k=2)]
        self.assertEqual(len(scores), 2)
        self.assertGreaterEqual(scores[0], scores[1])

    def test_weak_matches_are_dropped(self):
        results = self.store.search("How many sick days do I get?")
        self.assertEqual([c.source for _, c in results], ["hr_leave_policy.md > Sick leave"])

    def test_topics_outside_the_policy_are_not_answered(self):
        for question in (
            "How many leaves i will get for marriage?",
            "Is there any study leave for exams?",
            "Do I get leave on my birthday?",
            "How many days of sabbatical can I take?",
            "What is the salary for engineers?",
            "What is the dress code?",
        ):
            with self.subTest(question):
                self.assertEqual(self.store.search(question), [])

    def reply_with_leave_used(self, question, casual_days_used):
        """Answer with a temporary leave_used.csv instead of the real one."""
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "leave_used.csv"
            file.write_text(f"leave_type,days_used\nCasual leave,{casual_days_used}\n")
            with patch.object(rag, "LEAVE_USED_FILE", file):
                return not_covered(self.store, question)

    def test_missing_category_offers_pending_casual_leave(self):
        question = "How many leaves i will get for marriage?"
        reply = self.reply_with_leave_used(question, 2)
        self.assertIn("no such leave category in the policy for: marriage.", reply)
        self.assertIn("casual leave: 4 of 6 days pending", reply)
        self.assertIn("5.5 of 6", self.reply_with_leave_used(question, 0.5))

    def test_used_up_casual_leave_is_not_offered(self):
        reply = self.reply_with_leave_used("Is there any study leave for exams?", 6)
        self.assertIn("no casual leave pending", reply)

    def test_other_topics_do_not_offer_casual_leave(self):
        reply = not_covered(self.store, "What is the dress code?")
        self.assertIn("It never mentions: dress, code.", reply)
        self.assertNotIn("casual", reply)

    def run_program(self, *arguments):
        """Run rag.py like the command line does, and return what it prints."""
        output = io.StringIO()
        with patch.object(sys, "argv", ["rag.py", *arguments]), redirect_stdout(output):
            rag.main()
        return output.getvalue()

    def test_llm_gets_the_balance_only_when_asked_for_it(self):
        with patch.object(rag, "ask_ollama", return_value="LLM REPLY") as ask:
            output = self.run_program("How many sick days are pending?")
            pending_prompt = ask.call_args[0][0]
            self.run_program("How many sick days do I get?")
            yearly_prompt = ask.call_args[0][0]
        self.assertIn("LLM REPLY", output)
        self.assertIn("total of 12 days", pending_prompt)
        self.assertRegex(pending_prompt, r"Sick leave: [\d.]+ days pending")
        self.assertNotIn("days pending", yearly_prompt)

    def test_policy_text_is_shown_when_ollama_is_not_running(self):
        with patch.object(rag, "OLLAMA_URL", "http://localhost:9"):
            output = self.run_program("How many sick days do I get?")
        self.assertIn("Ollama is not running", output)
        self.assertIn("total of 12 days", output)

    def test_llm_is_not_asked_when_the_policy_has_no_answer(self):
        with patch.object(rag, "ask_ollama") as ask:
            output = self.run_program("How many leaves i will get for marriage?")
        ask.assert_not_called()
        self.assertIn("no such leave category", output)

    def test_prompt_contains_section_source_and_question(self):
        question = "How many sick days do I get?"
        prompt = build_prompt(question, self.store.search(question))
        for part in ("12 days", "hr_leave_policy.md > Sick leave", question):
            self.assertIn(part, prompt)


if __name__ == "__main__":
    unittest.main()
