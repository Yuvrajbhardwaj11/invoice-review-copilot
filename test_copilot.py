import copy
import json
import unittest

from copilot import ROOT, draft, review


class CopilotTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((ROOT / "examples" / "variance.json").read_text())

    def test_short_delivery_and_price_variance(self):
        self.assertEqual(review(self.case)["policy_ids"], ["P2", "P3"])

    def test_match_still_requires_review(self):
        self.case["invoice"]["items"] = copy.deepcopy(self.case["order"]["items"])
        self.case["receipt"]["PAPER"] = 12
        result = review(self.case)
        self.assertEqual(result["status"], "matched")
        self.assertTrue(result["human_review_required"])

    def test_duplicate_and_missing_receipt(self):
        self.case["seen"] = [["Northline Supplies", "INV-1042"]]
        self.case["receipt"] = None
        self.assertEqual(review(self.case)["policy_ids"], ["P4", "P5"])

    def test_agent_retrieves_and_cites(self):
        replies = iter([
            {"role": "assistant", "tool_calls": [{"function": {
                "name": "search_policy", "arguments": {"query": "price variance"}}}]},
            {"role": "assistant", "content": "Ready"},
            {"content": '{"note":"Route price variance to procurement.","citations":["P3"]}'},
        ])
        result = draft("fake", review(self.case), lambda *args, **kwargs: next(replies))
        self.assertIn("P3", result["tool_trace"][0]["result"])

    def test_rejects_inapplicable_citation(self):
        replies = iter([{}, {"content": '{"note":"Draft","citations":["P6"]}'}])
        with self.assertRaises(ValueError):
            draft("fake", review(self.case), lambda *args, **kwargs: next(replies))


if __name__ == "__main__":
    unittest.main()

