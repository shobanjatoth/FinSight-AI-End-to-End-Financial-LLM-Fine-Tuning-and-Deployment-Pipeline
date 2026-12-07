"""Unit tests for data preprocessing and deduplication."""
import unittest
from src.data_prep import (
    normalize_text,
    compute_jaccard_similarity,
    validate_message_schema,
    deduplicate_dataset,
    profile_token_distribution
)


class TestDataPrep(unittest.TestCase):
    def test_normalize_text(self):
        raw = "  Hello   world! \r\n\r\n\n\n Test line.   "
        cleaned = normalize_text(raw)
        self.assertEqual(cleaned, "Hello world!\n\nTest line.")

    def test_jaccard_similarity(self):
        text1 = "Calculate the enterprise value of company apex tech"
        text2 = "Calculate the enterprise value of company apex tech"
        text3 = "Determine the sharpe ratio and portfolio standard deviation"

        self.assertEqual(compute_jaccard_similarity(text1, text2), 1.0)
        self.assertLess(compute_jaccard_similarity(text1, text3), 0.2)

    def test_validate_message_schema(self):
        valid_sample = {
            "messages": [
                {"role": "system", "content": "You are a financial analyst."},
                {"role": "user", "content": "What is the net margin for company XYZ?"},
                {"role": "assistant", "content": "The net margin is computed by dividing net income by revenue multiplied by 100 percent."}
            ]
        }
        self.assertTrue(validate_message_schema(valid_sample, min_p_words=3, min_r_words=5))

        # Invalid: missing user role
        invalid_sample = {
            "messages": [
                {"role": "system", "content": "You are a bot"},
                {"role": "assistant", "content": "Short text"}
            ]
        }
        self.assertFalse(validate_message_schema(invalid_sample))

    def test_deduplicate_dataset(self):
        samples = [
            {
                "messages": [
                    {"role": "user", "content": "Calculate the EBITDA margin of firm Apex with $100M revenue"},
                    {"role": "assistant", "content": "The EBITDA margin is 25.0% with positive cash flow."}
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Calculate the EBITDA margin of firm Apex with $100M revenue"},
                    {"role": "assistant", "content": "The EBITDA margin is 25.0% with positive cash flow."}
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Determine the Bond price given 5% coupon and 6% YTM"},
                    {"role": "assistant", "content": "The bond price trades at discount of $957.88 dollars."}
                ]
            }
        ]

        unique, dups = deduplicate_dataset(samples, jaccard_threshold=0.85)
        self.assertEqual(len(unique), 2)
        self.assertEqual(dups, 1)


if __name__ == "__main__":
    unittest.main()
