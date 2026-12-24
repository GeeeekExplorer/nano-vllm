import unittest

from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class TestPromptTruncation(unittest.TestCase):
    def test_prompt_and_completion_boundaries(self):
        prompt = list(range(Sequence.block_size + 1))
        for limit in (None, 1, Sequence.block_size, len(prompt), len(prompt) + 1):
            with self.subTest(limit=limit):
                expected = prompt.copy() if limit is None else prompt[-limit:]
                seq = Sequence(prompt, SamplingParams(truncate_prompt_tokens=limit))
                self.assertEqual(seq.num_blocks, 1 if len(expected) <= Sequence.block_size else 2)
                self.assertEqual(seq.last_token, prompt[-1])
                seq.append_token(42)
                self.assertEqual(seq.prompt_token_ids, expected)
                self.assertEqual(seq.completion_token_ids, [42])
                self.assertEqual(prompt, list(range(Sequence.block_size + 1)))

    def test_invalid_limits(self):
        for limit in (0, -1, True, 1.5, "2"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SamplingParams(truncate_prompt_tokens=limit)
