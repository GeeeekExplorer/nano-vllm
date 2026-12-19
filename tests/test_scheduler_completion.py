import unittest
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def make_scheduler(budget=16):
    return Scheduler(SimpleNamespace(
        max_num_seqs=4, max_num_batched_tokens=budget, eos=0,
        kvcache_block_size=Sequence.block_size, num_kvcache_blocks=8,
    ))


class SchedulerCompletionTest(unittest.TestCase):

    def test_mixed_completions_preserve_queue_order(self):
        scheduler = make_scheduler()
        a, b, c, d, e, f, g, h = seqs = [
            Sequence([1], SamplingParams(max_tokens=n))
            for n in [3, 2, 3, 3, 1, 3, 1, 3]
        ]
        for seq in seqs:
            scheduler.add(seq)

        # Two prefills. Only e and g finish in the second batch.
        for batch in (seqs[:4], seqs[4:]):
            self.assertEqual(scheduler.schedule(), (batch, True))
            scheduler.postprocess(batch, [1] * 4, True)
        self.assertEqual(list(scheduler.running), [a, b, c, d, f, h])

        # b reaches its token limit, d hits EOS. f and h were not scheduled.
        batch, is_prefill = scheduler.schedule()
        self.assertEqual(batch, [a, b, c, d])
        scheduler.postprocess(batch, [1, 1, 1, 0], is_prefill)
        self.assertEqual(list(scheduler.running), [a, c, f, h])
        for seq in [b, d, e, g]:
            self.assertTrue(seq.is_finished)
            self.assertEqual(seq.block_table, [])

        batch, is_prefill = scheduler.schedule()
        scheduler.postprocess(batch, [0] * 4, is_prefill)
        self.assertTrue(scheduler.is_finished())
        self.assertFalse(scheduler.block_manager.used_block_ids)

    def test_partial_prefill_stays_waiting(self):
        scheduler = make_scheduler(budget=2)
        running, waiting = Sequence([1]), Sequence([1, 2, 3])
        scheduler.add(running)
        scheduler.add(waiting)
        for seq, token in [(running, 1), (waiting, 0)]:
            self.assertEqual(scheduler.schedule(), ([seq], True))
            scheduler.postprocess([seq], [token], True)
        self.assertEqual(list(scheduler.running), [running])
        self.assertEqual(list(scheduler.waiting), [waiting])
        self.assertEqual(scheduler.schedule(), ([waiting], True))
        scheduler.postprocess([waiting], [0], True)
        self.assertEqual(list(scheduler.running), [running])
        self.assertTrue(waiting.is_finished)
