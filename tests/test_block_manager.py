import unittest
from itertools import count
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence


def make_scheduler(budget=16384):
    return Scheduler(SimpleNamespace(
        max_num_seqs=512, max_num_batched_tokens=budget, eos=-1,
        kvcache_block_size=Sequence.block_size, num_kvcache_blocks=128,
    ))


class TestBlockManager(unittest.TestCase):
    def setUp(self):
        settings = patch.multiple(Sequence, block_size=256, counter=count())
        settings.start()
        self.addCleanup(settings.stop)

    def allocate(self, bm, tokens):
        seq = Sequence(tokens)
        ids = bm.can_allocate(seq)
        self.assertIsNotNone(ids)
        bm.allocate(seq, ids)
        seq.num_scheduled_tokens = len(seq) - seq.num_cached_tokens
        bm.hash_blocks(seq)
        return seq

    def test_cold_miss_and_full_pool(self):
        bm = BlockManager(2, 256)
        seq = Sequence([1] * 257)
        ids = bm.can_allocate(seq)
        self.assertEqual(ids, [])
        bm.allocate(seq, ids)
        self.assertEqual(seq.block_table, [0, 1])
        with patch.object(bm, "compute_hash") as compute:
            self.assertIsNone(bm.can_allocate(Sequence([2] * 257)))
            compute.assert_not_called()

    def test_mixed_hits_at_capacity(self):
        bm = BlockManager(4, 256)
        prefix = [10] * 256 + [20] * 256
        seed = self.allocate(bm, prefix)
        self.allocate(bm, prefix[:256] + [88])  # Shares block 0 and holds block 2.
        blocker = self.allocate(bm, [66])
        bm.deallocate(seed)

        # Reviving idle block 1 and allocating a tail require two free slots.
        target = Sequence(prefix + [55])
        self.assertIsNone(bm.can_allocate(target))
        self.assertEqual(target.block_table, [])
        self.assertEqual(list(bm.free_block_ids), [1])
        self.assertEqual([b.ref_count for b in bm.blocks], [1, 0, 1, 1])

        bm.deallocate(blocker)
        ids = bm.can_allocate(target)
        self.assertEqual(ids, [0, 1])
        with patch.object(bm, "compute_hash") as compute:
            bm.allocate(target, ids)
            compute.assert_not_called()
        self.assertEqual(target.block_table, [0, 1, 3])
        self.assertEqual(target.num_cached_tokens, 512)
        self.assertEqual([b.ref_count for b in bm.blocks], [2, 1, 1, 1])
        self.assertEqual(bm.blocks[1].token_ids, prefix[256:])
        self.assertFalse(bm.free_block_ids)

    def test_last_block_is_never_reused(self):
        bm = BlockManager(8, 256)
        tokens = list(range(513))
        self.allocate(bm, tokens)
        for length, ids in [(255, []), (256, []), (257, [0]), (512, [0]), (513, [0, 1])]:
            with self.subTest(length=length):
                self.assertEqual(bm.can_allocate(Sequence(tokens[:length])), ids)

    def test_hash_collision_stops_prefix_match(self):
        bm = BlockManager(8, 256)
        prefix = [1] * 256
        self.allocate(bm, prefix + [2] * 256)
        hashes = [bm.blocks[0].hash, bm.blocks[1].hash]
        with patch.object(bm, "compute_hash", side_effect=hashes):
            self.assertEqual(bm.can_allocate(Sequence(prefix + [9] * 256 + [3])), [0])

    def test_budget_rejection_leaves_cached_blocks_idle(self):
        sched = make_scheduler(budget=300)
        bm = sched.block_manager
        prefix = [1] * 256
        bm.deallocate(self.allocate(bm, prefix))
        first, second = Sequence([2] * 200), Sequence(prefix + [3] * 200)
        sched.add(first)
        sched.add(second)
        self.assertEqual(sched.schedule(), ([first], True))
        self.assertEqual(list(sched.waiting), [second])
        self.assertEqual(second.block_table, [])
        self.assertEqual(bm.blocks[0].ref_count, 0)
        self.assertEqual(bm.used_block_ids, set(first.block_table))

    def test_chunked_prefill_reuses_block_table(self):
        sched = make_scheduler(budget=300)
        bm = sched.block_manager
        prefix = [1] * 512
        bm.deallocate(self.allocate(bm, prefix))
        seq = Sequence(prefix + [4] * 513)
        sched.add(seq)
        self.assertEqual(sched.schedule(), ([seq], True))
        self.assertEqual((seq.num_cached_tokens, seq.num_scheduled_tokens), (512, 300))
        sched.postprocess([seq], [42], True)

        with patch.object(bm, "can_allocate") as probe, patch.object(bm, "allocate") as allocate:
            self.assertEqual(sched.schedule(), ([seq], True))
            probe.assert_not_called()
            allocate.assert_not_called()
        self.assertEqual((seq.num_cached_tokens, seq.num_scheduled_tokens), (812, 213))
        sched.postprocess([seq], [42], True)
        self.assertEqual(seq.num_cached_tokens, 1025)

    def test_batch_hashes_each_matched_block_once(self):
        sched = make_scheduler()
        bm = sched.block_manager
        prefix = [1000] * (15 * 256)
        bm.deallocate(self.allocate(bm, prefix))
        for i in range(96):
            sched.add(Sequence(prefix + [2000 + i]))
        with patch.object(bm, "compute_hash", wraps=bm.compute_hash) as compute:
            batch, prefill = sched.schedule()
        self.assertTrue(prefill)
        self.assertEqual(len(batch), 96)
        self.assertEqual(compute.call_count, 15 * 96)
        self.assertEqual(len(bm.used_block_ids), 15 + 96)
        self.assertTrue(all(q.num_cached_tokens == len(prefix) and q.num_scheduled_tokens == 1 for q in batch))


if __name__ == "__main__":
    unittest.main()
