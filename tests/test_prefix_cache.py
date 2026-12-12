import unittest

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence


class TestPrefixCache(unittest.TestCase):
    def setUp(self):
        self.size = Sequence.block_size
        self.manager = BlockManager(6, self.size)

    def allocate(self, tokens, expected_hits):
        seq = Sequence(tokens)
        hits = self.manager.can_allocate(seq)
        self.assertEqual(hits, expected_hits)
        self.manager.allocate(seq, hits)
        seq.num_scheduled_tokens = len(seq) - seq.num_cached_tokens
        self.manager.hash_blocks(seq)
        return seq

    def test_reactivate_middle_block_preserves_fifo(self):
        prefix = [1] * self.size
        first = self.allocate(prefix + [2], 0)
        other = self.allocate([3], 0)
        self.manager.deallocate(first)
        self.manager.deallocate(other)
        self.assertEqual(list(self.manager.free_block_ids), [3, 4, 5, 1, 0, 2])

        reused = self.allocate(prefix + [4], 1)
        self.assertEqual(reused.block_table, [0, 3])
        self.assertEqual(list(self.manager.free_block_ids), [4, 5, 1, 2])
        shared = self.allocate(prefix + [5], 1)
        self.assertEqual(shared.block_table, [0, 4])
        self.assertEqual(self.manager.blocks[0].ref_count, 2)

        self.manager.deallocate(reused)
        self.assertEqual(list(self.manager.free_block_ids), [5, 1, 2, 3])
        self.manager.deallocate(shared)
        self.assertEqual(list(self.manager.free_block_ids), [5, 1, 2, 3, 4, 0])

    def test_mixed_active_and_released_hits_at_capacity(self):
        prefix = [1] * self.size + [2] * self.size
        first = self.allocate(prefix + [3], 0)
        shared = self.allocate(prefix[:self.size] + [4], 1)
        self.manager.deallocate(first)

        # Share block 0, reactivate block 1 and use the three remaining free blocks.
        reused = self.allocate(prefix + [5] * (2 * self.size + 1), 2)
        self.assertEqual(reused.block_table, [0, 1, 4, 5, 2])
        self.assertEqual(self.manager.blocks[0].ref_count, 2)
        self.assertEqual(self.manager.blocks[1].ref_count, 1)
        self.assertFalse(self.manager.free_block_ids)
        self.manager.deallocate(reused)
        self.manager.deallocate(shared)
        self.assertEqual(len(self.manager.free_block_ids), 6)

    def test_reclaim_multiple_blocks_then_evict(self):
        prefix = [1] * self.size + [2] * self.size
        first = self.allocate(prefix + [3], 0)
        self.manager.deallocate(first)
        reused = self.allocate(prefix + [4], 2)
        self.assertEqual(reused.block_table, [0, 1, 3])
        self.assertEqual(reused.num_cached_tokens, 2 * self.size)
        self.manager.deallocate(reused)

        old_hashes = set(self.manager.hash_to_block_id)
        full = self.allocate([5] * (6 * self.size), 0)
        self.assertEqual(full.block_table, [4, 5, 2, 3, 1, 0])
        for h in old_hashes:
            self.assertNotIn(h, self.manager.hash_to_block_id)
        self.manager.deallocate(full)
        self.assertEqual(self.manager.can_allocate(Sequence(prefix + [6])), 0)
