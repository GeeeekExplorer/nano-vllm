import pickle
import unittest

from nanovllm.engine.sequence import Sequence


class TestPrefillPayload(unittest.TestCase):
    def test_cached_batch_fits_shared_memory(self):
        prefix = [1000] * 2048
        seqs = []
        for i in range(192):
            seq = Sequence(prefix + [i])
            seq.block_table = list(range(8)) + [8 + i]
            seq.num_cached_tokens = len(prefix)
            seq.num_scheduled_tokens = 1
            seqs.append(seq)

        data = pickle.dumps(["run", seqs, True])
        self.assertLessEqual(4 + len(data), 2**20)
        _, workers, _ = pickle.loads(data)
        for i, worker in enumerate(workers):
            self.assertEqual(worker.scheduled_token_ids, [i])
            self.assertEqual(worker.num_cached_tokens, len(prefix))
            self.assertEqual(worker.block_table, seqs[i].block_table)

    def test_chunk_then_decode(self):
        seq = Sequence([1, 2, 3, 4, 5])
        seq.num_cached_tokens = 2
        seq.num_scheduled_tokens = 2
        worker = pickle.loads(pickle.dumps(seq))
        self.assertEqual(worker.scheduled_token_ids, [3, 4])
        self.assertEqual(len(worker), 5)

        seq.is_prefill = False
        seq.num_cached_tokens = 4
        seq.num_scheduled_tokens = 1
        worker = pickle.loads(pickle.dumps(seq))
        self.assertEqual(worker.last_token, 5)
