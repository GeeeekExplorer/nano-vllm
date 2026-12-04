import gc
import unittest
import weakref
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.linear import ReplicatedLinear


class ModelRunnerExitTests(unittest.TestCase):
    def test_exit_releases_weights_without_cyclic_gc(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.world_size = 1
        runner.rank = 0
        runner.enforce_eager = True
        with patch.object(dist, "get_rank", return_value=0), patch.object(dist, "get_world_size", return_value=1):
            runner.model = nn.Sequential(
                ReplicatedLinear(2, 2, bias=True),
                VocabParallelEmbedding(4, 2),
                ParallelLMHead(4, 2),
            )
        runner.model[2].weight.data = runner.model[1].weight.data
        weights = [weakref.ref(param) for param in runner.model.parameters()]
        engine = LLMEngine.__new__(LLMEngine)
        engine.model_runner = runner
        engine.ps = []
        del runner

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with patch.object(torch.cuda, "synchronize"), patch.object(dist, "destroy_process_group"):
                engine.exit()
            self.assertEqual(sum(ref() is not None for ref in weights), 0)
        finally:
            if gc_was_enabled:
                gc.enable()
            gc.collect()
