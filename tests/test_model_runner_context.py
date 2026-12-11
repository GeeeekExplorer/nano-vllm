import importlib
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
import weakref

import torch


def load_runner():
    # Skip the eager LLM import and CUDA-only model dependencies. The runner,
    # Context implementation, Sequence class and PyTorch operations stay real.
    package = ModuleType("nanovllm")
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "nanovllm")]
    modules = {"nanovllm": package}
    for name, attribute in (
        ("nanovllm.config", "Config"),
        ("nanovllm.models.qwen3", "Qwen3ForCausalLM"),
        ("nanovllm.layers.sampler", "Sampler"),
        ("nanovllm.utils.loader", "load_model"),
    ):
        module = ModuleType(name)
        setattr(module, attribute, Mock())
        modules[name] = module
    with patch.dict(sys.modules, modules):
        runner = importlib.import_module("nanovllm.engine.model_runner")
        context = importlib.import_module("nanovllm.utils.context")
    return runner.ModelRunner, context


ModelRunner, context = load_runner()


class ModelRunnerContextTest(unittest.TestCase):
    def tearDown(self):
        context.reset_context()

    def make_runner(self, failure_stage=None):
        runner = ModelRunner.__new__(ModelRunner)
        runner.rank = 0
        error = RuntimeError("injected execution failure")
        cache_refs = []

        def prepare(seqs):
            context.set_context(True, block_tables=torch.ones(2, 2))
            cache_refs.append(weakref.ref(context.get_context().block_tables))
            if failure_stage == "prepare":
                raise error
            return torch.tensor([1]), torch.tensor([0])

        def sample_args(seqs):
            if failure_stage == "prepare_sample":
                raise error
            return torch.tensor([1.0])

        def forward(*args):
            self.assertIsNotNone(context.get_context().block_tables)
            if failure_stage == "run_model":
                raise error
            return torch.tensor([[0.0, 1.0, 0.0]])

        def sample(*args):
            if failure_stage == "sampler":
                raise error
            return torch.tensor([1])

        runner.prepare_prefill = Mock(side_effect=prepare)
        runner.prepare_decode = Mock(side_effect=prepare)
        runner.prepare_sample = Mock(side_effect=sample_args)
        runner.run_model = Mock(side_effect=forward)
        runner.sampler = Mock(side_effect=sample)
        return runner, error, cache_refs

    def assert_context_released(self, cache_refs):
        self.assertEqual(context.get_context(), context.Context())
        self.assertEqual(len(cache_refs), 1)
        self.assertIsNone(cache_refs[0]())

    def test_success_preserves_results_and_clears_context(self):
        for is_prefill in (True, False):
            with self.subTest(is_prefill=is_prefill):
                runner, _, cache_refs = self.make_runner()
                self.assertEqual(runner.run([], is_prefill), [1])
                self.assert_context_released(cache_refs)

    def test_failures_propagate_and_release_context_tensors(self):
        for is_prefill in (True, False):
            for stage in ("prepare", "prepare_sample", "run_model", "sampler"):
                with self.subTest(is_prefill=is_prefill, stage=stage):
                    runner, error, cache_refs = self.make_runner(stage)
                    with self.assertRaises(RuntimeError) as raised:
                        runner.run([], is_prefill)
                    self.assertIs(raised.exception, error)
                    self.assert_context_released(cache_refs)

    def test_nonzero_rank_clears_context_without_sampling(self):
        for failure_stage in (None, "run_model"):
            with self.subTest(failure_stage=failure_stage):
                runner, error, cache_refs = self.make_runner(failure_stage)
                runner.rank = 1
                if failure_stage is None:
                    self.assertIsNone(runner.run([], False))
                else:
                    with self.assertRaises(RuntimeError) as raised:
                        runner.run([], False)
                    self.assertIs(raised.exception, error)
                runner.prepare_sample.assert_not_called()
                runner.sampler.assert_not_called()
                self.assert_context_released(cache_refs)


if __name__ == "__main__":
    unittest.main()
