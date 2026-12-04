from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

import torch
import torch.distributed as dist

from nanovllm.engine.model_runner import ModelRunner


class ModelRunnerInitTests(TestCase):
    def setUp(self):
        self.default_dtype = torch.get_default_dtype()
        self.default_device = torch.get_default_device()
        self.addCleanup(self.restore_torch_defaults)
        rendezvous = TemporaryDirectory()
        self.addCleanup(rendezvous.cleanup)
        self.rendezvous = rendezvous.name
        self.addCleanup(self.destroy_process_group)
        self.real_init_process_group = dist.init_process_group
        self.config = SimpleNamespace(
            hf_config=SimpleNamespace(dtype=torch.bfloat16),
            kvcache_block_size=256,
            enforce_eager=True,
            tensor_parallel_size=1,
            model="unused",
        )

    def restore_torch_defaults(self):
        torch.set_default_device(self.default_device)
        torch.set_default_dtype(self.default_dtype)

    def init_gloo(self, _backend, _init_method, *, world_size, rank):
        self.real_init_process_group(
            "gloo", init_method=f"file://{self.rendezvous}/{uuid4().hex}", world_size=world_size, rank=rank
        )

    def destroy_process_group(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def test_model_failure_releases_process_group_for_retry(self):
        failure = RuntimeError("model construction failed")
        with (
            patch.object(dist, "init_process_group", side_effect=self.init_gloo),
            patch.object(torch.cuda, "set_device"),
            patch.object(torch.cuda, "synchronize"),
            patch("nanovllm.engine.model_runner.Qwen3ForCausalLM", side_effect=[failure, object()]),
            patch("nanovllm.engine.model_runner.load_model"),
            patch.object(ModelRunner, "warmup_model"),
            patch.object(ModelRunner, "allocate_kv_cache"),
        ):
            with self.assertRaises(RuntimeError) as exc:
                ModelRunner(self.config, 0, [])
            self.assertIs(exc.exception, failure)
            self.assertFalse(dist.is_initialized())

            self.restore_torch_defaults()
            runner = ModelRunner(self.config, 0, [])
            self.assertTrue(dist.is_initialized())
            runner.exit()
            self.assertFalse(dist.is_initialized())

    def test_runner_preserves_process_group_when_init_rejects_existing_group(self):
        self.init_gloo("gloo", None, world_size=1, rank=0)
        group = dist.group.WORLD
        with self.assertRaisesRegex(ValueError, "initialize the default process group twice"):
            ModelRunner(self.config, 0, [])
        self.assertIs(dist.group.WORLD, group)
