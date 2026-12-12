import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file


# Load the CPU-only utility without importing the GPU inference stack.
loader_path = Path(__file__).resolve().parents[1] / "nanovllm/utils/loader.py"
load_model = run_path(str(loader_path))["load_model"]


class LoaderTest(unittest.TestCase):

    def test_brackets_in_model_directory(self):
        with TemporaryDirectory() as root:
            model_dir = Path(root) / "model[1]"
            sibling = Path(root) / "model1"
            model_dir.mkdir()
            sibling.mkdir()
            save_file({"weight": torch.tensor([[2.0]])}, model_dir / "model.safetensors")
            save_file({"weight": torch.tensor([[7.0]])}, sibling / "model.safetensors")

            model = torch.nn.Linear(1, 1, bias=False)
            load_model(model, str(model_dir))
            self.assertEqual(model.weight.item(), 2.0)

    def test_loads_all_shards(self):
        with TemporaryDirectory() as root:
            save_file({"weight": torch.tensor([[3.0]])}, Path(root) / "a.safetensors")
            save_file({"bias": torch.tensor([1.0])}, Path(root) / "b.safetensors")

            model = torch.nn.Linear(1, 1)
            load_model(model, root)
            self.assertEqual(model.weight.item(), 3.0)
            self.assertEqual(model.bias.item(), 1.0)
