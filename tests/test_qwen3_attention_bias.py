import sys
import tempfile
import unittest
from types import ModuleType
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM as HFQwen3ForCausalLM

flash_attn = ModuleType("flash_attn")
flash_attn.flash_attn_varlen_func = None
flash_attn.flash_attn_with_kvcache = None
with patch.dict(sys.modules, {"flash_attn": flash_attn}):
    from nanovllm.models.qwen3 import Qwen3ForCausalLM
    from nanovllm.utils.loader import load_model


class Qwen3AttentionBiasTest(unittest.TestCase):

    def test_load_hugging_face_checkpoint(self):
        for attention_bias in (False, True):
            with self.subTest(attention_bias=attention_bias):
                config = Qwen3Config(
                    vocab_size=16,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    max_position_embeddings=16,
                    attention_bias=attention_bias,
                    sliding_window=None,
                )
                reference = HFQwen3ForCausalLM(config)
                expected = reference.model.layers[0].self_attn
                if attention_bias:
                    with torch.no_grad():
                        for i, proj in enumerate((expected.q_proj, expected.k_proj, expected.v_proj, expected.o_proj), 1):
                            proj.bias.fill_(i)
                with (
                    tempfile.TemporaryDirectory() as path,
                    patch("torch.distributed.get_rank", return_value=0),
                    patch("torch.distributed.get_world_size", return_value=1),
                ):
                    reference.save_pretrained(path)
                    model = Qwen3ForCausalLM(config)
                    load_model(model, path)

                attention = model.model.layers[0].self_attn
                torch.testing.assert_close(attention.q_norm.weight, expected.q_norm.weight)
                torch.testing.assert_close(attention.k_norm.weight, expected.k_norm.weight)
                if attention_bias:
                    torch.testing.assert_close(
                        attention.qkv_proj.bias,
                        torch.cat((expected.q_proj.bias, expected.k_proj.bias, expected.v_proj.bias)),
                    )
                    torch.testing.assert_close(attention.o_proj.bias, expected.o_proj.bias)
                else:
                    self.assertIsNone(attention.qkv_proj.bias)
                    self.assertIsNone(attention.o_proj.bias)
