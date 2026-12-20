#  Copyright 2026 The HuggingFace Team. All rights reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import unittest
from collections import namedtuple
from types import SimpleNamespace

import torch
from torch import nn

from optimum.gptq.utils import get_device, get_preceding_modules, get_seqlen, nested_move_to


class _DummyConfig:
    def __init__(self, data):
        self._data = data

    def to_dict(self):
        return dict(self._data)


class _BufferOnlyModule(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.register_buffer("inv_freq", torch.zeros(4, device=device))


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(8, 4)
        self.model.rotary_emb = _BufferOnlyModule()
        self.model.layers = nn.ModuleList([nn.Linear(4, 4)])
        self.model.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 8)


class GPTQUtilsUnitTest(unittest.TestCase):
    def test_get_seqlen_skips_none_values(self):
        model_fallback_next = SimpleNamespace(
            config=_DummyConfig({"max_position_embeddings": None, "seq_length": 4096})
        )
        self.assertEqual(get_seqlen(model_fallback_next), 4096)

        model_all_none = SimpleNamespace(
            config=_DummyConfig({"max_position_embeddings": None, "seq_length": None, "n_positions": None})
        )
        self.assertEqual(get_seqlen(model_all_none), 2048)

        model_valid = SimpleNamespace(config=_DummyConfig({"max_position_embeddings": 1024}))
        self.assertEqual(get_seqlen(model_valid), 1024)

    def test_get_device_supports_buffer_only_module(self):
        meta = torch.device("meta")
        buf_mod = _BufferOnlyModule(device=meta)
        self.assertEqual(get_device(buf_mod), meta)

        param_mod = nn.Linear(4, 4, device=meta)
        self.assertEqual(get_device(param_mod), meta)

        self.assertEqual(get_device(torch.zeros(2, device=meta)), meta)

        with self.assertRaises(ValueError):
            get_device(nn.Identity())

    def test_nested_move_to_dicts_and_namedtuples(self):
        Pair = namedtuple("Pair", ["cos", "sin"])
        meta = torch.device("meta")

        nested = {
            "full_attention": torch.zeros(2, 2),
            "sliding_attention": [torch.ones(2, 2), (torch.zeros(1), "keep")],
            "position_embeddings": Pair(torch.zeros(2), torch.ones(2)),
            "scalar": 42,
        }
        moved = nested_move_to(nested, meta)

        self.assertIsInstance(moved, dict)
        self.assertEqual(moved["full_attention"].device, meta)
        self.assertIsInstance(moved["sliding_attention"], list)
        self.assertEqual(moved["sliding_attention"][0].device, meta)
        self.assertIsInstance(moved["sliding_attention"][1], tuple)
        self.assertEqual(moved["sliding_attention"][1][0].device, meta)
        self.assertEqual(moved["sliding_attention"][1][1], "keep")
        self.assertIsInstance(moved["position_embeddings"], Pair)
        self.assertEqual(moved["position_embeddings"].cos.device, meta)
        self.assertEqual(moved["position_embeddings"].sin.device, meta)
        self.assertEqual(moved["scalar"], 42)

    def test_get_preceding_modules_stops_on_match_and_excludes_empty_root(self):
        model = _TinyModel()
        preceding = get_preceding_modules(model, "model.layers")
        self.assertEqual(preceding, ["model.embed_tokens", "model.rotary_emb"])

        missing = get_preceding_modules(model, "nonexistent.block")
        self.assertNotIn("", missing)
