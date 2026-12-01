# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from optimum.gptq.data import get_c4, get_c4_new, get_wikitext2


@pytest.mark.parametrize("loader", [get_c4, get_c4_new, get_wikitext2])
@pytest.mark.parametrize("text", ["a b c d", "a b c d e"])
def test_calibration_sampler_includes_last_window(loader, text, monkeypatch):
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    dataset = pytest.importorskip("datasets").Dataset.from_dict({"text": [text]})
    monkeypatch.setattr("optimum.gptq.data.load_dataset", lambda *args, **kwargs: dataset)

    # This seed selects the final window when the document has one extra token.
    monkeypatch.setattr("optimum.gptq.data.random.randint", random.Random(0).randint)
    expected = tokenizer(text, return_tensors="pt").input_ids[:, -4:]

    samples = loader(tokenizer, seqlen=4, nsamples=1)

    assert len(samples) == 1
    torch.testing.assert_close(samples[0]["input_ids"], expected)
    torch.testing.assert_close(samples[0]["attention_mask"], torch.ones_like(expected))
