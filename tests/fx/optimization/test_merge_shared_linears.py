# coding=utf-8
# Copyright 2022 The HuggingFace Team. All rights reserved.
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
import pytest
import torch
from torch import nn

from optimum.fx.optimization import MergeLinears


@pytest.mark.parametrize("reuse", ["same_input", "other_input", "weight"])
def test_merge_linears_keeps_shared_projection(reuse):
    class Projections(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ModuleDict({name: nn.Linear(4, 3) for name in ("q", "k", "v")})

        def forward(self, x):
            q, k, v = self.proj.q(x), self.proj.k(x), self.proj.v(x)
            if reuse == "weight":
                return q, k, v, x @ self.proj.q.weight.T
            return q, k, v, self.proj.q(x if reuse == "same_input" else x + 1)

    model = Projections().eval()
    traced = torch.fx.symbolic_trace(model)
    x = torch.randn(2, 5, 4)
    expected = model(x)
    transform = MergeLinears()
    transformed = transform(traced)

    # The independent key and value projections can still be merged.
    assert transformed.proj.q is model.proj.q
    assert len(transform.get_transformed_nodes(transformed)) == 1
    torch.testing.assert_close(transformed(x), expected)

    restored = transform(transformed, reverse=True)
    torch.testing.assert_close(restored(x), expected)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


def test_merge_linears_leaves_single_candidate_after_excluding_aliases():
    class Projections(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ModuleDict({name: nn.Linear(4, 3) for name in ("q", "k")})

        def forward(self, x):
            return self.proj.q(x), self.proj.k(x), self.proj.q(x + 1)

    traced = torch.fx.symbolic_trace(Projections())
    # symbolic_trace normally canonicalizes all calls to a shared module to the same target.
    traced.proj.alias = traced.proj.q
    calls = [node for node in traced.graph.nodes if node.target == "proj.q"]
    calls[-1].target = "proj.alias"
    traced.recompile()
    x = torch.randn(2, 4)
    expected = traced(x)
    transform = MergeLinears()
    transformed = transform(traced)

    assert not transform.get_transformed_nodes(transformed)
    assert transformed.proj.q is transformed.proj.alias
    torch.testing.assert_close(transformed(x), expected)
