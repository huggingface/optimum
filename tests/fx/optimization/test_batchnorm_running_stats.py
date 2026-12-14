from copy import deepcopy

import pytest
import torch
from torch import nn

from optimum.fx.optimization import FuseBatchNorm1dInLinear, FuseBatchNorm2dInConv2d


@pytest.mark.parametrize("layout", ["conv_bn", "linear_bn", "bn_linear"])
@pytest.mark.parametrize("training,track_running_stats", [(True, True), (False, False), (False, True)])
def test_fusion_requires_fixed_batchnorm_statistics(layout, training, track_running_stats):
    if layout == "conv_bn":
        bn = nn.BatchNorm2d(2, track_running_stats=track_running_stats)
        model = nn.Sequential(nn.Conv2d(2, 2, kernel_size=1, bias=False), bn)
        transform = FuseBatchNorm2dInConv2d()
        inputs = torch.arange(16, dtype=torch.float32).reshape(2, 2, 2, 2)
    else:
        bn = nn.BatchNorm1d(2, track_running_stats=track_running_stats)
        linear = nn.Linear(2, 2, bias=False)
        model = nn.Sequential(linear, bn) if layout == "linear_bn" else nn.Sequential(bn, linear)
        transform = FuseBatchNorm1dInLinear()
        inputs = torch.arange(8, dtype=torch.float32).reshape(4, 2)

    if track_running_stats:
        bn.running_mean.copy_(torch.tensor([2.0, -3.0]))
        bn.running_var.copy_(torch.tensor([4.0, 9.0]))
    model.eval()
    bn.train(training)
    transformed = transform(torch.fx.symbolic_trace(deepcopy(model)))

    torch.testing.assert_close(transformed(inputs), model(inputs))
    assert any(isinstance(module, type(bn)) for module in transformed.modules()) == (
        training or not track_running_stats
    )
