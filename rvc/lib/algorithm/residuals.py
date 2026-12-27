from itertools import chain
from typing import Tuple

import torch
from torch.nn.utils import remove_weight_norm
from torch.nn.utils.parametrizations import weight_norm

from rvc.lib.algorithm import vits_triton
from rvc.lib.algorithm.commons import get_padding


LRELU_SLOPE = 0.1


def create_conv1d_layer(channels: int, kernel_size: int, dilation: int):
    return weight_norm(
        torch.nn.Conv1d(
            channels,
            channels,
            kernel_size,
            1,
            dilation=dilation,
            padding=get_padding(kernel_size, dilation),
        )
    )


class ResBlock(torch.nn.Module):
    """HiFi-GAN residual block used by the NSF generator."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilations: Tuple[int, ...] = (1, 3, 5),
    ):
        super().__init__()
        self.convs1 = self._create_convs(channels, kernel_size, dilations)
        self.convs2 = self._create_convs(channels, kernel_size, (1,) * len(dilations))

    @staticmethod
    def _create_convs(channels: int, kernel_size: int, dilations: Tuple[int, ...]):
        return torch.nn.ModuleList(
            [create_conv1d_layer(channels, kernel_size, dilation) for dilation in dilations]
        )

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor = None,
        activated: torch.Tensor = None,
    ):
        """``activated`` is ``leaky_relu(x)`` when the caller already has it:
        the parallel blocks of a stage all start from the same one."""
        n = len(self.convs1)
        use_fused = x_mask is None and vits_triton.can_use_triton(x)
        for idx, (conv1, conv2) in enumerate(zip(self.convs1, self.convs2)):
            residual = x
            if activated is None:
                xt = torch.nn.functional.leaky_relu(x, LRELU_SLOPE)
            else:
                xt, activated = activated, None
            if x_mask is not None:
                xt = xt * x_mask
            xt = conv1(xt)
            xt = torch.nn.functional.leaky_relu(xt, LRELU_SLOPE, inplace=True)
            if x_mask is not None:
                xt = xt * x_mask
            out = conv2(xt)
            if use_fused and idx + 1 < n:
                x, activated = vits_triton.resblock_add_lrelu(residual, out, LRELU_SLOPE)
            else:
                x = out + residual
                if x_mask is not None:
                    x = x * x_mask
        return x

    def remove_weight_norm(self):
        for conv in chain(self.convs1, self.convs2):
            remove_weight_norm(conv)
