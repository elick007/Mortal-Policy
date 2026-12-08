# coding=utf-8
"""Mortal-Policy 1D ResNet + ChannelAttention + Policy & Value Heads for Two-Player Laizi Mahjong."""
from functools import partial
from typing import Tuple

import torch
from torch import Tensor, nn

from laizi.consts import ACTION_SPACE, NUM_TILES, obs_shape


def orthogonal_init(layer: nn.Linear, gain: float = 1.0) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 16, actv_builder=nn.ReLU, bias: bool = True):
        super().__init__()
        hidden = max(channels // ratio, 4)
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=bias),
            actv_builder(),
            nn.Linear(hidden, channels, bias=bias),
        )
        if bias:
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.constant_(mod.bias, 0.0)

    def forward(self, x: Tensor) -> Tensor:
        avg_out = self.shared_mlp(x.mean(-1))
        max_out = self.shared_mlp(x.amax(-1))
        weight = (avg_out + max_out).sigmoid()
        return weight.unsqueeze(-1) * x


class ResBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        norm_builder=nn.Identity,
        actv_builder=nn.ReLU,
        pre_actv: bool = True,
    ):
        super().__init__()
        self.pre_actv = pre_actv
        if pre_actv:
            self.res_unit = nn.Sequential(
                norm_builder(),
                actv_builder(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
                norm_builder(),
                actv_builder(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            )
        else:
            self.res_unit = nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
                norm_builder(),
                actv_builder(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
                norm_builder(),
            )
            self.actv = actv_builder()
        self.ca = ChannelAttention(channels, actv_builder=actv_builder, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.res_unit(x)
        out = self.ca(out)
        out = out + x
        if not self.pre_actv:
            out = self.actv(out)
        return out


class ResNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        conv_channels: int,
        num_blocks: int,
        *,
        norm_builder=nn.Identity,
        actv_builder=nn.ReLU,
        pre_actv: bool = True,
    ):
        super().__init__()
        blocks = [
            ResBlock(
                conv_channels,
                norm_builder=norm_builder,
                actv_builder=actv_builder,
                pre_actv=pre_actv,
            )
            for _ in range(num_blocks)
        ]

        layers = [nn.Conv1d(in_channels, conv_channels, kernel_size=3, padding=1, bias=False)]
        if pre_actv:
            layers += [*blocks, norm_builder(), actv_builder()]
        else:
            layers += [norm_builder(), actv_builder(), *blocks]
        layers += [
            nn.Conv1d(conv_channels, 32, kernel_size=3, padding=1),
            actv_builder(),
            nn.Flatten(),
            nn.Linear(32 * NUM_TILES, 1024),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Brain(nn.Module):
    def __init__(
        self,
        *,
        conv_channels: int = 256,
        num_blocks: int = 16,
        version: int = 4,
        Norm: str = "GN",
        in_channels: int = None,
    ):
        super().__init__()
        self.version = version
        if in_channels is None:
            in_channels = obs_shape(version)[0]
        self.in_channels = in_channels
        self.conv_channels = conv_channels
        self.num_blocks = num_blocks
        self.norm_type = Norm

        actv_builder = partial(nn.Mish, inplace=True)
        pre_actv = True
        if Norm == "GN":
            num_groups = min(32, conv_channels)
            while conv_channels % num_groups != 0 and num_groups > 1:
                num_groups //= 2
            norm_builder = partial(nn.GroupNorm, num_groups=num_groups, num_channels=conv_channels, eps=1e-3)
        else:
            norm_builder = partial(nn.BatchNorm1d, conv_channels, momentum=0.01, eps=1e-3)

        self.encoder = ResNet(
            in_channels=in_channels,
            conv_channels=conv_channels,
            num_blocks=num_blocks,
            norm_builder=norm_builder,
            actv_builder=actv_builder,
            pre_actv=pre_actv,
        )
        self.actv = actv_builder()

    def forward(self, obs: Tensor) -> Tensor:
        phi = self.encoder(obs)
        return self.actv(phi)


class CategoricalPolicy(nn.Module):
    def __init__(self, action_space: int = ACTION_SPACE):
        super().__init__()
        self.action_space = action_space
        self.fc1 = nn.Linear(1024, 256)
        self.fc2 = nn.Linear(256, action_space)
        orthogonal_init(self.fc1, gain=1.0)
        orthogonal_init(self.fc2, gain=0.01)

    def forward_logits(self, phi: Tensor, mask: Tensor) -> Tensor:
        h = torch.tanh(self.fc1(phi))
        logits = self.fc2(h)
        return logits.masked_fill(~mask, -torch.inf)

    def forward(self, phi: Tensor, mask: Tensor) -> Tensor:
        return torch.softmax(self.forward_logits(phi, mask), dim=-1)


class ValueHead(nn.Module):
    """State value predictor V(s) estimating expected net round score."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 256)
        self.actv = nn.Mish(inplace=True)
        self.fc2 = nn.Linear(256, 1)
        orthogonal_init(self.fc1, gain=1.0)
        orthogonal_init(self.fc2, gain=1.0)

    def forward(self, phi: Tensor) -> Tensor:
        return self.fc2(self.actv(self.fc1(phi))).squeeze(-1)


def build_models(cfg: dict, device: torch.device) -> Tuple[Brain, CategoricalPolicy, ValueHead]:
    version = cfg["control"].get("version", 4)
    resnet_cfg = cfg["resnet"]
    brain = Brain(
        version=version,
        conv_channels=resnet_cfg["conv_channels"],
        num_blocks=resnet_cfg["num_blocks"],
        Norm=resnet_cfg.get("norm", "GN"),
    ).to(device)
    policy_net = CategoricalPolicy().to(device)
    value_net = ValueHead().to(device)
    return brain, policy_net, value_net
