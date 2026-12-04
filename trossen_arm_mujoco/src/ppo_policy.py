"""Asymmetric actor-critic policy for SB3 PPO (docs/stage2_plan.md).

The observation is a Dict with ``actor`` (deployable signals) and ``critic`` (adds privileged sim
state). The actor network reads only ``actor``, the value network only ``critic``. The actor's
output layer starts at zero, so a residual combination begins exactly at its base controller.
"""

from __future__ import annotations

import torch as th
from gymnasium import spaces
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class KeySelect(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict, key: str):
        super().__init__(observation_space, int(observation_space[key].shape[0]))
        self.key = key

    def forward(self, obs):
        return obs[self.key]


def mlp(n_in, sizes):
    layers = []
    for n in sizes:
        layers += [nn.Linear(n_in, n), nn.Tanh()]
        n_in = n
    return nn.Sequential(*layers)


class AsymMlp(nn.Module):
    def __init__(self, dim_pi, dim_vf, pi, vf):
        super().__init__()
        self.policy_net, self.value_net = mlp(dim_pi, pi), mlp(dim_vf, vf)
        self.latent_dim_pi, self.latent_dim_vf = pi[-1], vf[-1]

    def forward(self, features):
        return self.forward_actor(features[0]), self.forward_critic(features[1])

    def forward_actor(self, features):
        return self.policy_net(features)

    def forward_critic(self, features):
        return self.value_net(features)


class AsymPolicy(MultiInputActorCriticPolicy):
    """net_arch = dict(pi=[...], vf=[...]); share_features_extractor is forced off."""

    def __init__(self, *args, **kwargs):
        self._keys = iter(["actor", "critic"])
        kwargs["share_features_extractor"] = False
        kwargs.setdefault("net_arch", dict(pi=[128, 128], vf=[256, 256]))
        super().__init__(*args, **kwargs)
        with th.no_grad():
            self.action_net.weight.zero_()
            self.action_net.bias.zero_()

    def make_features_extractor(self):
        return KeySelect(self.observation_space, next(self._keys))

    def _build_mlp_extractor(self):
        self.mlp_extractor = AsymMlp(self.pi_features_extractor.features_dim, self.vf_features_extractor.features_dim,
                                     self.net_arch["pi"], self.net_arch["vf"])
