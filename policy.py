#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.utils import CategoricalNet
from models.mlp_encoder import MLPEncoder
from models.rnn_state_encoder import RNNStateEncoder
from models.visual_cnn import VisualCNN

POLICY_ARCHITECTURE_ODORSPACES = "odorspaces"
POLICY_ARCHITECTURE_DRT_RL = "drt_rl"
VALID_POLICY_ARCHITECTURES = (
    POLICY_ARCHITECTURE_ODORSPACES,
    POLICY_ARCHITECTURE_DRT_RL,
)


def normalize_policy_architecture(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(
            f"policy_architecture must be a string, got {type(value).__name__}"
        )

    normalized = value.strip().lower()
    if normalized not in VALID_POLICY_ARCHITECTURES:
        supported = ", ".join(VALID_POLICY_ARCHITECTURES)
        raise ValueError(
            f"Unsupported policy_architecture={value!r}. Expected one of: {supported}"
        )
    return normalized


class Policy(nn.Module):
    def __init__(self, net: nn.Module, dim_actions: int):
        super().__init__()
        self.net = net
        self.action_distribution = CategoricalNet(self.net.output_size, int(dim_actions))
        self.critic = CriticHead(self.net.output_size)

    @property
    def recurrent_memory_enabled(self) -> bool:
        return self.net.recurrent_memory_enabled

    def act(
        self,
        observations,
        rnn_hidden_states,
        prev_outs,
        prev_actions,
        masks,
        deterministic=False,
    ):
        actor_features, critic_features, rnn_hidden_states_new, prev_outs_new = self.net(
            observations, rnn_hidden_states, prev_outs, prev_actions, masks
        )
        distribution = self.action_distribution(actor_features)
        value = self.critic(critic_features)
        action = distribution.mode() if deterministic else distribution.sample()
        return value, action, distribution.log_probs(action), rnn_hidden_states_new, prev_outs_new

    def get_value(self, observations, rnn_hidden_states, prev_outs, prev_actions, masks):
        _, critic_features, _, _ = self.net(
            observations, rnn_hidden_states, prev_outs, prev_actions, masks
        )
        return self.critic(critic_features)

    def evaluate_actions(
        self, observations, rnn_hidden_states, prev_outs, prev_actions, masks, action
    ):
        actor_features, critic_features, rnn_hidden_states_new, prev_outs_new = self.net(
            observations, rnn_hidden_states, prev_outs, prev_actions, masks
        )
        distribution = self.action_distribution(actor_features)
        value = self.critic(critic_features)
        return (
            value,
            distribution.log_probs(action),
            distribution.entropy().mean(),
            rnn_hidden_states_new,
            prev_outs_new,
        )


class CriticHead(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.fc = nn.Linear(input_size, 1)
        nn.init.orthogonal_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class OdorSpacesPolicy(Policy):
    def __init__(
        self,
        cnn_observation_space,
        gas_info_observation_space,
        gps_queue_observation_space,
        action_space,
        policy_architecture: str = POLICY_ARCHITECTURE_ODORSPACES,
        use_recurrent_memory: bool = True,
        cnn_hidden_size: int = 128,
        rnn_hidden_size: int = 256,
    ):
        architecture = normalize_policy_architecture(policy_architecture)

        if not isinstance(use_recurrent_memory, bool):
            raise TypeError(
                f"use_recurrent_memory must be bool, got {type(use_recurrent_memory).__name__}"
            )

        # The net is built before the action/critic heads (weight-init RNG order).
        if architecture == POLICY_ARCHITECTURE_ODORSPACES:
            net = OdorSpacesNet(
                cnn_observation_space=cnn_observation_space,
                gas_info_observation_space=gas_info_observation_space,
                gps_queue_observation_space=gps_queue_observation_space,
                cnn_hidden_size=cnn_hidden_size,
                rnn_hidden_size=rnn_hidden_size,
                use_recurrent_memory=use_recurrent_memory,
            )
        else:
            if not use_recurrent_memory:
                raise ValueError(
                    f"policy_architecture={POLICY_ARCHITECTURE_DRT_RL!r} "
                    "requires use_recurrent_memory=True"
                )
            net = DRTRLNet(
                cnn_observation_space=cnn_observation_space,
                gas_info_observation_space=gas_info_observation_space,
                gps_queue_observation_space=gps_queue_observation_space,
                num_actions=action_space.n,
                cnn_hidden_size=cnn_hidden_size,
                rnn_hidden_size=rnn_hidden_size,
            )

        super().__init__(net, action_space.n)
        self.policy_architecture = architecture


def _build_observation_encoders(
    module: nn.Module,
    cnn_observation_space,
    gas_info_observation_space,
    gps_queue_observation_space,
    cnn_hidden_size: int,
) -> int:
    input_size = 0

    if cnn_observation_space is not None:
        module.visual_encoder = VisualCNN(cnn_observation_space, cnn_hidden_size)
        input_size += int(cnn_hidden_size)

    if gps_queue_observation_space is not None:
        gps_queue_dim = int(np.prod(gps_queue_observation_space.shape))
        module.gps_queue_encoder = MLPEncoder(gps_queue_dim)
        input_size += gps_queue_dim

    if gas_info_observation_space is not None:
        gas_info_dim = int(np.prod(gas_info_observation_space.shape))
        module.gas_info_encoder = MLPEncoder(gas_info_dim)
        input_size += gas_info_dim

    if input_size <= 0:
        raise ValueError("At least one observation encoder must be enabled.")
    return input_size


def _encoder_for(module: nn.Module, attr: str, sensor: str) -> nn.Module:
    if not hasattr(module, attr):
        raise KeyError(f"{sensor} is present, but its observation space was not configured.")
    return getattr(module, attr)


class OdorSpacesNet(nn.Module):
    def __init__(
        self,
        cnn_observation_space,
        gas_info_observation_space,
        gps_queue_observation_space,
        cnn_hidden_size: int,
        rnn_hidden_size: int,
        use_recurrent_memory: bool,
    ):
        super().__init__()

        self.rnn_hidden_size = int(rnn_hidden_size)
        self._use_recurrent_memory = use_recurrent_memory
        self.rnn_input_size = _build_observation_encoders(
            self,
            cnn_observation_space,
            gas_info_observation_space,
            gps_queue_observation_space,
            cnn_hidden_size,
        )

        self.pre_policy_norm = nn.LayerNorm(self.rnn_input_size)

        self.state_encoder = RNNStateEncoder(self.rnn_input_size, self.rnn_hidden_size)

        self.no_recurrent_encoder = nn.Sequential(
            nn.Linear(self.rnn_input_size, self.rnn_hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.rnn_hidden_size, self.rnn_hidden_size),
            nn.ReLU(inplace=True),
        )
        for layer in self.no_recurrent_encoder.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(layer.bias)

    @property
    def output_size(self) -> int:
        return self.rnn_hidden_size

    @property
    def recurrent_state_size(self) -> int:
        return self.rnn_hidden_size

    @property
    def prev_out_size(self) -> int:
        return self.rnn_hidden_size

    @property
    def num_recurrent_layers(self) -> int:
        return self.state_encoder.num_recurrent_layers

    @property
    def recurrent_memory_enabled(self) -> bool:
        return self._use_recurrent_memory

    def _encode_observation(self, observations) -> torch.Tensor:
        input_features = []
        if "gps_queue_info" in observations:
            encoder = _encoder_for(self, "gps_queue_encoder", "gps_queue_info")
            input_features.append(encoder(observations["gps_queue_info"]))
        if "gas_info" in observations:
            encoder = _encoder_for(self, "gas_info_encoder", "gas_info")
            input_features.append(encoder(observations["gas_info"].float()))
        if "visual_info" in observations:
            encoder = _encoder_for(self, "visual_encoder", "visual_info")
            input_features.append(encoder(observations["visual_info"]))

        if not input_features:
            raise RuntimeError("No supported policy observations were provided.")

        return self.pre_policy_norm(torch.cat(input_features, dim=1))

    def forward(self, observations, rnn_hidden_states, prev_outs, prev_actions, masks):
        if prev_outs.ndim != 2 or prev_outs.size(-1) != self.prev_out_size:
            raise ValueError(
                f"prev_outs must have shape [B, {self.prev_out_size}], got {tuple(prev_outs.shape)}"
            )

        x = self._encode_observation(observations)

        if self._use_recurrent_memory:
            out, rnn_hidden_states_new = self.state_encoder(x, rnn_hidden_states, masks)
        else:
            out = self.no_recurrent_encoder(x)
            rnn_hidden_states_new = rnn_hidden_states

        if not torch.isfinite(out).all():
            raise RuntimeError("NaN or Inf in recurrent policy output")

        return out, out, rnn_hidden_states_new, out


class DRTRLNet(nn.Module):
    def __init__(
        self,
        cnn_observation_space,
        gas_info_observation_space,
        gps_queue_observation_space,
        num_actions: int,
        cnn_hidden_size: int,
        rnn_hidden_size: int,
    ):
        super().__init__()

        if rnn_hidden_size <= 0:
            raise ValueError("rnn_hidden_size must be positive")
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")

        self.rnn_hidden_size = int(rnn_hidden_size)
        self.num_actions = int(num_actions)
        self.current_obs_input_size = _build_observation_encoders(
            self,
            cnn_observation_space,
            gas_info_observation_space,
            gps_queue_observation_space,
            cnn_hidden_size,
        )

        h = self.rnn_hidden_size

        self.current_obs_encoder = nn.Sequential(
            nn.LayerNorm(self.current_obs_input_size),
            nn.Linear(self.current_obs_input_size, h),
            nn.ReLU(inplace=True),
        )
        self.actor_current_branch = nn.Sequential(nn.Linear(h, h), nn.ReLU(inplace=True))
        self.critic_current_branch = nn.Sequential(nn.Linear(h, h), nn.ReLU(inplace=True))

        history_input_size = h + self.num_actions
        self.actor_history_pre = nn.Sequential(nn.Linear(history_input_size, h), nn.ReLU(inplace=True))
        self.critic_history_pre = nn.Sequential(nn.Linear(history_input_size, h), nn.ReLU(inplace=True))
        self.actor_history_lstm = nn.LSTMCell(h, h)
        self.critic_history_lstm = nn.LSTMCell(h, h)

        self.actor_fusion = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(inplace=True))
        self.critic_fusion = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(inplace=True))

        self._initialize_added_layers()

    def _initialize_added_layers(self) -> None:
        modules = (
            self.current_obs_encoder,
            self.actor_current_branch,
            self.critic_current_branch,
            self.actor_history_pre,
            self.critic_history_pre,
            self.actor_fusion,
            self.critic_fusion,
        )
        for module in modules:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2.0))
                    nn.init.zeros_(layer.bias)

        for lstm in (self.actor_history_lstm, self.critic_history_lstm):
            for name, parameter in lstm.named_parameters():
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(parameter)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(parameter)
                elif "bias" in name:
                    nn.init.zeros_(parameter)
                    n = parameter.numel()
                    parameter.data[n // 4 : n // 2].fill_(1.0)

    @property
    def output_size(self) -> int:
        return self.rnn_hidden_size

    @property
    def recurrent_state_size(self) -> int:
        return 4 * self.rnn_hidden_size

    @property
    def prev_out_size(self) -> int:
        return self.recurrent_state_size

    @property
    def num_recurrent_layers(self) -> int:
        return 1

    @property
    def recurrent_memory_enabled(self) -> bool:
        return True

    def _encode_current_observation(self, observations) -> torch.Tensor:
        input_features: List[torch.Tensor] = []
        if "gps_queue_info" in observations:
            encoder = _encoder_for(self, "gps_queue_encoder", "gps_queue_info")
            input_features.append(encoder(observations["gps_queue_info"].float()))
        if "gas_info" in observations:
            encoder = _encoder_for(self, "gas_info_encoder", "gas_info")
            input_features.append(encoder(observations["gas_info"].float()))
        if "visual_info" in observations:
            encoder = _encoder_for(self, "visual_encoder", "visual_info")
            input_features.append(encoder(observations["visual_info"]))

        if not input_features:
            raise RuntimeError("No supported policy observations were provided.")

        raw_current_obs = torch.cat(input_features, dim=1)
        if raw_current_obs.size(1) != self.current_obs_input_size:
            raise RuntimeError(
                f"Encoded observation width mismatch: expected "
                f"{self.current_obs_input_size}, got {raw_current_obs.size(1)}"
            )

        current_obs = self.current_obs_encoder(raw_current_obs)
        if not torch.isfinite(current_obs).all():
            raise RuntimeError("NaN or Inf in encoded current observation")
        return current_obs

    def _flatten_packed_state(self, packed_state: torch.Tensor) -> torch.Tensor:
        if packed_state.ndim != 3 or packed_state.size(0) != 1:
            raise ValueError(
                f"rnn_hidden_states must have shape [1,N,4H], got {tuple(packed_state.shape)}"
            )
        return packed_state[0]

    def _extract_prev_observation(
        self, prev_outs: torch.Tensor, total_steps: int, num_envs: int
    ) -> torch.Tensor:
        if prev_outs.ndim != 2 or prev_outs.size(-1) != self.prev_out_size:
            raise ValueError(
                f"prev_outs must have shape [B, {self.prev_out_size}], got {tuple(prev_outs.shape)}"
            )

        time_steps = total_steps // num_envs
        if prev_outs.size(0) == total_steps:
            return prev_outs[:, : self.rnn_hidden_size].view(
                time_steps, num_envs, self.rnn_hidden_size
            )

        raise ValueError(
            f"prev_outs batch mismatch: expected {total_steps} rows, got {prev_outs.size(0)}"
        )

    def _run_history_branches(
        self,
        current_obs: torch.Tensor,
        rnn_hidden_states: torch.Tensor,
        prev_outs: torch.Tensor,
        prev_actions: torch.Tensor,
        masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_state = self._flatten_packed_state(rnn_hidden_states)

        num_envs = flat_state.size(0)
        total_steps = current_obs.size(0)
        if total_steps % num_envs != 0:
            raise ValueError(
                f"Observation batch {total_steps} is not divisible by hidden-state batch {num_envs}"
            )
        time_steps = total_steps // num_envs

        current_seq = current_obs.view(time_steps, num_envs, self.rnn_hidden_size)
        cached_prev_seq = self._extract_prev_observation(prev_outs, total_steps, num_envs)

        action_ids = prev_actions.long().view(total_steps, -1)[:, 0]
        action_one_hot = F.one_hot(
            action_ids.clamp(min=0, max=self.num_actions - 1),
            num_classes=self.num_actions,
        ).to(dtype=current_obs.dtype)
        action_seq = action_one_hot.view(time_steps, num_envs, self.num_actions)

        mask_seq = masks.float().view(time_steps, num_envs, 1)

        actor_h, actor_c, critic_h, critic_c = torch.chunk(flat_state, 4, dim=-1)

        actor_outputs: List[torch.Tensor] = []
        critic_outputs: List[torch.Tensor] = []
        for t in range(time_steps):
            mask_t = mask_seq[t]

            actor_h = actor_h * mask_t
            actor_c = actor_c * mask_t
            critic_h = critic_h * mask_t
            critic_c = critic_c * mask_t

            previous_obs_t = cached_prev_seq[t] if t == 0 else current_seq[t - 1]
            previous_obs_t = previous_obs_t * mask_t
            previous_action_t = action_seq[t] * mask_t
            history_input_t = torch.cat([previous_obs_t, previous_action_t], dim=-1)

            actor_history_input = self.actor_history_pre(history_input_t)
            critic_history_input = self.critic_history_pre(history_input_t)

            actor_h, actor_c = self.actor_history_lstm(actor_history_input, (actor_h, actor_c))
            critic_h, critic_c = self.critic_history_lstm(critic_history_input, (critic_h, critic_c))

            actor_outputs.append(actor_h)
            critic_outputs.append(critic_h)

        actor_history = torch.cat(actor_outputs, dim=0)
        critic_history = torch.cat(critic_outputs, dim=0)

        packed_state_new = torch.cat([actor_h, actor_c, critic_h, critic_c], dim=-1).unsqueeze(0)

        return actor_history, critic_history, packed_state_new

    def forward(self, observations, rnn_hidden_states, prev_outs, prev_actions, masks):
        if rnn_hidden_states.size(-1) != self.recurrent_state_size:
            raise ValueError(
                f"Recurrent-state width mismatch: expected {self.recurrent_state_size}, "
                f"got {rnn_hidden_states.size(-1)}"
            )

        current_obs = self._encode_current_observation(observations)

        actor_history, critic_history, rnn_hidden_states_new = self._run_history_branches(
            current_obs, rnn_hidden_states, prev_outs, prev_actions, masks
        )

        actor_current = self.actor_current_branch(current_obs)
        critic_current = self.critic_current_branch(current_obs)

        actor_features = self.actor_fusion(torch.cat([actor_current, actor_history], dim=-1))
        critic_features = self.critic_fusion(torch.cat([critic_current, critic_history], dim=-1))

        if not torch.isfinite(actor_features).all():
            raise RuntimeError("NaN or Inf in actor features")
        if not torch.isfinite(critic_features).all():
            raise RuntimeError("NaN or Inf in critic features")

        prev_outs_new = current_obs.new_zeros(current_obs.size(0), self.prev_out_size)
        prev_outs_new[:, : self.rnn_hidden_size] = current_obs

        return actor_features, critic_features, rnn_hidden_states_new, prev_outs_new
