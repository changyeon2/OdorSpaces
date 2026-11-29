# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn


class RNNStateEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1):
        super().__init__()
        self._num_recurrent_layers = num_layers

        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )

        self.layer_init()

    def layer_init(self):
        for name, param in self.rnn.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)

    @property
    def num_recurrent_layers(self):
        return self._num_recurrent_layers

    def single_forward(self, x, hidden_states, masks):
        x, hidden_states = self.rnn(
            x.unsqueeze(0),
            masks.unsqueeze(0) * hidden_states,
        )
        x = x.squeeze(0)
        return x, hidden_states

    def seq_forward(self, x, hidden_states, masks):
        n = hidden_states.size(1)
        t = int(x.size(0) / n)

        x = x.view(t, n, x.size(1))
        masks = masks.view(t, n)

        has_zeros = (masks[1:] == 0.0).any(dim=-1).nonzero().squeeze().cpu()

        if has_zeros.dim() == 0:
            has_zeros = [has_zeros.item() + 1]
        else:
            has_zeros = (has_zeros + 1).numpy().tolist()

        has_zeros = [0] + has_zeros + [t]

        outputs = []
        for i in range(len(has_zeros) - 1):
            start_idx = has_zeros[i]
            end_idx = has_zeros[i + 1]

            rnn_scores, hidden_states = self.rnn(
                x[start_idx:end_idx],
                masks[start_idx].view(1, -1, 1) * hidden_states,
            )
            outputs.append(rnn_scores)

        x = torch.cat(outputs, dim=0)
        x = x.view(t * n, -1)
        return x, hidden_states

    def forward(self, x, hidden_states, masks):
        if x.size(0) == hidden_states.size(1):
            return self.single_forward(x, hidden_states, masks)
        else:
            return self.seq_forward(x, hidden_states, masks)
