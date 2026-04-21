from __future__ import annotations

import torch
from torch import nn


class HyperNetwork(nn.Module):
    def __init__(self, condition_dim: int = 3, hidden_dims: tuple[int, int] = (36, 28), basis_dim: int = 12):
        super().__init__()
        self.basis_dim = basis_dim
        self.output_dim = basis_dim * 2 + 2
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], self.output_dim),
        )

    def forward(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        generated = self.net(condition)
        weights = generated[:, : self.basis_dim * 2].reshape(-1, 2, self.basis_dim)
        bias = generated[:, self.basis_dim * 2 :]
        return weights, bias


class JointDPDNetwork(nn.Module):
    def __init__(self, input_dim: int = 18, hidden_dims: tuple[int, int, int] = (36, 18, 12)):
        super().__init__()
        self.hidden_layers = nn.ModuleList(
            [
                nn.Linear(input_dim, hidden_dims[0]),
                nn.Linear(hidden_dims[0], hidden_dims[1]),
                nn.Linear(hidden_dims[1], hidden_dims[2]),
            ]
        )
        self.activation = nn.Tanh()

    def forward_hidden(self, inputs: torch.Tensor) -> torch.Tensor:
        output = inputs
        for layer in self.hidden_layers:
            output = self.activation(layer(output))
        return output


class R2TDNN(nn.Module):
    def __init__(self, memory_depth: int = 8):
        super().__init__()
        self.memory_depth = memory_depth
        self.joint_network = JointDPDNetwork(input_dim=2 * (memory_depth + 1))
        self.output = nn.Linear(12, 2)

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        basis = self.joint_network.forward_hidden(inputs)
        return self.output(basis) + inputs[:, :2]


class HGR2TDNN(nn.Module):
    def __init__(self, memory_depth: int = 8, condition_dim: int = 3):
        super().__init__()
        self.memory_depth = memory_depth
        self.condition_dim = condition_dim
        self.joint_network = JointDPDNetwork(input_dim=2 * (memory_depth + 1) + condition_dim)
        self.output = nn.Linear(12, 2)

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        if conditions is None:
            raise ValueError("HGR2TDNN requires state conditions as input")
        fused_inputs = torch.cat([inputs, conditions], dim=1)
        basis = self.joint_network.forward_hidden(fused_inputs)
        return self.output(basis) + inputs[:, :2]


class SVDEN(nn.Module):
    def __init__(self, memory_depth: int = 8):
        super().__init__()
        self.memory_depth = memory_depth
        self.joint_network = JointDPDNetwork(input_dim=2 * (memory_depth + 1))
        self.shortcut_1 = nn.Linear(2, 36, bias=False)
        self.shortcut_2 = nn.Linear(2, 18, bias=False)
        self.shortcut_3 = nn.Linear(2, 12, bias=False)
        self.shortcut_out = nn.Linear(2, 2, bias=False)
        self.output = nn.Linear(12, 2)

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        current_input = inputs[:, :2]
        x = self.joint_network.activation(self.joint_network.hidden_layers[0](inputs) + self.shortcut_1(current_input))
        x = self.joint_network.activation(self.joint_network.hidden_layers[1](x) + self.shortcut_2(current_input))
        x = self.joint_network.activation(self.joint_network.hidden_layers[2](x) + self.shortcut_3(current_input))
        return self.output(x) + self.shortcut_out(current_input)


class HNR2TDNN(nn.Module):
    def __init__(self, memory_depth: int = 8):
        super().__init__()
        self.memory_depth = memory_depth
        self.joint_network = JointDPDNetwork(input_dim=2 * (memory_depth + 1))
        self.hypernetwork = HyperNetwork(basis_dim=12)

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        basis = self.joint_network.forward_hidden(inputs)
        output_weights, output_bias = self.hypernetwork(conditions)
        dynamic_output = torch.bmm(output_weights, basis.unsqueeze(-1)).squeeze(-1)
        return dynamic_output + output_bias + inputs[:, :2]


def create_model(model_name: str, memory_depth: int = 8) -> nn.Module:
    name = model_name.upper()
    if name == "HNR2TDNN":
        return HNR2TDNN(memory_depth=memory_depth)
    if name == "HG-R2TDNN" or name == "HGR2TDNN":
        return HGR2TDNN(memory_depth=memory_depth)
    if name == "R2TDNN":
        return R2TDNN(memory_depth=memory_depth)
    if name == "SVDEN":
        return SVDEN(memory_depth=memory_depth)
    raise ValueError(f"Unsupported model: {model_name}")
