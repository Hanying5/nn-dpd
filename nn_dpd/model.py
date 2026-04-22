from __future__ import annotations

import torch
from torch import nn


class HyperNetwork(nn.Module):
    def __init__(
        self,
        condition_dim: int = 3,
        hidden_dims: tuple[int, int] = (36, 28),
        basis_dim: int = 12,
        hidden_layer_dims: tuple[int, int, int] = (36, 18, 12),
        conditioning_mode: str = "output",
    ):
        super().__init__()
        self.basis_dim = basis_dim
        self.hidden_layer_dims = hidden_layer_dims
        self.conditioning_mode = conditioning_mode
        output_dim = basis_dim * 2 + 2
        if conditioning_mode == "full":
            output_dim += 2 * sum(hidden_layer_dims)
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], self.output_dim),
        )

    def forward(
        self, condition: torch.Tensor
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
        generated = self.net(condition)
        offset = 0
        modulation: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.conditioning_mode == "full":
            for hidden_dim in self.hidden_layer_dims:
                gamma = generated[:, offset : offset + hidden_dim]
                offset += hidden_dim
                beta = generated[:, offset : offset + hidden_dim]
                offset += hidden_dim
                modulation.append((gamma, beta))
        weights = generated[:, offset : offset + self.basis_dim * 2].reshape(-1, 2, self.basis_dim)
        offset += self.basis_dim * 2
        bias = generated[:, offset : offset + 2]
        return modulation, weights, bias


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
    def __init__(self, memory_depth: int = 8, hidden_dims: tuple[int, int, int] = (36, 18, 12), input_dim: int | None = None):
        super().__init__()
        self.memory_depth = memory_depth
        self.input_dim = input_dim or 2 * (memory_depth + 1)
        self.joint_network = JointDPDNetwork(input_dim=self.input_dim, hidden_dims=hidden_dims)
        self.output = nn.Linear(hidden_dims[-1], 2)

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        basis = self.joint_network.forward_hidden(inputs)
        return self.output(basis) + inputs[:, :2]


class HGR2TDNN(nn.Module):
    def __init__(self, memory_depth: int = 8, condition_dim: int = 3, hidden_dims: tuple[int, int, int] = (36, 18, 12), input_dim: int | None = None):
        super().__init__()
        self.memory_depth = memory_depth
        self.condition_dim = condition_dim
        self.input_dim = input_dim or 2 * (memory_depth + 1)
        self.joint_network = JointDPDNetwork(input_dim=self.input_dim + condition_dim, hidden_dims=hidden_dims)
        self.output = nn.Linear(hidden_dims[-1], 2)

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        if conditions is None:
            raise ValueError("HGR2TDNN requires state conditions as input")
        fused_inputs = torch.cat([inputs, conditions], dim=1)
        basis = self.joint_network.forward_hidden(fused_inputs)
        return self.output(basis) + inputs[:, :2]


class SVDEN(nn.Module):
    def __init__(self, memory_depth: int = 8, hidden_dims: tuple[int, int, int] = (36, 18, 12), input_dim: int | None = None):
        super().__init__()
        self.memory_depth = memory_depth
        self.input_dim = input_dim or 2 * (memory_depth + 1)
        self.joint_network = JointDPDNetwork(input_dim=self.input_dim, hidden_dims=hidden_dims)
        self.shortcut_1 = nn.Linear(2, hidden_dims[0], bias=False)
        self.shortcut_2 = nn.Linear(2, hidden_dims[1], bias=False)
        self.shortcut_3 = nn.Linear(2, hidden_dims[2], bias=False)
        self.shortcut_out = nn.Linear(2, 2, bias=False)
        self.output = nn.Linear(hidden_dims[2], 2)

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        current_input = inputs[:, :2]
        x = self.joint_network.activation(self.joint_network.hidden_layers[0](inputs) + self.shortcut_1(current_input))
        x = self.joint_network.activation(self.joint_network.hidden_layers[1](x) + self.shortcut_2(current_input))
        x = self.joint_network.activation(self.joint_network.hidden_layers[2](x) + self.shortcut_3(current_input))
        return self.output(x) + self.shortcut_out(current_input)


class HNR2TDNN(nn.Module):
    def __init__(
        self,
        memory_depth: int = 8,
        joint_hidden_dims: tuple[int, int, int] = (36, 18, 12),
        hyper_hidden_dims: tuple[int, int] = (36, 28),
        input_dim: int | None = None,
        condition_dim: int = 3,
        conditioning_mode: str = "output",
        use_shortcuts: bool = False,
    ):
        super().__init__()
        self.memory_depth = memory_depth
        self.input_dim = input_dim or 2 * (memory_depth + 1)
        self.condition_dim = condition_dim
        self.conditioning_mode = conditioning_mode
        self.use_shortcuts = use_shortcuts
        self.joint_hidden_dims = joint_hidden_dims
        self.joint_network = JointDPDNetwork(
            input_dim=self.input_dim,
            hidden_dims=joint_hidden_dims,
        )
        if use_shortcuts:
            self.shortcut_1 = nn.Linear(2, joint_hidden_dims[0], bias=False)
            self.shortcut_2 = nn.Linear(2, joint_hidden_dims[1], bias=False)
            self.shortcut_3 = nn.Linear(2, joint_hidden_dims[2], bias=False)
            self.shortcut_out = nn.Linear(2, 2, bias=False)
        self.hypernetwork = HyperNetwork(
            condition_dim=condition_dim,
            hidden_dims=hyper_hidden_dims,
            basis_dim=joint_hidden_dims[-1],
            hidden_layer_dims=joint_hidden_dims,
            conditioning_mode=conditioning_mode,
        )

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        modulation, output_weights, output_bias = self.hypernetwork(conditions)
        current_input = inputs[:, :2]
        basis = inputs
        shortcut_layers = []
        if self.use_shortcuts:
            shortcut_layers = [self.shortcut_1, self.shortcut_2, self.shortcut_3]
        for index, layer in enumerate(self.joint_network.hidden_layers):
            hidden = layer(basis)
            if self.use_shortcuts:
                hidden = hidden + shortcut_layers[index](current_input)
            basis = self.joint_network.activation(hidden)
            if self.conditioning_mode == "full":
                gamma, beta = modulation[index]
                basis = basis * (1.0 + gamma) + beta
        dynamic_output = torch.bmm(output_weights, basis.unsqueeze(-1)).squeeze(-1)
        residual = self.shortcut_out(current_input) if self.use_shortcuts else current_input
        return dynamic_output + output_bias + residual


def create_model(
    model_name: str,
    memory_depth: int = 8,
    joint_hidden_dims: tuple[int, int, int] = (36, 18, 12),
    hyper_hidden_dims: tuple[int, int] = (36, 28),
    input_dim: int | None = None,
    condition_dim: int = 3,
    hn_conditioning_mode: str = "output",
    hn_use_shortcuts: bool = False,
) -> nn.Module:
    name = model_name.upper()
    if name == "HNR2TDNN":
        return HNR2TDNN(
            memory_depth=memory_depth,
            joint_hidden_dims=joint_hidden_dims,
            hyper_hidden_dims=hyper_hidden_dims,
            input_dim=input_dim,
            condition_dim=condition_dim,
            conditioning_mode=hn_conditioning_mode,
            use_shortcuts=hn_use_shortcuts,
        )
    if name == "HG-R2TDNN" or name == "HGR2TDNN":
        return HGR2TDNN(memory_depth=memory_depth, hidden_dims=joint_hidden_dims, input_dim=input_dim, condition_dim=condition_dim)
    if name == "R2TDNN":
        return R2TDNN(memory_depth=memory_depth, hidden_dims=joint_hidden_dims, input_dim=input_dim)
    if name == "SVDEN":
        return SVDEN(memory_depth=memory_depth, hidden_dims=joint_hidden_dims, input_dim=input_dim)
    raise ValueError(f"Unsupported model: {model_name}")
