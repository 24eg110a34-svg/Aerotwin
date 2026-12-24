"""Baseline PyTorch PINN network: (x, y, z, t) -> T_hat."""

from __future__ import annotations

import torch
from torch import nn

from src.pinn.physics import HeatPDEConfig

_ACTIVATIONS = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
}


class TemperatureMLP(nn.Module):
    """Fully connected network for the blade temperature field.

    Inputs are physical coordinates (x, y, z) in meters and time t in seconds.
    The network normalizes inputs to [-1, 1] and returns T_hat in Kelvin.
    Defaults center the output on the initial temperature T_initial.
    Input scalers (center, half_range) and output scalers (t_ref, t_scale) are
    registered buffers, so they are saved in and restored from checkpoints.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        activation: str = "tanh",
        config: HeatPDEConfig | None = None,
    ):
        super().__init__()
        config = config or HeatPDEConfig()
        if activation.lower() not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}'. Use tanh or silu.")
        act_cls = _ACTIVATIONS[activation.lower()]

        bounds = config.bounds_si()
        keys = ("x", "y", "z", "t")
        center = [0.5 * (bounds[k][0] + bounds[k][1]) for k in keys]
        half_range = [0.5 * (bounds[k][1] - bounds[k][0]) for k in keys]
        self.register_buffer("center", torch.tensor(center, dtype=torch.float32))
        self.register_buffer("half_range", torch.tensor(half_range, dtype=torch.float32))

        temp_scale = max(config.t_gas - config.t_initial, 1.0)
        self.register_buffer("t_ref", torch.tensor(float(config.t_initial)))
        self.register_buffer("t_scale", torch.tensor(float(temp_scale)))

        layers = []
        in_features = 4
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(act_cls())
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        linears = [m for m in self.network.modules() if isinstance(m, nn.Linear)]
        for module in linears:
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)
        # Start the output near T_initial for a stable untrained forward pass.
        nn.init.normal_(linears[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(linears[-1].bias)

    def forward(self, x, y, z, t):
        """Map tensors x, y, z [m] and t [s] with shape [N, 1] to T_hat [K]."""
        coords = torch.cat([x, y, z, t], dim=-1)
        coords_norm = (coords - self.center) / (self.half_range + 1e-12)
        raw = self.network(coords_norm)
        return self.t_ref + self.t_scale * raw

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = TemperatureMLP(hidden_dim=64, num_hidden_layers=4, activation="tanh")
    config = HeatPDEConfig()
    bounds = config.bounds_si()
    n = 4
    x = torch.rand(n, 1) * (bounds["x"][1] - bounds["x"][0]) + bounds["x"][0]
    y = torch.rand(n, 1) * (bounds["y"][1] - bounds["y"][0]) + bounds["y"][0]
    z = torch.rand(n, 1) * (bounds["z"][1] - bounds["z"][0]) + bounds["z"][0]
    t = torch.rand(n, 1) * config.t_final
    temp = model(x, y, z, t)
    print("params:", model.count_parameters())
    print("output shape:", tuple(temp.shape))
    print("T_hat sample [K]:", [round(v, 3) for v in temp.detach().flatten().tolist()])
