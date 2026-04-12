"""Policy architectures for signature-based control."""

__all__ = [
    "TradingPolicy", "LinearPolicy", "DNNPolicy", "DNNStrategy", "LSTMPolicy",
]

import torch
import torch.nn as nn


class TradingPolicy(nn.Module):
    """Base class for all trainable trading policies.

    Subclasses must set ``is_recurrent`` and, if recurrent, override
    :meth:`reset` to initialise hidden state before a rollout.
    """

    is_recurrent: bool = False

    def reset(self, batch_size: int, device=None):
        """Reset internal state (e.g. LSTM hidden).  No-op for feedforward."""
        pass


class LinearPolicy(TradingPolicy):
    """Linear policy: v = w^T features + b."""

    is_recurrent = False

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features).squeeze(-1)


class DNNPolicy(TradingPolicy):
    """Two-layer ReLU network: Linear(in, h) -> ReLU -> Linear(h, 1).

    Architecture matches Chapter 7 Section 7.5: one hidden layer, h=64.
    """

    is_recurrent = False

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden, dtype=torch.float64),
            nn.ReLU(),
            nn.Linear(hidden, 1, dtype=torch.float64),
        )
        nn.init.xavier_uniform_(self.net[0].weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(self.net[0].bias)
        nn.init.xavier_normal_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class LSTMPolicy(TradingPolicy):
    """LSTM policy on raw spread observations.

    Input at step k: (z_k, t_k) — shape (batch, 2).
    The LSTM processes sequentially; its hidden state carries history.
    The time coordinate t_k = k*dt matches the signature policy's time
    augmentation of the path (t, Z_t). Neither policy sees inventory Q
    directly — both must learn inventory management implicitly through
    the objective gradient. Output: v_k scalar trading rate.

    This gives the LSTM *strictly more* information than the signature
    policy (raw observations vs lossy mathematical compression) and
    more parameters (7.9x), making it a generous benchmark.
    """

    is_recurrent = True

    def __init__(self, input_dim: int = 2, hidden_dim: int = 64, num_layers: int = 1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, dtype=torch.float64,
        )
        self.head = nn.Linear(hidden_dim, 1, dtype=torch.float64)

        # Init head with small weights (policy starts near zero trading)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self._h = None  # (num_layers, batch, hidden_dim)
        self._c = None

    def reset(self, batch_size: int, device=None):
        """Zero-initialise LSTM hidden state for a new rollout."""
        if device is None:
            device = next(self.parameters()).device
        self._h = torch.zeros(
            self.num_layers, batch_size, self.hidden_dim,
            dtype=torch.float64, device=device,
        )
        self._c = torch.zeros(
            self.num_layers, batch_size, self.hidden_dim,
            dtype=torch.float64, device=device,
        )

    def forward(self, x_k: torch.Tensor) -> torch.Tensor:
        """Single-step forward pass.

        Args:
            x_k: (batch, input_dim) — observations at one timestep.

        Returns:
            (batch,) — scalar trading rate per path.
        """
        # x_k: (batch, input_dim) -> (batch, 1, input_dim) for LSTM
        out, (self._h, self._c) = self.lstm(
            x_k.unsqueeze(1), (self._h, self._c),
        )
        # out: (batch, 1, hidden_dim) -> squeeze seq dim -> linear -> squeeze output dim
        return self.head(out.squeeze(1)).squeeze(-1)


class DNNStrategy(nn.Module):
    """LEGACY — Phase 1 DNN (Bank et al.): [Linear->ReLU] x nn_hidden -> Linear.

    Only used by scripts/phase1_tracking.py (Chapter 5, already completed).
    Phase 2 uses DNNPolicy (1 hidden layer, h=64) instead.
    """

    def __init__(self, in_dim: int, nn_hidden: int = 2, nn_dropout: float = 0.0):
        super().__init__()
        a_dim = in_dim
        hidden = in_dim + 30
        layers: list[nn.Module] = [nn.Dropout(p=nn_dropout)]
        for _ in range(nn_hidden):
            lin = nn.Linear(a_dim, hidden, dtype=torch.float64)
            nn.init.xavier_uniform_(lin.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.zeros_(lin.bias)
            layers.extend([lin, nn.ReLU()])
            a_dim = hidden
        final = nn.Linear(a_dim, 1, dtype=torch.float64)
        nn.init.xavier_normal_(final.weight)
        nn.init.zeros_(final.bias)
        layers.extend([final, nn.Flatten(start_dim=0)])
        self.layers = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)
