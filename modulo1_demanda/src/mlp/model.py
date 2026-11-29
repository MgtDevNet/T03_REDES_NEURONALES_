"""MLP global con embedding de ruta y salida directa de cuantiles."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class MLPRezagos(nn.Module):
    """Red densa para una ventana histórica y un horizonte de cuantiles.

    La salida se organiza como ``[lote, cuantiles, horizonte]``. El primer
    cuantil es libre y los restantes se construyen mediante incrementos
    positivos (softplus), de modo que el orden se conserva por construcción.
    """

    def __init__(
        self,
        window_size: int,
        n_history: int,
        n_static: int,
        n_routes: int,
        horizon: int,
        quantiles: Sequence[float],
        hidden_units: Sequence[int],
        dropout: float,
    ) -> None:
        super().__init__()

        if min(window_size, n_history, n_routes, horizon) <= 0:
            raise ValueError("Las dimensiones temporales y el número de rutas deben ser positivos.")
        if n_static < 0:
            raise ValueError("n_static no puede ser negativo.")
        if not quantiles:
            raise ValueError("Se debe especificar al menos un cuantil.")
        if any(not 0.0 < float(q) < 1.0 for q in quantiles):
            raise ValueError("Cada cuantil debe estar estrictamente entre 0 y 1.")
        if list(quantiles) != sorted(quantiles) or len(set(quantiles)) != len(quantiles):
            raise ValueError("Los cuantiles deben estar ordenados y no repetirse.")
        if not hidden_units or any(int(width) <= 0 for width in hidden_units):
            raise ValueError("hidden_units debe contener anchos positivos.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout debe estar en el intervalo [0, 1).")

        self.route_embedding = nn.Embedding(n_routes, 16)
        input_size = window_size * n_history + n_static + 16

        layers: list[nn.Module] = []
        previous_width = input_size
        for width in hidden_units:
            width = int(width)
            layers.extend(
                [
                    nn.Linear(previous_width, width),
                    nn.ReLU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            previous_width = width

        # Se mantienen los nombres de módulos originales (route_embedding,
        # body y head) para que los checkpoints existentes sigan cargando.
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(previous_width, horizon * len(quantiles))
        self.horizon = int(horizon)
        self.n_quantiles = len(quantiles)

    def forward(
        self,
        x_hist: torch.Tensor,
        x_static: torch.Tensor,
        route_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Calcula cuantiles ordenados para cada día futuro."""
        historical = x_hist.flatten(start_dim=1)
        route_vector = self.route_embedding(route_idx)
        features = torch.cat([historical, x_static, route_vector], dim=1)

        raw = self.head(self.body(features)).view(
            -1, self.n_quantiles, self.horizon
        )
        first_quantile = raw[:, 0:1, :]
        if self.n_quantiles == 1:
            return first_quantile

        positive_increments = torch.nn.functional.softplus(raw[:, 1:, :])
        remaining_quantiles = first_quantile + torch.cumsum(
            positive_increments, dim=1
        )
        return torch.cat([first_quantile, remaining_quantiles], dim=1)
