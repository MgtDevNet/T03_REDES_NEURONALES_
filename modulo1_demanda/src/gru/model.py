"""Arquitectura GRU Global Encoder-Decoder con covariables futuras y cuantiles ordenados."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class GRUGlobalCuantiles(nn.Module):
    """Modelo GRU global para pronóstico probabilístico multi-horizonte (30 días).

    Arquitectura:
    1. Embedding de ruta (`n_routes -> route_embed_dim`) concatenado con variables estáticas.
    2. **Encoder GRU**: procesa la secuencia histórica `[B, W, n_history + n_static + embed_dim]`
       y resume la dinámica reciente de la ruta en el estado oculto final `h_T`.
    3. **Decoder GRU**: inicializado con `h_T`, recorre el horizonte futuro `h = 1..H` recibiendo
       en cada paso las covariables deterministas de calendario conocidas (`x_fut[:, h, :]`),
       el contexto estático y el embedding de ruta.
    4. **Cabeza de cuantiles monótonos**: proyecta cada estado del decoder a `Q` cuantiles
       garantizando `p05 <= p10 <= p50 <= p75 <= p90 <= p95` mediante `softplus` + `cumsum`.
    """

    def __init__(
        self,
        n_history: int,
        n_future: int,
        n_static: int,
        n_routes: int,
        horizon: int,
        quantiles: Sequence[float],
        hidden_size: int = 128,
        num_layers: int = 2,
        route_embed_dim: int = 16,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        if min(n_history, n_future, n_routes, horizon, hidden_size, num_layers, route_embed_dim) <= 0:
            raise ValueError("Todas las dimensiones de la GRU deben ser enteros positivos.")
        if n_static < 0:
            raise ValueError("n_static no puede ser negativo.")
        if not quantiles or list(quantiles) != sorted(quantiles) or len(set(quantiles)) != len(quantiles):
            raise ValueError("Los cuantiles deben estar ordenados, ser únicos y no vacíos.")
        if any(not 0.0 < float(q) < 1.0 for q in quantiles):
            raise ValueError("Cada cuantil debe estar estrictamente entre 0 y 1.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout debe estar en [0, 1).")

        self.horizon = int(horizon)
        self.n_quantiles = len(quantiles)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)

        self.route_embedding = nn.Embedding(n_routes, route_embed_dim)
        gru_dropout = float(dropout) if num_layers > 1 else 0.0

        self.encoder = nn.GRU(
            input_size=n_history + n_static + route_embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.decoder = nn.GRU(
            input_size=n_future + n_static + route_embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(float(dropout))
        self.head = nn.Linear(hidden_size, self.n_quantiles)

    def forward(
        self,
        x_hist: torch.Tensor,
        x_fut: torch.Tensor,
        x_static: torch.Tensor,
        route_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Devuelve cuantiles ordenados con forma `[B, Q, H]`."""
        batch_size, hist_len, _ = x_hist.shape
        fut_len = x_fut.shape[1]

        route_vec = self.route_embedding(route_idx)  # [B, E]
        ctx = torch.cat([x_static, route_vec], dim=1)  # [B, S + E]

        ctx_hist = ctx.unsqueeze(1).expand(batch_size, hist_len, -1)
        enc_in = torch.cat([x_hist, ctx_hist], dim=-1)
        _, h_n = self.encoder(enc_in)  # h_n: [num_layers, B, hidden_size]

        ctx_fut = ctx.unsqueeze(1).expand(batch_size, fut_len, -1)
        dec_in = torch.cat([x_fut, ctx_fut], dim=-1)
        dec_out, _ = self.decoder(dec_in, h_n)  # [B, H, hidden_size]

        raw = self.head(self.dropout(self.norm(dec_out)))  # [B, H, Q]
        raw = raw.transpose(1, 2)  # [B, Q, H]

        first_q = raw[:, 0:1, :]
        if self.n_quantiles == 1:
            return first_q

        increments = torch.nn.functional.softplus(raw[:, 1:, :])
        rest_q = first_q + torch.cumsum(increments, dim=1)
        return torch.cat([first_q, rest_q], dim=1)

    def contar_parametros(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
