"""DeepAR global: LSTM autoregresiva con verosimilitud binomial negativa."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import NegativeBinomial


class DeepAR(nn.Module):
    """Modelo autoregresivo global para pronóstico probabilístico de conteos.

    El encoder resume la historia de cada ruta. El decoder predice un día a la vez,
    condicionado por el último conteo observado/generado, embedding de ruta,
    variables estáticas y covariables calendario conocidas.
    """

    def __init__(
        self,
        n_history: int,
        n_static: int,
        n_routes: int,
        n_past_time: int,
        n_future_time: int,
        horizon: int,
        target_index: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        embedding_dim: int = 16,
        dropout: float = 0.15,
        initial_target_mean: float = 10.0,
        initial_dispersion: float = 10.0,
        unknown_route_idx: int | None = None,
    ) -> None:
        super().__init__()
        dimensions = [n_history, n_routes, n_past_time, n_future_time, horizon,
                      hidden_size, num_layers, embedding_dim]
        if any(int(value) <= 0 for value in dimensions):
            raise ValueError("Las dimensiones de DeepAR deben ser enteros positivos.")
        if n_static < 0:
            raise ValueError("n_static no puede ser negativo.")
        if not 0 <= target_index < n_history:
            raise ValueError("target_index debe señalar una variable de historia válida.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout debe estar en [0, 1).")
        if initial_target_mean <= 0 or initial_dispersion <= 0:
            raise ValueError("La media inicial y dispersión deben ser positivas.")

        self.horizon = int(horizon)
        self.target_index = int(target_index)
        self.hidden_size = int(hidden_size)
        self.embedding_dim = int(embedding_dim)
        if unknown_route_idx is not None and not 0 <= int(unknown_route_idx) < int(n_routes):
            raise ValueError("unknown_route_idx debe identificar una fila del embedding.")
        self.unknown_route_idx = None if unknown_route_idx is None else int(unknown_route_idx)
        self.route_embedding = nn.Embedding(int(n_routes), int(embedding_dim))
        self.input_dropout = nn.Dropout(float(dropout))
        self.output_dropout = nn.Dropout(float(dropout))

        encoder_input = int(n_history + n_past_time + n_static + embedding_dim)
        self.encoder = nn.LSTM(
            input_size=encoder_input,
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        decoder_input = int(1 + n_future_time + n_static + embedding_dim)
        self.decoder = nn.LSTMCell(decoder_input, int(hidden_size))
        self.distribution_head = nn.Linear(int(hidden_size), 2)

        nn.init.normal_(self.route_embedding.weight, mean=0.0, std=0.05)
        nn.init.xavier_uniform_(self.distribution_head.weight, gain=0.05)
        with torch.no_grad():
            if self.unknown_route_idx is not None:
                self.route_embedding.weight[self.unknown_route_idx].zero_()
            self.distribution_head.bias[0] = math.log(max(float(initial_target_mean), 1e-3))
            self.distribution_head.bias[1] = math.log(float(initial_dispersion))

    @staticmethod
    def _validar_formas(
        x_hist: torch.Tensor,
        x_static: torch.Tensor,
        route_idx: torch.Tensor,
        past_time: torch.Tensor,
        future_time: torch.Tensor,
        horizon: int,
    ) -> None:
        batch = x_hist.shape[0]
        if x_hist.ndim != 3 or x_static.ndim != 2 or route_idx.ndim != 1:
            raise ValueError("Las entradas de historia, estáticas y rutas tienen dimensiones inválidas.")
        if past_time.ndim != 3 or future_time.ndim != 3:
            raise ValueError("Las covariables calendario deben tener tres dimensiones.")
        if any(value.shape[0] != batch for value in (x_static, route_idx, past_time, future_time)):
            raise ValueError("Las entradas de un lote no tienen el mismo tamaño.")
        if future_time.shape[1] != horizon:
            raise ValueError(f"Se esperaban {horizon} pasos de calendario futuro.")

    def _encode(
        self,
        x_hist: torch.Tensor,
        x_static: torch.Tensor,
        route_idx: torch.Tensor,
        past_time: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, window, _ = x_hist.shape
        route_vector = self.route_embedding(route_idx)
        static_history = x_static.unsqueeze(1).expand(-1, window, -1)
        route_history = route_vector.unsqueeze(1).expand(-1, window, -1)
        encoder_input = torch.cat(
            [x_hist, past_time, static_history, route_history], dim=-1
        )
        _, (hidden, cell) = self.encoder(self.input_dropout(encoder_input))
        return hidden[-1], cell[-1], route_vector

    def _distribution_parameters(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.distribution_head(self.output_dropout(hidden))
        log_mu = raw[..., 0].clamp(min=-8.0, max=16.0)
        log_theta = raw[..., 1].clamp(min=-7.0, max=12.0)
        mu = torch.exp(log_mu).clamp_min(1e-5)
        theta = torch.exp(log_theta).clamp_min(1e-5)
        return mu, theta

    def forward(
        self,
        x_hist: torch.Tensor,
        x_static: torch.Tensor,
        route_idx: torch.Tensor,
        past_time: torch.Tensor,
        future_time: torch.Tensor,
        teacher_targets_scaled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Devuelve media y dispersión [lote, horizonte] con teacher forcing."""
        self._validar_formas(
            x_hist, x_static, route_idx, past_time, future_time, self.horizon
        )
        if teacher_targets_scaled.shape != (x_hist.shape[0], self.horizon):
            raise ValueError("teacher_targets_scaled debe tener forma [lote, horizonte].")

        hidden, cell, route_vector = self._encode(
            x_hist, x_static, route_idx, past_time
        )
        previous_target = x_hist[:, -1, self.target_index].unsqueeze(-1)
        static_vector = x_static
        means: list[torch.Tensor] = []
        dispersions: list[torch.Tensor] = []

        for step in range(self.horizon):
            decoder_input = torch.cat(
                [previous_target, future_time[:, step, :], static_vector, route_vector],
                dim=-1,
            )
            hidden, cell = self.decoder(self.input_dropout(decoder_input), (hidden, cell))
            mu, theta = self._distribution_parameters(hidden)
            means.append(mu)
            dispersions.append(theta)
            if step + 1 < self.horizon:
                previous_target = teacher_targets_scaled[:, step].unsqueeze(-1)

        return torch.stack(means, dim=1), torch.stack(dispersions, dim=1)

    @torch.no_grad()
    def sample_paths(
        self,
        x_hist: torch.Tensor,
        x_static: torch.Tensor,
        route_idx: torch.Tensor,
        past_time: torch.Tensor,
        future_time: torch.Tensor,
        num_samples: int,
        target_log_mean: float,
        target_log_scale: float,
    ) -> torch.Tensor:
        """Muestrea trayectorias recursivas [lote, muestras, horizonte]."""
        if num_samples <= 0:
            raise ValueError("num_samples debe ser positivo.")
        if target_log_scale <= 0:
            raise ValueError("target_log_scale debe ser positivo.")
        self._validar_formas(
            x_hist, x_static, route_idx, past_time, future_time, self.horizon
        )
        batch = x_hist.shape[0]
        hidden, cell, route_vector = self._encode(
            x_hist, x_static, route_idx, past_time
        )
        samples = torch.empty(
            (batch, int(num_samples), self.horizon),
            dtype=x_hist.dtype,
            device=x_hist.device,
        )

        hidden = hidden.unsqueeze(1).expand(-1, num_samples, -1).reshape(
            batch * num_samples, self.hidden_size
        )
        cell = cell.unsqueeze(1).expand(-1, num_samples, -1).reshape(
            batch * num_samples, self.hidden_size
        )
        route_vector = route_vector.unsqueeze(1).expand(
            -1, num_samples, -1
        ).reshape(batch * num_samples, self.embedding_dim)
        static_vector = x_static.unsqueeze(1).expand(
            -1, num_samples, -1
        ).reshape(batch * num_samples, x_static.shape[-1])
        previous_target = x_hist[:, -1, self.target_index].unsqueeze(1).expand(
            -1, num_samples
        ).reshape(batch * num_samples, 1)

        for step in range(self.horizon):
            future_step = future_time[:, step, :].unsqueeze(1).expand(
                -1, num_samples, -1
            ).reshape(batch * num_samples, future_time.shape[-1])
            decoder_input = torch.cat(
                [previous_target, future_step, static_vector, route_vector], dim=-1
            )
            hidden, cell = self.decoder(self.input_dropout(decoder_input), (hidden, cell))
            mu, theta = self._distribution_parameters(hidden)
            distribution = NegativeBinomial(
                total_count=theta,
                logits=torch.log(mu) - torch.log(theta),
            )
            sampled_count = torch.round(distribution.sample()).clamp_min(0.0)
            samples[:, :, step] = sampled_count.reshape(batch, num_samples)
            log_count = torch.log1p(sampled_count)
            previous_target = (
                (log_count - float(target_log_mean)) / float(target_log_scale)
            ).unsqueeze(-1)

        return samples


def negative_binomial_nll(
    mu: torch.Tensor,
    theta: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """NLL de la binomial negativa con media mu y dispersión theta.

    Var(Y) = mu + mu^2 / theta. theta grande aproxima Poisson.
    """
    if mu.shape != theta.shape or mu.shape != target.shape:
        raise ValueError("mu, theta y target deben tener la misma forma.")
    if torch.any(target < 0):
        raise ValueError("La binomial negativa requiere conteos no negativos.")
    distribution = NegativeBinomial(
        total_count=theta.clamp_min(1e-5),
        logits=torch.log(mu.clamp_min(1e-5)) - torch.log(theta.clamp_min(1e-5)),
    )
    loss = -distribution.log_prob(target)
    if not torch.isfinite(loss).all():
        raise FloatingPointError("La NLL binomial negativa produjo valores no finitos.")
    return loss.mean()
