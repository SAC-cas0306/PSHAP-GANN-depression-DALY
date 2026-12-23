from __future__ import annotations

from itertools import combinations
from typing import Dict, Optional

try:
    import torch
    from torch import nn
except (ModuleNotFoundError, OSError) as exc:  # pragma: no cover - runtime guard
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


LEGACY_ARCHITECTURE_VERSION = "group_attention_v1"
INTERACTION_ARCHITECTURE_VERSION = "socio_ecological_interaction_v2"
WIDE_TEMPORAL_GRAPH_VERSION = "wide_temporal_graph_v3"
ARCHITECTURE_VERSION = WIDE_TEMPORAL_GRAPH_VERSION


def _attention_heads(hidden_dim: int) -> int:
    for candidate in (4, 3, 2):
        if hidden_dim % candidate == 0:
            return candidate
    return 1


if nn is not None:
    class ResidualMLPBlock(nn.Module):
        def __init__(self, hidden_dim: int, dropout: float):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(dropout),
            )
            self.out = nn.SiLU()

        def forward(self, x):
            return self.out(x + self.net(x))


    class GroupEncoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
            super().__init__()
            self.input_layer = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.blocks = nn.Sequential(
                ResidualMLPBlock(hidden_dim, dropout),
                ResidualMLPBlock(hidden_dim, dropout),
            )

        def forward(self, x):
            return self.blocks(self.input_layer(x))


    class TemporalTrendEncoder(nn.Module):
        def __init__(self, hidden_dim: int, dropout: float, n_frequencies: int = 3):
            super().__init__()
            self.n_frequencies = n_frequencies
            self.net = nn.Sequential(
                nn.Linear(2 + 2 * n_frequencies, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )

        def forward(self, year_norm):
            year_norm = year_norm.unsqueeze(-1)
            freqs = torch.arange(
                1,
                self.n_frequencies + 1,
                device=year_norm.device,
                dtype=year_norm.dtype,
            ).view(1, -1)
            angles = 2.0 * torch.pi * year_norm * freqs
            features = [year_norm, year_norm.square(), torch.sin(angles), torch.cos(angles)]
            return self.net(torch.cat(features, dim=-1))


    class GroupAttentionRegressor(nn.Module):
        """Socio-ecological interaction attention network for panel regressions."""

        def __init__(
            self,
            group_dims: Dict[str, int],
            hidden_dim: int,
            dropout: float,
            n_locations: int,
            year_min: int,
            year_max: int,
        ):
            super().__init__()
            self.group_names = list(group_dims.keys())
            self.group_slices = []
            cursor = 0
            for name in self.group_names:
                dim = group_dims[name]
                self.group_slices.append((name, slice(cursor, cursor + dim)))
                cursor += dim

            self.group_encoders = nn.ModuleDict({
                name: GroupEncoder(dim, hidden_dim, dropout) for name, dim in group_dims.items()
            })
            self.location_emb = nn.Embedding(n_locations + 1, hidden_dim)
            self.location_norm = nn.LayerNorm(hidden_dim)
            self.year_encoder = TemporalTrendEncoder(hidden_dim, dropout)
            self.attn = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
            self.context_gate = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
            self.context_norm = nn.LayerNorm(hidden_dim)
            self.interaction_score = nn.Sequential(
                nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
                nn.SiLU(),
                nn.Linear(max(16, hidden_dim // 2), 1),
            )
            self.interaction_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                ResidualMLPBlock(hidden_dim, dropout),
                nn.Linear(hidden_dim, 2),
            )
            self.year_min = float(year_min)
            self.year_max = float(year_max)

        def _encode_groups(self, x_num):
            reps = []
            for name, slc in self.group_slices:
                reps.append(self.group_encoders[name](x_num[:, slc]))
            return torch.stack(reps, dim=1)

        def _interaction_representation(self, stack):
            if stack.size(1) < 2:
                return torch.zeros_like(stack[:, 0])
            pairs = [stack[:, i] * stack[:, j] for i, j in combinations(range(stack.size(1)), 2)]
            pair_stack = torch.stack(pairs, dim=1)
            logits = self.interaction_score(pair_stack)
            weights = torch.softmax(logits, dim=1)
            return self.interaction_proj(torch.sum(pair_stack * weights, dim=1))

        def forward(self, x_num, location_id, year):
            stack = self._encode_groups(x_num)
            loc_rep = self.location_norm(self.location_emb(location_id))
            year_norm = (year - self.year_min) / max(1.0, self.year_max - self.year_min)
            year_norm = year_norm.clamp(0.0, 1.0)
            year_rep = self.year_encoder(year_norm)
            context_base = loc_rep + year_rep

            context_for_groups = context_base.unsqueeze(1).expand(-1, stack.size(1), -1)
            attn_logits = self.attn(torch.cat([stack, context_for_groups], dim=-1))
            attn_weights = torch.softmax(attn_logits, dim=1)
            group_rep = torch.sum(stack * attn_weights, dim=1)

            gate = self.context_gate(torch.cat([group_rep, loc_rep, year_rep], dim=-1))
            context_rep = self.context_norm(group_rep + gate * context_base)
            interaction_rep = self._interaction_representation(stack)

            out = self.head(torch.cat([group_rep, context_rep, interaction_rep], dim=-1))
            mean = out[:, 0]
            log_var = out[:, 1].clamp(-6, 6)
            return mean, log_var, attn_weights.squeeze(-1)


    class WideTemporalGraphRegressor(nn.Module):
        """Wide-and-deep graph-style attention model for socio-ecological panel data."""

        def __init__(
            self,
            group_dims: Dict[str, int],
            hidden_dim: int,
            dropout: float,
            n_locations: int,
            year_min: int,
            year_max: int,
        ):
            super().__init__()
            self.group_names = list(group_dims.keys())
            self.group_slices = []
            cursor = 0
            for name in self.group_names:
                dim = group_dims[name]
                self.group_slices.append((name, slice(cursor, cursor + dim)))
                cursor += dim
            self.total_feature_dim = cursor

            self.group_encoders = nn.ModuleDict({
                name: GroupEncoder(dim, hidden_dim, dropout) for name, dim in group_dims.items()
            })
            self.location_emb = nn.Embedding(n_locations + 1, hidden_dim)
            self.location_norm = nn.LayerNorm(hidden_dim)
            self.year_encoder = TemporalTrendEncoder(hidden_dim, dropout, n_frequencies=4)
            self.token_type = nn.Parameter(torch.zeros(1, len(self.group_names) + 2, hidden_dim))
            nn.init.normal_(self.token_type, mean=0.0, std=0.02)

            n_heads = _attention_heads(hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=max(128, hidden_dim * 2),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.relation_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
            self.group_attn = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
            self.context_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
            self.context_norm = nn.LayerNorm(hidden_dim)
            self.interaction_score = nn.Sequential(
                nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
                nn.SiLU(),
                nn.Linear(max(16, hidden_dim // 2), 1),
            )
            self.interaction_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.deep_head = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                ResidualMLPBlock(hidden_dim, dropout),
                nn.Linear(hidden_dim, 2),
            )
            self.wide_head = nn.Sequential(
                nn.LayerNorm(self.total_feature_dim),
                nn.Linear(self.total_feature_dim, 1),
            )
            self.year_min = float(year_min)
            self.year_max = float(year_max)

        def _encode_groups(self, x_num):
            reps = []
            for name, slc in self.group_slices:
                reps.append(self.group_encoders[name](x_num[:, slc]))
            return torch.stack(reps, dim=1)

        def _interaction_representation(self, stack):
            if stack.size(1) < 2:
                return torch.zeros_like(stack[:, 0])
            pairs = [stack[:, i] * stack[:, j] for i, j in combinations(range(stack.size(1)), 2)]
            pair_stack = torch.stack(pairs, dim=1)
            logits = self.interaction_score(pair_stack)
            weights = torch.softmax(logits, dim=1)
            return self.interaction_proj(torch.sum(pair_stack * weights, dim=1))

        def forward(self, x_num, location_id, year):
            stack = self._encode_groups(x_num)
            loc_rep = self.location_norm(self.location_emb(location_id))
            year_norm = (year - self.year_min) / max(1.0, self.year_max - self.year_min)
            year_norm = year_norm.clamp(0.0, 1.0)
            year_rep = self.year_encoder(year_norm)

            tokens = torch.cat([stack, loc_rep.unsqueeze(1), year_rep.unsqueeze(1)], dim=1)
            tokens = tokens + self.token_type[:, : tokens.size(1), :]
            relation_tokens = self.relation_encoder(tokens)
            group_tokens = relation_tokens[:, : len(self.group_names), :]
            context_rep = relation_tokens[:, len(self.group_names):, :].mean(dim=1)

            context_for_groups = context_rep.unsqueeze(1).expand(-1, group_tokens.size(1), -1)
            attn_logits = self.group_attn(torch.cat([group_tokens, context_for_groups], dim=-1))
            attn_weights = torch.softmax(attn_logits, dim=1)
            group_rep = torch.sum(group_tokens * attn_weights, dim=1)

            gate = self.context_gate(torch.cat([group_rep, context_rep], dim=-1))
            fused_context = self.context_norm(group_rep + gate * context_rep)
            interaction_rep = self._interaction_representation(group_tokens)

            out = self.deep_head(torch.cat([group_rep, fused_context, interaction_rep], dim=-1))
            mean = out[:, 0] + self.wide_head(x_num).squeeze(-1)
            log_var = out[:, 1].clamp(-6, 6)
            return mean, log_var, attn_weights.squeeze(-1)


    class LegacyGroupEncoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )

        def forward(self, x):
            return self.net(x)


    class LegacyGroupAttentionRegressor(nn.Module):
        def __init__(self, group_dims, hidden_dim, dropout, n_locations, year_min, year_max):
            super().__init__()
            self.group_names = list(group_dims.keys())
            self.group_slices = []
            cursor = 0
            for name in self.group_names:
                dim = group_dims[name]
                self.group_slices.append((name, slice(cursor, cursor + dim)))
                cursor += dim

            self.group_encoders = nn.ModuleDict({
                name: LegacyGroupEncoder(dim, hidden_dim, dropout) for name, dim in group_dims.items()
            })
            self.location_emb = nn.Embedding(n_locations + 1, hidden_dim)
            self.year_mlp = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU())
            self.attn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2),
            )
            self.year_min = float(year_min)
            self.year_max = float(year_max)

        def forward(self, x_num, location_id, year):
            reps = []
            for name, slc in self.group_slices:
                reps.append(self.group_encoders[name](x_num[:, slc]))
            stack = torch.stack(reps, dim=1)
            attn_logits = self.attn(stack)
            attn_weights = torch.softmax(attn_logits, dim=1)
            group_rep = torch.sum(stack * attn_weights, dim=1)

            loc_rep = self.location_emb(location_id)
            year_norm = (year - self.year_min) / max(1.0, self.year_max - self.year_min)
            year_rep = self.year_mlp(year_norm.unsqueeze(-1))
            context = group_rep + loc_rep + year_rep
            out = self.head(torch.cat([group_rep, context], dim=-1))
            mean = out[:, 0]
            log_var = out[:, 1].clamp(-6, 6)
            return mean, log_var, attn_weights.squeeze(-1)

else:
    class GroupAttentionRegressor:  # pragma: no cover - only used when torch is unavailable
        def __init__(self, *args, **kwargs):
            raise RuntimeError(f"torch is not available: {TORCH_IMPORT_ERROR}")


    class WideTemporalGraphRegressor:  # pragma: no cover - only used when torch is unavailable
        def __init__(self, *args, **kwargs):
            raise RuntimeError(f"torch is not available: {TORCH_IMPORT_ERROR}")


    class LegacyGroupAttentionRegressor:  # pragma: no cover - only used when torch is unavailable
        def __init__(self, *args, **kwargs):
            raise RuntimeError(f"torch is not available: {TORCH_IMPORT_ERROR}")


def infer_architecture_from_state_dict(state_dict: Dict[str, object]) -> str:
    keys = tuple(state_dict.keys())
    if any("relation_encoder" in key or "wide_head" in key or "token_type" in key for key in keys):
        return WIDE_TEMPORAL_GRAPH_VERSION
    if any("interaction_score" in key or "year_encoder" in key or "context_gate" in key for key in keys):
        return INTERACTION_ARCHITECTURE_VERSION
    return LEGACY_ARCHITECTURE_VERSION


def build_model_for_checkpoint(
    group_dims: Dict[str, int],
    hidden_dim: int,
    dropout: float,
    n_locations: int,
    year_min: int,
    year_max: int,
    architecture: Optional[str] = None,
    state_dict: Optional[Dict[str, object]] = None,
):
    if architecture is None and state_dict is not None:
        architecture = infer_architecture_from_state_dict(state_dict)
    if architecture == LEGACY_ARCHITECTURE_VERSION:
        return LegacyGroupAttentionRegressor(group_dims, hidden_dim, dropout, n_locations, year_min, year_max)
    if architecture == WIDE_TEMPORAL_GRAPH_VERSION:
        return WideTemporalGraphRegressor(group_dims, hidden_dim, dropout, n_locations, year_min, year_max)
    return GroupAttentionRegressor(group_dims, hidden_dim, dropout, n_locations, year_min, year_max)
