
import warnings

import torch
import torch.nn as nn


class ChannelStandardize(nn.Module):
    """Fixed per-channel (x - mean) / std on (..., C), stats from the train set."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self._warned = False

        self.register_buffer("mean", torch.zeros(num_channels))
        self.register_buffer("std", torch.ones(num_channels))
        self.register_buffer("is_set", torch.tensor(False))

    @torch.no_grad()
    def set_stats(self, mean, std):
        self.mean.copy_(mean)
        self.std.copy_(std)
        self.is_set.fill_(True)

    def forward(self, x):
        if not self._warned:
            self._warned = True
            if not bool(self.is_set):
                warnings.warn(
                    "ChannelStandardize: stats not set, acting as identity. "
                    "Call set_stats() before training."
                )

        return (x - self.mean) / (self.std + self.eps)


def conf_valid(pose: torch.Tensor, thr: float):
    """
    pose: (B, T, J, 3), channel 2 = confidence.
    Returns valid_pose and valid_motion, each (B, T, J) bool.
    Motion is valid only if both frames it is computed from are confident.
    """
    conf = pose[..., 2].clamp(0, 1)
    conf_prev = torch.cat([conf[:, :1], conf[:, :-1]], dim=1)

    return conf > thr, torch.minimum(conf, conf_prev) > thr


class JointTokenEmbedding(nn.Module):
    """
    Input:  x (B, T, J, C)
    Output: (B, T, J, d_model)

    Standardize per channel, then apply a shared per-joint MLP.
    """

    def __init__(self, in_channels, d_model, emb_dropout, hidden_dim=None):
        super().__init__()

        hidden_dim = hidden_dim or d_model

        self.chan_norm = ChannelStandardize(in_channels)

        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(emb_dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x):
        return self.net(self.chan_norm(x))


class SpatialPositionalEncoding(nn.Module):
    """Learned per-joint embedding, added to (B, T, J, d)."""

    def __init__(self, d_model, num_joints, pe_dropout):
        super().__init__()

        self.joint_embed = nn.Parameter(
            torch.zeros(1, 1, num_joints, d_model)
        )

        nn.init.trunc_normal_(self.joint_embed, std=0.02)
        self.dropout = nn.Dropout(pe_dropout)

    def forward(self, x):
        return self.dropout(x + self.joint_embed)


class JointPool(nn.Module):
    """(B, T, J, d) -> (B, T, d). Modes: flatten, attn, mean."""

    def __init__(self, d_model, num_joints, mode, flatten_dropout):
        super().__init__()

        assert mode in ("flatten", "attn", "mean")

        self.mode = mode
        self.flatten_dropout = flatten_dropout

        if mode == "flatten":
            self.proj = nn.Sequential(
                nn.LayerNorm(num_joints * d_model),
                nn.Dropout(flatten_dropout),
                nn.Linear(num_joints * d_model, d_model),
            )

        elif mode == "attn":
            self.score = nn.Linear(d_model, 1)

    def forward(self, x):
        if self.mode == "flatten":
            B, T, J, d = x.shape
            return self.proj(x.reshape(B, T, J * d))

        if self.mode == "attn":
            w = self.score(x).softmax(dim=2)
            return (w * x).sum(dim=2)

        return x.mean(dim=2)


class JointEmbedding(nn.Module):
    """
    Input: x (B, T, J, C)
    Standardize -> flatten -> MLP.
    Output: (B, T, d_model)
    """

    def __init__(
        self,
        num_joints,
        in_channels,
        d_model,
        emb_dropout,
        hidden_dim=None
    ):
        super().__init__()

        in_dim = num_joints * in_channels
        hidden_dim = hidden_dim or d_model

        self.chan_norm = ChannelStandardize(in_channels)

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(emb_dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x):
        x = self.chan_norm(x)

        B, T = x.shape[:2]

        return self.net(x.reshape(B, T, -1))


class LearnedAbsolutePositionalEncoding(nn.Module):
    """
    Learned absolute positional embedding, added directly to input tokens.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int,
        pe_dropout: float
    ):
        super().__init__()

        self.pos_embed = nn.Parameter(
            torch.zeros(1, max_seq_len, d_model)
        )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(pe_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D)"""

        seq_len = x.size(1)

        assert seq_len <= self.pos_embed.size(1), (
            f"Input sequence length {seq_len} exceeds max_seq_len "
            f"{self.pos_embed.size(1)}. Increase max_seq_len."
        )

        x = x + self.pos_embed[:, :seq_len, :]

        return self.dropout(x)


class FrameFusion(nn.Module):
    """
    Concatenate per-frame pose and motion embeddings,
    then project back to d_model.
    """

    def __init__(self, d_model: int, fusion_dropout: float):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
        )

    def forward(
        self,
        pose_emb: torch.Tensor,
        motion_emb: torch.Tensor
    ) -> torch.Tensor:

        fused = torch.cat([pose_emb, motion_emb], dim=-1)

        return self.proj(fused)
