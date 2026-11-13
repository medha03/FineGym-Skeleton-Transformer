
import torch
import torch.nn as nn

from .modules import (
    JointTokenEmbedding,
    SpatialPositionalEncoding,
    JointPool,
    JointEmbedding,
    LearnedAbsolutePositionalEncoding,
    FrameFusion,
)


class SkeletonSpatioTemporalTransformer(nn.Module):
    def __init__(
        self,
        num_joints: int,
        pose_channels: int,
        motion_channels: int,
        d_model: int,
        max_seq_len: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        num_classes: int,
        pool: str,
        emb_dropout: float,
        fusion_dropout: float,
        pe_dropout: float,
        transf_dropout: float,
        flatten_dropout: float,
        conf_mode: str = "channel",
        num_spatial_layers: int = 2,
        spatial_num_heads: int = None,
        spatial_dim_feedforward: int = None,
        joint_pool: str = "flatten",
    ):
        super().__init__()

        assert pool in ("mean", "cls")
        assert conf_mode in ("channel", "none")

        self.pool = pool
        self.conf_mode = conf_mode
        self.num_joints = num_joints

        pose_geo_channels = (
            pose_channels if conf_mode == "channel"
            else pose_channels - 1
        )

        # Per-joint embeddings
        self.pose_embed = JointTokenEmbedding(
            pose_geo_channels, d_model, emb_dropout
        )
        self.motion_embed = JointTokenEmbedding(
            motion_channels, d_model, emb_dropout
        )
        self.fusion = FrameFusion(
            d_model, fusion_dropout=fusion_dropout
        )

        # Spatial attention across joints within each frame
        self.spatial_pe = SpatialPositionalEncoding(
            d_model, num_joints, pe_dropout
        )

        spatial_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=spatial_num_heads or num_heads,
            dim_feedforward=spatial_dim_feedforward or dim_feedforward,
            dropout=transf_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        if num_spatial_layers > 0:
            self.spatial_encoder = nn.TransformerEncoder(
                spatial_layer,
                num_layers=num_spatial_layers,
            )
        else:
            self.spatial_encoder = nn.Identity()

        self.spatial_norm = nn.LayerNorm(d_model)

        self.joint_pool = JointPool(
            d_model,
            num_joints,
            mode=joint_pool,
            flatten_dropout=flatten_dropout,
        )

        # Temporal stage
        if pool == "cls":
            self.cls_token = nn.Parameter(
                torch.zeros(1, 1, d_model)
            )
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            pe_len = max_seq_len + 1
        else:
            self.cls_token = None
            pe_len = max_seq_len

        self.pos_encoding = LearnedAbsolutePositionalEncoding(
            d_model, pe_len, pe_dropout=pe_dropout
        )

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=transf_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            temporal_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward_features(
        self, pose, motion, src_key_padding_mask=None
    ):
        """
        pose:   (B, T, J, 3) - x, y, confidence
        motion: (B, T, J, 2)
        """

        pose_in = (
            pose if self.conf_mode == "channel"
            else pose[..., :2]
        )

        pose_tok = self.pose_embed(pose_in)
        motion_tok = self.motion_embed(motion)

        tokens = self.fusion(pose_tok, motion_tok)

        # Spatial attention within each frame
        tokens = self.spatial_pe(tokens)

        B, T, J, d = tokens.shape

        tokens = tokens.reshape(B * T, J, d)
        tokens = self.spatial_encoder(tokens)
        tokens = self.spatial_norm(tokens)
        tokens = tokens.reshape(B, T, J, d)

        tokens = self.joint_pool(tokens)

        # Temporal attention across frames
        if self.pool == "cls":
            cls = self.cls_token.expand(B, -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)

            if src_key_padding_mask is not None:
                pad = torch.zeros(
                    B, 1,
                    dtype=torch.bool,
                    device=tokens.device,
                )
                src_key_padding_mask = torch.cat(
                    [pad, src_key_padding_mask], dim=1
                )

        tokens = self.pos_encoding(tokens)

        tokens = self.encoder(
            tokens,
            src_key_padding_mask=src_key_padding_mask,
        )

        tokens = self.norm(tokens)

        if self.pool == "cls":
            return tokens[:, 0]

        if src_key_padding_mask is not None:
            keep = (~src_key_padding_mask).unsqueeze(-1).float()

            return (
                (tokens * keep).sum(dim=1)
                / keep.sum(dim=1).clamp(min=1e-6)
            )

        return tokens.mean(dim=1)

    def forward(self, pose, motion, src_key_padding_mask=None):
        features = self.forward_features(
            pose, motion, src_key_padding_mask
        )
        return self.classifier(features)


class SkeletonTransformerStream(nn.Module):
    def __init__(
        self,
        num_joints: int,
        pose_channels: int,
        motion_channels: int,
        d_model: int,
        max_seq_len: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        num_classes: int,
        pool: str,
        emb_dropout: float,
        fusion_dropout: float,
        pe_dropout: float,
        transf_dropout: float,
        conf_mode: str,
    ):
        super().__init__()

        assert pool in ("mean", "cls")
        assert conf_mode in ("channel", "none")

        self.pool = pool
        self.conf_mode = conf_mode

        pose_geo_channels = (
            pose_channels if conf_mode == "channel"
            else pose_channels - 1
        )

        self.pose_embed = JointEmbedding(
            num_joints,
            pose_geo_channels,
            d_model,
            emb_dropout,
        )

        self.motion_embed = JointEmbedding(
            num_joints,
            motion_channels,
            d_model,
            emb_dropout,
        )

        self.fusion = FrameFusion(
            d_model,
            fusion_dropout=fusion_dropout,
        )

        if pool == "cls":
            self.cls_token = nn.Parameter(
                torch.zeros(1, 1, d_model)
            )
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            pe_len = max_seq_len + 1
        else:
            self.cls_token = None
            pe_len = max_seq_len

        self.pos_encoding = LearnedAbsolutePositionalEncoding(
            d_model,
            pe_len,
            pe_dropout=pe_dropout,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=transf_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward_features(
        self, pose, motion, src_key_padding_mask=None
    ):
        """
        pose:   (B, T, J, 3) - x, y, confidence
        motion: (B, T, J, 2)
        """

        pose_in = (
            pose if self.conf_mode == "channel"
            else pose[..., :2]
        )

        pose_tok = self.pose_embed(pose_in)
        motion_tok = self.motion_embed(motion)

        tokens = self.fusion(pose_tok, motion_tok)

        if self.pool == "cls":
            B = tokens.size(0)
            cls = self.cls_token.expand(B, -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)

            if src_key_padding_mask is not None:
                pad = torch.zeros(
                    B, 1,
                    dtype=torch.bool,
                    device=tokens.device,
                )
                src_key_padding_mask = torch.cat(
                    [pad, src_key_padding_mask], dim=1
                )

        tokens = self.pos_encoding(tokens)

        tokens = self.encoder(
            tokens,
            src_key_padding_mask=src_key_padding_mask,
        )

        tokens = self.norm(tokens)

        if self.pool == "cls":
            return tokens[:, 0]

        if src_key_padding_mask is not None:
            keep = (~src_key_padding_mask).unsqueeze(-1).float()

            return (
                (tokens * keep).sum(dim=1)
                / keep.sum(dim=1).clamp(min=1e-6)
            )

        return tokens.mean(dim=1)

    def forward(self, pose, motion, src_key_padding_mask=None):
        features = self.forward_features(
            pose, motion, src_key_padding_mask
        )
        return self.classifier(features)
