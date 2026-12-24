"""Train and transfer a GLVD-inspired, relative-anchor vertex corrector.

This is a controlled architecture ablation of the current surface-aware
projected-vertex corrector. It adds each vertex's 3D offsets to seven facial
anchors as an explicit feature, while keeping the dataset, image features,
loss, training split, seed and early-stop protocol fixed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import train_surface_aware_projected_corrector as trainer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT_DIR = DATA / "glvd-relative-anchor-ablation"
ANCHORS = (10, 152, 1, 61, 291, 133, 362)


class RelativeAnchorVertexCorrector(nn.Module):
    """Existing view-attention decoder plus keypoint-relative 3D encoding."""

    def __init__(self, feature_dim: int = 768, hidden: int = 128):
        super().__init__()
        self.feature_projection = nn.Sequential(nn.LayerNorm(feature_dim),
                                                nn.Linear(feature_dim, hidden), nn.GELU())
        self.position_projection = nn.Sequential(nn.Linear(3, hidden), nn.GELU(),
                                                 nn.Linear(hidden, hidden))
        self.relative_projection = nn.Sequential(nn.Linear(len(ANCHORS) * 3, hidden), nn.GELU(),
                                                 nn.Linear(hidden, hidden))
        self.view_projection = nn.Sequential(nn.Linear(3, hidden), nn.GELU(),
                                             nn.Linear(hidden, hidden))
        self.view_attention = nn.MultiheadAttention(hidden, num_heads=4, dropout=0.05,
                                                    batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden)
        self.decoder = nn.Sequential(nn.Linear(hidden * 2, 256), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 3))

    def forward(self, image_features, grid, visible, view_direction, position):
        b, views, channels, height, width = image_features.shape
        vertices = grid.shape[2]
        sampled = F.grid_sample(image_features.reshape(b * views, channels, height, width),
                                grid.reshape(b * views, 1, vertices, 2), mode="bilinear",
                                padding_mode="zeros", align_corners=False)
        sampled = sampled[..., 0, :].reshape(b, views, channels, vertices).permute(0, 3, 1, 2)
        position_embedding = self.position_projection(position)
        anchor_positions = position[:, list(ANCHORS), :]
        relative = position[:, :, None, :] - anchor_positions[:, None, :, :]
        relative_embedding = self.relative_projection(relative.flatten(start_dim=2))
        global_local_embedding = position_embedding + relative_embedding
        view_embedding = self.view_projection(view_direction)[:, None, :, :]
        tokens = self.feature_projection(sampled) + global_local_embedding[:, :, None, :] + view_embedding
        tokens = tokens.reshape(b * vertices, views, -1)
        keep = visible.permute(0, 2, 1).reshape(b * vertices, views).bool()
        all_hidden = ~keep.any(dim=1)
        if all_hidden.any():
            keep[all_hidden, 0] = True
        attended, _ = self.view_attention(tokens, tokens, tokens,
                                          key_padding_mask=~keep, need_weights=False)
        attended = self.attn_norm(attended + tokens)
        weights = keep.to(attended.dtype).unsqueeze(-1)
        pooled = (attended * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        pooled = pooled.reshape(b, vertices, -1)
        return self.decoder(torch.cat((pooled, global_local_embedding), dim=-1))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT_DIR / "relative-anchor-best.pt"
    report = OUT_DIR / "realdenseface-train-validation.json"
    mesh_dir = OUT_DIR / "realdenseface-validation-meshes"
    trainer.VertexViewCorrector = RelativeAnchorVertexCorrector
    sys.argv = ["train_surface_aware_projected_corrector.py",
                "--surface-loss-weight", "0.1", "--surface-points", "512",
                "--edge-smooth-weight", "0.25", "--triangle-validity-weight", "2.0",
                "--output", str(report), "--checkpoint", str(checkpoint),
                "--mesh-dir", str(mesh_dir)]
    trainer.main()
    import transfer_surface_aware_corrector_to_ast as ast_transfer
    ast_transfer.VertexViewCorrector = RelativeAnchorVertexCorrector
    ast_transfer.main(checkpoint=checkpoint,
                      output=OUT_DIR / "ast-transfer.json",
                      mesh_dir=OUT_DIR / "ast-meshes")


if __name__ == "__main__":
    main()
