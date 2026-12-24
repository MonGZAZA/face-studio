"""Train/test a GLVD-inspired dynamic-keypoint branch on existing scans."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import train_surface_aware_projected_corrector as trainer
from experiment_glvd_relative_anchor_corrector import ANCHORS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT_DIR = DATA / "glvd-dynamic-anchor-ablation"


class DynamicAnchorVertexCorrector(nn.Module):
    """Predict anchor displacements, then condition every vertex on them."""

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
        self.anchor_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.vertex_decoder = nn.Sequential(nn.Linear(hidden * 3, 256), nn.GELU(), nn.Dropout(0.1),
                                            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 3))

    def forward(self, image_features, grid, visible, view_direction, position):
        b, views, channels, height, width = image_features.shape
        vertices = grid.shape[2]
        sampled = F.grid_sample(image_features.reshape(b * views, channels, height, width),
                                grid.reshape(b * views, 1, vertices, 2), mode="bilinear",
                                padding_mode="zeros", align_corners=False)
        sampled = sampled[..., 0, :].reshape(b, views, channels, vertices).permute(0, 3, 1, 2)
        position_embedding = self.position_projection(position)
        view_embedding = self.view_projection(view_direction)[:, None, :, :]
        tokens = self.feature_projection(sampled) + position_embedding[:, :, None, :] + view_embedding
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

        anchor_delta = self.anchor_head(pooled[:, list(ANCHORS), :])
        anchor_positions = position[:, list(ANCHORS), :] + anchor_delta
        relative = position[:, :, None, :] - anchor_positions[:, None, :, :]
        relative_embedding = self.relative_projection(relative.flatten(start_dim=2))
        delta = self.vertex_decoder(torch.cat((pooled, position_embedding, relative_embedding), dim=-1))
        # Anchor predictions are explicitly supervised by the existing vertex target loss.
        delta = delta.clone()
        delta[:, list(ANCHORS), :] = anchor_delta
        return delta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT_DIR / "dynamic-anchor-best.pt"
    trainer.VertexViewCorrector = DynamicAnchorVertexCorrector
    sys.argv = ["train_surface_aware_projected_corrector.py",
                "--surface-loss-weight", "0.1", "--surface-points", "512",
                "--edge-smooth-weight", "0.25", "--triangle-validity-weight", "2.0",
                "--output", str(OUT_DIR / "realdenseface-train-validation.json"),
                "--checkpoint", str(checkpoint),
                "--mesh-dir", str(OUT_DIR / "realdenseface-validation-meshes")]
    trainer.main()
    import transfer_surface_aware_corrector_to_ast as ast_transfer
    ast_transfer.VertexViewCorrector = DynamicAnchorVertexCorrector
    ast_transfer.main(checkpoint=checkpoint,
                      output=OUT_DIR / "ast-transfer.json",
                      mesh_dir=OUT_DIR / "ast-meshes")


if __name__ == "__main__":
    main()
