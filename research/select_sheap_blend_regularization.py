"""Choose SHeaP vertex-field regularization using training folds only.

The objective is scan-aligned surface error. Among settings with no more
mean local orientation reversals than the fixed global blend on the same
out-of-fold subjects, choose the setting with the lowest mean error.
Validation scans are evaluated only after this setting is frozen.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiment_sheap_vertex_blend import error, fit_alpha, load_rows


def normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return cross / np.maximum(np.linalg.norm(cross, axis=1)[:, None], 1e-15)


def flipped_count(vertices: np.ndarray, faces: np.ndarray, baseline_normals: np.ndarray) -> int:
    cosine = np.einsum("ij,ij->i", normals(vertices, faces), baseline_normals)
    return int((cosine < 0).sum())


def main() -> None:
    rows, faces, _, _ = load_rows()
    folds = sorted({int(row["subject"]) % 5 for row in rows["train"]})
    settings = [(shrink, smooth, steps)
                for shrink in (0., 1., 4., 16., 64.)
                for smooth, steps in ((0., 0), (.25, 1), (.25, 3), (.5, 3))]
    scored = []
    for setting in settings:
        surface, flips, global_surface, global_flips = [], [], [], []
        for fold in folds:
            fit = [r for r in rows["train"] if int(r["subject"]) % 5 != fold]
            held = [r for r in rows["train"] if int(r["subject"]) % 5 == fold]
            alpha = fit_alpha(fit, *setting, faces)
            for row in held:
                base, prior, target = row["fusion"], row["prior"], row["target"]
                base_normals = normals(base, faces)
                candidate = base + alpha[:, None] * (prior - base)
                global_mesh = base + .25 * (prior - base)
                surface.append(error(candidate, target))
                flips.append(flipped_count(candidate, faces, base_normals))
                global_surface.append(error(global_mesh, target))
                global_flips.append(flipped_count(global_mesh, faces, base_normals))
        scored.append({"setting": setting, "oof_mean_surface_mm": float(np.mean(surface)),
                       "oof_subject_surface_mm": surface,
                       "oof_mean_flipped_triangles_per_subject": float(np.mean(flips)),
                       "oof_total_flipped_triangles": int(np.sum(flips)),
                       "global_mean_surface_mm": float(np.mean(global_surface)),
                       "global_mean_flipped_triangles_per_subject": float(np.mean(global_flips)),
                       "global_total_flipped_triangles": int(np.sum(global_flips))})
        print(f"{setting}: {np.mean(surface):.4f} mm, {np.mean(flips):.1f} flips/subject; "
              f"global {np.mean(global_surface):.4f} mm, {np.mean(global_flips):.1f} flips/subject",
              flush=True)

    raw_flip_reference = scored[0]["oof_mean_flipped_triangles_per_subject"]
    global_validation = []
    for row in rows["validation"]:
        base, prior = row["fusion"], row["prior"]
        base_normals = normals(base, faces)
        mesh = base + .25 * (prior - base)
        global_validation.append({"subject": row["subject"], "surface_mm": error(mesh, row["target"]),
                                  "flipped_triangles": flipped_count(mesh, faces, base_normals)})

    tradeoffs = []
    for budget_fraction in (1.0, .5, .25, .1, .05):
        cap = budget_fraction * raw_flip_reference
        eligible = [r for r in scored if r["oof_mean_flipped_triangles_per_subject"] <= cap]
        if not eligible:
            tradeoffs.append({"flip_budget_fraction_of_unregularized_oof": budget_fraction,
                              "max_oof_flips_per_subject": float(cap),
                              "no_candidate_meets_budget": True})
            continue
        selected = min(eligible, key=lambda r: r["oof_mean_surface_mm"])
        setting = tuple(selected["setting"])
        alpha = fit_alpha(rows["train"], *setting, faces)
        validation = []
        for row in rows["validation"]:
            base, prior = row["fusion"], row["prior"]
            base_normals = normals(base, faces)
            mesh = base + alpha[:, None] * (prior - base)
            validation.append({"subject": row["subject"], "surface_mm": error(mesh, row["target"]),
                               "flipped_triangles": flipped_count(mesh, faces, base_normals)})
        surfaces = np.asarray([r["surface_mm"] for r in validation])
        global_surfaces = np.asarray([r["surface_mm"] for r in global_validation])
        tradeoffs.append({"flip_budget_fraction_of_unregularized_oof": budget_fraction,
                          "max_oof_flips_per_subject": float(cap),
                          "selected_setting_shrink_smooth_steps": list(setting),
                          "selected_oof_mean_surface_mm": selected["oof_mean_surface_mm"],
                          "selected_oof_mean_flips_per_subject": selected["oof_mean_flipped_triangles_per_subject"],
                          "validation_mean_surface_mm": float(surfaces.mean()),
                          "validation_global_mean_surface_mm": float(global_surfaces.mean()),
                          "validation_candidate_minus_global_mean_mm": float((surfaces - global_surfaces).mean()),
                          "validation_candidate_flips_total": int(sum(r["flipped_triangles"] for r in validation)),
                          "validation_global_flips_total": int(sum(r["flipped_triangles"] for r in global_validation)),
                          "validation_per_subject": validation})
    report = {"selection_protocol": "five-fold subject-held-out training CV; report minimum-error setting under each predefined reversal budget (1, 1/2, 1/4, 1/10, 1/20 of unregularized-field OOF reversals)",
              "flip_definition": "candidate triangle normal has negative dot product with the corresponding raw UVFaceFusion triangle normal after shared similarity alignment; local diagnostic only, not proof of self-intersection",
              "training_subjects": len(rows["train"]), "validation_subjects": len(rows["validation"]),
              "unregularized_oof_mean_flipped_triangles_per_subject": raw_flip_reference,
              "settings": scored,
              "validation_global_alpha": {"mean_surface_mm": float(np.mean([r["surface_mm"] for r in global_validation])),
                                          "flips_total": int(sum(r["flipped_triangles"] for r in global_validation)),
                                          "per_subject": global_validation},
              "tradeoffs": tradeoffs}
    output = Path("research-data/sheap-uvfacefusion-regularization-selection.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "tradeoffs": [
        {k: v for k, v in row.items() if k != "validation_per_subject"} for row in tradeoffs]}, indent=2))


if __name__ == "__main__":
    main()
