"""Check the first-order inverse ray-precision update and spectral remainder bound."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research-data" / "realdenseface-av256-validation-24" / "input-manifest.json"
REGISTRATIONS = ROOT / "research-data" / "RealDenseFace-Ava256" / "registrations"
CACHE = ROOT / "research-data" / "cgf-geometric-cache.npz"
NBV = ROOT / "artifacts" / "paper_studies" / "active_nbv_reconstruction.json"
OUT = ROOT / "artifacts" / "paper_studies" / "nbv_matrix_perturbation.json"


def ray(photo: dict, center: np.ndarray) -> np.ndarray:
    ext = np.asarray(photo["extrinsics"], dtype=float)
    camera = -ext[:, :3].T @ ext[:, 3]
    direction = center-camera
    return direction / np.linalg.norm(direction)


def tangent_projector(direction: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return basis.T @ (np.eye(3)-np.outer(direction, direction)) @ basis


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    nbv = json.loads(NBV.read_text(encoding="utf-8"))
    manifest_rows = {int(row["subject"]): row for row in manifest["rows"]}
    with np.load(CACHE, allow_pickle=False) as cache:
        labels = cache["region_labels"]
        template = cache["template"]
        faces = cache["triangles"]
        region_names = [str(x) for x in cache["region_names"]]
        fn = np.cross(template[faces[:, 1]]-template[faces[:, 0]], template[faces[:, 2]]-template[faces[:, 0]])
        vn = np.zeros_like(template)
        for c in range(3): np.add.at(vn, faces[:, c], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-10)
        bases = []
        for r in range(len(region_names)):
            normal = vn[labels == r].mean(axis=0)
            normal /= np.linalg.norm(normal)
            _, _, vt = np.linalg.svd(normal.reshape(1, 3), full_matrices=True)
            bases.append(vt[1:3].T)

    # A small ridge makes the inverse well-defined in near-degenerate view sets.
    ridge = 1e-6
    records = []
    for row in nbv["rows"]:
        sid = int(row["subject"])
        mr = manifest_rows[sid]
        registration = np.load(REGISTRATIONS / f"{mr['sourceSubject']}.npz", allow_pickle=False)
        fi = np.flatnonzero(registration["frame_ids"].astype(str) == str(mr["sourceFrame"]))
        if len(fi) != 1: raise ValueError(f"No unique registered scan frame for subject {sid}")
        center = registration["vertices_world"][int(fi[0])].mean(axis=0)
        photos = {int(p["view"]): p for p in mr["photos"]}
        initial = [ray(photos[v], center) for v in row["initialViews"]]
        candidate_ray = ray(photos[row["selected"]["active_regional_gain"]["view"]], center)
        for region, basis in enumerate(bases):
            A = sum((tangent_projector(d, basis) for d in initial), start=np.zeros((2, 2))) + ridge*np.eye(2)
            E = tangent_projector(candidate_ray, basis)
            vals, vecs = np.linalg.eigh(A)
            Ainv = (vecs * (1/vals)) @ vecs.T
            Ainvhalf = (vecs * (1/np.sqrt(vals))) @ vecs.T
            H = Ainvhalf @ E @ Ainvhalf
            hmax = float(np.linalg.eigvalsh(H)[-1])
            exact = np.linalg.inv(A+E)
            first_order = Ainv-Ainv@E@Ainv
            residual = float(np.linalg.norm(exact-first_order, ord=2))
            bound = float(np.linalg.norm(Ainv, ord=2)*hmax*hmax/(1+hmax))
            records.append({"subject": sid, "region": region_names[region],
                            "baselineMinEigenvalue": float(vals[0]), "conditionNumber": float(vals[-1]/vals[0]),
                            "whitenedPerturbationNorm": hmax, "firstOrderRemainderSpectralNorm": residual,
                            "rigorousRemainderUpperBound": bound, "boundVerified": residual <= bound + 1e-10})
    residuals = np.asarray([x["firstOrderRemainderSpectralNorm"] for x in records])
    bounds = np.asarray([x["rigorousRemainderUpperBound"] for x in records])
    ratios = residuals/np.maximum(bounds, 1e-30)
    result = {"subjects": len(nbv["rows"]), "regions": region_names, "regionSubjectCases": len(records),
              "ridge": ridge,
              "identity": "A=sum_i P_i + ridge*I; E=P_candidate; H=A^(-1/2) E A^(-1/2). (A+E)^(-1)=A^(-1)-A^(-1)E A^(-1)+R.",
              "bound": "For PSD E, ||R||_2 <= ||A^(-1)||_2 * ||H||_2^2/(1+||H||_2). This follows from (I+H)^(-1)-I+H = H^2(I+H)^(-1) and the eigenvalue map h^2/(1+h).",
              "verifiedCases": int(sum(x["boundVerified"] for x in records)), "allBoundsVerified": bool(all(x["boundVerified"] for x in records)),
              "remainderSpectralNorm": {"max": float(residuals.max()), "median": float(np.median(residuals))},
              "boundSpectralNorm": {"max": float(bounds.max()), "median": float(np.median(bounds))},
              "remainderToBoundRatio": {"max": float(ratios.max()), "median": float(np.median(ratios))},
              "whitenedPerturbationNorm": {"max": float(max(x["whitenedPerturbationNorm"] for x in records)),
                                            "median": float(np.median([x["whitenedPerturbationNorm"] for x in records]))},
              "protocol": "Evaluate the four-view baseline and chosen active fifth ray from the calibrated capture simulation. Each regional tangent plane is based on cached template normals. The ridge only regularizes inversion. This verifies the linear-algebra remainder bound; it does not show that the active policy improves reconstruction accuracy.",
              "records": records}
    OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(f"verified {result['verifiedCases']}/{len(records)} bounds; max remainder/bound={ratios.max():.6g}; wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
