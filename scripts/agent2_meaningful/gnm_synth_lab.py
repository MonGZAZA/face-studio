#!/usr/bin/env python3
"""Fresh-seed GNM-Synth harness for expression-neutralization experiments.

The generated 2D observations have exact synthetic camera calibration and
correspondence. This harness isolates expression drift; it is not a complete
phone reconstruction model and must not be read as RDF-232 evidence.
"""
from __future__ import annotations

import argparse
import json
import secrets
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "artifacts/agent2_meaningful/gnm_v4/v4_0/gnm_head.npz"
GLR_META = ROOT / "artifacts/agent1_landmarker_showdown/weights/glr_large/v4_0/tflite/glr_head_large/metadata.json"
OUT = ROOT / "artifacts/agent2_meaningful"
VAULT_READ_COUNT = 0
VIEWS = 5
EXPR_MODES = np.array([200, 201, 202, 203], dtype=np.int64)


def load_model(path: Path) -> dict[str, np.ndarray]:
    global VAULT_READ_COUNT
    normalized = str(path).lower().replace("\\", "/")
    if "sealed_blind_vault.npz" in normalized:
        VAULT_READ_COUNT += 1
        raise RuntimeError("sealed blind vault access is prohibited")
    if path.resolve() != ASSET.resolve():
        raise RuntimeError(f"GNM loader is allow-listed to {ASSET}")
    data = np.load(path, allow_pickle=False)
    model = {k: data[k] for k in ("template_vertex_positions", "vertex_identity_basis",
                                  "expression_basis", "expression_names",
                                  "vertex_groups", "vertex_group_names")}
    import hashlib
    meta = json.loads(GLR_META.read_text(encoding="utf-8"))
    raw_ids = np.asarray(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], dtype=np.int64)
    group_names = model["vertex_group_names"].tolist()
    tongue = model["vertex_groups"][group_names.index("tongue"), raw_ids] > 0
    model["glr_663_ids"] = raw_ids[~tongue]
    model["glr_meta_sha256"] = np.array(hashlib.sha256(GLR_META.read_bytes()).hexdigest())
    if model["glr_663_ids"].shape != (663,):
        raise ValueError("GLR metadata did not resolve to 663 non-tongue GNM landmarks")
    return model


def choose_anchors(model: dict[str, np.ndarray], rng: np.random.Generator,
                   count: int = 256, topology: str = "spatial256") -> np.ndarray:
    if topology == "glr663":
        return model["glr_663_ids"].copy()
    groups = {str(n): model["vertex_groups"][i] > 0.5
              for i, n in enumerate(model["vertex_group_names"])}
    xyz = model["template_vertex_positions"]
    face = groups["hockey_mask"] & (xyz[:, 2] > 0.055)
    # Cover the lower face and rigid upper face in equal proportions so the
    # pose is constrained by non-mouth anchors throughout the five views.
    lower = face & (xyz[:, 1] < 0.245)
    upper = face & (xyz[:, 1] >= 0.245)
    n_lower = count // 2
    ids = np.concatenate([rng.choice(np.flatnonzero(lower), n_lower, replace=False),
                          rng.choice(np.flatnonzero(upper), count - n_lower, replace=False)])
    return np.sort(ids)


def rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def camera_set(rng: np.random.Generator, image_wh: tuple[int, int]):
    width, height = image_wh
    # Portrait 24x36 mm sensor geometry; 22-85 mm physical focal lengths.
    # A five-selfie burst uses one physical phone lens. Focal length varies
    # between synthetic subjects, not independently across a subject's views.
    focal_one = float(rng.uniform(22.0, 85.0))
    focal_mm = np.full(VIEWS, focal_one, dtype=np.float64)
    fx = focal_mm / 24.0 * width
    fy = focal_mm / 36.0 * height
    K = np.zeros((VIEWS, 3, 3), dtype=np.float64)
    K[:, 0, 0], K[:, 1, 1] = fx, fy
    K[:, 0, 2], K[:, 1, 2] = width / 2, height / 2
    K[:, 2, 2] = 1.0
    yaw = np.deg2rad(np.array([-36, -18, 0, 18, 36], dtype=float) + rng.normal(0, 2.0, VIEWS))
    # Camera-space z is positive toward the camera. R rotates head coordinates
    # into camera coordinates; a small per-view pitch is added independently.
    Rs = []
    ts = []
    for a in yaw:
        pitch = np.deg2rad(rng.normal(0.0, 2.0))
        cp, sp = np.cos(pitch), np.sin(pitch)
        Rp = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        Rs.append(Rp @ rot_y(a))
        ts.append(np.array([rng.normal(0, 0.004), rng.normal(0, 0.004), 0.62 + rng.normal(0, 0.006)]))
    return K, np.asarray(Rs), np.asarray(ts), focal_mm, np.rad2deg(yaw)


def project(points: np.ndarray, K: np.ndarray, R: np.ndarray,
            t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    camera = points @ R.T + t
    z = camera[:, 2]
    uv = np.column_stack((K[0, 0] * camera[:, 0] / z + K[0, 2],
                          K[1, 1] * camera[:, 1] / z + K[1, 2]))
    return uv, z


def triangulate_rays(observations: np.ndarray, K: np.ndarray,
                     Rs: np.ndarray, ts: np.ndarray) -> np.ndarray:
    n = observations.shape[1]
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        A = np.zeros((3, 3)); b = np.zeros(3)
        for v in range(VIEWS):
            pix = np.array([(observations[v, i, 0] - K[v, 0, 2]) / K[v, 0, 0],
                            (observations[v, i, 1] - K[v, 1, 2]) / K[v, 1, 1], 1.0])
            direction = Rs[v].T @ pix
            direction /= np.linalg.norm(direction)
            center = -Rs[v].T @ ts[v]
            P = np.eye(3) - np.outer(direction, direction)
            A += P; b += P @ center
        out[i] = np.linalg.solve(A, b)
    return out


def expression_fit(observations: np.ndarray, K: np.ndarray, Rs: np.ndarray,
                   ts: np.ndarray, basis: np.ndarray, initial: np.ndarray,
                   max_nfev: int = 35) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
    """Fit static point locations plus zero-mean per-view GNM expression.

    Gauge: expression coefficients sum to zero across views. The neutral
    reference is therefore the five-view mean expression. Persistent expression
    shared by all selfies is unidentifiable without another neutral reference.
    """
    nv, n, _ = observations.shape
    k = basis.shape[1]
    # First fit the nested static geometry model with the same pixel objective.
    # Starting the richer model from that optimum makes the comparison fair.
    def static_residual(flat):
        X = flat.reshape(n, 3)
        r = []
        for v in range(VIEWS):
            uv, _ = project(X, K[v], Rs[v], ts[v])
            r.append((uv - observations[v]).ravel())
        return np.concatenate(r)

    def static_jacobian(flat):
        X = flat.reshape(n, 3)
        J = np.zeros((VIEWS*n*2, 3*n), dtype=np.float64)
        for v in range(VIEWS):
            p = X @ Rs[v].T + ts[v]
            xx, yy, zz = p[:, 0], p[:, 1], p[:, 2]
            P = np.zeros((n, 2, 3))
            P[:, 0, 0] = K[v, 0, 0] / zz
            P[:, 0, 2] = -K[v, 0, 0] * xx / (zz*zz)
            P[:, 1, 1] = K[v, 1, 1] / zz
            P[:, 1, 2] = -K[v, 1, 1] * yy / (zz*zz)
            P = P @ Rs[v]
            row = slice(v*n*2, (v+1)*n*2)
            for i in range(n):
                J[row.start + 2*i:row.start + 2*i + 2, 3*i:3*i+3] = P[i]
        return J

    static = least_squares(static_residual, initial.reshape(-1), jac=static_jacobian,
                           method="trf", max_nfev=max_nfev,
                           ftol=1e-8, xtol=1e-8, gtol=1e-8)
    static_points = static.x.reshape(n, 3)
    rss_static = float(np.dot(static.fun, static.fun))
    x0 = np.r_[static.x, np.zeros((VIEWS - 1) * k)]

    def decode(x):
        X = x[:3*n].reshape(n, 3)
        c = np.zeros((VIEWS, k))
        c[:-1] = x[3*n:].reshape(VIEWS - 1, k)
        c[-1] = -c[:-1].sum(axis=0)
        return X, c

    def residual(x):
        X, c = decode(x)
        r = np.empty((VIEWS, n, 2), dtype=np.float64)
        for v in range(VIEWS):
            uv, _ = project(X + np.einsum("nkj,k->nj", basis, c[v]), K[v], Rs[v], ts[v])
            r[v] = uv - observations[v]
        return r.ravel()

    def jacobian(x):
        X, c = decode(x)
        J = np.zeros((VIEWS*n*2, 3*n + (VIEWS-1)*k), dtype=np.float64)
        for v in range(VIEWS):
            articulated = X + np.einsum("nkj,k->nj", basis, c[v])
            p = articulated @ Rs[v].T + ts[v]
            xx, yy, zz = p[:, 0], p[:, 1], p[:, 2]
            P = np.zeros((n, 2, 3))
            P[:, 0, 0] = K[v, 0, 0] / zz
            P[:, 0, 2] = -K[v, 0, 0] * xx / (zz*zz)
            P[:, 1, 1] = K[v, 1, 1] / zz
            P[:, 1, 2] = -K[v, 1, 1] * yy / (zz*zz)
            P = P @ Rs[v]
            row = slice(v*n*2, (v+1)*n*2)
            for i in range(n):
                J[row.start + 2*i:row.start + 2*i + 2, 3*i:3*i+3] = P[i]
            if v < VIEWS - 1:
                for q in range(k):
                    col = 3*n + v*k + q
                    J[row, col] = np.einsum("nij,nj->ni", P, basis[:, q]).reshape(-1)
            else:
                for q in range(k):
                    contrib = np.einsum("nij,nj->ni", P, basis[:, q]).reshape(-1)
                    for ev in range(VIEWS - 1):
                        J[row, 3*n + ev*k + q] = -contrib
        return J

    fit = least_squares(residual, x0, jac=jacobian, method="trf",
                        max_nfev=max_nfev, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    X, coeffs = decode(fit.x)
    rss_expression = float(np.dot(fit.fun, fit.fun))
    nobs = VIEWS * n * 2
    delta_bic = (nobs * np.log(max(rss_expression, 1e-20) / max(rss_static, 1e-20))
                 + (VIEWS - 1) * k * np.log(nobs))
    accept = bool(delta_bic < 0.0)
    output = X if accept else static_points
    coeff_out = coeffs if accept else np.zeros_like(coeffs)
    return output, coeff_out, {"nfev_static": int(static.nfev), "nfev_expression": int(fit.nfev),
                              "rss_static_px2": rss_static, "rss_expression_px2": rss_expression,
                              "delta_bic_expression_minus_static": float(delta_bic),
                              "expression_accepted": accept,
                              "cost_expression": float(fit.cost),
                              "optimality_expression": float(fit.optimality),
                              "success_static": bool(static.success), "success_expression": bool(fit.success)}, static_points


def expression_fit_variable_projection(observations: np.ndarray, K: np.ndarray,
                                       Rs: np.ndarray, ts: np.ndarray,
                                       basis: np.ndarray, weights: np.ndarray | None = None):
    """Perspective bundle fit with per-point 3D nuisance variables eliminated.

    Only the 16 zero-mean expression coefficients enter the outer optimization;
    neutral point positions are solved by batched 3x3 Gauss-Newton updates. This
    keeps runtime and memory practical for the real 663-point GLR input.
    """
    V, n, _ = observations.shape
    k = basis.shape[1]
    if weights is None:
        weights = np.ones((V, n), dtype=np.float64)

    def coeffs_from_free(free):
        c = np.zeros((V, k), dtype=np.float64)
        c[:-1] = free.reshape(V-1, k)
        c[-1] = -c[:-1].sum(axis=0)
        return c

    # Ray intersection gives a stable common starting point for the pointwise
    # Gauss-Newton solver under these fixed calibrated cameras.
    initial = triangulate_rays(observations, K, Rs, ts)

    def solve_points(coeff, start):
        X = start.copy()
        d = np.einsum("nkj,vk->vnj", basis, coeff)
        for _ in range(7):
            points = X[None, :, :] + d
            cam = np.einsum("vnj,vij->vni", points, Rs) + ts[:, None, :]
            xx, yy, zz = cam[:, :, 0], cam[:, :, 1], np.maximum(cam[:, :, 2], 1e-6)
            pred = np.stack((K[:, None, 0, 0] * xx / zz + K[:, None, 0, 2],
                             K[:, None, 1, 1] * yy / zz + K[:, None, 1, 2]), axis=-1)
            err = observations - pred
            Jc = np.zeros((V, n, 2, 3), dtype=np.float64)
            Jc[:, :, 0, 0] = K[:, None, 0, 0] / zz
            Jc[:, :, 0, 2] = -K[:, None, 0, 0] * xx / (zz*zz)
            Jc[:, :, 1, 1] = K[:, None, 1, 1] / zz
            Jc[:, :, 1, 2] = -K[:, None, 1, 1] * yy / (zz*zz)
            J = np.einsum("vnai,vij->vnaj", Jc, Rs)
            w = weights[:, :, None, None]
            A = np.einsum("vnai,vnaj->nij", J*w, J)
            b = np.einsum("vnai,vna->ni", J*weights[:, :, None, None], err)
            # A real five-view capture can contain nearly parallel or invalid
            # rays for individual landmarks. Keep the fast solve in the normal
            # case and use the Moore-Penrose solution only for singular blocks.
            A += np.eye(3)[None] * 1e-10
            try:
                # NumPy 2.x interprets a batched ``(n, 3)`` RHS as a matrix
                # when A is ``(n, 3, 3)``. Add the vector axis explicitly so
                # this remains a batched per-point solve across NumPy versions.
                step = np.linalg.solve(A, b[..., None])[..., 0]
            except np.linalg.LinAlgError:
                step = np.empty_like(b)
                for point_i in range(n):
                    step[point_i] = np.linalg.pinv(A[point_i], rcond=1e-10) @ b[point_i]
            X += step
            if float(np.max(np.linalg.norm(step, axis=1))) < 1e-8:
                break
        return X

    zero = np.zeros((V, k), dtype=np.float64)
    baseline = solve_points(zero, initial)

    def expression_residual(free):
        c = coeffs_from_free(free)
        X = solve_points(c, baseline)
        points = X[None] + np.einsum("nkj,vk->vnj", basis, c)
        cam = np.einsum("vnj,vij->vni", points, Rs) + ts[:, None, :]
        zz = np.maximum(cam[:, :, 2], 1e-6)
        pred = np.stack((K[:, None, 0, 0] * cam[:, :, 0] / zz + K[:, None, 0, 2],
                         K[:, None, 1, 1] * cam[:, :, 1] / zz + K[:, None, 1, 2]), axis=-1)
        return ((pred - observations) * np.sqrt(weights[:, :, None])).ravel()

    fit = least_squares(expression_residual, np.zeros((V-1)*k), method="trf",
                        max_nfev=50, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    coeff = coeffs_from_free(fit.x)
    candidate = solve_points(coeff, baseline)
    static_rss = 0.0
    expression_rss = float(np.dot(fit.fun, fit.fun))
    for v in range(V):
        points = baseline + np.einsum("nkj,k->nj", basis, zero[v])
        uv, _ = project(points, K[v], Rs[v], ts[v])
        static_rss += float(np.sum(weights[v, :, None] * (uv-observations[v])**2))
    nobs = 2*V*n
    delta_bic = nobs*np.log(max(expression_rss,1e-20)/max(static_rss,1e-20)) + (V-1)*k*np.log(nobs)
    accepted = bool(delta_bic < 0.0)
    return (candidate if accepted else baseline,
            {"delta_bic_expression_minus_static": float(delta_bic),
             "expression_accepted": accepted, "rss_static_px2": static_rss,
             "rss_expression_px2": expression_rss, "coefficients": coeff.tolist(),
             "outer_nfev": int(fit.nfev), "outer_success": bool(fit.success)}, baseline)


def joint_gnm_bundle_fit(observations: np.ndarray, K: np.ndarray, model: dict[str, np.ndarray],
                         anchors: np.ndarray, Rs0: np.ndarray, ts0: np.ndarray,
                         identity0: np.ndarray, weights: np.ndarray | None = None):
    """Jointly estimate GNM identity, per-view expression, poses, and focal.

    This removes the upper-face-only pose-estimation bottleneck: all 663 2D
    correspondences contribute while GNM identity is shared across views and
    transient expression is view-specific with a zero-mean gauge.
    """
    V, n, _ = observations.shape
    id_basis = model["vertex_identity_basis"][:, anchors, :].astype(np.float64)
    ex_basis = model["expression_basis"][EXPR_MODES][:, anchors, :].astype(np.float64)
    template = model["template_vertex_positions"][anchors].astype(np.float64)
    n_id, n_expr = id_basis.shape[0], ex_basis.shape[0]
    ex_by_point = np.moveaxis(ex_basis, 0, 1)  # [N,K,3]
    id_by_point = np.moveaxis(id_basis, 0, 1)  # [N,K,3]
    if weights is None:
        weights = np.ones((V, n), dtype=np.float64)
    weight_sqrt = np.sqrt(np.maximum(weights, 1e-8))
    sensor = np.array([24.0 if w < h else 36.0 for w,h in [(960,1280)]],dtype=float)[0]
    del sensor

    def fit_model(include_expression: bool, start_identity: np.ndarray,
                  start_Rs: np.ndarray, start_ts: np.ndarray, fmm: float,
                  start_beta: np.ndarray | None = None):
        camera_start = []
        for v in range(V):
            camera_start.extend([Rotation.from_matrix(start_Rs[v]).as_rotvec(), start_ts[v]])
        if include_expression:
            beta = np.zeros((V-1, n_expr)) if start_beta is None else start_beta[:-1]
            x0 = np.r_[start_identity, beta.ravel(), np.concatenate(camera_start), fmm]
            camera_off = n_id + (V-1)*n_expr
        else:
            x0 = np.r_[start_identity, np.concatenate(camera_start), fmm]
            camera_off = n_id
        nparam = len(x0)
        lower = np.full(nparam, -np.inf); upper = np.full(nparam, np.inf)
        lower[:n_id], upper[:n_id] = -3.0, 3.0
        if include_expression:
            lower[n_id:camera_off], upper[n_id:camera_off] = -3.0, 3.0
        for v in range(V):
            off = camera_off+6*v
            lower[off:off+3], upper[off:off+3] = -1.25, 1.25
            lower[off+3:off+5], upper[off+3:off+5] = -0.25, 0.25
            lower[off+5], upper[off+5] = 0.25, 2.0
        lower[-1], upper[-1] = 22.0, 85.0
        x_scale=np.full(nparam, 0.35, dtype=np.float64)
        if include_expression:
            x_scale[n_id:camera_off]=0.5
        for v in range(V):
            off=camera_off+6*v
            x_scale[off:off+3]=0.2
            x_scale[off+3:off+5]=0.01
            x_scale[off+5]=0.03
        x_scale[-1]=15.0

        def decode(p):
            alpha = p[:n_id]
            beta = np.zeros((V,n_expr), dtype=np.float64)
            if include_expression:
                beta[:-1] = p[n_id:camera_off].reshape(V-1,n_expr)
                beta[-1] = -beta[:-1].sum(axis=0)
            Rs=[]; ts=[]
            for v in range(V):
                off=camera_off+6*v
                Rs.append(Rotation.from_rotvec(p[off:off+3]).as_matrix())
                ts.append(p[off+3:off+6])
            return alpha,beta,np.asarray(Rs),np.asarray(ts),float(p[-1])

        def residual(p):
            alpha,beta,Rs,ts,fmm=decode(p)
            X=template+np.einsum("k,nkj->nj",alpha,id_by_point)
            r=np.empty((V,n,2),dtype=np.float64)
            for v in range(V):
                articulated=X+np.einsum("k,nkj->nj",beta[v],ex_by_point)
                cam=articulated@Rs[v].T+ts[v]
                zz=np.maximum(cam[:,2],1e-6)
                width,height=960.0,1280.0
                sw,sh=24.0,36.0
                fx,fy=fmm/sw*width,fmm/sh*height
                uv=np.column_stack((fx*cam[:,0]/zz+width/2,fy*cam[:,1]/zz+height/2))
                r[v]=(uv-observations[v])*weight_sqrt[v,:,None]
            return r.ravel()

        def jac(p):
            alpha,beta,Rs,ts,fmm=decode(p)
            X=template+np.einsum("k,nkj->nj",alpha,id_by_point)
            J=np.zeros((V*n*2,nparam),dtype=np.float64)
            eps=1e-6
            for v in range(V):
                articulated=X+np.einsum("k,nkj->nj",beta[v],ex_by_point)
                cam=articulated@Rs[v].T+ts[v]
                xx,yy,zz=cam[:,0],cam[:,1],np.maximum(cam[:,2],1e-6)
                width,height=960.0,1280.0
                sw,sh=24.0,36.0
                fx,fy=fmm/sw*width,fmm/sh*height
                Jp=np.zeros((n,2,3),dtype=np.float64)
                Jp[:,0,0]=fx/zz; Jp[:,0,2]=-fx*xx/(zz*zz)
                Jp[:,1,1]=fy/zz; Jp[:,1,2]=-fy*yy/(zz*zz)
                Jo=Jp@Rs[v]
                row=v*n*2
                for q in range(n_id):
                    J[row:row+2*n,q]=(np.einsum("nij,nj->ni",Jo,id_by_point[:,q])*weight_sqrt[v,:,None]).ravel()
                if include_expression:
                    for q in range(n_expr):
                        deriv=(np.einsum("nij,nj->ni",Jo,ex_by_point[:,q])*weight_sqrt[v,:,None]).ravel()
                        if v<V-1:
                            col=n_id+v*n_expr+q
                            J[row:row+2*n,col]=deriv
                        else:
                            for ev in range(V-1):
                                col=n_id+ev*n_expr+q
                                J[row:row+2*n,col]=-deriv
                cam_off=(n_id+(V-1)*n_expr if include_expression else n_id)+6*v
                # Derivative through the Rodrigues pose; only 3 small matrices
                # are finite-differenced, while shape/focal columns are exact.
                rot=Rotation.from_matrix(Rs[v]).as_rotvec()
                for q in range(3):
                    dr=np.zeros(3); dr[q]=eps
                    Rplus=Rotation.from_rotvec(rot+dr).as_matrix()
                    Rminus=Rotation.from_rotvec(rot-dr).as_matrix()
                    dp=(articulated@(Rplus-Rminus).T)/(2*eps)
                    dxy=np.einsum("nij,nj->ni",Jp,dp)
                    J[row:row+2*n,cam_off+q]=(dxy*weight_sqrt[v,:,None]).ravel()
                for q in range(3):
                    dxy=Jp[:,:,q]
                    J[row:row+2*n,cam_off+3+q]=(dxy*weight_sqrt[v,:,None]).ravel()
                dx=cam[:,0]/zz*width/sw
                dy=cam[:,1]/zz*height/sh
                J[row:row+2*n,-1]=np.column_stack((dx,dy)).ravel()*weight_sqrt[v].repeat(2)
            return J

        result=least_squares(residual,x0,jac=jac,bounds=(lower,upper),method="trf",
                             max_nfev=120,ftol=1e-8,xtol=1e-8,gtol=1e-8,x_scale=x_scale)
        alpha,beta,Rs,ts,fmm=decode(result.x)
        rss=float(np.dot(result.fun,result.fun))
        return {"alpha":alpha,"beta":beta,"Rs":Rs,"ts":ts,"fmm":fmm,
                "rss":rss,"nfev":int(result.nfev),"success":bool(result.success),
                "optimality":float(result.optimality),"status":int(result.status),
                "message":str(result.message)}

    focal0=float(np.mean([K[v,0,0]*24.0/960.0 for v in range(V)]))
    static=fit_model(False,identity0,Rs0,ts0,focal0)
    expr=fit_model(True,static["alpha"],static["Rs"],static["ts"],static["fmm"])
    nobs=2*V*n
    delta_bic=nobs*np.log(max(expr["rss"],1e-20)/max(static["rss"],1e-20))+(V-1)*n_expr*np.log(nobs)
    accepted=bool(delta_bic<0.0)
    neutral_alpha=expr["alpha"] if accepted else static["alpha"]
    neutral=template+np.einsum("k,nkj->nj",neutral_alpha,id_by_point)
    baseline=template+np.einsum("k,nkj->nj",static["alpha"],id_by_point)
    return neutral,{"expression_accepted":accepted,"delta_bic_expression_minus_static":float(delta_bic),
                    "rss_static_px2":static["rss"],"rss_expression_px2":expr["rss"],
                    "static_nfev":static["nfev"],"expression_nfev":expr["nfev"],
                    "static_success":static["success"],"expression_success":expr["success"],
                    "focal_mm":expr["fmm"],"identity_modes":int(n_id),
                    "expression_coefficients":expr["beta"].tolist()},baseline


def affine_expression_fit(xy5: np.ndarray, canonical: np.ndarray, basis: np.ndarray,
                          rigid_mask: np.ndarray, weights: np.ndarray | None = None):
    """Orthographic multi-view fit usable with uncalibrated selfie cameras.

    A per-view affine camera is estimated only from the rigid upper-face subset.
    Static 3D landmarks are then triangulated under those cameras. Four GNM
    expression coefficients per view are fitted jointly with a zero-mean gauge;
    BIC decides whether the extra 16 coefficients are supported. This is the
    research candidate intended for the real five-view OOF adapter.
    """
    V, n, _ = xy5.shape
    k = basis.shape[1]
    if weights is None:
        weights = np.ones((V, n), dtype=np.float64)
    cameras, offsets = estimate_rigid_upper_cameras(xy5, canonical, rigid_mask, weights)

    def point_solve(coeff):
        out = np.empty((n, 3), dtype=np.float64)
        for i in range(n):
            A = np.zeros((3, 3)); b = np.zeros(3)
            for v in range(V):
                M = cameras[v]
                q = np.einsum("k,kj->j", coeff[v], basis[i])
                target = xy5[v, i] - offsets[v] - M @ q
                W = max(float(weights[v, i]), 1e-8)
                A += W * M.T @ M
                b += W * M.T @ target
            out[i] = np.linalg.lstsq(A + 1e-8*np.eye(3), b, rcond=None)[0]
        return out

    base_coeff = np.zeros((V, k))
    baseline = point_solve(base_coeff)
    static_points = baseline.copy()
    static_rss = 0.0
    for v in range(V):
        r = baseline @ cameras[v].T + offsets[v] - xy5[v]
        static_rss += float(np.sum(weights[v, :, None] * r*r))

    # Solve all view coefficients jointly; the final view is minus the sum of
    # the first four to define the neutral-reference gauge.
    coeff = np.zeros((V, k))
    for _ in range(5):
        rows, rhs = [], []
        for v in range(V):
            B = np.einsum("ab,ikb->ika", cameras[v], basis).reshape(2*n, k)
            resid = (xy5[v] - offsets[v] - baseline @ cameras[v].T).reshape(-1)
            sw = np.repeat(np.sqrt(np.maximum(weights[v], 1e-8)), 2)
            block = np.zeros((2*n, (V-1)*k))
            if v < V-1:
                block[:, v*k:(v+1)*k] = B
            else:
                for q in range(k):
                    block[:, q::k] = -B[:, q:q+1]
            rows.append(block * sw[:, None]); rhs.append(resid * sw)
        design, target = np.vstack(rows), np.concatenate(rhs)
        c, *_ = np.linalg.lstsq(design, target, rcond=None)
        coeff[:-1] = c.reshape(V-1, k)
        coeff[-1] = -coeff[:-1].sum(axis=0)
        baseline = point_solve(coeff)

    expression_rss = 0.0
    for v in range(V):
        articulated = baseline + np.einsum("ikb,k->ib", basis, coeff[v])
        r = articulated @ cameras[v].T + offsets[v] - xy5[v]
        expression_rss += float(np.sum(weights[v, :, None] * r*r))
    nobs = V*n*2
    delta_bic = (nobs*np.log(max(expression_rss, 1e-20)/max(static_rss, 1e-20))
                 + (V-1)*k*np.log(nobs))
    accepted = bool(delta_bic < 0.0)
    neutral = baseline if accepted else static_points
    return neutral, {"delta_bic_expression_minus_static": float(delta_bic),
                     "expression_accepted": accepted, "rss_static_px2": static_rss,
                     "rss_expression_px2": expression_rss,
                     "coefficients": coeff.tolist(), "camera_upper_points": int(rigid_mask.sum())}, static_points


def estimate_rigid_upper_cameras(xy5: np.ndarray, canonical: np.ndarray,
                                 rigid_mask: np.ndarray, weights: np.ndarray):
    """Estimate orthographic view matrices from rank-3 rigid upper-face SfM."""
    V = xy5.shape[0]
    ids = np.flatnonzero(rigid_mask)
    w = np.maximum(weights[:, ids], 1e-8)
    means = np.sum(xy5[:, ids] * w[:, :, None], axis=1) / w.sum(axis=1)[:, None]
    centered = xy5[:, ids] - means[:, None, :]
    W = centered.transpose(0, 2, 1).reshape(2*V, len(ids))
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    root = np.diag(np.sqrt(np.maximum(S[:3], 1e-12)))
    Mhat = (U[:, :3] @ root).reshape(V, 2, 3)
    Xhat = (root @ Vt[:3]).T

    rows, targets = [], []
    def qrow(a, b):
        return [a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[0]*b[2]+a[2]*b[0],
                a[1]*b[1], a[1]*b[2]+a[2]*b[1], a[2]*b[2]]
    for m in Mhat:
        rows.extend([qrow(m[0],m[0]), qrow(m[1],m[1]), qrow(m[0],m[1])])
        targets.extend([1.0,1.0,0.0])
    q, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(targets), rcond=None)
    Q = np.array([[q[0],q[1],q[2]],[q[1],q[3],q[4]],[q[2],q[4],q[5]]])
    ev, evec = np.linalg.eigh((Q+Q.T)*0.5)
    G = evec @ np.diag(np.sqrt(np.maximum(ev,1e-8)))
    Xmetric = Xhat @ np.linalg.inv(G.T)
    canon = canonical[ids]
    pos = align_similarity(Xmetric, canon)
    neg = align_similarity(Xmetric*np.array([1.,1.,-1.]), canon)
    upper = pos if np.mean(np.sum((pos-canon)**2,axis=1)) <= np.mean(np.sum((neg-canon)**2,axis=1)) else neg
    cameras, offsets = [], []
    A = np.column_stack((upper, np.ones(len(upper))))
    for v in range(V):
        sw = np.sqrt(w[v])[:,None]
        sol, *_ = np.linalg.lstsq(A*sw, xy5[v,ids]*sw, rcond=None)
        cameras.append(sol[:3].T); offsets.append(sol[3])
    return np.asarray(cameras), np.asarray(offsets)


def align_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src-ms, dst-md
    U, S, Vt = np.linalg.svd(sc.T @ dc)
    D = np.diag([1.,1.,np.sign(np.linalg.det(Vt.T@U.T))])
    R = Vt.T @ D @ U.T
    scale = float(np.sum(S*np.diag(D))/max(np.sum(sc*sc),1e-12))
    return scale*(sc@R.T)+md


def estimate_pinhole_cameras(xy5: np.ndarray, model: dict[str, np.ndarray],
                             anchors: np.ndarray, rigid_mask: np.ndarray,
                             image_wh: tuple[int, int] | np.ndarray,
                             weights: np.ndarray | None = None,
                             fit_cx_offset: bool = False):
    """Fit shared focal, optional shared horizontal principal shift, identity, and poses."""
    image_wh = np.asarray(image_wh, dtype=np.float64)
    if image_wh.ndim == 1:
        image_wh = np.repeat(image_wh[None], VIEWS, axis=0)
    if weights is None:
        weights = np.ones(xy5.shape[:2], dtype=np.float64)
    ids = anchors[rigid_mask]
    w_rigid = np.maximum(weights[:, rigid_mask], 1e-8)
    template = model["template_vertex_positions"].astype(np.float64)[ids]
    # Fit all identity modes with a zero-centered Gaussian prior matching the
    # procedural GNM coefficient draw. The upper points provide the data term;
    # the prior stabilizes the weak tail modes without hiding them from the
    # generated subject distribution.
    active = np.arange(model["vertex_identity_basis"].shape[0])
    ib = model["vertex_identity_basis"][active][:, ids, :].astype(np.float64)
    yaw0 = np.deg2rad(np.array([-36, -18, 0, 18, 36], dtype=np.float64))
    x0 = [np.zeros(len(active))]
    for a in yaw0:
        x0.extend([Rotation.from_matrix(rot_y(a)).as_rotvec(), [0.0, 0.0, 0.62]])
    x0.append(np.array([50.0]))
    focal_index = len(np.concatenate([np.asarray(q, dtype=np.float64).reshape(-1) for q in x0])) - 1
    if fit_cx_offset:
        x0.append(np.array([0.0]))
    x0 = np.concatenate([np.asarray(q, dtype=np.float64).reshape(-1) for q in x0])
    lo = np.full_like(x0, -np.inf); hi = np.full_like(x0, np.inf)
    lo[:len(active)], hi[:len(active)] = -3.0, 3.0
    for v in range(VIEWS):
        off = len(active) + 6*v
        lo[off:off+3], hi[off:off+3] = -1.25, 1.25
        lo[off+3:off+5], hi[off+3:off+5] = -0.25, 0.25
        lo[off+5], hi[off+5] = 0.25, 2.0
    lo[focal_index], hi[focal_index] = 22.0, 85.0
    cx_index = len(x0)-1 if fit_cx_offset else None
    if fit_cx_offset:
        max_shift = 0.12 * float(np.max(image_wh[:, 0]))
        lo[cx_index], hi[cx_index] = -max_shift, max_shift

    def unpack(p):
        alpha = p[:len(active)]
        cams = []
        for v in range(VIEWS):
            off = len(active) + 6*v
            cams.append((Rotation.from_rotvec(p[off:off+3]).as_matrix(), p[off+3:off+6]))
        fmm = p[focal_index]
        cx_offset = float(p[cx_index]) if fit_cx_offset else 0.0
        Ks = []
        for width, height in image_wh:
            sensor_w, sensor_h = ((36.0,24.0) if width >= height else (24.0,36.0))
            Ks.append(np.array([[fmm/sensor_w*width, 0, width/2+cx_offset],
                                [0, fmm/sensor_h*height, height/2], [0,0,1]], dtype=np.float64))
        return alpha, cams, np.asarray(Ks), fmm, cx_offset

    def residual(p):
        alpha, cams, Ks, _, _ = unpack(p)
        points = template + np.einsum("k,kij->ij", alpha, ib)
        r = []
        for v, (R, t) in enumerate(cams):
            uv, _ = project(points, Ks[v], R, t)
            r.extend(((uv - xy5[v, rigid_mask]) * np.sqrt(w_rigid[v, :, None])).ravel())
        # MAP penalty: coefficient SD 0.35 matches the documented fresh-seed
        # synthetic identity draw; 1.2 px is the fixed detector-noise scale.
        r.extend((alpha * (1.2/0.35)).tolist())
        return np.asarray(r)

    def jac(p):
        alpha, cams, Ks, fmm, _ = unpack(p)
        points = template + np.einsum("k,kij->ij", alpha, ib)
        nres=VIEWS*len(ids)*2+len(active)
        J=np.zeros((nres,len(p)),dtype=np.float64)
        eps=1e-6
        for v,(R,t) in enumerate(cams):
            cam=points@R.T+t
            xx,yy,zz=cam[:,0],cam[:,1],np.maximum(cam[:,2],1e-6)
            K=Ks[v]
            Jp=np.zeros((len(ids),2,3),dtype=np.float64)
            Jp[:,0,0]=K[0,0]/zz;Jp[:,0,2]=-K[0,0]*xx/(zz*zz)
            Jp[:,1,1]=K[1,1]/zz;Jp[:,1,2]=-K[1,1]*yy/(zz*zz)
            Jo=Jp@R
            row=v*len(ids)*2
            for q in range(len(active)):
                deriv=np.einsum("nij,nj->ni",Jo,ib[q])*np.sqrt(w_rigid[v,:,None])
                J[row:row+2*len(ids),q]=deriv.ravel()
            off=len(active)+6*v
            rv=Rotation.from_matrix(R).as_rotvec()
            for q in range(3):
                dr=np.zeros(3);dr[q]=eps
                Rp=Rotation.from_rotvec(rv+dr).as_matrix();Rm=Rotation.from_rotvec(rv-dr).as_matrix()
                dp=points@(Rp-Rm).T/(2*eps)
                deriv=np.einsum("nij,nj->ni",Jp,dp)*np.sqrt(w_rigid[v,:,None])
                J[row:row+2*len(ids),off+q]=deriv.ravel()
            for q in range(3):
                J[row:row+2*len(ids),off+3+q]=(Jp[:,:,q]*np.sqrt(w_rigid[v,:,None])).ravel()
            width,height=image_wh[v]
            sw,sh=((36.0,24.0) if width>=height else (24.0,36.0))
            deriv=np.column_stack((cam[:,0]/zz*width/sw,cam[:,1]/zz*height/sh))
            J[row:row+2*len(ids),focal_index]=deriv.ravel()*np.sqrt(w_rigid[v]).repeat(2)
            if fit_cx_offset:
                J[row:row+2*len(ids),cx_index]=np.tile(
                    np.array([1.0,0.0]),len(ids))*np.sqrt(w_rigid[v]).repeat(2)
        J[VIEWS*len(ids)*2:,:len(active)]=np.eye(len(active))*(1.2/0.35)
        return J

    x_scale=np.full_like(x0,0.35)
    for v in range(VIEWS):
        off=len(active)+6*v;x_scale[off:off+3]=0.2;x_scale[off+3:off+5]=0.01;x_scale[off+5]=0.03
    x_scale[focal_index]=15.0
    if fit_cx_offset: x_scale[cx_index]=30.0
    fit = least_squares(residual, x0, jac=jac, bounds=(lo, hi), method="trf",
                        max_nfev=120, ftol=1e-9, xtol=1e-9, gtol=1e-9,
                        x_scale=x_scale)
    alpha, cams, Ks, fmm, cx_offset = unpack(fit.x)
    Rs = np.asarray([c[0] for c in cams]); ts = np.asarray([c[1] for c in cams])
    return Ks, Rs, ts, {"identity_modes": int(len(active)), "identity_coefficients": alpha.tolist(),
                       "focal_mm_estimate": float(fmm), "cx_offset_px": float(cx_offset),
                       "fit_rms_px": float(np.sqrt(np.mean(fit.fun[:VIEWS*len(ids)*2]**2))),
                       "nfev": int(fit.nfev), "success": bool(fit.success)}


def one_subject(model: dict[str, np.ndarray], rng: np.random.Generator,
                expression_stress: bool = True, with_occlusion: bool = True,
                solver: str = "affine", topology: str = "spatial256") -> dict:
    xyz = model["template_vertex_positions"].astype(np.float64)
    anchors = choose_anchors(model, rng, topology=topology)
    # Draw every GNM identity mode. Camera fitting estimates the leading 12
    # modes because the upper-anchor 3D observations cannot identify 253
    # independent coefficients; the omitted tail remains unseen test variation.
    active_id = np.arange(model["vertex_identity_basis"].shape[0])
    id_coef = rng.normal(0.0, 0.35, size=len(active_id))
    id_delta = np.einsum("k,kij->ij", id_coef,
                         model["vertex_identity_basis"][active_id].astype(np.float64))
    neutral = xyz + id_delta
    # Four leading lower-face GNM blendshapes create asymmetric transient
    # articulation. Coefficients are centered across the five images to define
    # the neutral gauge; independent draws remain unequal/asymmetric by view.
    full_basis = model["expression_basis"][EXPR_MODES][:, anchors, :].astype(np.float64)
    basis = np.moveaxis(full_basis, 0, 1)  # [landmark, mode, xyz]
    raw = rng.uniform(-1.15, 1.15, size=(VIEWS, len(EXPR_MODES))) if expression_stress else np.zeros((VIEWS, len(EXPR_MODES)))
    coeff = raw - raw.mean(axis=0, keepdims=True)
    K, Rs, ts, focal, yaw = camera_set(rng, (960, 1280))
    true_points = np.stack([neutral[anchors] + np.einsum("nkj,k->nj", basis, coeff[v])
                            for v in range(VIEWS)])
    obs = np.empty((VIEWS, len(anchors), 2), dtype=np.float64)
    visible = np.ones((VIEWS, len(anchors)), dtype=bool)
    noise_sigma = rng.uniform(0.7, 1.8)
    outlier_count = 0
    for v in range(VIEWS):
        obs[v], _ = project(true_points[v], K[v], Rs[v], ts[v])
        obs[v] += rng.normal(0.0, noise_sigma, obs[v].shape)
        if with_occlusion:
            visible[v] = rng.random(len(anchors)) > 0.07
            # M1 does not attempt occlusion rejection. Keep outliers explicitly
            # tagged and score both methods on common visible, non-outlier rows.
            nout = max(1, int(len(anchors) * 0.025))
            oi = rng.choice(len(anchors), nout, replace=False)
            obs[v, oi] += rng.normal(0.0, 8.0, (nout, 2))
            visible[v, oi] = False
            outlier_count += nout
    initial = triangulate_rays(obs, K, Rs, ts)
    camera_diag = None
    if solver == "pinhole_oracle":
        candidate, fit_info, baseline = expression_fit_variable_projection(obs, K, Rs, ts, basis)
    elif solver == "pinhole_estimated":
        Khat, Rhat, that, camera_info = estimate_pinhole_cameras(
            obs, model, anchors, xyz[anchors, 1] >= 0.245, (960, 1280))
        camera_diag = {
            "rotation_error_deg": [float(np.rad2deg((Rotation.from_matrix(Rhat[v] @ Rs[v].T)).magnitude())) for v in range(VIEWS)],
            "translation_error_mm": [float(np.linalg.norm(that[v]-ts[v])*1000) for v in range(VIEWS)],
            "focal_error_mm": float(camera_info["focal_mm_estimate"]-focal[0]),
        }
        candidate, fit_info, baseline = expression_fit_variable_projection(
            obs, Khat, Rhat, that, basis)
        fit_info["camera_fit"] = camera_info
    elif solver == "pinhole_joint":
        Khat, Rhat, that, camera_info = estimate_pinhole_cameras(
            obs, model, anchors, xyz[anchors, 1] >= 0.245, (960, 1280))
        identity0 = np.zeros(model["vertex_identity_basis"].shape[0], dtype=np.float64)
        identity0[:len(camera_info["identity_coefficients"])] = camera_info["identity_coefficients"]
        candidate, fit_info, baseline = joint_gnm_bundle_fit(
            obs, Khat, model, anchors, Rhat, that, identity0)
        fit_info["camera_fit"] = camera_info
    else:
        rigid_mask = xyz[anchors, 1] >= 0.245
        candidate, fit_info, baseline = affine_expression_fit(
            obs, xyz[anchors], basis, rigid_mask,
            np.ones((VIEWS, len(anchors)), dtype=np.float64))
    target = neutral[anchors]
    eval_mask = visible.all(axis=0)
    if eval_mask.sum() < 12:
        eval_mask[:] = True
    base_err = np.linalg.norm(baseline[eval_mask] - target[eval_mask], axis=1)
    cand_err = np.linalg.norm(candidate[eval_mask] - target[eval_mask], axis=1)
    ray_err = np.linalg.norm(initial[eval_mask] - target[eval_mask], axis=1)
    return {"ray_triangulation_rms_mm": float(np.sqrt(np.mean(ray_err**2))*1000),
            "baseline_rms_mm": float(np.sqrt(np.mean(base_err**2))*1000),
            "candidate_rms_mm": float(np.sqrt(np.mean(cand_err**2))*1000),
            "baseline_mean_mm": float(base_err.mean()*1000),
            "candidate_mean_mm": float(cand_err.mean()*1000),
            "eval_points": int(eval_mask.sum()), "anchors": int(len(anchors)),
            "noise_sigma_px": float(noise_sigma), "focal_mm": focal.tolist(),
            "yaw_deg": yaw.tolist(), "expression_coefficients": coeff.tolist(),
            "occlusion_or_outlier_count": int(outlier_count), "camera_diagnostics": camera_diag,
            "expression_coeff_rmse": (float(np.sqrt(np.mean((np.asarray(fit_info.get("coefficients", []))-coeff)**2)))
                                       if "coefficients" in fit_info else None),
            "fit": fit_info}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, default=20)
    parser.add_argument("--seed", type=lambda x: int(x, 0), default=None,
                        help="omit to draw a fresh cryptographic seed for every run")
    parser.add_argument("--no-occlusion", action="store_true")
    parser.add_argument("--solver", choices=("affine", "pinhole_oracle", "pinhole_estimated", "pinhole_joint"), default="affine")
    parser.add_argument("--topology", choices=("spatial256", "glr663"), default="spatial256")
    parser.add_argument("--neutral", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seed = args.seed if args.seed is not None else secrets.randbits(64)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    model = load_model(ASSET)
    rows = [one_subject(model, rng, not args.neutral, not args.no_occlusion, args.solver, args.topology)
            for _ in range(args.subjects)]
    elapsed = time.perf_counter() - t0
    base = np.array([x["baseline_rms_mm"] for x in rows])
    cand = np.array([x["candidate_rms_mm"] for x in rows])
    reduction = (base - cand) / np.maximum(base, 1e-12)
    result = {"experiment": f"M1_GNM_Synth_{args.solver}_expression_neutralizer",
              "solver": args.solver,
              "seed": seed, "subjects": args.subjects,
              "topology": args.topology,
              "glr_meta_sha256": str(model["glr_meta_sha256"]),
              "stress": "neutral" if args.neutral else "asymmetric transient expression",
              "occlusion_enabled": not args.no_occlusion,
              "asset": str(ASSET.relative_to(ROOT)).replace("\\", "/"),
              "asset_sha256": "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44",
              "vault_reads": VAULT_READ_COUNT,
              "baseline_rms_mean_mm": float(base.mean()),
              "candidate_rms_mean_mm": float(cand.mean()),
              "relative_rms_reduction": float((base.mean()-cand.mean())/max(base.mean(),1e-12)),
              "subject_reduction_median": float(np.median(reduction)),
              "subjects_improved_fraction": float(np.mean(cand < base)),
              "wall_clock_seconds": elapsed, "gpu_vram_mb": 0,
              "learned_parameter_count": 0, "candidate_fp16_kb": 0,
              "browser_ts_ms": None,
              "interpretation_limit": ("GNM-Synth only; pinhole_oracle receives exact synthetic intrinsics/extrinsics, pinhole_estimated fits focal/poses from upper-face correspondences then variable-projects expression, pinhole_joint refines all views with the full GNM identity/expression bases, and affine uses orthographic structure from motion; expression coefficients centered across five views; M1 does not reject occlusions; not RDF-232 or device evidence."),
              "per_subject": rows}
    assert VAULT_READ_COUNT == 0
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT / f"m1_gnm_synth_{stamp}_{seed:016x}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_subject"}, indent=2))
    print(f"result={out}")


if __name__ == "__main__":
    main()
