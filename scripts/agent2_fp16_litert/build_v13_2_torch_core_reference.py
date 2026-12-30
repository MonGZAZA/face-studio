"""Build an independent CPU PyTorch reference for the v13.2 exported forward core.

Only the frozen checkpoint, browser tensor bundle and golden input supplement are
read. The protected v13.2 training source directory is never imported or read.
The output is the raw network mesh before the undocumented EIV/guard stages.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "agent2_fp16_litert"
READY = ROOT / "artifacts" / "cgf_v13_2_glr" / "READY_FOR_BROWSER"
CHECKPOINT = ROOT / "artifacts" / "cgf_v13_2_glr" / "CGF-v13.2-GLR-Frozen.pt"
SUPPLEMENT = ART / "v13_2_golden_inputs_supplement.json"
OUT = ART / "v13_2_torch_core_reference.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_tensor(value) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value), dtype=torch.float32, device="cpu")


def main() -> None:
    torch.set_num_threads(1)
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    bundle = ck["fold_bundles"][0]
    spec_doc = json.loads((READY / "tensor_spec.json").read_text(encoding="utf-8"))
    binary_path = READY / "cgf-net-v13.2-glr.bin"
    binary = binary_path.read_bytes()
    supplement = json.loads(SUPPLEMENT.read_text(encoding="utf-8"))
    state = bundle["model_state"]
    source: dict[str, np.ndarray] = {
        "x_mu": np.asarray(bundle["x_mu"], dtype=np.float32),
        "x_sd": np.asarray(bundle["x_sd"], dtype=np.float32),
        "U_rrr": np.asarray(bundle["U_rrr"], dtype=np.float32),
        "V_rrr": np.asarray(bundle["V_rrr"], dtype=np.float32),
        "b_rrr": np.asarray(bundle["b_rrr"], dtype=np.float32),
        "n_mu": np.asarray(bundle["n_mu"], dtype=np.float32),
        "n_sd": np.asarray(bundle["n_sd"], dtype=np.float32),
        "s_mu": np.asarray(bundle["s_mu"], dtype=np.float32),
        "s_sd": np.asarray(bundle["s_sd"], dtype=np.float32),
        "nasal_w": np.asarray(ck["nasal_w"], dtype=np.float32),
    }
    source.update({f"net.{name}": value.detach().cpu().numpy().astype(np.float32)
                   for name, value in state.items()})

    weights: dict[str, torch.Tensor] = {}
    tensor_checks = []
    view = memoryview(binary)
    for item in spec_doc["tensors"]:
        name = item["name"]
        if name not in source:
            raise ValueError(f"tensor {name} is missing from the frozen checkpoint")
        checkpoint_half = source[name].astype(np.float16).astype(np.float32).reshape(-1)
        exported = np.frombuffer(view[item["byteOffset"]:item["byteOffset"] + item["byteLength"]], dtype="<f2").astype(np.float32)
        if checkpoint_half.shape != exported.shape or not np.array_equal(checkpoint_half, exported):
            raise ValueError(f"exported Float16 tensor does not match checkpoint tensor: {name}")
        tensor = torch.from_numpy(exported.copy())
        is_matrix = (name in {"U_rrr", "V_rrr", "net.gauge_u", "net.gauge_v"}
                     or name.endswith(".weight"))
        weights[name] = tensor.reshape(item["shape"]) if is_matrix else tensor.reshape(-1)
        tensor_checks.append(name)

    def t(name: str) -> torch.Tensor:
        return weights[name]

    results = []
    for sample in supplement["samples"]:
        x = cpu_tensor(sample["xGeom"])
        sh9 = cpu_tensor(sample["sh9Summary"])
        x0 = cpu_tensor(sample["x0CmFlat"]).reshape(468, 3)
        x_norm = torch.clamp((x - t("x_mu")) / t("x_sd"), -6.0, 6.0)
        z = x_norm @ t("U_rrr")
        n_norm = torch.clamp((x[2652:2668] - t("n_mu")) / t("n_sd"), -5.0, 5.0)
        s_norm = torch.clamp((sh9 - t("s_mu")) / t("s_sd"), -5.0, 5.0)

        phys_in = torch.cat((z, n_norm, s_norm))
        hidden = F.gelu(F.linear(phys_in, t("net.res_phys.0.weight"), t("net.res_phys.0.bias")), approximate="none")
        dz = F.linear(hidden, t("net.res_phys.3.weight"), t("net.res_phys.3.bias"))
        z_rrr = z + dz
        physical = z_rrr @ t("V_rrr") + t("b_rrr")

        nasal_in = torch.cat((n_norm, s_norm))
        nasal_hidden = F.gelu(F.linear(nasal_in, t("net.nasal_head.0.weight"), t("net.nasal_head.0.bias")), approximate="none")
        nasal_raw = F.linear(nasal_hidden, t("net.nasal_head.2.weight"), t("net.nasal_head.2.bias"))
        nasal_delta = 0.55 * torch.tanh(nasal_raw)

        gauge_latent = (z @ t("net.gauge_u")) @ t("net.gauge_v")
        gate_hidden = F.gelu(F.linear(x[2668:2676], t("net.alpha_gate.0.weight"), t("net.alpha_gate.0.bias")), approximate="none")
        alpha = torch.sigmoid(F.linear(gate_hidden, t("net.alpha_gate.2.weight"), t("net.alpha_gate.2.bias")))[0]
        mesh = x0 + physical.reshape(468, 3) + alpha * gauge_latent.reshape(468, 3) + t("nasal_w").reshape(468, 1) * nasal_delta.reshape(1, 3)
        results.append({
            "subjectId": sample["subjectId"],
            "alphaGauge": float(alpha),
            "zRrr": z_rrr.tolist(),
            "nasalDelta": nasal_delta.tolist(),
            "rawMeshCmFlat": mesh.reshape(-1).tolist(),
        })

    output = {
        "method": "independent torch.nn.functional reference, CPU only, exact GELU, Float16-export weights promoted to Float32",
        "outputStage": "raw network output before EIV tip calibration and localized zero-flip guard",
        "checkpointSha256": sha256(CHECKPOINT),
        "modelBundleSha256": sha256(binary_path),
        "tensorCountVerifiedAgainstCheckpoint": len(tensor_checks),
        "verifiedTensorNames": tensor_checks,
        "device": "cpu",
        "cudaOperationsInvoked": False,
        "samples": results,
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "tensors": len(tensor_checks),
                      "subjects": len(results), "device": "cpu", "cudaOperationsInvoked": False}))


if __name__ == "__main__":
    main()
