"""Fail early when official-model preprocessing dependencies are unavailable."""

import importlib
from importlib.metadata import PackageNotFoundError, version
import json


MODULES = ("torch", "torchvision", "timm", "facer")


def check() -> dict:
    missing = []
    versions = {}
    for name in MODULES:
        try:
            module = importlib.import_module(name)
        except Exception as error:  # pragma: no cover - environment-specific
            missing.append({"module": name, "error": str(error)})
            continue
        versions[name] = getattr(module, "__version__", "unknown")
        if name == "facer":
            try:
                versions["pyfacer_distribution"] = version("pyfacer")
            except PackageNotFoundError:
                raise RuntimeError("facer imported but pyfacer distribution metadata is missing")
    if missing:
        raise RuntimeError(json.dumps({"missing": missing}, indent=2))
    return {"modules": list(MODULES), "versions": versions}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
