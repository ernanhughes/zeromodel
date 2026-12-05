"""CAC read-only adapter for zeromodel (CAC-05B adoption).

Composes the shared `cultivation` SDK over the repository's static
`cultivation-app.json`. It exposes the declared manifest and health without
importing zeromodel internals, reading private data, starting a service or calling
a model.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SDK = Path(os.environ.get("CULTIVATION_SDK", r"C:\Projects\cultivation\src"))
if SDK.is_dir() and str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from cultivation import CultivationAdapter, STANDARD_OPERATIONS, load_manifest  # noqa: E402

MANIFEST = load_manifest(HERE / "cultivation-app.json")


def _health() -> dict[str, Any]:
    return dict(MANIFEST["health"])


def _activity() -> dict[str, Any]:
    return dict(MANIFEST.get("activity") or {"active_operations": [], "queued_work": 0})


def _metrics() -> dict[str, Any]:
    return dict(MANIFEST.get("quality") or {"measures": []})


def _problems() -> dict[str, Any]:
    return {
        "problems": list((MANIFEST.get("health") or {}).get("problems") or []),
        "needs": dict(MANIFEST.get("needs") or {}),
        "dependencies": list((MANIFEST.get("health") or {}).get("dependencies") or []),
    }


class ZeromodelAdapter(CultivationAdapter):
    def __init__(self) -> None:
        app = MANIFEST["application"]
        super().__init__(
            app_id=app["id"],
            name=app["name"],
            version=app["version"],
            kind=app["kind"],
            category=app["category"],
            purpose=app["purpose"],
            purpose_authority=app["purpose_authority"],
            owner=app["owner"],
            repository=app.get("repository"),
            participation_level=app["participation_level"],
            participation_basis=app.get("participation_basis", "declared"),
            providers={
                "health": _health,
                "activity": _activity,
                "metrics": _metrics,
                "problems": _problems,
            },
        )
        source = MANIFEST.get("source") or {}
        self.set_source(
            revision=str(source.get("revision") or "unknown"),
            branch=str(source.get("branch") or "unknown"),
            dirty=bool(source.get("dirty")),
        )

    def capabilities(self) -> dict[str, Any]:
        return {"capabilities": MANIFEST["capabilities"], "standard_operations": list(STANDARD_OPERATIONS)}

    def contract(self) -> dict[str, Any]:
        return {
            "cac_version": MANIFEST["cac_version"],
            "standard_operations": list(STANDARD_OPERATIONS),
            "health_dimensions": list((MANIFEST.get("health") or {}).get("dimensions", {}).keys()),
            "manifest": MANIFEST,
        }


if __name__ == "__main__":
    raise SystemExit(ZeromodelAdapter().run_cac_cli(sys.argv[1:]))
