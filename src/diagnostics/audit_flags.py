"""Environment flags controlling optional benchmark diagnostics."""

from __future__ import annotations


DEFAULT_DISABLED_AUDIT_ENV = {
    "KIN_AUDIT": "0",
    "TRANSFER_AUDIT": "0",
    "TRANSFER_IDENTITY_AUDIT": "0",
    "TRANSFER_MY_DECOMP": "0",
    "REMAP_ONLY_AUDIT": "0",
    "TRANSFER_VERBOSE": "0",
    "WRITE_LEVELSET_DIAG": "0",
}


AUDIT_FLAG_DESCRIPTIONS = {
    "KIN_AUDIT": "Compare predicted interface motion with the remeshed interface.",
    "TRANSFER_AUDIT": "Compare integral velocity quantities before and after transfer.",
    "TRANSFER_IDENTITY_AUDIT": "Run a same-mesh transfer baseline.",
    "TRANSFER_MY_DECOMP": "Decompose vertical momentum changes across remeshing.",
    "REMAP_ONLY_AUDIT": "Estimate geometry/remap effects without the full time step.",
    "TRANSFER_VERBOSE": "Print detailed interpolation fallback statistics.",
    "WRITE_LEVELSET_DIAG": "Write level-set and normal fields for ParaView inspection.",
}


def describe_audit_flags() -> str:
    """Return a human-readable description of available audit flags."""

    lines = []
    for name, description in AUDIT_FLAG_DESCRIPTIONS.items():
        default = DEFAULT_DISABLED_AUDIT_ENV.get(name, "")
        lines.append(f"{name}={default}: {description}")
    return "\n".join(lines)
