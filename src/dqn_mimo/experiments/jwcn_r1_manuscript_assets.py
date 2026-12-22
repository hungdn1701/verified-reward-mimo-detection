"""Evidence-bound views used by the revised JWCN manuscript."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


_RENDER_ROOT = Path("results/jwcn_r1/jwcn-r1-p0-v1/paper_assets/jwcn-r1-rp1-v1")
_ASSET_PATHS = {
    "ber_snr": "selected/figures/ber_snr.json",
    "core_mmse_comparison": "selected/tables/core_mmse_comparison.json",
    "crc_overhead_figure": "selected/figures/crc_overhead.json",
    "crc_overhead_table": "selected/tables/crc_overhead.json",
    "dynamic_load": "selected/figures/dynamic_load.json",
    "executed_work_by_load": "selected/figures/executed_work_by_load.json",
    "primary_v8_minus_mmse_tps": ("selected/tables/primary_v8_minus_mmse_tps.json"),
    "receiver_covariance_sensitivity": ("selected/figures/receiver_covariance_sensitivity.json"),
}
_CHANNEL_ORDER = {"rayleigh": 0, "umi_nlos": 1, "umi_los": 2}
_CRC_POLICY_PAIRS = {
    "dqn_crc6": "fixed_crc6_a0",
    "dqn_crc8": "fixed_crc8_a0",
    "dqn_v8": "fixed_v8_a0",
}


@dataclass(frozen=True)
class RenderedManuscriptAssets:
    """Verified selected assets and their analysis binding."""

    root: Path
    analysis_report_sha256: str
    selected_counts: dict[str, int]
    assets: dict[str, dict[str, Any]]


def load_rendered_manuscript_assets(repo_root: Path) -> RenderedManuscriptAssets:
    """Load selected assets only after checking their complete hash inventory."""
    root = Path(repo_root).resolve() / _RENDER_ROOT
    manifest_path = root / "artifact_manifest.json"
    manifest_digest_path = root / "artifact_manifest.json.sha256"
    manifest_digest = _read_detached_digest(
        manifest_digest_path, expected_filename=manifest_path.name
    )
    observed_manifest_digest = _sha256(manifest_path)
    if observed_manifest_digest != manifest_digest:
        raise ValueError(
            "paper-asset manifest SHA-256 mismatch: "
            f"expected {manifest_digest}, observed {observed_manifest_digest}"
        )

    manifest = _load_json(manifest_path)
    if manifest.get("complete") is not True:
        raise ValueError("paper-asset manifest is incomplete")
    entries = manifest.get("files")
    if not isinstance(entries, list) or len(entries) != int(manifest.get("file_count", -1)):
        raise ValueError("paper-asset manifest file count is inconsistent")
    for entry in entries:
        _verify_inventory_entry(root, entry)

    assets: dict[str, dict[str, Any]] = {}
    selected_counts: dict[str, int] = {}
    for asset_name, relative_path in _ASSET_PATHS.items():
        asset = _load_json(root / PurePosixPath(relative_path))
        if "selected_count" not in asset:
            raise ValueError(f"{asset_name} has no selected_count")
        assets[asset_name] = asset
        selected_counts[asset_name] = int(asset["selected_count"])

    analysis_digest = str(manifest.get("analysis_report_sha256", ""))
    if len(analysis_digest) != 64:
        raise ValueError("paper-asset manifest has an invalid analysis digest")
    return RenderedManuscriptAssets(
        root=root,
        analysis_report_sha256=analysis_digest,
        selected_counts=selected_counts,
        assets=assets,
    )


def build_primary_comparison_rows(
    rendered: RenderedManuscriptAssets,
) -> list[dict[str, Any]]:
    """Join all six primary DQN-minus-MMSE tests to reliability and work."""
    primary_rows = rendered.assets["primary_v8_minus_mmse_tps"]["rows"]
    core_rows = rendered.assets["core_mmse_comparison"]["rows"]
    core_index = {(_cell_key(row["cell"]), str(row["policy_id"])): row for row in core_rows}
    output: list[dict[str, Any]] = []
    for primary in primary_rows:
        cell = primary["cell"]
        key = _cell_key(cell)
        dqn = core_index[(key, "dqn_v8")]
        mmse = core_index[(key, "fixed_v8_a0")]
        turbo = core_index[(key, "fixed_v8_a4")]
        paired = primary["contrast"]["paired_interval"]
        multiplicity = primary["multiplicity"]
        test = primary["contrast"]["primary_test"]
        output.append(
            {
                "hypothesis_id": str(primary["hypothesis_id"]),
                **cell,
                "dqn_tps": _endpoint(dqn, "tps"),
                "dqn_tps_ci_low": float(primary["left"]["interval"]["lower"]),
                "dqn_tps_ci_high": float(primary["left"]["interval"]["upper"]),
                "fixed_mmse_tps": _endpoint(mmse, "tps"),
                "fixed_turbo3_tps": _endpoint(turbo, "tps"),
                "dqn_minus_mmse_tps": float(paired["observed_difference"]),
                "paired_ci_low": float(paired["lower"]),
                "paired_ci_high": float(paired["upper"]),
                "raw_p": float(test["p_value"]),
                "holm_p": float(multiplicity["adjusted_p"]),
                "holm_reject": bool(multiplicity["reject"]),
                "dqn_detector_calls": _endpoint(dqn, "mean_detector_calls_per_packet"),
                "fixed_mmse_detector_calls": _endpoint(mmse, "mean_detector_calls_per_packet"),
                "fixed_turbo3_detector_calls": _endpoint(turbo, "mean_detector_calls_per_packet"),
                "dqn_bp_iterations": _endpoint(dqn, "mean_bp_inner_iterations_per_packet"),
                "fixed_mmse_bp_iterations": _endpoint(mmse, "mean_bp_inner_iterations_per_packet"),
                "fixed_turbo3_bp_iterations": _endpoint(
                    turbo, "mean_bp_inner_iterations_per_packet"
                ),
            }
        )
    if len(output) != 6:
        raise ValueError(f"expected six primary comparisons, observed {len(output)}")
    return output


def build_crc_comparison_rows(
    rendered: RenderedManuscriptAssets,
) -> list[dict[str, Any]]:
    """Pair each learned CRC width with its matched Fixed-MMSE control."""
    source_rows = rendered.assets["crc_overhead_table"]["rows"]
    index = {(_cell_key(row["cell"]), str(row["policy_id"])): row for row in source_rows}
    dqn_rows = [row for row in source_rows if str(row["policy_id"]) in _CRC_POLICY_PAIRS]
    dqn_rows.sort(
        key=lambda row: (
            _CHANNEL_ORDER[str(row["cell"]["channel_model"])],
            float(row["cell"]["sigma2_e"]),
            int(row["block_layout"]["crc_bits"]),
        )
    )
    output: list[dict[str, Any]] = []
    for dqn in dqn_rows:
        fixed_policy_id = _CRC_POLICY_PAIRS[str(dqn["policy_id"])]
        fixed = index[(_cell_key(dqn["cell"]), fixed_policy_id)]
        dqn_bound = _false_accept_upper(dqn)
        fixed_bound = _false_accept_upper(fixed)
        layout = dqn["block_layout"]
        output.append(
            {
                **dqn["cell"],
                "crc_bits": int(layout["crc_bits"]),
                "data_bits": int(layout["data_bits"]),
                "payload_fraction_of_information": float(layout["payload_fraction_of_information"]),
                "dqn_policy_id": str(dqn["policy_id"]),
                "fixed_policy_id": fixed_policy_id,
                "dqn_payload_success": _endpoint(dqn, "data_payload_success_rate"),
                "dqn_vsr": _endpoint(dqn, "vsr"),
                "dqn_positive_reward_rate": _endpoint(dqn, "positive_reward_rate"),
                "dqn_false_accept_rate": _endpoint(dqn, "false_accept_data_rate"),
                "dqn_false_accept_upper_95": dqn_bound,
                "dqn_action_cost": _endpoint(dqn, "mean_action_cost_per_packet"),
                "dqn_bp_iterations": _endpoint(dqn, "mean_bp_inner_iterations_per_packet"),
                "fixed_payload_success": _endpoint(fixed, "data_payload_success_rate"),
                "fixed_vsr": _endpoint(fixed, "vsr"),
                "fixed_false_accept_rate": _endpoint(fixed, "false_accept_data_rate"),
                "fixed_false_accept_upper_95": fixed_bound,
                "fixed_action_cost": _endpoint(fixed, "mean_action_cost_per_packet"),
                "fixed_bp_iterations": _endpoint(fixed, "mean_bp_inner_iterations_per_packet"),
            }
        )
    if len(output) != 18:
        raise ValueError(f"expected 18 CRC comparisons, observed {len(output)}")
    return output


def format_primary_reliability_rows(rows: list[dict[str, Any]]) -> str:
    """Format all six reliability comparisons as LaTeX table rows."""
    lines = []
    for row in rows:
        delta = 100.0 * float(row["dqn_minus_mmse_tps"])
        lower = 100.0 * float(row["paired_ci_low"])
        upper = 100.0 * float(row["paired_ci_high"])
        lines.append(
            " & ".join(
                (
                    _channel_label(str(row["channel_model"])),
                    f"{float(row['sigma2_e']):.1f}",
                    _math(f"{100.0 * float(row['dqn_tps']):.2f}"),
                    _math(f"{100.0 * float(row['fixed_mmse_tps']):.2f}"),
                    _math(f"{100.0 * float(row['fixed_turbo3_tps']):.2f}"),
                    _math(f"{delta:+.3f}") + " [" + _math(f"{lower:+.3f}, {upper:+.3f}") + "]",
                    f"{float(row['holm_p']):.4f}",
                )
            )
            + " "
            + _latex_row_end()
        )
    return "\n".join(lines) + "\n"


def format_primary_work_rows(rows: list[dict[str, Any]]) -> str:
    """Format executed detector-call and BP-iteration counts."""
    lines = []
    for row in rows:
        lines.append(
            " & ".join(
                (
                    _channel_label(str(row["channel_model"])),
                    f"{float(row['sigma2_e']):.1f}",
                    _work_pair(row, "dqn"),
                    _work_pair(row, "fixed_mmse"),
                    _work_pair(row, "fixed_turbo3"),
                )
            )
            + " "
            + _latex_row_end()
        )
    return "\n".join(lines) + "\n"


def format_crc_table_rows(rows: list[dict[str, Any]]) -> str:
    """Format the 18 matched learned/fixed CRC controls."""
    lines = []
    for row in rows:
        lines.append(
            " & ".join(
                (
                    _channel_label(str(row["channel_model"])),
                    f"{float(row['sigma2_e']):.1f}",
                    f"{int(row['crc_bits'])}/{int(row['data_bits'])}",
                    f"{100.0 * float(row['payload_fraction_of_information']):.1f}",
                    _success_pair(row, "dqn"),
                    _false_accept_pair(row, "dqn"),
                    _success_pair(row, "fixed"),
                    _false_accept_pair(row, "fixed"),
                )
            )
            + " "
            + _latex_row_end()
        )
    return "\n".join(lines) + "\n"


def _verify_inventory_entry(root: Path, entry: Any) -> None:
    if not isinstance(entry, dict):
        raise ValueError("paper-asset inventory entry must be an object")
    relative = PurePosixPath(str(entry.get("path", "")))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"unsafe paper-asset path: {relative}")
    path = root / relative
    if not path.is_file():
        raise ValueError(f"paper-asset file is missing: {relative}")
    expected_bytes = int(entry.get("bytes", -1))
    observed_bytes = path.stat().st_size
    if observed_bytes != expected_bytes:
        raise ValueError(
            f"paper-asset byte mismatch for {relative}: "
            f"expected {expected_bytes}, observed {observed_bytes}"
        )
    expected_digest = str(entry.get("sha256", ""))
    observed_digest = _sha256(path)
    if observed_digest != expected_digest:
        raise ValueError(
            f"paper-asset SHA-256 mismatch for {relative}: "
            f"expected {expected_digest}, observed {observed_digest}"
        )


def _read_detached_digest(path: Path, *, expected_filename: str) -> str:
    fields = path.read_text(encoding="utf-8").strip().split()
    if len(fields) != 2 or fields[1] != expected_filename:
        raise ValueError(f"invalid detached digest format: {path}")
    digest = fields[0]
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"invalid detached SHA-256: {path}")
    return digest


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cell_key(cell: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(cell["channel_model"]),
        float(cell["sigma2_e"]),
        float(cell["snr_db"]),
        int(cell["n_tx"]),
        str(cell["covariance_mode"]),
    )


def _endpoint(row: dict[str, Any], endpoint: str) -> float:
    return float(row["endpoints"][endpoint]["point_estimate"])


def _false_accept_upper(row: dict[str, Any]) -> float:
    bound = row["exact_false_accept_bounds"]["false_accept_data_rate"]
    if "reported_upper_bound" in bound:
        return float(bound["reported_upper_bound"])
    return float(bound["upper"])


def _channel_label(channel: str) -> str:
    labels = {
        "rayleigh": "Rayleigh",
        "umi_nlos": "UMi NLOS",
        "umi_los": "UMi LOS",
    }
    return labels[channel]


def _latex_row_end() -> str:
    return chr(92) * 2


def _math(value: str) -> str:
    return "$" + value + "$"


def _work_pair(row: dict[str, Any], prefix: str) -> str:
    calls = float(row[f"{prefix}_detector_calls"])
    iterations = float(row[f"{prefix}_bp_iterations"])
    return _math(f"{calls:.2f}/{iterations:.2f}")


def _success_pair(row: dict[str, Any], prefix: str) -> str:
    payload = 100.0 * float(row[f"{prefix}_payload_success"])
    verified = 100.0 * float(row[f"{prefix}_vsr"])
    return _math(f"{payload:.2f}/{verified:.2f}")


def _false_accept_pair(row: dict[str, Any], prefix: str) -> str:
    rate = 100.0 * float(row[f"{prefix}_false_accept_rate"])
    upper = 100.0 * float(row[f"{prefix}_false_accept_upper_95"])
    return _math(f"{rate:.4f}/{upper:.4f}")
