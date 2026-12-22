#!/usr/bin/env python3
"""Generate hash-bound figures and LaTeX rows for the revised JWCN manuscript."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dqn_mimo.experiments.jwcn_r1_manuscript_assets import (  # noqa: E402
    RenderedManuscriptAssets,
    build_crc_comparison_rows,
    build_primary_comparison_rows,
    format_crc_table_rows,
    format_primary_reliability_rows,
    format_primary_work_rows,
    load_rendered_manuscript_assets,
)
from dqn_mimo.experiments.provenance import git_state  # noqa: E402


FIGURE_PATHS = (
    Path("paper/figures/fig2_jwcn_ber_snr.pdf"),
    Path("paper/figures/fig3_jwcn_covariance_sensitivity.pdf"),
    Path("paper/figures/fig4_jwcn_dynamic_load.pdf"),
    Path("paper/figures/fig5_jwcn_crc_false_accept.pdf"),
    Path("paper/figures/fig6_jwcn_work_by_load.pdf"),
)
TABLE_PATHS = (
    Path("paper/generated/jwcn_primary_reliability_rows.tex"),
    Path("paper/generated/jwcn_primary_work_rows.tex"),
    Path("paper/generated/jwcn_crc_rows.tex"),
)
MANIFEST_PATH = Path("paper/generated/jwcn_manuscript_assets_manifest.json")
MANIFEST_DIGEST_PATH = Path("paper/generated/jwcn_manuscript_assets_manifest.json.sha256")
CHANNELS = (
    ("rayleigh", "Rayleigh"),
    ("umi_nlos", "UMi NLOS"),
    ("umi_los", "UMi LOS"),
)
POLICIES = {
    "dqn_v8": ("DQN-V8", "#0072B2", "o"),
    "dqn_load_mixed": ("DQN-Load", "#0072B2", "o"),
    "fixed_v8_a0": ("Fixed MMSE", "#D55E00", "s"),
    "fixed_v8_a4": ("Fixed Turbo-3", "#009E73", "^"),
}
PDF_METADATA = {
    "Creator": "generate_jwcn_r1_manuscript_assets.py",
    "CreationDate": None,
    "ModDate": None,
}


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the complete hash inventory and prepare the revised JWCN "
            "manuscript assets. The default is read-only."
        )
    )
    parser.add_argument(
        "--write-assets",
        action="store_true",
        help=(
            "Write five PDF figures, three LaTeX row files, and a SHA-256 "
            "manifest. Existing destinations are never overwritten."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_arguments(argv)
    source_commit, dirty = git_state(REPO_ROOT)
    if dirty:
        raise RuntimeError("JWCN manuscript asset generation requires a clean source repository")
    rendered = load_rendered_manuscript_assets(REPO_ROOT)
    primary_rows = build_primary_comparison_rows(rendered)
    crc_rows = build_crc_comparison_rows(rendered)

    written: list[Path] = []
    manifest_digest = None
    if args.write_assets:
        written, manifest_digest = _write_assets(
            rendered,
            primary_rows=primary_rows,
            crc_rows=crc_rows,
            source_commit=source_commit,
        )

    rejected = [row for row in primary_rows if row["holm_reject"]]
    summary = {
        "analysis_report_sha256": rendered.analysis_report_sha256,
        "generator_source_commit": source_commit,
        "selected_counts": rendered.selected_counts,
        "primary_hypothesis_count": len(primary_rows),
        "holm_reject_count": len(rejected),
        "holm_rejected_hypotheses": [
            {
                "hypothesis_id": row["hypothesis_id"],
                "dqn_minus_mmse_tps": row["dqn_minus_mmse_tps"],
            }
            for row in rejected
        ],
        "crc_comparison_count": len(crc_rows),
        "write_requested": bool(args.write_assets),
        "planned_paths": [
            path.as_posix()
            for path in (*FIGURE_PATHS, *TABLE_PATHS, MANIFEST_PATH, MANIFEST_DIGEST_PATH)
        ],
        "written_paths": [path.relative_to(REPO_ROOT).as_posix() for path in written],
        "manifest_sha256": manifest_digest,
        "complete": True,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _write_assets(
    rendered: RenderedManuscriptAssets,
    *,
    primary_rows: list[dict[str, Any]],
    crc_rows: list[dict[str, Any]],
    source_commit: str,
) -> tuple[list[Path], str]:
    targets = [
        *(REPO_ROOT / path for path in FIGURE_PATHS),
        *(REPO_ROOT / path for path in TABLE_PATHS),
        REPO_ROOT / MANIFEST_PATH,
        REPO_ROOT / MANIFEST_DIGEST_PATH,
    ]
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite JWCN manuscript assets: "
            + ", ".join(path.relative_to(REPO_ROOT).as_posix() for path in existing)
        )

    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    _write_new_text(
        REPO_ROOT / TABLE_PATHS[0],
        format_primary_reliability_rows(primary_rows),
    )
    _write_new_text(
        REPO_ROOT / TABLE_PATHS[1],
        format_primary_work_rows(primary_rows),
    )
    _write_new_text(REPO_ROOT / TABLE_PATHS[2], format_crc_table_rows(crc_rows))

    _configure_matplotlib()
    _plot_ber_snr(rendered, REPO_ROOT / FIGURE_PATHS[0])
    _plot_covariance_sensitivity(rendered, REPO_ROOT / FIGURE_PATHS[1])
    _plot_dynamic_load(rendered, REPO_ROOT / FIGURE_PATHS[2])
    _plot_crc_false_accept(crc_rows, REPO_ROOT / FIGURE_PATHS[3])
    _plot_work_by_load(rendered, REPO_ROOT / FIGURE_PATHS[4])

    payload_paths = [REPO_ROOT / path for path in (*FIGURE_PATHS, *TABLE_PATHS)]
    inventory = [
        {
            "path": path.relative_to(REPO_ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(payload_paths)
    ]
    render_manifest = rendered.root / "artifact_manifest.json"
    manifest = {
        "schema_version": 1,
        "run_kind": "jwcn_r1_manuscript_asset_manifest",
        "analysis_report_sha256": rendered.analysis_report_sha256,
        "rendered_selection_manifest_sha256": _sha256(render_manifest),
        "generator_source_commit": source_commit,
        "file_count": len(inventory),
        "files": inventory,
        "manual_numeric_transcription_used": False,
        "complete": True,
    }
    manifest_path = REPO_ROOT / MANIFEST_PATH
    _write_new_text(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    manifest_digest = _sha256(manifest_path)
    _write_new_text(
        REPO_ROOT / MANIFEST_DIGEST_PATH,
        f"{manifest_digest}  {manifest_path.name}\n",
    )
    return [*payload_paths, manifest_path, REPO_ROOT / MANIFEST_DIGEST_PATH], manifest_digest


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "font.family": "serif",
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linewidth": 0.6,
        }
    )


def _plot_ber_snr(rendered: RenderedManuscriptAssets, output: Path) -> None:
    rows = rendered.assets["ber_snr"]["rows"]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for policy_id in ("dqn_v8", "fixed_v8_a0", "fixed_v8_a4"):
        label, color, marker = POLICIES[policy_id]
        policy_rows = sorted(
            (row for row in rows if row["policy_id"] == policy_id),
            key=lambda row: float(row["cell"]["snr_db"]),
        )
        x = np.array([float(row["cell"]["snr_db"]) for row in policy_rows])
        endpoint_rows = [row["endpoints"]["coded_ber"] for row in policy_rows]
        y = np.array([float(endpoint["point_estimate"]) for endpoint in endpoint_rows])
        lower = np.array(
            [max(float(endpoint["interval"]["lower"]), 1.0e-6) for endpoint in endpoint_rows]
        )
        upper = np.array([float(endpoint["interval"]["upper"]) for endpoint in endpoint_rows])
        ax.plot(x, y, color=color, marker=marker, linewidth=1.4, markersize=4, label=label)
        ax.fill_between(x, lower, upper, color=color, alpha=0.10, linewidth=0)
    ax.axvspan(10.0, 15.5, color="#999999", alpha=0.10)
    ax.axvline(10.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.text(12.8, 0.035, "SNR extrapolation", ha="center", color="#555555", fontsize=7)
    ax.set_yscale("log")
    ax.set_xlim(-5.5, 15.5)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Coded BER")
    ax.legend(frameon=False, ncol=1)
    fig.tight_layout()
    fig.savefig(output, metadata=PDF_METADATA)
    plt.close(fig)


def _plot_covariance_sensitivity(rendered: RenderedManuscriptAssets, output: Path) -> None:
    contrasts = rendered.assets["receiver_covariance_sensitivity"]["paired_contrasts"]
    descriptors = (
        ("colored_minus_diagonal", "Colored minus diagonal"),
        ("scalar_minus_diagonal", "Scalar-white minus diagonal"),
    )
    cells = [(channel, sigma) for channel, _ in CHANNELS for sigma in (0.1, 1.0)]
    labels = [f"{title}\n{sigma:.1f}" for channel, title in CHANNELS for sigma in (0.1, 1.0)]
    offsets = {"dqn_v8": -0.18, "fixed_v8_a0": 0.0, "fixed_v8_a4": 0.18}
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.35), sharey=True)
    for ax, (descriptor, title) in zip(axes, descriptors):
        for policy_id in ("dqn_v8", "fixed_v8_a0", "fixed_v8_a4"):
            policy_label, color, marker = POLICIES[policy_id]
            selected = []
            for channel, sigma in cells:
                matches = [
                    row
                    for row in contrasts
                    if row["descriptor"] == descriptor
                    and row["policy_id"] == policy_id
                    and row["left_cell"]["channel_model"] == channel
                    and float(row["left_cell"]["sigma2_e"]) == sigma
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"expected one covariance contrast for {descriptor}, "
                        f"{policy_id}, {channel}, {sigma}"
                    )
                selected.append(matches[0]["endpoints"]["tps"]["paired_interval"])
            means = np.array(
                [100.0 * float(interval["observed_difference"]) for interval in selected]
            )
            lower = np.array([100.0 * float(interval["lower"]) for interval in selected])
            upper = np.array([100.0 * float(interval["upper"]) for interval in selected])
            x = np.arange(len(cells), dtype=float) + offsets[policy_id]
            errors = np.vstack((np.maximum(means - lower, 0.0), np.maximum(upper - means, 0.0)))
            ax.errorbar(
                x,
                means,
                yerr=errors,
                color=color,
                marker=marker,
                linestyle="none",
                capsize=2,
                markersize=4,
                linewidth=0.9,
                label=policy_label,
            )
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(np.arange(len(cells)), labels)
        ax.set_title(title)
    axes[0].set_ylabel("TPS difference (percentage points)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.text(
        0.5,
        -0.01,
        "Channel and CSI-error variance; bars are descriptive 95% episode-cluster intervals",
        ha="center",
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output, metadata=PDF_METADATA)
    plt.close(fig)


def _plot_dynamic_load(rendered: RenderedManuscriptAssets, output: Path) -> None:
    rows = rendered.assets["dynamic_load"]["rows"]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.0), sharex=True, sharey=True)
    policy_ids = ("dqn_load_mixed", "dqn_v8", "fixed_v8_a0", "fixed_v8_a4")
    dqn_v8_style = ("DQN-V8", "#CC79A7", "D")
    for row_index, sigma in enumerate((0.1, 1.0)):
        for column_index, (channel, title) in enumerate(CHANNELS):
            ax = axes[row_index, column_index]
            for policy_id in policy_ids:
                label, color, marker = (
                    dqn_v8_style if policy_id == "dqn_v8" else POLICIES[policy_id]
                )
                selected = sorted(
                    (
                        row
                        for row in rows
                        if row["policy_id"] == policy_id
                        and row["cell"]["channel_model"] == channel
                        and float(row["cell"]["sigma2_e"]) == sigma
                    ),
                    key=lambda row: int(row["cell"]["n_tx"]),
                )
                x = np.array([int(row["cell"]["n_tx"]) for row in selected])
                endpoints = [row["endpoints"]["tps"] for row in selected]
                y = np.array([100.0 * float(endpoint["point_estimate"]) for endpoint in endpoints])
                lower = np.array(
                    [100.0 * float(endpoint["interval"]["lower"]) for endpoint in endpoints]
                )
                upper = np.array(
                    [100.0 * float(endpoint["interval"]["upper"]) for endpoint in endpoints]
                )
                errors = np.vstack((np.maximum(y - lower, 0.0), np.maximum(upper - y, 0.0)))
                ax.errorbar(
                    x,
                    y,
                    yerr=errors,
                    label=label,
                    color=color,
                    marker=marker,
                    linewidth=1.1,
                    markersize=3.5,
                    capsize=1.5,
                )
            ax.axvline(6, color="#777777", linestyle=":", linewidth=0.8)
            ax.set_title(f"{title}, CSI variance {sigma:.1f}")
            ax.set_xticks((4, 6, 8, 12))
            ax.set_ylim(-2.0, 102.0)
            if row_index == 1:
                ax.set_xlabel("Active users K")
            if column_index == 0:
                ax.set_ylabel("TPS (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.text(
        0.515, 0.055, "Dotted line: K=6 held out from mixed-load training", ha="center", fontsize=7
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(output, metadata=PDF_METADATA)
    plt.close(fig)


def _plot_crc_false_accept(crc_rows: list[dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.9), sharey=True)
    sigma_styles = {
        0.1: ("CSI variance 0.1", "#0072B2", "o"),
        1.0: ("CSI variance 1.0", "#D55E00", "s"),
    }
    for ax, (channel, title) in zip(axes, CHANNELS):
        for sigma, (label, color, marker) in sigma_styles.items():
            selected = sorted(
                (
                    row
                    for row in crc_rows
                    if row["channel_model"] == channel and float(row["sigma2_e"]) == sigma
                ),
                key=lambda row: int(row["crc_bits"]),
            )
            x = np.array([int(row["crc_bits"]) for row in selected])
            y = np.array([100.0 * float(row["dqn_false_accept_upper_95"]) for row in selected])
            ax.plot(
                x,
                y,
                color=color,
                marker=marker,
                linewidth=1.3,
                markersize=4,
                label=label,
            )
        ax.set_yscale("log")
        ax.set_xticks((6, 8, 16), ("6\n18 data", "8\n16 data", "16\n8 data"))
        ax.set_title(title)
        ax.set_xlabel("CRC bits / user-data bits")
        ax.set_ylim(0.015, 2.0)
    axes[0].set_ylabel("Maximum per-seed 95% upper bound (%)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, metadata=PDF_METADATA)
    plt.close(fig)


def _plot_work_by_load(rendered: RenderedManuscriptAssets, output: Path) -> None:
    rows = rendered.assets["executed_work_by_load"]["rows"]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.0), sharex=True)
    policy_ids = ("dqn_load_mixed", "fixed_v8_a0", "fixed_v8_a4")
    for row_index, sigma in enumerate((0.1, 1.0)):
        for column_index, (channel, title) in enumerate(CHANNELS):
            ax = axes[row_index, column_index]
            for policy_id in policy_ids:
                label, color, marker = POLICIES[policy_id]
                selected = sorted(
                    (
                        row
                        for row in rows
                        if row["policy_id"] == policy_id
                        and row["cell"]["channel_model"] == channel
                        and float(row["cell"]["sigma2_e"]) == sigma
                    ),
                    key=lambda row: int(row["cell"]["n_tx"]),
                )
                x = np.array([int(row["cell"]["n_tx"]) for row in selected])
                bp = np.array(
                    [
                        float(
                            row["endpoints"]["mean_bp_inner_iterations_per_packet"][
                                "point_estimate"
                            ]
                        )
                        for row in selected
                    ]
                )
                calls = np.array(
                    [
                        float(row["endpoints"]["mean_detector_calls_per_packet"]["point_estimate"])
                        for row in selected
                    ]
                )
                ax.plot(
                    x,
                    bp,
                    color=color,
                    marker=marker,
                    linestyle="-",
                    linewidth=1.2,
                    markersize=3.5,
                )
                ax.plot(
                    x,
                    calls,
                    color=color,
                    marker=marker,
                    markerfacecolor="none",
                    linestyle="--",
                    linewidth=1.0,
                    markersize=3.5,
                )
            ax.axvline(6, color="#777777", linestyle=":", linewidth=0.8)
            ax.set_title(f"{title}, CSI variance {sigma:.1f}")
            ax.set_xticks((4, 6, 8, 12))
            ax.set_ylim(bottom=0.0)
            if row_index == 1:
                ax.set_xlabel("Active users K")
            if column_index == 0:
                ax.set_ylabel("Executed count per packet")
    policy_handles = [
        Line2D(
            [0],
            [0],
            color=POLICIES[policy_id][1],
            marker=POLICIES[policy_id][2],
            linewidth=1.2,
            label=POLICIES[policy_id][0],
        )
        for policy_id in policy_ids
    ]
    metric_handles = [
        Line2D([0], [0], color="black", linestyle="-", label="BP inner iterations"),
        Line2D([0], [0], color="black", linestyle="--", label="Detector calls"),
    ]
    fig.legend(
        policy_handles + metric_handles,
        [handle.get_label() for handle in policy_handles + metric_handles],
        loc="lower center",
        ncol=5,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output, metadata=PDF_METADATA)
    plt.close(fig)


def _write_new_text(path: Path, value: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
