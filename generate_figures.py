# -*- coding: utf-8 -*-
"""Generate every figure referenced by README.md.

Usage:
    python generate_figures.py
    python generate_figures.py --data-dir C:/path/to/data

The script expects these files:
    shield_15000.npy
    shield_15000_meta.csv
    shotgather_56_vy.npy
    shotgather_56_meta.csv
    seisinvnet_56.npy
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


FAMILIES = [
    ("水平地层", "horizontal_strata"),
    ("褶皱地层", "folded_strata"),
    ("低速夹层", "low_velocity_interlayer"),
    ("高速夹层", "high_velocity_interlayer"),
    ("充填空洞", "filled_cavity"),
    ("孤石群", "boulder_cluster"),
    ("零散孤石", "scattered_boulders"),
    ("起伏基岩", "undulating_bedrock"),
]

AMPLITUDE_LIMIT = 3.0e-7
VELOCITY_LIMIT = (160.0, 1300.0)
REPRESENTATIVE_SHOTS = [0, 10, 19, 29]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the complete SurfFWI README figure set."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing the velocity, shot-gather, and inversion files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "fig",
        help="Output directory (default: ./fig).",
    )
    parser.add_argument("--dpi", type=int, default=180, help="PNG output DPI.")
    return parser.parse_args()


def find_data_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        data_dir = explicit.expanduser().resolve()
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Data directory does not exist: {data_dir}")
        return data_dir

    root = Path(__file__).resolve().parent
    candidates = [root / "data", root, root.parent / "velocity_model"]
    required = "shield_15000.npy"
    for candidate in candidates:
        if (candidate / required).is_file():
            return candidate.resolve()

    searched = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "Could not find shield_15000.npy. Pass --data-dir explicitly. "
        f"Searched:\n{searched}"
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def grouped_rows(
    rows: list[dict[str, str]],
) -> dict[str, list[tuple[int, dict[str, str]]]]:
    groups: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    for position, row in enumerate(rows):
        groups[row["family"]].append((position, row))
    return groups


def evenly_spaced(items: list[int], count: int) -> list[int]:
    if len(items) <= count:
        return items
    positions = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[position] for position in positions]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def draw_family_figures(
    velocity: np.ndarray,
    velocity_rows: list[dict[str, str]],
    out_dir: Path,
    dpi: int,
) -> None:
    groups = grouped_rows(velocity_rows)
    for family, slug in FAMILIES:
        family_rows = groups.get(family, [])
        if not family_rows:
            raise ValueError(f"Family not found in velocity metadata: {family}")

        positions = evenly_spaced(list(range(len(family_rows))), 5)
        selected = [family_rows[position] for position in positions]

        fig, axes = plt.subplots(1, 5, figsize=(13.0, 3.15), dpi=dpi)
        fig.subplots_adjust(left=0.035, right=0.985, top=0.80, bottom=0.20, wspace=0.08)
        image = None
        for panel, (_, row) in enumerate(selected):
            array_index = int(row["index"])   # index 即数组行号 (global_index 已与 index 一致)
            axes[panel].imshow(
                velocity[array_index],
                cmap="turbo",
                vmin=VELOCITY_LIMIT[0],
                vmax=VELOCITY_LIMIT[1],
                interpolation="nearest",
                aspect="auto",
            )
            axes[panel].set_xticks([])
            axes[panel].set_yticks([])
            axes[panel].set_title(
                f"局部 {int(row['index'])}  |  {int(row.get('n_layers', 0))} 层",
                fontsize=9,
                pad=4,
            )
            image = axes[panel].images[0]

        fig.suptitle(f"{family}模型家族示例", fontsize=15, fontweight="bold", y=0.97)
        cax = fig.add_axes([0.26, 0.075, 0.48, 0.035])
        colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
        colorbar.set_label("横波速度 Vs (m/s)", fontsize=9, labelpad=3)
        colorbar.ax.tick_params(labelsize=8, length=2)

        path = out_dir / f"model_family_{slug}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"generated: {path.name}")


def draw_shot_gather_composites(
    velocity: np.ndarray,
    shot_gathers: np.ndarray,
    shot_rows: list[dict[str, str]],
    out_dir: Path,
    dpi: int,
) -> None:
    groups = grouped_rows(shot_rows)
    shot_cmap = LinearSegmentedColormap.from_list(
        "brown_white_black",
        [
            (0.00, "#5A3718"),
            (0.22, "#B37A43"),
            (0.50, "#FFFFFF"),
            (0.78, "#777777"),
            (1.00, "#070707"),
        ],
    )

    for part, families in enumerate((FAMILIES[:4], FAMILIES[4:]), start=1):
        width = 3.35 * len(families)
        fig = plt.figure(figsize=(width, 11.0), dpi=dpi)
        grid = fig.add_gridspec(
            5,
            len(families),
            left=0.075,
            right=0.985,
            top=0.90,
            bottom=0.15,
            wspace=0.08,
            hspace=0.20,
            height_ratios=[1.0, 1.15, 1.15, 1.15, 1.15],
        )
        model_image = None
        shot_image = None
        family_labels = []

        for column, (family, _) in enumerate(families):
            family_rows = groups.get(family, [])
            if not family_rows:
                raise ValueError(f"Family not found in shot metadata: {family}")
            position, row = family_rows[0]
            global_index = int(row["global_index"])
            family_labels.append(family)

            model_ax = fig.add_subplot(grid[0, column])
            model_image = model_ax.imshow(
                velocity[global_index],
                cmap="turbo",
                vmin=VELOCITY_LIMIT[0],
                vmax=VELOCITY_LIMIT[1],
                interpolation="nearest",
                aspect="auto",
            )
            model_ax.set_title(family, fontsize=12, fontweight="bold", pad=8)
            model_ax.set_xticks([])
            model_ax.set_yticks([])

            if len(shot_gathers) <= position:
                raise ValueError(
                    f"Shot gather array has {len(shot_gathers)} rows, "
                    f"but metadata row {position} was requested."
                )
            for row_number, shot_index in enumerate(REPRESENTATIVE_SHOTS, start=1):
                shot_ax = fig.add_subplot(grid[row_number, column])
                shot_image = shot_ax.imshow(
                    shot_gathers[position, shot_index],
                    cmap=shot_cmap,
                    vmin=-AMPLITUDE_LIMIT,
                    vmax=AMPLITUDE_LIMIT,
                    interpolation="nearest",
                    aspect="auto",
                    extent=[0, 150, 1.0, 0.0],
                )
                if row_number == 1:
                    shot_ax.set_xlabel("偏移距 (m)", fontsize=8, labelpad=2)
                    shot_ax.tick_params(axis="x", labelsize=7, length=2, pad=1)
                else:
                    shot_ax.set_xticks([])
                shot_ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
                shot_ax.tick_params(axis="y", labelsize=7, length=2, pad=1)
                if column == 0:
                    shot_ax.set_ylabel(
                        f"第 {shot_index} 炮",
                        fontsize=9,
                        fontweight="bold",
                        labelpad=4,
                    )

        fig.text(
            0.035,
            0.744,
            "真实 Vs 模型",
            rotation=90,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
        fig.suptitle(
            f"典型速度模型与面波炮集（竖向分量，第 {part} 组）",
            fontsize=16,
            fontweight="bold",
            y=0.97,
        )

        vcax = fig.add_axes([0.14, 0.065, 0.30, 0.018])
        vcb = fig.colorbar(model_image, cax=vcax, orientation="horizontal")
        vcb.set_label("Vs (m/s)", fontsize=8, labelpad=2)
        vcb.ax.tick_params(labelsize=7, length=2)

        acax = fig.add_axes([0.55, 0.065, 0.30, 0.018])
        acb = fig.colorbar(shot_image, cax=acax, orientation="horizontal")
        acb.set_label(r"振幅 vy（$\times10^{-7}$）", fontsize=8, labelpad=2)
        acb.set_ticks([-AMPLITUDE_LIMIT, 0, AMPLITUDE_LIMIT])
        acb.set_ticklabels(["-3", "0", "+3"])
        acb.ax.tick_params(labelsize=7, length=2)

        path = out_dir / f"model_shot_gathers_part{part}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"generated: {path.name}")


def draw_inversion_results(
    velocity: np.ndarray,
    inversion: np.ndarray,
    shot_rows: list[dict[str, str]],
    out_dir: Path,
    dpi: int,
) -> None:
    groups = grouped_rows(shot_rows)
    fig, axes = plt.subplots(2, 8, figsize=(17.0, 4.9), dpi=dpi)
    fig.subplots_adjust(
        left=0.055, right=0.985, top=0.80, bottom=0.20, wspace=0.07, hspace=0.28
    )

    image = None
    for column, (family, _) in enumerate(FAMILIES):
        family_rows = groups.get(family, [])
        if not family_rows:
            raise ValueError(f"Family not found in shot metadata: {family}")
        position, row = family_rows[0]
        global_index = int(row["global_index"])
        truth = np.asarray(velocity[global_index], dtype=np.float32)
        prediction = np.asarray(inversion[position], dtype=np.float32)
        mae = float(np.mean(np.abs(prediction - truth)))

        axes[0, column].set_title(family, fontsize=11, fontweight="bold", pad=7)
        for row_number, values in enumerate((truth, prediction)):
            ax = axes[row_number, column]
            image = ax.imshow(
                values,
                cmap="turbo",
                vmin=VELOCITY_LIMIT[0],
                vmax=VELOCITY_LIMIT[1],
                interpolation="nearest",
                aspect="auto",
            )
            ax.set_xticks([])
            ax.set_yticks([])

        axes[0, column].set_xlabel("真实模型", fontsize=9, labelpad=3)
        axes[1, column].set_xlabel(f"SurfFWI  |  MAE {mae:.1f}", fontsize=9, labelpad=3)

    fig.suptitle(
        "SurfFWI 二维横波速度反演结果",
        fontsize=16,
        fontweight="bold",
        y=0.965,
    )
    cax = fig.add_axes([0.32, 0.075, 0.36, 0.025])
    colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    colorbar.set_label("横波速度 Vs (m/s)", fontsize=9, labelpad=3)
    colorbar.ax.tick_params(labelsize=8, length=2)

    path = out_dir / "inversion_results.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"generated: {path.name}")


def main() -> None:
    args = parse_args()
    configure_style()
    data_dir = find_data_dir(args.data_dir)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    velocity = np.load(data_dir / "shield_15000.npy", mmap_mode="r")
    shot_gathers = np.load(data_dir / "shotgather_56_vy.npy", mmap_mode="r")
    inversion = np.load(data_dir / "seisinvnet_56.npy", mmap_mode="r")
    velocity_rows = read_csv(data_dir / "shield_15000_meta.csv")
    shot_rows = read_csv(data_dir / "shotgather_56_meta.csv")

    draw_family_figures(velocity, velocity_rows, out_dir, args.dpi)
    draw_shot_gather_composites(
        velocity, shot_gathers, shot_rows, out_dir, args.dpi
    )
    draw_inversion_results(velocity, inversion, shot_rows, out_dir, args.dpi)
    print(f"All README figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
