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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter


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

FAMILY_DISPLAY = {
    "水平地层": "Horizontal strata",
    "褶皱地层": "Folded strata",
    "低速夹层": "Low-velocity interlayer",
    "高速夹层": "High-velocity interlayer",
    "充填空洞": "Filled cavity",
    "孤石群": "Boulder cluster",
    "零散孤石": "Scattered boulders",
    "起伏基岩": "Undulating bedrock",
}

SHOT_TITLE_DISPLAY = {
    "水平地层": "Horizontal strata",
    "褶皱地层": "Folded strata",
    "低速夹层": "Low-velocity\ninterlayer",
    "高速夹层": "High-velocity\ninterlayer",
    "充填空洞": "Filled cavity",
    "孤石群": "Boulder cluster",
    "零散孤石": "Scattered boulders",
    "起伏基岩": "Undulating bedrock",
}

AMPLITUDE_LIMIT = 3.0e-7
VELOCITY_LIMIT = (150.0, 1300.0)
REPRESENTATIVE_SHOTS = [0, 10, 20, 29]
REPRESENTATIVE_LAYERS = (2, 3, 4, 5)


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
    parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI.")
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
                "DejaVu Sans",
                "Arial",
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

        layer_groups: dict[int, list[dict[str, str]]] = defaultdict(list)
        for _, row in family_rows:
            layer_count = int(row.get("n_layers", 0))
            if layer_count > 0:
                layer_groups[layer_count].append(row)
        if not layer_groups:
            raise ValueError(f"No layer-count metadata for family: {family}")

        layer_counts = sorted(layer_groups)
        figure_height = 1.28 * len(layer_counts) + 1.65
        fig, axes = plt.subplots(
            len(layer_counts),
            5,
            figsize=(8.6, figure_height),
            dpi=dpi,
            squeeze=False,
        )
        image = None
        for row_index, layer_count in enumerate(layer_counts):
            rows = layer_groups[layer_count]
            positions = evenly_spaced(list(range(len(rows))), 5)
            selected = [rows[position] for position in positions]

            for column_index, row in enumerate(selected):
                array_index = int(row["index"])
                axis = axes[row_index, column_index]
                image = axis.imshow(
                    velocity[array_index],
                    cmap="turbo",
                    vmin=VELOCITY_LIMIT[0],
                    vmax=VELOCITY_LIMIT[1],
                    interpolation="nearest",
                    extent=(0, 150, 100, 0),
                    aspect="auto",
                )
                axis.set_box_aspect(2 / 3)
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_color("#555555")
                    spine.set_linewidth(0.55)

                if row_index == len(layer_counts) - 1:
                    axis.set_xticks([0, 50, 100, 150])
                    axis.set_xticklabels(["0", "50", "100", "150"], fontsize=6.5)
                    axis.tick_params(axis="x", length=2, pad=1)
                if column_index == 0:
                    axis.set_yticks([0, 25, 50, 75, 100])
                    axis.set_yticklabels(
                        ["0", "25", "50", "75", "100"], fontsize=6.5
                    )
                    axis.tick_params(axis="y", length=2, pad=1)

            axes[row_index, 0].set_ylabel(
                f"{layer_count} layers\nDepth (m)",
                fontsize=7.5,
                rotation=90,
                labelpad=3,
            )

        for column_index in range(5):
            axes[0, column_index].set_title(
                f"Sample {column_index + 1}",
                fontsize=8.5,
                pad=3,
            )

        fig.suptitle(
            f"{FAMILY_DISPLAY[family]} model family",
            fontsize=14,
            y=0.985,
        )
        fig.text(
            0.5,
            0.018,
            "Horizontal distance (m)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
        fig.subplots_adjust(
            left=0.075,
            right=0.86,
            bottom=0.075,
            top=0.86,
            wspace=0.17,
            hspace=0.12,
        )
        color_axis = fig.add_axes([0.885, 0.24, 0.016, 0.58])
        colorbar = fig.colorbar(image, cax=color_axis)
        colorbar.set_label("Vs (m/s)", fontsize=8.5, labelpad=4)
        colorbar.set_ticks([200, 400, 600, 800, 1000, 1200])
        colorbar.ax.tick_params(labelsize=7)
        colorbar.outline.set_linewidth(0.55)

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

    velocity_norm = Normalize(vmin=VELOCITY_LIMIT[0], vmax=VELOCITY_LIMIT[1])
    amplitude_norm = Normalize(vmin=-AMPLITUDE_LIMIT, vmax=AMPLITUDE_LIMIT)

    for part, families in enumerate((FAMILIES[:4], FAMILIES[4:]), start=1):
        fig = plt.figure(figsize=(8.5, 9.8), dpi=dpi, facecolor="white")
        grid = fig.add_gridspec(
            5,
            4,
            left=0.10,
            right=0.90,
            bottom=0.065,
            top=0.95,
            height_ratios=[1.0, 1.28, 1.28, 1.28, 1.28],
            hspace=0.12,
            wspace=0.13,
        )
        model_image = None
        shot_image = None
        row_axes = [[None for _ in range(4)] for _ in range(5)]

        for column, (family, _) in enumerate(families):
            family_rows = groups.get(family, [])
            if not family_rows:
                raise ValueError(f"Family not found in shot metadata: {family}")

            target_layers = REPRESENTATIVE_LAYERS[column]
            matching_rows = [
                (position, row)
                for position, row in family_rows
                if int(row.get("n_layers", 0)) == target_layers
            ]
            if not matching_rows:
                raise ValueError(
                    f"No {target_layers}-layer sample for family: {family}"
                )
            position, row = matching_rows[0]
            global_index = int(row["global_index"])

            model_ax = fig.add_subplot(grid[0, column])
            row_axes[0][column] = model_ax
            model_image = model_ax.imshow(
                velocity[global_index],
                cmap="turbo",
                norm=velocity_norm,
                interpolation="nearest",
                origin="upper",
                extent=(0, 150, 100, 0),
                aspect="auto",
            )
            model_ax.set_box_aspect(1.0)
            model_ax.set_xlim(0, 150)
            model_ax.set_ylim(100, 0)
            model_ax.set_title(
                f"{SHOT_TITLE_DISPLAY[family]}\n{target_layers} layers",
                fontsize=10,
                fontweight="bold",
                pad=5,
                linespacing=1.0,
            )
            model_ax.set_xticks([0, 50, 100, 150])
            model_ax.set_yticks([0, 25, 50, 75, 100])
            model_ax.tick_params(labelsize=7.8, length=2.2, pad=1.6)
            if column != 0:
                model_ax.set_yticklabels([])
            else:
                model_ax.set_ylabel("Depth (m)", fontsize=8, labelpad=3)

            if len(shot_gathers) <= position:
                raise ValueError(
                    f"Shot gather array has {len(shot_gathers)} rows, "
                    f"but metadata row {position} was requested."
                )
            for row_number, shot_index in enumerate(REPRESENTATIVE_SHOTS, start=1):
                shot_ax = fig.add_subplot(grid[row_number, column])
                row_axes[row_number][column] = shot_ax
                shot_image = shot_ax.imshow(
                    shot_gathers[position, shot_index].T,
                    cmap=shot_cmap,
                    norm=amplitude_norm,
                    interpolation="nearest",
                    origin="upper",
                    aspect="auto",
                    extent=[0, 150, 1.0, 0.0],
                )
                shot_ax.set_box_aspect(1.28)
                shot_ax.set_xlim(0, 150)
                shot_ax.set_ylim(1.0, 0.0)
                shot_ax.set_xticks([0, 50, 100, 150])
                shot_ax.set_yticks([0.0, 0.5, 1.0])
                shot_ax.tick_params(labelsize=7.2, length=2, pad=1.5)
                if row_number != 4:
                    shot_ax.set_xticklabels([])
                if column != 0:
                    shot_ax.set_yticklabels([])
                else:
                    shot_ax.set_ylabel("Time (s)", fontsize=7.5, labelpad=3)
                for spine in shot_ax.spines.values():
                    spine.set_color("#404040")
                    spine.set_linewidth(0.6)

        for row_number, label in enumerate(
            ["Velocity model", "Shot 1", "Shot 2", "Shot 3", "Shot 4"]
        ):
            box = row_axes[row_number][0].get_position(fig)
            fig.text(
                0.035,
                (box.y0 + box.y1) / 2,
                label,
                ha="center",
                va="center",
                rotation=90,
                fontsize=8.5,
                fontweight="bold",
            )

        model_box = row_axes[0][3].get_position(fig)
        first_shot = row_axes[1][3].get_position(fig)
        last_shot = row_axes[4][3].get_position(fig)

        velocity_cax = fig.add_axes(
            [0.925, model_box.y0 + 0.01, 0.012, model_box.height - 0.02]
        )
        velocity_bar = fig.colorbar(
            model_image,
            cax=velocity_cax,
            ticks=[200, 400, 600, 800, 1000, 1200],
        )
        velocity_bar.set_label("Vs (m/s)", fontsize=7.6, labelpad=3)
        velocity_bar.ax.tick_params(labelsize=6.8, length=2)

        amplitude_cax = fig.add_axes(
            [0.925, last_shot.y0, 0.012, first_shot.y1 - last_shot.y0]
        )
        amplitude_bar = fig.colorbar(
            plt.cm.ScalarMappable(norm=amplitude_norm, cmap=shot_cmap),
            cax=amplitude_cax,
            ticks=[-AMPLITUDE_LIMIT, 0, AMPLITUDE_LIMIT],
        )
        amplitude_bar.ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value / 1e-7:+.0f}")
        )
        amplitude_bar.set_label(
            r"Amplitude ($\times10^{-7}$)",
            fontsize=7.6,
            labelpad=3,
        )
        amplitude_bar.ax.tick_params(labelsize=6.8, length=2)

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
    for part, families in enumerate((FAMILIES[:4], FAMILIES[4:]), start=1):
        fig, axes = plt.subplots(2, 4, figsize=(9.2, 4.9), dpi=dpi)
        fig.subplots_adjust(
            left=0.055,
            right=0.985,
            top=0.80,
            bottom=0.20,
            wspace=0.07,
            hspace=0.28,
        )

        image = None
        for column, (family, _) in enumerate(families):
            family_rows = groups.get(family, [])
            if not family_rows:
                raise ValueError(f"Family not found in shot metadata: {family}")
            position, row = family_rows[0]
            global_index = int(row["global_index"])
            truth = np.asarray(velocity[global_index], dtype=np.float32)
            prediction = np.asarray(inversion[position], dtype=np.float32)
            mae = float(np.mean(np.abs(prediction - truth)))

            axes[0, column].set_title(
                FAMILY_DISPLAY[family],
                fontsize=11,
                fontweight="bold",
                pad=7,
            )
            for row_number, values in enumerate((truth, prediction)):
                ax = axes[row_number, column]
                image = ax.imshow(
                    values,
                    cmap="turbo",
                    vmin=VELOCITY_LIMIT[0],
                    vmax=VELOCITY_LIMIT[1],
                    interpolation="nearest",
                    origin="upper",
                    extent=(0, 150, 100, 0),
                    aspect="auto",
                )
                ax.set_box_aspect(2 / 3)
                ax.set_xlim(0, 150)
                ax.set_ylim(100, 0)
                ax.set_xticks([0, 50, 100, 150])
                ax.set_yticks([0, 25, 50, 75, 100])
                ax.tick_params(labelsize=8, length=2.5, pad=2)
                if row_number == 1:
                    ax.set_xlabel(
                        "Horizontal distance (m)",
                        fontsize=8.5,
                        labelpad=3,
                    )
                if column == 0:
                    ax.set_ylabel("Depth (m)", fontsize=8.5, labelpad=3)

            axes[0, column].set_xlabel("True model", fontsize=9, labelpad=3)
            axes[1, column].set_xlabel(
                f"SurfFWI  |  MAE {mae:.1f}",
                fontsize=9,
                labelpad=3,
            )

        fig.suptitle(
            "SurfFWI 2D shear-wave velocity inversion results",
            fontsize=16,
            fontweight="bold",
            y=0.965,
        )
        cax = fig.add_axes([0.32, 0.075, 0.36, 0.025])
        colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
        colorbar.set_label("Shear-wave velocity Vs (m/s)", fontsize=9, labelpad=3)
        colorbar.ax.tick_params(labelsize=8, length=2)

        path = out_dir / f"inversion_results_part{part}.png"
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
