#!/usr/bin/env python3
"""
TITAN Calibration Plotting Script (Refined)
Generates comprehensive figures from ablation results with improved aesthetics.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set global style for publication quality
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]


def plot_binary_ablation(df, output_dir):
    """Plot binary calibration performance by N and dataset."""
    output_dir = Path(output_dir)
    datasets = df["dataset"].unique()

    # ---------------------------------------------------------
    # 1. ECE vs N (Aggregated)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for i, dataset in enumerate(datasets):
        ax = axes[i]
        data = df[df["dataset"] == dataset]
        agg = data.groupby("n").mean(numeric_only=True).reset_index()

        # Plot ECE
        ax.plot(
            agg["n"],
            agg["RF_ece_uniform"],
            "o--",
            label="RF (Raw)",
            color="#7f7f7f",
            alpha=0.8,
        )
        ax.plot(
            agg["n"],
            agg["isotonic_ece_uniform"],
            "s-",
            label="Isotonic",
            color="#2ca02c",
            linewidth=2,
        )
        ax.plot(
            agg["n"], agg["platt_ece_uniform"], "^-", label="Platt", color="#1f77b4"
        )

        ax.set_xscale("log")
        ax.set_title(
            f"{dataset.replace('_', ' ').title()}", fontweight="bold", fontsize=12
        )
        ax.set_xlabel("Sample Size (N)")
        ax.set_ylabel("ECE (Uniform)")
        ax.grid(True, which="major", ls="-", alpha=0.4)
        if i == 0:
            ax.legend()

    plt.suptitle(
        "Binary: Calibration Error (ECE) vs Sample Size",
        fontsize=18,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_dir / "binary_ece_by_n.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------
    # 2. AUC + DeLong Integrated
    # ---------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    agg_all = df.groupby(["n", "dataset"]).mean(numeric_only=True).reset_index()
    colors = sns.color_palette("husl", len(datasets))

    for i, dataset in enumerate(datasets):
        subset = agg_all[agg_all["dataset"] == dataset]
        ax1.plot(
            subset["n"],
            subset["RF_auc"],
            linestyle="--",
            marker="o",
            color=colors[i],
            label=f"{dataset.replace('_', ' ').title()}",
            alpha=0.8,
        )

    ax1.set_ylabel("AUC Score", fontsize=12)
    ax1.set_title("Part A: AUC Stability (Raw RF)", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    for i, dataset in enumerate(datasets):
        subset = agg_all[agg_all["dataset"] == dataset]
        ax2.plot(
            subset["n"],
            subset["isotonic_delong_p"],
            marker="o",
            color=colors[i],
            label=dataset.replace("_", " ").title(),
        )

    ax2.axhline(
        0.05, color="red", linestyle="--", linewidth=2, label="Significance (p=0.05)"
    )
    ax2.fill_between([df["n"].min(), df["n"].max()], 0, 0.05, color="red", alpha=0.1)
    ax2.text(
        150,
        0.08,
        "No Significant AUC Change (p > 0.05)",
        color="darkgreen",
        fontweight="bold",
        fontsize=11,
    )

    ax2.set_xscale("log")
    ax2.set_ylabel("DeLong p-value", fontsize=12)
    ax2.set_xlabel("Sample Size (N)", fontsize=12)
    ax2.set_title(
        "Part B: DeLong Test Significance (Isotonic vs RF)", fontweight="bold"
    )
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.suptitle(
        "Calibration Impact: AUC Stability & DeLong Test",
        fontsize=16,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "binary_auc_delong_integrated.png", dpi=300, bbox_inches="tight"
    )
    plt.close()

    # ---------------------------------------------------------
    # 3. Win Rates
    # ---------------------------------------------------------
    df["winner"] = df.apply(
        lambda x: "RF"
        if x["RF_ece_uniform"]
        < min(x.get("isotonic_ece_uniform", 999), x.get("platt_ece_uniform", 999))
        else (
            "Isotonic"
            if x.get("isotonic_ece_uniform", 999) < x.get("platt_ece_uniform", 999)
            else "Platt"
        ),
        axis=1,
    )

    win_counts = df.groupby(["n", "winner"]).size().unstack(fill_value=0)
    win_pct = win_counts.div(win_counts.sum(axis=1), axis=0) * 100

    cmap_dict = {"RF": "#7f7f7f", "Isotonic": "#2ca02c", "Platt": "#1f77b4"}
    colors = [cmap_dict.get(c, "#333333") for c in win_pct.columns]

    ax = win_pct.plot(
        kind="bar", stacked=True, color=colors, figsize=(12, 6), width=0.8
    )
    plt.title("Binary Calibration Strategy Win Rate by N", fontweight="bold")
    plt.xlabel("Sample Size (N)")
    plt.ylabel("Win Rate (%)")
    plt.legend(title="Best Method", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "binary_win_rates.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_multiclass_ablation(df, output_dir):
    """Plot multiclass calibration performance."""
    output_dir = Path(output_dir)
    datasets = df["dataset"].unique()

    # 1. LogLoss vs N
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes = axes.flatten()

    for i, dataset in enumerate(datasets):
        ax = axes[i]
        data = df[df["dataset"] == dataset]
        agg = data.groupby("n").mean(numeric_only=True).reset_index()

        ax.plot(agg["n"], agg["RF_logloss"], "o--", label="RF (Raw)", color="gray")
        ax.plot(
            agg["n"],
            agg["beta_perclass_logloss"],
            "d-",
            label="Per-Class Beta",
            color="#e377c2",
            linewidth=2,
        )
        ax.plot(
            agg["n"],
            agg["matrix_logloss"],
            "x-",
            label="Matrix Scaling",
            color="#17becf",
        )
        ax.plot(
            agg["n"], agg["dirichlet_logloss"], "*-", label="Dirichlet", color="#ff7f0e"
        )

        ax.set_xscale("log")
        ax.set_title(f"{dataset.replace('_', ' ').title()}", fontweight="bold")
        ax.set_xlabel("Sample Size (N)")
        ax.set_ylabel("Log Loss")
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend()

    plt.suptitle("Multiclass: Log Loss vs Sample Size", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(
        output_dir / "multiclass_logloss_by_n.png", dpi=300, bbox_inches="tight"
    )
    plt.close()

    # ---------------------------------------------------------
    # 2. Probability Zeros Analysis (Publication Quality - Figure 5)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 9))

    # Define colors and markers for each dataset
    style_map = {
        "4class_balanced": {
            "color": "#1f77b4",
            "marker": "o",
            "label": "4-Class Balanced",
        },
        "5class_imbalanced": {
            "color": "#ff7f0e",
            "marker": "s",
            "label": "5-Class Imbalanced",
        },
        "10class_mnist_like": {
            "color": "#2ca02c",
            "marker": "^",
            "label": "10-Class MNIST-like",
        },
    }

    # Aggregate data
    agg = df.groupby(["n", "dataset"])["prob_zeros_pct"].mean().reset_index()
    n_values = sorted(agg["n"].unique())
    n_min, n_max = min(n_values), max(n_values)

    # Define axis limits FIRST so we can use them for shading
    x_min = n_min * 0.5  # Left edge of plot
    x_max = n_max * 2.5  # Right edge of plot

    # Create shaded regions that fill the ENTIRE x-axis
    # Unsafe zone (left of threshold) - soft red
    ax.axvspan(x_min, 25000, alpha=0.15, color="#ff6b6b", zorder=1)

    # Safe zone (right of threshold) - soft green
    ax.axvspan(25000, x_max, alpha=0.15, color="#51cf66", zorder=1)

    # Plot each dataset with distinct styling
    for dataset in datasets:
        subset = agg[agg["dataset"] == dataset].sort_values("n")
        style = style_map.get(
            dataset, {"color": "#333333", "marker": "o", "label": dataset}
        )
        ax.plot(
            subset["n"],
            subset["prob_zeros_pct"],
            marker=style["marker"],
            color=style["color"],
            label=style["label"],
            linewidth=2.5,
            markersize=10,
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=3,
        )

    # Add vertical threshold line
    ax.axvline(25000, color="#c92a2a", linestyle="--", linewidth=3, zorder=2)

    # Add annotation boxes
    # Unsafe zone annotation
    props_unsafe = dict(
        boxstyle="round,pad=0.5", facecolor="#ffe3e3", edgecolor="#c92a2a", linewidth=2
    )
    ax.text(
        3162,
        4.0,
        "UNSAFE ZONE\n\nRF outputs exact zeros\nlog(0) = -inf\n\n-> Use Per-Class Beta",
        fontsize=11,
        color="#c92a2a",
        fontweight="bold",
        bbox=props_unsafe,
        verticalalignment="center",
        zorder=4,
    )

    # Safe zone annotation
    props_safe = dict(
        boxstyle="round,pad=0.5", facecolor="#d3f9d8", edgecolor="#2f9e44", linewidth=2
    )
    ax.text(
        50000,
        0.8,
        "SAFE ZONE\n\nAll probabilities > 0\nLog-transform is stable\n\n-> Dirichlet OK",
        fontsize=11,
        color="#2f9e44",
        fontweight="bold",
        bbox=props_safe,
        verticalalignment="center",
        zorder=4,
    )

    # Threshold label
    ax.text(
        27000,
        ax.get_ylim()[1] * 0.95,
        "N = 25,000",
        fontsize=12,
        color="#c92a2a",
        fontweight="bold",
        rotation=0,
        verticalalignment="top",
    )

    # Axis styling
    ax.set_xscale("log")
    ax.set_xlabel("Sample Size (N)", fontsize=14, fontweight="bold")
    ax.set_ylabel(
        "Percentage of Exact Zero Probabilities (%)", fontsize=14, fontweight="bold"
    )
    ax.set_title(
        "Figure 5: Multiclass RF Probability Zero Analysis\nDetermining Safety of Log-Transform Calibration Methods",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )

    # Axis limits (use predefined x_min, x_max)
    ax.set_xlim(x_min, x_max)
    y_max = max(agg["prob_zeros_pct"].max() * 1.3, 5)
    ax.set_ylim(-0.3, y_max)

    # Grid styling
    ax.grid(True, which="major", linestyle="-", alpha=0.4, zorder=0)
    ax.grid(True, which="minor", linestyle=":", alpha=0.2, zorder=0)
    ax.set_axisbelow(True)

    # Legend
    legend = ax.legend(
        loc="upper right",
        fontsize=11,
        framealpha=0.95,
        edgecolor="#333333",
        fancybox=True,
        shadow=True,
    )
    legend.get_frame().set_linewidth(1.5)

    # Add key finding summary at bottom
    summary_text = (
        "KEY FINDING: At N ≥ 25,000, Random Forest stops producing exact zero probabilities.\n"
        "Dirichlet calibration (log-transform method) becomes numerically stable and can be safely applied."
    )
    props_summary = dict(
        boxstyle="round,pad=0.6", facecolor="#fff9db", edgecolor="#fab005", linewidth=2
    )
    ax.text(
        0.5,
        -0.14,
        summary_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        horizontalalignment="center",
        bbox=props_summary,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)  # Make room for summary box
    plt.savefig(
        output_dir / "multiclass_zeros_analysis.png", dpi=300, bbox_inches="tight"
    )
    plt.close()


if __name__ == "__main__":
    print("Generating refined figures...")
    base_dir = Path(__file__).parent.parent / "figures"

    try:
        df_bin = pd.read_csv(base_dir / "binary_ablation_full.csv")
        plot_binary_ablation(df_bin, base_dir)
        print("Binary figures generated.")
    except Exception as e:
        print(f"Error plotting binary: {e}")
        import traceback

        traceback.print_exc()

    try:
        df_mc = pd.read_csv(base_dir / "multiclass_ablation_full.csv")
        plot_multiclass_ablation(df_mc, base_dir)
        print("Multiclass figures generated.")
    except Exception as e:
        print(f"Error plotting multiclass: {e}")
        import traceback

        traceback.print_exc()
