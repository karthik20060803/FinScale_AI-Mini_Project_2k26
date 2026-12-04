"""Auto-generate Markdown/CSV report tables and Matplotlib figures from pipeline artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_reports(
    overall_forecast_df: pd.DataFrame,
    class_forecast_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    reports_dir: str | Path = "reports",
) -> dict[str, Path]:
    """Write CSV + Markdown tables and comparison plots into reports/."""
    out_dir = Path(reports_dir)
    tables_dir = out_dir / "tables"
    figs_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}

    # 1. Forecast tables
    f_csv = tables_dir / "forecast_leaderboard.csv"
    f_md = tables_dir / "forecast_leaderboard.md"
    overall_forecast_df.to_csv(f_csv, index=False)
    f_md.write_text(overall_forecast_df.to_markdown(index=False) + "\n", encoding="utf-8")
    outputs["forecast_leaderboard"] = f_md

    if len(class_forecast_df) > 0:
        c_csv = tables_dir / "forecast_by_class.csv"
        c_md = tables_dir / "forecast_by_class.md"
        class_forecast_df.to_csv(c_csv, index=False)
        c_md.write_text(class_forecast_df.to_markdown(index=False) + "\n", encoding="utf-8")
        outputs["forecast_by_class"] = c_md

    # 2. Control simulation summary table
    sim_summary = (
        sim_df.groupby(["workload_class", "system"], as_index=False)[
            [
                "under_provisioned_minutes",
                "replica_minutes",
                "over_provisioned_capacity_rps",
                "scaling_events",
                "scaling_reversals",
            ]
        ]
        .mean()
        .round(2)
    )
    s_csv = tables_dir / "control_summary.csv"
    s_md = tables_dir / "control_summary.md"
    sim_summary.to_csv(s_csv, index=False)
    s_md.write_text(sim_summary.to_markdown(index=False) + "\n", encoding="utf-8")
    outputs["control_summary"] = s_md

    # 3. Plot 1: WAPE at 60m by workload class
    if len(class_forecast_df) > 0:
        sub = class_forecast_df[class_forecast_df["horizon_minutes"] == 60]
        if len(sub) > 0:
            pivot = sub.pivot(index="workload_class", columns="model_name", values="wape")
            ax = pivot.plot(kind="bar", figsize=(9, 4.5), rot=0)
            ax.set_title("1-Hour Forecast WAPE by Workload Class")
            ax.set_ylabel("WAPE (lower is better)")
            ax.set_xlabel("Workload Class")
            ax.grid(axis="y", alpha=0.3)
            fig_path = figs_dir / "forecast_wape_1h_by_class.png"
            plt.tight_layout()
            plt.savefig(fig_path, dpi=150)
            plt.close()
            outputs["fig_forecast_wape"] = fig_path

    # 4. Plot 2: Under-provisioned minutes vs Replica-minutes tradeoff
    overall_ctrl = sim_df.groupby("system", as_index=False)[
        ["under_provisioned_minutes", "replica_minutes"]
    ].mean()
    if len(overall_ctrl) > 0:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for _, row in overall_ctrl.iterrows():
            ax.scatter(row["replica_minutes"], row["under_provisioned_minutes"], s=90)
            ax.annotate(
                row["system"],
                (row["replica_minutes"], row["under_provisioned_minutes"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
        ax.set_title("Scaling Tradeoff: Under-Provisioned Minutes vs. Replica-Minutes")
        ax.set_xlabel("Mean Replica-Minutes (Cost Proxy)")
        ax.set_ylabel("Mean Under-Provisioned Minutes (SLO Risk)")
        ax.grid(True, alpha=0.3)
        fig_path = figs_dir / "control_tradeoff.png"
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        plt.close()
        outputs["fig_control_tradeoff"] = fig_path

    return outputs
