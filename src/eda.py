import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def _save_fig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def run_eda_plots(df: pd.DataFrame, plots_dir: str) -> None:
    os.makedirs(plots_dir, exist_ok=True)

    if "Label" in df.columns:
        plt.figure(figsize=(5, 4))
        sns.countplot(x="Label", data=df)
        plt.title("Class Distribution")
        _save_fig(os.path.join(plots_dir, "class_distribution.png"))

    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] >= 2:
        plt.figure(figsize=(8, 6))
        sns.heatmap(numeric_df.corr(numeric_only=True), cmap="coolwarm", annot=False)
        plt.title("Correlation Heatmap (Numeric Features)")
        _save_fig(os.path.join(plots_dir, "correlation_heatmap.png"))

    if "Timestamp" in df.columns:
        df_ts = df.dropna(subset=["Timestamp"]).copy()
        df_ts["Timestamp"] = pd.to_datetime(df_ts["Timestamp"], errors="coerce")
        df_ts = df_ts.dropna(subset=["Timestamp"])  # remove unparsable
        if not df_ts.empty:
            if "Machine ID" in df_ts.columns:
                machine_counts = df_ts["Machine ID"].value_counts()
                if not machine_counts.empty:
                    machine_id = machine_counts.index[0]
                    plot_df = df_ts[df_ts["Machine ID"] == machine_id].sort_values("Timestamp")
                    plt.figure(figsize=(10, 6))
                    for col in [c for c in ["Vibration", "Acoustic Signal", "Temperature", "Current"] if c in plot_df.columns]:
                        plt.plot(plot_df["Timestamp"], plot_df[col], label=col, linewidth=1)
                    plt.title(f"Time Series (Machine ID={machine_id})")
                    plt.xlabel("Timestamp")
                    plt.ylabel("Value")
                    plt.legend()
                    _save_fig(os.path.join(plots_dir, "timeseries_sample_machine.png"))

        # Aggregations for Power BI
        try:
            out_dir = os.path.dirname(plots_dir)
            df_day = df_ts.copy()
            df_day["Date"] = df_day["Timestamp"].dt.date
            agg_cols = [c for c in ["Vibration", "Acoustic Signal", "Temperature", "Current"] if c in df_day.columns]
            if agg_cols:
                daily = df_day.groupby("Date")[agg_cols].mean().reset_index()
                daily.to_csv(os.path.join(out_dir, "daily_aggregations.csv"), index=False)
            if "Machine ID" in df_day.columns and agg_cols:
                per_machine = df_day.groupby(["Date", "Machine ID"])[agg_cols].mean().reset_index()
                per_machine.to_csv(os.path.join(out_dir, "per_machine_daily_aggregations.csv"), index=False)
        except Exception:
            pass
