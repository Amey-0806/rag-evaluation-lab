import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
EXPERIMENT_FILES = [
    PROJECT_ROOT / "experiment_v1.jsonl",
    PROJECT_ROOT / "experiment_v2.jsonl",
    PROJECT_ROOT / "experiment_v3.jsonl",
]

METRIC_COLUMNS = [
    "Answer Relevancy",
    "Faithfulness",
    "Context Relevancy",
    "Correctness",
]


def load_experiment(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_dataframe(experiments: list[dict]) -> pd.DataFrame:
    rows = []

    for experiment in experiments:
        metrics = experiment["metrics"]

        rows.append(
            {
                "Run": experiment["experiment"],
                "Retriever k": experiment["retriever_k"],
                "Test Cases": experiment["number_of_test_cases"],
                "Answer Relevancy": metrics["answer_relevancy"],
                "Faithfulness": metrics["faithfulness"],
                "Context Relevancy": metrics["context_relevancy"],
                "Correctness": metrics["correctness"],
            }
        )

    return pd.DataFrame(rows)


st.set_page_config(
    page_title="LLM Evaluation Dashboard",
    layout="wide",
)

st.title("LLM Evaluation Dashboard")
st.caption("Compare aggregate evaluation scores from the saved experiment summaries.")

missing_files = [path.name for path in EXPERIMENT_FILES if not path.exists()]

if missing_files:
    st.error(f"Missing experiment summary file(s): {', '.join(missing_files)}")
    st.stop()

experiments = [load_experiment(path) for path in EXPERIMENT_FILES]
df = build_dataframe(experiments)

if df["Retriever k"].nunique() == 1:
    st.info(
        f"All saved summaries record retriever k = {int(df['Retriever k'].iloc[0])}. "
        "Treat these as comparisons of the saved runs, not evidence of the effect "
        "of changing k."
    )

selected_runs = st.sidebar.multiselect(
    "Runs to compare",
    options=df["Run"].tolist(),
    default=df["Run"].tolist(),
)

if not selected_runs:
    st.info("Select at least one run to view the comparison.")
    st.stop()

comparison_df = df[df["Run"].isin(selected_runs)].reset_index(drop=True)
long_df = comparison_df.melt(
    id_vars="Run",
    value_vars=METRIC_COLUMNS,
    var_name="Metric",
    value_name="Score",
)

comparison_tab, data_tab, inspect_tab = st.tabs(
    ["Visual comparison", "Data and metric leaders", "Inspect a run"]
)

with comparison_tab:
    st.subheader("Metric scores by run")
    st.caption(
        "Scores are aggregate values from the saved summaries. The y-axis runs "
        "from 0 to 1 so differences are not exaggerated."
    )

    bar_fig = px.bar(
        long_df,
        x="Metric",
        y="Score",
        color="Run",
        barmode="group",
        category_orders={"Metric": METRIC_COLUMNS, "Run": selected_runs},
        color_discrete_sequence=px.colors.qualitative.Safe,
        labels={"Score": "Aggregate score"},
        template="plotly_white",
    )
    bar_fig.update_traces(
        hovertemplate="Run: %{fullData.name}<br>%{x}: %{y:.3f}<extra></extra>",
    )
    bar_fig.update_yaxes(range=[0, 1], tickformat=".1f", dtick=0.1)
    bar_fig.update_layout(
        legend_title_text="Run",
        xaxis_title=None,
        margin=dict(t=20, r=20, b=20, l=20),
    )
    st.plotly_chart(bar_fig, width="stretch", theme=None)

    st.subheader("Score heatmap")
    st.caption("Color scale is fixed from 0 to 1 across all runs and metrics.")

    heatmap_fig = go.Figure(
        data=go.Heatmap(
            z=comparison_df[METRIC_COLUMNS].to_numpy(),
            x=METRIC_COLUMNS,
            y=comparison_df["Run"],
            colorscale="Blues",
            zmin=0,
            zmax=1,
            colorbar=dict(title="Score"),
            hovertemplate="Run: %{y}<br>Metric: %{x}<br>Score: %{z:.3f}<extra></extra>",
        )
    )

    for row_index, run in enumerate(comparison_df["Run"]):
        for metric_name in METRIC_COLUMNS:
            score = comparison_df.iloc[row_index][metric_name]
            heatmap_fig.add_annotation(
                x=metric_name,
                y=run,
                text=f"{score:.3f}",
                showarrow=False,
                font=dict(color="white" if score >= 0.5 else "#1f2937"),
            )

    heatmap_fig.update_layout(
        template="plotly_white",
        xaxis_title=None,
        yaxis_title=None,
        margin=dict(t=20, r=20, b=20, l=20),
    )
    st.plotly_chart(heatmap_fig, width="stretch", theme=None)

with data_tab:
    st.subheader("Saved evaluation summaries")
    st.caption(
        "These files contain aggregate scores, not per-test-case results. "
        "This dashboard does not calculate score distributions or statistical significance."
    )

    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
        column_config={
            metric_name: st.column_config.NumberColumn(format="%.3f")
            for metric_name in METRIC_COLUMNS
        },
    )

    st.subheader("Highest score by metric")
    best_rows = []

    for metric_name in METRIC_COLUMNS:
        best_score = comparison_df[metric_name].max()
        best_runs = comparison_df.loc[
            comparison_df[metric_name] == best_score, "Run"
        ].tolist()
        best_rows.append(
            {
                "Metric": metric_name,
                "Best run(s)": ", ".join(best_runs),
                "Best score": best_score,
                "Range across selected runs": (
                    comparison_df[metric_name].max()
                    - comparison_df[metric_name].min()
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(best_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Best score": st.column_config.NumberColumn(format="%.3f"),
            "Range across selected runs": st.column_config.NumberColumn(
                format="%.3f"
            ),
        },
    )

with inspect_tab:
    selected_run = st.selectbox("Choose a run", comparison_df["Run"])
    selected_row = comparison_df[comparison_df["Run"] == selected_run].iloc[0]

    summary_cols = st.columns(2)
    summary_cols[0].metric("Recorded retriever k", int(selected_row["Retriever k"]))
    summary_cols[1].metric("Test cases", int(selected_row["Test Cases"]))

    metric_cols = st.columns(4)
    for column, metric_name in zip(metric_cols, METRIC_COLUMNS):
        column.metric(metric_name, f"{selected_row[metric_name]:.3f}")
