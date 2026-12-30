"""The page behind "Use your own data": explore, train, compare and predict."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from mlops_lab.data import DataError, load_table, summarise, usable_features
from mlops_lab.predict import predict_one
from mlops_lab.training import MODELS, SELECT_BY, Settings, train

from .shared import feature_inputs

TEAL = "#0f766e"


def render(task):
    st.title(f"{task.capitalize()}: use your own data")
    file = st.file_uploader("CSV or Excel file with at least 100 rows", type=["csv", "xlsx"])
    if file is None:
        st.info("Upload a file to begin. It stays in this session and is not stored.")
        return
    try:
        df = load_table(file)
    except DataError as err:
        st.error(str(err))
        return
    explore, fit, history, predict = st.tabs(["Explore", "Train", "Experiment history", "Predict"])
    with explore:
        show_explore(df, task)
    with fit:
        show_train(df, task, file.name)
    with history:
        show_history(task)
    with predict:
        show_predict(task)


def show_explore(df, task):
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", df.shape[1])
    c.metric("Missing cells", int(df.isna().sum().sum()))
    st.dataframe(summarise(df), hide_index=True, width="stretch", height=250)

    numeric = [c for c in df if pd.api.types.is_numeric_dtype(df[c])]
    groups = [c for c in df if c not in numeric and df[c].nunique() <= 12]
    if not numeric:
        return
    left, right = st.columns(2)
    column = left.selectbox("Column to plot", numeric, key=f"{task}-plot")
    colour = right.selectbox("Split by", ["(none)", *groups], key=f"{task}-split")
    if colour == "(none)":
        chart = alt.Chart(df[[column]].rename(columns={column: "value"})).mark_bar(color=TEAL)
        chart = chart.encode(x=alt.X("value", bin=alt.Bin(maxbins=30), title=column), y="count()")
    else:
        data = df[[column, colour]].set_axis(["value", "group"], axis=1)
        chart = alt.Chart(data).mark_boxplot(color=TEAL, size=22)
        chart = chart.encode(
            x=alt.X("value", title=column, scale=alt.Scale(zero=False)),
            y=alt.Y("group", title=colour),
        )
    st.altair_chart(chart.properties(height=220), width="stretch")

    corr = df[numeric].corr()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().reset_index()
    pairs.columns = ["Column A", "Column B", "Correlation"]
    pairs = pairs.reindex(pairs["Correlation"].abs().sort_values(ascending=False).index)
    st.subheader("Most strongly related columns")
    st.dataframe(pairs.head(6).round(3), hide_index=True, width="stretch")


def show_train(df, task, file_name):
    target = None
    if task != "clustering":
        target = st.selectbox("Target column", list(df.columns), len(df.columns) - 1)
    options = usable_features(df, target)
    if task == "clustering":
        options = [c for c in options if pd.api.types.is_numeric_dtype(df[c])]
    features = st.multiselect("Input columns", options, default=options)

    a, b, c = st.columns(3)
    model = a.selectbox("Model", MODELS[task])
    k, C, test_size = 3, 1.0, 0.2
    if task == "clustering":
        k = b.slider("Number of clusters (k)", 2, 10, 3)
    else:
        C = b.selectbox(
            "C (higher fits more closely)", [0.1, 1.0, 10.0, 100.0], 1,
            disabled=model == "random_forest", format_func=lambda v: f"{v:g}",
        )  # fmt: skip
        test_size = c.slider("Test share", 0.1, 0.4, 0.2, 0.05)
    scale = st.checkbox("Scale the numeric inputs", value=True)

    if st.button("Train model", type="primary"):
        settings = Settings(model, C=C, k=k, scale=scale, test_size=test_size)
        try:
            with st.spinner("Training"):
                bundle, details = train(df, task, settings, target, features, file_name)
        except (DataError, ValueError) as err:
            st.error(str(err))
            return
        runs = st.session_state.setdefault(f"{task}-runs", [])
        row = {"Run": len(runs) + 1, "Data": file_name, "Model": model}
        if task == "clustering":
            row["k"] = k
        else:
            row["C"] = "-" if model == "random_forest" else f"{C:g}"
            row["Test share"] = test_size
        row |= {"Scaled": "yes" if scale else "no", "Inputs": len(features)}
        runs.append(row | bundle["metrics"])
        st.session_state[f"{task}-last"] = (bundle, details)

    if f"{task}-last" in st.session_state:
        show_result(task, *st.session_state[f"{task}-last"])


def show_result(task, bundle, details):
    metrics = bundle["metrics"]
    st.subheader(f"Result: run {len(st.session_state[f'{task}-runs'])}")
    shown = [m for m in metrics if not m.startswith("baseline_") and m != "cv_std"]
    for box, name in zip(st.columns(len(shown)), shown, strict=True):
        box.metric(name, f"{metrics[name]:g}" if metrics[name] > 100 else f"{metrics[name]:.3f}")
    if task == "clustering":
        st.write("Average of each input per cluster")
        st.dataframe(details["profile"].round(2), width="stretch")
        return
    first = shown[0]
    st.caption(f"Baseline that ignores the inputs: {first} {metrics[f'baseline_{first}']:.3f}")
    if task == "regression":
        data = pd.DataFrame({"Actual": details["y_test"], "Predicted": details["pred"]})
        chart = alt.Chart(data).mark_circle(color=TEAL, opacity=0.5)
        st.altair_chart(chart.encode(x="Actual", y="Predicted"), width="stretch")
        return
    names = sorted(set(details["y_test"]))
    grid = confusion_matrix(details["y_test"], details["pred"], labels=names)
    data = pd.DataFrame(grid, index=names, columns=names).stack().reset_index()
    data.columns = ["Actual", "Predicted", "Count"]
    base = alt.Chart(data).encode(x=alt.X("Predicted", axis=alt.Axis(labelAngle=0)), y="Actual")
    cells = base.mark_rect().encode(
        color=alt.Color("Count", scale=alt.Scale(scheme="teals"), legend=None)
    )
    text = base.mark_text(size=15).encode(
        text="Count",
        color=alt.condition(
            alt.datum.Count > grid.max() / 2, alt.value("white"), alt.value("#1f2937")
        ),
    )
    st.altair_chart((cells + text).properties(height=260), width="stretch")


def show_history(task):
    runs = st.session_state.get(f"{task}-runs")
    if not runs:
        st.info("Train a model to see it here.")
        return
    table = pd.DataFrame(runs)
    metric, higher = SELECT_BY[task]
    best = table[metric].idxmax() if higher else table[metric].idxmin()
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"Best {metric}: run {table.loc[best, 'Run']} ({table.loc[best, metric]:.3f}).")
    st.download_button("Download as CSV", table.to_csv(index=False), f"{task}_runs.csv")


def show_predict(task):
    last = st.session_state.get(f"{task}-last")
    if not last:
        st.info("Train a model first.")
        return
    bundle = last[0]
    with st.form(f"{task}-predict"):
        values = feature_inputs(bundle["features"], f"{task}-predict")
        pressed = st.form_submit_button("Predict", type="primary")
    if pressed:
        result = predict_one(bundle, values)
        answer = result["prediction"]
        st.metric(
            bundle["target"] or "Cluster", f"{answer:.4g}" if isinstance(answer, float) else answer
        )
        if result["probabilities"]:
            st.write(result["probabilities"])
        if result["unfamiliar"] or result["outside_range"]:
            st.warning("This input is unlike the training data, so the answer may be unreliable.")
