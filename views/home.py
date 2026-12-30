import json
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

from mlops_lab.client import api_url, get_model_info, get_prediction
from mlops_lab.gate import GROUPS, decide
from mlops_lab.predict import FeatureError

from .shared import feature_inputs

EXAMPLES = Path(__file__).resolve().parent.parent / "data" / "examples.json"


def render():
    st.title("Vehicle type checker")
    st.write(
        "A gate camera sees a vehicle's outline. This model uses 18 measurements of that "
        "outline to tell a **bus**, a **van** and a **car** apart."
    )
    try:
        info = get_model_info("classification")
    except (FileNotFoundError, requests.RequestException) as err:
        st.error(f"The model is not available. {err}")
        return
    if set(info["classes"]) != set(GROUPS):
        st.info("The saved model was trained on other data. Use the Classification page instead.")
        return
    source = f"the API at {api_url()}" if api_url() else "the model file inside this app"
    st.caption(f"Predictions come from {source}.")

    examples = json.loads(EXAMPLES.read_text())
    choice = st.selectbox("Start from an example outline", list(examples))
    with st.form("vehicle"):
        with st.expander("Outline measurements (18)", expanded=False):
            values = feature_inputs(info["features"], f"home-{choice}", examples[choice])
        pressed = st.form_submit_button("Check vehicle", type="primary")

    if pressed:
        try:
            show(get_prediction("classification", values))
        except FeatureError as err:
            st.error(f"The input was rejected. {err}")
        except requests.RequestException as err:
            st.error(f"The API did not answer. {err}")

    m = info["metrics"]
    st.caption(
        f"Model: {info['model_name']} (C = {info['settings']['C']:g}), trained on "
        f"{info['train_rows']} outlines. Test accuracy {m['accuracy']:.1%} on four vehicle models."
    )
    st.caption(
        "Coursework demo. The data comes from four toy vehicles photographed in a laboratory, "
        "so do not use it to charge or stop real drivers."
    )


def show(result):
    d = decide(result)
    left, right = st.columns([1, 2])
    left.metric("Vehicle type", d["group"])
    left.metric("Confidence", f"{d['confidence']:.0%}")
    chart = pd.DataFrame({"Type": list(d["chances"]), "Chance": list(d["chances"].values())})
    bars = (
        alt.Chart(chart)
        .mark_bar(size=22, color="#0f766e")
        .encode(
            x=alt.X(
                "Chance", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None
            ),
            y=alt.Y("Type", sort="-x", title=None),
        )
    )
    right.altair_chart(bars.properties(height=150), width="stretch")
    if d["reasons"]:
        st.warning("**Send to an operator.** " + " ".join(d["reasons"]))
    else:
        st.success("**Accept automatically.** The model is confident and the outline is familiar.")
