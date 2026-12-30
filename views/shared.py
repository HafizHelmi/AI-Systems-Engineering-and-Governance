import streamlit as st


def feature_inputs(features, key, start=None):
    """One input box per feature, three to a row. Returns the values entered."""
    start, values = start or {}, {}
    columns = st.columns(3)
    for i, (name, rule) in enumerate(features.items()):
        box, first = columns[i % 3], start.get(name, rule["default"])
        if rule["type"] == "number":
            hint = f"Training range: {rule['min']:g} to {rule['max']:g}"
            values[name] = box.number_input(
                name, value=float(first), help=hint, key=f"{key}-{name}"
            )
        else:
            options = rule["options"]
            values[name] = box.selectbox(name, options, options.index(first), key=f"{key}-{name}")
    return values
