"""The decision rule for the gate: when to trust the model and when to ask a person.

The limit was chosen from out-of-fold predictions on the training data, see
scripts/analysis.py. The two car models are one group because a gate treats them alike.
"""

GROUPS = {"bus": "Bus", "van": "Van", "opel": "Car", "saab": "Car"}
CONFIDENCE_LIMIT = 0.70


def group_chances(probabilities):
    out = {}
    for name, p in probabilities.items():
        out[GROUPS[name]] = out.get(GROUPS[name], 0.0) + p
    return out


def decide(result):
    """Return the vehicle group, its confidence and the reasons for a manual check."""
    chances = group_chances(result["probabilities"])
    group = max(chances, key=chances.get)
    reasons = []
    if chances[group] < CONFIDENCE_LIMIT:
        reasons.append(f"The confidence is below {CONFIDENCE_LIMIT:.0%}.")
    if result["unfamiliar"]:
        reasons.append("The outline is unlike the ones the model was trained on.")
    if result["outside_range"]:
        reasons.append(f"Outside the training range: {', '.join(result['outside_range'])}.")
    return {"group": group, "confidence": chances[group], "chances": chances, "reasons": reasons}
