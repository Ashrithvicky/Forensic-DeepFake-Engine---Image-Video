def apply_abstention(final):
    """
    Enforce system-level abstention rules.
    """
    if final["confidence"] is None:
        return "INCONCLUSIVE"

    if final["confidence"] < 0.45:
        return "INCONCLUSIVE"

    if final["score"] is None:
        return "INCONCLUSIVE"

    return final["verdict"]
