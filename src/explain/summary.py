def explain(detector_outputs):
    summary = {}

    for name, out in detector_outputs.items():
        summary[name] = {
            "prob": out.prob,
            "confidence": out.confidence,
            "reason": out.reason
        }

    return summary

