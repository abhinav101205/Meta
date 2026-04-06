def grade(task, history):
    if not history:
        return 0.0

    expected_actions = set(task["expected_actions"])
    observed_actions = {item.get("action", "") for item in history}

    action_match = 0.0
    if expected_actions:
        action_match = len(expected_actions.intersection(observed_actions)) / len(expected_actions)

    keyword = task.get("keyword", "").lower()
    content_hits = 0
    for item in history:
        content = (item.get("content") or "").lower()
        if keyword and keyword in content:
            content_hits += 1

    content_match = content_hits / len(history)

    # Weighted scoring to reward both correct action selection and content quality.
    score = (0.7 * action_match) + (0.3 * content_match)
    return round(max(0.0, min(1.0, score)), 4)