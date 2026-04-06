TASKS = {
    "easy": {
        "description": "Identify spam email",
        "input": "This is a spam email offering money",
        "expected_actions": ["classify"],
        "keyword": "spam"
    },

    "medium": {
        "description": "Handle refund request",
        "input": "Customer requests refund for order",
        "expected_actions": ["reply"],
        "keyword": "refund"
    },

    "hard": {
        "description": "Handle angry customer with escalation",
        "input": "URGENT: Customer angry wants refund and manager",
        "expected_actions": ["reply", "escalate"],
        "keyword": "manager"
    }
}