from models import Action, Observation, Reward

class OfficeEnv:
    def __init__(self, task):
        self.task = task
        self.max_steps = 5
        self.reset()

    def reset(self):
        self.current_text = self.task["input"]
        self.step_count = 0
        self.score = 0.0
        self.done = False
        self.history = []
        return self.state()

    def state(self):
        return Observation(
            current_text=self.current_text,
            step_count=self.step_count,
            remaining_steps=self.max_steps - self.step_count,
            score=self.score
        )

    def step(self, action):
        reward = 0.0
        reason = []

        if isinstance(action, dict):
            action_obj = Action(**action)
        else:
            action_obj = action

        action_type = action_obj.action_type
        content = (action_obj.content or "").lower()

        self.step_count += 1

        # Reward shaping
        if action_type in self.task["expected_actions"]:
            reward += 0.4
            reason.append("correct_action")
        else:
            reward -= 0.2
            reason.append("wrong_action")

        if self.task["keyword"] in content:
            reward += 0.4
            reason.append("correct_content")

        # Time penalty
        reward -= 0.05

        # Track history
        self.history.append({
            "action": action_type,
            "content": content
        })

        # Update score
        self.score += reward
        self.score = max(0.0, min(1.0, self.score))

        # Done condition: finish early once all expected actions are covered,
        # otherwise stop at max_steps.
        expected_actions = set(self.task["expected_actions"])
        seen_actions = {item["action"] for item in self.history}
        objectives_completed = expected_actions.issubset(seen_actions)

        if objectives_completed or self.step_count >= self.max_steps:
            self.done = True

        return self.state(), Reward(value=reward, reason="|".join(reason)), self.done, {}