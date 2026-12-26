"""A complete multi-turn environment: guess a number between 1 and 100. See "接入自己的环境" in README.md."""


class GuessNumber:
    tools = None
    max_action_tokens = 512

    def __init__(self, row, turns=8):
        self.messages = list(row["prompt"])
        self.target = row["extra_info"]["target"]
        self.turns_left = turns
        self.solved = False

    def step(self, action):
        self.turns_left -= 1
        if action is None or not action.isdigit():
            reply = "Answer with a number."
        elif int(action) == self.target:
            self.solved, reply = True, "Correct."
        else:
            reply = "Higher." if int(action) < self.target else "Lower."
        self.messages += [dict(role="assistant", content=action or ""), dict(role="user", content=reply)]
        return self.solved or self.turns_left == 0

    def reward(self):
        return float(self.solved)

    def close(self):
        pass
