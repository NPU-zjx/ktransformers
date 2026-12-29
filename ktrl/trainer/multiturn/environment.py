"""What a multi-turn environment provides, and which one a recipe selects."""

from functools import partial
from typing import Any, Protocol

from ktrl.trainer.extension import load_object


class Environment(Protocol):
    """One episode. KTRL creates it as `Class(row, **kwargs)`, where row holds the prompt and extra_info of a data row.

    KTRL generates the actions and builds the tokens, masks and log probabilities.
    An environment may also set `info`, a dict that is copied into the episode records,
    and `stop_reason`, the text recorded when step() returns True (default "env_done").
    """

    messages: list[dict[str, Any]]  # The whole conversation. It starts as the prompt and only ever grows.
    tools: list[dict[str, Any]] | None  # Tool descriptions for the chat template.
    max_action_tokens: int  # Limit for one generated turn, including the thought.

    def step(self, action: str | None) -> bool:
        """Append the assistant message and at least one reply to `messages`. Return True when the episode is over.

        action is None if the model did not finish its thought, so there is nothing to execute.
        Answer a wrong action in `messages`. An exception here stops the training.
        """

    def reward(self) -> float:
        """Called once, after the last step. The episode may have ended early at the token limit."""

    def close(self) -> None:
        """Release processes and files. Called for every episode, also after an error."""


def environment_factory(multiturn):
    """Return a function that starts an episode from a data row."""
    custom = multiturn.get("environment")
    if custom:
        return partial(load_object(custom["path"], custom["name"], custom["sha256"]), **custom["kwargs"])
    from ktrl.trainer.multiturn.seventask import SevenTaskEnvironment

    return partial(SevenTaskEnvironment, **{key: multiturn.get(key) for key in ("bundle", "bridge_python", "shared_tasks_dir")})
