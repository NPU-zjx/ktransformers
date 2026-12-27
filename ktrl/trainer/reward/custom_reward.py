"""Score answers with a function from the recipe, called the way veRL calls a custom_reward_function."""

from copy import deepcopy
import inspect
import math

from ktrl.trainer.extension import load_object

ARGUMENTS = ("data_source", "solution_str", "ground_truth", "extra_info")


def load_custom_reward(reward):
    """`reward` is the resolved recipe entry. Returns score(question, text) -> {"score": float, "info": {...}}."""
    name, kwargs = reward["function"], reward["kwargs"]
    function = load_object(reward["path"], name, reward["sha256"])
    if inspect.iscoroutinefunction(function):
        raise ValueError(f"reward.function {name} is async, which KTRL does not support")
    try:
        inspect.signature(function).bind(**{**dict.fromkeys(ARGUMENTS), **kwargs})
    except TypeError as error:
        raise ValueError(f"reward.function {name} must accept {', '.join([*ARGUMENTS, *kwargs])}: {error}") from error

    def score(question, text):
        values = (question["data_source"], text, question["ground_truth"], question["extra_info"])
        try:
            result = function(**{**dict(zip(ARGUMENTS, deepcopy(values))), **kwargs})
            info = dict(result) if isinstance(result, dict) else {"score": result}
            value = float(info.pop("score"))
        except Exception as error:
            raise RuntimeError(f"reward.function {name} failed on data row {question['dataset_row']}") from error
        if not math.isfinite(value):
            raise ValueError(f"reward.function {name} returned {value} for data row {question['dataset_row']}")
        return {"score": value, "info": info}

    return score
