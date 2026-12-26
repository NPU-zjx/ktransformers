"""ALFWorld, ScienceWorld and EnvScaler, played through SharedEpisode of SevenTask's shared_tasks.py."""

from functools import lru_cache
import os
from pathlib import Path
import sys


def import_shared_tasks(folder=None):
    if folder:
        folder = str(Path(folder).resolve())
        if folder not in sys.path:
            sys.path.insert(0, folder)
    import shared_tasks

    return shared_tasks


@lru_cache(maxsize=8)
def check_bundle(bundle, expected_sha256, folder):
    actual = import_shared_tasks(folder).verify(Path(bundle))
    if actual != expected_sha256:
        raise ValueError(
            f"Worker asset digest differs from the benchmark contract: got {actual}, expected {expected_sha256}"
        )


class SevenTaskEnvironment:
    def __init__(self, row, *, bundle=None, bridge_python=None, shared_tasks_dir=None):
        extra = row["extra_info"]
        task = extra["benchmark_task"]
        bundle = str(Path(bundle or os.environ["SEVENTASK_BUNDLE"]).resolve())
        bridge_python = str(bridge_python or os.environ["SEVENTASK_BRIDGE_PYTHON"])
        check_bundle(bundle, extra["asset_sha256"], shared_tasks_dir)
        shared_tasks = import_shared_tasks(shared_tasks_dir)
        self.info = dict(game=extra["game"], benchmark_task=task)
        self.max_action_tokens = int(shared_tasks.TASKS[task]["max_action_tokens"])
        self.episode = shared_tasks.SharedEpisode(
            task, extra["game"], extra["split"], bundle, bridge_python, dict(os.environ))
        if row["prompt"] != self.episode.messages:
            self.close()
            raise ValueError("Dataset and live reset prompts disagree")

    @property
    def messages(self):
        return self.episode.messages

    @property
    def tools(self):
        return self.episode.tools

    @property
    def stop_reason(self):
        return "env_done" if self.episode.state.get("done") else "turn_limit"

    def step(self, action):
        _, _, done = self.episode.invalid_thought() if action is None else self.episode.step(action)
        return done

    def reward(self):
        return self.episode.final_reward()

    def close(self):
        self.episode.close()
