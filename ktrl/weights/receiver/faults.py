"""Test-only switches for publication failures, read from the environment and off by default."""

from datetime import timedelta
import os


def fault_matches(stage: str, rank: int) -> bool:
    active = os.environ.get("KTRL_PUB_FAULT_STAGE")
    if not active or active != stage:
        return False
    target_rank = os.environ.get("KTRL_PUB_FAULT_RANK")
    if target_rank is None or target_rank == "":
        return True
    return int(target_rank) == rank


def resolve_publication_timeout() -> timedelta:
    if (
        os.environ.get("KTRL_PUB_FAULT_ALLOW_TEST_TIMEOUT") == "1"
        and os.environ.get("KTRL_PUB_BARRIER_TIMEOUT_S")
    ):
        seconds = float(os.environ["KTRL_PUB_BARRIER_TIMEOUT_S"])
        if seconds <= 0:
            raise ValueError(f"Invalid KTRL_PUB_BARRIER_TIMEOUT_S: {seconds!r}")
        return timedelta(seconds=seconds)
    return timedelta(minutes=15)
