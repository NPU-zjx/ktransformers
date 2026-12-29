"""When the memory observer runs: only if the recipe names its directory or SEVENTASK_OBSERVER_LEVEL is set."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ktrl.trainer import online_native
from ktrl.trainer.multiturn import actor_entry


class Stop(Exception):
    pass


CASES = (  # formal_observer_dir in the recipe, SEVENTASK_OBSERVER_LEVEL, expected
    (False, None, "off"), (False, "", "off"), (False, "formal", "config"), (False, "audit", "error"),
    (True, None, "error"), (True, "audit", "error"), (True, "formal", "sampler"),
)


class ObserverTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def each_case(self, check):
        for number, (directory, level, expected) in enumerate(CASES):
            environment = {k: v for k, v in os.environ.items() if k not in ("SEVENTASK_OBSERVER_LEVEL", "GPU_PROFILE_OUT", "P4_PROFILE_ALL_UPDATES")}
            if level is not None:
                environment["SEVENTASK_OBSERVER_LEVEL"] = level
            multiturn = dict(enabled=True, client_semaphore_cap=64, formal_observer_dir="observer" if directory else None)
            with self.subTest(directory=directory, level=level), patch.dict(os.environ, environment, clear=True):
                check(self.folder / str(number), dict(multiturn=multiturn), expected)

    def recorded(self, out):
        """Roles and caps in profiles/observer-config-*.jsonl."""
        return [(row["role"], row["client_semaphore_cap"]) for file in out.glob("profiles/observer-config-*.jsonl")
                for row in map(json.loads, file.read_text().splitlines())]

    def test_controller(self):
        recipe = self.folder / "recipe.yaml"
        recipe.touch()

        def check(out, plan, expected):
            plan["runtime"] = dict(cuda_visible_devices="0", export_min_free_gib=0)
            with patch.multiple(online_native, load_plan=lambda *a, **k: plan, check_request=lambda *a, **k: None, guard_gpu=lambda **k: None,
                                save_source=lambda out: "source"), patch.object(online_native, "Controller") as controller:
                if expected == "error":
                    with self.assertRaisesRegex(RuntimeError, "needs SEVENTASK_OBSERVER_LEVEL=formal"):
                        online_native.run(recipe, out)
                    self.assertFalse(out.exists())
                    return
                online_native.run(recipe, out)
            controller.return_value.run.assert_called_once_with()
            self.assertEqual(self.recorded(out), [] if expected == "off" else [("driver", 64)])
        self.each_case(check)
        with patch.dict(os.environ, {"SEVENTASK_OBSERVER_LEVEL": "formal"}):  # Single-turn runs have no observer.
            check(self.folder / "single", dict(multiturn=dict(enabled=False)), "off")

    def test_actor(self):
        def check(out, plan, expected):
            with patch.multiple(actor_entry, load_plan=lambda *a, **k: plan, init_distributed=lambda plan: 3), \
                    patch.object(actor_entry, "start_actor_allocator_observer", return_value=("adapter", "sha")) as sampler, \
                    patch.object(actor_entry, "first_round", side_effect=Stop) as first_round:
                with self.assertRaises(RuntimeError if expected == "error" else Stop):
                    actor_entry.main(Path("recipe"), Path("batch"), out / "round" / "actor")
            if expected == "error":
                first_round.assert_not_called()
                return
            self.assertEqual(self.recorded(out), [] if expected == "off" else [("actor", 64)])
            self.assertEqual(sampler.call_count, expected == "sampler")
            self.assertEqual(first_round.call_args.kwargs["allocator_adapter"], "adapter" if expected == "sampler" else None)
        self.each_case(check)


if __name__ == "__main__":
    unittest.main()
