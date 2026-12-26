"""The directory guide in ktrl/README.md must list every module, and training must not depend on manual checks."""
import ast
from pathlib import Path
import re
import unittest


KTRL = Path(__file__).resolve().parents[2] / "ktrl"


class LayoutTest(unittest.TestCase):
    def test_readme_lists_every_module(self):
        guide = (KTRL / "README.md").read_text(encoding="utf-8").split("\n## 目录\n", 1)[1].split("\n## ", 1)[0]
        listed = []
        for section in guide.split("\n### ")[1:]:
            folder = re.match(r"`(.+?)/`", section).group(1)
            folder = "" if folder == "ktrl" else folder + "/"
            listed += [folder + name for name in re.findall(r"^\| `(\w+\.py)` \| \S", section, re.M)]
        actual = [path.relative_to(KTRL).as_posix() for path in KTRL.rglob("*.py") if path.name != "__init__.py"]
        self.assertEqual(sorted(listed), sorted(actual))

    def test_training_does_not_import_manual_checks(self):
        for path in KTRL.rglob("*.py"):
            if "checks" in path.relative_to(KTRL).parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                         [f"{node.module or ''}.{alias.name}" for alias in node.names] if isinstance(node, ast.ImportFrom) else [])
                self.assertFalse([name for name in names if "checks" in name.split(".")], path)


if __name__ == "__main__":
    unittest.main()
