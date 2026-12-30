"""Every third-party GitHub Action is pinned to a commit, never to a tag or a branch.

A tag can be moved: whoever controls (or breaks into) an action's repository can point ``v4`` at new
code, which then runs in these workflows with their secrets and, on a release, builds or publishes what
users install. A full commit SHA cannot be moved. The version stays readable as a comment, which is
also what a bump changes. GitHub refuses an unpinned action in this repository as well (Settings,
Actions, "Require actions to be pinned to a full-length commit SHA"); this test says so before a push.
"""
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(?P<ref>\S+)(?P<rest>.*)$")
PINNED = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}")
VERSION = re.compile(r"\s+# v\d+\.\d+\.\d+")

pytestmark = pytest.mark.skipif(
    not (ROOT / ".github" / "workflows").is_dir(), reason="no workflows here (an unpacked sdist)"
)


def _uses():
    for path in sorted((ROOT / ".github").rglob("*.y*ml")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = USES.match(line)
            if m and not m["ref"].startswith("./"):  # a local action is this repository's own commit
                yield f"{path.relative_to(ROOT)}:{number}", m["ref"], m["rest"]


def test_every_action_is_pinned_to_a_commit_with_its_version_as_a_comment():
    found = list(_uses())
    assert len(found) > 5, "no 'uses:' lines found: has the workflow layout changed?"
    loose = [
        f"{where}: {ref}{rest}"
        for where, ref, rest in found
        if not PINNED.fullmatch(ref) or not VERSION.match(rest)
    ]
    assert not loose, (
        "Pin these to a full commit SHA with the version as a comment, e.g. "
        "'actions/checkout@<40 hex> # v7.0.1' (gh api repos/<owner>/<repo>/commits/<tag> --jq .sha):\n  "
        + "\n  ".join(loose)
    )


def test_one_action_version_has_one_commit():
    commits = {}
    for where, ref, rest in _uses():
        action, _, sha = ref.partition("@")
        commits.setdefault((action, rest.strip()), set()).add(sha)
    split = {key: shas for key, shas in commits.items() if len(shas) > 1}
    assert not split, f"the same version is pinned to different commits: {split}"
