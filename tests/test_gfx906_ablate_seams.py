# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Ported from DodoidOfficial/project-906 (Apache-2.0),
# https://github.com/DodoidOfficial/project-906 -- the two-job test design is theirs:
# assert each arm switches its own seam, and assert every arm still has a call site.
"""Tests for the marginal-cost ablation seams (``vllm/gfx906_ablate.py``).

CPU-only, no device, no distributed init. Two jobs, both about the same failure mode
-- an arm that does nothing reads as "that subsystem is free":

* 1. The mask is parsed from the environment at import, and each arm switches exactly
  its own seam. 2. **Every arm in ``ARMS`` still has a call site in the tree.** Seams
  get moved or renamed during refactors; a seamless arm then measures the baseline,
  and the resulting table says the whole step is free. This is the check that catches
  it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import vllm.gfx906_ablate as ablate

REPO = Path(__file__).resolve().parents[1]

#: arm -> (file, marker) that must exist for the arm to be real. Add an entry in the
#: same commit that wires a seam; ``test_every_arm_has_a_registered_site`` fails
#: otherwise.
SEAM_SITES: dict[str, tuple[str, str]] = {
    "ar": ("vllm/distributed/communication_op.py", 'ablate.on("ar")'),
    "moe": ("vllm/models/mistral/mistral5/amd/moe.py", 'ablate.on("moe")'),
    "moe_experts": (
        "vllm/models/mistral/mistral5/amd/moe.py",
        'ablate.on("moe_experts")',
    ),
    "gdp_mixer": (
        "vllm/models/mistral/mistral5/amd/gdp.py",
        'ablate.on("gdp_mixer")',
    ),
    "wide_residual": (
        "vllm/models/mistral/mistral5/amd/wide_residual.py",
        'ablate.on("wide_residual")',
    ),
}


def _run_with_env(code: str, env_extra: dict[str, str] | None):
    env = dict(os.environ)
    env.pop("VLLM_GFX906_ABLATE", None)
    env.update(env_extra or {})
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    # Importing vllm can print to stdout; the probe's own line is the last one.
    return out.stdout.strip().splitlines()[-1]


def test_default_off_in_a_fresh_process():
    """Unset env => no seam active, so a production boot is untouched."""
    code = "import vllm.gfx906_ablate as a;print(len(a.MASK), a.active(), a.on('ar'))"
    assert _run_with_env(code, None) == "0 False False"


@pytest.mark.parametrize(
    "spec,expected",
    [("ar", {"ar"}), (" ar ", {"ar"}), ("ar;ar", {"ar"})],
)
def test_mask_parsing(spec: str, expected: set[str]):
    """Semicolons and whitespace work; each arm switches exactly its own seam."""
    code = (
        "import vllm.gfx906_ablate as a;"
        "print(sorted(a.MASK), " + ", ".join(f"a.on({n!r})" for n in ablate.ARMS) + ")"
    )
    out = _run_with_env(code, {"VLLM_GFX906_ABLATE": spec})
    listed, rest = out.split("]", 1)
    assert eval(listed + "]") == sorted(expected)  # noqa: S307 - test-local
    flags = [f.strip() for f in rest.split()]
    assert flags == [str(n in expected) for n in ablate.ARMS], (
        f"spec={spec!r}: arm switched the wrong seam"
    )


def test_unknown_arm_is_false_and_reported():
    """A typo must read as 'never fired', never as a seam that quietly does nothing."""
    code = (
        "import vllm.gfx906_ablate as a;"
        "print(a.unknown(), a.on('typo_arm'), a.on('ar'))"
    )
    assert (
        _run_with_env(code, {"VLLM_GFX906_ABLATE": "typo_arm,ar"})
        == "['typo_arm'] False True"
    )


def test_banner_separates_live_from_typo():
    """The banner must not let a typo look like a live arm in the serve log."""
    saved_mask, saved_raw = ablate.MASK, ablate._RAW
    try:
        ablate.MASK, ablate._RAW = frozenset({"typo_arm", "ar"}), "typo_arm,ar"
        line = ablate.banner()
        assert "ACTIVE ARMS ['ar']" in line
        assert "UNKNOWN ARMS IGNORED: ['typo_arm']" in line
        ablate.MASK, ablate._RAW = frozenset(), ""
        assert "no known arm active" in ablate.banner()
        assert "-- this boot is production" in ablate.banner()
    finally:
        ablate.MASK, ablate._RAW = saved_mask, saved_raw


def test_every_arm_has_a_registered_site():
    """An arm added without a seam would make a typo look like a result."""
    assert set(ablate.ARMS) == set(SEAM_SITES), (
        "ARMS and SEAM_SITES disagree; wire the seam and register it in the same commit"
    )


@pytest.mark.parametrize("arm", list(SEAM_SITES))
def test_registered_sites_still_exist(arm: str):
    """The call site must still exist, or the arm would measure the baseline."""
    rel, marker = SEAM_SITES[arm]
    text = (REPO / rel).read_text()
    assert marker in text, f"{arm}: seam marker {marker!r} vanished from {rel}"
