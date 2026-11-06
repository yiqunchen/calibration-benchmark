"""Fixtures shared by the Stan method tests."""
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def research_repository():
    """Source comparisons require the group's archived research files."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "binary-random-calibration").is_dir():
        pytest.skip("The full research checkout is required for this archive comparison")
    return root


@pytest.fixture(scope="session")
def installed_cmdstan():
    import cmdstanpy

    try:
        return cmdstanpy.cmdstan_path()
    except ValueError:
        pytest.skip("Install CmdStan to exercise the real sampler")
