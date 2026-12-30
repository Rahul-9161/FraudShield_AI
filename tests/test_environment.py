"""Environment sanity tests for FraudShield AI."""

import sys

import fraudshield


def test_python_version_is_3_11() -> None:
    """Verify the active interpreter is Python 3.11."""
    assert sys.version_info[:2] == (3, 11)


def test_fraudshield_package_imports() -> None:
    """Verify the fraudshield package imports cleanly and exposes a version."""
    assert isinstance(fraudshield.__version__, str)
    assert fraudshield.__version__ != ""
