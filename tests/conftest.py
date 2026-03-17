"""
pytest configuration and shared fixtures.

Configures test paths, sets PYTHONPATH, and provides common fixtures
used across the test suite.
"""

import sys
import os
import pytest

# Ensure the project root is always on sys.path for all tests
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def pytest_configure(config) -> None:
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with -m 'not slow')"
    )
    config.addinivalue_line(
        "markers", "requires_models: marks tests that need trained model files"
    )
    config.addinivalue_line(
        "markers", "requires_kafka: marks tests that need a running Kafka broker"
    )
