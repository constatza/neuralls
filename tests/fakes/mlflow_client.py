"""A server tracking store that no test contacts.

Tests hand it to code that takes a store; a test whose code would open a client on it
substitutes a fake client.
"""

from __future__ import annotations

from neuralls.platform.config.tracking_store import ServerStore

FAKE_STORE = ServerStore(url="http://fake-mlflow.test")
