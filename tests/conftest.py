import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_sandbox = tempfile.TemporaryDirectory()
os.environ.update(
    FARM_DATA=_sandbox.name,
    FARM_ADMIN_KEY="test-admin",
    FARM_ROVER_KEY="test-rover",
    OMP_NUM_THREADS="1",
)
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.store import DB


@pytest.fixture()
def client():
    DB.unlink(missing_ok=True)
    with TestClient(app) as c:
        yield c
