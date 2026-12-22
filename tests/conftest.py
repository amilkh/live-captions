"""
Shared fixtures for the test suite.

Fast tests (no GPU, no network):
  pytest                        # runs test_filters + test_app + test_audio

Integration tests against running services:
  pytest --live -m live         # runs test_live.py
"""
import os
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

# Allow qwen_server to be imported without loading the GPU model
os.environ.setdefault("QWEN_SKIP_LOAD", "1")
# Keep transcripts written during tests out of the repository
os.environ["RECORDINGS_DIR"] = tempfile.mkdtemp(prefix="captions-test-")

PRESENTER_TOKEN = "test-presenter-token"
os.environ["PRESENTER_TOKEN"] = PRESENTER_TOKEN
os.environ["LOCAL_MODE"] = "false"
os.environ["RECORD_SESSIONS"] = "false"

FIXTURE_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Audio helpers (used by conftest fixtures and test_audio directly)
# ---------------------------------------------------------------------------

def make_silence(seconds: float = 2.0, sr: int = 16000) -> bytes:
    return b"\x00\x00" * int(sr * seconds)


def make_noise(seconds: float = 2.0, rms: float = 0.004, sr: int = 16000) -> bytes:
    rng = np.random.default_rng(42)
    samples = (rng.normal(0, rms, int(sr * seconds)) * 32767).astype(np.int16)
    return samples.tobytes()


def load_wav_pcm(path: Path) -> bytes:
    with wave.open(str(path)) as wf:
        return wf.readframes(wf.getnframes())


def load_wav_info(path: Path) -> dict:
    with wave.open(str(path)) as wf:
        return {
            "channels": wf.getnchannels(),
            "sample_width": wf.getsampwidth(),
            "framerate": wf.getframerate(),
            "nframes": wf.getnframes(),
        }


# ---------------------------------------------------------------------------
# Audio fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def pcm_silence() -> bytes:
    """3 seconds of true digital silence."""
    return make_silence(3.0)


@pytest.fixture(scope="session")
def pcm_near_silence() -> bytes:
    """3 seconds of sub-threshold noise (RMS ~0.004)."""
    return make_noise(3.0, rms=0.004)


@pytest.fixture(scope="session")
def pcm_speech_ja() -> bytes:
    """15 seconds of Japanese speech you supply (RMS ~0.10)."""
    path = FIXTURE_DIR / "speech_ja.wav"
    if not path.exists():
        pytest.skip("speech_ja.wav fixture missing - supply your own 16 kHz mono clip")
    return load_wav_pcm(path)


@pytest.fixture(scope="session")
def pcm_room_noise() -> bytes:
    """3 seconds of real room noise (RMS ~0.035)."""
    path = FIXTURE_DIR / "silence.wav"
    if not path.exists():
        return make_noise(3.0, rms=0.035)
    return load_wav_pcm(path)


# ---------------------------------------------------------------------------
# FastAPI fixtures - function-scoped client resets app.state each test
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def app():
    """Import the FastAPI app (no real ASR server needed)."""
    from app.main import app as _app
    return _app


@pytest.fixture()
def client(app):
    """Fresh TestClient per test - lifespan resets app.state each call."""
    from starlette.testclient import TestClient
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ---------------------------------------------------------------------------
# --live option
# ---------------------------------------------------------------------------

def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", default=False,
                     help="Run tests that require live services")


def pytest_configure(config):
    config.addinivalue_line("markers", "live: requires running services")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--live"):
        skip = pytest.mark.skip(reason="use --live to run against live services")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip)
