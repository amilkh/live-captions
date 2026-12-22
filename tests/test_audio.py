"""
Audio regression tests.

Validates that:
- WAV fixture files have the expected format (16 kHz, 16-bit, mono)
- RMS levels are in the expected ranges and haven't changed
- The silence/speech threshold correctly classifies each fixture
- The PCM→WAV roundtrip is lossless

Run: pytest tests/test_audio.py
"""
import io
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import FIXTURE_DIR, load_wav_info, load_wav_pcm, make_noise, make_silence

# RMS helper that mirrors the implementation used in asr/qwen_server.py
def rms(pcm: bytes) -> float:
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32767.0
    return float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0


SILENCE_THRESHOLD = 0.02  # must match qwen_server.SILENCE_RMS_THRESHOLD


# ---------------------------------------------------------------------------
# Fixture file format regression
# ---------------------------------------------------------------------------

class TestFixtureFormat:
    """Every WAV fixture must be 16 kHz, 16-bit, mono - matching browser PCM output."""

    @pytest.mark.parametrize("name", [
        "silence.wav",
        "true_silence.wav",
        "near_silence.wav",
        "speech_ja.wav",
    ])
    def test_fixture_is_16khz_mono_16bit(self, name):
        path = FIXTURE_DIR / name
        if not path.exists():
            pytest.skip(f"{name} not present - supply your own 16 kHz mono clip")
        info = load_wav_info(path)
        assert info["channels"] == 1,      f"{name}: expected mono, got {info['channels']} channels"
        assert info["sample_width"] == 2,  f"{name}: expected 16-bit, got {info['sample_width']*8}-bit"
        assert info["framerate"] == 16000, f"{name}: expected 16 kHz, got {info['framerate']} Hz"
        assert info["nframes"] > 0,        f"{name}: file is empty"

    @pytest.mark.parametrize("name", [
        "silence.wav",
        "true_silence.wav",
        "near_silence.wav",
        "speech_ja.wav",
    ])
    def test_fixture_duration_is_reasonable(self, name):
        path = FIXTURE_DIR / name
        if not path.exists():
            pytest.skip(f"{name} not present")
        info = load_wav_info(path)
        seconds = info["nframes"] / info["framerate"]
        assert seconds >= 1.0,  f"{name}: too short ({seconds:.1f}s)"
        assert seconds <= 60.0, f"{name}: suspiciously long ({seconds:.1f}s)"


# ---------------------------------------------------------------------------
# RMS regression - values must stay within known ranges
# ---------------------------------------------------------------------------

class TestRmsRegression:
    """RMS values from fixture files must match expected ranges.

    These pin the signal levels so a codec change or fixture re-extraction
    that silently alters the audio level will be caught immediately.
    """

    def test_true_silence_rms_is_zero(self):
        pcm = make_silence(1.0)
        assert rms(pcm) == 0.0

    def test_near_silence_rms_is_below_threshold(self):
        pcm = make_noise(1.0, rms=0.004)
        assert rms(pcm) < SILENCE_THRESHOLD

    def test_room_noise_rms_is_nonzero_and_below_speech(self):
        path = FIXTURE_DIR / "silence.wav"
        if not path.exists():
            pytest.skip("silence.wav fixture missing")
        val = rms(load_wav_pcm(path))
        # Real room background noise is non-zero but well below speech
        assert 0.001 < val < 0.15, \
            f"Room noise RMS out of expected range: {val:.4f}"

    def test_speech_rms_is_well_above_threshold(self):
        path = FIXTURE_DIR / "speech_ja.wav"
        if not path.exists():
            pytest.skip("speech_ja.wav fixture missing")
        val = rms(load_wav_pcm(path))
        assert val > SILENCE_THRESHOLD * 2, \
            f"Speech RMS too low ({val:.4f}) - fixture may be corrupted"

    def test_synthetic_speech_is_above_threshold(self):
        pcm = make_noise(1.0, rms=0.10)
        assert rms(pcm) > SILENCE_THRESHOLD

    @pytest.mark.parametrize("name,expected_below", [
        ("true_silence.wav", True),
        ("near_silence.wav", True),
        # silence.wav is real room background noise (RMS ~0.035 > 0.02)
        ("silence.wav",      False),
        ("speech_ja.wav",    False),
    ])
    def test_threshold_classification(self, name, expected_below):
        path = FIXTURE_DIR / name
        if not path.exists():
            pytest.skip(f"{name} fixture missing")
        val = rms(load_wav_pcm(path))
        is_below = val < SILENCE_THRESHOLD
        assert is_below == expected_below, (
            f"{name}: RMS={val:.4f}, expected_below_threshold={expected_below}"
        )


# ---------------------------------------------------------------------------
# PCM ↔ WAV roundtrip
# ---------------------------------------------------------------------------

class TestPcmWavRoundtrip:
    """Encoding PCM to WAV and decoding must be lossless."""

    def _pcm_to_wav(self, pcm: bytes, sr: int = 16000) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm)
        return buf.getvalue()

    def _wav_to_pcm(self, wav: bytes) -> bytes:
        buf = io.BytesIO(wav)
        with wave.open(buf) as wf:
            return wf.readframes(wf.getnframes())

    def test_silence_roundtrip_is_lossless(self):
        pcm = make_silence(0.5)
        assert self._wav_to_pcm(self._pcm_to_wav(pcm)) == pcm

    def test_noise_roundtrip_is_lossless(self):
        pcm = make_noise(0.5, rms=0.05)
        assert self._wav_to_pcm(self._pcm_to_wav(pcm)) == pcm

    def test_wav_header_has_correct_params(self):
        pcm = make_noise(0.5, rms=0.05)
        buf = io.BytesIO(self._pcm_to_wav(pcm))
        with wave.open(buf) as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            assert wf.getnframes() == len(pcm) // 2

    def test_sample_count_matches_duration(self):
        sr, dur = 16000, 2.0
        pcm = make_silence(dur, sr=sr)
        assert len(pcm) == int(sr * dur) * 2  # 2 bytes per 16-bit sample

    @pytest.mark.parametrize("name", ["speech_ja.wav", "silence.wav"])
    def test_fixture_pcm_roundtrip(self, name):
        path = FIXTURE_DIR / name
        if not path.exists():
            pytest.skip(f"{name} fixture missing")
        original = load_wav_pcm(path)
        roundtripped = self._wav_to_pcm(self._pcm_to_wav(original))
        assert original == roundtripped, f"{name}: PCM→WAV→PCM roundtrip is not lossless"


# ---------------------------------------------------------------------------
# Signal integrity checks
# ---------------------------------------------------------------------------

class TestSignalIntegrity:
    """Sanity checks on the raw PCM data in fixture files."""

    def test_true_silence_is_all_zeros(self):
        path = FIXTURE_DIR / "true_silence.wav"
        if not path.exists():
            pytest.skip("true_silence.wav fixture missing")
        pcm = load_wav_pcm(path)
        assert all(b == 0 for b in pcm), "true_silence.wav should contain only zero bytes"

    def test_speech_has_positive_and_negative_samples(self):
        path = FIXTURE_DIR / "speech_ja.wav"
        if not path.exists():
            pytest.skip("speech_ja.wav fixture missing")
        samples = np.frombuffer(load_wav_pcm(path), dtype=np.int16)
        assert np.any(samples > 0) and np.any(samples < 0), \
            "speech_ja.wav should have both positive and negative samples"

    def test_speech_peak_is_reasonable(self):
        path = FIXTURE_DIR / "speech_ja.wav"
        if not path.exists():
            pytest.skip("speech_ja.wav fixture missing")
        samples = np.frombuffer(load_wav_pcm(path), dtype=np.int16)
        peak = np.max(np.abs(samples)) / 32767.0
        assert 0.05 < peak < 1.0, f"Unexpected peak level: {peak:.3f}"

    def test_near_silence_has_no_dc_bias(self):
        pcm = make_noise(1.0, rms=0.004)
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        dc_offset = abs(np.mean(samples)) / 32767.0
        assert dc_offset < 0.01, f"Unexpected DC bias: {dc_offset:.4f}"
