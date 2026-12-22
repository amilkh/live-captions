"""
Unit tests for audio and text filtering logic.
No GPU, no network - runs in < 1s.
"""
import os
import numpy as np
import pytest

os.environ["QWEN_SKIP_LOAD"] = "1"

from asr.qwen_server import (
    _is_hallucination,
    _is_repetitive_loop,
    _chunk_rms,
    _ends_mid_sentence_en,
    _stable_prefix,
    _stable_prefix_ja,
)
from asr.whisper_api_server import _rms as _cloud_rms, _pcm_to_wav


# ---------------------------------------------------------------------------
# Hallucination detection
# ---------------------------------------------------------------------------

class TestHallucination:
    REAL_HALLUCINATIONS = [
        "ご視聴ありがとうございました",
        "ありがとうございました",
        "Thank you for watching.",
        "Thank you.",
        "[Music]",
        "[Applause]",
        "字幕は自動生成されています",
        "チャンネル登録をお願いします",
    ]

    REAL_SPEECH = [
        "この図は気温の変化を説明するものです。",
        "次の表では地域ごとの数字を比べます。",
        "The average temperature this week is 12.5 degrees.",
        "APIとはApplication Programming Interfaceの略です。",
        "リストとタプルの違いについて説明します。",
        # Short but real
        "はい。",
        "なるほど。",
        "OK.",
    ]

    @pytest.mark.parametrize("text", REAL_HALLUCINATIONS)
    def test_known_hallucinations_are_caught(self, text):
        assert _is_hallucination(text), f"Should filter: {text!r}"

    @pytest.mark.parametrize("text", REAL_SPEECH)
    def test_real_speech_passes_through(self, text):
        assert not _is_hallucination(text), f"Should not filter: {text!r}"

    def test_hallucination_with_trailing_punctuation(self):
        # "ありがとうございました。" - trailing punct should still match
        assert _is_hallucination("ありがとうございました。")

    def test_substring_hallucination(self):
        assert _is_hallucination("私はあなたを愛しています、先生")


# ---------------------------------------------------------------------------
# Repetition loop detection
# ---------------------------------------------------------------------------

class TestRepetitiveLoop:
    LOOPS = [
        "はい、はい、はい、はい、はい、",
        "そうですそうですそうですそうです",
        "ababababababab",
        "で、で、で、で、で、",
        # CSV-like repetition
        "同じ、同じ、同じ、同じ、同じ、",
    ]

    NORMAL = [
        "関数の引数AとBについて説明します。",
        "幅と高さはそれぞれ独立した変数です。",
        "The function takes two arguments: A for width and B for height.",
        "はい、分かりました。では次に進みます。",
    ]

    @pytest.mark.parametrize("text", LOOPS)
    def test_loops_are_caught(self, text):
        assert _is_repetitive_loop(text), f"Should detect loop: {text!r}"

    @pytest.mark.parametrize("text", NORMAL)
    def test_normal_text_passes(self, text):
        assert not _is_repetitive_loop(text), f"Should not flag: {text!r}"

    def test_four_repeat_pattern(self):
        # The regex catches 4+ repetitions of a 2-10 char unit
        assert _is_repetitive_loop("テストテストテストテストテスト")

    def test_three_repeats_not_flagged(self):
        # Three repeats of a phrase should pass (speaker emphasis is OK)
        assert not _is_repetitive_loop("大事です。大事です。大事です。")


# ---------------------------------------------------------------------------
# RMS / silence detection
# ---------------------------------------------------------------------------

class TestRms:
    THRESHOLD = 0.02

    def _pcm(self, arr: np.ndarray) -> bytes:
        return arr.astype(np.int16).tobytes()

    def test_true_silence_below_threshold(self, pcm_silence):
        rms = _chunk_rms(pcm_silence[:3200])  # 100ms chunk
        assert rms < self.THRESHOLD, f"Silence RMS={rms:.5f} should be < {self.THRESHOLD}"

    def test_near_silence_below_threshold(self, pcm_near_silence):
        rms = _chunk_rms(pcm_near_silence[:3200])
        assert rms < self.THRESHOLD, f"Near-silence RMS={rms:.5f} should be < {self.THRESHOLD}"

    def test_speech_above_threshold(self, pcm_speech_ja):
        # Find the loudest 200ms window in the clip - must be above threshold
        chunk = 6400  # 200ms at 16kHz 16-bit
        best = max(
            _chunk_rms(pcm_speech_ja[i:i + chunk])
            for i in range(0, len(pcm_speech_ja) - chunk, chunk)
        )
        assert best > self.THRESHOLD, f"Loudest chunk RMS={best:.5f} should be > {self.THRESHOLD}"

    def test_synthetic_speech_above_threshold(self):
        rng = np.random.default_rng(1)
        speech = (rng.normal(0, 0.1, 3200) * 32767).astype(np.int16)
        rms = _chunk_rms(speech.tobytes())
        assert rms > self.THRESHOLD

    def test_cloud_rms_matches_qwen(self, pcm_speech_ja):
        chunk = pcm_speech_ja[:6400]
        q = _chunk_rms(chunk)
        c = _cloud_rms(chunk)
        assert abs(q - c) < 1e-4, f"RMS mismatch: qwen={q:.5f} cloud={c:.5f}"

    def test_full_speech_clip_rms(self, pcm_speech_ja):
        rms = _chunk_rms(pcm_speech_ja)
        assert 0.05 < rms < 0.30, f"Expected speech RMS in 0.05-0.30, got {rms:.4f}"


# ---------------------------------------------------------------------------
# PCM→WAV conversion (Whisper API server)
# ---------------------------------------------------------------------------

class TestPcmToWav:
    def test_wav_has_correct_header(self):
        pcm = b"\x00\x00" * 16000  # 1s silence
        wav = _pcm_to_wav(pcm)
        assert wav[:4] == b"RIFF"
        assert wav[8:12] == b"WAVE"

    def test_wav_roundtrip_length(self, pcm_silence):
        wav = _pcm_to_wav(pcm_silence)
        import io, wave as wav_mod
        with wav_mod.open(io.BytesIO(wav)) as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
            assert wf.getsampwidth() == 2
            assert wf.getnframes() == len(pcm_silence) // 2


# ---------------------------------------------------------------------------
# English mid-sentence detection
# ---------------------------------------------------------------------------

class TestEnglishHold:
    def test_sentence_ending_preposition_held(self):
        assert _ends_mid_sentence_en("this is a result of")
        assert _ends_mid_sentence_en("the model is based on")
        assert _ends_mid_sentence_en("it depends on the")

    def test_complete_sentence_not_held(self):
        assert not _ends_mid_sentence_en("The average temperature is 12.5 degrees.")
        assert not _ends_mid_sentence_en("The river flows through the city.")
        assert not _ends_mid_sentence_en("This is significant.")


# ---------------------------------------------------------------------------
# Stable prefix (deduplication for partials)
# ---------------------------------------------------------------------------

class TestStablePrefix:
    def test_english_stable_prefix(self):
        texts = [
            "The river flows north",
            "The river flows north in Japan",
            "The river flows north in the",
        ]
        result = _stable_prefix(texts)
        assert result.startswith("The river flows")

    def test_japanese_stable_prefix(self):
        texts = [
            "関数の引数は",
            "関数の引数はAとB",
            "関数の引数はAとBで表される",
        ]
        result = _stable_prefix_ja(texts)
        assert result.startswith("関数の引数"), f"Expected Japanese prefix, got: {result!r}"

    def test_single_text_returns_itself(self):
        assert _stable_prefix(["only one"]) == "only one"
        assert _stable_prefix_ja(["一つだけ"]) == "一つだけ"

    def test_no_common_prefix_falls_back_to_latest(self):
        texts = ["totally different", "completely unrelated"]
        # Falls back to last text when no stable prefix
        result = _stable_prefix(texts)
        assert isinstance(result, str) and len(result) > 0
