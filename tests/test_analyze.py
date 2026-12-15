"""Offline unit tests for src/analyze.py helpers.

No network, FFmpeg, or Ollama calls are made here.
"""
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch
import urllib.error

import pytest

from src.analyze import (
    _SAFETY_MAX_CLIP_SEC,
    _anchor_quotes_to_words,
    _chunk_transcript,
    _deduplicate_overlapping_clips,
    _parse_explicit_time_range,
    _snap_to_sentence_boundary,
    analyze_transcript,
)

# ---------------------------------------------------------------------------
# Shared word lists
# ---------------------------------------------------------------------------

WORDS = [
    {"word": "hola",   "start": 10.0, "end": 10.4},
    {"word": "amigos", "start": 10.5, "end": 11.0},
    {"word": "cómo",   "start": 11.1, "end": 11.4},
    {"word": "están",  "start": 11.5, "end": 12.0},
    {"word": "hoy.",   "start": 12.1, "end": 12.6},  # sentence-ending punctuation
    {"word": "hablemos", "start": 13.5, "end": 14.1},  # 0.9s gap after "hoy."
    {"word": "de",     "start": 14.2, "end": 14.4},
    {"word": "algo",   "start": 14.5, "end": 14.9},
    {"word": "nuevo.", "start": 15.0, "end": 15.5},
]


# ---------------------------------------------------------------------------
# _anchor_quotes_to_words
# ---------------------------------------------------------------------------

class TestAnchorQuotesToWords:
    def test_exact_match_start_quote(self) -> None:
        s, _ = _anchor_quotes_to_words("hola amigos", "", 10.3, 15.5, WORDS)
        assert s == pytest.approx(10.0)

    def test_exact_match_end_quote(self) -> None:
        _, e = _anchor_quotes_to_words("", "algo nuevo.", 10.0, 15.2, WORDS)
        assert e == pytest.approx(15.5)

    def test_closest_match_chosen_when_phrase_repeats(self) -> None:
        words = [
            {"word": "vale", "start": 1.0, "end": 1.4},
            {"word": "bien", "start": 1.5, "end": 2.0},
            {"word": "vale", "start": 10.0, "end": 10.4},
            {"word": "bien", "start": 10.5, "end": 11.0},
        ]
        s, _ = _anchor_quotes_to_words("vale bien", "", 9.5, 20.0, words)
        assert s == pytest.approx(10.0)

    def test_inverted_anchor_falls_back_to_numeric_bounds(self) -> None:
        # start_quote matches later than end_quote inside window -> fall back to numeric bounds
        s, e = _anchor_quotes_to_words("algo nuevo.", "hola amigos", 12.0, 13.0, WORDS)
        assert s == pytest.approx(12.0)
        assert e == pytest.approx(13.0)

    def test_case_and_punctuation_insensitive(self) -> None:
        s, _ = _anchor_quotes_to_words("HOLA AMIGOS,", "", 10.3, 15.5, WORDS)
        assert s == pytest.approx(10.0)

    def test_fallback_when_start_quote_not_found(self) -> None:
        s, _ = _anchor_quotes_to_words("xyz notfound", "", 10.3, 15.5, WORDS)
        assert s == pytest.approx(10.3)

    def test_fallback_when_end_quote_not_found(self) -> None:
        _, e = _anchor_quotes_to_words("", "notfound phrase", 10.0, 15.2, WORDS)
        assert e == pytest.approx(15.2)

    def test_empty_words_returns_numeric_timestamps(self) -> None:
        s, e = _anchor_quotes_to_words("hola amigos", "algo nuevo", 10.0, 15.0, [])
        assert s == pytest.approx(10.0)
        assert e == pytest.approx(15.0)

    def test_quote_outside_search_window_falls_back(self) -> None:
        # "hola amigos" is at t=10.0 but anchor is at t=99.0 → >15s window → fallback
        s, _ = _anchor_quotes_to_words("hola amigos", "", 99.0, 110.0, WORDS)
        assert s == pytest.approx(99.0)


# ---------------------------------------------------------------------------
# _snap_to_sentence_boundary
# ---------------------------------------------------------------------------

class TestSnapToSentenceBoundary:
    def test_lead_in_padding_applied(self) -> None:
        # start=10.0, nearest boundary walk finds "hola" at 10.0 (no earlier word to compare gap)
        # → snapped_start stays 10.0, final_start = 10.0 - 0.25 = 9.75
        s, _ = _snap_to_sentence_boundary(10.0, 15.5, WORDS)
        assert s == pytest.approx(10.0 - 0.25)

    def test_tail_padding_applied(self) -> None:
        # end=15.5 means no word ends after 15.5 within window → snapped_end stays 15.5
        # final_end = 15.5 + 0.45
        _, e = _snap_to_sentence_boundary(10.0, 15.5, WORDS)
        assert e == pytest.approx(15.5 + 0.45)

    def test_start_clamped_at_zero(self) -> None:
        # First word starts at 10.0; no sentence-boundary walk goes below the first word.
        # With a very early anchor the lead-in must not go negative.
        words = [{"word": "inicio", "start": 0.1, "end": 0.5}]
        s, _ = _snap_to_sentence_boundary(0.1, 0.5, words)
        assert s >= 0.0

    def test_empty_words_still_applies_padding(self) -> None:
        s, e = _snap_to_sentence_boundary(5.0, 10.0, [])
        assert s == pytest.approx(5.0 - 0.25)
        assert e == pytest.approx(10.0 + 0.45)

    def test_snap_start_to_silence_gap(self) -> None:
        # start=13.4; backward window [10.4, 13.4] contains words up to "hoy." (end=12.6).
        # "hablemos" starts at 13.5, which is outside the window, so no silence gap boundary
        # is found and snapped_start stays at 13.4. Final = 13.4 - 0.25 = 13.15.
        s, _ = _snap_to_sentence_boundary(13.4, 20.0, WORDS)
        assert s == pytest.approx(13.4 - 0.25)

    def test_snap_end_to_sentence_punctuation(self) -> None:
        # end=11.0, walk forward: "cómo"=11.1-11.4, "están"=11.5-12.0, "hoy."=12.1-12.6
        # "hoy." has sentence-ending punctuation → snapped_end=12.6, final=12.6+0.45
        _, e = _snap_to_sentence_boundary(10.0, 11.0, WORDS)
        assert e == pytest.approx(12.6 + 0.45)

    def test_snap_end_does_not_overshoot_during_continuous_speech(self) -> None:
        continuous = [
            {"word": f"palabra{i}", "start": float(i), "end": i + 0.9}
            for i in range(10)
        ]
        _, e = _snap_to_sentence_boundary(0.0, 3.9, continuous)
        assert e == pytest.approx(3.9 + 0.45)


# ---------------------------------------------------------------------------
# _deduplicate_overlapping_clips
# ---------------------------------------------------------------------------

def _make_clip(start: float, end: float, score: int) -> dict:
    return {
        "start": start, "end": end, "viral_score": score,
        "title": "test", "topic": "t", "is_self_contained": True,
    }


class TestDeduplicateOverlappingClips:
    def test_non_overlapping_clips_all_kept(self) -> None:
        clips = [_make_clip(0, 30, 8), _make_clip(60, 90, 7)]
        result = _deduplicate_overlapping_clips(clips)
        assert len(result) == 2

    def test_overlapping_keeps_higher_score(self) -> None:
        # Clips share 20s of a 30s shorter clip → 20/30 = 0.67 > 0.30 → deduplicate
        clips = [_make_clip(0, 40, 7), _make_clip(20, 50, 9)]
        result = _deduplicate_overlapping_clips(clips)
        assert len(result) == 1
        assert result[0]["viral_score"] == 9

    def test_exact_same_window_keeps_higher_score(self) -> None:
        clips = [_make_clip(5, 35, 8), _make_clip(5, 35, 6)]
        result = _deduplicate_overlapping_clips(clips)
        assert len(result) == 1
        assert result[0]["viral_score"] == 8

    def test_minimal_overlap_below_threshold_both_kept(self) -> None:
        # Clips share only 2s; shorter clip is 30s → 2/30 = 0.067 < 0.30 → both kept
        clips = [_make_clip(0, 30, 8), _make_clip(28, 58, 7)]
        result = _deduplicate_overlapping_clips(clips)
        assert len(result) == 2

    def test_empty_list(self) -> None:
        assert _deduplicate_overlapping_clips([]) == []

    def test_single_clip(self) -> None:
        clips = [_make_clip(0, 40, 9)]
        result = _deduplicate_overlapping_clips(clips)
        assert len(result) == 1

    def test_adjacent_chunk_duplicate_prefers_non_boundary(self) -> None:
        boundary_clip = _make_clip(500, 540, 8)
        boundary_clip["_touches_boundary"] = True
        interior_clip = _make_clip(502, 542, 8)
        interior_clip["_touches_boundary"] = False

        result = _deduplicate_overlapping_clips([boundary_clip, interior_clip])

        assert len(result) == 1
        assert result[0]["start"] == pytest.approx(502)

    def test_interior_clip_beats_boundary_clip_within_one_score_point(self) -> None:
        boundary_clip = _make_clip(500, 540, 9)
        boundary_clip["_touches_boundary"] = True
        interior_clip = _make_clip(502, 542, 8)
        interior_clip["_touches_boundary"] = False

        result = _deduplicate_overlapping_clips([boundary_clip, interior_clip])

        assert len(result) == 1
        assert result[0]["viral_score"] == 8
        assert result[0]["start"] == pytest.approx(502)

    def test_boundary_clip_wins_when_two_or_more_points_higher(self) -> None:
        boundary_clip = _make_clip(500, 540, 10)
        boundary_clip["_touches_boundary"] = True
        interior_clip = _make_clip(502, 542, 8)
        interior_clip["_touches_boundary"] = False

        result = _deduplicate_overlapping_clips([boundary_clip, interior_clip])

        assert len(result) == 1
        assert result[0]["viral_score"] == 10
        assert result[0]["start"] == pytest.approx(500)


# ---------------------------------------------------------------------------
# _chunk_transcript
# ---------------------------------------------------------------------------

def _make_segments(count: int, duration: float = 10.0, gap: float = 1.0, text: str = "texto") -> list[dict]:
    return [
        {"start": i * duration, "end": i * duration + duration - gap, "text": text}
        for i in range(count)
    ]


class TestChunkTranscript:
    def test_short_transcript_stays_single_chunk(self) -> None:
        segments = _make_segments(10)
        chunks = _chunk_transcript(segments)

        assert len(chunks) == 1
        assert chunks[0] == segments

    def test_long_transcript_splits_with_overlap_at_segment_boundaries(self) -> None:
        segments = _make_segments(400)
        chunks = _chunk_transcript(segments)

        assert len(chunks) > 1
        assert chunks[0][0] is segments[0]
        assert chunks[-1][-1] is segments[-1]

        segment_ids = {id(seg) for seg in segments}
        for chunk in chunks:
            assert chunk
            assert all(id(seg) in segment_ids for seg in chunk)

        for previous, following in zip(chunks, chunks[1:]):
            overlap = previous[-1]["end"] - following[0]["start"]
            assert following[0]["start"] < previous[-1]["end"]
            assert 100 <= overlap <= 200

    def test_character_target_can_split_before_duration_target(self) -> None:
        segments = _make_segments(800, duration=1.0, gap=0.1, text="x" * 60)
        chunks = _chunk_transcript(segments)

        assert len(chunks) > 1

    def test_dense_transcript_maintains_minimum_forward_stride(self) -> None:
        # Each 1s segment is ~120 chars -> hits 9000 chars in ~75s (< 120s overlap window).
        segments = _make_segments(250, duration=1.0, gap=0.1, text="x" * 105)
        chunks = _chunk_transcript(segments)

        assert len(chunks) <= 8
        for prev, curr in zip(chunks, chunks[1:]):
            # Next chunk must start well past prev[0], at least halfway into prev.
            prev_mid = prev[len(prev) // 2]["start"]
            assert curr[0]["start"] >= prev_mid


# ---------------------------------------------------------------------------
# Filtering: is_self_contained + viral_score
# ---------------------------------------------------------------------------

class TestClipFiltering:
    """Verify analyze_transcript rejects bad candidates and enforces auto-mode bounds."""

    def _run_with_candidates(
        self,
        tmp_path: Path,
        candidates: list[dict],
        min_score: int = 7,
    ) -> list[dict]:
        segments = _make_segments(10)
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        audio_path = tmp_path / "audio.m4a"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path.write_bytes(b"")

        resp = _ollama_clips_bytes(candidates)
        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([resp])),
        ):
            clips_path = analyze_transcript(
                transcript_path,
                words_path,
                audio_path,
                tmp_path,
                force=True,
                min_score=min_score,
            )
        return json.loads(clips_path.read_text(encoding="utf-8"))

    def test_is_self_contained_false_excluded(self, tmp_path: Path) -> None:
        bad = {**_make_candidate_dict(10.0, 45.0, 9, "Not self-contained"), "is_self_contained": False}
        assert self._run_with_candidates(tmp_path, [bad]) == []

    def test_low_viral_score_excluded(self, tmp_path: Path) -> None:
        low = _make_candidate_dict(10.0, 45.0, 5, "Low score")
        assert self._run_with_candidates(tmp_path, [low], min_score=7) == []

    def test_auto_mode_rejects_clips_shorter_than_min_or_longer_than_safety_cap(
        self, tmp_path: Path
    ) -> None:
        too_short = _make_candidate_dict(10.0, 20.0, 9, "Too short")
        too_long = _make_candidate_dict(50.0, 50.0 + _SAFETY_MAX_CLIP_SEC + 30.0, 9, "Hallucinated long")
        valid = _make_candidate_dict(300.0, 335.0, 8, "Good clip")

        kept = self._run_with_candidates(tmp_path, [too_short, too_long, valid])
        assert [c["title"] for c in kept] == ["Good clip"]

    def test_high_score_self_contained_passes(self, tmp_path: Path) -> None:
        good = _make_candidate_dict(10.0, 45.0, 8, "Good clip")
        kept = self._run_with_candidates(tmp_path, [good])
        assert len(kept) == 1
        assert kept[0]["title"] == "Good clip"
        assert kept[0]["viral_score"] == 8



# ---------------------------------------------------------------------------
# Ollama retry resilience
# ---------------------------------------------------------------------------

def _make_valid_ollama_response() -> dict:
    """Build a minimal valid Ollama API response payload."""
    clip = {
        "topic": "demo",
        "setup_context": "intro",
        "payoff": "reveal",
        "is_self_contained": True,
        "start_quote": "hola amigos cómo están",
        "end_quote": "algo nuevo hoy aquí",
        "start": 10.0,
        "end": 45.0,
        "viral_score": 8,
        "title": "Great clip",
    }
    body = json.dumps({"clips": [clip]})
    return {"message": {"content": body}}


def _fake_urlopen(responses: list[bytes]):
    """Return a side_effect callable that yields mock HTTP responses in order."""
    call_count = {"n": 0}

    class _FakeResp:
        def __init__(self, data: bytes):
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    def _side_effect(req, timeout=None):
        resp_bytes = responses[call_count["n"]]
        call_count["n"] += 1
        return _FakeResp(resp_bytes)

    return _side_effect


def test_query_ollama_disables_thinking(tmp_path: Path) -> None:
    """Reasoning models must receive think=False so JSON lands in message.content."""
    from src.analyze import _query_ollama

    good_response = json.dumps(_make_valid_ollama_response()).encode()
    captured_bodies: list[dict] = []

    def _capture(req, timeout=None):
        captured_bodies.append(json.loads(req.data.decode("utf-8")))
        return _fake_urlopen([good_response])(req, timeout=timeout)

    with patch("src.analyze.urllib.request.urlopen", side_effect=_capture):
        _query_ollama("prompt")

    assert len(captured_bodies) == 1
    assert captured_bodies[0]["think"] is False


class TestOllamaRetry:
    """Verify that analyze_transcript retries on bad JSON and succeeds on second attempt."""

    def _build_project(self, tmp_path: Path) -> tuple[Path, Path, Path, Path]:
        segments = [{"start": 0.0, "end": 50.0, "text": "hola amigos cómo están hoy algo nuevo"}]
        words = [
            {"word": "hola", "start": 0.0, "end": 0.4},
            {"word": "amigos", "start": 0.5, "end": 1.0},
        ]
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text(json.dumps(words), encoding="utf-8")
        audio_path = tmp_path / "audio.m4a"
        audio_path.write_bytes(b"")
        return tmp_path, transcript_path, words_path, audio_path

    def test_recovers_on_second_attempt_after_invalid_json(self, tmp_path: Path) -> None:
        project_dir, transcript_path, words_path, audio_path = self._build_project(tmp_path)

        bad_response = json.dumps({"message": {"content": "not-valid-json{{{"}}).encode()
        good_response = json.dumps(_make_valid_ollama_response()).encode()

        fake_peaks: set[int] = set()

        with (
            patch("src.analyze._detect_audio_peaks", return_value=fake_peaks),
            patch("src.analyze.urllib.request.urlopen",
                  side_effect=_fake_urlopen([bad_response, good_response])),
        ):
            clips_path = __import__("src.analyze", fromlist=["analyze_transcript"]).analyze_transcript(
                transcript_path, words_path, audio_path, project_dir, force=True
            )

        assert clips_path.exists()

    def test_raises_after_all_attempts_fail(self, tmp_path: Path) -> None:
        project_dir, transcript_path, words_path, audio_path = self._build_project(tmp_path)

        bad_response = json.dumps({"message": {"content": "{{{bad"}}).encode()

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen",
                  side_effect=_fake_urlopen([bad_response, bad_response])),
        ):
            with pytest.raises(ValueError, match="invalid JSON"):
                __import__("src.analyze", fromlist=["analyze_transcript"]).analyze_transcript(
                    transcript_path, words_path, audio_path, project_dir, force=True
                )


# ---------------------------------------------------------------------------
# _parse_explicit_time_range
# ---------------------------------------------------------------------------

class TestParseExplicitTimeRange:
    def test_spanish_mm_ss(self) -> None:
        assert _parse_explicit_time_range("0:00 al 0:13") == (0.0, 13.0)
        assert _parse_explicit_time_range("del 0:00 al 0:13") == (0.0, 13.0)
        assert _parse_explicit_time_range("desde el 0:15 hasta el 1:05") == (15.0, 65.0)

    def test_english_mm_ss(self) -> None:
        assert _parse_explicit_time_range("from 1:20 to 2:05") == (80.0, 125.0)

    def test_hh_mm_ss_with_dash(self) -> None:
        assert _parse_explicit_time_range("00:01:10 - 00:01:45") == (70.0, 105.0)

    def test_topic_prompt_returns_none(self) -> None:
        assert _parse_explicit_time_range("conversación de macarrones") is None
        assert _parse_explicit_time_range("sácame un clip de toda la conversación de macarrones") is None

    def test_word_and_timestamp_prompt_returns_none(self) -> None:
        assert _parse_explicit_time_range(
            "desde la palabra X del segundo 4 hasta la palabra Y del segundo 90"
        ) is None

    def test_inverted_or_invalid_range_returns_none(self) -> None:
        assert _parse_explicit_time_range("2:00 al 1:00") is None
        assert _parse_explicit_time_range("0:75 al 1:00") is None


# ---------------------------------------------------------------------------
# Guided prompt mode in analyze_transcript
# ---------------------------------------------------------------------------

class TestGuidedPromptAnalysis:
    def _build_project(self, tmp_path: Path, words: list[dict] | None = None) -> tuple[Path, Path, Path, Path]:
        segments = [{"start": 0.0, "end": 50.0, "text": "hola amigos cómo están hoy algo nuevo"}]
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text(json.dumps(words if words is not None else []), encoding="utf-8")
        audio_path = tmp_path / "audio.m4a"
        audio_path.write_bytes(b"")
        return tmp_path, transcript_path, words_path, audio_path

    def test_explicit_time_range_bypasses_ollama_exact_fallback(self, tmp_path: Path) -> None:
        project_dir, transcript_path, words_path, audio_path = self._build_project(tmp_path, words=[])
        (project_dir / "clips.json").write_text("[]", encoding="utf-8")

        with patch("src.analyze.urllib.request.urlopen") as mock_urlopen:
            clips_path = analyze_transcript(
                transcript_path, words_path, audio_path, project_dir, user_prompt="0:00 al 0:13"
            )

        mock_urlopen.assert_not_called()
        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 1
        assert clips[0]["start"] == pytest.approx(0.0)
        assert clips[0]["end"] == pytest.approx(13.0)

    def test_explicit_time_range_snaps_when_words_present(self, tmp_path: Path) -> None:
        project_dir, transcript_path, words_path, audio_path = self._build_project(tmp_path, words=WORDS)

        with patch("src.analyze.urllib.request.urlopen") as mock_urlopen:
            clips_path = analyze_transcript(
                transcript_path, words_path, audio_path, project_dir, user_prompt="0:10 al 0:11"
            )

        mock_urlopen.assert_not_called()
        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 1
        assert clips[0]["start"] == pytest.approx(9.75)
        assert clips[0]["end"] == pytest.approx(13.05)

    def test_topic_prompt_uses_guided_ollama_and_relaxes_viral_score(self, tmp_path: Path) -> None:
        project_dir, transcript_path, words_path, audio_path = self._build_project(tmp_path, words=WORDS)
        (project_dir / "clips.json").write_text("[]", encoding="utf-8")

        low_viral_clip = {
            "topic": "macarrones",
            "setup_context": "hablando de comida",
            "payoff": "receta final",
            "is_self_contained": False,
            "start_quote": "hola amigos",
            "end_quote": "algo nuevo.",
            "start": 10.0,
            "end": 15.0,
            "viral_score": 4,
            "title": "Conversación de macarrones",
        }
        ollama_resp = json.dumps({"message": {"content": json.dumps({"clips": [low_viral_clip]})}}).encode()
        captured_prompts: list[str] = []

        def _capture_urlopen(req, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            captured_prompts.append(body["messages"][0]["content"])
            return _fake_urlopen([ollama_resp])(req, timeout=timeout)

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_capture_urlopen),
        ):
            clips_path = analyze_transcript(
                transcript_path,
                words_path,
                audio_path,
                project_dir,
                user_prompt="toda la conversación de macarrones",
            )

        assert len(captured_prompts) == 1
        assert "toda la conversación de macarrones" in captured_prompts[0]
        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 1
        assert clips[0]["viral_score"] == 4
        assert clips[0]["topic"] == "macarrones"

    def test_guided_mode_rejects_hallucinated_13_minute_clip(self, tmp_path: Path) -> None:
        project_dir, transcript_path, words_path, audio_path = self._build_project(tmp_path, words=[])
        (project_dir / "clips.json").write_text("[]", encoding="utf-8")

        long_clip = {
            "topic": "charla",
            "setup_context": "inicio",
            "payoff": "final",
            "is_self_contained": True,
            "start_quote": "hola",
            "end_quote": "nuevo",
            "start": 0.0,
            "end": 780.0,
            "viral_score": 9,
            "title": "Clip gigante",
        }
        ollama_resp = json.dumps({"message": {"content": json.dumps({"clips": [long_clip]})}}).encode()

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([ollama_resp])),
        ):
            clips_path = analyze_transcript(
                transcript_path,
                words_path,
                audio_path,
                project_dir,
                user_prompt="sácame el mejor momento de la conversación",
            )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert clips == []
        assert 780.0 > _SAFETY_MAX_CLIP_SEC

    def test_guided_mode_allows_long_clip_when_prompt_has_explicit_range(self, tmp_path: Path) -> None:
        project_dir, transcript_path, words_path, audio_path = self._build_project(tmp_path, words=[])
        (project_dir / "clips.json").write_text("[]", encoding="utf-8")

        long_clip = {
            "topic": "charla",
            "setup_context": "inicio",
            "payoff": "final",
            "is_self_contained": True,
            "start_quote": "hola",
            "end_quote": "nuevo",
            "start": 0.0,
            "end": 780.0,
            "viral_score": 9,
            "title": "Clip largo pedido",
        }
        ollama_resp = json.dumps({"message": {"content": json.dumps({"clips": [long_clip]})}}).encode()

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([ollama_resp])),
        ):
            clips_path = analyze_transcript(
                transcript_path,
                words_path,
                audio_path,
                project_dir,
                user_prompt="quiero un clip del 0:00 al 13:00",
            )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 1


# ---------------------------------------------------------------------------
# Chunked analysis: adjacent chunks must not duplicate clips
# ---------------------------------------------------------------------------

class TestChunkedAnalysis:
    def test_overlapping_clips_from_adjacent_chunks_merge(self, tmp_path: Path) -> None:
        segments = _make_segments(120)
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path = tmp_path / "audio.m4a"
        audio_path.write_bytes(b"")

        clip = {
            "topic": "demo",
            "setup_context": "intro",
            "payoff": "reveal",
            "is_self_contained": True,
            "start_quote": "",
            "end_quote": "",
            "start": 800.0,
            "end": 830.0,
            "viral_score": 8,
            "title": "Clip compartido",
        }
        ollama_resp = json.dumps({"message": {"content": json.dumps({"clips": [clip]})}}).encode()

        chunks = _chunk_transcript(segments)
        assert len(chunks) > 1

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch(
                "src.analyze.urllib.request.urlopen",
                side_effect=_fake_urlopen([ollama_resp] * len(chunks)),
            ),
        ):
            clips_path = analyze_transcript(
                transcript_path, words_path, audio_path, tmp_path, force=True
            )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 1
        assert clips[0]["start"] == pytest.approx(799.75)
        assert clips[0]["end"] == pytest.approx(830.45)


# ---------------------------------------------------------------------------
# Chunked analysis: per-chunk limits and partial failures
# ---------------------------------------------------------------------------

class TestChunkedResilience:
    def _write_project(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        segments = _make_segments(400)
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path = tmp_path / "audio.m4a"
        audio_path.write_bytes(b"")
        return transcript_path, words_path, audio_path

    def test_multi_chunk_prompts_request_few_clips_and_set_num_predict(self, tmp_path: Path) -> None:
        transcript_path, words_path, audio_path = self._write_project(tmp_path)
        chunks = _chunk_transcript(_make_segments(400))
        assert len(chunks) > 1

        good_response = json.dumps(_make_valid_ollama_response()).encode()
        captured_bodies: list[dict] = []

        def _capture(req, timeout=None):
            captured_bodies.append(json.loads(req.data.decode("utf-8")))
            return _fake_urlopen([good_response])(req, timeout=timeout)

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_capture),
        ):
            analyze_transcript(transcript_path, words_path, audio_path, tmp_path, force=True)

        assert len(captured_bodies) == len(chunks)
        for body in captured_bodies:
            assert body["think"] is False
            assert body["options"]["num_predict"] == 2048
            prompt = body["messages"][0]["content"]
            assert "hasta 3 clips" in prompt
            assert "lista vacía []" in prompt
            assert "una sola frase corta" in prompt

    def test_single_failing_chunk_does_not_abort_analysis(self, tmp_path: Path, capsys) -> None:
        transcript_path, words_path, audio_path = self._write_project(tmp_path)
        chunks = _chunk_transcript(_make_segments(400))
        assert len(chunks) > 2

        bad_response = json.dumps({"message": {"content": "{{{bad"}}).encode()
        good_response = json.dumps(_make_valid_ollama_response()).encode()
        # First chunk exhausts both attempts, the remaining chunks answer once each.
        responses = [bad_response, bad_response] + [good_response] * (len(chunks) - 1)

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen(responses)),
        ):
            clips_path = analyze_transcript(
                transcript_path, words_path, audio_path, tmp_path, force=True
            )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 1
        assert "skipped after invalid JSON" in capsys.readouterr().err

    def test_multi_chunk_raises_when_every_chunk_fails(self, tmp_path: Path) -> None:
        transcript_path, words_path, audio_path = self._write_project(tmp_path)
        chunks = _chunk_transcript(_make_segments(400))

        bad_response = json.dumps({"message": {"content": "{{{bad"}}).encode()

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch(
                "src.analyze.urllib.request.urlopen",
                side_effect=_fake_urlopen([bad_response] * (2 * len(chunks))),
            ),
            pytest.raises(ValueError, match="invalid JSON"),
        ):
            analyze_transcript(transcript_path, words_path, audio_path, tmp_path, force=True)


# ---------------------------------------------------------------------------
# Quality-based filtering: empty chunks, min_score, and optional max_clips
# ---------------------------------------------------------------------------

def _make_candidate_dict(start: float, end: float, score: int, title: str = "Clip") -> dict:
    return {
        "topic": "demo",
        "setup_context": "intro",
        "payoff": "reveal",
        "is_self_contained": True,
        "start_quote": "",
        "end_quote": "",
        "start": start,
        "end": end,
        "viral_score": score,
        "title": title,
    }


def _ollama_clips_bytes(clips: list[dict]) -> bytes:
    return json.dumps({"message": {"content": json.dumps({"clips": clips})}}).encode()


class TestQualityBasedFiltering:
    def _write_project(self, tmp_path: Path, segment_count: int = 120) -> tuple[Path, Path, Path]:
        segments = _make_segments(segment_count)
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path = tmp_path / "audio.m4a"
        audio_path.write_bytes(b"")
        return transcript_path, words_path, audio_path

    def test_empty_chunk_responses_handled_cleanly(self, tmp_path: Path) -> None:
        transcript_path, words_path, audio_path = self._write_project(tmp_path, segment_count=120)
        chunks = _chunk_transcript(_make_segments(120))
        assert len(chunks) > 1

        empty_resp = _ollama_clips_bytes([])
        good_resp = _ollama_clips_bytes([_make_candidate_dict(100.0, 140.0, 8, "Only good clip")])
        responses = [empty_resp] * (len(chunks) - 1) + [good_resp]

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen(responses)),
        ):
            clips_path = analyze_transcript(
                transcript_path, words_path, audio_path, tmp_path, force=True
            )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 1
        assert clips[0]["title"] == "Only good clip"

    def test_full_video_yielding_zero_clips_does_not_crash(self, tmp_path: Path) -> None:
        transcript_path, words_path, audio_path = self._write_project(tmp_path, segment_count=120)
        chunks = _chunk_transcript(_make_segments(120))
        assert len(chunks) > 1

        empty_resp = _ollama_clips_bytes([])

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch(
                "src.analyze.urllib.request.urlopen",
                side_effect=_fake_urlopen([empty_resp] * len(chunks)),
            ),
        ):
            clips_path = analyze_transcript(
                transcript_path, words_path, audio_path, tmp_path, force=True
            )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert clips == []

    def test_min_score_filters_out_clips_below_threshold(self, tmp_path: Path) -> None:
        transcript_path, words_path, audio_path = self._write_project(tmp_path, segment_count=10)
        candidates = [
            _make_candidate_dict(0.0, 30.0, 6, "Score 6"),
            _make_candidate_dict(40.0, 70.0, 7, "Score 7"),
            _make_candidate_dict(80.0, 110.0, 8, "Score 8"),
            _make_candidate_dict(120.0, 150.0, 9, "Score 9"),
        ]
        resp = _ollama_clips_bytes(candidates)

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([resp])),
        ):
            default_path = analyze_transcript(
                transcript_path, words_path, audio_path, tmp_path, force=True
            )

        default_clips = json.loads(default_path.read_text(encoding="utf-8"))
        assert [c["viral_score"] for c in default_clips] == [9, 8, 7]

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([resp])),
        ):
            strict_path = analyze_transcript(
                transcript_path, words_path, audio_path, tmp_path, force=True, min_score=8
            )

        strict_clips = json.loads(strict_path.read_text(encoding="utf-8"))
        assert [c["viral_score"] for c in strict_clips] == [9, 8]

    def test_max_clips_none_returns_all_qualifying_clips_without_truncating(self, tmp_path: Path) -> None:
        transcript_path, words_path, audio_path = self._write_project(tmp_path, segment_count=10)
        candidates = [
            _make_candidate_dict(i * 50.0, i * 50.0 + 30.0, 7 + (i % 3), f"Clip {i}")
            for i in range(8)
        ]
        resp = _ollama_clips_bytes(candidates)

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([resp])),
        ):
            clips_path = analyze_transcript(
                transcript_path, words_path, audio_path, tmp_path, force=True, max_clips=None
            )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 8

    def test_explicit_max_clips_caps_results_to_highest_scoring(self, tmp_path: Path) -> None:
        transcript_path, words_path, audio_path = self._write_project(tmp_path, segment_count=10)
        candidates = [
            _make_candidate_dict(0.0, 30.0, 7, "Score 7"),
            _make_candidate_dict(50.0, 80.0, 10, "Score 10"),
            _make_candidate_dict(100.0, 130.0, 8, "Score 8"),
            _make_candidate_dict(150.0, 180.0, 9, "Score 9"),
            _make_candidate_dict(200.0, 230.0, 7, "Score 7b"),
        ]
        resp = _ollama_clips_bytes(candidates)

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([resp])),
        ):
            clips_path = analyze_transcript(
                transcript_path, words_path, audio_path, tmp_path, force=True, max_clips=3
            )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert len(clips) == 3
        assert [c["viral_score"] for c in clips] == [10, 9, 8]


class TestClipsCacheInvalidation:
    def test_cache_reused_when_params_match_and_invalidated_when_changed(self, tmp_path: Path) -> None:
        segments = _make_segments(10)
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        audio_path = tmp_path / "audio.m4a"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path.write_bytes(b"")

        resp = _ollama_clips_bytes([_make_candidate_dict(0.0, 30.0, 8, "Cached")])

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([resp])) as mock_open,
        ):
            analyze_transcript(transcript_path, words_path, audio_path, tmp_path, min_score=7, max_clips=3)
            assert mock_open.call_count == 1

            # Same params hit cache
            analyze_transcript(transcript_path, words_path, audio_path, tmp_path, min_score=7, max_clips=3)
            assert mock_open.call_count == 1

        # Changing min_score invalidates cache
        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([resp])) as mock_open,
        ):
            analyze_transcript(transcript_path, words_path, audio_path, tmp_path, min_score=8, max_clips=3)
            assert mock_open.call_count == 1

    def test_prompt_run_does_not_poison_subsequent_default_run(self, tmp_path: Path) -> None:
        segments = _make_segments(10)
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        audio_path = tmp_path / "audio.m4a"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path.write_bytes(b"")

        analyze_transcript(
            transcript_path, words_path, audio_path, tmp_path, user_prompt="0:00 al 0:15"
        )

        resp = _ollama_clips_bytes([_make_candidate_dict(0.0, 30.0, 9, "Auto clip")])
        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([resp])) as mock_open,
        ):
            clips_path = analyze_transcript(transcript_path, words_path, audio_path, tmp_path)

        assert mock_open.call_count == 1
        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        assert clips[0]["title"] == "Auto clip"


class TestAnalyzeOptimizationsAndResilience:
    def test_multi_chunk_keeps_model_alive_until_last_chunk(self, tmp_path: Path) -> None:
        segments = _make_segments(400)
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        audio_path = tmp_path / "audio.m4a"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path.write_bytes(b"")

        good_resp = _ollama_clips_bytes([])
        keep_alives: list[object] = []

        def _capture(req, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            keep_alives.append(body["keep_alive"])
            return _fake_urlopen([good_resp])(req, timeout=timeout)

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.urllib.request.urlopen", side_effect=_capture),
        ):
            analyze_transcript(transcript_path, words_path, audio_path, tmp_path, force=True)

        assert len(keep_alives) > 1
        assert all(v == "5m" for v in keep_alives[:-1])
        assert keep_alives[-1] == 0

    def test_unloads_ollama_when_later_chunk_aborts_with_connection_error(self, tmp_path: Path) -> None:
        segments = _make_segments(400)
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        audio_path = tmp_path / "audio.m4a"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path.write_bytes(b"")

        good_resp = _ollama_clips_bytes([])
        captured_bodies: list[dict] = []

        def _capture(req, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            captured_bodies.append(body)
            if len(captured_bodies) == 1:
                return _fake_urlopen([good_resp])(req, timeout=timeout)
            if body.get("messages") == []:
                return _fake_urlopen([b"{}"])(req, timeout=timeout)
            raise urllib.error.URLError("connection lost")

        with (
            patch("src.analyze._detect_audio_peaks", return_value=set()),
            patch("src.analyze.time.sleep"),
            patch("src.analyze.urllib.request.urlopen", side_effect=_capture),
            pytest.raises(ConnectionError, match="Failed to reach Ollama"),
        ):
            analyze_transcript(transcript_path, words_path, audio_path, tmp_path, force=True)

        assert captured_bodies[-1]["messages"] == []
        assert captured_bodies[-1]["keep_alive"] == 0

    def test_empty_transcript_skips_peak_detection_and_ollama(self, tmp_path: Path) -> None:
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        audio_path = tmp_path / "audio.m4a"
        transcript_path.write_text("[]", encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path.write_bytes(b"")

        with (
            patch("src.analyze._detect_audio_peaks") as mock_peaks,
            patch("src.analyze.urllib.request.urlopen") as mock_open,
        ):
            clips_path = analyze_transcript(transcript_path, words_path, audio_path, tmp_path, force=True)

        mock_peaks.assert_not_called()
        mock_open.assert_not_called()
        assert json.loads(clips_path.read_text(encoding="utf-8")) == []

    def test_detect_audio_peaks_streams_blocks_and_handles_odd_trailing_byte(self, tmp_path: Path) -> None:
        from src.analyze import _detect_audio_peaks
        import numpy as np

        window_samples = 8000 * 5
        quiet = np.full(window_samples, 10, dtype=np.int16).tobytes()
        loud = np.full(window_samples, 20000, dtype=np.int16).tobytes()
        stream_bytes = quiet + loud + quiet + b"\x01"  # extra odd trailing byte

        class _ChunkedStream:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self._pos = 0

            def read(self, n: int) -> bytes:
                # Simulate short OS pipe reads of at most 17000 bytes
                chunk = self._data[self._pos:self._pos + min(n, 17000)]
                self._pos += len(chunk)
                return chunk

            def close(self) -> None:
                pass

        fake_proc = MagicMock()
        fake_proc.stdout = _ChunkedStream(stream_bytes)
        fake_proc.wait.return_value = 0

        with patch("src.analyze.subprocess.Popen", return_value=fake_proc):
            peaks = _detect_audio_peaks(tmp_path / "audio.m4a", top_k=1)

        assert peaks == {1}

    def test_ollama_404_fails_fast_without_retry(self) -> None:
        from src.analyze import _query_ollama

        err = urllib.error.HTTPError("http://localhost:11434/api/chat", 404, "Not Found", {}, BytesIO(b"model missing"))
        with (
            patch("src.analyze.urllib.request.urlopen", side_effect=err) as mock_open,
            pytest.raises(RuntimeError, match="not found"),
        ):
            _query_ollama("prompt")

        assert mock_open.call_count == 1

    def test_ollama_500_retries_then_raises_connection_error(self) -> None:
        from src.analyze import _query_ollama

        def _err(*args, **kwargs):
            return urllib.error.HTTPError("http://localhost:11434/api/chat", 500, "Server Error", {}, BytesIO(b"boom"))

        with (
            patch("src.analyze.time.sleep") as mock_sleep,
            patch("src.analyze.urllib.request.urlopen", side_effect=[_err(), _err()]) as mock_open,
            pytest.raises(ConnectionError, match="HTTP 500"),
        ):
            _query_ollama("prompt")

        assert mock_open.call_count == 2
        mock_sleep.assert_called_once()

    def test_ollama_missing_message_content_retries_as_invalid_json(self) -> None:
        from src.analyze import _query_ollama

        bad_shape = json.dumps({"message": {}}).encode()
        good = json.dumps(_make_valid_ollama_response()).encode()

        with patch("src.analyze.urllib.request.urlopen", side_effect=_fake_urlopen([bad_shape, good])):
            result = _query_ollama("prompt")

        assert len(result.clips) == 1

    def test_ollama_timeout_and_url_error_retry_then_raise_connection_error(self) -> None:
        from src.analyze import _query_ollama

        for exc in (TimeoutError("read timed out"), urllib.error.URLError("connection refused")):
            with (
                patch("src.analyze.time.sleep") as mock_sleep,
                patch("src.analyze.urllib.request.urlopen", side_effect=[exc, exc]) as mock_open,
                pytest.raises(ConnectionError, match="Failed to reach Ollama"),
            ):
                _query_ollama("prompt")
            assert mock_open.call_count == 2
            mock_sleep.assert_called_once()

    def test_detect_audio_peaks_empty_stream_returns_empty_set(self, tmp_path: Path) -> None:
        from src.analyze import _detect_audio_peaks

        fake_proc = MagicMock()
        fake_proc.stdout = BytesIO(b"")
        fake_proc.wait.return_value = 0

        with patch("src.analyze.subprocess.Popen", return_value=fake_proc):
            assert _detect_audio_peaks(tmp_path / "audio.m4a") == set()

    def test_detect_audio_peaks_raises_on_ffmpeg_nonzero_exit(self, tmp_path: Path) -> None:
        import subprocess
        from src.analyze import _detect_audio_peaks

        fake_proc = MagicMock()
        fake_proc.stdout = BytesIO(b"")
        fake_proc.wait.return_value = 1

        with (
            patch("src.analyze.subprocess.Popen", return_value=fake_proc),
            pytest.raises(subprocess.CalledProcessError),
        ):
            _detect_audio_peaks(tmp_path / "audio.m4a")

    def test_bisect_precomputed_word_indices_match_default_lookups(self) -> None:
        large_words = [
            {"word": f"tok{i}.", "start": float(i), "end": float(i) + 0.4}
            for i in range(1000)
        ]
        word_starts = [w["start"] for w in large_words]
        word_ends = [w["end"] for w in large_words]

        a1 = _anchor_quotes_to_words("tok500 tok501", "tok520 tok521", 502.0, 520.0, large_words)
        a2 = _anchor_quotes_to_words(
            "tok500 tok501", "tok520 tok521", 502.0, 520.0, large_words, word_starts=word_starts
        )
        assert a1 == a2 == (500.0, 521.4)

        s1 = _snap_to_sentence_boundary(500.0, 521.4, large_words)
        s2 = _snap_to_sentence_boundary(
            500.0, 521.4, large_words, word_starts=word_starts, word_ends=word_ends
        )
        assert s1 == s2


