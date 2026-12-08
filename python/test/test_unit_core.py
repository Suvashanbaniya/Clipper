"""Comprehensive unit tests for AI Movie Clipper modules."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = PROJECT_ROOT / "python"
for p in (str(PROJECT_ROOT), str(PYTHON_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import api as flask_api
from clip_selector import rank_and_select_clips, score_candidate_clip
from config.settings import get_settings
from main import send_clip_to_n8n
from metadata_generator import generate_clip_metadata
from moment_analyzer import analyze_moments
from ollama_client import ask_ollama, extract_json_object
from social_publisher import SocialPublisher, get_platform_requirements
from subtitle_generator import (
    _escape_ffmpeg_filter_path,
    build_clip_subtitle_cues,
    generate_subtitles_for_clip,
)
from url_processor import extract_video_id, normalize_youtube_url
from utils.job_store import JobStore, compute_source_fingerprint
from video_input import get_video_information, resolve_video_source
from youtube_metadata import duration_to_seconds, get_video_metadata


class TestUrlProcessor(unittest.TestCase):
    def test_valid_youtube_urls(self):
        cases = [
            ("https://www.youtube.com/watch?v=91c96JtcIFg", "91c96JtcIFg"),
            ("https://youtu.be/91c96JtcIFg?t=42", "91c96JtcIFg"),
            ("youtube.com/shorts/91c96JtcIFg", "91c96JtcIFg"),
            ("https://www.youtube.com/live/91c96JtcIFg?si=abc", "91c96JtcIFg"),
            ("https://m.youtube.com/embed/91c96JtcIFg", "91c96JtcIFg"),
            ("https://YouTube.com/watch/?v=91c96JtcIFg", "91c96JtcIFg"),
        ]
        for url, expected in cases:
            self.assertEqual(extract_video_id(url), expected)
        self.assertEqual(
            normalize_youtube_url("youtu.be/91c96JtcIFg"),
            "https://www.youtube.com/watch?v=91c96JtcIFg",
        )

    def test_invalid_urls_raise(self):
        for bad in ["", "   ", "https://vimeo.com/123456", "https://youtube.com/watch?v=short"]:
            with self.assertRaises(ValueError):
                extract_video_id(bad)


class TestYouTubeMetadataAndInput(unittest.TestCase):
    def test_duration_to_seconds(self):
        self.assertEqual(duration_to_seconds("PT45S"), 45)
        self.assertEqual(duration_to_seconds("PT2M10S"), 130)
        self.assertEqual(duration_to_seconds("PT1H2M3S"), 3723)
        self.assertEqual(duration_to_seconds("P0D"), 0)
        with self.assertRaises(ValueError):
            duration_to_seconds("INVALID")

    @patch("youtube_metadata.requests.get")
    def test_get_video_metadata_mocked(self, mock_get):
        resp = MagicMock()
        resp.json.return_value = {
            "items": [
                {
                    "snippet": {
                        "title": "Sample Movie",
                        "channelTitle": "Studio",
                        "description": "Desc",
                        "thumbnails": {},
                    },
                    "contentDetails": {"duration": "PT5M30S"},
                }
            ]
        }
        resp.raise_for_status.return_value = None
        mock_get.return_value = resp

        meta = get_video_metadata("91c96JtcIFg", api_key="test-key")
        self.assertEqual(meta["title"], "Sample Movie")
        self.assertEqual(meta["channel"], "Studio")

    @patch("video_input.get_video_metadata")
    def test_get_video_information(self, mock_meta):
        mock_meta.return_value = {
            "video_id": "91c96JtcIFg",
            "title": "Demo",
            "channel": "Channel",
            "description": "",
            "duration": "PT1M15S",
            "thumbnail": {},
        }
        info = get_video_information("https://youtu.be/91c96JtcIFg")
        self.assertEqual(info["duration_seconds"], 75)

    def test_resolve_video_source_requires_auth_for_url(self):
        with self.assertRaises(PermissionError):
            resolve_video_source(
                youtube_url="https://youtu.be/91c96JtcIFg",
                authorized_url_download=False,
            )


class TestOllamaAndSceneSelection(unittest.TestCase):
    def test_extract_json_object(self):
        fenced = "```json\n{\"moments\": [{\"start_segment\": 0}]}\n```"
        self.assertEqual(extract_json_object(fenced)["moments"][0]["start_segment"], 0)
        noisy = "Here is the JSON:\n{\"ok\": true}\nHope that helps."
        self.assertTrue(extract_json_object(noisy)["ok"])
        with self.assertRaises(ValueError):
            extract_json_object("no json here")

    @patch("ollama_client.requests.post")
    def test_ask_ollama_retries_then_succeeds(self, mock_post):
        import requests as req

        ok_resp = MagicMock()
        ok_resp.json.return_value = {"response": '{"hello": "world"}'}
        ok_resp.raise_for_status.return_value = None
        mock_post.side_effect = [req.Timeout("timeout"), ok_resp]

        out = ask_ollama("prompt", expect_json=True, retries=1)
        self.assertEqual(out, '{"hello": "world"}')
        self.assertEqual(mock_post.call_count, 2)

    def test_clip_selector_ranking_and_dedup(self):
        candidates = [
            {
                "start": 0.0,
                "end": 30.0,
                "suggested_title": "Big Reveal.",
                "dialogue_text": "You were behind it all along.",
                "quality_score": 9,
                "emotional_impact": 9,
                "dialogue_quality": 9,
                "context_completeness": 9,
                "engagement_potential": 9,
            },
            {
                "start": 5.0,
                "end": 32.0,
                "suggested_title": "Big Reveal duplicate",
                "dialogue_text": "You were behind it all along.",
                "quality_score": 7,
            },
            {
                "start": 35.0,
                "end": 62.0,
                "suggested_title": "Funny Counter.",
                "dialogue_text": "Actually I brought snacks too.",
                "quality_score": 8,
            },
        ]
        ranked = rank_and_select_clips(candidates, min_duration=20, max_duration=60, max_clips=5)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["rank"], 1)
        self.assertGreater(ranked[0]["quality_score"], ranked[1]["quality_score"])

        single = score_candidate_clip(candidates[0])
        self.assertIn("emotional_impact", single["scores"])

    @patch("moment_analyzer.ask_ollama")
    def test_analyze_moments_validates_and_expands(self, mock_ask):
        segments = [
            {"start": 0.0, "end": 5.0, "text": "Listen carefully."},
            {"start": 5.0, "end": 12.0, "text": "Never give up on your dream."},
            {"start": 12.0, "end": 24.0, "text": "Even when the odds seem impossible."},
            {"start": 24.0, "end": 34.0, "text": "That is how legends are made."},
        ]
        mock_ask.return_value = json.dumps(
            {
                "moments": [
                    {
                        "start_segment": True,  # invalid bool must be ignored
                        "end_segment": 2,
                    },
                    {
                        "start_segment": 1,
                        "end_segment": 2,
                        "category": "motivational",
                        "dialogue_summary": "Encouraging speech about persistence.",
                        "reason": "Inspiring delivery",
                        "suggested_title": "Never Give Up",
                        "quality_score": 9,
                    },
                ]
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            t_path = Path(tmp) / "transcript.json"
            t_path.write_text(json.dumps(segments), encoding="utf-8")
            moments = analyze_moments(str(t_path), 40.0, min_duration=20.0, max_duration=40.0)

        self.assertEqual(len(moments), 1)
        self.assertGreaterEqual(moments[0]["end"] - moments[0]["start"], 20.0)
        self.assertEqual(moments[0]["category"], "motivational")


class TestSubtitlesAndMetadata(unittest.TestCase):
    def test_subtitle_cues_and_files(self):
        segments = [
            {
                "start": 10.0,
                "end": 14.0,
                "text": "Hold the line right now",
                "words": [
                    {"word": "Hold", "start": 10.0, "end": 10.5},
                    {"word": "the", "start": 10.5, "end": 10.8},
                    {"word": "line", "start": 10.8, "end": 11.4},
                    {"word": "right", "start": 11.4, "end": 12.0},
                    {"word": "now", "start": 12.0, "end": 12.8},
                ],
            }
        ]
        cues = build_clip_subtitle_cues(segments, 10.0, 20.0, words_per_line=3)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]["start"], 0.0)
        self.assertEqual(cues[0]["text"], "Hold the line")

        # Silence gap > 1.0s must split cues instead of spanning across pause
        gap_segments = [
            {"start": 0.0, "end": 1.0, "text": "Wait"},
            {"start": 5.0, "end": 6.0, "text": "Go"},
        ]
        gap_cues = build_clip_subtitle_cues(gap_segments, 0.0, 10.0)
        self.assertEqual(len(gap_cues), 2)
        self.assertEqual(gap_cues[0]["text"], "Wait")
        self.assertEqual(gap_cues[1]["text"], "Go")

        with tempfile.TemporaryDirectory() as tmp:
            info = generate_subtitles_for_clip(segments, 10.0, 20.0, Path(tmp) / "clip1")
            self.assertTrue(Path(info["srt_path"]).is_file())
            self.assertTrue(Path(info["ass_path"]).is_file())
            self.assertIn("PlayResX: 1080", Path(info["ass_path"]).read_text(encoding="utf-8"))

        escaped = _escape_ffmpeg_filter_path(Path("C:/Users/Test/file.ass"))
        self.assertIn("\\:", escaped)

    @patch("metadata_generator.ask_ollama")
    def test_metadata_generator_llm_and_fallback(self, mock_ask):
        mock_ask.return_value = json.dumps(
            {
                "title": "Hold The Line",
                "description": "An intense stand during the final confrontation.",
                "hashtags": ["MovieClips", "#Drama", "#Shorts"],
                "category": "dramatic",
                "youtube_shorts_title": "Hold The Line #Shorts",
                "instagram_caption": "Hold The Line #Drama",
                "tiktok_caption": "Hold The Line #Shorts",
                "facebook_description": "Hold The Line #MovieClips",
            }
        )
        clip = {
            "category": "dramatic",
            "dialogue_text": "Hold the line right now!",
            "dialogue_summary": "Hero rallies the team.",
            "suggested_title": "Hold The Line",
        }
        meta = generate_clip_metadata(clip, source_title="Test Movie", use_llm=True)
        self.assertEqual(meta["generated_by"], "ollama")
        self.assertIn("#MovieClips", meta["hashtags"])
        self.assertIn("youtube_shorts", meta["platforms"])

        fallback = generate_clip_metadata(clip, use_llm=False)
        self.assertEqual(fallback["generated_by"], "fallback")


class TestPublisherJobStoreAndApi(unittest.TestCase):
    def test_job_store_lifecycle_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "test.db")
            fp = compute_source_fingerprint("youtube", "https://youtu.be/91c96JtcIFg")
            store.create_job("job1", fp, "youtube", "https://youtu.be/91c96JtcIFg")
            self.assertIsNotNone(store.find_active_by_fingerprint(fp))

            store.update_job("job1", status="completed", stage="completed", progress=100, result={"ok": True})
            completed = store.find_completed_by_fingerprint(fp)
            self.assertIsNotNone(completed)
            self.assertTrue(completed["result"]["ok"])

    @patch("social_publisher.inspect_video")
    def test_social_publisher_dry_run_and_auth_block(self, mock_inspect):
        mock_inspect.return_value = {"duration": 25.0, "width": 1080, "height": 1920}
        with tempfile.TemporaryDirectory() as tmp:
            clip_path = Path(tmp) / "short.mp4"
            clip_path.write_bytes(b"fake-mp4")
            publisher = SocialPublisher()

            dry = publisher.publish(
                clip_path=clip_path,
                platform="youtube_shorts",
                metadata={"title": "Test", "platforms": {}},
                authorized=False,
                dry_run=True,
            )
            self.assertEqual(dry["status"], "dry_run")

            blocked = publisher.publish(
                clip_path=clip_path,
                platform="youtube_shorts",
                metadata={"title": "Test", "platforms": {}},
                authorized=False,
                dry_run=False,
            )
            self.assertEqual(blocked["status"], "blocked_unauthorized")

        reqs = get_platform_requirements()
        self.assertEqual(set(reqs.keys()), {"youtube_shorts", "instagram_reels", "tiktok", "facebook_reels"})

    @patch("main.requests.post")
    def test_send_clip_to_n8n_mocked(self, mock_post):
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"received": true}'
        resp.raise_for_status.return_value = None
        mock_post.return_value = resp

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(b"mp4bytes")
            res = send_clip_to_n8n(clip, "Clip Title", metadata={"title": "Clip Title"})
            self.assertEqual(res["status"], "sent")

    def test_flask_api_endpoints(self):
        client = flask_api.app.test_client()

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "success")

        bad_analyze = client.post("/analyze", json={"video_id": "abc"})
        self.assertEqual(bad_analyze.status_code, 400)

        ok_analyze = client.post("/analyze", json={"video_id": "abc", "title": "My Video"})
        self.assertEqual(ok_analyze.status_code, 200)

        bad_inspect = client.post("/inspect", json={"filename": "../secret.mp4"})
        self.assertEqual(bad_inspect.status_code, 400)

        reqs = client.get("/publish/requirements")
        self.assertEqual(reqs.status_code, 200)
        self.assertIn("youtube_shorts", reqs.get_json()["platforms"])

        # Path traversal protection on /publish
        bad_pub = client.post(
            "/publish",
            json={"clip_path": "C:/Windows/System32/cmd.exe", "platform": "youtube_shorts"},
        )
        self.assertEqual(bad_pub.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
