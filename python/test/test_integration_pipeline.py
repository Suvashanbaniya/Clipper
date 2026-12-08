"""Local integration tests verifying real FFmpeg, OpenCV, YOLO, Whisper, and subtitle output."""

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = PROJECT_ROOT / "python"
for p in (str(PROJECT_ROOT), str(PYTHON_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from audio_extractor import extract_audio
from clip_extractor import extract_clip
from face_detector import detect_faces
from smart_crop import smart_crop_video, unload_yolo_model
from subtitle_generator import burn_subtitles, generate_subtitles_for_clip
from transcriber import transcribe_audio, unload_whisper_model
from vertical_converter import convert_to_vertical
from video_analyzer import inspect_video


SAMPLE_VIDEO = PROJECT_ROOT / "input" / "movies" / "test_movie.mp4"


@unittest.skipUnless(SAMPLE_VIDEO.is_file(), "Sample video input/movies/test_movie.mp4 not found")
class TestVideoPipelineIntegration(unittest.TestCase):
    def test_video_inspection_and_short_clip_pipeline(self):
        video_info = inspect_video(str(SAMPLE_VIDEO))
        self.assertGreater(video_info["duration"], 10.0)
        self.assertTrue(video_info["audio_available"])
        self.assertGreater(video_info["width"], 0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)

            # 1. Extract a 4-second clip for fast, real end-to-end media verification
            raw_clip = tmp / "sample_clip.mp4"
            extract_res = extract_clip(str(SAMPLE_VIDEO), 15.0, 19.0, str(raw_clip))
            self.assertEqual(extract_res["status"], "success")
            clip_info = inspect_video(str(raw_clip))
            self.assertAlmostEqual(clip_info["duration"], 4.0, delta=0.4)
            self.assertTrue(clip_info["audio_available"])

            # 2. Extract mono 16kHz audio and transcribe with Whisper
            wav_path = tmp / "sample_audio.wav"
            audio_res = extract_audio(str(raw_clip), str(wav_path))
            self.assertEqual(audio_res["status"], "success")
            self.assertTrue(wav_path.is_file())

            segments = transcribe_audio(str(wav_path), unload_after=True)
            unload_whisper_model()
            self.assertIsInstance(segments, list)

            # Ensure at least one subtitle cue even if short sample has sparse speech
            sub_segments = segments or [
                {"start": 0.2, "end": 3.5, "text": "Test synchronized subtitle cue"}
            ]

            # 3. Smart crop (YOLO11 + OpenCV face detection) to 1080x1920 vertical
            smart_vertical = tmp / "smart_vertical.mp4"
            crop_res = smart_crop_video(
                raw_clip,
                smart_vertical,
                progress_interval=0,
                unload_after=True,
            )
            unload_yolo_model()
            self.assertEqual(crop_res["status"], "success")
            self.assertEqual(crop_res["resolution"], "1080x1920")
            self.assertFalse(crop_res["overlays_added"])

            # 4. Generate SRT + ASS subtitles and burn into final MP4
            sub_info = generate_subtitles_for_clip(sub_segments, 0.0, 4.0, tmp / "sample_sub")
            self.assertGreater(sub_info["cues_count"], 0)

            final_mp4 = tmp / "final_short.mp4"
            burn_res = burn_subtitles(smart_vertical, sub_info["ass_path"], final_mp4)
            self.assertEqual(burn_res["status"], "success")

            final_info = inspect_video(str(final_mp4))
            self.assertEqual(final_info["width"], 1080)
            self.assertEqual(final_info["height"], 1920)
            self.assertEqual(final_info["video_codec"], "h264")
            self.assertTrue(final_info["audio_available"])
            self.assertEqual(final_info["audio_codec"], "aac")
            self.assertAlmostEqual(final_info["duration"], 4.0, delta=0.5)

            # 5. Also verify fast FFmpeg vertical fallback converter
            fallback_vertical = tmp / "fallback_vertical.mp4"
            fb_res = convert_to_vertical(str(raw_clip), str(fallback_vertical))
            self.assertEqual(fb_res["status"], "success")
            fb_info = inspect_video(str(fallback_vertical))
            self.assertEqual(fb_info["width"], 1080)
            self.assertEqual(fb_info["height"], 1920)

    def test_face_detector_on_sample_frame(self):
        import cv2

        cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
        self.assertTrue(cap.isOpened())
        cap.set(cv2.CAP_PROP_POS_MSEC, 5000)
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        faces = detect_faces(frame)
        self.assertIsInstance(faces, list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
