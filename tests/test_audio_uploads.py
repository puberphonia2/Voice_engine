import json
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import backend.app as backend_module


class AudioUploadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg = shutil.which("ffmpeg")
        cls.ffprobe = shutil.which("ffprobe")
        if not cls.ffmpeg or not cls.ffprobe:
            raise unittest.SkipTest("FFmpeg and FFprobe are required for generated codec fixtures")
        cls.temp = tempfile.TemporaryDirectory()
        cls.wav_path = os.path.join(cls.temp.name, "source.wav")
        rate = 44100
        samples = (np.sin(2 * np.pi * 220 * np.arange(rate) / rate) * 12000).astype("<i2")
        with wave.open(cls.wav_path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(samples.tobytes())
        cls.m4a_path = os.path.join(cls.temp.name, "sample.m4a")
        cls.webm_path = os.path.join(cls.temp.name, "sample.webm")
        cls.mp3_path = os.path.join(cls.temp.name, "sample.mp3")
        for output, codec in ((cls.m4a_path, "aac"), (cls.webm_path, "libopus")):
            subprocess.run([cls.ffmpeg, "-v", "error", "-y", "-i", cls.wav_path, "-c:a", codec, output], check=True)
        subprocess.run([cls.ffmpeg, "-v", "error", "-y", "-i", cls.wav_path, "-c:a", "libmp3lame", cls.mp3_path], check=True)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "temp"):
            cls.temp.cleanup()

    def setUp(self):
        self.client = TestClient(backend_module.app, raise_server_exceptions=False)

    def tearDown(self):
        self.client.close()

    def test_extract_features_normalizes_wav_m4a_and_webm_by_content(self):
        extracted = {"schema_version": "test", "features": {}}
        cases = ((self.wav_path, "renamed.bin", "application/octet-stream"),
                 (self.m4a_path, "audio.m4a", "audio/m4a"),
                 (self.webm_path, "audio.webm", "audio/webm"))
        for path, filename, mime in cases:
            with self.subTest(filename=filename), open(path, "rb") as media:
                observed = []
                def inspect_wav(normalized_path):
                    with wave.open(normalized_path, "rb") as normalized:
                        observed.append((normalized.getnchannels(), normalized.getframerate(), normalized.getsampwidth()))
                    return extracted
                with patch.object(backend_module, "extract_features", side_effect=inspect_wav):
                    response = self.client.post("/extract-features", files={"audio": (filename, media, mime)})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), extracted)
                self.assertEqual(observed, [(1, 44100, 2)])

    def test_verify_exercise_uses_same_m4a_normalization_path(self):
        features = {"pitch_hz": 220, "duration_seconds": 1.0, "intensity_db": 60,
                    "mfcc": [[0.0] * 4 for _ in range(13)], "formants_hz": {"f1": 500, "f2": 1500},
                    "jitter": 0.01, "shimmer": 0.02, "hnr_db": 15}
        reference = {"schema_version": backend_module.FEATURE_SCHEMA_VERSION,
                     "mfcc_config": backend_module.extract_features.__globals__.get("MFCC_CONFIG", {}),
                     "audio": {}, "features": features}
        # Comparison is isolated here; the assertion is that M4A is decoded before extraction.
        observed = []
        def inspect_wav(normalized_path):
            with wave.open(normalized_path, "rb") as normalized:
                observed.append((normalized.getnchannels(), normalized.getframerate(), normalized.getsampwidth()))
            return reference
        with open(self.m4a_path, "rb") as media, \
             patch.object(backend_module, "extract_features", side_effect=inspect_wav), \
             patch.object(backend_module, "_compare", return_value={"matched": True, "overall_similarity": 100,
                  "feedback": [], "feature_scores": {}}):
            response = self.client.post("/verify-exercise", data={"reference_features": json.dumps(reference)},
                                        files={"audio": ("patient.m4a", media, "audio/m4a")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["accepted"])
        self.assertEqual(observed, [(1, 44100, 2)])

    def test_corrupt_compressed_audio_is_422(self):
        response = self.client.post("/extract-features", files={"audio": ("bad.m4a", b"not an audio file", "audio/m4a")})
        self.assertEqual(response.status_code, 422)

    def test_unsupported_audio_is_415(self):
        with open(self.mp3_path, "rb") as media:
            response = self.client.post("/extract-features", files={"audio": ("audio.mp3", media, "audio/mpeg")})
        self.assertEqual(response.status_code, 415)


if __name__ == "__main__":
    unittest.main()
