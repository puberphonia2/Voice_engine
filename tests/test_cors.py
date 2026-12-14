import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import backend.app as backend_module


class CorsTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(backend_module.app, raise_server_exceptions=False)

    def tearDown(self):
        self.client.close()

    def assert_cors_origin(self, response, origin):
        self.assertEqual(response.headers.get("access-control-allow-origin"), origin)

    def test_options_preflight_allows_localhost_and_loopback_any_port(self):
        for origin in ("http://localhost:63252", "http://127.0.0.1:49173", "http://localhost"):
            with self.subTest(origin=origin):
                response = self.client.options(
                    "/extract-features",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "content-type",
                    },
                )
                self.assertEqual(response.status_code, 200)
                self.assert_cors_origin(response, origin)
                self.assertIn("POST", response.headers["access-control-allow-methods"])

    def test_post_success_has_cors_header(self):
        origin = "http://localhost:63252"
        extracted = {"schema_version": "test", "features": {}}
        with patch.object(backend_module, "extract_features", return_value=extracted):
            response = self.client.post(
                "/extract-features",
                files={"audio": ("sample.wav", b"RIFF\x04\x00\x00\x00WAVE", "audio/wav")},
                headers={"Origin": origin},
            )
        self.assertEqual(response.status_code, 200)
        self.assert_cors_origin(response, origin)
        self.assertEqual(response.json(), extracted)

    def test_handled_error_response_has_cors_header(self):
        origin = "http://127.0.0.1:63252"
        response = self.client.post(
            "/extract-features",
            files={"audio": ("sample.mp3", b"not wav", "audio/mpeg")},
            headers={"Origin": origin},
        )
        self.assertEqual(response.status_code, 422)
        self.assert_cors_origin(response, origin)

    def test_unhandled_error_response_has_cors_header(self):
        origin = "http://localhost:63252"
        with patch.object(backend_module, "extract_features", side_effect=RuntimeError("test error")):
            response = self.client.post(
                "/extract-features",
                files={"audio": ("sample.wav", b"RIFF\x04\x00\x00\x00WAVE", "audio/wav")},
                headers={"Origin": origin},
            )
        self.assertEqual(response.status_code, 500)
        self.assert_cors_origin(response, origin)


if __name__ == "__main__":
    unittest.main()
