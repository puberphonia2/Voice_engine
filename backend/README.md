# Voice Engine API

The Python service is independent of `frontend/`. It accepts PCM WAV uploads and retains no recordings: request data is written to uniquely named temporary files and deleted after extraction. Existing recordings in `uploads/` are untouched.

## Start

From the repository root, create and activate a Python environment, install `requirements.txt`, then configure environment variables from `.env.example` (PowerShell does not load `.env` automatically). Start with:

```powershell
uvicorn backend.app:app --host $env:HOST --port $env:PORT
```

Set `HOST=0.0.0.0` and `PORT=8000` for deployment. Docs are at `/docs`; liveness is `GET /health`. HTTP origins matching `http://localhost[:port]` or `http://127.0.0.1[:port]` are allowed for development independently of `CORS_ORIGINS`. `CORS_ORIGINS` is a comma-separated exact-origin allowlist for production Flutter Web; configure it in Render, for example `CORS_ORIGINS=https://your-app.web.app`. Setting this variable does not disable the local development origins. CORS wraps the full ASGI app so error responses also carry the appropriate headers. Native Flutter clients do not use browser CORS.

## APIs

`POST /extract-features` accepts multipart form field `audio` containing PCM WAV, M4A/AAC, or WebM/Opus. The result includes `schema_version`, audio metadata, and serializable `features` (13 MFCC coefficients by frame). Use the returned object as the `reference`/`practice` value for comparison.

Example response shape:

```json
{
  "schema_version": "1.1",
  "mfcc_config": {"sample_rate_hz": 22050, "mono": true, "n_mfcc": 13, "n_fft": 2048, "hop_length": 512},
  "audio": {"sample_rate_hz": 44100, "channels": 1, "duration_seconds": 1.2, "sample_width_bytes": 2, "frame_count": 52920, "encoding": "PCM WAV"},
  "features": {
    "pitch_hz": 182.4,
    "duration_seconds": 1.2,
    "intensity_db": 70.1,
    "mfcc": [[-300.0, -290.0], [20.0, 21.0]],
    "formants_hz": {"f1": 500.0, "f2": 1500.0},
    "jitter": 0.01,
    "shimmer": 0.04,
    "hnr_db": 15.2
  }
}
```

MFCC rows in that abbreviated example stand for all 13 rows and all extracted frames. A field that could not be measured safely is `null`; the present comparison requires valid F1/F2.

Feature schema `1.1` uses a canonical 22,050 Hz mono MFCC input with 13 coefficients, 2,048 sample FFT/window, and 512 sample hop. The returned `mfcc_config` records the parameters. Source audio is resampled with librosa's `soxr_hq`. Other features continue using the source recording in the existing feature functions.

`POST /compare-features` accepts JSON `{ "reference": <feature response>, "practice": <feature response> }`. It returns `overall_similarity` and individual percentage scores in `feature_scores`, both feature sets, feedback, `matched`, and the threshold. Schema mismatches/incomplete features return HTTP 422.

`POST /compare` remains the two-file multipart API (`reference`, `practice`). It returns legacy flat score/value keys plus `matched` and `feature_scores`.

`POST /verify-exercise` accepts multipart fields `audio` and `reference_features`. `reference_features` is a string containing the complete JSON object returned from `/extract-features`; upload only the patient's recording. A processed low score returns HTTP 200 with `success: true` and `accepted: false`; invalid input returns 4xx, and unexpected processing failures return HTTP 500 without internal details.

Example request:

```text
POST /verify-exercise
Content-Type: multipart/form-data
audio: <patient recording WAV, M4A/AAC, or WebM/Opus>
reference_features: {"schema_version":"1.1","mfcc_config":{...},"audio":{...},"features":{...}}
```

Successful processing response (the score and feature values are generated from the recordings):

```json
{
  "success": true,
  "accepted": false,
  "overall_similarity": 45.2,
  "threshold": 0.75,
  "message": "Your voice does not match the reference sufficiently. Please try again.",
  "feedback": ["Try to follow the doctor's sample more closely."],
  "feature_scores": {"mfcc": 20.0, "formants": 50.0, "pitch": 30.0, "jitter": 40.0, "shimmer": 60.0, "duration": 90.0, "intensity": 95.0},
  "patient_features": {"schema_version": "1.1", "mfcc_config": {}, "audio": {}, "features": {}}
}
```

An accepted response uses the same fields with `accepted: true` and `message: "Exercise completed successfully."`. The values above illustrate the response shape only. Flutter should save `patient_features` and the result in the assigned exercise attempt, and mark completion only when `accepted` is true.

The API detects formats from file content, not the supplied filename or MIME type. PCM WAV goes directly to the shared extractor. M4A is accepted when FFprobe identifies an MP4-family container with AAC audio; WebM is accepted when FFprobe identifies WebM with Opus audio. Both formats are decoded by FFmpeg to mono, 44.1 kHz, 16-bit PCM WAV in temporary files before feature extraction. `/extract-features`, `/verify-exercise`, and the legacy `/compare` route use the same normalization path. FFmpeg and FFprobe must be installed and available on `PATH`; Render's native runtimes include both during build and runtime. If either is missing when needed, the endpoint returns HTTP 501. Corrupt inputs return HTTP 422 and recognized but unsupported formats return HTTP 415.

Errors: 413 for uploads over `MAX_UPLOAD_BYTES` (20 MiB default), 415 for unsupported upload content types, and 422 for invalid/silent/too-short/unvoiced or incompatible audio/features. WAV content is checked regardless of filename. Per-request temporary paths avoid simultaneous upload collisions.

## Match policy

`MATCH_THRESHOLD` is a configurable fraction from 0 to 1; the initial 0.75 is a provisional engineering default, not a clinically validated criterion. Validate it against representative recordings, exercise-specific targets, and clinician-approved acceptance criteria before using `accepted` to complete therapy sessions. The weighted score preserves the original weights and component formulas. MFCC is a 13-by-frames sequence because reducing it to a mean made DTW unable to compare speech sequences. MFCC DTW cost is divided by the actual optimal path length. The mean cosine distance (range 0 to 2) is mapped to similarity as `clip(1 - mean_distance / 2, 0, 1)`. This bounded score is an engineering similarity measure, not a probability or clinical calibration. Embeddings are excluded: the existing implementation was a dummy constant.

Schema `1.1` changes MFCC sample-rate handling from source-native rate to canonical 22,050 Hz and makes the frame/MFCC parameters explicit. Previously stored schema `1.0` references cannot be compared to newly extracted `1.1` features; re-extract the reference audio before using it with new patient features. Comparisons reject mismatched schema versions or MFCC configurations. Reference audio is processed by the same new extractor when re-extracted.

## Flutter and Firebase

Flutter uploads the original WAV directly to Firebase Storage and sends it to `/extract-features` when creating a reference. Persist the complete response in Firestore along with `hospitalId`, `doctorId`, `patientId`, `exerciseId`, the Storage object path, and schema version. On a patient attempt, upload the WAV, extract its features, retrieve the assigned reference, and call `/compare-features`. Only treat a session as completed when `matched` is true; allow another attempt otherwise. Store Storage object paths, never local temp paths or browser blob URLs.

The repository contained no Firestore structure or records to inspect (the included SQLite database is empty), and no Firebase project credentials/configuration. Consequently this delivery does not create Firestore collections or claim to authorize users; `/extract-features` and `/compare-features` are analysis APIs and must be placed behind Firebase ID-token verification and patient/exercise authorization before deployment. `firebase-admin` is included for the next integration step. The service-account file must remain outside the repository; use Application Default Credentials or `GOOGLE_APPLICATION_CREDENTIALS` on the server and configure `FIREBASE_PROJECT_ID`. Never ship the service account to Flutter.

Example Flutter calls:

```text
POST https://<api-host>/extract-features
Content-Type: multipart/form-data; field name: audio

POST https://<api-host>/compare-features
Content-Type: application/json
{"reference": <saved Firestore feature object>, "practice": <extracted feature response>}
```
