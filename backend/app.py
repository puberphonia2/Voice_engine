"""FastAPI service for speech feature extraction and comparison."""
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.compare import compare_feature_sets
from backend.feedback import generate_feedback
from backend.feature_extract import FEATURE_SCHEMA_VERSION, extract_features

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.75"))
if not 0 <= MATCH_THRESHOLD <= 1:
    raise RuntimeError("MATCH_THRESHOLD must be between 0 and 1")

app = FastAPI(title="Voice Engine API", version="1.0.0", docs_url="/docs")
origins = [x.strip() for x in os.getenv(
    "CORS_ORIGINS",
    "http://localhost:50764,http://localhost:3000,http://localhost:5000,http://127.0.0.1:3000",
).split(",") if x.strip()]
LOCAL_FLUTTER_WEB_ORIGIN_REGEX = r"^http://(?:localhost|127\.0\.0\.1)(?::\d+)?$"


class FeatureComparisonRequest(BaseModel):
    reference: dict[str, Any]
    practice: dict[str, Any]


def _compare(reference, practice):
    try:
        overall, scores = compare_feature_sets(reference, practice)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    rf, pf = reference["features"], practice["features"]
    pitch_ref, pitch_patient = float(rf["pitch_hz"]), float(pf["pitch_hz"])
    feedback = generate_feedback(overall, pitch_ref, pitch_patient)
    matched = overall >= MATCH_THRESHOLD
    if not matched:
        feedback.append("This attempt did not meet the configured match threshold. Please try again.")
    return {
        "overall_similarity": round(overall * 100, 2),
        "feature_scores": {key: round(value * 100, 2) for key, value in scores.items()},
        "reference_values": rf,
        "patient_values": pf,
        "feedback": feedback,
        "matched": matched,
        "match_threshold": MATCH_THRESHOLD,
    }


async def _save_upload(upload: UploadFile):
    """Sniff and normalize supported upload bytes to WAV for feature extraction."""
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        await upload.close()
        raise HTTPException(status_code=413, detail=f"Audio exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.")
    source_path = converted_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="voice-engine-source-", suffix=".bin", delete=False) as source:
            source.write(data)
            source_path = source.name
        if len(data) >= 12 and data[:4] in (b"RIFF", b"RIFX", b"RF64") and data[8:12] == b"WAVE":
            return source_path, None

        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            raise HTTPException(status_code=501, detail="M4A/AAC and WebM/Opus decoding requires FFprobe on the API server.")
        try:
            probe = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=format_name:stream=codec_type,codec_name", "-of", "json", source_path],
                capture_output=True, text=True, timeout=20, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=422, detail="Audio format detection timed out.") from exc
        if probe.returncode != 0:
            raise HTTPException(status_code=422, detail="Corrupted or unreadable audio file.")
        try:
            details = json.loads(probe.stdout)
            formats = set(details.get("format", {}).get("format_name", "").split(","))
            codecs = {s.get("codec_name") for s in details.get("streams", []) if s.get("codec_type") == "audio"}
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=422, detail="Audio format detection failed.") from exc
        if "webm" in formats and "opus" in codecs:
            kind = "WebM/Opus"
        elif formats.intersection({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}) and "aac" in codecs:
            kind = "M4A/AAC"
        else:
            raise HTTPException(status_code=415, detail="Unsupported audio format. Upload PCM WAV, M4A/AAC, or WebM/Opus audio.")
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise HTTPException(status_code=501, detail=f"{kind} conversion is unavailable: install FFmpeg on the API server.")
        fd, converted_path = tempfile.mkstemp(prefix="voice-engine-normalized-", suffix=".wav")
        os.close(fd)
        try:
            result = subprocess.run(
                [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", source_path, "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", converted_path],
                capture_output=True, text=True, timeout=60, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=422, detail=f"{kind} conversion timed out; try a shorter recording.") from exc
        if result.returncode != 0 or not os.path.isfile(converted_path) or os.path.getsize(converted_path) <= 44:
            raise HTTPException(status_code=422, detail=f"Corrupted or unsupported {kind} audio.")
        return converted_path, source_path
    except Exception:
        for path in (source_path, converted_path):
            if path:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
        raise


async def _extract_upload(upload: UploadFile):
    """Shared normalization path for both feature extraction and verification."""
    path = source_path = None
    try:
        path, source_path = await _save_upload(upload)
        try:
            return await asyncio.to_thread(extract_features, path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        for temp_path in (path, source_path):
            if temp_path:
                try:
                    os.unlink(temp_path)
                except FileNotFoundError:
                    pass
        await upload.close()


async def _extract_verification_upload(upload: UploadFile):
    return await _extract_upload(upload)


@app.get("/health")
async def health():
    return {"status": "ok", "feature_schema_version": FEATURE_SCHEMA_VERSION}


@app.post("/extract-features")
async def extract_features_api(audio: UploadFile = File(...)):
    """Extract features from WAV or browser-recorded WebM/Opus audio."""
    return await _extract_verification_upload(audio)


@app.post("/compare-features")
async def compare_features_api(request: FeatureComparisonRequest):
    """Compare two previously extracted, schema-compatible JSON feature objects."""
    return _compare(request.reference, request.practice)


@app.post("/compare")
async def compare_audio(reference: UploadFile = File(...), practice: UploadFile = File(...)):
    """Backward-compatible endpoint accepting two WAV files."""
    ref, pat = await asyncio.gather(_extract_upload(reference), _extract_upload(practice))
    result = _compare(ref, pat)
    # Preserve the original flat score and value fields for existing clients.
    scores = result["feature_scores"]
    result.update({
        "mfcc_score": scores["mfcc"], "formant_score": scores["formants"],
        "pitch_score": scores["pitch"], "jitter_score": scores["jitter"],
        "shimmer_score": scores["shimmer"], "duration_score": scores["duration"],
        "intensity_score": scores["intensity"],
        "reference_pitch": round(ref["features"]["pitch_hz"], 2),
        "practice_pitch": round(pat["features"]["pitch_hz"], 2),
        "reference_f1": ref["features"]["formants_hz"]["f1"],
        "reference_f2": ref["features"]["formants_hz"]["f2"],
        "practice_f1": pat["features"]["formants_hz"]["f1"],
        "practice_f2": pat["features"]["formants_hz"]["f2"],
        "reference_jitter": ref["features"]["jitter"],
        "practice_jitter": pat["features"]["jitter"],
        "reference_shimmer": ref["features"]["shimmer"],
        "practice_shimmer": pat["features"]["shimmer"],
    })
    return result


@app.post("/verify-exercise")
async def verify_exercise(
    audio: UploadFile = File(...),
    reference_features: str = Form(default=""),
):
    """Extract a patient recording and compare it with a saved reference feature object."""
    if not reference_features.strip():
        raise HTTPException(status_code=422, detail="reference_features must contain a feature JSON object.")
    if len(reference_features.encode("utf-8")) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="reference_features exceeds the configured request size limit.")
    try:
        reference = json.loads(reference_features)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise HTTPException(status_code=422, detail="reference_features must be valid JSON.") from exc
    if not isinstance(reference, dict) or reference.get("schema_version") != FEATURE_SCHEMA_VERSION or not isinstance(reference.get("features"), dict):
        raise HTTPException(status_code=422, detail=f"reference_features must use schema version {FEATURE_SCHEMA_VERSION} and include a features object.")

    try:
        patient_features = await _extract_verification_upload(audio)
        comparison = _compare(reference, patient_features)
    except HTTPException:
        raise
    except Exception as exc:
        # Keep implementation details and server paths out of API responses.
        raise HTTPException(status_code=500, detail="Internal audio verification error.") from exc
    accepted = comparison["matched"]
    return {
        "success": True,
        "accepted": accepted,
        "overall_similarity": comparison["overall_similarity"],
        "threshold": MATCH_THRESHOLD,
        "message": "Exercise completed successfully." if accepted else "Your voice does not match the reference sufficiently. Please try again.",
        "feedback": comparison["feedback"],
        "feature_scores": comparison["feature_scores"],
        "patient_features": patient_features,
    }


# Wrap the complete FastAPI app so CORS headers are also present on error
# responses produced by the outer ASGI error middleware.
app = CORSMiddleware(
    app=app,
    allow_origins=origins,
    allow_origin_regex=LOCAL_FLUTTER_WEB_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
