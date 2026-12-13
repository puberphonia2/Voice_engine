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
    # Suffix is fixed; never construct a filesystem path from client input.
    if upload.content_type not in ("audio/wav", "audio/x-wav", "audio/wave", "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Only WAV audio uploads are supported.")
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Audio exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.")
    handle = tempfile.NamedTemporaryFile(prefix="voice-engine-", suffix=".wav", delete=False)
    try:
        handle.write(data)
        handle.close()
        return handle.name
    except Exception:
        handle.close()
        os.unlink(handle.name)
        raise


async def _extract_upload(upload: UploadFile):
    path = await _save_upload(upload)
    try:
        return await asyncio.to_thread(extract_features, path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        await upload.close()


def _transcode_webm(source_path: str, target_path: str):
    """Decode browser WebM/Opus with the explicitly installed FFmpeg binary."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(status_code=501, detail="WebM/Opus conversion is unavailable: install FFmpeg on the API server.")
    try:
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", source_path,
             "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", target_path],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=422, detail="WebM audio conversion timed out; try a shorter recording.") from exc
    if result.returncode != 0 or not os.path.isfile(target_path) or os.path.getsize(target_path) == 0:
        raise HTTPException(status_code=422, detail="Corrupted or unsupported WebM/Opus audio.")


async def _extract_verification_upload(upload: UploadFile):
    """Accept WAV or WebM/Opus and always remove source and converted temp files."""
    content_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    filename_ext = os.path.splitext(upload.filename or "")[1].lower()
    if content_type in ("audio/wav", "audio/x-wav", "audio/wave"):
        input_suffix, convert = ".wav", False
    elif content_type in ("audio/webm", "video/webm"):
        input_suffix, convert = ".webm", True
    elif content_type == "application/octet-stream" and filename_ext == ".wav":
        input_suffix, convert = ".wav", False
    elif content_type == "application/octet-stream" and filename_ext == ".webm":
        input_suffix, convert = ".webm", True
    else:
        await upload.close()
        raise HTTPException(status_code=415, detail="Unsupported audio format. Upload WAV or WebM/Opus audio.")

    source_path = converted_path = None
    try:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Audio exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.")
        with tempfile.NamedTemporaryFile(prefix="voice-engine-verify-", suffix=input_suffix, delete=False) as source:
            source.write(data)
            source_path = source.name
        feature_path = source_path
        if convert:
            fd, converted_path = tempfile.mkstemp(prefix="voice-engine-converted-", suffix=".wav")
            os.close(fd)
            await asyncio.to_thread(_transcode_webm, source_path, converted_path)
            feature_path = converted_path
        try:
            return await asyncio.to_thread(extract_features, feature_path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        for path in (source_path, converted_path):
            if path:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
        await upload.close()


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
