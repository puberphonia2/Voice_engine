"""WAV feature extraction shared by reference and practice recordings."""
import math
import wave

import librosa
import numpy as np
import parselmouth

FEATURE_SCHEMA_VERSION = "1.1"
MFCC_CONFIG = {
    "sample_rate_hz": 22050,
    "mono": True,
    "n_mfcc": 13,
    "n_fft": 2048,
    "hop_length": 512,
    "win_length": 2048,
    "window": "hann",
    "center": True,
    "pad_mode": "constant",
    "power": 2.0,
    "n_mels": 128,
    "fmin_hz": 0,
    "fmax_hz": 11025,
    "mel_norm": "slaney",
    "dct_type": 2,
    "dct_norm": "ortho",
    "lifter": 0,
    "res_type": "soxr_hq",
}


def _json_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def validate_wav(file_path):
    try:
        with wave.open(file_path, "rb") as audio:
            channels = audio.getnchannels()
            rate = audio.getframerate()
            frames = audio.getnframes()
            width = audio.getsampwidth()
            if channels < 1 or rate < 1 or frames < 1 or width not in (1, 2, 3, 4):
                raise ValueError("WAV must contain readable PCM audio.")
            duration = frames / rate
            if duration < 0.10:
                raise ValueError("Recording is too short; provide at least 0.10 seconds of audio.")
            raw = audio.readframes(frames)
            samples = np.frombuffer(raw, dtype={1: np.uint8, 2: np.int16, 4: np.int32}.get(width, np.uint8))
            if width == 3:
                b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
                samples = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
                samples = (samples ^ 0x800000) - 0x800000
            if width == 1:
                samples = samples.astype(np.float64) - 128
            if not np.isfinite(samples).all() or not np.any(samples != 0):
                raise ValueError("Recording is silent or contains no usable audio.")
            return {"sample_rate_hz": rate, "channels": channels, "duration_seconds": duration,
                    "sample_width_bytes": width, "frame_count": frames, "encoding": "PCM WAV"}
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("Invalid or unreadable WAV audio.") from exc


def get_pitch(file_path):
    snd = parselmouth.Sound(file_path)
    values = snd.to_pitch().selected_array["frequency"]
    values = values[values > 0]
    return float(np.mean(values)) if len(values) else 0.0


def get_embedding(file_path):
    """Deprecated placeholder retained for compatibility; never use in scoring."""
    return np.array([[0.0]])


def get_duration(file_path):
    with wave.open(file_path, "rb") as audio:
        return audio.getnframes() / float(audio.getframerate())


def get_intensity(file_path):
    return float(parselmouth.Sound(file_path).to_intensity().values.mean())


def get_mfcc(file_path):
    # Canonical rate and explicit settings keep references and patient MFCCs
    # comparable even when their source WAV sample rates differ.
    y, sr = librosa.load(file_path, sr=MFCC_CONFIG["sample_rate_hz"], mono=True,
                         res_type=MFCC_CONFIG["res_type"])
    return librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=MFCC_CONFIG["n_mfcc"],
        n_fft=MFCC_CONFIG["n_fft"],
        hop_length=MFCC_CONFIG["hop_length"],
        win_length=MFCC_CONFIG["win_length"],
        window=MFCC_CONFIG["window"],
        center=MFCC_CONFIG["center"],
        pad_mode=MFCC_CONFIG["pad_mode"],
        power=MFCC_CONFIG["power"],
        n_mels=MFCC_CONFIG["n_mels"],
        fmin=MFCC_CONFIG["fmin_hz"],
        fmax=MFCC_CONFIG["fmax_hz"],
        mel_norm=MFCC_CONFIG["mel_norm"],
        dct_type=MFCC_CONFIG["dct_type"],
        norm=MFCC_CONFIG["dct_norm"],
        lifter=MFCC_CONFIG["lifter"],
    ).astype(float)


def get_formants(file_path):
    snd = parselmouth.Sound(file_path)
    formant = snd.to_formant_burg()
    midpoint = snd.get_total_duration() / 2
    return formant.get_value_at_time(1, midpoint), formant.get_value_at_time(2, midpoint)


def get_jitter_shimmer(file_path):
    snd = parselmouth.Sound(file_path)
    pp = parselmouth.praat.call(snd, "To PointProcess (periodic, cc)", 75, 500)
    jitter = parselmouth.praat.call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = parselmouth.praat.call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    return jitter, shimmer


def get_hnr(file_path):
    return float(parselmouth.Sound(file_path).to_harmonicity().values.mean())


def extract_features(file_path):
    metadata = validate_wav(file_path)
    try:
        pitch = get_pitch(file_path)
        if pitch <= 0:
            raise ValueError("No voiced speech was detected in the recording.")
        f1, f2 = get_formants(file_path)
        jitter, shimmer = get_jitter_shimmer(file_path)
        mfcc = get_mfcc(file_path)
        if mfcc.ndim != 2 or mfcc.shape[0] != 13 or mfcc.shape[1] == 0:
            raise ValueError("Could not extract usable MFCC frames.")
        features = {
            "pitch_hz": _json_number(pitch),
            "duration_seconds": _json_number(get_duration(file_path)),
            "intensity_db": _json_number(get_intensity(file_path)),
            "mfcc": [[_json_number(x) for x in row] for row in mfcc],
            "formants_hz": {"f1": _json_number(f1), "f2": _json_number(f2)},
            "jitter": _json_number(jitter),
            "shimmer": _json_number(shimmer),
            "hnr_db": _json_number(get_hnr(file_path)),
        }
        if not all(x is not None for x in (features["pitch_hz"], features["duration_seconds"], features["intensity_db"])):
            raise ValueError("Recording produced invalid core feature values.")
        return {"schema_version": FEATURE_SCHEMA_VERSION, "mfcc_config": MFCC_CONFIG.copy(),
                "audio": metadata, "features": features}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Audio could not be analyzed; provide a clear PCM WAV speech recording.") from exc
