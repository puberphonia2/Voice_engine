"""Comparison formulas retained from the original two-audio endpoint."""
import librosa
import numpy as np


def compare_embeddings(reference_embedding, practice_embedding):
    raise NotImplementedError("Embedding comparison is unavailable; no real embedding model is configured.")


def compare_mfcc(mfcc1, mfcc2):
    a = np.asarray(mfcc1, dtype=float)
    b = np.asarray(mfcc2, dtype=float)
    if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != 13 or b.shape[0] != 13
            or a.shape[1] == 0 or b.shape[1] == 0):
        raise ValueError("MFCC features must contain 13 coefficient rows and one or more time frames.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("MFCC features must contain only finite numbers.")

    # DTW's endpoint is the sum of local costs along the optimal path. Divide
    # by the actual path length so scores do not shrink just because a recording
    # or its alignment contains more frames. X/Y use librosa's features x time
    # convention, so cosine distance is calculated coefficient-wise per frame.
    accumulated, path = librosa.sequence.dtw(X=a, Y=b, metric="cosine", backtrack=True)
    if path is None or len(path) == 0:
        raise ValueError("MFCC DTW did not produce a valid alignment path.")
    total_cost = float(accumulated[-1, -1])
    if not np.isfinite(total_cost):
        raise ValueError("MFCC DTW produced a non-finite distance.")
    mean_cost = total_cost / len(path)

    # Cosine distance is in [0, 2]. A linear, bounded conversion is interpretable
    # as the complement of the mean normalized cosine distance; it is not a
    # probability and should be calibrated against representative speech data.
    return float(np.clip(1.0 - (mean_cost / 2.0), 0.0, 1.0))


def compare_formants(ref_f1, ref_f2, prac_f1, prac_f2):
    if any(v is None or not np.isfinite(float(v)) for v in (ref_f1, ref_f2, prac_f1, prac_f2)):
        return None
    f1_diff, f2_diff = abs(ref_f1 - prac_f1), abs(ref_f2 - prac_f2)
    return float(max(0, 1 - ((f1_diff / 500) + (f2_diff / 1000)) / 2))


def compare_feature_sets(reference, practice):
    """Calculate the legacy weighted score from two compatible feature maps."""
    try:
        ref, pat = reference["features"], practice["features"]
        if reference.get("schema_version") != practice.get("schema_version"):
            raise ValueError("Reference and patient feature schema versions do not match.")
        if reference.get("mfcc_config") != practice.get("mfcc_config"):
            raise ValueError("Reference and patient MFCC extraction configurations do not match.")
        required = ("pitch_hz", "duration_seconds", "intensity_db", "mfcc", "formants_hz", "jitter", "shimmer")
        for label, item in (("reference", ref), ("patient", pat)):
            absent = [key for key in required if key not in item]
            if absent:
                raise ValueError(f"{label} features are missing: {', '.join(absent)}.")
            for key in required:
                if key != "mfcc" and key != "formants_hz" and (item[key] is None or not np.isfinite(float(item[key]))):
                    raise ValueError(f"{label} feature '{key}' must be a finite number.")
        r1, r2 = ref["formants_hz"].get("f1"), ref["formants_hz"].get("f2")
        p1, p2 = pat["formants_hz"].get("f1"), pat["formants_hz"].get("f2")
        pitch_score = max(0, 1 - abs(float(ref["pitch_hz"]) - float(pat["pitch_hz"])) / 100)
        duration_score = max(0, 1 - abs(float(ref["duration_seconds"]) - float(pat["duration_seconds"])) / 5)
        intensity_score = max(0, 1 - abs(float(ref["intensity_db"]) - float(pat["intensity_db"])) / 20)
        mfcc_score = compare_mfcc(ref["mfcc"], pat["mfcc"])
        formant_score = compare_formants(r1, r2, p1, p2)
        if formant_score is None:
            raise ValueError("Valid F1 and F2 formants are required for both recordings.")
        jitter_score = max(0, 1 - abs(float(ref["jitter"]) - float(pat["jitter"])) / 0.02)
        shimmer_score = max(0, 1 - abs(float(ref["shimmer"]) - float(pat["shimmer"])) / 0.1)
        scores = {"mfcc": mfcc_score, "formants": formant_score, "pitch": pitch_score,
                  "jitter": jitter_score, "shimmer": shimmer_score,
                  "duration": duration_score, "intensity": intensity_score}
        overall = sum(scores[k] * w for k, w in (("mfcc", .35), ("formants", .25), ("pitch", .15),
                          ("jitter", .10), ("shimmer", .05), ("duration", .05), ("intensity", .05)))
        return overall, scores
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("Feature JSON is incomplete or malformed.") from exc
