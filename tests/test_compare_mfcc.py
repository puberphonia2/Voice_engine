import unittest

import librosa
import numpy as np

from backend.compare import compare_mfcc


def synthetic_vowel(seed, frames=100):
    """Deterministic MFCC-like sequence for math tests, not recorded speech."""
    rng = np.random.default_rng(seed)
    template = rng.normal(size=13)
    t = np.linspace(0, 2 * np.pi, frames, endpoint=False)
    modulation = np.sin(t)[None, :] * rng.normal(scale=0.08, size=(13, 1))
    return template[:, None] + modulation


def old_score(a, b):
    accumulated, _ = librosa.sequence.dtw(X=a, Y=b, metric="cosine")
    return float(1 / (1 + accumulated[-1, -1]))


class CompareMfccTests(unittest.TestCase):
    def test_same_sequence_scores_one(self):
        sequence = synthetic_vowel(4)
        self.assertAlmostEqual(compare_mfcc(sequence, sequence), 1.0, places=12)

    def test_same_vowel_different_duration_aligns(self):
        reference = synthetic_vowel(15, 90)
        indices = np.linspace(0, 89, 117)
        practice = np.vstack([np.interp(indices, np.arange(90), row) for row in reference])
        score = compare_mfcc(reference, practice)
        self.assertGreater(score, 0.95)
        self.assertLessEqual(score, 1.0)

    def test_pitch_like_spectral_change_scores_below_same_vowel(self):
        reference = synthetic_vowel(22, 90)
        pitch_perturbed = reference.copy()
        # Controlled coefficient perturbation stands in for a changed harmonic
        # spectrum; this is not a pitch-shifted audio recording.
        pitch_perturbed[1:5] += 0.30
        self.assertLess(compare_mfcc(reference, pitch_perturbed), 1.0)

    def test_different_vowel_like_template_scores_lower(self):
        reference = synthetic_vowel(8, 90)
        other = synthetic_vowel(19, 90)
        self.assertLess(compare_mfcc(reference, other), 0.75)

    def test_silence_like_padding_is_bounded(self):
        voiced = synthetic_vowel(31, 80)
        silence_frame = np.zeros((13, 12))
        silence_frame[0, :] = -60
        padded = np.concatenate((silence_frame, voiced, silence_frame), axis=1)
        score = compare_mfcc(voiced, padded)
        self.assertTrue(np.isfinite(score))
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_substantially_different_durations_are_supported(self):
        short = synthetic_vowel(40, 20)
        long = synthetic_vowel(41, 800)
        score = compare_mfcc(short, long)
        self.assertTrue(np.isfinite(score))
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_old_and_new_scores_show_path_length_effect(self):
        reference = synthetic_vowel(55, 240)
        practice = reference.copy()
        practice[2] += 0.015
        prior, corrected = old_score(reference, practice), compare_mfcc(reference, practice)
        self.assertLess(prior, corrected)
        self.assertGreater(corrected, 0.95)

    def test_mild_frame_difference_does_not_collapse_on_long_path(self):
        vector = np.arange(1, 14, dtype=float)
        reference = np.repeat(vector[:, None], 1000, axis=1)
        changed = vector.copy()
        changed[1] += 5.0
        practice = np.repeat(changed[:, None], 1000, axis=1)
        prior, corrected = old_score(reference, practice), compare_mfcc(reference, practice)
        self.assertLess(prior, 0.2)
        self.assertGreater(corrected, 0.99)

    def test_invalid_orientation_empty_and_nonfinite_values_fail(self):
        valid = synthetic_vowel(60, 10)
        cases = [
            (np.zeros((10, 20)), valid),
            (np.zeros((13, 0)), valid),
            (np.full((13, 10), np.nan), valid),
            (np.full((13, 10), np.inf), valid),
        ]
        for left, right in cases:
            with self.subTest(shape=left.shape):
                with self.assertRaises(ValueError):
                    compare_mfcc(left, right)


if __name__ == "__main__":
    unittest.main()
