"""Waveform -> features.

log-mel (phase 1) for the figure, and LFCC / MFCC (phase 2) for the model.
CQCC comes later.
"""

import numpy as np


def ms_to_samples(milliseconds, sample_rate):
    """Milliseconds to a whole number of samples.

    Window and hop are stored in config.yaml as milliseconds because that is
    the quantity that actually means something - the vocal tract can't reshape
    itself much faster than 25 ms, so the signal is roughly steady inside one
    window. "400 samples" only says the same thing while the audio is 16 kHz.
    """
    return int(round(milliseconds / 1000.0 * sample_rate))


def logmel(wav, config):
    """Log-mel spectrogram, shape (n_mels, n_frames), float32.

    With the defaults (4 s at 16 kHz, 10 ms hop, 80 mels) that is (80, 401):
    64000 / 160 = 400 frames, plus one because librosa pads the edges.
    """
    # librosa pulls in numba and is slow to import, so keep it out of the
    # module level - protocol.py and the tests don't need it.
    import librosa

    sample_rate = config["audio"]["sample_rate"]
    settings = config["features"]["logmel"]

    power = librosa.feature.melspectrogram(
        y=np.asarray(wav, dtype=np.float32),
        sr=sample_rate,
        n_fft=settings["n_fft"],
        win_length=ms_to_samples(settings["win_length_ms"], sample_rate),
        hop_length=ms_to_samples(settings["hop_length_ms"], sample_rate),
        n_mels=settings["n_mels"],
        fmin=settings["f_min"],
        fmax=settings["f_max"],
        power=2.0,
    )

    # Plain log, not librosa.power_to_db. power_to_db clips relative to the
    # loudest point of each clip, which makes the result depend on that one
    # recording. A plain log with the offset from config.yaml keeps every clip
    # on the same scale.
    return np.log(power + settings["log_offset"]).astype(np.float32)


def expected_n_frames(n_samples, config, front_end="logmel"):
    """How many frames a front-end will return. Used by the tests."""
    hop = ms_to_samples(
        config["features"][front_end]["hop_length_ms"],
        config["audio"]["sample_rate"],
    )
    return 1 + n_samples // hop


# ---------------------------------------------------------------------------
# LFCC and MFCC
#
# Same recipe for both: frame -> power spectrum -> filterbank -> log -> DCT,
# then deltas. The only difference is where the filters sit. LFCC spaces them
# evenly in Hz, so high frequencies keep as much detail as low ones; MFCC
# squeezes the highs the way human hearing does. Vocoder artefacts tend to sit
# in the highs, which is why LFCC is usually the stronger of the two here.
#
# Written in torch so a whole batch of clips goes through at once - caching
# 121,461 clips one at a time in librosa would take far longer on a CPU.
# ---------------------------------------------------------------------------

def linear_filterbank(n_filters, n_fft, sample_rate, f_min, f_max):
    """Triangular filters evenly spaced in Hz. Shape (n_filters, n_fft//2 + 1)."""
    fft_freqs = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    edges = np.linspace(f_min, f_max, n_filters + 2)
    bank = np.zeros((n_filters, len(fft_freqs)), dtype=np.float32)
    for i in range(n_filters):
        left, centre, right = edges[i], edges[i + 1], edges[i + 2]
        rising = (fft_freqs - left) / (centre - left)
        falling = (right - fft_freqs) / (right - centre)
        bank[i] = np.maximum(0, np.minimum(rising, falling))
    return bank


def _filterbank(front_end, settings, sample_rate):
    if front_end == "lfcc":
        return linear_filterbank(settings["n_filters"], settings["n_fft"], sample_rate,
                                 settings["f_min"], settings["f_max"])
    if front_end == "mfcc":
        import librosa
        return librosa.filters.mel(sr=sample_rate, n_fft=settings["n_fft"],
                                   n_mels=settings["n_filters"], fmin=settings["f_min"],
                                   fmax=settings["f_max"]).astype(np.float32)
    raise ValueError(f"unknown front_end {front_end!r}; expected 'lfcc' or 'mfcc'")


def _dct_matrix(n_filters, n_coeffs):
    """Orthonormal DCT-II as a matrix, keeping the first n_coeffs rows."""
    from scipy.fft import dct
    return dct(np.eye(n_filters), type=2, norm="ortho", axis=0)[:n_coeffs].astype(np.float32)


def deltas(feats, width=2):
    """Regression deltas along the last (time) axis, edges padded by repetition."""
    import torch
    padded = torch.nn.functional.pad(feats, (width, width), mode="replicate")
    n_frames = feats.shape[-1]
    num = sum(n * (padded[..., width + n:width + n + n_frames]
                   - padded[..., width - n:width - n + n_frames])
              for n in range(1, width + 1))
    return num / (2 * sum(n * n for n in range(1, width + 1)))


class Cepstral:
    """Batch LFCC / MFCC extractor. Call it on a (batch, samples) float tensor.

    Returns (batch, n_coeffs * 3, n_frames) with deltas on, which is (60, 401)
    per clip at the defaults.
    """

    def __init__(self, config, front_end):
        import torch
        self.settings = config["features"][front_end]
        sample_rate = config["audio"]["sample_rate"]
        s = self.settings
        self.n_fft = s["n_fft"]
        self.win = ms_to_samples(s["win_length_ms"], sample_rate)
        self.hop = ms_to_samples(s["hop_length_ms"], sample_rate)
        self.window = torch.hann_window(self.win)
        self.bank = torch.from_numpy(_filterbank(front_end, s, sample_rate))
        self.dct = torch.from_numpy(_dct_matrix(s["n_filters"], s["n_coeffs"]))

    def __call__(self, wavs):
        import torch
        spec = torch.stft(wavs, n_fft=self.n_fft, hop_length=self.hop, win_length=self.win,
                          window=self.window, center=True, return_complex=True)
        power = spec.abs() ** 2                                    # (B, freq, T)
        log_energy = torch.log(self.bank @ power + self.settings["log_offset"])
        coeffs = self.dct @ log_energy                             # (B, n_coeffs, T)
        if not self.settings["deltas"]:
            return coeffs
        d1 = deltas(coeffs)
        return torch.cat([coeffs, d1, deltas(d1)], dim=1)
