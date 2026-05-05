"""
Shared audio + model helpers for the GatedCNN Route A package.

Uses torch.stft (matching the original PyTorch training pipeline) for the
forward STFT, so the LPS features fed to the Keras model are byte-for-byte
identical to those used at training time. iSTFT is also done with torch
for inverse-consistency.

Public API:
    SAMPLE_RATE, N_FFT, HOP_LENGTH, WIN_LENGTH, FREQ_BINS, EPS
    load_audio_mono(path) -> np.ndarray [N]
    load_audio_stereo(path) -> np.ndarray [2, N]
    compute_lps_and_complex(wav) -> (lps[F,T], complex_stft[F,T])
    lps_to_waveform(lps[F,T], ref_complex[F,T], n_samples) -> np.ndarray [N]
    load_keras_model(json_path, hdf5_path) -> keras.Model
    predict_stereo_lps(model, lps[F,T], chunk=256) -> np.ndarray [F, T, 2]
"""
from __future__ import annotations
import os
import shutil
import tempfile

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample

import keras

SAMPLE_RATE = 16000
N_FFT       = 1600          # JASA original
HOP_LENGTH  = 400           # 0.025 s @ 16 kHz
WIN_LENGTH  = 1600          # 0.10 s  @ 16 kHz
EPS         = 1e-8
FREQ_BINS   = N_FFT // 2 + 1   # 801

_HANN = torch.hann_window(WIN_LENGTH)


def _resample_if_needed(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return x.astype(np.float32, copy=False)
    n = int(round(len(x) * SAMPLE_RATE / sr))
    return resample(x, n).astype(np.float32)


def load_audio_mono(path: str) -> np.ndarray:
    data, sr = sf.read(path)
    data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return _resample_if_needed(data, sr)


def load_audio_stereo(path: str) -> np.ndarray:
    """Always returns shape [2, N], duplicating mono if needed."""
    data, sr = sf.read(path)
    data = data.astype(np.float32)
    if data.ndim == 1:
        data = np.stack([data, data], axis=0)
    else:
        data = data.T  # [N, 2] -> [2, N]
    if sr != SAMPLE_RATE:
        data = np.stack([_resample_if_needed(data[0], sr),
                         _resample_if_needed(data[1], sr)], axis=0)
    return data


def compute_lps_and_complex(wav: np.ndarray):
    """Forward STFT via torch.stft (matches training).

    Returns (lps [F,T] float32, complex_stft [F,T] complex64).
    """
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32))
    S = torch.stft(x, n_fft=N_FFT, hop_length=HOP_LENGTH,
                   win_length=WIN_LENGTH, window=_HANN,
                   return_complex=True)
    mag2 = (S.abs() ** 2)
    lps = torch.log(mag2 + EPS)
    return lps.numpy().astype(np.float32), S.numpy()


def lps_to_waveform(pred_lps: np.ndarray, ref_complex: np.ndarray,
                    n_samples: int) -> np.ndarray:
    """Combine predicted LPS magnitude with reference phase, then iSTFT."""
    mag = np.sqrt(np.maximum(np.exp(pred_lps) - EPS, 0.0)).astype(np.float32)
    phase = np.angle(ref_complex)
    S = mag * np.exp(1j * phase)
    S_t = torch.from_numpy(S.astype(np.complex64))
    x = torch.istft(S_t, n_fft=N_FFT, hop_length=HOP_LENGTH,
                    win_length=WIN_LENGTH, window=_HANN,
                    length=n_samples)
    return x.numpy().astype(np.float32)


def load_keras_model(json_path: str, hdf5_path: str) -> keras.Model:
    """Load architecture + weights. Works around Keras 3's `.weights.h5` rule."""
    with open(json_path) as f:
        model = keras.models.model_from_json(f.read())
    tmp = tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False).name
    shutil.copyfile(hdf5_path, tmp)
    try:
        model.load_weights(tmp)
    finally:
        os.remove(tmp)
    return model


def predict_stereo_lps(model: keras.Model, lps: np.ndarray,
                       chunk: int = 256) -> np.ndarray:
    """LPS [F,T] -> predicted stereo LPS [F, T, 2] (channel 0=L, 1=R)."""
    x = lps.T[..., None].astype(np.float32)         # [T, F, 1]
    outs = []
    for i in range(0, x.shape[0], chunk):
        outs.append(model(x[i:i + chunk], training=False).numpy())
    y = np.concatenate(outs, axis=0)                # [T, F, 2]
    return np.transpose(y, (1, 0, 2))               # [F, T, 2]
