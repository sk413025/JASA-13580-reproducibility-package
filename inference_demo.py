"""
Self-contained inference demo: mono LDV .wav -> stereo .wav.

Usage:
    python inference_demo.py --in input_ldv.wav --out output_stereo.wav

Loads `LDV_current.json` + `LDV_current.hdf5` (sibling files), computes the
log-power-spectrum via torch.stft (matching training), runs the Keras model
on per-frame inputs in chunks of 256, then re-synthesizes a stereo wav using
the LDV input's phase.
"""
import argparse
import os

import numpy as np
import soundfile as sf

from audio_utils import (
    SAMPLE_RATE,
    load_audio_mono,
    compute_lps_and_complex,
    lps_to_waveform,
    load_keras_model,
    predict_stereo_lps,
)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--in",  dest="inp",  required=True)
    p.add_argument("--out", dest="outp", required=True)
    p.add_argument("--json", default=os.path.join(here, "LDV_current.json"))
    p.add_argument("--hdf5", default=os.path.join(here, "LDV_current.hdf5"))
    args = p.parse_args()

    print(f"[load] {args.json}\n[load] {args.hdf5}")
    model = load_keras_model(args.json, args.hdf5)
    print(f"[model] params={model.count_params():,}")

    print(f"[input] {args.inp}")
    wav = load_audio_mono(args.inp)
    n = len(wav)

    lps, S = compute_lps_and_complex(wav)
    print(f"[stft] LPS (F,T)={lps.shape}")

    pred = predict_stereo_lps(model, lps)            # [F,T,2]
    left  = lps_to_waveform(pred[..., 0], S, n)
    right = lps_to_waveform(pred[..., 1], S, n)
    stereo = np.stack([left, right], axis=1)

    sf.write(args.outp, stereo, SAMPLE_RATE)
    print(f"[done] wrote {args.outp}  "
          f"({stereo.shape[0]} samples, {n / SAMPLE_RATE:.2f} s)")


if __name__ == "__main__":
    main()
