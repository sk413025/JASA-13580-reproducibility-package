"""
Verify the shipped examples without running the model.

For each manifest entry:
  1. Load <id>_ldv.wav (mono input), <id>_mic_gt.wav (stereo ground truth),
     <id>_predicted.wav (model output).
  2. Compute SI-SDR (dB) and NMSE (absolute and relative-to-baseline).
  3. Print a per-utterance line and an aggregate row.

This lets a reviewer cross-check the metrics implementation independently of
the Keras forward pass: they read three wavs, plug into `metrics.stereo_metrics`,
and confirm the numbers match what we ship.

Usage:
    python verify_example.py
"""
import json
import os
from pathlib import Path

from audio_utils import load_audio_mono, load_audio_stereo
from metrics import stereo_metrics, aggregate

HERE = Path(__file__).resolve().parent
EX_DIR = HERE / "examples"


def main():
    with open(EX_DIR / "manifest.json") as f:
        manifest = json.load(f)
    print(f"[examples] {len(manifest['examples'])} entries from {EX_DIR}")

    per = []
    for ex in manifest["examples"]:
        eid = ex["id"]
        ldv = load_audio_mono(EX_DIR / f"{eid}_ldv.wav")
        mic = load_audio_stereo(EX_DIR / f"{eid}_mic_gt.wav")
        pred = load_audio_stereo(EX_DIR / f"{eid}_predicted.wav")

        m = stereo_metrics(pred[0], pred[1], mic[0], mic[1], ldv)
        m.update(id=eid, material=ex["material"], duration_s=ex["duration_s"])
        per.append(m)
        print(f"  {eid:18s} ({ex['material']:8s}) "
              f"SI-SDR_imp={m['si_sdr_improvement_db']:+6.2f} dB  "
              f"NMSE_norm={m['nmse_norm']:.4f}  "
              f"[absolute: SI-SDR={m['si_sdr_db_avg']:+.2f} dB  NMSE={m['nmse_avg']:.3f}]")

    agg = aggregate(per)
    print()
    print(f"=== Aggregate over {agg['num_samples']} examples ===")
    print(f"  PAPER CONVENTION:")
    print(f"    SI-SDR (improvement, dB) : {agg['si_sdr_improvement_db_mean']:+.3f} "
          f"± {agg['si_sdr_improvement_db_std']:.3f}")
    print(f"    NMSE   (normalized)       : {agg['nmse_norm_mean']:.4f} "
          f"± {agg['nmse_norm_std']:.4f}")
    print(f"  ABSOLUTE:")
    print(f"    SI-SDR (dB)               : {agg['si_sdr_db_avg_mean']:+.3f} "
          f"± {agg['si_sdr_db_avg_std']:.3f}")
    print(f"    NMSE                       : {agg['nmse_avg_mean']:.4f} "
          f"± {agg['nmse_avg_std']:.4f}")
    print()
    print("Note: 3 short clips (10 s each) are not statistically meaningful;")
    print("they exist to verify the metric pipeline, not to reproduce paper numbers.")
    print("Run `evaluate.py` on the full 21-utterance validation split for that.")


if __name__ == "__main__":
    main()
