"""
Stereo audio metrics — numpy port of GatedCNN/utils/metrics.py.

Provides absolute SI-SDR (dB), absolute NMSE, and the relative-to-baseline
versions used in the JASA reply letter. Definitions match the original
PyTorch implementation:

    SI-SDR (dB) = 10 * log10( ||s_target||^2 / ||e_noise||^2 )
        where  s_target = (<est, ref> / ||ref||^2) * ref
               e_noise  = est - s_target
        (signals are zero-meaned before scoring)

    NMSE = ||est - ref||^2 / ||ref||^2

The "baseline" used for relative scoring is the mono LDV input duplicated to
both channels (no model, no spatialization).
"""
from __future__ import annotations
import numpy as np

EPS = 1e-8


def _zero_mean(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x - x.mean(axis=axis, keepdims=True)


def si_sdr_linear(estimate: np.ndarray, reference: np.ndarray,
                  eps: float = EPS) -> np.ndarray:
    """Linear-scale SI-SDR ratio = ||s_target||^2 / ||e_noise||^2."""
    assert estimate.shape == reference.shape, (estimate.shape, reference.shape)
    e = _zero_mean(estimate)
    r = _zero_mean(reference)
    dot = (e * r).sum(axis=-1, keepdims=True)
    ref_energy = (r * r).sum(axis=-1, keepdims=True) + eps
    s_target = (dot / ref_energy) * r
    e_noise = e - s_target
    num = (s_target * s_target).sum(axis=-1) + eps
    den = (e_noise * e_noise).sum(axis=-1) + eps
    return num / den


def si_sdr_db(estimate: np.ndarray, reference: np.ndarray,
              eps: float = EPS) -> np.ndarray:
    """SI-SDR in decibels."""
    return 10.0 * np.log10(si_sdr_linear(estimate, reference, eps))


def nmse(estimate: np.ndarray, reference: np.ndarray,
         eps: float = EPS) -> np.ndarray:
    """Normalized MSE = ||est - ref||^2 / ||ref||^2."""
    assert estimate.shape == reference.shape, (estimate.shape, reference.shape)
    diff = estimate - reference
    num = (diff * diff).sum(axis=-1)
    den = (reference * reference).sum(axis=-1) + eps
    return num / den


def stereo_metrics(est_l: np.ndarray, est_r: np.ndarray,
                   ref_l: np.ndarray, ref_r: np.ndarray,
                   ldv: np.ndarray, eps: float = EPS) -> dict:
    """Per-utterance metrics. The headline keys match the paper convention:

        si_sdr_improvement_db = (model SI-SDR dB) − (LDV-baseline SI-SDR dB),
                                averaged over L/R channels (this is what
                                appears as "SI-SDR" in JASA-S-26-00031).
        nmse_norm             = (model NMSE)/(LDV-baseline NMSE), averaged
                                over L/R channels (this is "NMSE" in the
                                paper Tables).
    """
    # Ensure 1-D per channel
    est_l, est_r = est_l.squeeze(), est_r.squeeze()
    ref_l, ref_r = ref_l.squeeze(), ref_r.squeeze()
    ldv = ldv.squeeze()
    n = min(len(est_l), len(ref_l), len(ldv))
    est_l, est_r = est_l[:n], est_r[:n]
    ref_l, ref_r = ref_l[:n], ref_r[:n]
    ldv = ldv[:n]

    # Absolute (model)
    sisdr_l = si_sdr_db(est_l, ref_l, eps)
    sisdr_r = si_sdr_db(est_r, ref_r, eps)
    nmse_l  = nmse(est_l, ref_l, eps)
    nmse_r  = nmse(est_r, ref_r, eps)

    # Absolute (LDV baseline = mono LDV vs each MIC channel)
    sisdr_base_l = si_sdr_db(ldv, ref_l, eps)
    sisdr_base_r = si_sdr_db(ldv, ref_r, eps)
    nmse_base_l  = nmse(ldv, ref_l, eps)
    nmse_base_r  = nmse(ldv, ref_r, eps)

    sisdr_imp_l = sisdr_l - sisdr_base_l
    sisdr_imp_r = sisdr_r - sisdr_base_r
    nmse_norm_l = nmse_l / (nmse_base_l + eps)
    nmse_norm_r = nmse_r / (nmse_base_r + eps)

    return {
        # === Paper convention (use these to compare with JASA-S-26-00031) ===
        "si_sdr_improvement_db": float((sisdr_imp_l + sisdr_imp_r) / 2),
        "nmse_norm":             float((nmse_norm_l + nmse_norm_r) / 2),
        # === Absolute (model only) ===
        "si_sdr_db_left":  float(sisdr_l),
        "si_sdr_db_right": float(sisdr_r),
        "si_sdr_db_avg":   float((sisdr_l + sisdr_r) / 2),
        "nmse_left":       float(nmse_l),
        "nmse_right":      float(nmse_r),
        "nmse_avg":        float((nmse_l + nmse_r) / 2),
        # === Baseline reference values (for transparency) ===
        "si_sdr_db_baseline_left":  float(sisdr_base_l),
        "si_sdr_db_baseline_right": float(sisdr_base_r),
        "nmse_baseline_left":       float(nmse_base_l),
        "nmse_baseline_right":      float(nmse_base_r),
    }


def aggregate(per_utt: list[dict]) -> dict:
    """Aggregate a list of per-utterance metric dicts to mean/std summaries."""
    keys = ["si_sdr_improvement_db", "nmse_norm",
            "si_sdr_db_avg", "nmse_avg"]
    out = {"num_samples": len(per_utt)}
    for k in keys:
        v = np.array([d[k] for d in per_utt], dtype=np.float64)
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_std"]  = float(v.std())
    return out


if __name__ == "__main__":
    # Sanity: identical signals -> NMSE=0, SI-SDR=+inf in linear (-> very high dB)
    r = np.random.randn(16000).astype(np.float32)
    print("identical -> nmse:", nmse(r, r), "  si_sdr_db:", si_sdr_db(r, r))
    n = r + 0.1 * np.random.randn(16000).astype(np.float32)
    print("noisy    -> nmse:", nmse(n, r), "  si_sdr_db:", si_sdr_db(n, r))
