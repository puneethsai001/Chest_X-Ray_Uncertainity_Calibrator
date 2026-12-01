"""Calibration tools: temperature scaling and metrics for the binary pneumonia task.

Conventions
- `logits`: array of shape (..., 2), columns = [normal, pneumonia].
- `p`: p(pneumonia), any shape. Softmax, temperature-scaled and MC dropout outputs are all
  turned into `p` before computing metrics, so every method is scored the same way.
- `y`: labels (0 = normal, 1 = pneumonia), same shape as `p`.
Inputs of any shape are flattened, so e.g. corrupted logits (types, severities, X-rays, 2)
can be passed directly together with labels of shape (types, severities, X-rays).

Run `python -m src.calibration` from the repo root to run the self-checks.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_expit
from sklearn.metrics import roc_auc_score

N_BINS = 15


def _flat(p, y):
    p, y = np.asarray(p, dtype=np.float64).ravel(), np.asarray(y).ravel()
    if p.shape != y.shape:
        raise ValueError(f"p has {p.size} values but y has {y.size}")
    return p, y


def logit_margin(logits):
    """z = logit(pneumonia) - logit(normal). In the binary case softmax(logits)[1] = sigmoid(z)."""
    logits = np.asarray(logits, dtype=np.float64)
    return logits[..., 1] - logits[..., 0]


def probs_from_logits(logits, T=1.0):
    """p(pneumonia) after temperature scaling: softmax(logits / T)[..., 1]. T=1 is plain softmax."""
    return expit(logit_margin(logits) / T)


# ---------------------------------------------------------------- temperature scaling

def _nll_from_margin(z, y):
    """Mean NLL computed from the margin (numerically stable, no log(0))."""
    return -np.mean(y * log_expit(z) + (1 - y) * log_expit(-z))


def fit_temperature(logits, y, bounds=(0.05, 20.0)):
    """One positive temperature T that minimizes NLL of softmax(logits / T) on (logits, y).

    Searches log T inside `bounds`, which keeps T positive. T > 1 softens overconfident
    predictions, T < 1 sharpens underconfident ones. The predicted class never changes.
    """
    z, y = _flat(logit_margin(logits), y)
    res = minimize_scalar(lambda log_t: _nll_from_margin(z / np.exp(log_t), y),
                          bounds=np.log(bounds), method="bounded", options={"xatol": 1e-6})
    T = float(np.exp(res.x))
    if np.isclose(T, bounds[0], rtol=1e-3) or np.isclose(T, bounds[1], rtol=1e-3):
        print(f"warning: fitted T = {T:.3f} is at the search bound {bounds}")
    return T


# ---------------------------------------------------------------- metrics

def confidence_and_correct(p, y):
    """Top-label confidence max(p, 1-p) and whether the 0.5-threshold prediction is right."""
    p, y = _flat(p, y)
    pred = (p >= 0.5).astype(int)
    return np.maximum(p, 1 - p), (pred == y).astype(float)


def reliability_bins(p, y, n_bins=N_BINS):
    """Per-bin stats for reliability diagrams and ECE.

    Equal-width bins on top-label confidence over [0, 1], each bin (lower, upper].
    In the binary case confidence is always >= 0.5, so only the upper half of the bins is used.
    Returns a dict of arrays (one entry per bin): lower, upper, count, confidence, accuracy.
    Empty bins have count 0 and NaN confidence/accuracy.
    """
    conf, correct = confidence_and_correct(p, y)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.bincount(idx, weights=conf, minlength=n_bins) / count
        mean_acc = np.bincount(idx, weights=correct, minlength=n_bins) / count
    return {"lower": edges[:-1], "upper": edges[1:], "count": count,
            "confidence": mean_conf, "accuracy": mean_acc}


def ece(p, y, n_bins=N_BINS):
    """Expected calibration error: sum over bins of (bin size / N) * |accuracy - confidence|."""
    bins = reliability_bins(p, y, n_bins)
    used = bins["count"] > 0
    gap = np.abs(bins["accuracy"][used] - bins["confidence"][used])
    return float(np.sum(bins["count"][used] * gap) / bins["count"].sum())


def brier(p, y):
    """Binary Brier score: mean (p(pneumonia) - y)^2. (The 2-class multi-class Brier is exactly 2x this.)"""
    p, y = _flat(p, y)
    return float(np.mean((p - y) ** 2))


def nll(p, y, eps=1e-12):
    """Mean negative log-likelihood of the true label. p is clipped to [eps, 1-eps]."""
    p, y = _flat(p, y)
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(p, y):
    """Accuracy with a 0.5 threshold on p(pneumonia)."""
    return float(confidence_and_correct(p, y)[1].mean())


def auc(p, y):
    """ROC AUC of p(pneumonia). NaN if only one class is present."""
    p, y = _flat(p, y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def all_metrics(p, y, n_bins=N_BINS):
    """All five metrics reported in the project."""
    return {"ece": ece(p, y, n_bins), "brier": brier(p, y), "nll": nll(p, y),
            "acc": accuracy(p, y), "auc": auc(p, y)}


# ---------------------------------------------------------------- self-checks

def _self_check():
    rng = np.random.default_rng(0)
    n = 200_000

    # perfectly calibrated data: y ~ Bernoulli(sigmoid(z))
    z = rng.normal(0, 3, n)
    y = (rng.random(n) < expit(z)).astype(int)
    calibrated = np.stack([np.zeros(n), z], axis=1)

    p = probs_from_logits(calibrated)
    assert ece(p, y) < 0.01, ece(p, y)
    print(f"calibrated data:        ECE = {ece(p, y):.4f}  (should be ~0)")

    # overconfident model: logits are 2x too large -> T should come out ~2
    T = fit_temperature(2 * calibrated, y)
    assert abs(T - 2) < 0.05, T
    print(f"logits scaled by 2:     fitted T = {T:.3f}  (should be ~2)")

    # underconfident model: logits are 0.5x -> T ~0.5
    T = fit_temperature(0.5 * calibrated, y)
    assert abs(T - 0.5) < 0.02, T
    print(f"logits scaled by 0.5:   fitted T = {T:.3f}  (should be ~0.5)")

    # temperature scaling lowers ECE but never changes predictions / ranking
    p_over = probs_from_logits(2 * calibrated)
    p_fixed = probs_from_logits(2 * calibrated, T=fit_temperature(2 * calibrated, y))
    assert ece(p_fixed, y) < ece(p_over, y)
    assert accuracy(p_fixed, y) == accuracy(p_over, y) and auc(p_fixed, y) == auc(p_over, y)
    print(f"overconfident ECE {ece(p_over, y):.4f} -> after TS {ece(p_fixed, y):.4f}; acc/AUC unchanged")

    # softmax over 2 logits equals sigmoid of the margin
    lg = rng.normal(0, 2, (1000, 2))
    soft = np.exp(lg) / np.exp(lg).sum(1, keepdims=True)
    assert np.allclose(probs_from_logits(lg), soft[:, 1])

    # NLL from probabilities matches the stable margin version; bins add up
    assert np.isclose(nll(p, y), _nll_from_margin(logit_margin(calibrated), y), atol=1e-6)
    assert reliability_bins(p, y)["count"].sum() == n

    # hand-made example: 4 predictions at confidence 0.9, 3 correct -> ECE = |0.75 - 0.9| = 0.15
    assert np.isclose(ece([0.9, 0.9, 0.9, 0.1], [1, 1, 0, 0]), 0.15)
    # multi-dim inputs are flattened (like corrupted arrays: types x severities x X-rays)
    assert np.isclose(ece(p.reshape(2, 4, -1), y.reshape(2, 4, -1)), ece(p, y))

    print("all checks passed")


if __name__ == "__main__":
    _self_check()
