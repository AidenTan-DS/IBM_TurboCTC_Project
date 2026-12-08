"""plot_confidence.py -- acoustic confidence against error rate.

run_baseline.py already stores, for every utterance, the model's mean
confidence ("conf": the average top softmax probability over frames
that are not blank) and its word errors. This script reads those files;
it does not run the model.

Questions it answers:
    1. Does the model become less confident as the noise gets louder?
    2. When it is less confident, does it make more errors? If yes,
       confidence could decide when to trust the model and when to
       bring in a language model or another system.

Input:
    - results/baseline/<condition>.csv   one row per utterance

Output (in results/baseline_plots/):
    - confidence_vs_wer.png   two panels, described in main()
    - confidence_summary.csv  one row per condition: WER, mean and
                              median confidence, Spearman correlation
                              between confidence and utterance WER

Usage (from the project root):
    uv run python scripts/plot_confidence.py
"""
import re
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow use())

# ---- Settings ----
RESULTS = Path("results/baseline")
OUT_DIR = Path("results/baseline_plots")
N_BINS = 10

X_LABELS = ["clean", "10 dB", "5 dB", "0 dB", "-5 dB"]
X_SNRS = [None, 10.0, 5.0, 0.0, -5.0]

# Same names, colours and draw order as plot_noise_curves.py.
KIND_NAMES = {
    "babble": "babble, multilingual",
    "babble_en": "babble, English",
    "white": "white noise",
    "noise": "MUSAN noise",
    "music": "MUSAN music",
}
COLORS = {
    "babble": "#257de0",
    "babble_en": "#f47230",
    "white": "#00b894",
    "noise": "#f2a600",
    "music": "#ee7fac",
}
KIND_ORDER = ["music", "noise", "white", "babble_en", "babble"]

# SNR lines, quiet to loud: grey for clean, then gold, orange, magenta
# and dark purple, so hue and lightness both change with the noise
# level. Each line also has its own marker shape.
SNR_COLORS = ["#8c8c8c", "#e0a800", "#ef6c2f", "#c2185b", "#4a148c"]
SNR_MARKERS = ["o", "s", "^", "D", "v"]

TEXT = "#191919"
MUTED = "#666666"
GRID = "#d6d6d6"


def parse_condition(cond):
    """Split a condition name into (kind, snr_db); clean -> (None, None)."""
    if cond == "clean":
        return None, None
    m = re.fullmatch(r"(.+)_(-?\d+(?:\.\d+)?)dB", cond)
    if m is None:
        return None, None
    return m.group(1), float(m.group(2))


def load_utterances():
    """All per-utterance rows, with kind, snr and utterance WER added."""
    frames = []
    for path in sorted(RESULTS.glob("*.csv")):
        cond = path.stem
        if cond == "summary":
            continue
        kind, snr_db = parse_condition(cond)
        if cond != "clean" and kind is None:
            continue
        df = pd.read_csv(path, usecols=["segment_id", "n_ref", "sub",
                                        "del", "ins", "conf"])
        df["condition"] = cond
        df["kind"] = kind
        df["snr_db"] = snr_db
        frames.append(df)
    if not frames:
        raise SystemExit(f"no condition files in {RESULTS}")
    utts = pd.concat(frames, ignore_index=True)
    utts = utts[utts["n_ref"] > 0].dropna(subset=["conf"])
    errors = utts["sub"] + utts["del"] + utts["ins"]
    utts["errors"] = errors
    utts["utt_wer"] = 100 * errors / utts["n_ref"]
    return utts


def spearman(a, b):
    """Spearman rank correlation (Pearson on ranks; no scipy needed)."""
    return a.rank().corr(b.rank())


def summarize(utts):
    """One row per condition: corpus WER, confidence, Spearman rho."""
    rows = []
    for cond, g in utts.groupby("condition", sort=False):
        rows.append({
            "condition": cond,
            "n_utts": len(g),
            "wer": round(100 * g["errors"].sum() / g["n_ref"].sum(), 4),
            "mean_conf": round(g["conf"].mean(), 4),
            "median_conf": round(g["conf"].median(), 4),
            "spearman_conf_vs_wer": round(
                spearman(g["conf"], g["utt_wer"]), 4),
        })
    return pd.DataFrame(rows)


def x_index(snr_db):
    """Position on the categorical SNR axis, or None."""
    if snr_db is None or pd.isna(snr_db):
        return 0
    return X_SNRS.index(snr_db) if snr_db in X_SNRS else None


def style_axes(ax, title, xlabel, ylabel):
    """Shared axis styling: recessive grid, no top/right spines."""
    ax.set_title(title, fontsize=11, color=TEXT, pad=10, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED, length=0)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def draw_conf_by_snr(ax, summary):
    """Left panel: mean confidence per noise type, clean to -5 dB."""
    clean = summary.loc[summary["condition"] == "clean", "mean_conf"]
    clean_conf = float(clean.iloc[0]) if len(clean) else None
    for i, kind in enumerate(KIND_ORDER):
        points = [(0, clean_conf)] if clean_conf is not None else []
        for _, row in summary.iterrows():
            k, snr_db = parse_condition(row["condition"])
            x = x_index(snr_db)
            if k == kind and x is not None:
                points.append((x, row["mean_conf"]))
        if len(points) < 2:
            continue
        points.sort()
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=COLORS[kind], linewidth=3.2 - 0.3 * i,
                marker="o", markersize=6, markeredgecolor="white",
                markeredgewidth=1.2, label=KIND_NAMES[kind])
        ax.annotate(KIND_NAMES[kind], xy=(xs[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color=COLORS[kind])
    ax.set_xticks(range(len(X_LABELS)))
    ax.set_xticklabels(X_LABELS)
    ax.set_xlim(-0.3, len(X_LABELS) + 0.9)
    style_axes(ax, "1. Confidence drops as noise gets louder?",
               "signal-to-noise ratio", "mean confidence (0 to 1)")


def draw_wer_by_conf(ax, utts):
    """Right panel: utterance WER in confidence bins, one line per SNR.

    Bins are confidence deciles over all utterances, so every bin holds
    about the same number of clips. Each point is the corpus WER of the
    clips in that bin.
    """
    utts = utts.copy()
    utts["bin"] = pd.qcut(utts["conf"], N_BINS, duplicates="drop")
    for x, label in enumerate(X_LABELS):
        snr = X_SNRS[x]
        if snr is None:
            part = utts[utts["condition"] == "clean"]
        else:
            part = utts[utts["snr_db"] == snr]
        if part.empty:
            continue
        grouped = part.groupby("bin", observed=True)
        mid = grouped["conf"].mean()
        wer = 100 * grouped["errors"].sum() / grouped["n_ref"].sum()
        keep = grouped.size() >= 20      # skip bins with very few clips
        ax.plot(mid[keep], wer[keep], color=SNR_COLORS[x], linewidth=2,
                marker=SNR_MARKERS[x], markersize=6, markeredgecolor="white",
                markeredgewidth=1, label=label)
    ax.legend(title="noise level", fontsize=8, title_fontsize=8,
              frameon=False, loc="upper right")
    style_axes(ax, "2. When the model is less sure, is it more often wrong?",
               "utterance confidence (decile bins)", "WER (%) in bin")


def main():
    utts = load_utterances()
    summary = summarize(utts)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "confidence_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    draw_conf_by_snr(axes[0], summary)
    draw_wer_by_conf(axes[1], utts)
    rho = spearman(utts["conf"], utts["utt_wer"])
    fig.suptitle("Acoustic confidence against error rate",
                 fontsize=13, color=TEXT, x=0.075, ha="left", y=0.99)
    fig.text(0.075, 0.935,
             "TurboCTC 5.0, greedy, GigaSpeech 500 clips per condition. "
             "Confidence = mean top probability over non-blank frames. "
             f"Spearman rho (confidence vs clip WER, all clips) = {rho:.2f}",
             fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(OUT_DIR / "confidence_vs_wer.png", dpi=200,
                bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_DIR / 'confidence_vs_wer.png'}")
    print(f"wrote {OUT_DIR / 'confidence_summary.csv'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
