"""plot_noise_curves.py -- WER against SNR, this repo vs published models.

Input:
    - results/baseline/summary.csv   one row per condition (run_baseline.py)
    - configs/published_noise.csv    NVIDIA arXiv:2509.14128 Table 6

Output (in results/baseline_plots/):
    - noise_curves.png   two panels: absolute WER, and WER relative to clean
    - noise_curves.csv   the plotted points, long format

Panels:
    Left   absolute WER (%). The two test sets differ, so the vertical
           offset between this repo and the published models is mostly
           corpus difficulty, not robustness. Read shapes, not gaps.
    Right  WER divided by each series' own clean WER. This removes the
           corpus difference and is the only fair cross-model reading.

Only conditions present in summary.csv are drawn, so the figure fills in
by itself once the 0 dB and -5 dB runs exist.

Usage (from the project root):
    .venv/bin/python scripts/plot_noise_curves.py
"""
import re
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow use())

# ---- Settings ----
SUMMARY = Path("results/baseline/summary.csv")
PUBLISHED = Path("configs/published_noise.csv")
OUT_DIR = Path("results/baseline_plots")

# X positions, left to right: quiet to loud. Published SNR 100 dB is
# flat against 50 dB, so it shares the "clean" slot.
X_LABELS = ["clean\n(100 dB)", "50 dB", "25 dB", "10 dB", "5 dB",
            "0 dB", "-5 dB"]
X_SNRS = [None, 50.0, 25.0, 10.0, 5.0, 0.0, -5.0]

# Pretty names for the noise kinds used by make_noisy.py.
KIND_NAMES = {
    "babble": "babble, multilingual",
    "babble_en": "babble, English",
    "white": "white noise",
    "noise": "MUSAN noise",
    "music": "MUSAN music",
}

# Validated categorical palette, strongest hues on the headline series.
# Checked with the data-viz validator (light surface, adjacent pairs):
# worst CVD dE 11.8, worst normal-vision dE 20.5. Four slots fall below
# 3:1 contrast, so every series also carries a direct label, a distinct
# marker and a table view.
COLORS = {
    "babble": "#257de0",
    "babble_en": "#f47230",
    "white": "#00b894",
    "noise": "#f2a600",
    "music": "#ee7fac",
    "Parakeet-TDT-0.6B-v3": "#008a17",
    "Canary-1B-v2": "#6a4ce2",
}

# Draw order: headline conditions last so they sit on top.
KIND_ORDER = ["music", "noise", "white", "babble_en", "babble"]

TEXT = "#191919"
MUTED = "#666666"
GRID = "#d6d6d6"


def parse_condition(cond):
    """Split a condition name into (kind, snr_db).

    "clean" -> (None, None); "babble_-5dB" -> ("babble", -5.0).
    Returns (None, None) for anything that does not match.
    """
    if cond == "clean":
        return None, None
    m = re.fullmatch(r"(.+)_(-?\d+(?:\.\d+)?)dB", cond)
    if m is None:
        return None, None
    return m.group(1), float(m.group(2))


def x_index(snr_db):
    """Position on the categorical x axis for an SNR, or None."""
    if snr_db is None:
        return 0
    if snr_db >= 100:
        return 0
    return X_SNRS.index(snr_db) if snr_db in X_SNRS else None


def load_repo_series():
    """Series for this repo: {kind: [(x, wer), ...]}, plus the clean WER."""
    summary = pd.read_csv(SUMMARY)
    wer_by_cond = dict(zip(summary["condition"], summary["wer"]))
    clean = wer_by_cond.get("clean")
    if clean is None:
        raise SystemExit(f"{SUMMARY}: no 'clean' row")

    series = {}
    for cond, wer in wer_by_cond.items():
        kind, snr_db = parse_condition(cond)
        if kind is None:
            continue
        x = x_index(snr_db)
        if x is None:
            continue
        series.setdefault(kind, []).append((0, clean))
        series[kind].append((x, wer))

    for kind in series:
        series[kind] = sorted(set(series[kind]))
    return series, clean


def load_published_series():
    """Series for the published models: {model: [(x, wer), ...]}."""
    published = pd.read_csv(PUBLISHED)
    series = {}
    for model, group in published.groupby("model", sort=False):
        points = []
        for snr_db, wer in zip(group["snr_db"], group["wer"]):
            x = x_index(float(snr_db))
            if x is not None:
                points.append((x, float(wer)))
        series[str(model)] = sorted(set(points))
    return series


def place_labels(ax, labels, gap):
    """Draw end-of-line labels, nudged apart so they do not overlap.

    labels is [(x, y, text, color)]; gap is the minimum vertical
    spacing in data units.
    """
    placed = []
    for x, y, text, color in sorted(labels, key=lambda t: t[1]):
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8,
            color=color,
        )


def style_axes(ax, title, ylabel):
    """Shared axis styling: recessive grid, no top/right spines."""
    ax.set_title(title, fontsize=11, color=TEXT, pad=10, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_xlabel("signal-to-noise ratio", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(X_LABELS)))
    ax.set_xticklabels(X_LABELS, fontsize=8, color=MUTED)
    ax.tick_params(axis="y", labelsize=8, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def draw(ax, repo, published, clean_wer, relative, label_lines):
    """Draw one panel. relative=True divides each series by its clean WER.

    label_lines draws a name at the end of each line. The relative panel
    leaves them off: its five repo series sit inside a narrow band, so
    labels there would be nudged clear of the lines they name.
    """
    labels = []

    # Widths step down along the draw order so that series which land on
    # the same values stay visible: MUSAN music and MUSAN noise coincide
    # almost exactly, and an equal-width line on top would hide the one
    # underneath entirely.
    for i, kind in enumerate(KIND_ORDER):
        if kind not in repo:
            continue
        points = repo[kind]
        xs = [p[0] for p in points]
        ys = [p[1] / clean_wer if relative else p[1] for p in points]
        color = COLORS[kind]
        ax.plot(xs, ys, color=color, linewidth=3.2 - 0.3 * i, marker="o",
                markersize=6, markeredgecolor="white",
                markeredgewidth=1.2,
                label=f"TurboCTC 5.0 -- {KIND_NAMES[kind]}")
        labels.append((xs[-1], ys[-1], KIND_NAMES[kind], color))

    for model, points in published.items():
        xs = [p[0] for p in points]
        base = points[0][1]
        ys = [p[1] / base if relative else p[1] for p in points]
        color = COLORS[model]
        ax.plot(xs, ys, color=color, linewidth=2, marker="s",
                markersize=6, linestyle="--", markeredgecolor="white",
                markeredgewidth=1.2, label=model)
        labels.append((xs[-1], ys[-1], model, color))

    if relative:
        ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=":")
        style_axes(ax, "Relative to each model's own clean WER",
                   "WER / clean WER")
    else:
        style_axes(ax, "Absolute WER", "WER (%)")

    if label_lines:
        low, high = ax.get_ylim()
        place_labels(ax, labels, gap=(high - low) * 0.045)


def main():
    repo, clean_wer = load_repo_series()
    published = load_published_series()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    draw(axes[0], repo, published, clean_wer, relative=False,
         label_lines=True)
    draw(axes[1], repo, published, clean_wer, relative=True,
         label_lines=False)
    axes[0].set_xlim(-0.3, len(X_LABELS) + 1.6)
    axes[1].set_xlim(-0.3, len(X_LABELS) - 0.6)

    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False,
               fontsize=8, labelcolor=TEXT, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Noise robustness: WER against SNR",
        fontsize=13, color=TEXT, x=0.075, ha="left", y=0.99,
    )
    fig.text(
        0.075, 0.935,
        "TurboCTC 5.0 on GigaSpeech (500 utts, this repo); "
        "Parakeet and Canary on LibriSpeech-clean (arXiv:2509.14128 "
        "Table 6). Different test sets -- compare shapes, not heights.",
        fontsize=8.5, color=MUTED, ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    fig.savefig(OUT_DIR / "noise_curves.png", dpi=200,
                bbox_inches="tight", facecolor="white")

    rows = []
    for kind, points in repo.items():
        for x, wer in points:
            rows.append({"series": f"TurboCTC 5.0 -- {KIND_NAMES[kind]}",
                         "snr": X_LABELS[x].replace("\n", " "),
                         "wer": round(wer, 4),
                         "relative": round(wer / clean_wer, 4)})
    for model, points in published.items():
        base = points[0][1]
        for x, wer in points:
            rows.append({"series": model,
                         "snr": X_LABELS[x].replace("\n", " "),
                         "wer": round(wer, 4),
                         "relative": round(wer / base, 4)})
    pd.DataFrame(rows).to_csv(OUT_DIR / "noise_curves.csv", index=False)

    measured = {x for points in repo.values() for x, _ in points}
    missing = [X_LABELS[i].replace("\n", " ")
               for i in (5, 6) if i not in measured]
    print(f"wrote {OUT_DIR / 'noise_curves.png'}")
    print(f"wrote {OUT_DIR / 'noise_curves.csv'}")
    if missing:
        print(f"note: no TurboCTC results yet for {', '.join(missing)}")


if __name__ == "__main__":
    main()
