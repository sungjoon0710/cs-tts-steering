"""Praat-style views (waveform, spectrogram + pitch, word tier): original clip vs re-cut clips.

Spectrogram and pitch use Praat's own algorithms through Parselmouth (Jadoul et al. 2018).
For each --folders entry, one row per clip, stacked on a shared time axis:
  original: old clip with <--pre run>/<folder>/pre.TextGrid
  each --post LABEL=RUN: <RUN>/<folder>/*_aligned.wav with its post.TextGrid
Rows are placed on the conversation timeline using the conversation run's alignments.csv
(--timeline RUN; old_start/new_start), so shifted boundaries are visible. Other runs are placed so that
their copy of the old clip lines up (offset new_start - old_start from the old clip start). For a run on
the reassembled conversation (realign.py --mode timeline) audio outside the old clip is then shifted
against the conversation wav by the repeats it does not contain (~0.44 s per join). Writes <out>/<folder>.png.
"""
import csv
import textwrap
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import parselmouth

PITCH = (50, 400)       # Hz, Praat's default pitch display range
SPEC_MAX = 5000         # Hz, Praat's default spectrogram view range
DYN_RANGE = 50          # dB, Praat's default dynamic range


def read_textgrid(path):
    txt = Path(path).read_text()
    return [(float(a), float(b), t) for a, b, t in
            re.findall(r'xmin = ([\d.e-]+)\s+xmax = ([\d.e-]+)\s+text = "(.*)"', txt)]


def panel(fig, spec, wav, tg, title, t0, xlim, xlabel="time in conversation (s)"):
    snd = parselmouth.Sound(str(wav)).convert_to_mono()
    gs = spec.subgridspec(3, 1, height_ratios=[1.2, 1.6, 0.7], hspace=0.05)
    ax_w, ax_s, ax_t = (fig.add_subplot(g) for g in gs)
    t = snd.xs() + t0
    ax_w.plot(t, snd.values[0], color="black", lw=0.4)
    ax_w.set_title(title, fontsize=10, loc="left")

    sg = snd.to_spectrogram(window_length=0.005, maximum_frequency=SPEC_MAX)
    db = 10 * np.log10(np.maximum(sg.values, 1e-12))
    ax_s.pcolormesh(sg.x_grid() + t0, sg.y_grid(), db, cmap="Greys", vmin=db.max() - DYN_RANGE, vmax=db.max(),
                    shading="flat", rasterized=True)
    ax_s.set_ylim(0, SPEC_MAX)
    ax_p = ax_s.twinx()
    pitch = snd.to_pitch(pitch_floor=PITCH[0], pitch_ceiling=PITCH[1])
    f0 = pitch.selected_array["frequency"].astype(float)
    f0[f0 == 0] = np.nan
    ax_p.plot(pitch.xs() + t0, f0, color="tab:blue", lw=1.5)
    ax_p.set_ylim(*PITCH)
    ax_p.set_ylabel("F0 (Hz)", fontsize=8, color="tab:blue")

    for a, b, w in ((a + t0, b + t0, w) for a, b, w in read_textgrid(tg)):
        unmatched = w == "*"
        ax_t.axvspan(a, b, color="#d9d9a0" if unmatched else "white", ec="black", lw=0.8)
        if w and (b - a) > (0.3 if unmatched else 0.06):  # skip labels too narrow to read
            ax_t.text((a + b) / 2, 0.5, "‹unmatched›" if unmatched else w, ha="center", va="center",
                      fontsize=8, rotation=90 if b - a < 0.25 and not unmatched else 0, family="serif")
    for ax in (ax_w, ax_s, ax_t):
        ax.set_xlim(*xlim)
    for ax in (ax_w, ax_s):
        ax.set_xticks([])
    ax_w.set_yticks([])
    ax_s.set_ylabel("Hz", fontsize=8)
    ax_t.set_yticks([])
    ax_t.set_xlabel(xlabel, fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True, help="Listening_Examples_100_PT dir (old clips)")
    ap.add_argument("--pre", type=Path, nargs="+", required=True,
                    help="runs whose pre.TextGrid labels the old clip; the first run that has the clip is used")
    ap.add_argument("--post", nargs="+", required=True, metavar="LABEL=RUN", help="re-cut runs to show")
    ap.add_argument("--timeline", type=Path, required=True, help="conversation run (old/new starts)")
    ap.add_argument("--folders", nargs="+", required=True, help="folder-name prefixes, e.g. 03_train_1440_3")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    posts = [(lab, Path(run)) for lab, run in (x.split("=", 1) for x in args.post)]
    rows = {r["folder"]: r for r in csv.DictReader(open(args.timeline / "alignments.csv"))}
    for prefix in args.folders:
        name = next(p.name for p in sorted(args.items.iterdir()) if p.name.startswith(prefix + "_"))
        # clips without a conversation file are drawn on the old clip's own time axis
        has_conv = name in rows
        conv_off = float(rows[name]["old_start"]) if has_conv else 0.0  # old clip start in conversation time
        xlabel = "time in conversation (s)" if has_conv else "time in original clip (s) \u2014 no conversation file"
        old = next((args.items / name).glob("01_Natural_*.wav"))
        pre = next(run / name / "pre.TextGrid" for run in args.pre if (run / name / "pre.TextGrid").exists())
        views = [(old, pre, f"Original clip ({old.name})", conv_off)]
        for lab, run in posts:
            r = {x["folder"]: x for x in csv.DictReader(open(run / "alignments.csv"))}.get(name)
            if r is None:  # e.g. no conversation, so no B
                continue
            # each run's own time axis -> conversation time, lining up the old clip (exact for --timeline)
            t0 = conv_off + float(r["new_start"]) - float(r["old_start"])
            views.append((next((run / name).glob("*_aligned.wav")), run / name / "post.TextGrid", lab, t0))
        spans = [(t0, t0 + parselmouth.Sound(str(w)).duration) for w, _, _, t0 in views]
        xlim = (min(a for a, _ in spans) - 0.1, max(b for _, b in spans) + 0.1)
        height = 3.6 * len(views) + 0.6
        fig = plt.figure(figsize=(11, height))
        gs = fig.add_gridspec(len(views), 1, hspace=0.3, top=1 - 0.75 / height, bottom=0.3 / height)
        for g, (wav, tg, title, t0) in zip(gs, views):
            panel(fig, g, wav, tg, title, t0, xlim, xlabel)
        rom = re.search(r"\(0\) Original romanized transcript \(MaSaC\):\n(.+)",
                        (args.items / name / "Transcripts.txt").read_text()).group(1).strip()
        fig.suptitle("\n".join(textwrap.wrap(f"\u201c{rom}\u201d", 100)), fontsize=11, y=1 - 0.05 / height, va="top")
        out = args.out / f"{name}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
