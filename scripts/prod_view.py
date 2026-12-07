"""Original vs. A views (praat_view.py style) for clips of a realign_prod.py run.

For each utterance id: the original clip with its aligned words, and the A cut (<run>/wav/<utt>_aligned.wav),
on the original clip's time axis. Words come from <run>/clips/<utt>.json. TextGrids are written next to the PNGs.

Run on kedi:
  python scripts/prod_view.py --run RUN --clips CLIP_DIR --utts test_1_0 train_5_2 --out RUN/figures
"""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from praat_view import panel
from realign import textgrid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True, help="dir with the original <utt>.wav clips")
    ap.add_argument("--utts", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for utt in args.utts:
        r = json.loads((args.run / "clips" / f"{utt}.json").read_text())
        pre, post = args.out / f"{utt}_pre.TextGrid", args.out / f"{utt}_post.TextGrid"
        textgrid(pre, r["dur"], r["words"], 0.0)
        textgrid(post, r["new_dur"], r["words"], r["new_start"])
        views = [(args.clips / f"{utt}.wav", pre, "Original clip", 0.0),
                 (args.run / "wav" / f"{utt}_aligned.wav", post, "A: trim within utterance", r["new_start"])]
        height = 3.6 * len(views) + 0.6
        fig = plt.figure(figsize=(11, height))
        gs = fig.add_gridspec(len(views), 1, hspace=0.3, top=1 - 0.75 / height, bottom=0.3 / height)
        for g, (wav, tg, title, t0) in zip(gs, views):
            panel(fig, g, wav, tg, title, t0, (-0.1, r["dur"] + 0.1), "time in original clip (s)")
        fig.suptitle("\n".join(textwrap.wrap(f"“{r['transcript']}”", 100)), fontsize=11,
                     y=1 - 0.05 / height, va="top")
        fig.savefig(args.out / f"{utt}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("wrote", args.out / f"{utt}.png", f"cut {r['cut_start']:.2f} / {r['cut_end']:.2f} s")


if __name__ == "__main__":
    main()
