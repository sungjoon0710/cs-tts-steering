"""Zoomed Praat-style view (same panels as dedup_view.py's zoom) of where methods A and B cut a clip,
relative to the repeated stretch at its start and the clip-end noise at its end.

Left column: the join with the previous clip. Clip k+1 starts by replaying the end of clip k, so in a
stitched conversation that stretch plays twice (1st copy = end of clip k, 2nd copy = start of clip k+1).
Right column: the end of the clip; the last ~50 ms of a clip is noise (dedup_view.TAIL_DROP).
Rows: stitched conversation, original clip, A (trim within utterance), B (trim from conversation),
all on the stitched conversation's time axis.

Run on kedi:
  python scripts/overlap_view.py train_108 2 --a-run RUN_A --b-run RUN_B --folder 05_train_108_2_... --out F.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import parselmouth
import soundfile as sf

import dedup_view as dv


def words_tier(words, t0, lo, hi):
    """Aligned words (start/end in seconds, + t0) as tier intervals inside [lo, hi]; gaps unlabelled."""
    tier, t = [], lo
    for w in words:
        a, b = max(w["start"] + t0, lo), min(w["end"] + t0, hi)
        if b <= a:
            continue
        if a > t:
            tier.append((t, a, "", False))
        tier.append((a, b, w["word"], False))
        t = b
    if t < hi:
        tier.append((t, hi, "", False))
    return tier


def load_words(run, uid):
    for line in open(Path(run) / "words.jsonl"):
        d = json.loads(line)
        if d["utterance_id"] == uid:
            return d["words"]
    raise KeyError(uid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conv", help="dialogue id, e.g. train_108")
    ap.add_argument("k", type=int, help="index of the clip to inspect, e.g. 2 for train_108_2")
    ap.add_argument("--a-run", required=True)
    ap.add_argument("--b-run", required=True)
    ap.add_argument("--folder", required=True, help="clip folder name in the runs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    uid = f"{args.conv}_{args.k}"
    utt = Path(dv.DATA) / "wavfiles_utt_level"
    clips = []
    i = 0
    while (utt / f"{args.conv}_{i}.wav").exists():
        clips.append(sf.read(utt / f"{args.conv}_{i}.wav", dtype="int16", always_2d=True)[0])
        i += 1
    starts = np.cumsum([0] + [len(c) for c in clips]) / dv.FS          # clip starts in the stitched conversation
    conv = np.concatenate(clips)
    c0, c1 = starts[args.k], starts[args.k + 1]
    j, ncc = dv.overlap_start(clips[args.k - 1], clips[args.k]) if args.k > 0 else (None, 0.0)
    ov = (len(clips[args.k - 1]) - j) / dv.FS if j is not None else 0.0  # length of the repeated stretch
    noise = dv.TAIL_DROP

    import csv
    ra = next(r for r in csv.DictReader(open(Path(args.a_run) / "alignments.csv")) if r["folder"] == args.folder)
    rb = next(r for r in csv.DictReader(open(Path(args.b_run) / "alignments.csv")) if r["folder"] == args.folder)
    a0, a1 = c0 + float(ra["new_start"]), c0 + float(ra["new_end"])
    b0, b1 = float(rb["new_start"]), float(rb["new_end"])
    wa = load_words(args.a_run, uid)   # old-clip time
    wb = load_words(args.b_run, uid)   # conversation time

    def seg(x0, x1):
        return dv.to_sound(conv[int(x0 * dv.FS):int(x1 * dv.FS)]), x0

    rows = [("Stitched conversation", lambda lo, hi: seg(max(lo, 0), min(hi, len(conv) / dv.FS)), lambda lo, hi: []),
            ("Original clip", lambda lo, hi: seg(max(lo, c0), min(hi, c1)), lambda lo, hi: words_tier(wa, c0, lo, hi)),
            ("A: trim within utterance", lambda lo, hi: seg(max(lo, a0), min(hi, a1)), lambda lo, hi: words_tier(wa, c0, max(lo, a0), min(hi, a1))),
            ("B: trim from conversation", lambda lo, hi: seg(max(lo, b0), min(hi, b1)), lambda lo, hi: words_tier(wb, 0, max(lo, b0), min(hi, b1)))]
    cols = [("Start of the clip: repeated stretch", (c0 - ov - 0.35, c0 + ov + 0.6),
             [(c0 - ov, c0), (c0, c0 + ov)],
             [(c0 - ov, c0, "1st copy", True), (c0, c0 + ov, "2nd copy", True)]),
            ("End of the clip: clip-end noise", (c1 - 1.2, c1 + 0.15),
             [(c1 - noise, c1)], [(c1 - noise, c1, "end noise", True)])]

    fig = plt.figure(figsize=(16, 3.3 * len(rows)))
    gs = fig.add_gridspec(len(rows), len(cols), hspace=0.45, wspace=0.12)
    for ci, (ctitle, (lo, hi), shade, marks) in enumerate(cols):
        for ri, (rtitle, get_snd, get_tier) in enumerate(rows):
            snd, t0 = get_snd(lo, hi)
            tier = marks if ri == 0 else get_tier(lo, hi)
            # mark shaded regions on every row so the cut points can be read against them
            title = f"{rtitle}" + (f"   [{ctitle}]" if ri == 0 else "")
            dv.panel(fig, gs[ri, ci], snd, tier, title, t0, (lo, hi), "time in stitched conversation (s)", shade=shade)
    fig.suptitle(f"{uid}: repeated stretch {ov * 1000:.0f} ms (match {ncc:.2f}); "
                 f"original {c0:.2f}–{c1:.2f} s, A {a0:.2f}–{a1:.2f} s, B {b0:.2f}–{b1:.2f} s",
                 fontsize=11, y=0.995)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"overlap {ov:.3f} s ncc {ncc:.3f}; clip {c0:.3f}-{c1:.3f}; A {a0:.3f}-{a1:.3f}; B {b0:.3f}-{b1:.3f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
