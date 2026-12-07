"""Praat-style views of how a MaSaC conversation wav relates to its utterance clips.

The conversation wavs are the utterance clips joined end to end, and neighbouring clips overlap:
clip k+1 starts by replaying the end of clip k, so every join in the conversation wav plays that
stretch twice. The overlap is not a fixed length. For each pair, the first PROBE s of clip k+1 is
searched for in the last SEARCH s of clip k by normalised cross-correlation (peak >= MIN_NCC); the
reassembled conversation cuts clip k where clip k+1 begins (method C in alignment_methods.tex).

Same panel style as scripts/praat_view.py: waveform, spectrogram + pitch (Praat's algorithms via
Parselmouth), and an interval tier. Writes two PNGs:
  <out>/dedup_<conv>.png       conversation wav, each utterance clip, reassembled conversation
  <out>/dedup_<conv>_zoom.png  one join of the conversation wav, zoomed: the same audio twice
Run on kedi (needs the audio):  python scripts/dedup_view.py train_1440 --out DIR [--zoom-join 2]
With --out - a tar of the PNGs is written to stdout (nothing is written on kedi).
"""
import argparse
import csv
import glob
import io
import sys
import tarfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import parselmouth
import soundfile as sf

DATA = "/local/speech/users/aa6109/datasets/masac_localdrive_full"
FS = 44100
PROBE, SEARCH, MIN_NCC, TAIL_DROP = 0.2, 1.0, 0.95, 0.05
PITCH = (50, 400)       # as scripts/praat_view.py (Praat defaults)
SPEC_MAX = 5000
DYN_RANGE = 50
HIGHLIGHT = "#d9d9a0"   # praat_view.py's colour for audio outside the line; here: repeated / dropped audio
SELECT = "#f4c7c3"      # shading of the repeated stretch on waveform and spectrogram


def overlap_start(a, b):
    """Sample in clip a where clip b begins (b's head replays a's tail), with the correlation peak."""
    mono = lambda x: x.astype(np.float64).mean(axis=1)
    p, x = mono(b[:int(PROBE * FS)]), mono(a[-int(SEARCH * FS):])
    n = len(p); L = len(x) + n - 1; f = 1 << (L - 1).bit_length()
    num = np.fft.irfft(np.fft.rfft(x, f) * np.fft.rfft(p[::-1], f), f)[n - 1:len(x)]
    cs = np.concatenate([[0], np.cumsum(x ** 2)]); e = cs[n:] - cs[:-n]
    r = num / (np.sqrt(np.maximum(e, 1e-9)) * np.sqrt(p @ p + 1e-9)); j = int(np.argmax(r))
    return (len(a) - len(x) + j if r[j] >= MIN_NCC else None), float(r[j])


def to_sound(x):
    return parselmouth.Sound(x.astype(np.float64).mean(axis=1) / 32768, FS)


def panel(fig, spec, snd, tier, title, t0, xlim, xlabel, shade=()):
    """praat_view.panel, but from a Sound and a list of (start, end, label, highlighted) intervals."""
    gs = spec.subgridspec(3, 1, height_ratios=[1.2, 1.6, 0.7], hspace=0.05)
    ax_w, ax_s, ax_t = (fig.add_subplot(g) for g in gs)
    for a, b in shade:
        ax_w.axvspan(a, b, color=SELECT, lw=0, zorder=0)
        ax_s.axvspan(a, b, color=SELECT, lw=0, alpha=0.45, zorder=3)   # on top: the spectrogram is opaque
    ax_w.plot(snd.xs() + t0, snd.values[0], color="black", lw=0.4)
    ax_w.set_title(title, fontsize=10, loc="left")
    sg = snd.to_spectrogram(window_length=0.005, maximum_frequency=SPEC_MAX)
    db = 10 * np.log10(np.maximum(sg.values, 1e-12))
    ax_s.pcolormesh(sg.x_grid() + t0, sg.y_grid(), db, cmap="Greys", vmin=db.max() - DYN_RANGE, vmax=db.max(),
                    shading="flat", rasterized=True)
    ax_s.set_ylim(0, SPEC_MAX)
    ax_p = ax_s.twinx()
    pitch = snd.to_pitch(pitch_floor=PITCH[0], pitch_ceiling=PITCH[1])
    f0 = pitch.selected_array["frequency"].astype(float); f0[f0 == 0] = np.nan
    ax_p.plot(pitch.xs() + t0, f0, color="tab:blue", lw=1.5)
    ax_p.set_ylim(*PITCH); ax_p.set_ylabel("F0 (Hz)", fontsize=8, color="tab:blue")
    for a, b, w, hi in tier:
        ax_t.axvspan(a, b, color=HIGHLIGHT if hi else "white", ec="black", lw=0.8)
        if w and b - a > 0.07 * len(w) * (xlim[1] - xlim[0]) / 11:  # skip labels too narrow to read
            ax_t.text((a + b) / 2, 0.5, w, ha="center", va="center", fontsize=8, family="serif")
    for ax in (ax_w, ax_s, ax_t):
        ax.set_xlim(*xlim)
    for ax in (ax_w, ax_s):
        ax.set_xticks([])
    ax_w.set_yticks([]); ax_s.set_ylabel("Hz", fontsize=8); ax_t.set_yticks([])
    ax_t.set_xlabel(xlabel, fontsize=8)


def build(conv):
    paths = sorted(glob.glob(f"{DATA}/wavfiles_utt_level/{conv}_*.wav"), key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    names = [Path(p).stem for p in paths]
    clips = [sf.read(p, dtype="int16")[0] for p in paths]
    rows = {r["name"][:-4]: r for r in csv.DictReader(open(f"{DATA}/metadata/prepared_transcripts/masac.csv"))}
    cw = sf.read(f"{DATA}/wavfiles_conv_level/{conv}.wav", dtype="int16")[0]
    pos, t = {}, 0
    for n in sorted(n for n in names if n in rows):     # conversation wav = transcribed clips in filename order
        pos[n] = t / FS; t += len(clips[names.index(n)])
    assert t == len(cw), "conversation wav is not the plain join of its transcribed clips"
    info, pieces, tl_t = [], [], 0
    for k, (n, c) in enumerate(zip(names, clips)):
        j, r = overlap_start(c, clips[k + 1]) if k + 1 < len(clips) else (None, None)
        keep = len(c) - int(TAIL_DROP * FS) if k + 1 == len(clips) else (j if j is not None else len(c))
        info.append(dict(k=int(n.rsplit("_", 1)[1]), name=n, spk=rows.get(n, {}).get("Speaker", "?").title(),
                         dur=len(c) / FS, start=pos.get(n), tl=tl_t / FS, keep=keep / FS,
                         ov=None if j is None else (len(c) - j) / FS, ncc=r))
        pieces.append(c[:keep]); tl_t += keep
    return cw, clips, info, np.concatenate(pieces)


def main_figure(conv, cw, clips, info, tl):
    xlim = (-0.1, len(cw) / FS + 0.1)
    n_rows = len(clips) + 2
    fig = plt.figure(figsize=(11, 2.5 * n_rows))
    gs = fig.add_gridspec(n_rows, 1, hspace=0.62)
    # 1. conversation wav: clip bodies, and each repeated stretch twice (end of clip k, start of clip k+1)
    tier, shade = [], []
    for c in info:
        if c["start"] is None:
            continue
        a, b = c["start"], c["start"] + c["dur"]
        prev = next((p for p in info if p["k"] == c["k"] - 1 and p["start"] is not None), None)
        head = prev["ov"] if prev and prev["ov"] else 0
        tail = c["ov"] if c["ov"] and c["k"] + 1 in [x["k"] for x in info if x["start"] is not None] else 0
        if head: tier.append((a, a + head, "2nd", False)); shade.append((a, a + head))
        tier.append((a + head, b - tail, f"clip {c['k']}", False))
        if tail: tier.append((b - tail, b, "1st", True)); shade.append((b - tail, b))
    panel(fig, gs[0], to_sound(cw), tier,
          f"Conversation wav ({conv}.wav, {len(cw)/FS:.2f} s) = utterance clips joined end to end. "
          "Shaded 1st/2nd: same audio twice; yellow = dropped", 0, xlim, "time in conversation wav (s)", shade)
    # 2. each utterance clip at its position in the conversation wav
    for g, c, x in zip(list(gs)[1:-1], info, clips):
        if c["start"] is None:
            continue
        a = c["start"]
        prev = next((p for p in info if p["k"] == c["k"] - 1), None)
        head = prev["ov"] if prev and prev["ov"] else 0
        tier = []
        if head: tier.append((a, a + head, "2nd", False))
        if c["ov"]:
            tier += [(a + head, a + c["keep"], "kept", False),
                     (a + c["keep"], a + c["dur"], "1st", True)]
            note = f"overlap with clip {c['k']+1}: {c['ov']*1000:.0f} ms (detected, correlation {c['ncc']:.3f})"
        else:
            tier += [(a + head, a + c["keep"], "kept", False), (a + c["keep"], a + c["dur"], "", True)]
            note = "last clip: final 50 ms dropped (glitch)"
        panel(fig, g, to_sound(x), tier, f"Utterance clip {c['name']} · {c['spk']} · {c['dur']:.2f} s — {note}",
              a, xlim, "time in conversation wav (s)",
              [(a + c["keep"], a + c["dur"])] if c["ov"] else [])
    # 3. reassembled conversation (same scale; it ends earlier)
    tier = [(c["tl"], c["tl"] + c["keep"], f"clip {c['k']}", False) for c in info]
    panel(fig, gs[-1], to_sound(tl), tier,
          f"Reassembled conversation ({len(tl)/FS:.2f} s): each clip cut where the next one begins; "
          f"{(len(cw) - len(tl))/FS:.2f} s shorter", 0, xlim, "time in reassembled conversation (s)")
    return fig


def zoom_figure(conv, cw, info, join):
    """The conversation wav around one join: the stretch before and after the join is the same audio."""
    c = next(x for x in info if x["k"] == join)
    b, ov = c["start"] + c["dur"], c["ov"]
    xlim = (b - ov - 0.25, b + ov + 0.25)
    i0, i1 = int(xlim[0] * FS), int(xlim[1] * FS)
    tier = [(xlim[0], b - ov, f"clip {join}", False), (b - ov, b, f"1st: end of clip {join} (dropped)", True),
            (b, b + ov, f"2nd: start of clip {join+1}, same audio", False), (b + ov, xlim[1], f"clip {join+1}", False)]
    fig = plt.figure(figsize=(11, 3.6))
    panel(fig, fig.add_gridspec(1, 1)[0], to_sound(cw[i0:i1]), tier,
          f"{conv}.wav around the join of clips {join} and {join+1} (at {b:.2f} s): "
          f"{ov*1000:.0f} ms played twice", xlim[0], xlim, "time in conversation wav (s)",
          [(b - ov, b), (b, b + ov)])
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conv", help="conversation id, e.g. train_1440")
    ap.add_argument("--out", required=True, help="output dir, or - for a tar of the PNGs on stdout")
    ap.add_argument("--zoom-join", type=int, default=None, help="clip k whose join with k+1 is zoomed "
                                                                 "(default: the longest overlap)")
    args = ap.parse_args()
    cw, clips, info, tl = build(args.conv)
    join = args.zoom_join if args.zoom_join is not None else \
        max((c for c in info if c["ov"] and c["start"] is not None), key=lambda c: c["ov"])["k"]
    figs = {f"dedup_{args.conv}.png": main_figure(args.conv, cw, clips, info, tl),
            f"dedup_{args.conv}_zoom.png": zoom_figure(args.conv, cw, info, join)}
    if args.out == "-":
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
            for name, fig in figs.items():
                buf = io.BytesIO(); fig.savefig(buf, dpi=150, bbox_inches="tight"); buf.seek(0)
                ti = tarfile.TarInfo(name); ti.size = buf.getbuffer().nbytes; tar.addfile(ti, buf)
    else:
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            fig.savefig(out / name, dpi=150, bbox_inches="tight"); print("wrote", out / name)
    for c in info:
        ov = "-" if c["ov"] is None else f"{c['ov'] * 1000:.1f} ms"
        ncc = "-" if c["ncc"] is None else f"{c['ncc']:.4f}"
        print(f"clip {c['k']}: overlap with next {ov} (ncc {ncc})", file=sys.stderr)


if __name__ == "__main__":
    main()
