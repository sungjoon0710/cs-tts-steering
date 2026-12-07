"""Production run of method A (trim within the utterance clip) on all MaSaC utterance clips.

Per clip (names listed in --names, one per line, e.g. one <=1000-clip shard):
  1. Whisper-large-v3 on the clip (realign.Whisper: Hindi, beam 5, mixed-script prompt).
  2. Edge check: romanize Whisper (uroman), fold spellings, align ground-truth words to Whisper words
     in order (match = character similarity >= --match-sim; a word may match two joined words).
     The clip passes if no ground-truth word is missing at the START or END of the line
     (misses in the middle are allowed: they are usually Whisper errors).
  3. Passing clips only: MMS_FA forced alignment (realign.Aligner, <star> at both ends) and cut
     first word start - --pad .. last word end + --pad at the source rate/channels -> wav/<utt>_aligned.wav.
Clips longer than 30 s (one Whisper window) are not checked or trimmed (status skip_over30s).

Outputs in --out: clips/<utt>.json (whisper text, edge check, words, cut, scores), wav/<utt>_aligned.wav,
results.csv (all clips seen so far, numbers only; rebuilt at the end of every invocation), config.yaml.
Resumable: clips whose json exists are skipped.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from realign import SR, Aligner, Whisper, normalize_words, to_mono16k  # noqa: E402

MAX_WHISPER_S = 30.0
FOLD = [("f", "ph"), ("q", "k"), ("z", "j"), ("w", "v"), ("x", "ks"), ("c", "k"),
        ("ee", "i"), ("oo", "u"), ("ai", "e"), ("au", "o"), ("y", "i"), ("h", "")]


# ---------------------------------------------------------------- edge check (pilot superset check)
def fold(w):
    w = re.sub(r"([aeiou])m$", r"\1n", w.lower())   # uroman anusvara/chandrabindu
    for a, b in FOLD:
        w = w.replace(a, b)
    w = re.sub(r"(.)\1+", r"\1", w)
    return re.sub(r"n$", "", w) if len(w) > 2 else w  # nasal-final variants (mein/men/me)


def edge_words(text):
    raw = [re.sub(r"[^a-z]", "", w) for w in re.split(r"[\s\-–—/.,!?;:\"]+", text.lower())]
    return [fold(w) for w in raw if w]


def sim(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return 1 - d[-1] / max(len(a), len(b), 1)


def match_words(g, w, th):
    """In-order alignment maximizing matched ground-truth words; returns matched flag per g word."""
    n, m, neg = len(g), len(w), -1e9
    best = [[neg] * (m + 1) for _ in range(n + 1)]
    bp = {}
    for j in range(m + 1):
        best[0][j] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            c = []
            if i:
                c.append((best[i - 1][j], (i - 1, j, 0)))
            if j:
                c.append((best[i][j - 1], (i, j - 1, 0)))
            if i and j and sim(g[i - 1], w[j - 1]) >= th:
                c.append((best[i - 1][j - 1] + 1, (i - 1, j - 1, 1)))
            if i and j >= 2 and sim(g[i - 1], w[j - 2] + w[j - 1]) >= th:
                c.append((best[i - 1][j - 2] + 1, (i - 1, j - 2, 1)))
            if i >= 2 and j and sim(g[i - 2] + g[i - 1], w[j - 1]) >= th:
                c.append((best[i - 2][j - 1] + 2, (i - 2, j - 1, 2)))
            v, b = max(c, key=lambda x: x[0])
            best[i][j], bp[i, j] = v, b
    i, j = n, max(range(m + 1), key=lambda j: best[n][j])
    matched = [False] * n
    while (i, j) in bp:
        pi, pj, k = bp[i, j]
        if k:
            for t in range(pi, i):
                matched[t] = True
        i, j = pi, pj
    return matched


def edge_check(gt, whisper_rom, th):
    g, w = edge_words(gt), edge_words(whisper_rom)
    mt = match_words(g, w, th)
    lead = next((k for k, v in enumerate(mt) if v), len(mt))
    trail = next((k for k, v in enumerate(reversed(mt)) if v), len(mt))
    miss = mt.count(False)
    mid = miss - lead - trail if lead < len(mt) else 0
    return dict(gt_words=len(g), whisper_words=len(w), missing=miss, missing_start=lead,
                missing_end=trail, missing_mid=mid)


# ---------------------------------------------------------------- main
def git_commit():
    here = Path(__file__).parent
    r = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def collect(out, transcripts, clips_dir):
    """results.csv over every clip in --clips: numbers only (no transcript text)."""
    rows = []
    for wav in sorted(clips_dir.glob("*.wav")):
        utt = wav.stem
        js = out / "clips" / f"{utt}.json"
        if utt + ".wav" not in transcripts:
            rows.append(dict(utterance_id=utt, status="no_transcript"))
        elif js.exists():
            r = json.loads(js.read_text())
            rows.append({k: v for k, v in r.items() if k not in ("transcript", "whisper", "whisper_rom", "words")})
        else:
            rows.append(dict(utterance_id=utt, status="not_run"))
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, required=True, help="dir with <utt>.wav")
    ap.add_argument("--transcripts", type=Path, required=True, help="masac.csv (columns name, Transcript)")
    ap.add_argument("--names", type=Path, help="file with clip names (one per line) to process")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pad", type=float, default=0.10, help="s kept before first / after last word")
    ap.add_argument("--match-sim", type=float, default=0.6, help="edge check: word match threshold")
    ap.add_argument("--unmatched", type=float, default=0.05, help="word score below this = unmatched word")
    ap.add_argument("--commit", help="repo commit if the script runs outside a git checkout")
    ap.add_argument("--collect-only", action="store_true", help="only rebuild results.csv")
    args = ap.parse_args()

    import pandas as pd
    tr = pd.read_csv(args.transcripts).set_index("name")["Transcript"].to_dict()
    (args.out / "clips").mkdir(parents=True, exist_ok=True)
    (args.out / "wav").mkdir(exist_ok=True)
    if args.collect_only:
        collect(args.out, tr, args.clips)
        return
    cfg = {k: str(v) for k, v in vars(args).items()} | {
        "commit": git_commit() or args.commit, "method": "A (trim within clip)",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "realign_sha256": hashlib.sha256((Path(__file__).parent / "realign.py").read_bytes()).hexdigest(),
        "aligner": "torchaudio MMS_FA with_star", "asr": "openai/whisper-large-v3 hi beam5 prompt"}
    (args.out / f"config_{args.names.stem if args.names else 'all'}.yaml").write_text(yaml.safe_dump(cfg))

    names = [l.strip() for l in args.names.read_text().split()] if args.names else sorted(tr)
    todo = [n for n in names if n in tr and not (args.out / "clips" / f"{Path(n).stem}.json").exists()]
    print(f"{len(names)} names, {len(todo)} to run", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    whisper, aligner = (Whisper(dev), Aligner(dev)) if todo else (None, None)
    import uroman
    U = uroman.Uroman()
    t_all = time.time()
    for n, name in enumerate(todo, 1):
        t0 = time.time()
        utt, gt = Path(name).stem, tr[name]
        src, ssr = sf.read(args.clips / name, always_2d=True)
        clip16 = to_mono16k(src, ssr)
        dur = clip16.size(1) / SR
        r = dict(utterance_id=utt, dur=round(dur, 3), transcript=gt)
        if dur > MAX_WHISPER_S:
            r |= dict(status="skip_over30s")
        else:
            r["whisper"] = whisper(clip16)
            r["whisper_rom"] = U.romanize_string(r["whisper"])
            e = edge_check(gt, r["whisper_rom"], args.match_sim)
            r |= e
            if e["gt_words"] == 0:
                r["status"] = "no_words"
            elif e["missing_start"] and e["missing_end"]:
                r["status"] = "fail_both"
            elif e["missing_start"]:
                r["status"] = "fail_start"
            elif e["missing_end"]:
                r["status"] = "fail_end"
            else:
                r["status"] = "pass"
        if r["status"] == "pass":
            words = aligner(clip16, normalize_words(gt))
            new = (max(words[0]["start"] - args.pad, 0.0), min(words[-1]["end"] + args.pad, dur))
            sf.write(args.out / "wav" / f"{utt}_aligned.wav", src[int(new[0] * ssr):int(new[1] * ssr)], ssr,
                     subtype="PCM_16")
            s = [w["score"] for w in words]
            r |= dict(words=words, n_align_words=len(words), new_start=round(new[0], 3), new_end=round(new[1], 3),
                      new_dur=round(new[1] - new[0], 3), cut_start=round(new[0], 3), cut_end=round(dur - new[1], 3),
                      mean_word_score=round(float(np.mean(s)), 3), min_word_score=round(float(np.min(s)), 3),
                      unmatched_words=sum(x < args.unmatched for x in s))
        r["sec"] = round(time.time() - t0, 2)
        (args.out / "clips" / f"{utt}.json").write_text(json.dumps(r, ensure_ascii=False))
        print(f"[{n}/{len(todo)}] {utt} {dur:.1f}s {r['status']} "
              f"cut {r.get('cut_start', '-')}/{r.get('cut_end', '-')} ({r['sec']}s)", flush=True)
    print(f"done {len(todo)} clips in {time.time() - t_all:.0f}s", flush=True)
    collect(args.out, tr, args.clips)


if __name__ == "__main__":
    sys.exit(main())
