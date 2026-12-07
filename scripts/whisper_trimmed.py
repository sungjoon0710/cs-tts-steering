"""Whisper on the method-A clips of a realign_prod.py run, and CER / WER of original vs. trimmed.

For each utterance in --names (one per line, e.g. a <=1000-clip shard) with status "pass":
Whisper-large-v3 (realign.Whisper, same settings as the original-clip pass) on <run>/wav/<utt>_aligned.wav,
then CER and WER against the romanized transcript, for the original clip (its stored Whisper text) and the
trimmed clip. Both texts are normalized the same way (realign.cer_norm rules: uroman, lowercase, spelling folding);
CER is on the joined characters, WER on the word sequence.

Writes <run>/whisper_trimmed/<utt>.json (resumable) and, with --collect, <run>/cer_wer.csv (numbers only).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent))
import realign  # noqa: E402
from realign import Whisper, to_mono16k  # noqa: E402

FOLD = [("f", "ph"), ("q", "k"), ("z", "j"), ("w", "v"), ("x", "ks"), ("c", "k"),
        ("ee", "i"), ("oo", "u"), ("ai", "e"), ("au", "o"), ("y", "i"), ("h", "")]


def norm_words(text):
    """realign.cer_norm, but keeping word boundaries."""
    import re
    if realign._UROMAN is None:
        import uroman
        realign._UROMAN = uroman.Uroman()
    out = []
    for w in re.sub(r"[^a-z\s]", " ", realign._UROMAN.romanize_string(text).lower()).split():
        for a, b in FOLD:
            w = w.replace(a, b)
        out.append(re.sub(r"(.)\1+", r"\1", w))
    return [w for w in out if w]


def edit(r, h):
    d = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def scores(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    rc, hc = "".join(r), "".join(h)
    return edit(rc, hc) / max(len(rc), 1), edit(r, h) / max(len(r), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--names", type=Path, help="file with utterance ids, one per line")
    ap.add_argument("--collect", action="store_true", help="only write cer_wer.csv from the jsons")
    args = ap.parse_args()
    out = args.run / "whisper_trimmed"
    out.mkdir(exist_ok=True)
    if args.collect:
        rows = [json.loads(p.read_text()) for p in sorted(out.glob("*.json"))]
        keys = ["utterance_id", "cer_orig", "cer_A", "wer_orig", "wer_A"]
        with open(args.run / "cer_wer.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print("wrote", args.run / "cer_wer.csv", len(rows))
        return
    asr = Whisper("cuda" if torch.cuda.is_available() else "cpu")
    utts = [u.strip().removesuffix(".wav") for u in args.names.read_text().split() if u.strip()]
    for k, utt in enumerate(utts):
        dst = out / f"{utt}.json"
        if dst.exists():
            continue
        c = json.loads((args.run / "clips" / f"{utt}.json").read_text())
        if c["status"] != "pass":
            continue
        x, sr = sf.read(args.run / "wav" / f"{utt}_aligned.wav", always_2d=True)
        hyp = asr(to_mono16k(x, sr))
        co, wo = scores(c["transcript"], c["whisper"])
        ca, wa = scores(c["transcript"], hyp)
        dst.write_text(json.dumps(dict(utterance_id=utt, whisper_A=hyp, cer_orig=round(co, 4), cer_A=round(ca, 4),
                                       wer_orig=round(wo, 4), wer_A=round(wa, 4)), ensure_ascii=False))
        if k % 100 == 0:
            print(k, utt, f"cer {co:.2f}->{ca:.2f} wer {wo:.2f}->{wa:.2f}", flush=True)


if __name__ == "__main__":
    main()
