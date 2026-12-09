"""Experiment: realign.py with a priced <star> token, optionally between every word.

torchaudio's MMS_FA appends <star> with log-probability 0 on every frame, so it is free and always
beats any real token: words shrink to their best-fitting core and the line can be skipped entirely.
Here <star> costs --star-penalty (log-prob -k per frame), so audio goes to <star> only where it fits
no transcript letter better than that (laughter, music, other speakers, bleed from a neighbouring
clip). With --star-between, a <star> is also allowed after every word, not only at the two ends.

Everything else (modes, cut, Whisper CER, outputs) is realign.py unchanged. Run as realign.py, plus:
  python scripts/realign_star.py --star-penalty 5 --star-between --items ... --mode trim --out ...
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import realign  # noqa: E402


class StarAligner(realign.Aligner):
    penalty = 5.0
    between = True

    @torch.inference_mode()
    def __call__(self, wav16, words):
        emission, _ = self.model(wav16.to(self.device))
        emission[..., -1] = -self.penalty          # last column is <star> (with_star=True)
        toks = ["*"] + [t for w in words for t in (w, "*")] if self.between else ["*"] + words + ["*"]
        spans = self.align(emission[0], self.tok(toks))
        sec = wav16.size(1) / emission.size(1) / realign.SR
        out = []
        for w, s in zip(toks, spans):
            if w == "*":
                continue
            score = float(sum(t.score * (t.end - t.start) for t in s) / sum(t.end - t.start for t in s))
            out.append(dict(word=w, start=s[0].start * sec, end=s[-1].end * sec, score=score))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--star-penalty", type=float, default=5.0, help="-log-prob of <star> per frame")
    ap.add_argument("--star-between", action="store_true", help="allow <star> between words too")
    extra, rest = ap.parse_known_args()
    StarAligner.penalty, StarAligner.between = extra.star_penalty, extra.star_between
    realign.Aligner = StarAligner
    sys.argv = [sys.argv[0]] + rest
    out = argparse.ArgumentParser(add_help=False)
    out.add_argument("--out", type=Path)
    status = realign.main()
    (out.parse_known_args(rest)[0].out / "star.yaml").write_text(
        f"star_penalty: {extra.star_penalty}\nstar_between: {extra.star_between}\n")
    sys.exit(status)
