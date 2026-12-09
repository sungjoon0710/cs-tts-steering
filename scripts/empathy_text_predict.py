"""Text-only empathy predictions (lab RoBERTa, finetune_roberta_1_10_24) on MaSaC, and the
empathetic/neutral x code-switched/not 2x2 tables.

Model: RobertaForSequenceClassification fine-tuned on 830 English utterances (Bhattacharya, Lin et al.,
Interspeech 2024, sec. 4). Label 1 = empathetic. Input as in the paper: original transcript for
monolingual-English lines (LID tool = EN), English translation otherwise. Translations here are the
manifest's automatic ones, not the paper's checked Google Translate output.

Scores all 6,476 transcribed utterances; tables for (a) the 3,985 trimmed clips (trim_available == 1)
and (b) all 6,476 (comparison with the paper: chi2 = 181.11, OR = 3.52 with the English-only rule).
Code-switching definitions:
  lid3:         CSW (LID tool) vs not (HI + EN)
  english_only: not monolingual English (CSW + HI) vs EN  -- the old notebook's rule (approximated with
                the LID label; the old notebook used a hand-filled 'Monolingual English?' column)

Outputs in --out: predictions.csv (utterance_id, trim_available, lid, input_source, p_empathetic, label;
no text), tables.md, config.yaml.
"""
import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def stats(t):
    """t = [[cs_emp, mono_emp], [cs_neu, mono_neu]]. Yates chi2 (as scipy.chi2_contingency on 2x2),
    sample odds ratio with Woolf 95% CI."""
    t = np.asarray(t, float)
    n = t.sum()
    exp = np.outer(t.sum(1), t.sum(0)) / n
    d = np.maximum(np.abs(t - exp) - 0.5, 0)
    chi2 = float((d ** 2 / exp).sum())
    p = math.erfc(math.sqrt(chi2 / 2))
    a, b, c, dd = t[0, 0], t[0, 1], t[1, 0], t[1, 1]
    orr = a * dd / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / dd)
    return chi2, p, orr, orr * math.exp(-1.96 * se), orr * math.exp(1.96 * se)


def table_md(df, cs_mask, cs_name, mono_name, title):
    emp = df.label == 1
    t = [[int((cs_mask & emp).sum()), int((~cs_mask & emp).sum())],
         [int((cs_mask & ~emp).sum()), int((~cs_mask & ~emp).sum())]]
    chi2, p, orr, lo, hi = stats(t)
    pct = lambda k, tot: f"{k} ({100 * k / tot:.0f}%)" if tot else "0"
    cs_n, mono_n = t[0][0] + t[1][0], t[0][1] + t[1][1]
    return "\n".join([
        f"### {title}", "",
        f"| | Empathetic | Neutral | Total |", "|---|---|---|---|",
        f"| {cs_name} | {pct(t[0][0], cs_n)} | {pct(t[1][0], cs_n)} | {cs_n} |",
        f"| {mono_name} | {pct(t[0][1], mono_n)} | {pct(t[1][1], mono_n)} | {mono_n} |",
        f"| Total | {t[0][0] + t[0][1]} | {t[1][0] + t[1][1]} | {sum(map(sum, t))} |", "",
        f"chi2(1, N={sum(map(sum, t))}) = {chi2:.2f}, p = {p:.2g}; odds ratio (CS empathetic : not) = "
        f"{orr:.2f} [95% CI {lo:.2f}, {hi:.2f}]", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--lid", type=Path, required=True, help="masac_transcripts_llm.csv")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(a.manifest)
    man = man[man.transcript_romanized.notna()].copy()
    lid = pd.read_csv(a.lid)
    lid["utterance_id"] = lid["name"].str.replace(".wav", "", regex=False)
    df = man.merge(lid[["utterance_id", "Language from LID tool"]], on="utterance_id", how="left")
    df = df.rename(columns={"Language from LID tool": "lid"})
    assert df.lid.notna().all(), "utterances without LID label"
    is_en = df.lid == "EN"
    df["input_source"] = np.where(is_en, "transcript", "translation")
    texts = np.where(is_en, df.transcript_romanized, df.english_translation).tolist()
    assert all(isinstance(t, str) and t.strip() for t in texts), "empty model input"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model).to(dev).eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), a.batch_size):
            enc = tok(texts[i:i + a.batch_size], truncation=True, padding=True, return_tensors="pt").to(dev)
            probs.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu())
    df["p_empathetic"] = torch.cat(probs).numpy()
    df["label"] = (df.p_empathetic > 0.5).astype(int)
    df[["utterance_id", "split", "trim_available", "lid", "input_source", "p_empathetic", "label"]].to_csv(
        a.out / "predictions.csv", index=False)

    parts = ["# Text-only empathy predictions x code-switching (MaSaC)", "",
             f"Model: {a.model}. Empathetic = p(empathetic) > 0.5. Odds ratio is the sample odds ratio "
             "(the old notebook used scipy's conditional MLE; close at this N).", ""]
    for name, sub in [("Trimmed clips (trim_available = 1)", df[df.trim_available == 1]),
                      ("All transcribed utterances", df)]:
        parts.append(f"## {name}: N = {len(sub)}, predicted empathetic {sub.label.mean():.1%}\n")
        parts.append(table_md(sub, sub.lid == "CSW", "Code-switched (LID: CSW)", "Not (LID: HI + EN)",
                              "Code-switching = LID tool CSW"))
        parts.append(table_md(sub, sub.lid != "EN", "Not monolingual English (CSW + HI)",
                              "Monolingual English (EN)", "Code-switching = old rule (anything but English-only)"))
        for l in ["CSW", "HI", "EN"]:
            s = sub[sub.lid == l]
            parts.append(f"- {l}: N = {len(s)}, empathetic {s.label.mean():.1%}, mean p = {s.p_empathetic.mean():.3f}")
        parts.append("")
    (a.out / "tables.md").write_text("\n".join(parts))
    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    yaml.safe_dump({"manifest": str(a.manifest), "lid": str(a.lid), "model": str(a.model), "device": dev,
                    "n": len(df), "git_commit": commit or None}, open(a.out / "config.yaml", "w"))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
