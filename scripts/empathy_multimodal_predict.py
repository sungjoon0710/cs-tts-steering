"""Multimodal (lexical + openSMILE IS09) empathy predictions on the re-cut MaSaC clips, and the
empathetic/neutral x code-switched/not 2x2 tables.

Model: the lab's multimodal_model_1_26_24.pt (Bhattacharya, Lin et al., Interspeech 2024, sec. 4): RoBERTa-base
pooled output + 6-layer MLP over the 384 IS09_emotion functionals -> 7-layer MLP -> 1 logit. Architecture copied
from notebooks/MaSaC_Empathy_Detection.ipynb (class BERT_encoder). Empathetic = sigmoid(logit) > 0.5.
Features are fed unscaled, as in that notebook (the checkpoint holds no scaler).

Inputs: openSMILE CSV from scripts/extract_empathy_features.py (clips = its rows), manifest (translations),
LID table. Text input as in empathy_text_predict.py: transcript for LID = EN, English translation otherwise.
RoBERTa config + tokenizer: --roberta-dir (roberta-base files; the text-only model folder has them).
The checkpoint is loaded with torch.load(weights_only=True).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from transformers import AutoTokenizer, RobertaConfig, RobertaModel

sys.path.insert(0, str(Path(__file__).parent))
from empathy_text_predict import table_md  # noqa: E402


class BERT_encoder(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert
        for i in range(1, 7):
            setattr(self, f"opensmile_fc{i}", nn.Linear(384, 384))
        self.fc1 = nn.Linear(768 + 384, 768)
        for i in (2, 4, 5, 6, 7, 8):
            setattr(self, f"fc{i}", nn.Linear(768, 768))
        self.fc3 = nn.Linear(768, 1)

    def forward(self, input_ids, mask, smile):  # eval only: dropout is a no-op
        x = self.bert(input_ids, attention_mask=mask).pooler_output
        for i in range(1, 7):
            smile = torch.relu(getattr(self, f"opensmile_fc{i}")(smile))
        x = torch.cat((x, smile), dim=1)
        for i in (1, 2, 4, 5, 6, 7, 8):
            x = torch.relu(getattr(self, f"fc{i}")(x))
        return self.fc3(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True, help="opensmile_is09.csv (';'-separated)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--lid", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--roberta-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    feats = pd.read_csv(a.features, sep=";")
    feats["utterance_id"] = feats["name"].str.replace(".wav", "", regex=False)
    fcols = [c for c in feats.columns if c not in ("name", "frameTime", "utterance_id")]
    assert len(fcols) == 384, len(fcols)
    man = pd.read_csv(a.manifest)
    lid = pd.read_csv(a.lid)
    lid["utterance_id"] = lid["name"].str.replace(".wav", "", regex=False)
    df = feats.merge(man[["utterance_id", "split", "trim_available", "transcript_romanized", "english_translation"]],
                     on="utterance_id", how="left", validate="1:1")
    df = df.merge(lid[["utterance_id", "Language from LID tool"]], on="utterance_id", how="left", validate="1:1")
    df = df.rename(columns={"Language from LID tool": "lid"})
    assert df.lid.notna().all() and df.english_translation.notna().all()
    is_en = df.lid == "EN"
    df["input_source"] = np.where(is_en, "transcript", "translation")
    texts = np.where(is_en, df.transcript_romanized, df.english_translation).tolist()
    X = torch.tensor(df[fcols].to_numpy(np.float32))
    assert torch.isfinite(X).all()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.roberta_dir)
    cfg = RobertaConfig.from_pretrained(a.roberta_dir)
    model = BERT_encoder(RobertaModel(cfg, add_pooling_layer=True))
    sd = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    res = model.load_state_dict(sd, strict=False)
    unexpected = [k for k in res.unexpected_keys if not k.endswith("position_ids")]
    assert not res.missing_keys and not unexpected, (res.missing_keys, unexpected)
    model.to(dev).eval()

    scores = []
    with torch.no_grad():
        for i in range(0, len(texts), a.batch_size):
            enc = tok(texts[i:i + a.batch_size], truncation=True, padding=True, return_tensors="pt").to(dev)
            out = model(enc["input_ids"], enc["attention_mask"], X[i:i + a.batch_size].to(dev))
            scores.append(torch.sigmoid(out.float()).squeeze(1).cpu())
    df["p_empathetic"] = torch.cat(scores).numpy()
    df["label"] = (df.p_empathetic > 0.5).astype(int)
    df[["utterance_id", "split", "trim_available", "lid", "input_source", "p_empathetic", "label"]].to_csv(
        a.out / "predictions.csv", index=False)

    p = df.p_empathetic
    parts = ["# Multimodal (lexical + openSMILE IS09) empathy predictions x code-switching (MaSaC)", "",
             f"Checkpoint: {a.checkpoint}. Empathetic = sigmoid > 0.5. N = {len(df)}, predicted empathetic "
             f"{df.label.mean():.1%}.", "",
             "p(empathetic) quantiles 0/1/5/25/50/75/95/99/100%: "
             + " / ".join(f"{v:.3f}" for v in p.quantile([0, .01, .05, .25, .5, .75, .95, .99, 1])),
             f"Share within 0.45-0.55: {p.between(0.45, 0.55).mean():.1%}; > 0.6: {(p > 0.6).sum()}; "
             f"< 0.4: {(p < 0.4).sum()}", "",
             table_md(df, df.lid == "CSW", "Code-switched (LID: CSW)", "Not (LID: HI + EN)",
                      "Code-switching = LID tool CSW"),
             table_md(df, df.lid != "EN", "Not monolingual English (CSW + HI)", "Monolingual English (EN)",
                      "Code-switching = old rule (anything but English-only)")]
    for l in ["CSW", "HI", "EN"]:
        s = df[df.lid == l]
        parts.append(f"- {l}: N = {len(s)}, empathetic {s.label.mean():.1%}, mean p = {s.p_empathetic.mean():.3f}")
    (a.out / "tables.md").write_text("\n".join(parts) + "\n")
    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    yaml.safe_dump({"features": str(a.features), "manifest": str(a.manifest), "lid": str(a.lid),
                    "checkpoint": str(a.checkpoint), "roberta_dir": str(a.roberta_dir), "device": dev,
                    "n": len(df), "git_commit": commit or None}, open(a.out / "config.yaml", "w"))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
