"""Acoustic features for the empathy classifier, on the re-cut (method A) MaSaC clips.

Reproduces the lab's two Colab notebooks (notebooks/opensmile_feature_extraction.ipynb,
notebooks/extract_praat_features.ipynb) on kedi:
  1. openSMILE IS09_emotion (384 functionals): SMILExtract -C config/is09-13/IS09_emotion.conf
     -instname <utt>.wav -csvoutput ...  (same call as the notebook; ';'-separated, columns name;frameTime;...)
  2. Praat (parselmouth): mean intensity (To Intensity 100 Hz, Get mean "energy") and local jitter
     (To PointProcess (periodic, cc) 75-600 Hz; Get jitter (local) 0 0 0.0001 0.02 1.3).
     Deviation from the notebook: a clip that fails gets NaN (the notebook silently wrote 0).

Clips: manifest rows with trim_available == 1 (wav/<utt>_aligned.wav in the re-cut run).
Outputs in --out: per_clip/<utt>.csv (openSMILE, one row each; resumable), opensmile_is09.csv
(';'-separated, all clips, name = '<utt>.wav' like the old Drive CSVs), praat.csv, failures.txt, config.yaml.
"""
import argparse
import getpass
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LOCAL = Path(os.environ.get("LOCAL_SP", f"/local/speech/users/{getpass.getuser()}"))
SHARED = Path("/local/speech/users/sp4050")
RUN = "outputs/align_prod/20261206-2006_masac_full"


def find(rel):
    for root in (LOCAL, SHARED):
        if (root / rel).exists():
            return root / rel
    raise FileNotFoundError(rel)


def smile_one(smilextract, config, wav, utt, out_csv):
    if out_csv.exists() and out_csv.stat().st_size > 0:
        return utt, None
    tmp = out_csv.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    r = subprocess.run([smilextract, "-C", config, "-I", wav, "-l", "1", "-instname", f"{utt}.wav",
                        "-csvoutput", str(tmp), "-appendcsv", "0"], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        return utt, (r.stderr or r.stdout).strip()[-500:]
    tmp.rename(out_csv)
    return utt, None


def praat_one(wav):
    import parselmouth
    from parselmouth.praat import call
    try:
        snd = parselmouth.Sound(wav)
        mean_int = call(snd.to_intensity(100), "Get mean", 0, 0, "energy")
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 600)
        jitter = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        return mean_int, jitter, None
    except Exception as e:  # noqa: BLE001
        return np.nan, np.nan, str(e)[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None, help=f"re-cut run dir (default: {RUN})")
    ap.add_argument("--smilextract", required=True, help="path to the SMILExtract binary")
    ap.add_argument("--config", required=True, help="path to config/is09-13/IS09_emotion.conf")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N clips only (testing)")
    ap.add_argument("--skip-praat", action="store_true")
    a = ap.parse_args()

    run = a.run or find(RUN)
    man = pd.read_csv(run / "manifest.csv")
    clips = man[man.trim_available == 1].reset_index(drop=True)
    if a.limit:
        clips = clips.head(a.limit)
    wavs = [str(p if Path(p).is_absolute() else run / p) for p in clips.trimmed_wav]
    utts = clips.utterance_id.tolist()

    out = a.out
    (out / "per_clip").mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    smile_ver = subprocess.run([a.smilextract, "-h"], capture_output=True, text=True)
    ver = next((l.strip() for l in (smile_ver.stdout + smile_ver.stderr).splitlines()
                if "version" in l.lower()), "")
    yaml.safe_dump({"run": str(run), "n_clips": len(utts), "smilextract": a.smilextract,
                    "smile_version": ver, "config": a.config, "git_commit": commit,
                    "praat": {"intensity_pitch_floor": 100, "pp_range": [75, 600],
                              "jitter_args": [0, 0, 0.0001, 0.02, 1.3]}},
                   open(out / "config.yaml", "w"), sort_keys=False)

    fails = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(smile_one, a.smilextract, a.config, w, u, out / "per_clip" / f"{u}.csv")
                for w, u in zip(wavs, utts)]
        for i, f in enumerate(as_completed(futs), 1):
            u, err = f.result()
            if err:
                fails.append(f"opensmile\t{u}\t{err}")
            if i % 500 == 0:
                print(f"openSMILE {i}/{len(futs)}", flush=True)

    parts = [pd.read_csv(out / "per_clip" / f"{u}.csv", sep=";") for u in utts
             if (out / "per_clip" / f"{u}.csv").exists()]
    smile = pd.concat(parts, ignore_index=True)
    smile["name"] = smile["name"].str.strip("'")
    smile.to_csv(out / "opensmile_is09.csv", sep=";", index=False)
    print(f"opensmile_is09.csv: {smile.shape[0]} rows x {smile.shape[1]} cols "
          f"({smile.shape[1] - 2} features)")

    if not a.skip_praat:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(praat_one, wavs, chunksize=16))
        praat = pd.DataFrame({"name": [f"{u}.wav" for u in utts],
                              "mean_intensity": [r[0] for r in res], "jitter": [r[1] for r in res]})
        praat.to_csv(out / "praat.csv", index=False)
        fails += [f"praat\t{u}\t{r[2]}" for u, r in zip(utts, res) if r[2]]
        print(f"praat.csv: {len(praat)} rows; NaN intensity {praat.mean_intensity.isna().sum()}, "
              f"NaN jitter {praat.jitter.isna().sum()}")

    (out / "failures.txt").write_text("\n".join(fails) + ("\n" if fails else ""))
    print(f"failures: {len(fails)}")


if __name__ == "__main__":
    main()
