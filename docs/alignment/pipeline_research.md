# Cutting MaSaC Hinglish clips to exactly their line: pipeline research, evaluation design, prototype

> **Status (2026-11-23): method J is set aside.** On the clips it is no better than A (median CER 0.203 vs 0.190; cuts within 50 ms of A's), and on reassembled conversations it ties C. The script was removed from the repo; a copy is kept with the run on kedi (`outputs/align/20261123-1500_J_joint/code/realign_joint.py`). The clip filter (§3) and the evaluation design (§2) do not depend on J and remain open ideas.

2026-11-23. Scope: use case 1 (trim utterance clips that already contain every word) and use case 2 (re-cut from the reassembled conversation). Builds on `docs/alignment/alignment_methods.tex` (methods A, B, C) and `docs/transcript_methods/transcript_methods.tex`.

**What is verified and what is not.** Prototype numbers in §5 were measured on kedi on the 100 listening clips. Every judgment about other tools (NeMo, MFA, WhisperX, pyannote, Silero, Demucs, laughter detectors) comes from the literature and documentation, not from runs here: none of them is installed and the rules forbid installing them. No new cut has been listened to. The labelling-time estimates in §2 are estimates.

---

## Executive summary

- **Recommendation: keep MMS_FA, but stop aligning a line alone.** Align it *jointly with its neighbours' transcripts* on the reassembled conversation (J), so neighbouring speech is claimed by its own words. Use J's flags as the use-case-1 filter and cut use-case-1 clips inside the original clip. Swapping the aligner (NeMo, MFA, WhisperX, IndicWav2Vec) does not address the observed failures, which come from forced placement and wrong transcripts, not from the acoustic model.
- **Use case 1 (filter, then trim)** keeps **59 / 100** clips. It rejects 14 of the 16 known boundary-error clips and 9 of the 13 transcript-problem clips. On the 59 kept, trimming reduces clips with extra speech (Whisper insertion rate > 0.15) from 11 to 3 and leaves clips with missing words at 3. J's cut is within 50 ms of A's on almost all kept clips: for use case 1 the gain is the **filter**, not a better cut.
- **Use case 2 (J on the reassembled conversation)** matches C overall (median CER 0.167 for both; clips > 0.3: 22 vs 22) and fixes three of C's failures (50, 61, 89). It flags 32, 53 and 83 as unusable instead of cutting them silently. It recovers **9 more** clips that use case 1 rejected (total 68 / 100). It is worse than C on 86 and adds extra speech on 58 and 95.
- **Laugh track is rare at the clip edges** (AST: laughter in the first or last second of 3 / 100 original clips). Background **music under the line** is common (40 / 100 clips have a music window, many also scored as speech), and trimming cannot remove it. Handle it by filtering (`under_bed`), not by source separation.
- **Evaluation: one primary measure.** A method-blind gold set of **60 clips** labelled on the reassembled conversation with **four points per clip** (line start/end + nearest foreign event before/after) and a status label. The score is the **boundary acceptance rate**: a cut passes if each edge lies between the line and the nearest foreign audio (±τ). About 3 h of labelling. Diagnostics: Whisper deletion/insertion rates and AST non-speech seconds, both to be validated against the gold.
- Nothing has been listened to. All prototype numbers are Whisper/AST proxies with known blind spots.

---

## 1. Diagnosis: what limits A and C

1. **The aligner sees one transcript alone.** MMS_FA gives every transcript word a place, and nothing else in the window "owns" the neighbouring speech. So the first and last words stretch over the previous or next speaker (A keeps extra speech; 61, 89, 53 under C), or the whole line moves onto a neighbour inside the ±5 s window (32, 50, 83, 86 under C). This is a problem of the decoding graph, not of the acoustic model: a better acoustic model (NeMo, IndicWav2Vec, WhisperX's wav2vec2) still forces every word somewhere.
2. **The free `<star>` compresses edge words.** `<star>` costs 0 per frame, so first and last words shrink to their best-fitting frames. Pricing it made words stretch instead (realign_star.py). Neither setting yields a good *acoustic* boundary. Cut boundaries should therefore be limited by *what is outside the line* (the neighbours' words, non-speech events), not taken directly from the edge of one word.
3. **Wrong transcripts look like boundary errors.** 13 of the 29 flagged clips are transcript problems. With a wrong transcript, the aligner and the CER both fail, and no cutting rule can fix them. They have to be *filtered*, and the filter needs a signal that separates "words missing" (deletions), "extra audio" (insertions) and "different words" (substitutions).
4. **Non-speech extra audio is invisible to the current check.** Whisper does not transcribe laughter or music, so CER cannot penalise them. MMS cannot see them either (a–z, blank, star only).
5. **The clips have strong structure that nobody uses yet.** Clips look like contiguous turn timestamps padded ~0.22 s on both sides, and neighbouring clips overlap by 430–450 ms. So the first ~0.2 s of a clip often holds the previous speaker's last syllable, and the last ~0.2 s the next speaker's first one. Since we have the neighbours' transcripts, the neighbours' words can claim that audio.

---

## 2. Evaluation design (one primary measure, two diagnostics)

### 2.1 Critique of "~20 hand-labelled start/end points"

The idea is right: ground truth must come from audio, labelled once, independent of any method and of the transcript. Three changes make it usable:

- **One boundary per edge is not enough.** A cut that starts 150 ms before the line can be fine (room tone) or bad (it contains the previous speaker's "haan" or a laugh). A single gold start cannot tell these apart, so a pure time error penalises harmless silence and can miss short intrusions. **Label two boundaries per edge**: the line's own first sound (inner bound) and the end of the nearest foreign event before it (outer bound). The same applies at the end. A cut is correct when each cut point lies between its inner and outer bound. This penalises missing line audio and included foreign audio (speech or non-speech) with one rule, and it does not penalise silence padding.
- **Label on the reassembled conversation, not on the clip, and not on method outputs.** Labelling a ±5 s window of the reassembled conversation around the clip serves both use cases (for use case 1 the same labels also say whether the line lies entirely inside the clip). Because the labels do not depend on any method's output, every future method can be scored automatically against them. A "which version is best" listening sheet cannot be reused this way.
- **20 clips is too few to separate methods.** With 20 clips a pass rate has a 95 % interval of about ±20 points. Use **60 clips** (§2.4), paired across methods, compared with McNemar's test.

### 2.2 What a human labels (per clip, in Praat, one TextGrid point tier, pre-filled)

Window: the reassembled conversation from clip start − 5 s to clip end + 5 s (`00b_Timeline_*`, already on disk for the 100). A script pre-fills the four points at the original clip's edges (not at any method's cut, which would bias the labels towards it) so that the labeller moves points instead of creating them; the labeller sees the transcript and the speaker name.

| Mark | Meaning |
|---|---|
| `L_s` | first audible sound of the target line (onset of the first phone, including a word-initial breathy onset, excluding an inhale before it) |
| `L_e` | last audible sound of the target line (include a final fricative or vowel release) |
| `F_s` | end of the last *foreign* event before `L_s`: other-speaker speech, laughter or laugh track, music, applause, effect. If only silence or room tone lies between, `F_s` is that event's end. If a foreign event runs into the line, `F_s = L_s`. If there is nothing within the window, the window start. |
| `F_e` | start of the first foreign event after `L_e` (same rules) |

Plus one categorical field, `status`: `ok` / `transcript_wrong` (the audio says something materially different; still mark where the speaker's turn is) / `line_incomplete` (part of the line is not in the conversation at all, e.g. 03, 56) / `under_bed` (laughter or music continues *under* the line: no cut can remove it) / `unusable`. Optional: the type of each foreign event (`speech`, `laugh`, `music`, `other`), for breaking failures down.

Time: on a 10–20 s window with pre-filled points, roughly 2–3 minutes per clip for someone who speaks Hindi and knows Praat (our estimate, not measured). 60 clips ≈ 2.5–3 h. A second labeller on 15 of them (~45 min) measures agreement, which fixes the tolerance τ.

### 2.3 The primary measure: boundary acceptance rate

For a cut `[c_s, c_e]` (in conversation time) and tolerance τ:

    pass  ⇔  F_s − τ ≤ c_s ≤ L_s + τ   and   L_e − τ ≤ c_e ≤ F_e + τ

**Primary number: the fraction of gold clips that pass**, with its Wilson 95 % interval, reported separately for use case 1 (clips judged usable for it) and use case 2. Start with τ = 50 ms, and set it to the measured inter-labeller agreement (90th percentile of |difference|) once the second labelling is done. For use case 1 the cut cannot go outside the clip. A clip whose `[L_s, L_e]` is not inside the clip should be *rejected* by the pipeline; a pass for it means "rejected", so filtering is scored by the same measure.

Report, with the pass rate, the two failure amounts it is built from: **missed line audio** = max(0, c_s − L_s) + max(0, L_e − c_e), and **foreign audio** = max(0, F_s − c_s) + max(0, c_e − F_e), in ms (medians and the number of clips with > τ). They show which way a method fails (A over-trims, C under-trims) and are not separate scores.

Robustness to wrong transcripts: the gold is defined by audio and the speaker's turn, so it does not depend on whether the transcript is right. `transcript_wrong` clips are scored like the others for boundaries, and the transcript filter is scored separately as a classifier (precision and recall of its flag against `status`).

### 2.4 Which 60 clips

- 30 from the 100 listening clips: all 16 boundary-error clips and all 13 transcript-problem clips from Appendix A.1 of the transcript report, plus 1 more at random (they are where methods disagree).
- 30 drawn at random from the 9,078 utterance clips (only those with a transcript row), because the use-case-1 filter runs on the whole pool and the listening 100 is a curated subset. This half estimates the yield and the pass rate on what we will actually use.
- Freeze the list before running new methods. Do not tune thresholds on these 60; tune on the other 70 listening clips.

### 2.5 Two automatic diagnostics (validated against the gold, not substitutes for it)

1. **Edge deletion / insertion rates** (Whisper-large-v3 vs transcript, character level after the existing normalisation). Deletions measure missing line words; insertions measure extra *speech*. Blind to non-speech and to clipped phones, and confounded by wrong transcripts. Report it only on clips that pass the transcript filter.
2. **Non-speech event seconds** (AST AudioSet tagger, 1 s windows, hop 0.25 s; seconds covered by windows with laughter ≥ 0.3 or music ≥ 0.5). Catches laugh track and music that CER cannot see. Coarse in time (1 s windows) and uncalibrated on this data.

Validation once the gold exists: Spearman correlation of insertion rate and of event seconds with gold foreign ms; of deletion rate with gold missed ms; and the area under the ROC curve of each for predicting a failed cut. If a diagnostic does not separate pass from fail (AUC < 0.75), stop reporting it.

---

## 3. Recommended pipelines

Both use cases share one alignment step: **joint alignment on the reassembled conversation** (J, §5). Use case 1 restricts the cut to the original clip; use case 2 does not.

### 3.1 Use case 1: filter, then trim (first priority)

| Stage | What | Model | Why |
|---|---|---|---|
| 0. Rebuild | Reassemble each conversation from its utterance clips (method C's de-duplication) and record each clip's position | none (cross-correlation) | Needed only to see the neighbours' audio and words; the output audio still comes from the original clip |
| 1. Joint align | Align `<star>` prev-line `<star>` line `<star>` next-line `<star>` over [previous clip start, next clip end]. Drop a neighbour's text (→ `<star>`) if it does not fit its audio (mean word score < 0.3 or ≥ 3 words below 0.05), then re-align | MMS_FA (uroman romanization) | Neighbour speech is claimed by the neighbour's words, so the target's edge words cannot stretch over it; a neighbour with a wrong transcript cannot steal the target's edges |
| 2. Completeness filter | Reject the clip if the line's aligned span extends > 0.15 s outside the clip (`line_outside_clip`), or ≥ 3 target words score < 0.05 (`unmatched_words`) | from stage 1 | These clips are missing words; they go to use case 2 |
| 3. Transcript filter | Whisper-large-v3 (existing mixed-script prompt) on the trimmed cut; reject if normalised CER > 0.3 (`cer_high`). Inspect the deletion / insertion / substitution split of rejected clips: substitution-dominated = transcript wrong (fix or drop), deletion-dominated = words missing (use case 2), insertion-dominated = extra speech left in (cut problem) | Whisper-large-v3 + uroman | Wrong transcripts cannot be cut correctly; Whisper is the only independent read of the audio we have. The threshold is the transcript report's |
| 4. Trim | Cut [first word − 0.1 s, last word + 0.1 s], clamped to never cross the previous line's last word or the next line's first word, inside the clip, and always dropping the clip's last 50 ms (codec glitch) | — | Removes neighbour speech and edge noise; can only remove audio |
| 5. Non-speech check | AST over the kept cut; drop the clip (`under_bed`) if laughter or music covers > 0.5 s of it | AST (AudioSet) | The cut cannot remove a laugh track or music under the line, and separation would add artifacts |
| 6. Spot check | Listen to a random 10 % of kept clips, and to all clips that stage 4 shortened by > 1 s | human | The aligner's edge words are still compressed by the free `<star>` (§1.2) |

The prototype in §5 implements stages 0–4; stage 5 (AST bed filter) was measured but not applied as a filter. Stages 2, 3 and 5 are filters; together they implement the mentor's "filter, then post-process". Yield on the 100 is in §5.

### 3.2 Use case 2: re-cut from the reassembled conversation (second priority)

Same stages 0–1 and 3, with the cut taken from the reassembled conversation (J-conv) instead of being clipped to the original clip. Differences:

- The window must contain the missing words. They are in the neighbouring clip's audio (that is where the original cut put them), which the joint window [previous clip start, next clip end] always includes. C's ±5 s window is not needed, and it is what let C's line move onto a neighbour.
- **Reject** instead of cutting when: fewer than 50 % of the line's aligned span lies inside the original clip (`drift`); ≥ 3 words score < 0.05 (the line audio is not in the conversation, as in 03 and 56); the line's mean word score is < 0.3 (86 in §5); or the line touches the conversation's start or end. Listen to every cut that is > 2 s longer than the original clip.
- The cut crosses a join of two utterance clips, so it contains a spliced boundary of two separately encoded clips. These joins are inaudible in most cases but should be part of the listening check.
- Use case 2 cannot recover a line whose words are in no clip (03, 56). Those need the original conversation audio (option 3 in the alignment report).

---

## 4. Candidate comparison

Hinglish handling: MaSaC's transcripts are romanized (Latin script for both Hindi and English words). An aligner that needs Devanagari requires transliteration of the Hindi words *and* phonetic Devanagari spellings for the English ones (IndicXlit output, transcript (C) in the folders, could serve), which adds a source of error.

| Candidate | What it would do here | Roman / Devanagari | Noise, laughter, other speakers | Cost and availability on kedi | Verdict |
|---|---|---|---|---|---|
| **MMS_FA** (torchaudio, current) | CTC acoustic model + Viterbi | uroman romanization: any script in, a–z out. Fits romanized Hinglish directly | No noise or speaker notion; free `<star>` only | Installed, 1.2 GB, fast | **Keep as the acoustic model**; change the decoding graph (joint alignment) |
| **Joint / neighbour-aware forced alignment** (this report, J) | Align prev + target + next transcripts together on the reassembled conversation | as MMS | Neighbour speech is claimed by its own transcript; untranscribed or mismatched neighbours fall back to `<star>` | No new dependencies (≈20 lines) | **Recommended core change** (§5) |
| **CTC segmentation** (Kürzinger et al. 2020; `ctc-segmentation` package) | Places many utterances in long audio with a per-utterance confidence; designed for re-cutting corpora | any CTC model, so MMS emissions work | Confidence score per utterance flags lines whose audio is not there | `pip install ctc-segmentation` (not installed) | Same idea as J for use case 2, plus a principled confidence. Worth trying if J's flags prove weak |
| **NeMo Forced Aligner** (Rastorgueva et al. 2023) | Viterbi on NeMo CTC models; token, word and segment times | Hindi NeMo models use Devanagari; no Hinglish model; English words need transliteration | Same forced-placement problem | Full NeMo install, large | No gain for our failure modes |
| **Montreal Forced Aligner** (McAuliffe et al. 2017) | GMM-HMM aligner with pronunciation lexicon | Needs a Hinglish lexicon + G2P that does not exist | GMMs degrade under laugh track and music | conda install, lexicon work | Not recommended |
| **WhisperX** (Bain et al. 2023) | VAD → Whisper → wav2vec2 forced alignment | Alignment model per language (Hindi: Devanagari); mixed-script Whisper output must be realigned | VAD helps with long audio; alignment is ordinary CTC forced alignment | pip install, pyannote dependency | Adds nothing over MMS + our transcripts; its transcript is not our reference |
| **Whisper word timestamps** (cross-attention DTW) | Word times straight from Whisper | Mixed-script output, weak on Hinglish (CER 0.2 median here) | Hallucinates on non-speech; timestamps known to be off by up to hundreds of ms; CrisperWhisper (Wagner et al. 2024) improves this | Installed (large-v3) | Keep for the *transcript check*, not for boundaries |
| **IndicWav2Vec / AI4Bharat Hindi CTC** (Javed et al. 2022) | Better Hindi acoustic model to drop into the same aligner | Devanagari only; English words must be transliterated | Trained on more varied Indian speech than MMS; no non-speech model | transformers-loadable weights (download only) | Candidate replacement for MMS *if* the gold set shows acoustic errors (words placed inside the line wrongly). Not the current bottleneck |
| **Silero VAD** | Frame-level speech vs non-speech | language-independent | Often fires on laughter; no speaker notion | torch.hub git fetch or pip (not installed) | Optional, to snap a cut to the nearest silence; does not solve the main failures |
| **pyannote segmentation-3.0 / diarization-3.1** (Bredin 2023; Plaquet & Bredin 2023) | Frame-level speaker-change and overlap detection | language-independent | Detects overlapped speech; ~0.2 s edge intrusions are near its resolution | pip install + gated HF weights | Optional use-case-1 check for an extra speaker at the edges when the neighbour has no transcript |
| **Speaker embeddings** (ECAPA-TDNN, WavLM-SV) | Compare edge audio with the line's voice | language-independent | Unreliable below ~1 s of speech; edge intrusions are 0.2–0.5 s | WavLM-SV already cached | Not for edges; possibly a clip-level check that the clip's main voice is the labelled speaker |
| **AudioSet taggers** (PANNs, AST, BEATs) | Laughter, music, applause per window | n/a | The only candidates that see laugh track and music | AST: transformers, 350 MB, tested here. PANNs SED gives frame-level output but needs `panns_inference` | **Use AST** for the non-speech check and diagnostic; PANNs or Gillick et al. (2021) if finer timing is needed |
| **Laughter detector** (Gillick et al. 2021) | Frame-level laughter in noisy audio | n/a | Built for noisy, uncontrolled audio | repo clone (not allowed here) | Better laugh timing than AST if laughter edges matter |
| **Source separation** (HTDemucs, Rouard et al. 2023; dialogue/music/effects "cocktail fork", Petermann et al. 2022) | Remove laugh track or music under the line | n/a | Removes beds that cannot be trimmed | pip install; GPU | **Do not use for TTS data**: separation artifacts change the voice quality we measure. Drop `under_bed` clips instead (use case 1 has enough clips to afford it) |

---

## 5. Prototype: joint alignment (J) on the 100 clips

Code: `scripts/realign_joint.py` (new; imports `realign.py`'s aligner, Whisper and CER unchanged). Run: `/local/speech/users/sp4050/outputs/align/20261123-1500_J_joint/` on kedi (GPU 3; ~45 min for 100 clips, most of it AST). Files: `alignments.csv` (per clip: spans, flags, Whisper text, del/ins/CER for orig, A, C, J-trim, J-conv; AST event seconds and durations), `rows.jsonl`, `words.jsonl` (all aligned words including the neighbours'), `ast_windows.jsonl`, and `<folder>/J_trim.wav` (44.1 kHz stereo, cut from the original clip) and `<folder>/J_conv.wav` (cut from the reassembled conversation). The A and C numbers use those runs' stored Whisper transcripts (`20261118-A_trim`, `20261123-C_timeline`), with the same Whisper settings as J. Deletion/insertion rates are character-level edits per reference character after `realign.cer_norm`, and reproduce the counts in the brief (orig 20/25, A 7/27, C 13/17).

What J does: window = [previous clip start, next clip end] on the reassembled conversation; text = `* prev * target * next *`; a neighbour without a transcript row, or whose words fit poorly (mean score < 0.3 or ≥ 3 words < 0.05, judged in a first pass), is replaced by `*` and the window re-aligned. The neighbour text was kept for 40 of 56 transcribed previous clips and 50 of 66 transcribed next clips. The gate was added after the first smoke run: on clip 02 the previous line's transcript did not fit its audio, its squeezed words took the first 0.8 s of the target line, and CER rose from 0.24 to 0.31.

### 5.1 All 100 clips

| Method | median CER | CER > 0.3 | ins > 0.15 | del > 0.15 | median del | median ins | median dur (s) | AST event s (total) | clips with ≥ 0.5 s event |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.214 | 38 | 20 | 25 | 0.035 | 0.053 | 5.59 | 115.8 | 48 |
| A (trim) | 0.190 | 28 | 7 | 27 | 0.043 | 0.041 | 4.25 | 72.8 | 35 |
| C (reassembled, ±5 s) | 0.167 | 22 | 13 | 17 | 0.027 | 0.050 | 4.83 | 78.0 | 38 |
| **J-trim** (use case 1 cut) | 0.203 | 29 | 7 | 28 | 0.045 | 0.042 | 4.27 | 79.5 | 38 |
| **J-conv** (use case 2 cut) | 0.167 | 22 | 11 | 18 | 0.026 | 0.048 | 4.69 | 88.2 | 37 |

Means of the insertion rate are not reported: Whisper loops on 42 and 83 (CER 3.2 and 19.9) and those two clips dominate the mean.

Unfiltered, J-trim ≈ A and J-conv ≈ C. Per clip (CER change > 0.05): J-conv vs C is better on 8 (6, 16, 49, **50**, **61**, 81, 84, **89**) and worse on 8 (11, 35, 58, 68, 71, 83, 85, 86). Of C's known failures, J fixes 50 (0.88 → 0.32), 61 and 89 (0.41 → 0.22). It flags 32 (`drift`/`no_overlap`), 53 and 83 (`unmatched_words`) and so rejects them instead of cutting them silently. It does not fix 86 (0.53 → 1.35). Both neighbours' transcripts were gated out, so nothing stopped the line (mean word score 0.17) from stretching over 11 s. A rule found after the run, not tested as a filter: reject use-case-2 cuts whose line mean word score is < 0.3 (10 clips: 03, 37, 42, 50, 53, 56, 69, 83, 85, 86, none of them in the use-case-1 kept set) or that are > 2 s longer than the original clip (12, 16, 53, 86, 95). 42 and 83 are Whisper loops on both C and J.

### 5.2 Use case 1: filter, then trim

Filter = no flag among `line_outside_clip`, `drift`, `unmatched_words`, `cer_high` (Whisper CER of the J-trim cut > 0.3). **59 / 100 kept.**

- Rejected: 14 of 16 boundary-error clips (kept: 06, where trimming removes the extra speech at both ends and CER falls 0.85 → 0.12, and 30) and 9 of 13 transcript-problem clips (kept: 31, 46, 59, 67, all "word errors in transcript" with small mismatch).
- `line_outside_clip` alone flags 21 clips (2, 12, 14, 16, 24, 25, 26, 32, 45, 49, 53, 58, 66, 71, 72, 82, 86, 87, 91, 95, 97), including the clips with missing starts (12, 14, 25) that A cannot fix. This flag uses no Whisper.

On the 59 kept clips:

| Cut | ins > 0.15 | del > 0.15 | median del | median ins | median CER | AST clips ≥ 0.5 s event |
|---|---|---|---|---|---|---|
| original clip | 11 | 3 | 0.017 | 0.054 | 0.127 | 27 |
| A | 3 | 4 | 0.016 | 0.038 | 0.121 | 22 |
| C | 4 | 4 | 0.015 | 0.038 | 0.120 | 23 |
| **J-trim** | 3 | 3 | 0.014 | 0.038 | 0.115 | 22 |

Caveat: "CER > 0.3" is 0 for every cut on this subset partly by construction, since `cer_high` is one of the filters. Insertion and deletion counts are not filtered directly. J-trim's start differs from A's by > 50 ms on 3 of 59 kept clips and its end on 6. Trimming removes most extra speech, and the cut method hardly matters once the bad clips are filtered out.

### 5.3 Use case 2: recovering rejected clips

Of the 41 rejected clips, 18 have no `drift` / `unmatched_words` flag (the line is in the conversation). Of those, **9 get a J-conv cut with CER ≤ 0.3** (02, 14, 24, 25, 45, 49, 72, 82, 91). For example, 14: deletions 0.40 → 0.00, CER 0.50 → 0.05; 25: CER 0.51 → 0.09. Use cases 1 + 2 together: **68 / 100**. J-conv adds extra speech on 58 and 95 (insertions 0.04 → 0.39 and 0 → 0.22) and on 86. These would fail the gold check and show that use-case-2 cuts need listening.

### 5.4 What the AST diagnostic showed

- Laughter (≥ 0.3) appears in any 1-s window of only 10 / 100 original clips, and in the first or last window of 3. After J-trim: 6 clips, none at the edges. If AST is reliable here, the laugh track is not a major source of extra audio at the edges. (Laughter far in the background may be scored low; unverified.)
- Music (≥ 0.5) appears in 40 / 100 original clips, and 70 of the 197 flagged windows also have speech ≥ 0.5: music under the line, which no cut removes. Trimming lowers event seconds mostly by shortening the clip.
- So as a cut-quality measure, AST event seconds are weak; as a **filter for beds under the line**, the same detector is useful. This is why §2 keeps it only as a secondary diagnostic.


---

## 6. Risks and open questions

- **No gold labels yet.** All numbers in §5 are proxies (Whisper CER split, AST). J's pass rate against the gold standard of §2 is unknown. Priority: label the 60 clips before changing the pipeline further.
- **Edge-word compression remains.** J fixes *what* the line can stretch over, not *where inside its own audio* the first and last words are placed. With the free `<star>`, a quiet first syllable or a trailing fricative can still be cut. The fixed 0.1 s pad is a guess. Once the gold exists, measure the signed error of the first/last word against `L_s`/`L_e` and set the pad to cover its 90th percentile, still clamped by the neighbours.
- **Neighbour transcripts are noisy too.** The gate (mean score < 0.3 → `<star>`) was set by inspecting one clip (02, where the previous line's words were squeezed into the target's start). Its threshold is untested beyond that; tune it on the 70 non-gold listening clips.
- **Untranscribed neighbours** (2,600 of 9,078 clips have no transcript row) give no protection: J reduces to a `<star>`, i.e. to A or C on that side. pyannote's speaker-change detection would be the next tool for that side.
- **Whisper as transcript filter** is weak on Hinglish (median CER 0.2 even on good clips) and hallucinates (42, 97). Some correct clips will be rejected. Acceptable for use case 1, where the pool is large.
- **AST thresholds** (laughter 0.3, music 0.5, 1 s windows) are not calibrated on MaSaC. Laughter in AudioSet is mostly foreground laughter; a distant studio laugh track may score low.
- **The 100 listening clips are not representative** of the pool (curated, about one third flagged). Yield estimates from them are rough.
- **The clip-boundary structure** (contiguous turn timestamps padded ~0.22 s) is still a hypothesis. If confirmed, it gives a strong prior for use case 1 (drop ~0.2 s at each end when a neighbour speaks immediately) that needs no aligner at all; it is cheap to test on the gold set.

Open questions for the team: (1) Is a clip with a laugh track *under* the line acceptable for TTS steering, or must it be dropped? (2) What is the minimum number of use-case-1 clips needed before use case 2 is worth its extra risk? (3) Will the authors still answer a request for the original conversation audio?

---

## 7. References

1. Bedi, Kumar, Akhtar, Chakraborty. Multi-modal sarcasm detection and humor classification in code-mixed conversations (MaSaC). IEEE Trans. Affective Computing, 2021. https://github.com/LCS2-IIITD/MSH-COMICS
2. Pratap et al. Scaling Speech Technology to 1,000+ Languages (MMS). JMLR 2024. https://arxiv.org/abs/2305.13516
3. torchaudio multilingual forced alignment tutorial (MMS_FA, `<star>`). https://pytorch.org/audio/stable/tutorials/forced_alignment_for_multilingual_data_tutorial.html
4. Kürzinger, Winkelbauer, Li, Watzel, Rigoll. CTC-Segmentation of Large Corpora for German End-to-end Speech Recognition. SPECOM 2020. https://arxiv.org/abs/2007.09127 ; code https://github.com/cornerfarmer/ctc_segmentation
5. Rastorgueva, Lavrukhin, Ginsburg. NeMo Forced Aligner and its application to word alignment for subtitle generation. Interspeech 2023. https://www.isca-archive.org/interspeech_2023/rastorgueva23_interspeech.pdf ; docs https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/main/tools/nemo_forced_aligner.html
6. McAuliffe, Socolof, Mihuc, Wagner, Sonderegger. Montreal Forced Aligner. Interspeech 2017. https://montreal-forced-aligner.readthedocs.io
7. Bain, Huh, Han, Zisserman. WhisperX: Time-Accurate Speech Transcription of Long-Form Audio. Interspeech 2023. https://arxiv.org/abs/2303.00747
8. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). ICML 2023. https://arxiv.org/abs/2212.04356
9. Wagner et al. CrisperWhisper: Accurate Timestamps on Verbatim Speech Transcriptions. Interspeech 2024. https://arxiv.org/abs/2408.16589
10. Javed et al. Towards Building ASR Systems for the Next Billion Users (IndicWav2Vec). AAAI 2022. https://arxiv.org/abs/2111.03945
11. Silero VAD. https://github.com/snakers4/silero-vad
12. Bredin. pyannote.audio 2.1 speaker diarization pipeline. Interspeech 2023. https://github.com/pyannote/pyannote-audio ; Plaquet & Bredin. Powerset multi-class cross entropy loss for neural speaker diarization. Interspeech 2023. https://arxiv.org/abs/2310.13025
13. Desplanques, Thienpondt, Demuynck. ECAPA-TDNN. Interspeech 2020. https://arxiv.org/abs/2005.07143 ; Chen et al. WavLM. IEEE JSTSP 2022. https://arxiv.org/abs/2110.13900
14. Kong et al. PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. IEEE/ACM TASLP 2020. https://arxiv.org/abs/1912.10211
15. Gong, Chung, Glass. AST: Audio Spectrogram Transformer. Interspeech 2021. https://arxiv.org/abs/2104.01778 ; checkpoint https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593
16. Chen et al. BEATs: Audio Pre-Training with Acoustic Tokenizers. ICML 2023. https://arxiv.org/abs/2212.09058
17. Gillick, Deng, Ryokai, Bamman. Robust Laughter Detection in Noisy Environments. Interspeech 2021. https://www.isca-archive.org/interspeech_2021/gillick21_interspeech.html ; code https://github.com/jrgillick/laughter-detection
18. Rouard, Massa, Défossez. Hybrid Transformers for Music Source Separation (HTDemucs). ICASSP 2023. https://arxiv.org/abs/2211.08553
19. Petermann, Wichern, Wisdom, Le Roux. The Cocktail Fork Problem: Three-Stem Audio Separation for Real-World Soundtracks. ICASSP 2022. https://arxiv.org/abs/2110.09958
20. Hermjakob, May, Knight. uroman. ACL 2018 demos. https://github.com/isi-nlp/uroman
