"""Figures and numbers for alignment_prod.tex, from alignment_prod_per_clip.csv and empathy_confusion.csv (numbers only, no text)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, GRAY, INK, MUT = '#2a78d6', '#eb6834', '#1baf7a', '#c9c8c2', '#1f1f1e', '#6b6a64'
plt.rcParams.update({'font.size': 10, 'font.family': ['Helvetica'], 'axes.edgecolor': MUT, 'axes.labelcolor': INK,
                     'xtick.color': MUT, 'ytick.color': MUT, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})
d = pd.read_csv('alignment_prod_per_clip.csv')
t = d[d.status == 'pass']
checked = d[d.status.isin(['pass', 'fail_start', 'fail_end', 'fail_both'])]

# Fig 1: Whisper edge-check outcome
order = [('pass', 'Passed\n(trimmed)', BLUE), ('fail_start', 'Missing word(s)\nat start', ORANGE),
         ('fail_end', 'Missing word(s)\nat end', ORANGE), ('fail_both', 'Missing at\nstart and end', ORANGE)]
fig, ax = plt.subplots(figsize=(6.5, 3.0))
n = [int((d.status == s).sum()) for s, _, _ in order]
bars = ax.bar(range(len(order)), n, color=[c for _, _, c in order], width=0.6)
for r, v in zip(bars, n):
    ax.annotate(f'{v:,}\n({100 * v / len(checked):.0f}%)', (r.get_x() + r.get_width() / 2, v), xytext=(0, 3),
                textcoords='offset points', ha='center', fontsize=9, color=INK)
ax.set_xticks(range(len(order)), [l for _, l, _ in order])
ax.set_ylabel('Clips')
ax.set_ylim(0, max(n) * 1.25)
ax.grid(axis='y', color='#ebeae6')
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('fig1_edge.pdf')

# Fig 2: audio removed by A at the start and end of the trimmed clips
fig, axs = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
CAP = 5.0  # x-axis range only; A itself has no cap. Clips above it are drawn as one separate bar.
bins = np.arange(0, CAP + 0.01, 0.1)
for ax, col, name, c in [(axs[0], 'cut_start', 'Removed at start (s)', BLUE), (axs[1], 'cut_end', 'Removed at end (s)', AQUA)]:
    ax.hist(t[col][t[col] < CAP], bins=bins, color=c)
    n_over = int((t[col] >= CAP).sum())
    ax.bar(CAP + 0.35, n_over, width=0.3, color=GRAY)
    ax.annotate(f'{n_over}', (CAP + 0.35, n_over), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8, color=INK)
    ax.set_xticks([0, 1, 2, 3, 4, 5, CAP + 0.35], ['0', '1', '2', '3', '4', '5', f'\u2265{CAP:.0f}'])
    ax.set_xlabel(name)
    ax.axvline(t[col].median(), color=INK, lw=1, ls='--')
    ax.annotate(f'median {t[col].median():.2f} s', (t[col].median(), ax.get_ylim()[1] * 0.9), xytext=(4, 0),
                textcoords='offset points', fontsize=9, color=INK)
    ax.grid(axis='y', color='#ebeae6')
    ax.set_axisbelow(True)
axs[0].set_ylabel('Trimmed clips')
fig.tight_layout()
fig.savefig('fig2_cut.pdf')

# Numbers quoted in the tex
q = lambda s: ' / '.join(f'{v:.2f}' for v in s.quantile([0.1, 0.5, 0.9]))
tot = t.cut_start + t.cut_end
print(f"clips {len(d)}; no transcript {(d.status == 'no_transcript').sum()}; with transcript {(d.status != 'no_transcript').sum()}")
print(f"over 30 s skipped {(d.status == 'skip_over30s').sum()}; no_words {(d.status == 'no_words').sum()}; "
      f"not_run {(d.status == 'not_run').sum()}; checked {len(checked)}")
for s, _, _ in order:
    print(f"  {s}: {(d.status == s).sum()} ({100 * (d.status == s).mean() * len(d) / len(checked):.1f}%)")
print(f"failed with 1 missing word at the failing edge(s): "
      f"{((checked.status != 'pass') & (checked.missing_start <= 1) & (checked.missing_end <= 1)).sum()}")
print(f"trimmed {len(t)}; dur before {t.dur.sum() / 3600:.2f} h after {t.new_dur.sum() / 3600:.2f} h")
print(f"cut_start p10/50/90 {q(t.cut_start)}; cut_end {q(t.cut_end)}; total {q(tot)}; "
      f"share of clip {q(tot / t.dur)}")
print(f"cut_start < 0.01 (word at clip start): {(t.cut_start < 0.01).sum()}; cut_end < 0.01: {(t.cut_end < 0.01).sum()}")
print(f"cut_start >= 3 s: {(t.cut_start >= 3).sum()}, >= 5 s: {(t.cut_start >= 5).sum()}, max {t.cut_start.max():.1f}; "
      f"cut_end >= 3 s: {(t.cut_end >= 3).sum()}, >= 5 s: {(t.cut_end >= 5).sum()}, max {t.cut_end.max():.1f}")
print(f"removed > 1 s total: {(tot > 1).sum()}; > 2 s: {(tot > 2).sum()}")
print(f"mean word score median {t.mean_word_score.median():.2f}; clips with >=1 unmatched word {(t.unmatched_words >= 1).sum()}, "
      f">=3 {(t.unmatched_words >= 3).sum()}; mean score < 0.3: {(t.mean_word_score < 0.3).sum()}")

# Fig 3: Whisper CER / WER against the transcript, original clip vs. method A, on the trimmed clips
import os
if os.path.exists('cer_wer.csv'):
    w = pd.read_csv('cer_wer.csv')
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
    for ax, m, name in [(axs[0], 'cer', 'CER'), (axs[1], 'wer', 'WER')]:
        o, a = w[f'{m}_orig'], w[f'{m}_A']
        x = np.arange(2)
        # mean of per-clip error capped at 1: Whisper repetition loops give single-clip CERs above 200
        stats = [np.median, lambda v: np.mean(np.minimum(v, 1))]
        for k, (v_, col, lab) in enumerate([(o, GRAY, 'Original'), (a, BLUE, 'A: trimmed')]):
            v = [f(v_) for f in stats]
            b = ax.bar(x + (k - 0.5) * 0.36, v, width=0.34, color=col, label=lab)
            for r, y in zip(b, v):
                ax.annotate(f'{y:.2f}', (r.get_x() + r.get_width() / 2, y), xytext=(0, 2), textcoords='offset points',
                            ha='center', fontsize=8, color=INK)
        ax.set_xticks(x, ['Median', 'Mean'])
        ax.set_ylabel(name)
        ax.set_title(f'{name}: better {100 * (a < o - 1e-9).mean():.0f}%, same {100 * (abs(a - o) < 1e-9).mean():.0f}%, '
                     f'worse {100 * (a > o + 1e-9).mean():.0f}%', fontsize=9, color=INK)
        ax.grid(axis='y', color='#ebeae6')
        ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=GRAY, label='Original'), Patch(color=BLUE, label='A: trimmed')],
               frameon=False, fontsize=8, ncol=2, loc='lower center')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig('fig3_cer_wer.pdf')
    for m in ['cer', 'wer']:
        o, a = w[f'{m}_orig'], w[f'{m}_A']
        print(f"{m}: n {len(w)} median {o.median():.3f}->{a.median():.3f} mean {o.mean():.3f}->{a.mean():.3f} "
              f"better {(a < o - 1e-9).sum()} same {(abs(a - o) < 1e-9).sum()} worse {(a > o + 1e-9).sum()} "
              f"worse by >0.1 {(a > o + 0.1).sum()} better by >0.1 {(a < o - 0.1).sum()} "
              f"capped mean {o.clip(upper=1).mean():.3f}->{a.clip(upper=1).mean():.3f} >1: {(o > 1).sum()}->{(a > 1).sum()}")

# Fig 5: lexical vs. lexical + openSMILE empathy labels x CSW (counts exported from the two kedi prediction runs)
from sklearn.metrics import ConfusionMatrixDisplay
cm = pd.read_csv('empathy_confusion.csv')
CATS = ['CSW Emp', 'CSW Neu', 'Non-CSW Emp', 'Non-CSW Neu']
y_lex, y_mm = np.repeat(cm.lexical, cm.n), np.repeat(cm.lexical_opensmile, cm.n)
fig, ax = plt.subplots(figsize=(4.6, 4.2))
disp = ConfusionMatrixDisplay.from_predictions(y_lex, y_mm, labels=CATS, values_format='d', cmap='Blues',
                                               colorbar=False, ax=ax, text_kw={'fontsize': 8})
N = cm.n.sum()
for (i, j), t_ in np.ndenumerate(disp.text_):  # count and % of all clips in each cell
    k = int(disp.confusion_matrix[i, j])
    t_.set_text(f'{k:,}\n({100 * k / N:.1f}%)')
ax.set_ylabel('Lexical')
ax.set_xlabel('Lexical + openSMILE')
ax.tick_params(labelsize=8)
ax.tick_params(axis='x', labelrotation=30)
plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
fig.tight_layout()
fig.savefig('fig5_confusion.pdf')
agree = cm[cm.lexical == cm.lexical_opensmile].n.sum() / cm.n.sum()
print(f"confusion: n {cm.n.sum()}, same 4-category label {agree:.3f}")
