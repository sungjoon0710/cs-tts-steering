"""Summary figures for alignment_methods.tex, from alignment_per_utterance.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, GRAY, INK, MUT = '#2a78d6', '#eb6834', '#1baf7a', '#c9c8c2', '#1f1f1e', '#6b6a64'
plt.rcParams.update({'font.size': 10, 'font.family': ['Helvetica'], 'axes.edgecolor': MUT, 'axes.labelcolor': INK,
                     'xtick.color': MUT, 'ytick.color': MUT, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})
d = pd.read_csv('alignment_per_utterance.csv', dtype={'folder_no': str})
b = d.dropna(subset=['cer_B'])


def label(ax, bars, fmt):
    for r in bars:
        ax.annotate(fmt(r.get_height()), (r.get_x() + r.get_width() / 2, r.get_height()), xytext=(0, 3),
                    textcoords='offset points', ha='center', fontsize=9, color=INK)


SERIES = [('Original', GRAY), ('A: trim within utterance', BLUE), ('B: trim from conversation', ORANGE),
          ('C: trim from reassembled conversation', AQUA)]


def bars(ax, groups, stat, fmt):
    """Grouped bars, one per method; a None series (B on all 100 clips) leaves its slot empty."""
    x = np.arange(len(groups))
    for k, (name, c) in enumerate(SERIES):
        vals = [stat(g[1][k]) if g[1][k] is not None else np.nan for g in groups]
        label(ax, [r for r, v in zip(ax.bar(x + (k - 1.5) * 0.2, vals, 0.19, color=c, label=name), vals)
                   if not np.isnan(v)], fmt)
    ax.grid(axis='y', color='#ebeae6')
    ax.set_axisbelow(True)
    return x


# Fig 1: median CER and clips above 0.3, by method and subset
groups = [('All 100 clips', [d.cer_orig, d.cer_A, None, d.cer_C]),
          (f'{len(b)} clips with full conversation', [b.cer_orig, b.cer_A, b.cer_B, b.cer_C])]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, stat, ylab, fmt in [(axs[0], lambda s: s.median(), 'Median normalised CER\n(lower = better)', lambda v: f'{v:.2f}'),
                            (axs[1], lambda s: (s > 0.3).sum(), 'Clips with CER > 0.3', lambda v: f'{v:.0f}')]:
    x = bars(ax, groups, stat, fmt)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylabel(ylab)
axs[0].set_ylim(0, 0.3)
axs[1].set_ylim(0, 50)
axs[1].legend(frameon=False, fontsize=8.5, loc='upper right')
fig.tight_layout()
fig.savefig('fig1_cer.pdf')

# Fig 1b: missing words (aligner cannot find the word in the clip: score < 0.05), same layout as Fig 1
# A never adds audio, so its count equals the original's.
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
mgroups = [('All 100 clips', [d.A_unmatched, d.A_unmatched, None, d.C_unmatched]),
           (f'{len(b)} clips with full conversation', [b.A_unmatched, b.A_unmatched, b.B_unmatched, b.C_unmatched])]
for ax, stat, ylab, top in [(axs[0], lambda s: (s >= 3).sum(), 'Clips with ≥ 3 missing words', 25),
                            (axs[1], lambda s: s.sum(), 'Missing words in total', 200)]:
    x = bars(ax, mgroups, stat, lambda v: f'{v:.0f}')
    ax.set_xticks(x, ['All 100', f'{len(b)} with full\nconversation'])
    ax.set_ylabel(ylab)
    ax.set_ylim(0, top)
axs[0].legend(frameon=False, fontsize=8, loc='upper right')
fig.tight_layout()
fig.savefig('fig1b_missing.pdf')


# Fig 2: per-clip CER. Left: A vs B on the clips with full conversation. Right: A vs C on all 100.
def scatter(ax, t, col_y, color_y, name_y, title, legend=dict(loc='upper left', bbox_to_anchor=(0, 0.9))):
    cap = 1.0
    xa, xy = t.cer_A.clip(upper=cap), t[col_y].clip(upper=cap)
    ax.plot([0, cap], [0, cap], color=GRAY, lw=1, zorder=0)
    better, worse = (t.cer_A - t[col_y]) > 0.05, (t[col_y] - t.cer_A) > 0.05
    ax.scatter(xa[~better & ~worse], xy[~better & ~worse], s=22, color=GRAY, label='about the same')
    ax.scatter(xa[better], xy[better], s=30, color=color_y, label=f'{name_y} better')
    ax.scatter(xa[worse], xy[worse], s=30, color=BLUE, label='A better')
    for _, r in t[better | worse].iterrows():
        ax.annotate(r.folder_no, (min(r.cer_A, cap), min(r[col_y], cap)), xytext=(4, 3), textcoords='offset points',
                    fontsize=8, color=INK)
    ax.set_xlim(0, cap + 0.05)
    ax.set_ylim(0, cap + 0.05)
    ax.set_xlabel('CER after A (trim within utterance)')
    ax.set_ylabel(f'CER after {name_y}')
    ax.set_title(title, fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8.5, **legend)
    ax.set_aspect('equal')


fig, axs = plt.subplots(1, 2, figsize=(8.8, 4.4))
scatter(axs[0], b, 'cer_B', ORANGE, 'B', f'B vs A ({len(b)} clips with full conversation)')
scatter(axs[1], d, 'cer_C', AQUA, 'C', f'C vs A (all {len(d)} clips)', dict(loc='center right', bbox_to_anchor=(1.0, 0.7)))
fig.tight_layout()
fig.savefig('fig2_AvsB.pdf')
print('figures written')

# Fig 0: pipeline diagram. A, B and C lanes (inputs, audio for the aligner) merge into the shared steps.
from matplotlib.patches import FancyBboxPatch, Rectangle
LIGHT_B, LIGHT_O, LIGHT_G, LIGHT_C = '#e3eefb', '#fde8df', '#f1f0ec', '#dcf3ea'
rng = np.random.default_rng(0)


def wave(n, bursts):
    t = np.linspace(0, 1, n)
    env = sum(a * np.exp(-((t - c) / w) ** 2) for c, w, a in bursts)
    return t, env * rng.standard_normal(n)


CLIP = [(.12, .05, .5), (.38, .06, 1), (.5, .05, .9), (.66, .06, 1), (.82, .05, .8)]    # other speaker, then the line
# geometry of clip 25: clip at 12.81-17.20 s in a 23.21 s conversation
CONV_S = 23.21
CS, CL = 12.81 / CONV_S, 4.39 / CONV_S
# the conversation contains the clip at [.5, .75): the clip is literally a slice of it
CONV = [(.05, .02, .7), (.12, .03, .9), (.22, .02, .6), (.3, .03, .8), (.4, .02, .6),
        (.84, .03, .7), (.93, .02, .6)] + [(CS + CL * c, CL * w, a) for c, w, a in CLIP]
TC, VC = wave(6000, CONV)
CLIP_V = VC[(TC >= CS) & (TC < CS + CL)]
WH, WY = 5, 3.2   # every waveform drawn at the same height and amplitude scale

fig = plt.figure(figsize=(12, 8.3))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 120); ax.set_ylim(0, 83); ax.axis('off')


def block(x, y, w, h, title, fc, ec, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 1.4, title, ha='center', va='top', fontsize=9.5, weight='bold', color=INK)


def inset(x, y, w, h):
    a = ax.inset_axes([x, y, w, h], transform=ax.transData)
    a.axis('off'); a.set_xlim(0, 1)
    return a


def draw_clip(a):
    a.plot(np.linspace(0, 1, len(CLIP_V)), CLIP_V, color=INK, lw=0.5); a.set_ylim(-WY, WY)


def draw_conv(a, color=INK):
    a.plot(TC, VC, color=color, lw=0.4); a.set_ylim(-WY, WY)


def note(x, y, txt, size=7.4, color=MUT, **kw):
    ax.text(x, y, txt, ha='center', va='top', fontsize=size, color=color, linespacing=1.25, **kw)


def arrow(p0, p1, color=MUT):
    ax.annotate('', p1, p0, arrowprops=dict(arrowstyle='-|>', color=color, lw=1.2, shrinkA=0, shrinkB=0))


TXT = '“Allergy meri naak mein\nhai, meri aankho…!”'
# ---- lane A (top) ----
yA, yB, yC, H, W = 57, 30, 3, 23, 17
ax.text(1, yA + H + 0.6, 'A  Trim within utterance', fontsize=10, weight='bold', color=BLUE, va='bottom')
ax.text(37.5, yA + H + 0.6, 'all 100 clips', fontsize=8.5, color=BLUE, va='bottom', ha='right')
block(1, yA, W, H, 'Inputs', LIGHT_G, GRAY)
CW = CL * (W - 3)   # clip width at the conversation's time scale, same in all lanes
draw_conv(inset(2.5, yA + 13.6, W - 3, WH), '#dcdbd6'); note(1 + W / 2, yA + 13.4, 'Full conversation\n(may not be available)', color='#b5b4ae')
draw_clip(inset(2.5 + CS * (W - 3), yA + 6.4, CW, WH)); note(1 + W / 2, yA + 6.2, 'Existing clip\n(a subset of the conversation)')
note(1 + W / 2, yA + 2.6, '+ transcript (O)', color=INK)
block(20.5, yA, W, H, 'Audio for the aligner', LIGHT_B, BLUE)
a = inset(22, yA + 11, W - 3, WH); draw_conv(a, '#dcdbd6')
draw_clip(inset(22 + CS * (W - 3), yA + 11, CW, WH))
a.add_patch(Rectangle((CS, -3), CL, 6, fc=BLUE, alpha=.15, ec=BLUE, lw=1))
note(20.5 + W / 2, yA + 9.2, 'Utterance clip, as-is')
arrow((18, yA + H / 2), (20.5, yA + H / 2))

# ---- lane B (bottom) ----
ax.text(1, yB + H + 0.6, 'B  Trim from conversation', fontsize=10, weight='bold', color=ORANGE, va='bottom')
ax.text(37.5, yB + H + 0.6, '30 clips', fontsize=8.5, color=ORANGE, va='bottom', ha='right')
block(1, yB, W, H, 'Inputs', LIGHT_G, GRAY)
draw_conv(inset(2.5, yB + 13.6, W - 3, WH)); note(1 + W / 2, yB + 13.4, 'Full conversation')
draw_clip(inset(2.5 + CS * (W - 3), yB + 6.4, CW, WH)); note(1 + W / 2, yB + 6.2, '+ Utterance clip\n(subset of conversation)')
note(1 + W / 2, yB + 2.6, '+ transcript (O)', color=INK)
block(20.5, yB, W, H, 'Audio for the aligner', LIGHT_O, ORANGE)
a = inset(22, yB + 11, W - 3, WH); draw_conv(a)
w0, w1 = max(CS - 5 / CONV_S, 0), min(CS + CL + 5 / CONV_S, 1)
a.add_patch(Rectangle((w0, -3), w1 - w0, 6, fc=ORANGE, alpha=.10, ec=ORANGE, lw=.8, ls='--'))
a.add_patch(Rectangle((CS, -3), CL, 6, fc=ORANGE, alpha=.28, ec='none'))
for xv, lab in ((w0, '−5 s'), (w1, '+5 s')):
    ax.text(22 + xv * (W - 3), yB + 11 + WH + .3, lab, ha='center', va='bottom', fontsize=6.8, color=ORANGE)
note(20.5 + W / 2, yB + 10.2, 'Widen the utterance clip\nby 5 s before / after\n(dark: clip, light: window)')
arrow((18, yB + H / 2), (20.5, yB + H / 2))

# ---- lane C (bottom): rebuild the conversation from the utterance clips, without the repeats ----
ax.text(1, yC + H + 0.6, 'C  Trim from reassembled conversation', fontsize=10, weight='bold', color=AQUA, va='bottom')
ax.text(37.5, yC + H + 0.6, 'all 100 clips', fontsize=8.5, color=AQUA, va='bottom', ha='right')
block(1, yC, W, H, 'Inputs', LIGHT_G, GRAY)
SEAMS, OV = [0.27, CS, CS + CL, 0.97], 0.03      # clip edges (illustrative); overlap drawn wider than 0.44 s
for r, (s0, s1) in enumerate(zip(SEAMS[:-1], SEAMS[1:])):
    a = inset(2.5, yC + 16.4 - r * 3.4, W - 3, 3.2)
    m = (TC >= s0) & (TC < min(s1 + OV, 1))
    a.plot(TC[m], VC[m], color=INK, lw=0.4); a.set_ylim(-WY * .7, WY * .7)
    if r < 2:                                    # end of this clip = start of the next one, played twice
        a.add_patch(Rectangle((s1, -WY), OV, 2 * WY, fc='#d9d9a0', ec='none', zorder=0))
note(1 + W / 2, yC + 9.3, 'Utterance clips; each replays the\nlast ~0.44 s of the one before (yellow)')
note(1 + W / 2, yC + 2.6, '+ transcript (O)', color=INK)
block(20.5, yC, W, H, 'Audio for the aligner', LIGHT_C, AQUA)
a = inset(22, yC + 11, W - 3, WH); draw_conv(a)
a.add_patch(Rectangle((w0, -3), w1 - w0, 6, fc=AQUA, alpha=.10, ec=AQUA, lw=.8, ls='--'))
a.add_patch(Rectangle((CS, -3), CL, 6, fc=AQUA, alpha=.28, ec='none'))
for xv in SEAMS:
    a.plot([xv, xv], [-WY, -WY + 1.1], color=MUT, lw=0.8)
for xv, lab in ((w0, '−5 s'), (w1, '+5 s')):
    ax.text(22 + xv * (W - 3), yC + 11 + WH + .3, lab, ha='center', va='bottom', fontsize=6.8, color=AQUA)
note(20.5 + W / 2, yC + 10.2, 'Join the clips, drop each\nrepeat (ticks: joins), then\nwiden by 5 s as in B')
arrow((18, yC + H / 2), (20.5, yC + H / 2))

# ---- merge into shared steps ----
X0, Ys, Hs = 42.5, 19.2, 44.6
arrow((37.5, yA + H / 2), (X0 + 1.5, 45.5), BLUE)
arrow((37.5, yB + H / 2), (X0 + 1.5, 41.5), ORANGE)
arrow((37.5, yC + H / 2), (X0 + 1.5, 37.5), AQUA)
ax.add_patch(FancyBboxPatch((X0, Ys), 119.5 - X0, Hs, boxstyle='round,pad=0,rounding_size=1.5', fc='#fbfbf9', ec=MUT, lw=1, ls=(0, (4, 3))))
ax.text(X0 + 1, Ys + Hs + 0.6, 'Shared steps: identical code and settings for A, B and C', fontsize=10, weight='bold', color=INK, va='bottom')
SW, SG, SY, SH = 17.2, 2.0, 20.7, 38
xs = [X0 + 1.5 + i * (SW + SG) for i in range(4)]
for i, (xx, t) in enumerate(zip(xs, ['1  Normalise transcript', '2  Forced alignment', '3  Cut', '4  Check'])):
    block(xx, SY, SW, SH, t, 'white', MUT)
    if i < 3:
        arrow((xx + SW, SY + SH / 2), (xx + SW + SG, SY + SH / 2))
c = lambda i: xs[i] + SW / 2

# 1 normalise
note(c(0), SY + 33, 'Allergy meri naak mein\nhai, meri aankho\nmein nahi! Rang ka…', size=7.6, color=INK, style='italic')
arrow((c(0), SY + 24.5), (c(0), SY + 21.5))
note(c(0), SY + 20.5, 'allergy meri naak mein\nhai meri aankho mein\nnahi rang ka …', size=7.6, color=INK, family='monospace')
note(c(0), SY + 8.5, 'lowercase, keep a–z and ’\nO is already romanized,\nso it matches the\naligner’s alphabet')

# 2 align
a = inset(xs[1] + 1, SY + 23, SW - 2, WH); draw_clip(a)
t = inset(xs[1] + 1, SY + 18.2, SW - 2, 4); t.set_ylim(0, 1)
spans = [(0, .28, '*'), (.3, .47, 'allergy'), (.48, .6, 'meri'), (.61, .75, 'naak'), (.76, .9, '…'), (.92, 1, '*')]
for s, e, w in spans:
    t.add_patch(Rectangle((s, 0), e - s, 1, fc='#d9d9a0' if w == '*' else 'white', ec=INK, lw=.6))
    t.text((s + e) / 2, .5, '‹star›' if w == '*' and e - s > .2 else ('' if w == '*' else w), ha='center', va='center', fontsize=5.8, family='serif')
note(c(1), SY + 16.3, 'MMS aligner (torchaudio):\none model, 1,100+ languages')
note(c(1), SY + 9.6, '‹star› at each end absorbs\naudio not in O (other\nspeakers, laughter)')

# 3 cut
a = inset(xs[2] + 1, SY + 22, SW - 2, WH); draw_clip(a)
a.add_patch(Rectangle((0, -3.2), .28, 6.4, fc='white', alpha=.75, ec='none', zorder=3))
a.add_patch(Rectangle((.94, -3.2), .06, 6.4, fc='white', alpha=.75, ec='none', zorder=3))
for xv in (.28, .94):
    a.axvline(xv, color=INK, lw=1, ls='--')
note(c(2), SY + 19.3, 'from first word − 0.1 s\nto last word + 0.1 s')
note(c(2), SY + 13, 'cut from the source at\n44.1 kHz stereo', color=INK)
note(c(2), SY + 7.6, 'saves\n01_Natural_<SPK>_aligned.wav', size=7)

# 4 check
note(c(3), SY + 33, 'Whisper-large-v3 hears:', color=INK)
note(c(3), SY + 30, '“alarji meri nak men\nhe, meri ankhon men…”', size=7.4, style='italic')
note(c(3), SY + 23.4, 'compare with O', color=INK)
note(c(3), SY + 20.4, 'normalised CER\n(spelling variants ignored)', size=7.2)
ax.text(c(3), SY + 11.5, 'CER  0.15', ha='center', va='center', fontsize=12, weight='bold', color=INK)
note(c(3), SY + 8, 'lower = clip matches\nits transcript better', size=7.2)
fig.savefig('fig0_pipeline.pdf')
