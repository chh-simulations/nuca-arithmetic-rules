#!/usr/bin/env python3
"""Figures of the paper on the interface from the stored results
(front_B*.npz, paper_numbers.json, threshold_B10.jsonl, quench_B10.jsonl,
quench_long_B10.jsonl) and one short regeneration (the island strip).
Writes figP_velocity.pdf, figP_island.pdf and figP_activity.pdf.

Release 1.4.0 (December 2026): the data are those of release 1.3.0; the
drawing is new.  The figures are drawn for a text width of 25.5 pc =
4.23 in (canvas 4.23 in wide, the saved file trimmed to its content),
with lettering of 9 points, so that indices and exponents are 6.3 points.
A word length has one color and one marker in every panel; residues are
named at the lines or in a key, and never by color alone."""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.rcdefaults()
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import nuca_fast as nf

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.frameon': False,
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.6, 'patch.linewidth': 0.6, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})

WIDTH = 4.23                                  # inches: the text width of the journal form
MARK = {8: 'o', 9: 's', 10: '^', 11: 'v', 12: 'D', 13: 'p'}
COL = {8: '#1b1b1b', 9: '#4477aa', 10: '#cc6677', 11: '#228833', 12: '#aa3377', 13: '#1b7f8f'}
GREY = '0.45'


def tag(ax, s):
    """panel tag above the upper left corner of the axes, over the tick labels"""
    ax.annotate(s, xy=(0, 1), xycoords='axes fraction', xytext=(-34, 5), textcoords='offset points', ha='left', va='bottom')


def decades(ax, axis, lo, hi, step=1):
    """major ticks at 10^lo, 10^(lo+step), ..., 10^hi, minor ticks at the other decades"""
    ax_ = ax.xaxis if axis == 'x' else ax.yaxis
    ax_.set_major_locator(FixedLocator([10.0 ** k for k in range(lo, hi + 1, step)]))
    ax_.set_minor_locator(FixedLocator([10.0 ** k for k in range(lo, hi + 1) if (k - lo) % step]))
    ax_.set_minor_formatter(NullFormatter())


def spread(ys, gap, log=False):
    """label positions for the values ys (any order): as close to them as a least distance
    gap between neighbors allows (in decades if log)"""
    y = np.log10(ys) if log else np.array(ys, dtype=float)
    order = np.argsort(y); p = y[order].copy()
    for _ in range(200):
        for i in range(1, len(p)):
            d = gap - (p[i] - p[i - 1])
            if d > 0: p[i - 1] -= d / 2; p[i] += d / 2
    out = np.empty(len(p)); out[order] = p
    return 10.0 ** out if log else out


def load_fronts():
    out = {}
    for fn in sorted(glob.glob("front_B*.npz")):
        B = int(fn[7:-4]); d = np.load(fn, allow_pickle=True)
        rows = []
        for key in d.files:
            if key.startswith('v'):
                r = int(key[1:]); vs = d[key].ravel(); vs = vs[~np.isnan(vs)]
                rows.append((r, vs.mean(), vs.min(), vs.max()))
        out[B] = np.array(sorted(rows))
    return out


def fig_velocity(fronts):
    """(a) scaled velocity against dr with uncertainties (paper_numbers.json: developed-phase
    fronts at dr <= 1, random-block fronts above); (b) the creep chains at fixed excitability
    against B; (c) v / v_tau against e_1 (random-block fronts)."""
    J = json.load(open('paper_numbers.json'))
    rows = J['velocity_rows']; chains = J['chains']
    fig = plt.figure(figsize=(WIDTH, 4.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.12], height_ratios=[1.0, 1.22], hspace=0.5, wspace=0.78, left=0.2, right=0.975, top=0.955, bottom=0.095)
    ax1 = fig.add_subplot(gs[0, :]); ax2 = fig.add_subplot(gs[1, 0]); ax3 = fig.add_subplot(gs[1, 1])
    # (a) the velocity against the residue; the panel shows dr = -8 to 8 (at B = 8 the stored rows go down to dr = -16)
    for B in (8, 9, 10, 11, 12):
        pts = []
        for key, x in rows.items():
            b, dr = key.split(','); b = int(b)
            if b != B or not dr.lstrip('+-').isdigit(): continue
            dr = int(dr); sc = (1 << (B - 3))
            if abs(dr) > 8: continue
            pts.append((dr, x['v'] * sc, x['err'] * sc))
        pts.sort()
        d = np.array([p[0] for p in pts]); v = np.array([p[1] for p in pts]); e = np.array([p[2] for p in pts])
        kind = np.array([rows[f"{B},{int(p[0])}"]['kind'] for p in pts])
        m = v > 0
        ax1.plot(d[m], v[m], '-', color=COL[B], lw=0.8)
        for kd, face in (('dev', COL[B]), ('rb', 'white')):      # filled: developed-phase fronts (standard errors); open: random-block fronts (half spreads)
            mm = m & (kind == kd)
            if mm.any():
                up = v[mm] < 2 * e[mm]; yy = np.where(up, v[mm] + 2 * e[mm], v[mm])   # not distinguished from zero: the 2-sigma upper bound
                ax1.errorbar(d[mm], yy, yerr=np.where(up, 0.4 * yy, np.minimum(e[mm], 0.999 * v[mm])), uplims=up, fmt=MARK[B], mfc=face, mec=COL[B], ecolor=COL[B],
                             ms=3.5, mew=0.8, lw=0, elinewidth=0.8, capsize=1.5)
    ax1.set_yscale('log'); ax1.set_xlim(-8.7, 8.7); ax1.set_ylim(2e-7, 4); decades(ax1, 'y', -6, 0, 2)
    ax1.set_xticks(range(-8, 9, 2)); ax1.set_xlabel(r"residue above the threshold, $dr = r - r_c$"); ax1.set_ylabel("scaled velocity\n" + r"$v\,2^{B-3}$")
    ax1.axvline(0.5, color='0.6', lw=0.6, ls='--')
    ax1.text(0.2, 3.2e-7, r"$e_1 \leq 1/3$", ha='right', va='bottom'); ax1.text(0.8, 3.2e-7, r"$e_1 > 1/3$", ha='left', va='bottom')
    keyB = [Line2D([], [], marker=MARK[B], color=COL[B], mfc=COL[B], ms=3.5, lw=0.8, label=f"$B = {B}$") for B in (8, 9, 10, 11, 12)]
    leg = ax1.legend(handles=keyB, loc='lower right', bbox_to_anchor=(1.0, -0.02), handlelength=1.6, labelspacing=0.22, borderaxespad=0.2)
    ax1.add_artist(leg)
    keyK = [Line2D([], [], marker='o', color='0.3', mfc='0.3', ms=3.5, lw=0, label="developed phase"), Line2D([], [], marker='o', color='0.3', mfc='white', ms=3.5, lw=0, label="random block")]
    ax1.legend(handles=keyK, loc='upper left', bbox_to_anchor=(0.0, 1.03), handlelength=0.9, handletextpad=0.3, labelspacing=0.22, borderaxespad=0.2, title="fronts", alignment='left')
    # (b) the chains: the points carry the color and marker of their word length, the lines are named at their ends
    styles = {"e1=0.3263 (r = 95, 190, 380, 760)": ('-', "0.3263"), "e1=0.3298 (r = 191, 382, 764)": ('-', "0.3298"),
              "e1=0.3316 (r = 383, 766)": ('-', "0.3316"), "e1=1/3 (dr=0)": ('--', r"$e_1 = 1/3$"),
              "e1~1/3+2^(4-B)/9 (dr=+1)": ('--', r"$dr = +1$")}
    ends = {}
    for name, (ls, lab) in styles.items():
        pts = chains[name]
        Bs = [p['B'] for p in pts]; sc = [p['scaled'] for p in pts]; er = [p['err'] * (1 << (p['B'] - 3)) for p in pts]
        sc = np.array(sc); er = np.array(er); up = sc < 2 * er          # a point not distinguished from zero: shown as its 2-sigma upper bound
        yy = np.where(up, sc + 2 * er, sc)
        ye = np.where(up, 0.4 * yy, np.minimum(er, 0.999 * sc))
        ax2.plot(Bs, yy, ls, color=GREY, lw=0.8, zorder=1)
        for b, y1, e1, u1 in zip(Bs, yy, ye, up):
            ax2.errorbar([b], [y1], yerr=[e1], uplims=[u1], fmt=MARK[b], color=COL[b], ms=3.5, lw=0, elinewidth=0.8, capsize=1.5, zorder=2)
        ends[lab] = (Bs[-1], yy[-1])
    ax2.set_yscale('log'); ax2.set_ylim(2e-7, 4); decades(ax2, 'y', -6, 0, 2)
    ax2.set_xlim(7.6, 13.7); ax2.set_xticks([8, 9, 10, 11, 12]); ax2.set_xlabel(r"word length $B$", x=0.36); ax2.set_ylabel("scaled velocity\n" + r"$v\,2^{B-3}$")
    three = ["0.3316", "0.3298", "0.3263"]
    ypos = spread([ends[k][1] for k in three], 0.6, log=True)
    for k, yl in zip(three, ypos):
        ax2.annotate(k, xy=(ends[k][0] + 0.12, ends[k][1]), xytext=(11.5, yl), ha='left', va='center', arrowprops=dict(arrowstyle='-', lw=0.5, color=GREY, shrinkA=1, shrinkB=1))
    ax2.text(11.5, ypos[0] * 10 ** 0.6, r"$e_1 =$", ha='left', va='center')
    ax2.text(10.0, 1.25e-2, r"$e_1 = 1/3$", ha='center', va='bottom'); ax2.text(10.0, 0.15, r"$dr = +1$", ha='center', va='bottom')
    # (c) v / v_tau against e_1 (random-block fronts)
    for B, rr in sorted(fronts.items()):
        e1 = (rr[:, 0] - (1 << (B - 2))) / rr[:, 0]
        vt = 1.0 / ((1 - e1) * ((1 << (B - 3)) + 0.5))
        m = rr[:, 1] > 0
        ax3.plot(e1[m], (rr[:, 1] / vt)[m], MARK[B] + '-', color=COL[B], ms=3, lw=0.7)
        if B == 13:
            ax3.annotate("$B = 13$", xy=(e1[m][-1], (rr[:, 1] / vt)[m][-1]), xytext=(0.462, 0.5), ha='center', va='center',
                         arrowprops=dict(arrowstyle='-', lw=0.5, color=GREY, shrinkA=1, shrinkB=3))
    for x, lab in ((1 / 3, "1/3"), (3 / 7, "3/7"), (1 / 2, "1/2")):
        ax3.axvline(x, color='0.6', lw=0.6, ls='--'); ax3.text(x, 1.115, lab, ha='center', va='bottom')
    ax3.set_xlim(0.318, 0.512); ax3.set_xticks([0.35, 0.40, 0.45, 0.50]); ax3.set_xlabel(r"excitability $e_1$"); ax3.set_ylabel("velocity in clock\n" + r"units, $v / v_\tau$"); ax3.set_ylim(0, 1.1)
    for ax, lab in ((ax1, '(a)'), (ax2, '(b)'), (ax3, '(c)')): tag(ax, lab)
    return fig


def island_strip():
    """the island of the figure: B = 10, r = 376, seed 1, 2 x 10^5 steps after a random start, then 120 steps"""
    B = 10; base = 1 << B; r = 376; N = 2 * base + r
    c, n = nf.ic_random(N, B, 1)
    nf.run(c, n, r, B, 200000, stop_dead=False)
    isl = nf.islands(c, n, r, B, steps=4000)
    a, b = isl[0]; a0 = a - 2; b0 = b + 3
    rows = []; words = []
    for t in range(120):
        nf.run(c, n, r, B, 1, stop_dead=False)
        rows.append(c[a0:b0].copy()); words.append(n[a0:b0].copy())
    return np.array(rows), np.array(words), r, base


def fig_island():
    rows, words, r, base = island_strip()
    core = [j for j in range(words.shape[1]) if words[:, j].max() > r]
    lo = [j for j in core if words[:, j].max() < 5 * base // 8]; hi = [j for j in core if j not in lo]
    print("island strip: %d cells, %d steps; words above r in %d cells; largest distance from %d: %d (%d cells), from %d: %d (%d cells)" % (
        words.shape[1], words.shape[0], len(core), base // 2, max(np.abs(words[:, lo] - base // 2).max(), 0), len(lo),
        3 * base // 4, np.abs(words[:, hi] - 3 * base // 4).max(), len(hi)))
    span_hi = (742, 773); span_lo = (501, 517)
    fig = plt.figure(figsize=(WIDTH, 3.45))
    # rows: the strip, a gap, the words near 768, the words near 512; the two word rows have one scale (heights as their spans)
    gs = fig.add_gridspec(4, 1, height_ratios=[36, 10, span_hi[1] - span_hi[0], span_lo[1] - span_lo[0]], hspace=0.09, left=0.155, right=0.985, top=0.94, bottom=0.125)
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[2], sharex=ax1); ax3 = fig.add_subplot(gs[3], sharex=ax1)
    ax1.imshow(rows.T, cmap='Greys', aspect='auto', interpolation='none', extent=(-0.5, rows.shape[0] - 0.5, rows.shape[1] - 0.5, -0.5))
    ax1.set_ylabel("cell"); ax1.set_yticks([0, 5, 10, 15, 20]); ax1.tick_params(labelbottom=False)
    for ax, group, span, level, lab in ((ax2, hi, span_hi, 3 * base // 4, r"$3 \cdot 2^{B-2} = %d$" % (3 * base // 4)), (ax3, lo, span_lo, base // 2, r"$2^{B-1} = %d$" % (base // 2))):
        ax.axhline(level, color='0.5', lw=0.6, ls='--', zorder=1)
        for j in group: ax.plot(words[:, j], lw=0.8, color='#1f4e9c', alpha=0.85, zorder=2)
        ax.set_ylim(*span); ax.text(119.5, level + 1.2, lab, ha='right', va='bottom', color='0.25')
    ax2.set_yticks([750, 760, 770]); ax3.set_yticks([505, 515]); ax2.tick_params(labelbottom=False, bottom=False); ax2.spines['bottom'].set_visible(False)
    ax3.set_xlabel("step"); ax3.set_xticks(range(0, 120, 20)); ax1.set_xlim(-0.5, 119.5)
    d = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=6, linestyle='none', color='k', mec='k', mew=0.6, clip_on=False)      # the break of the word axis
    ax2.plot([0], [0], transform=ax2.transAxes, **d); ax3.plot([0], [1], transform=ax3.transAxes, **d)
    fig.text(0.035, (ax3.get_position().y0 + ax2.get_position().y1) / 2, "word", rotation=90, ha='center', va='center')
    tag(ax1, '(a)'); tag(ax2, '(b)')
    return fig


RCOL = {352: '#5b97d6', 360: '#4d87c8', 368: '#3f77b9', 376: '#3166a8', 378: '#285895', 380: '#1e4a82', 382: '#0f305e',
        383: '#d47f12', 384: '#9a4b00', 385: '#4a1f7a', 386: '#7b3fb0', 392: '#a56cc9'}
RMARK = {352: 'o', 360: 's', 368: '^', 376: 'v', 380: 'D', 382: 'p', 383: '<', 384: '>', 385: 'h'}


def fig_activity():
    """activity against time: random block (threshold runs) and quench (quench runs), B = 10"""
    fig = plt.figure(figsize=(WIDTH, 4.45))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.78, left=0.155, right=0.9, top=0.955, bottom=0.1)
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
    recs = [json.loads(l) for fn in glob.glob("threshold_B10.jsonl") for l in open(fn)]
    ends = []
    for rec in sorted(recs, key=lambda x: x['r']):
        if rec['seed'] != 1 or rec['r'] not in (368, 376, 382, 383, 384, 385, 386, 392): continue
        e = np.array(rec['edges']); mid = np.sqrt(e[:-1] * e[1:]); rho = np.array(rec['rho'], dtype=float)
        ax1.plot(mid, rho, lw=1.0, color=RCOL[rec['r']])
        ends.append((rec['r'], mid[-1], rho[-1]))
    ax1.set_xscale('log'); ax1.set_yscale('log'); ax1.set_xlabel(r"time $t$ (steps)"); ax1.set_ylabel("activity (% of $N$)")
    ax1.set_xlim(80, 2.6e6); decades(ax1, 'x', 2, 6); ax1.set_ylim(1.2, 60)
    ax1.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50])); ax1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: "%g" % y)); ax1.yaxis.set_minor_formatter(NullFormatter())
    ypos = spread([y for _, _, y in ends], 0.158, log=True)
    for (r, x, y), yl in zip(ends, ypos):
        ax1.annotate(str(r), xy=(x * 1.06, y), xytext=(1.035, yl), textcoords=('axes fraction', 'data'), ha='left', va='center', annotation_clip=False,
                     arrowprops=dict(arrowstyle='-', lw=0.6, color=RCOL[r], shrinkA=1, shrinkB=0))
    ax1.annotate("$r =$", xy=(1.035, max(ypos) * 10 ** 0.165), xycoords=('axes fraction', 'data'), ha='left', va='center', annotation_clip=False)
    recs = [json.loads(l) for fn in glob.glob("quench_B10.jsonl") for l in open(fn)]
    for rec in sorted(recs, key=lambda x: x['r']):
        t = [x['t'] for x in rec['checkpoints']]; cov = [100 * x['cover'] for x in rec['checkpoints']]
        ax2.plot(t, cov, RMARK[rec['r']] + '-', ms=3.2, lw=0.8, color=RCOL[rec['r']], label=("$r = %d$" if rec['r'] == 352 else "$%d$") % rec['r'])
    ends = []
    for rec in sorted((json.loads(l) for fn in glob.glob("quench_long_B10.jsonl") for l in open(fn)), key=lambda x: x['r']):
        h = np.array(rec['hist']); ax2.plot(h[:, 0], h[:, 2], '-', lw=1.1, color=RCOL[rec['r']])
        ends.append((rec['r'], h[-1, 0], h[-1, 2]))
    ypos = spread([y for _, _, y in ends], 0.31)
    for (r, x, y), yl in zip(ends, ypos):
        ax2.annotate(str(r), xy=(x * 1.03, y), xytext=(1.035, yl), textcoords=('axes fraction', 'data'), ha='left', va='center', annotation_clip=False,
                     arrowprops=dict(arrowstyle='-', lw=0.6, color=RCOL[r], shrinkA=1, shrinkB=0))
    ax2.set_xscale('log'); ax2.set_xlim(1.5e5, 1.25e8); decades(ax2, 'x', 6, 8); ax2.set_ylim(96.95, 100.12); ax2.set_yticks([97, 98, 99, 100])
    ax2.set_xlabel(r"time $t$ (steps)"); ax2.set_ylabel("ring covered by\nactive domains (%)")
    ax2.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=5, handlelength=1.5, handletextpad=0.35, columnspacing=0.9, labelspacing=0.2, borderaxespad=0.1)
    tag(ax1, '(a)'); ax2.annotate('(b)', xy=(0, 1), xycoords='axes fraction', xytext=(-34, 36), textcoords='offset points', ha='left', va='bottom')
    return fig


def save(fig, name):
    fig.savefig(name, metadata={'CreationDate': None}); plt.close(fig)


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    which = sys.argv[1:] or ['velocity', 'island', 'activity']
    if 'velocity' in which: save(fig_velocity(load_fronts()), "figP_velocity.pdf")
    if 'island' in which: save(fig_island(), "figP_island.pdf")
    if 'activity' in which: save(fig_activity(), "figP_activity.pdf")
    print("done:", which)
