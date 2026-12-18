#!/usr/bin/env python3
# fig2_wordlength.py - Figure 2 of P1: the attraction threshold across
# word lengths (a) and the interface velocity at B = 10 (b).
# Regenerates every point by simulation (six to seven minutes on the
# machine of the Linux record) and writes
# the points to fig2_panel_a.csv and fig2_panel_b.csv; the same numbers
# are asserted in verify_p1.py, section S9.
#   python fig2_wordlength.py             simulate, write the points, draw
#   python fig2_wordlength.py --from-csv  draw from the two files of points
#                                         in the current folder
# Drawn for the text width of the journal form (25.5 pc = 4.23 in): the
# canvas is 4.25 in wide and the saved file, trimmed to its content, about
# 4.18 in; the two panels stacked; lettering of 7 points and more, sub-
# and superscripts 6.3 points. In panel (a) the seven word lengths are set
# side by side at each residue, 0.1 apart.
import csv
import sys
import numpy as np
import matplotlib
matplotlib.rcdefaults()
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False,
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.6, 'patch.linewidth': 0.6, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})

def run_B(dim, steps, seed, B, tail=100):
    mask = (1 << B) - 1
    rng = np.random.default_rng(seed)
    n = (rng.permutation(dim) % (1 << B)).astype(np.int64)
    c = rng.integers(0, 2, dim).astype(np.int64)
    prev = c.copy(); acts = []
    for t in range(steps):
        h = c + np.roll(c, 1) + np.roll(c, -1)
        c = (n >> (B - 1 - h)) & 1
        n = ((n + (2 * c - 1) * h - 1) % dim) & mask
        acts.append(float(np.mean(c != prev))); prev = c.copy()
    return 100 * float(np.mean(acts[-tail:]))

def front(B, r, seed, k=4, steps=200000, win=50, every=500, t0=40000):
    """Half of a ring of k 2^B + r cells is the frozen sea (words < r),
    half random; the number of cells of the PREPARED half changed within
    the last `win` steps is followed, so that only the two fronts entering
    it are counted; v = half its slope over t >= t0 while the count is
    below 0.8 of the prepared half."""
    base = 1 << B; N = k * base + r; mask = base - 1
    rng = np.random.default_rng(seed); half = N // 2
    c = np.zeros(N, dtype=np.int64); n = np.zeros(N, dtype=np.int64)
    n[:half] = rng.integers(0, r, half)
    c[half:] = rng.integers(0, 2, N - half); n[half:] = rng.integers(0, base, N - half)
    prev = c.copy(); recent = np.zeros(N, dtype=np.int64); out = []
    for t in range(1, steps + 1):
        h = c + np.roll(c, 1) + np.roll(c, -1)
        c = (n >> (B - 1 - h)) & 1
        n = ((n + (2 * c - 1) * h - 1) % N) & mask
        ch = (c != prev); prev = c.copy()
        recent = np.where(ch, 0, recent + 1)
        if t % every == 0:
            out.append((t, int((recent[:half] < win).sum())))
    A = np.array(out)
    m = (A[:, 0] >= t0) & (A[:, 1] < 0.8 * half)
    return np.polyfit(A[m, 0], A[m, 1], 1)[0] / 2 if m.sum() >= 5 else float('nan')

RS = [376, 380, 382, 383, 384, 385, 386, 388, 391, 400, 416, 448, 480, 512]

def simulate():
    """Every point of the figure: rows (B, d, r, T, seed, activity) of
    panel (a), with d = r - r_c, and rows (r, e1, seed, v) of panel (b)."""
    A = []
    for B in range(6, 13):
        base = 1 << B; rc = 3 * base // 8; T = max(1500, 3000 * base // 256)
        for d in range(-2, 4):
            r = rc + d
            for s in (1, 2):
                A.append((B, d, r, T, s, run_B(base + r, T, s, B)))
            print("B=%d r=%d (r_c%+d) T=%d: %s" % (B, r, d, T, [a[5] for a in A[-2:]]), flush=True)
    V = []
    for r in RS:
        for s in (1, 2):
            V.append((r, (r - 256) / r, s, float(front(10, r, s))))
        print("r=%d e=%.4f v=%s" % (r, (r - 256) / r, [v[3] for v in V[-2:]]), flush=True)
    return A, V

def write_points(A, V):
    with open('fig2_panel_a.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['B', 'd', 'r', 'T', 'seed', 'act']); w.writerows(A)
    with open('fig2_panel_b.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['r', 'e1', 'seed', 'v']); w.writerows(V)

def read_points():
    def rows(name, kinds):
        with open(name, newline='') as f:
            lines = csv.reader(f); next(lines)
            return [tuple(kind(x) for kind, x in zip(kinds, line)) for line in lines]
    return (rows('fig2_panel_a.csv', (int, int, int, int, int, float)),
            rows('fig2_panel_b.csv', (int, float, int, float)))

def panel_letter(ax, letter):
    ax.text(-0.2, 1.02, letter, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom', ha='left')

def draw(A, V):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.25, 4.6))
    markers = {6: 'v', 7: '^', 8: 'o', 9: 's', 10: 'D', 11: 'x', 12: '+'}
    ax1.axvspan(-2.5, 0.5, color='0.92', zorder=0, lw=0)
    for B in range(6, 13):
        pts = [(a[1] + 0.1 * (B - 9), a[5]) for a in A if a[0] == B]    # side by side, B increasing to the right
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], markers[B], ms=4.5, mfc='none', mec='0.15',
                 mew=0.8, ls='none', label='$B = %d$' % B)
    ax1.set_xlim(-2.5, 3.5); ax1.set_xticks(range(-2, 4)); ax1.margins(y=0.06)
    ax1.set_xlabel('$r - r_c$, with $r_c = 3\\cdot 2^{B-3}$')
    ax1.set_ylabel('tail activity at $T_B$\n(% of $N$)')
    ax1.set_title('Threshold across word lengths'); ax1.legend(ncol=2, loc='upper left')
    panel_letter(ax1, 'a')
    rs = sorted({v[0] for v in V})
    ax2.plot([(r - 256) / r for r in rs], [1000 * np.nanmean([v[3] for v in V if v[0] == r]) for r in rs],
             '-', color='0.45', lw=1, zorder=1)
    ax2.plot([v[1] for v in V], [1000 * v[3] for v in V], 'o', ms=3.5, mfc='none', mec='k', mew=0.8,
             ls='none', zorder=2)
    ax2.axvline(1 / 3, color='0.45', ls='--', lw=0.9, zorder=0)
    ax2.margins(0.05)
    ax2.text(1 / 3 + 0.004, 0.97, 'excitability 1/3', transform=ax2.get_xaxis_transform(), va='top', ha='left',
             fontsize=8, color='#6B6B6B')
    ax2.set_xlabel('sea excitability $e_1 = (r - 2^{B-2})/r$, $B = 10$')
    ax2.set_ylabel('front velocity $v$\n($10^{-3}$ cells per step)')
    ax2.set_title('Interface velocity at $B = 10$')
    panel_letter(ax2, 'b')
    fig.tight_layout()
    return fig

if __name__ == '__main__':
    if '--from-csv' in sys.argv[1:]:
        A, V = read_points()
    else:
        A, V = simulate()
        write_points(A, V)
        print('saved fig2_panel_a.csv and fig2_panel_b.csv')
    draw(A, V).savefig('fig2_wordlength.pdf', metadata={'CreationDate': None})
    print('saved fig2_wordlength.pdf')
