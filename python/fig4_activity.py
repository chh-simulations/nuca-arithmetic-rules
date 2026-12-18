#!/usr/bin/env python3
# fig4_activity.py - Figure 4 of P1: the lsb-reading tail activity at the
# eight widths of Table 1, linear and quadratic increments (two-seed
# means over the last 100 of 800 steps; the values of Table 1, asserted
# in verify_p1.py, section S4).
# Drawn for the text width of the journal form (25.5 pc = 4.23 in): the
# canvas is 4.25 in wide and the saved file, trimmed to its content, about
# 4.18 in; lettering of 7 points and more; the vertical axis starts at
# 40% of N, not at zero.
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

def tail_activity(dim, steps, seed, g):
    rng = np.random.default_rng(seed)
    n = (rng.permutation(dim) % 256).astype(np.int64)
    c = rng.integers(0, 2, dim).astype(np.int64)
    acts = []
    for t in range(steps):
        h = c + np.roll(c, 1) + np.roll(c, -1)
        c2 = (n >> h) & 1                                  # the lsb reading
        n = ((n + (2 * c2 - 1) * g(h) - 1) % dim) & 0xFF
        if t >= steps - 100: acts.append(np.mean(c2 != c))
        c = c2
    return 100 * float(np.mean(acts))

def draw():
    widths = [512, 544, 640, 768, 800, 896, 1024, 1056]
    lin = [np.mean([tail_activity(N, 800, s, lambda h: h) for s in (1, 2)]) for N in widths]
    quad = [np.mean([tail_activity(N, 800, s, lambda h: h * (1 - h)) for s in (1, 2)]) for N in widths]
    for N, a, b in zip(widths, lin, quad):
        print('N = %4d: linear %.1f  quadratic %.1f' % (N, a, b))
    fig, ax = plt.subplots(figsize=(4.25, 2.4))
    ax.plot(widths, quad, 's-', ms=4, lw=1, color='#a84300')
    ax.plot(widths, lin, 'o-', ms=4, lw=1, color='#1f4e9c')
    ax.set_ylim(40, 75); ax.set_yticks([40, 50, 60, 70]); ax.margins(x=0.05)
    ax.text(widths[0], quad[0] + 2.2, 'quadratic increment, $g = h(1-h)$', color='#a84300', fontsize=8,
            va='bottom', ha='left')
    ax.text(widths[0], lin[0] + 2.2, 'linear increment, $g = h$', color='#1f4e9c', fontsize=8,
            va='bottom', ha='left')
    ax.set_xlabel('lattice width $N$'); ax.set_ylabel('lsb tail activity (% of $N$)')
    fig.tight_layout()
    return fig

if __name__ == '__main__':
    draw().savefig('fig4_activity.pdf', metadata={'CreationDate': None})
    print('saved fig4_activity.pdf')
