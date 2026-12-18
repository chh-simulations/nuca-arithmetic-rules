#!/usr/bin/env python3
# fig3_aliasing.py - Figure 3 of P1: rank against time at N = 800 in the
# lsb reading, seed 1: the fast linear cell and the slow quadratic cell,
# with the frozen-phase attractor value of the same seed (71 distinct
# words; verify_p1.py, sections S1 and S11) marked.
# Drawn for the text width of the journal form (25.5 pc = 4.23 in): the
# canvas is 4.25 in wide and the saved file, trimmed to its content, about
# 4.18 in; lettering of 7 points and more; the two runs differ in line
# style as well as in color.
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

def rank_trace(dim, steps, seed, msb, g):
    rng = np.random.default_rng(seed)
    n = (rng.permutation(dim) % 256).astype(np.int64)
    c = rng.integers(0, 2, dim).astype(np.int64)
    rk = np.empty(steps)
    for t in range(steps):
        h = c + np.roll(c, 1) + np.roll(c, -1)
        c = (n >> ((7 - h) if msb else h)) & 1
        n = ((n + (2 * c - 1) * g(h) - 1) % dim) & 0xFF
        rk[t] = len(np.unique(n))
    return rk

def draw():
    slow = rank_trace(800, 5000, 1, False, lambda h: h * (1 - h))
    fast = rank_trace(800, 5000, 1, False, lambda h: h)
    t = np.arange(1, 5001)
    print('first step with rank <= 71: fast %d, slow %d' % (t[fast <= 71][0], t[slow <= 71][0]))
    fig, ax = plt.subplots(figsize=(4.25, 2.8))
    ax.plot(t[::10], slow[::10], color='#1f4e9c', lw=1.1, label='lsb, $h(1-h)$ (slow)')
    ax.plot(t[::10], fast[::10], color='#a84300', lw=1.1, ls=(0, (4, 1.5)), label='lsb, $h$ (fast)')
    ax.axhline(71, color='k', ls=':', lw=0.9, label='frozen-phase attractor (71 words)')
    ax.margins(x=0.02, y=0.05)
    ax.set_xlabel('time step'); ax.set_ylabel('rank (distinct rule words)')
    ax.legend(loc='upper right')
    fig.tight_layout()
    return fig

if __name__ == '__main__':
    draw().savefig('fig3_aliasing.pdf', metadata={'CreationDate': None})
    print('saved fig3_aliasing.pdf')
