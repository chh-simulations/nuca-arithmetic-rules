#!/usr/bin/env python3
# fig1_spacetime.py - Figure 1 of P1: spacetime diagrams of the
# configuration layer at N = 800, linear increment, seed 1, in the two
# readings, first 220 steps. The dynamics is that of Section 2 (the same
# vectorized form that verify_p1.py gates against the canonical loop).
# Drawn for the text width of the journal form (25.5 pc = 4.23 in): the
# canvas is 4.25 in wide and the saved file, trimmed to its content, about
# 4.18 in; the two panels stacked; lettering of 7 points and more. The
# array of 800 cells by 220 steps is embedded as it is, one pixel a cell.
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

def spacetime(dim, steps, seed, msb):
    rng = np.random.default_rng(seed)
    n = (rng.permutation(dim) % 256).astype(np.int64)
    c = rng.integers(0, 2, dim).astype(np.int64)
    rows = []
    for _ in range(steps):
        h = c + np.roll(c, 1) + np.roll(c, -1)
        c = (n >> ((7 - h) if msb else h)) & 1
        n = ((n + (2 * c - 1) * h - 1) % dim) & 0xFF
        rows.append(c.copy())
    return np.array(rows)

def draw():
    fig, axes = plt.subplots(2, 1, figsize=(4.25, 3.5), sharex=True)
    for ax, msb, title in ((axes[0], True, 'msb reading: frozen phase (residue 32)'),
                           (axes[1], False, 'lsb reading: persistently active phase')):
        ax.imshow(spacetime(800, 220, 1, msb), cmap='gray_r', aspect='auto', interpolation='none')
        ax.set_title(title); ax.set_ylabel('time step')
    axes[1].set_xlabel('cell')
    fig.tight_layout()
    return fig

if __name__ == '__main__':
    draw().savefig('fig1_spacetime.pdf', metadata={'CreationDate': None})
    print('saved fig1_spacetime.pdf')
