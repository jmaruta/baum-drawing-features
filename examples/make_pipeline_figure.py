"""Pipeline figure of the paper (Fig. 1), drawn from the three synthetic examples with the current features.py.

Usage (from the repository root):
    python examples/make_pipeline_figure.py [out.png]

Columns: (a) synthetic drawing, (b) background-flattened image, (c) binarised and cropped drawing,
(d) skeleton with end points (blue circles) and junctions (red crosses). Crown features are computed above
the green dashed line (upper 60% of the tree) and the ground-line feature below the purple dashed line
(bottom 12%).
"""
import sys, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import features as F

out = sys.argv[1] if len(sys.argv) > 1 else 'fig1_pipeline.png'
ids = ['example_01', 'example_02', 'example_03']
fig, axes = plt.subplots(len(ids), 4, figsize=(10.5, 2.7 * len(ids)))
titles = ['a  Synthetic drawing', 'b  Background-flattened', 'c  Binarised and cropped', 'd  Skeleton, end points, junctions']
for i, ID in enumerate(ids):
    g = F.load_gray(os.path.join(HERE, ID + '.png'))
    assert max(g.shape) <= F.MAX_TREE          # the examples need no reduction
    b, n, thr = F._prep(g)
    bc, nc = F.crop(b, n)
    bn, s = F.to_norm(bc)
    sk = skeletonize(bn)
    nb, ends, junc = F.skel_graph(sk)
    hN, wN = bn.shape
    ax = axes[i]
    ax[0].imshow(g, cmap='gray', vmin=0, vmax=255)
    ax[1].imshow(n, cmap='gray', vmin=0, vmax=255)
    ax[2].imshow(~bc, cmap='gray')
    ax[3].imshow(~sk, cmap='gray')
    ey, ex = np.where(ends)
    jy, jx = np.where(junc)
    ax[3].scatter(ex, ey, s=6, facecolors='none', edgecolors='#1f77b4', linewidths=0.6)
    ax[3].scatter(jx, jy, s=8, marker='x', c='#d62728', linewidths=0.6)
    ax[3].axhline(hN * 0.6, color='#2ca02c', lw=0.8, ls='--')
    ax[3].axhline(hN * 0.88, color='#9467bd', lw=0.8, ls='--')
    for a, t in zip(ax, titles):
        a.set_xticks([]); a.set_yticks([])
        if i == 0:
            a.set_title(t, fontsize=9, loc='left')
    ax[0].set_ylabel(f'Example {i + 1}\n{int(max(g.shape))} px', fontsize=8)
plt.tight_layout()
plt.savefig(out, dpi=300)
print('saved', out)
