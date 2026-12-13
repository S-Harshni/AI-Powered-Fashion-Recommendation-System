'''
Build the small catalogue used by the in-browser demo (docs/).

No trained weights are published for this project, so the browser demo cannot run the ResNet.
Instead it uses a transparent handcrafted descriptor (colour histogram + gradient-orientation
histogram) that is computed identically here and in docs/descriptor.js, so uploaded photos can be
matched in the browser. The catalogue images are the 30 garment tiles cut from the upstream
DeepFashion result grids in Results/ (credited in the README).

Usage:  python code/build_demo_catalog.py      (writes docs/catalog/*.jpg and docs/catalog.json)
'''
import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = 64          # descriptor works on SIZE x SIZE RGB pixels
COLOR_BINS = 4     # per channel -> 64 colour bins
ORIENT_BINS = 16   # unsigned gradient orientation bins
NEIGHBOURS_PER_ROW = 5
GRIDS = {
    'BlouseShirt-Examples.png': 'Blouse / shirt',
    'Dresses-Examples.png': 'Dress',
    'Hoodies-Example.png': 'Hoodie',
    'Jacket-Examples.png': 'Jacket',
    'Romper-Examples.png': 'Romper',
}


def describe(rgb):
    '''rgb: uint8 array (SIZE, SIZE, 3). Returns an L2-normalised float vector (80,).
    Must stay in step with describe() in docs/descriptor.js (checked by tests/test_demo.py).'''
    px = np.asarray(rgb, dtype=np.int64).reshape(-1, 3)
    q = px * COLOR_BINS // 256
    color = np.bincount(q[:, 0] * COLOR_BINS * COLOR_BINS + q[:, 1] * COLOR_BINS + q[:, 2],
                        minlength=COLOR_BINS ** 3).astype(np.float64)
    color /= color.sum()

    gray = (px[:, 0] * 299 + px[:, 1] * 587 + px[:, 2] * 114).reshape(SIZE, SIZE) / 1000.0
    gx = gray[1:-1, 2:] - gray[1:-1, :-2]
    gy = gray[2:, 1:-1] - gray[:-2, 1:-1]
    mag = np.hypot(gx, gy).ravel()
    ang = np.mod(np.arctan2(gy, gx), np.pi).ravel()
    b = np.minimum((ang / np.pi * ORIENT_BINS).astype(np.int64), ORIENT_BINS - 1)
    orient = np.bincount(b, weights=mag, minlength=ORIENT_BINS)
    orient /= orient.sum() + 1e-12

    v = np.concatenate([color, orient])
    return v / (np.linalg.norm(v) + 1e-12)


def nearest(features, vector, k=5, exclude=None):
    '''Indices of the k rows of features with the highest cosine similarity to vector.'''
    sims = features @ vector
    order = [int(i) for i in np.argsort(-sims, kind='stable') if i != exclude]
    return order[:k]


def _runs(mask):
    runs, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i))
            start = None
    return runs


def slice_grid(path):
    '''Cut an upstream result grid into [query, n1..n5] garment tiles.'''
    img = np.asarray(Image.open(path).convert('RGB')).astype(np.int64)
    bg = img[2, 2]
    content = np.abs(img - bg).sum(axis=2) > 40
    runs = [r for r in _runs(content.mean(axis=0) > 0.3) if r[1] - r[0] > 40]
    query, rest = runs[0], (runs[1][0], runs[-1][1])
    rows = _runs(content.mean(axis=1) > 0.3)
    top, bottom = max(rows, key=lambda r: r[1] - r[0])
    boxes = [query]
    step = (rest[1] - rest[0]) / NEIGHBOURS_PER_ROW
    boxes += [(int(rest[0] + i * step), int(rest[0] + (i + 1) * step)) for i in range(NEIGHBOURS_PER_ROW)]
    inset = 11  # drops the green/black frames drawn around tiles
    return [Image.fromarray(img[top + inset:bottom - inset, x0 + inset:x1 - inset].astype(np.uint8))
            for x0, x1 in boxes]


def main():
    out_dir = os.path.join(ROOT, 'docs', 'catalog')
    os.makedirs(out_dir, exist_ok=True)
    items = []
    for fname, category in GRIDS.items():
        for j, tile in enumerate(slice_grid(os.path.join(ROOT, 'Results', fname))):
            name = '%s-%d.jpg' % (fname.split('-')[0].lower(), j)
            tile.thumbnail((240, 320))
            tile.save(os.path.join(out_dir, name), quality=85)
            small = np.asarray(Image.open(os.path.join(out_dir, name)).convert('RGB')
                               .resize((SIZE, SIZE), Image.BILINEAR))
            items.append({'id': len(items), 'file': 'catalog/' + name, 'category': category,
                          'vector': [round(float(x), 6) for x in describe(small)]})
    with open(os.path.join(ROOT, 'docs', 'catalog.json'), 'w') as f:
        json.dump({'descriptor': 'rgb-hist-%d+grad-orient-%d' % (COLOR_BINS ** 3, ORIENT_BINS),
                   'size': SIZE, 'items': items}, f, separators=(',', ':'))
    feats = np.array([it['vector'] for it in items])
    cats = [it['category'] for it in items]
    p5 = np.mean([np.mean([cats[j] == cats[i] for j in nearest(feats, feats[i], 5, i)])
                  for i in range(len(items))])
    print('%d items written; category precision@5 of the handcrafted descriptor: %.2f (chance %.2f)'
          % (len(items), p5, (len(items) / len(GRIDS) - 1) / (len(items) - 1)))


if __name__ == '__main__':
    main()
