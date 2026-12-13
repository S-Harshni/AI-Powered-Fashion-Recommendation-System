import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'code'))
from build_demo_catalog import SIZE, describe, nearest  # noqa: E402

CATALOG = json.load(open(os.path.join(ROOT, 'docs', 'catalog.json')))


def test_descriptor_is_unit_length_and_80_dims():
    v = describe(np.random.default_rng(0).integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8))
    assert v.shape == (80,)
    assert abs(np.linalg.norm(v) - 1) < 1e-9


def test_catalog_files_exist_and_vectors_match_images():
    assert len(CATALOG['items']) == 30
    for it in CATALOG['items']:
        path = os.path.join(ROOT, 'docs', it['file'])
        assert os.path.exists(path)
        px = np.asarray(Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.BILINEAR))
        assert np.allclose(describe(px), it['vector'], atol=1e-5)


def test_item_is_its_own_nearest_neighbour():
    feats = np.array([it['vector'] for it in CATALOG['items']])
    for i in range(len(feats)):
        assert nearest(feats, feats[i], 1) == [i]


def test_nearest_excludes_query():
    feats = np.array([it['vector'] for it in CATALOG['items']])
    assert 3 not in nearest(feats, feats[3], 5, exclude=3)


def test_retrieval_beats_chance():
    # Measured on the committed catalogue; chance for 6-per-category is 5/29 = 0.17.
    feats = np.array([it['vector'] for it in CATALOG['items']])
    cats = [it['category'] for it in CATALOG['items']]
    p5 = np.mean([np.mean([cats[j] == cats[i] for j in nearest(feats, feats[i], 5, i)])
                  for i in range(len(feats))])
    assert p5 > 0.17


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_js_descriptor_matches_python():
    rng = np.random.default_rng(1)
    for _ in range(5):
        rgb = rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)
        rgba = np.concatenate([rgb, np.full((SIZE, SIZE, 1), 255, np.uint8)], axis=2).ravel().tolist()
        js = ("const d=require(%r);const px=JSON.parse(require('fs').readFileSync(0,'utf8'));"
              "console.log(JSON.stringify(d.describe(px,%d)))") % (os.path.join(ROOT, 'docs', 'descriptor.js'), SIZE)
        out = subprocess.run(['node', '-e', js], input=json.dumps(rgba), capture_output=True, text=True, check=True)
        assert np.allclose(json.loads(out.stdout), describe(rgb), atol=1e-9)
