// Handcrafted garment descriptor + cosine k-NN. Mirrors describe()/nearest() in
// code/build_demo_catalog.py; tests/test_demo.py checks both give the same vector.
(function (root) {
  const COLOR_BINS = 4, ORIENT_BINS = 16;

  // rgba: Uint8ClampedArray / array of size*size*4 (canvas ImageData layout).
  function describe(rgba, size) {
    const color = new Float64Array(COLOR_BINS ** 3);
    const gray = new Float64Array(size * size);
    for (let p = 0; p < size * size; p++) {
      const r = rgba[p * 4], g = rgba[p * 4 + 1], b = rgba[p * 4 + 2];
      const q = (c) => Math.floor((c * COLOR_BINS) / 256);
      color[q(r) * COLOR_BINS * COLOR_BINS + q(g) * COLOR_BINS + q(b)] += 1;
      gray[p] = (r * 299 + g * 587 + b * 114) / 1000;
    }
    for (let i = 0; i < color.length; i++) color[i] /= size * size;

    const orient = new Float64Array(ORIENT_BINS);
    let total = 0;
    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const gx = gray[y * size + x + 1] - gray[y * size + x - 1];
        const gy = gray[(y + 1) * size + x] - gray[(y - 1) * size + x];
        const mag = Math.hypot(gx, gy);
        let ang = Math.atan2(gy, gx);
        ang = ((ang % Math.PI) + Math.PI) % Math.PI;
        const bin = Math.min(Math.floor((ang / Math.PI) * ORIENT_BINS), ORIENT_BINS - 1);
        orient[bin] += mag;
        total += mag;
      }
    }
    const v = [...color, ...orient.map((o) => o / (total + 1e-12))];
    const norm = Math.hypot(...v) + 1e-12;
    return v.map((x) => x / norm);
  }

  function nearest(items, vector, k, excludeId) {
    return items
      .filter((it) => it.id !== excludeId)
      .map((it) => ({ item: it, score: it.vector.reduce((s, x, i) => s + x * vector[i], 0) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k);
  }

  const api = { describe, nearest };
  if (typeof module !== 'undefined') module.exports = api;
  else root.Descriptor = api;
})(this);
