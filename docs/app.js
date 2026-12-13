// In-browser "more like this" demo: pick a catalogue garment or upload a photo,
// get the 5 most similar items by cosine similarity of the handcrafted descriptor.
(function () {
  const K = 5;
  const $ = (id) => document.getElementById(id);
  const catalogEl = $('catalog'), queryEl = $('query'), resultsEl = $('results'), statusEl = $('status');
  let catalog = null;

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.classList.toggle('is-error', !!isError);
  }

  function figure(src, alt, caption) {
    const f = document.createElement('figure');
    const img = new Image();
    img.src = src; img.alt = alt; img.loading = 'lazy'; img.width = 240; img.height = 320;
    const c = document.createElement('figcaption');
    c.textContent = caption;
    f.append(img, c);
    return f;
  }

  function show(querySrc, queryLabel, vector, excludeId) {
    queryEl.replaceChildren(figure(querySrc, 'Query: ' + queryLabel, queryLabel));
    const hits = Descriptor.nearest(catalog.items, vector, K, excludeId);
    resultsEl.replaceChildren(...hits.map(({ item, score }, i) =>
      figure(item.file, `Match ${i + 1}: ${item.category}`, `${item.category} · ${score.toFixed(3)}`)));
    setStatus(`Top ${K} of ${catalog.items.length - (excludeId == null ? 0 : 1)} catalogue items by cosine similarity.`);
    catalogEl.querySelectorAll('button').forEach((b) =>
      b.setAttribute('aria-pressed', String(Number(b.dataset.id) === excludeId)));
  }

  function pickItem(item) {
    show(item.file, item.category, item.vector, item.id);
  }

  function vectorFromImage(img) {
    const size = catalog.size;
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, size, size);
    return Descriptor.describe(ctx.getImageData(0, 0, size, size).data, size);
  }

  $('upload').addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file || !catalog) return;
    if (!file.type.startsWith('image/')) { setStatus('That file is not an image. Try a JPG or PNG.', true); return; }
    if (file.size > 10 * 1024 * 1024) { setStatus('Image is over 10 MB. Try a smaller one.', true); return; }
    const url = URL.createObjectURL(file);
    const img = new Image();
    setStatus('Reading your photo…');
    img.onload = () => show(url, 'Your upload', vectorFromImage(img), null);
    img.onerror = () => setStatus('Could not decode that image.', true);
    img.src = url;
  });

  fetch('catalog.json')
    .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then((data) => {
      catalog = data;
      catalogEl.replaceChildren(...data.items.map((item) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.dataset.id = item.id;
        b.setAttribute('aria-pressed', 'false');
        b.setAttribute('aria-label', `Find items like ${item.category} #${item.id + 1}`);
        const img = new Image();
        img.src = item.file; img.alt = ''; img.loading = 'lazy'; img.width = 240; img.height = 320;
        b.append(img);
        b.addEventListener('click', () => pickItem(item));
        return b;
      }));
      $('upload').disabled = false;
      pickItem(data.items[6]);
    })
    .catch(() => setStatus('Could not load the catalogue. Serve docs/ over HTTP (python -m http.server) and reload.', true));
})();
