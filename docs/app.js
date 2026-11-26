// CNN-ViT Alzheimer's MRI Classifier - in-browser prototype.
// Runs the trained model (converted to ONNX) with onnxruntime-web. Images never leave the browser.
(() => {
  'use strict';
  const MODEL_DIR = 'model/';
  const SIZE = 224;
  const STAGES = [
    'CNN feature extraction (ResNet50V2)',
    'Patch embedding + positional encoding',
    'Multi-head self-attention × 4',
    'Fusion: F_cnn + F_vit',
    'Softmax classification',
  ];
  const DESCRIPTIONS = {
    NonDemented: 'No dementia-related structural patterns were detected in this scan.',
    VeryMildDemented: 'Very early structural changes consistent with very mild dementia were detected.',
    MildDemented: 'Structural changes consistent with mild dementia were detected.',
    ModerateDemented: 'Pronounced structural changes consistent with moderate dementia were detected.',
  };

  const $ = (id) => document.getElementById(id);
  let session = null, manifest = null, loading = false, imageEl = null;

  // ---- repository links (derived from the GitHub Pages address) ----
  (function setRepoLinks() {
    let url = 'https://github.com/';
    const host = location.hostname;
    if (host.endsWith('github.io')) {
      const owner = host.split('.')[0];
      const repo = location.pathname.split('/').filter(Boolean)[0] || `${owner}.github.io`;
      url = `https://github.com/${owner}/${repo}`;
    }
    $('repo-link').href = url;
    $('repo-btn').href = url;
  })();

  // ---- fill metrics from the real evaluation file, when available ----
  fetch('results/metrics_cnn_vit.json').then((r) => (r.ok ? r.json() : null)).then((m) => {
    if (!m) return;
    document.querySelectorAll('[data-metric]').forEach((el) => {
      const v = m[el.dataset.metric];
      if (typeof v !== 'number') return;
      el.textContent = el.dataset.raw ? v.toLocaleString('en-GB') : (v * 100).toFixed(2) + '%';
    });
  }).catch(() => {});

  // ---- model loading ----
  function setStatus(text, ready) {
    $('model-status-text').textContent = text;
    $('model-status').classList.toggle('ready', !!ready);
  }

  async function fetchWithProgress(url, onBytes) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not download ${url} (HTTP ${res.status})`);
    if (!res.body || !res.body.getReader) {
      const buf = new Uint8Array(await res.arrayBuffer());
      onBytes(buf.length);
      return buf;
    }
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      onBytes(value.length);
    }
    const out = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out;
  }

  async function loadModel() {
    if (session || loading) return;
    loading = true;
    $('load-btn').disabled = true;
    $('error').textContent = '';
    try {
      setStatus('Downloading model…');
      manifest = await (await fetch(MODEL_DIR + 'manifest.json')).json();
      const total = manifest.bytes;
      let done = 0;
      $('progress').hidden = false;
      const update = (n) => {
        done += n;
        const pct = Math.min(100, (done / total) * 100);
        $('progress-fill').style.width = pct + '%';
        $('progress-text').textContent = `${(done / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
      };
      const parts = [];
      for (const p of manifest.parts) parts.push(await fetchWithProgress(MODEL_DIR + p, update));
      const bytes = new Uint8Array(total);
      let off = 0;
      for (const p of parts) { bytes.set(p, off); off += p.length; }

      setStatus('Starting model…');
      ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
      ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
      setStatus('Model loaded and ready', true);
      $('progress-text').textContent = '';
      $('progress').hidden = true;
      $('load-btn').hidden = true;
      $('analyze-btn').disabled = !imageEl;
    } catch (err) {
      setStatus('Model not loaded');
      $('error').textContent = 'The model could not be loaded: ' + err.message;
      $('load-btn').disabled = false;
    } finally {
      loading = false;
    }
  }
  $('load-btn').addEventListener('click', loadModel);

  // ---- image selection ----
  const frame = $('scan-frame');
  const input = $('file-input');
  function setFile(file) {
    $('error').textContent = '';
    if (!file) return;
    if (!/\.(jpe?g|png)$/i.test(file.name) && !/^image\/(jpeg|png)$/.test(file.type)) {
      $('error').textContent = 'Please choose a JPG or PNG image.';
      return;
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      imageEl = img;
      $('preview').src = url;
      $('dropzone-empty').style.display = 'none';
      $('image-holder').style.display = 'block';
      $('reset-btn').hidden = false;
      $('analyze-btn').disabled = !session;
      $('result').classList.remove('show');
      $('stage').textContent = session ? '' : 'Load the model first (button above).';
    };
    img.onerror = () => { $('error').textContent = 'That file could not be read as an image.'; };
    img.src = url;
  }
  function reset() {
    imageEl = null;
    input.value = '';
    $('image-holder').style.display = 'none';
    $('dropzone-empty').style.display = 'block';
    $('analyze-btn').disabled = true;
    $('reset-btn').hidden = true;
    $('result').classList.remove('show');
    $('stage').textContent = '';
    $('error').textContent = '';
  }
  frame.addEventListener('click', () => input.click());
  frame.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
  input.addEventListener('change', () => setFile(input.files[0]));
  ['dragenter', 'dragover'].forEach((ev) => frame.addEventListener(ev, (e) => { e.preventDefault(); frame.classList.add('drag-over'); }));
  ['dragleave', 'drop'].forEach((ev) => frame.addEventListener(ev, (e) => { e.preventDefault(); frame.classList.remove('drag-over'); }));
  frame.addEventListener('drop', (e) => setFile(e.dataTransfer.files[0]));
  $('reset-btn').addEventListener('click', reset);

  // ---- preprocessing: same as the Python app (greyscale -> 224x224 -> 3 channels -> [0, 1]) ----
  function preprocess(img) {
    const w = img.naturalWidth, h = img.naturalHeight;
    const src = document.createElement('canvas');
    src.width = w; src.height = h;
    const sctx = src.getContext('2d');
    sctx.drawImage(img, 0, 0);
    const d = sctx.getImageData(0, 0, w, h);
    const px = d.data;
    for (let i = 0; i < px.length; i += 4) {
      // ITU-R 601-2 luma, exactly as Pillow's convert("L")
      const l = (px[i] * 19595 + px[i + 1] * 38470 + px[i + 2] * 7471 + 0x8000) >> 16;
      px[i] = px[i + 1] = px[i + 2] = l;
      px[i + 3] = 255;
    }
    sctx.putImageData(d, 0, 0);
    const dst = document.createElement('canvas');
    dst.width = SIZE; dst.height = SIZE;
    const dctx = dst.getContext('2d');
    dctx.imageSmoothingEnabled = true;
    dctx.imageSmoothingQuality = 'high';
    dctx.drawImage(src, 0, 0, SIZE, SIZE);
    const out = dctx.getImageData(0, 0, SIZE, SIZE).data;
    const x = new Float32Array(SIZE * SIZE * 3);
    for (let p = 0, j = 0; p < out.length; p += 4, j += 3) {
      const v = out[p] / 255;
      x[j] = v; x[j + 1] = v; x[j + 2] = v;
    }
    return new ort.Tensor('float32', x, [1, SIZE, SIZE, 3]);
  }

  // ---- inference ----
  async function analyze() {
    if (!session || !imageEl) return;
    $('error').textContent = '';
    $('analyze-btn').disabled = true;
    $('reset-btn').disabled = true;
    $('sweep').classList.add('active');
    let i = 0;
    $('stage').textContent = '> ' + STAGES[0];
    const timer = setInterval(() => { i = Math.min(i + 1, STAGES.length - 1); $('stage').textContent = '> ' + STAGES[i]; }, 450);
    try {
      await new Promise((r) => setTimeout(r, 50)); // let the UI paint before the heavy work
      const t0 = performance.now();
      const feeds = { [manifest.input_name]: preprocess(imageEl) };
      const result = await session.run(feeds);
      const probs = Array.from(result[manifest.output_name].data);
      const ms = performance.now() - t0;
      await new Promise((r) => setTimeout(r, Math.max(0, 450 * STAGES.length - ms)));
      render(probs, ms);
      $('stage').textContent = '> Analysis complete';
    } catch (err) {
      $('error').textContent = 'Analysis failed: ' + err.message;
      $('stage').textContent = '';
    } finally {
      clearInterval(timer);
      $('sweep').classList.remove('active');
      $('analyze-btn').disabled = false;
      $('reset-btn').disabled = false;
    }
  }
  $('analyze-btn').addEventListener('click', analyze);

  function render(probs, ms) {
    const ranked = manifest.class_names
      .map((name, k) => ({ name, label: manifest.class_labels[k], p: probs[k] }))
      .sort((a, b) => b.p - a.p);
    $('top-label').textContent = ranked[0].label;
    const list = $('prob-list');
    list.innerHTML = '';
    ranked.forEach((c, idx) => {
      const row = document.createElement('div');
      row.className = 'prob-row' + (idx === 0 ? ' top' : '');
      const head = document.createElement('div');
      head.className = 'prob-label';
      const name = document.createElement('span');
      name.textContent = c.label;
      const val = document.createElement('span');
      val.className = 'val';
      val.textContent = (c.p * 100).toFixed(1) + '%';
      head.append(name, val);
      const bar = document.createElement('div');
      bar.className = 'bar';
      const fill = document.createElement('span');
      bar.append(fill);
      row.append(head, bar);
      if (idx === 0) {
        const desc = document.createElement('div');
        desc.className = 'prob-desc';
        desc.textContent = DESCRIPTIONS[c.name] || '';
        row.append(desc);
      }
      list.append(row);
      requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = (c.p * 100) + '%'; }));
    });
    $('timing').textContent = `Computed in your browser in ${(ms / 1000).toFixed(1)} s.`;
    $('result').classList.add('show');
    $('result').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
})();
