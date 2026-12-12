# Experimental Pages

Static experiments for GitHub Pages. The root `index.html` links to each demo.

## Little Wiki Search

Open `wiki-search/` through an HTTP server. The demo is self-contained: relative
asset URLs, locally bundled tokenizer and ONNX Runtime Web, actual model bytes
(no symlinks), and the same six sample queries as the local Python demo.

```bash
cd /home/panco/Work/experimental-pages
python3 -m http.server --bind 127.0.0.1 8770
```

Then open http://127.0.0.1:8770/ and choose **Open Wiki Search**. Do not open the
HTML through `file://`; browser modules, workers and WASM require HTTP/HTTPS.
For GitHub Pages, publish this repository's root. No build command, backend,
API keys, GPU or cross-origin isolation headers are required. `.nojekyll` keeps
this a plain static site. Nothing has been pushed or published automatically.

The C + SFT epoch-2 model indexes the first 40,000 articles of the pinned
20250703.simple snapshot. It uses 4 layers, width 256, head dimension 64, context
128 including BOS, and preserves casing. INT8 weight storage is reconstructed
into FP32 computation; the model file is 50.91 MiB. Quantization reduces download
size but does not guarantee lower inference memory. Initial internet download
speed depends on the visitor's connection. Only desktop Chromium has been tested.

Local measurements: about 25 ms warm CPU WASM inference. Against FP32 on 600
reserved queries, top-1 changed from 43.33% to 43.17%, top-10 from 60.83% to 60.33%.
Browser/native INT8 parity passed 13 numerical/ranking cases; tokenizer parity
passed 128 cases. These are development results, not a new blind benchmark.
The validation tools inside the demo let you rerun parity checks and download
reports. Search queries stay in the browser; opening a result visits Wikipedia.
The hosting service can still receive ordinary asset requests.

## Files and provenance

- `wiki-search/model.onnx`: portable quantized model (53,385,302 bytes).
- `wiki-search/articles.json`: titles and Wikipedia URLs in classifier-ID order.
- `wiki-search/probe.json`, `reference.f32`: tokenizer and native INT8 test cases.
- `wiki-search/vendor/`: ONNX Runtime Web 1.31.1, js-tiktoken bundle, licenses.
- `demo-manifest.json`: complete packaged-asset checksums and source run.

Source and reproduction notes on the original workstation:
`/home/panco/Work/learning-transformers/search_engine/ONNX.md`.
The original FP32 demo and training checkpoints remain in that project.
The packaged files can be committed normally; no Git LFS is configured.

## Attribution

Article titles come from Wikipedia contributors; the demo links to the original
articles and their histories/licenses. Runtime: Microsoft ONNX Runtime (MIT).
Tokenizer: dqbd/tiktoken (MIT); base64-js (MIT). Upstream licenses and ONNX Runtime
third-party notices are included under `wiki-search/vendor/licenses/`.
