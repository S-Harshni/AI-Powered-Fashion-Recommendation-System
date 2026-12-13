# Atelier Match: AI-Powered Fashion Recommendation System

[![CI](https://github.com/S-Harshni/AI-Powered-Fashion-Recommendation-System/actions/workflows/ci.yml/badge.svg)](https://github.com/S-Harshni/AI-Powered-Fashion-Recommendation-System/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live_demo-GitHub_Pages-d4b06a)](https://s-harshni.github.io/AI-Powered-Fashion-Recommendation-System/)
![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-ff6f00?logo=tensorflow&logoColor=white)

"More like this" for clothing. A ResNet learns to classify garments and localise them with a bounding box. Its 64-dimensional feature layer then works as an embedding, and cosine nearest-neighbour search returns the items that look most alike.

**Live demo:** [s-harshni.github.io/AI-Powered-Fashion-Recommendation-System](https://s-harshni.github.io/AI-Powered-Fashion-Recommendation-System/). Pick a garment or use your own photo; matching runs in your browser.

![Atelier Match demo, desktop](docs/screenshots/desktop.png)

## Features

- **TensorFlow 2 training pipeline:** ResNet (6n+2 layers) with a 6-class head and a bounding-box regression head, trained with a multi-task loss.
- **Recommendation step:** L2-normalised features plus cosine k-NN (`code/recommend.py`).
- **Dataset-free verification:** `code/smoke_test.py` trains the real network on synthetic garments and checks retrieval end to end.
- **In-browser demo:** a 30-item DeepFashion catalogue, click-to-query, photo upload, similarity scores. No server, nothing uploaded.

## Architecture

```mermaid
flowchart LR
  A[DeepFashion images + boxes] --> B[preprocessing.py<br/>CSV splits]
  B --> C[fashion_input.py<br/>64x64 batches]
  C --> D[simple_resnet.py<br/>ResNet: class + bbox heads]
  D --> E[64-d feature layer]
  E --> F[recommend.py<br/>cosine k-NN]
  F --> G[top-k similar items]
  H[build_demo_catalog.py<br/>handcrafted descriptor] --> I[docs/catalog.json]
  I --> J[docs/app.js<br/>browser k-NN]
```

| File | Role |
|---|---|
| `code/preprocessing.py` | Reads DeepFashion annotations, rescales boxes, writes train/validation CSVs |
| `code/fashion_input.py` | Loads, resizes and whitens images; random batches |
| `code/simple_resnet.py` | The ResNet, `NUM_LABELS = 6`, plus the bbox head |
| `code/train_n_test.py` | Momentum SGD with step decay, checkpoints; `test()` exports the feature layer |
| `code/recommend.py` | Cosine nearest-neighbour recommender |
| `code/smoke_test.py` | End-to-end check on synthetic data |
| `code/build_demo_catalog.py` | Builds the browser demo's catalogue and vectors |
| `docs/` | GitHub Pages site: `index.html`, `descriptor.js`, `app.js` |

## About the browser demo

No trained weights are published for this project, so the page cannot run the ResNet. It uses a handcrafted 80-d descriptor instead (64-bin RGB histogram + 16-bin gradient-orientation histogram), computed the same way in Python and JavaScript (a test checks they agree). The retrieval step is the same cosine k-NN. On the 30-item catalogue it reaches category precision@5 of 0.41, against 0.17 by chance. The catalogue photos are cut from the upstream project's DeepFashion result grids in `Results/`.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # full pipeline (TensorFlow, OpenCV, scikit-learn)
cd code && python smoke_test.py          # about 3 minutes on a laptop CPU
```

Measured output (local run, 2026-12-13):

```
step  299  loss 0.082  train top-1 error 0.00
feature matrix (192, 64), precision@5 of nearest-neighbour retrieval: 1.00 (chance 0.17)
SMOKE TEST PASSED
```

Run the site locally: `cd docs && python -m http.server 8000`.

No environment variables or API keys are needed, so there is no `.env.example`.

### Train on DeepFashion

1. Download the [DeepFashion Attribute Prediction](http://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html) subset into `data/`.
2. `python code/preprocessing.py`
3. `python code/train_n_test.py --version exp1` (flags live in `code/hyper_parameters.py`)
4. Export features with `Train().test()`, then:
   `python code/recommend.py --features data/catalog_fc.npy --images data/catalog.csv --query 0 --k 5`

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v tests        # 6 tests: descriptor, catalogue integrity, k-NN, JS/Python parity
```

CI runs these tests plus the TensorFlow smoke test on every push and pull request.

## Upstream results on DeepFashion

These grids come from the upstream project (query on the left, neighbours on the right):

| Jackets | Dresses |
|---|---|
| ![Jackets](Results/Jacket-Examples.png) | ![Dresses](Results/Dresses-Examples.png) |

## Limitations

- No DeepFashion training run or weights are in this repo. The DeepFashion pictures above are upstream results, not reproduced here.
- The classifier has 6 labels, not DeepFashion's 50 categories.
- The browser demo uses a handcrafted descriptor, not the learned embedding.

## Credits

Model and training code are adapted from [khanhnamle1994/fashion-recommendation](https://github.com/khanhnamle1994/fashion-recommendation), which also supplied the result images. Dataset: Liu et al., *DeepFashion*, CVPR 2016.

## Author

**S Harshni** · [Portfolio](https://s-harshni.github.io/S-Harshni/) · [LinkedIn](https://www.linkedin.com/in/ks-harshni/) · [GitHub](https://github.com/S-Harshni)
