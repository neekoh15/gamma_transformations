# The Smoothing Hypothesis (GPU Benchmark)

<p align="center">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white" />
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-Enabled-76b900?logo=nvidia&logoColor=white" />
  <img alt="HuggingFace" src="https://img.shields.io/badge/HuggingFace-Datasets-yellow?logo=huggingface&logoColor=black" />
  <img alt="Transformers" src="https://img.shields.io/badge/🤗-Transformers-blue" />
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776ab?logo=python&logoColor=white" />
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green" />
</p>

**Parameter-free post-hoc embedding geometry control via element-wise power transform**

This repository contains a **GPU-optimized benchmark** to test the **Smoothing Hypothesis**: that modern vision embedding spaces (e.g. CLIP, SigLIP, DINOv2) can significantly improve retrieval performance by applying a simple **element-wise power transformation** *after* embedding extraction:

[
f(x) = \mathrm{sign}(x),|x|^\gamma
]

* **Smoothing**: (\gamma < 1) → compresses heavy tails, increases isotropy
* **Sharpening**: (\gamma > 1) → amplifies component magnitudes

The method is:

* ✅ parameter-free
* ✅ model-agnostic
* ✅ requires **no fine-tuning**

---

## Abstract

Vector retrieval and zero-shot classification rely heavily on the geometric isotropy and density of the embedding space. While modern vision architectures like CLIP, SigLIP, and DINOv2 produce powerful representations, we hypothesize that their native latent spaces often suffer from anisotropic distributions and heavy-tailed component magnitudes, particularly in contrastive formulations. In this technical report, we propose a parameter-free, element-wise power transformation, (f(x) = \text{sign}(x)|x|^\gamma), to modulate embedding geometry post-hoc.

By applying a **smoothing factor** ((\gamma < 1)), we observe consistent performance gains in contrastive models, achieving a **+3.49% improvement on ImageNet-1k** zero-shot retrieval with CLIP-ViT-B/32, without any fine-tuning. Furthermore, we report a counter-intuitive finding where supervised models (ResNet-50) gain up to **+12.09%** in texture-heavy domains (Beans dataset) using this technique. We present a comprehensive benchmark across six datasets and four architectures, supported by spectral analysis (Kurtosis, Anisotropy, Intrinsic Dimensionality) to validate the geometric mechanisms behind these gains.

---

## Features

* 🚀 GPU-first benchmark (CUDA / CPU fallback)
* 💾 Automatic embedding caching
* 🌊 Streaming ImageNet-1k support via HuggingFace
* 📈 Dense gamma sweep
* 📊 Retrieval metrics: **P@1, P@5, MRR**
* 🎨 Automatic visualization & summary reports

---

## Repository Structure

```
.
├── main.py
└── modules/
    ├── runner.py
    ├── models.py
    └── visualizer.py
```

* **main.py**: experiment orchestration and reporting
* **models.py**: model wrappers (CLIP, ResNet, SigLIP, DINOv2)
* **runner.py**: dataset loading, streaming, gamma sweep, metrics
* **visualizer.py**: plots and summary tables

---

## Benchmarked Models

* **CLIP** – `openai/clip-vit-base-patch32`
* **ResNet-50** – ImageNet-1K V2 weights
* **SigLIP** – `google/siglip-base-patch16-224`
* **DINOv2** – `facebook/dinov2-base`

---

## Benchmarked Datasets

* Fashion-MNIST
* CIFAR-100
* Food-101
* Beans
* Oxford-IIIT Pets
* ImageNet-1k *(validation split, streaming)*

---

## Method Overview

1. Load dataset (streaming for ImageNet)
2. Generate image embeddings in GPU batches
3. (\ell_2) normalize embeddings
4. Apply power transform for each (\gamma)
5. Re-normalize and compute cosine similarity
6. Evaluate retrieval (excluding self-match)

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate

pip install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -U transformers datasets tqdm pandas numpy pillow matplotlib seaborn
```

---

## Running the Benchmark

```bash
python main.py
```

Outputs:

* `master_benchmark_results.csv`
* `embeddings/` (cached vectors)
* `images/`

  * performance curves
  * gain heatmap
  * summary_table.csv

---

## Configuration

Edit in `main.py`:

```python
CONFIG = {
    "BATCH_SIZE": 64,
    "LIMIT_DATA": 20000,
    "GAMMAS": np.linspace(0.1, 2.0, 50),
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
}
```

---

## Reproducibility Notes

* Keep `LIMIT_DATA` fixed when comparing runs
* ImageNet streaming is I/O bound
* Reduce batch size if CUDA OOM occurs

---

## Citation

```bibtex
@misc{smoothinghypothesis2025,
  title   = {The Smoothing Hypothesis: Post-hoc Power Transforms for Vision Embeddings},
  author  = {Author Name},
  year    = {2025},
  note    = {Technical Report}
}
```

---

## License

MIT License

---

## Keywords

`embedding geometry` · `contrastive learning` · `CLIP` · `SigLIP` · `DINOv2` · `zero-shot retrieval` · `anisotropy`
