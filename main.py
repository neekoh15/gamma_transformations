# ==============================================================================
# BENCHMARK (GPU EDITION + OPTIMIZED): "THE SMOOTHING HYPOTHESIS"
# Datasets: CIFAR-100, Fashion-MNIST, Food101, Beans, Pets, ImageNet
# Models: CLIP, ResNet, SigLIP, DINOv2
# Hardware: NVIDIA GPU Optimized
# ==============================================================================

import torch
import numpy as np
import os
import pandas as pd
import gc

from modules.models import CLIPWrapper, ResNetWrapper, SigLIPWrapper, DINOv2Wrapper
from modules.runner import ExperimentRunner
from modules.visualizer import ExperimentVisualizer

# --- CONFIGURATION ---
CONFIG = {
    "BATCH_SIZE": 64,
    # None = Full streaming for ImageNet / Full dataset for others
    # Set to integer (e.g., 20000) for faster debugging/subset
    "LIMIT_DATA": 20000, 
    "GAMMAS": np.unique(np.concatenate((np.linspace(0.1, 2.0, 50), [1.0]))),
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "EMBEDDING_DIR": "embeddings",
    "OUTPUT_DIR": "master_benchmark_results.csv"
}

print(f"⚡ HARDWARE DETECTED: {CONFIG['DEVICE'].upper()}")
if CONFIG['DEVICE'] == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

os.makedirs(CONFIG["EMBEDDING_DIR"], exist_ok=True)

# --- EXECUTION ---
datasets = [
    "fashion_mnist",
    "cifar100",
    "food101",
    "beans",                 
    "timm/oxford-iiit-pet", 
    "ILSVRC/imagenet-1k"     # Streaming is handled automatically in runner
]

emb_models = [CLIPWrapper, ResNetWrapper, SigLIPWrapper, DINOv2Wrapper]
runner = ExperimentRunner(config=CONFIG, output_dir=CONFIG["OUTPUT_DIR"])

# 1. IMAGE-TO-IMAGE RETRIEVAL LOOP
print("\n" + "="*50)
print("🚀 PHASE 1: IMAGE-TO-IMAGE RETRIEVAL")
print("="*50)

for model_class in emb_models:
    model_instance = model_class(config=CONFIG)
    for dataset in datasets:
        runner.run_dataset(dataset, model_instance)
    del model_instance
    torch.cuda.empty_cache()
    gc.collect()


# 3. REPORTING
print("\n" + "="*50)
print("📊 GENERATING FINAL REPORT")
print("="*50)

all_results = runner.results
final_df = pd.DataFrame(all_results)
final_df.to_csv(CONFIG["OUTPUT_DIR"], index=False)

try:
    viz = ExperimentVisualizer(final_df, output_dir="images")
    summary_df = viz.generate_all()
    print("\n=== FINAL SUMMARY (BASELINE GAMMA 1.0) ===")
    print(summary_df.to_string(index=False))
except Exception as e:
    print(f"⚠️ Visualization skipped: {e}")