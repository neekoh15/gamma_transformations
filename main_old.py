# ==============================================================================
# BENCHMARK (GPU EDITION + CACHING): "THE SMOOTHING HYPOTHESIS"
# Datasets: CIFAR-100 (Full), Fashion-MNIST (Full), Food101 (Full)
# Models: CLIP, ResNet, SigLIP, DINOv2
# Hardware: NVIDIA GPU RTX 3060 6GB DDR5 Optimized with Disk Caching
# ==============================================================================

import torch
import numpy as np
import os
import pandas as pd

from modules.models import CLIPWrapper, ResNetWrapper, SigLIPWrapper, DINOv2Wrapper
from modules.runner import ExperimentRunner #, ZeroShotRunner
from modules.visualizer import ExperimentVisualizer

# --- CONFIGURACIÓN ---
CONFIG = {
    "BATCH_SIZE": 64,              # Optimizado para RTX 3060
    "LIMIT_DATA": None,            # None = Usa el dataset completo
    # Generamos 100 gammas entre 0 y 2, asegurando incluir el 1.0
    "GAMMAS": np.unique(np.concatenate((np.linspace(0, 2, 100), [1.0]))),
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "EMBEDDING_DIR": "embeddings"  # Carpeta donde se guardarán los .npy
}

print(f"⚡ HARDWARE DETECTADO: {CONFIG['DEVICE'].upper()}")
if CONFIG['DEVICE'] == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# Crear carpeta de embeddings si no existe
os.makedirs(CONFIG["EMBEDDING_DIR"], exist_ok=True)


# # --- EJECUCIÓN ---
datasets = [
    "fashion_mnist",
    "cifar100",
    "food101",
    "beans",
    "timm/oxford-iiit-pet",
    "ILSVRC/imagenet-1k"
]

emb_models = [CLIPWrapper, ResNetWrapper, SigLIPWrapper, DINOv2Wrapper]

runner = ExperimentRunner(config=CONFIG)

# Bucle de Experimentos
for model_class in emb_models:
    # Inicialización del modelo (se carga en VRAM aquí)
    model_instance = model_class(config=CONFIG)
    
    for dataset in datasets:
        # Ejecuta dataset y guarda en memoria interna del runner
        runner.run_dataset(dataset, model_instance)
        
    # Limpieza crítica de VRAM antes de cargar el siguiente modelo
    del model_instance
    torch.cuda.empty_cache()

# Guardar resultados crudos
raw_df = runner.save_results()

# --- FASE DE VISUALIZACIÓN ---
# Instanciamos el visualizador con el DataFrame de resultados
viz = ExperimentVisualizer(raw_df, output_dir="images")

# Genera Gráficos (Curvas, Heatmap) y Tabla Resumen
summary_df = viz.generate_all()

# --- IMPRESIÓN EN CONSOLA (RESUMEN) ---
print("\n=== RESUMEN FINAL (BASELINE GAMMA 1.0) ===")
print(summary_df.to_string(index=False))