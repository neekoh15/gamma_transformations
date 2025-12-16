import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import os
from sklearn.decomposition import PCA
from scipy.stats import kurtosis, skew

# Configuración
RESULTS_FILE = "master_benchmark_results.csv"
EMBEDDING_DIR = "embeddings"
OUTPUT_DIR = "paper_assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# 1. GENERADOR DE CURVAS GAMMA (6 IMÁGENES)
# ==============================================================================
def plot_gamma_curves():
    print("🎨 Generando curvas de Gamma...")
    df = pd.read_csv(RESULTS_FILE)
    datasets = df["Dataset"].unique()
    
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
    
    for ds in datasets:
        ds_clean_name = ds.replace("/", "_").replace(":", "_")
        plt.figure(figsize=(8, 6))
        
        # Filtrar datos
        subset = df[df["Dataset"] == ds]
        
        # Plot
        sns.lineplot(data=subset, x="Gamma", y="P@1", hue="Model", 
                     linewidth=2.5, marker="o", markersize=6)
        
        # Línea vertical en Gamma=1
        plt.axvline(x=1.0, color='gray', linestyle='--', alpha=0.7, label="Vanilla")
        
        plt.title(f"Sensitivity: {ds.split('/')[-1]}") # Nombre corto
        plt.xlabel(r"Gamma ($\gamma$)")
        plt.ylabel("Precision@1")
        plt.legend(loc='best', fontsize=10)
        plt.tight_layout()
        
        save_path = f"{OUTPUT_DIR}/curve_{ds_clean_name}.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"   ✅ Guardado: {save_path}")

# ==============================================================================
# 2. ANÁLISIS GEOMÉTRICO AVANZADO (Kurtosis, ID, Espectro)
# ==============================================================================
def compute_intrinsic_dimensionality(data):
    # MLE estimator for Intrinsic Dimensionality (Levina-Bickel)
    # data: [N, D]
    k = 20  # Nearest neighbors
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=k+1, n_jobs=-1).fit(data)
    dist, _ = nbrs.kneighbors(data)
    dist = dist[:, 1:] # Exclude self
    
    # MLE formula
    v = np.sum(np.log(dist[:, -1:] / dist[:, :-1]), axis=1)
    id_mle = np.mean((k - 2) / v)
    return id_mle

def analyze_geometry():
    print("\n📐 Calculando Métricas Geométricas Avanzadas (esto tardará un poco)...")
    
    # Buscar archivos .npy en la carpeta
    files = [f for f in os.listdir(EMBEDDING_DIR) if f.endswith(".npy") and "_labels" not in f]
    
    stats = []
    
    for f in files:
        # Parsear nombre: dataset_modelo.npy
        name_parts = f.replace(".npy", "").split("_")
        # Heurística simple para separar dataset y modelo (ajustar según tus nombres reales)
        # Asumimos que el modelo es la última parte (CLIP-ViT-B-32, ResNet-50, etc)

        # ******** [IMPORTANT] *******
        # model names:
        # CLIP-ViT-B-32
        # DINOv2-Base
        # ResNet-50
        # SigLIP-Base

        if "CLIP" in f: model = "CLIP"; ds = f.split("_CLIP")[0]
        elif "ResNet" in f: model = "ResNet"; ds = f.split("_ResNet")[0]
        elif "SigLIP" in f: model = "SigLIP"; ds = f.split("_SigLIP")[0]
        elif "DINO" in f: model = "DINOv2"; ds = f.split("_DINO")[0]
        else: continue

        # Cargar Embeddings
        path = os.path.join(EMBEDDING_DIR, f)
        # Cargar como float32 para precisión en cálculos espectrales
        emb = np.load(path).astype(np.float32)
        
        # Muestreo si es muy grande (>20k) para acelerar SVD/ID
        if len(emb) > 20000:
            indices = np.random.choice(len(emb), 20000, replace=False)
            emb = emb[indices]
            
        # Normalizar
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / (norm + 1e-10)
        
        # --- 1. KURTOSIS (Medida de "Spikiness") ---
        # Kurtosis alta = Vectores dispersos con picos raros
        kurt_val = kurtosis(emb.flatten())
        
        # --- 2. SPECTRAL ANALYSIS (Anisotropía) ---
        # Singular Value Decomposition
        # Covariance matrix approx via SVD on X
        _, s, _ = np.linalg.svd(emb, full_matrices=False)
        eigvals = s**2 / (len(emb) - 1)
        
        # Alpha Ratio: Lambda_1 / Lambda_mean (Cuanto domina la dirección principal)
        # Alto = Muy Anisotrópico (Malo). Bajo = Isotrópico (Bueno).
        alpha = eigvals[0] / np.mean(eigvals)
        
        # Effective Rank (Entropía espectral)
        # exp(Entropy(normalized_eigenvalues))
        p = eigvals / np.sum(eigvals)
        entropy = -np.sum(p * np.log(p + 1e-10))
        eff_rank = np.exp(entropy)
        
        # --- 3. INTRINSIC DIMENSIONALITY (ID) ---
        intr_dim = compute_intrinsic_dimensionality(emb)
        
        stats.append({
            "Dataset": ds,
            "Model": model,
            "Kurtosis": kurt_val,
            "Anisotropy (alpha)": alpha,
            "Eff. Rank": eff_rank,
            "Intrinsic Dim": intr_dim
        })
        print(f"   ✅ {ds} - {model}: ID={intr_dim:.1f}, Aniso={alpha:.1f}")

    # Guardar Tabla
    df_geo = pd.DataFrame(stats)
    df_geo.to_csv(f"{OUTPUT_DIR}/geometric_analysis.csv", index=False)
    
    # Generar código LaTeX para la tabla
    print("\n📋 CÓDIGO LATEX PARA LA TABLA GEOMÉTRICA:")
    print(df_geo.to_latex(index=False, float_format="%.2f", caption="Geometric Analysis of Embeddings"))

# Ejecutar todo
plot_gamma_curves()
analyze_geometry()
