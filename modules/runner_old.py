import torch
import torch.nn as nn
from datasets import load_dataset
import numpy as np
import pandas as pd
from tqdm import tqdm
import gc
import os

class ExperimentRunner:
    def __init__(self, config, output_dir = 'raw/raw_results.csv'):
        self.CONFIG = config
        self.results = []
        self.device = self.CONFIG["DEVICE"]
        self.output_dir = output_dir

    def normalize_vectors_torch(self, tensor):
        # Versión PyTorch en GPU
        norms = torch.norm(tensor, p=2, dim=1, keepdim=True)
        # Evitar división por cero
        norms[norms == 0] = 1e-10
        return tensor / norms

    def apply_gamma_torch(self, tensor, gamma):
        if gamma == 1.0: return tensor
        # Operaciones tensoriales masivas en GPU
        # f(x) = sign(x) * |x|^gamma
        transformed = torch.sign(tensor) * torch.pow(torch.abs(tensor), gamma)
        return self.normalize_vectors_torch(transformed)

    def calculate_metrics_torch(self, sim_matrix, true_labels_tensor, k=5):
        """
        Calcula métricas usando operaciones de GPU puras.
        sim_matrix: Tensor [N, N] en CUDA
        true_labels: Tensor [N] en CUDA
        """
        n = sim_matrix.shape[0]
        
        # 1. Obtener Top K+1 índices más altos (Top 1 suele ser self)
        # torch.topk es MUCHO más rápido que argsort total
        top_scores, top_indices = torch.topk(sim_matrix, k=k+1, dim=1)
        
        # 2. Filtrar self-match
        # Creamos una máscara para excluir la diagonal (i == j)
        # Una forma eficiente vectorizada en GPU:
        
        # Generamos indices de filas
        arange = torch.arange(n, device=self.device).unsqueeze(1) # [N, 1]
        
        # El top 1 debería ser uno mismo (índice == arange).
        # Si top_indices[:, 0] == arange, lo ignoramos y tomamos del 1 al K+1
        # Si no (caso raro), tomamos del 0 al K.
        # Para simplificar y velocidad en benchmark: asumiendo que self siempre es el max score:
        top_k_indices = top_indices[:, 1:] # [N, K]
        
        # 3. Comparar con etiquetas reales
        # Expandimos labels para comparar contra la matriz [N, K]
        # true_labels: [N] -> [N, 1]
        query_labels = true_labels_tensor.unsqueeze(1) 
        retrieved_labels = true_labels_tensor[top_k_indices] # [N, K] gather implícito
        
        hits = (retrieved_labels == query_labels) # Matriz booleana [N, K]
        
        # 4. Calcular Métricas (Reducciones)
        # P@1: Si la primera columna es True
        p_at_1 = hits[:, 0].float().mean().item()
        
        # P@K: Si hay algún True en la fila
        p_at_k = hits.any(dim=1).float().mean().item()
        
        # MRR
        # Encontramos el índice del primer True en cada fila
        # hits es [N, K]. argmax devuelve el primer índice del máximo (True=1).
        # Pero si todo es False, devuelve 0. Necesitamos manejar eso.
        has_hit = hits.any(dim=1)
        first_hit_idx = hits.float().argmax(dim=1) + 1 # 1-based rank
        
        mrr_scores = torch.zeros(n, device=self.device)
        mrr_scores[has_hit] = 1.0 / first_hit_idx[has_hit].float()
        mrr = mrr_scores.mean().item()

        return {
            "P@1": p_at_1,
            f"P@{k}": p_at_k,
            "MRR": mrr
        }

    def get_cache_path(self, dataset_name:str, model_name:str):
        # ESTANDARIZACIÓN CRÍTICA: Siempre usar guion bajo '_' para evitar errores de path
        safe_model_name = model_name.replace("/", "-")
        safe_ds_name = dataset_name.replace("/", "_") 
        filename = f"{safe_ds_name}_{safe_model_name}.npy"
        return os.path.join(self.CONFIG["EMBEDDING_DIR"], filename)

    def run_dataset(self, dataset_name, model_wrapper):
        print(f"\n🚀 PROCESANDO I2I (GPU MODE): {dataset_name} con {model_wrapper.name}")
        
        ds = None
        # Configuración especial para ImageNet
        is_imagenet = "imagenet-1k" in dataset_name
       
        # 1. CARGA DE DATOS
        if is_imagenet:
            print(f"   🌊 Modo Streaming activado para {dataset_name}...")
            try:
                # Usamos streaming=True para no descargar 150GB
                # Usamos split="validation" porque "test" no tiene etiquetas públicas en ImageNet
                                        
                stream_ds = load_dataset(dataset_name, split="validation" if is_imagenet else "train", streaming=True)
                
                # Tomamos solo la cantidad necesaria (LIMIT_DATA)
                limit = self.CONFIG["LIMIT_DATA"] if self.CONFIG["LIMIT_DATA"] else 5000 # Default a 5k si es None para no morir
                print(f"   📉 Bajando buffer de {limit} imágenes en RAM...")
                
                # Convertimos el iterable a una lista de diccionarios en memoria
                data_buffer = list(stream_ds.take(limit))
                
                # Reconstruimos un objeto accesible por indices para compatibilidad
                ds = {
                    "image": [x["image"] for x in data_buffer],
                    "label": [x["label"] for x in data_buffer]
                }
                
                # Extraemos nombres de clases para ZeroShot
                # ImageNet tiene 1000 clases, necesitamos extraer el feature de un item
                features = stream_ds.features["label"]
                # Guardamos esto en el objeto para usarlo luego
                self.imagenet_classes = features.names
                
            except Exception as e:
                print(f"❌ Error cargando ImageNet: {e}")
                return
        else:
            # Carga estándar para datasets pequeños (CIFAR, Fashion, etc)
            splits = ["test", "validation"]
            if self.CONFIG["LIMIT_DATA"]:
                splits = [f"{s}[:{self.CONFIG['LIMIT_DATA']}]" for s in splits]
                
            for split in splits:
                try:
                    ds = load_dataset(dataset_name, split=split)
                    break
                except Exception:
                    continue
        
        if ds is None:
            print(f"❌ Error cargando {dataset_name}")
            return

        # 2. DETECCIÓN DE COLUMNAS Y CLASES
        if is_imagenet:
            labels_np = np.array(ds["label"])
            label_type = "ImageNet-1k"
            image_col = "image"
            images = ds["image"]

        elif "cifar100" in dataset_name:
            labels_np = np.array(ds["fine_label"])
            label_type = "Fine-Grained"
            image_col = "img"
            images = ds[image_col]
        elif "oxford" in dataset_name or "pet" in dataset_name:
            labels_np = np.array(ds["label"])
            label_type = "Pet-Breeds"
            image_col = "image"
            images = ds[image_col]
        elif "cats_vs_dogs" in dataset_name:
            labels_np = np.array(ds["labels"])
            label_type = "Binary"
            image_col = "image"
            images = ds[image_col]
        elif "beans" in dataset_name:
            labels_np = np.array(ds["labels"])
            label_type = "Disease-Type"
            image_col = "image"
            images = ds[image_col]
        else:
            labels_np = np.array(ds["label"])
            label_type = "Category"
            image_col = "image" if "image" in ds.column_names else "img"
            images = ds[image_col]

        # Mover etiquetas a GPU
        labels_tensor = torch.tensor(labels_np, device=self.device)

        # 3. GESTIÓN DE EMBEDDINGS (CACHE)
        cache_path = self.get_cache_path(dataset_name, model_wrapper.name)
        
        full_embeddings_np = None
        if os.path.exists(cache_path):
            print(f"   💾 CACHE HIT: Cargando {cache_path}...")
            full_embeddings_np = np.load(cache_path)
            if full_embeddings_np.shape[0] != len(labels_np):
                print(f"   ⚠️ Cache mismatch ({full_embeddings_np.shape[0]} vs {len(labels_np)}). Regenerando...")
                full_embeddings_np = None

        if full_embeddings_np is None:
            print(f"   ⚠️ CACHE MISS: Generando embeddings...")
            embeddings = []
            bs = self.CONFIG["BATCH_SIZE"]
            
            for i in tqdm(range(0, len(images), bs), desc="Encoding"):
                batch = images[i : i+bs]
                
                # --- FIX CRÍTICO: Conversión Robusta ---
                clean_batch = []
                for img in batch:
                    # Si viene de streaming, ya es PIL, pero aseguramos RGB
                    if hasattr(img, 'convert'):
                        img = img.convert("RGB")
                    # Convertimos a Numpy para SigLIP/DINO
                    clean_batch.append(np.array(img))
                
                emb = model_wrapper.get_embeddings(clean_batch)
                embeddings.append(emb)
            
            full_embeddings_np = np.vstack(embeddings)
            np.save(cache_path, full_embeddings_np)
            torch.cuda.empty_cache()
        
        # 4. BARRIDO GAMMA
        print("   ⚡ Moviendo a VRAM...")
        full_embeddings = torch.tensor(full_embeddings_np, device=self.device, dtype=torch.float32)
        full_embeddings = self.normalize_vectors_torch(full_embeddings)
        
        for gamma in tqdm(self.CONFIG["GAMMAS"], desc="Gamma Sweep"):
            transformed_vecs = self.apply_gamma_torch(full_embeddings, gamma)
            sim_matrix = torch.matmul(transformed_vecs, transformed_vecs.T)
            metrics = self.calculate_metrics_torch(sim_matrix, labels_tensor, k=5)
            
            self.results.append({
                "Dataset": dataset_name,
                "Model": model_wrapper.name,
                "Label_Type": label_type,
                "Gamma": gamma,
                "P@1": metrics["P@1"],
                "P@5": metrics["P@5"],
                "MRR": metrics["MRR"]
            })
            del transformed_vecs; del sim_matrix
        
        del full_embeddings; del labels_tensor
        torch.cuda.empty_cache(); gc.collect()
        
    def save_results(self):
        df = pd.DataFrame(self.results)
        df.to_csv(self.output_dir, index=False)
        print(f"\n💾 Resultados guardados en {self.output_dir}")
        return df


# Agrega esto a tu main.py o runner.py

class ZeroShotRunner(ExperimentRunner):
    def get_text_embeddings(self, model_wrapper, class_names):
        """Genera embeddings para las etiquetas de texto (prompts)."""
        # Prompt template estándar de CLIP
        prompts = [f"a photo of a {label}" for label in class_names]
        
        # Tokenización
        if "CLIP" in model_wrapper.name:
            inputs = model_wrapper.processor(text=prompts, return_tensors="pt", padding=True)
        elif "SigLIP" in model_wrapper.name:
            inputs = model_wrapper.processor(text=prompts, return_tensors="pt", padding=True)
        else:
            # ResNet y DINOv2 NO tienen codificador de texto. No pueden hacer esto.
            return None

        inputs = {k: v.to(self.CONFIG["DEVICE"]) for k, v in inputs.items()}
        
        with torch.no_grad():
            if "CLIP" in model_wrapper.name:
                text_features = model_wrapper.model.get_text_features(**inputs)
            elif "SigLIP" in model_wrapper.name:
                text_features = model_wrapper.model.get_text_features(**inputs)
        
        return text_features.cpu().numpy()

    def run_zeroshot(self, dataset_name, model_wrapper):
        # Solo aplicable a modelos con Text Encoder (CLIP, SigLIP)
        if "ResNet" in model_wrapper.name or "DINO" in model_wrapper.name:
            print(f"⏩ SKIPPING: {model_wrapper.name} no soporta texto (Zero-Shot).")
            return

        print(f"\n🗣️ PROCESANDO (TEXT-TO-IMAGE): {dataset_name} con {model_wrapper.name}")
        
        # 1. Cargar Dataset e Imágenes (Target)
        split_cmd = "test" if self.CONFIG["LIMIT_DATA"] is None else f"test[:{self.CONFIG['LIMIT_DATA']}]"
        ds = load_dataset(dataset_name, split=split_cmd)
        
        # Obtener nombres de clases (Texto)
        if "cifar100" in dataset_name:
            class_names = ds.features["fine_label"].names
            true_labels = np.array(ds["fine_label"])
        elif "fashion" in dataset_name:
            class_names = ds.features["label"].names
            true_labels = np.array(ds["label"])
        elif "food101" in dataset_name:
            class_names = ds.features["label"].names
            true_labels = np.array(ds["label"])
        else:
            print("Dataset no soportado para Zero-Shot (necesita nombres de clases).")
            return

        # 2. Cargar Embeddings de IMÁGENES (Target) desde Caché (Ya los calculaste antes!)
        cache_path = self.get_cache_path(dataset_name, model_wrapper.name)
        if not os.path.exists(cache_path):
            print("❌ No hay caché de imágenes. Ejecuta primero el benchmark Image-to-Image.")
            return
            
        print("   💾 Cargando Embeddings de Imágenes (Corpus)...")
        img_embeddings_np = np.load(cache_path)
        
        # Mover a GPU y Normalizar
        img_embeddings = torch.tensor(img_embeddings_np, device=self.device, dtype=torch.float32)
        img_embeddings = self.normalize_vectors_torch(img_embeddings)

        # 3. Generar Embeddings de TEXTO (Queries)
        print("   🔤 Generando Embeddings de Texto (Prompts)...")
        text_embeddings_np = self.get_text_embeddings(model_wrapper, class_names)
        
        # Mover a GPU (No normalizar aún, el sweep lo hará)
        text_embeddings = torch.tensor(text_embeddings_np, device=self.device, dtype=torch.float32)

        # 4. Barrido de Gamma sobre el vector de TEXTO
        # Hacemos matching: Cada imagen vs Todos los Textos (Clasificación)
        # O mejor para retrieval: Cada Texto vs Todas las Imágenes
        
        # Estrategia Zero-Shot Classification Standard:
        # Para cada imagen, calculamos sim con todos los textos y vemos si el Top-1 texto es la clase correcta.
        # PERO, tú quieres probar Sharpening en la QUERY.
        # Si asumimos Text-to-Image Retrieval: Query = Texto ("Gato"), Target = Imágenes.
        
        print("   ↳ Ejecutando Sweep en Texto...")
        
        labels_tensor = torch.tensor(true_labels, device=self.device)

        for gamma in tqdm(self.CONFIG["GAMMAS"], desc="Text Gamma Sweep"):
            # Aplicar Gamma al TEXTO (Query)
            text_queries = self.apply_gamma_torch(text_embeddings, gamma) # [N_classes, Dim]
            
            # Similitud: [N_images, N_classes]
            # Queremos ver para cada imagen, cuál texto tiene mayor score
            # Esto es "Zero-Shot Classification Accuracy"
            
            # Matmul: [N_images, Dim] x [Dim, N_classes] = [N_images, N_classes]
            logits = torch.matmul(img_embeddings, text_queries.T)
            
            # Predicción: Qué clase (texto) tiene el score más alto para esta imagen
            predictions = torch.argmax(logits, dim=1) # [N_images]
            
            # Accuracy
            correct = (predictions == labels_tensor).float().sum()
            accuracy = (correct / len(labels_tensor)).item()
            
            self.results.append({
                "Dataset": dataset_name,
                "Model": model_wrapper.name,
                "Label_Type": "Text-to-Image (Zero-Shot)",
                "Gamma": gamma,
                "P@1": accuracy, # Aquí P@1 es Accuracy
                "P@5": 0.0, # Irrelevante en clasificación pura
                "MRR": 0.0
            })