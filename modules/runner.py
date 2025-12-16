import torch
import torch.nn as nn
from datasets import load_dataset, IterableDataset
import numpy as np
import pandas as pd
from tqdm import tqdm
import gc
import os

class ExperimentRunner:
    def __init__(self, config, output_dir='raw_results.csv'):
        self.CONFIG = config
        self.results = []
        self.device = self.CONFIG["DEVICE"]
        self.output_dir = output_dir

    def normalize_vectors_torch(self, tensor):
        norms = torch.norm(tensor, p=2, dim=1, keepdim=True)
        norms[norms == 0] = 1e-10
        return tensor / norms

    def apply_gamma_torch(self, tensor, gamma):
        if gamma == 1.0: return tensor
        transformed = torch.sign(tensor) * torch.pow(torch.abs(tensor), gamma)
        return self.normalize_vectors_torch(transformed)

    def calculate_metrics_torch(self, sim_matrix, true_labels_tensor, k=5):
        n = sim_matrix.shape[0]
        top_scores, top_indices = torch.topk(sim_matrix, k=k+1, dim=1)
        
        # Filter self-match
        top_k_indices = top_indices[:, 1:] 
        
        query_labels = true_labels_tensor.unsqueeze(1) 
        retrieved_labels = true_labels_tensor[top_k_indices] 
        
        hits = (retrieved_labels == query_labels)
        
        p_at_1 = hits[:, 0].float().mean().item()
        p_at_k = hits.any(dim=1).float().mean().item()
        
        has_hit = hits.any(dim=1)
        mrr = 0.0
        if has_hit.sum() > 0:
            first_hit_idx = hits.float().argmax(dim=1) + 1
            mrr_scores = torch.zeros(n, device=self.device)
            mrr_scores[has_hit] = 1.0 / first_hit_idx[has_hit].float()
            mrr = mrr_scores.mean().item()

        return {"P@1": p_at_1, f"P@{k}": p_at_k, "MRR": mrr}

    def get_cache_path(self, dataset_name, model_name):
        
        safe_ds_name = dataset_name.replace("/", "-") # E.g. beans
        safe_model_name = model_name.replace("/", "-") # e.g CLIP-VIT/B-32

        filename = f"{safe_ds_name}_{safe_model_name}.npy"
        return os.path.join(self.CONFIG["EMBEDDING_DIR"], filename)

    def _generate_embeddings_streaming(self, dataset, model_wrapper, image_col, limit=None):
        """
        True Streaming Generation:
        Accumulates batch -> Processes -> Clears Memory -> Repeats.
        """
        embeddings = []
        labels_list = []
        
        batch_images = []
        batch_labels = []
        batch_size = self.CONFIG["BATCH_SIZE"]
        
        count = 0
        pbar = tqdm(total=limit, desc="🌊 Streaming Encoding")
        
        # Iterate over the stream (or standard dataset)
        for item in dataset:
            # 1. Accumulate
            batch_images.append(item[image_col])
            
            # Handle labels: normalize key
            lbl = item.get("label") if "label" in item else item.get("fine_label", item.get("labels"))
            batch_labels.append(lbl)
            
            count += 1
            
            # 2. Process Batch
            if len(batch_images) >= batch_size:
                # Sanitization pipeline
                clean_batch = []
                for img in batch_images:
                    if hasattr(img, 'convert'): img = img.convert("RGB")
                    clean_batch.append(np.array(img))
                
                # Inference
                emb = model_wrapper.get_embeddings(clean_batch)
                embeddings.append(emb)
                labels_list.extend(batch_labels)
                
                # 3. Clear Memory Immediately
                batch_images = []
                batch_labels = []
                
                pbar.update(batch_size)
            
            # Limit check
            if limit and count >= limit:
                break
                
        # Process remaining items
        if batch_images:
            clean_batch = []
            for img in batch_images:
                if hasattr(img, 'convert'): img = img.convert("RGB")
                clean_batch.append(np.array(img))
            
            emb = model_wrapper.get_embeddings(clean_batch)
            embeddings.append(emb)
            labels_list.extend(batch_labels)
            pbar.update(len(batch_images))
            
        pbar.close()
        
        # Stack all
        if not embeddings: return None, None
        
        full_embeddings = np.vstack(embeddings).astype(np.float32) # Full Precision
        full_labels = np.array(labels_list)
        
        return full_embeddings, full_labels

    def run_dataset(self, dataset_name, model_wrapper):
        print(f"\n🚀 PROCESSING (GPU MODE): {dataset_name} with {model_wrapper.name}")
        
        # --- 1. DATA LOADING STRATEGY ---
        ds = None
        is_streaming = False
        image_col = "image" # default
        
        if "imagenet-1k" in dataset_name:
            print("   🌊 Using HuggingFace Streaming for ImageNet...")
            try:
                # Load as IterableDataset
                ds = load_dataset(dataset_name, split="validation", streaming=True)
                is_streaming = True
                image_col = "image"
            except Exception as e:
                print(f"   ❌ Error streaming ImageNet: {e}")
                return
        else:
            # Standard Datasets
            splits = ["test", "validation"]
            if self.CONFIG["LIMIT_DATA"]:
                splits = [f"{s}[:{self.CONFIG['LIMIT_DATA']}]" for s in splits]
            
            for split in splits:
                try:
                    ds = load_dataset(dataset_name, split=split)
                    break
                except: continue
            
            # Detect Columns for standard datasets
            if ds:
                if "cifar100" in dataset_name: image_col = "img"
                elif "beans" in dataset_name: image_col = "image"
                else: image_col = "image" if "image" in ds.column_names else "img"

        if ds is None:
            print(f"   ❌ Failed to load {dataset_name}")
            return

        # --- 2. EMBEDDING MANAGEMENT ---
        cache_path = self.get_cache_path(dataset_name, model_wrapper.name)
        labels_cache_path = cache_path.replace(".npy", "_labels.npy") # Save labels too for streaming!
        
        full_embeddings_np = None
        labels_np = None
        
        # Try Load
        if os.path.exists(cache_path) and os.path.exists(labels_cache_path):
            print(f"   💾 CACHE HIT: Loading {cache_path}...")
            full_embeddings_np = np.load(cache_path)
            labels_np = np.load(labels_cache_path)
            
            # Integrity check against config limit
            limit = self.CONFIG["LIMIT_DATA"]
            if limit and len(full_embeddings_np) != limit:
                # Only warn for streaming, standard datasets usually have fixed sizes < limit
                if is_streaming:
                    print(f"   ⚠️ Limit mismatch (Cached {len(full_embeddings_np)} vs Req {limit}). Regenerating...")
                    full_embeddings_np = None

        if full_embeddings_np is None:
            print(f"   ⚠️ CACHE MISS: Generating embeddings...")
            
            # Use the streaming generator for both streaming and standard datasets
            limit = self.CONFIG["LIMIT_DATA"] if is_streaming else None
            
            full_embeddings_np, labels_np = self._generate_embeddings_streaming(
                ds, model_wrapper, image_col, limit=limit
            )
            
            if full_embeddings_np is not None:
                np.save(cache_path, full_embeddings_np)
                np.save(labels_cache_path, labels_np)
                torch.cuda.empty_cache()
            else:
                return

        # --- 3. GAMMA SWEEP ---
        print("   ⚡ Moving to VRAM...")
        labels_tensor = torch.tensor(labels_np, device=self.device)
        full_embeddings = torch.tensor(full_embeddings_np, device=self.device, dtype=torch.float32)
        full_embeddings = self.normalize_vectors_torch(full_embeddings)
        
        for gamma in tqdm(self.CONFIG["GAMMAS"], desc="Gamma Sweep"):
            transformed_vecs = self.apply_gamma_torch(full_embeddings, gamma)
            sim_matrix = torch.matmul(transformed_vecs, transformed_vecs.T)
            metrics = self.calculate_metrics_torch(sim_matrix, labels_tensor, k=5)
            
            self.results.append({
                "Dataset": dataset_name,
                "Model": model_wrapper.name,
                "Label_Type": "Category",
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
        print(f"\n💾 Results saved to {self.output_dir}")
        return df

