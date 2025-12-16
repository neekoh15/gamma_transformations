
import torch
import torch.nn as nn
from transformers import CLIPProcessor, CLIPModel
from torchvision import models
import numpy as np
from PIL import Image

# --- CLASES DE MODELOS (WRAPPERS) ---

class CLIPWrapper:
    def __init__(self, config):
        print("⚙️ [Model] Cargando CLIP (ViT-B/32)...")
        self.CONFIG = config
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.CONFIG["DEVICE"])
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)
        self.model.eval()
        self.name = "CLIP-ViT-B/32"

    def get_embeddings(self, images):
        inputs = self.processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.CONFIG["DEVICE"]) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
        return outputs.cpu().numpy()

class ResNetWrapper:
    def __init__(self, config):
        print("⚙️ [Model] Cargando ResNet-50 (ImageNet V2)...")
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        self.CONFIG = config
        self.model = models.resnet50(weights=weights).to(self.CONFIG["DEVICE"])
        self.model.fc = nn.Identity() 
        self.model.eval()
        self.preprocess = weights.transforms()
        self.name = "ResNet-50"

    def get_embeddings(self, images):
        processed_imgs = []
        for img in images:
            # --- FIX: Manejo Híbrido Numpy/PIL ---
            # Si viene como Numpy (del runner fix), lo pasamos a PIL para torchvision
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)
    
            # Si es PIL, aseguramos RGB
            if hasattr(img, 'convert'):
                img = img.convert("RGB")
                
            processed_imgs.append(self.preprocess(img))
        
        # Stack y mover a GPU
        batch_tensors = torch.stack(processed_imgs).to(self.CONFIG["DEVICE"])
        
        with torch.no_grad():
            outputs = self.model(batch_tensors)
        return outputs.cpu().numpy()
    
class SigLIPWrapper:
    def __init__(self, config):
        print("⚙️ [Model] Cargando SigLIP (Google SOTA)...")
        # SigLIP requiere sus propias clases, no las de CLIP
        from transformers import AutoProcessor, AutoModel
        model_id = "google/siglip-base-patch16-224"

        self.CONFIG = config
        self.model = AutoModel.from_pretrained(model_id).to(self.CONFIG["DEVICE"])
        self.processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
        self.model.eval()
        self.name = "SigLIP-Base"

    def get_embeddings(self, images):
        processed_imgs = []
        for img in images:
            # --- FIX: Manejo Híbrido Numpy/PIL ---
            # Si viene como Numpy (del runner fix), lo pasamos a PIL para torchvision
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)
    
            # Si es PIL, aseguramos RGB
            if hasattr(img, 'convert'):
                img = img.convert("RGB")
            processed_imgs.append(img)

        inputs = self.processor(images=processed_imgs, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.CONFIG["DEVICE"]) for k, v in inputs.items()}
        with torch.no_grad():
            # SigLIP devuelve pooler_output o last_hidden_state
            # El modelo AutoModel estándar de HF para SigLIP suele tener pooler_output
            outputs = self.model.get_image_features(**inputs) 
        return outputs.cpu().numpy()

class DINOv2Wrapper:
    def __init__(self, config):
        print("⚙️ [Model] Cargando DINOv2 (Meta Self-Supervised)...")
        from transformers import AutoImageProcessor, AutoModel
        model_id = "facebook/dinov2-base"
        self.CONFIG = config
        self.model = AutoModel.from_pretrained(model_id).to(self.CONFIG["DEVICE"])
        self.processor = AutoImageProcessor.from_pretrained(model_id, use_fast=True)
        self.model.eval()
        self.name = "DINOv2-Base"

    def get_embeddings(self, images):
        processed_imgs = []
        for img in images:
            # --- FIX: Manejo Híbrido Numpy/PIL ---
            # Si viene como Numpy (del runner fix), lo pasamos a PIL para torchvision
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)
    
            # Si es PIL, aseguramos RGB
            if hasattr(img, 'convert'):
                img = img.convert("RGB")
            processed_imgs.append(img)

        inputs = self.processor(images=processed_imgs, return_tensors="pt")
        inputs = {k: v.to(self.CONFIG["DEVICE"]) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
            # DINOv2 no tiene 'get_image_features'. 
            # El embedding es el CLS token (primer token del last_hidden_state)
            # [Batch, Seq, Dim] -> [Batch, 0, Dim]
            last_hidden_states = outputs.last_hidden_state
            embeddings = last_hidden_states[:, 0, :]
        return embeddings.cpu().numpy()