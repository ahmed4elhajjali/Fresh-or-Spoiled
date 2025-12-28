import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# models/vit_modified.py
import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer
from config import Config

class ModifiedViT(nn.Module):
    def __init__(self, num_classes=Config.NUM_CLASSES):
        super(ModifiedViT, self).__init__()
        self.vit = VisionTransformer(
            img_size=Config.IMAGE_SIZE,
            patch_size=16,
            embed_dim=768,
            depth=12,
            num_heads=12,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.vit(x)
    
