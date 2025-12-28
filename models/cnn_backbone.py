import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from attention.se_block import SEBlock
from attention.cbam import CBAM
from config import Config

class CNNBackbone(nn.Module):
    def __init__(self, num_classes=Config.NUM_CLASSES, use_se=True, use_cbam=True):
        super(CNNBackbone, self).__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # remove avgpool & fc

        self.use_se = use_se
        self.use_cbam = use_cbam

        if use_se:
            self.se = SEBlock(512)
        if use_cbam:
            self.cbam = CBAM(512)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # flatten later
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.backbone(x)  # output shape: (B, 512, H, W)
        if self.use_se:
            x = self.se(x)
        if self.use_cbam:
            x = self.cbam(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # الآن shape: (B, 512)
        x = self.classifier(x)
        return x
