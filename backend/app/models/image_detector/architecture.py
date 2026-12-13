"""ResNet50 + CBAM + SRM image deepfake detector.

Ported verbatim (layer names, shapes and order) from ``deepfake_resnet50.ipynb`` cells 3-5 so the
original ``best_model.pth`` state_dict loads with ``strict=True``. Do not rename attributes:
the state_dict keys (``backbone.*``, ``cbam.*``, ``srm_branch.*``, ``head.*``) depend on them.

Note: the class docstring in the notebook mentions BatchNorm in the fusion head, but the code
that produced the checkpoint uses LayerNorm. The code is what is reproduced here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

                                              
IMG_SIZE = 224
SRM_OUT_FEAT = 256
DROPOUT1 = 0.4
DROPOUT2 = 0.3


                                                                               
                              
                                                                               
class SRMConv(nn.Module):
    """Fixed Steganalysis Rich Model (SRM) high-pass filters, registered as a buffer (never trained).

    Input (B, 3, H, W) ImageNet-normalised RGB -> output (B, 3, H, W) noise residual maps.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("weight", self._build_kernels())                

    @staticmethod
    def _build_kernels() -> torch.Tensor:
        k1 = torch.tensor([
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ], dtype=torch.float32) / 4.0
        k2 = torch.tensor([
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ], dtype=torch.float32) / 12.0
        k3 = torch.tensor([
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, -1, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ], dtype=torch.float32)
        kernels = torch.stack([k1, k2, k3], dim=0)             
        return kernels.unsqueeze(1)                               

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]                
        return F.conv2d(gray, self.weight, padding=2)                                  


class SRMBranch(nn.Module):
    """Lightweight CNN over SRM residuals -> (B, out_features)."""

    def __init__(self, out_features: int = 256):
        super().__init__()
        self.srm = SRMConv()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, out_features),
            nn.GELU(),
            nn.Dropout(0.3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noise = self.srm(x)
        return self.fc(self.cnn(noise))


                                                                               
                        
                                                                               
class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_w = self.mlp(self.gap(x))
        max_w = self.mlp(self.gmp(x))
        scale = self.sigmoid(avg_w + max_w).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map, _ = x.max(dim=1, keepdim=True)
        scale = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * scale


class CBAM(nn.Module):
    """Channel attention -> spatial attention (sequential)."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


                                                                               
                              
                                                                               
class DeepfakeDetector(nn.Module):
    """
    RGB stream  : ResNet50 (avgpool+fc removed) -> (B,2048,7,7) -> CBAM -> GAP -> (B,2048)
    Noise stream: SRM filters -> small CNN -> (B,256)
    Fusion      : cat (B,2304) -> LayerNorm -> Dropout -> Linear(512) -> GELU
                  -> LayerNorm -> Dropout -> Linear(1) -> logit (B,)
    """

    RGB_FEAT_DIM = 2048

    def __init__(self, pretrained: bool = False, srm_out: int = SRM_OUT_FEAT,
                 dropout1: float = DROPOUT1, dropout2: float = DROPOUT2):
        super().__init__()
                                                                                              
                                                                                    
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.cbam = CBAM(channels=self.RGB_FEAT_DIM, reduction=16)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.srm_branch = SRMBranch(out_features=srm_out)
        fused_dim = self.RGB_FEAT_DIM + srm_out        
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(p=dropout1),
            nn.Linear(fused_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(p=dropout2),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.backbone(x)                                       
        feat_map = self.cbam(feat_map)                                    
        rgb_feat = self.flat(self.gap(feat_map))                    
        srm_feat = self.srm_branch(x)                              
        fused = torch.cat([rgb_feat, srm_feat], dim=1)              
        return self.head(fused).squeeze(1)                     


def build_inference_model() -> DeepfakeDetector:
    """Exactly the constructor call used by the notebook's independent testing cells."""
    return DeepfakeDetector(pretrained=False, srm_out=SRM_OUT_FEAT, dropout1=DROPOUT1, dropout2=DROPOUT2)
