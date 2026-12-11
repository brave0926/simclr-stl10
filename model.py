import torch.nn as nn
from torchvision.models import resnet18


class SimCLR(nn.Module):
    """Encoder f (ResNet-18 without its classifier) + projection head g (MLP)."""

    def __init__(self, proj_dim=128):
        super().__init__()
        self.encoder = resnet18(weights=None)     # random init, no pretrained weights
        self.encoder.fc = nn.Identity()           # output h: 512 numbers per image
        self.projector = nn.Sequential(           # g: 512 -> 512 -> 128 (paper: MLP with one hidden layer)
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, proj_dim),
        )

    def forward(self, x):
        h = self.encoder(x)        # representation we keep after pre-training
        z = self.projector(h)      # used only for the contrastive loss
        return h, z
