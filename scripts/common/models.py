"""Model registry used by the export script.

Add your own architecture here (or pass a TorchScript file to --checkpoint).
`tiny_cnn` is a small demo classifier so the full pipeline can be exercised
without downloading weights; its accuracy is meaningless.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(x), 1))


def _torchvision(name: str) -> Callable[[int], nn.Module]:
    def build(num_classes: int) -> nn.Module:
        import torchvision  # optional dependency

        return getattr(torchvision.models, name)(weights=None, num_classes=num_classes)

    return build


REGISTRY: dict[str, Callable[[int], nn.Module]] = {
    "tiny_cnn": lambda n: TinyCNN(n),
    "resnet18": _torchvision("resnet18"),
    "mobilenet_v3_small": _torchvision("mobilenet_v3_small"),
}


def build_model(name: str, num_classes: int, checkpoint: str | None) -> nn.Module:
    """Build a model in eval mode.

    checkpoint may be:
      * None                 -> random init (demo/pipeline testing only)
      * TorchScript archive  -> loaded with torch.jit.load (architecture ignored)
      * state_dict (.pt/.pth) -> loaded into REGISTRY[name]
    """
    if checkpoint is not None:
        try:
            model = torch.jit.load(checkpoint, map_location="cpu")
            return model.eval()
        except (RuntimeError, ValueError):
            pass  # not TorchScript; treat as a state_dict
    if name not in REGISTRY:
        raise KeyError(f"unknown model '{name}'. Known: {sorted(REGISTRY)}")
    model = REGISTRY[name](num_classes)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
    return model.eval()
