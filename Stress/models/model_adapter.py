"""
Connect this adapter to the REAL WS-KAN-EEGNet implementation and checkpoint.

Do not replace the trained architecture with a guessed CNN/LSTM/KAN model.
The functions below are deliberately placeholders until your source file and
checkpoint are inspected.
"""
from pathlib import Path
import torch
from torch import nn

from models.wskan_eegnet import WSKANEEGNet

# Constructor arguments used during training (see wskan_eegnet_pipeline.py).
CHANNELS = ["AF3", "T7", "Pz", "T8", "AF4"]
SAMPLES = 512


class NormalizedModel(nn.Module):
    """Wraps the network with the training normalization from the checkpoint."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build_model(channels=len(CHANNELS), samples=SAMPLES):
    """
    Instantiate the exact WS-KAN-EEGNet class with the training constructor.
    """
    return WSKANEEGNet(channels, samples)

def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )

    # Match the payload written by wskan_eegnet_pipeline.py.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    channels = checkpoint.get("channels", CHANNELS)
    samples = int(checkpoint.get("samples", SAMPLES))

    model = build_model(len(channels), samples)
    model.load_state_dict(state, strict=True)

    if "normalization_mean" in checkpoint and "normalization_std" in checkpoint:
        model = NormalizedModel(
            model,
            checkpoint["normalization_mean"],
            checkpoint["normalization_std"],
        )

    model.to(device)
    model.eval()
    return model

def train_model(model, X_train, y_train, X_val=None, y_val=None, device="cpu"):
    """
    Implement using the EXACT training loss, optimizer, scheduler, epochs,
    batch size, and normalization choices from your original research code.
    Return a trained model.

    This is intentionally not guessed: evaluation must reproduce the actual
    proposed training method.
    """
    raise NotImplementedError(
        "Copy the verified training loop from your original pipeline here."
    )
