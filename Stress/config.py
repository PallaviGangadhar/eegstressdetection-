from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT = ROOT / "checkpoints" / "your_model.pth"

# These are examples. Set them to the exact training configuration.
CLASS_NAMES = ["Non-Stressed", "Stressed"]
STRESS_CLASS_INDEX = 1
DEVICE_PREFERENCE = "auto"  # auto, mps, cpu, cuda

OUTPUT_DIR.mkdir(exist_ok=True)
