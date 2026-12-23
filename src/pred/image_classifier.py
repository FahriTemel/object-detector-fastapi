from PIL import Image, UnidentifiedImageError

from src.pred.models.torch_pred import torch_predict


def torch_run_classifier(file):
    try:
        img = Image.open(file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None
    return torch_predict(img)
