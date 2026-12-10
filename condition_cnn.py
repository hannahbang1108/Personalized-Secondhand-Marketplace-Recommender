"""The condition CNN, a photo quality check, and a predictor that turns listing photos into a condition score."""

import io
import urllib.request

import numpy as np
import torch
import torch.nn as nn

from prepare_cnn_data import load_image, fit_in_square
from schema import CONDITIONS


CNN_CATEGORIES = ["furniture"]

# Rules for the photo quality check, applied to the original photo before resizing
QUALITY = {
    "min_size": 200,         # shortest side in pixels
    "min_sharpness": 50,     # variance of the Laplacian, lower means blurrier
    "min_brightness": 30,    # average gray value, 0 to 255
    "max_brightness": 245,
}


class ConditionCNN(nn.Module):
    """Four conv blocks that halve the image each time, then one linear layer for the 3 conditions.
    width is the number of filters in the first block, each next block has twice as many."""

    def __init__(self, dropout=0.3, width=16):
        super().__init__()
        self.block1 = self.conv_block(3, width)
        self.block2 = self.conv_block(width, width * 2)
        self.block3 = self.conv_block(width * 2, width * 4)
        self.block4 = self.conv_block(width * 4, width * 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(width * 8, len(CONDITIONS))

    def conv_block(self, in_channels, out_channels):
        """Conv, batch norm, ReLU, then max pool to halve the image."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        # x is batch, 3, 128, 128
        # shapes below are for width 16
        x = self.block1(x)   # batch, 16, 64, 64
        x = self.block2(x)   # batch, 32, 32, 32
        x = self.block3(x)   # batch, 64, 16, 16
        x = self.block4(x)   # batch, 128, 8, 8
        x = self.pool(x)     # batch, 128, 1, 1
        x = x.flatten(1)     # batch, 128
        x = self.dropout(x)
        return self.output(x)  # batch, 3, one score per condition


def photo_to_tensor(photo):
    """Turns a 128 by 128 RGB photo into a 3, 128, 128 tensor with values from minus 1 to 1."""
    pixels = np.array(photo, dtype=np.float32) / 255.0
    pixels = (pixels - 0.5) / 0.5
    return torch.tensor(pixels).permute(2, 0, 1)


def sharpness(photo):
    """Variance of the Laplacian, sharp photos have strong edges so the value is high."""
    gray = photo.convert("L")
    gray.thumbnail((512, 512))
    a = np.array(gray, dtype=np.float32)
    laplacian = a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1] - 4 * a[1:-1, 1:-1]
    return laplacian.var()


def check_photo_qual(photo, rules=QUALITY):
    """Returns True and ok for a usable photo, or False and the reason for one the CNN should skip."""
    width, height = photo.size
    if min(width, height) < rules["min_size"]:
        return False, "too small"

    if sharpness(photo) < rules["min_sharpness"]:
        return False, "too blurry"

    brightness = np.array(photo.convert("L")).mean()
    if brightness < rules["min_brightness"]:
        return False, "too dark"
    if brightness > rules["max_brightness"]:
        return False, "too bright"

    return True, "ok"


def mix_with_seller(cnn_probabilities, stated):
    """Mixes the CNN probabilities with the sellers condition, the surer the CNN is the more it counts.
    Confidence is 0 when the CNN gives every condition the same chance and 1 when it is certain."""
    n = len(CONDITIONS)
    cnn_probabilities = np.array(cnn_probabilities, dtype=float)
    confidence = (cnn_probabilities.max() - 1 / n) / (1 - 1 / n)
    seller = np.zeros(n)
    seller[CONDITIONS.index(stated)] = 1.0
    probabilities = confidence * cnn_probabilities + (1 - confidence) * seller
    return {
        # fair counts 0, good 0.5, like new 1
        "condition_score": float(0.5 * probabilities[1] + 1.0 * probabilities[2]),
        "source": "cnn",
        "probabilities": [float(p) for p in probabilities],
        "cnn_probabilities": [float(p) for p in cnn_probabilities],
        "confidence": float(confidence),
    }


def open_photo(url_or_path):
    """Listing photos can be web links or files on disk."""
    if url_or_path.startswith("http"):
        with urllib.request.urlopen(url_or_path, timeout=10) as response:
            return load_image(io.BytesIO(response.read()))
    return load_image(url_or_path)


class ConditionPredictor:
    """Loads the trained CNN once, then predicts the condition of listings from their photos."""

    def __init__(self, weights_path="models/condition_cnn_listings_clean.pt"):
        saved = torch.load(weights_path, map_location="cpu")
        # older weight files have no width saved, they used 16
        width = saved["config"].get("width", 16)
        self.model = ConditionCNN(width=width)
        self.model.load_state_dict(saved["model_state"])
        self.model.eval()
        self.temperature = saved["temperature"]
        self.threshold = saved["threshold"]
        self.size = saved["size"]

    def photo_probs(self, photo):
        """Probabilities of fair, good and like new for one photo."""
        photo = fit_in_square(photo, self.size)
        x = photo_to_tensor(photo).unsqueeze(0)  # 1, 3, 128, 128
        with torch.no_grad():
            scores = self.model(x)
        probabilities = torch.softmax(scores / self.temperature, dim=1)
        return probabilities[0].numpy()

    def predict_listing(self, listing):
        """Returns the condition score from 0 to 1, same scale as schema.py, and where it came from.
        Uses the sellers stated condition when there is no usable photo, otherwise mixes the two."""
        stated_score = CONDITIONS.index(listing.condition) / (len(CONDITIONS) - 1)
        fallback = {"condition_score": stated_score, "source": "stated", "probabilities": None}

        if listing.category not in CNN_CATEGORIES:
            return fallback

        # Average the probabilities over every photo that passes the quality check
        all_probabilities = []
        for url in listing.image_urls:
            try:
                photo = open_photo(url)
            except Exception:
                continue
            good_enough, reason = check_photo_qual(photo)
            if good_enough:
                all_probabilities.append(self.photo_probs(photo))

        if len(all_probabilities) == 0:
            return fallback

        average = np.mean(all_probabilities, axis=0)
        return mix_with_seller(average, listing.condition)

