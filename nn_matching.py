"""Neural network matching model (the deep ensemble trained by train_nn.py), with the same
inputs and outputs as the GP: a predicted rating on the 1 to 5 scale and its variance."""

import numpy as np
import torch
from torch import nn


class GaussianRatingNet(nn.Module):
    """One network of the ensemble: two outputs, the predicted rating and its variance,
    both in standardized units."""
    def __init__(self, n_inputs=12, hidden=32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        out = self.layers(x)
        mean = out[:, 0]
        variance = nn.functional.softplus(out[:, 1]) + 1e-6   # always positive
        return mean, variance


class NNEnsemble:
    """The five saved networks, used together the same way as the GP."""

    def __init__(self, path):
        # our own file, which also stores numpy arrays, so the full load is needed
        saved = torch.load(path, weights_only=False)
        self.networks = []
        for weights in saved["networks"]:
            network = GaussianRatingNet()
            network.load_state_dict(weights)
            network.eval()
            self.networks.append(network)
        self.x_mean = saved["x_mean"]
        self.x_std = saved["x_std"]
        self.y_mean = saved["y_mean"]
        self.y_std = saved["y_std"]

    def predict(self, buyer_features, listing_features, include_noise=True):
        """Predicted rating and variance for each buyer and listing pair, like the GP's predict.
        The variance always includes rating noise, because the networks learned it from the
        ratings, so include_noise is only accepted to match the GP. The search uses only the rating."""
        # listing features first, then buyer features, the same order as in training
        x = np.hstack([listing_features, buyer_features]).astype(np.float32)   # n, 12
        x = torch.tensor((x - self.x_mean) / self.x_std, dtype=torch.float32)
        with torch.no_grad():
            outputs = [network(x) for network in self.networks]
        means = torch.stack([mean for mean, _ in outputs]).numpy()                  # 5, n
        variances = torch.stack([variance for _, variance in outputs]).numpy()      # 5, n
        mean = means.mean(axis=0) * self.y_std + self.y_mean
        # noise each network learned, plus how much the networks disagree
        variance = (variances.mean(axis=0) + means.var(axis=0)) * self.y_std ** 2
        return mean, variance