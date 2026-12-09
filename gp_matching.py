"""Gaussian process matching model, predicts how a buyer would rate a listing from 1 to 5, with an uncertainty."""

import csv
import json

import numpy as np

from schema import Buyer, Listing, buyer_to_features, listing_to_features


def load_split(split, data_folder="data"):
    """Reads the ratings of one split and turns each buyer and listing pair into features.
    Returns a dict with buyer features n by 3, listing features n by 9, ratings, true scores and buyer ids."""
    with open(f"{data_folder}/buyers.json") as f:
        buyers = {}
        for b in json.load(f):
            buyers[b["buyer_id"]] = Buyer(**b)
    with open(f"{data_folder}/listings.json") as f:
        listings = {}
        for l in json.load(f):
            listings[l["listing_id"]] = Listing(**l)

    buyer_rows = []
    listing_rows = []
    ratings = []
    true_scores = []
    buyer_ids = []
    with open(f"{data_folder}/comparisons.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            buyer_rows.append(buyer_to_features(buyers[row["buyer_id"]]))
            listing_rows.append(listing_to_features(listings[row["listing_id"]]))
            ratings.append(float(row["rating"]))
            true_scores.append(float(row["true_score"]))
            buyer_ids.append(row["buyer_id"])
    return {
        "buyers": np.array(buyer_rows),
        "listings": np.array(listing_rows),
        "ratings": np.array(ratings),
        "true_scores": np.array(true_scores),
        "buyer_ids": np.array(buyer_ids),
    }


def sq_dists(a, b):
    """Squared distance between every row of a and every row of b, as an n by m matrix.
    Uses the expanded square of a minus b, so we do not need a double loop."""
    a_squared = (a ** 2).sum(axis=1).reshape(-1, 1)   # n, 1
    b_squared = (b ** 2).sum(axis=1).reshape(1, -1)   # 1, m
    distances = a_squared + b_squared - 2 * a @ b.T
    return np.maximum(distances, 0)   # tiny negative values can appear from rounding


def kernel(buyers_a, listings_a, buyers_b, listings_b, settings):
    """How similar two buyer and listing pairs are, an RBF kernel on buyers times an RBF kernel on listings.
    Two pairs are only similar if both the buyers and the listings are similar."""
    buyer_part = np.exp(-sq_dists(buyers_a, buyers_b) / (2 * settings["buyer_length"] ** 2))
    listing_part = np.exp(-sq_dists(listings_a, listings_b) / (2 * settings["listing_length"] ** 2))
    return settings["signal_variance"] * buyer_part * listing_part


class GaussianProcess:
    """Exact GP regression. Stores the training data and its Cholesky factor after fitting."""

    def __init__(self, buyer_length=0.5, listing_length=1.0, signal_variance=1.0, noise_variance=0.5):
        self.settings = {
            "buyer_length": buyer_length,
            "listing_length": listing_length,
            "signal_variance": signal_variance,   # how far scores can move away from the average rating
            "noise_variance": noise_variance,     # how noisy a single rating is
        }

    def fit(self, buyer_features, listing_features, ratings):
        """Stores the training pairs and solves for the weights the predictions use."""
        self.train_buyers = buyer_features
        self.train_listings = listing_features
        # The GP models how far each rating is from the average rating
        self.average_rating = ratings.mean()
        y = ratings - self.average_rating

        n = len(ratings)
        K = kernel(buyer_features, listing_features, buyer_features, listing_features, self.settings)
        K = K + self.settings["noise_variance"] * np.eye(n)   # n, n

        # Cholesky, then two solves give K inverse times y
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, y))
        self.y = y
        return self

    def predict(self, buyer_features, listing_features, include_noise=False):
        """Returns the predicted rating and its variance for each new buyer and listing pair.
        With include noise the variance is for an actual rating, without it the variance is for
        the underlying score, which the search uses."""
        k_star = kernel(self.train_buyers, self.train_listings,
                        buyer_features, listing_features, self.settings)   # n train, n new
        mean = self.average_rating + k_star.T @ self.alpha

        v = np.linalg.solve(self.L, k_star)   # n train, n new
        # a pair compared with itself gives the signal variance
        variance = self.settings["signal_variance"] - (v ** 2).sum(axis=0)
        variance = np.maximum(variance, 0)
        if include_noise:
            variance = variance + self.settings["noise_variance"]
        return mean, variance

    def log_marg_lik(self):
        """How likely the training ratings are under these settings. Higher is better,
        used to choose the length scales and variances."""
        n = len(self.y)
        data_fit = -0.5 * self.y @ self.alpha
        complexity = -np.log(np.diag(self.L)).sum()
        return data_fit + complexity - 0.5 * n * np.log(2 * np.pi)


def k_means(points, k, rng, iterations=30):
    """Plain k means. Start from k random points, then repeat, assign each point to its nearest center
    and move each center to the average of its points."""
    centers = points[rng.choice(len(points), size=k, replace=False)].copy()
    for _ in range(iterations):
        nearest = sq_dists(points, centers).argmin(axis=1)
        for c in range(k):
            members = points[nearest == c]
            if len(members) > 0:   # an empty cluster keeps its old center
                centers[c] = members.mean(axis=0)
    return centers


class SparseGaussianProcess:
    """GP that summarizes the training data with M inducing points, so only M by M matrices are inverted.
    Fit cost grows like n times M squared instead of n cubed. Same kernel and settings as the exact GP."""

    def __init__(self, buyer_length=0.5, listing_length=1.0, signal_variance=1.0, noise_variance=0.5):
        self.settings = {
            "buyer_length": buyer_length,
            "listing_length": listing_length,
            "signal_variance": signal_variance,
            "noise_variance": noise_variance,
        }

    def fit(self, buyer_features, listing_features, ratings, num_inducing, rng):
        """Picks the inducing points, then solves for the weights using only M by M matrices."""
        s = self.settings
        # pick inducing points with k means. Each part is divided by its length scale first,
        # so k means measures distance the same way the kernel does.
        n_buyer = buyer_features.shape[1]
        scaled = np.hstack([buyer_features / s["buyer_length"], listing_features / s["listing_length"]])
        centers = k_means(scaled, num_inducing, rng)
        self.inducing_buyers = centers[:, :n_buyer] * s["buyer_length"]       # M, 3
        self.inducing_listings = centers[:, n_buyer:] * s["listing_length"]   # M, 9

        self.average_rating = ratings.mean()
        y = ratings - self.average_rating

        K_mm = self.kernel_with_ind(self.inducing_buyers, self.inducing_listings)   # M, M
        K_mm = K_mm + 1e-6 * np.eye(num_inducing)   # tiny jitter so the solve does not fail
        K_mn = self.kernel_with_ind(buyer_features, listing_features).T             # M, n

        # predictions only need A and K mm, both are M by M
        A = K_mm + K_mn @ K_mn.T / s["noise_variance"]
        self.K_mm = K_mm
        self.A = A
        self.weights = np.linalg.solve(A, K_mn @ y) / s["noise_variance"]   # M
        return self

    def kernel_with_ind(self, buyer_features, listing_features):
        """Kernel between some buyer and listing pairs and the inducing points, n by M."""
        return kernel(buyer_features, listing_features,
                      self.inducing_buyers, self.inducing_listings, self.settings)

    def predict(self, buyer_features, listing_features, include_noise=False):
        """Predicted rating and variance for each new pair, like the exact GP."""
        k_star = self.kernel_with_ind(buyer_features, listing_features).T   # M, n new
        mean = self.average_rating + k_star.T @ self.weights

        # variance is the signal variance, minus the part explained by K mm, plus the part from A
        part_removed = (k_star * np.linalg.solve(self.K_mm, k_star)).sum(axis=0)
        part_added = (k_star * np.linalg.solve(self.A, k_star)).sum(axis=0)
        variance = self.settings["signal_variance"] - part_removed + part_added
        variance = np.maximum(variance, 0)
        if include_noise:
            variance = variance + self.settings["noise_variance"]
        return mean, variance

    def save(self, path):
        """Everything needed to predict, without the training data, so the file is small."""
        np.savez(path, inducing_buyers=self.inducing_buyers, inducing_listings=self.inducing_listings,
                 K_mm=self.K_mm, A=self.A, weights=self.weights, average_rating=self.average_rating,
                 settings=json.dumps(self.settings))


def load_sparse_gp(path):
    """Loads a sparse GP saved by its save method."""
    saved = np.load(path)
    gp = SparseGaussianProcess(**json.loads(str(saved["settings"])))
    gp.inducing_buyers = saved["inducing_buyers"]
    gp.inducing_listings = saved["inducing_listings"]
    gp.K_mm = saved["K_mm"]
    gp.A = saved["A"]
    gp.weights = saved["weights"]
    gp.average_rating = float(saved["average_rating"])
    return gp

