"""Quick checks that the NN code works, not needed to run the pipeline."""

import json
import time

import numpy as np
import torch

from gp_matching import load_split
from nn_matching import GaussianRatingNet, NNEnsemble

NN_PATH = "models/nn_ensemble.pt"


def test_nn_quick_check():
    """One network trained on 1,000 ratings for 30 epochs should beat guessing the average rating."""
    torch.manual_seed(0)
    train = load_split("train")
    val = load_split("val")
    train_ratings = train["ratings"][:1000]
    val_ratings = val["ratings"]
    print(f"train ratings: {len(train_ratings)}, val ratings: {len(val_ratings)}")
    print(f"features per pair: {train['buyers'].shape[1]} buyer + {train['listings'].shape[1]} listing")

    # listing features then buyer features, standardized with the training numbers, like train_nn.py
    x = np.hstack([train["listings"], train["buyers"]])[:1000]
    x_val = np.hstack([val["listings"], val["buyers"]])
    x_mean, x_std = x.mean(axis=0), x.std(axis=0) + 1e-8
    y_mean, y_std = train_ratings.mean(), train_ratings.std()
    x_train = torch.tensor((x - x_mean) / x_std, dtype=torch.float32)
    y_train = torch.tensor((train_ratings - y_mean) / y_std, dtype=torch.float32)

    start = time.time()
    network = GaussianRatingNet()
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    loss_fn = torch.nn.GaussianNLLLoss()
    for epoch in range(30):
        for first in range(0, len(y_train), 64):
            optimizer.zero_grad()
            mean, variance = network(x_train[first:first + 64])
            loss_fn(mean, y_train[first:first + 64], variance).backward()
            optimizer.step()
    network.eval()
    with torch.no_grad():
        mean, variance = network(torch.tensor((x_val - x_mean) / x_std, dtype=torch.float32))
    mean = mean.numpy() * y_std + y_mean
    variance = variance.numpy() * y_std ** 2
    print(f"train + predict on 1,000 ratings: {time.time() - start:.1f}s")

    guess_rmse = np.sqrt(((train_ratings.mean() - val_ratings) ** 2).mean())
    nn_rmse = np.sqrt(((mean - val_ratings) ** 2).mean())
    print(f"val RMSE, always guessing the average rating: {guess_rmse:.3f}")
    print(f"val RMSE, NN: {nn_rmse:.3f}")
    print(f"correlation of NN predictions with true scores: {np.corrcoef(mean, val['true_scores'])[0, 1]:.3f}")
    print(f"predicted variance: min {variance.min():.3f}, max {variance.max():.3f}")
    assert nn_rmse < guess_rmse


def test_ensemble_matches_formula():
    """The ensemble's rating should be the average of its five networks' ratings, and its variance
    the average of their variances plus the variance of their ratings (how much they disagree)."""
    ensemble = NNEnsemble(NN_PATH)
    val = load_split("val")
    b, l = val["buyers"][:200], val["listings"][:200]
    mean, variance = ensemble.predict(b, l)

    # the same thing worked out by hand, one network at a time
    x = torch.tensor((np.hstack([l, b]).astype(np.float32) - ensemble.x_mean) / ensemble.x_std,
                     dtype=torch.float32)
    means, variances = [], []
    with torch.no_grad():
        for network in ensemble.networks:
            m, v = network(x)
            means.append(m.numpy() * ensemble.y_std + ensemble.y_mean)
            variances.append(v.numpy() * ensemble.y_std ** 2)
    means, variances = np.array(means), np.array(variances)
    by_hand_mean = means.mean(axis=0)
    by_hand_variance = variances.mean(axis=0) + means.var(axis=0)

    assert np.allclose(mean, by_hand_mean, atol=1e-4)
    assert np.allclose(variance, by_hand_variance, atol=1e-4)
    print(f"{len(ensemble.networks)} networks, they disagree by "
          f"{np.sqrt(means.var(axis=0)).mean():.3f} stars on average")
    print("ensemble matches the formula")


def test_saved_ensemble_matches_results():
    """The saved networks should give the same test numbers that train_nn.py wrote to results/nn/results.json."""
    with open("results/nn/results.json") as f:
        reported = json.load(f)["results"]["test"]
    test = load_split("test")
    mean, variance = NNEnsemble(NN_PATH).predict(test["buyers"], test["listings"])

    errors = mean - test["ratings"]
    rmse = np.sqrt((errors ** 2).mean())
    inside_90 = (np.abs(errors) <= 1.645 * np.sqrt(variance)).mean()
    print(f"test RMSE {rmse:.3f} (reported {reported['rmse']:.3f}), "
          f"inside 90% interval {inside_90:.2f} (reported {reported['inside_90_interval']:.2f})")
    assert abs(rmse - reported["rmse"]) < 0.001
    assert abs(inside_90 - reported["inside_90_interval"]) < 0.01


def main():
    tests = [test_nn_quick_check, test_ensemble_matches_formula, test_saved_ensemble_matches_results]
    for test in tests:
        print(f"\n--- {test.__name__}")
        test()
    print(f"\nAll {len(tests)} NN checks passed")


if __name__ == "__main__":
    main()