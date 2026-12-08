"""Quick checks that the GP code works, not needed to run the pipeline."""

import time

import numpy as np

from gp_matching import GaussianProcess, SparseGaussianProcess, kernel, load_split


def test_gp_quick_check():
    """GP on 1,000 ratings with untuned settings should beat guessing the average rating."""
    train = load_split("train")
    val = load_split("val")
    train_ratings = train["ratings"]
    val_ratings = val["ratings"]
    print(f"train ratings: {len(train_ratings)}, val ratings: {len(val_ratings)}")
    print(f"features per pair: {train['buyers'].shape[1]} buyer + {train['listings'].shape[1]} listing")

    start = time.time()
    gp = GaussianProcess().fit(train["buyers"][:1000], train["listings"][:1000], train_ratings[:1000])
    mean, variance = gp.predict(val["buyers"], val["listings"])
    print(f"fit + predict on 1,000 ratings: {time.time() - start:.1f}s")

    guess_rmse = np.sqrt(((train_ratings[:1000].mean() - val_ratings) ** 2).mean())
    gp_rmse = np.sqrt(((mean - val_ratings) ** 2).mean())
    print(f"val RMSE, always guessing the average rating: {guess_rmse:.3f}")
    print(f"val RMSE, GP: {gp_rmse:.3f}")
    print(f"correlation of GP predictions with true scores: {np.corrcoef(mean, val['true_scores'])[0, 1]:.3f}")
    print(f"predicted variance: min {variance.min():.3f}, max {variance.max():.3f}")
    print(f"log marginal likelihood: {gp.log_marg_lik():.1f}")
    assert gp_rmse < guess_rmse


def test_gp_matches_formula():
    """The Cholesky version should give the same answer as the textbook formula with a matrix inverse."""
    train = load_split("train")
    val = load_split("val")
    b, l, r = train["buyers"][:300], train["listings"][:300], train["ratings"][:300]
    new_b, new_l = val["buyers"][:50], val["listings"][:50]

    gp = GaussianProcess().fit(b, l, r)
    mean, variance = gp.predict(new_b, new_l)

    K = kernel(b, l, b, l, gp.settings) + gp.settings["noise_variance"] * np.eye(300)
    k_star = kernel(b, l, new_b, new_l, gp.settings)
    K_inverse = np.linalg.inv(K)
    textbook_mean = r.mean() + k_star.T @ K_inverse @ (r - r.mean())
    textbook_variance = gp.settings["signal_variance"] - (k_star * (K_inverse @ k_star)).sum(axis=0)

    assert np.allclose(mean, textbook_mean)
    assert np.allclose(variance, textbook_variance)
    print("exact GP matches the textbook formula")


def test_sparse_matches_exact():
    """With one inducing point per training rating, the sparse GP should give the same answer as the exact GP."""
    train = load_split("train")
    val = load_split("val")
    b, l, r = train["buyers"][:300], train["listings"][:300], train["ratings"][:300]
    settings = {"buyer_length": 1.5, "listing_length": 2.5, "signal_variance": 3.9, "noise_variance": 0.6}

    exact = GaussianProcess(**settings).fit(b, l, r)
    # k means with as many centers as points keeps every point as its own center
    sparse = SparseGaussianProcess(**settings).fit(b, l, r, 300, np.random.default_rng(0))

    exact_mean, exact_variance = exact.predict(val["buyers"][:200], val["listings"][:200])
    sparse_mean, sparse_variance = sparse.predict(val["buyers"][:200], val["listings"][:200])
    print(f"largest difference, mean {np.abs(exact_mean - sparse_mean).max():.6f}, "
          f"variance {np.abs(exact_variance - sparse_variance).max():.6f}")
    assert np.abs(exact_mean - sparse_mean).max() < 0.001
    assert np.abs(exact_variance - sparse_variance).max() < 0.001



def main():
    tests = [test_gp_quick_check, test_gp_matches_formula, test_sparse_matches_exact]
    for test in tests:
        print(f"\n--- {test.__name__}")
        test()
    print(f"\nAll {len(tests)} GP checks passed")


if __name__ == "__main__":
    main()
