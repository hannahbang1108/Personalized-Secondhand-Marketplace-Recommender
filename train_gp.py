"""Tunes and evaluates the GP matching model on the ratings in comparisons.csv."""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gp_matching import GaussianProcess, load_split


CONFIG = {
    "data_folder": "data",
    "results_dir": "results/gp",
    "settings_path": "models/gp_settings.json",
    "seed": 0,
    # Hyperparameters are chosen on a random subset of the training ratings, so the search is fast
    "tune_subset": 2000,
    "start_settings": {
        "buyer_length": 0.5,
        "listing_length": 1.0,
        "signal_variance": 1.0,
        "noise_variance": 0.5,
    },
    # first try doubling and halving each setting, then smaller steps of 1.25
    "search_steps": [2.0, 1.25],
    "max_rounds": 30,
    "learning_curve_sizes": [250, 500, 1000, 2000, 4000, 8855],
    "cold_start_known": [0, 5, 10],   # ratings we pretend a new buyer has already given
    "ndcg_k": 10,
}

# Okabe Ito colors, readable with color blindness
BLUE = "#0072B2"
ORANGE = "#E69F00"


def take_rows(data, rows):
    """A smaller copy of a split, keeping only the given row numbers."""
    smaller = {}
    for name, values in data.items():
        smaller[name] = values[rows]
    return smaller


def join_data(a, b):
    """Two splits stacked into one."""
    joined = {}
    for name in a:
        joined[name] = np.concatenate([a[name], b[name]])
    return joined


def fit_gp(data, settings):
    """Exact GP fitted on one split with the given settings."""
    gp = GaussianProcess(**settings)
    return gp.fit(data["buyers"], data["listings"], data["ratings"])


def search_hparams(data, start_settings, steps, max_rounds):
    """Simple hill climbing on the log marginal likelihood. Multiply or divide one setting at a time
    by the step, keep the change if the likelihood goes up, and repeat until nothing helps.
    Then do the same with a smaller step to fine tune."""
    settings = dict(start_settings)
    best_score = fit_gp(data, settings).log_marg_lik()
    tried = [{"settings": dict(settings), "log_marginal_likelihood": float(best_score)}]

    for step in steps:
        for round_number in range(max_rounds):
            improved = False
            for name in settings:
                for factor in [step, 1 / step]:
                    trial = dict(settings)
                    trial[name] = settings[name] * factor
                    score = fit_gp(data, trial).log_marg_lik()
                    tried.append({"settings": trial, "log_marginal_likelihood": float(score)})
                    if score > best_score:
                        best_score = score
                        settings = trial
                        improved = True
            if not improved:
                break
    return settings, best_score, tried


def ndcg_for_one_buyer(ratings, predictions, k):
    """1 if the top k listings by predicted score are the best rated ones for this buyer, lower otherwise."""
    gains = 2 ** ratings - 1
    discounts = 1 / np.log2(np.arange(2, k + 2))

    order = np.argsort(-predictions)[:k]
    dcg = (gains[order] * discounts[:len(order)]).sum()
    best_order = np.sort(gains)[::-1][:k]
    ideal_dcg = (best_order * discounts[:len(best_order)]).sum()
    return dcg / ideal_dcg


def avg_ndcg(data, predictions, k, rng=None):
    """NDCG at k for the listings of each buyer, averaged over buyers. With rng, uses a random order
    instead of the predictions, as a baseline."""
    scores = []
    for buyer_id in np.unique(data["buyer_ids"]):
        rows = data["buyer_ids"] == buyer_id
        if rows.sum() < 2:
            continue
        if rng is None:
            buyer_predictions = predictions[rows]
        else:
            buyer_predictions = rng.random(rows.sum())
        scores.append(ndcg_for_one_buyer(data["ratings"][rows], buyer_predictions, k))
    return float(np.mean(scores))


def eval_split(gp, data, config, rng):
    """All the numbers we report for one split."""
    mean, variance = gp.predict(data["buyers"], data["listings"], include_noise=True)
    ratings = data["ratings"]
    errors = mean - ratings
    std = np.sqrt(variance)

    random_ndcg = []
    for _ in range(20):
        random_ndcg.append(avg_ndcg(data, None, config["ndcg_k"], rng))

    return {
        "count": len(ratings),
        "rmse": float(np.sqrt((errors ** 2).mean())),
        "rmse_guess_average": float(np.sqrt(((gp.average_rating - ratings) ** 2).mean())),
        "correlation_with_ratings": float(np.corrcoef(mean, ratings)[0, 1]),
        "correlation_with_true_scores": float(np.corrcoef(mean, data["true_scores"])[0, 1]),
        "ndcg": avg_ndcg(data, mean, config["ndcg_k"]),
        "ndcg_random_order": float(np.mean(random_ndcg)),
        # Should be close to 0.5 and 0.9 if the uncertainty is honest
        "inside_50_interval": float((np.abs(errors) <= 0.674 * std).mean()),
        "inside_90_interval": float((np.abs(errors) <= 1.645 * std).mean()),
    }


def print_res(name, results, k):
    """Prints the main numbers for one split."""
    print(f"  {name} ({results['count']} ratings): RMSE {results['rmse']:.3f} "
          f"(guessing the average: {results['rmse_guess_average']:.3f}), "
          f"corr with true scores {results['correlation_with_true_scores']:.3f}")
    print(f"      NDCG@{k} {results['ndcg']:.3f} (random order: {results['ndcg_random_order']:.3f}), "
          f"inside 50% / 90% intervals: {results['inside_50_interval']:.2f} / {results['inside_90_interval']:.2f}")


def learn_curve(train, val, settings, sizes, rng):
    """Val RMSE and fit time as the number of training ratings grows."""
    order = rng.permutation(len(train["ratings"]))
    curve = []
    for size in sizes:
        size = min(size, len(order))
        start = time.time()
        gp = fit_gp(take_rows(train, order[:size]), settings)
        fit_seconds = time.time() - start
        mean, _ = gp.predict(val["buyers"], val["listings"])
        rmse = float(np.sqrt(((mean - val["ratings"]) ** 2).mean()))
        curve.append({"train_ratings": size, "val_rmse": rmse, "fit_seconds": fit_seconds})
        print(f"  {size:5d} ratings: val RMSE {rmse:.3f}, fit {fit_seconds:.1f}s")
    return curve


def cold_start(train, cold, settings, known_counts, config, rng):
    """New buyers, we add their first few ratings to the training data and predict the rest.
    The same held back ratings are used for every count, so the numbers are comparable."""
    most_known = max(known_counts)
    known_rows = []
    held_back_rows = []
    for buyer_id in np.unique(cold["buyer_ids"]):
        rows = np.where(cold["buyer_ids"] == buyer_id)[0]
        rows = rng.permutation(rows)
        known_rows.append(rows[:most_known])
        held_back_rows.extend(rows[most_known:])
    held_back = take_rows(cold, np.array(held_back_rows))

    results = []
    for count in known_counts:
        extra_rows = []
        for rows in known_rows:
            extra_rows.extend(rows[:count])
        data = train
        if count > 0:
            data = join_data(train, take_rows(cold, np.array(extra_rows)))
        gp = fit_gp(data, settings)
        result = eval_split(gp, held_back, config, rng)
        result["known_ratings_per_buyer"] = count
        results.append(result)
        print_res(f"{count} known ratings per new buyer", result, config["ndcg_k"])
    return results


def plot_learn_curve(curve, guess_rmse, results_dir):
    """Val RMSE and fit time against the number of training ratings."""
    sizes = [point["train_ratings"] for point in curve]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    left.plot(sizes, [point["val_rmse"] for point in curve], color=BLUE, marker="o", label="GP")
    left.axhline(guess_rmse, color=ORANGE, linestyle="--", label="guess the average rating")
    left.set_xscale("log")
    left.set_xlabel("training ratings")
    left.set_ylabel("val RMSE")
    left.set_title("GP error as training ratings grow")
    left.legend()

    right.plot(sizes, [point["fit_seconds"] for point in curve], color=BLUE, marker="o")
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlabel("training ratings")
    right.set_ylabel("fit time (seconds)")
    right.set_title("GP fit time as training ratings grow")

    figure.tight_layout()
    figure.savefig(os.path.join(results_dir, "learning_curve.png"), dpi=150)
    plt.close(figure)


def main(config):
    rng = np.random.default_rng(config["seed"])
    train = load_split("train", config["data_folder"])
    val = load_split("val", config["data_folder"])
    test = load_split("test", config["data_folder"])
    cold = load_split("cold_start", config["data_folder"])
    print(f"ratings: train {len(train['ratings'])}, val {len(val['ratings'])}, "
          f"test {len(test['ratings'])}, cold start {len(cold['ratings'])}")

    # 1. Choose the hyperparameters
    subset = take_rows(train, rng.permutation(len(train["ratings"]))[:config["tune_subset"]])
    start = time.time()
    settings, best_score, tried = search_hparams(subset, config["start_settings"],
                                                  config["search_steps"], config["max_rounds"])
    print(f"\nTried {len(tried)} settings on {config['tune_subset']} ratings in {time.time() - start:.0f}s")
    rounded = {}
    for name, value in settings.items():
        rounded[name] = round(value, 3)
    print(f"  best settings: {rounded} (log marginal likelihood {best_score:.1f})")

    # 2. Fit on all training ratings
    start = time.time()
    gp = fit_gp(train, settings)
    print(f"\nFit on all {len(train['ratings'])} training ratings: {time.time() - start:.1f}s")

    # 3. Evaluate
    print("\nResults:")
    results = {
        "val": eval_split(gp, val, config, rng),
        "test": eval_split(gp, test, config, rng),
        "cold_start_no_ratings": eval_split(gp, cold, config, rng),
    }
    print_res("val", results["val"], config["ndcg_k"])
    print_res("test", results["test"], config["ndcg_k"])
    print_res("cold start", results["cold_start_no_ratings"], config["ndcg_k"])

    print("\nLearning curve:")
    curve = learn_curve(train, val, settings, config["learning_curve_sizes"], rng)

    print("\nCold start buyers with a few known ratings:")
    cold_results = cold_start(train, cold, settings, config["cold_start_known"], config, rng)

    # 4. Save
    os.makedirs(config["results_dir"], exist_ok=True)
    os.makedirs(os.path.dirname(config["settings_path"]), exist_ok=True)
    with open(config["settings_path"], "w") as f:
        json.dump(settings, f, indent=2)
    with open(os.path.join(config["results_dir"], "results.json"), "w") as f:
        json.dump({
            "settings": settings,
            "results": results,
            "learning_curve": curve,
            "cold_start": cold_results,
            "settings_search": tried,
            "config": config,
        }, f, indent=2)
    plot_learn_curve(curve, results["val"]["rmse_guess_average"], config["results_dir"])
    print(f"\nSaved settings to {config['settings_path']} and results to {config['results_dir']}")


if __name__ == "__main__":
    main(CONFIG)
