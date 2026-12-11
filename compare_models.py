"""Compares the GP and the neural network on the same ratings, side by side."""

import json
import os
import time

import numpy as np

from gp_matching import GaussianProcess, load_split
from train_gp import avg_ndcg

CONFIG = {
    "models": "both",   # gp, nn or both
    "data_folder": "data",
    "gp_settings_path": "models/gp_settings.json",
    "nn_path": "models/nn_ensemble.pt",
    # training time of the NN, saved by train_nn.py
    "nn_results_path": "results/nn/results.json",
    "results_dir": "results/compare",
    "splits": ["test", "cold_start"],
    "ndcg_k": 10,
}


def run_gp(train, config):
    """Fits the GP on the train ratings with the saved settings."""
    with open(config["gp_settings_path"]) as f:
        settings = json.load(f)
    start = time.time()
    gp = GaussianProcess(**settings)
    gp.fit(train["buyers"], train["listings"], train["ratings"])
    seconds = time.time() - start
    return gp, seconds


def run_nn(config):
    """Loads the neural network ensemble saved by train_nn.py, and how long it took to train."""
    if not os.path.exists(config["nn_path"]):
        print(f"{config['nn_path']} not found, run train_nn.py first, skipping the NN")
        return None, None
    from nn_matching import NNEnsemble
    nn = NNEnsemble(config["nn_path"])
    seconds = None
    if os.path.exists(config["nn_results_path"]):
        with open(config["nn_results_path"]) as f:
            seconds = json.load(f)["training"]["seconds"]
    return nn, seconds


def get_predictions(model, data):
    """Predicted ratings, and the variance if the model gives one."""
    if isinstance(model, GaussianProcess):
        return model.predict(data["buyers"], data["listings"], include_noise=True)
    output = model.predict(data["buyers"], data["listings"])
    if isinstance(output, tuple):
        return np.array(output[0]), np.array(output[1])
    return np.array(output), None


def score_split(model, data, config):
    """The numbers we compare for one split."""
    mean, variance = get_predictions(model, data)
    ratings = data["ratings"]
    errors = mean - ratings
    results = {
        "rmse": float(np.sqrt((errors ** 2).mean())),
        "correlation_with_ratings": float(np.corrcoef(mean, ratings)[0, 1]),
        "correlation_with_true_scores": float(np.corrcoef(mean, data["true_scores"])[0, 1]),
        "ndcg": avg_ndcg(data, mean, config["ndcg_k"]),
        "inside_90_interval": None,
    }
    # only models that give a variance can say how sure they are
    if variance is not None:
        std = np.sqrt(variance)
        results["inside_90_interval"] = float((np.abs(errors) <= 1.645 * std).mean())
    return results


def show_number(value):
    if value is None:
        return "-"
    return f"{value:.3f}"


def print_table(all_results, config):
    """One row per number, one column per model."""
    names = list(all_results.keys())
    rows = [
        ("RMSE, lower is better", "rmse"),
        ("corr with ratings", "correlation_with_ratings"),
        ("corr with true scores", "correlation_with_true_scores"),
        (f"NDCG@{config['ndcg_k']}", "ndcg"),
        ("inside 90% interval", "inside_90_interval"),
    ]
    for split in config["splits"]:
        print(f"\n{split}")
        header = f"  {'':26}"
        for name in names:
            header += f"{name:>10}"
        print(header)
        for label, key in rows:
            line = f"  {label:26}"
            for name in names:
                line += f"{show_number(all_results[name][split][key]):>10}"
            print(line)
    line = f"  {'seconds to train':26}"
    for name in names:
        seconds = all_results[name]["seconds"]
        if seconds is None:
            line += f"{'-':>10}"
        else:
            line += f"{seconds:>10.1f}"
    print("\n" + line)


def main(config):
    if config["models"] not in ["gp", "nn", "both"]:
        print("models must be gp, nn or both")
        return

    train = load_split("train", config["data_folder"])
    splits = {}
    for split in config["splits"]:
        splits[split] = load_split(split, config["data_folder"])

    models = {}
    if config["models"] in ["gp", "both"]:
        gp, seconds = run_gp(train, config)
        models["GP"] = (gp, seconds)
    if config["models"] in ["nn", "both"]:
        nn, seconds = run_nn(config)
        if nn is not None:
            models["NN"] = (nn, seconds)

    if len(models) == 0:
        print("no model to compare")
        return

    all_results = {}
    for name, (model, seconds) in models.items():
        all_results[name] = {"seconds": seconds}
        for split, data in splits.items():
            all_results[name][split] = score_split(model, data, config)

    print_table(all_results, config)

    os.makedirs(config["results_dir"], exist_ok=True)
    with open(f"{config['results_dir']}/results.json", "w") as f:
        json.dump({"results": all_results, "config": config}, f, indent=2)
    print(f"\nsaved {config['results_dir']}/results.json")


if __name__ == "__main__":
    main(CONFIG)
