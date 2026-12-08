"""Compares the sparse GP with the exact GP on accuracy and speed, and saves a sparse GP for the app."""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gp_matching import GaussianProcess, SparseGaussianProcess, load_split
from train_gp import eval_split, print_res


CONFIG = {
    "data_folder": "data",
    "settings_path": "models/gp_settings.json",   # tuned by train gp, reused here
    "results_dir": "results/gp_sparse",
    "save_path": "models/gp_sparse.npz",
    "inducing_points": [100, 250, 500, 1000],
    "save_inducing_points": 500,   # which sparse GP to save for the app
    "seed": 0,
    "ndcg_k": 10,
}

# Okabe Ito colors, readable with color blindness
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"


def time_preds(gp, data):
    """Seconds to score every pair in data, like the app does for all eligible listings."""
    start = time.time()
    gp.predict(data["buyers"], data["listings"])
    return time.time() - start


def plot_comp(rows, exact, results_dir):
    """RMSE and time for each M, with the exact GP as a dashed line."""
    sizes = [row["inducing_points"] for row in rows]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    left.plot(sizes, [row["test"]["rmse"] for row in rows], color=BLUE, marker="o", label="sparse GP")
    left.axhline(exact["test"]["rmse"], color=ORANGE, linestyle="--", label="exact GP")
    left.set_xscale("log")
    left.set_xlabel("inducing points (M)")
    left.set_ylabel("test RMSE")
    left.set_title("Test error, sparse vs exact GP")
    left.legend()

    right.plot(sizes, [row["fit_seconds"] for row in rows], color=BLUE, marker="o", label="sparse GP fit")
    right.axhline(exact["fit_seconds"], color=ORANGE, linestyle="--", label="exact GP fit")
    right.plot(sizes, [row["predict_seconds"] for row in rows], color=GREEN, marker="s",
               linestyle=":", label="sparse GP predict (test)")
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlabel("inducing points (M)")
    right.set_ylabel("seconds")
    right.set_title("Run time, sparse vs exact GP")
    right.legend()

    figure.tight_layout()
    figure.savefig(os.path.join(results_dir, "sparse_vs_exact.png"), dpi=150)
    plt.close(figure)


def main(config):
    rng = np.random.default_rng(config["seed"])
    with open(config["settings_path"]) as f:
        settings = json.load(f)
    print("settings from train_gp.py:", settings)

    train = load_split("train", config["data_folder"])
    test = load_split("test", config["data_folder"])
    cold = load_split("cold_start", config["data_folder"])

    # Exact GP, for reference
    start = time.time()
    exact_gp = GaussianProcess(**settings).fit(train["buyers"], train["listings"], train["ratings"])
    exact = {"fit_seconds": time.time() - start}
    exact["predict_seconds"] = time_preds(exact_gp, test)
    exact["test"] = eval_split(exact_gp, test, config, rng)
    exact["cold_start"] = eval_split(exact_gp, cold, config, rng)
    print(f"\nExact GP: fit {exact['fit_seconds']:.1f}s, predict test {exact['predict_seconds']:.2f}s")
    print_res("test", exact["test"], config["ndcg_k"])
    print_res("cold start", exact["cold_start"], config["ndcg_k"])
    del exact_gp   # frees the large n x n matrices

    rows = []
    for m in config["inducing_points"]:
        start = time.time()
        gp = SparseGaussianProcess(**settings).fit(train["buyers"], train["listings"], train["ratings"], m, rng)
        row = {"inducing_points": m, "fit_seconds": time.time() - start}
        row["predict_seconds"] = time_preds(gp, test)
        row["test"] = eval_split(gp, test, config, rng)
        row["cold_start"] = eval_split(gp, cold, config, rng)
        rows.append(row)
        print(f"\nSparse GP, M = {m}: fit {row['fit_seconds']:.1f}s, predict test {row['predict_seconds']:.2f}s")
        print_res("test", row["test"], config["ndcg_k"])
        print_res("cold start", row["cold_start"], config["ndcg_k"])

        if m == config["save_inducing_points"]:
            os.makedirs(os.path.dirname(config["save_path"]), exist_ok=True)
            gp.save(config["save_path"])

    os.makedirs(config["results_dir"], exist_ok=True)
    with open(os.path.join(config["results_dir"], "results.json"), "w") as f:
        json.dump({"settings": settings, "exact": exact, "sparse": rows, "config": config}, f, indent=2)
    plot_comp(rows, exact, config["results_dir"])
    print(f"\nSaved the M = {config['save_inducing_points']} sparse GP to {config['save_path']} "
          f"and results to {config['results_dir']}")


if __name__ == "__main__":
    main(CONFIG)
