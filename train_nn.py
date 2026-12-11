"""
Neural network matching model (a deep ensemble), the comparison for the GP in train_gp.py.

Input:   9 listing features + 3 buyer features from schema.py (12 numbers)
Output:  predicted rating (1 to 5) and its standard deviation, the same
         format as the GP
Data:    data/comparisons.csv, using its train / val / test / cold_start splits
Saves:   results/nn/ (results.json, nn_predictions.csv, graphs) and models/nn_ensemble.pt

Run it from the project folder with:  python train_nn.py
It trains the model, then runs two quick experiments (learning curve and model
capacity) for graphs 2 to 5.
"""
import csv
import json
import time

import numpy as np
import torch
from torch import nn

import os

import matplotlib
matplotlib.use("Agg")            # save graphs to files instead of opening windows
import matplotlib.pyplot as plt

from schema import Listing, Buyer, listing_to_features, buyer_to_features
# the network shape lives in nn_matching.py, so the app loads exactly what was trained
from nn_matching import GaussianRatingNet
# Tarun's evaluation code, so the NN and the GP are measured by exactly the same functions
from train_gp import CONFIG as GP_CONFIG, eval_split, print_res

RESULTS_DIR = "results/nn"
MODEL_PATH = "models/nn_ensemble.pt"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)


# Piece 2: load listings and buyers into dictionaries, keyed by their IDs
with open("data/listings.json") as f:
    listings = {d["listing_id"]: Listing(**d) for d in json.load(f)}

with open("data/buyers.json") as f:
    buyers = {d["buyer_id"]: Buyer(**d) for d in json.load(f)}

print(len(listings), "listings,", len(buyers), "buyers")

# Step 2: turn the ratings into arrays the network can train on
def make_arrays(rows):
    """Build the inputs, targets, true scores and buyer IDs for a list of rows."""
    x, y, true, buyer_ids = [], [], [], []
    for row in rows:
        listing = listings[row["listing_id"]]
        buyer = buyers[row["buyer_id"]]
        # 9 listing numbers followed by 3 buyer numbers = 12 inputs
        x.append(np.concatenate([listing_to_features(listing),
                                 buyer_to_features(buyer)]))
        y.append(float(row["rating"]))          # what the network learns to predict
        true.append(float(row["true_score"]))   # only for evaluation, never training
        buyer_ids.append(row["buyer_id"])
    return (np.array(x, dtype=np.float32), np.array(y, dtype=np.float32),
            np.array(true), np.array(buyer_ids))


# Read every rating and group the rows by their split
with open("data/comparisons.csv") as f:
    all_rows = list(csv.DictReader(f))

splits = {}
for name in ["train", "val", "test", "cold_start"]:
    rows = [row for row in all_rows if row["split"] == name]
    splits[name] = make_arrays(rows)
    x, y, _, _ = splits[name]
    print(f"{name:11s} x {x.shape}  y {y.shape}  average rating {y.mean():.3f}")

x_train, y_train, _, _ = splits["train"]
print("first training row:", x_train[0], "rating", y_train[0])

# Step 3: standardize, using statistics from the training split only
x_mean = x_train.mean(axis=0)            # average of each of the 12 columns
x_std = x_train.std(axis=0) + 1e-8       # spread of each column (+ tiny number so we never divide by 0)
y_mean = y_train.mean()                  # average rating
y_std = y_train.std()                    # spread of the ratings


def standardize_x(x):
    return (x - x_mean) / x_std


def standardize_y(y):
    return (y - y_mean) / y_std


def unstandardize_y(z):
    """Turn a standardized prediction back into stars."""
    return z * y_std + y_mean


z_train = standardize_x(x_train)
print("rating mean and std:", round(float(y_mean), 3), round(float(y_std), 3))
print("standardized train, column means:", z_train.mean(axis=0).round(3))
print("standardized train, column stds: ", z_train.std(axis=0).round(3))

# Step 4: the network itself is GaussianRatingNet in nn_matching.py


# Step 5: training
def to_tensors(name):
    x, y, _, _ = splits[name]
    return torch.tensor(standardize_x(x)), torch.tensor(standardize_y(y))


def predict(model, x):
    """Returns (mean, variance) in standardized units."""
    model.eval()
    with torch.no_grad():
        return model(x)


def loss_of(model, x, y):
    """Gaussian negative log likelihood: punishes wrong ratings and dishonest variances."""
    mean, variance = model(x)
    return nn.GaussianNLLLoss()(mean, y, variance)


def evaluate(model, name):
    """RMSE in stars, average std in stars, and the share of ratings inside the 95% band."""
    x, y = to_tensors(name)
    mean, variance = predict(model, x)
    rmse = float(torch.sqrt(((mean - y) ** 2).mean()) * y_std)
    std = torch.sqrt(variance)
    inside = (torch.abs(y - mean) <= 1.96 * std).float().mean()   # share inside the 95% band
    return rmse, float(std.mean() * y_std), float(inside)


def train(model_class, seed=0, max_epochs=300, batch_size=64, lr=1e-3, patience=25,
          train_rows=None, hidden=32, verbose=True):
    """Trains one network with early stopping on the val loss.
    train_rows uses only those training ratings (for the learning curve),
    hidden sets the layer width (for the capacity experiment)."""
    torch.manual_seed(seed)
    model = model_class(hidden=hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x_tr, y_tr = to_tensors("train")
    if train_rows is not None:
        rows = torch.as_tensor(train_rows)
        x_tr, y_tr = x_tr[rows], y_tr[rows]
    x_val, y_val = to_tensors("val")

    best_val, best_weights, epochs_without_gain = float("inf"), None, 0
    history = []                                # validation loss after every epoch
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(x_tr))
        for start in range(0, len(x_tr), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_of(model, x_tr[batch], y_tr[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_of(model, x_val, y_val))
        history.append(val_loss)
        if val_loss < best_val - 1e-4:
            best_val, epochs_without_gain = val_loss, 0
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                if verbose:
                    print(f"stopped at epoch {epoch}")
                break
        if verbose and epoch % 10 == 0:
            print(f"epoch {epoch:3d}  val loss {val_loss:.3f}")

    model.load_state_dict(best_weights)
    model.val_history = history                 # kept for the training-curve graph
    return model

# Step 6: the deep ensemble
def predict_ensemble(models, x):
    """Combine several stage 2 networks.
    Returns the mean, the total variance, and the disagreement part,
    all in standardized units."""
    means, variances = [], []
    for model in models:
        mean, variance = predict(model, x)
        means.append(mean)
        variances.append(variance)
    means = torch.stack(means)              # shape (5, rows)
    variances = torch.stack(variances)      # shape (5, rows)

    mean = means.mean(dim=0)                            # the ensemble's rating
    noise = variances.mean(dim=0)                       # aleatoric: noise in the ratings
    disagreement = means.var(dim=0, unbiased=False)     # epistemic: how much they disagree
    return mean, noise + disagreement, disagreement


def evaluate_ensemble(models, name):
    """RMSE, average std, average disagreement (all in stars) and 95% coverage."""
    x, y = to_tensors(name)
    mean, variance, disagreement = predict_ensemble(models, x)
    std = torch.sqrt(variance)
    rmse = float(torch.sqrt(((mean - y) ** 2).mean()) * y_std)
    coverage = float((torch.abs(y - mean) <= 1.96 * std).float().mean())
    return (rmse, float(std.mean() * y_std),
            float(torch.sqrt(disagreement).mean() * y_std), coverage)


print("\nensemble of 5")
models = []
start_time = time.time()
for seed in range(5):
    print(f"\ntraining network {seed + 1} of 5 (seed {seed})")
    model = train(GaussianRatingNet, seed=seed)
    rmse, avg_std, coverage = evaluate(model, "val")
    print(f"  alone: val RMSE {rmse:.3f} stars, 95% coverage {coverage:.1%}")
    models.append(model)
train_seconds = time.time() - start_time
print(f"\ntrained 5 networks in {train_seconds:.1f}s")

rmse, avg_std, avg_disagreement, coverage = evaluate_ensemble(models, "val")
print(f"\nensemble: val RMSE {rmse:.3f} stars, average std {avg_std:.3f} stars, "
      f"disagreement {avg_disagreement:.3f} stars, 95% coverage {coverage:.1%}")

# Step 7: baselines, in the same output format (rating + std, in stars)
def score_in_stars(mean, std, y):
    """RMSE, average std and 95% coverage, for predictions already in stars."""
    rmse = float(np.sqrt(((mean - y) ** 2).mean()))
    coverage = float((np.abs(y - mean) <= 1.96 * std).mean())
    return rmse, float(np.mean(std)), coverage


x_val, y_val, _, _ = splits["val"]

# Baseline 1: always predict the average training rating
average_mean = np.full_like(y_val, y_mean)
average_std = np.full_like(y_val, y_std)

# Baseline 2: linear regression, fitted by least squares on the training split
design_train = np.c_[standardize_x(x_train), np.ones(len(x_train))]   # 12 features + a column of 1s for the bias
weights, *_ = np.linalg.lstsq(design_train, y_train, rcond=None)
linear_std_value = np.sqrt(((y_train - design_train @ weights) ** 2).mean())

design_val = np.c_[standardize_x(x_val), np.ones(len(x_val))]
linear_mean = design_val @ weights
linear_std = np.full_like(y_val, linear_std_value)

print("\nval comparison          RMSE   avg std  coverage")
for name, (mean, std) in [("average rating", (average_mean, average_std)),
                          ("linear regression", (linear_mean, linear_std))]:
    rmse, avg_std, coverage = score_in_stars(mean, std, y_val)
    print(f"{name:20s}  {rmse:.3f}   {avg_std:.3f}    {coverage:.1%}")
rmse, avg_std, _, coverage = evaluate_ensemble(models, "val")
print(f"{'NN ensemble':20s}  {rmse:.3f}   {avg_std:.3f}    {coverage:.1%}")

# Step 8: final evaluation on test and cold_start (look at these once)
def predictions_in_stars(model_name, split):
    """Mean and std in stars for one model on one split, all in the same format."""
    x, y, _, _ = splits[split]
    if model_name == "average rating":
        return np.full_like(y, y_mean), np.full_like(y, y_std)
    if model_name == "linear regression":
        design = np.c_[standardize_x(x), np.ones(len(x))]
        return design @ weights, np.full_like(y, linear_std_value)
    mean, variance, _ = predict_ensemble(models, torch.tensor(standardize_x(x)))
    return unstandardize_y(mean.numpy()), np.sqrt(variance.numpy()) * y_std


def ranking_accuracy(mean, true, buyer_ids):
    """Share of same-buyer listing pairs put in the right order. Ties count as half."""
    correct, total = 0.0, 0
    for buyer in np.unique(buyer_ids):
        rows = buyer_ids == buyer
        m, t = mean[rows], true[rows]
        m_diff = m[:, None] - m[None, :]          # every pair's predicted difference
        t_diff = t[:, None] - t[None, :]          # every pair's true difference
        pairs = np.triu(np.ones_like(m_diff, dtype=bool), k=1) & (t_diff != 0)
        agree = np.sign(m_diff[pairs]) * np.sign(t_diff[pairs])
        correct += (agree > 0).sum() + 0.5 * (agree == 0).sum()
        total += pairs.sum()
    return correct / total


for split in ["test", "cold_start"]:
    _, y, true, buyer_ids = splits[split]
    print(f"\n{split}                RMSE   avg std  coverage  corr w/ truth  ranking")
    for model_name in ["average rating", "linear regression", "NN ensemble"]:
        mean, std = predictions_in_stars(model_name, split)
        rmse, avg_std, coverage = score_in_stars(mean, std, y)
        corr = "n/a" if np.ptp(mean) == 0 else f"{np.corrcoef(mean, true)[0, 1]:.3f}"
        rank = ranking_accuracy(mean, true, buyer_ids)
        print(f"{model_name:20s}  {rmse:.3f}   {avg_std:.3f}    {coverage:.1%}     "
              f"{corr:>5s}        {rank:.1%}")
    print(f"(the ratings themselves: corr w/ truth {np.corrcoef(y, true)[0, 1]:.3f}, "
          f"ranking {ranking_accuracy(y, true, buyer_ids):.1%})")

print("\nensemble disagreement, in stars")
for split in ["val", "test", "cold_start"]:
    print(f"  {split:11s} {evaluate_ensemble(models, split)[2]:.3f}")

# Step 9: the GP's own metrics, computed by Tarun's eval_split from train_gp.py
class EnsembleForEvaluation:
    """Gives the ensemble the same two things eval_split uses from the GP:
    predict() and average_rating. Our variance already includes rating noise,
    which is what eval_split asks the GP for with include_noise=True."""
    average_rating = float(y_mean)

    def predict(self, buyers, listings, include_noise=True):
        x = np.concatenate([listings, buyers], axis=1).astype(np.float32)
        mean, variance, _ = predict_ensemble(models, torch.tensor(standardize_x(x)))
        return unstandardize_y(mean.numpy()), variance.numpy() * y_std ** 2


def as_gp_data(split):
    """One split in the same layout as gp_matching.load_split."""
    x, y, true, buyer_ids = splits[split]
    return {"listings": x[:, :9], "buyers": x[:, 9:], "ratings": y.astype(float),
            "true_scores": true, "buyer_ids": buyer_ids}


rng = np.random.default_rng(GP_CONFIG["seed"])
ensemble = EnsembleForEvaluation()
gp_style_results = {
    "val": eval_split(ensemble, as_gp_data("val"), GP_CONFIG, rng),
    "test": eval_split(ensemble, as_gp_data("test"), GP_CONFIG, rng),
    "cold_start_no_ratings": eval_split(ensemble, as_gp_data("cold_start"), GP_CONFIG, rng),
}
print("\nsame metrics as results/gp/results.json:")
print_res("val", gp_style_results["val"], GP_CONFIG["ndcg_k"])
print_res("test", gp_style_results["test"], GP_CONFIG["ndcg_k"])
print_res("cold start", gp_style_results["cold_start_no_ratings"], GP_CONFIG["ndcg_k"])

with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
    json.dump({
        "settings": {"hidden": 32, "layers": 2, "networks": 5, "batch_size": 64,
                     "lr": 1e-3, "patience": 25, "max_epochs": 300},
        "results": gp_style_results,
        "training": {"seconds": train_seconds,
                     "epochs_per_network": [len(m.val_history) for m in models]},
        "config": {"data_folder": "data", "results_dir": RESULTS_DIR,
                   "model_path": MODEL_PATH, "seeds": list(range(5)),
                   "ndcg_k": GP_CONFIG["ndcg_k"]},
    }, f, indent=2)

# the trained networks plus the standardization numbers, so they can be reused without retraining
torch.save({"networks": [m.state_dict() for m in models],
            "x_mean": x_mean, "x_std": x_std,
            "y_mean": float(y_mean), "y_std": float(y_std)}, MODEL_PATH)
print(f"\nsaved {RESULTS_DIR}/results.json and {MODEL_PATH}")

# Step 10: save predictions in the shared format (same as the GP's)
with open(os.path.join(RESULTS_DIR, "nn_predictions.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["buyer_id", "listing_id", "split", "mean", "std"])
    for split in ["val", "test", "cold_start"]:
        rows = [row for row in all_rows if row["split"] == split]
        mean, std = predictions_in_stars("NN ensemble", split)
        for row, m, s in zip(rows, mean, std):
            writer.writerow([row["buyer_id"], row["listing_id"], split,
                             round(float(m), 4), round(float(s), 4)])
print(f"saved {RESULTS_DIR}/nn_predictions.csv")

# Step 11: graph 1, saved as a PNG file in results/nn/
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
NN_COLOR, GP_COLOR, TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230", "#00b894", "#f2a600"
NETWORK_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def style(ax, title, xlabel, ylabel):
    """Quiet axes so the data stands out."""
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, filename), dpi=200)
    plt.close(fig)
    print(f"saved {RESULTS_DIR}/{filename}")


def line(ax, xs, ys, color, label, dashed=False):
    ax.plot(xs, ys, "o--" if dashed else "o-", color=color, linewidth=2, markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label=label)


# Graph 1: loss going down while the five networks train
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, model in enumerate(models):
    history = model.val_history
    best = int(np.argmin(history))
    ax.plot(range(len(history)), history, color=NETWORK_COLORS[i], linewidth=2,
            label=f"network {i + 1} (seed {i})")
    ax.plot(best, history[best], "o", color=NETWORK_COLORS[i], markersize=8,
            markeredgecolor="white", markeredgewidth=2)
style(ax, "Validation loss while training (dot = best epoch, kept by early stopping)",
      "epoch", "validation loss (Gaussian NLL)")
ax.legend(frameon=False)
save(fig, "1_training_loss.png")

# Step 12: experiments for graphs 2 to 5, kept fast in two ways:
#   one network per point instead of five, and patience 10 instead of 25
torch.set_num_threads(1)      # tiny networks train faster on one CPU thread than on many
EXPERIMENT_PATIENCE = 10


def measure(net, seconds, train_rows=None):
    """RMSE in stars of one network on train (the rows it saw), val and test."""
    def rmse(x, y):
        mean, _ = predict(net, x)
        return float(torch.sqrt(((mean - y) ** 2).mean()) * y_std)
    x_tr, y_tr = to_tensors("train")
    if train_rows is not None:
        rows = torch.as_tensor(train_rows)
        x_tr, y_tr = x_tr[rows], y_tr[rows]
    return {"train_rmse": rmse(x_tr, y_tr),
            "val_rmse": rmse(*to_tensors("val")),
            "test_rmse": rmse(*to_tensors("test")),
            "fit_seconds": seconds,
            "parameters_per_network": sum(p.numel() for p in net.parameters())}


def train_and_measure(train_rows=None, hidden=32):
    """Trains one network (seed 0) and measures it."""
    start = time.time()
    net = train(GaussianRatingNet, seed=0, train_rows=train_rows, hidden=hidden,
                patience=EXPERIMENT_PATIENCE, verbose=False)
    return measure(net, time.time() - start, train_rows)

print("\nlearning curve (one network at each size, same sizes as the GP)")
order = np.random.default_rng(GP_CONFIG["seed"]).permutation(len(x_train))
curve = []
for size in GP_CONFIG["learning_curve_sizes"]:
    size = min(size, len(order))
    point = {"train_ratings": size, **train_and_measure(train_rows=order[:size])}
    curve.append(point)
    print(f"  {size:5d} ratings: train RMSE {point['train_rmse']:.3f}, val {point['val_rmse']:.3f}, "
          f"test {point['test_rmse']:.3f}, fit {point['fit_seconds']:.1f}s")

print("\nmodel capacity (hidden units per layer, all training ratings)")
capacity = []
for hidden in [2, 4, 8, 16, 32, 64, 128]:
    point = {"hidden": hidden, **train_and_measure(hidden=hidden)}
    capacity.append(point)
    print(f"  {hidden:3d} units ({point['parameters_per_network']:5d} weights): "
          f"train RMSE {point['train_rmse']:.3f}, val {point['val_rmse']:.3f}, "
          f"test {point['test_rmse']:.3f}, fit {point['fit_seconds']:.1f}s")

# add both experiments to results.json, next to the main results
results_path = os.path.join(RESULTS_DIR, "results.json")
with open(results_path) as f:
    saved = json.load(f)
saved["learning_curve"] = curve
saved["capacity"] = capacity
with open(results_path, "w") as f:
    json.dump(saved, f, indent=2)

# the GP's learning curve from train_gp.py, if it has been run, for comparison
gp_curve = []
if os.path.exists("results/gp/results.json"):
    with open("results/gp/results.json") as f:
        gp_curve = json.load(f).get("learning_curve", [])

sizes = [p["train_ratings"] for p in curve]

# Graph 2: test error vs training ratings
fig, ax = plt.subplots(figsize=(7, 4.5))
line(ax, sizes, [p["test_rmse"] for p in curve], NN_COLOR, "NN test")
line(ax, sizes, [p["val_rmse"] for p in curve], VAL_COLOR, "NN val")
if gp_curve:
    line(ax, [p["train_ratings"] for p in gp_curve], [p["val_rmse"] for p in gp_curve],
         GP_COLOR, "GP val", dashed=True)
ax.axhline(gp_style_results["test"]["rmse_guess_average"], color=MUTED, linestyle=":",
           linewidth=1, label="guess the average rating")
ax.set_xscale("log")
style(ax, "NN test error vs training ratings", "training ratings", "RMSE (stars)")
ax.legend(frameon=False)
save(fig, "2_error_vs_training_ratings.png")


# Graph 3: training time vs training ratings
fig, ax = plt.subplots(figsize=(7, 4.5))
line(ax, sizes, [p["fit_seconds"] for p in curve], NN_COLOR, "NN (one network)")
if gp_curve:
    line(ax, [p["train_ratings"] for p in gp_curve], [p["fit_seconds"] for p in gp_curve],
         GP_COLOR, "exact GP", dashed=True)
ax.set_xscale("log")
ax.set_yscale("log")
style(ax, "NN training time vs training ratings", "training ratings", "seconds")
ax.legend(frameon=False)
save(fig, "3_time_vs_training_ratings.png")


# Graph 4: fit quality vs training ratings (the gap between train and test is overfitting)
fig, ax = plt.subplots(figsize=(7, 4.5))
line(ax, sizes, [p["train_rmse"] for p in curve], TRAIN_COLOR, "train (ratings it learned from)")
line(ax, sizes, [p["test_rmse"] for p in curve], NN_COLOR, "test (ratings it never saw)")
ax.set_xscale("log")
style(ax, "NN fit quality vs training ratings", "training ratings", "RMSE (stars)")
ax.legend(frameon=False)
save(fig, "4_fit_quality_vs_training_ratings.png")


# Graph 5: model capacity vs error
widths = [p["hidden"] for p in capacity]
fig, ax = plt.subplots(figsize=(7, 4.5))
line(ax, widths, [p["train_rmse"] for p in capacity], TRAIN_COLOR, "train")
line(ax, widths, [p["val_rmse"] for p in capacity], VAL_COLOR, "val")
line(ax, widths, [p["test_rmse"] for p in capacity], NN_COLOR, "test")
ax.axvline(32, color=MUTED, linestyle="--", linewidth=1, label="chosen (32 units)")
ax.set_xscale("log", base=2)
ax.set_xticks(widths, [str(w) for w in widths])
style(ax, "NN model capacity vs error",
      "hidden units per layer", "RMSE (stars)")
ax.legend(frameon=False)
save(fig, "5_capacity_vs_error.png")