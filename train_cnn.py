"""Trains the condition CNN on the prepared furniture photos and saves the weights, plots, and test results."""

import csv
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from condition_cnn import ConditionCNN, photo_to_tensor
from schema import CONDITIONS


CONFIG = {
    "csv_path": "data/cnn_images.csv",
    "save_path": "models/condition_cnn.pt",
    "results_dir": "results/cnn",
    "size": 128,
    "batch_size": 32,
    "epochs": 80,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "dropout": 0.3,
    "width": 16,               # filters in the first conv block, each next block doubles it
    "patience": 25,            # stop if val loss has not improved for this many epochs
    "lr_patience": 5,          # halve the learning rate after this many epochs with no improvement
    "lr_factor": 0.5,
    "seed": 0,
    "workers": 0,              # processes that load photos, more is faster on a GPU machine
    # augmentation, only used on training photos
    "augment": False,          # run 3 without augmentation scored best on val
    "flip": True,
    "rotation_degrees": 10,
    "shift": 0.1,
    "zoom": 0.1,
    "brightness": 0.15,
    "contrast": 0.15,
    # The CNN only answers when its top probability is at least this, chosen on val
    "target_accuracy": 0.8,
}

# color blind friendly colors
BLUE = "#0072B2"
ORANGE = "#E69F00"


class FurniturePhotos(Dataset):
    """Reads the prepared photos of one split from the CSV."""

    def __init__(self, csv_path, split, augmentation=None):
        self.rows = []
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.rows.append(row)
        self.augmentation = augmentation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        photo = Image.open(row["image_path"]).convert("RGB")
        if self.augmentation is not None:
            photo = self.augmentation(photo)
        label = CONDITIONS.index(row["condition"])
        return photo_to_tensor(photo), label


def make_aug(config):
    """Random changes that keep the condition of the furniture the same."""
    if not config["augment"]:
        return None
    # only needed for augmentation, so training without it works where torchvision is missing
    from torchvision import transforms
    steps = []
    if config["flip"]:
        steps.append(transforms.RandomHorizontalFlip())
    steps.append(transforms.RandomAffine(
        degrees=config["rotation_degrees"],
        translate=(config["shift"], config["shift"]),
        scale=(1 - config["zoom"], 1 + config["zoom"]),
        fill=(128, 128, 128),
    ))
    steps.append(transforms.ColorJitter(brightness=config["brightness"], contrast=config["contrast"]))
    return transforms.Compose(steps)


def set_seed(seed):
    """Same seed, same results every run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, loss_function, optimizer, device):
    """One pass over the training photos, returns the average loss and accuracy."""
    model.train()
    total_loss = 0
    correct = 0
    count = 0
    for x, labels in loader:
        x = x.to(device)              # batch, 3, 128, 128
        labels = labels.to(device)    # batch
        scores = model(x)             # batch, 3
        loss = loss_function(scores, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (scores.argmax(dim=1) == labels).sum().item()
        count += len(labels)
    return total_loss / count, correct / count


def get_scores(model, loader, device):
    """Runs the model on every photo and returns the raw scores and true labels."""
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for x, labels in loader:
            all_scores.append(model(x.to(device)).cpu())
            all_labels.append(labels)
    return torch.cat(all_scores), torch.cat(all_labels)


def evaluate(model, loader, loss_function, device):
    """Loss and accuracy on a split, without training."""
    scores, labels = get_scores(model, loader, device)
    loss = loss_function(scores, labels).item()
    accuracy = (scores.argmax(dim=1) == labels).float().mean().item()
    return loss, accuracy


def find_temp(scores, labels):
    """CNNs trained from scratch are often overconfident. Dividing the scores by a temperature
    softens the probabilities, we try many values and keep the one with the lowest val loss."""
    loss_function = nn.CrossEntropyLoss()
    best_temperature = 1.0
    best_loss = loss_function(scores, labels).item()
    for temperature in np.arange(0.5, 5.01, 0.05):
        loss = loss_function(scores / temperature, labels).item()
        if loss < best_loss:
            best_loss = loss
            best_temperature = round(float(temperature), 2)
    return best_temperature


def thresh_table(probabilities, labels):
    """For each confidence cutoff, how many photos the CNN answers and how accurate those answers are."""
    top_probability, predictions = probabilities.max(dim=1)
    table = []
    for threshold in np.arange(0.35, 0.96, 0.05):
        answered = top_probability >= threshold
        coverage = answered.float().mean().item()
        if answered.sum() > 0:
            accuracy = (predictions[answered] == labels[answered]).float().mean().item()
        else:
            accuracy = None
        table.append({"threshold": round(float(threshold), 2), "coverage": coverage, "accuracy": accuracy})
    return table


def pick_thresh(table, target_accuracy):
    """The lowest cutoff that reaches the target accuracy, so the CNN answers as often as possible."""
    for line in table:
        if line["accuracy"] is not None and line["accuracy"] >= target_accuracy:
            return line["threshold"]
    print(f"No cutoff reaches {target_accuracy:.0%} accuracy on val, using 0.6")
    return 0.6


def conf_matrix(predictions, labels):
    """Rows are the true condition, columns are the predicted condition."""
    matrix = np.zeros((len(CONDITIONS), len(CONDITIONS)), dtype=int)
    for true, predicted in zip(labels.tolist(), predictions.tolist()):
        matrix[true][predicted] += 1
    return matrix


def plot_history(history, results_dir):
    """Loss and accuracy per epoch for train and val."""
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    left.plot(epochs, history["train_loss"], color=BLUE, label="train")
    left.plot(epochs, history["val_loss"], color=ORANGE, linestyle="--", label="val")
    left.set_xlabel("epoch")
    left.set_ylabel("loss")
    left.set_title("CNN loss per epoch")
    left.legend()

    right.plot(epochs, history["train_accuracy"], color=BLUE, label="train")
    right.plot(epochs, history["val_accuracy"], color=ORANGE, linestyle="--", label="val")
    right.set_xlabel("epoch")
    right.set_ylabel("accuracy")
    right.set_title("CNN accuracy per epoch")
    right.legend()

    figure.tight_layout()
    figure.savefig(os.path.join(results_dir, "training_curves.png"), dpi=150)
    plt.close(figure)


def plot_conf_matrix(matrix, results_dir):
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(matrix, cmap="Blues")
    for i in range(len(CONDITIONS)):
        for j in range(len(CONDITIONS)):
            color = "white" if matrix[i][j] > matrix.max() / 2 else "black"
            axis.text(j, i, str(matrix[i][j]), ha="center", va="center", color=color)
    axis.set_xticks(range(len(CONDITIONS)))
    axis.set_xticklabels(CONDITIONS)
    axis.set_yticks(range(len(CONDITIONS)))
    axis.set_yticklabels(CONDITIONS)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title("CNN on the test photos")
    figure.tight_layout()
    figure.savefig(os.path.join(results_dir, "confusion_matrix.png"), dpi=150)
    plt.close(figure)


def save_test_preds(dataset, probabilities, results_dir):
    """One line per test photo, so we can look at the mistakes, for example if it judges the background."""
    path = os.path.join(results_dir, "test_predictions.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "true", "predicted", "p_fair", "p_good", "p_like_new"])
        for row, p in zip(dataset.rows, probabilities.tolist()):
            predicted = CONDITIONS[int(np.argmax(p))]
            writer.writerow([row["image_path"], row["condition"], predicted] + [round(v, 3) for v in p])


def main(config):
    set_seed(config["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train_data = FurniturePhotos(config["csv_path"], "train", make_aug(config))
    val_data = FurniturePhotos(config["csv_path"], "val", None)
    test_data = FurniturePhotos(config["csv_path"], "test", None)
    print(f"photos: train {len(train_data)}, val {len(val_data)}, test {len(test_data)}")

    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config["workers"])
    val_loader = DataLoader(val_data, batch_size=config["batch_size"], num_workers=config["workers"])
    test_loader = DataLoader(test_data, batch_size=config["batch_size"], num_workers=config["workers"])

    model = ConditionCNN(dropout=config["dropout"], width=config["width"]).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    
    # Smaller steps once val loss stops improving, so the weights settle instead of jumping around
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=config["lr_factor"],
                                                           patience=config["lr_patience"])

    # Train, and keep the weights from the epoch with the lowest val loss
    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    for epoch in range(1, config["epochs"] + 1):
        start = time.time()
        train_loss, train_accuracy = train_one_epoch(model, train_loader, loss_function, optimizer, device)
        val_loss, val_accuracy = evaluate(model, val_loader, loss_function, device)
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        print(f"epoch {epoch:3d} | train loss {train_loss:.3f} acc {train_accuracy:.3f} | "
              f"val loss {val_loss:.3f} acc {val_accuracy:.3f} | lr {learning_rate:.5f} | {time.time() - start:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {name: value.cpu().clone() for name, value in model.state_dict().items()}
            best_epoch = epoch
        elif epoch - best_epoch >= config["patience"]:
            print(f"Val loss hasn't improved for {config['patience']} epochs, stopping")
            break

    print(f"Best epoch: {best_epoch} (val loss {best_val_loss:.3f})")
    model.load_state_dict(best_weights)

    # calibrate on val, temperature first, then the confidence cutoff
    val_scores, val_labels = get_scores(model, val_loader, device)
    temperature = find_temp(val_scores, val_labels)
    val_probabilities = torch.softmax(val_scores / temperature, dim=1)
    table = thresh_table(val_probabilities, val_labels)
    threshold = pick_thresh(table, config["target_accuracy"])
    print(f"Temperature: {temperature:.2f}, confidence cutoff: {threshold:.2f}")

    # Final check on the test photos, which were never used above
    test_scores, test_labels = get_scores(model, test_loader, device)
    test_probabilities = torch.softmax(test_scores / temperature, dim=1)
    test_predictions = test_probabilities.argmax(dim=1)
    test_accuracy = (test_predictions == test_labels).float().mean().item()
    answered = test_probabilities.max(dim=1).values >= threshold
    if answered.sum() > 0:
        answered_accuracy = (test_predictions[answered] == test_labels[answered]).float().mean().item()
    else:
        answered_accuracy = None
    matrix = conf_matrix(test_predictions, test_labels)

    print(f"\nTest accuracy (all {len(test_labels)} photos): {test_accuracy:.3f}")
    print(f"CNN answers {answered.float().mean().item():.0%} of test photos at cutoff {threshold:.2f}, "
          f"accuracy on those: {answered_accuracy}")
    print("Confusion matrix (rows true, columns predicted):", CONDITIONS)
    print(matrix)

    # Save everything
    os.makedirs(os.path.dirname(config["save_path"]), exist_ok=True)
    os.makedirs(config["results_dir"], exist_ok=True)
    torch.save({
        "model_state": best_weights,
        "temperature": temperature,
        "threshold": threshold,
        "size": config["size"],
        "config": config,
    }, config["save_path"])

    results = {
        "best_epoch": best_epoch,
        "temperature": temperature,
        "threshold": threshold,
        "test_accuracy": test_accuracy,
        "test_coverage": answered.float().mean().item(),
        "test_answered_accuracy": answered_accuracy,
        "confusion_matrix": matrix.tolist(),
        "val_threshold_table": table,
        "history": history,
        "config": config,
    }
    with open(os.path.join(config["results_dir"], "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    plot_history(history, config["results_dir"])
    plot_conf_matrix(matrix, config["results_dir"])
    save_test_preds(test_data, test_probabilities, config["results_dir"])
    print(f"\nSaved weights to {config['save_path']} and results to {config['results_dir']}")


if __name__ == "__main__":
    main(CONFIG)
