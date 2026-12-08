"""Quick checks that the CNN code works, not needed to run the pipeline."""

import csv
import os
import random
import tempfile

import torch

import train_cnn
from condition_cnn import ConditionCNN, ConditionPredictor


def test_cnn_shapes():
    """A fake batch of 4 photos should give 4 rows of 3 condition scores."""
    model = ConditionCNN()
    output = model(torch.randn(4, 3, 128, 128))
    assert output.shape == (4, 3)
    total = 0
    for p in model.parameters():
        total += p.numel()
    print("output shape:", output.shape)
    print("number of weights:", total)


def test_cnn_training_runs():
    """Trains for 2 epochs on 64 photos per split, saved in a temp folder so real results are not touched."""
    random.seed(0)
    rows_by_split = {"train": [], "val": [], "test": []}
    with open(train_cnn.CONFIG["csv_path"], newline="") as f:
        for row in csv.DictReader(f):
            rows_by_split[row["split"]].append(row)

    with tempfile.TemporaryDirectory() as folder:
        small_csv = os.path.join(folder, "small.csv")
        with open(small_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "condition", "source", "split"])
            writer.writeheader()
            for rows in rows_by_split.values():
                random.shuffle(rows)
                writer.writerows(rows[:64])

        config = dict(train_cnn.CONFIG)
        config["csv_path"] = small_csv
        config["epochs"] = 2
        config["save_path"] = os.path.join(folder, "cnn.pt")
        config["results_dir"] = os.path.join(folder, "results")
        train_cnn.main(config)

        assert os.path.exists(config["save_path"])
        predictor = ConditionPredictor(config["save_path"])
        print("predictor loads, temperature", predictor.temperature)



def main():
    tests = [test_cnn_shapes, test_cnn_training_runs]
    for test in tests:
        print(f"\n--- {test.__name__}")
        test()
    print(f"\nAll {len(tests)} CNN checks passed")


if __name__ == "__main__":
    main()
