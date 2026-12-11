"""Trains the condition CNN on real listing photos plus the furniture photos, with the same code as train_cnn.py."""

import sys

import train_cnn

CONFIG = dict(train_cnn.CONFIG)
CONFIG.update({
    "csv_path": "data/cnn_images_combined.csv",
    "save_path": "models/condition_cnn_listings.pt",   # new file, so the first model stays as it is
    "results_dir": "results/cnn_listings",
    "batch_size": 64,
    "epochs": 40,              # many more photos per epoch than before, so fewer epochs are needed
    "patience": 8,
    "lr_patience": 3,
    "workers": 4,
})


if __name__ == "__main__":
    # python train_cnn_listings.py augment, trains a second model with augmentation
    if len(sys.argv) > 1 and sys.argv[1] == "augment":
        CONFIG["augment"] = True
        CONFIG["save_path"] = "models/condition_cnn_listings_augment.pt"
        CONFIG["results_dir"] = "results/cnn_listings_augment"
    # python train_cnn_listings.py clean, trains only on listings with clear labels
    if len(sys.argv) > 1 and sys.argv[1] == "clean":
        CONFIG["csv_path"] = "data/cnn_images_clean.csv"
        CONFIG["save_path"] = "models/condition_cnn_listings_clean.pt"
        CONFIG["results_dir"] = "results/cnn_listings_clean"
    # python train_cnn_listings.py 32, trains a wider model with 32 filters in the first block
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        CONFIG["width"] = int(sys.argv[1])
        CONFIG["save_path"] = "models/condition_cnn_listings_w" + sys.argv[1] + ".pt"
        CONFIG["results_dir"] = "results/cnn_listings_w" + sys.argv[1]
    train_cnn.main(CONFIG)
