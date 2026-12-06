"""Prepares the furniture age photos for the CNN, removes dupes, resizes them and writes a CSV."""

import csv
import hashlib
import os
import shutil

from PIL import Image, ImageOps


CONFIG = {
    "source_dir": "data/raw/furniture_age/images",
    "output_dir": "data/cnn_images",
    "csv_path": "data/cnn_images.csv",
    "size": 128,
    "splits": ["train", "val", "test"],
    "extensions": [".jpg", ".jpeg", ".png", ".webp", ".jfif"],
    "pad_color": (128, 128, 128),


    "labels": {
        "newFurniture": "like_new",
        "nearlyNewFurniture": "good",
        "oldFurniture": "fair",
    },
}


def load_image(path, pad_color=(128, 128, 128)):
    """Open a photo, fix its rotation, and return it as RGB image"""
    photo = Image.open(path)
    photo = ImageOps.exif_transpose(photo)

    # Transparent parts of a PNG would turn black, so putting the photo on gray instead
    if photo.mode in ["RGBA", "LA", "P"]:
        photo = photo.convert("RGBA")
        background = Image.new("RGBA", photo.size, pad_color + (255,))
        background.paste(photo, (0, 0), photo)
        photo = background

    return photo.convert("RGB")


def fit_in_square(photo, size=128, pad_color=(128, 128, 128)):
    """Shrink the photo to fit inside a size x size square and fill the rest with gray."""
    width, height = photo.size
    scale = size / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    photo = photo.resize((new_width, new_height), Image.LANCZOS)

    square = Image.new("RGB", (size, size), pad_color)
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    square.paste(photo, (left, top))
    return square


def find_files(config):
    """List every photo in the dataset with its split and condition."""
    all_files = []
    for split in config["splits"]:
        for folder, condition in config["labels"].items():
            folder_path = os.path.join(config["source_dir"], split, folder)
            for name in sorted(os.listdir(folder_path)):
                extension = os.path.splitext(name)[1].lower()
                if extension not in config["extensions"]:
                    print(f"Skipping {split}/{folder}/{name}: not an image")
                    continue
                all_files.append({
                    "path": os.path.join(folder_path, name).replace("\\", "/"),
                    "split": split,
                    "condition": condition,
                })
    return all_files


def file_fingerprint(path):
    """Two files with the same fingerprint have exactly the same bytes."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def remove_dupes(all_files):
    """Some photos appear more than once.
    Same photo with different conditions, the label is unreliable so drop all copies.
    Same photo in test and in train or val, keep only the test copy.
    Otherwise keep the first copy."""
    groups = {}
    for file in all_files:
        fingerprint = file_fingerprint(file["path"])
        if fingerprint not in groups:
            groups[fingerprint] = []
        groups[fingerprint].append(file)

    kept_files = []
    removed = []
    for copies in groups.values():
        if len(copies) == 1:
            kept_files.append(copies[0])
            continue

        conditions = set()
        for file in copies:
            conditions.add(file["condition"])

        if len(conditions) > 1:
            for file in copies:
                removed.append((file, "same photo has different conditions"))
            continue

        keep = copies[0]
        for file in copies:
            if file["split"] == "test":
                keep = file
                break

        kept_files.append(keep)
        for file in copies:
            if file is not keep:
                removed.append((file, "duplicate of " + keep["path"]))

    # Keep the original folder order so output file numbers stay stable
    kept_files.sort(key=lambda file: all_files.index(file))
    return kept_files, removed


def prep_furniture_age(files, config):
    """Resize each photo and save it. Returns one row per saved image for the CSV."""
    # start from an empty folder so old images do not mix in
    if os.path.exists(config["output_dir"]):
        shutil.rmtree(config["output_dir"])

    rows = []
    counts = {}
    for file in files:
        split = file["split"]
        condition = file["condition"]

        try:
            photo = load_image(file["path"], config["pad_color"])
        except Exception as error:
            print(f"Warning: could not read {file['path']} ({error}), skipping")
            continue
        photo = fit_in_square(photo, config["size"], config["pad_color"])

        key = (split, condition)
        counts[key] = counts.get(key, 0) + 1
        number = counts[key]

        save_folder = os.path.join(config["output_dir"], split, condition)
        os.makedirs(save_folder, exist_ok=True)
        save_name = f"furniture_age_{split}_{condition}_{number:04d}.jpg"
        photo.save(os.path.join(save_folder, save_name), quality=95)

        rows.append({
            "image_path": f"{config['output_dir']}/{split}/{condition}/{save_name}",
            "condition": condition,
            "source": "furniture_age",
            "split": split,
        })
    return rows


def save_csv(rows, csv_path):
    """One row per saved image, with its path, condition, source and split."""
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "condition", "source", "split"])
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows, removed, config):
    """Prints what was removed and how many images each split has."""
    print(f"\nRemoved {len(removed)} duplicate photos:")
    for file, reason in removed:
        print(f"  {file['path']}  ({reason})")

    print(f"\nSaved {len(rows)} images to {config['output_dir']}")
    for split in config["splits"]:
        counts = {}
        for condition in config["labels"].values():
            counts[condition] = 0
        for row in rows:
            if row["split"] == split:
                counts[row["condition"]] += 1
        print(f"  {split}: {counts}")
    print(f"CSV written to {config['csv_path']}")


def main(config):
    all_files = find_files(config)
    print(f"Found {len(all_files)} photos")
    kept_files, removed = remove_dupes(all_files)
    rows = prep_furniture_age(kept_files, config)
    save_csv(rows, config["csv_path"])
    print_summary(rows, removed, config)


if __name__ == "__main__":
    main(CONFIG)
