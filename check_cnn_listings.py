"""Checks the condition CNN on real listing photos, against the condition the seller gave."""

import csv
import json
import os

import numpy as np

from condition_cnn import CNN_CATEGORIES, ConditionPredictor, check_photo_qual, mix_with_seller, open_photo
from constraints import load_listings
from schema import CONDITIONS


CONFIG = {
    "listings_path": "data/real_listings.json",
    "weights_path": "models/condition_cnn_listings_clean.pt",
    # one row per photo, so a stopped run can carry on where it left off
    "photo_csv": "data/raw/cnn_check/photos_clean.csv",
    # CNN condition per listing, read by the match score code so the app does not download photos again
    "conditions_path": "data/photo_conditions.json",
    "results_path": "results/cnn_real_compare/listings_clean.json",
    "test_answer_rate": 0.11,   # share of test photos the CNN answered, from the CNN training results
}

PHOTO_COLUMNS = ["listing_id", "photo_num", "status", "p_fair", "p_good", "p_like_new"]


def read_photo_rows(photo_csv):
    """Photo rows saved so far, grouped by listing."""
    rows_by_listing = {}
    if not os.path.exists(photo_csv):
        return rows_by_listing
    with open(photo_csv, newline="") as f:
        for row in csv.DictReader(f):
            rows_by_listing.setdefault(row["listing_id"], []).append(row)
    return rows_by_listing


def check_photos(listings, predictor, photo_csv):
    """Downloads every photo, runs the quality check and the CNN, and saves one row per photo."""
    os.makedirs(os.path.dirname(photo_csv), exist_ok=True)
    done = read_photo_rows(photo_csv)
    new_file = not os.path.exists(photo_csv)

    with open(photo_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PHOTO_COLUMNS)
        if new_file:
            writer.writeheader()
        for count, listing in enumerate(listings, start=1):
            if listing.listing_id in done:
                continue
            for photo_num, url in enumerate(listing.image_urls):
                row = {"listing_id": listing.listing_id, "photo_num": photo_num,
                       "p_fair": "", "p_good": "", "p_like_new": ""}
                try:
                    photo = open_photo(url)
                except Exception:
                    row["status"] = "download failed"
                    writer.writerow(row)
                    continue
                good_enough, reason = check_photo_qual(photo)
                row["status"] = reason
                if good_enough:
                    probabilities = predictor.photo_probs(photo)
                    row["p_fair"], row["p_good"], row["p_like_new"] = [round(float(p), 4) for p in probabilities]
                writer.writerow(row)
            f.flush()
            if count % 50 == 0:
                print(f"  {count} of {len(listings)} listings done")


def listing_results(listings, rows_by_listing, threshold):
    """For each listing, the average probabilities over its usable photos and whether the CNN answers."""
    results = []
    for listing in listings:
        all_probabilities = []
        for row in rows_by_listing.get(listing.listing_id, []):
            if row["status"] == "ok":
                all_probabilities.append([float(row["p_fair"]), float(row["p_good"]), float(row["p_like_new"])])

        result = {"listing_id": listing.listing_id, "stated": listing.condition,
                  "damage": listing.mentions_damage, "probabilities": None,
                  "cnn_label": None, "answered": False}
        if len(all_probabilities) > 0:
            average = np.mean(all_probabilities, axis=0)
            result["probabilities"] = average
            result["cnn_label"] = CONDITIONS[int(np.argmax(average))]
            result["answered"] = bool(average.max() >= threshold)
        results.append(result)
    return results


def save_conditions(results, path):
    """Same answer the predictor gives, saved so the app can look it up."""
    conditions = {}
    for result in results:
        stated_score = CONDITIONS.index(result["stated"]) / (len(CONDITIONS) - 1)
        if result["probabilities"] is not None:
            conditions[result["listing_id"]] = mix_with_seller(result["probabilities"], result["stated"])
        else:
            conditions[result["listing_id"]] = {"condition_score": stated_score,
                                                "source": "stated", "probabilities": None}
    with open(path, "w") as f:
        json.dump(conditions, f, indent=1)


def conf_table(results):
    """Counts with the sellers condition as rows and the CNN label as columns."""
    table = [[0, 0, 0] for _ in CONDITIONS]
    for result in results:
        table[CONDITIONS.index(result["stated"])][CONDITIONS.index(result["cnn_label"])] += 1
    return table


def agreement(results):
    """Share where the CNN label equals the sellers condition, and share that is two steps off."""
    if len(results) == 0:
        return 0.0, 0.0
    same = 0
    far_off = 0
    for result in results:
        gap = abs(CONDITIONS.index(result["stated"]) - CONDITIONS.index(result["cnn_label"]))
        if gap == 0:
            same += 1
        if gap == 2:
            far_off += 1
    return same / len(results), far_off / len(results)


def mean_score(results):
    """Average CNN condition score, fair counts 0, good 0.5, like new 1."""
    if len(results) == 0:
        return None
    scores = [0.5 * r["probabilities"][1] + 1.0 * r["probabilities"][2] for r in results]
    return round(float(np.mean(scores)), 3)


def summarize(listings, rows_by_listing, results, config):
    """All the numbers for the report in one dictionary."""
    all_rows = [row for listing in listings for row in rows_by_listing.get(listing.listing_id, [])]
    status_counts = {}
    for row in all_rows:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1

    with_photo = [r for r in results if r["probabilities"] is not None]
    answered = [r for r in results if r["answered"]]
    same_all, far_all = agreement(with_photo)
    same_answered, far_answered = agreement(answered)

    # guessing the most common seller condition every time, to compare with
    stated_counts = [sum(1 for r in answered if r["stated"] == c) for c in CONDITIONS]
    most_common_share = max(stated_counts) / len(answered) if len(answered) > 0 else 0.0

    return {
        "furniture listings": len(results),
        "photos": len(all_rows),
        "photo check results": status_counts,
        "listings with a usable photo": len(with_photo),
        "listings the CNN answered": len(answered),
        "answer rate": round(len(answered) / len(results), 3),
        "answer rate on test photos": config["test_answer_rate"],
        "agreement with seller, answered": round(same_answered, 3),
        "two steps off, answered": round(far_answered, 3),
        "agreement with seller, all with a photo": round(same_all, 3),
        "two steps off, all with a photo": round(far_all, 3),
        "always guessing the most common seller condition": round(most_common_share, 3),
        "table rows seller, columns CNN, order fair good like_new": conf_table(answered),
        "mean CNN score by seller condition": {c: mean_score([r for r in with_photo if r["stated"] == c])
                                               for c in CONDITIONS},
        "mean CNN score, damage mentioned": mean_score([r for r in with_photo if r["damage"]]),
        "mean CNN score, no damage mentioned": mean_score([r for r in with_photo if not r["damage"]]),
    }


def print_summary(summary):
    for name, value in summary.items():
        if name.startswith("table"):
            print(name)
            for condition, row in zip(CONDITIONS, value):
                print(f"  {condition:>9}  {row}")
        else:
            print(f"{name}: {value}")


def main(config):
    listings = load_listings(config["listings_path"])
    furniture = [listing for listing in listings if listing.category in CNN_CATEGORIES]
    predictor = ConditionPredictor(config["weights_path"])
    print(f"{len(furniture)} furniture listings, {sum(len(l.image_urls) for l in furniture)} photos")

    check_photos(furniture, predictor, config["photo_csv"])
    rows_by_listing = read_photo_rows(config["photo_csv"])
    results = listing_results(furniture, rows_by_listing, predictor.threshold)
    save_conditions(results, config["conditions_path"])

    summary = summarize(furniture, rows_by_listing, results, config)
    os.makedirs(os.path.dirname(config["results_path"]), exist_ok=True)
    with open(config["results_path"], "w") as f:
        json.dump(summary, f, indent=2)
    print_summary(summary)


if __name__ == "__main__":
    main(CONFIG)
