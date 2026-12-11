"""Makes a few demo furniture listings with real photos, so the app can show photos and run the CNN live."""

import csv
import json
import os

from prepare_cnn_data import load_image


CONFIG = {
    # test photos of the furniture age dataset, never used to train the CNN
    "source_dir": "data/raw/furniture_age/images/test",
    "photo_dir": "demo/photos",
    "photo_csv": "demo/photos.csv",
    "listings_path": "data/demo_listings.json",
    "max_side": 600,   # small files for the repo, still big enough for the photo quality check
}

# photo, condition the dataset gives it, then the listing, the seller's condition is sometimes
# different from the photo on purpose, to show what the CNN changes
DEMO = [
    {"photo": "newFurniture/u_1271691247_3196502611&fm_253&fmt_auto&app_138&f_JPEG.jpeg", "label": "like_new",
     "item": "desk", "title": "Walnut console desk with drawer", "condition": "like_new",
     "price": 120.0, "latitude": 42.3503, "longitude": -71.0810},
    {"photo": "oldFurniture/3538349q.jpg", "label": "fair",
     "item": "desk", "title": "Solid wood writing desk, two drawers", "condition": "good",
     "price": 95.0, "latitude": 42.3388, "longitude": -71.0765},
    {"photo": "newFurniture/cbu01.alicdn-21.jpeg", "label": "like_new",
     "item": "dresser", "title": "Light oak low dresser, four doors", "condition": "good",
     "price": 160.0, "latitude": 42.3467, "longitude": -71.0972},
    {"photo": "nearlyNewFurniture/1 (6).png", "label": "good",
     "item": "dresser", "title": "Tall five drawer dresser", "condition": "good",
     "price": 140.0, "latitude": 42.3327, "longitude": -71.1036},
    {"photo": "oldFurniture/5.jpg", "label": "fair",
     "item": "dresser", "title": "Vintage wooden cabinet dresser", "condition": "like_new",
     "price": 130.0, "latitude": 42.3318, "longitude": -71.1212},
    {"photo": "nearlyNewFurniture/1 (67).jpg", "label": "good",
     "item": "dining table", "title": "Wood dining table with glass top", "condition": "good",
     "price": 150.0, "latitude": 42.3539, "longitude": -71.1337},
    {"photo": "oldFurniture/Camera_XHS_17262188568831040g2sg30suu02so3q0g5nm50dd08olhha19230.jpg", "label": "fair",
     "item": "dining table", "title": "Round bistro table with two chairs", "condition": "good",
     "price": 110.0, "latitude": 42.3097, "longitude": -71.1151},
    {"photo": "newFurniture/img.alicdn-15.jpeg", "label": "like_new",
     "item": "coffee table", "title": "Modern walnut coffee table with drawer", "condition": "like_new",
     "price": 90.0, "latitude": 42.3736, "longitude": -71.1097},
    {"photo": "nearlyNewFurniture/1 (48).jpeg", "label": "good",
     "item": "bookshelf", "title": "Wave shaped wooden bookshelf", "condition": "like_new",
     "price": 85.0, "latitude": 42.3016, "longitude": -71.0676},
]


def save_photo(source_path, photo_path, max_side):
    """Shrinks the photo so its longest side is max_side, and saves it as a jpg."""
    photo = load_image(source_path)
    photo.thumbnail((max_side, max_side))
    photo.save(photo_path, quality=85)


def make_listing(number, entry, photo_path):
    """One listing in the same format as data/listings.json."""
    return {
        "listing_id": f"D{number:03d}",
        "title": entry["title"],
        "item": entry["item"],
        "category": "furniture",
        "condition": entry["condition"],
        "seller_feedback_percent": 98.0,
        "seller_review_count": 25,
        "business_seller": False,
        "returns_accepted": False,
        "brand_tier": "unbranded",
        "mentions_damage": False,
        "image_urls": [photo_path],
        "price": entry["price"],
        "latitude": entry["latitude"],
        "longitude": entry["longitude"],
    }


def main(config):
    os.makedirs(config["photo_dir"], exist_ok=True)
    listings = []
    rows = []
    for number, entry in enumerate(DEMO, start=1):
        photo_path = f"{config['photo_dir']}/demo_{number:02d}.jpg"
        save_photo(f"{config['source_dir']}/{entry['photo']}", photo_path, config["max_side"])
        listings.append(make_listing(number, entry, photo_path))
        rows.append({"photo": photo_path, "item": entry["item"],
                     "dataset_condition": entry["label"], "seller_condition": entry["condition"]})

    with open(config["listings_path"], "w") as f:
        json.dump(listings, f, indent=2)
    with open(config["photo_csv"], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["photo", "item", "dataset_condition", "seller_condition"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(listings)} listings to {config['listings_path']} and their photos to {config['photo_dir']}")


if __name__ == "__main__":
    main(CONFIG)
