import numpy as np
import pytest

from schema import (BRAND_TIERS, CONDITIONS, LISTING_FEATURE_NAMES,
                    Listing, listing_to_features)


def make_listing(**changes):
    fields = {
        "listing_id": "L_test", "title": "desk", "item": "desk", "category": "furniture",
        "condition": "good", "seller_feedback_percent": 99.0, "seller_review_count": 100,
        "business_seller": False, "returns_accepted": False, "brand_tier": "unbranded",
        "mentions_damage": False, "image_urls": [], "price": 50.0,
        "latitude": 42.36, "longitude": -71.06,
    }
    fields.update(changes)
    return Listing(**fields)


# Returns one named feature of a listing built with the given changes.
def feature(name, **changes):
    values = listing_to_features(make_listing(**changes))
    return values[LISTING_FEATURE_NAMES.index(name)]


def test_condition_goes_from_0_to_1():
    assert [feature("condition", condition=c) for c in CONDITIONS] == [0, 0.5, 1]


def test_negative_feedback_is_log_scaled():
    assert feature("seller_negative_feedback", seller_feedback_percent=100.0) == 0
    assert feature("seller_negative_feedback",
                   seller_feedback_percent=90.0) == pytest.approx(np.log(11))


def test_review_count_is_log_scaled():
    assert feature("seller_review_count", seller_review_count=0) == 0
    assert feature("seller_review_count",
                   seller_review_count=100) == pytest.approx(np.log(101) / 10)


# unbranded is the baseline, so all three brand features are 0
@pytest.mark.parametrize("tier", BRAND_TIERS)
def test_each_brand_tier_turns_on_only_its_own_feature(tier):
    brands = [feature(f"brand_{t}", brand_tier=tier) for t in ["budget", "mid", "premium"]]
    assert brands == [float(tier == t) for t in ["budget", "mid", "premium"]]


def test_price_and_location_are_not_features():
    cheap_and_near = make_listing(price=1, latitude=42.0, longitude=-71.0)
    pricey_and_far = make_listing(price=999, latitude=45.0, longitude=-75.0)
    assert np.array_equal(listing_to_features(cheap_and_near),
                          listing_to_features(pricey_and_far))