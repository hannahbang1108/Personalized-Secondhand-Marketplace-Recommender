import pytest

from mock_buyers import make_true_weights, true_score
from schema import Buyer, Listing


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


def make_buyer(priorities):
    return Buyer(buyer_id="U_test", name="Test", priorities=priorities,
                 transport=["car"], budget=1000.0,
                 shopping_list=[],
                 home_latitude=42.36, home_longitude=-71.06, trip_miles=50.0)


def score(listing, **priorities):
    ratings = {"condition": 3, "seller_trust": 3, "brand": 3, **priorities}
    return true_score(make_true_weights(make_buyer(priorities=ratings)), listing)


@pytest.mark.parametrize("worse, better", [
    ({"condition": "fair"}, {"condition": "like_new"}),
    ({"mentions_damage": True}, {"mentions_damage": False}),
    ({"seller_feedback_percent": 90.0}, {"seller_feedback_percent": 100.0}),
    ({"seller_review_count": 5}, {"seller_review_count": 5000}),
    ({"returns_accepted": False}, {"returns_accepted": True}),
    ({"brand_tier": "unbranded"}, {"brand_tier": "premium"}),
])
def test_better_listing_scores_higher(worse, better):
    assert score(make_listing(**better)) > score(make_listing(**worse))


def test_priorities_change_which_listing_wins():
    nice_but_unbranded = make_listing(condition="like_new")
    worn_but_premium = make_listing(condition="fair", brand_tier="premium")
    assert (score(nice_but_unbranded, condition=5, brand=1)
            > score(worn_but_premium, condition=5, brand=1))
    assert (score(worn_but_premium, condition=1, brand=5)
            > score(nice_but_unbranded, condition=1, brand=5))
