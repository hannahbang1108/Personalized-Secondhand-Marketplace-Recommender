import io
import json
import math

import pytest

import constraints
from constraints import filter_listings, geocode, miles_between
from schema import Buyer, Listing, ITEMS_BY_CATEGORY

# every test buyer lives in downtown Boston
HOME = (42.36, -71.06)
ALL_ITEMS = {item: category
             for category, items in ITEMS_BY_CATEGORY.items()
             for item in items}


# the point this many miles north of HOME
def north(miles):
    return (HOME[0] + miles / 69.09, HOME[1])


def east(miles):
    return (HOME[0], HOME[1] + miles / (69.09 * math.cos(math.radians(HOME[0]))))


def make_listing(item="desk", price=50.0, at=HOME):
    fields = {
        "listing_id": "L_test", "title": item, "item": item, "category": ALL_ITEMS[item],
        "condition": "good", "seller_feedback_percent": 99.0, "seller_review_count": 100,
        "business_seller": False, "returns_accepted": False, "brand_tier": "unbranded",
        "mentions_damage": False, "image_urls": [], "price": price,
        "latitude": at[0], "longitude": at[1],
    }
    return Listing(**fields)


def make_buyer(budget=1000.0, transport=("car",), items=("desk",)):
    return Buyer(buyer_id="U_test", name="Test", priorities={"condition": 3, "seller_trust": 3, "brand": 3},
                 transport=list(transport), budget=budget,
                 shopping_list=[{"item": i, "category": ALL_ITEMS[i]} for i in items],
                 home_latitude=HOME[0], home_longitude=HOME[1], trip_miles=50.0)


# Runs the filter on one listing and says whether it was kept.
def is_kept(listing, trip_miles=100, **buyer_settings):
    buyer = make_buyer(**buyer_settings)
    return filter_listings(buyer, HOME, trip_miles, [listing])["desk"] == [listing]


# Makes the geocoder return these matches without going online.
def fake_census(monkeypatch, matches):
    body = json.dumps({"result": {"addressMatches": matches}}).encode()
    monkeypatch.setattr(constraints.urllib.request, "urlopen",
                        lambda url, timeout: io.BytesIO(body))


@pytest.mark.parametrize("start, end, miles", [
    ((42, -71), (42, -71), 0),                         # same point
    ((42, -71), (43, -71), 69.09),                     # one degree of latitude
    ((60, 0), (60, 1), 69.09 / 2),                     # longitude shrinks by cos(latitude)
    ((42.3601, -71.0589), (41.8240, -71.4128), 41),    # Boston to Providence
])
def test_miles_between_known_points(start, end, miles):
    assert miles_between(*start, *end) == pytest.approx(miles, abs=1)


@pytest.mark.parametrize("matches, expected", [
    # the census calls longitude x and latitude y
    ([{"matchedAddress": "1 CITY HALL SQ", "coordinates": {"x": -71.06, "y": 42.36}}],
     ("1 CITY HALL SQ", 42.36, -71.06)),
    ([], None),    # address not found
])
def test_geocode_reads_census_response(monkeypatch, matches, expected):
    fake_census(monkeypatch, matches)
    assert geocode("any address") == expected


@pytest.mark.parametrize("price, kept", [(100, True), (100.01, False)])
def test_price_must_be_within_budget(price, kept):
    assert is_kept(make_listing(price=price), budget=100) == kept


# the trip limit covers there AND back, so a 5 mile pickup is a 10 mile trip
@pytest.mark.parametrize("trip_miles, kept", [(10.1, True), (9.9, False)])
def test_round_trip_must_fit_trip_limit(trip_miles, kept):
    assert is_kept(make_listing(at=north(5)), trip_miles=trip_miles) == kept


@pytest.mark.parametrize("transport, miles, kept", [
    (["walk"], 2.9, True),
    (["walk"], 3.1, False),
    (["transit"], 9.9, True),
    (["transit"], 10.1, False),
    (["car"], 40, True),              # car is only limited by the trip limit
    (["walk", "transit"], 8, True),   # the most generous mode wins
    ([], 0, True),                    # no transport still reaches a listing at home
    ([], 1, False),
])
def test_transport_limits_how_far_a_pickup_can_be(transport, miles, kept):
    assert is_kept(make_listing(at=east(miles)), transport=transport) == kept


# app.py relies on every shopping list item staying a key, even with no matches
def test_listings_are_grouped_by_shopping_list_item():
    desk, sofa, tv = make_listing("desk"), make_listing("sofa"), make_listing("tv")
    buyer = make_buyer(items=["desk", "sofa", "rug"])
    result = filter_listings(buyer, HOME, 100, [desk, sofa, tv])
    assert result == {"desk": [desk], "sofa": [sofa], "rug": []}