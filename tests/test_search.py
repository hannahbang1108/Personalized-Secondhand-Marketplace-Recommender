import itertools
import random

import pytest

from schema import Buyer, Listing, ITEMS_BY_CATEGORY
from search import (energy, first_choice_hill_climbing, get_random_neighbor,
                    limit_violation, make_problem, shortest_distance,
                    simulated_annealing, solve)

# every test buyer lives in downtown Boston
HOME = (42.36, -71.06)
ALL_ITEMS = {item: category
             for category, items in ITEMS_BY_CATEGORY.items()
             for item in items}


# a point this many miles from HOME (negative goes the other way)
def away(miles):
    return (HOME[0] + miles / 69.09, HOME[1])


def make_listing(item="desk", price=50.0, condition="good", at=HOME):
    fields = {
        "listing_id": "L_test", "title": item, "item": item, "category": ALL_ITEMS[item],
        "condition": condition, "seller_feedback_percent": 99.0, "seller_review_count": 100,
        "business_seller": False, "returns_accepted": False, "brand_tier": "unbranded",
        "mentions_damage": False, "image_urls": [], "price": price,
        "latitude": at[0], "longitude": at[1],
    }
    return Listing(**fields)


def make_buyer(budget, items):
    return Buyer(buyer_id="U_test", name="Test", priorities={"condition": 3, "seller_trust": 3, "brand": 3},
                 transport=["car"], budget=budget,
                 shopping_list=[{"item": i, "category": ALL_ITEMS[i]} for i in items],
                 home_latitude=HOME[0], home_longitude=HOME[1], trip_miles=50.0)


# same random choices on every run
@pytest.fixture(autouse=True)
def seed():
    random.seed(0)


def problem_for(candidates, budget=1000.0, trip_limit=40.0):
    buyer = make_buyer(budget=budget, items=list(candidates))
    return make_problem(buyer, HOME, trip_limit, candidates)


# Two items, each with three listings that win on one thing:
#   0: like new, $100, 10 mi (best match)
#   1: fair,     $20,   8 mi (cheapest)
#   2: good,     $60,   2 mi (closest)
def tradeoff_problem(price_weight=1.0, trip_weight=1.0, **limits):
    candidates = {item: [make_listing(item, 100, "like_new", away(10)),
                         make_listing(item, 20, "fair", away(8)),
                         make_listing(item, 60, "good", away(2))]
                  for item in ["desk", "sofa"]}
    problem = problem_for(candidates, **limits)
    problem["price_weight"], problem["trip_weight"] = price_weight, trip_weight
    return problem


def all_states(problem):
    return itertools.product(*(range(len(options)) for options in problem["listings_by_item"]))


# setting up the problem

def test_match_price_and_trip_are_scaled_to_0_to_1():
    problem = tradeoff_problem()
    assert problem["match_scores"][0] == pytest.approx([1, 0, 0.5])
    assert (problem["price_floor"], problem["price_spread"]) == (40, 160)
    assert problem["trip_floor"] == pytest.approx(4)
    assert problem["trip_range"] == pytest.approx(36)


# one listing per item would otherwise divide by zero
def test_identical_choices_use_fallback_values():
    problem = problem_for({"desk": [make_listing(at=away(5))]}, trip_limit=9)
    assert problem["match_scores"] == [[0.5]]
    assert problem["price_spread"] == 1
    assert problem["trip_range"] == 1


# routes

# pickups in the same direction share one road, opposite directions mean going out twice
@pytest.mark.parametrize("stops, miles", [
    ([away(3)], 6),
    ([away(3), away(3)], 6),
    ([away(3), away(-3)], 12),
])
def test_route_length_in_miles(stops, miles):
    items = ["desk", "sofa", "rug"][:len(stops)]
    problem = problem_for({item: [make_listing(item, at=stop)] for item, stop in zip(items, stops)})
    assert shortest_distance(problem, (0,) * len(stops))[0] == pytest.approx(miles)


# pickups 1, 3 and 2 miles out: going 3, then 1, then 2 would be 8 miles, but out-and-back in order is 6
def test_picks_the_shortest_pickup_order():
    problem = problem_for({"desk": [make_listing("desk", at=away(1))],
                           "sofa": [make_listing("sofa", at=away(3))],
                           "rug": [make_listing("rug", at=away(2))]})
    assert shortest_distance(problem, (0, 0, 0))[0] == pytest.approx(6)


def test_route_is_cached():
    problem = tradeoff_problem()
    assert shortest_distance(problem, (0, 1)) is shortest_distance(problem, (0, 1))
    

# limits and energy

# state (0, 0) costs $200 and is a 20 mi trip
@pytest.mark.parametrize("budget, trip_limit, overage", [
    (200, 40, 0),                  # exactly on budget is allowed
    (160, 16, 40 / 160 + 4 / 16),  # over both, as a share of each limit
])
def test_limit_violation(budget, trip_limit, overage):
    problem = tradeoff_problem(budget=budget, trip_limit=trip_limit)
    assert limit_violation(problem, (0, 0)) == pytest.approx(overage)


def test_energy_matches_hand_calculation():
    # match = 1 + 1, price share = 1, trip share = (20 - 4) / 36
    assert energy(tradeoff_problem(), (0, 0)) == pytest.approx(-2 + 2 * (1 + 16 / 36))


# neighbors

# every other listing of every item is reachable, and the state itself never is
def test_neighbor_can_reach_every_other_listing():
    problem = tradeoff_problem()
    neighbors = {get_random_neighbor(problem, (1, 1)) for _ in range(200)}
    assert neighbors == {(0, 1), (2, 1), (1, 0), (1, 2)}


def test_neighbor_is_unchanged_when_nothing_can_swap():
    problem = problem_for({"desk": [make_listing()]})
    assert get_random_neighbor(problem, (0,)) == (0,)


# hill climbing

def test_hill_climbing_starts_with_cheapest_listings():
    assert first_choice_hill_climbing(tradeoff_problem()) == (1, 1)


# the cheapest desk is too far, so it has to switch
def test_hill_climbing_fixes_an_over_limit_start():
    problem = problem_for({"desk": [make_listing(price=10, at=away(30)),
                                    make_listing(price=20, at=away(5))]}, trip_limit=20)
    assert first_choice_hill_climbing(problem) == (1,)


# the cheap start is over the trip limit and no single swap helps (the farther pickup sets the trip),
# so only a random restart can reach the two near listings
def test_hill_climbing_restarts_when_stuck():
    problem = problem_for({item: [make_listing(item, 10, at=away(20)), make_listing(item, 20, at=away(2))]
                           for item in ["desk", "sofa"]}, trip_limit=10)
    assert first_choice_hill_climbing(problem, restarts=0) is None
    assert first_choice_hill_climbing(problem) == (1, 1)


@pytest.mark.parametrize("limits", [{"budget": 30}, {"trip_limit": 3}])
def test_no_answer_when_nothing_fits(limits):
    problem = tradeoff_problem(**limits)
    assert first_choice_hill_climbing(problem) is None
    assert solve(problem) is None


# annealing and solve

@pytest.mark.parametrize("price_weight, trip_weight, expected", [
    (0, 0, (0, 0)),  # best match
    (2, 0, (1, 1)),  # cheapest
    (0, 2, (2, 2)),  # closest
])
def test_sliders_change_the_recommendation(price_weight, trip_weight, expected):
    assert solve(tradeoff_problem(price_weight, trip_weight), d=0.999) == expected


# best match is over each limit, even with both sliders off
@pytest.mark.parametrize("limits", [{"budget": 150}, {"trip_limit": 17}])
def test_limits_override_the_sliders(limits):
    problem = tradeoff_problem(0, 0, **limits)
    best = solve(problem, d=0.999)
    assert limit_violation(problem, best) == 0
    assert best != (0, 0)


def test_annealing_never_returns_worse_than_its_start():
    problem = tradeoff_problem()
    # very hot and short, so it wanders
    best = simulated_annealing(problem, (2, 2), T=100, d=0.8)
    assert energy(problem, best) <= energy(problem, (2, 2))


def test_same_seed_gives_same_answer():
    random.seed(5)
    first = solve(tradeoff_problem(), d=0.999)
    random.seed(5)
    assert solve(tradeoff_problem(), d=0.999) == first


# True if single swaps can get between any two states that fit the limits.
def feasible_states_are_connected(problem):
    unvisited = {s for s in all_states(problem) if limit_violation(problem, s) == 0}
    stack = [unvisited.pop()] if unvisited else []
    while stack:
        state = stack.pop()
        swaps = {s for s in unvisited if sum(a != b for a, b in zip(s, state)) == 1}
        unvisited -= swaps
        stack += swaps
    return not unvisited


# compare against trying every combination on small random problems
@pytest.mark.parametrize("seed_number", range(12))
def test_solve_against_exhaustive_search(seed_number):
    rng = random.Random(seed_number)
    candidates = {item: [make_listing(item, rng.uniform(10, 100),
                                      rng.choice(["fair", "good", "like_new"]),
                                      (HOME[0] + rng.uniform(-0.1, 0.1),
                                       HOME[1] + rng.uniform(-0.1, 0.1)))
                         for _ in range(4)]
                  for item in ["desk", "sofa", "rug"]}
    problem = problem_for(candidates, budget=180, trip_limit=30)
    feasible = [s for s in all_states(problem) if limit_violation(problem, s) == 0]

    best = solve(problem, d=0.999)

    if not feasible:
        assert best is None
        return
    assert best in feasible
    # the exact best is only expected when annealing can reach every feasible state
    if feasible_states_are_connected(problem):
        assert energy(problem, best) == pytest.approx(min(energy(problem, s) for s in feasible))


# Known limitation: every single swap between the two good pairs breaks the trip limit.
@pytest.mark.xfail(strict=True, reason="annealing can't cross over-limit states")
def test_solve_reaches_better_pair_across_town():
    candidates = {item: [make_listing(item, 10, "fair", away(5)),
                         make_listing(item, 50, "like_new", away(-5))]
                  for item in ["desk", "sofa"]}
    problem = problem_for(candidates, trip_limit=15)
    problem["price_weight"] = problem["trip_weight"] = 0
    assert solve(problem, d=0.999) == (1, 1)