# Compares the search with a lowest-price baseline and with trying every combination.
import itertools
import json
import math
import random

from constraints import filter_listings, load_listings
from mock_buyers import true_score
from schema import Buyer
from search import (energy, limit_violation, make_problem, shortest_distance,
                    solve, total)

NUM_BUYERS = 60
# trying every combination gets slow past this many
MAX_COMBINATIONS = 50_000


# Returns the cheapest listing for each item, ignoring match score and distance.
def lowest_price(problem):
    return tuple(min(range(len(prices)), key=prices.__getitem__)
                 for prices in problem["prices"])


# Returns the lowest-energy state within both limits, or None if there isn't one.
def try_every_combination(problem):
    states = itertools.product(*(range(len(options)) for options in problem["listings_by_item"]))
    feasible = (state for state in states if limit_violation(problem, state) == 0)
    return min(feasible, key=lambda state: energy(problem, state), default=None)


# Returns the numbers we report for one buyer's chosen state.
# The match is graded with the buyer's true preferences.
def measure(problem, state, weights):
    chosen = [problem["listings_by_item"][i][j] for i, j in enumerate(state)]
    return {"true score (higher is better)": sum(true_score(weights, l) for l in chosen) / len(state),
            "total price ($)": total(problem["prices"], state),
            "trip (miles)": shortest_distance(problem, state)[0],
            "within limits (share)": float(limit_violation(problem, state) == 0)}


def main():
    listings = load_listings()
    with open("data/buyers.json") as f:
        buyers = [Buyer(**record) for record in json.load(f)]
    with open("data/true_weights.json") as f:
        true_weights = json.load(f)

    results = {"annealing": [], "lowest price": []}
    checked = matched = missed = 0
    for buyer in buyers:
        if len(results["annealing"]) == NUM_BUYERS:
            break
        home = (buyer.home_latitude, buyer.home_longitude)
        candidates = filter_listings(buyer, home, buyer.trip_miles, listings)
        # same as the app: items with no listings are left out
        candidates = {item: options for item, options in candidates.items() if options}
        if not candidates:
            continue
        problem = make_problem(buyer, home, buyer.trip_miles, candidates)
        random.seed(0)
        found = solve(problem)

        if math.prod(map(len, candidates.values())) <= MAX_COMBINATIONS:
            best = try_every_combination(problem)
            if best is not None:
                checked += 1
                if found is None:
                    missed += 1
                elif energy(problem, found) <= energy(problem, best) + 1e-9:
                    matched += 1

        if found is not None:
            weights = true_weights[buyer.buyer_id]
            results["annealing"].append(measure(problem, found, weights))
            results["lowest price"].append(measure(problem, lowest_price(problem), weights))

    count = len(results["annealing"])
    print(f"Averages over {count} buyers (match is graded with each buyer's true preferences)\n")
    print(f"{'':32}{'annealing':>12}{'lowest price':>14}")
    for name in results["annealing"][0]:
        a, b = (sum(row[name] for row in results[method]) / count
                for method in ["annealing", "lowest price"])
        print(f"{name:32}{a:12.2f}{b:14.2f}")

    print(f"\nTried every combination for {checked} buyers with an answer:")
    print(f"  annealing found the best one: {matched}")
    print(f"  annealing found a worse one:  {checked - matched - missed}")
    print(f"  annealing found none:         {missed}")


if __name__ == "__main__":
    main()