import os
import random
import urllib.error

import streamlit as st

from condition_cnn import check_photo_qual, open_photo
from constraints import geocode, filter_listings, load_listings, miles_between
from match_scores import NN_PATH, condition_text, get_models
from prepare_cnn_data import load_image
from schema import Buyer, CONDITIONS, ITEMS_BY_CATEGORY, TRANSPORT_MODES, PRIORITIES
from search import make_problem, shortest_distance, solve

ALL_ITEMS = {item: category
             for category, items in ITEMS_BY_CATEGORY.items()
             for item in items}
MAX_ITEMS = 5  # the pickup route tries every order, so more items freezes the app
# the neural network option only appears once train_nn.py has saved the ensemble
MODELS = ["gp", "nn"] if os.path.exists(NN_PATH) else ["gp"]
MODEL_NAMES = {"gp": "Gaussian process", "nn": "Neural network"}
# listing files the app can search, the real listings are only on our own computers
LISTING_FILES = {"Mock listings (no photos)": "data/listings.json",
                 "Demo furniture listings with photos": "data/demo_listings.json"}
if os.path.exists("data/real_listings.json"):
    LISTING_FILES["Real Boston listings"] = "data/real_listings.json"

st.set_page_config(page_title="Secondhand Recommender")


# Loads the listings once and reuses them on every rerun of the page.
@st.cache_data
def get_listings(path):
    return load_listings(path)


def show_photo(listing):
    """First photo of the listing, or a note when there is none."""
    if len(listing.image_urls) == 0:
        st.caption("Image not available")
        return
    photo = listing.image_urls[0]
    if not photo.startswith("http") and not os.path.exists(photo):
        st.caption("Image not available")
        return
    st.image(photo, width=250)


st.title("Secondhand Marketplace Recommender")

# Lets anyone try the condition CNN on one photo, from a link or a file.
with st.sidebar:
    st.header("Check a furniture photo")
    st.caption("The CNN guesses the condition from one photo. "
               "Try a photo from demo/photos in the repo, or a link to a furniture photo.")
    photo_url = st.text_input("Photo link", placeholder="https://...").strip()
    photo_file = st.file_uploader("Or upload a photo", type=["jpg", "jpeg", "png", "webp"])
    if photo_url or photo_file is not None:
        gp, cnn = get_models()
        photo = None
        try:
            if photo_file is not None:
                photo = load_image(photo_file)
            else:
                photo = open_photo(photo_url)
        except Exception:
            st.error("Couldn't open that photo. Check the link, it should end in an image file.")
        if photo is not None and cnn is None:
            st.error("The CNN weights are missing from models/.")
        elif photo is not None:
            st.image(photo)
            good_enough, reason = check_photo_qual(photo)
            if not good_enough:
                st.warning(f"The app would skip this photo for a listing: {reason}.")
            probabilities = cnn.photo_probs(photo)
            top = int(probabilities.argmax())
            st.write(f"**CNN guess: {CONDITIONS[top].replace('_', ' ')}** "
                     f"({probabilities[top]:.0%})")
            for name, chance in zip(CONDITIONS, probabilities):
                st.progress(float(chance), text=f"{name.replace('_', ' ')} {chance:.0%}")

with st.form("onboarding"):
    listing_choice = st.radio("Which listings should we search?", list(LISTING_FILES),
                              help="The demo listings are furniture only, try a desk, "
                                   "dresser and dining table.")
    name = st.text_input("Your name").strip()
    budget = st.number_input("Total budget for everything ($)", min_value=1.0,
                             value=None, step=10.0)
    transport = st.multiselect("Which modes of transportation can you use?",
                               TRANSPORT_MODES)
    address = st.text_input("Home address", placeholder="360 Huntington Ave, Boston, MA",
                            help="Sent to the US Census geocoder to find your location.").strip()
    trip_miles = st.number_input("Most miles you'd travel in total for one pickup trip "
                                 "(leaving from and returning home)",
                                 min_value=0.1, value=None)
    items = st.multiselect(f"What's on your shopping list? (up to {MAX_ITEMS} items)",
                           list(ALL_ITEMS), max_selections=MAX_ITEMS)

    # used by the matching model (step 3)
    st.markdown("**How much does each of these matter to you?** "
                "1 = doesn't matter, 5 = matters a lot")
    priorities = {p: st.radio(p.replace("_", " ").capitalize(), [1, 2, 3, 4, 5],
                              index=None, horizontal=True)
                  for p in PRIORITIES}

    submitted = st.form_submit_button("Find listings", type="primary")

if submitted:
    errors = []
    if not name:
        errors.append("Please enter your name.")
    if budget is None:
        errors.append("Please enter your budget.")
    if not transport:
        errors.append("Please pick at least one mode of transportation.")
    if not address:
        errors.append("Please enter your address.")
    if trip_miles is None:
        errors.append("Please enter a trip limit.")
    if not items:
        errors.append("Please pick at least one item.")
    if None in priorities.values():
        errors.append("Please rate all three priorities.")

    match = None
    if address:
        try:
            with st.spinner("Looking up your address..."):
                match = geocode(address)
            if match is None:
                errors.append("Couldn't find that address. Check the spelling "
                              "and include the city and state.")
        except (urllib.error.URLError, TimeoutError, ValueError):
            errors.append("Couldn't reach the address lookup. Please try again.")

    if errors:
        st.session_state.pop("results", None)
        for error in errors:
            st.error(error)
    else:
        matched_address, latitude, longitude = match
        buyer = Buyer(buyer_id="U_live", name=name, priorities=priorities,
                      transport=transport, budget=budget,
                      shopping_list=[{"item": i, "category": ALL_ITEMS[i]} for i in items],
                      home_latitude=latitude, home_longitude=longitude,
                      trip_miles=trip_miles)
        with st.spinner("Scoring listings..."):
            candidates = filter_listings(buyer, (latitude, longitude), trip_miles,
                                        get_listings(LISTING_FILES[listing_choice]))
            # search over the items that have at least one listing
            found = {item: options for item, options in candidates.items() if options}
            st.session_state.results = {
                "buyer": buyer,
                "matched_address": matched_address,
                "trip_miles": trip_miles,
                "candidates": candidates,
                # built once per submit for each model, so the route cache survives
                # slider changes and switching models doesn't rescore anything
                "problems": ({model: make_problem(buyer, (latitude, longitude), trip_miles, found, model)
                              for model in MODELS} if found else None),
            }

if "results" in st.session_state:
    results = st.session_state.results
    buyer = results["buyer"]
    st.header(f"Hi {buyer.name}!")
    st.caption(f"Pickups from {results['matched_address']} · "
               f"Budget ${buyer.budget:,.2f} · Trip limit {results['trip_miles']:g} miles")

    st.subheader("Listings that fit your limits")
    for item, options in results["candidates"].items():
        st.write(f"**{item}**: {len(options)} listings")

    missing = [item for item, options in results["candidates"].items() if not options]
    if missing:
        st.warning(f"No listings left for: {', '.join(missing)}. "
                   "Try raising your trip limit or your budget.")

    problems = results["problems"]
    if problems is not None:
        home = (buyer.home_latitude, buyer.home_longitude)

        # the toggle lives outside the form, so switching reruns the search right away
        model = "gp"
        if len(problems) > 1:
            st.subheader("Which matching model?")
            model = st.radio("Matching model", list(problems), horizontal=True,
                             format_func=MODEL_NAMES.get,
                             help="Both predict how much you'd like each listing from your "
                                  "three priorities. The search then uses those scores.")
        problem = problems[model]

        st.subheader("What should the search favor?")
        # sliders live outside the form, so moving one reruns the page right away
        # whole-number 0-10 sliders; dividing by 5 gives weights from 0 to 2 (5 = weight 1.0)
        price_importance = st.slider(
            "Price", 0, 10, 5,
            help="Higher = the search works harder to keep the total price down.")
        trip_importance = st.slider(
            "Trip distance", 0, 10, 5,
            help="Higher = the search works harder to keep the pickup loop short.")
        problem["price_weight"] = price_importance / 5
        problem["trip_weight"] = trip_importance / 5

        # the search is random; seeding makes the same slider values give the same answer
        random.seed(0)
        with st.spinner("Searching for the best combination..."):
            best = solve(problem)

        if best is None:
            st.error("Couldn't find a combination that fits both your budget "
                     "and your trip limit. Try raising either one.")
        else:
            miles, order = shortest_distance(problem, best)
            total_price = sum(problem["prices"][i][j] for i, j in enumerate(best))

            st.subheader("Your best combination")
            col1, col2 = st.columns(2)
            col1.metric("Total price", f"${total_price:,.2f}",
                        f"${buyer.budget - total_price:,.2f} under budget",
                        delta_color="off")
            col2.metric("Pickup trip", f"{miles:.1f} mi",
                        f"{results['trip_miles'] - miles:.1f} mi under limit",
                        delta_color="off")

            for item_num, listing_num in enumerate(best):
                listing = problem["listings_by_item"][item_num][listing_num]
                away = miles_between(*home, listing.latitude, listing.longitude)
                with st.container(border=True):
                    st.markdown(f"**{problem['item_names'][item_num].capitalize()}:** "
                                f"{listing.title}")
                    show_photo(listing)
                    st.write(f"${listing.price:,.2f} · "
                             f"{condition_text(listing)} · "
                             f"{away:.1f} mi from home")
                    st.caption(f"Pickup location: {listing.latitude:.4f}, {listing.longitude:.4f}")
                    st.caption(f"Seller {listing.seller_feedback_percent:g}% positive "
                               f"({listing.seller_review_count:,} reviews) · "
                               f"{'returns accepted' if listing.returns_accepted else 'no returns'} · "
                               f"{model.upper()} match score "
                               f"{problem['match_scores'][item_num][listing_num]:.2f}")
                    if listing.listing_url:
                        st.markdown(f"[View listing]({listing.listing_url})")

            route = " → ".join(["Home"] + [problem["item_names"][i] for i in order] + ["Home"])
            st.write(f"**Suggested pickup order:** {route}")