"""Match scores for the search, the sparse GP predicted rating for each listing, with the CNN condition for furniture."""

import json
import os

import numpy as np

from condition_cnn import ConditionPredictor
from gp_matching import load_sparse_gp
from nn_matching import NNEnsemble
from schema import CONDITIONS, buyer_to_features, listing_to_features


GP_PATH = "models/gp_sparse.npz"
CNN_PATH = "models/condition_cnn_listings_clean.pt"
NN_PATH = "models/nn_ensemble.pt"
# CNN answers saved ahead of time by the CNN check script, so photos are not downloaded again
CONDITIONS_PATH = "data/photo_conditions.json"

# False uses only the sellers condition, so the app can show the difference the CNN makes
USE_CNN = True

# loaded the first time they are needed, then reused
loaded_gp = None
loaded_cnn = None
loaded_nn = None
known_conditions = None


def get_models():
    """The sparse GP and the CNN, loaded once."""
    global loaded_gp, loaded_cnn
    if loaded_gp is None:
        loaded_gp = load_sparse_gp(GP_PATH)
    if loaded_cnn is None and os.path.exists(CNN_PATH):
        loaded_cnn = ConditionPredictor(CNN_PATH)
    return loaded_gp, loaded_cnn


def get_nn():
    """The neural network ensemble, loaded once."""
    global loaded_nn
    if loaded_nn is None:
        loaded_nn = NNEnsemble(NN_PATH)
    return loaded_nn


def condition_for(listing):
    """The CNN answer for a listing, from the saved file, from memory, or by running the CNN."""
    global known_conditions
    if known_conditions is None:
        known_conditions = {}
        if os.path.exists(CONDITIONS_PATH):
            with open(CONDITIONS_PATH) as f:
                known_conditions = json.load(f)
    if listing.listing_id in known_conditions:
        return known_conditions[listing.listing_id]
    gp, cnn = get_models()
    if cnn is None:
        return {"condition_score": None, "source": "stated", "probabilities": None}
    prediction = cnn.predict_listing(listing)
    # only listings with photos are slow to check, so only those are remembered
    if len(listing.image_urls) > 0:
        known_conditions[listing.listing_id] = prediction
    return prediction


def condition_text(listing, use_cnn=None):
    """Condition to show in the app, and whether it came from the photos or the seller."""
    if use_cnn is None:
        use_cnn = USE_CNN
    stated = listing.condition.replace("_", " ")
    if not use_cnn:
        return f"{stated} (from seller)"
    prediction = condition_for(listing)
    if prediction["source"] == "stated":
        return f"{stated} (from seller)"
    # older saved answers have no CNN probabilities of their own
    cnn_probabilities = prediction.get("cnn_probabilities", prediction["probabilities"])
    top = int(np.argmax(cnn_probabilities))
    from_photos = CONDITIONS[top].replace("_", " ")
    return f"photos say {from_photos} ({cnn_probabilities[top]:.0%}), seller says {stated}"


def condition_probs(listing):
    """Chance of fair, good and like new for a listing. Only the sellers condition when there is no CNN answer."""
    prediction = condition_for(listing)
    if prediction["source"] == "cnn":
        return np.array(prediction["probabilities"])
    seller = np.zeros(len(CONDITIONS))
    seller[CONDITIONS.index(listing.condition)] = 1.0
    return seller


def score_listings(buyer, listings, model="gp", use_cnn=None):
    """Predicted rating on the 1 to 5 scale and its variance for each listing, for this buyer.
    model is "gp" (the sparse GP) or "nn" (the neural network ensemble).
    Returns two arrays with one value per listing."""
    if use_cnn is None:
        use_cnn = USE_CNN
    gp, cnn = get_models()
    if model == "nn":
        matcher = get_nn()
    else:
        matcher = gp
    listing_rows = np.array([listing_to_features(listing) for listing in listings])   # n, 9
    buyer_rows = np.tile(buyer_to_features(buyer), (len(listings), 1))              # n, 3
    if not use_cnn:
        return matcher.predict(buyer_rows, listing_rows)

    # Run the model once for each condition, then weight the 3 answers by how likely each condition is.
    # Without a photo the chance is 1 for the sellers condition, which gives the same answer as above.
    probabilities = np.array([condition_probs(listing) for listing in listings])   # n, 3
    means = []
    variances = []
    for number in range(len(CONDITIONS)):
        rows = listing_rows.copy()
        rows[:, 0] = number / (len(CONDITIONS) - 1)   # condition is the first feature, 0, 0.5 or 1
        mean, variance = matcher.predict(buyer_rows, rows)
        means.append(mean)
        variances.append(variance)
    means = np.array(means).T            # n, 3
    variances = np.array(variances).T    # n, 3

    mean = (probabilities * means).sum(axis=1)
    # model variance plus how much the 3 answers differ, so an unsure CNN gives a larger variance
    variance = (probabilities * (variances + means ** 2)).sum(axis=1) - mean ** 2
    return mean, np.maximum(variance, 0)   # tiny negative values can appear from rounding
