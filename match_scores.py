"""Match scores for the search, the sparse GP predicted rating for each listing, with the CNN condition for furniture."""

import json
import os

import numpy as np

from condition_cnn import ConditionPredictor
from gp_matching import load_sparse_gp
from nn_matching import NNEnsemble
from schema import CONDITIONS, buyer_to_features, listing_to_features


GP_PATH = "models/gp_sparse.npz"
CNN_PATH = "models/condition_cnn.pt"
NN_PATH = "models/nn_ensemble.pt"
# CNN answers saved ahead of time by the CNN check script, so photos are not downloaded again
CONDITIONS_PATH = "data/photo_conditions.json"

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


def condition_text(listing):
    """Condition to show in the app, and whether it came from the photos or the seller."""
    stated = listing.condition.replace("_", " ")
    prediction = condition_for(listing)
    if prediction["source"] == "stated":
        return f"{stated} (from seller)"
    from_photos = CONDITIONS[int(np.argmax(prediction["probabilities"]))].replace("_", " ")
    return f"{from_photos} from photos, seller says {stated}"


def listing_feats_with_cnn(listing):
    """The usual 9 listing features, but with the CNN condition score when the CNN answers."""
    features = listing_to_features(listing)
    prediction = condition_for(listing)
    if prediction["source"] == "cnn":
        features[0] = prediction["condition_score"]   # condition is the first feature
    return features


def score_listings(buyer, listings, model="gp"):
    """Predicted rating on the 1 to 5 scale and its variance for each listing, for this buyer.
    model is "gp" (the sparse GP) or "nn" (the neural network ensemble).
    Returns two arrays with one value per listing."""
    gp, cnn = get_models()
    listing_rows = []
    for listing in listings:
        listing_rows.append(listing_feats_with_cnn(listing))
    listing_rows = np.array(listing_rows)                                  # n, 9
    buyer_rows = np.tile(buyer_to_features(buyer), (len(listings), 1))    # n, 3
    if model == "nn":
        return get_nn().predict(buyer_rows, listing_rows)
    return gp.predict(buyer_rows, listing_rows)