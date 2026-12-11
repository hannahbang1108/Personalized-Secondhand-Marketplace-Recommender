# Personalized Secondhand Marketplace Recommender

**CS 5100 Project** · Hannah Bang, Manavkrishna Manoj, Tarun Sethi

## 1. Overview

Buying secondhand saves money and reduces waste, but it is full of compromises. Listings are hard to compare, photos may not match the stated condition, and the best deal depends on the buyer: someone who only walks needs nearby pickups, while someone with a car on a tight budget may drive farther to save money. Buyers furnishing a home also need several items at once, so the best single listing for each item does not always add up to the best overall purchase within their budget.

This project recommends the best **combination** of listings for a buyer's whole shopping list. It runs in four steps:

```
Listings ──► 1. Condition from photos ──► 2. Hard constraints ──► 3. Matching model ──► 4. Combination search ──► Recommendations
              (CNN)                         (filtering)               (Gaussian process or Neural Netowrk)      (simulated annealing)
```

In the code, step 2 runs first: the hard constraints filter the listings, and only the listings that are left get a condition from the CNN and a match score from the GP.

| Step | Approach | Status |
|---|---|---|
| 1. Condition from photos | CNN trained from scratch to predict condition from listing photos | **Done** for furniture (trained on real photos) |
| 2. Hard constraints | Removes listings not on the shopping list, over budget, too far to fit in the buyer's pickup trip, or out of reach of their transport modes | **Done** |
| 3. Matching model | Gaussian process trained on buyers' ratings of listings compared to a Neural Network and the User can switch between them | **Done** (trained on mock ratings) |
| 4. Combination search | Simulated annealing picks one listing per item, trading off match score against price and trip distance with buyer-controlled sliders | **Done** |

All AI methods are implemented from scratch in Python, NumPy, and PyTorch, with no pretrained models.

**Real and mock data:** only the CNN is trained on real data: real furniture photos labeled by condition, and photos from real secondhand furniture listings labeled from what the seller wrote. The matching model is trained on ratings from simulated buyers, and the app, search, and evaluation all use mock listings. The mock listings have no photos, so the CNN does not run in the app yet; it will once real listings with photos are added.

### What works so far
- **Onboarding app:** a web form where the buyer enters their name, budget, transport modes, home address, pickup-trip limit, shopping list, and how much condition, seller trust, and brand matter to them (1 to 5). Every question is required.
- **Hard constraints:** the buyer's address is converted to coordinates with the free [US Census geocoder](https://geocoding.geo.census.gov/geocoder/). A listing is kept only if it is on the shopping list, costs no more than the budget, going there and back from home fits in the trip limit, and its one-way distance is within reach of the buyer's transport (see below). The app then shows how many listings are left for each item.
- **Combination search:** the app finds the best listing for each item that has at least one listing left (simulated annealing) and shows the total price, the pickup trip length, each chosen listing (price, condition, distance from home, seller feedback, returns, and its match score from 0 to 1), and a suggested pickup order. Items with no listings left are named in a warning, and the rest are still searched. The shopping list is capped at 5 items, because the pickup route tries every order and more items would make the app freeze.
- **Price and distance sliders:** two whole-number sliders (0 to 10) let the buyer choose how much total price and trip distance matter. Moving a slider reruns the search.
- **Mock data:** simulated buyers, listings with realistic titles, and buyer ratings of listings for training the matching model. The mock listings have no photos and no links, so the app shows the seller's stated condition for them and no "View listing" link.
- **Condition from photos:** a CNN trained from scratch on real furniture and listing photos predicts condition (fair, good, like new), with a photo quality check. Its answer is mixed with the seller's stated condition by how confident it is. It is used only for furniture listings that have photos.
- **Matching model:** a Gaussian process trained on the simulated buyers' 1 to 5 ratings predicts how well each listing matches a buyer. It is evaluated with RMSE, ranking quality (NDCG@10), interval calibration, cold start buyers, and a learning curve.
- **Neural network comparison:** a deep ensemble of 5 networks trained on the same ratings predicts the same output as the GP (a 1 to 5 rating and its uncertainty) and is evaluated with the same metrics, plus a learning curve and a model capacity experiment.
- **Matching model toggle:** the app lets the buyer switch between the GP and the neural network. Both score the listings once when the form is submitted, so switching is instant.
- **Loading messages:** the app shows a spinner while it looks up the address, scores the listings, and searches.
- **Evaluation:** `evaluate.py` compares the search with a lowest-price baseline and with trying every combination, on mock buyers, and grades the picks with each buyer's true preferences. It also checks how the price and trip slider weights change the picks.
- **Tests:** 70 pytest tests for the feature encoding, hard constraints, the mock buyers' true scores, and search.

### What we mean by condition

Condition is how worn an item looks in its photos, not how old it is or what brand it is. We use three levels:

- **Fair:** clear wear or damage, such as deep scratches, stains, tears, or broken parts
- **Good:** normal signs of use, such as light scratches or scuffs
- **Like new:** no visible wear

Like new does not mean new, since every listing is secondhand. Looking clean is not enough either: dust or a messy room is not wear, but a stain that will not come off is. The CNN only judges what the photos show, so it is used only for furniture listings with a usable photo, and its answer is mixed with the seller's stated condition. The more confident the CNN is, the more its answer counts. Otherwise we use the seller's stated condition.

### Transport limits

The buyer can use any of the modes they pick, so the farthest they can go one way is the limit of the most generous mode selected (for example, walk + transit gives 10 miles).

| Mode | Max one-way distance |
|---|---|
| Walk | 3 miles |
| Transit | 10 miles |
| Car | No cap of its own; the buyer's trip limit already bounds it |

The limits are set in `MODE_MAX_MILES` in `constraints.py`. Distances are straight-line, not road or transit distances.

### How the combination search works

The search picks one listing per item (a state is one listing number per item) and minimizes an energy:

```
energy = -(total match) + n × (price_weight × price_share + trip_weight × trip_share)
```

where `n` is the number of items on the shopping list.

- **Match:** each listing's match score is rescaled to 0 to 1 across the candidates. The scores are the matching model's predicted ratings (`score_listings` in `match_scores.py`), which take the CNN's condition into account for furniture listings. The GP is run with the condition set to fair, good, and like new, and the three ratings are averaged, weighted by how likely each condition is. Setting `USE_CNN = False` in `match_scores.py` uses only the seller's condition, to show the difference the CNN makes. The model also returns a variance for each prediction, but the search only uses the predicted rating.
- **Price:** `price_share` runs from 0 (cheapest possible total) to 1 (priciest possible total).
- **Trip:** `trip_share` runs from about 0 (shortest possible trip) to 1 (right at the trip limit). The trip is the shortest loop from home to every pickup and back, found by trying every pickup order.
- **Why scaled:** putting the three terms on a similar 0 to 1 range makes the sliders visibly change the result, and multiplying price and trip by `n` keeps total match equivalent to average match, so slider values mean the same thing for any shopping list length.
- **Hard limits:** the total price must stay within the budget and the full loop within the trip limit. A combination that breaks either is never taken. These use the real budget and trip limit, not the scaled values.
- **Algorithm:** first-choice hill climbing starts from the cheapest listing for each item and finds a combination that satisfies both limits; if it gets stuck, it restarts from random combinations (up to 20 times). Simulated annealing then improves it, accepting worse neighbors with probability e^((current − neighbor) / T) and cooling T by a constant factor each step. The starting temperature is set so about 80% of sampled worse moves are accepted at first.
- **Known limitation:** annealing never accepts a move that breaks the budget or trip limit, so it can only wander among combinations that fit. If the combinations that fit form separate groups it cannot cross between, it may stay in the group it started in and miss a better one.
- **Sliders:** the slider value divided by 5 is the weight, so 5 (the default) is a weight of 1, 10 is a weight of 2, and 0 ignores that term. The search is seeded, so the same slider settings give the same answer.

## 2. Setting Up the Environment

Requires **Python 3.12 or newer** (tested on 3.14) and an internet connection (the app looks up addresses online).

```
git clone https://github.com/hannahbang1108/Personalized-Secondhand-Marketplace-Recommender.git
cd Personalized-Secondhand-Marketplace-Recommender

python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

On Windows, use `py` in place of `python` if `python` is not found. If you open a new terminal, activate the virtual environment again first.

The trained models are in `models/`, so you can run the app, the tests, and `evaluate.py` without training anything. PyTorch is a large download.

## 3. Running the Code

**Generate the mock data:**

```
python generate_mock_data.py
```

This writes four files to `data/`. They are already in the repo, so you only need to run this to change the data. The models in `models/` were trained on the default data, so retrain them (below) after regenerating. The same `--seed` always produces the same data, so results are reproducible. Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--buyers` | 400 | Number of simulated buyers |
| `--listings` | 3000 | Number of mock listings |
| `--questions-per-buyer` | 40 | Number of listings each buyer rates |
| `--consistency` | 1.5 | How closely each buyer's ratings follow their true preferences |
| `--cold-start-share` | 0.2 | Share of buyers held out entirely |
| `--val-share` | 0.1 | Share of ratings used for validation |
| `--test-share` | 0.2 | Share of ratings used for the final test |
| `--seed` | 0 | Random seed |

**Run the app:**

```
python -m streamlit run app.py
```

This opens the app in your browser. The mock listings are scattered within 50 miles of downtown Boston, so use an address in that area, for example `1 City Hall Sq, Boston, MA` with a budget of 300, a trip limit of 30 miles, a shopping list of desk, sofa, and tv, and car selected as a transport mode (walk-only buyers only see listings within 3 miles, so they may have few or no matches). After you click "Find listings", the app shows the best combination, and the price and trip distance sliders below the listing counts change which combination it picks.

If `models/nn_ensemble.pt` is present, a toggle above the sliders switches the matching model between the GP and the neural network.

Each recommended listing shows its first photo, or "Image not available" when it has none (the mock listings have no photos).

**Try the CNN in the app (demo examples):**

1. At the top of the form, pick **Demo furniture listings with photos**. These are 9 furniture listings in Boston, each with one real photo from `demo/photos/`.
2. Fill in the form with, for example, name `Demo`, budget 400, car, address `360 Huntington Ave, Boston, MA`, trip limit 30 miles, shopping list desk, dresser, and dining table, and condition priority 5.
3. Each pick shows its photo and a line like "photos say fair (86%), seller says good". On some demo listings the seller's condition is different from what the photo shows on purpose, so you can see the CNN pull the condition score toward the photo when it is confident, and leave it close to the seller's answer when it is not.

The sidebar, **Check a furniture photo**, runs the CNN on any single photo: paste a link to a furniture photo, or upload one of the files in `demo/photos/`. It shows the CNN's chance for fair, good, and like new, and warns if the photo would fail the quality check. `demo/photos.csv` lists the condition the dataset gives each demo photo, so you can compare. The demo photos come from the test split of the furniture age dataset (Li, 2025, figshare, doi:10.6084/m9.figshare.28831787.v2), which the CNN never trained on. They were picked because the CNN mostly gets them right, so they show how the app works, not how accurate the CNN is; see `results/cnn_comparison.md` for that.

**Compare the search with the baselines:**

```
python evaluate.py
```

It may take a minute or more. It prints averages over 60 mock buyers for simulated annealing and for picking the cheapest listing for each item (true score, total price, trip length, and how often each stays within the budget and trip limit). The search picks using the trained matching model, but the picks are graded with each buyer's true preferences from `data/true_weights.json`, so the model is not grading itself. It also checks how often annealing finds the same answer as trying every combination, for shopping lists small enough to try. Last, it reruns the search for the same buyers with different price and trip slider weights (including turning each one off) and prints the average true score, total price, and trip length for each setting, to check that the sliders change the picks the way they should.

**Run the tests:**

```
python -m pytest
```

Run this from the repo root. Use `python -m pytest`, not plain `pytest`, so the tests can import the project files. The tests need no internet connection; the address lookup is faked.

**Train the matching model (Gaussian process):**

```
python train_gp.py
python compare_sparse_gp.py
```

`train_gp.py` tunes the GP settings by maximizing the log marginal likelihood on the `train` ratings, then reports RMSE, ranking quality (NDCG@10), calibration, cold start, and a learning curve on `test` and `cold_start`. It saves the settings to `models/gp_settings.json` and the results to `results/gp/`. `compare_sparse_gp.py` compares the sparse GP (inducing points) with the exact GP for accuracy and speed, and saves the sparse model the app and search use to `models/gp_sparse.npz` and the comparison to `results/gp_sparse/`.

**Train the matching model (neural network):**

```
python train_nn.py
```

Trains a deep ensemble of 5 networks (two hidden layers of 32 units each) that predicts the same output as the GP: a rating from 1 to 5 and its uncertainty. It reports the same metrics as the GP (using `eval_split` from `train_gp.py`) and compares with guessing the average rating and with linear regression. It then runs a learning curve and a model capacity experiment. It saves the model the app uses to `models/nn_ensemble.pt`, and the results and graphs to `results/nn/`. Takes about two minutes on a laptop.

**Train the condition CNN:**

```
python prepare_cnn_data.py
python train_cnn.py
```

This needs the furniture photos in `data/raw/furniture_age/images/` (not in the repo, so the CNN can only be retrained if you add them). `prepare_cnn_data.py` removes duplicate photos, resizes them, and writes `data/cnn_images.csv`. This trains `models/condition_cnn.pt`, with plots and test results in `results/cnn/`. The model the pipeline uses, `models/condition_cnn_listings_clean.pt`, was trained with `train_cnn_listings.py` on real secondhand listing photos plus the furniture photos, on a GPU. The listing photos are not in the repo. `results/cnn_comparison.md` compares all the training runs.

**Quick checks for the CNN and the GP:**

```
python -m tests.cnn_tests
python -m tests.gp_tests
python -m tests.nn_tests
```

These are not run by `python -m pytest`. The GP checks work as is. The CNN training check reads `data/cnn_images.csv`, which is in the repo, but the photos it points to in `data/cnn_images/` are not. To make them, add the raw furniture photos and run `prepare_cnn_data.py` (above).

The neural network checks also work as is; they use the saved model in `models/nn_ensemble.pt` and the results in `results/nn/`.

## 4. Code Organization

| File | What it does |
|---|---|
| `app.py` | Streamlit app: onboarding form, the price and trip distance sliders, and the recommended combination. |
| `constraints.py` | Step 2: address lookup, straight-line distances, and the hard-constraint filter (shopping list, budget, trip limit, transport reach). |
| `search.py` | Step 4: builds the search problem, finds the shortest pickup loop, and runs hill climbing and simulated annealing to pick one listing per item. |
| `evaluate.py` | Compares the search with a lowest-price baseline and with trying every combination, and checks how the slider weights change the picks. |
| `condition_cnn.py` | Step 1: the CNN, the photo quality check, and the predictor that turns listing photos into a condition score. It mixes the CNN's answer with the seller's stated condition by how confident the CNN is, and uses the seller's condition alone when the listing is not furniture or has no usable photo. |
| `prepare_cnn_data.py` | Prepares the furniture photos for training the CNN. |
| `train_cnn.py` | Trains the CNN and picks its confidence cutoff on the validation photos. |
| `train_cnn_listings.py` | Trains the CNN on listing photos plus the furniture photos, with options for a wider model or only clearly labeled listings. |
| `make_demo_listings.py` | Makes the demo furniture listings and their photos (`data/demo_listings.json`, `demo/photos/`) from the furniture test photos. |
| `check_cnn_listings.py` | Checks the CNN on real listing photos against the seller's condition, and saves its answers so the app does not download photos again. |
| `gp_matching.py` | Step 3: exact and sparse Gaussian process, from scratch in NumPy. |
| `train_gp.py` | Tunes and evaluates the GP. |
| `compare_sparse_gp.py` | Compares the sparse GP with the exact GP and saves the model the search uses. |
| `nn_matching.py` | Step 3 (comparison): the neural network and the loader the app uses for the saved ensemble. |
| `train_nn.py` | Trains and evaluates the neural network ensemble, runs the learning curve and capacity experiments, and saves the model the app uses. |
| `match_scores.py` | Connects steps 1 and 3 to the search: the predicted match score for each listing. |
| `schema.py` | Defines the `Listing` and `Buyer` formats and turns a listing into the feature vector the matching model uses. Every data source (mock now, real data later) must produce this format. |
| `mock_listings.py` | Mock listings with realistic titles, prices, seller details, and locations. To be replaced by real listings later. |
| `mock_buyers.py` | Simulated buyers: their onboarding answers, their true preferences, and their ratings of listings. |
| `generate_mock_data.py` | Generates buyers, listings, and ratings, splits them for training and evaluation, and saves everything to `data/`. |
| `requirements.txt` | Python packages to install (includes PyTorch and pytest). |
| `models/` | Trained models: `gp_sparse.npz` (used by the app and search), `gp_settings.json` (tuned GP settings), `condition_cnn_listings_clean.pt` (the CNN the app uses), and `condition_cnn.pt`, `condition_cnn_augment.pt`, and the other `condition_cnn_listings*.pt` files (earlier training runs, kept for comparison). |
| `results/` | Plots and result files from training and evaluating the GP (`gp/`, `gp_sparse/`) and the CNN (`cnn_listings_clean/` is the model used, the other `cnn*/` folders are earlier runs, all compared in `cnn_comparison.md`, and `cnn_real_compare/` checks them on real listings). |
| `models/nn_ensemble.pt` | The trained neural network ensemble the app can switch to (made by `train_nn.py`). |
| `results/nn/` | Results, predictions, and the five graphs from `train_nn.py`: training loss, error, training time and fit quality against training ratings, and model capacity against error. |
| `tests/` | pytest tests: `test_schema.py` (feature encoding), `test_constraints.py` (distances, address lookup, filtering), `test_match_scoring.py` (`true_score`, the mock buyers' true preferences), and `test_search.py` (routes, energy, hill climbing, annealing, sliders). Also `cnn_tests.py`, `gp_tests.py` and `nn_tests.py`, quick checks for the CNN, the GP and the neural network that are run on their own (see above). |
| `cs5100 project_tracker.csv` | Team task tracker. |

### Generated data (`data/`)

| File | Contents | Used by |
|---|---|---|
| `listings.json` | Listing records | Constraints, model, and search |
| `buyers.json` | Simulated onboarding answers: priorities, transport modes, budget, shopping list | Model and search |
| `comparisons.csv` | Every rating a simulated buyer gives a listing, with a `split` column: `train` (fit the model), `val` (tune settings), `test` (final evaluation, used once), `cold_start` (buyers held out entirely) | Model training and evaluation |
| `true_weights.json` | Each simulated buyer's true preferences (the answer key) | **Evaluation only**: `evaluate.py` grades picks with it, and training never sees it |
| `cnn_images.csv` | Prepared furniture photos with their condition and split (made by `prepare_cnn_data.py`) | CNN training |
| `demo_listings.json` | 9 demo furniture listings with photos in `demo/photos/` (made by `make_demo_listings.py`) | The app's demo option |

### What the matching model sees

The GP predicts a buyer's 1 to 5 rating for a listing from two sets of numbers (`schema.py`):

- **Buyer:** their three priority ratings (condition, seller trust, brand), each divided by 5
- **Listing:** 9 features, each scaled to roughly 0 to 1: `condition`, `seller_negative_feedback`, `seller_review_count`, `business_seller`, `returns_accepted`, `mentions_damage`, `brand_budget`, `brand_mid`, `brand_premium` (brand is compared with unbranded)

Its kernel multiplies a buyer similarity by a listing similarity, so two buyer and listing pairs count as similar only if both the buyers and the listings are similar. Price and distance are not part of the match score; they are handled by the hard constraints and the combination search.

The neural network uses the same 12 numbers as its input and learns how they combine, so the GP and the neural network can be compared directly.

### How the simulated buyers rate listings

This is only how the mock ratings are made (`mock_buyers.py`); the GP never sees these weights. Each simulated buyer's true weight for a feature is a base weight scaled by their rating (1 to 5) for the priority that controls it:

| Priority | Features |
|---|---|
| Condition | `condition`, `mentions_damage` |
| Seller trust | `seller_negative_feedback`, `seller_review_count`, `business_seller`, `returns_accepted` |
| Brand | `brand_budget`, `brand_mid`, `brand_premium` |

Two pairs of features also count together: condition matters more for premium brands, and a high review count matters more from a business seller. A buyer's true score for a listing is the weighted sum of its features plus these two pairs, and their rating follows that score, with some noise set by `--consistency`.
