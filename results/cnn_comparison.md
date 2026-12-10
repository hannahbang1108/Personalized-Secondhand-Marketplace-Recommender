# Condition CNN: training runs

All runs use the same data (`data/cnn_images.csv`: 741 train, 91 val, 91 test photos after duplicate removal), the same model (`ConditionCNN`, 98,307 weights), and seed 0. Each folder holds `results.json` (all numbers and the config used), `training_curves.png`, `confusion_matrix.png`, and `test_predictions.csv`.

| Run | Folder | Weights | Augmentation | LR schedule | Best epoch | Val loss | Test accuracy | Cutoff | Test coverage | Accuracy when answering |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `results/cnn_run1/` | `results/cnn_run1/condition_cnn.pt` | yes | none (fixed 0.001) | 15 | 0.647 | 0.747 | 0.45 | 93% | 0.788 |
| 2 | `results/cnn_augment/` | `models/condition_cnn_augment.pt` | yes | halve on plateau | 13 | 0.642 | 0.769 | 0.35 | 100% | 0.769 |
| **3 (used)** | `results/cnn/` | `models/condition_cnn.pt` | no | halve on plateau | 22 | 0.623 | 0.813 | 0.60 | 77% | 0.871 |

Run 3 was the model the pipeline used until the retraining on listing photos below. We picked it because it has the lowest val loss; the test set was only used to report results. Folders and weight files were renamed after training, so the `save_path` and `results_dir` stored inside each `results.json` show the original names.

## Observations

- Run 1 to run 2: the learning rate schedule made the val curve settle in the second half of training.
- Run 2 vs run 3: without augmentation the model memorizes the training photos (train accuracy about 0.98 vs 0.80 with augmentation), yet val loss and test accuracy are slightly better. With 91 test photos the standard error of accuracy is about 0.04, so the 0.044 gap is within noise.
- Augmentation is meant to help on photos unlike the training set (new backgrounds, angles, lighting), which this test set can't measure, since it comes from the same sources as the training photos. The small model (98K weights) also struggles to fit the augmented photos.
- Mistakes in run 2 show a background and style shortcut: worn furniture on clean white backgrounds is called like_new, new furniture on concrete floors is called fair, and dark traditional wood leans toward fair.

## Retraining on real listing photos

Run 3 scored 0.813 on its own test photos, but on 611 real Boston furniture listings it agreed with the seller's condition only 29% of the time, and its scores ran backwards (listings sellers called fair scored highest). It had learned the backgrounds of the furniture photos, not wear. So we retrained on photos from 7,856 real secondhand furniture listings from across the US, up to 6 photos each, plus the furniture photos above.

- **Labels** come from what the seller wrote: open box, refurbished, or words like "like new" give like_new, damage words like scratch or stain give fair, and plain used gives good. Listings sold as new or for parts are skipped.
- **Splits** are by listing, so no listing has photos in both train and val (10% of listings go to val). The test set is still the 91 furniture test photos, which are never trained on.
- **Clean labels (run 7)** keep only listings with clear labels: fair needs a strong damage word that is not negated ("no scratches" no longer counts, and soft words like "normal wear" or "as is" are not enough), and refurbished listings are dropped. That leaves 28,153 training photos.
- Runs 4 to 7 trained on a V100 GPU with `train_cnn_listings.py`, batch size 64, at most 40 epochs, early stopping after 8 epochs without improvement. Each run took 4 to 8 minutes.

| Run | Folder | Weights | Training photos | Width (weights) | Best epoch | Train accuracy | Val loss | Val accuracy | Test accuracy |
|---|---|---|---|---|---|---|---|---|---|
| 4 | `results/cnn_listings/` | `models/condition_cnn_listings.pt` | 33,449 | 16 (98K) | 14 | 0.626 | 0.877 | 0.601 | 0.330 |
| 5 | `results/cnn_listings_w32/` | `models/condition_cnn_listings_w32.pt` | 33,449 | 32 (390K) | 15 | 0.650 | 0.879 | 0.586 | 0.363 |
| 6 | `results/cnn_listings_w64/` | `models/condition_cnn_listings_w64.pt` | 33,449 | 64 (1.55M) | 12 | 0.629 | 0.868 | 0.598 | 0.341 |
| **7 (used)** | `results/cnn_listings_clean/` | `models/condition_cnn_listings_clean.pt` | 28,153 | 16 (98K) | 16 | 0.661 | 0.865* | 0.613* | 0.484 |

\* Run 7's val set is also cleaner, so its val numbers can't be compared with runs 4 to 6. Width is the number of filters in the first conv block, each next block doubles it. Each folder also holds the training log.

### Check on real Boston listings

The real test is the 611 Boston furniture listings (3,821 photos), none of which were used in training. Every model scored exactly the same photos. Seller labels follow the same word rules, so they are noisy too, and agreement with the seller is not the same as being right. Numbers are over the 610 listings with a usable photo. Summaries are in `results/cnn_real_compare/`.

| Model | Agrees with seller | Two classes off | Answers at its cutoff | Mean condition score, seller says fair / good / like new |
|---|---|---|---|---|
| Run 3 (old) | 0.29 | 0.17 | 35% | 0.46 / 0.45 / 0.42 |
| Run 4 | 0.45 | 0.08 | 7% | 0.48 / 0.50 / 0.55 |
| Run 5 | 0.46 | 0.07 | 5% | 0.50 / 0.53 / 0.57 |
| Run 6 | 0.48 | 0.04 | 7% | 0.44 / 0.46 / 0.52 |
| **Run 7 (used)** | **0.49** | **0.04** | 5% | 0.51 / 0.53 / 0.58 |
| Always guessing good | 0.54 | | | |

### Observations

- Listing photos fixed the backwards scores. Every retrained model gives higher scores to listings sellers call like new and lower ones to fair, and listings that mention damage score lower. Big mistakes (fair called like new or the other way) dropped from 17% to 4%.
- A wider model did not help. Four or sixteen times more weights gave the same val loss (0.868 to 0.879), and train accuracy stayed close to val accuracy, so the limit is the data, not the model size. Seller labels are noisy, and light wear is hard to see in a 128 by 128 photo.
- Cleaner labels helped a little on every measure, and the most on the furniture test photos (0.33 to 0.48), but run 7 calls most listings good. It recognizes only 5 of the 132 listings sellers call fair, and it still agrees with sellers less often than always guessing good.
- Run 7 is the most reliable model we have, but it is a cautious second opinion, not a replacement for the seller's condition.

### How the pipeline uses run 7

There is no hard cutoff any more. For furniture listings with a usable photo, `mix_with_seller` in `condition_cnn.py` mixes the CNN probabilities with the seller's condition, weighted by the CNN's confidence (0 when it gives every condition the same chance, 1 when it is certain). On the Boston listings the median confidence is 0.3, so photos usually count for about a third. `score_listings` in `match_scores.py` runs the GP with condition set to fair, good, and like new and averages the three ratings with those probabilities, so an unsure CNN also gives a larger variance. Listings without a usable photo get exactly the scores they would get without the CNN. Setting `USE_CNN = False` in `match_scores.py` turns the CNN off, to show the difference it makes.

## How to reproduce

Runs are exactly reproducible with the same software: Python 3.14, torch 2.15.0, Pillow 12.1.1, on CPU. Even a different Pillow version changes a few of the prepared images slightly (6 of 923 differ with Pillow 13.0), which is enough to change the training run and the final numbers.

Run 3 (the default config in `train_cnn.py`):

```bash
python train_cnn.py
```

Run 2 (augmentation on):

```bash
python -c "
import train_cnn as t
c = dict(t.CONFIG)
c['augment'] = True
c['save_path'] = 'models/condition_cnn_augment.pt'
c['results_dir'] = 'results/cnn_augment'
t.main(c)
"
```

Run 1 is run 2 without the learning rate schedule, which was added to `train_cnn.py` afterwards.

Runs 4 to 7 need the listing photos, which are not in the repo. They ran on a V100 GPU with Python 3.10, torch 1.11, and CUDA 11.3, so GPU results can differ slightly from run to run.

```bash
python train_cnn_listings.py          # run 4
python train_cnn_listings.py 32       # run 5
python train_cnn_listings.py 64       # run 6
python train_cnn_listings.py clean    # run 7
python check_cnn_listings.py    # Boston check for the model the pipeline uses
```
