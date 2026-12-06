# Condition CNN: training runs

All runs use the same data (`data/cnn_images.csv`: 741 train, 91 val, 91 test photos after duplicate removal), the same model (`ConditionCNN`, 98,307 weights), and seed 0. Each folder holds `results.json` (all numbers and the config used), `training_curves.png`, `confusion_matrix.png`, and `test_predictions.csv`.

| Run | Folder | Weights | Augmentation | LR schedule | Best epoch | Val loss | Test accuracy | Cutoff | Test coverage | Accuracy when answering |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `results/cnn_run1/` | `results/cnn_run1/condition_cnn.pt` | yes | none (fixed 0.001) | 15 | 0.647 | 0.747 | 0.45 | 93% | 0.788 |
| 2 | `results/cnn_augment/` | `models/condition_cnn_augment.pt` | yes | halve on plateau | 13 | 0.642 | 0.769 | 0.35 | 100% | 0.769 |
| **3 (used)** | `results/cnn/` | `models/condition_cnn.pt` | no | halve on plateau | 22 | 0.623 | 0.813 | 0.60 | 77% | 0.871 |

Run 3 is the model the pipeline uses (`ConditionPredictor` loads `models/condition_cnn.pt`). We picked it because it has the lowest val loss; the test set was only used to report results. Folders and weight files were renamed after training, so the `save_path` and `results_dir` stored inside each `results.json` show the original names.

## Observations

- Run 1 to run 2: the learning rate schedule made the val curve settle in the second half of training.
- Run 2 vs run 3: without augmentation the model memorizes the training photos (train accuracy about 0.98 vs 0.80 with augmentation), yet val loss and test accuracy are slightly better. With 91 test photos the standard error of accuracy is about 0.04, so the 0.044 gap is within noise.
- Augmentation is meant to help on photos unlike the training set (new backgrounds, angles, lighting), which this test set can't measure, since it comes from the same sources as the training photos. The small model (98K weights) also struggles to fit the augmented photos.
- Mistakes in run 2 show a background and style shortcut: worn furniture on clean white backgrounds is called like_new, new furniture on concrete floors is called fair, and dark traditional wood leans toward fair.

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
