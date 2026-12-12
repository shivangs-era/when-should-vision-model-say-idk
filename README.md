# When Should a Vision Model Say "I Don't Know"?

I built this project to test a straightforward reliability question in PyTorch: if I train a small CNN on CIFAR-10 and pick a confidence cutoff on clean validation images, does that same cutoff still catch mistakes when the test images are blurred?

A 10-class classifier does not generate text or invent objects, so this is not about text hallucinations. It is a controlled experiment on **confident misclassification under image blur** and **selective prediction** (letting a model say "unsure" instead of guessing).

## What I Built and Tested

1. **Disjoint balanced splits (`splits.json`):** From CIFAR-10 (`seed = 42`), I sampled `5,000` training images (`500` per class) and `1,000` validation images (`100` per class) with zero overlap, plus `1,000` test images (`100` per class).
2. **Small baseline CNN (`experiment.ipynb`):** A two-block CNN (`Conv 3->32 -> ReLU -> MaxPool -> Conv 32->64 -> ReLU -> MaxPool -> Flatten -> Linear 4096->10`) trained for `5` epochs (`batch_size = 64`, Adam `lr = 0.001`), reaching `56.3%` clean validation accuracy.
3. **Frozen abstain rule:** I took the 10th percentile of top-class softmax scores on the clean validation split (`cutoff = 0.3216`, `90.0%` validation coverage) and froze both the model and the cutoff before evaluating any test images.
4. **Paired blur test:** I evaluated the exact same `1,000` test images under three conditions: Clean, Light blur (`9x9` Gaussian, `sigma = 1.0`), and Strong blur (`9x9` Gaussian, `sigma = 2.0`), with blur applied before channel normalization.

## Baseline Results (1,000 Paired Test Images)

| Condition | Always-predict error | Coverage at fixed cutoff (`0.3216`) | Error among answers | Answered and wrong |
| :--- | :---: | :---: | :---: | :---: |
| Clean | `43.7%` | `91.0%` (910/1000) | `41.0%` | 373 |
| Light blur (`sigma=1.0`) | `54.3%` | `80.5%` (805/1000) | `49.3%` | 397 |
| Strong blur (`sigma=2.0`) | `64.0%` | `64.4%` (644/1000) | `57.5%` | 370 |

Rejecting low-confidence predictions kept error lower than always predicting in all three conditions (`43.7% -> 41.0%`, `54.3% -> 49.3%`, `64.0% -> 57.5%`). Still, under strong blur, coverage dropped from `91.0%` to `64.4%` and `370` blurred images were still answered incorrectly (`57.5%` selective error).

![Selective error vs coverage curves](figures/selective_error_curves.png)

### Failure Example (Test ID 415)

To inspect an individual failure without cherry-picking, I selected the test image that was answered correctly when Clean and had the highest softmax confidence among Strong-blur mistakes (`Test ID 415`, `truck`):

![Paired demo for Test ID 415](figures/blur_demo_example.png)

When blurred, the truck's edges wash out and the model flips its prediction to `ship` while its confidence actually goes up (`0.454` -> `0.699` -> `0.770`).

## Follow-Up Fixes I Tested (`solutions_ablation.ipynb`)

After seeing the baseline results, I ran a follow-up comparison on the exact same `splits.json` (`5,000 / 1,000 / 1,000`) to see what actually improves reliability under blur:

| Method | Clean Error (Sel / Full) | Light Blur Error (Sel / Full) | Strong Blur Error (Sel / Full) | Strong Blur Cov | Strong Blur ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 0. Baseline CNN (MSP) | `41.0%` / `43.7%` | `49.3%` / `54.3%` | `57.5%` / `64.0%` | `64.4%` | `0.045` |
| 1. Baseline + TempScale | `41.1%` / `43.7%` | `49.2%` / `54.3%` | `57.3%` / `64.0%` | `64.6%` | `0.017` |
| 2. BN-CNN + Clean Aug + TempScale | `32.1%` / `35.7%` | `72.8%` / `74.8%` | `81.1%` / `82.2%` | `87.3%` | `0.364` |
| 3. BN-CNN + Blur Aug + MC Dropout | `38.5%` / `41.8%` | `39.2%` / `43.5%` | `49.1%` / `54.2%` | `78.6%` | `0.030` |

![Ablation comparison across baseline and improved solutions](figures/ablation_comparison.png)

Two things stood out to me from this ablation:
- **Training a better clean model can hurt on unseen blur:** Adding BatchNorm and clean crop/flip augmentations (`Method 2`) cut clean selective error from `41.0%` to `32.1%`, but on unseen blur its error jumped to `81.1%` while still answering `87.3%` of images (`ECE = 0.364`).
- **Blur augmentation + MC Dropout + Temperature Scaling helped:** Training with random blur augmentation (`p = 0.5`) and averaging `10` MC Dropout passes (`Method 3`) cut Strong-blur selective error from `57.5%` down to `49.1%` and raised Strong-blur coverage from `64.4%` to `78.6%`.

I also pulled the calibration and abstain logic into [selective_predictor.py](selective_predictor.py) (`SelectiveClassifier`) so any PyTorch logit model can fit a temperature parameter and clean-validation cutoff with a few lines of code.

## How to Run Locally

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Register Jupyter kernel inside .venv
python -m ipykernel install --sys-prefix --name when-should-vision-model-say-idk --display-name "Python (vision-idk)"

# 4. Run the baseline experiment and follow-up ablation
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=when-should-vision-model-say-idk experiment.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=when-should-vision-model-say-idk solutions_ablation.ipynb

# 5. Run unit tests
python -m unittest discover -s tests -v
```

You can also open `experiment.ipynb` or `solutions_ablation.ipynb` directly in VS Code using the `.venv` interpreter.

## Files in This Repo

- `experiment.ipynb`: locked baseline experiment (splits, smoke test, 5-epoch CNN, validation cutoff, 3-condition test, plots)
- `solutions_ablation.ipynb`: follow-up comparison of Temperature Scaling, Clean-Aug BN-CNN, and Blur-Aug BN-CNN + MC Dropout
- `selective_predictor.py`: reusable `SelectiveClassifier` wrapper for PyTorch classifiers
- `REPORT.md`: short writeup of the baseline experiment, findings, and limitations
- `splits.json`, `experiment_config.json`: saved seed (`42`), split indices, hyperparameters, and frozen cutoff
- `results.csv`, `summary_metrics.csv`, `ablation_summary.csv`: per-image predictions (`3,000` rows) and summary metrics
- `weights/`: saved checkpoints (`small_cnn_cifar10.pt`, `bn_cnn_clean_aug.pt`, `bn_cnn_blur_aug.pt`)
- `figures/`: output PNG plots
- `tests/`: `unittest` checks for split hygiene, metric consistency, and `SelectiveClassifier`

## References

- Hendrycks & Gimpel (2017), *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*
- Geifman & El-Yaniv (2017), *Selective Classification for Deep Neural Networks*
- Guo et al. (2017), *On Calibration of Modern Neural Networks*
- Hendrycks & Dietterich (2019), *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*
- Ovadia et al. (2019), *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*
