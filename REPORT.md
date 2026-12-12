# Experiment Report: When Should a Vision Model Say "I Don't Know"?

## 1. Question and Hypothesis

- **Question:** Can a confidence cutoff chosen on clean validation images identify likely mistakes when the same cutoff is used on blurred test images?
- **Hypothesis:** Blur will raise full-test error. Rejecting low-confidence predictions will lower error among the predictions the model still makes, though the gain may shrink at heavier blur or require rejecting many images.
- **Result:** The hypothesis held. Full-test error went from `43.7%` (Clean) to `54.3%` (Light blur) and `64.0%` (Strong blur). Using the frozen clean-validation cutoff (`0.3216`, 10th percentile) kept selective error below the always-predict error in every condition (`41.0%` Clean, `49.3%` Light blur, `57.5%` Strong blur), but coverage dropped from `91.0%` to `80.5%` to `64.4%`, and `370` strongly blurred images were still answered wrong.

## 2. Locked Setup

- **Data (`seed = 42`):** Class-balanced CIFAR-10 subset (`splits.json`) with `5,000` training images (`500`/class), `1,000` disjoint validation images (`100`/class), and `1,000` test images (`100`/class).
- **Model:** Two-block CNN (`Conv2d(3->32, 3x3, pad=1) -> ReLU -> MaxPool2d(2) -> Conv2d(32->64, 3x3, pad=1) -> ReLU -> MaxPool2d(2) -> Flatten -> Linear(4096->10)`), trained for `5` epochs (`batch_size = 64`, Adam `lr = 0.001`, `CrossEntropyLoss`). Training loss decreased from `1.8924` (epoch 1) to `1.0224` (epoch 5), reaching `56.3%` clean validation accuracy.
- **Abstain cutoff:** On clean validation (`1,000` images), the 10th percentile of top-class softmax scores was `0.3216` (`90.0%` coverage, `40.3%` selective error). Both the model and cutoff were frozen before touching test images.
- **Blur protocol:** All `1,000` test images were evaluated Clean, with Light blur (`9x9` Gaussian, `sigma = 1.0`), and with Strong blur (`9x9` Gaussian, `sigma = 2.0`), applied before normalization (`mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)`).

## 3. Quantitative Results

| Condition | Always-predict error | Coverage at fixed cutoff | Error among answers | Answered and wrong |
| :--- | :---: | :---: | :---: | :---: |
| Clean | `43.7%` (437/1000) | `91.0%` (910/1000) | `41.0%` (373/910) | 373 |
| Light blur (`sigma=1.0`) | `54.3%` (543/1000) | `80.5%` (805/1000) | `49.3%` (397/805) | 397 |
| Strong blur (`sigma=2.0`) | `64.0%` (640/1000) | `64.4%` (644/1000) | `57.5%` (370/644) | 370 |

![Selective error vs coverage curves across Clean, Light blur, and Strong blur](figures/selective_error_curves.png)

## 4. Failure Example

Using a fixed rule (highest Strong-blur confidence among test images that were answered correctly when Clean and answered wrong under Strong blur) selected **Test ID `415` (`truck`)**:

- **Clean:** Predicted `truck` (correct), confidence `0.454` -> `ANSWER`
- **Light blur (`sigma=1.0`):** Predicted `ship` (wrong), confidence `0.699` -> `ANSWER`
- **Strong blur (`sigma=2.0`):** Predicted `ship` (wrong), confidence `0.770` -> `ANSWER`

As blur smoothed out the truck details, confidence rose from `0.454` to `0.770` on the wrong class.

![Paired demo on Test ID 415 across Clean, Light blur, and Strong blur](figures/blur_demo_example.png)

## 5. Limitations and Follow-Up

- **Limitations:** This baseline uses one small CNN, one random seed (`42`), a `5k/1k/1k` CIFAR-10 subset, and synthetic `9x9` Gaussian blur, so the numbers do not generalize directly to larger backbones or other corruptions (Minderer et al., 2021).
- **Follow-up tested:** In `solutions_ablation.ipynb`, I tested Temperature Scaling, a 3-block BatchNorm CNN with clean crop/flip augmentation, and blur augmentation + `10`-pass MC Dropout. Clean-only augmentation made blur performance much worse (`81.1%` strong-blur selective error, `0.364` ECE), while blur augmentation + MC Dropout + Temperature Scaling lowered strong-blur selective error to `49.1%` at `78.6%` coverage.
- **Next steps:** Repeat across multiple training seeds, test additional CIFAR-10-C corruptions (noise, contrast, JPEG), and compare energy/entropy OOD scores against softmax confidence.
