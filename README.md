# Handwritten digit recognition using a CNN

Can small translations during training help a teacher’s off-center handwritten digit survive a two-pixel displacement? The notebook compares two CNNs initialized from the same weights. The project hypothesis, recorded before fitting, predicts improved shifted accuracy and similar or slightly lower clean accuracy.

## Data and experiment

MNIST is credited to Yann LeCun, Corinna Cortes and Christopher J. C. Burges. Keras documents its provenance and CC BY-SA 3.0 license. [Dataset documentation and terms](https://keras.io/api/datasets/mnist/)

The loader verifies the compressed archive’s size and SHA-256 before opening it with pickle disabled. A valid cached copy supports offline runs. If verification fails, move the corrupt archive out of `data/` and rerun the loading cell with internet access. [Official archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)

Seed 42 fixes the stratified validation partition and training subset. SHA-256 digests of raw image bytes identify exact duplicates. The split archive records retained training indices, excluded training indices, validation indices, validation images matching test images, and official test indices. Test labels enter only the final metrics. MNIST has no writer IDs for a writer-independent audit.

Both models use two padded convolutions, ReLU and pooling, followed by a linear ten-class head. Adam minimizes cross-entropy. The augmented model shifts each training example independently along both axes with zero fill. Validation ranks checkpoints by the mean of clean accuracy and four-direction shifted accuracy. Equal scores retain the earliest epoch. A tie between models selects baseline. Each shifted result averages four views within each original digit and then averages across digits.

## Drawing interface

The sketchpad expects dark ink on a light canvas. Recognition composites transparency on white, converts to grayscale, inverts, crops, fits the digit into a 20 × 20 box, and centers it on a black 28 × 28 canvas. The enlarged preview uses nearest-neighbor scaling to show individual pixels. The chart presents the top three softmax model estimates. MNIST already supplies prepared images and bypasses drawing preprocessing.

The original example is a manually traced seven. The notebook’s final section scores ten personal drawings once they are supplied. Those observations are separate from the benchmark.

## Project outputs

The executed notebook is in `reports/mnist_cnn.executed.ipynb`. Per-class precision, recall, F1 and support are in `reports/metrics.json`. The same directory contains learning curves, count and gallery plots, confusion matrices and selected errors. The manifest identifies the frozen inference weights and exact split. Both resumable training runs are retained locally under `artifacts/`.

## Measured results

| Model | Clean accuracy | Shifted accuracy | Shifted minus clean | Clean macro-F1 | Selected epoch | Fit time |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 95.72% | 81.79% | −13.93 pp | 0.9570 | 8 | 15.23 s |
| Augmented | 96.31% | 93.98% | −2.33 pp | 0.9629 | 8 | 15.50 s |

Translation training gained 12.20 percentage points on shifted test digits and 0.59 points on clean digits. Validation selected the augmented model. The timed pilot projected 49 seconds for both fits, so the experiment used the full 10,000-image profile. No training copies matched validation or test, and no validation images matched test.

The selected model read 25 test sevens as nines. In test image 1721, the top of the seven curls back toward its stem, forming a loop that resembles a nine. That resemblance is a possible explanation for this error.

![Sevens classified as nines](reports/errors.png)

![Local drawing interface](reports/interface.png)
