# EduCV: Hand Gesture Recognition with a CNN

An educational project that demonstrates the full computer vision pipeline on a small task: training a convolutional neural network to classify five hand gestures, monitoring the training process, and running the trained model on a live webcam stream.

**Gestures (classes):** `dislike`, `fist`, `like`, `peace`, `stop`

A pretrained model is included, so inference can be tried without training anything.

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Entry point with a console menu |
| `model.py` | CNN architecture (five convolutional blocks, global average pooling, linear classifier) |
| `trainer.py` | Data loading, augmentation, training loop, validation, early stopping, logging |
| `reporting.py` | Generation of the Excel training report |
| `inference.py` | Live inference on a webcam or a video file |
| `config.py` | All hyperparameters and paths |
| `gesture_model.pth` | Pretrained weights |
| `classes.json` | Class names in the order used by the pretrained weights |

## Quick start

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/KlugerKopf/EduCV.git
cd EduCV
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

On Linux and macOS, activate the environment with `source .venv/bin/activate`.

The default `pip install torch` provides a CPU build. To train on an NVIDIA GPU, install PyTorch with CUDA support following the selector at <https://pytorch.org/get-started/locally/> before running `pip install -r requirements.txt`.

## Running the pretrained model

1. Start `python main.py`.
2. Choose **2. Run live inference**.
3. Enter a webcam index (usually `0`) or a path to a video file.
4. The window shows the predicted gesture and the probability of every class. Press `ESC` to exit.

## Dataset

The dataset is not stored in the repository because of its size (about 1.1 GB, 10 000 images: 2000 per class).

1. Download `dataset.zip` from the [latest release](https://github.com/KlugerKopf/EduCV/releases/latest/download/dataset.zip).
2. Extract it into the project root so that the structure looks like this:

```
EduCV/
  dataset/
    dislike/  *.jpg
    fist/     *.jpg
    like/     *.jpg
    peace/    *.jpg
    stop/     *.jpg
  main.py
  ...
```

PowerShell: `Expand-Archive dataset.zip -DestinationPath .`

Class names are taken from the sub-folder names. To train on your own gestures, create one folder per class inside `dataset/`.

Source and licence of the dataset: _add the source and licence here_.

## Training

Choose **1. Train the network** in the menu. The training procedure:

- caches the whole dataset in memory and splits it into training (85 %) and validation (15 %) subsets;
- applies random augmentation (rotation, scaling, shift, brightness and contrast) to training batches only;
- optimises the cross-entropy loss with AdamW and reduces the learning rate when the validation loss stops improving;
- saves the weights with the lowest validation loss to `gesture_model.pth` and the class list to `classes.json`;
- stops early if the validation loss does not improve for several consecutive checks;
- exports the best model to `gesture_model.onnx`.

Each run creates a directory `logs/run_<date>_<time>/` containing:

- `training.log`: a detailed log, including the loss and accuracy of every batch;
- `training_report.xlsx`: an Excel workbook with a run summary, per-epoch and per-batch metrics, and charts of loss and accuracy.

Press `Ctrl+C` to stop training manually. The current weights are saved to `gesture_model_interrupted.pth`, and the report is still generated.

Training the included configuration takes about 13 seconds per epoch on an NVIDIA RTX 5060. On a CPU it is considerably slower; consider reducing `epochs` or `img_size`.

## Configuration

Hyperparameters and paths are defined in the `DEFAULTS` dictionary at the top of `config.py`:

| Parameter | Meaning |
|---|---|
| `img_size` | Input resolution; must be divisible by 32 |
| `batch_size` | Number of images per batch |
| `epochs` | Maximum number of epochs |
| `lr` | Initial learning rate |
| `val_split` | Fraction of data used for validation |
| `val_interval` | Validate every N epochs |
| `patience` | Number of validation checks without improvement before early stopping |

Invalid values are replaced by the defaults, and a warning is printed.

## Troubleshooting

- **The weights cannot be loaded.** They were trained with a different architecture or a different number of classes. Train the network again (menu option 1).
- **The webcam does not open.** Try another index (`1`, `2`) or close other applications that use the camera.
- **Class names appear as `class_0`, `class_1`, ...** The file `classes.json` and the `dataset/` folder are both missing. Restore `classes.json` from the repository.
