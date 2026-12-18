# Video Action Recognition on UCF101

Recognition of human activities in short videos. Three models are trained on 14 classes of the
UCF101 dataset and compared:

| Model | Idea | Input |
|---|---|---|
| `frame_cnn` (FrameCNN) | ResNet18 classifies every frame on its own, the predictions are averaged; no temporal information | T x 3 x 224 x 224 |
| `cnn_lstm` (CNN + LSTM) | ResNet18 turns every frame into 512 features, an LSTM reads them in temporal order | T x 3 x 224 x 224 |
| `r3d` (R3D) | 3D convolutional network r3d_18, models space and time together in every layer | 3 x T x 112 x 112 |

T is the number of frames per clip (8, 16, 32 or 64), sampled uniformly over the whole video.
Everything is controlled from one numbered console menu, no code changes are needed.


## 1. Requirements

- Python 3.10 or newer (tested with Python 3.14 on Windows 11).
- An NVIDIA GPU with CUDA is strongly recommended (tested on a GeForce GTX 1080, 8 GB).
  Prediction also works on the CPU, training on the CPU is very slow.
- Disk space: about 7 GB for the UCF101 videos and 5 GB for the 16-frame cache of the 14 classes
  (the optional 8, 32 and 64-frame caches need about 2.5, 10 and 20 GB more).
- An internet connection for the first training: torchvision downloads the pretrained weights
  (ResNet18 on ImageNet, r3d_18 on Kinetics-400) once.


## 2. Installation

All commands are run in the project root (the folder with this file).

Create and activate a virtual environment:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

On Linux or macOS the second command is `source .venv/bin/activate`.

Install PyTorch first, from the PyTorch index (CUDA 12.6 build):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Without an NVIDIA GPU use the CPU build instead: `pip install torch torchvision`.

Install the remaining dependencies and the project itself. `requirements.txt` ends with `-e .`, which
installs the packages from `src/` (`dataset`, `models`, `training`) in editable mode:

```bash
pip install -r requirements.txt
```

Check that PyTorch sees the GPU (prints the version and `True`):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```


## 3. Dataset preparation

1. Download UCF101 from https://www.crcv.ucf.edu/data/UCF101.php (`UCF101.rar`) and extract it into
   the project root, so that every class has its own folder:

   ```
   UCF-101/
       PushUps/v_PushUps_g01_c01.avi
       Biking/v_Biking_g01_c01.avi
       ...
   ```

2. Decode the videos of the 14 classes into the frame cache and create the train / validation / test
   split:

   ```bash
   python scripts/prepare_dataset.py --classes PushUps WallPushups BodyWeightSquats Lunges JumpingJack JumpRope BenchPress CleanAndJerk Basketball BasketballDunk Biking Diving HorseRiding PlayingGuitar
   ```

   This writes `data/cache_240/` (16 frames per video, 240 x 240 pixels, one `.npy` file per class)
   and `data/splits/split1_14cls.json` (official UCF101 split 1: groups 1-7 test, 8-10 validation,
   11-25 training). Videos are decoded only once, training then reads the frames from this cache.

3. Optional, for training with another number of frames per clip, build one more cache per frame
   count. The split file is identical for all caches:

   ```bash
   python scripts/prepare_dataset.py --num-frames 32 --cache-dir data/cache_240_t32 --classes PushUps WallPushups BodyWeightSquats Lunges JumpingJack JumpRope BenchPress CleanAndJerk Basketball BasketballDunk Biking Diving HorseRiding PlayingGuitar
   ```

   Use `--num-frames 8 --cache-dir data/cache_240_t8` or `--num-frames 64 --cache-dir data/cache_240_t64`
   in the same way. `python scripts/prepare_dataset.py --help` lists all options.

The menu item "Prepare dataset" (section 4) runs the same script without options, which caches all
101 classes (about 35 GB).


## 4. Running the program

Start the main menu:

```bash
python scripts/main.py
```

```
What to run:
  1. Prepare dataset (videos -> cache + split)  (default)
  2. Train a model
  3. Test a trained model
  4. Predict on new videos
  5. UCF101 test report with per-clip images
  6. Exit
> [1]
```

Every choice is made by typing its number and pressing Enter; Enter alone keeps the default shown in
brackets. After each action the menu comes back, Ctrl+C stops the current action.

| Menu item | Script (can also be run directly) | Results |
|---|---|---|
| 1. Prepare dataset | `scripts/prepare_dataset.py` | `data/cache_240/`, `data/splits/` |
| 2. Train a model | `scripts/train.py` | `runs/<run>/`: `best.pt`, `run_config.json`, `history.json`, `learning_curves.png`, `metrics.json`, `classification_report.txt`, `confusion_matrix.csv/.png` (test set) |
| 3. Test a trained model | `scripts/evaluate.py` | `runs/<run>/eval_test/` or `eval_val/` |
| 4. Predict on new videos | `scripts/predict.py` | `new_videos_results/<model>/t<frames>/<run>/<frame area>/`: one image per video, `predictions.csv`, metrics |
| 5. UCF101 test report | `scripts/report_ucf101_test.py` | `ucf101_test_results/<run>/`: one image per test clip, `predictions.csv`, metrics |

Training needs a prepared cache (section 3). Testing, prediction and the report need at least one
trained run in `runs/`.


## 5. Example usage

### 5.1 Train R3D with 16 frames per clip

Type the numbers on the right of `>`; an empty answer means Enter (default).

```
python scripts/main.py

What to run:
  ...
> [1] 2

Model:
  1. frame_cnn  (default)
  2. cnn_lstm
  3. r3d
> [1] 3

Split:
  1. split1_101cls.json (101 classes)
  2. split1_12cls.json (12 classes)
  3. split1_14cls.json (14 classes)  (default)
> [3]

Frames per clip:
  1. 8 frames, 240x240 (cache_240_t8)
  2. 16 frames, 240x240 (cache_240)  (default)
  3. 32 frames, 240x240 (cache_240_t32)
  4. 64 frames, 240x240 (cache_240_t64)
> [2]

Trainable part of r3d_18:
  1. none
  2. layer4  (default)
  3. all
> [2]

Training settings:
  1. defaults: 20 epochs, batch 8, lr 0.0001 cosine, patience 10, seed 42  (default)
  2. custom
> [1]

Run name [r3d_layer4_t16_14cls_s42]:
--------------------------------------------------
model      r3d  {'trainable': 'layer4', 'dropout': 0.3}
training   {'epochs': 20, 'batch_size': 8, 'lr': 0.0001, 'weight_decay': 0.0001, 'grad_clip': 1.0, 'patience': 10, 'lr_schedule': 'cosine'}
data       split1_14cls.json, 16 frames (cache_240), image 112, seed 42
output     ...\runs\r3d_layer4_t16_14cls_s42
--------------------------------------------------

Start training?
  1. start  (default)
  2. cancel
> [1]
```

Only the caches that exist are listed under "Frames per clip". The training prints the loss and
accuracy of every epoch, keeps the epoch with the lowest validation loss and finally evaluates it on
the 535 test videos. With 16 frames it takes about 8 minutes for R3D and CNN + LSTM and 3 minutes for
FrameCNN on a GTX 1080. For CNN + LSTM the menu also asks for the recurrent layer (LSTM or GRU) and
how the sequence is summarised (last hidden state or mean).

### 5.2 Predict the activity in a new video

Put the videos into `new_videos/`. A video stored in a folder named after a trained class (for example
`new_videos/JumpingJack/JumpingJack_00.mp4`) gets that class as its true label, so the prediction is
marked as correct or wrong and the accuracy is computed. Videos in other folders are only predicted.

```
python scripts/main.py

What to run:
  ...
> [1] 4

Run to predict with:
  1. r3d_layer4_t32_14cls_s44         test acc 0.9645  F1 macro 0.9613  (default)
  2. cnn_lstm_layer4_lstm_last_t32_14cls_s44 test acc 0.8654  F1 macro 0.8430
  ...
> [1] 1

Video file or folder (put new videos into ...\new_videos to use the default)
Path [...\new_videos]: new_videos/JumpingJack/JumpingJack_00.mp4

Frame area:
  1. auto: square crop for landscape videos, whole frame for portrait videos  (default)
  2. center square crop (as in training)
  3. whole frame, no crop
> [1]
```

The run list shows the trained runs in `runs/`, newest first. Enter at the path prompt predicts all
videos in `new_videos/` and its subfolders. Output:

```
r3d_layer4_t32_14cls_s44: 1 video(s), 32 frames, auto: square crop for landscape videos, whole frame for portrait videos

JumpingJack_00.mp4  (square crop)  correct
  1. JumpingJack         81.1%
  2. BodyWeightSquats    10.8%
  3. JumpRope             3.6%

accuracy on 1 labeled videos: top-1 1/1 = 100.0%, top-3 1/1 = 100.0%, F1 macro 1.000
images, predictions.csv, metrics, report, confusion matrix -> ...\new_videos_results\r3d\t32\r3d_layer4_t32_14cls_s44\auto
```

The result folder holds an image per video with 8 of the sampled frames and the 3 most probable
classes. Prediction replaces the earlier results of the same run and frame area, so copy them away
first if you want to keep them.

### 5.3 Test a trained model again

Menu item 3 asks for a run and for the split part (`test` or `val`), rebuilds the model from
`best.pt` and `run_config.json` and prints accuracy and F1 macro:

```bash
python scripts/evaluate.py
```


## 6. Project structure

```
scripts/        console programs: main.py (menu), prepare_dataset.py, train.py, evaluate.py,
                predict.py, report_ucf101_test.py, cli.py (menu helpers)
src/dataset/    frame sampling from videos, .npy cache, group-based split, augmentation, PyTorch dataset
src/models/     FrameCNN, CNN + LSTM and R3D, input size and normalisation of each model
src/training/   training loop, best-epoch selection, early stopping, metrics and plots
UCF-101/        UCF101 videos (downloaded, section 3)
data/           frame caches and split files (created by prepare_dataset.py)
runs/           trained models and their test results
new_videos/     own videos for prediction
```


## 7. Troubleshooting

- `no cache in ...\data holds all classes of split1_14cls.json, run prepare_dataset.py first`: the
  cache for the chosen split is missing, run the command from section 3.
- `no trained runs in runs/, train a model first`: testing and prediction need a trained run.
- `ModuleNotFoundError: No module named 'dataset'`: the project is not installed, run
  `pip install -r requirements.txt` in the activated environment.
- `torch.cuda.is_available()` prints `False`: the CPU build of PyTorch is installed or the NVIDIA
  driver is missing; reinstall PyTorch with the `--index-url` command from section 2.
