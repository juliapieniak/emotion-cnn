# Emotion Recognition CNN

A convolutional neural network built from scratch in **PyTorch** that recognises 7 facial emotions
(angry, disgust, fear, happy, neutral, sad, surprise) on the **FER2013** dataset, extended into an
end-to-end pipeline: **photo → face detection (MTCNN) → emotion prediction**.

![Random test samples – ground truth vs prediction](images/predictions.png)

## Results

| Metric | Value |
|---|---|
| Test accuracy (7,178 unseen images) | **62.4%** |
| Validation accuracy | 62.4% |
| Human accuracy on FER2013 (reference) | ~65% |

Best-recognised emotions: **happy (87%)**, **surprise (76%)** and neutral (66%).
The hardest one is **fear (29%)**, which is often confused with sad and surprise.

![Confusion matrix](images/confusion.png)

## End-to-end pipeline

MTCNN finds the face on a regular photo, the face is cropped, converted to 48×48 grayscale,
normalised the same way as the training data, and classified by the CNN.

| | |
|---|---|
| ![happy](images/e2e-happy.png) | ![neutral](images/e2e-neutral.png) |

*Photos: Unsplash.*

## Experiments

The final architecture was chosen through a series of experiments:

1. **Optimizer and learning rate** – Adam vs SGD, 6 combinations of learning rates → Adam, lr = 0.001
2. **Channels and dropout** – 3 conv blocks (64–128–256), no dropout vs 0.25 vs 0.5 → dropout 0.25; plus a longer 60-epoch run to check overfitting
3. **Depth and BatchNorm** – 4 conv blocks (up to 512 channels), with and without BatchNorm → BatchNorm wins

![Validation accuracy and loss](images/training.png)

Final model (`EmotionCNN_3_2`): 4 conv blocks (Conv → BatchNorm → ReLU → MaxPool → Dropout 0.25),
two fully connected layers of 256 with BatchNorm and dropout, Adam (lr = 0.001), 20 epochs.

## Dataset

[FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) – 28,709 training and 7,178 test images
(48×48 grayscale). The training set is split 80/20 into train and validation.
The data is not included in this repository – the notebook downloads it with `kaggle-cli`.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab emotion_cnn.ipynb
```

Training runs on Apple Silicon (MPS), CUDA or CPU. Trained weights (`experiments_results.pt`) are not
included because of their size – run the training cells to create them.

## Tech stack

Python · PyTorch · torchvision · scikit-learn · matplotlib · facenet-pytorch (MTCNN)
