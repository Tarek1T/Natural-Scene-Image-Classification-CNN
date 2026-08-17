# Natural Scene Image Classification using CNN

A deep learning project for **natural scene image classification** using
a custom **Convolutional Neural Network (CNN)** trained on the **Intel
Image Classification** dataset from Kaggle.

The project follows a complete image-classification workflow: dataset
loading, preprocessing, visualization, CNN construction, training with
callbacks, evaluation, confusion-matrix analysis, learned-filter
visualization, misclassification analysis, and single-image prediction.

------------------------------------------------------------------------

## Project Overview

The goal is to classify an input image into one of six scene categories:

-   `buildings`
-   `forest`
-   `glacier`
-   `mountain`
-   `sea`
-   `street`

Given an image, the CNN learns visual patterns and predicts the most
likely scene class.

### Example

``` text
Input Image
     ↓
Image Preprocessing
     ↓
Convolutional Neural Network
     ↓
Softmax Classification
     ↓
One of 6 Scene Classes
```

------------------------------------------------------------------------

## Dataset

The project uses the **Intel Image Classification** dataset:

**Kaggle:** `puneet6060/intel-image-classification`

The dataset is downloaded in Google Colab using `kagglehub`:

``` python
import kagglehub

path = kagglehub.dataset_download(
    "puneet6060/intel-image-classification"
)

print("Path to dataset files:", path)
```

### Dataset Structure

``` text
/kaggle/input/intel-image-classification/
├── seg_train/
│   └── seg_train/
│       ├── buildings/
│       ├── forest/
│       ├── glacier/
│       ├── mountain/
│       ├── sea/
│       └── street/
│
├── seg_test/
│   └── seg_test/
│       ├── buildings/
│       ├── forest/
│       ├── glacier/
│       ├── mountain/
│       ├── sea/
│       └── street/
│
└── seg_pred/
    └── seg_pred/
```

For this project:

-   `seg_train/seg_train` is split into **80% training** and **20%
    validation**.
-   `seg_test/seg_test` is kept separate and used for the **final
    evaluation**.
-   `seg_pred` is not required for the training/evaluation pipeline.

------------------------------------------------------------------------

## Technologies & Libraries

-   Python
-   TensorFlow / Keras
-   NumPy
-   Matplotlib
-   Scikit-learn
-   KaggleHub
-   Google Colab

------------------------------------------------------------------------

## Image Preprocessing

Images are resized to:

``` text
150 × 150 × 3
```

Pixel values are normalized from:

``` text
[0, 255] → [0, 1]
```

The dataset is loaded using:

``` python
tf.keras.utils.image_dataset_from_directory()
```

The labels are converted to one-hot representations before training.

------------------------------------------------------------------------

## CNN Architecture

The model is a custom CNN based on the CNN workflow used in the
reference notebooks.

### Architecture

``` text
Input: 150 × 150 × 3

        ↓

Conv2D
64 filters
7 × 7 kernel
stride = 2
ReLU

        ↓

MaxPooling
2 × 2

        ↓

BatchNormalization

        ↓

Conv2D
128 filters
3 × 3 kernel
ReLU

        ↓

MaxPooling
2 × 2

        ↓

BatchNormalization

        ↓

Conv2D
128 filters
3 × 3 kernel
ReLU

        ↓

MaxPooling
2 × 2

        ↓

BatchNormalization

        ↓

Flatten

        ↓

Dropout(0.5)

        ↓

Dense(256, ReLU)

        ↓

Dropout(0.2)

        ↓

Dense(64, ReLU)

        ↓

Dropout(0.1)

        ↓

Dense(6, Softmax)
```

### Compilation

The model uses:

-   **Optimizer:** RMSprop
-   **Initial learning rate:** `0.001`
-   **Loss:** Categorical Crossentropy
-   **Metric:** Accuracy

------------------------------------------------------------------------

## Training Strategy

The model is trained for up to **30 epochs** with three callbacks.

### Early Stopping

``` python
EarlyStopping(
    monitor="val_loss",
    patience=12,
    restore_best_weights=True
)
```

This stops training when validation loss stops improving and restores
the best weights.

### Learning Rate Reduction

``` python
ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5
)
```

The learning rate is reduced when validation loss stops improving.

### Model Checkpoint

``` python
ModelCheckpoint(
    monitor="val_accuracy",
    mode="max",
    save_best_only=True
)
```

The best model according to validation accuracy is saved to:

``` text
/content/intel_cnn_best.keras
```

------------------------------------------------------------------------

## Evaluation

The final model is evaluated on the separate test dataset.

The notebook reports:

-   Test Loss
-   Test Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion Matrix
-   Balanced Accuracy
-   BER (Balanced Error Rate)

### Balanced Accuracy

Balanced accuracy is calculated using:

``` python
balanced_accuracy_score(y_true, y_pred)
```

### BER

The project calculates:

``` python
BER = 1 - Balanced Accuracy
```

This is useful when comparing performance across multiple classes.

------------------------------------------------------------------------

## Visualizations

The notebook includes several visual analyses.

### 1. Sample Images

Examples from the training dataset are displayed with their class
labels.

### 2. Class Distribution

The number of training samples in each class is visualized to inspect
class balance.

### 3. Training Curves

Training and validation:

-   Loss
-   Accuracy

are plotted across epochs.

### 4. Confusion Matrix

The confusion matrix shows which classes are correctly classified and
which classes are commonly confused.

### 5. CNN Filters

The learned filters of the first convolutional layer are visualized to
inspect low-level features learned by the CNN.

### 6. Misclassified Images

The notebook displays examples where:

``` text
True Class ≠ Predicted Class
```

This helps analyze the model's mistakes.

------------------------------------------------------------------------

## Single Image Prediction

The notebook also contains a simple inference function for testing the
trained model on a new image.

Run:

``` python
predict_uploaded_image()
```

Then upload an image from your computer.

The model returns:

``` text
Prediction: mountain
Confidence: 95.70%
```

along with the probability assigned to each of the six classes.

------------------------------------------------------------------------

## Project Workflow

``` text
Kaggle Dataset
      ↓
KaggleHub Download
      ↓
Load Images
      ↓
Resize to 150 × 150
      ↓
Normalize Pixel Values
      ↓
Train / Validation Split
      ↓
CNN
      ↓
Batch Normalization
      ↓
Dropout
      ↓
RMSprop Optimization
      ↓
Callbacks
      ├── EarlyStopping
      ├── ReduceLROnPlateau
      └── ModelCheckpoint
      ↓
Best Model
      ↓
Test Set Evaluation
      ↓
Classification Report
      ↓
Confusion Matrix
      ↓
Balanced Accuracy / BER
      ↓
Misclassification Analysis
      ↓
Single Image Prediction
```

------------------------------------------------------------------------

## Results

During training, the best validation performance shown in the training
run was:

-   **Best validation accuracy:** approximately **97.54%**
-   **Best epoch:** **24**

The training process restored the weights from the best epoch after
completing the allowed training schedule.

> The final test accuracy should be taken from the test-set evaluation
> cell in the notebook rather than inferred from validation accuracy.

------------------------------------------------------------------------

## How to Run

### Option 1 --- Google Colab

1.  Open the notebook in Google Colab.
2.  Enable GPU if available: `Runtime → Change runtime type → GPU`
3.  Run the cells from top to bottom.
4.  `kagglehub` downloads the dataset automatically.
5.  Wait for training to finish.
6.  Review the evaluation metrics and visualizations.
7.  Optionally run the single-image prediction cell.

### Option 2 --- Local Environment

Install the main dependencies:

``` bash
pip install tensorflow numpy matplotlib scikit-learn kagglehub
```

Then run the notebook in Jupyter or convert it to a Python script.

------------------------------------------------------------------------

## Repository Structure

A recommended GitHub structure is:

``` text
Natural-Scene-Image-Classification-CNN/
│
├── Natural_Scene_Image_Classification_CNN.ipynb
├── README.md
└── requirements.txt
```

The dataset itself should **not** be uploaded to the repository because
of its size. The notebook downloads it using KaggleHub.

------------------------------------------------------------------------

## Future Improvements

Possible extensions include:

-   Data augmentation
-   Transfer learning using architectures such as MobileNetV2, ResNet50,
    or EfficientNet
-   Hyperparameter tuning
-   Learning-rate scheduling experiments
-   Comparing multiple CNN architectures
-   Grad-CAM visualization
-   Real-time scene classification
-   A web demo using Streamlit or Gradio

------------------------------------------------------------------------

## Conclusion

This project demonstrates an end-to-end **multi-class image
classification pipeline using a custom CNN**.

It covers both the modeling side and the evaluation/interpretation side
of a computer-vision project, including:

-   preprocessing
-   CNN design
-   regularization
-   callback-based training
-   model checkpointing
-   quantitative evaluation
-   confusion-matrix analysis
-   learned-filter visualization
-   error analysis
-   single-image inference

The project can serve as a foundation for more advanced computer-vision
experiments such as transfer learning and deployment.

------------------------------------------------------------------------

## Author

**Tarek**

Built as a CNN / Computer Vision project using TensorFlow and Keras.
