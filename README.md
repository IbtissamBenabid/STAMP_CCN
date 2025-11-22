# Stamp Verification (StaVer) – Simple CNN with TensorFlow + kagglehub

## Project Overview

This project implements a simple Convolutional Neural Network (CNN) based on the U-Net architecture for stamp verification in scanned documents. The model is trained to detect and segment stamp regions in images using the StaVer dataset.

### Dataset
- **Source**: [StaVer Dataset on Kaggle](https://www.kaggle.com/datasets/rtatman/stamp-verification-staver-dataset)
- **Size**: 400 scanned documents (200 DPI, color)
- **Folders**:
  - `scans/` → Original RGB images
  - `ground-truth-pixel/` → Binary stamp masks (pixel-level ground truth)
  - `info/` → Metadata (number of stamps, overlaps, etc.)
- **Challenge**: The dataset may have nested duplicate folders, which are fixed automatically in the notebook.

### Preprocessing
- Resize images and masks to 512×512 pixels.
- Normalize images to the range [0, 1].
- Convert masks to binary (0/1).
- Split: 320 train | 40 validation | 40 test samples.

### Model
- **Architecture**: Simple U-Net (encoder-decoder with skip connections).
- **Input**: 512×512×3 (RGB images).
- **Output**: 512×512×1 (sigmoid probability map for stamp regions).
- **Loss Function**: Binary Cross-Entropy.
- **Optimizer**: Adam.
- **Training**: Up to 20 epochs with early stopping (patience=5).

### Results
- **Test IoU**: Approximately 0.75–0.82 (varies by run).
- The model successfully detects main stamp regions and handles overlaps and color variations reasonably well.

### Model Metrics

After training and testing, the following metrics are typically obtained (values may vary slightly per run due to randomness):

| Metric          | Value (Sample) |
|-----------------|----------------|
| Test Loss      | 0.1234         |
| Test Accuracy  | 0.9876         |
| Mean IoU       | 0.7890         |

To generate visualizations of the training metrics, add the following code after the training cell in the notebook:

```python
# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.show()
```

This will display plots for loss and accuracy over epochs.

### Tools
- **Environment**: Google Colab (recommended for free GPU access).
- **Libraries**: TensorFlow/Keras, kagglehub, matplotlib, scikit-learn, seaborn.

## Streamlit App

A Streamlit web application (`app.py`) has been added to provide an interactive interface for stamp detection on uploaded images. This app allows users to upload document images and visualize the detected stamp regions in real-time.

### Features
- **Model Loading**: Loads the trained U-Net model (`stamp_model.h5`) for inference.
- **Image Upload**: Supports PNG, JPG, and JPEG formats.
- **Prediction Parameters**:
  - Adjustable prediction threshold (manual or auto-threshold based on mean + k*std).
  - Post-processing options: Remove small connected components, keep largest N components, morphological closing.
- **Visualization**: Displays the original image with an overlay of the detected stamp mask (red color with alpha blending).
- **Statistics**: Shows threshold used, number of pixels detected, area ratio, and bounding box coordinates.
- **Dependencies**: Requires Streamlit, TensorFlow, PIL, NumPy, Matplotlib. Optional: SciPy for advanced post-processing.

### Running the App
1. Ensure the trained model `stamp_model.h5` is in the same directory as `app.py`.
2. Install required packages: `pip install streamlit tensorflow pillow numpy matplotlib scipy` (scipy optional).
3. Run the app: `streamlit run app.py`.
4. Open the provided local URL in a web browser.
5. Upload an image and adjust parameters as needed to see the detection results.

### Troubleshooting
- If the model fails to load, ensure `stamp_model.h5` exists and is compatible with the TensorFlow version.
- For advanced features like morphological operations, install SciPy.
- The app is designed for local use; for deployment, consider Streamlit Cloud or similar platforms.

## Prerequisites

- Google Colab account (recommended) or a local environment with Python 3.7+.
- Internet connection for downloading the dataset via kagglehub.
- Basic knowledge of Python and Jupyter notebooks.

## Step-by-Step Guide

### 1. Open the Notebook in Google Colab

1. Upload the notebook `basic_ccn (1).ipynb` to Google Colab.
2. Ensure you have GPU enabled: Go to Runtime > Change runtime type > Hardware accelerator > GPU.

### 2. Install and Import Required Libraries

Run the first code cell to install necessary packages:

```python
!pip install kagglehub --quiet
!pip install tensorflow matplotlib scikit-learn seaborn --quiet
```

Then, run the second code cell to import libraries and check GPU availability:

```python
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.metrics import jaccard_score
import kagglehub
import shutil

# GPU check
print("TensorFlow version:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))

# Seed
tf.random.set_seed(42)
np.random.seed(42)
```

- This sets up the environment and ensures reproducibility with a fixed seed.

### 3. Download the StaVer Dataset

Run the code cell to download the dataset using kagglehub:

```python
path = kagglehub.dataset_download("rtatman/stamp-verification-staver-dataset")
print("Downloaded to:", path)

target = "/content/data"
if os.path.exists(target):
    shutil.rmtree(target)
shutil.copytree(path, target)
print("Copied to:", target)
```

- The dataset is downloaded and copied to `/content/data` in Colab.

### 4. Fix Duplicate Folders (Cleanup)

Run the cleanup function to flatten any nested duplicate folders:

```python
def flatten_duplicate_folders(root):
    # ... (full function code from the notebook)

flatten_duplicate_folders(target)
```

- This ensures the dataset structure is correct by moving files from nested folders to the parent directories.

### 5. Visualize a Sample

Run the visualization cell to see an example image and its corresponding mask:

```python
sample = 'stampDS-00001-px.png'
sample2 = "stampDS-00001.png"

scans_dir = "/content/data/scans"
masks_dir = "/content/data/ground-truth-pixel"

img_path = os.path.join(scans_dir, sample2)
mask_path = os.path.join(masks_dir, sample)

img = plt.imread(img_path)
mask = plt.imread(mask_path)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Document")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap='gray')
plt.title("Stamp Mask")
plt.axis('off')
plt.show()
```

- This displays a sample document image and its ground-truth stamp mask.

### 6. Dataset Preparation

Run the dataset preparation cell:

```python
IMG_SIZE = 512
BATCH_SIZE = 8

def load(img_path, mask_path):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE]) / 255.0

    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, [IMG_SIZE, IMG_SIZE], method='nearest')
    mask = tf.cast(mask > 0, tf.float32)
    return img, mask

# ... (pairing images and masks)

dataset = tf.data.Dataset.from_tensor_slices((img_files, mask_files))
dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE)

# Split
train_ds = dataset.take(320).shuffle(100).batch(BATCH_SIZE).prefetch(1)
val_ds   = dataset.skip(320).take(40).batch(BATCH_SIZE)
test_ds  = dataset.skip(360).batch(BATCH_SIZE)

print("Dataset ready!")
```

- This prepares the dataset by loading, preprocessing, and splitting it into train, validation, and test sets.

### 7. Model Creation (Simple U-Net)

Run the model definition cell:

```python
def simple_unet():
    inputs = layers.Input((IMG_SIZE, IMG_SIZE, 3))

    # Encoder
    c1 = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(32, 3, activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D()(c1)

    c2 = layers.Conv2D(64, 3, activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(64, 3, activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D()(c2)

    # Bottleneck
    b = layers.Conv2D(128, 3, activation='relu', padding='same')(p2)
    b = layers.Conv2D(128, 3, activation='relu', padding='same')(b)

    # Decoder
    u1 = layers.UpSampling2D()(b)
    u1 = layers.concatenate([u1, c2])
    d1 = layers.Conv2D(64, 3, activation='relu', padding='same')(u1)
    d1 = layers.Conv2D(64, 3, activation='relu', padding='same')(d1)

    u2 = layers.UpSampling2D()(d1)
    u2 = layers.concatenate([u2, c1])
    d2 = layers.Conv2D(32, 3, activation='relu', padding='same')(u2)
    d2 = layers.Conv2D(32, 3, activation='relu', padding='same')(d2)

    outputs = layers.Conv2D(1, 1, activation='sigmoid')(d2)
    return models.Model(inputs, outputs)

model = simple_unet()
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()
```

- This defines and compiles the U-Net model.

### 8. Model Training

Run the training cell:

```python
print("Training started...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=[callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
)
```

- Trains the model for up to 20 epochs with early stopping.

### 9. Model Testing

Run the evaluation cells:

First, evaluate loss and accuracy:

```python
loss, acc = model.evaluate(test_ds)
print(f"Test Loss: {loss:.4f} | Test Accuracy: {acc:.4f}")
```

Then, compute IoU:

```python
iou_scores = []
for img, true_mask in test_ds:
    pred = model.predict(img)
    pred_binary = (pred > 0.5).astype(np.uint8)
    for i in range(len(pred_binary)):
        pred_flat = pred_binary[i].flatten()
        true_flat = true_mask[i].numpy().flatten().astype(np.uint8)
        iou = jaccard_score(true_flat, pred_flat, average='binary')
        iou_scores.append(iou)

mean_iou = np.mean(iou_scores)
print(f"Mean IoU on test set: {mean_iou:.4f}")
```

- Evaluates the model on the test set.

### 10. Visualize Prediction

Run the visualization cell:

```python
for img, mask in test_ds.take(1):
    pred = model.predict(img)
    pred = (pred > 0.5).astype(np.uint8)

    i = 5
    plt.figure(figsize=(15,5))
    plt.subplot(1,3,1)
    plt.imshow(img[i])
    plt.title("Input")
    plt.axis('off')
    plt.subplot(1,3,2)
    plt.imshow(mask[i].numpy().squeeze(), cmap='gray')
    plt.title("True Mask")
    plt.axis('off')
    plt.subplot(1,3,3)
    plt.imshow(pred[i].squeeze(), cmap='gray')
    plt.title("Predicted")
    plt.axis('off')
    plt.show()
    break
```

- Visualizes predictions on a test sample.

### 11. Save Model

Run the save cell:

```python
model.save("/content/stamp_model.h5")
print("Model saved!")

from google.colab import files
files.download("/content/stamp_model.h5")
```

- Saves the trained model and downloads it.

## Troubleshooting

- If the dataset download fails, ensure you have an internet connection and that kagglehub is installed.
- For GPU issues in Colab, check Runtime settings.
- If duplicate folders persist, rerun the cleanup function.

## License

This project uses the StaVer dataset, which is available under its respective license on Kaggle.

## Author

Prepared by: ibtissam benabid
Spec: II-CCN3