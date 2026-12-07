# Fetal Brain Scan Abnormality Classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/10LxWgF-KBXRBJz1IK1UyRz8W-hbRt-jf)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Model](https://img.shields.io/badge/Architecture-EfficientNetV2B0-green)

A deep learning image classification pipeline built with TensorFlow/Keras and **EfficientNetV2-B0** to detect and classify fetal brain abnormalities from ultrasound scans across **16 distinct classes**. The project includes automated dataset ingestion via Roboflow, class-imbalance mitigation, transfer learning with selective fine-tuning, comprehensive evaluation metrics, and single-image inference with top-3 differential diagnoses.

---

## Original Google Colab Notebook
You can view, copy, or run the original training notebook directly in Google Colab:  
**[FetalBrainScan_Project(Final).ipynb](https://colab.research.google.com/drive/10LxWgF-KBXRBJz1IK1UyRz8W-hbRt-jf)**

---

## Dataset & Preprocessing
* **Source:** Roboflow (`hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound`, Version 1) downloaded in folder-structured classification format.
* **Image Resolution:** Resized to `224 × 224 × 3` (optimal input resolution for EfficientNetV2-B0).
* **Data Pipeline:** Built with `tf.keras.utils.image_dataset_from_directory` using a batch size of `32` and fixed random seed (`123`) for reproducibility. Optimized with `tf.data.AUTOTUNE`, `.cache()`, `.shuffle(1000)`, and `.prefetch()`.
* **Class Alignment:** Automatically verifies and creates any missing class subdirectories in the validation split to ensure strict label index alignment between training and validation sets.
* **Data Augmentation:** Applied on-the-fly during training using horizontal flipping, random rotation (`0.1`), and random zoom (`0.1`).

---

## Model Architecture & Training Strategy

### 1. Transfer Learning Backbone
* **Base Model:** `EfficientNetV2B0` pre-trained on ImageNet (`include_top=False`). EfficientNetV2 handles pixel scaling internally, eliminating the need for a separate rescaling layer.
* **Selective Fine-Tuning:** All base layers are frozen except the **top 30 layers**, allowing the network to adapt high-level feature extractors specifically to ultrasound textures without overfitting.

### 2. Custom Classification Head
```text
Input (224x224x3)
  └── Data Augmentation (RandomFlip, RandomRotation, RandomZoom)
        └── EfficientNetV2B0 Backbone (Top 30 layers trainable)
              └── GlobalAveragePooling2D
                    └── BatchNormalization -> Dropout (0.4)
                          └── Dense (256 units, ReLU)
                                └── BatchNormalization -> Dropout (0.3)
                                      └── Output Dense (16 units, Softmax)