# Vision Transformer (ViT) — Paper Implementation

A PyTorch implementation of the Vision Transformer (ViT) architecture inspired by the research paper **"An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale."**

This project implements a compact Vision Transformer from scratch and evaluates it on the FoodVision Mini dataset for three-class image classification: Pizza, Steak, and Sushi.

## Research Paper

**Title:** An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale

**Authors:** Alexey Dosovitskiy et al.

**Paper:** [Read on arXiv](https://arxiv.org/abs/2010.11929)

## Project Overview

The objective of this project is to understand and implement the core Vision Transformer architecture using PyTorch.

Instead of using a pre-built ViT model, the main architecture components are implemented individually:

- Patch Embedding
- Learnable Classification Token (CLS)
- Positional Embeddings
- Multi-Head Self-Attention
- Transformer Encoder
- MLP Block
- Classification Head

## Model Architecture

The model follows the main Vision Transformer processing pipeline:

1. Input Image
2. Patch Embedding
3. CLS Token and Positional Embedding
4. Transformer Encoder Blocks
5. Layer Normalization
6. Classification Head
7. Output Predictions

## Configuration

| Parameter | Value |
|---|---:|
| Image Size | 224 × 224 |
| Patch Size | 16 × 16 |
| Number of Patches | 196 |
| Embedding Dimension | 192 |
| Attention Heads | 3 |
| Transformer Layers | 4 |
| MLP Size | 768 |
| Number of Classes | 3 |
| Total Parameters | 1,966,083 |
| Batch Size | 8 |
| Training Device | CPU |

**Note:** This is a compact ViT configuration designed for experimentation on limited hardware. It is not an exact reproduction of the ViT-Base/16 configuration or the original paper's large-scale experiments.

## Dataset

The project uses the FoodVision Mini dataset.

**Classes:**
- Pizza
- Steak
- Sushi

Dataset distribution:

| Split | Images |
|---|---:|
| Training | 180 |
| Validation | 45 |
| Testing | 75 |
| Total | 300 |

The original training dataset was divided into training and validation subsets using stratified splitting.

## Training Results

### Initial Baseline Experiment

| Metric | Result |
|---|---:|
| Epochs | 10 |
| Training Accuracy | 75.56% |
| Test Accuracy | 46.67% |
| Test Loss | 1.0672 |

### Validation-Based Experiment

| Metric | Result |
|---|---:|
| Epochs | 15 |
| Best Validation Accuracy | 71.11% |
| Best Epoch | 5 |
| Best Model Checkpoint | vit_best_model.pth |

**Important:** The 46.67% test accuracy belongs to the initial baseline model, not the later best-validation checkpoint. The final test performance of the best-validation checkpoint has not yet been established.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow

## Project Structure

```text
FoodVision-ViT-Paper-Replication/
│
├── data/
│   ├── train/
│   └── test/
│
├── models/
│   ├── vit_model.pth
│   └── vit_best_model.pth
│
├── outputs/
│
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── inspect_data.py
│   ├── data_setup.py
│   ├── patch_embedding.py
│   ├── positional_embedding.py
│   ├── transformer_encoder.py
│   ├── vit_model.py
│   ├── train.py
│   └── evaluate.py
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/FoodVision-ViT-Paper-Replication.git
```

Navigate into the project:

```bash
cd FoodVision-ViT-Paper-Replication
```

Create a virtual environment:

```bash
py -m venv .venv
```

Activate it using Git Bash:

```bash
source .venv/Scripts/activate
```

Install PyTorch CPU version:

```bash
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Install other dependencies:

```bash
py -m pip install matplotlib pandas numpy pillow tqdm torchinfo scikit-learn
```

## Usage

### 1. Download Dataset

```bash
py src/download_data.py
```

### 2. Inspect Dataset

```bash
py src/inspect_data.py
```

### 3. Prepare DataLoaders

```bash
py src/data_setup.py
```

### 4. Test Patch Embedding

```bash
py src/patch_embedding.py
```

### 5. Test Positional Embedding

```bash
py src/positional_embedding.py
```

### 6. Test Transformer Encoder

```bash
py src/transformer_encoder.py
```

### 7. Test Complete ViT Model

```bash
py src/vit_model.py
```

### 8. Train Model

```bash
py src/train.py
```

### 9. Evaluate Model

```bash
py src/evaluate.py
```

## Key Learnings

Through this project, I explored:

- Vision Transformer architecture.
- Image patch extraction and embedding.
- Self-attention mechanisms.
- Positional encoding.
- Transformer encoder implementation.
- Image classification using PyTorch.
- Model training and validation.
- Evaluation using precision, recall, F1-score, and confusion matrix.

## Future Improvements

- Experiment with different embedding dimensions.
- Compare different numbers of Transformer layers.
- Implement learning-rate scheduling and regularization experiments.
- Add training and validation accuracy/loss plots.
- Compare the custom ViT with a pretrained Vision Transformer.
- Investigate performance improvements using larger datasets.

## Author

**Hassam Ahmad**

Computer Science Student | Python Developer | AI & Machine Learning Enthusiast

- GitHub: [hassamahmad649-dotcom](https://github.com/hassamahmad649-dotcom)
- LinkedIn: [Hassam Ahmad](https://www.linkedin.com/)

---

**Disclaimer:** This is an educational implementation inspired by the original Vision Transformer research paper. It reproduces selected architectural concepts, not the complete original experimental setup or reported results.