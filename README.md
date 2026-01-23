# Industrial-Layout-LLM: Generative 2D Work Area Design

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Llama-3](https://img.shields.io/badge/Model-Llama--3.2--1B-orange)](https://huggingface.co/meta-llama/Llama-3.2-1B)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Weights & Biases](https://img.shields.io/badge/Weights_&_Biases-Enabled-gold)](https://wandb.ai/)

An industrial-grade framework for fine-tuning Large Language Models (LLMs) to generate optimized 2D layouts for work areas. This project leverages **Llama-3.2-1B** and **QLoRA (4-bit Quantized Low-Rank Adaptation)** to transform user specifications into valid, non-overlapping JSON layout configurations.

---

## 🎯 Project Overview
Designing industrial layouts (workbenches, shelves, and machinery) involves complex spatial constraints. This project treats layout generation as a structured sequence-to-sequence problem, training an LLM to understand:
- **Spatial Relationships:** Adhering to U-shaped arrangements for workbenches and linear alignment for shelves.
- **Constraint Satisfaction:** Ensuring zero object overlap and adhering to boundary dimensions.
- **Attribute Masking:** Maintaining robustness when generating full layouts from partial or highly-masked user specifications.



---

## 🏗️ Project Structure
The repository follows a professional modular software engineering layout, separating core logic into a dedicated `src/` package.

```text
layout-llm-industrial/
├── config/                  # YAML configurations for Hyperparams & Paths
├── data/                    # Dataset management (Raw JSONs and HF Processed)
├── checkpoints/             # Saved LoRA adapters and optimizer states (.pt)
├── src/                     # Core Engine Room
│   ├── core/                # Model & Tokenizer Factory (Quantization logic)
│   ├── data_loader/         # Normalization, Tokenization, and Masking logic
│   ├── training/            # Advanced Training Engine
│   │   ├── trainer.py       # LayoutTrainer: Main loop with Gradient Accumulation
│   │   ├── logger.py        # WandB Integration & Step/Epoch logging
│   │   ├── evaluator.py     # Validation loop (Loss & Perplexity metrics)
│   │   └── checkpoint_handler.py # Robust state saving/loading for QLoRA
│   ├── inference/           # Generation engine and Prompt Engineering
│   ├── evaluation/          # Quantitative thesis metrics (NOC, TAC, ODC)
│   └── visualization/       # Matplotlib-based rendering for qualitative analysis
├── run_data_pipeline.py     # Aggregates and prepares HF datasets
├── run_train.py             # Entry: Executes the Fine-Tuning pipeline
├── run_generation_main.py   # Entry: Runs batch inference on the test set
├── run_evaluation_main.py   # Entry: Computes quantitative performance reports
├── run_visualization.py     # Entry: Generates qualitative comparison plots
├── clear_gpu.py             # Utility: Deep VRAM cleanup (GC & CUDA cache)
└── inspect_data.py          # Utility: Verifies tokenized data samples

```

---

## 📝 Detailed File Breakdown

### 🛠️ Execution Entry Points (Root)

* **`run_train.py`**: The orchestration script for training. It builds the model via `src.core`, prepares data via `src.data_loader`, and hands over control to the `LayoutTrainer`.
* **`run_data_pipeline.py`**: Locates local generators in `raw_data`, normalizes coordinates to a unit square, and saves the final HuggingFace datasets.
* **`run_generation_main.py`**: Performs batch inference. It uses the `InferenceEngine` to generate multiple samples per prompt, utilizing `json_repair` to fix LLM syntax errors.
* **`run_visualization.py`**: Translates JSON coordinates into 2D floor plans. This is the primary tool for verifying **U-shape** and **Linear** arrangement adherence.

### 🧠 Core Training Modules (`src/training/`)

* **`trainer.py`**: Implements the `LayoutTrainer`. It supports **Mixed Precision (FP16/BF16)** via `GradScaler` and handles gradient accumulation for large effective batch sizes.
* **`checkpoint_handler.py`**: A critical component for QLoRA. It saves only the **trainable LoRA adapters**, preventing errors caused by trying to save/reload 4-bit quantized base weights.
* **`logger.py`**: Synchronizes training progress with **Weights & Biases (W&B)**. It tracks "raw" steps vs "accumulated" steps and logs sample predictions for real-time monitoring.
* **`evaluator.py`**: Computes validation loss and **Perplexity** during the training process to monitor for over-fitting.

---

## 🚀 Execution Flow

### 1. Data Preparation

```bash
python run_data_pipeline.py

```

*Normalizes coordinates  Generates Masked Prompts  Saves HF Datasets.*

### 2. Fine-Tuning (LoRA)

```bash
python run_train.py

```

*Initializes Llama-3 (4-bit)  Injects LoRA Adapters  Starts WandB Logging  Trains and saves Checkpoints.*

### 3. Benchmarking & Evaluation

```bash
python run_generation_main.py
python run_evaluation_main.py

```

*Batch generates samples  Computes statistical metrics (NOC Accuracy, Spatial Validity).*

### 4. Qualitative Analysis

```bash
python run_visualization.py

```

*Renders side-by-side PNG comparisons of Ground Truth vs. Predicted Layouts.*

---

## 📊 Evaluation Metrics

As defined in the thesis, the model is evaluated on:

1. **NOC (Number of Objects):** Ability to match the count requested in the prompt.
2. **ODC (Object Dimensions):** Consistency in object sizes across generation.
3. **Spatial Accuracy:** Binary check for zero overlaps and adherence to arrangement heuristics (U-shape/Linear).

---

### 📜 Citation

```bibtex
@mastersthesis{hanna2025llm,
  title={Leveraging Large Language Models for Generating 2D Layout in Industrial Work Areas},
  author={Hanna, Marco},
  school={University of Hildesheim},
  year={2025}
}

```

```

```
