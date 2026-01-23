# Industrial-Layout-LLM: Generative 2D Work Area Design

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Llama-3](https://img.shields.io/badge/Model-Llama--3.2--1B-orange)](https://huggingface.co/meta-llama/Llama-3.2-1B)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An industrial-grade framework for fine-tuning Large Language Models (LLMs) to generate optimized 2D layouts for work areas. This project leverages **Llama-3.2-1B** and **Parameter-Efficient Fine-Tuning (PEFT/LoRA)** to transform user specifications into valid, non-overlapping JSON layout configurations.



## 🎯 Project Overview
Designing industrial layouts (workbenches, shelves, and machinery) often involves complex spatial constraints. This project treats layout generation as a sequence-to-sequence problem, training an LLM to understand:
- **Spatial Relationships:** U-shaped arrangements for workbenches and linear alignment for shelves.
- **Constraint Satisfaction:** Avoiding object overlap and adhering to boundary dimensions.
- **Attribute Masking:** Robustness in generating full layouts from partial user specifications.

## 🏗️ Project Structure
The repository follows a professional software engineering layout:

```text
layout-llm-industrial/
├── config/              # YAML configurations for hyperparams & paths
├── data/                # Dataset management (raw and processed)
├── docs/                # MSc Thesis Report and technical diagrams
├── src/                 # Core Engine Room
│   ├── core/            # Model & Tokenizer initialization (Llama-3 + LoRA)
│   ├── data_loader/     # Tokenization, attribute masking, and chunking
│   ├── training/        # Fine-tuning loops, evaluation, and logging
│   └── inference/       # Generation logic and post-processing
├── tests/               # Unit tests for spatial validation logic
|__ inspect_data.py
|__ run_train.py
|__ run_inference.py
|__ run_data_pipeline.py
└── README.md
