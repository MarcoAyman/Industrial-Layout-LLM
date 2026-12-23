# Industrial Layout Generation with a Fine-Tuned Llama 3.2-1B

Master's thesis, University of Hildesheim, in collaboration with Halocline GmbH (2025):
*Leveraging Large Language Models for Generating 2D Layout in Industrial Work Areas.*

The model turns a short JSON specification of a work area (area size, object types, counts and
sizes) into a complete 2D layout as JSON. Workbenches must form a U-shape, shelves must stand in a
line along the boundary, objects keep their clearances and must not overlap. Any field of the
specification can be left out, and the model fills in the rest.

<p align="center">
  <a href="docs/media/thesis-overview.mp4">
    <img src="docs/media/thesis-overview.gif" alt="Overview animation: a real masked JSON specification is typed in, the fine-tuned Llama 3.2-1B with a LoRA adapter streams the layout JSON while workbenches and shelves are drawn next to the ground truth, one generation with overlapping objects is highlighted, and the thesis and re-implementation results are shown as bars and figures" width="900">
  </a>
</p>
<p align="center"><sub>74 s overview rendered from this repository's data and results by docs/media/render_overview.py (<a href="docs/media/thesis-overview.mp4">MP4</a>).</sub></p>

![Project framework](docs/Project_Framework.jpg)

## Results

### Thesis (2025)

Llama 3.2-1B-Instruct fine-tuned with LoRA and 8-bit quantization on one 8 GB GPU.
Spatial accuracy is the share of generated layouts that pass all spatial rules
(U-shaped workbenches, linear shelves, clearances, no overlaps). Source: thesis report, Tables 5.1 and 5.2.

| Prompt fields masked | Spatial accuracy | Object type match | Total area consistency |
|---|---|---|---|
| None | 1.000 | 1.00 | 1.00 |
| 50% | 0.944 | 1.00 | 1.00 |
| 90% | 0.924 | 1.00 | 1.00 |

### This repository (January 2026 re-implementation)

The same task re-implemented with QLoRA (4-bit). Evaluated on 201 held-out specifications, three
generations each (603), with every per-object field masked with probability 0.5. The numbers below
are produced by `run_evaluation_main.py` from the files in `inference_results/`.

| Measure | Result |
|---|---|
| Generations that parse as layout JSON (after JSON repair) | 583 of 603 (96.7%) |
| Spatial accuracy (all rules passed) | 580 of 583 (99.5%) |
| No overlaps / U-shaped workbenches / linear shelves | 580 / 583 / 583 of 583 |
| Object count error, mean of \|N_gen − N_prompt\| / N_prompt | 0.072 (316 of 583 exact) |
| Total area consistency | 1.000 |
| Validation loss / perplexity after one epoch | 0.210 / 1.23 |

The spatial checks are rule-based heuristics over the generated coordinates, not a
review by a layout planner.

## Thesis setup vs. this repository

| | Thesis (2025) | This repository (2026) |
|---|---|---|
| Base model | Llama 3.2-1B-Instruct | Llama 3.2-1B-Instruct |
| Fine-tuning | LoRA, rank 8, alpha 16 | QLoRA, rank 16, alpha 16 |
| Quantization | 8-bit, mixed precision | 4-bit NF4 with double quantization |
| LoRA targets | q, k, v, o projections | q, k, v, o projections |
| Trainable parameters | 1.70M (0.14%) | 3.41M (0.28%) |
| Data | 4,600 augmented layouts | 4,008 layouts from 8 base designs (3,807 train/validation, 201 test) |
| Training | 2 epochs, batch 1, learning rate 1e-3 | 1 epoch, batch 2 with 8 accumulation steps, learning rate 1e-4 |
| GPU | NVIDIA RTX 2070 (8 GB) | NVIDIA RTX 5070 Ti Laptop GPU |

## Repository layout

```
config/config.yaml        model, LoRA, data, training and inference settings
data/raw_data/            8 base layouts, their generator scripts and 500 variations each
data/processed/           tokenizer-ready train/validation and test splits (Hugging Face datasets)
src/core/                 model and tokenizer loading (4-bit quantization, LoRA adapters)
src/data_loader/          normalization, prompt masking and tokenization
src/training/             training loop, validation loss and perplexity, checkpoints, W&B logging
src/inference/            generation engine, prompt builder, JSON repair
src/evaluation/           thesis metrics: object count, area and dimension consistency, spatial rules
src/visualization/        renders generated and ground-truth layouts side by side
final_model/              trained LoRA adapter and tokenizer
inference_results/        generated layouts, evaluation_report.csv, rendered comparisons
training_results/         loss and perplexity history
docs/                     thesis report, defence slides and framework diagram
docs/media/               overview video (MP4 and GIF) and render_overview.py, the script that draws it
```

## Run

Requires Python 3.11, a CUDA GPU and access to `meta-llama/Llama-3.2-1B-Instruct` on Hugging Face.

```bash
pip install -r requirements.txt

python run_data_pipeline.py     # normalize layouts, mask prompts, build the datasets
python run_train.py             # fine-tune with QLoRA, save the adapter to final_model/
python run_generation_main.py   # generate three layouts per test specification
python run_evaluation_main.py   # write inference_results/evaluation_report.csv
python run_visualization.py     # render predicted vs. ground-truth layouts
```

Training logs to Weights & Biases: run `wandb login` first, or set `WANDB_MODE=offline`.

## Metrics

- **Object count (NOC):** relative error between the generated number of objects and the number
  requested in the specification; skipped when the count is masked.
- **Total area consistency (TAC):** 1 minus the relative difference between requested and generated area.
- **Object dimensions (ODC):** relative difference between requested and generated workbench and shelf sizes.
- **Spatial accuracy:** 1 if the layout has no overlaps, U-shaped workbenches and linear shelves, else 0.

## Citation

```bibtex
@mastersthesis{hanna2025llm,
  title  = {Leveraging Large Language Models for Generating 2D Layout in Industrial Work Areas},
  author = {Hanna, Marco},
  school = {University of Hildesheim},
  year   = {2025}
}
```
