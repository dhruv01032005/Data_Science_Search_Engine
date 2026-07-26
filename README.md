# Word Embedding Search Engine (AG News)

This repository implements a semantic retrieval pipeline for AG News using multiple
embedding backends. It supports seven embedding methods, optional cross-encoder
re-ranking, exact or ANN retrieval, checkpoint save/load, comparative analysis
with visualizations, and an interactive Streamlit app.

The project covers the assignment requirements:

1. Build a word-embedding based search engine
2. Use Word2Vec, BERT, and advanced sentence-transformer embeddings
3. Use ANN retrieval
4. Evaluate retrieval quality
5. Compare multiple embedding families with visualizations

## What Is Implemented

### Embedding Backends
- **Word2Vec** — Mean-pooled skip-gram word vectors (Gensim)
- **TF-IDF Word2Vec** — TF-IDF weighted word vectors
- **FastText** — Sub-word aware embeddings with character n-grams
- **BERT** — Pre-trained sentence-transformer (`all-MiniLM-L6-v2`, 384-dim)
- **MPNet** — Pre-trained sentence-transformer (`all-mpnet-base-v2`, 768-dim)
- **DistilRoBERTa** — Pre-trained sentence-transformer (`all-distilroberta-v1`, 768-dim)
- **Fine-tuned BERT** — Contrastive fine-tuned on AG News labels (`all-MiniLM-L6-v2` base)

### Re-ranking
- **Cross-Encoder Re-ranking** — Second-stage re-ranker (`ms-marco-MiniLM-L-6-v2`) that jointly
  scores (query, document) pairs after initial bi-encoder retrieval

### Retrieval
- Exact search (default) and optional ANN with PyNNDescent
- Word2Vec / TF-IDF / FastText query expansion using nearest-neighbor terms

### Evaluation Metrics
- Precision@k, Recall@k, nDCG@k, MAP
- Query accounting: queries requested / evaluated / skipped
- Per-class metric breakdown

### Visualization & Analysis
- Comparative analysis notebook with 18 sections
- t-SNE and UMAP embedding projections colored by class label
- Word-level t-SNE with curated semantic groups (Sports, Technology, Business, World, Science)
- Silhouette score cluster quality comparison
- Sentence-transformer model comparison charts
- Cross-encoder impact analysis
- Fine-tuning impact analysis

### Infrastructure
- Saved checkpoint workflow (train, save by epoch, reload and evaluate)
- Streamlit app for interactive querying with cross-encoder toggle
- CLI experiment runner, comparative benchmark runner

## Repository Layout

- `app.py`: Streamlit app to load saved checkpoints and run interactive search
- `scripts/run_experiment.py`: End-to-end CLI experiment runner
- `scripts/run_comparison.py`: Comparative benchmark runner across all backends
- `scripts/train_and_save_models.py`: Train model(s) and save epoch checkpoints
- `scripts/evaluate_saved_model.py`: Load highest checkpoint and evaluate/search
- `comparison_analysis.ipynb`: Jupyter notebook with 18 analysis sections and visualizations
- `models/`: Saved checkpoint directories (gitignored):
  - `models/word2vec/`, `models/bert/`, `models/mpnet/`
  - `models/distilroberta/`, `models/finetuned_bert/`
- `src/search_engine/data.py`: Dataset loading and split/column inference
- `src/search_engine/embeddings.py`: All embedding backends + cross-encoder re-ranker
- `src/search_engine/ann.py`: ANN wrapper with exact-search fallback
- `src/search_engine/engine.py`: Search engine fit/search/query-expansion/re-ranking logic
- `src/search_engine/evaluation.py`: Evaluation metrics and query accounting
- `results/`: Comparison reports and generated charts
- `FILE_WISE_EXPLANATION.txt`: Detailed file-wise project explanation

## Setup

### 1) Create virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
```

Linux/macOS:

```bash
python3 -m venv .venv
```

### 2) Activate virtual environment

Windows PowerShell:

```powershell
& ".\.venv\Scripts\Activate.ps1"
```

If activation is blocked by PowerShell policy:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force
& ".\.venv\Scripts\Activate.ps1"
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

### 4) Optional: Hugging Face login (recommended)

For higher rate limits and faster dataset/model access:

```bash
huggingface-cli login
```

## Quick Start

### A) Word2Vec experiment (CLI)

```bash
python scripts/run_experiment.py --embedding word2vec --max-train 30000 --eval-queries 1000 --k 5 10 20
```

### B) BERT experiment (CLI)

```bash
python scripts/run_experiment.py --embedding bert --max-train 30000 --eval-queries 1000 --k 5 10 20
```

### C) MPNet experiment (CLI)

```bash
python scripts/run_experiment.py --embedding mpnet --max-train 30000 --eval-queries 1000 --k 5 10 20
```

### D) DistilRoBERTa experiment (CLI)

```bash
python scripts/run_experiment.py --embedding distilroberta --max-train 30000 --eval-queries 1000 --k 5 10 20
```

### E) Fine-tuned BERT experiment (CLI)

```bash
python scripts/run_experiment.py --embedding finetuned_bert --max-train 30000 --eval-queries 1000 --k 5 10 20
```

### F) BERT with Cross-Encoder re-ranking (CLI)

```bash
python scripts/run_experiment.py --embedding bert --use-cross-encoder --max-train 30000 --eval-queries 1000 --k 5 10 20
```

### G) ANN-enabled run (CLI)

```bash
python scripts/run_experiment.py --embedding word2vec --use-ann --ann-n-neighbors 30 --max-train 10000 --eval-queries 400 --k 5 10 20
```

### H) Run full comparative benchmark

```bash
python scripts/run_comparison.py --max-train 10000 --eval-queries 1000 --k 5 10 20
```

Skip specific models if needed:

```bash
python scripts/run_comparison.py --skip-mpnet --skip-finetuned-bert --skip-cross-encoder
```

### I) Train and save checkpoints

Edit `MODEL_NAME` constant at the top of `scripts/train_and_save_models.py`
(options: `word2vec`, `bert`, `mpnet`, `distilroberta`, `finetuned_bert`), then run:

```bash
python scripts/train_and_save_models.py
```

### J) Evaluate saved checkpoint

Edit constants at the top of `scripts/evaluate_saved_model.py`, then run:

```bash
python scripts/evaluate_saved_model.py
```

### K) Launch Streamlit app

```bash
streamlit run app.py
```

The app loads the highest available checkpoint for the selected model and shows:

- Backend name and model info
- Cross-encoder re-ranking toggle (when available)
- Model-level metrics saved in checkpoint
- Query-level metrics (P@k, R@k, nDCG@k, AP@k)
- Expandable top-k result cards with descriptions (when available)

## CLI Reference (`scripts/run_experiment.py`)

Core options:

- `--dataset` (default: `sh0416/ag_news`)
- `--embedding` — one of: `word2vec`, `tfidf_word2vec`, `fasttext`, `bert`, `mpnet`, `distilroberta`, `finetuned_bert`
- `--max-train` (positive int)
- `--max-test` (positive int, optional)
- `--eval-queries` (positive int)
- `--k` (one or more positive ints, example: `--k 5 10 20`)
- `--seed` (global seed for sampling and NumPy)
- `--show-examples` (`>= 0`)

ANN options:

- `--use-ann` (enables ANN; otherwise exact search is used)
- `--ann-n-neighbors` (`>= 2`)
- `--ann-random-state`

Query expansion option:

- `--expansion-per-term` (`>= 0`)
	- `0` disables expansion
	- Only applies to word-level backends: `word2vec`, `tfidf_word2vec`, `fasttext`

Word2Vec / FastText options:

- `--w2v-vector-size`
- `--w2v-window`
- `--w2v-min-count`
- `--w2v-workers`
- `--w2v-epochs`
- `--w2v-seed` (defaults to `--seed` when not set)

BERT option:

- `--bert-model-name` (default: `sentence-transformers/all-MiniLM-L6-v2`)

Fine-tuned BERT options:

- `--finetuned-bert-epochs` (default: 1)
- `--finetuned-bert-batch-size` (default: 32)
- `--finetuned-bert-pairs-per-label` (default: 500) — number of contrastive pairs per class

Cross-Encoder options:

- `--use-cross-encoder` (enables second-stage cross-encoder re-ranking)
- `--cross-encoder-model` (default: `cross-encoder/ms-marco-MiniLM-L-6-v2`)

## Evaluation Protocol

- Index corpus: train split
- Query corpus: sampled test split items
- Relevance definition: train document is relevant if label matches query label

Reported metrics:

- `Precision@k`
- `Recall@k`
- `nDCG@k`
- `MAP`

Query accounting:

- `Queries requested`
- `Queries evaluated`
- `Queries skipped`

If `Queries skipped > 0`, all averages are computed over evaluated queries only.

For word-level backends (`word2vec`, `tfidf_word2vec`, `fasttext`), `run_experiment.py` prints both:

- without query expansion
- with query expansion

and reports metric deltas between them.

When `--use-cross-encoder` is enabled, the engine first retrieves 3× candidates via the
bi-encoder, then re-scores and re-ranks them using the cross-encoder model.

## Example Command Recipes

### Fast smoke test

```bash
python scripts/run_experiment.py --embedding word2vec --max-train 1200 --max-test 220 --eval-queries 40 --k 5 10 20 --show-examples 1
```

### Compare Word2Vec with and without expansion

```bash
python scripts/run_experiment.py --embedding word2vec --max-train 5000 --max-test 1200 --eval-queries 300 --k 5 10 20 --show-examples 0
python scripts/run_experiment.py --embedding word2vec --max-train 5000 --max-test 1200 --eval-queries 300 --k 5 10 20 --show-examples 0 --expansion-per-term 0
```

### Compare exact vs ANN

```bash
python scripts/run_experiment.py --embedding word2vec --max-train 10000 --eval-queries 400 --k 5 10 20
python scripts/run_experiment.py --embedding word2vec --use-ann --ann-n-neighbors 30 --max-train 10000 --eval-queries 400 --k 5 10 20
```

### Compare all sentence transformers

```bash
python scripts/run_experiment.py --embedding bert --max-train 10000 --eval-queries 500 --k 5 10 20
python scripts/run_experiment.py --embedding mpnet --max-train 10000 --eval-queries 500 --k 5 10 20
python scripts/run_experiment.py --embedding distilroberta --max-train 10000 --eval-queries 500 --k 5 10 20
```

### Fine-tuned BERT with custom settings

```bash
python scripts/run_experiment.py --embedding finetuned_bert --max-train 10000 --eval-queries 500 --k 5 10 20 --finetuned-bert-epochs 1 --finetuned-bert-pairs-per-label 500
```

### BERT with cross-encoder re-ranking

```bash
python scripts/run_experiment.py --embedding bert --use-cross-encoder --max-train 10000 --eval-queries 500 --k 5 10 20
```

### Full comparative benchmark (all models)

```bash
python scripts/run_comparison.py --max-train 10000 --eval-queries 1000 --k 5 10 20
```

### Reproducible Word2Vec run

```bash
python scripts/run_experiment.py --embedding word2vec --max-train 5000 --max-test 1200 --eval-queries 300 --seed 42 --w2v-seed 42
```

## Troubleshooting

### 1) PowerShell activation blocked

Error mentions `Activate.ps1 cannot be loaded` and execution policy.

Fix:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force
```

### 2) `ModuleNotFoundError: sentence_transformers`

Install into active virtual environment:

```bash
pip install sentence-transformers
```

### 3) Hugging Face warning about unauthenticated requests

Login with token:

```bash
huggingface-cli login
```

### 4) Streamlit app or saved-model evaluator says no checkpoints found

Run training first to create checkpoints:

```bash
python scripts/train_and_save_models.py
```

### 5) Sentence-transformer runs are slow

- First run downloads model files (~80–420 MB depending on model)
- CPU-only inference is slower; MPNet is the largest model
- Use smaller `--max-train`, `--max-test`, and `--eval-queries` for quick checks
- Fine-tuned BERT also includes training time for contrastive learning

### 6) Cross-encoder re-ranking is slow

- Cross-encoders score each (query, document) pair individually
- The engine retrieves 3× candidates before re-ranking, so higher k values increase cost
- This is expected — cross-encoders trade speed for accuracy

### 7) Metrics become 0.0 on tiny subsets

Check query accounting. If all sampled queries are skipped, your train subset may not include
relevant labels for sampled test queries.

### 8) Descriptions not visible in app

The app can show fallback text when dataset description alignment is unavailable.
This does not block search results or metrics.

## Reproducibility Notes

- Word2Vec randomness is controlled by `--w2v-seed`
- Query sampling and NumPy randomness are controlled by `--seed`
- ANN has `--ann-random-state`
- Exact bitwise reproducibility may still vary across OS/hardware/library versions

## Known Limitations

1. Relevance is label-based, not human-judged semantic relevance.
2. Query expansion can improve or hurt quality depending on subset/hyperparameters.
3. If ANN backend import/build/query fails, code falls back to exact search with warning.
4. Fine-tuning quality depends on the number of contrastive pairs per label and epochs.
5. Cross-encoder re-ranking adds latency proportional to the number of candidates re-ranked.
6. Only one model is loaded at a time; designed for 16 GB RAM systems.

## RAM Requirements

All models fit comfortably on a 16 GB RAM system (only one model loaded at a time):

| Component | Approximate Peak RAM |
|-----------|---------------------|
| Word2Vec / FastText training (30k docs) | ~500 MB |
| BERT (MiniLM) encoding 50k docs | ~800 MB |
| MPNet encoding 50k docs | ~1.5 GB |
| DistilRoBERTa encoding 50k docs | ~1.2 GB |
| Fine-tuning (batch_size=32) | ~2–3 GB |
| Cross-encoder re-ranking (top-30) | ~200 MB |

## Useful Artifacts

- `results/comparison_report.txt`: Full comparative benchmark results
- `results/*.png`: Generated visualization charts (t-SNE, UMAP, radar, heatmaps, etc.)
- `comparison_analysis.ipynb`: Notebook with all analyses and plots
- `FILE_WISE_EXPLANATION.txt`: Simple file-by-file explanation of the full project
