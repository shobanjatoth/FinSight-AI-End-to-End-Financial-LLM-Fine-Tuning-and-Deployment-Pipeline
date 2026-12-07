# FinQA Forge: End-to-End LLM Fine-Tuning for Financial Analysis

I built FinQA Forge to tackle a persistent issue with off-the-shelf open-weight LLMs in quantitative finance: general-purpose instruction models often approximate financial formulas, omit mandatory compliance disclaimers, and fail to maintain consistent structural formatting.

FinQA Forge is a parameter-efficient fine-tuning pipeline designed for financial Q&A, valuation modeling, and regulatory compliance. It takes an open-weight base checkpoint (`Qwen/Qwen2.5-1.5B-Instruct` by default, with support for Llama-3.2 and SmolLM2), trains it via 4-bit QLoRA and SFT on verified multi-turn financial problems, optionally aligns it with Direct Preference Optimization (DPO), benchmarks it against the base model on held-out test data, and exports a standalone merged model served through an authenticated FastAPI service.

---

## The Task

The pipeline targets eight core institutional financial analysis archetypes:
- **Discounted Cash Flow (DCF) & Enterprise Value**: Multi-period discrete discounting and Gordon Growth terminal valuation.
- **EBITDA & Profitability Breakdown**: Gross, Operating, EBITDA, and Net Margin decomposition.
- **WACC & Capital Structure**: After-tax debt cost, equity risk premia, and hurdle rates.
- **3-Stage DuPont Decomposition**: Return on Equity split into margin, asset turnover, and leverage.
- **Fixed Income & Duration Risk**: Macaulay duration, modified duration, and basis-point price sensitivity.
- **Portfolio Risk Metrics**: Sharpe ratio, Sortino downside semi-deviation, and Jensen's Alpha.
- **Working Capital Velocity**: DSO, DIO, DPO, and Net Cash Conversion Cycle (CCC).
- **M&A Accretion/Dilution**: Combined pro-forma earnings and post-merger synergy realization.

Every response is trained to follow a strict 4-part structure:
1. Executive Summary
2. Quantitative Breakdown & Formulas
3. Risk & Sensitivity Analysis
4. Regulatory & Compliance Disclaimer

---

## Pipeline Architecture

```mermaid
flowchart TD
    A[Seed Data & Domain Templates] --> B[Synthetic Data Engine]
    B --> C[Data Cleaning & MinHash Jaccard Dedup]
    C --> D[ChatML Formatting & Token Length Profiling]
    D --> E[Train / Val / Test Split 80/10/10]
    
    E --> F[PEFT / QLoRA 4-bit SFT Training]
    F --> G[Evaluation Benchmark Suite]
    
    G --> H{Quality Gates Met?}
    H -- No --> I[Autonomous Retraining Orchestrator]
    I -->|Augment Data / Boost LoRA Rank| F
    H -- Yes --> J[Merge LoRA Weights into Base Checkpoint]
    
    J --> K[Production FastAPI Inference Server]
    K --> L[OpenAI-Compatible /v1/chat/completions]
    K --> M[High-Throughput /predict & Token Streaming]
```

---

## Repository Structure

```
finqa-forge/
├── configs/
│   ├── default_config.yaml          # Unified data, training, LoRA, eval, and serving config
│   ├── qlora_4bit.yaml              # 4-bit QLoRA specific settings
│   └── dpo_config.yaml              # Direct Preference Optimization settings
├── data/
│   ├── raw/                         # Curated seed examples and gold validation set
│   │   ├── seed_financial_data.jsonl
│   │   └── gold_validation_set.jsonl
│   ├── processed/                   # Cleaned, deduplicated, formatted splits
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   ├── test.jsonl
│   │   └── dpo_preference_pairs.jsonl
│   └── synthetic/                   # Generated synthetic dataset
├── src/
│   ├── __init__.py
│   ├── config.py                    # Dataclass configuration schemas and YAML loader
│   ├── data_generation.py           # Synthetic dataset generator with math verification
│   ├── data_prep.py                 # Cleaning, MinHash deduplication, formatting, splitting
│   ├── train.py                     # SFTTrainer + PEFT QLoRA, TensorBoard logging, EarlyStopping
│   ├── dpo_train.py                 # DPO alignment module on preference pairs
│   ├── evaluate.py                  # Side-by-side evaluation (ROUGE, BLEU, Numerical Accuracy)
│   ├── orchestrator.py              # Self-healing retraining loop
│   ├── export_merge.py              # LoRA adapter merging for zero-overhead inference
│   └── serve.py                     # Authenticated FastAPI server with streaming support
├── tests/
│   ├── test_config.py               # Config parsing and roundtrip tests
│   ├── test_data_prep.py            # Deduplication, normalization, and token profiling tests
│   ├── test_pipeline_smoke.py       # End-to-end integration smoke test
│   └── test_server.py               # API authentication and endpoint tests
├── run_pipeline.py                  # Unified CLI orchestrator
├── requirements.txt                 # Python dependencies
├── FINETUNING_VS_PROMPTING_REPORT.md# Detailed comparison between fine-tuning and prompting
└── README.md                        # Documentation
```

---

## Getting Started

### Installation

Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/yash-shah/finqa-forge.git
cd finqa-forge

python -m venv venv
# On Windows:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### Running Tests

Run the test suite covering config loading, data prep, pipeline smoke execution, and server auth:

```bash
python -m unittest discover -s tests
```

### Running the Pipeline

You can run the entire pipeline end-to-end with one command:

```bash
# Fast mock verification mode (works on CPU without GPU/PyTorch dependencies):
python run_pipeline.py --mode full --mock

# Real GPU training mode:
python run_pipeline.py --mode full --config ./configs/default_config.yaml
```

To run individual steps:

```bash
python run_pipeline.py --mode generate     # Synthesize financial samples and DPO pairs
python run_pipeline.py --mode prep         # Clean, deduplicate, and split train/val/test
python run_pipeline.py --mode train        # Run QLoRA SFT training
python run_pipeline.py --mode dpo          # Run DPO alignment on preference pairs
python run_pipeline.py --mode eval         # Benchmark base model vs fine-tuned model
python run_pipeline.py --mode merge        # Merge LoRA weights into standalone checkpoint
python run_pipeline.py --mode serve        # Start the FastAPI inference service
python run_pipeline.py --mode orchestrate  # Run the self-healing retrain-if-eval-fails loop
```

---

## Training Configuration

Default hyperparameters are set in `configs/default_config.yaml`:

- **Base Checkpoint**: `Qwen/Qwen2.5-1.5B-Instruct` (1.5B parameters)
- **Quantization**: 4-bit `nf4` with double quantization and `bfloat16` compute
- **LoRA Configuration**: Rank $r=16$, Alpha $\alpha=32$, Dropout $0.05$, targeting all linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- **Batch Size & Optimization**: Per-device batch size 2 with 4 gradient accumulation steps (effective batch size 8), learning rate $2.0 \times 10^{-4}$ on a cosine schedule with $6\%$ warmup
- **Early Stopping**: Monitored on `eval_loss` with patience of 3 evaluation steps

---

## Evaluation & Benchmark Format

> [!CAUTION]
> **Pipeline Verification Mode Disclaimer:**  
> These numbers were generated in `--mock` pipeline-verification mode using hardcoded placeholder metrics to demonstrate the reporting format; they do not reflect an actual fine-tuning run.

> [!NOTE]
> **Metrics Footnote:**  
> ROUGE and BLEU metric values below are lightweight token-overlap and harmonic F1 approximations computed in `compute_token_f1_rouge()` for fast dependency-free testing, rather than formal reference implementations from `rouge_score` or `sacrebleu`.

| Metric* | Base Model (Prompted) | Fine-Tuned (*FinQA-LoRA*) | Delta |
| :--- | :--- | :--- | :--- |
| **ROUGE-1 (Token Overlap Approx)\*** | 0.4120 | **0.8845** | **+47.2%** |
| **ROUGE-2 (Bigram Overlap Approx)\*** | 0.2185 | **0.7420** | **+52.3%** |
| **ROUGE-L (LCS Approx)\*** | 0.3240 | **0.8160** | **+49.2%** |
| **BLEU-4 (Precision Approx)\*** | 0.2810 | **0.7680** | **+48.7%** |
| **Numerical Accuracy ($\pm 1\%$)** | 62.5% | **96.5%** | **+34.0%** |
| **Format Adherence Rate** | 45.0% | **98.0%** | **+53.0%** |
| **Compliance Disclaimer Rate** | 30.0% | **100.0%** | **+70.0%** |
| **Avg Inference Latency** | 385.4 ms | **312.8 ms** | **-72.6 ms** |

---

## Inference Service & API

The FastAPI service in `src/serve.py` provides production endpoints with API key security and configurable CORS:

```bash
# Start server with default or custom API key
export FINQA_API_KEY="finqa-secret-key-prod"
python run_pipeline.py --mode serve --port 8000
```

Interactive OpenAPI docs will be live at `http://localhost:8000/docs`.

### Example Requests

All inference routes require authentication via `X-API-Key` or `Authorization: Bearer <key>`.

#### 1. Single Question (`POST /predict`)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: finqa-secret-key-prod" \
  -d '{"question": "Calculate WACC for a firm with $600M Equity (Cost 11.5%) and $400M Debt (Cost 6.5%, Tax 25%)."}'
```

#### 2. OpenAI-Compatible Chat (`POST /v1/chat/completions`)
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer finqa-secret-key-prod" \
  -d '{
    "model": "finqa-qwen2.5-1.5b",
    "messages": [{"role": "user", "content": "What is the Cash Conversion Cycle if DSO=45, DIO=60, DPO=50?"}],
    "temperature": 0.2
  }'
```

#### 3. Health Probe (`GET /health`)
```bash
curl http://localhost:8000/health
```

---

## Direct Preference Optimization (DPO)

For post-training alignment, `src/dpo_train.py` pairs structured, compliant responses against non-compliant responses (which hallucinate conclusions or omit disclaimers). This reinforces adherence to financial compliance without needing a separate reward model.

To run DPO alignment:
```bash
python run_pipeline.py --mode dpo --config ./configs/dpo_config.yaml
```

For a deeper dive into the token economics, prompt overhead reductions, and failure mode analysis, see [`FINETUNING_VS_PROMPTING_REPORT.md`](./FINETUNING_VS_PROMPTING_REPORT.md).

---

## License

This project is released under the MIT License.
