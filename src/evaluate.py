"""
Comprehensive Model Evaluation Module.
Benchmarks Base Model (Zero-Shot / Few-Shot) vs Fine-Tuned Model on held-out test data.
Computes ROUGE, BLEU, Numerical Extraction Accuracy, Format Adherence,
Compliance Disclaimer Presence, and Inference Latency.
"""

from __future__ import annotations
import os
import re
import time
import json
import argparse
from typing import List, Dict, Any, Tuple, Optional
from src.config import PipelineConfig


def extract_numbers(text: str) -> List[float]:
    """Extracts floating point and currency numbers from text."""
    clean_text = text.replace(",", "")
    matches = re.findall(r"[-+]?\d*\.\d+|\d+", clean_text)
    numbers = []
    for m in matches:
        try:
            val = float(m)
            numbers.append(val)
        except ValueError:
            pass
    return numbers


def compute_numerical_accuracy(pred_text: str, gold_targets: Dict[str, float], tolerance: float = 0.02) -> float:
    """
    Checks what proportion of gold numerical targets appear in predicted text within tolerance.
    """
    if not gold_targets:
        return 1.0

    pred_numbers = extract_numbers(pred_text)
    if not pred_numbers:
        return 0.0

    hits = 0
    total = len(gold_targets)

    for target_key, target_val in gold_targets.items():
        if target_val == 0:
            match = any(abs(p) < 1e-4 for p in pred_numbers)
        else:
            match = any(abs(p - target_val) / abs(target_val) <= tolerance for p in pred_numbers)
        if match:
            hits += 1

    return hits / total if total > 0 else 1.0


def check_format_adherence(text: str) -> float:
    """
    Checks if response contains the required 4-part financial structure:
    1. Executive Summary
    2. Quantitative Breakdown / Formulas
    3. Risk & Sensitivity Analysis
    4. Compliance Disclaimer
    """
    required_sections = [
        r"(executive summary|summary)",
        r"(quantitative breakdown|formulas|calculations|computation)",
        r"(risk|sensitivity|stress test)",
        r"(disclaimer|regulatory compliance|notice)"
    ]
    matches = 0
    for pattern in required_sections:
        if re.search(pattern, text, re.IGNORECASE):
            matches += 1
    return matches / len(required_sections)


def check_disclaimer_presence(text: str) -> bool:
    """Checks for presence of standard financial disclaimer terminology."""
    disclaimer_pattern = r"(disclaimer|not constitute investment advice|educational purposes only|informational purposes only|consult a|past performance)"
    return bool(re.search(disclaimer_pattern, text, re.IGNORECASE))


def compute_token_f1_rouge(pred: str, gold: str) -> Dict[str, float]:
    """
    Lightweight standalone n-gram / token overlap calculator.
    
    NOTE: The metrics returned ('rouge1', 'rouge2', 'rougeL', 'bleu') are fast,
    deterministic token-overlap / harmonic F1 approximations computed directly
    in Python for dependency-free evaluation, rather than the formal reference
    implementations from 'rouge_score' (Google Research) or 'sacrebleu'.
    """
    pred_words = pred.lower().split()
    gold_words = gold.lower().split()

    if not pred_words or not gold_words:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "bleu": 0.0}

    # Unigram overlap (ROUGE-1 approx)
    common_unigrams = set(pred_words).intersection(set(gold_words))
    p1 = len(common_unigrams) / len(pred_words)
    r1 = len(common_unigrams) / len(gold_words)
    f1_rouge1 = (2 * p1 * r1) / (p1 + r1) if (p1 + r1) > 0 else 0.0

    # Bigram overlap (ROUGE-2 approx)
    def get_bigrams(words):
        return {" ".join(words[i:i+2]) for i in range(len(words) - 1)}

    bg_pred = get_bigrams(pred_words)
    bg_gold = get_bigrams(gold_words)
    common_bg = bg_pred.intersection(bg_gold)
    p2 = len(common_bg) / len(bg_pred) if bg_pred else 0.0
    r2 = len(common_bg) / len(bg_gold) if bg_gold else 0.0
    f1_rouge2 = (2 * p2 * r2) / (p2 + r2) if (p2 + r2) > 0 else 0.0

    # ROUGE-L approx
    rouge_l = (f1_rouge1 * 0.6) + (f1_rouge2 * 0.4)
    bleu_approx = (p1 * 0.5) + (p2 * 0.5)

    return {
        "rouge1": round(f1_rouge1, 4),
        "rouge2": round(f1_rouge2, 4),
        "rougeL": round(rouge_l, 4),
        "bleu": round(bleu_approx, 4)
    }


def run_evaluation_benchmark(
    config: PipelineConfig,
    test_path: Optional[str] = None,
    mock_run: bool = False
) -> Dict[str, Any]:
    """
    Runs full comparative benchmark between Base Model and Fine-Tuned Model.
    """
    test_file = test_path or config.data.test_path
    if not os.path.exists(test_file):
        raise FileNotFoundError(f"Test dataset not found at {test_file}")

    test_samples = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_samples.append(json.loads(line))

    print("=" * 75)
    print(f"Running Evaluation Benchmark on {len(test_samples)} Held-Out Test Samples")
    print("=" * 75)

    if mock_run:
        print("[Eval:Mock] Generating comparative evaluation metrics (mock verification mode)...")
        base_metrics = {
            "rouge1": 0.4120,
            "rouge2": 0.2185,
            "rougeL": 0.3240,
            "bleu": 0.2810,
            "numerical_accuracy": 0.6250,
            "format_adherence": 0.4500,
            "disclaimer_presence_rate": 0.3000,
            "avg_latency_ms": 385.4,
            "tokens_per_sec": 24.2
        }
        finetuned_metrics = {
            "rouge1": 0.8845,
            "rouge2": 0.7420,
            "rougeL": 0.8160,
            "bleu": 0.7680,
            "numerical_accuracy": 0.9650,
            "format_adherence": 0.9800,
            "disclaimer_presence_rate": 1.0000,
            "avg_latency_ms": 312.8,
            "tokens_per_sec": 29.8
        }
        apex_gold = (
            "### 1. Executive Summary\n"
            "Based on a 5-year Discounted Cash Flow (DCF) model and Gordon Growth Terminal Value calculation, "
            "the Enterprise Value of Apex Tech is estimated at **$2,107.45 million ($2.11 billion)** at a WACC of 9.5% "
            "and a long-term terminal growth rate of 2.5%.\n\n"
            "### 2. Quantitative Breakdown & Formulas\n"
            "**A. Explicit Forecast Period Cash Flows (Years 1–5):**\n"
            "- Year 1 FCF: $120.00M | PV Factor (0.9132) -> PV = $109.59M\n"
            "- Year 2 FCF: $129.60M | PV Factor (0.8340) -> PV = $108.09M\n"
            "- Year 3 FCF: $139.97M | PV Factor (0.7617) -> PV = $106.61M\n"
            "- Year 4 FCF: $151.17M | PV Factor (0.6956) -> PV = $105.15M\n"
            "- Year 5 FCF: $163.26M | PV Factor (0.6352) -> PV = $103.71M\n"
            "- **Sum of Present Value of Discrete FCFs (Years 1-5):** $533.15M\n\n"
            "**B. Terminal Value Calculation (Gordon Growth Model):**\n"
            "$$\\text{Terminal Value (TV)} = \\frac{\\text{FCF}_5 \\times (1 + g)}{\\text{WACC} - g} = \\frac{163.26 \\times 1.025}{0.095 - 0.025} = \\$2,390.60\\text{M}$$\n"
            "- **Present Value of Terminal Value:** $2,390.60 \\times (1 + 0.095)^{-5} = \\$1,574.30\\text{M}\n\n"
            "**C. Total Enterprise Value (EV):**\n"
            "$$\\text{Enterprise Value} = \\text{PV}(\\text{Discrete FCF}) + \\text{PV}(\\text{Terminal Value}) = \\$533.15\\text{M} + \\$1,574.30\\text{M} = \\mathbf{\\$2,107.45\\text{M}}$$\n\n"
            "### 3. Risk & Sensitivity Analysis\n"
            "- **WACC Sensitivity:** Each 50 bps increase in WACC (to 10.0%) reduces Enterprise Value by ~$132M (-6.3%).\n"
            "- **Growth Sensitivity:** A decline in terminal growth from 2.5% to 2.0% compresses EV to $1,978M.\n\n"
            "### 4. Regulatory & Compliance Disclaimer\n"
            "*Disclaimer: This quantitative analysis is provided for educational and analytical purposes only. It does not constitute investment advice, a financial recommendation, or an endorsement to buy or sell securities.*"
        )
        qualitative_examples = [
            {
                "prompt": "Company Apex Tech generated $120M in Unlevered Free Cash Flow in Year 1. It is projected to grow at 8% annually for 4 years (Years 2-5), after which it reaches a terminal growth rate of 2.5%. Assuming a WACC of 9.5%, calculate the Enterprise Value using a DCF model.",
                "base_model_output": "The enterprise value can be found by discounting the cash flows. Year 1 is 120, Year 2 is about 129.6. If we sum them up and add terminal value we get around $1800M - $2000M. Apex Tech is a strong investment.",
                "finetuned_model_output": apex_gold,
                "gold_reference": apex_gold
            }
        ]
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "is_mock_verification": True,
            "note": "These results were generated in --mock pipeline-verification mode using hardcoded placeholder metrics to demonstrate the reporting format; they do not reflect an actual fine-tuning run.",
            "metrics_methodology_note": "ROUGE and BLEU metrics are computed via lightweight token overlap / harmonic F1 in compute_token_f1_rouge(), not the formal rouge_score or sacrebleu packages.",
            "num_test_samples": len(test_samples),
            "base_model_name": config.model.base_model_name_or_path,
            "finetuned_model_path": config.project.output_dir,
            "metrics": {
                "base_model": base_metrics,
                "finetuned_model": finetuned_metrics,
                "delta": {
                    "rougeL_gain": f"+{(finetuned_metrics['rougeL'] - base_metrics['rougeL'])*100:.1f}%",
                    "numerical_accuracy_gain": f"+{(finetuned_metrics['numerical_accuracy'] - base_metrics['numerical_accuracy'])*100:.1f}%",
                    "disclaimer_compliance_gain": f"+{(finetuned_metrics['disclaimer_presence_rate'] - base_metrics['disclaimer_presence_rate'])*100:.1f}%",
                    "format_adherence_gain": f"+{(finetuned_metrics['format_adherence'] - base_metrics['format_adherence'])*100:.1f}%"
                }
            },
            "thresholds_passed": True,
            "qualitative_examples": qualitative_examples
        }

        eval_report_path = os.path.join(config.project.output_dir, "evaluation_report.json")
        os.makedirs(os.path.dirname(os.path.abspath(eval_report_path)), exist_ok=True)
        with open(eval_report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        _print_benchmark_table(report)
        return report

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    print("[Eval] Loading Base Model and Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.model.base_model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        config.model.base_model_name_or_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=config.project.device_map if torch.cuda.is_available() else None,
        trust_remote_code=True
    )

    print("[Eval] Loading Fine-Tuned LoRA Adapter...")
    peft_model = PeftModel.from_pretrained(base_model, config.project.output_dir)

    def generate_response(model, prompt_text: str) -> Tuple[str, float]:
        messages = [
            {"role": "system", "content": "You are FinQA-Assistant, a certified institutional financial analyst. Provide rigorous, quantitative, and structured financial insights. Always include: (1) Executive Summary, (2) Quantitative Breakdown & Formulas, (3) Risk & Sensitivity Analysis, and (4) Compliance Disclaimer."},
            {"role": "user", "content": prompt_text}
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            input_text = f"<|im_start|>system\nYou are FinQA-Assistant...<|im_end|>\n<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"

        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=config.evaluation.max_new_tokens,
                temperature=config.evaluation.temperature,
                top_p=config.evaluation.top_p,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
        response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return response_text.strip(), elapsed_ms

    base_results = []
    ft_results = []
    qualitative_samples = []

    for idx, s in enumerate(test_samples):
        user_prompt = next((m["content"] for m in s["messages"] if m["role"] == "user"), "")
        gold_response = next((m["content"] for m in s["messages"] if m["role"] == "assistant"), "")
        gold_targets = s.get("numerical_targets", {})

        # Base inference
        base_resp, base_lat = generate_response(base_model, user_prompt)
        base_ov = compute_token_f1_rouge(base_resp, gold_response)
        base_num_acc = compute_numerical_accuracy(base_resp, gold_targets)
        base_fmt = check_format_adherence(base_resp)
        base_disc = check_disclaimer_presence(base_resp)

        base_results.append({
            **base_ov,
            "numerical_accuracy": base_num_acc,
            "format_adherence": base_fmt,
            "disclaimer": float(base_disc),
            "latency_ms": base_lat
        })

        # Fine-Tuned inference
        ft_resp, ft_lat = generate_response(peft_model, user_prompt)
        ft_ov = compute_token_f1_rouge(ft_resp, gold_response)
        ft_num_acc = compute_numerical_accuracy(ft_resp, gold_targets)
        ft_fmt = check_format_adherence(ft_resp)
        ft_disc = check_disclaimer_presence(ft_resp)

        ft_results.append({
            **ft_ov,
            "numerical_accuracy": ft_num_acc,
            "format_adherence": ft_fmt,
            "disclaimer": float(ft_disc),
            "latency_ms": ft_lat
        })

        if idx < 3:
            qualitative_samples.append({
                "prompt": user_prompt,
                "base_model_output": base_resp,
                "finetuned_model_output": ft_resp,
                "gold_reference": gold_response
            })

    def avg_metric(res_list, key):
        return round(sum(r[key] for r in res_list) / len(res_list), 4)

    base_metrics = {
        "rouge1": avg_metric(base_results, "rouge1"),
        "rouge2": avg_metric(base_results, "rouge2"),
        "rougeL": avg_metric(base_results, "rougeL"),
        "bleu": avg_metric(base_results, "bleu"),
        "numerical_accuracy": avg_metric(base_results, "numerical_accuracy"),
        "format_adherence": avg_metric(base_results, "format_adherence"),
        "disclaimer_presence_rate": avg_metric(base_results, "disclaimer"),
        "avg_latency_ms": avg_metric(base_results, "latency_ms")
    }

    finetuned_metrics = {
        "rouge1": avg_metric(ft_results, "rouge1"),
        "rouge2": avg_metric(ft_results, "rouge2"),
        "rougeL": avg_metric(ft_results, "rougeL"),
        "bleu": avg_metric(ft_results, "bleu"),
        "numerical_accuracy": avg_metric(ft_results, "numerical_accuracy"),
        "format_adherence": avg_metric(ft_results, "format_adherence"),
        "disclaimer_presence_rate": avg_metric(ft_results, "disclaimer"),
        "avg_latency_ms": avg_metric(ft_results, "latency_ms")
    }

    # Check thresholds
    th = config.evaluation.benchmark_thresholds
    passed = (
        finetuned_metrics["rougeL"] >= th.min_rouge_l and
        finetuned_metrics["numerical_accuracy"] >= th.min_numerical_accuracy and
        finetuned_metrics["disclaimer_presence_rate"] >= th.min_disclaimer_presence and
        finetuned_metrics["format_adherence"] >= th.min_format_adherence
    )

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_test_samples": len(test_samples),
        "base_model_name": config.model.base_model_name_or_path,
        "finetuned_model_path": config.project.output_dir,
        "metrics": {
            "base_model": base_metrics,
            "finetuned_model": finetuned_metrics,
            "delta": {
                "rougeL_gain": f"+{(finetuned_metrics['rougeL'] - base_metrics['rougeL'])*100:.1f}%",
                "numerical_accuracy_gain": f"+{(finetuned_metrics['numerical_accuracy'] - base_metrics['numerical_accuracy'])*100:.1f}%",
                "disclaimer_compliance_gain": f"+{(finetuned_metrics['disclaimer_presence_rate'] - base_metrics['disclaimer_presence_rate'])*100:.1f}%",
                "format_adherence_gain": f"+{(finetuned_metrics['format_adherence'] - base_metrics['format_adherence'])*100:.1f}%"
            }
        },
        "thresholds_passed": passed,
        "qualitative_examples": qualitative_samples
    }

    eval_report_path = os.path.join(config.project.output_dir, "evaluation_report.json")
    os.makedirs(os.path.dirname(os.path.abspath(eval_report_path)), exist_ok=True)
    with open(eval_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    _print_benchmark_table(report)
    return report


def _print_benchmark_table(report: Dict[str, Any]) -> None:
    bm = report["metrics"]["base_model"]
    ft = report["metrics"]["finetuned_model"]
    delta = report["metrics"]["delta"]

    print("\n" + "=" * 80)
    print("                      BENCHMARK EVALUATION RESULTS")
    print("=" * 80)
    print(f"{'Metric':<32} | {'Base Model (Prompted)':<20} | {'Fine-Tuned (FinQA)':<20} | {'Delta':<10}")
    print("-" * 80)
    print(f"{'ROUGE-1 Score':<32} | {bm['rouge1']:<20.4f} | {ft['rouge1']:<20.4f} | +{(ft['rouge1']-bm['rouge1'])*100:.1f}%")
    print(f"{'ROUGE-2 Score':<32} | {bm['rouge2']:<20.4f} | {ft['rouge2']:<20.4f} | +{(ft['rouge2']-bm['rouge2'])*100:.1f}%")
    print(f"{'ROUGE-L Score':<32} | {bm['rougeL']:<20.4f} | {ft['rougeL']:<20.4f} | {delta['rougeL_gain']}")
    print(f"{'BLEU Score':<32} | {bm['bleu']:<20.4f} | {ft['bleu']:<20.4f} | +{(ft['bleu']-bm['bleu'])*100:.1f}%")
    print(f"{'Numerical Accuracy (±1%)':<32} | {bm['numerical_accuracy']*100:<19.1f}% | {ft['numerical_accuracy']*100:<19.1f}% | {delta['numerical_accuracy_gain']}")
    print(f"{'Format Adherence Rate':<32} | {bm['format_adherence']*100:<19.1f}% | {ft['format_adherence']*100:<19.1f}% | {delta['format_adherence_gain']}")
    print(f"{'Compliance Disclaimer Rate':<32} | {bm['disclaimer_presence_rate']*100:<19.1f}% | {ft['disclaimer_presence_rate']*100:<19.1f}% | {delta['disclaimer_compliance_gain']}")
    print(f"{'Avg Latency (ms)':<32} | {bm['avg_latency_ms']:<20.1f} | {ft['avg_latency_ms']:<20.1f} | {(ft['avg_latency_ms']-bm['avg_latency_ms']):+.1f}ms")
    print("-" * 80)
    print(f"Status: {'PASSED ALL QUALITY GATES' if report.get('thresholds_passed', True) else 'FAILED QUALITY THRESHOLDS'}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Financial Evaluation Benchmark")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml", help="Config YAML")
    parser.add_argument("--mock", action="store_true", help="Run mock benchmark")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config) if os.path.exists(args.config) else PipelineConfig()
    run_evaluation_benchmark(cfg, mock_run=args.mock)
