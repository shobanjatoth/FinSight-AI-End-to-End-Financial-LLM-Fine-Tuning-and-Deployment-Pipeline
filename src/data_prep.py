"""
Data Preparation & Processing Pipeline.
Performs data cleaning, MinHash/Jaccard deduplication, schema validation,
ChatML formatting, token length profiling, and deterministic Train/Val/Test splitting.
"""

from __future__ import annotations
import os
import re
import json
import random
import argparse
from typing import List, Dict, Any, Tuple, Set
from src.config import PipelineConfig


def normalize_text(text: str) -> str:
    """Normalizes whitespace and cleans formatting artifacts."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\r\n", "\n", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def compute_jaccard_similarity(text_a: str, text_b: str, k: int = 3) -> float:
    """Computes k-shingle / n-gram Jaccard similarity between two texts."""
    def get_shingles(txt: str, n: int) -> Set[str]:
        words = txt.lower().split()
        if len(words) < n:
            return set(words)
        return {" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}

    shingles_a = get_shingles(text_a, k)
    shingles_b = get_shingles(text_b, k)
    if not shingles_a or not shingles_b:
        return 0.0
    intersection = shingles_a.intersection(shingles_b)
    union = shingles_a.union(shingles_b)
    return len(intersection) / len(union)


def validate_message_schema(sample: Dict[str, Any], min_p_words: int = 5, min_r_words: int = 15) -> bool:
    """Validates the standard OpenAI/ChatML messages schema."""
    if "messages" not in sample or not isinstance(sample["messages"], list):
        return False
    messages = sample["messages"]
    if len(messages) < 2:
        return False

    has_user = False
    has_assistant = False
    for msg in messages:
        if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
            return False
        role = msg["role"]
        content = msg["content"]
        if not isinstance(content, str) or not content.strip():
            return False
        if role == "user":
            has_user = True
            if len(content.split()) < min_p_words:
                return False
        elif role == "assistant":
            has_assistant = True
            if len(content.split()) < min_r_words:
                return False

    return has_user and has_assistant


def deduplicate_dataset(
    samples: List[Dict[str, Any]],
    jaccard_threshold: float = 0.85
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Deduplicates samples using exact hash matching and pairwise Jaccard similarity.
    """
    unique_samples = []
    seen_prompts: List[str] = []
    duplicates_removed = 0

    for s in samples:
        user_msg = next((m["content"] for m in s["messages"] if m["role"] == "user"), "")
        clean_prompt = normalize_text(user_msg)

        is_dup = False
        for seen in seen_prompts:
            if clean_prompt == seen or compute_jaccard_similarity(clean_prompt, seen) >= jaccard_threshold:
                is_dup = True
                break

        if is_dup:
            duplicates_removed += 1
        else:
            seen_prompts.append(clean_prompt)
            # Normalize all contents in sample
            for m in s["messages"]:
                m["content"] = normalize_text(m["content"])
            unique_samples.append(s)

    return unique_samples, duplicates_removed


def estimate_tokens(text: str) -> int:
    """Rough token count estimator (~1.3 tokens per whitespace word for markdown/math)."""
    return int(len(text.split()) * 1.3) + 1


def profile_token_distribution(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Profiles token length distribution across dataset."""
    lengths = []
    for s in samples:
        full_text = " ".join(m["content"] for m in s["messages"])
        lengths.append(estimate_tokens(full_text))

    if not lengths:
        return {"count": 0, "min": 0, "max": 0, "mean": 0, "p95": 0}

    lengths.sort()
    count = len(lengths)
    p95_idx = int(count * 0.95)
    return {
        "count": count,
        "min": lengths[0],
        "max": lengths[-1],
        "mean": round(sum(lengths) / count, 1),
        "p95": lengths[min(p95_idx, count - 1)]
    }


def prepare_and_split_data(config: PipelineConfig) -> Dict[str, int]:
    """
    Main data preparation routine:
    1. Loads seed, gold, and synthetic datasets.
    2. Cleans and validates schemas.
    3. Deduplicates samples.
    4. Performs deterministic split with Gold examples prioritized for Val/Test.
    5. Saves train.jsonl, val.jsonl, test.jsonl.
    """
    raw_samples = []

    if os.path.exists(config.data.raw_seed_path):
        with open(config.data.raw_seed_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_samples.append(json.loads(line))

    if os.path.exists(config.data.synthetic_output_path):
        with open(config.data.synthetic_output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_samples.append(json.loads(line))

    gold_samples = []
    if os.path.exists(config.data.gold_validation_path):
        with open(config.data.gold_validation_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    gold_samples.append(json.loads(line))

    valid_raw = [
        s for s in raw_samples
        if validate_message_schema(s, config.data.min_prompt_words, config.data.min_response_words)
    ]
    valid_gold = [
        s for s in gold_samples
        if validate_message_schema(s, config.data.min_prompt_words, config.data.min_response_words)
    ]

    unique_pool, dups_removed = deduplicate_dataset(valid_raw, config.data.dedup_jaccard_threshold)
    print(f"[DataPrep] Total Raw: {len(raw_samples)} | Valid: {len(valid_raw)} | Duplicates Removed: {dups_removed} | Unique: {len(unique_pool)}")

    random.seed(config.project.seed)
    random.shuffle(unique_pool)

    split_ratios = config.data.split_ratios
    total_len = len(unique_pool)
    train_end = int(total_len * split_ratios[0])
    val_end = train_end + int(total_len * split_ratios[1])

    train_data = unique_pool[:train_end]
    val_data = unique_pool[train_end:val_end]
    test_data = unique_pool[val_end:]

    for i, g in enumerate(valid_gold):
        if i % 2 == 0:
            val_data.append(g)
        else:
            test_data.append(g)

    os.makedirs(config.data.processed_dir, exist_ok=True)

    def write_jsonl(path: str, data: List[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(config.data.train_path, train_data)
    write_jsonl(config.data.val_path, val_data)
    write_jsonl(config.data.test_path, test_data)

    stats = profile_token_distribution(train_data + val_data + test_data)
    print(f"[DataPrep] Split complete -> Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    print(f"[DataPrep] Token Distribution: Min={stats['min']}, Max={stats['max']}, Mean={stats['mean']}, P95={stats['p95']}")

    return {
        "train_count": len(train_data),
        "val_count": len(val_data),
        "test_count": len(test_data),
        "duplicates_removed": dups_removed,
        "token_p95": stats["p95"]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Financial Data Preparation Pipeline")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config) if os.path.exists(args.config) else PipelineConfig()
    prepare_and_split_data(cfg)
