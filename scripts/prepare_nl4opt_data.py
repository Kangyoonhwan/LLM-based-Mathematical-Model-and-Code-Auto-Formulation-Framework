import json
import os
import re
import argparse
from typing import Dict, Any, List


def classify_domain(text: str) -> str:
    lowered = text.lower()
    rules = {
        "workforce_scheduling": ["shift", "worker", "staff", "nurse", "employee", "schedule"],
        "transportation": ["route", "delivery", "warehouse", "shipment", "vehicle", "transport"],
        "production_planning": ["production", "factory", "machine", "inventory", "capacity"],
        "finance": ["portfolio", "asset", "investment", "risk", "budget", "return"],
    }
    best_domain = "general_or"
    best_score = 0
    for domain, keywords in rules.items():
        score = sum(1 for kw in keywords if kw in lowered)
        if score > best_score:
            best_domain = domain
            best_score = score
    return best_domain


def extract_structure_tags(text: str) -> Dict[str, Any]:
    lowered = text.lower()
    variable_types: List[str] = []
    if re.search(r"\bbinary\b|\b0-1\b", lowered):
        variable_types.append("binary")
    if re.search(r"\binteger\b|\bcount\b", lowered):
        variable_types.append("integer")
    if re.search(r"\bcontinuous\b|\bflow\b|\bamount\b", lowered):
        variable_types.append("continuous")
    if not variable_types:
        variable_types.append("unknown")

    constraint_types: List[str] = []
    for label, pattern in {
        "capacity": r"capacity|upper bound",
        "demand": r"demand|satisfy",
        "assignment": r"assign|exactly one",
        "balance": r"balance|conservation",
        "time_window": r"time window|deadline",
    }.items():
        if re.search(pattern, lowered):
            constraint_types.append(label)

    return {
        "variable_types": variable_types,
        "constraint_types": constraint_types,
    }


def normalize_record(idx: int, raw: Dict[str, Any]) -> Dict[str, Any]:
    scenario = raw.get("scenario") or raw.get("question") or raw.get("en_question") or ""
    math_model = raw.get("math_model") or raw.get("formula") or raw.get("answer") or raw.get("en_answer") or ""
    domain = raw.get("domain") or classify_domain(scenario)
    structure_tags = raw.get("structure_tags") or extract_structure_tags(scenario)
    return {
        "id": raw.get("id", f"nl4opt_{idx:05d}"),
        "scenario": scenario,
        "math_model": math_model,
        "domain": domain,
        "structure_tags": structure_tags,
    }


def load_raw_records(input_path: str) -> List[Dict[str, Any]]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return value
    raise ValueError("Unsupported input JSON format.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize NL4Opt-like records.")
    parser.add_argument("--input", required=True, help="Input JSON path")
    parser.add_argument("--output", default="rag_data/nl4opt_normalized.json", help="Output JSON path")
    args = parser.parse_args()

    raw_records = load_raw_records(args.input)
    normalized = [normalize_record(i + 1, raw) for i, raw in enumerate(raw_records)]

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"records": normalized}, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(normalized)} normalized records to {args.output}")


if __name__ == "__main__":
    main()
