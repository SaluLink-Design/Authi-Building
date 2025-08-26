import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# -----------------------------
# Data structures
# -----------------------------


@dataclass
class DatasetRow:
    pmb_code: str
    pmb_description: str
    treatment_component: str
    icd10_code: str
    icd10_description: str
    comments: str


@dataclass
class ICD10Suggestion:
    icd10_code: str
    icd10_description: str
    score: float
    pmb_code: str
    pmb_description: str
    treatment_component: str


# -----------------------------
# Utility functions
# -----------------------------


_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "at",
    "from",
    "is",
    "are",
    "was",
    "were",
    "be",
    "being",
    "been",
    "as",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "he",
    "she",
    "they",
    "them",
    "their",
    "there",
    "we",
    "our",
    "you",
    "your",
    "patient",
    "pt",
    "hx",
    "dx",
    "sx",
}


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9+\-/ ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    tokens = [t for t in normalize_text(text).split(" ") if t and t not in _STOPWORDS and len(t) > 2]
    return tokens


def make_ngrams(tokens: Sequence[str], n: int) -> List[str]:
    return [" ".join(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))]


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen: set = set()
    ordered: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


# -----------------------------
# Clinical note keyword extraction
# -----------------------------


def extract_keywords(clinical_note: str, max_keywords: int = 12) -> List[str]:
    """
    Try ClinicalBERT for salient tokens; if unavailable, fall back to a simple
    frequency-based keyword extraction over unigrams and bigrams.
    """
    # Attempt ClinicalBERT (optional). We avoid hard dependency.
    try:
        from transformers import AutoModelForMaskedLM, AutoTokenizer  # pyright: ignore[reportMissingImports]
        import torch

        model_name = "emilyalsentzer/Bio_ClinicalBERT"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForMaskedLM.from_pretrained(model_name)
        model.eval()

        encoded = tokenizer(clinical_note, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            outputs = model(**encoded)
        # Use input token ids as candidate tokens; filter to words (skip specials)
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        # Simple salience proxy: favor alphabetic, non-stopword tokens with rarer subwords
        candidate_tokens: List[str] = []
        for t in tokens:
            if t.startswith("##"):
                continue
            nt = re.sub(r"[^a-zA-Z0-9+/\-]", "", t)
            if not nt or nt.lower() in _STOPWORDS or len(nt) < 3:
                continue
            candidate_tokens.append(nt.lower())
        # Mix in bigrams from raw text to capture phrases
        unigram_counts = Counter(candidate_tokens)
        base_tokens = tokenize(clinical_note)
        bigrams = make_ngrams(base_tokens, 2)
        bigram_counts = Counter(bigrams)
        # Score = freq unigram + 2 * freq bigram membership
        scores: Dict[str, float] = defaultdict(float)
        for tok, c in unigram_counts.items():
            scores[tok] += float(c)
        for bg, c in bigram_counts.items():
            if c > 0:
                scores[bg] += 2.0 * float(c)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        ranked_terms = [t for t, _ in ranked]
        return ranked_terms[:max_keywords] if ranked_terms else base_tokens[:max_keywords]
    except Exception:
        # Lightweight fallback
        base_tokens = tokenize(clinical_note)
        bigrams = make_ngrams(base_tokens, 2)
        counts = Counter(base_tokens + bigrams)
        ranked = [t for t, _ in counts.most_common(max_keywords * 2)]
        return ranked[:max_keywords]


# -----------------------------
# Dataset loading and search
# -----------------------------


def load_dataset(csv_path: str) -> List[DatasetRow]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    rows: List[DatasetRow] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                DatasetRow(
                    pmb_code=(r.get("PMB Code") or "").strip(),
                    pmb_description=(r.get("PMB Description") or "").strip(),
                    treatment_component=(r.get("Treatment Component") or "").strip(),
                    icd10_code=(r.get("ICD10 Code") or "").strip(),
                    icd10_description=(r.get("ICD10 Description") or "").strip(),
                    comments=(r.get("Comments") or "").strip(),
                )
            )
    return rows


def _treatment_tokens(text: str) -> List[str]:
    # Split by semicolon, comma, and " and " connectors
    # Keep phrases intact where possible
    parts = re.split(r";|,|\band\b", text, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p and p.strip()]


def score_row_against_keywords(row: DatasetRow, keywords: Sequence[str]) -> float:
    # Build a searchable string from ICD desc, PMB desc, treatment components
    haystack = " ".join(
        [row.icd10_code, row.icd10_description, row.pmb_description, row.treatment_component]
    )
    hay_tokens = set(tokenize(haystack))
    score = 0.0
    for k in keywords:
        k_norm = normalize_text(k)
        if " " in k_norm:
            # phrase: add more weight if all terms appear
            terms = set(k_norm.split())
            overlap = len(terms.intersection(hay_tokens))
            if overlap == len(terms) and overlap > 0:
                score += 3.0
            elif overlap > 0:
                score += 1.5
        else:
            if k_norm in hay_tokens:
                score += 1.0
    # Mild boost for exact code match presence in keywords (e.g., clinician mentions G61)
    for k in keywords:
        if row.icd10_code.lower() == k.lower():
            score += 5.0
    return score


def match_icd10(rows: Sequence[DatasetRow], keywords: Sequence[str], top_k: int = 5) -> List[ICD10Suggestion]:
    scored: List[Tuple[float, DatasetRow]] = []
    for r in rows:
        s = score_row_against_keywords(r, keywords)
        if s > 0:
            scored.append((s, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    suggestions: List[ICD10Suggestion] = []
    seen_codes: set = set()
    for score, r in scored:
        if r.icd10_code in seen_codes:
            continue
        seen_codes.add(r.icd10_code)
        suggestions.append(
            ICD10Suggestion(
                icd10_code=r.icd10_code,
                icd10_description=r.icd10_description,
                score=float(round(score, 3)),
                pmb_code=r.pmb_code,
                pmb_description=r.pmb_description,
                treatment_component=r.treatment_component,
            )
        )
        if len(suggestions) >= top_k:
            break
    return suggestions


def map_pmb_for_icd10(rows: Sequence[DatasetRow], icd10_codes: Sequence[str]) -> Dict[str, List[DatasetRow]]:
    code_to_rows: Dict[str, List[DatasetRow]] = defaultdict(list)
    wanted = {c.strip().upper() for c in icd10_codes}
    for r in rows:
        if r.icd10_code.strip().upper() in wanted:
            code_to_rows[r.icd10_code].append(r)
    return code_to_rows


def aggregate_treatments(rows: Sequence[DatasetRow]) -> List[str]:
    all_components: List[str] = []
    for r in rows:
        all_components.extend(_treatment_tokens(r.treatment_component))
    return unique_preserve_order([c for c in (s.strip() for s in all_components) if c])


# -----------------------------
# Documentation prompts
# -----------------------------


_PROMPT_TEMPLATES: Dict[str, List[str]] = {
    "ventilation": [
        "ICU charting with ventilator settings and durations",
        "Ventilator logs or device downloads",
        "Arterial blood gas results supporting ventilation necessity",
    ],
    "plasmapheresis": [
        "Procedure notes detailing sessions and exchange volumes",
        "Consent forms and peri-procedural nursing notes",
        "Laboratory results pre/post procedure",
    ],
    "medical management": [
        "Medication chart with doses and dates",
        "Progress notes documenting response to therapy",
        "Diagnostic results guiding management (labs, imaging)",
    ],
    "chemotherapy": [
        "Oncology regimen protocol and dosing records",
        "Infusion center administration records",
        "Adverse event monitoring notes",
    ],
    "radiation therapy": [
        "Radiation plan and fractionation schedule",
        "Dosimetry reports",
        "Radiation oncology consult notes",
    ],
    "surgery": [
        "Operative report",
        "Anesthesia record",
        "Post-operative notes and pathology (if applicable)",
    ],
}


def generate_documentation_prompts(treatments: Sequence[str]) -> Dict[str, List[str]]:
    prompts: Dict[str, List[str]] = {}
    for t in treatments:
        key = normalize_text(t)
        # Map to base templates by best fuzzy contains
        matched_key: Optional[str] = None
        for base in _PROMPT_TEMPLATES.keys():
            if base in key:
                matched_key = base
                break
        if matched_key is None:
            prompts[t] = [
                "Progress notes and orders related to this treatment",
                "Relevant labs/imaging supporting treatment",
            ]
        else:
            prompts[t] = _PROMPT_TEMPLATES[matched_key]
    return prompts


# -----------------------------
# Pipeline orchestration
# -----------------------------


def run_pipeline(clinical_note: str, dataset_csv_path: str, top_k: int = 5) -> Dict:
    rows = load_dataset(dataset_csv_path)
    keywords = extract_keywords(clinical_note)
    icd_suggestions = match_icd10(rows, keywords, top_k=top_k)

    icd_codes = [s.icd10_code for s in icd_suggestions]
    icd_to_rows = map_pmb_for_icd10(rows, icd_codes)

    pmb_map: Dict[str, Dict] = {}
    for icd, rlist in icd_to_rows.items():
        treatments = aggregate_treatments(rlist)
        prompts = generate_documentation_prompts(treatments)
        # Assume all rows for a given ICD share the same PMB code(s)
        pmb_codes = unique_preserve_order([r.pmb_code for r in rlist if r.pmb_code])
        pmb_descs = unique_preserve_order([r.pmb_description for r in rlist if r.pmb_description])
        pmb_map[icd] = {
            "pmb_codes": pmb_codes,
            "pmb_descriptions": pmb_descs,
            "treatment_components": treatments,
            "documentation_prompts": prompts,
        }

    result = {
        "keywords": keywords,
        "icd10_suggestions": [
            {
                "icd10_code": s.icd10_code,
                "icd10_description": s.icd10_description,
                "score": s.score,
                "pmb_code": s.pmb_code,
                "pmb_description": s.pmb_description,
                "treatment_component": s.treatment_component,
            }
            for s in icd_suggestions
        ],
        "icd10_to_pmb": pmb_map,
    }
    return result


def _read_stdin_fallback() -> Optional[str]:
    try:
        if not sys.stdin.isatty():
            data = sys.stdin.read()
            return data if data and data.strip() else None
    except Exception:
        return None
    return None


def main():
    parser = argparse.ArgumentParser(description="Authi 1.0 - Clinical note to ICD-10/PMB pipeline")
    parser.add_argument(
        "--dataset",
        required=False,
        default="Brain and nervous system and respiratory system. csv.csv",
        help="Path to the PMB/ICD-10 dataset CSV",
    )
    parser.add_argument("--note", required=False, help="Clinical note text. If omitted, read from stdin.")
    parser.add_argument("--top_k", type=int, default=5, help="Number of ICD-10 suggestions to return")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    args = parser.parse_args()

    note = args.note or _read_stdin_fallback()
    if not note:
        print("Error: Provide --note or pipe clinical note text via stdin", file=sys.stderr)
        sys.exit(2)

    result = run_pipeline(note, args.dataset, top_k=args.top_k)
    if args.pretty:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()


