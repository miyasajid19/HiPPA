from __future__ import annotations

from collections import Counter
from functools import lru_cache
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import pipeline

from .audio import ensure_sample_rate, extract_global_prosody_features, load_wav_bytes
from .calibration import PhoneScoreCalibrator, apply_phone_calibrator, load_phone_calibrator
from .dataset import SpeechOceanCollator, prepare_item_for_model
from .env import load_project_env

load_project_env()

from .trainer import load_trained_model, move_batch_to_device, select_device


TOKEN_PATTERN = re.compile(r"[A-Z']+")


@dataclass(slots=True)
class InferenceRuntime:
    model: torch.nn.Module
    checkpoint: dict[str, Any]
    collator: SpeechOceanCollator
    device: torch.device
    phone_calibrator: PhoneScoreCalibrator | None = None


@dataclass(slots=True)
class PromptConsistencyCheck:
    reference_text: str
    reference_tokens: list[str]
    detected_text: str
    detected_tokens: list[str]
    shared_tokens: list[str]
    shared_token_count: int
    token_precision: float
    token_recall: float
    token_f1: float
    passed: bool


def tokenize_prompt(text: str) -> list[str]:
    tokens = TOKEN_PATTERN.findall(text.upper())
    return [token for token in tokens if token]


def load_lexicon(data_root: str | Path) -> dict[str, list[str]]:
    lexicon_path = Path(data_root) / "resource" / "lexicon.txt"
    lexicon: dict[str, list[str]] = {}
    with lexicon_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            word = parts[0].upper()
            phones = parts[1:]
            lexicon.setdefault(word, phones)
    return lexicon


def load_prompt_catalog(data_root: str | Path) -> list[str]:
    prompts: list[str] = []
    for split in ("train", "test"):
        text_path = Path(data_root) / split / "text"
        with text_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                _, text = line.split(maxsplit=1)
                prompts.append(text.strip())
    return sorted(set(prompts))


def load_inference_runtime(artifact_dir: str | Path, device_name: str = "auto") -> InferenceRuntime:
    device = select_device(device_name)
    model, checkpoint = load_trained_model(artifact_dir, device)
    collator = SpeechOceanCollator(checkpoint["model_config"]["backbone_name"])
    phone_calibrator = load_phone_calibrator(artifact_dir)
    return InferenceRuntime(
        model=model,
        checkpoint=checkpoint,
        collator=collator,
        device=device,
        phone_calibrator=phone_calibrator,
    )


@lru_cache(maxsize=1)
def get_transcript_verifier():
    return pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        device=-1,
    )


def run_transcript_verifier(audio: Any, sample_rate: int) -> str:
    verifier = get_transcript_verifier()
    result = verifier({"array": audio, "sampling_rate": sample_rate})
    return str(result.get("text", "")).strip()


def compute_prompt_consistency(reference_text: str, detected_text: str) -> PromptConsistencyCheck:
    reference_tokens = tokenize_prompt(reference_text)
    detected_tokens = tokenize_prompt(detected_text)
    reference_counter = Counter(reference_tokens)
    detected_counter = Counter(detected_tokens)
    overlap_counter = reference_counter & detected_counter
    shared_tokens = list(overlap_counter.elements())
    shared_token_count = int(sum(overlap_counter.values()))
    token_precision = shared_token_count / max(len(detected_tokens), 1)
    token_recall = shared_token_count / max(len(reference_tokens), 1)
    token_f1 = (
        2.0 * token_precision * token_recall / (token_precision + token_recall)
        if (token_precision + token_recall) > 0.0
        else 0.0
    )
    passed = token_f1 >= 0.4
    return PromptConsistencyCheck(
        reference_text=" ".join(reference_tokens),
        reference_tokens=reference_tokens,
        detected_text=" ".join(detected_tokens),
        detected_tokens=detected_tokens,
        shared_tokens=shared_tokens,
        shared_token_count=shared_token_count,
        token_precision=token_precision,
        token_recall=token_recall,
        token_f1=token_f1,
        passed=passed,
    )


def build_inference_item(audio: Any, sample_rate: int, transcript: str, lexicon: dict[str, list[str]]) -> dict[str, Any]:
    tokens = tokenize_prompt(transcript)
    if not tokens:
        raise ValueError("Prompt text is empty. Please select or enter a sentence first.")

    missing_words = [token for token in tokens if token not in lexicon]
    if missing_words:
        raise ValueError(
            "These words are missing from the lexicon: " + ", ".join(sorted(set(missing_words)))
        )

    words: list[dict[str, Any]] = []
    num_phones = 0
    for token in tokens:
        phones = list(lexicon[token])
        num_phones += len(phones)
        words.append(
            {
                "text": token,
                "phones": phones,
                "phone_targets": [0.0] * len(phones),
                "targets": {
                    "accuracy": 0.0,
                    "stress": 10.0,
                    "total": 0.0,
                },
            }
        )

    sentence_features = extract_global_prosody_features(
        audio=audio,
        sample_rate=sample_rate,
        num_words=len(words),
        num_phones=num_phones,
    )
    return {
        "utt_id": "live_demo",
        "split": "inference",
        "speaker_id": "demo",
        "age": -1,
        "gender": "u",
        "age_group": "unknown",
        "audio": audio,
        "text": " ".join(tokens),
        "sentence_features": sentence_features,
        "sentence_targets": {
            "accuracy": 0.0,
            "completeness": 0.0,
            "fluency": 0.0,
            "prosodic": 0.0,
            "total": 0.0,
        },
        "words": words,
    }


def predict_from_audio_bytes(
    runtime: InferenceRuntime,
    data_root: str | Path,
    transcript: str,
    audio_bytes: bytes,
    require_prompt_match: bool = True,
) -> dict[str, Any]:
    lexicon = load_lexicon(data_root)
    audio, sample_rate = load_wav_bytes(audio_bytes)
    audio, sample_rate = ensure_sample_rate(audio, sample_rate)
    detected_text = run_transcript_verifier(audio, sample_rate)
    consistency_check = compute_prompt_consistency(transcript, detected_text)
    if require_prompt_match and not consistency_check.passed:
        raise ValueError(
            "Uploaded audio does not appear to match the reference sentence. "
            f"Detected speech: '{detected_text or '[empty]'}'. "
            f"Match score: {consistency_check.token_f1:.2f}. "
            "Please choose the correct prompt or enable the override option."
        )

    inference_item = build_inference_item(audio, sample_rate, transcript, lexicon)
    model_item = prepare_item_for_model(
        item=inference_item,
        phone_vocab=runtime.checkpoint["phone_vocab"],
        word_vocab=runtime.checkpoint["word_vocab"],
        audio=inference_item["audio"],
    )
    batch = runtime.collator([model_item])
    batch = move_batch_to_device(batch, runtime.device)

    with torch.no_grad():
        outputs = runtime.model(batch)

    utterance_row = outputs["rows"]["utterances"][0]
    word_rows = sorted(outputs["rows"]["words"], key=lambda row: row["word_index"])
    phone_rows = sorted(outputs["rows"]["phones"], key=lambda row: (row["word_index"], row["phone_index_in_word"]))
    if runtime.phone_calibrator is not None and phone_rows:
        phone_frame = pd.DataFrame(phone_rows)
        word_frame = pd.DataFrame(word_rows)
        utterance_frame = pd.DataFrame([utterance_row])
        calibrated_phone_frame = apply_phone_calibrator(
            phones=phone_frame,
            words=word_frame,
            utterances=utterance_frame,
            calibrator=runtime.phone_calibrator,
        )
        phone_rows = calibrated_phone_frame.sort_values(["word_index", "phone_index_in_word"]).to_dict("records")

    phones_by_word: dict[int, list[dict[str, Any]]] = {}
    for phone_row in phone_rows:
        phones_by_word.setdefault(int(phone_row["word_index"]), []).append(
            {
                "phone_index_in_word": int(phone_row["phone_index_in_word"]),
                "symbol": phone_row["phone_symbol"],
                "predicted_accuracy": float(phone_row["pred_phone_accuracy"]),
            }
        )

    weakest_words = sorted(word_rows, key=lambda row: row["pred_word_total"])[:3]
    return {
        "utt_id": utterance_row["utt_id"],
        "split": utterance_row["split"],
        "sentence": {
            "text": utterance_row["text"],
            "predicted": {
                "accuracy": float(utterance_row["pred_sentence_accuracy"]),
                "completeness": float(utterance_row["pred_sentence_completeness"]),
                "fluency": float(utterance_row["pred_sentence_fluency"]),
                "prosodic": float(utterance_row["pred_sentence_prosodic"]),
                "total": float(utterance_row["pred_sentence_total"]),
            },
        },
        "consistency_check": {
            "reference_text": consistency_check.reference_text,
            "detected_text": consistency_check.detected_text,
            "shared_tokens": consistency_check.shared_tokens,
            "shared_token_count": consistency_check.shared_token_count,
            "token_precision": consistency_check.token_precision,
            "token_recall": consistency_check.token_recall,
            "token_f1": consistency_check.token_f1,
            "passed": consistency_check.passed,
        },
        "words": [
            {
                "word_index": int(row["word_index"]),
                "text": row["word_text"],
                "predicted": {
                    "accuracy": float(row["pred_word_accuracy"]),
                    "stress": float(row["pred_word_stress"]),
                    "total": float(row["pred_word_total"]),
                },
                "phones": phones_by_word.get(int(row["word_index"]), []),
            }
            for row in word_rows
        ],
        "weakest_words": [
            {
                "word_index": int(row["word_index"]),
                "text": row["word_text"],
                "predicted_total": float(row["pred_word_total"]),
            }
            for row in weakest_words
        ],
    }
