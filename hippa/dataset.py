from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoFeatureExtractor

from .audio import is_vowel, load_wav, stress_digit


def prepare_item_for_model(
    item: dict[str, Any],
    phone_vocab: dict[str, int],
    word_vocab: dict[str, int],
    audio: np.ndarray,
) -> dict[str, Any]:
    canonical_phone_ids: list[int] = []
    words: list[dict[str, Any]] = []
    num_words = max(len(item["words"]), 1)
    for word_index, word in enumerate(item["words"]):
        phone_entries: list[dict[str, Any]] = []
        stressed_phone_count = sum(stress_digit(phone_symbol) > 0 for phone_symbol in word["phones"])
        vowel_count = sum(is_vowel(phone_symbol) for phone_symbol in word["phones"])
        word_feature_vector = np.asarray(
            [
                float(len(word["text"])),
                float(len(word["phones"])),
                float(vowel_count),
                float(stressed_phone_count),
                float(word_index / max(num_words - 1, 1)),
                float(stressed_phone_count > 0),
            ],
            dtype=np.float32,
        )

        for phone_index, (phone_symbol, phone_target) in enumerate(
            zip(word["phones"], word["phone_targets"], strict=True)
        ):
            phone_id = phone_vocab.get(phone_symbol, phone_vocab["<unk>"])
            canonical_phone_ids.append(phone_id)
            phone_entries.append(
                {
                    "symbol": phone_symbol,
                    "phone_id": phone_id,
                    "target_accuracy": float(phone_target),
                    "features": np.asarray(
                        [
                            float(phone_index / max(len(word["phones"]) - 1, 1)),
                            float(word_index / max(num_words - 1, 1)),
                            float(is_vowel(phone_symbol)),
                            float(stress_digit(phone_symbol)),
                            float(len(word["phones"])),
                            float(len(word["text"])),
                        ],
                        dtype=np.float32,
                    ),
                }
            )

        words.append(
            {
                "text": word["text"],
                "word_id": word_vocab.get(word["text"], word_vocab["<unk>"]),
                "index": word_index,
                "targets": {
                    "accuracy": float(word["targets"]["accuracy"]),
                    "stress": float(word["targets"]["stress"]),
                    "total": float(word["targets"]["total"]),
                },
                "features": word_feature_vector,
                "phones": phone_entries,
            }
        )

    return {
        "utt_id": item["utt_id"],
        "split": item["split"],
        "speaker_id": item["speaker_id"],
        "age_group": item["age_group"],
        "gender": item["gender"],
        "text": item["text"],
        "audio": audio,
        "sentence_features": np.asarray(item["sentence_features"], dtype=np.float32),
        "sentence_targets": item["sentence_targets"],
        "words": words,
        "canonical_phone_ids": canonical_phone_ids,
    }


class SpeechOceanDataset(Dataset):
    def __init__(self, manifest_bundle: dict[str, Any], split: str) -> None:
        self.items = [item for item in manifest_bundle["items"] if item["split"] == split]
        self.phone_vocab = manifest_bundle["phone_vocab"]
        self.word_vocab = manifest_bundle["word_vocab"]
        self.split = split

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.items[index]
        audio, sample_rate = load_wav(item["audio_path"])
        if sample_rate != 16000:
            raise ValueError(f"Expected 16kHz audio, got {sample_rate} for {item['audio_path']}.")
        return prepare_item_for_model(item, self.phone_vocab, self.word_vocab, audio)


class SpeechOceanCollator:
    def __init__(self, backbone_name: str) -> None:
        self.is_whisper = "whisper" in backbone_name.lower()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(backbone_name)

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        arrays = [item["audio"] for item in items]
        encode_kwargs = {
            "sampling_rate": 16000,
            "return_attention_mask": True,
            "return_tensors": "pt",
        }
        if self.is_whisper:
            encode_kwargs["padding"] = "max_length"
        else:
            encode_kwargs["padding"] = True
        encoded = self.feature_extractor(arrays, **encode_kwargs)
        target_lengths = torch.tensor([len(item["canonical_phone_ids"]) for item in items], dtype=torch.long)
        flat_targets = [phone_id for item in items for phone_id in item["canonical_phone_ids"]]
        ctc_targets = torch.tensor(flat_targets, dtype=torch.long) if flat_targets else torch.empty(0, dtype=torch.long)
        return {
            "inputs": encoded,
            "items": items,
            "ctc_targets": ctc_targets,
            "ctc_target_lengths": target_lengths,
        }
