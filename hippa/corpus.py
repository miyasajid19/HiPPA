from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .audio import extract_global_prosody_features, load_wav


def read_key_value_file(path: str | Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            key, value = line.split(maxsplit=1)
            mapping[key] = value
    return mapping


def load_scores(data_root: str | Path) -> dict[str, dict[str, Any]]:
    scores_path = Path(data_root) / "resource" / "scores.json"
    with scores_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_corpus_index(data_root: str | Path) -> pd.DataFrame:
    data_root = Path(data_root)
    rows: list[dict[str, object]] = []
    for split in ("train", "test"):
        split_dir = data_root / split
        wav_scp = read_key_value_file(split_dir / "wav.scp")
        texts = read_key_value_file(split_dir / "text")
        utt2spk = read_key_value_file(split_dir / "utt2spk")
        spk2age = read_key_value_file(split_dir / "spk2age")
        spk2gender = read_key_value_file(split_dir / "spk2gender")
        for utt_id, rel_path in wav_scp.items():
            speaker_id = utt2spk[utt_id]
            age = int(spk2age[speaker_id])
            rows.append(
                {
                    "utt_id": utt_id,
                    "split": split,
                    "speaker_id": speaker_id,
                    "age": age,
                    "gender": spk2gender[speaker_id],
                    "age_group": "child" if age < 18 else "adult",
                    "audio_path": str(data_root / rel_path),
                    "text": texts[utt_id],
                }
            )
    return pd.DataFrame(rows).sort_values(["split", "utt_id"]).reset_index(drop=True)


def apply_balanced_limit(frame: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    if limit is None:
        return frame
    train_part = frame.loc[frame["split"] == "train"]
    test_part = frame.loc[frame["split"] == "test"]
    train_limit = max(1, limit // 2)
    test_limit = max(1, limit - train_limit)
    return pd.concat([train_part.head(train_limit), test_part.head(test_limit)], ignore_index=True)


def build_vocabs(items: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    phone_symbols = sorted(
        {phone for item in items if item["split"] == "train" for word in item["words"] for phone in word["phones"]}
    )
    word_symbols = sorted(
        {word["text"] for item in items if item["split"] == "train" for word in item["words"]}
    )

    phone_vocab = {"<blank>": 0, "<unk>": 1}
    for phone_symbol in phone_symbols:
        phone_vocab[phone_symbol] = len(phone_vocab)

    word_vocab = {"<unk>": 0}
    for word_symbol in word_symbols:
        word_vocab[word_symbol] = len(word_vocab)
    return phone_vocab, word_vocab


def build_manifest(
    data_root: str | Path,
    artifact_dir: str | Path,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    data_dir = artifact_dir / "data"
    manifest_path = data_dir / "manifest.json"
    data_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists() and not overwrite:
        return load_manifest_bundle(artifact_dir)

    corpus_index = apply_balanced_limit(build_corpus_index(data_root), limit)
    scores = load_scores(data_root)
    items: list[dict[str, Any]] = []

    total_items = len(corpus_index)
    for row_index, row in corpus_index.iterrows():
        score = scores[row["utt_id"]]
        words: list[dict[str, Any]] = []
        num_phones = 0
        for word in score["words"]:
            phone_list = list(word["phones"])
            phone_targets = [float(value) for value in word["phones-accuracy"]]
            num_phones += len(phone_list)
            words.append(
                {
                    "text": word["text"],
                    "phones": phone_list,
                    "phone_targets": phone_targets,
                    "targets": {
                        "accuracy": float(word["accuracy"]),
                        "stress": float(word["stress"]),
                        "total": float(word["total"]),
                    },
                }
            )

        audio, sample_rate = load_wav(row["audio_path"])
        sentence_features = extract_global_prosody_features(
            audio=audio,
            sample_rate=sample_rate,
            num_words=len(words),
            num_phones=num_phones,
        )
        items.append(
            {
                "utt_id": row["utt_id"],
                "split": row["split"],
                "speaker_id": row["speaker_id"],
                "age": int(row["age"]),
                "gender": row["gender"],
                "age_group": row["age_group"],
                "audio_path": row["audio_path"],
                "text": row["text"],
                "sentence_features": sentence_features,
                "sentence_targets": {
                    "accuracy": float(score["accuracy"]),
                    "completeness": float(score["completeness"]),
                    "fluency": float(score["fluency"]),
                    "prosodic": float(score["prosodic"]),
                    "total": float(score["total"]),
                },
                "words": words,
            }
        )
        if (row_index + 1) % 100 == 0 or (row_index + 1) == total_items:
            print(f"Prepared manifest entries {row_index + 1}/{total_items}")

    phone_vocab, word_vocab = build_vocabs(items)
    bundle = {
        "items": items,
        "phone_vocab": phone_vocab,
        "word_vocab": word_vocab,
        "limit": limit,
        "num_items": len(items),
    }
    manifest_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def load_manifest_bundle(artifact_dir: str | Path) -> dict[str, Any]:
    manifest_path = Path(artifact_dir) / "data" / "manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))
