from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from hippa.env import load_project_env
from hippa.inference import load_inference_runtime, load_prompt_catalog, predict_from_audio_bytes
from hippa.trainer import build_prediction_report

load_project_env()

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "speechocean762"

TASK_SPECS = [
    ("phones", "target_phone_accuracy", "Phoneme", "Phone Accuracy"),
    ("words", "target_word_accuracy", "Word", "Word Accuracy"),
    ("words", "target_word_stress", "Word", "Word Stress"),
    ("words", "target_word_total", "Word", "Word Total"),
    ("utterances", "target_sentence_accuracy", "Sentence", "Sentence Accuracy"),
    ("utterances", "target_sentence_completeness", "Sentence", "Sentence Completeness"),
    ("utterances", "target_sentence_fluency", "Sentence", "Sentence Fluency"),
    ("utterances", "target_sentence_prosodic", "Sentence", "Sentence Prosodic"),
    ("utterances", "target_sentence_total", "Sentence", "Sentence Total"),
]


@dataclass(slots=True)
class ArtifactBundle:
    artifact_dir: Path
    metrics: dict[str, Any]
    history: list[dict[str, Any]]
    training_config: dict[str, Any]
    manifest: dict[str, Any]
    utterances: pd.DataFrame
    words: pd.DataFrame
    phones: pd.DataFrame


def completed_artifact_dirs() -> list[Path]:
    if not DEFAULT_ARTIFACT_ROOT.exists():
        return []
    directories: list[Path] = []
    for path in sorted(DEFAULT_ARTIFACT_ROOT.iterdir()):
        if (
            path.is_dir()
            and (path / "reports" / "metrics.json").exists()
            and (path / "predictions" / "utterances.pkl").exists()
        ):
            directories.append(path)
    return directories


@st.cache_data(show_spinner="Loading experiment artifacts...")
def get_bundle(artifact_dir: str):
    artifact_path = Path(artifact_dir)
    return ArtifactBundle(
        artifact_dir=artifact_path,
        metrics=json.loads((artifact_path / "reports" / "metrics.json").read_text(encoding="utf-8")),
        history=json.loads((artifact_path / "reports" / "history.json").read_text(encoding="utf-8")),
        training_config=json.loads((artifact_path / "reports" / "training_config.json").read_text(encoding="utf-8")),
        manifest=json.loads((artifact_path / "data" / "manifest.json").read_text(encoding="utf-8")),
        utterances=pd.read_pickle(artifact_path / "predictions" / "utterances.pkl"),
        words=pd.read_pickle(artifact_path / "predictions" / "words.pkl"),
        phones=pd.read_pickle(artifact_path / "predictions" / "phones.pkl"),
    )


@st.cache_resource(show_spinner="Loading model checkpoint...")
def get_runtime(artifact_dir: str):
    return load_inference_runtime(artifact_dir)


@st.cache_data(show_spinner=False)
def get_prompts(data_root: str) -> list[str]:
    return load_prompt_catalog(data_root)


def dataset_summary_frame(bundle: ArtifactBundle) -> pd.DataFrame:
    items = bundle.manifest["items"]
    speakers = {item["speaker_id"] for item in items}
    train_items = [item for item in items if item["split"] == "train"]
    test_items = [item for item in items if item["split"] == "test"]
    total_words = sum(len(item["words"]) for item in items)
    total_phones = sum(len(word["phones"]) for item in items for word in item["words"])
    avg_duration = sum(float(item["sentence_features"][0]) for item in items) / max(len(items), 1)
    rows = [
        ("Utterances", f"{len(items)}"),
        ("Train Utterances", f"{len(train_items)}"),
        ("Test Utterances", f"{len(test_items)}"),
        ("Speakers", f"{len(speakers)}"),
        ("Adult Speakers", f"{len({item['speaker_id'] for item in items if item['age_group'] == 'adult'})}"),
        ("Child Speakers", f"{len({item['speaker_id'] for item in items if item['age_group'] == 'child'})}"),
        ("Word Instances", f"{total_words}"),
        ("Phone Instances", f"{total_phones}"),
        ("Avg Duration (s)", f"{avg_duration:.3f}"),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def overall_metric_frame(bundle: ArtifactBundle) -> pd.DataFrame:
    rows = []
    for section_name, target_name, granularity, label in TASK_SPECS:
        values = bundle.metrics[section_name][target_name]["overall"]
        rows.append(
            {
                "Granularity": granularity,
                "Task": label,
                "MSE": float(values["mse"]),
                "Pearson": float(values["pearson"]),
                "Spearman": float(values["spearman"]),
                "QWK": float(values["qwk"]) if "qwk" in values else None,
            }
        )
    return pd.DataFrame(rows)


def subgroup_metric_frame(bundle: ArtifactBundle) -> pd.DataFrame:
    rows = []
    for section_name, target_name, granularity, label in TASK_SPECS:
        for group_name, values in bundle.metrics[section_name][target_name]["by_group"].items():
            rows.append(
                {
                    "Granularity": granularity,
                    "Task": label,
                    "Group": group_name.title(),
                    "MSE": float(values["mse"]),
                    "Pearson": float(values["pearson"]),
                    "Spearman": float(values["spearman"]),
                }
            )
    return pd.DataFrame(rows)


def architecture_comparison_frame(bundle: ArtifactBundle) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Component": "Primary strategy",
                "Paper Baseline": "Kaldi GOP pipeline with per-phone regressors",
                "Our Project": "Reference-conditioned hierarchical transformer",
            },
            {
                "Component": "Backbone",
                "Paper Baseline": "Native-speech TDNN acoustic model",
                "Our Project": bundle.training_config["backbone_name"],
            },
            {
                "Component": "Granularity",
                "Paper Baseline": "Phoneme only",
                "Our Project": "Phoneme, word, and sentence",
            },
            {
                "Component": "Outputs",
                "Paper Baseline": "Phone accuracy",
                "Our Project": "Phone, word, and sentence scoring heads",
            },
        ]
    )


def hardest_words_frame(bundle: ArtifactBundle, min_count: int = 20, top_n: int = 10) -> pd.DataFrame:
    error_frame = bundle.words.copy()
    error_frame["absolute_error"] = (error_frame["pred_word_total"] - error_frame["target_word_total"]).abs()
    grouped = (
        error_frame.groupby("word_text")
        .agg(Count=("word_text", "size"), word_total_mae=("absolute_error", "mean"))
        .reset_index()
        .rename(columns={"word_text": "Word", "word_total_mae": "Word Total MAE"})
    )
    return grouped.loc[grouped["Count"] >= min_count].sort_values("Word Total MAE", ascending=False).head(top_n)


def hardest_utterances_frame(bundle: ArtifactBundle, top_n: int = 10) -> pd.DataFrame:
    frame = bundle.utterances.copy()
    frame["Absolute Error"] = (frame["pred_sentence_total"] - frame["target_sentence_total"]).abs()
    return frame.sort_values("Absolute Error", ascending=False).head(top_n)[
        ["utt_id", "split", "age_group", "text", "target_sentence_total", "pred_sentence_total", "Absolute Error"]
    ]


def metric_cards(overall: pd.DataFrame) -> None:
    metric_lookup = {
        "Phone Accuracy": "Phone Accuracy PCC",
        "Word Total": "Word Total PCC",
        "Sentence Fluency": "Sentence Fluency PCC",
        "Sentence Total": "Sentence Total PCC",
    }
    cols = st.columns(4)
    for column, (task_name, label) in zip(cols, metric_lookup.items(), strict=True):
        value = float(overall.loc[overall["Task"] == task_name, "Pearson"].iloc[0])
        column.metric(label, f"{value:.3f}")


def render_sentence_report(report: dict[str, object]) -> None:
    sentence = report["sentence"]
    predicted = sentence["predicted"]
    st.subheader("Sentence Scores")
    target = sentence.get("target")
    rows = []
    for metric in ["accuracy", "completeness", "fluency", "prosodic", "total"]:
        row = {
            "Metric": metric.title(),
            "Predicted": round(predicted[metric], 3),
        }
        if target is not None:
            row["Target"] = round(target[metric], 3)
        rows.append(row)
    sentence_frame = pd.DataFrame(rows)
    if target is not None:
        sentence_frame = sentence_frame[["Metric", "Target", "Predicted"]]
    st.dataframe(sentence_frame, use_container_width=True, hide_index=True)


def render_word_report(report: dict[str, object]) -> None:
    st.subheader("Word-Level Breakdown")
    rows = []
    has_targets = bool(report["words"]) and "target" in report["words"][0]
    for word in report["words"]:
        row = {
            "Word Index": word["word_index"],
            "Word": word["text"],
            "Predicted Accuracy": round(word["predicted"]["accuracy"], 3),
            "Predicted Stress": round(word["predicted"]["stress"], 3),
            "Predicted Total": round(word["predicted"]["total"], 3),
        }
        if has_targets:
            row["Target Accuracy"] = round(word["target"]["accuracy"], 3)
            row["Target Stress"] = round(word["target"]["stress"], 3)
            row["Target Total"] = round(word["target"]["total"], 3)
        rows.append(row)
    frame = pd.DataFrame(rows)
    if has_targets:
        frame = frame[
            [
                "Word Index",
                "Word",
                "Target Accuracy",
                "Predicted Accuracy",
                "Target Stress",
                "Predicted Stress",
                "Target Total",
                "Predicted Total",
            ]
        ]
    st.dataframe(frame, use_container_width=True, hide_index=True)


def render_phone_report(report: dict[str, object]) -> None:
    st.subheader("Phone-Level Breakdown")
    rows = []
    has_targets = bool(report["phones"]) and "target_accuracy" in report["phones"][0]
    for phone in report["phones"]:
        row = {
            "Word Index": phone["word_index"],
            "Phone Index": phone["phone_index_in_word"],
            "Phone": phone["symbol"],
            "Predicted Accuracy": round(phone["predicted_accuracy"], 3),
        }
        if has_targets:
            row["Target Accuracy"] = round(phone["target_accuracy"], 3)
        rows.append(row)
    frame = pd.DataFrame(rows)
    if has_targets:
        frame = frame[["Word Index", "Phone Index", "Phone", "Target Accuracy", "Predicted Accuracy"]]
    st.dataframe(frame, use_container_width=True, hide_index=True)


def render_consistency_check(report: dict[str, object]) -> None:
    consistency = report.get("consistency_check")
    if not consistency:
        return
    st.subheader("Prompt Consistency Check")
    summary = pd.DataFrame(
        [
            {"Field": "Reference Text", "Value": consistency["reference_text"]},
            {"Field": "Detected Speech", "Value": consistency["detected_text"] or "[empty]"},
            {"Field": "Shared Tokens", "Value": ", ".join(consistency["shared_tokens"]) or "[none]"},
            {"Field": "Token F1", "Value": f"{float(consistency['token_f1']):.2f}"},
            {"Field": "Passed", "Value": "Yes" if consistency["passed"] else "No"},
        ]
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)


st.set_page_config(page_title="HiPPA Results Dashboard", layout="wide")

st.title("HiPPA Results Dashboard")
st.caption(
    "This dashboard combines saved experiment inspection with model-based pronunciation analysis. You can either upload a WAV file or record directly in the browser."
)

artifact_options = completed_artifact_dirs()
default_artifact = artifact_options[0] if artifact_options else DEFAULT_ARTIFACT_ROOT / "transformer_run"

with st.sidebar:
    st.header("Run Selection")
    artifact_dir_text = st.text_input("Artifact Directory", value=str(default_artifact))
    data_root_text = st.text_input("Data Root", value=str(DEFAULT_DATA_ROOT))
    st.info(
        "The dashboard reads saved experiment outputs and lets you analyze new audio either by uploading a WAV file or recording directly in the browser."
    )

artifact_dir = Path(artifact_dir_text)
data_root = Path(data_root_text)
if not artifact_dir.exists():
    st.error(f"Artifact directory does not exist: {artifact_dir}")
    st.stop()
if not data_root.exists():
    st.error(f"Data root does not exist: {data_root}")
    st.stop()

bundle = get_bundle(str(artifact_dir))
overall = overall_metric_frame(bundle)
subgroup = subgroup_metric_frame(bundle)
summary = dataset_summary_frame(bundle)
architecture = architecture_comparison_frame(bundle)

metric_cards(overall)

tab_analysis, tab_overview, tab_metrics, tab_training, tab_examples = st.tabs(
    ["Analyze Audio", "Overview", "Metrics", "Training", "Utterance Explorer"]
)

with tab_analysis:
    st.subheader("Pronunciation Analysis")
    st.caption(
        "Choose the expected sentence, then either upload a `.wav` file or record directly in the browser and run the trained model."
    )

    try:
        prompts = get_prompts(str(data_root))
    except Exception as exc:
        prompts = []
        st.error(f"Could not load prompt catalog: {exc}")

    prompt_mode = st.radio(
        "Prompt Mode",
        ["Select Dataset Prompt", "Custom Prompt"],
        horizontal=True,
        key="analysis_prompt_mode",
    )
    if prompt_mode == "Select Dataset Prompt":
        prompt_text = st.selectbox(
            "Reference Sentence",
            options=prompts,
            index=0 if prompts else None,
            key="analysis_prompt_select",
        )
    else:
        prompt_text = st.text_area(
            "Prompt Text",
            value="",
            height=100,
            placeholder="Enter the sentence the speaker read",
            key="analysis_prompt_text",
        )

    audio_source = st.radio(
        "Audio Source",
        ["Upload WAV File", "Record In Browser"],
        horizontal=True,
        key="analysis_audio_source",
    )

    uploaded_audio = None
    recorded_audio = None
    audio_bytes: bytes | None = None

    if audio_source == "Upload WAV File":
        uploaded_audio = st.file_uploader(
            "Upload WAV File",
            type=["wav"],
            help="Upload a 16-bit PCM WAV file for pronunciation scoring.",
        )
        if uploaded_audio is not None:
            st.audio(uploaded_audio)
            audio_bytes = uploaded_audio.getvalue()
    else:
        recorded_audio = st.audio_input("Record Your Pronunciation")
        if recorded_audio is not None:
            st.audio(recorded_audio)
            audio_bytes = recorded_audio.getvalue()

    allow_mismatch_override = st.checkbox(
        "Allow analysis even if transcript mismatch is detected",
        value=False,
        help="By default the app blocks obviously wrong prompt/audio pairs. Enable this only if you intentionally want to force scoring.",
    )

    analyze_clicked = st.button("Analyze Audio", type="primary", use_container_width=True)
    if analyze_clicked:
        if not prompt_text:
            st.warning("Please choose or enter a reference sentence first.")
        elif audio_bytes is None:
            if audio_source == "Upload WAV File":
                st.warning("Please upload a WAV file first.")
            else:
                st.warning("Please record audio first.")
        else:
            try:
                runtime = get_runtime(str(artifact_dir))
                analysis_report = predict_from_audio_bytes(
                    runtime=runtime,
                    data_root=data_root,
                    transcript=prompt_text,
                    audio_bytes=audio_bytes,
                    require_prompt_match=not allow_mismatch_override,
                )
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
            else:
                st.success("Analysis complete.")
                st.markdown(f"**Text:** {analysis_report['sentence']['text']}")
                render_consistency_check(analysis_report)
                if not analysis_report["consistency_check"]["passed"]:
                    st.warning(
                        "The transcript consistency guard thinks the uploaded speech does not match the reference sentence. "
                        "The scores below were produced only because the override option was enabled."
                    )
                render_sentence_report(analysis_report)
                if analysis_report.get("weakest_words"):
                    weakest = ", ".join(
                        f"{item['text']} ({item['predicted_total']:.2f})"
                        for item in analysis_report["weakest_words"]
                    )
                    st.warning(f"Weakest predicted words: {weakest}")
                render_word_report(analysis_report)
                render_phone_report(
                    {
                        "phones": [
                            {
                                "word_index": word["word_index"],
                                "phone_index_in_word": phone["phone_index_in_word"],
                                "symbol": phone["symbol"],
                                "predicted_accuracy": phone["predicted_accuracy"],
                            }
                            for word in analysis_report["words"]
                            for phone in word["phones"]
                        ]
                    }
                )

with tab_overview:
    left, right = st.columns([0.9, 1.1])
    with left:
        st.subheader("Dataset Summary")
        st.dataframe(summary, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Architecture Comparison")
        st.dataframe(architecture, use_container_width=True, hide_index=True)

    st.subheader("Key Findings")
    st.markdown(
        f"""
- The project fulfills the paper's missing **word-level and sentence-level scoring** tasks on SpeechOcean762.
- The strongest overall result is **Sentence Fluency PCC = {float(overall.loc[overall['Task'] == 'Sentence Fluency', 'Pearson'].iloc[0]):.3f}**.
- The main full-run headline metric is **Sentence Total PCC = {float(overall.loc[overall['Task'] == 'Sentence Total', 'Pearson'].iloc[0]):.3f}**.
- Phone-level performance remains below the paper's specialized GOP-feature baseline, so the project improves **scope and architecture** more than pure phone correlation.
"""
    )

with tab_metrics:
    st.subheader("Overall Metrics")
    st.dataframe(overall, use_container_width=True, hide_index=True)
    st.subheader("Adult vs Child Metrics")
    st.dataframe(subgroup, use_container_width=True, hide_index=True)

with tab_training:
    history = pd.DataFrame(bundle.history)
    st.subheader("Training History")
    st.dataframe(history, use_container_width=True, hide_index=True)

with tab_examples:
    st.subheader("Prediction Explorer")
    utterance_frame = bundle.utterances[["utt_id", "split", "age_group", "text"]].copy()
    split_choice = st.selectbox("Split", options=sorted(utterance_frame["split"].unique()))
    filtered = utterance_frame.loc[utterance_frame["split"] == split_choice].copy()
    filtered["Label"] = filtered["utt_id"] + " | " + filtered["text"]
    selected_label = st.selectbox("Select Utterance", options=filtered["Label"].tolist(), index=0)
    selected_utt_id = selected_label.split(" | ", maxsplit=1)[0]

    report = build_prediction_report(artifact_dir, selected_utt_id)
    st.markdown(f"**Text:** {report['sentence']['text']}")
    render_sentence_report(report)
    render_word_report(report)
    render_phone_report(report)

    st.subheader("Hardest Cases")
    st.dataframe(hardest_words_frame(bundle, top_n=8), use_container_width=True, hide_index=True)
    st.dataframe(hardest_utterances_frame(bundle, top_n=8), use_container_width=True, hide_index=True)
