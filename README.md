# HIPPA — Speech Assessment Toolkit

A small toolkit for phone-level speech assessment and calibration. Contains model training, calibration, and inference utilities for use with the SpeechOcean dataset variants included in `data/`.

## Quickstart

1. Create and activate a Python virtual environment (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Prepare data under `data/` (the repository includes `data/speechocean762` with required manifests and audio structure).

3. Use the library from Python for ad-hoc inference (example below).

## Example: run inference from Python

```python
from pathlib import Path
from hippa.inference import load_inference_runtime, predict_from_audio_bytes

artifact_dir = Path("artifacts/calibrated_full")
data_root = Path("data/speechocean762")

# load runtime (CPU by default)
runtime = load_inference_runtime(artifact_dir, device_name="cpu")

# read a WAV file as bytes
wav_path = data_root / "resource" / "example.wav"  # replace with an actual file
wav_bytes = wav_path.read_bytes()

transcript = "SOME REFERENCE SENTENCE"
result = predict_from_audio_bytes(runtime, data_root, transcript, wav_bytes)
print(result)
```

Notes:
- `predict_from_audio_bytes` runs a lightweight ASR check (Whisper tiny) to verify uploaded audio matches the provided transcript. Use `require_prompt_match=False` to override the check.
- Runtime loading expects an artifacts directory containing model checkpoints and optional phone calibrator joblib.

## Repository layout

- `hippa/` — core package (audio, calibration, dataset, inference, trainer, etc.)
- `data/` — sample datasets (e.g. `speechocean762`)
- `artifacts/` — trained runs and checkpoints (see subfolders for runs)
- `requirements.txt` — Python dependencies

## Development

- Follow common Python packaging and linting workflows.
- Run experiments and store outputs under `artifacts/` so `load_inference_runtime` can find model files and calibrators.

