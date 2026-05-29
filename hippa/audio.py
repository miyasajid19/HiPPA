from __future__ import annotations

import wave
from io import BytesIO
from pathlib import Path

import numpy as np

EPSILON = 1e-8
DEFAULT_SAMPLE_RATE = 16000
FRAME_LENGTH = 400
HOP_LENGTH = 160

VOWEL_BASES = {
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
}


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        num_frames = wav_file.getnframes()
        frames = wav_file.readframes(num_frames)

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sample_width} for {wav_path}.")

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, int(sample_rate)


def load_wav_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(BytesIO(audio_bytes), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        num_frames = wav_file.getnframes()
        frames = wav_file.readframes(num_frames)

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV bytes, got sample width {sample_width}.")

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, int(sample_rate)


def resample_audio(audio: np.ndarray, original_sample_rate: int, target_sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    if original_sample_rate == target_sample_rate:
        return audio.astype(np.float32)
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    original_times = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    target_size = max(1, int(round(audio.size * target_sample_rate / original_sample_rate)))
    target_times = np.linspace(0.0, 1.0, num=target_size, endpoint=False)
    resampled = np.interp(target_times, original_times, audio).astype(np.float32)
    return resampled


def ensure_sample_rate(audio: np.ndarray, sample_rate: int, target_sample_rate: int = DEFAULT_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    if sample_rate == target_sample_rate:
        return audio.astype(np.float32), sample_rate
    return resample_audio(audio, sample_rate, target_sample_rate), target_sample_rate


def frame_audio(audio: np.ndarray, frame_length: int = FRAME_LENGTH, hop_length: int = HOP_LENGTH) -> np.ndarray:
    if audio.size == 0:
        return np.zeros((1, frame_length), dtype=np.float32)
    if audio.size < frame_length:
        audio = np.pad(audio, (0, frame_length - audio.size))
    num_frames = 1 + int(np.ceil(max(0, audio.size - frame_length) / hop_length))
    padded_length = (num_frames - 1) * hop_length + frame_length
    if padded_length > audio.size:
        audio = np.pad(audio, (0, padded_length - audio.size))
    shape = (num_frames, frame_length)
    strides = (audio.strides[0] * hop_length, audio.strides[0])
    return np.lib.stride_tricks.as_strided(audio, shape=shape, strides=strides).copy()


def extract_global_prosody_features(audio: np.ndarray, sample_rate: int, num_words: int, num_phones: int) -> list[float]:
    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError(f"Expected 16kHz audio, got {sample_rate}.")

    frames = frame_audio(audio)
    energy = np.sqrt(np.mean(frames**2, axis=1) + EPSILON).astype(np.float32)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1).astype(np.float32)

    fft = np.fft.rfft(frames * np.hamming(FRAME_LENGTH).astype(np.float32), axis=1)
    power = np.abs(fft) ** 2
    freqs = np.fft.rfftfreq(FRAME_LENGTH, d=1.0 / sample_rate)
    pitch_band = (freqs >= 70.0) & (freqs <= 350.0)
    pitch = np.zeros(frames.shape[0], dtype=np.float32)
    if np.any(pitch_band):
        peak_indices = np.argmax(power[:, pitch_band], axis=1)
        pitch = freqs[pitch_band][peak_indices].astype(np.float32)

    silence_threshold = max(float(np.percentile(energy, 12)), float(np.median(energy) * 0.25))
    silence = energy <= silence_threshold
    voiced = (~silence) & (pitch > 0.0)
    voiced_pitch = pitch[voiced]

    pause_lengths: list[int] = []
    current_pause = 0
    for is_silent in silence:
        if is_silent:
            current_pause += 1
        elif current_pause:
            pause_lengths.append(current_pause)
            current_pause = 0
    if current_pause:
        pause_lengths.append(current_pause)
    pause_seconds = np.asarray(pause_lengths, dtype=np.float32) * (HOP_LENGTH / sample_rate)

    duration_sec = float(audio.size / sample_rate)
    return [
        duration_sec,
        float(num_words / max(duration_sec, 1e-6)),
        float(num_phones / max(duration_sec, 1e-6)),
        float(energy.mean()),
        float(energy.std()),
        float(zcr.mean()),
        float(np.mean(silence.astype(np.float32))),
        float(np.sum(np.asarray(pause_lengths, dtype=np.float32) >= 3)),
        float(pause_seconds.max()) if pause_seconds.size else 0.0,
        float(voiced_pitch.mean()) if voiced_pitch.size else 0.0,
        float(voiced_pitch.std()) if voiced_pitch.size else 0.0,
        float(np.mean(voiced.astype(np.float32))),
    ]


def weighted_spans(total_frames: int, weights: list[int] | np.ndarray) -> list[tuple[int, int]]:
    if total_frames <= 0 or len(weights) == 0:
        return []

    weights_array = np.asarray(weights, dtype=np.float64)
    weights_array = np.where(weights_array <= 0.0, 1.0, weights_array)
    cumulative = np.cumsum(weights_array)
    edges = np.rint(np.concatenate([[0.0], cumulative / cumulative[-1] * total_frames])).astype(int)
    edges[0] = 0
    edges[-1] = total_frames

    spans: list[tuple[int, int]] = []
    for index in range(len(weights_array)):
        start = int(edges[index])
        end = int(edges[index + 1])
        if end <= start:
            end = min(total_frames, start + 1)
        spans.append((start, end))
    return spans


def clip_span(start: int, end: int, total_frames: int) -> tuple[int, int]:
    if total_frames <= 0:
        return 0, 0
    start = max(0, min(start, total_frames - 1))
    end = max(start + 1, min(end, total_frames))
    return start, end


def strip_stress(phone_symbol: str) -> str:
    return "".join(character for character in phone_symbol if not character.isdigit())


def stress_digit(phone_symbol: str) -> int:
    digits = [character for character in phone_symbol if character.isdigit()]
    return int(digits[0]) if digits else 0


def is_vowel(phone_symbol: str) -> int:
    return int(strip_stress(phone_symbol) in VOWEL_BASES)
