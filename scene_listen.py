"""
Separate speech from music on the microphone, on CPU.

Silero VAD (MIT) scores speech. YAMNet (Apache 2.0) scores music, including
singing and instruments, as its own set of classes. The two scores stay
independent, so talking over a song is "speech+music" rather than one label
winning.

Music owns hue (log-frequency of the spectrum). Speech owns brightness and
pulls the colour toward white. Both together keep the music hue and let the
voice run the dimmer.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from spotify_sync import build_wiz_color

MODEL_DIR = Path(__file__).resolve().parent / "models"

SILERO_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)
YAMNET_URL = "https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx"
CLASSMAP_URL = (
    "https://raw.githubusercontent.com/tensorflow/models/master/"
    "research/audioset/yamnet/yamnet_class_map.csv"
)

# YAMNet class indices. Speech is talk, not singing. Music includes the song
# itself: accompaniment, singing, and electronic instruments.
SPEECH_IDS = (0, 1, 2, 3, 5, 12)  # speech, child, conversation, narration, synth voice, whisper
MUSIC_IDS = (24, 25, 31, 132, 133, 137, 148, 153, 156, 157, 158, 234, 261)

SPEECH_ON = 0.45
MUSIC_ON = 0.12


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def ensure_models(model_dir: Path = MODEL_DIR) -> None:
    _download(SILERO_URL, model_dir / "silero_vad.onnx")
    _download(YAMNET_URL, model_dir / "yamnet.onnx")
    _download(CLASSMAP_URL, model_dir / "yamnet_class_map.csv")


def decide(speech: float, music: float) -> str:
    speech_on = speech >= SPEECH_ON
    music_on = music >= MUSIC_ON
    if speech_on and music_on:
        return "speech+music"
    if speech_on:
        return "speech"
    if music_on:
        return "music"
    return "other"


def log_music_hue(spec: np.ndarray, freqs: np.ndarray) -> float:
    """Map the musical band (40 Hz–8 kHz) onto the whole hue wheel."""
    mask = (freqs >= 40.0) & (freqs <= 8000.0)
    if not np.any(mask):
        return 30.0
    f = freqs[mask]
    power = np.asarray(spec[mask], dtype=np.float64) ** 2
    total = float(power.sum())
    if total < 1e-12:
        return 30.0
    logf = np.log2(f / 40.0)
    span = np.log2(8000.0 / 40.0)
    centroid = float(np.sum(power * logf) / total)
    return (centroid / span) * 360.0 % 360.0


def light_from_scene(
    speech: float,
    music: float,
    spec: np.ndarray,
    freqs: np.ndarray,
    level: float,
) -> dict:
    """Hue, saturation, and dimmer for one bulb from the two scores."""
    label = decide(speech, music)
    level = float(max(0.0, min(1.0, level)))
    hue = log_music_hue(spec, freqs)

    if label == "speech":
        sat = 0.10
        hue = 32.0
        bri = int(36 + level * 219)
    elif label == "music":
        sat = 0.86
        bri = int(26 + (level ** 1.35) * 229)
    elif label == "speech+music":
        sat = 0.30
        bri = int(40 + level * 215)
    else:
        sat = 0.15
        bri = int(22 + level * 30)

    params = build_wiz_color(hue, sat, bri)
    params["label"] = label
    params["speech"] = float(speech)
    params["music"] = float(music)
    return params


class SceneListener:
    """Streaming speech and music scores from 16 kHz chunks."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort

        ensure_models(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self._silero = ort.InferenceSession(
            str(model_dir / "silero_vad.onnx"), opts, providers=providers
        )
        self._yamnet = ort.InferenceSession(
            str(model_dir / "yamnet.onnx"), opts, providers=providers
        )
        self._silero_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._silero_context = np.zeros((1, 64), dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._yamnet_buf = np.zeros(0, dtype=np.float32)
        self._since_yamnet = 0
        self.speech = 0.0
        self.music = 0.0
        self._src_hold = np.zeros(0, dtype=np.float32)
        self._src_rate: Optional[int] = None

    def reset(self) -> None:
        self._silero_state[:] = 0
        self._silero_context[:] = 0
        self._pending = np.zeros(0, dtype=np.float32)
        self._yamnet_buf = np.zeros(0, dtype=np.float32)
        self._since_yamnet = 0
        self.speech = 0.0
        self.music = 0.0
        self._src_hold = np.zeros(0, dtype=np.float32)

    def push(self, samples: np.ndarray, sample_rate: int) -> Dict[str, float]:
        """Feed one mic block. Returns smoothed speech and music scores in 0..1."""
        chunk = self._to_16k(np.asarray(samples, dtype=np.float32).reshape(-1), sample_rate)
        if chunk.size == 0:
            return self.snapshot()
        self._pending = np.concatenate([self._pending, chunk])
        self._yamnet_buf = np.concatenate([self._yamnet_buf, chunk])
        self._since_yamnet += int(chunk.size)

        while self._pending.size >= 512:
            frame = self._pending[:512]
            self._pending = self._pending[512:]
            prob = self._silero_frame(frame)
            # Fast attack so a word shows up, slower fall so a pause still reads.
            if prob >= self.speech:
                self.speech = 0.45 * self.speech + 0.55 * prob
            else:
                self.speech = 0.72 * self.speech + 0.28 * prob

        if self._yamnet_buf.size > 16000 * 3:
            self._yamnet_buf = self._yamnet_buf[-16000 * 3 :]
        # YAMNet frames are 0.96 s, hopping 0.48 s. Run once per new half-second.
        if self._since_yamnet >= 7680 and self._yamnet_buf.size >= 8000:
            music = self._yamnet_music(self._yamnet_buf)
            self.music = 0.55 * self.music + 0.45 * music
            self._since_yamnet = 0

        return self.snapshot()

    def snapshot(self) -> Dict[str, float]:
        return {
            "speech": float(self.speech),
            "music": float(self.music),
            "label": decide(self.speech, self.music),
        }

    def _silero_frame(self, frame: np.ndarray) -> float:
        window = np.concatenate([self._silero_context, frame.reshape(1, -1)], axis=1)
        out, state = self._silero.run(
            None,
            {
                "input": window.astype(np.float32),
                "state": self._silero_state,
                "sr": np.array(16000, dtype=np.int64),
            },
        )
        self._silero_state = state
        self._silero_context = window[:, -64:]
        return float(np.asarray(out).reshape(-1)[0])

    def _yamnet_music(self, waveform: np.ndarray) -> float:
        scores = self._yamnet.run(None, {"waveform": waveform.astype(np.float32)})[0]
        mean = np.mean(np.asarray(scores), axis=0)
        return float(np.max(mean[list(MUSIC_IDS)]))

    def _to_16k(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate == 16000:
            return samples.astype(np.float32, copy=False)
        if self._src_rate != sample_rate:
            self._src_hold = np.zeros(0, dtype=np.float32)
            self._src_rate = sample_rate
        block = np.concatenate([self._src_hold, samples.astype(np.float32, copy=False)])
        if block.size < 2:
            self._src_hold = block
            return np.zeros(0, dtype=np.float32)
        duration = (block.size - 1) / float(sample_rate)
        n_out = int(duration * 16000)
        if n_out <= 0:
            self._src_hold = block
            return np.zeros(0, dtype=np.float32)
        t_out = np.arange(n_out, dtype=np.float64) / 16000.0
        t_in = np.arange(block.size, dtype=np.float64) / float(sample_rate)
        out = np.interp(t_out, t_in, block).astype(np.float32)
        consumed = int(n_out / 16000.0 * sample_rate)
        self._src_hold = block[max(0, consumed - 1) :]
        return out


def top_classes(waveform_16k: np.ndarray, model_dir: Path = MODEL_DIR, n: int = 5) -> Tuple[list, float]:
    """Top YAMNet labels for a 16 kHz clip. Used by the test."""
    import csv
    import onnxruntime as ort

    ensure_models(model_dir)
    session = ort.InferenceSession(
        str(model_dir / "yamnet.onnx"), providers=["CPUExecutionProvider"]
    )
    scores = session.run(None, {"waveform": waveform_16k.astype(np.float32)})[0]
    mean = np.mean(np.asarray(scores), axis=0)
    names = {}
    with open(model_dir / "yamnet_class_map.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            names[int(row["index"])] = row["display_name"]
    order = np.argsort(mean)[::-1][:n]
    ranked = [(names.get(int(i), str(i)), float(mean[i])) for i in order]
    music = float(np.max(mean[list(MUSIC_IDS)]))
    return ranked, music
