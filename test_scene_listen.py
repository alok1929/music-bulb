#!/usr/bin/env python3
"""
Run speech and music through Silero + YAMNet, then flash the bulb once.

Speech is macOS `say`. Music is a short synthesized loop (bass, chord, drums).
A mix of the two should land on speech+music.
"""

import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from config import BULB_IP
from controller import BulbController
from scene_listen import SceneListener, decide, light_from_scene, top_classes


def _read_wav(path: Path) -> tuple:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        ch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32)
        pcm = pcm.reshape(-1, ch).mean(axis=1) / 32768.0
    return pcm, sr


def _speech_clip() -> np.ndarray:
    path = Path(tempfile.gettempdir()) / "bulby_speech.wav"
    subprocess.run(
        [
            "say",
            "-o",
            str(path),
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            "This is a person speaking in the room. It is not a song.",
        ],
        check=True,
    )
    audio, sr = _read_wav(path)
    if sr != 16000:
        raise RuntimeError(f"expected 16 kHz speech, got {sr}")
    return audio


def _music_clip(seconds: float = 4.0, sr: int = 16000) -> np.ndarray:
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # I–V–vi–IV in A, one chord per second, with a drum-machine pulse.
    roots = [110.0, 164.81, 130.81, 87.31]
    audio = np.zeros(n, dtype=np.float64)
    for i, root in enumerate(roots):
        sl = slice(i * sr, (i + 1) * sr)
        tt = t[sl]
        bass = np.sin(2 * np.pi * (root / 2) * tt)
        chord = (
            np.sin(2 * np.pi * root * tt)
            + 0.7 * np.sin(2 * np.pi * root * 1.25 * tt)
            + 0.55 * np.sin(2 * np.pi * root * 1.5 * tt)
        )
        audio[sl] += 0.45 * bass + 0.28 * chord
    beat = (t * 2.0) % 1.0  # 120 bpm
    kick = np.exp(-beat * 28.0) * np.sin(2 * np.pi * 55.0 * t)
    hat_env = np.exp(-((t * 4.0) % 1.0) * 40.0)
    rng = np.random.default_rng(0)
    hat = hat_env * rng.uniform(-1.0, 1.0, n)
    audio += 0.55 * kick + 0.12 * hat
    audio /= np.max(np.abs(audio)) + 1e-9
    return (0.8 * audio).astype(np.float32)


def _run(listener: SceneListener, audio: np.ndarray, sr: int = 16000) -> dict:
    listener.reset()
    speeches, musics = [], []
    for i in range(0, audio.size - 512, 512):
        snap = listener.push(audio[i : i + 512], sr)
        if i > sr:  # ignore the first second while YAMNet fills
            speeches.append(snap["speech"])
            musics.append(snap["music"])
    speech = float(np.mean(speeches)) if speeches else 0.0
    music = float(np.mean(musics)) if musics else 0.0
    return {"speech": speech, "music": music, "label": decide(speech, music)}


def _play_on_bulb(listener: SceneListener, controller, audio: np.ndarray, seconds: float) -> None:
    listener.reset()
    sr = 16000
    # Fill Silero and YAMNet before the lamp moves, so the first sends
    # already carry the clip's label instead of the empty warmup.
    warm = min(audio.size, int(1.6 * sr))
    for i in range(0, warm - 512, 512):
        listener.push(audio[i : i + 512], sr)
    hop = 1600  # 0.1 s
    deadline = time.time() + seconds
    i = warm
    while time.time() < deadline and i + hop < audio.size:
        chunk = audio[i : i + hop]
        snap = listener.push(chunk, sr)
        spec = np.abs(np.fft.rfft(chunk * np.hanning(chunk.size)))
        freqs = np.fft.rfftfreq(chunk.size, 1.0 / sr)
        level = float(np.sqrt(np.mean(chunk ** 2)))
        level = min(1.0, level / 0.25)
        params = light_from_scene(snap["speech"], snap["music"], spec, freqs, level)
        controller.set_rgb(params["r"], params["g"], params["b"], params["brightness"])
        print(
            f"  bulb {params['label']:13}  bri={params['brightness']:3}  "
            f"rgb=({params['r']:3},{params['g']:3},{params['b']:3})  "
            f"speech={snap['speech']:.2f} music={snap['music']:.2f}"
        )
        i += hop
        time.sleep(0.12)


def main() -> None:
    print("Loading Silero VAD + YAMNet …")
    listener = SceneListener()

    print("\n— Speech (say) —")
    speech = _speech_clip()
    speech_scores = _run(listener, speech)
    ranked, _ = top_classes(speech[: 16000 * 3])
    print(f"  scores {speech_scores}")
    print("  yamnet", ", ".join(f"{n} {p:.2f}" for n, p in ranked))

    print("\n— Music (synth loop) —")
    music = _music_clip()
    music_scores = _run(listener, music)
    ranked, _ = top_classes(music[: 16000 * 3])
    print(f"  scores {music_scores}")
    print("  yamnet", ", ".join(f"{n} {p:.2f}" for n, p in ranked))

    print("\n— Speech over music —")
    n = min(speech.size, music.size)
    mix = 0.65 * speech[:n] + 0.7 * music[:n]
    mix = (mix / (np.max(np.abs(mix)) + 1e-9) * 0.85).astype(np.float32)
    mix_scores = _run(listener, mix)
    print(f"  scores {mix_scores}")

    ok = True
    if not (speech_scores["speech"] > 0.45 and speech_scores["speech"] > speech_scores["music"]):
        print("FAIL speech clip was not heard as speech")
        ok = False
    if not (music_scores["music"] > 0.20 and music_scores["music"] > music_scores["speech"]):
        print("FAIL music clip was not heard as music")
        ok = False
    if not (mix_scores["speech"] > 0.35 and mix_scores["music"] > 0.12):
        print("FAIL mix was not heard as both")
        ok = False
    if ok:
        print("\nClassifier OK.")
    else:
        sys.exit(1)

    print(f"\n— Bulb at {BULB_IP} —")
    controller = BulbController(BULB_IP)
    status = controller.get_status()
    if not status.get("connected"):
        print("Bulb unreachable. Classifier passed; light was not driven.")
        controller.shutdown()
        sys.exit(1)
    print("Music for ~2.5s, then speech for ~2.5s.")
    _play_on_bulb(listener, controller, music, 2.5)
    _play_on_bulb(listener, controller, speech, 2.5)
    controller.shutdown()
    print("\nDone.")


if __name__ == "__main__":
    main()
