"""Select a microphone and speakers, then record and play a short test clip."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import tkinter as tk
from tkinter import ttk

import numpy as np
import sounddevice as sd


@dataclass(frozen=True)
class AudioClip:
    samples: np.ndarray
    sample_rate: int


def device_choices(kind: str) -> dict[str, int | None]:
    devices = {"System default": None}
    host_apis = sd.query_hostapis()
    for index, device in enumerate(sd.query_devices()):
        if device[f"max_{kind}_channels"]:
            api = host_apis[device["hostapi"]]["name"]
            devices[f"{index} · {device['name']} ({api})"] = index
    return devices


def record_clip(device: int | None, seconds: int = 3) -> AudioClip:
    info = sd.query_devices(device, "input")
    sample_rate = round(info["default_samplerate"])
    channels = min(2, info["max_input_channels"])
    with sd.InputStream(device=device, samplerate=sample_rate, channels=channels, dtype="float32") as stream:
        samples, overflowed = stream.read(seconds * sample_rate)
    if overflowed:
        raise RuntimeError("The microphone dropped samples. Try recording again.")
    return AudioClip(samples.mean(axis=1), sample_rate)


def play_clip(clip: AudioClip, device: int | None) -> None:
    info = sd.query_devices(device, "output")
    sample_rate = round(info["default_samplerate"])
    channels = min(2, info["max_output_channels"])
    samples = clip.samples
    if sample_rate != clip.sample_rate:
        # The short playback test can use linear interpolation between hardware rates.
        output_length = round(len(samples) * sample_rate / clip.sample_rate)
        positions = np.arange(output_length) * clip.sample_rate / sample_rate
        samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    output = np.repeat(samples[:, None], channels, axis=1)
    with sd.OutputStream(device=device, samplerate=sample_rate, channels=channels, dtype="float32") as stream:
        if stream.write(output):
            raise RuntimeError("The speaker stream ran out of samples. Try playback again.")


class AudioControls(ttk.LabelFrame):
    def __init__(self, parent):
        super().__init__(parent, text="Audio", padding=(10, 6))
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.clip = None
        self.microphone = tk.StringVar(value="System default")
        self.speakers = tk.StringVar(value="System default")
        self.status = tk.StringVar(value="Record a 3-second microphone test, then play it back.")

        self.columnconfigure(1, weight=1, uniform="audio-device")
        self.columnconfigure(3, weight=1, uniform="audio-device")
        ttk.Label(self, text="Microphone").grid(row=0, column=0, padx=(0, 6))
        self.input_picker = ttk.Combobox(self, textvariable=self.microphone, state="readonly", width=18)
        self.input_picker.grid(row=0, column=1, sticky="ew", padx=(0, 12))
        ttk.Label(self, text="Speakers").grid(row=0, column=2, padx=(0, 6))
        self.output_picker = ttk.Combobox(self, textvariable=self.speakers, state="readonly", width=18)
        self.output_picker.grid(row=0, column=3, sticky="ew")
        self.record_button = ttk.Button(self, text="Record 3 sec", command=self.record)
        self.record_button.grid(row=0, column=4, padx=(8, 0))
        self.play_button = ttk.Button(self, text="Play test", command=self.play, state="disabled")
        self.play_button.grid(row=0, column=5, padx=(6, 0))
        ttk.Label(self, textvariable=self.status).grid(row=1, column=0, columnspan=6, sticky="w", pady=(5, 0))

        try:
            self.inputs = device_choices("input")
            self.outputs = device_choices("output")
        except sd.PortAudioError as error:
            self.inputs = {"System default": None}
            self.outputs = {"System default": None}
            self.status.set(f"Could not list audio devices. {error}")
        self.input_picker.configure(values=tuple(self.inputs))
        self.output_picker.configure(values=tuple(self.outputs))

    def record(self) -> None:
        self.status.set("Recording for 3 seconds…")
        self.pending = self.executor.submit(record_clip, self.inputs[self.microphone.get()])
        self.update_buttons()

    def play(self) -> None:
        self.status.set("Playing the microphone test…")
        self.pending = self.executor.submit(play_clip, self.clip, self.outputs[self.speakers.get()])
        self.update_buttons()

    def update_buttons(self) -> None:
        busy = self.pending is not None
        self.record_button.configure(state="disabled" if busy else "normal")
        self.play_button.configure(state="normal" if not busy and self.clip is not None else "disabled")

    def poll(self) -> None:
        if self.pending is None or not self.pending.done():
            return
        try:
            result = self.pending.result()
            if isinstance(result, AudioClip):
                self.clip = result
                peak = np.max(np.abs(result.samples))
                self.status.set(f"Test recorded. Peak level {peak:.1%}. Select Play test to listen.")
            else:
                self.status.set("Playback finished.")
        except (sd.PortAudioError, ValueError, RuntimeError) as error:
            self.status.set(f"Audio test failed. {error}")
        finally:
            self.pending = None
            self.update_buttons()
