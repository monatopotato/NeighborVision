"""Desktop camera preview for a phone stream, system camera, or video file."""

import argparse
from collections.abc import Callable
import math
from pathlib import Path
from pickle import UnpicklingError
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, ttk
from urllib.parse import urlsplit

import cv2
import numpy as np

from .audio import AudioControls
from .overlay import fit_rect, preview_frame


CAMERA_DEFAULTS = {"Built-in laptop camera": "0", "External webcam": "1"}
SOURCE_FIELDS = {
    **dict.fromkeys(CAMERA_DEFAULTS, "Camera index"),
    "Image file": "Image path",
    "Video file": "Video path",
    "Phone stream": "Stream URL",
}
VIDEO_VIEWS = {"Side by side": (0, 1), "Camera only": (0,), "Mask only": (1,)}
FrameProcessor = Callable[[np.ndarray], np.ndarray]
SnapshotProcessor = Callable[[np.ndarray, Event], np.ndarray]


def parse_source(kind: str, value: str) -> int | str:
    value = value.strip()
    if kind in CAMERA_DEFAULTS:
        try:
            camera_index = int(value)
            if camera_index >= 0:
                return camera_index
        except ValueError:
            pass
        raise ValueError("Enter a camera index such as 0 or 1.")
    if kind in {"Image file", "Video file"}:
        if Path(value).is_file():
            return str(Path(value).resolve())
        raise ValueError(f"Choose an existing {kind.lower()}.")

    url = urlsplit(value)
    if url.scheme in {"http", "https", "rtsp"} and url.hostname:
        return value
    raise ValueError("Enter the direct HTTP, HTTPS, or RTSP URL from your phone's camera app.")


class CaptureSession:
    def __init__(
        self, kind: str, source: int | str, processor: FrameProcessor | None = None,
        snapshot_processor: SnapshotProcessor | None = None,
    ):
        self.kind = kind
        self.source = source
        self.stop = Event()
        self.status: SimpleQueue[str] = SimpleQueue()
        self.latest: np.ndarray | None = None
        self.annotated: tuple[np.ndarray, np.ndarray] | None = None
        self.processor = processor
        self.snapshot_processor = snapshot_processor
        self.snapshot: np.ndarray | None = None
        self.predicting = Event()
        self.capture_done = Event()
        self.thread = Thread(target=self.read_frames, daemon=True)
        task = self.segment_snapshots if snapshot_processor else self.segment_frames
        self.inference_thread = Thread(target=task, daemon=True) if processor or snapshot_processor else None

    def start(self) -> None:
        self.thread.start()
        if self.inference_thread is not None:
            self.inference_thread.start()

    def is_running(self) -> bool:
        return self.thread.is_alive() or (
            self.inference_thread is not None and self.inference_thread.is_alive()
        )

    def request_prediction(self) -> None:
        if self.snapshot_processor and self.latest is not None and not self.predicting.is_set() and not self.stop.is_set():
            self.snapshot = self.latest
            self.predicting.set()

    def segment_snapshots(self) -> None:
        while not self.stop.is_set():
            if not self.predicting.wait(0.05):
                if self.capture_done.is_set() and self.latest is None:
                    return
                continue
            frame = self.snapshot
            started = monotonic()
            self.status.put("Predicting captured frame with UPA on CPU…")
            try:
                rendered = self.snapshot_processor(frame, self.stop)
                if not self.stop.is_set():
                    self.annotated = (frame, rendered)
                    height, width = frame.shape[:2]
                    self.status.put(f"UPA mask ready · {width}×{height} · {monotonic() - started:.1f}s")
            except (OSError, RuntimeError, ValueError, cv2.error) as error:
                if not self.stop.is_set():
                    self.status.put(f"Segmentation failed. {error}")
            finally:
                self.snapshot = None
                self.predicting.clear()

    def segment_frames(self) -> None:
        processor = self.processor
        if processor is None:
            return
        last_frame = None
        while not self.stop.is_set():
            done = self.capture_done.is_set()
            frame = self.latest
            if frame is not None and frame is not last_frame:
                try:
                    rendered = processor(frame)
                except (RuntimeError, ValueError, cv2.error) as error:
                    self.status.put(f"Segmentation failed. {error}")
                    return
                self.annotated = (frame, rendered)
                last_frame = frame
            elif done:
                return
            else:
                self.stop.wait(0.02)

    def read_frames(self) -> None:
        capture = cv2.VideoCapture()
        result = "Stopped."
        try:
            if self.kind == "Image file":
                self.latest = cv2.imdecode(np.fromfile(self.source, dtype=np.uint8), cv2.IMREAD_COLOR)
                if self.latest is None:
                    result = "Could not read the image. Try a PNG or JPEG."
                else:
                    result = "Image loaded. Select Predict frame." if self.snapshot_processor else "Image loaded."
                return
            if self.kind == "Phone stream":
                opened = capture.open(self.source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
                ])
            else:
                opened = capture.open(self.source)
            if not opened:
                result = {
                    "Phone stream": "Could not open the stream. Check the direct URL and Wi-Fi connection.",
                    "Video file": "Could not open the video. Try an MP4 or AVI clip.",
                }.get(self.kind, "Could not open that camera. Check its connection or try another index.")
                return

            is_file = self.kind == "Video file"
            fps = capture.get(cv2.CAP_PROP_FPS) if is_file else 0
            interval = 1 / fps if math.isfinite(fps) and fps > 0 else 1 / 30
            deadline = monotonic()
            self.status.put(
                "Connected. Select Predict frame." if self.snapshot_processor else
                "Connected. Running model inference." if self.processor else
                "Connected. The right panel uses a synthetic mask."
            )
            while not self.stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    if is_file and self.latest is not None:
                        result = "End of video. Predict the last frame or select Stop." if self.snapshot_processor else "End of video. Select Start to replay."
                    else:
                        result = "No more frames received. Check the source and try again."
                    break
                # Replacing one reference lets the UI skip stale frames if it falls behind.
                self.latest = frame
                if is_file:
                    deadline += interval
                    self.stop.wait(max(0, deadline - monotonic()))
        except (OSError, cv2.error):
            result = "The video backend could not read this source. Check the URL, device, or file."
        finally:
            capture.release()
            self.status.put("Stopped." if self.stop.is_set() else result)
            self.capture_done.set()


class PreviewApp:
    def __init__(
        self, root: tk.Tk, processor: FrameProcessor | None = None, class_name: str = "tree",
        *, snapshot_processor: SnapshotProcessor | None = None,
    ):
        self.root = root
        self.session: CaptureSession | None = None
        self.displayed_frame: np.ndarray | None = None
        self.rendered_frame: np.ndarray | None = None
        self.latest_frame: np.ndarray | None = None
        self.latest_pair: tuple[np.ndarray, np.ndarray] | None = None
        self.processor = processor
        self.snapshot_processor = snapshot_processor
        self.photos: list[tk.PhotoImage] = []
        self.last_sizes = None
        self.closing = False

        root.title("Neighborhood camera preview")
        root.geometry("1080x620")
        root.minsize(750, 435)
        root.protocol("WM_DELETE_WINDOW", self.close)

        content = ttk.Frame(root, padding=16)
        content.pack(fill="both", expand=True)
        controls = ttk.LabelFrame(content, text="Video", padding=(10, 6))
        controls.pack(fill="x", pady=(0, 12))
        controls.columnconfigure(3, weight=1)
        ttk.Label(controls, text="Video input").grid(row=0, column=0, padx=(0, 6), sticky="w")
        self.kind = tk.StringVar(value="Built-in laptop camera")
        self.source_picker = ttk.Combobox(
            controls, textvariable=self.kind, values=tuple(SOURCE_FIELDS), state="readonly", width=22,
        )
        self.source_picker.grid(row=0, column=1, padx=(0, 16))
        self.source_picker.bind("<<ComboboxSelected>>", self.change_source)
        self.field_label = ttk.Label(controls, text=SOURCE_FIELDS[self.kind.get()])
        self.field_label.grid(row=0, column=2, padx=(0, 6))
        self.entries = {
            kind: tk.StringVar(value=CAMERA_DEFAULTS.get(kind, "")) for kind in SOURCE_FIELDS
        }
        self.entry = ttk.Entry(controls, textvariable=self.entries[self.kind.get()])
        self.entry.grid(row=0, column=3, sticky="ew")
        self.entry.bind("<Return>", lambda _event: self.start())
        self.browse = ttk.Button(controls, text="Browse…", command=self.select_file)
        self.browse.grid(row=0, column=4, padx=(6, 0))
        self.start_button = ttk.Button(controls, text="Start", command=self.start)
        self.start_button.grid(row=0, column=5, padx=(6, 0))
        self.stop_button = ttk.Button(controls, text="Stop", command=self.stop, state="disabled")
        self.stop_button.grid(row=0, column=6, padx=(6, 0))

        ttk.Label(controls, text="Video output").grid(row=1, column=0, padx=(0, 6), pady=(6, 0), sticky="w")
        self.view = tk.StringVar(value="Side by side")
        self.view_picker = ttk.Combobox(
            controls, textvariable=self.view, values=tuple(VIDEO_VIEWS), state="readonly", width=13,
        )
        self.view_picker.grid(row=1, column=1, sticky="w", pady=(6, 0))
        self.view_picker.bind("<<ComboboxSelected>>", self.change_view)
        self.message = tk.StringVar()
        ttk.Label(controls, textvariable=self.message).grid(
            row=1, column=2, columnspan=5, sticky="w", pady=(6, 0),
        )
        if self.snapshot_processor:
            self.predict_button = ttk.Button(controls, text="Predict frame", command=self.predict_frame, state="disabled")
            self.predict_button.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.audio = AudioControls(content)
        self.audio.pack(fill="x", pady=(0, 12))

        self.panels = ttk.Frame(content)
        self.panels.pack(fill="both", expand=True)
        self.panels.rowconfigure(0, weight=1)
        self.video_panels = []
        self.canvases = []
        mask_title = (
            f"UPA snapshot · {class_name}" if snapshot_processor else
            f"Model mask · {class_name}" if processor else "Synthetic mask preview"
        )
        for title in ("Camera input", mask_title):
            panel = ttk.LabelFrame(self.panels, text=title, padding=6)
            canvas = tk.Canvas(panel, background="#151b22", highlightthickness=0, width=1, height=1)
            canvas.pack(fill="both", expand=True)
            self.video_panels.append(panel)
            self.canvases.append(canvas)

        self.change_view()
        self.change_source()
        root.after(25, self.refresh)

    def change_source(self, _event=None) -> None:
        kind = self.kind.get()
        self.field_label.configure(text=SOURCE_FIELDS[kind])
        self.entry.configure(textvariable=self.entries[kind])
        if kind in {"Image file", "Video file"}:
            self.browse.grid()
        else:
            self.browse.grid_remove()
        if kind in CAMERA_DEFAULTS:
            self.message.set("Use a different camera index if the wrong device opens.")
        else:
            self.message.set({
                "Phone stream": "Paste the direct stream URL from a phone camera app, then select Start.",
                "Image file": "Choose a PNG or JPEG, then select Start.",
                "Video file": "Choose a local video to check the preview without a camera.",
            }[kind])

    def change_view(self, _event=None) -> None:
        self.active_views = VIDEO_VIEWS[self.view.get()]
        self.last_sizes = None
        for index, panel in enumerate(self.video_panels):
            panel.grid_remove()
            self.panels.columnconfigure(index, weight=0, uniform="")
        for column, index in enumerate(self.active_views):
            self.panels.columnconfigure(column, weight=1, uniform="preview")
            self.video_panels[index].grid(row=0, column=column, sticky="nsew", padx=3)

    def select_file(self) -> None:
        kind = self.kind.get()
        filename = filedialog.askopenfilename(title="Choose an image" if kind == "Image file" else "Choose a video clip")
        if filename:
            self.entries[kind].set(filename)

    def predict_frame(self) -> None:
        if self.session is not None:
            self.session.request_prediction()

    def start(self) -> None:
        if self.session is not None or self.closing:
            return
        kind = self.kind.get()
        try:
            source = parse_source(kind, self.entries[kind].get())
        except ValueError as error:
            self.message.set(str(error))
            return
        self.displayed_frame = None
        self.rendered_frame = None
        self.latest_frame = None
        self.latest_pair = None
        self.photos.clear()
        for canvas in self.canvases:
            canvas.delete("all")
        self.session = CaptureSession(kind, source, self.processor, self.snapshot_processor)
        self.source_picker.configure(state="disabled")
        self.entry.configure(state="disabled")
        self.browse.configure(state="disabled")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.message.set("Opening source…")
        self.session.start()

    def stop(self) -> None:
        if self.session is not None:
            self.session.stop.set()
            self.stop_button.configure(state="disabled")
            self.message.set("Stopping source…")

    def close(self) -> None:
        self.closing = True
        self.stop()
        self.audio.record_button.configure(state="disabled")
        self.audio.play_button.configure(state="disabled")

    def refresh(self) -> None:
        self.audio.poll()
        if self.session is not None:
            finished = not self.session.is_running()
            self.latest_frame = self.session.latest
            self.latest_pair = self.session.annotated
            try:
                while True:
                    self.message.set(self.session.status.get_nowait())
            except Empty:
                pass
            if finished:
                if self.session.stop.is_set():
                    self.message.set("Stopped.")
                self.session = None
                self.source_picker.configure(state="readonly")
                self.entry.configure(state="normal")
                self.browse.configure(state="normal")
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")

        if self.closing and self.session is None and self.audio.pending is None:
            self.audio.executor.shutdown(wait=False)
            self.root.destroy()
            return

        if self.snapshot_processor:
            ready = (
                self.session is not None and self.session.latest is not None
                and not self.session.predicting.is_set() and not self.session.stop.is_set()
            )
            self.predict_button.configure(state="normal" if ready else "disabled")

        frame, rendered = self.latest_frame, None
        if self.processor and 1 in self.active_views and self.latest_pair is not None:
            frame, rendered = self.latest_pair
        if self.snapshot_processor and self.latest_pair is not None:
            rendered = self.latest_pair[1]
        if frame is not self.displayed_frame or rendered is not self.rendered_frame:
            self.displayed_frame = frame
            self.rendered_frame = rendered
            self.last_sizes = None

        sizes = tuple(
            (self.canvases[index].winfo_width(), self.canvases[index].winfo_height())
            for index in self.active_views
        )
        if self.displayed_frame is not None and sizes != self.last_sizes:
            self.draw_frames(self.displayed_frame, sizes)
            self.last_sizes = sizes
        self.root.after(25, self.refresh)

    def draw_frames(self, frame: np.ndarray, sizes: tuple[tuple[int, int], ...]) -> None:
        self.photos.clear()
        for index, (target_width, target_height) in zip(self.active_views, sizes):
            canvas = self.canvases[index]
            image = frame
            if index == 1:
                image = self.rendered_frame if self.processor or self.snapshot_processor else preview_frame(frame)
                if image is None:
                    canvas.delete("all")
                    continue
            height, width = image.shape[:2]
            content = fit_rect(width, height, target_width, target_height)
            resized = cv2.resize(image, (content.width, content.height), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            header = f"P6\n{content.width} {content.height}\n255\n".encode("ascii")
            photo = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
            self.photos.append(photo)
            canvas.delete("all")
            canvas.create_image(content.x, content.y, image=photo, anchor="nw")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Load trained CamVid segmentation weights")
    parser.add_argument("--class-name", choices=("tree", "car", "building", "road", "sign"), default="tree")
    args = parser.parse_args()
    processor = None
    snapshot_processor = None
    if args.checkpoint:
        try:
            import torch

            from .inference import Segmenter

            torch.set_num_threads(min(4, torch.get_num_threads()))
            processor = Segmenter(args.checkpoint, args.class_name)
            if processor.snapshot_only:
                snapshot_processor = processor.predict_snapshot
                processor = None
        except ImportError as error:
            parser.exit(1, f"Install PyTorch to use model checkpoints. {error}\n")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, UnpicklingError) as error:
            parser.exit(1, f"Could not load checkpoint: {error}\n")
    root = tk.Tk()
    PreviewApp(root, processor, args.class_name, snapshot_processor=snapshot_processor)
    root.mainloop()


if __name__ == "__main__":
    main()
