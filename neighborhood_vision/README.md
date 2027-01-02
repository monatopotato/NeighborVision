# Camera, mask, and audio preview

The desktop app defaults to your laptop webcam and system audio devices. In the side-by-side view, the right panel adds a green synthetic mask to the same frame shown on the left.

## Run on Windows

From the repository root in PowerShell, using a Python installation with Tkinter:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r neighborhood_vision\requirements.txt
.\.venv\Scripts\python.exe -m neighborhood_vision.preview
```

If `.venv` already exists, start with the `pip install` line to add the audio dependency.

To open a trained segmentation checkpoint, follow the [Step 3 training and webcam instructions](STEP_3.md). Opening the app without a checkpoint uses the synthetic mask from Step 1.

Launch the preview with `--checkpoint` to color all recognized classes on the selected camera, photo, or video input. Use **Show masks for** to inspect one class.

For **Official UPA only**, keep the exported `unet_model.py` beside `camvid-unet.pt`. After you select **Start**, the app predicts on the CPU and shows each completed, original-resolution overlay on the right while the input continues on the left. It grabs the newest available frame when the previous prediction finishes. Turn off **Auto-predict** to use **Predict frame** on demand.

## Choose inputs and outputs

- **Video input** offers **Built-in laptop camera** (starts at index `0`) and **External webcam** (starts at `1`). Windows can expose cameras in a different order. If the wrong feed opens, select **Stop**, change the index, and select **Start**. Each choice keeps its own index while the app is open. **Image file** opens a still photo, **Video file** replays a clip, and **Phone stream** accepts a direct video URL.
- **Video output** controls what appears in the app window. Choose **Side by side**, **Camera only**, or **Mask only**. The mask view shows the camera image with the overlay.
- **Microphone** selects which input device records the test clip. **Speakers** selects the playback device. **System default** follows the operating system selection. Windows may list the same physical device under multiple audio APIs.
- **Record 3 sec** captures a short clip into memory. **Play test** sends that clip to the selected speakers or headphones. Once playback finishes, you can change the output and play the same clip again. The app starts recording only when you select **Record 3 sec**.

## Verify the preview

1. Choose **Built-in laptop camera** and select **Start**. Move in front of the camera. Both views should follow the same frame, with the oval in the mask preview. If you have a USB webcam, select **Stop**, choose **External webcam**, and start again to check its feed. Switch between the video outputs while either camera is running.
2. Choose your microphone. Select **Record 3 sec** and speak during the test. Check the recorded peak level, choose your laptop speakers or headphones, and select **Play test**. Confirm the camera preview continues while recording and playing.
3. Select **Stop** and confirm the status changes to **Stopped.** Then start again. If you need a repeatable input, choose **Video file**, browse to a short clip, and start it. Starting again after the clip ends replays it from the beginning.

## How the frames and masks line up

1. [`preview.py`](preview.py) opens the selected source using OpenCV. A capture thread holds the latest frame. The interface uses that same frame for both panels.
2. [`overlay.py`](overlay.py) computes where an aspect-preserving resize would put the original image inside a **256×192** model input. It constructs an example mask in those coordinates. A future model will receive frames padded with these same bounds and supply a binary mask at the model input resolution.
3. The overlay crops the model padding off the mask and resizes it to the original frame using nearest-neighbor interpolation. The result is still a binary mask. The blend function copies the frame and changes only the selected pixels. Both views then use the same aspect-preserving display transform.

For a future phone client, the portable part is the contract: source frame size, the content rectangle inside the model input, and a binary mask at model-input size. The desktop implementation uses NumPy and OpenCV. A native client can implement the same crop, resize, and blend with its own image APIs. If the camera frame is rotated for display, apply that orientation before preprocessing so the mask and the displayed frame share the same coordinates.
