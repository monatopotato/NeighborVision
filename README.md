# Neighborhood Vision

Neighborhood Vision runs semantic segmentation on webcam footage or a saved video. The desktop app shows the source frame alongside a mask for a selected class: tree, car, building, road, or sign. It uses a small PyTorch U-Net trained from random initialization on CamVid.

## Run the desktop preview

From the repository root in Windows PowerShell, using Python 3.11 with Tkinter:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r neighborhood_vision\requirements.txt
.\.venv\Scripts\python.exe -m neighborhood_vision.preview
```

Choose your built-in camera, external webcam, or a local video file, then select **Start**. The preview starts with a synthetic mask so you can check frame alignment before training. See the [desktop app guide](neighborhood_vision/README.md) for input, output, and audio test controls.

## Prepare the data and train

1. Follow the [CamVid preparation guide](neighborhood_vision/STEP_2.md) to pair frames with masks, split by recording, and inspect class coverage.
2. Open the [U-Net training notebook](neighborhood_vision/step3_unet_colab.ipynb) in Google Colab. Edit the layers in **Define the U-Net**, then trace them before training. The [training guide](neighborhood_vision/STEP_3.md) covers the source upload and accelerator setup. Training plots update after each epoch.
3. Download and extract `camvid-unet-export.zip`. Place `camvid-unet.pt` in `artifacts/`. If you customized the model, copy the exported `unet_model.py` to `neighborhood_vision/unet_model.py`.

To load the checkpoint on your PC:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m neighborhood_vision.preview --checkpoint artifacts\camvid-unet.pt --class-name tree
```

Use `--class-name car`, `building`, `road`, or `sign` to highlight another class.

## Roadmap

The current app supports segmentation with a class selected at launch. The [project guide](PROJECT_GUIDE.md) tracks the next steps for typed requests and push-to-talk controls.
