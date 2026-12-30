# Step 3 · Build, train, and run a small U-Net

Open the [Colab notebook](step3_unet_colab.ipynb) and find **Define the U-Net**. `UNet.__init__` creates the trainable layers. `UNet.forward` connects them. This cell writes the model to `unet_model.py` inside Colab. The local starting point is [`unet_model.py`](unet_model.py), and the training and checkpoint code live in `train_unet.py` and `unet.py`.

## Start with the layers

Work through this trace with the default base width of 16. The dimensions are **channels × height × width** for one image.

| Operation | Output shape | What to inspect |
| --- | --- | --- |
| Input | `3×192×256` | RGB pixels scaled to `[0, 1]` |
| `encoder1` | `16×192×256` | Two padded `3×3` convolutions learn local features and preserve the grid |
| First pool, then `encoder2` | `32×96×128` | Pooling halves each spatial dimension and the next block increases channels |
| Second pool, then `bottleneck` | `64×48×64` | Features can use context from a larger part of the original frame |
| `up2`, concatenate with `skip2`, then `decoder2` | `32×96×128` | The upsampling layer produces 32 channels. The skip contributes 32 more, so the decoder consumes 64 |
| `up1`, concatenate with `skip1`, then `decoder1` | `16×192×256` | The upsampling layer produces 16 channels. The skip contributes 16 more, so the decoder consumes 32 |
| `head` | `6×192×256` | A learned `1×1` convolution scores the six CamVid classes at each pixel |

A `Conv2d` learns filters. `padding=1` on a `3×3` stride-1 convolution preserves height and width. Batch normalization tracks activation statistics during training and uses stored statistics in evaluation mode. ReLU supplies nonlinearity. `torch.cat(..., dim=1)` joins feature channels. The decoder can learn how much of each skip feature to use.

Try these edits one at a time:

1. **Make it narrower.** In the notebook’s shape trace, change `base_channels` from `16` to `8`. Predict the new concatenation widths and verify that the output still has six class channels.
2. **Give a convolution wider context.** In **Define the U-Net**, change the second convolution inside `double_conv` to `kernel_size=5, padding=2`. Rerun the model cell and then the shape trace. The spatial dimensions should stay the same and the number of weights should increase.
3. **Compare runs.** Change one setting, keep the data splits and seed fixed, and compare validation target mean IoU, per-class IoU, and epoch time. Look at small signs separately. Rerun **Train and save** for each architecture. Each run saves its own weights and a copy of the model source.

In **Choose decoder upsampling and trace the U-Net**, pick **Transposed convolution** for the baseline or **Guided upsampling** to train both decoder stages with an encoder-guided blend of bilinear and nearest-neighbor interpolation. The guided layers and their weights are part of the U-Net. The notebook saves the selected decoder in the checkpoint so it loads automatically on your PC.

## Run the notebook on Colab

1. Open [step3_unet_colab.ipynb](step3_unet_colab.ipynb) using **File → Upload notebook**. Under **Runtime → Change runtime type**, choose **T4 GPU** or **TPU**. Choose the same accelerator in Cell 1. T4 uses Colab’s installed CUDA PyTorch. TPU installs matching PyTorch/XLA packages. [Colab runtime availability](https://research.google.com/colaboratory/faq.html) · [PyTorch/XLA 2.9 installation](https://pypi.org/project/torch-xla/2.9.0/)
2. For the upload cell, select `artifacts/camvid-step3-source.zip`. Rebuild it from the repo root when you change the support files. Architecture edits happen in the model cell.

   ```powershell
   New-Item -ItemType Directory -Force artifacts | Out-Null
   Compress-Archive -LiteralPath neighborhood_vision\camvid.py, neighborhood_vision\overlay.py, neighborhood_vision\unet.py, neighborhood_vision\train_unet.py, neighborhood_vision\compare_upsampling.py -DestinationPath artifacts\camvid-step3-source.zip -Force
   ```

3. Run **Define the U-Net** and **Verify the accelerator**. The device check reports the assigned hardware, such as `Verified cuda on Tesla T4`. Then run **Prepare CamVid**, **Trace the U-Net**, and **Debug on four images**. The trace checks the shapes before you train. The debug cell repeats one batch to reveal errors in preprocessing, loss, or gradient flow. It uses its own weights.
4. Run **Train and save**. Use `epochs = 1` for the first end-to-end check or the default `12` for an initial experiment. Keep `batch_size = 8` as the same starting point for T4 GPU and TPU. Every batch produces logits, measures pixel cross-entropy, computes gradients, and updates the weights with AdamW. The training loop normalizes loss by the number of labeled pixels, and label `255` is ignored. Training uses complete shuffled batches. Validation and test pad the last batch with ignored examples to keep the shape fixed and count every real frame.
5. Watch the training loss and validation mean IoU plots update after each epoch. Pick model settings using validation. Run **Evaluate** after those settings are settled. It reports held-out IoU, pixel errors, and a majority-class comparison. In `test.pixel_errors`, the `by_true_class` section counts how many labeled pixels of each actual class were predicted correctly or incorrectly. Ignored pixels are excluded. The notebook saves the best checkpoint by **validation target mIoU** and can download the metrics JSON alongside it.

## Try Upsample Anything on a T4 GPU

After **Train and save**, enable `run_upsample_anything` in **Compare Upsample Anything** to turn the official method on. Leave the checkbox off to skip this comparison. The checkbox is independent of the decoder choice. Start with `validation_frames = 3`. The notebook runs the saved U-Net at half resolution and sends the same six probability maps through bilinear and Upsample Anything. The latter also receives the full-resolution RGB image. The standard full-resolution U-Net is a separate reference. The cell shows the masks and reports wrong pixels, mean IoU, and upsampling time. Per-class results are saved in `upsample-anything-metrics.json` and included in the notebook’s export ZIP. [Upsample Anything paper](https://arxiv.org/abs/2511.16301)

The pinned upstream `UPA` function runs a CUDA optimization loop for each image and returns an inference result. This notebook uses it as a validation-time upsampler for the model’s outputs. The trained decoder still uses its original layers, and the webcam remains on the standard preview path. [Pinned upstream implementation](https://github.com/seominseok0429/Upsample-Anything_Pytorch/blob/39251463a8bb352785c063c3c3f941f1dcdf4c51/src/upsample_anything.py)

## Load the weights on your PC

Download and extract `camvid-unet-export.zip` from the last notebook cell. Place `camvid-unet.pt` in the local repo’s `artifacts` directory. If you edited the notebook’s model cell, copy the exported `unet_model.py` to `neighborhood_vision/unet_model.py`. The preview checks that the source matches the checkpoint. It builds the model, loads the `state_dict`, sets evaluation mode, and runs it on the CPU. [PyTorch saving and loading guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

If PyTorch is missing locally, install it once in your project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Open the model preview:

```powershell
.\.venv\Scripts\python.exe -m neighborhood_vision.preview --checkpoint artifacts\camvid-unet.pt --class-name tree
```

Choose **Built-in laptop camera**, **External webcam**, or a saved outdoor clip and select **Start**. The right panel highlights the selected class. Use `--class-name car`, `building`, `road`, or `sign` to try another class. The app keeps each mask aligned to the exact frame the model ran on. Try a saved outdoor clip with a clearly visible target class first. The early model’s output will depend on its validation performance and how similar the clip is to CamVid.

To try the integration before Colab finishes, use `--checkpoint artifacts\camvid-unet-cpu-smoke.pt --class-name road`. This one-epoch CPU checkpoint reached **27.1% validation target mIoU**. Use the Colab checkpoint for your trained-model evaluation.

The preview turns each pixel’s six logits into a class with `argmax`, selects the requested class, removes the model padding, restores the camera resolution, and blends the mask into the frame. The class is selected at launch for this step. Typed requests and confidence handling come in Step 4.
