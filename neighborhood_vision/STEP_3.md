# Step 3 · Build, train, and run a small U-Net

Open [`unet.py`](unet.py) beside the [Colab notebook](step3_unet_colab.ipynb). `UNet.__init__` creates the trainable layers. `UNet.forward` connects them. `train_unet.py` supplies batches, computes the loss, updates weights, and evaluates the checkpoint. The notebook runs the same code you can edit here.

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
2. **Give a convolution wider context.** Change the second convolution inside `double_conv` to `kernel_size=5, padding=2`. Rebuild the source bundle and rerun the shape trace. The spatial dimensions should stay the same and the number of weights should increase.
3. **Compare runs.** Change one setting, keep the data splits and seed fixed, and compare validation target mean IoU, per-class IoU, and epoch time. Look at small signs separately. Save each model with the exact source version that created it. When changing layer structure, update `ARCHITECTURE` in `unet.py` and train a new checkpoint before loading it in the webcam app.

## Run the notebook on Colab

1. Open [step3_unet_colab.ipynb](step3_unet_colab.ipynb) using **File → Upload notebook**. Under **Runtime → Change runtime type**, choose **T4 GPU** or **TPU**. Choose the same accelerator in Cell 1. T4 uses Colab’s installed CUDA PyTorch. TPU installs matching PyTorch/XLA packages. After the source upload, the notebook runs a tensor operation and reports the assigned device, such as `Verified cuda on Tesla T4`. [Colab runtime availability](https://research.google.com/colaboratory/faq.html) · [PyTorch/XLA 2.9 installation](https://pypi.org/project/torch-xla/2.9.0/)
2. For the upload cell, select `artifacts/camvid-step3-source.zip`. After a local edit, rebuild it from the repo root and upload the new copy in a fresh runtime.

   ```powershell
   New-Item -ItemType Directory -Force artifacts | Out-Null
   Compress-Archive -LiteralPath neighborhood_vision\camvid.py, neighborhood_vision\overlay.py, neighborhood_vision\unet.py, neighborhood_vision\train_unet.py -DestinationPath artifacts\camvid-step3-source.zip -Force
   ```

3. Run **Prepare CamVid**, **Trace the U-Net**, and **Debug on four images**. The trace checks the shapes before you train. The debug cell repeats one batch to reveal errors in preprocessing, loss, or gradient flow. It uses its own weights.
4. Run **Train and save**. Use `epochs = 1` for the first end-to-end check or the default `12` for an initial experiment. Keep `batch_size = 8` as the same starting point for T4 GPU and TPU. Every batch produces logits, measures pixel cross-entropy, computes gradients, and updates the weights with AdamW. The training loop normalizes loss by the number of labeled pixels, and label `255` is ignored. Training uses complete shuffled batches. Validation and test pad the last batch with ignored examples to keep the shape fixed and count every real frame.
5. Watch the training loss and validation mean IoU plots update after each epoch. Pick model settings using validation. Run **Evaluate** after those settings are settled. It prints held-out per-class IoU, the mean across the five requested classes, and a majority-class comparison. The notebook saves the best checkpoint by **validation target mIoU** and can download the metrics JSON alongside it.

## Load the weights on your PC

Download `camvid-unet.pt` in the last notebook cell and place it in the local repo’s `artifacts` directory. Use the same `unet.py` you uploaded to Colab. The checkpoint stores the model weights and batch-normalization buffers as CPU tensors, plus the base width, RGB preprocessing, class mapping, and input size. The desktop loader reconstructs the model, loads the `state_dict`, sets evaluation mode, and runs it on the CPU. [PyTorch saving and loading guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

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
