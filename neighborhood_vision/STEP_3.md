# Step 3 · Build, train, and run a small U-Net

Open the [Colab notebook](step3_unet_colab.ipynb) and find **Define the U-Net**. `UNet.__init__` creates the trainable layers. `UNet.forward` connects them. This cell writes the model to `unet_model.py` inside Colab. The local starting point is [`unet_model.py`](unet_model.py), and the training and checkpoint code live in `train_unet.py` and `unet.py`.

## Start with the layers

To reproduce this baseline trace, set `base_channels = 16` and `bottleneck_blocks = 0`. The dimensions are **channels × height × width** for one image. The notebook now starts with `base_channels = 32` and `bottleneck_blocks = 3`.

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
2. **Give a convolution wider context.** In **Define the U-Net**, change the second convolution inside `double_conv` to `kernel_size=5, padding=2 * dilation`. Rerun the model cell and then the shape trace. The spatial dimensions should stay the same and the number of weights should increase.
3. **Compare runs.** Change one setting, keep the data splits and seed fixed, and compare validation target mean IoU, per-class IoU, and epoch time. Look at small signs separately. Rerun **Train and save** for each architecture. Each run saves its own weights and a copy of the model source.

In **Choose a model path and trace its layers**, pick **Standard U-Net** for the baseline or **Official UPA only** on the T4. Both UPA score grids end at the bottleneck with a six-class head and have no decoder or trainable upsampling layers. At `192×256` input, **Half resolution** produces `96×128` scores by skipping the second pool and using dilated bottleneck convolutions. **Quarter resolution** produces `48×64` scores. Cross-entropy uses labels sampled on the chosen grid. For full-resolution evaluation, official UPA upsamples those scores using the original RGB frame.

With **Official UPA only**, check `upa_skip_connections` to pass earlier encoder features to the class head. The first skip packs `4×4` tiles into separate channels at quarter resolution, or `2×2` tiles at half resolution. The second skip packs `2×2` tiles or keeps its existing half-resolution grid. Each tile preserves the positions of its contents within the channel layout. The `1×1` projections learn which of those details to keep, and the head receives them alongside the bottleneck features. Official UPA is the only step that enlarges these predictions. Uncheck the setting to run the UPA baseline. Train a fresh checkpoint for each setting.

Use `base_channels` to control width and `bottleneck_blocks` to control depth. At width `32`, the encoder and bottleneck use 32, 64, and 128 channels. Each residual block applies two `3×3` convolutions at the bottleneck and adds their output back to the input features. The extra blocks keep the score grid and output class count unchanged. The trace prints the parameter count, and each checkpoint stores both settings.

| Model path | Width 16, 0 blocks | Width 32, 3 blocks |
| --- | ---: | ---: |
| Standard U-Net | 117,446 | 1,353,606 |
| Official UPA only | 72,694 | 1,174,502 |

The official UPA row counts the segmentation model’s trainable parameters with encoder skips turned off. The upstream UPA kernels are optimized separately for each image at evaluation time.

## Run the notebook on Colab

1. Open [step3_unet_colab.ipynb](step3_unet_colab.ipynb) using **File → Upload notebook**. Under **Runtime → Change runtime type**, choose **T4 GPU** or **TPU**. Choose the same accelerator in Cell 1. T4 uses Colab’s installed CUDA PyTorch. TPU installs matching PyTorch/XLA packages. [Colab runtime availability](https://research.google.com/colaboratory/faq.html) · [PyTorch/XLA 2.9 installation](https://pypi.org/project/torch-xla/2.9.0/)
2. For the upload cell, select `artifacts/camvid-step3-source.zip`. Rebuild it from the repo root when you change the support files. Architecture edits happen in the model cell.

   ```powershell
   New-Item -ItemType Directory -Force artifacts | Out-Null
   Compress-Archive -LiteralPath neighborhood_vision\camvid.py, neighborhood_vision\overlay.py, neighborhood_vision\unet.py, neighborhood_vision\train_unet.py, neighborhood_vision\compare_upsampling.py, neighborhood_vision\border_losses.py -DestinationPath artifacts\camvid-step3-source.zip -Force
   ```

3. Run **Define the U-Net** and **Verify the accelerator**. The device check reports the assigned hardware, such as `Verified cuda on Tesla T4`. Then run **Prepare CamVid**, **Trace the U-Net**, and **Debug on four images**. The debug cell repeats one fixed batch for 100 updates and shows same-batch IoU and masks before and after training. It uses separate weights. In UPA mode, the debug images show the model's native score grid.
4. Run **Train and save**. Use `epochs = 1` for the first end-to-end check or the default `12` for an initial experiment. Keep `batch_size = 8` as the same starting point for T4 GPU and TPU. Every batch produces logits, measures pixel cross-entropy, computes gradients, and updates the weights with AdamW. The training loop normalizes loss by the number of labeled pixels, and label `255` is ignored. Training uses complete shuffled batches. Validation and test pad the last batch with ignored examples to keep the shape fixed and count every real frame.
5. Watch the training loss and validation mean IoU plots update after each epoch. Pick model settings using validation. Run **Evaluate** after those settings are settled. It reports held-out IoU, pixel errors, and a majority-class comparison. In `test.pixel_errors`, the `by_true_class` section counts how many labeled pixels of each actual class were predicted correctly or incorrectly. Ignored pixels are excluded. The notebook saves the best checkpoint by **validation target mIoU** and can download the metrics JSON alongside it.

## Try Upsample Anything on a T4 GPU

After **Train and save**, enable `run_upsample_anything` in **Preview official Upsample Anything** and start with `validation_frames = 3`. For **Official UPA only**, the preview compares the upsampled prediction with ground truth. For **Standard U-Net**, it compares bilinear and UPA using half-resolution predictions, with the normal full-resolution model as a reference. Both show masks and report wrong pixels and mean IoU. [Upsample Anything paper](https://arxiv.org/abs/2511.16301)

The pinned upstream `UPA` function runs a CUDA optimization loop for each image. For the UPA-only checkpoint, **Evaluate** uses it as the sole upsampler over the held-out test split. The Windows preview has a CPU snapshot mode for those checkpoints. [Pinned upstream implementation](https://github.com/seominseok0429/Upsample-Anything_Pytorch/blob/39251463a8bb352785c063c3c3f941f1dcdf4c51/src/upsample_anything.py)

## Compare improvements one at a time

| Run | UPA score grid | Training loss | What it tests |
| --- | --- | --- | --- |
| A | Quarter resolution | Cross-entropy | Original UPA-only configuration |
| B | Half resolution | Cross-entropy | Whether a denser score grid preserves small objects |
| C | Half resolution | Class-balanced cross-entropy | Whether weighting rare classes reduces their errors |

Keep the seed, learning rate, batch size, and epoch count fixed. For each run, use **Preview official Upsample Anything** with the same validation frame count. Use three frames for a smoke check, then increase the count for comparisons. Compare full-resolution validation mean IoU, sign IoU, and wrong-pixel counts. Compare epoch times too, since the half-resolution path computes four times as many bottleneck positions. Run the held-out test after choosing your settings.

To test capacity on its own, keep your chosen score grid and loss fixed. Run width `16` with `0` blocks, then width `32` with `0` blocks, then width `32` with `3` blocks. This separates the effect of adding channels from the effect of adding layers.

To test the skip connections, keep the model width, loss, and score grid fixed. Compare `upa_skip_connections = False` and `True` on the same full-resolution UPA validation frames. Look at small signs and object outlines alongside mean IoU.

The balanced loss uses the training split’s class coverage and caps weights at 4×. Inspect signs for both missed detections and false positives. If signs remain the weakest class, inspect their masks and image resolution before changing model depth. If you try another kernel size, keep the score grid and loss fixed and check the shapes before training.

## Compare weighted cross-entropy with soft Dice on the T4

1. Start a T4 runtime and select **T4 GPU** in the notebook setup. Use the same model path, width, bottleneck blocks, score grid, batch size, learning rate, seed, and epoch count for both runs.
2. In **Train and save**, run **Class-balanced cross-entropy** as the baseline. Then run **Class-balanced cross-entropy + soft Dice** with `dice_weight = 0.3`. Each run starts from random weights with the same seed. If your current loss is plain **Cross-entropy**, you can run that as a third reference. The two weighted runs isolate the effect of Dice.
3. After each run, evaluate the same validation frames. For **Official UPA only**, use **Preview official Upsample Anything** with the same `validation_frames` count, and save that run’s export ZIP before starting the next. Compare full-resolution validation mean IoU, sign IoU, and the wrong-pixel counts in `upsample-anything-metrics.json`. For **Standard U-Net**, compare the validation IoU in the run history. Use the held-out test after you choose a loss.

The combined objective is `weighted cross-entropy + dice_weight × soft Dice loss`. Dice computes soft overlap using probabilities and averages over the five target classes present in the batch. Both loss terms exclude ignored pixels. During UPA-only training both terms use the encoder’s score grid. Training-loss values across the two objectives have different meanings, so use validation metrics and masks to choose between runs.

## Make masks less speckled

In **Train and save**, compare `smoothness_weight = 0.0` with `0.1` while keeping your current loss, score grid, and other settings fixed. The added term measures the difference between the class probabilities of each horizontal and vertical pixel pair that shares a ground-truth label. It skips ignored pixels and pairs across labeled class boundaries. During UPA-only training, it works on the encoder’s score grid, before official UPA.

Compare the masks on the same validation frames and check sign IoU so smoother large regions do not hide lost small objects. If the larger weight erases detail, try `0.05`. The term encourages local consistency and allows multiple separate regions of the same class.

## Train for better borders

Keep **Class-balanced cross-entropy + soft Dice** selected. Set `border_loss_type` to **Boundary** and try `border_weight = 0.1`. This adds a signed-distance loss that uses the labeled class contours. **Hausdorff surrogate** adds squared distance weighting from both the labeled and predicted contours. It emphasizes far-away mistakes, such as stray islands, and takes extra time to build the predicted distance maps. Both variants use normalized, approximate distances and exclude ignored pixels. Cross-entropy and Dice continue to supervise class regions. [Boundary loss paper](https://proceedings.mlr.press/v102/kervadec19a.html) · [Hausdorff loss paper](https://arxiv.org/abs/1904.10030)

Compare **Off** with **Boundary** first. Keep `dice_weight`, `smoothness_weight`, score grid, and training settings fixed. Preview the same validation frames and look at the outlines and the red error areas around them. Track sign IoU and target mean IoU so cleaner large-object borders do not hide worse small-object masks. Try **Hausdorff surrogate** separately if distant false positives remain. Both options work at the score resolution during training, before official UPA.

## Inspect five test masks

After **Evaluate**, run **Show five example masks**. Each row shows the original frame, ground-truth mask, predicted mask, and incorrect pixels in red. The sign counts above the two masks make it easy to see whether the model predicted any sign pixels. The default selects frames that have labeled signs. Turn off `prefer_frames_with_signs` to see a mixed sample. The gallery uses the same checkpoint and upsampling path as evaluation, and it saves `test-mask-examples.png` in the run’s export ZIP.

## Predict at the original image size with UPA

On a T4, run the setup cells through **Verify the accelerator**, then open **Predict at the original image size**. Check `predict_original_image`. Upload your exported model ZIP and one image together. If you already trained in this session, check `use_current_checkpoint` and upload just the image. This works with an existing UPA-only checkpoint and does not require CamVid setup or another training run.

For a `960×720` input and quarter-resolution scores, the encoder predicts a `64×48` grid. Official UPA uses the `960×720` RGB guide to restore the pixel grid. Other aspect ratios and sizes get temporary padding so the guide remains an integer multiple of the score grid. The result is cropped back to the input dimensions. Large images use overlapping tiles. The notebook saves a class-ID PNG and a color overlay, both at the original width and height.

The post-training validation and test metrics above use the `256×192` CamVid preprocessing grid, so the existing scores remain comparable across runs.

## Load the weights on your PC

Download and extract `camvid-unet-export.zip` into a folder under `artifacts/`. Keep its `unet_model.py` beside `camvid-unet.pt`. The preview verifies that the source matches the checkpoint, builds the model, loads the `state_dict`, and runs it on the CPU. [PyTorch saving and loading guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

If PyTorch is missing locally, install it once in your project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Open the model preview:

```powershell
.\.venv\Scripts\python.exe -m neighborhood_vision.preview --checkpoint artifacts\camvid-unet-export\camvid-unet.pt
```

Choose **Built-in laptop camera**, **External webcam**, **Image file**, or **Video file**, then select **Start**. The right panel colors the regions predicted as tree, car, building, road, or sign. Use **Show masks for** to switch between all classes and a single class. The `--class-name` flag sets the initial selection.

With an **Official UPA only** checkpoint, the app automatically predicts one frame at a time. The right panel shows the most recent completed overlay at the captured frame’s original resolution, and the left panel continues showing the live input. Turn off **Auto-predict** to choose when to capture a frame with **Predict frame**.

The local UPA mode uses the pinned official kernel with a six-step CPU fit on a smaller RGB guide and a radius of three score-grid cells. It applies the fitted kernel in overlapping tiles at the input's original size. It can give different masks than the Colab T4 configuration. The first run downloads the pinned source into `artifacts/upa-runtime/` if it is missing. [Pinned upstream implementation](https://github.com/seominseok0429/Upsample-Anything_Pytorch/blob/39251463a8bb352785c063c3c3f941f1dcdf4c51/src/upsample_anything.py)

To try the integration before Colab finishes, use `--checkpoint artifacts\camvid-unet-cpu-smoke.pt --class-name road`. This one-epoch CPU checkpoint reached **27.1% validation target mIoU**. Use the Colab checkpoint for your trained-model evaluation.

The preview turns each pixel’s six logits into a class with `argmax`, selects the requested class, removes the model padding, restores the camera resolution, and blends the mask into the frame. The class is selected at launch for this step. Typed requests and confidence handling come in Step 4.
