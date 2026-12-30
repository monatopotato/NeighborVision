# Step 2 · Prepare and inspect CamVid

The goal is to see exactly what the segmentation model will learn from. The pipeline pairs original CamVid frames with RGB masks, converts colors to IDs, and makes fixed-size examples. It writes train, validation, and test manifests, a coverage report, and a contact sheet.

## Run in Google Colab

1. Open [step2_camvid_colab.ipynb](step2_camvid_colab.ipynb) in Google Colab using **File → Upload notebook**. A CPU runtime is enough for Step 2.
2. From the local repository root, package the modules for the notebook’s upload cell. Edit the original Python files here and rebuild the bundle when you want to run an updated version in Colab.

   ```powershell
   New-Item -ItemType Directory -Force artifacts | Out-Null
   Compress-Archive -LiteralPath neighborhood_vision\camvid.py, neighborhood_vision\overlay.py -DestinationPath artifacts\camvid-step2-source.zip -Force
   ```

3. Run the notebook cells in order. The notebook downloads a pinned mirror of the CamVid frames and masks into the Colab runtime. It also runs one training update on a 1×1 convolution so you can trace image → scores → loss → updated weights.
4. Use the last cell to download the inspection report. Unpack it into `artifacts/camvid/` locally. The CSVs use relative image and mask paths so they work with the same dataset layout on either machine. Avoid committing the original images, labels, or contact sheet.

For Step 3, the plan is to keep the model and training code in this repo, use Colab for compute, and download a CPU-loadable weights checkpoint with its class map, input size, and preprocessing settings. The laptop will load that checkpoint for webcam inference and convert OpenCV’s BGR frames to RGB like the training loader does. We’ll first get the training loop working on a small batch, then use Colab’s TPU through PyTorch/XLA if the runtime is available. [PyTorch/XLA documentation](https://docs.pytorch.org/xla/master/learn/xla-overview.html)

## Run locally with the same files

The local verification copy is in `data/camvid-master/`. To set up a fresh checkout, extract the original [`701_StillsRaw_full` and `LabeledApproved_full` archives](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) or the [pinned mirror](https://github.com/PengKiKi/camvid/tree/aed2085f002fbbd8f22a83e82897c41acaa4da61) and point the command to the two extracted directories.

```powershell
.\.venv\Scripts\python.exe -m neighborhood_vision.camvid --images data\camvid-master\701_StillsRaw_full --masks data\camvid-master\LabeledApproved_full --output artifacts\camvid
```

`coverage.csv` counts pixels **after preprocessing** and reports how many frames contain each class. It flags a target class with fewer than five frames in a split. An unknown RGB color becomes ignored, and the manifest records how many unknown pixels each original mask contained. Open `contact_sheet.png` and confirm the raw image, class mask, and overlay agree. Its mask colors are gray for `other`, green for `tree`, blue for `car`, violet for `building`, brown for `road`, yellow for `sign`, and black for ignored pixels.

The local verification run paired all 701 frames: **429 train, 101 validation, 171 test**. It found 175 unknown-color pixels in the original mask for `Seq05VD_f02610` and treated them as ignored. Signs appeared in 241 training frames but occupied just 12,856 pixels after resizing, about 0.06% of the training image area. That is a concrete class imbalance to inspect when we evaluate the first model.

## Learn the data contract

| ID | Target | Source labels |
| --- | --- | --- |
| 0 | `other` | Valid source labels outside the target classes, including miscellaneous vegetation and traffic lights |
| 1 | `tree` | `Tree` |
| 2 | `car` | `Car`, `SUVPickupTruck` |
| 3 | `building` | `Building` |
| 4 | `road` | `Road`, `LaneMkgsDriv` |
| 5 | `sign` | `SignSymbol` |
| 255 | Ignore | `Void`, unknown colors, and padding introduced by resizing |

The source palette and label definitions come from the original CamVid project. The split in this repo puts recordings `16E5` and `01TP` in train, `06R0` in validation, and `05VD` in test. Both samples of `16E5` stay in train. This is a recording-held-out split chosen for this project. [Original labels and recording information](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) · [Original RGB palette](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/data/label_colors.txt)

Trace one example through [`camvid.py`](camvid.py):

1. **Pair.** Find the same frame stem in the two directories, removing `_L` from the mask’s stem. What happens if the image or mask is missing?
2. **Encode.** Convert each mask RGB triplet to an integer class ID. Why should miscellaneous vegetation teach the model about `other` while missing annotations should have no effect on loss?
3. **Align.** Apply the same letterbox dimensions to both arrays. Inspect a flipped pair in Python by calling `read_pair(..., flip=True)`. Why would bilinear interpolation corrupt mask targets?
4. **Train one update.** Use the notebook lesson to inspect `[1, 3, 192, 256]` image input, `[1, 192, 256]` integer targets, and `[1, 6, 192, 256]` logits. Re-run with a different learning rate and explain what the optimizer can learn from one image and a 1×1 kernel.
