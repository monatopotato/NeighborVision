# Voice-controlled neighborhood segmentation

Build a local app that shows a live camera feed beside a copy with a pixel mask for the class you ask for. Hold a key and say “Where is the tree?” The app displays the transcript, resolves it to `tree`, and highlights tree pixels in the output view. If the model finds no confident match, the app clears the overlay and displays “No confident match.”

The existing project uses a NumPy MLP to classify a word from character counts. This project extends the same training workflow to two prediction problems: classifying every pixel in an image and transcribing a sequence of speech. Start the new code in its own directory within this repo so the original project remains runnable.

## Build target

- Implement a small U-Net–style segmentation network and a small speech recognition network in PyTorch. Initialize both randomly and write their training, evaluation, and inference code. Use PyTorch for tensor operations, autograd, and optimizers. Use OpenCV for video input and overlays. This is the working definition of **trained from scratch** for the project.
- Start with five queryable classes: `tree`, `car`, `building`, `road`, and `sign`. Add an `other` output for valid pixels outside those classes. Keep unlabeled or ambiguous pixels as a separate ignore ID in the dataset. The first interface uses a typed query, then adds push-to-talk while the camera continues streaming.
- Support a small set of spoken patterns such as “show me the cars,” “where is the tree,” and “highlight the road.” Display the decoded words. Use a deterministic lookup for aliases and plurals. Map “house” to `building` in CamVid and show the resolved class in the UI. A house-specific mask calls for a dataset with a `house` class. `Road` covers the drivable surface. A highway-specific query would need separate labels.
- The mask highlights all visible regions of the requested class. Selecting one specific car among several would require an instance-level extension.

```mermaid
flowchart LR
    A[Camera or video] --> B[Segmentation model]
    A --> C[Raw preview]
    D[Push-to-talk microphone] --> E[Speech model]
    E --> F[Transcript and class lookup]
    F --> G[Class mask overlay]
    B --> G
    G --> H[Annotated preview]
```

## Dataset shortlist

| Dataset | Verified fit | How to use it |
| --- | --- | --- |
| **CamVid** | 701 annotated street frames and 32 semantic labels. `Tree` is distinct from miscellaneous vegetation. Includes car, building, drivable road, and sign/symbol. Few driving sequences limit scene variety. | **Start here.** Use the original RGB masks to control which labels merge. The provider page lists the image and mask archives. [CamVid provider and label list](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) |
| **ADE20K Scene Parsing** | The benchmark label list has separate `house` and `building` classes, plus `tree`, `road`, `car`, and `signboard`. The images cover indoor and outdoor scenes. | Use if identifying houses separately matters. Filter the training split to outdoor scenes and sample for class coverage. Include outdoor frames where target classes are absent. Start with a manageable subset and keep the matching validation scenes held out. [Benchmark devkit](https://github.com/CSAILVision/sceneparsing) · [Official class list](https://raw.githubusercontent.com/CSAILVision/sceneparsing/master/objectInfo150.csv) · [Terms](https://ade20k.csail.mit.edu/terms/) |
| **Cityscapes** | 5,000 fine annotations across 50 cities. Includes road, sidewalk, building, traffic sign, car, and a broader `vegetation` class. | A larger urban-street benchmark. Use the fine masks and left-camera RGB images. Keep the user-facing class as `vegetation` unless you add separate tree labels. The download requires an account. [Dataset and labels](https://www.cityscapes-dataset.com/dataset-overview/) · [Download](https://www.cityscapes-dataset.com/downloads/) · [Terms](https://www.cityscapes-dataset.com/license/) |
| **BDD100K** | A dedicated 10,000-image segmentation package with diverse driving conditions. The semantic taxonomy includes road, building, car, sign, and vegetation. | Use later to test generalization across lighting and weather. Download the segmentation package and its semantic labels. Start with a subset of the training split. [Official download instructions](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) · [Paper and label table](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.pdf) · [Data terms](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) |

**CamVid setup.** Use the original image and RGB mask directories, `701_StillsRaw_full` and `LabeledApproved_full`. The [Step 2 walkthrough](neighborhood_vision/STEP_2.md) includes a pinned mirror for Colab because some original download links are unreliable. Keep the dataset files outside Git. [CamVid provider](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/)

## Implementation checklist

### 1. Open the video and render a known mask

- [x] Implement a source picker for saved clips, system cameras, and direct phone streams. Verify saved-video playback in the desktop interface and capture from a local HTTP MJPEG test stream.
- [x] Verify a synthetic mask on landscape, portrait, and 4:3 frames. Preserve aspect ratio, remove model padding before resizing the mask, and blend color only where the mask is active.
- [x] Add webcam defaults, switchable video output views, and audio device controls. Verify the views with a saved clip and test audio routing with simulated devices.
- [ ] Verify the live laptop camera and record and play a short clip on the selected physical audio devices. See the [preview setup and verification steps](neighborhood_vision/README.md).
- **Done when** you can reproduce the two-panel display without a trained model. Be able to explain how a model-sized mask gets back to display coordinates.

### 2. Make the segmentation dataset inspectable

- [x] Implement frame pairing, color conversion, matching image/mask geometry, recording-level splits, a coverage report, and a Colab notebook that runs the local source.
- [ ] Run the [CamVid data pipeline and Colab walkthrough](neighborhood_vision/STEP_2.md). Review the train, validation, and test manifests by recording and check the class coverage report for rare labels.
- [ ] Compare the raw image, class mask, and overlay in the contact sheet. Explain why nearest-neighbor resizing preserves IDs and how `other` differs from an ignored pixel.
- [ ] Run one training update on the notebook’s 1×1 pixel classifier. Explain what each of the six score channels represents and what a 1×1 kernel can learn from RGB values.
- **Done when** the pairs, IDs, splits, and overlay are easy to verify. Be able to explain how a random frame split could inflate the scores.

### 3. Train and evaluate the vision model

- [x] Implement the U-Net, CamVid training and evaluation, and the checkpoint preview path. See the [Step 3 walkthrough](neighborhood_vision/STEP_3.md) and [Colab notebook](neighborhood_vision/step3_unet_colab.ipynb).
- [x] Verify the training loop on four CamVid frames and reload a saved checkpoint through the desktop preview. Run one full CPU epoch to produce a local integration checkpoint.
- [ ] Write a small encoder-decoder with skip connections. For a batch of RGB frames, produce logits shaped `[batch, classes, height, width]`. Train first with pixel cross-entropy and configure the ignore ID. Verify the training loop by overfitting 4–8 frames and inspecting their predictions. [U-Net paper](https://arxiv.org/abs/1505.04597)
- [ ] Start at **256×192 pixels (width × height)** for CamVid’s 4:3 frames, with a base channel count of 16 and a batch size of 4–8 if memory allows. Time one full epoch on the available machine, including data loading, then use that measurement to choose an epoch budget. A CPU smoke test can use fewer frames. These are starting settings, and training time has yet to be measured.
- [ ] Measure per-class intersection over union (IoU) and mean IoU across the five target classes. Record `other` and label coverage separately. Compare with a majority-class baseline and inspect predicted masks beside ground truth. If small signs disappear, compare with a higher-resolution run such as 384×288 before adding model depth. Pick the checkpoint and any class weights using validation data. Report the held-out test once the settings are fixed.
- **Done when** the training run is reproducible from a saved config and the best checkpoint can segment a held-out clip. Be able to explain logits, loss, skip connections, and why overall pixel accuracy can hide poor results on signs.

### 4. Connect typed requests to live masks

- [ ] Normalize supported words and aliases into a class ID. Apply per-pixel class selection and a confidence threshold tuned on validation examples. Display the resolved class and clear the mask on a new unsupported request or when there is no confident match.
- [ ] Run inference separately from capture. Keep a bounded latest-frame buffer and attach frame IDs so each overlay is rendered on its matching frame. Measure camera display FPS, mask update FPS, and capture-to-overlay latency separately.
- **Done when** typing `tree` or `car` changes the highlighted regions on a saved clip and on a live camera pointed outdoors. Verify the present, absent, and unsupported cases. Be able to explain how the frame buffer limits lag.

### 5. Train speech recognition from random weights

- [ ] Use push-to-talk clips recorded as 16 kHz mono. Start with a few fixed sentence patterns and the five class words. Collect transcripts from several consenting speakers and keep entire speakers in one split. Include unseen speakers at evaluation, plus silence, background noise, and unrelated speech to test rejection. Keep raw recordings out of Git unless participants agree to publication.
- [ ] A small log-mel CNN predicting a command label can verify the mic and audio pipeline early. The speech-to-text milestone uses log-mel features, a compact CNN plus bidirectional GRU, and character-level connectionist temporal classification (CTC). Train on utterance/transcript pairs, make sure the time dimension survives downsampling, and implement greedy decoding. Collapse adjacent repeated tokens before removing blanks so the decoder can represent doubled letters. [CTC paper](https://www.cs.toronto.edu/~graves/icml_2006.pdf)
- [ ] Measure word error rate on held-out speech, class-selection accuracy, and false accepts on silence and unrelated speech. Show the decoded transcript, then apply the same query parser from step 4. Test untrained speakers and realistic background noise. Keep the vocabulary and quality claims within the evaluated scope.
- **Done when** speaking a supported sentence produces a transcript and selects the correct class without stalling video. Be able to explain the difference between classifying a command and decoding a transcript, and how CTC trains without per-character timings.
- **Speech data options.** Google Speech Commands is a benchmark for isolated-word recognition. Record the exact phrases for the first speech-to-text version. If you later expand the project to general English transcription, LibriSpeech offers a 100-hour clean training split as a larger follow-up. [Speech Commands paper](https://arxiv.org/abs/1804.03209) · [LibriSpeech downloads](https://www.openslr.org/12)

### 6. Test the integrated app and package the portfolio demo

- [ ] Record a short replayable demo and try walking footage from at least two different routes. Note where handheld framing, motion blur, lighting, or small signs change the mask quality. Label a few held-out local frames if you want quantitative neighborhood results. Keep those frames out of training and threshold tuning.
- [ ] Run the same demo script for several intended classes, a class absent from the scene, an unsupported query, and silence. Track the fraction of requests that select the intended class and produce the expected overlay behavior. Report p50 and p95 from push-to-talk release to the first correctly updated overlay alongside hardware, input resolution, and mask update FPS. Count failures separately from latency percentiles.
- [ ] Publish a README with a demo clip, run commands, data and model sources, training configs, and measured results. Record one controlled comparison, such as the accuracy and latency difference between two input resolutions. Write one interview note about a failure you debugged using data or instrumentation.
- **Done when** someone can run the demo and understand what you built, how you evaluated it, and where it fails. Fill in a résumé bullet only after measuring results.

> Built a live voice-controlled segmentation app in Python and PyTorch. Implemented and trained pixel segmentation and command speech-to-text models from random initialization, achieving [held-out mIoU] across [number of classes] and [p95 voice-to-overlay latency] on [hardware].

## Pick up with the next prompt

Check off a task when you can show its output. After each session, record the command to reproduce it, the artifact or result, one decision you can explain, and the next unchecked task.

> Work on step [number] in `PROJECT_GUIDE.md`. Start by telling me what input and output we’re building and why. Implement only this step. Show me the command to run it, the output to inspect, and one question I should be able to answer in an interview. Update the checklist only for work we verified.
