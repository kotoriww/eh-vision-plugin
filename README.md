# EH Footwear Vision Plugin

**English** · [简体中文](./README.zh-CN.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)

A local footwear detection, classification, and annotation workbench with a metadata plugin for [LANraragi](https://github.com/Difegue/LANraragi). A single FastAPI service on port 8000 provides the annotation workbench, sample management, incremental fine-tuning, full retraining, and model hot-swapping.

## Architecture

1. **Detector (Det)** uses YOLO11-L to locate footwear in images at an input size of 1280.
2. **Gate** uses ResNet-50 to filter false detections and images without footwear while maintaining recall.
3. **Attribute classifier (Attr)** uses ConvNeXt-Base with separate heads for heel height (low, medium, high, ultra-high, and clogs), transparency (an internal feature for reducing false positives), shoe style (single strap, fully enclosed, and partially enclosed), and peep toe (yes, no, or skip).

The repository ships with the following configuration in `models/active_models.json`. Publishing a model in the training console updates the active configuration on that machine.

```json
{
  "det": "shoe_det_v7.pt",
  "gate": "ns_cnn_v17.pt",
  "attr": "attr_cnn_v15.pt"
}
```

## Quick start

The Windows launch scripts use the project's `.venv\Scripts\pythonw.exe`. After cloning the repository, use Git LFS to download the bundled model weights and make sure the virtual environment has the runtime dependencies installed, including PyTorch, Ultralytics, FastAPI, and Pillow.

- Run `启动Web端.bat` to start the Web service and open the browser. The default URL is `http://127.0.0.1:8000`.
- Run `关闭Web端.bat` to stop the Web service.
- Run `.\service_ctl.ps1 -Action status -Service web` in PowerShell to check the service status. Use `start` or `stop` in place of `status` to control the service. Add `-OpenBrowser` when starting to open the browser.

Windows Task Scheduler runs the Web service without a window in the current user's session. After an unexpected exit, it retries in about five seconds. Startup errors go to `.run/web.err.log`, and process exit codes go to `.run/web-process.log`. The stop script also stops the watchdog task.

## Features

### Annotation workbench (`/`)

- Scan local folders or upload images and ZIP, RAR, or 7z archives. Archives are extracted automatically. A batch can process up to 20,000 images. For large batches, scan a folder directly or upload an archive.
- Browse nested folders with breadcrumbs or switch to a flat view. Each folder has independent pagination with presets of 20, 30, 40, 50, and 60 images per page. Custom values from 1 to 500 are saved in the browser's `localStorage`.
- Filter by confidence or annotation status, including untouched, low, medium, or high confidence, skipped because no shoes were found, needs manual review, and all images. A second row filters by file name or path, heel height, transparency, shoe style, clogs, peep toe, manual labels or boxes, and box counts. Attribute filters use the values that would be saved, starting with model predictions and incorporating manual edits.
- Folder searches include nested levels. Changing a filter runs a search immediately. Editing boxes or labels keeps the current results visible. Select **Search** or press **Enter** to run the same search again.
- Add, edit, or remove boxes, split an image into single-person images and undo the split, edit attributes in bulk, and copy images to positive or negative sample folders. Copy operations can be undone. Drafts are saved automatically, and previous scans can be reopened from history.
- A stop request takes effect at the next safe stopping point. Results already processed remain available. **Resume scan** continues the current batch. Reopen a saved batch from scan history.

### Sample management (`/samples`)

- Manage positive and negative samples separately, with nested and flat browsing views.
- Set folder and image page sizes independently using presets of 20, 30, 40, 50, and 60 or a custom value. The browser remembers both settings.
- Filter by attributes, edit labels and boxes on cards, preview full-size images in a lightbox, edit samples in bulk, and move samples between positive and negative sets. Removing a manifest entry can also delete its file if selected.
- The same box-count filters are available in both workbenches, including **Contains positive boxes**, **Contains negative boxes**, and specific counts. Edits keep the current results visible. Select **Search** or press **Enter** to run the search again.

### Incremental fine-tuning and full retraining

- The training dialog offers incremental fine-tuning and full retraining for each model. **Train all** runs the detector, gate, and attribute models in that order. The browser remembers each action's epoch count (1–500).
- Both detector actions support a configurable mosaic annealing percentage of 0–50%, with a default of 15%. The console passes the rounded number of epochs to `--close-mosaic`. A value of 0 disables annealing.
- On GPUs with native BF16 support, all three models use BF16 for training and per-epoch validation. The detector uses FP32 for its separate release evaluation and sets AdamW's `warmup_bias_lr` to 0.0 for training. A training loss of NaN or infinity stops the job and records a structured `*_NONFINITE` error in its log.
- The console shows live training logs, sample counts, per-epoch metrics, and progress. A candidate model that passes validation can be hot-swapped from the console. The service backs up the active configuration before publishing and restores it if the new model fails to load.
- The console can display the fixed validation sets and preview the effects of filling gaps or rebuilding them before applying the changes.
- The Web workbench uses SQLite (`webapp/eh_state.db`) for training samples, validation split management, experiment fingerprints, and health checks. Extra sampling for detector and attribute training comes from their respective hard-example flags. Candidate weights are evaluated on the held-out validation data. Resume checks can verify older checkpoints against their original JSON fingerprints when the data matches.
- Training logs are stored in separate, timestamped `.log` files under `scan3/studio_output/logs/`.

### Confirmation dialogs and display settings

- Confirmation dialogs share a dark theme with colors for informational, retraining, warning, and destructive actions. Press **Enter** to confirm, press **Esc** or select the backdrop to dismiss, and review operation parameters in a key-value layout.
- Card zoom is shared by the annotation and sample workbenches. It can be set to up to 250% in **Settings**.

## Scan history and caches

- The service keeps the ten most recent scans. Deleting a scan manually or aging it out frees unreferenced extracted files, uploads, split images, and workbench thumbnails. Files used by another saved scan or the current workbench are retained.
- Saved annotation drafts can outlive their extracted files. Before the cache is cleared, valid older drafts are updated with image fingerprints so the service can recover annotations by image content when the archive is extracted again.
- The service checks caches and runs a SQLite WAL `PASSIVE` checkpoint at startup and every 15 minutes thereafter. On clean shutdown it attempts a `TRUNCATE` checkpoint. Unreferenced files in `uploads`, `splits`, and the workbench's `thumbs` cache are removed after three idle days. Sample thumbnails in `sample_thumbs` are also removed after three idle days and can be regenerated from the source images.
- Frontend `/static/*` asset `?v=` query parameters are stamped automatically from each file's modification time when serving HTML, preventing stale browser caches.
- `scripts/cleanup_unused_files.py` previews known test and debug folders by default. Pass `--execute` to apply the cleanup. The script operates on `.screenshots`, `webapp/work/test_pos`, and `webapp/work/test_neg` only.

## LANraragi integration (`HighHeelCN.pm` v5.0)

1. Place `HighHeelCN.pm` in the LANraragi metadata plugin directory and enable it.
2. In the EH workbench, open **Settings** (`设置`), then **PM Plugin Access** (`PM 插件访问`), and generate an access token.
3. Enter the Web service URL and access token in the LANraragi plugin settings. Use `http://127.0.0.1:8000` for a local installation or the host's LAN address, such as `http://192.168.1.100:8000`, for a Docker installation. The plugin calls `POST /api/pm/archive` with `Authorization: Bearer <token>`.

### Output tags

- **Heel height.** The highest matching category is emitted as one of `女性:识别中跟` (medium), `女性:识别高跟` (high), or `女性:识别超高跟` (ultra-high).
- **Independent tags.** `女性:识别木履` (clogs), `女性:识别鱼嘴` (peep toe), and `女性:识别一字带` (single strap) can coexist.
- **Shoe style.** `女性:识别半包鞋型` (partially enclosed) and `女性:识别全包鞋型` (fully enclosed) require a heel-height tag.
- Transparency is used internally to reduce false positives and does not produce a tag.

## Repository layout

```text
EH视觉识别插件/
├── HighHeelCN.pm            # LANraragi metadata plugin (v5.0)
├── service_ctl.ps1          # Web service control script
├── 启动Web端.bat            # Starts the Web service and opens the browser
├── 关闭Web端.bat            # Stops the Web service
├── LICENSE                  # MIT + NO CLAUDE License (MITNC-1.0)
├── README.md                # English documentation (default)
├── README.zh-CN.md           # Simplified Chinese documentation
├── models/
│   └── active_models.json   # Active detector, gate, and attribute model weights
├── webapp/
│   ├── app.py               # FastAPI service, scan scheduling, and plugin API
│   ├── studio_api.py        # Training, logs, and model hot-swapping
│   ├── samples_api.py       # Sample browsing, filtering, editing, and conversion
│   ├── compression.py       # Automatic compression of large images
│   ├── eh_state.db           # Local SQLite state, created by the Web service
│   ├── work/                 # Local caches, staging files, and recycle bin
│   └── static/              # Frontend pages and scripts
├── 正样本/                  # Positive sample images with annotations stored in SQLite
├── 负样本/                  # Negative sample images with annotations stored in SQLite
└── scan3/
    ├── classify_to_train1.py
    └── studio_output/
        └── logs/            # Current and historical training logs by timestamp
```

If you are upgrading an existing installation and `训练工作区/scan3` still exists, the service continues to use that location for training data. After training has finished and the Web service is stopped, move the runtime data, including `runs`, `studio_cache`, and `studio_output`, into the root `scan3` directory. Keep the newer scripts already in the root `scan3`. After removing the old directory and restarting the service, the SQLite records for experiments, releases, and validation sets will be associated with the new paths.

## License

Copyright © kotoriwww. This project uses the **MIT + NO CLAUDE License (MITNC-1.0)**, with SPDX identifier `LicenseRef-MITNC-1.0`. See [LICENSE](./LICENSE).

This is a source-available license and is not an OSI-approved open-source license. It applies to the original code and materials copyrighted by this project. Third-party dependencies such as PyTorch and Ultralytics YOLO remain under their own licenses.
