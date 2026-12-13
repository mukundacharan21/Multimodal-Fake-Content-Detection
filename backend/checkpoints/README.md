# Model checkpoints (not included)

Put the trained files here (or anywhere, and point the environment variables at them).

| File | Produced by | Variable |
|---|---|---|
| `best_model.pth` (or `best_model3.pth`) | `deepfake_resnet50.ipynb`, `torch.save(state_dict)` | `IMAGE_MODEL_PATH` |
| `final.weights.h5` | `video.ipynb`, `MODEL.save_weights(...)` (`/kaggle/working/models/`) | `VIDEO_MODEL_PATH` |
| `E2_bigru_13963eb22982.json` | `video.ipynb`, experiment registry (`/kaggle/working/metrics/`) | `VIDEO_RUN_CONFIG_PATH` |

The app never substitutes random or pretrained weights: if a file is missing or does not match the
architecture, the website shows the model as unavailable. Verify real checkpoints against the notebooks'
recorded outputs with `python scripts/verify_models.py --help`.
