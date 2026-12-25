# Model Training Reference (Google Colab — RWF-2000)

This project reuses the already fine-tuned **VideoMAE** checkpoint saved from your Google Colab run:

- **Base Model:** `Nikeytas/videomae-crime-detector-ultra-v1`
- **Architecture:** `VideoMAEForVideoClassification` (12 transformer layers, hidden size 768, `tubelet_size = 2`, `patch_size = 16`)
- **Dataset:** RWF-2000 (400-video held-out test split: 200 violence, 200 non-violence)
- **Labels:** `0 = non_violence`, `1 = violence`
- **Input Spec:** `num_frames = 16`, `224 × 224` RGB, rescale `1/255`, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
- **Training Summary:** Ran 8 epochs (`global_step = 816`); best validation checkpoint occurred at **Epoch 1 (`checkpoint-102`)** with:
  - Accuracy: **0.76**
  - Violence Recall: **0.915**
  - Violence Precision: **0.6985**
  - Violence F1: **0.7922**
  - Eval Loss: **0.6307**

## Deployment Files Kept
Only the 4 inference/evaluation files were copied into `data/models/videomae/` (~329 MB total):
- `config.json`
- `model.safetensors`
- `preprocessor_config.json`
- `evaluation_results.png`

The intermediate optimizer/checkpoint folders (`checkpoint-102`, `checkpoint-719`, `checkpoint-816`, ~1.6 GB) are left untouched in your original backup folder and are not required at runtime.

## Future Improvements If You Retrain Later
1. Use a smaller learning rate or cosine decay with early stopping (patience = 2) to prevent overfitting after Epoch 1.
2. Add stronger video augmentations (random crop, horizontal flip, brightness jitter, temporal speed jitter) to boost **precision** above 70%.
3. Combine RWF-2000 with RLVS (Real Life Violence Situations) for better generalization across lighting/camera angles.
