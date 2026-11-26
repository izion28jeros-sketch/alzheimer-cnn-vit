# CNN-ViT Alzheimer's Disease Detection System

A hybrid **Convolutional Neural Network + Vision Transformer** model, and a web application around it, that classifies a brain MRI slice into one of four stages of Alzheimer's disease: **Non-Demented, Very Mild Demented, Mild Demented and Moderate Demented**.

The CNN (a ResNet50V2 pretrained on ImageNet) extracts local features such as edges, textures and tissue boundaries. The Vision Transformer applies self-attention across the whole brain to capture changes spread over distant regions. The two feature sets are fused and classified.

**Live prototype:** see the *Website* link in this repository's About section (GitHub Pages). The prototype runs the trained model entirely in the browser.

> Research prototype for an M.Sc. Computer Science dissertation. It is not a medical device and must not be used for diagnosis.

---

## Results

Kaggle Alzheimer MRI dataset (4 classes), stratified 70:30 split: 4,479 training and **1,921 held-out test images**. Precision, recall, F1-score and specificity are macro-averaged over the four classes.

| Metric | CNN-ViT trained from scratch | **CNN-ViT with pretrained ResNet50V2** |
|---|---:|---:|
| Accuracy | 69.55% | **98.70%** |
| Precision | 75.38% | **99.16%** |
| Recall (sensitivity) | 65.82% | **98.93%** |
| F1-score | 69.57% | **99.04%** |
| Specificity | 87.52% | **99.43%** |
| AUC (one-vs-rest) | 0.8907 | **0.9998** |
| Misclassified test images | 585 | **25** |

All 25 errors of the deployed model are between neighbouring stages (mostly Non-Demented ↔ Very Mild Demented). Raw numbers: [`results/`](results/). Figures: [`results/figures/`](results/figures/).

<p align="center">
  <img src="results/figures/confusion_matrix_cnn_vit.png" width="420" alt="Confusion matrix">
  <img src="results/figures/training_curves_cnn_vit.png" width="520" alt="Training curves">
</p>

**Existing system.** The study improves on the enhanced Inception V3 network with "Multi-Attention Combination" of Cui et al. (2019). Its authors report **85.7% accuracy** on a 3-class ADNI task (AD 100%, MCI 89.5%, normal 77.0%). That is a different dataset and task, so it is not directly comparable with the table above. A faithful re-implementation, [`model/existing_system.py`](model/existing_system.py), is included so the existing system can be trained on exactly the same split.

**Limitations.** The images are 2-D slices without patient identifiers, so slices from one patient may fall in both the training and test sets. The Moderate Demented class has only 20 test images. During training of the reported model, the test images were also used for validation monitoring (`train.py` in this repository keeps a separate validation set). The model has not been validated on scans from other hospitals or scanners.

---

## What's in the repository

```
config.py                  classes, image size, split ratios, hyperparameters
data/preprocessing.py      dataset loading, duplicate removal, stratified 70:30 split, 224x224x3 preprocessing
model/cnn_vit.py           proposed CNN-ViT (ResNet50V2 or from-scratch backbone), equations 3.1-3.6
model/existing_system.py   existing system: enhanced Inception V3 of Cui et al. (2019), with its preprocessing
train.py / evaluate.py     training and test-set evaluation (confusion matrix, ROC, per-class metrics)
compare.py                 comparison table and chart between two models
notebooks/kaggle_train.ipynb   reproduces all training on Kaggle's free GPU
webapp/                    Flask web application (clinician + administrator interfaces)
docs/                      GitHub Pages prototype (in-browser inference with onnxruntime-web)
scripts/download_model.py  fetches the trained model from the GitHub release
scripts/export_onnx.py     converts the model to ONNX for the browser prototype
results/                   real evaluation results and figures
tests/                     automated tests (web app, metrics)
```

---

## Run the full web application

Requires Python 3.10–3.12.

```bash
git clone <this repository URL>
cd alzheimer-cnn-vit
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py      # downloads models/cnn_vit_alzheimer.keras (~300 MB) from the release
python webapp/app.py                  # then open http://127.0.0.1:5000
```

- **First visit:** create the administrator account.
- **Analyze scan:** enter a patient ID, upload an MRI slice (JPG/PNG) and click **Analyze scan**. Each result is saved to the patient history and has a printable report.
- **Admin dashboard:** model status, real test metrics, per-class table, confusion matrix, training curves, user accounts, scan log and CSV export.

If you cloned under a different GitHub account, pass `--repo OWNER/REPO` to `download_model.py`.

## Retrain the models

Open [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) on Kaggle, add the dataset `yasserhessein/dataset-alzheimer` and this repository as inputs, turn on the GPU and run all cells. Or locally:

```bash
python train.py --data_dir /path/to/dataset --model cnn_vit           # proposed, pretrained backbone
python train.py --data_dir /path/to/dataset --model existing          # Cui et al. (2019)
python train.py --data_dir /path/to/dataset --model cnn_vit_scratch   # proposed, from scratch
python evaluate.py --model cnn_vit
python compare.py --baseline existing
```

## Tests

```bash
pip install pytest
python -m pytest -q tests
```

## Model architecture (deployed model)

| Component | Setting |
|---|---|
| Input | 224 × 224 × 3, pixel values in [0, 1] (rescaled to [−1, 1] for ResNet50V2) |
| CNN backbone | ResNet50V2, ImageNet weights, all layers fine-tuned → 7 × 7 × 2048 feature map |
| Patch embedding | each feature-map position is one token (49 tokens), Dense projection to 128 + learned position embedding |
| Transformer encoder | 4 layers, 4 heads, MLP 256 → 128, dropout 0.1 |
| Fusion | GAP(CNN) projected to 128 **+** mean of ViT tokens |
| Classifier | LayerNorm, dropout 0.1, Dense(4, softmax) |
| Training | Adam (1e-4, halved on plateau), class-weighted cross-entropy, 25 epochs |

## References

- Cui, Z., Gao, Z., Leng, J., Zhang, T., Quan, P., & Zhao, W. (2019). Alzheimer's disease diagnosis using enhanced Inception network based on brain magnetic resonance image. *IEEE International Conference on Bioinformatics and Biomedicine (BIBM)*.
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Identity mappings in deep residual networks. *ECCV*.
- Dataset: Kaggle, *Alzheimer MRI 4 classes dataset* (`yasserhessein/dataset-alzheimer`), derived from OASIS.

## License

MIT — see [LICENSE](LICENSE).
