# Disease Detection Module — CropWise / BeejRakshak

Photo-based crop disease prediction, built to plug into `AIML/` alongside
`mandi_intelligence` and `scrapbot`.

## 1. Drop this folder into your repo

```
CropWise/
└── AIML/
    ├── main.py
    ├── mandi_intelligence/
    ├── scrapbot/
    └── disease_detection/      <- put this whole folder here
        ├── train.py
        ├── predict.py
        ├── requirements.txt
        └── models/              <- created after training
            ├── disease_model.keras
            └── class_indices.json
```

## 2. Get the dataset

Use the **PlantVillage** dataset (Kaggle: search "plantvillage dataset" or
"new-plant-diseases-dataset"). It has ~38 classes across 14 crops
(Tomato, Potato, Corn, Grape, Apple, etc.), each split into healthy vs.
specific disease folders.

```bash
pip install kaggle
kaggle datasets download -d vipoooool/new-plant-diseases-dataset
unzip new-plant-diseases-dataset.zip -d dataset
```

Make sure the result matches this structure (rename/reorganize if the zip
gives different folder names):

```
dataset/
├── train/
│   ├── Tomato___Late_blight/
│   ├── Tomato___healthy/
│   ├── Potato___Early_blight/
│   └── ...
└── val/
    ├── Tomato___Late_blight/
    ├── Tomato___healthy/
    └── ...
```

## 3. Install dependencies

```bash
cd AIML/disease_detection
python -m venv venv
source venv/bin/activate      # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

If you have a GPU, install `tensorflow[and-cuda]` instead of plain
`tensorflow` for much faster training.

## 4. Train the model

```bash
python train.py --data_dir ../../dataset --epochs 15 --fine_tune_epochs 8
```

This runs in two stages automatically:
1. Trains a new classifier head on top of frozen MobileNetV2 (fast).
2. Unfreezes the top ~30 layers and fine-tunes at a low learning rate
   (slower, but boosts accuracy).

Output:
- `models/disease_model.keras` — the trained model
- `models/class_indices.json` — index → disease label mapping (required by predict.py)

Typical results on PlantVillage with this setup: **90%+ validation accuracy**
within ~15-20 total epochs on a single GPU (Colab T4 is enough). CPU training
works too, just slower — reduce `--epochs` if just testing the pipeline.

## 5. Wire it into your existing FastAPI app

In `AIML/main.py`, alongside your existing mounts:

```python
from disease_detection.predict import router as disease_router

app.include_router(disease_router, prefix="/disease")
```

Now `/disease/health` and `/disease/predict` are live wherever your unified
AIML service runs (default `http://localhost:8000`).

## 6. Add the client-side proxy (matches your existing pattern)

In `client/vite.config.js`, next to `/mandi-api` and `/schemes-api`:

```js
'/disease-api': {
  target: 'http://localhost:8000',
  changeOrigin: true,
  rewrite: (path) => path.replace(/^\/disease-api/, '/disease'),
},
```

## 7. Test it

```bash
curl -X POST "http://localhost:8000/disease/predict" \
  -F "file=@/path/to/leaf_photo.jpg"
```

Example response:

```json
{
  "top_prediction": {
    "label": "Tomato___Late_blight",
    "confidence": 94.32,
    "crop": "Tomato",
    "condition": "Late blight"
  },
  "all_predictions": [ ... top 3 ... ],
  "advice": "Signs consistent with Late blight detected. Isolate affected plants..."
}
```

## Notes / next steps

- **Model size**: MobileNetV2-based model is ~10-15MB, safe to commit via Git
  LFS or host separately (e.g. Supabase storage) and download at deploy time
  rather than committing to the repo directly.
- **Mobile app**: the Expo app can hit the same `/disease/predict` endpoint —
  use `expo-image-picker` to grab a photo and send it as multipart form data.
- **Scaling accuracy further**: if PlantVillage's lab-background images don't
  generalize well to real field photos, augment training data with images
  from the field, or blend in the "PlantDoc" dataset (real-world field
  photos) for more robust results.
