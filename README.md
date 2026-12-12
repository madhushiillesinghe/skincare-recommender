# 🧴 Skin Care Recommender

Find a person's **skin type** from a **face photo** (AI model) or from a **short quiz**,
then recommend **skin care products** and a **morning / night routine**.

```
 Photo ──► AI model (EfficientNet-B0) ──► dry / normal / oily ─┐
                                                               ├─► skin type ──► product ranking ──► routine + products
 Quiz  ──► rule-based scoring ──► dry / normal / oily /        │        + concerns (acne, dark spots...)
           combination + sensitive ────────────────────────────┘        + budget
```

> ⚠️ Educational project. It is **not** medical advice. People with skin disease,
> severe acne or allergies should see a dermatologist.

---

## 1. Is the data included?

**No - the datasets are not inside this zip** (they are large and owned by other people).
You download them for free from Kaggle in step 4. What **is** included:

| Part | Included? | Notes |
|---|---|---|
| All code (training, prediction, recommender, web app) | ✅ | Tested end to end |
| Skin quiz | ✅ | Works with no data and no training |
| Small sample product list (`data/sample_products.csv`) | ✅ | 26 made-up demo products so the app runs on day one |
| Skin photo dataset | ❌ download | Kaggle - *Oily, Dry and Normal Skin Types Dataset* (~126 MB, 3 classes) |
| Real product dataset | ❌ download | Kaggle - *Cosmetics Datasets* by kingabzpro (`cosmetics.csv`, 1,472 Sephora products) |
| Trained model | ❌ you train it | Step 6 creates `models/skin_type_model.pt` |

### The datasets

1. **Skin images** - "Oily, Dry and Normal Skin Types Dataset"
   <https://www.kaggle.com/datasets/shakyadissanayake/oily-dry-and-normal-skin-types-dataset>
   Face photos in three folders: `dry`, `normal`, `oily`, already split into `train / valid / test`.
   If the link does not open, search Kaggle for **"Oily, Dry and Normal Skin Types Dataset"**.

2. **Products** - "Cosmetics Datasets"
   <https://www.kaggle.com/datasets/kingabzpro/cosmetics-datasets>
   One file, `cosmetics.csv`, with columns:
   `Label, Brand, Name, Price, Rank, Ingredients, Combination, Dry, Normal, Oily, Sensitive`
   (Label = Moisturizer, Cleanser, Treatment, Face Mask, Eye cream, Sun protect;
   the last five columns are 1 if the product suits that skin type).

**Optional extra images:** Roboflow Universe has free skin-type sets, some with a 4th
`combination` class (search "skin types" on universe.roboflow.com, export as
*Folder Structure / classification*). To train with 4 classes, set
`IMAGE_CLASSES = ["combination", "dry", "normal", "oily"]` in `config.py`.

---

## 2. What you need

* **Python 3.10, 3.11 or 3.12** - <https://www.python.org/downloads/>
  (Windows: tick **"Add Python to PATH"** during install)
* About **3 GB** free disk space (PyTorch + data)
* A **Kaggle account** (free) for the datasets
* A GPU is **optional**. On a normal laptop CPU, training takes much longer;
  if it is too slow, use Google Colab (section 9).

---

## 3. Install

Open a terminal (Windows: *Command Prompt* or *PowerShell*) in the project folder.

**Windows**
```bat
cd skincare-recommender
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**
```bash
cd skincare-recommender
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

You will see `(.venv)` at the start of the line. Activate it again every time you open a new terminal.

*Have an NVIDIA GPU?* Install the GPU build of PyTorch first, using the command from
<https://pytorch.org/get-started/locally/>, then run `pip install -r requirements.txt`.

---

## 4. Download the datasets

### Option A - automatic (Kaggle API)

1. kaggle.com → click your picture → **Settings** → **API** → **Create New Token**. A file `kaggle.json` downloads.
2. Put it here:
   * Windows: `C:\Users\<your name>\.kaggle\kaggle.json`
   * macOS / Linux: `~/.kaggle/kaggle.json` then run `chmod 600 ~/.kaggle/kaggle.json`
3. Run:
   ```bash
   python scripts/download_data.py
   ```

### Option B - by hand

1. Open both Kaggle links above and click **Download**.
2. Unzip the image dataset into `data/skin_images/`.
   If there is another zip inside (`Oily-Dry-Skin-Types.zip`), unzip that too.
   Any folder depth is fine - the code finds the `train/valid/test` and `dry/normal/oily` folders.
3. Put `cosmetics.csv` directly in `data/`.

Final layout:
```
data/
├── cosmetics.csv
├── sample_products.csv
└── skin_images/
    └── Oily-Dry-Skin-Types/
        ├── train/ dry/ normal/ oily/
        ├── valid/ dry/ normal/ oily/
        └── test/  dry/ normal/ oily/
```
(Only `dry/ normal/ oily/` folders with no split? Also fine - the code splits them 70/15/15.)

---

## 5. Check the setup

```bash
python scripts/check_setup.py
```
Every line should say `[OK]`, except *Trained model* (you make it next).

---

## 6. Train the model

```bash
python -m src.train
```

What happens:
1. **Phase 1** - the ImageNet-pretrained EfficientNet-B0 is frozen; only the new last layer learns (fast).
2. **Phase 2** - the whole network is fine-tuned with a small learning rate.
3. The best epoch (highest validation accuracy) is saved to `models/skin_type_model.pt`.
4. At the end it prints **test accuracy**, a per-class report and a **confusion matrix**,
   and saves `models/training_curves.png` and `models/training_history.json`.

Useful options:
```bash
python -m src.train --epochs 25          # train longer
python -m src.train --batch-size 16      # use if you get "out of memory"
python -m src.train --workers 0          # use on Windows if you get DataLoader errors
python -m src.train --data D:/my_images  # dataset somewhere else
```

The first run downloads the pretrained weights (~21 MB), so you need internet.

Test one photo from the terminal:
```bash
python -m src.predict path/to/face.jpg
```

**About accuracy:** this is a small dataset, and photos differ in light and camera, so
results vary. Read the test report - if `normal` is often confused with `dry` or `oily`,
that is common: these types look alike in photos. Ways to improve are in section 10.

---

## 7. Run the web app

```bash
streamlit run app.py
```
Your browser opens at <http://localhost:8501>.

* **📷 Upload a photo** - predicted skin type, confidence and a probability chart.
* **📝 Answer questions** - 5 quick questions + 1 sensitivity question (works without the model).
* **Sidebar** - choose concerns (acne, dark spots, ageing, redness...), budget, products per step.
* **Recommendations** - morning and night routine, then the top products for each step
  (cleanser, serum, moisturizer, sunscreen, eye cream, mask), each with *why it matches*
  and *what may not suit you*.
* **🔍 Find similar products** - products with similar ingredients (often cheaper ones).

If both the photo and the quiz are used: the quiz wins when it says *combination*
(the photo model can't see that class) or when the photo confidence is under 60%.
You can always change the skin type in the dropdown.

---

## 8. Project structure

```
skincare-recommender/
├── app.py                  Streamlit web app
├── config.py               paths and settings (edit here)
├── requirements.txt
├── data/
│   └── sample_products.csv demo catalogue (replace with cosmetics.csv)
├── models/                 trained model is saved here
├── scripts/
│   ├── download_data.py    downloads both Kaggle datasets
│   └── check_setup.py      checks install + data
└── src/
    ├── dataset_utils.py    finds images, makes train/val/test splits
    ├── model.py            EfficientNet-B0 + image transforms
    ├── train.py            2-phase training, test report, curves
    ├── predict.py          face crop + prediction (photo → skin type)
    ├── questionnaire.py    quiz questions + scoring
    └── recommender.py      product scoring, routine, similar products
```

### How products are ranked (`src/recommender.py`)
1. Keep products tagged for the user's skin type (and *Sensitive* if ticked) and within budget.
2. Score each one:
   * **+** helpful ingredients for each chosen concern (e.g. acne → salicylic acid, niacinamide, zinc)
   * **+** ingredients that suit the skin type (e.g. dry → ceramides, hyaluronic acid, squalane)
   * **−** ingredients that may not suit it (e.g. sensitive → fragrance, alcohol denat, essential oils)
   * **+** the product's rating (`Rank`, 0-5)
3. Return the top products for each routine step.

All ingredient rules are plain Python lists at the top of the file, so they are easy to edit.

---

## 9. No GPU? Train on Google Colab (free)

1. Go to <https://colab.research.google.com> → **New notebook** → *Runtime → Change runtime type → T4 GPU*.
2. Upload the project zip (folder icon on the left), then run in cells:
   ```python
   !unzip -q skincare-recommender.zip
   %cd skincare-recommender
   !pip install -q -r requirements.txt
   ```
3. Upload your `kaggle.json`, then:
   ```python
   !mkdir -p ~/.kaggle && cp /content/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   !python scripts/download_data.py
   !python -m src.train --epochs 25
   ```
4. Download `models/skin_type_model.pt` and put it in `models/` on your computer. Then run the app locally.

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | Reinstall Python and tick *Add Python to PATH*, or use `py` instead of `python` |
| `Image dataset folder not found` | Check the folder layout in step 4, then run `python scripts/check_setup.py` |
| `Could not find class folders` | Folder names must be `dry`, `normal`, `oily` (any capital letters are fine) |
| `CUDA out of memory` / laptop freezes | `--batch-size 16` or `8` |
| DataLoader / "spawn" error on Windows | add `--workers 0` |
| Kaggle `401 Unauthorized` | `kaggle.json` is missing or in the wrong folder (step 4) |
| Kaggle `404` for the image dataset | The dataset name changed: find it on Kaggle, copy the `owner/name` part of the URL, run `python scripts/download_data.py --images owner/name` |
| App says "image model not trained" | Run `python -m src.train`, then restart the app |
| "No face was found" | Use a clear front photo; the whole photo is used anyway |

## 11. Ideas to make it better

* **More data:** merge the Roboflow sets with the Kaggle set (same folder names), and add
  photos of many **skin tones**, ages and lighting - a model trained on a narrow set of faces
  can be wrong for everyone else.
* **Combination class:** use a 4-class dataset (section 1).
* **Bigger model:** in `src/model.py` swap `efficientnet_b0` for `efficientnet_b2` or `convnext_tiny`.
* **Local products:** add your own rows to `cosmetics.csv` (same columns) with products sold
  in your country and local prices.
* **Deploy:** push to GitHub and deploy free on Streamlit Community Cloud
  (upload the trained `.pt` file, or host it and download on start).

## Licences
The datasets belong to their Kaggle authors - check each dataset page for its licence before
using them in a commercial product. Product names and data in `cosmetics.csv` come from Sephora
listings collected by the dataset author.
