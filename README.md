# Rice Grain Image Classification (Deep Learning Project)

**Course:** Data Science — Ain Shams University (Faculty of Computer and Information Sciences)  
**Task:** Multi-Class Image Classification across 5 rice varieties (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`).

---

## 1. Dataset (Not Included in Repo)

The `data/` folder is excluded via `.gitignore` due to its size (~219 MB archive / 75,000 images).

* **Kaggle Page:** https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset
* **Official Direct Download (Murat Koklu):** https://www.muratkoklu.com/datasets/Rice_Image_Dataset.zip

### Setup Dataset Locally
1. Download `Rice_Image_Dataset.zip` and extract it into `data/Rice_Image_Dataset/` so it contains the 5 class folders (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`).
2. Run `src/01_eda_and_split.py` to generate the stratified 15,000-image split (`data/Rice_15k/{train,val,test}`, 70% / 15% / 15%).

---

## 2. Models & Final Results (Test Set = 2,250 Images)

| Model | Parameters | Epochs | Test Loss | Test Accuracy | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **From-Scratch CNN (Baseline)** | 3,706,181 | 8 | 1.6219 | 74.09% | 68.09% |
| **From-Scratch CNN (Modified)** | 4,288,325 | 15 | 0.0755 | **98.71%** | **98.71%** |
| **MobileNetV2 (Stage 1: Frozen)** | 2,587,205 | 8 | 0.0401 | **98.80%** | **98.80%** |
| **MobileNetV2 (Stage 2: Fine-Tuned)** | 2,587,205 | 6 | **0.0172** | **99.42%** | **99.42%** |

---

## 3. Project Structure

```text
DS_Project/
├── DS_Project_Presentation.pptx   # Final presentation slides
├── PROJECT_LOG_AND_GUIDE.md       # Step-by-step documentation & oral Q&A guide
├── ToCopy.md                      # Setup guide for teammates
├── environment.yml                # Conda GPU environment specification (TF 2.10 + CUDA 11.2)
├── src/
│   ├── Rice_Classification_Project.ipynb
│   ├── 01_eda_and_split.py
│   ├── 02_train_from_scratch.py
│   ├── 03_train_pretrained.py
│   └── 04_evaluate_and_compare.py
├── models/                        # Saved .h5 trained weights
└── outputs/                       # Plots, confusion matrices, and metrics
```

---

## 4. Environment & Quick Run

See [ToCopy.md](ToCopy.md) for full Windows GPU setup (`Miniconda3` + `environment.yml`).  
Once the `ds_project` environment is ready and `data/Rice_Image_Dataset/` is extracted:

```powershell
python src/01_eda_and_split.py
python src/02_train_from_scratch.py
python src/03_train_pretrained.py
python src/04_evaluate_and_compare.py
```
