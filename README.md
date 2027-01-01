# From Lab to Field: Plant Leaf Disease Detection on Real-World Images

Leaf disease models score up to 99% on clean lab photos. This project measures what happens when the same models see real field photos, and how much a few field examples help.

**Main result:** the best lab-trained model (ViT-S/16, strong augmentation) scores 99.4% on lab photos but 45.8% on field photos. Fine-tuning one seed with 25 field photos per class raised field accuracy from 45.3% to 64.8%, with lab accuracy at 99.1%.

![Lab vs field accuracy](figures/lab_vs_field.png)

## Results

Trained on PlantVillage (lab), tested on PlantVillage and on PlantDoc (field). Mean ± std over seeds.

| Model | Augmentation | Seeds | Lab acc (%) | Lab macro-F1 | Field acc (%) | Field macro-F1 | Field acc, all PlantDoc (%) | Gap (pts) |
|---|---|---|---|---|---|---|---|---|
| Undergrad CNN (2023 baseline) | basic | 3 | 96.7 ± 0.4 | 96.8 ± 0.5 | 9.9 ± 0.6 | 6.8 ± 0.5 | 9.0 ± 0.2 | 86.9 |
| Undergrad CNN (2023 baseline) | strong | 3 | 92.2 ± 0.8 | 91.8 ± 0.8 | 19.4 ± 2.4 | 16.1 ± 1.0 | 14.7 ± 1.4 | 72.8 |
| Small CNN (scratch) | basic | 3 | 96.5 ± 0.1 | 96.4 ± 0.1 | 13.3 ± 1.3 | 12.2 ± 0.6 | 10.5 ± 0.7 | 83.2 |
| Small CNN (scratch) | strong | 3 | 92.2 ± 0.5 | 91.8 ± 0.5 | 18.9 ± 1.2 | 17.8 ± 1.4 | 14.8 ± 0.5 | 73.3 |
| ResNet-50 | basic | 3 | 98.6 ± 0.3 | 98.6 ± 0.3 | 31.6 ± 2.1 | 28.4 ± 2.1 | 26.9 ± 1.3 | 67.0 |
| ResNet-50 | strong | 3 | 97.9 ± 0.2 | 97.8 ± 0.2 | 36.9 ± 1.1 | 32.6 ± 0.3 | 29.1 ± 0.5 | 61.1 |
| ViT-S/16 | basic | 2 | 99.5 ± 0.1 | 99.5 ± 0.0 | 39.2 ± 1.5 | 36.6 ± 0.0 | 31.7 ± 0.0 | 60.3 |
| ViT-S/16 | strong | 2 | 99.4 ± 0.1 | 99.3 ± 0.1 | 45.8 ± 0.6 | 43.9 ± 0.3 | 38.2 ± 1.8 | 53.6 |

Few-shot fine-tuning (ViT-S/16, strong augmentation, one seed):

| Field photos per class | Lab acc (%) | Field acc (%) | Field macro-F1 |
|---|---|---|---|
| 0 | 99.4 | 45.3 | 0.437 |
| 5 | 99.3 | 57.6 | 0.561 |
| 10 | 99.0 | 62.3 | 0.618 |
| 25 | 99.1 | 64.8 | 0.649 |

## What the models look at

Grad-CAM on field photos:

![Grad-CAM on field photos](figures/gradcam_field.jpg)

## Code

| File | What it does |
|---|---|
| `notebooks/Lab_to_Field_Plant_Disease.ipynb` | Full experiment with outputs (Google Colab) |
| `src/classmap.py` | The 27 classes shared by both datasets |
| `src/prepare_data.py` | Splits and resized image cache |
| `src/common.py` | Dataset, augmentations, models, metrics |
| `src/train.py`, `src/run_all.py` | One run, or the full grid |
| `src/aggregate.py` | Tables and charts |
| `src/gradcam.py` | Grad-CAM heatmaps |
| `src/finetune_field.py` | Few-shot fine-tuning on field photos |
| `app.py` | Gradio demo: photo to diagnosis and heatmap |

## Run it

Open the notebook in Google Colab with a T4 GPU and run the cells in order. It downloads both datasets. To run the scripts locally, start with `pip install -r requirements.txt`. Trained weights are not included.

## Limits

- 22 of the 24 planned runs are reported: ViT-S/16 has two seeds per setting, the others three.
- The field test set has 236 images, so single-run field accuracy is noisy.
- The random split can put photos of the same PlantVillage leaf in train and test, so lab accuracy may be slightly high.
- Fine-tuning results come from one seed.
- This is not ready for real crop diagnosis.

## Data

- PlantVillage: Hughes & Salathé (2015), https://github.com/spMohanty/PlantVillage-Dataset
- PlantDoc: Singh et al., CoDS-COMAD 2020, https://github.com/pratikkayal/PlantDoc-Dataset (CC BY 4.0)

## Author

Spoorthi Srinivas Murthy
