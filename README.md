# Brain MRI Tumor Segmentation

A U-Net, built with TensorFlow/Keras, that finds low-grade glioma tumors on brain MRI slices. For each slice it predicts which pixels belong to the tumor. This is a high-school science research project (LISEF). The paper and poster are in `Research Paper and Poster/`.

**Try it in your browser: [ompatel17.github.io/Brain-Tumor-Segmentation-using-ML](https://ompatel17.github.io/Brain-Tumor-Segmentation-using-ML/).** Pick a test patient or upload a slice. Nothing to install: the model runs on your own device.

![Three test slices, each shown plain, with the first model's prediction and with the new model's prediction](images/example-predictions.png)

*Three slices from test patients that neither model saw in training. Cyan: the real tumor (the dataset's hand-drawn mask). Red: the model's prediction. The first model found nothing on the two darker scans. The new model, trained on rescaled images, finds all three. Each Dice score is for the slice shown.*

On the 11 held-out test patients, the model reaches a mean per-patient Dice score of **0.87** and finds the tumor in all 11. The first version scored 0.63 and missed 3 patients completely.

## What makes this different

- **Split by patient, not by slice.** Neighbouring slices of one patient look almost the same. Many notebooks for this dataset split by slice, which puts near-copies of the test slices into training and inflates the score. Here, no patient appears in more than one of the training, validation and test sets.
- **A failure found, explained and fixed.** The first model missed 3 of the 11 test patients entirely. The cause turned out to be scan brightness, not missing MRI sequences. Rescaling each image fixed it, and the retrained model misses none.
- **Scores that don't flatter.** Dice is reported per patient and per tumor slice. Tumor-free slices aren't counted as free wins, and pixel accuracy is shown next to the 98.9% that a model predicting "no tumor" everywhere already gets.
- **Usable without training.** The trained model is attached to the GitHub Release. `predict.py` outlines the tumor on any slice with one command, and the [web demo](https://ompatel17.github.io/Brain-Tumor-Segmentation-using-ML/) runs the model right in the browser.

## Results

### What changed between the two versions

Only the way images are scaled before they go into the model. The first model divided every pixel by 255. The scans differ a lot in brightness and in the balance between their three MRI sequences, which shows up as the different tints in the figure. On some darker scans, the first model found no tumor at all. The new model divides each channel of each slice by that channel's brightest pixel (`normalize_images` in `data.py`). The patient split, the network, the training settings and the stopping rule are the same.

How the cause was found: the missed patients' tumors were a normal size, and the misses weren't linked to missing MRI sequences. In this dataset, a missing sequence was replaced with FLAIR; one test patient with a replaced sequence scored 0.93. Rescaling the inputs of the already-trained first model, at test time only, rescued 2 of its 3 missed test patients. That pointed to brightness. The new model is the first one retrained with the rescaling built in.

### Test set

11 patients, 330 slices, 119 of them with a tumor.

| Measure | First model | First model, rescaled at test time only | New model |
| --- | --- | --- | --- |
| Dice per patient (mean ± SD) | 0.63 ± 0.41 | 0.78 ± 0.27 | **0.87 ± 0.09** |
| Patients with no tumor found | 3 | 1 | **0** |
| Dice per tumor slice (mean ± SD, 119 slices) | 0.53 ± 0.44 | 0.69 ± 0.36 | **0.80 ± 0.25** |
| Dice pooled over batches of 32 slices | 0.69 | 0.82 | **0.87** |
| IoU pooled over batches of 32 slices | 0.55 | 0.70 | **0.78** |
| Pixel accuracy | 0.9954 | 0.9965 | **0.9973** |

Dice measures how much the predicted tumor and the real tumor overlap, from 0 (no overlap) to 1 (perfect match). IoU is a stricter overlap score on the same scale. Pixel accuracy looks high but says little here. About 99% of pixels are not tumor, so a model that never finds a tumor still scores 0.9894.

The new model scores higher than the first model on 10 of the 11 test patients (Wilcoxon signed-rank test, paired by patient: p = 0.014). It also beats the first model with test-time rescaling on 10 of 11 (p = 0.014), so retraining adds to what rescaling alone gives.

For reference, the dataset's authors report a mean Dice of 82% for their own model ([Buda et al., 2019](https://pubmed.ncbi.nlm.nih.gov/31078126/)). They used a different network and cross-validation over all 110 patients, so the two numbers are not directly comparable.

<details>
<summary>Dice for each test patient</summary>

| Patient | Slices | Tumor slices | First model | New model |
| --- | --- | --- | --- | --- |
| TCGA_CS_5393_19990606 | 20 | 8 | 0.85 | 0.81 |
| TCGA_CS_6290_20000917 | 20 | 5 | 0.84 | 0.95 |
| TCGA_CS_6665_20010817 | 24 | 11 | 0.00 | 0.63 |
| TCGA_DU_6407_19860514 | 58 | 16 | 0.93 | 0.94 |
| TCGA_DU_7306_19930512 | 42 | 13 | 0.00 | 0.94 |
| TCGA_FG_6688_20020215 | 36 | 16 | 0.00 | 0.87 |
| TCGA_FG_6692_20020606 | 26 | 7 | 0.79 | 0.84 |
| TCGA_HT_7602_19951103 | 20 | 7 | 0.81 | 0.82 |
| TCGA_HT_7605_19950916 | 32 | 9 | 0.90 | 0.91 |
| TCGA_HT_7686_19950629 | 20 | 10 | 0.93 | 0.95 |
| TCGA_HT_7882_19970125 | 32 | 17 | 0.88 | 0.90 |

</details>

### Validation set

20 patients, 727 slices, 259 of them with a tumor. These patients were never trained on, but their scores were used to pick the saved epoch of each model.

| Measure | First model | First model, rescaled at test time only | New model |
| --- | --- | --- | --- |
| Dice per patient (mean ± SD) | 0.71 ± 0.32 | 0.78 ± 0.21 | 0.79 ± 0.22 |
| Patients with no tumor found | 3 | 1 | 1 |
| Dice per tumor slice (mean ± SD, 259 slices) | 0.62 ± 0.41 | 0.76 ± 0.30 | 0.79 ± 0.28 |

Here the gain comes from the 2 rescued patients. On the other 18, the new model scores higher than the first model on 4 and lower on 13, mostly by 0.04 or less; the largest drop is TCGA_DU_6405_19851005 (0.63 to 0.49). Over all 20 patients, the paired test finds no significant difference (p = 0.52).

<details>
<summary>Dice for each validation patient</summary>

| Patient | First model | New model |
| --- | --- | --- |
| TCGA_CS_4941_19960909 | 0.87 | 0.86 |
| TCGA_CS_5395_19981004 | 0.63 | 0.62 |
| TCGA_CS_6667_20011105 | 0.91 | 0.90 |
| TCGA_CS_6669_20020102 | 0.77 | 0.89 |
| TCGA_DU_5855_19951217 | 0.94 | 0.92 |
| TCGA_DU_6399_19830416 | 0.95 | 0.93 |
| TCGA_DU_6405_19851005 | 0.63 | 0.49 |
| TCGA_DU_7014_19860618 | 0.91 | 0.92 |
| TCGA_DU_7304_19930325 | 0.82 | 0.83 |
| TCGA_DU_8162_19961029 | 0.87 | 0.87 |
| TCGA_DU_8164_19970111 | 0.91 | 0.87 |
| TCGA_DU_8167_19970402 | 0.93 | 0.93 |
| TCGA_FG_7634_20000128 | 0.71 | 0.78 |
| TCGA_FG_7643_20021104 | 0.76 | 0.73 |
| TCGA_HT_7680_19970202 | 0.00 | 0.00 |
| TCGA_HT_7692_19960724 | 0.90 | 0.89 |
| TCGA_HT_7879_19981009 | 0.92 | 0.91 |
| TCGA_HT_8105_19980826 | 0.85 | 0.84 |
| TCGA_HT_A5RC_19990831 | 0.00 | 0.72 |
| TCGA_HT_A61A_20000127 | 0.00 | 0.94 |

</details>

### Training

- **Data:** 79 training patients (2,872 slices) and 20 validation patients (727 slices). The 11 test patients were not used for training or for choosing the model.
- **Input:** 256×256 slices. Their three color channels are the three MRI sequences: pre-contrast, FLAIR and post-contrast.
- **Settings:** Dice loss, Adam optimizer, learning rate 0.0001, batch size 32, random augmentation of the training slices (small rotations, shifts and zooms, and left-right flips).
- **Length:** `train.py` is set to 200 epochs. Each run was stopped by hand once the validation loss had stopped improving. The saved model is the epoch with the lowest validation loss.

| | First model | New model |
| --- | --- | --- |
| Hardware | Free Google Colab T4 GPU, about 2¾ minutes per epoch | Free Kaggle T4 GPU, about 2½ minutes per epoch |
| Stopped after | About 85 epochs | 72 epochs |
| Saved epoch | 57 | 59 |
| Validation Dice in the training log | 0.82 | 0.89 |

The training log averages Dice over batches of slices, so it runs higher than the per-patient scores above. The new model was trained on Kaggle because Colab's free GPU time had run out.

## Limitations

- **One validation patient is still missed.** Neither model finds the tumor of TCGA_HT_7680_19970202. The reason hasn't been investigated yet.
- **The improvement is uneven.** On the test set the new model is better for 10 of 11 patients. On the validation set its higher average comes from the 2 rescued patients; for the others it is about the same or slightly lower.
- **The test set shaped the fix.** The rescaling idea came from studying the first model's test-set failures, so the test set is not perfectly untouched. The validation set shows the same effect: 2 of its 3 missed patients are found after rescaling.
- **Small test set, one run each.** With 11 test patients, one patient more or less found shifts the per-patient average by about 0.08. Each version was trained once, so the run-to-run variation is unknown.
- **Not for medical use.** This is a student research project, not a diagnostic tool.

## Try it on one slice

1. Download the trained model, [`unet.keras`](https://github.com/OmPatel17/Brain-Tumor-Segmentation-using-ML/releases/latest/download/unet.keras) (about 370 MB, from the [Releases page](https://github.com/OmPatel17/Brain-Tumor-Segmentation-using-ML/releases)), into this folder.
2. Set up Python as in [Setup](#setup) and get the [dataset](#dataset).
3. From this folder, run:

   ```
   python predict.py ../Tumor_Dataset/lgg-mri-segmentation/kaggle_3m/TCGA_DU_7306_19930512/TCGA_DU_7306_19930512_22.tif
   ```

   It prints the predicted tumor area and saves `prediction.png`, the slice with the predicted tumor outlined in red. Use `--output` to save under another name and `--model` to use another model file.

### Web demo

The [web demo](https://ompatel17.github.io/Brain-Tumor-Segmentation-using-ML/) shows four test patients and takes uploaded slices (`.tif`, `.png` or `.jpg`). The model runs in the visitor's browser: the page downloads it (62 MB) on the first upload, the scan never leaves the device, and a prediction takes a few seconds.

- `web/` is the page: plain HTML, CSS and JavaScript, with [ONNX Runtime Web](https://onnxruntime.ai/) running the model. `web/tumor.js` repeats the image steps of `predict.py` and `demo/app.py`, so the page gives the same result as the Python code. Its tests run with `node --test`.
- `export_web.py` converts `unet.keras` into `web/unet.onnx` and saves the four samples with their predicted tumors in `web/samples/`. The weights are stored at half precision, which halves the download; on the samples the predicted tumors stay the same, pixel for pixel. It needs `pip install tf2onnx==1.16.1`.
- `unet.onnx` is attached to the v2.0 Release next to `unet.keras`. On every push that changes `web/`, `.github/workflows/pages.yml` copies it into the site and publishes `web/` to GitHub Pages.

To try the page on your own computer, run `python export_web.py`, then `python -m http.server --directory web`, and open http://localhost:8000. After retraining, run `export_web.py` again and replace `unet.onnx` on the Release.

`demo/app.py` is the same page built with Gradio, which runs the Python model on your own computer. [`demo/README.md`](demo/README.md) explains how to start it.

## Dataset

The project uses the [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) dataset from Kaggle: 3,929 MRI slices from 110 patients. Each patient has a folder of `.tif` slices, and each slice has a matching `_mask.tif` that marks the tumor.

The dataset is by Mateusz Buda, from The Cancer Imaging Archive's TCGA lower-grade glioma collection, and is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The MRI slices shown in this repo (the figure in `images/`, and the demo's examples in `demo/examples/` and `web/samples/`) are taken from it and shared under the same license.

By default, `data.py` looks for the dataset in a `Tumor_Dataset` folder next to this repo:

```
<parent folder>/
  Brain-Tumor-Segmentation-using-ML/  (this repo)
  Tumor_Dataset/
    lgg-mri-segmentation/
      kaggle_3m/
        TCGA_CS_4941_19960909/
          TCGA_CS_4941_19960909_1.tif
          TCGA_CS_4941_19960909_1_mask.tif
          ...
        ...
```

Unzipping the Kaggle download into `Tumor_Dataset/` gives this layout. To keep the dataset somewhere else, change `DATASET_DIR` at the top of `data.py`.

### Patient-level split

The slices are split by patient: 79 patients for training, 20 for validation and 11 for testing (seed 42). Neighbouring slices from one patient look almost the same, so splitting by slice would let the model train on the test patients and inflate its scores. `train.py` and the notebook both get their data from `load_splits()` in `data.py`, so they always use the same split.

## Setup

On your own computer, use Python 3.11 (for example with Anaconda) and install the pinned packages:

```
pip install -r requirements.txt
```

The versions in `requirements.txt` were tested together on Python 3.11. numpy 1.24.3 does not install on Python 3.12 or newer.

On Google Colab or Kaggle, skip this step. Their own, newer TensorFlow works for training.

## Training on Google Colab (recommended)

A free Colab GPU trains the model in a few hours. Your own computer's CPU would take days.

1. Zip the dataset and upload it to Google Drive. From the `Tumor_Dataset` folder, run:

   ```
   zip -rq lgg.zip lgg-mri-segmentation
   ```

   Then upload `lgg.zip` to the top level of your Google Drive ("My Drive").
2. Create a new notebook at [colab.research.google.com](https://colab.research.google.com) and choose **Runtime → Change runtime type → T4 GPU**.
3. Run these three cells in order:

   ```python
   # Connect Google Drive and check for the GPU (the list should not be empty)
   from google.colab import drive
   drive.mount('/content/drive')
   import tensorflow as tf
   print(tf.__version__, tf.config.list_physical_devices('GPU'))
   ```

   ```python
   # Get the code and unzip the dataset where data.py expects it
   !git clone https://github.com/OmPatel17/Brain-Tumor-Segmentation-using-ML.git /content/Brain-Tumor-Segmentation-using-ML
   !unzip -q /content/drive/MyDrive/lgg.zip -d /content/Tumor_Dataset
   ```

   ```python
   # Train, saving the best model straight to Drive so it survives a disconnect
   %cd /content/Brain-Tumor-Segmentation-using-ML
   !python -c "import train; train.MODEL_PATH = '/content/drive/MyDrive/unet.keras'; train.main()"
   ```

What to expect:

- The first epoch takes about 7 minutes. While TensorFlow compiles the model for the GPU, it prints many memory and "out of memory" warnings. Training carries on normally. After that, each epoch takes about 2¾ minutes.
- The model is saved to Drive whenever the validation loss improves. You can stop the cell once the validation loss hasn't improved for a few dozen epochs.
- Free Colab sessions last at most about 12 hours and can disconnect if left idle. If that happens, the best model so far is already in Drive.
- When training is done, download `unet.keras` from Drive into this folder.

<details>
<summary>Training on Kaggle instead</summary>

Kaggle's free GPUs work too, and Kaggle already hosts the dataset, so nothing needs uploading. The new model was trained this way.

1. Create a notebook on [kaggle.com](https://www.kaggle.com). Under **Settings**, choose the **GPU T4 x2** accelerator and turn on **Internet**. Both need a phone-verified Kaggle account.
2. Click **Add Input**, open **Datasets**, and add "Brain MRI segmentation" by Mateusz Buda.
3. Run these two cells in order:

```python
# Get the code, point data.py at Kaggle's copy of the dataset, and check the split (should print [2872, 727, 330])
import glob, os
!git clone https://github.com/OmPatel17/Brain-Tumor-Segmentation-using-ML.git /tmp/Brain-Tumor-Segmentation-using-ML
kaggle_3m = sorted(glob.glob('/kaggle/input/**/kaggle_3m', recursive=True))[0]
os.makedirs('/tmp/Tumor_Dataset/lgg-mri-segmentation', exist_ok=True)
os.symlink(kaggle_3m, '/tmp/Tumor_Dataset/lgg-mri-segmentation/kaggle_3m')
%cd /tmp/Brain-Tumor-Segmentation-using-ML
!python -c "import data; print([len(part) for part in data.load_splits()])"
```

```python
# Train on one GPU. Without the allocator setting, batch 32 ran out of GPU memory on Kaggle's T4.
%cd /tmp/Brain-Tumor-Segmentation-using-ML
!CUDA_VISIBLE_DEVICES=0 TF_GPU_ALLOCATOR=cuda_malloc_async python -c "import train; train.MODEL_PATH = '/kaggle/working/unet.keras'; train.main()"
```

Download `unet.keras` from the notebook's **Output** panel before stopping the session: Kaggle deletes it when the session ends.

</details>

## Training on your own computer

From this folder:

```
python train.py
```

On a Mac, run it through `caffeinate` so the Mac stays awake until training ends:

```
caffeinate -i python train.py
```

Without a GPU this is very slow: about 40 minutes per epoch on the author's Mac. `train.py` prints the GPUs it finds when it starts. An empty list means it is running on the CPU.

## Evaluation

1. Put `unet.keras` in this folder: download it as in [Try it on one slice](#try-it-on-one-slice), or train your own.
2. Open `Brain_MRI_Code.ipynb` with the Python 3.11 environment from [Setup](#setup). In VS Code, choose that environment as the notebook's kernel.
3. Run all cells. This takes about 5 minutes on a CPU.

The notebook explores the dataset, scores the model on the 11 test patients (the "New model" column above) and shows predicted tumors next to the real ones. To look at any slice, call `show_segmentation(best_model, image_path, mask_path=None)`. Pass `mask_path` to show the real tumor next to the prediction.

A model trained on Colab or Kaggle is saved by a newer Keras than the one in `requirements.txt`, and the older Keras can't read the model's saved settings. The notebook and `predict.py` therefore rebuild the U-Net from `unet.py` and load only the trained weights from `unet.keras`.

At about 370 MB, the trained model is too large for git, so it is attached to the GitHub Release instead.

## Files

| File | Contents |
| --- | --- |
| `data.py` | Finds the slices, splits them by patient, rescales the images and builds the Keras data generators. Set `DATASET_DIR` here. |
| `unet.py` | The U-Net model. |
| `utils.py` | Dice and IoU metrics, the Dice loss and a plotting helper. |
| `train.py` | Training script. Writes `unet.keras`. |
| `predict.py` | Outlines the predicted tumor on one MRI slice. The notebook uses its functions too. |
| `web/` | The web demo on GitHub Pages. The model runs in the browser. |
| `export_web.py` | Writes the web demo's model (`web/unet.onnx`) and samples (`web/samples/`). |
| `tests/` | Tests for the web demo's image code (`node --test`). |
| `demo/` | The same demo built with Gradio, for running on your own computer. |
| `Brain_MRI_Code.ipynb` | Data exploration, test-set evaluation and prediction plots. Imports its code from the `.py` files. |
| `requirements.txt` | Pinned Python packages. |
| `images/` | The figure at the top of this README. |
| `Research Paper and Poster/` | The research paper and poster (PDFs). |

Model files are not stored in git: `*.keras` and `*.hdf5` (about 370 MB each) and `web/unet.onnx` (62 MB).
