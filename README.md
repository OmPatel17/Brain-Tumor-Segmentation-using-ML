# Brain MRI Tumor Segmentation

A U-Net, built with TensorFlow/Keras, that finds low-grade glioma tumors on brain MRI slices. For each slice it predicts which pixels belong to the tumor. This is a high-school science research project (LISEF). The paper and poster are in `Research Paper and Poster/`.

The model has not been retrained with the current code, so this README reports no scores.

## Dataset

The project uses the [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) dataset from Kaggle: 3,929 MRI slices from 110 patients. Each patient has a folder of `.tif` slices, and each slice has a matching `_mask.tif` that marks the tumor.

By default, `data.py` looks for the dataset in a `Tumor_Dataset` folder next to this repo:

```
<parent folder>/
  Brain-MRI-Code/              (this repo)
  Tumor_Dataset/
    lgg-mri-segmentation/
      kaggle_3m/
        TCGA_CS_4941_19960909/
          TCGA_CS_4941_19960909_1.tif
          TCGA_CS_4941_19960909_1_mask.tif
          ...
        ...
```

Unzipping the Kaggle download into `Tumor_Dataset/` gives this layout. To keep the dataset somewhere else (for example on Google Colab), change `DATASET_DIR` at the top of `data.py`.

### Patient-level split

The slices are split by patient: 79 patients for training, 20 for validation and 11 for testing (seed 42). Neighbouring slices from one patient look almost the same, so splitting by slice would let the model train on the test patients and inflate its scores. `train.py` and the notebook both get their data from `load_splits()` in `data.py`, so they always use the same split.

## Setup

```
pip install -r requirements.txt
```

The versions in `requirements.txt` were tested together on Python 3.11. numpy 1.24.3 does not install on Python 3.12 or newer.

## Training

From this folder:

```
python train.py
```

On a Mac, run it through `caffeinate` so the Mac stays awake until training ends:

```
caffeinate -i ~/anaconda3/bin/python train.py
```

`train.py` trains for 200 epochs with a Dice loss and random augmentation of the training slices (small rotations, shifts, shears, zooms and horizontal flips). It saves the model with the lowest validation loss to `unet.keras`.

Training on a CPU is very slow: about 40 minutes per epoch on the author's Mac, or roughly five and a half days for all 200 epochs. A GPU is recommended, such as the free one on Google Colab. `train.py` prints the GPUs it finds when it starts. An empty list means it is running on the CPU.

## Evaluation

Once `unet.keras` exists, open `Brain_MRI_Code.ipynb` in Jupyter. The notebook explores the dataset, loads the trained model, evaluates it on the held-out test patients and shows predicted tumors next to the real masks. To look at any slice, call `show_segmentation(model, image_path, mask_path=None)`. Pass `mask_path` to show the real mask next to the prediction.

## Files

| File | Contents |
| --- | --- |
| `data.py` | Finds the slices, splits them by patient and builds the Keras data generators. Set `DATASET_DIR` here. |
| `unet.py` | The U-Net model. |
| `utils.py` | Dice and IoU metrics, the Dice loss and a plotting helper. |
| `train.py` | Training script. Writes `unet.keras`. |
| `Brain_MRI_Code.ipynb` | Data exploration, test-set evaluation and prediction plots. Imports its code from the `.py` files. |
| `requirements.txt` | Pinned Python packages. |
| `Research Paper and Poster/` | The research paper and poster (PDFs). |

Model files (`unet.keras`, `*.hdf5`, about 360 MB) are not stored in git. An old `unet.hdf5` comes from an earlier version of the model and is no longer used.
