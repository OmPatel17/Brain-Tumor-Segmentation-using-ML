---
title: Brain MRI Tumor Segmentation
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Outlines low-grade glioma tumors on brain MRI slices
---

# Brain MRI Tumor Segmentation demo

Pick one of four test patients, or upload one slice from the [LGG MRI Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) (the dataset's `.tif` files work, as do `.png` and `.jpg`), and a U-Net outlines the tumor it finds in red. Drag the line on the result to compare the plain slice with the outlined one. Code, training details and results: [github.com/OmPatel17/Brain-Tumor-Segmentation-using-ML](https://github.com/OmPatel17/Brain-Tumor-Segmentation-using-ML).

The four slices in `examples/` come from test patients, which the model never saw during training, saved as PNG from the dataset. The page opens on the large tumor with the model's result already showing.

The example slices are from Mateusz Buda's [LGG MRI Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) (images from The Cancer Imaging Archive's TCGA lower-grade glioma collection), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). They were converted from TIFF to PNG and are shared under the same license.

The slices' three channels are pre-contrast, FLAIR and post-contrast MRI, which is why they look green in color. The page shows only the FLAIR channel, in gray with the contrast stretched. The model still gets all three channels, unchanged.

A student research project, not a medical tool.

## Running it on your own computer

From the repo folder, using the Python 3.11 that has the packages from `requirements.txt` (for Anaconda, `~/anaconda3/bin/python`):

```
python -m venv --system-site-packages ../demo-env
../demo-env/bin/pip install gradio -c requirements.txt
../demo-env/bin/python demo/app.py
```

Then open the address it prints, usually http://127.0.0.1:7860. The separate environment keeps Gradio's dependencies out of your main Python, while still using its TensorFlow. `-c requirements.txt` stops pip from changing the pinned TensorFlow and numpy versions. The app uses `unet.keras` from the repo folder, or downloads it from the GitHub Release if it isn't there.

## Putting it on Hugging Face Spaces

A Space needs this folder's files plus the project code next to `app.py`:

- `demo/app.py`, `demo/requirements.txt` and this `demo/README.md`
- the `demo/examples/` folder, kept as `examples/` in the Space
- `data.py`, `predict.py`, `train.py`, `unet.py` and `utils.py` from the repo folder

On its first start, the Space downloads the trained model from the GitHub Release, which takes a minute or two.
