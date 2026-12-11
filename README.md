# Brain tumour segmentation on MRI with a U-Net (PyTorch)

Pixel-wise segmentation of lower-grade gliomas (LGG) on brain MRI, with a U-Net implemented from scratch in PyTorch and evaluated per patient with Dice and IoU.

![Example predictions](figures/test_examples.png)

## Results (test set, patients never seen in training)

| Metric | Value |
|---|---|
| Volume Dice, mean ± std (N = 16 patients) | 0.68 ± 0.26 |
| Volume Dice, median | 0.77 |
| Volume IoU, mean | 0.56 |
| Dice on tumour-containing slices, mean | 0.64 |

Numbers from the Kaggle run of this notebook (T4 GPU, ~30 min). A second run with the same code and seed on Google Colab gave a mean volume Dice of 0.72 (median 0.80): GPU training is not bit-for-bit deterministic, so expect about ±0.04 between runs. In the Colab run 13 of 16 test patients scored above 0.70; the mean is pulled down by a few patients where the model misses most of the tumour. Best validation volume Dice: 0.77.

Reference: Buda et al. (2019) report a mean volume Dice of about 82% on the same data with a U-Net, with a different split and training setup, so the numbers are not directly comparable.

## Data

[LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) (Buda et al., 2019): 110 patients from The Cancer Genome Atlas / The Cancer Imaging Archive, about 3,900 axial slices of 256×256 pixels with three channels (pre-contrast, FLAIR, post-contrast) and manual FLAIR tumour masks. The data is not included in this repository.

## Method

- **Split by patient** (70 / 15 / 15 %, fixed seed). Slices of one patient are near-duplicates, so a slice-level split would leak information into the test set.
- **Pre-processing:** intensities scaled to [0, 1] and standardised per channel with training-set statistics.
- **Augmentation (train only):** horizontal flip, rotation ±15°, scaling ±10%.
- **Model:** 4-level U-Net (32→256 channels, ~7.8 M parameters), BatchNorm, transposed-convolution upsampling, skip connections.
- **Loss:** binary cross-entropy + soft Dice, to handle the strong imbalance (tumour ≈ 1% of pixels).
- **Training:** Adam (lr 3e-4), cosine decay, 40 epochs, batch 16, mixed precision; checkpoint chosen by validation volume Dice.
- **Evaluation:** Dice and IoU per patient volume (main metric, as in the reference paper), plus per-slice Dice on slices that contain tumour.

## How to run

1. Open `brain_mri_unet.ipynb` on Kaggle, add the dataset *mateuszbuda/lgg-mri-segmentation* as input and turn on a GPU (T4).
   On Colab, select a GPU runtime: the notebook downloads the data with `kagglehub`.
2. Run all cells (about 20–30 minutes on a T4).
3. Outputs: `results.json`, `training_curves.png`, `test_examples.png`, `dice_hist.png`, `unet_best.pt`.

Set `QUICK_RUN = True` in the first cell to check that everything runs in a couple of minutes.

## Limitations

- Small test set (~16 patients): the mean Dice changes by a few points with a different split.
- 2D model: each slice is segmented independently, without 3D context.
- Single dataset and single annotator; no external validation.

## References

- M. Buda, A. Saha, M. A. Mazurowski, "Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm", *Computers in Biology and Medicine*, 2019.
- O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.
- Reference implementation: https://github.com/mateuszbuda/brain-segmentation-pytorch
