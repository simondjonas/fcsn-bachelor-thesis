# FCSN – Bachelor Thesis Implementation

This repository contains the implementation accompanying the bachelor's thesis

> **"Learning the Fourier Coefficients of Objects for Global Context Aware Segmentation of Medical Images"**

by Simon Dorian Jonas, submitted to the University of Münster in 2026.

The code is based on the official implementation of

> **FCSN: Global Context Aware Segmentation by Learning the Fourier Coefficients of Objects in Medical Images**

by Young Seok Jeon, Hongfei Yang, and Mengling Feng.

Compared to the original implementation, this repository includes

- implementation of the proposed shift-invariant Fourier loss,
- implementation of the FFTJSDNet architecture,
- evaluation script "evaluate_best_upto.py",
- various bug fixes and code improvements.

The original implementation is available at:
<https://github.com/nus-mornin-lab/FCSN>

Please note: At the time this thesis was finalized (July 2026), the public version of the original repository was not directly executable, as several required files (e.g. `dataloader.py`) were missing and others (e.g. `utils.py`) were incomplete.
The authors kindly provided the missing components upon request. This repository already contains these additions and can therefore be used without further modifications.

## Special instructions for the Bachelor Thesis Implementation

### Using FFTJSDNet

To train FFTJSDNet, simply replace `FFTDSNTNet` with `FFTJSDNet`, for example:
./train.sh ISIC FFTJSDNet ignore ResNet 21 0

### Using the shift-invariant loss

The provided `train.sh` script does not support selecting the loss function.
To train FFTNet, FFTDSNTNet, or FFTJSDNet with the proposed shift-invariant
loss, run `train.py` directly and specify the desired loss via the
`--lossType` argument.

```bash
python train.py ... --lossType shift_invariant
```

The default Fourier reconstruction loss can be selected with

```bash
python train.py ... --lossType dice
```

The `lovasz` loss is not supported for FFTNet, FFTDSNTNet, or FFTJSDNet.

All remaining commands work as described below. In the following, you can read the Readme of the original implementation.

# [FCSN: Global Context Aware Segmentation by Learning the Fourier Coefficients of Objects in Medical Images](https://arxiv.org/abs/2207.14477)

### Authors
*  Jeon Young Seok (co-first) (youngseokejeon74@gmail.com)
*  Hongfei Yang (co-first)  (hfyang@nus.edu.sg)
*  Mengling Feng (coressponding) (ephfm@gmail.com)

---
## Abstract
>The encoder-decoder model is a commonly used Deep Neural Network (DNN) model for medical image segmentation. Conventional encoder-decoder models make pixel-wise predictions focusing heavily on local patterns around the pixel. This makes it challenging to give segmentation that preserves the object’s shape and topology, which often requires an  understanding of the global context of the object. In this work, we propose a Fourier Coefficient Segmentation Network (FCSN)—a novel DNNbased model that segments an object by learning the complex Fourier coefficients of the object’s masks. The Fourier coefficients are calculated by integrating over the whole contour. Therefore, for our model to make a precise estimation of the coefficients, the model is motivated to incorporate the global context of the object, leading to a more accurate segmentation of the object’s shape. This global context awareness also makes our model robust to unseen local perturbations during inference, such as additive noise or motion blur that are prevalent in medical images. When FCSN is compared with other state-of-the-art models (UNet+, DeepLabV3+, UNETR) on 3 medical image segmentation tasks (ISIC_2018, RIM_CUP, RIM_DISC), FCSN attains significantly lower Hausdorff scores of 19.14 (6%), 17.42 (6%), and 9.16 (14%) on the 3 tasks, respectively. Moreover, FCSN is lightweight by discarding the decoder module, which incurs significant computational overhead. FCSN only requires 22.2M parameters, 82M and 10M fewer parameters than UNETR and DeepLabV3+. FCSN attains inference and training speeds of 1.6ms/img and 6.3ms/img, that is 8× and 3× faster than UNet and UNETR.

### Keywords 
* Medical Image Segmentation
* Global Context Aware Learning
* Decoder-Free Segmentation
---
## To Run
###  1. Data

We test FCSN on 2 medical image datasets: 1.[ISIC_2018]() and 2: [RIM_ONE_DL](). Both datasets are publicly available. To download, follow the instructions below.

####  ISIC_2018
* ISIC_2018 data can be downloaded [here](). Donwload only the train-sets which are highlighted with red boxes in the figure below. We use 5-fold cross-validation on the training set for model evaluation because the ground-truth for the test-set is not publictly available.

![](./imgs/data_isic.png)

* The originial dataset has varying image size. It is required for users to resize all the images to 256 x 256 before training.

* Once the resizing is done, store the processed images and its corressponding masks in **project/data/datasets/** directory as shown below.
```
ISIC
└── processed
    ├── train
    │   ├── images [2594  jpgs]
    │   └── masks [2594  jpgs]
```
####  RIM_ONE_DL
* RIM_ONE_DL data can be downloaded [here](). Donwload both the train-set and test-set clicking the link hightlighted with a red box.

![](./imgs/data_rim.png)

* It is required for users to resize all the images to 256 x 256 before training.

* You are required to separate the two tasks (RIM_DISC and RIM_CUP) as independant datasets.

* Once the resizing and the separation of tasks are done, store the processed images and its corressponding masks in **project/data/datasets/** directory as shown below
```
RIM_CUP
└── processed
    ├── RIM-ONE_DL_256_reference_segmentations
    │   ├── normal [626 entries exceeds filelimit, not opening dir]
    │   └── glaucoma [344 entries exceeds filelimit, not opening dir]
    └── RIM-ONE_DL_256_images
        ├── partitioned_randomly
        │   ├── training_set
        │   │   ├── normal [219 entries exceeds filelimit, not opening dir]
        │   │   └── glaucoma [120 entries exceeds filelimit, not opening dir]
        │   └── test_set
        │       ├── normal [94 entries exceeds filelimit, not opening dir]
        │       └── glaucoma [52 entries exceeds filelimit, not opening dir]
```

```
RIM_DISC
└── processed
    ├── RIM-ONE_DL_256_reference_segmentations
    │   ├── normal [626 entries exceeds filelimit, not opening dir]
    │   └── glaucoma [344 entries exceeds filelimit, not opening dir]
    └── RIM-ONE_DL_256_images
        ├── partitioned_randomly
        │   ├── training_set
        │   │   ├── normal [219 entries exceeds filelimit, not opening dir]
        │   │   └── glaucoma [120 entries exceeds filelimit, not opening dir]
        │   └── test_set
        │       ├── normal [94 entries exceeds filelimit, not opening dir]
        │       └── glaucoma [52 entries exceeds filelimit, not opening dir]
````

### 2. Train
To train FCSN with the default setting as given in the paper run **./train.sh** with appropreate arguments.
For example, if you want to run the default FCSN setting for ISIC task, the command is
```sh
./train.sh ISIC FFTDSNTNet ignore ResNet 21 0
```
To run baseline model such as UNet, the command is
```sh
./train.sh ISIC UNet standard ignore 21 0
```

### 3. Evaluation 

We evaluate our model bloadly on 4 aspects: 1) performance without noise, 2) performance with noise, 3) model complexity, and 4) receptive field size. We provide jupyter-notebook in **evaluation** directory.

* 1) performance without noise : VisualizeResults.ipynb
* 2) performance with noise : VisualizeNoise.ipynb
* 3) model complexity : VisualizeComplexity.ipynb
* 4) receptive field size : VisualizeReceptive.ipynb

### License and Copyright

This project is licensed under the Creative Commons Attribution–NonCommercial–ShareAlike 4.0 International (CC BY-NC-SA 4.0) license.

You may use, share, and adapt this work for non-commercial research and educational purposes only, provided that you:

Give appropriate credit to the original authors. Indicate if changes were made. Distribute any derivative works under the same license (CC BY-NC-SA 4.0). Commercial use, including model deployment, integration into for-profit products or services, or sale of derivatives, is strictly prohibited.