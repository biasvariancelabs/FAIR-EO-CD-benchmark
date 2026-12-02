<div align="center">
<h2>A comprehensive and trustworthy benchmark of AI methods for change detection in Earth observation</h2>

[**Tadej Tomanič**](mailto:tadej@bvlabs.ai)<sup>1, 2</sup> · **Alice Baudhuin**<sup>1</sup> · **Jan Sotošek**<sup>1</sup> · **Jure Brence**<sup>1, 3</sup> · **Panče Panov**<sup>1, 3</sup> · **Nikola Simidjievski**<sup>1, 4</sup> · **Dragi Kocev**<sup>1, 3</sup>

<br>
<sup>1</sup>Bias Variance Labs, d.o.o.&emsp;&emsp;<sup>2</sup>University of Ljubljana, Faculty of Mathematics and Physics<br>
<sup>3</sup>Department of Knowledge Technologies, Jožef Stefan Institute&emsp;&emsp;<sup>4</sup>Télécom Paris, Institut Polytechnique de Paris

<br><br>
<a href="https://arxiv.org/abs/2608.28247"><img src="https://img.shields.io/badge/arXiv-2608.28247-B31B1B"></a>
<a href="https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FAIR--EO--CD--benchmark-yellow"></a>
<a href="https://doi.org/10.5281/zenodo.24714058"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24714058.svg"></a>
<a href="https://github.com/biasvariancelabs/aitlas"><img src="https://img.shields.io/badge/AiTLAS-2.0.2-1C6B73"></a>
<a href="https://eodata.bvlabs.ai/ai4eo/#/data"><img src="https://img.shields.io/badge/FAIR--EO%20Hub-dataset%20metadata-E8961E"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue"></a>
</div>

## Summary

Code and experiments for the paper, *A comprehensive and trustworthy benchmark of AI methods for change detection in Earth observation*, by Tadej Tomanič, Alice Baudhuin, Jan Sotošek, Jure Brence, Panče Panov, Nikola Simidjievski, and Dragi Kocev (currently under review).

This study presents a standardized benchmark for change detection in Earth Observation, developed as part of the OSCARS-funded [FAIR-EO](https://oscars-project.eu/projects/fair-eo-fair-open-and-ai-ready-earth-observation-resources) project. The framework is integrated into the [AiTLAS](https://github.com/biasvariancelabs/aitlas) toolbox.

Despite rapid advancements in machine learning for remote sensing, accurately evaluating and comparing change detection models remains a significant challenge. Variations in dataset preprocessing, data splits, and evaluation metrics often lead to inconsistent results, making it difficult to determine whether a new method genuinely outperforms existing ones. To address this, we introduce a comprehensive, transparent, and trustworthy benchmarking framework designed to eliminate these ambiguities.

Aligned with the core principles of FAIR (Findable, Accessible, Interoperable, and Reusable) and open science, our framework provides a unified pipeline for the Earth Observation community. It establishes rigorous testing protocols, standardized evaluation metrics, and reproducible baselines.

## Installation

The experiments were run with Python 3.12 on Linux with an NVIDIA GPU. Clone the repository and install the pinned dependencies:

```bash
git clone https://github.com/biasvariancelabs/FAIR-EO-CD-benchmark.git
cd FAIR-EO-CD-benchmark
pip install -r requirements-lock.txt
```

`requirements-lock.txt` contains the exact versions of all packages used for the experiments in the paper. `requirements.txt` pins only AiTLAS and MLflow and lets pip choose the other versions.

## Datasets

We do not host the datasets, but we provide links to original data sources, and our custom data splits and data loaders used in this study. Metadata for each dataset, including its license and provenance, are available in the [FAIR-EO Hub](https://eodata.bvlabs.ai/ai4eo/#/data).

| Dataset | Paper | Year | Data source | Data splits | Dataloader |
| --- | --- | --- | --- | --- | --- |
| BANDON | [Pang et al.](https://doi.org/10.1007/s11432-022-3691-4) | 2023 | [GitHub](https://github.com/fitzpchao/BANDON) | [Train](splits/bandon_train.csv) • [Validation](splits/bandon_val.csv) • [Test](splits/bandon_test.csv) | [Python file](dataloaders/bandon.py) |
| CLCD | [Liu et al.](https://doi.org/10.1109/JSTARS.2022.3177235) | 2022 | [GitHub](https://github.com/liumency/CropLand-CD) | [Train](splits/clcd_train.csv) • [Validation](splits/clcd_val.csv) • [Test](splits/clcd_test.csv) | [Python file](dataloaders/clcd.py) |
| DSIFN | [Zhang et al.](https://doi.org/10.1016/j.isprsjprs.2020.06.003) | 2020 | [GitHub](https://github.com/GeoZcx/A-deeply-supervised-image-fusion-network-for-change-detection-in-remote-sensing-images/tree/master/dataset) | [Train](splits/dsifn_train.csv) • [Validation](splits/dsifn_val.csv) • [Test](splits/dsifn_test.csv) | [Python file](dataloaders/dsifn.py) |
| EGY-BCD | [Holail et al.](https://doi.org/10.1109/LGRS.2023.3283505) | 2023 | [GitHub](https://github.com/oshholail/EGY-BCD) | [Train](splits/egy_bcd_train.csv) • [Validation](splits/egy_bcd_val.csv) • [Test](splits/egy_bcd_test.csv) | [Python file](dataloaders/egy_bcd.py) |
| LEVIR-CD+ | [Shen et al.](https://doi.org/10.3390/rs13245094) | 2021 | [GitHub](https://github.com/S2Looking/Dataset/) | [Train](splits/levir_cdplus_train.csv) • [Validation](splits/levir_cdplus_val.csv) • [Test](splits/levir_cdplus_test.csv) | [Python file](dataloaders/levir_cdplus.py) |
| MSBC | [Li et al.](https://doi.org/10.1109/JSTARS.2022.3181155) | 2022 | [GitHub](https://github.com/Lihy256/MSCDUnet) | [Train](splits/msbc_train.csv) • [Validation](splits/msbc_val.csv) • [Test](splits/msbc_test.csv) | [Python file](dataloaders/msbc.py) |
| MSOSCD | [Li et al.](https://doi.org/10.1109/JSTARS.2022.3181155) | 2022 | [GitHub](https://github.com/Lihy256/MSCDUnet) | [Train](splits/msoscd_train.csv) • [Validation](splits/msoscd_val.csv) • [Test](splits/msoscd_test.csv) | [Python file](dataloaders/msoscd.py) |
| OMBRIA | [Drakonakis et al.](https://doi.org/10.1109/JSTARS.2022.3155559) | 2022 | [GitHub](https://github.com/geodrak/OMBRIA) | [Train](splits/ombria_train.csv) • [Validation](splits/ombria_val.csv) • [Test](splits/ombria_test.csv) | [Python file](dataloaders/ombria.py) |
| Season-varying CDD | [Lebedev et al.](https://doi.org/10.5194/isprs-archives-XLII-2-565-2018) | 2018 | [Google Drive](https://drive.google.com/file/d/1GX656JqqOyBi_Ef0w65kDGVto-nHrNs9) | [Train](splits/season_varying_cdd_train.csv) • [Validation](splits/season_varying_cdd_val.csv) • [Test](splits/season_varying_cdd_test.csv) | [Python file](dataloaders/season_varying_cdd.py) |
| SYSU-CD | [Shi et al.](https://doi.org/10.1109/TGRS.2021.3085870) | 2022 | [GitHub](https://github.com/liumency/SYSU-CD) | [Train](splits/sysu_cd_train.csv) • [Validation](splits/sysu_cd_val.csv) • [Test](splits/sysu_cd_test.csv) | [Python file](dataloaders/sysu_cd.py) |

## Model checkpoints & TensorBoard logs

Model checkpoints and TensorBoard logs are available on [HuggingFace](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark).

| Model | Paper | Year | # Params (M) | GFLOPs | Model checkpoints | TensorBoard logs |
| --- | --- | --- | --- | --- | --- | --- |
| BIT | [Chen et al.](https://doi.org/10.1109/TGRS.2021.3095166) | 2022 | 3.50 | 10.88 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/BIT/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/BIT/pretrained_imagenet1K) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/BIT/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/BIT/pretrained_imagenet1K) |
| CGNet | [Han et al.](https://doi.org/10.1109/JSTARS.2023.3310208) | 2023 | 33.68 | 87.55 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/CGNet/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/CGNet/pretrained_imagenet1K) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/CGNet/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/CGNet/pretrained_imagenet1K) |
| ChangeFormerV6 | [Bandara and Patel](https://doi.org/10.1109/IGARSS46834.2022.9883686) | 2022 | 41.03 | 138.77 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/ChangeFormerV6/scratch) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/ChangeFormerV6/scratch) |
| ChangeViT | [Zhu et al.](https://doi.org/10.1016/j.patcog.2025.112539) | 2026 | 20.66 | 26.36 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/ChangeViT/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/ChangeViT/pretrained_imagenet1K) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/ChangeViT/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/ChangeViT/pretrained_imagenet1K) |
| CSSM | [Ghazaei et al.](https://doi.org/10.1109/LGRS.2025.3629303) | 2026 | 2.59 | 2.78 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/CSSM/scratch) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/CSSM/scratch) |
| HRNet SiamConc | [Sun et al.](https://doi.org/10.1109/CVPR.2019.00584) | 2019 | 21.48 | 9.55 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/HRNetChangeDetection/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/HRNetChangeDetection/pretrained_imagenet1K) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/HRNetChangeDetection/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/HRNetChangeDetection/pretrained_imagenet1K) |
| SiamCRNN | [Chen et al.](https://doi.org/10.1109/TGRS.2019.2956756) | 2020 | 28.51 | 65.49 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/SiamCRNN/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/SiamCRNN/pretrained_imagenet1K) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/SiamCRNN/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/SiamCRNN/pretrained_imagenet1K) |
| STANet | [Chen and Shi](https://doi.org/10.3390/rs12101662) | 2020 | 12.21 | 19.15 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/STANet/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/STANet/pretrained_imagenet1K) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/STANet/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/STANet/pretrained_imagenet1K) |
| TinyCD | [Codegoni et al.](https://doi.org/10.1007/s00521-022-08122-3) | 2023 | 0.29 | 1.46 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/TinyCD/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/TinyCD/pretrained_imagenet1K) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/TinyCD/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/TinyCD/pretrained_imagenet1K) |
| U-Net SiamConc | [Caye Daudt et al.](https://doi.org/10.1109/ICIP.2018.8451652) | 2018 | 40.35 | 19.37 | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/UnetChangeDetection/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/checkpoints/UnetChangeDetection/pretrained_imagenet1K) | [Scratch](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/UnetChangeDetection/scratch) • [Pre-trained](https://huggingface.co/bvlabs/FAIR-EO-CD-benchmark/tree/main/runs/UnetChangeDetection/pretrained_imagenet1K) |

## Performance

The tables below are generated with `scripts/make_tables.py` from `results/runs.csv`, which holds the test metrics of all runs. `results/manifest.csv` links every result to its MLflow run, seed and configuration, and to its checkpoint (with SHA-256) and log on Hugging Face and Zenodo.

Mean Intersection over Union (mIoU) for models trained from scratch. The best performance is indicated in bold, and the second-best is underlined.

| Dataset/Model | BIT | CGNet | ChangeFormerV6 | ChangeViT | CSSM | HRNet SiamConc | SiamCRNN | STANet | TinyCD | U-Net SiamConc | Average |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **BANDON** | 0.5205 | **0.5759** | 0.5373 | 0.5269 | 0.4881 | 0.4880 | 0.5217 | 0.4879 | 0.4873 | <ins>0.5724</ins> | 0.5206 |
| **CLCD** | 0.6843 | **0.7173** | 0.6527 | 0.6750 | 0.4631 | 0.6522 | <ins>0.6965</ins> | 0.6367 | 0.6544 | 0.6961 | 0.6528 |
| **DSIFN** | 0.6340 | **0.6941** | 0.6308 | 0.6345 | 0.6094 | 0.5982 | 0.6244 | 0.5952 | 0.6223 | <ins>0.6370</ins> | 0.6280 |
| **EGY-BCD** | 0.6464 | **0.6587** | <ins>0.6489</ins> | 0.5937 | 0.5582 | 0.6213 | 0.5903 | 0.5870 | 0.5694 | 0.6126 | 0.6087 |
| **LEVIR-CD+** | 0.6708 | **0.8306** | 0.7202 | 0.7688 | 0.6723 | 0.6953 | 0.7200 | 0.6430 | 0.7493 | <ins>0.7798</ins> | 0.7250 |
| **MSBC** | 0.5342 | 0.6113 | 0.5935 | 0.5906 | 0.5141 | 0.5765 | 0.5891 | 0.6055 | <ins>0.6267</ins> | **0.6542** | 0.5896 |
| **MSOSCD** | 0.5349 | 0.5362 | 0.4947 | 0.5266 | 0.5390 | 0.5105 | <ins>0.5396</ins> | 0.5076 | 0.4957 | **0.5628** | 0.5248 |
| **OMBRIA** | <ins>0.5615</ins> | 0.5427 | **0.6244** | 0.4998 | 0.5604 | 0.4638 | 0.5004 | 0.4609 | 0.5217 | 0.5062 | 0.5242 |
| **Season-varying CDD** | 0.8937 | **0.9486** | <ins>0.9395</ins> | 0.9143 | 0.7383 | 0.8573 | 0.9188 | 0.8359 | 0.8546 | 0.8966 | 0.8798 |
| **SYSU-CD** | 0.6925 | **0.7522** | 0.7223 | <ins>0.7500</ins> | 0.6907 | 0.6713 | 0.7227 | 0.6343 | 0.6947 | 0.7175 | 0.7048 |
| **Average** | 0.6373 | **0.6868** | 0.6564 | 0.6480 | 0.5834 | 0.6134 | 0.6423 | 0.5994 | 0.6276 | <ins>0.6635</ins> | |


Mean Intersection over Union (mIoU) for models with pre-trained backbones.

| Dataset/Model | BIT | CGNet | ChangeViT | HRNet SiamConc | SiamCRNN | STANet | TinyCD | U-Net SiamConc | Average |
|---|---|---|---|---|---|---|---|---|---|
| **BANDON** | 0.4874 | **0.6110** | 0.5750 | 0.4900 | 0.5261 | 0.4889 | 0.5344 | <ins>0.6075</ins> | 0.5400 |
| **CLCD** | 0.7090 | **0.7602** | 0.7438 | 0.7157 | 0.7235 | 0.4631 | 0.6760 | <ins>0.7510</ins> | 0.6928 |
| **DSIFN** | 0.7080 | 0.7368 | 0.7251 | 0.7141 | **0.7452** | 0.6920 | 0.6444 | <ins>0.7369</ins> | 0.7128 |
| **EGY-BCD** | 0.6415 | **0.6982** | 0.6278 | <ins>0.6869</ins> | 0.6816 | 0.6455 | 0.5894 | 0.6860 | 0.6571 |
| **LEVIR-CD+** | 0.7246 | **0.8439** | 0.8065 | 0.7822 | 0.7723 | 0.7457 | 0.7399 | <ins>0.8255</ins> | 0.7801 |
| **MSBC** | 0.5942 | 0.6036 | **0.6534** | 0.6068 | 0.6123 | 0.4636 | 0.5658 | <ins>0.6438</ins> | 0.5929 |
| **MSOSCD** | 0.5278 | 0.4941 | **0.5681** | 0.5218 | 0.5084 | 0.4431 | 0.4740 | <ins>0.5347</ins> | 0.5090 |
| **OMBRIA** | 0.5707 | 0.5441 | **0.6002** | 0.5145 | 0.5651 | 0.4104 | <ins>0.5741</ins> | 0.5689 | 0.5435 |
| **Season-varying CDD** | 0.8933 | **0.9472** | 0.9232 | 0.9242 | 0.9314 | 0.8942 | 0.8475 | <ins>0.9392</ins> | 0.9125 |
| **SYSU-CD** | 0.7132 | 0.7500 | **0.7645** | 0.7144 | 0.7539 | 0.6747 | 0.7366 | <ins>0.7563</ins> | 0.7330 |
| **Average** | 0.6570 | <ins>0.6989</ins> | 0.6988 | 0.6671 | 0.6820 | 0.5921 | 0.6382 | **0.7050** | |

## Citation

If you use this benchmark or code in your research, please cite our paper:

```bibtex
@misc{tomanič2026comprehensivetrustworthybenchmarkai,
      title={A comprehensive and trustworthy benchmark of AI methods for change detection in Earth observation}, 
      author={Tadej Tomanič and Alice Baudhuin and Jan Sotošek and Jure Brence and Panče Panov and Nikola Simidjievski and Dragi Kocev},
      year={2026},
      eprint={2608.28247},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.28247}, 
}