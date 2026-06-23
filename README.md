# BC-DETR: Boundary-Context Enhanced Detection Transformer for PCB Micro-Defect Inspection

This repository provides an anonymized implementation package for **BC-DETR**, a Boundary-Context Enhanced Detection Transformer for printed circuit board (PCB) micro-defect inspection.

BC-DETR is designed to address three representation challenges in PCB automated optical inspection:

- weak boundary degradation in topology-sensitive micro-defects;
- context-consistent background interference from normal PCB structures;
- semantic--spatial mismatch during cross-scale feature aggregation.

## Repository Structure

```text
BC-DETR/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   └── BC-DETR.yaml
├── bcdetr/
│   ├── __init__.py
│   ├── bme.py
│   ├── gcda.py
│   └── dcf.py
├── data/
│   ├── pcbind.yaml
│   ├── hripcb.yaml
│   └── deeppcb.yaml
└── weights/
    ├── BC-DETR_PCB-IND.pt
    ├── BC-DETR_HRIPCB.pt
    └── BC-DETR_DeepPCB.pt
```

## Core Modules

The three core modules are implemented in:

```text
bcdetr/bme.py
bcdetr/gcda.py
bcdetr/dcf.py
```

They correspond to:

- **BME**: Boundary-aware Micro-defect Enhancement;
- **GCDA**: Gated Context-guided Defect Attention;
- **DCF**: Defect-aware Cross-scale Fusion.

The custom module names used in the model YAML are:

```text
BME
GCDA
DCF
```

Depending on the Ultralytics version, these custom modules may need to be registered in the model parser before training or validation.

## Environment

Recommended environment:

```text
Python: 3.10
CUDA: 12.1
PyTorch: 2.5.1
Ultralytics: see requirements.txt
```

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Dataset Configuration

Dataset configuration templates are provided in:

```text
data/
```

Please update the dataset paths in these YAML files according to your local directory structure.

Expected YOLO-format dataset organization:

```text
dataset_root/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

## Model Configuration

The model configuration file is:

```text
configs/BC-DETR.yaml
```

For datasets with different numbers of classes, update the `nc` field in `configs/BC-DETR.yaml` and the corresponding dataset YAML file.

## Training

Example command:

```bash
yolo detect train model=configs/BC-DETR.yaml data=data/pcbind.yaml imgsz=640 epochs=300 batch=8
```

For other PCB benchmarks, replace the dataset configuration file accordingly:

```bash
yolo detect train model=configs/BC-DETR.yaml data=data/hripcb.yaml imgsz=640 epochs=300 batch=8
```

```bash
yolo detect train model=configs/BC-DETR.yaml data=data/deeppcb.yaml imgsz=640 epochs=300 batch=8
```

## Validation

Examples:

```bash
yolo detect val model=weights/BC-DETR_PCB-IND.pt data=data/pcbind.yaml imgsz=640 batch=1
```

```bash
yolo detect val model=weights/BC-DETR_HRIPCB.pt data=data/hripcb.yaml imgsz=640 batch=1
```

```bash
yolo detect val model=weights/BC-DETR_DeepPCB.pt data=data/deeppcb.yaml imgsz=640 batch=1
```

## Reported Results

| Dataset | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|
| PCB-IND | 84.9 | 64.6 |
| HRIPCB | 95.0 | 50.9 |
| DeepPCB | 98.8 | 70.9 |

## Industrial Side-Stream Validation

A workstation-side side-stream validation was conducted in an industrial AOI environment.

In this validation mode, the native AOI system remained responsible for board scanning, candidate-region generation, and ROI image export. BC-DETR processed AOI-exported candidate ROI images on an external laptop workstation as a non-invasive auxiliary verification module.

The validation did not modify:

- the original AOI software;
- PLC communication;
- database interaction;
- alarm logic;
- rejection mechanism.

The side-stream prototype achieved an average workstation-side processing throughput of 47 FPS under FP16 inference over 371 AOI-exported candidate ROI images.

## Notes for Anonymous Review

This repository is prepared for anonymous review. Author names, institutional information, repository owner information, dataset release links, and citation information are intentionally omitted in this version.

The complete public release will include finalized repository information, dataset links, trained-weight links, and citation information after the review process.

## License

Please check the `LICENSE` file before using this repository.
