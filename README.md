# CIFAR-10 Image Classification Pipeline

PyTorch와 YAML 설정 기반으로 CIFAR-10 이미지를 분류하는 모듈형 딥러닝 학습 파이프라인입니다.

## Project Structure

project/
├── configs/
│   ├── default.yaml
│   └── resnet18.yaml
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── outputs/
│   ├── best_model.pt
│   └── metrics.json
└── README.md

## How to Run

# Baseline (SimpleCNN)
python -m src.train --config configs/default.yaml

# Comparison (ResNet18)
python -m src.train --config configs/resnet18.yaml

## Experiments (5 Epochs)

| Model | Config | Best Test Accuracy | Final Test Loss | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `simple_cnn` | `configs/default.yaml` | `0.6753` (67.53%) | `1.0838` | Epoch 4 최고 성능 기록 |
| `resnet18` | `configs/resnet18.yaml` | `0.7414` (74.14%) | `0.7625` | Baseline 대비 +6.61%p 향상, 전 에폭 안정 상승 |