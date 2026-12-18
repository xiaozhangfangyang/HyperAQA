# HyperAQA

Code for **[FineSkiing: A Fine-Grained Deduction-Annotated Benchmark for Skiing Action Quality Assessment](https://github.com/xiaozhangfangyang/FineSkiing)**.

[For noncommercial academic research only.](LICENSE)

## Results

| Model | Execution SRCC | Execution Rℓ₂ | Final SRCC | Final Rℓ₂ |
| --- | ---: | ---: | ---: | ---: |
| HyperAQA-V | 0.8356 | 1.4919 | 0.9302 | 0.9028 |
| HyperAQA-VL | 0.8406 | 1.4585 | 0.9336 | 0.8838 |

## Setup

```bash
python -m pip install -r requirements.txt
```

## Data and weights

- Raw video frames (`FineSkiing_frames.zip`) · [Baidu Netdisk](https://pan.baidu.com/s/1D08LqU0x8xPpdgRkAMxoeg?pwd=cnbk) · Extraction code `cnbk`
- Precomputed features and labels (`FineSkiing.npz`) · [Baidu Netdisk](https://pan.baidu.com/s/1IaI8ZhfQY-xqiDTcWfx5Qg?pwd=wu63) · Extraction code `wu63`
- HyperAQA-V and HyperAQA-VL weights (`weights.zip`) · [Baidu Netdisk](https://pan.baidu.com/s/1w97QYxDq9RSpju0itywIrQ?pwd=yg98) · Extraction code `yg98`

Place `FineSkiing.npz` in the repository root and extract `weights.zip` there.
Training and evaluation use precomputed features and require no raw frames.

## Train

```bash
python train.py V runs/HyperAQA-V.pt
python train.py VL runs/HyperAQA-VL.pt
```

## Evaluate

```bash
python evaluate.py weights/HyperAQA-V.pt
python evaluate.py weights/HyperAQA-VL.pt
```
