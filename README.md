# Human Activity Recognition on an FPGA: Hardware/Software Co-Design (ECE 226 Final Project)

A small multilayer perceptron (MLP) recognizes six human activities from smartphone sensor features. We trained it in PyTorch, converted it to C++ with [hls4ml](https://github.com/fastmachinelearning/hls4ml), and synthesized it on an FPGA with Vitis HLS and Vivado 2024.2.

We built two versions:

| | Without PCA | With PCA |
|---|---|---|
| Network | 561 → 64 → 32 → 6 | 561 –PCA→ 32 → 64 → 32 → 6 |
| Inputs to the FPGA | all 561 features | 32 principal components (computed on the CPU) |
| Parameters | 38,246 | 4,390 |
| 1st-layer multiplications | 35,904 | 2,048 |
| Test accuracy (float32) | **94.37 %** | **89.79 %** |

The PCA keeps 82.5 % of the variance and shrinks the network about 9×. The PCA step is one affine map, `x_pca = W @ x_raw + b`, that also folds in the standardization. The CPU runs it, and the FPGA only sees the 32 components.

## Dataset

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones): 30 subjects wearing a waist-mounted smartphone, with 561 time- and frequency-domain features per 2.56 s window.

- **Classes (6):** walking, walking upstairs, walking downstairs, sitting, standing, laying
- **Split:** 7,352 training windows and 2,947 test windows, with subjects kept separate. We hold out 10 % of the training set (735 windows, seed 0) for validation and early stopping.
- **Normalization:** mean and standard deviation come from the remaining 6,617 training windows only.

The full dataset is in [`Dataset/UCI HAR Dataset/`](Dataset/UCI%20HAR%20Dataset). Here, the two `.npz` files in `Dataset/` are caches that `load_har.py` creates.

## Repository structure

```
Dataset/                     UCI HAR data and cached arrays
Without PCA/
  ML/                        training code, trained model, accuracy reports
  HLS for ML/                hls4ml conversion script and generated HLS project files
  Vitis HLS/                 Vitis HLS C synthesis: source, testbench, report, logs
  Vivado/                    Vivado post-synthesis utilization and power reports
With PCA/
  ML/                        training with PCA, hls4ml conversion
  HLS for ML/                generated HLS project files for the 32-input model
```

## How to run

### Requirements

- Python 3 with `numpy` and `torch`. Add `hls4ml` for the conversion scripts.
- Vitis HLS and Vivado 2024.2 for synthesis. 

### 1. Point the scripts at the dataset

The dataset is in the `data/UCI HAR Dataset` folder. Create these links once from the repository root:

```bash
ln -s ../../Dataset "Without PCA/ML/data"
ln -s ../../Dataset "With PCA/ML/data"
ln -s ../Dataset    "With PCA/data"       
```

### 2. Train

```bash
cd "Without PCA/ML"
python train_mlp_torch.py                  # 561 -> 64 -> 32 -> 6, saves har_mlp_torch.pt

cd "../../With PCA/ML"
python train_mlp_torch.py --pca 32         # saves har_mlp_torch_pca32.pt and har_pca32_proj.npz
python pca_sweep.py --ks 0 64 32 16 8 --seeds 5   # accuracy vs number of PCA inputs
```

Training uses seed 0 by default and is reproducible.

### 3. Convert with hls4ml

```bash
cd "Without PCA/ML"
PYTHONPATH=. python "../HLS for ML/convert_hls4ml.py" 

cd "../../With PCA/ML"
python convert_hls4ml_pca.py                   
```

Each script compares the accuracy of the hls4ml model with PyTorch on the test set. It also writes the first 100 test samples as the testbench (`tb_data/`).

### 4. Synthesize

Run the generated `build_prj.tcl` with Vitis HLS for C simulation and synthesis. Run `vivado_synth.tcl` with Vivado for utilization and power.

The hls4ml scripts default to `xczu3eg-sfvc784-2-e` (Zynq UltraScale+). The reported results above were synthesized for the **xc7z020-clg400-1** (Zynq-7020). 