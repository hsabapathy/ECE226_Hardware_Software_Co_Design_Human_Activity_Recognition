# Human Activity Recognition on an FPGA: Hardware/Software Co-Design (ECE 226)

A small multilayer perceptron (MLP) recognizes six human activities from smartphone sensor features. We trained it in PyTorch, converted it to C++ with [hls4ml](https://github.com/fastmachinelearning/hls4ml), and synthesized it for a Xilinx Zynq-7020 FPGA with Vitis HLS and Vivado 2024.2.

We built two versions:

| | Without PCA | With PCA |
|---|---|---|
| Network | 561 → 64 → 32 → 6 | 561 –PCA→ 32 → 64 → 32 → 6 |
| Inputs to the FPGA | all 561 features | 32 principal components (computed on the CPU) |
| Parameters | 38,246 | 4,390 |
| 1st-layer multiplications | 35,904 | 2,048 |
| Test accuracy (float32) | **94.37 %** | **89.79 %** |

The PCA front end keeps 82.5 % of the variance and shrinks the network about 9×, at a cost of about 4.6 points of accuracy. The PCA step is one affine map, `x_pca = W @ x_raw + b`, that also folds in the standardization. The CPU runs it, and the FPGA only sees the 32 components.

## Dataset

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones): 30 subjects wearing a waist-mounted smartphone, with 561 time- and frequency-domain features per 2.56 s window.

- **Classes (6):** walking, walking upstairs, walking downstairs, sitting, standing, laying
- **Split:** 7,352 training windows and 2,947 test windows, with subjects kept separate. We hold out 10 % of the training set (735 windows, seed 0) for validation and early stopping.
- **Normalization:** mean and standard deviation come from the remaining 6,617 training windows only.

The full dataset is in [`Dataset/UCI HAR Dataset/`](Dataset/UCI%20HAR%20Dataset). The two `.npz` files in `Dataset/` are caches that `load_har.py` creates.

## Repository layout

```
Dataset/                     UCI HAR data and cached arrays
Without PCA/
  ML/                        training code, trained model, accuracy reports
  HLS for ML/                hls4ml conversion script and generated HLS project files
  Vitis HLS/                 Vitis HLS C synthesis: source, testbench, csynth report, logs
  Vivado/                    Vivado post-synthesis utilization and power reports
With PCA/
  ML/                        training with PCA, accuracy-vs-components sweep, hls4ml conversion
  HLS for ML/                generated HLS project files for the 32-input model
```

### Files in `ML/`

| File | Purpose |
|---|---|
| `har_torch.py` | Loads UCI HAR as PyTorch DataLoaders, standardized. The `With PCA` version adds `pca_components=k`. |
| `train_mlp_torch.py` | Trains the MLP with Adam (lr 1e-3, batch 64), early stopping on validation accuracy with patience 8, and restores the best weights. Saves `har_mlp_torch*.pt`. |
| `pca_sweep.py` | (With PCA) Test accuracy against the number of PCA inputs, averaged over several seeds |
| `load_har.py` | (With PCA) Loads the raw inertial signals and the 561 features into NumPy arrays and caches them as `.npz` |
| `convert_hls4ml_pca.py` | (With PCA) Converts the 32-input model with hls4ml |
| `har_mlp_torch.pt` | Trained 561-input model, the one used for the hardware results below |
| `har_mlp_torch_pca32.pt`, `har_pca32_proj.npz` | Trained 32-input model and its PCA projection (`W`, `b`) |
| `training_log.txt`, `test_report.txt`, `confusion_matrix.csv`, `metrics.json` | (Without PCA) Results of the training run (seed 0) |

## Results: without PCA

### Accuracy (float32 PyTorch, seed 0)

Training stopped early at epoch 27. The best validation accuracy was 98.78 %, at epoch 19. On the test set:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Walking | 0.947 | 0.978 | 0.962 |
| Walking upstairs | 0.931 | 0.951 | 0.941 |
| Walking downstairs | 0.982 | 0.931 | 0.956 |
| Sitting | 0.937 | 0.902 | 0.919 |
| Standing | 0.879 | 0.942 | 0.909 |
| Laying | 1.000 | 0.955 | 0.977 |
| **Overall accuracy** | | | **0.9437** |

Most errors are sitting and standing confused with each other, and walking downstairs classed as walking upstairs. See [`test_report.txt`](Without%20PCA/ML/test_report.txt) for the confusion matrix.

### HLS settings (hls4ml)

- Precision `ap_fixed<16,6>`, `Resource` strategy, `io_parallel`
- Reuse factors 187 / 64 / 32 for the three dense layers
- Target clock 10 ns (100 MHz)

### Vitis HLS C synthesis (xc7z020-clg400-1)

| Metric | Value |
|---|---|
| Estimated clock | 7.235 ns (target 10 ns) |
| Latency | 298–301 cycles (≈ 3.0 µs) |
| Initiation interval | 187 cycles (1.87 µs, about 535 k inferences/s) |
| BRAM_18K | 104 / 280 (37 %) |
| DSP | 230 / 220 (**104 %**) |
| FF | 46,318 / 106,400 (43 %) |
| LUT | 32,785 / 53,200 (61 %) |

### Vivado post-synthesis (xc7z020-clg400-1)

| Resource | Used | Available | Utilization |
|---|---|---|---|
| Slice LUTs | 31,878 | 53,200 | 59.9 % |
| Slice registers | 35,662 | 106,400 | 33.5 % |
| Block RAM tiles | 30.5 | 140 | 21.8 % |
| DSPs | 220 | 220 | **100 %** |

The estimated on-chip power is **0.978 W**: 0.858 W dynamic and 0.119 W static, with medium confidence because it is a post-synthesis estimate.

The 561-input model uses every DSP on the Zynq-7020, and HLS estimated it would need more than the chip has. The first layer alone needs 35,904 multiplications. This is why we built the PCA version: with 32 inputs, the first layer needs about 17× fewer multiplications.

## Results: with PCA

| | |
|---|---|
| Components | 32 (82.5 % of variance), whitened |
| Test accuracy (float32) | 89.79 % |
| HLS settings | `ap_fixed<16,6>`, `Resource` strategy, reuse factor 16 on every layer, 10 ns clock |

The hls4ml project for this model is in [`With PCA/HLS for ML/`](With%20PCA/HLS%20for%20ML). Vitis HLS and Vivado reports for it are not in the repository yet.

## How to run

### Requirements

- Python 3 with `numpy` and `torch`. Add `hls4ml` for the conversion scripts.
- Vitis HLS and Vivado 2024.2 for synthesis. We ran them on the UCSD ieng6 servers.

### 1. Point the scripts at the dataset

The scripts look for the dataset at `data/UCI HAR Dataset` in specific folders. Create these links once from the repository root:

```bash
ln -s ../../Dataset "Without PCA/ML/data"
ln -s ../../Dataset "With PCA/ML/data"
ln -s ../Dataset    "With PCA/data"        # used by convert_hls4ml_pca.py
```

### 2. Train

```bash
cd "Without PCA/ML"
python train_mlp_torch.py                  # 561 -> 64 -> 32 -> 6, saves har_mlp_torch.pt

cd "../../With PCA/ML"
python train_mlp_torch.py --pca 32         # saves har_mlp_torch_pca32.pt and har_pca32_proj.npz
python pca_sweep.py --ks 0 64 32 16 8 --seeds 5   # accuracy vs number of PCA inputs
```

Training uses seed 0 by default and is reproducible: rerunning `Without PCA/ML/train_mlp_torch.py` produces the same `har_mlp_torch.pt` bit for bit.

### 3. Convert with hls4ml

```bash
cd "Without PCA/ML"
PYTHONPATH=. python "../HLS for ML/convert_hls4ml.py"    # writes hls_prj_har/

cd "../../With PCA/ML"
python convert_hls4ml_pca.py                            # writes hls_prj_har_pca32/
```

Each script compares the accuracy of the fixed-point hls4ml model with PyTorch on the full test set. It also writes the first 100 test samples as the C-simulation testbench (`tb_data/`).

### 4. Synthesize

Run the generated `build_prj.tcl` with Vitis HLS for C simulation and synthesis. Run `vivado_synth.tcl` with Vivado for utilization and power.

The hls4ml scripts default to `xczu3eg-sfvc784-2-e` (Zynq UltraScale+). The reported results above were synthesized for the **xc7z020-clg400-1** (Zynq-7020). Set `part` in the conversion script or `project.tcl` to match your board.
