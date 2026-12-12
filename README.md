# Human Activity Recognition on an FPGA: Hardware/Software Co-Design (ECE 226 Final Project)

A small multilayer perceptron (MLP) recognizes six human activities from smartphone sensor features. We trained it in PyTorch, converted it to C++ with [hls4ml](https://github.com/fastmachinelearning/hls4ml), and synthesized it with Vitis HLS and Vivado 2024.2 for two FPGAs: the Zynq-7020 (PYNQ-Z2 board) and the Zynq UltraScale+ ZU3EG (AUP-ZU3 board). We compared both designs with an Apple M4 CPU.

We built two versions:

| | Without PCA | With PCA |
|---|---|---|
| Network | 561 → 64 → 32 → 6 | 561→ PCA→ 32 → 64 → 32 → 6 |
| Inputs to the FPGA | all 561 features | 32 principal components (computed on the CPU) |
| Parameters | 38,246 | 4,390 |
| 1st-layer multiplications | 35,904 | 2,048 |
| Reuse factors (per layer) | 187 / 64 / 32 | 16 / 16 / 16 |
| Test accuracy (float32) | **94.37 %** | **89.79 %** |

The PCA keeps 82.5 % of the variance and shrinks the network about 9×. The PCA step is one affine map, `x_pca = W @ x_raw + b`, that also folds in the standardization. The CPU runs it, and the FPGA only sees the 32 components.


## Dataset

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones): 30 subjects wearing a waist-mounted smartphone, with 561 time-domain and frequency-domain features per 2.56 s window.

- **Classes (6):** walking, walking upstairs, walking downstairs, sitting, standing, laying
- **Split:** 7,352 training windows and 2,947 test windows, with subjects kept separate. We hold out 10 % of the training set (735 windows, seed 0) for validation and early stopping.
- **Normalization:** mean and standard deviation come from the remaining 6,617 training windows only.

The full dataset is in [`Dataset/UCI HAR Dataset/`](Dataset/UCI%20HAR%20Dataset). Here, the two `.npz` files in `Dataset/` are caches that `load_har.py` creates.

## Repository structure

```
Dataset/                        
Without PCA/
  ML/                          training code, trained model, accuracy reports
  HLS for ML/                  hls4ml conversion script and generated HLS project
  Vitis HLS/
    scripts/                   
    Pynq/                      source, testbench, csynth report, logs, RTL for the Zynq-7020
    AUP-ZU3/                   source, testbench, csynth report, logs, RTL for the ZU3EG
  Vivado Reports/
    Pynq/                      reports for the Zynq-7020
    AUP-ZU3/                   reports for the ZU3EG
With PCA/
  ML/                          training with PCA, saved projection, PCA sweep and its results
  HLS for ML/                  hls4ml conversion script and generated HLS project (32 inputs)
  Vitis HLS/                   same layout as Without PCA
  Vivado Reports/              same layout as Without PCA
cpu_benchmark/
  scripts/cpu_power_report.py  CPU latency, power and energy measurement
  results/cpu_report.txt       CPU results on the Apple M4
```

## How to run

### Requirements

- Python 3 with `numpy` and `torch`. Add `hls4ml` for the conversion scripts.
- Vitis HLS and Vivado 2024.2 for synthesis.
- macOS for the CPU power measurement.

### 1. Point the scripts at the dataset

The scripts look for the dataset in a `data/UCI HAR Dataset` folder. Create these links once from the repository root:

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
python train_mlp_torch.py --pca 32         
python pca_sweep.py                        # accuracy vs number of PCA inputs (8 to 64, 5 seeds)
```

Training uses seed 0 by default and is reproducible. The PCA projection is saved in `har_pca32_proj.npz` and reused at conversion time.

### 3. Convert with hls4ml

```bash
cd "Without PCA/ML"
PYTHONPATH=. python "../HLS for ML/convert_hls4ml.py"

cd "../../With PCA/ML"
python "../HLS for ML/convert_hls4ml_pca.py"
```

Each script compares the accuracy of the hls4ml model with PyTorch on the test set. It also writes the first 100 test samples as the testbench (`tb_data/`).

### 4. Synthesize with Vitis HLS

Each board folder under `Vitis HLS/` has a Makefile and the scripts which are used by the Makefile are present under `Vitis HLS/` and `scripts/`:

```bash
cd "With PCA/Vitis HLS/Pynq"
make test
make HLS
make report                   

cd "../AUP-ZU3"
make test
make HLS
make report TARGET=zu3                 
```

`make test` runs the C++ testbench, and `make report` runs C synthesis and copies `myproject_csynth.rpt` into the folder.

### 5. Vivado utilization, timing and power

Synthesize the generated RTL out of context in Vivado with a 10 ns clock, then run `report_utilization`, `report_timing_summary` and `report_power`. The reports for all four designs are in `Vivado Reports/`.

### 6. CPU benchmark

```bash
sudo powermetrics --samplers cpu_power -i 1000
python cpu_benchmark/scripts/cpu_power_report.py
```

The script measures batch-1 and full-batch latency, records 15 s idle and 20 s of inference per configuration, and writes `cpu_benchmark/results/cpu_report.txt`.

## Acknowledgement:
We used an Claude AI to help with the formatting of this README file.
