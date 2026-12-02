from pathlib import Path

import numpy as np
import torch
from torch import nn
import hls4ml


data_folder = Path(__file__).resolve().parent.parent / "data" / "UCI HAR Dataset"

x_raw = np.loadtxt(data_folder / "test" / "X_test.txt", dtype=np.float32)
y_test = np.loadtxt(data_folder / "test" / "y_test.txt", dtype=np.int64) - 1

proj = np.load("har_pca32_proj.npz")
W = proj["W"]
b = proj["b"]
x_test = (x_raw @ W.T + b).astype(np.float32)

print("test samples:", x_test.shape)
print("input min/max:", x_test.min(), x_test.max())


model = nn.Sequential(
    nn.Linear(32, 64), nn.ReLU(),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 6),
)
model.load_state_dict(torch.load("har_mlp_torch_pca32.pt"))
model.eval()

with torch.no_grad():
    torch_out = model(torch.from_numpy(x_test)).numpy()
torch_pred = np.argmax(torch_out, axis=1)
torch_acc = np.mean(torch_pred == y_test)
print("PyTorch float32 accuracy:", round(torch_acc * 100, 2), "%")

np.save("tb_input.npy", x_test[:100])
np.save("tb_output.npy", torch_out[:100])


part = "xczu3eg-sfvc784-2-e"
precision = "ap_fixed<16,6>"

config = hls4ml.utils.config_from_pytorch_model(
    model,
    input_shape=(32,),
    granularity="name",
    backend="Vitis",
    default_precision=precision,
)
config["Model"]["Strategy"] = "Resource"
config["LayerName"]["_0"]["ReuseFactor"] = 16
config["LayerName"]["_2"]["ReuseFactor"] = 16
config["LayerName"]["_4"]["ReuseFactor"] = 16

hls_model = hls4ml.converters.convert_from_pytorch_model(
    model,
    hls_config=config,
    output_dir="hls_prj_har_pca32",
    project_name="myproject",
    input_data_tb="tb_input.npy",
    output_data_tb="tb_output.npy",
    backend="Vitis",
    part=part,
    io_type="io_parallel",
    clock_period=10,
)

hls_model.compile()

hls_out = hls_model.predict(np.ascontiguousarray(x_test))
hls_out = np.array(hls_out).reshape(len(x_test), 6)
hls_pred = np.argmax(hls_out, axis=1)
hls_acc = np.mean(hls_pred == y_test)
agree = np.mean(hls_pred == torch_pred)

print("")
print("PyTorch float32 accuracy:", round(torch_acc * 100, 2), "%")
print("hls4ml", precision, "accuracy:", round(hls_acc * 100, 2), "%")
print("Prediction agreement with PyTorch:", round(agree * 100, 2), "%")
print("Max abs difference in outputs:", np.max(np.abs(hls_out - torch_out)))

hls_model.write()
print("HLS project ready in folder: hls_prj_har_pca32")
