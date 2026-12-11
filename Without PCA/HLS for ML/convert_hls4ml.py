import numpy as np
import torch
import hls4ml

from har_torch import get_dataloaders
from train_mlp_torch import build_model


model = build_model()
model.load_state_dict(torch.load("har_mlp_torch.pt"))
model.eval()

train_dl, val_dl, test_dl, _ = get_dataloaders(batch_size=64, seed=0)

x_list = []
y_list = []
for xb, yb in test_dl:
    x_list.append(xb.numpy())
    y_list.append(yb.numpy())
x_test = np.concatenate(x_list).astype(np.float32)
y_test = np.concatenate(y_list)

print("test samples:", x_test.shape)
print("input min/max:", x_test.min(), x_test.max())

with torch.no_grad():
    torch_out = model(torch.from_numpy(x_test)).numpy()
torch_pred = np.argmax(torch_out, axis=1)
torch_acc = np.mean(torch_pred == y_test)
print("PyTorch float32 accuracy:", torch_acc)


np.save("tb_input.npy", x_test[:100])
np.save("tb_output.npy", torch_out[:100])

part = "xczu3eg-sfvc784-2-e"
precision = "ap_fixed<16,6>"

config = hls4ml.utils.config_from_pytorch_model(
    model,
    input_shape=(561,),
    granularity="name",
    backend="Vitis",
    default_precision=precision,
)
config["Model"]["Strategy"] = "Resource"
config["LayerName"]["_0"]["ReuseFactor"] = 187
config["LayerName"]["_2"]["ReuseFactor"] = 64
config["LayerName"]["_4"]["ReuseFactor"] = 32

print(config)

hls_model = hls4ml.converters.convert_from_pytorch_model(
    model,
    hls_config=config,
    output_dir="hls_prj_har",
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
print("HLS project ready in folder: hls_prj_har")
