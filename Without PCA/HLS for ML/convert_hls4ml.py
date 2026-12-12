import numpy as np
import torch
import hls4ml

from har_torch import get_dataloaders
from train_mlp_torch import build_model


model = build_model()
model.load_state_dict(torch.load("har_mlp_torch.pt"))
model.eval()

train_dl, val_dl, test_dl, info = get_dataloaders(batch_size=64, seed=0)

x_list = []
y_list = []
for xb, yb in test_dl:
    x_list.append(xb.numpy())
    y_list.append(yb.numpy())
x_test = np.concatenate(x_list).astype(np.float32)
y_test = np.concatenate(y_list)

with torch.no_grad():
    torch_out = model(torch.from_numpy(x_test)).numpy()
torch_pred = np.argmax(torch_out, axis=1)
torch_acc = np.mean(torch_pred == y_test)

np.save("tb_input.npy", x_test[:100])
np.save("tb_output.npy", torch_out[:100])

config = hls4ml.utils.config_from_pytorch_model(
    model,
    input_shape=(561,),
    granularity="name",
    backend="Vitis",
    default_precision="ap_fixed<16,6>",
)
config["Model"]["Strategy"] = "Resource"
config["LayerName"]["_0"]["ReuseFactor"] = 187
config["LayerName"]["_2"]["ReuseFactor"] = 64
config["LayerName"]["_4"]["ReuseFactor"] = 32

hls_model = hls4ml.converters.convert_from_pytorch_model(
    model,
    hls_config=config,
    output_dir="hls_prj_har",
    project_name="myproject",
    input_data_tb="tb_input.npy",
    output_data_tb="tb_output.npy",
    backend="Vitis",
    part="xczu3eg-sfvc784-2-e",
    io_type="io_parallel",
    clock_period=10,
)

hls_model.compile()

hls_out = hls_model.predict(np.ascontiguousarray(x_test))
hls_out = np.array(hls_out).reshape(len(x_test), 6)
hls_pred = np.argmax(hls_out, axis=1)
hls_acc = np.mean(hls_pred == y_test)
agree = np.mean(hls_pred == torch_pred)

lines = []
lines.append("model: no-pca")
lines.append("test samples: " + str(len(y_test)))
lines.append("precision: ap_fixed<16,6>")
lines.append("pytorch float32 accuracy: " + str(round(torch_acc * 100, 2)) + " %")
lines.append("hls4ml 16-bit accuracy: " + str(round(hls_acc * 100, 2)) + " %")
lines.append("same prediction as pytorch: " + str(round(agree * 100, 2)) + " %")

for line in lines:
    print(line)

f = open("hls4ml_results.txt", "w")
f.write("\n".join(lines) + "\n")
f.close()

hls_model.write()
print("done, project in hls_prj_har")
