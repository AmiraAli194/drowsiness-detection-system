"""Train the eye CNN (optional: eye_cnn.onnx is already included).

Run:  python train.py
It downloads the MRL Eye Dataset (about 340 MB) from the official MRL site, trains, tests on people
the model never saw, and saves my_eye_cnn.onnx. (Rename it to eye_cnn.onnx to use it in detect.py.)
Options:  --cap 300 --epochs 3   (smaller and faster, for a quick try)
"""
import argparse, io, os, random, re, urllib.request, zipfile
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

URL = "http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"
parser = argparse.ArgumentParser()
parser.add_argument("--cap", type=int, default=1000, help="max images per person per class")
parser.add_argument("--epochs", type=int, default=8)
args = parser.parse_args()
random.seed(0); np.random.seed(0); torch.manual_seed(0)

# ---- 1. Get the data ----
if not os.path.exists("mrlEyes_2018_01.zip"):
    print("Downloading the dataset...")
    urllib.request.urlretrieve(URL, "mrlEyes_2018_01.zip")
zf = zipfile.ZipFile("mrlEyes_2018_01.zip")
# file names look like s0001_00123_0_1_1_0_1_01.png : person = s0001, eye state = 5th number (0 closed, 1 open)
pattern = re.compile(r"s(\d+)_\d+_\d_\d_(\d)_\d_\d_\d+\.png")
files = {}                                    # (person, state) -> list of file names
for name in zf.namelist():
    m = pattern.fullmatch(name.split("/")[-1])
    if m:
        files.setdefault((int(m.group(1)), int(m.group(2))), []).append(name)

images, labels, people = [], [], []
for (person, state), names in sorted(files.items()):
    random.shuffle(names)
    for name in names[:args.cap]:             # same number of images from each person, so no one dominates
        img = Image.open(io.BytesIO(zf.read(name))).convert("L").resize((64, 64))
        images.append(np.asarray(img)); labels.append(state); people.append(person)
images = torch.tensor(np.stack(images), dtype=torch.float32).div(255).unsqueeze(1)   # (N, 1, 64, 64)
labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)                       # 1 = open, 0 = closed
people = np.array(people)

# ---- 2. Split by PERSON (not by image), so the test shows how it does on new people ----
ids = sorted(set(people.tolist()))
both = [p for p in ids if 0 < labels[people == p].mean() < 1]     # people that have open AND closed images
random.shuffle(both)
test_people, val_people = both[:5], both[5:10]
is_test, is_val = np.isin(people, test_people), np.isin(people, val_people)
is_train = ~(is_test | is_val)
x_train, y_train = images[is_train], labels[is_train]
x_val, y_val = images[is_val], labels[is_val]
x_test, y_test = images[is_test], labels[is_test]
print("train", len(x_train), "validation", len(x_val), "test", len(x_test))

# ---- 3. The CNN: 3 conv blocks, then a small decision part ----
def block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))

model = nn.Sequential(block(1, 16), block(16, 32), block(32, 64),      # 64x64 -> 8x8, finds patterns
                      nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
                      nn.Dropout(0.5),                                  # helps against memorizing
                      nn.Linear(128, 1))                                # one number (logit): high = open
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def accuracy(x, y):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x[i:i + 512]) for i in range(0, len(x), 512)]) > 0   # logit > 0 means P(open) > 0.5
    return (pred.float() == y).float().mean().item()

# ---- 4. Train: show the images in small batches, fix the mistakes, repeat ----
best_acc, best_weights = 0, None
for epoch in range(1, args.epochs + 1):
    model.train()
    order = torch.randperm(len(x_train))
    for i in range(0, len(order), 128):
        batch = order[i:i + 128]
        x = x_train[batch]
        x = (x * (1 + 0.4 * (torch.rand(len(x), 1, 1, 1) - 0.5)) + 0.2 * (torch.rand(len(x), 1, 1, 1) - 0.5)).clamp(0, 1)  # random brightness/contrast
        loss = loss_fn(model(x), y_train[batch])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    val_acc = accuracy(x_val, y_val)
    print(f"epoch {epoch}/{args.epochs}  loss {loss.item():.3f}  validation accuracy {val_acc:.3f}")
    if val_acc > best_acc:                                              # keep the best epoch (chosen on validation people)
        best_acc = val_acc
        best_weights = {k: v.clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_weights)

# ---- 5. Final exam on the test people (looked at once, at the end) ----
print(f"TEST accuracy on {len(test_people)} new people: {accuracy(x_test, y_test):.3f}")

# ---- 6. Save for detect.py ----
model.eval()
torch.onnx.export(model, torch.zeros(1, 1, 64, 64), "my_eye_cnn.onnx", input_names=["x"],
                  output_names=["logit"], dynamic_axes={"x": {0: "b"}}, opset_version=17, dynamo=False)
print("Saved my_eye_cnn.onnx")
