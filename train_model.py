# train_model.py
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings("ignore")

# -------- PATHS & DEVICE --------
DATA_DIR = "dataset"
TRAIN_DIR = os.path.join(DATA_DIR, "Training")
TEST_DIR  = os.path.join(DATA_DIR, "Testing")
MODEL_PATH = "model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------- TRANSFORMS & DATA --------
train_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
test_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
test_ds  = datasets.ImageFolder(TEST_DIR, transform=test_tf)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=False)

print("Class mapping:", train_ds.class_to_idx)
print("Train batches:", len(train_loader), "Test batches:", len(test_loader))

# -------- MODEL (MobileNetV3 Small) --------
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
# freeze backbone
for p in model.parameters():
    p.requires_grad = False

in_f = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_f, len(train_ds.classes))  # number of classes
model = model.to(device)

# -------- LOSS & OPTIMIZER --------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier[3].parameters(), lr=1e-3)

# -------- TRAIN (quick demo-friendly) --------
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outs = model(imgs)
        loss = criterion(outs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds = outs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    print(f"Epoch [{epoch+1}/{num_epochs}] loss: {running_loss/len(train_loader):.4f} acc: {correct/total:.4f}")

# -------- EVALUATE --------
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        out = model(imgs)
        all_preds += out.argmax(dim=1).cpu().numpy().tolist()
        all_labels += labels.numpy().tolist()

print("\nClassification report:")
print(classification_report(all_labels, all_preds, target_names=train_ds.classes))

# -------- SAVE MODEL --------
torch.save(model.state_dict(), MODEL_PATH)
size = os.path.getsize(MODEL_PATH)
print(f"Model saved to {os.path.abspath(MODEL_PATH)} ({size} bytes)")


