# explain_model.py
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

# -------------------------
# CONFIGURATION
# -------------------------
MODEL_PATH = "model.pth"  # Path to trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Define class names in same order as your training folder
class_names = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

# -------------------------
# LOAD MODEL
# -------------------------
model = models.mobilenet_v3_small(weights=None)
in_f = model.classifier[3].in_features
model.classifier[3] = torch.nn.Linear(in_f, len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# -------------------------
# SELECT TEST IMAGE
# -------------------------
# 👇 change this to one image from your dataset folder
image_path = "Dataset/Training/glioma_tumor/gg (2).jpg"
assert os.path.exists(image_path), f"❌ Image not found: {image_path}"

# -------------------------
# PREPROCESS IMAGE
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

img = Image.open(image_path).convert('RGB')
inp = transform(img).unsqueeze(0).to(device)
img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# -------------------------
# GRAD-CAM SETUP
# -------------------------
target_layer = model.features[-1]
gradients = None
activations = None

def save_gradient(grad):
    global gradients
    gradients = grad

def forward_hook(module, input, output):
    global activations
    activations = output
    output.register_hook(save_gradient)

target_layer.register_forward_hook(forward_hook)

# -------------------------
# FORWARD PASS
# -------------------------
output = model(inp)
pred_idx = torch.argmax(output).item()
pred_class = class_names[pred_idx]
print(f"\n🧩 Predicted Tumor Type: {pred_class}")

# -------------------------
# BACKWARD PASS (Grad-CAM)
# -------------------------
model.zero_grad()
score = output[0, pred_idx]
score.backward()

grad = gradients[0].cpu().data.numpy()
act = activations[0].cpu().data.numpy()
weights = np.mean(grad, axis=(1, 2))
cam = np.zeros(act.shape[1:], dtype=np.float32)

for i, w in enumerate(weights):
    cam += w * act[i, :, :]

cam = np.maximum(cam, 0)
cam = cv2.resize(cam, (img_cv.shape[1], img_cv.shape[0]))
cam = cam - np.min(cam)
cam = cam / np.max(cam)

heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(img_cv, 0.6, heatmap, 0.4, 0)

# -------------------------
# SHOW RESULTS
# -------------------------
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
plt.title("Original Image")

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
plt.title("Grad-CAM Heatmap")

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title(f"Predicted: {pred_class}")

plt.tight_layout()
plt.show()
