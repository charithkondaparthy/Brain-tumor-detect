# demo_gradio.py
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import gradio as gr
import torch.nn.functional as F

# -------- SETTINGS --------
MODEL_PATH = "model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# -------- LOAD MODEL (same arch as train script) --------
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
in_f = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_f, 4)  # ensure 4 classes OR change to len(classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# -------- class mapping (alphabetical order by folder names) --------
# Update this if train_model printed a different order
class_idx_to_label = {i: c for i, c in enumerate(["glioma_tumor","meningioma_tumor","no_tumor","pituitary_tumor"])}

# -------- transforms --------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -------- Grad-CAM --------
def generate_gradcam(model, img_tensor, target_layer):
    grads = []
    acts = []
    def forward_hook(m, i, o): acts.append(o.detach())
    def backward_hook(m, gi, go): grads.append(go[0].detach())

    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)

    out = model(img_tensor)
    pred = int(out.argmax(dim=1).item())
    model.zero_grad()
    out[0, pred].backward()

    g = grads[0]      # C,H,W
    a = acts[0]       # 1,C,H,W
    weights = g.mean(dim=(1,2))
    cam = torch.zeros(a.shape[2:], dtype=torch.float32).to(device)
    for i, w in enumerate(weights):
        cam += w * a[0, i, :, :]
    cam = F.relu(cam)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    h1.remove(); h2.remove()
    return cam.cpu().numpy(), pred

# pick target layer for MobileNetV3 small
target_layer = model.features[-1]

# -------- predict function for Gradio --------
def predict_and_explain(np_img):
    # np_img is HxWxC (RGB)
    img = Image.fromarray(np_img).convert("RGB")
    inp = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(inp)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        pred_label = class_idx_to_label[pred_idx]
        confidence = float(probs[pred_idx])

    # Grad-CAM
    cam, _ = generate_gradcam(model, inp, target_layer)
    orig = np.array(img)
    heatmap = cv2.resize(cam, (orig.shape[1], orig.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heat_col = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig, 0.6, heat_col, 0.4, 0)

    return f"{pred_label} ({confidence:.2f})", cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

# -------- Gradio UI --------
demo = gr.Interface(
    fn=predict_and_explain,
    inputs=gr.Image(type="numpy", label="Upload MRI (RGB)"),
    outputs=[gr.Textbox(label="Prediction"), gr.Image(label="Grad-CAM")],
    title="Transparent Brain Tumor Detection (Grad-CAM)",
    description="Uploads MRI -> predicts class and shows Grad-CAM overlay."
)

if __name__ == "__main__":
        demo.launch(server_name="127.0.0.1", server_port=7860)
