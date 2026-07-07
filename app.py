import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import gradio as gr

DEVICE = "cpu"

# ======== GANTI SESUAI KELAS ASLI DATASET KAMU (urutan harus sama seperti saat training) ========
NAMA_KELAS = ["Kucing", "Anjing", "Gajah", "Kuda", "Singa"]  # <-- sesuaikan!
NUM_CLASSES = len(NAMA_KELAS)


# ======== 1. Definisikan ulang arsitektur CNN Murni (harus identik dengan saat training) ========
class CNNMurni(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32 * 32, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.feature_extractor(x))


# ======== 2. Load kedua model ========
model_murni = CNNMurni(num_classes=NUM_CLASSES)
model_murni.load_state_dict(torch.load("model_murni.pth", map_location=DEVICE))
model_murni.eval()

model_resnet = models.resnet18(weights=None)
num_features = model_resnet.fc.in_features
model_resnet.fc = nn.Linear(num_features, NUM_CLASSES)
model_resnet.load_state_dict(torch.load("model_resnet.pth", map_location=DEVICE))
model_resnet.eval()

# ======== 3. Preprocessing (harus sama persis seperti saat training) ========
transform_pipeline = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def prediksi_satu_model(model, img_tensor):
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)[0]
    return {NAMA_KELAS[i]: float(probs[i]) for i in range(NUM_CLASSES)}


def bandingkan_model(img: Image.Image):
    if img is None:
        return None, None
    img = img.convert("RGB")
    img_tensor = transform_pipeline(img).unsqueeze(0).to(DEVICE)

    hasil_murni = prediksi_satu_model(model_murni, img_tensor)
    hasil_resnet = prediksi_satu_model(model_resnet, img_tensor)
    return hasil_murni, hasil_resnet


# Menghilangkan footer
css = """
footer {
    display: none !important;
}
"""

with gr.Blocks(
    title="Perbandingan CNN Murni vs ResNet-18",
) as demo:
    gr.Markdown("# 🐾 Klasifikasi Hewan: CNN Murni vs Transfer Learning (ResNet-18)")
    gr.Markdown(
        "Disini hanya bisa klasifikasi 5 hewan yaitu kucing, anjing, gajah, kuda, dan singa."
    )
    gr.Markdown(
        "Upload gambar hewan, lihat dan bandingkan hasil prediksi dari kedua model."
    )

    with gr.Row():
        input_img = gr.Image(type="pil", label="Upload Gambar")

    tombol = gr.Button("Prediksi & Bandingkan", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🔧 CNN Murni (Buatan Sendiri) ACC: 83.17%")
            output_murni = gr.Label(
                num_top_classes=NUM_CLASSES, label="Hasil CNN Murni"
            )
        with gr.Column():
            gr.Markdown("### 🚀 ResNet-18 (Transfer Learning) ACC: 93.65%")
            output_resnet = gr.Label(
                num_top_classes=NUM_CLASSES, label="Hasil ResNet-18"
            )

    tombol.click(
        fn=bandingkan_model, inputs=input_img, outputs=[output_murni, output_resnet]
    )

if __name__ == "__main__":
    demo.launch(css=css)
