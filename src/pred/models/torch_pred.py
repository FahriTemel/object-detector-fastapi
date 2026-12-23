from pathlib import Path

import torch
from torchvision import transforms

MODEL_PATH = Path(__file__).parent / "detector.pth"

# Eğitimde LabelEncoder'ın kullandığı sıra
LABELS = ["Faces", "Motorbikes", "airplanes"]

# Eğitimdeki ön işlemler
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Model GPU'da eğitildi, burada CPU'da çalışıyor
model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
model.eval()


def torch_predict(img):
    input_batch = transform(img).unsqueeze(0)
    with torch.no_grad():
        output = model(input_batch)
    probabilities = torch.softmax(output, dim=1)[0]
    index = probabilities.argmax().item()
    return LABELS[index], probabilities[index].item()
