import io
import json
import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from PIL import Image, ImageOps
from torchvision import models, transforms


app = FastAPI()

# Load the dish names and the trained model once, when the server starts
classes = json.load(open("models/classes_20class.json"))

model = models.mobilenet_v2()
model.classifier[1] = nn.Linear(model.last_channel, len(classes))
model.load_state_dict(torch.load("models/food_model_20class.pt", map_location="cpu"))
model.eval()

# Must match the test-time transforms used in Colab
preprocess = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@app.get("/health")
def health():
    return {"status": "OK"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read()))
    image = ImageOps.exif_transpose(image).convert("RGB")
    x = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    top = probs.topk(3)
    return {
        "predictions": [
            {"food": classes[i], "confidence": round(p, 3)}
            for p, i in zip(top.values.tolist(), top.indices.tolist())
        ]
    }