# api/inference.py
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import torch
import torchvision.transforms as transforms
import io
from torchvision.models import resnet18
from config import Config
import os

app = FastAPI()
app.mount("/static", StaticFiles(directory="frontend"), name="static")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# تحميل الموديل (استخدم الموديل اللي عايزه)
model = resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 8)
model.load_state_dict(torch.load("cnn_food_model.pth", map_location=DEVICE))  # أو food_quality_model.pth
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# الفئات الأساسية
CLASS_NAMES_AR = [
    "خبز طازج", "ألبان طازجة", "فواكه طازجة", "خضروات طازجة",
    "خبز متعفن", "ألبان متعفنة", "فواكه فاسدة", "خضروات فاسدة"
]

# قاموس لأنواع الفواكه (أضف اللي عندك)
FRUIT_TYPES = {
    "apple": "تفاح",
    "banana": "موز",
    "orange": "برتقال",
    "grape": "عنب",
    "mango": "مانجو",
    "strawberry": "فراولة",
    "guava": "جوافة",
    "pomegranate": "رمان",
    "lemon": "ليمون",
    "kiwi": "كيوي",
    "pineapple": "أناناس",
    "watermelon": "بطيخ"
}

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # قراءة اسم الصورة
    filename = file.filename.lower()

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)
        pred_idx = pred.item()

    base_class = CLASS_NAMES_AR[pred_idx]

    # لو التنبؤ فواكه طازجة أو فاسدة، نستخرج النوع من اسم الصورة
    if "فواكه" in base_class:
        found_fruit = "غير معروف"
        for en, ar in FRUIT_TYPES.items():
            if en in filename:
                found_fruit = ar
                break

        state = "طازج" if "طازجة" in base_class else "فاسد"
        final_class = f"{found_fruit} {state}"

    else:
        final_class = base_class

    return {
        "class": final_class,
        "confidence": f"{conf.item()*100:.2f}%",
        "original_prediction": base_class  # اختياري للديباج
    }