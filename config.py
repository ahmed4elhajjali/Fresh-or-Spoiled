# config.py
import torch
import os

class Config:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DATA_PATH = "data"
    IMAGE_SIZE = 224
    BATCH_SIZE = 16
    LR = 0.001
    EPOCHS = 40
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # أسماء الموديلات الصحيحة اللي موجودة عندك فعليًا
    CNN_MODEL_PATH = os.path.join(BASE_DIR, "cnn_food_model.pth")      # الموديل الأساسي
    VIT_MODEL_PATH = os.path.join(BASE_DIR, "food_quality_model.pth")  # الموديل التاني (لو ViT أو CNN تاني)

    # عدد الفئات الأساسي (8 فئات من المجلدات)
    NUM_CLASSES = 8

    # أسماء الفئات بالعربي حسب ترتيب ImageFolder اللي ظهر في التدريب
    CLASS_NAMES_AR = [
        "خبز طازج",           # fresh_bread
        "ألبان طازجة",         # fresh_dairy
        "فواكه طازجة",         # fresh_fruits
        "خضروات طازجة",       # fresh_vegetables
        "خبز متعفن",           # spoiled_bread
        "ألبان متعفنة",       # spoiled_dairy
        "فواكه فاسدة",         # spoiled_fruits
        "خضروات فاسدة"        # spoiled_vegetables
    ]

    # لو عايز تضيف fine-grained لاحقًا، نعملها في dataset مش هنا