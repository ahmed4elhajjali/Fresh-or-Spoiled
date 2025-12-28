# training/train.py - كل حاجة في ملف واحد + حل مشكلة multiprocessing في ويندوز

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights
from timm import create_model
import os

# =========================
# الإعدادات
# =========================
class Settings:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DATA_PATH = "data"
    IMAGE_SIZE = 224
    BATCH_SIZE = 16
    LR = 0.001
    EPOCHS = 5
    CNN_MODEL_PATH = "cnn_food_model.pth"
    VIT_MODEL_PATH = "vit_food_model.pth"

S = Settings

# =========================
# Transforms
# =========================
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(S.IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(S.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =========================
# دالة التدريب
# =========================
def train_model(model, model_name, save_path):
    model = model.to(S.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=S.LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    best_acc = 0.0
    print(f"\n🧠 بدء تدريب {model_name}...")

    for epoch in range(S.EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(S.DEVICE), labels.to(S.DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(S.DEVICE), labels.to(S.DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100 * correct / total if total > 0 else 0
        print(f"Epoch [{epoch+1}/{S.EPOCHS}] | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), save_path)
            print(f"   🎯 أفضل دقة: {best_acc:.2f}% - تم الحفظ!")

        scheduler.step()

    print(f"✅ انتهى تدريب {model_name} | أعلى دقة: {best_acc:.2f}%")
    return best_acc

# =========================
# الكود الرئيسي - لازم يكون تحت if __name__ == '__main__': في ويندوز
# =========================
if __name__ == "__main__":
    print("🚀 بدء التدريب - كل حاجة في ملف واحد")
    print(f"🖥️ الجهاز: {S.DEVICE}")
    print(f"📂 مجلد الداتا: {os.path.abspath(S.DATA_PATH)}")

    # تحميل الداتا
    full_dataset = datasets.ImageFolder(root=S.DATA_PATH, transform=train_transform)
    print(f"✅ تم تحميل {len(full_dataset)} صورة بنجاح")
    print(f"🏷️ الفئات: {full_dataset.classes}")

    # تقسيم
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    val_dataset.dataset.transform = val_transform

    # DataLoader مع num_workers=0 عشان ويندوز (أمان تام)
    train_loader = DataLoader(train_dataset, batch_size=S.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=S.BATCH_SIZE, shuffle=False, num_workers=0)

    num_classes = len(full_dataset.classes)
    print(f"📊 عدد الفئات: {num_classes}")

    # تدريب CNN
    print("\n" + "="*60)
    print("1️⃣ تدريب CNN - ResNet18")
    cnn_model = resnet18(weights=ResNet18_Weights.DEFAULT)
    cnn_model.fc = nn.Linear(cnn_model.fc.in_features, num_classes)
    cnn_acc = train_model(cnn_model, "CNN", S.CNN_MODEL_PATH)

    # تدريب ViT
    print("\n" + "="*60)
    print("2️⃣ تدريب Vision Transformer")
    try:
        vit_model = create_model('vit_base_patch16_224', pretrained=True, num_classes=num_classes)
        vit_acc = train_model(vit_model, "ViT", S.VIT_MODEL_PATH)
    except Exception as e:
        print(f"⚠️ ViT مش متوفر: {e}")

    print("\n🎉 التدريب انتهى بنجاح!")
    print(f"📁 CNN محفوظ في: {S.CNN_MODEL_PATH}")
    if 'vit_acc' in locals():
        print(f"📁 ViT محفوظ في: {S.VIT_MODEL_PATH}")