# training/custom_dataset.py
import os
from torch.utils.data import Dataset
from PIL import Image
from config import Config

class CustomFoodDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(root_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        label = self.extract_label_from_name(img_name.lower())

        if self.transform:
            image = self.transform(image)

        return image, label

    def extract_label_from_name(self, filename):
        filename = filename.replace(" ", "_").replace("-", "_")

        # كلمات الحالة
        freshness_keywords = ["fresh", "good", "tree", "new", "ripe"]
        spoiled_keywords = ["rotten", "spoiled", "bad", "moldy", "expired", "old"]

        if any(keyword in filename for keyword in freshness_keywords):
            state = "fresh"
        elif any(keyword in filename for keyword in spoiled_keywords):
            state = "rotten"
            if "bread" in filename or "cheese" in filename:
                state = "moldy"
            if "milk" in filename or "yogurt" in filename:
                state = "expired"
        else:
            raise ValueError(f"مش عارف الحالة في اسم الصورة: {filename}")

        # كلمات الأنواع
        type_keywords = [
            "apple", "banana", "orange", "grape", "mango", "strawberry", "guava", "pomegranate", "lemon",
            "tomato", "carrot", "potato", "onion", "cucumber", "lettuce", "bread", "milk", "cheese", "yogurt"
        ]

        found_type = None
        for keyword in type_keywords:
            if keyword in filename:
                found_type = keyword
                break

        if not found_type:
            raise ValueError(f"مش عارف النوع في اسم الصورة: {filename}")

        # تكوين الـ key
        if found_type in ["bread", "cheese"]:
            key = f"{state}_{found_type}" if state in ["fresh", "moldy"] else f"moldy_{found_type}"
        elif found_type in ["milk", "yogurt"]:
            key = f"{state}_{found_type}" if state in ["fresh", "expired"] else f"expired_{found_type}"
        else:
            key = f"{state}_{found_type}"

        if key not in Config.LABEL_MAPPING:
            raise ValueError(f"فئة غير مدعومة: {key} – أضفها في config.py تحت CLASS_NAMES_EN و CLASS_NAMES_AR")

        return Config.LABEL_MAPPING[key]