# training/custom_dataset.py
import os
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from config import Config

# تعريف التحويلات
train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(Config.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

class CustomFoodDataset(Dataset):
    def __init__(self, root_dir=Config.DATA_PATH, transform=train_transform):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = []
        self.labels = []

        for idx, class_name in enumerate(Config.CLASS_NAMES_EN):
            class_folder = os.path.join(root_dir, class_name)
            if not os.path.exists(class_folder):
                continue
            for img_file in os.listdir(class_folder):
                if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.image_files.append(os.path.join(class_folder, img_file))
                    self.labels.append(idx)
