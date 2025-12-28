# evaluation/confusion_matrix.py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from config import Config

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=Config.CLASS_NAMES_AR, yticklabels=Config.CLASS_NAMES_AR)
    plt.xlabel('التنبؤ')
    plt.ylabel('الفعلي')
    plt.title('مصفوفة الارتباك')
    plt.savefig('confusion_matrix.png')
    plt.show()