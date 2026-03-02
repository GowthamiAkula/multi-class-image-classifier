import os
import json
import random
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# -------------------------
# Device
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

MODEL_PATH = "model/image_classifier.pth"
VAL_DIR = "data/val"
RESULTS_PATH = "results/metrics.json"

# -------------------------
# Transform (must match training resize)
# -------------------------
val_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# -------------------------
# Load validation dataset
# -------------------------
val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transforms)

print("Total validation samples:", len(val_dataset))

# Reduce evaluation dataset for faster CPU evaluation
val_indices = random.sample(range(len(val_dataset)), 2000)
val_subset = Subset(val_dataset, val_indices)

val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

print("Validation samples used for evaluation:", len(val_subset))

num_classes = len(val_dataset.classes)

# -------------------------
# Load Model
# -------------------------
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

print("Model loaded for evaluation")

# -------------------------
# Evaluation
# -------------------------
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# -------------------------
# Metrics
# -------------------------
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average="weighted")
recall = recall_score(all_labels, all_preds, average="weighted")
conf_matrix = confusion_matrix(all_labels, all_preds).tolist()

metrics = {
    "accuracy": float(accuracy),
    "precision_weighted": float(precision),
    "recall_weighted": float(recall),
    "confusion_matrix": conf_matrix
}

# -------------------------
# Save metrics
# -------------------------
os.makedirs("results", exist_ok=True)

with open(RESULTS_PATH, "w") as f:
    json.dump(metrics, f, indent=4)

print("Evaluation completed!")
print("Metrics saved to results/metrics.json")