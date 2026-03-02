import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

# -------------------------
# Device configuration
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# -------------------------
# Paths
# -------------------------
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
MODEL_PATH = "model/image_classifier.pth"

BATCH_SIZE = 16
NUM_EPOCHS = 2
LEARNING_RATE = 0.001

# -------------------------
# Data Augmentation (Section 3 requirement)
# -------------------------
train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

val_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# -------------------------
# Load Dataset
# -------------------------
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transforms)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transforms)

print("Total training samples:", len(train_dataset))
print("Total validation samples:", len(val_dataset))
print("Number of classes:", len(train_dataset.classes))

# -------------------------
# Reduce dataset size (CPU friendly training)
# -------------------------
train_indices = random.sample(range(len(train_dataset)), 3000)
val_indices = random.sample(range(len(val_dataset)), 800)

train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(val_dataset, val_indices)

train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

print("Training samples used:", len(train_subset))
print("Validation samples used:", len(val_subset))

# -------------------------
# Load Pretrained MobileNetV2
# -------------------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

# Replace final classification layer
num_classes = len(train_dataset.classes)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)

model = model.to(device)

print("Model loaded and modified successfully")

# -------------------------
# Training Setup
# -------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("Starting training...")

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {running_loss/len(train_loader):.4f}")

print("Training completed!")

# -------------------------
# Save Model
# -------------------------
os.makedirs("model", exist_ok=True)
torch.save(model.state_dict(), MODEL_PATH)

print(f"Model saved to {MODEL_PATH}")