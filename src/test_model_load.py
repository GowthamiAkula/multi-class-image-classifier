import torch
import torch.nn as nn
from torchvision import models

MODEL_PATH = "model/image_classifier.pth"

# Load model architecture
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, 10)

# Load saved weights
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))

model.eval()

print("Model loaded successfully for inference!")