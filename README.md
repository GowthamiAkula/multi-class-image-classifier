This system trains a **multi-class image classification model** (10 classes) using CIFAR-10 and deploys it as a production-ready API.

Architecture:

```
Dataset → Preprocessing → Training → Evaluation → API → Docker Deployment
```

---

# 🧠 Model Details

* Model: **MobileNetV2 (Pretrained on ImageNet)**
* Framework: PyTorch
* Classes: 10
* Image Size: 128x128
* Loss: CrossEntropyLoss
* Optimizer: Adam

---

# 📊 Data Augmentation

Training pipeline includes:

* RandomHorizontalFlip
* RandomRotation
* ColorJitter
* Resize
* ToTensor

---

# 📈 Model Evaluation

Evaluation generates:

```
results/metrics.json
```

Example:

```json
{
  "accuracy": 0.74,
  "precision_weighted": 0.75,
  "recall_weighted": 0.74,
  "confusion_matrix": [[...]]
}
```

---

# 📁 Project Structure

```
multi-class-image-classifier/
│
├── data/
├── model/
│   └── image_classifier.pth
├── results/
│   └── metrics.json
├── src/
│   ├── app.py
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

# ⚙️ Setup Instructions (Local)

## 1️⃣ Create Virtual Environment

```bash
python -m venv venv
source venv/Scripts/activate   # Windows
```

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📊 Dataset Preprocessing

```bash
python src/preprocess.py
```

This will:

* Download CIFAR-10
* Split 80% train / 20% validation
* Create structured folders

---

# 🧠 Train Model

```bash
python src/train.py
```

Model will be saved to:

```
model/image_classifier.pth
```

---

# 📈 Evaluate Model

```bash
python src/evaluate.py
```

Metrics saved to:

```
results/metrics.json
```

---

# 🌐 Run API Locally

```bash
uvicorn src.app:app --reload
```

Open:

```
http://localhost:8000/docs
```

---

# 🔌 API Endpoints

## ✅ Health Check

```
GET /health
```

Response:

```json
{
  "status": "ok"
}
```

---

## ✅ Prediction Endpoint

```
POST /predict
```

Accepts image file.

Response:

```json
{
  "predicted_class": "cat",
  "confidence": 0.92
}
```

Error handling:

* No file → 400
* Invalid file → 400 / 422

---

# 🐳 Docker Deployment

## Build & Run

```bash
docker-compose up --build
```

## Test Health

```bash
curl http://localhost:8000/health
```

Swagger UI:

```
http://localhost:8000/docs
```

---

# 🌍 Environment Variables

`.env.example`

```
API_PORT=8000
MODEL_PATH=model/image_classifier.pth
```

---

# 🏗 Production Features

* CPU-optimized PyTorch build
* Docker healthcheck
* Model volume mounting
* Clean build context (.dockerignore)
* Weighted evaluation metrics
* Transfer learning architecture

---