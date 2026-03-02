import os
import random
import shutil
from torchvision import datasets
from torchvision import transforms

DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
SPLIT_RATIO = 0.8

def create_directory_structure():
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)

def download_dataset():
    print("Downloading CIFAR-10 dataset...")
    dataset = datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
    return dataset

def split_dataset(dataset):
    print("Splitting dataset into train and val...")

    class_names = dataset.classes
    data = list(zip(dataset.data, dataset.targets))

    class_data = {class_name: [] for class_name in class_names}

    for image, label in data:
        class_name = class_names[label]
        class_data[class_name].append(image)

    for class_name in class_names:
        images = class_data[class_name]
        random.shuffle(images)

        split_index = int(len(images) * SPLIT_RATIO)
        train_images = images[:split_index]
        val_images = images[split_index:]

        train_class_dir = os.path.join(TRAIN_DIR, class_name)
        val_class_dir = os.path.join(VAL_DIR, class_name)

        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(val_class_dir, exist_ok=True)

        for idx, img_array in enumerate(train_images):
            img_path = os.path.join(train_class_dir, f"{idx}.png")
            from PIL import Image
            Image.fromarray(img_array).save(img_path)

        for idx, img_array in enumerate(val_images):
            img_path = os.path.join(val_class_dir, f"{idx}.png")
            from PIL import Image
            Image.fromarray(img_array).save(img_path)

    print("Dataset split completed!")

if __name__ == "__main__":
    create_directory_structure()
    dataset = download_dataset()
    split_dataset(dataset)