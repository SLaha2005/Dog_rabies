import json
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(BASE_DIR, "data", "images")
model_path = os.path.join(BASE_DIR, "models", "visual_cnn.pth")
meta_path = os.path.join(BASE_DIR, "models", "cnn_meta.json")

# Ensure all 3 class folders exist
for cls_name in ["healthy", "rabid", "not_dog"]:
    os.makedirs(os.path.join(dataset_path, cls_name), exist_ok=True)

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
non_empty_classes = [
    d for d in sorted(os.listdir(dataset_path))
    if os.path.isdir(os.path.join(dataset_path, d))
    and any(f.lower().endswith(VALID_EXTS) for f in os.listdir(os.path.join(dataset_path, d)))
]

if len(non_empty_classes) < 2:
    print(f"[-] ERROR: Need at least 2 non-empty class folders in {dataset_path}.")
    print("    Add images to data/images/healthy, data/images/rabid, and data/images/not_dog.")
    exit()

if "not_dog" not in non_empty_classes:
    print("[!] Warning: data/images/not_dog is currently empty. Add non-dog images (cats, cows, objects, etc.) and re-run to train dog vs. non-dog filtering.")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ImageFolder ignores empty directories only if allow_empty=True (PyTorch >=2.1); filter explicitly to stay safe
dataset = datasets.ImageFolder(
    root=dataset_path,
    transform=transform,
    is_valid_file=lambda p: p.lower().endswith(VALID_EXTS),
)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
num_classes = len(dataset.classes)
print(f"[+] Loaded {len(dataset)} images | Classes ({num_classes}): {dataset.class_to_idx}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

epochs = 20
for epoch in range(epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {running_loss/len(dataloader):.4f} | Acc: {100*correct/total:.2f}%")

os.makedirs(os.path.dirname(model_path), exist_ok=True)
torch.save(model.state_dict(), model_path)
with open(meta_path, "w") as f:
    json.dump({"classes": dataset.classes, "class_to_idx": dataset.class_to_idx}, f, indent=2)

print(f"\n[+] Saved {num_classes}-class visual CNN to {model_path}")