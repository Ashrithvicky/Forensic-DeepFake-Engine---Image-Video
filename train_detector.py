# train_detector.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models

DATA_DIR = "data/train"
MODEL_SAVE = "models/baseline_cnn.pth"

def train_baseline(num_epochs=5, batch_size=16, lr=1e-4, device='cuda' if torch.cuda.is_available() else 'cpu'):
    print(f"[INFO] Using device: {device}")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    
    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        acc = correct / total
        print(f"[EPOCH {epoch+1}] Loss: {running_loss/len(dataloader):.4f} | Acc: {acc:.4f}")

    torch.save(model.state_dict(), MODEL_SAVE)
    print(f"[INFO] Model saved to {MODEL_SAVE}")

if __name__ == "__main__":
    train_baseline()
