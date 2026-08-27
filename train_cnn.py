"""Trains the 10-class MNIST CNN used as the frozen perceptual front-end.

    python train_cnn.py

Writes models/mnist_net_10class.pth. Seeded for determinism, but a retrained
network is not bit-identical to the published checkpoint across PyTorch or
CUDA versions; use the included checkpoint to reproduce the frozen results.
"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from src.perception import build_cnn


def _seed(s=0):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    _seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    tf = T.ToTensor()
    train = torchvision.datasets.MNIST("data/mnist", train=True,
                                       download=True, transform=tf)
    test = torchvision.datasets.MNIST("data/mnist", train=False,
                                      download=True, transform=tf)
    train_loader = DataLoader(train, batch_size=64, shuffle=True)
    test_loader = DataLoader(test, batch_size=256, shuffle=False)

    model = build_cnn().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(10):
        model.train()
        tot_loss = correct = total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            x = model.encoder(images).view(-1, 256)
            logits = model.classifier(x)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += images.size(0)
        model.eval()
        tc = tt = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                tc += (model(images).argmax(1) == labels).sum().item()
                tt += images.size(0)
        print(f"Epoch {epoch+1}/10: loss={tot_loss/total:.4f} "
              f"train={correct/total:.3f} test={tc/tt:.3f}")
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/mnist_net_10class.pth")
    print("Saved to models/mnist_net_10class.pth")


if __name__ == "__main__":
    main()
