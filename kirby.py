from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
import time
import matplotlib.pyplot as plt

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

dataset = datasets.MNIST(root=".", train=True, download=False, transform= transform)
test_dataset = datasets.MNIST(root=".", train= False, download=False, transform=transform)

train_loader = DataLoader(dataset=dataset, shuffle= True, batch_size=64)
test_loader = DataLoader(dataset=test_dataset, shuffle=False, batch_size=256)

class Kirby(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3)
        self.fc1 = nn.Linear(1600,128)
        self.fc2 = nn.Linear(128,10)
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        x=self.conv1(x)
        x=F.relu(x)
        x=self.pool(x)
        x=self.conv2(x)
        x=F.relu(x)
        x=self.pool(x)
        x=x.flatten(start_dim = 1)
        x=self.fc1(x)
        x=F.relu(x)
        x=self.dropout(x)
        x=self.fc2(x)
        return x

model = Kirby()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

epochs = 15

model.train()
for epoch in range(epochs):
    start = time.time()
    correct = 0
    total = 0
    confusion = torch.zeros(10, 10, dtype=torch.long)

    for imgs, labels in train_loader:
        optimizer.zero_grad()
        logits = model(imgs)
        prediction = logits.argmax(dim = 1)

        for p, t in zip(prediction, labels):
            confusion[t][p] += 1

        correct += (prediction == labels).sum().item()
        total+= labels.size(0)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

    end = time.time()
    precisions = []
    recalls = []
    for k in range(10):
        tp = confusion[k][k].item()
        precisions.append(tp / confusion[:, k].sum().item())
        recalls.append(tp / confusion[k, :].sum().item())

    precision = np.mean(precisions)
    recall = np.mean(recalls)

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Accuracy: {100 * correct / total:.1f}%, Time: {end - start:.1f}s, Precision: {100 * precision:.1f}%, Recall: {100 * recall:.1f}%")

correct = 0
total = 0

confusion = torch.zeros(10, 10, dtype=torch.long)

model.eval()

with torch.no_grad():
    for imgs,labels in test_loader:
        logits = model(imgs)
        prediction = logits.argmax(dim = 1)

        for p, t in zip(prediction, labels):
            confusion[t][p] += 1

        correct += (prediction == labels).sum().item()
        total+= labels.size(0)
        loss = criterion(logits, labels)

precisions = []
recalls = []
for k in range(10):
    tp = confusion[k][k].item()
    precisions.append(tp / confusion[:, k].sum().item())
    recalls.append(tp / confusion[k, :].sum().item())

precision = np.mean(precisions)
recall = np.mean(recalls)


print(f"Test Dataset Loss: {loss.item():.4f}, Accuracy: {100 * correct / total:.1f}%, Precision: {100 * precision:.1f}%, Recall: {100 * recall:.1f}%")

image, label = test_dataset[np.random.randint(0, len(test_dataset))]
image = image.unsqueeze(0)
with torch.no_grad():
    logits = model(image)
    prediction = logits.argmax(dim = 1)

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Predicted: {prediction.item()} | Actual: {label}")
plt.show()
