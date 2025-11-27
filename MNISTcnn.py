import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = torch.device("cuda")
print("Using device:", device)

class ShiftedSigmoid(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x) - 0.5


transform = transforms.Compose([
    transforms.ToTensor()
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
test_dataset  = datasets.MNIST(root="./data", train=False, transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=16, shuffle=False)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            ShiftedSigmoid(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            ShiftedSigmoid()
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(32 * 14 * 14, 128),
            ShiftedSigmoid(),
            nn.Linear(128, 32),
            ShiftedSigmoid(),
            nn.Linear(32, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

model = SimpleCNN().to(device)

criterion = nn.MSELoss()
optimizer = optim.Adamw(model.parameters(), lr=0.001)

def one_hot(labels, num_classes=10):
    eye = torch.eye(num_classes, device=labels.device)
    return eye[labels]

def train(model, loader):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        labels_one_hot = one_hot(labels).to(device)
        loss = criterion(outputs, labels_one_hot)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def test(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predicted = outputs.argmax(dim=1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return correct / total

EPOCHS = 10
for epoch in range(1, EPOCHS + 1):
    train_loss = train(model, train_loader)
    accuracy = test(model, test_loader)

    print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Test Accuracy = {accuracy * 100:.2f}%")

torch.save(model.state_dict(), "model.pth")
