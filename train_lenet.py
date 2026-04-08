import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time

# 1. 定义经典的 LeNet-5 模型
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # C1 卷积层：输入单通道，输出6通道，5x5卷积核
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        # S2 池化层：2x2最大池化 (原论文是平均池化，现代普遍使用最大池化)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # C3 卷积层：输入6通道，输出16通道，5x5卷积核
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        # S4 池化层：2x2最大池化
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # C5 全连接层：特征图大小为 5x5，16个通道，展平后为 16*5*5=400，输出120
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        # F6 全连接层：输入120，输出84
        self.fc2 = nn.Linear(120, 84)
        # OUTPUT 输出层：输入84，输出10 (对应10个数字分类)
        self.fc3 = nn.Linear(84, 10)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1) # 展平
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def main():
    batch_size = 64
    learning_rate = 0.001
    num_epochs = 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 注意这里的 Pad(2)，将 MNIST 的 28x28 填充成了 32x32，以适配标准 LeNet5
    transform = transforms.Compose([
        transforms.Pad(2), 
        transforms.ToTensor(), 
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    start_time = time.time()
    for epoch in range(num_epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
    
    train_time = time.time() - start_time
    print(f"Training finished in {train_time:.2f} seconds")

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'LeNet-5 Accuracy on 10000 test images: {100 * correct / total:.2f}%')

if __name__ == '__main__':
    main()