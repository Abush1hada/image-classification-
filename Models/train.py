import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from datasets import load_dataset
from model import get_model
from utils import plot_curves

# ==============================
# الإعدادات
# ==============================
BATCH_SIZE    = 64
LEARNING_RATE = 0.001
EPOCHS        = 10
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🖥️  Using device: {DEVICE}")

# ==============================
# تحويل HuggingFace Dataset لـ PyTorch
# ==============================
class CIFAR10HF(torch.utils.data.Dataset):
    def __init__(self, hf_split, transform):
        self.data      = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img   = self.data[idx]['img']
        label = self.data[idx]['label']
        return self.transform(img), label

# ==============================
# هاد ضروري على Windows!
# ==============================
if __name__ == '__main__':

    print("📥 Downloading CIFAR-10 from Hugging Face...")
    hf_dataset = load_dataset("uoft-cs/cifar10")

    # ResNet بحتاج صور 224x224
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(64, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    test_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    trainset = CIFAR10HF(hf_dataset['train'], train_transform)
    testset  = CIFAR10HF(hf_dataset['test'],  test_transform)

    val_size   = int(0.15 * len(trainset))
    train_size = len(trainset) - val_size
    trainset, valset = torch.utils.data.random_split(trainset, [train_size, val_size])

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    valloader   = torch.utils.data.DataLoader(valset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    testloader  = torch.utils.data.DataLoader(testset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"📦 Train: {len(trainset)} | Val: {len(valset)} | Test: {len(testset)}")

    # ==============================
    # الموديل
    # ==============================
    model     = get_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    # نتدرب بس على الـ layer الأخيرة
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # ==============================
    # Training Loop
    # ==============================
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    best_val_acc = 0

    print("\n🚀 Starting Training...\n")

    for epoch in range(EPOCHS):
        # --- Train ---
        model.train()
        running_loss, correct, total = 0, 0, 0
        for images, labels in trainloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

        train_loss = running_loss / len(trainloader)
        train_acc  = 100 * correct / total

        # --- Validation ---
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for images, labels in valloader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs  = model(images)
                loss     = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds  = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total   += labels.size(0)

        val_loss = val_loss / len(valloader)
        val_acc  = 100 * val_correct / val_total

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "Models/best_model.pth")
            print(f"💾 Saved best model at epoch {epoch+1}")

        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    print(f"\n✅ Training Done! Best Val Acc: {best_val_acc:.2f}%")

    plot_curves(train_losses, val_losses, train_accs, val_accs)