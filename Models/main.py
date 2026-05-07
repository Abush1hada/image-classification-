import torch
import torchvision.transforms as transforms
from datasets import load_dataset
from torch.utils.data import DataLoader
from model import CNN
from utils import show_images, plot_confusion_matrix

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'✅ Using device: {DEVICE}')

# ==============================
# تحميل الداتا
# ==============================
print('📥 Loading CIFAR-10...')
hf_dataset = load_dataset('uoft-cs/cifar10')

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

class CIFAR10HF(torch.utils.data.Dataset):
    def __init__(self, hf_split, transform):
        self.data = hf_split
        self.transform = transform
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.transform(self.data[idx]['img']), self.data[idx]['label']

if __name__ == '__main__':
    testset    = CIFAR10HF(hf_dataset['test'], transform)
    testloader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=0)
    print(f'📦 Test samples: {len(testset)}')

    # ==============================
    # عرض صور من الداتا
    # ==============================
    print('\n🖼️  Sample images from dataset:')
    show_images(DataLoader(testset, batch_size=8, shuffle=True, num_workers=0))

    # ==============================
    # تحميل الموديل
    # ==============================
    print('\n📂 Loading best model...')
    model = CNN().to(DEVICE)
    model.load_state_dict(torch.load('Models/best_model.pth', map_location=DEVICE))
    model.eval()
    print('✅ Model loaded!')

    # ==============================
    # حساب Test Accuracy
    # ==============================
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            _, preds = torch.max(model(images), 1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    print(f'\n🎯 Test Accuracy: {100 * correct / total:.2f}%')

    # ==============================
    # Confusion Matrix
    # ==============================
    print('\n📊 Generating Confusion Matrix...')
    plot_confusion_matrix(model, testloader, DEVICE)