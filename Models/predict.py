import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import sys
import os
import tkinter as tk
from tkinter import filedialog

# استورد الموديل من فولدر Models
sys.path.append(os.path.join(os.path.dirname(__file__), 'Models'))
from model import CNN

# ==============================
# الإعدادات
# ==============================
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

# ==============================
# تحميل الموديل
# ==============================
model = CNN().to(DEVICE)
model.load_state_dict(torch.load('Models/best_model.pth', map_location=DEVICE))
model.eval()
print('✅ Model loaded!')

# ==============================
# تحضير الصورة
# ==============================
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

def pick_image():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    image_path = filedialog.askopenfilename(
        title='choose photo:n',
        filetypes=[('Image files', '*.jpg *.jpeg *.png *.bmp *.webp')]
    )
    root.destroy()
    return image_path

def predict(image_path):
    img    = Image.open(image_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs   = torch.softmax(outputs, dim=1)[0]
        conf, pred = torch.max(probs, 0)

    predicted_class = CLASSES[pred.item()]
    confidence      = conf.item() * 100

    print(f'\n🎯 Predicted: {predicted_class.upper()}')
    print(f'📊 Confidence: {confidence:.2f}%')

    # عرض النتيجة
    plt.close('all')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.imshow(img)
    ax1.set_title(f'Prediction: {predicted_class.upper()}\nConfidence: {confidence:.2f}%',
                  fontsize=14, fontweight='bold',
                  color='green' if confidence > 70 else 'orange')
    ax1.axis('off')

    colors = ['green' if i == pred.item() else 'steelblue' for i in range(10)]
    ax2.barh(CLASSES, probs.cpu().numpy() * 100, color=colors)
    ax2.set_xlabel('Confidence (%)')
    ax2.set_title('Probability per Class')
    ax2.set_xlim(0, 100)
    for i, v in enumerate(probs.cpu().numpy() * 100):
        ax2.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('prediction_result.png', dpi=150)
    plt.show()  # block=True عشان يعرض الصورة كاملة

# ==============================
# Loop
# ==============================
if __name__ == '__main__':
    while True:
        print('\n Choose photo:')
        image_path = pick_image()

        if not image_path:
            print("Didn't choose any photo")
        else:
            print(f'✅ Photo path: {image_path}')
            predict(image_path)

        # بعد ما تغلق النتيجة بيسألك
        again = input('\n Want to choose another photo? (y/n): ').strip().lower()
        if again != 'y':
            print('\n👋 GOOD BYE')
            break