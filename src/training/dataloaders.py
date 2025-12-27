import os
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class FaceFolderDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        for label_dir, label in [('real', 0), ('fake', 1)]:
            path = os.path.join(root_dir, label_dir)
            if not os.path.exists(path):
                continue
            for fname in os.listdir(path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(path, fname), label))
        self.transform = transform or transforms.Compose([
            transforms.Resize((224,224)), transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label