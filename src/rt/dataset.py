from torch.utils.data import DataLoader, Dataset
import glob
import pyarrow.parquet as pq
import io
from PIL import Image


class ImageNetVal(Dataset):
    def __init__(self, N, tf, mode="train"):
        super().__init__()
        self.tf = tf
        self.mode = mode
        path = "train" if mode == "train" else "validation"
        files = sorted(glob.glob(f"/data/imagenet1k/data/{path}-*.parquet"))
        self.images = []
        self.labels = []
        for file in files:
            table = pq.read_table(file).to_pylist()
            self.images += [row['image']['bytes'] for row in table]
            self.labels += [row['label'] for row in table]

            if len(self.images) >= N:
                break

        self.images = self.images[:N]
        self.labels = self.labels[:N]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(Image.open(io.BytesIO(self.images[i])).convert("RGB")), self.labels[i]
