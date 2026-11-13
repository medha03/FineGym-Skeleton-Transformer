
import pickle

import torch
from torch.utils.data import Dataset


class FineGYMSkeletonDataset(Dataset):
    def __init__(self, pkl_file):
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)

        self.pose = data["pose"]
        self.motion = data["motion"]
        self.labels = data["label"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        pose = torch.tensor(self.pose[idx], dtype=torch.float32)
        motion = torch.tensor(self.motion[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return pose, motion, label
