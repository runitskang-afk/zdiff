import os, json, torch
from torch.utils.data import Dataset

class ThetaSinoDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.theta_dir = os.path.join(root, "thetas")
        self.sino_dir = os.path.join(root, "sinos")
        self.meta_dir = os.path.join(root, "meta")
        self.keys = sorted([f[:-3] for f in os.listdir(self.theta_dir) if f.endswith(".pt")])
    def __len__(self):
        return len(self.keys)
    def __getitem__(self, idx):
        k = self.keys[idx]
        theta = torch.load(os.path.join(self.theta_dir, k + ".pt")).float()
        sino = torch.load(os.path.join(self.sino_dir, k + ".pt")).float()
        if sino.dim() == 2:
            sino = sino.unsqueeze(0)  # [1,H,W]
        meta_path = os.path.join(self.meta_dir, k + ".json")
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        geom_tokens = torch.tensor(meta.get("geom_tokens", []), dtype=torch.float32)
        return theta, sino, geom_tokens
