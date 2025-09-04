import torch

class DummyRadon:
    # Fallback when torch-radon/ODL is not installed. Replace with real ops for training.
    def __init__(self):
        pass
    def forward_project(self, img):
        # NOT a real projection; placeholder (identity with reshape)
        # Replace with torch_radon.Radon(...).forward(img) etc.
        return img.mean(dim=(-2,-1), keepdim=True)

def get_radon_backend(kind="dummy", **kwargs):
    if kind == "dummy":
        return DummyRadon()
    try:
        if kind == "torch-radon":
            from torch_radon import Radon
            return Radon(**kwargs)
        elif kind == "odl":
            raise NotImplementedError("Hook ODL here.")
        else:
            return DummyRadon()
    except Exception as e:
        print("[radon_ops] Fallback to DummyRadon:", e)
        return DummyRadon()
