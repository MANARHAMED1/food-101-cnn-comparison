"""Food-101 dataset backed by the canonical split manifest.

Images are read directly from the JPEG files (owner decision D4: no cache).
Open is lazy per sample; every image is converted to RGB because three files in
the corpus are single-channel (Task 0.C).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class Food101Dataset(Dataset):
    def __init__(self, records: list[dict], root: str | Path, transform,
                 with_path: bool = False):
        if not records:
            raise ValueError("Food101Dataset received an empty record list")
        self.records = records
        self.root = Path(root)
        self.transform = transform
        self.with_path = with_path

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        rec = self.records[index]
        path = self.root / rec["relpath"]
        # convert("RGB") is mandatory: bread_pudding/1375816.jpg,
        # lasagna/3787908.jpg and steak/1340977.jpg are mode 'L'.
        with Image.open(path) as im:
            image = im.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        if self.with_path:
            return image, rec["label"], rec["relpath"]
        return image, rec["label"]

    def labels(self) -> list[int]:
        return [r["label"] for r in self.records]
