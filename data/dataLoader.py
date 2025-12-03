# data/dataLoader.py
#
# Eigener DataLoader für FCSN, weil im Original-Repo nur ein Verweis
# auf ein externes Projekt (FFT_SET_DSNT) steht.

from pathlib import Path
from typing import List, Tuple, Union

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _sorted_image_list(images_dir: Path) -> List[Path]:
    paths = [p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    return sorted(paths)


def _make_cv_indices(n: int, n_folds: int, fold: int, mode: str) -> List[int]:
    """
    Erzeugt Indizes für Train/Valid bei K-Fold-CV.
    fold: 0..n_folds-1
    mode: 'train' oder 'valid'
    """
    assert 0 <= fold < n_folds
    indices = np.arange(n)
    fold_size = n // n_folds
    start = fold * fold_size
    end = (fold + 1) * fold_size if fold < n_folds - 1 else n

    valid_idx = indices[start:end]
    train_idx = np.concatenate([indices[:start], indices[end:]])

    if mode == "valid":
        return valid_idx.tolist()
    else:
        return train_idx.tolist()


class ISICDataset(Dataset):
    """
    Lädt ISIC_2018-Bilder & -Masken aus:
        root/processed/train/images
        root/processed/train/masks
    und splittet per 5-fold-CV in Train/Valid.
    """

    def __init__(
        self,
        root_processed: Union[str, Path],
        input_size: int,
        mode: str,
        fold: int,
        aug_type: str = "aug0",
        mask_type: Union[str, Tuple[str, int]] = "original",
    ):
        super().__init__()
        self.root = Path(root_processed)
        self.input_size = input_size
        self.mode = mode
        self.fold = fold
        self.aug_type = aug_type
        self.mask_type = mask_type

        images_dir = self.root / "train" / "images"
        masks_dir = self.root / "train" / "masks"

        if not images_dir.is_dir():
            raise RuntimeError(f"ISIC images dir not found: {images_dir}")
        if not masks_dir.is_dir():
            raise RuntimeError(f"ISIC masks dir not found: {masks_dir}")

        all_images = _sorted_image_list(images_dir)
        if len(all_images) == 0:
            raise RuntimeError(f"No images found in {images_dir}")

        # 5-fold CV
        indices = _make_cv_indices(len(all_images), n_folds=5, fold=fold, mode=mode)
        self.img_paths = [all_images[i] for i in indices]
        self.msk_paths = []

        for img_path in self.img_paths:
            stem = img_path.stem  # z.B. "ISIC_0016026"

            mask_file = None

            # 1) Gleicher Name, andere Endung (ISIC_0016026.jpg / .png / ...)
            for ext in IMAGE_EXTS:
                cand = masks_dir / f"{stem}{ext}"
                if cand.exists():
                    mask_file = cand
                    break

            # 2) Falls nicht gefunden: mit "_segmentation" im Namen
            if mask_file is None:
                for ext in IMAGE_EXTS:
                    cand = masks_dir / f"{stem}_segmentation{ext}"
                    if cand.exists():
                        mask_file = cand
                        break

            if mask_file is None:
                raise FileNotFoundError(
                    f"No mask found for image {img_path.name} in {masks_dir}"
                )

            self.msk_paths.append(mask_file)


    def __len__(self):
        return len(self.img_paths)

    def _load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        if img.size != (self.input_size, self.input_size):
            img = img.resize((self.input_size, self.input_size), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # H,W,3
        arr = np.transpose(arr, (2, 0, 1))  # 3,H,W
        return torch.from_numpy(arr)

    def _load_mask(self, path: Path) -> torch.Tensor:
        msk = Image.open(path).convert("L")
        if msk.size != (self.input_size, self.input_size):
            msk = msk.resize((self.input_size, self.input_size), Image.NEAREST)
        arr = np.asarray(msk, dtype=np.float32) / 255.0  # H,W
        # optional: binarisieren
        arr = (arr > 0.5).astype(np.float32)
        arr = arr[None, ...]  # 1,H,W
        return torch.from_numpy(arr)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        msk_path = self.msk_paths[idx]

        x = self._load_image(img_path)
        y = self._load_mask(msk_path)

        # Augmentation kann hier später ergänzt werden (aug1 etc.)
        # Für den ersten Testlauf lassen wir sie weg.

        # Für UNet (maskType 'original') geben wir einfach (x, y) zurück. Der img_path wird zurückgegeben, 
        # aber später nicht verwendet
        return x, y, str(img_path)


def MakeDataLoader(
    root_processed: Union[str, Path],
    inputSize: int,
    task: str,
    mode: str,
    fold: int,
    maskType: Union[str, Tuple[str, int]],
    batchN: int,
    cpuN: int,
    augType: str,
):
    """
    Fabrikfunktion wie im Original-Projekt erwartet.
    Gibt einen torch.utils.data.DataLoader zurück.

    Für den Anfang ist nur der ISIC-Case implementiert.
    RIM_CUP und RIM_DISC können später ergänzt werden.
    """
    task = task.upper()
    root_processed = Path(root_processed)

    if task == "ISIC":
        dataset = ISICDataset(
            root_processed=root_processed,
            input_size=inputSize,
            mode=mode,
            fold=fold,
            aug_type=augType,
            mask_type=maskType,
        )
    else:
        raise NotImplementedError(
            f"MakeDataLoader: task '{task}' ist noch nicht implementiert. "
            f"Für den Testlauf bitte zuerst ISIC verwenden."
        )

    shuffle = mode == "train"
    loader = DataLoader(
        dataset,
        batch_size=batchN,
        shuffle=shuffle,
        num_workers=cpuN,
        pin_memory=torch.cuda.is_available(),  # tut auf CPU nicht weh
    )
    return loader
