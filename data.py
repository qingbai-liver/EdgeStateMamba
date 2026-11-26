"""Unified paired data flow for the six binary-segmentation benchmarks.

Key properties:

* image/mask pairing is based on canonical sample IDs, never two sorted lists;
* multiple BUSI masks for one image are merged by logical union;
* an unannotated BUSI ``normal`` image may receive an explicit empty mask;
* validation/test return the untouched native-size mask specification;
* deterministic worker and sampler seeds are used for every run;
* the training path does not hash or audit splits and does not discover test
  data until validation-only training is complete.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
import torch.utils.data as data
from albumentations.pytorch import ToTensorV2


BUILD_ID = "edge_state_mamba_data"
SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"
}
PathPair = Tuple[str, Tuple[str, ...]]


_MASK_SUFFIX = re.compile(
    r"(?:[_-](?:mask|gt|seg|segmentation)(?:[_-]\d+)?)$", re.IGNORECASE
)


def canonical_sample_id(path: Path, is_mask: bool = False) -> str:
    stem = path.stem.casefold().strip()
    if is_mask:
        stem = _MASK_SUFFIX.sub("", stem)
    return stem


def _list_supported(root: str, role: str) -> List[Path]:
    directory = Path(root)
    if not directory.is_dir():
        raise FileNotFoundError("%s directory does not exist: %s" % (
            role, directory
        ))
    files = [
        path for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.casefold() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        raise RuntimeError("no supported %s files in %s" % (role, directory))
    return files


def discover_pairs(image_root: str, mask_root: str,
                   allow_normal_without_mask: bool = False) -> List[PathPair]:
    image_index: Dict[str, Path] = {}
    for path in _list_supported(image_root, "image"):
        key = canonical_sample_id(path, is_mask=False)
        if key in image_index:
            raise RuntimeError(
                "duplicate image ID '%s': %s and %s" % (
                    key, image_index[key].name, path.name
                )
            )
        image_index[key] = path

    mask_index: Dict[str, List[Path]] = {}
    for path in _list_supported(mask_root, "mask"):
        key = canonical_sample_id(path, is_mask=True)
        mask_index.setdefault(key, []).append(path)

    orphan_masks = sorted(set(mask_index) - set(image_index))
    if orphan_masks:
        raise RuntimeError(
            "masks without images: " + ", ".join(orphan_masks[:12])
        )

    pairs: List[PathPair] = []
    missing = []
    for key in sorted(image_index):
        masks = tuple(str(path) for path in sorted(mask_index.get(key, [])))
        if not masks:
            normal_sample = key.startswith("normal")
            if not (allow_normal_without_mask and normal_sample):
                missing.append(key)
                continue
        pairs.append((str(image_index[key]), masks))
    if missing:
        raise RuntimeError(
            "images without masks: " + ", ".join(missing[:12])
        )
    if not pairs:
        raise RuntimeError("no valid image/mask pairs were discovered")
    return pairs


def encode_mask_spec(mask_paths: Sequence[str]) -> str:
    return json.dumps(list(mask_paths), ensure_ascii=False)


def decode_mask_spec(mask_spec: str) -> Tuple[str, ...]:
    value = json.loads(mask_spec)
    if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value):
        raise ValueError("invalid encoded mask specification")
    return tuple(value)


def _read_gray(path: str, role: str) -> np.ndarray:
    array = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if array is None:
        raise RuntimeError("OpenCV failed to read %s: %s" % (role, path))
    return array


def binarize_mask(mask: np.ndarray, threshold: float = 127.0) -> np.ndarray:
    maximum = float(mask.max()) if mask.size else 0.0
    if maximum <= 1.0:
        return (mask > 0).astype(np.float32)
    unique = np.unique(mask)
    if len(unique) <= 8 and maximum < threshold:
        return (mask > 0).astype(np.float32)
    return (mask >= threshold).astype(np.float32)


def read_mask_union(mask_paths: Sequence[str], image_shape: Optional[Tuple[int, int]] = None,
                    threshold: float = 127.0) -> np.ndarray:
    if not mask_paths:
        if image_shape is None:
            raise ValueError("image_shape is required for an empty mask set")
        return np.zeros(image_shape, dtype=np.float32)

    merged = None
    for path in mask_paths:
        current = binarize_mask(_read_gray(path, "mask"), threshold)
        if merged is None:
            merged = current
        elif current.shape != merged.shape:
            raise RuntimeError(
                "multiple masks have inconsistent sizes for sample: %s" % path
            )
        else:
            merged = np.maximum(merged, current)
    if image_shape is not None and merged.shape != image_shape:
        raise RuntimeError(
            "image/mask spatial mismatch: image=%s mask=%s paths=%s" % (
                image_shape, merged.shape, list(mask_paths)
            )
        )
    return merged.astype(np.float32)


def _normalization_values(color_mode: str, normalization: str):
    channels = 3 if color_mode == "rgb" else 1
    if normalization == "imagenet":
        if channels == 3:
            return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        # Use mean 0.5 and standard deviation 0.229 for grayscale inputs.
        return (0.5,), (0.229,)
    if normalization == "zero_one":
        return (0.0,) * channels, (1.0,) * channels
    raise ValueError("normalization must be 'imagenet' or 'zero_one'")


class MedicalSegmentationDataset(data.Dataset):
    def __init__(self, pairs: Sequence[PathPair], image_size: int,
                 split: str, color_mode: str,
                 augmentation: bool = False,
                 photometric_augmentation: bool = False,
                 normalization: str = "imagenet",
                 mask_threshold: float = 127.0) -> None:
        if not pairs:
            raise ValueError("dataset received no samples")
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if color_mode not in {"rgb", "gray"}:
            raise ValueError("color_mode must be rgb or gray")
        self.pairs = list(pairs)
        self.image_size = int(image_size)
        self.split = split
        self.color_mode = color_mode
        self.mask_threshold = float(mask_threshold)

        mean, std = _normalization_values(color_mode, normalization)
        transforms = []
        if split == "train" and augmentation:
            transforms.extend([
                # Sample rotation angles continuously within the specified range.
                A.Rotate(limit=90, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
            ])
            if photometric_augmentation:
                transforms.append(
                    A.RandomBrightnessContrast(
                        brightness_limit=0.12,
                        contrast_limit=0.12,
                        p=0.30,
                    )
                )
                if color_mode == "rgb":
                    transforms.append(
                        A.HueSaturationValue(
                            hue_shift_limit=6,
                            sat_shift_limit=10,
                            val_shift_limit=8,
                            p=0.20,
                        )
                    )
        transforms.extend([
            A.Resize(height=self.image_size, width=self.image_size),
            A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
            ToTensorV2(),
        ])
        self.transform = A.Compose(transforms)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        image_path, mask_paths = self.pairs[index]
        if self.color_mode == "rgb":
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError("OpenCV failed to read image: " + image_path)

        height, width = image.shape[:2]
        mask = read_mask_union(
            mask_paths, image_shape=(height, width),
            threshold=self.mask_threshold
        )
        augmented = self.transform(image=image, mask=mask)
        image_tensor = augmented["image"].float()
        mask_tensor = augmented["mask"]
        if not torch.is_tensor(mask_tensor):
            mask_tensor = torch.from_numpy(mask_tensor)
        mask_tensor = (mask_tensor.float() >= 0.5).float()
        if mask_tensor.ndim == 2:
            mask_tensor = mask_tensor.unsqueeze(0)

        if self.split == "train":
            return image_tensor, mask_tensor
        return (
            image_tensor,
            mask_tensor,
            (height, width),
            canonical_sample_id(Path(image_path), is_mask=False),
            encode_mask_spec(mask_paths),
            image_path,
        )


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loader(pairs: Sequence[PathPair], batch_size: int,
                 image_size: int, split: str, color_mode: str,
                 augmentation: bool = False,
                 photometric_augmentation: bool = False,
                 normalization: str = "imagenet",
                 mask_threshold: float = 127.0,
                 shuffle: bool = False, num_workers: int = 4,
                 pin_memory: bool = True, seed: int = 0,
                 drop_last: bool = False):
    dataset = MedicalSegmentationDataset(
        pairs=pairs,
        image_size=image_size,
        split=split,
        color_mode=color_mode,
        augmentation=augmentation,
        photometric_augmentation=photometric_augmentation,
        normalization=normalization,
        mask_threshold=mask_threshold,
    )
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=bool(drop_last),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def discover_split(dataset_root: str, split: str,
                   image_dir_name: str = "images",
                   mask_dir_name: str = "masks",
                   allow_normal_without_mask: bool = False) -> List[PathPair]:
    root = Path(dataset_root) / split
    return discover_pairs(
        str(root / image_dir_name),
        str(root / mask_dir_name),
        allow_normal_without_mask=allow_normal_without_mask,
    )
