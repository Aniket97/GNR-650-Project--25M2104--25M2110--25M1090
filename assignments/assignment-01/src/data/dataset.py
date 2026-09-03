"""ImageFolder-style dataset loader (PNG images in class subdirectories).

Only image I/O (Pillow) and NumPy are used -- no neural-network or
autodiff framework is involved in loading/preprocessing.

The dataset shipped for the assignment is a plain ImageFolder tree
(``<root>/<class_name>/*.png``, 100 classes, 500 images each, variable
native resolution). ``ImageFolderDataset`` reads that layout directly;
pass ``cache=True`` to decode + resize every image once up front (in
parallel) and keep them in RAM as ``uint8`` H,W,C, which makes multi-epoch
training over the full 50k-image set roughly an order of magnitude faster
after the first pass.

Preprocessing is split so that augmentation can be applied fresh every
epoch on top of the cached decode:

* ``load_image_u8``      -- decode + resize -> ``uint8`` H,W,C (cached)
* ``make_eval_transform`` -> ``u8 -> float32 C,H,W`` : /255 + normalize
  (deterministic; this is exactly what ``test.py`` and the validation
  pass use)
* ``make_train_transform`` -> ``u8 -> float32 C,H,W`` : reflect-pad +
  random crop + random h-flip + optional random-erasing, then the same
  /255 + normalize. Acts on input pixels only -- no backward needed.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

try:  # progress bar for the one-off cache build; optional
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(it, **_kw):
        return it

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_classes(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if not classes:
        raise RuntimeError(
            f"No class subdirectories found under '{root}'. Expected an "
            f"ImageFolder layout: <root>/<class_name>/*.png"
        )
    return classes


def make_dataset(root, classes=None, class_to_idx=None):
    if classes is None:
        classes = list_classes(root)
    if class_to_idx is None:
        class_to_idx = {c: i for i, c in enumerate(classes)}

    samples = []
    for c in classes:
        cdir = os.path.join(root, c)
        if not os.path.isdir(cdir):
            continue
        for fname in sorted(os.listdir(cdir)):
            if os.path.splitext(fname)[1].lower() in IMG_EXTENSIONS:
                samples.append((os.path.join(cdir, fname), class_to_idx[c]))

    if not samples:
        raise RuntimeError(f"No images found under '{root}' with extensions {IMG_EXTENSIONS}")
    return samples, classes, class_to_idx


# --------------------------------------------------------------------------
# preprocessing primitives
# --------------------------------------------------------------------------

def load_image_u8(path, image_size):
    """Decode + resize to (image_size, image_size); return uint8 H,W,C."""
    img = Image.open(path).convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _to_normalized_chw(arr_hwc, normalize="imagenet"):
    arr = np.asarray(arr_hwc, dtype=np.float32) / 255.0  # H,W,C in [0,1]
    if normalize == "imagenet":
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    elif normalize == "unit":
        arr = (arr - 0.5) / 0.5
    # normalize in (None, "none") -> leave in [0,1]
    arr = arr.transpose(2, 0, 1)  # C,H,W
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_image(path, image_size, normalize="imagenet"):
    """Decode -> deterministic float32 C,H,W (unchanged public behaviour)."""
    return _to_normalized_chw(load_image_u8(path, image_size), normalize)


def make_eval_transform(normalize="imagenet"):
    """Deterministic u8 H,W,C -> float32 C,H,W. Same result as load_image."""
    def _eval(img_u8_hwc):
        return _to_normalized_chw(img_u8_hwc, normalize)
    return _eval


def _random_erase_(arr_chw, area_frac=(0.02, 0.20), aspect=(0.3, 3.3)):
    """In-place: zero one random rectangle of a normalized C,H,W tensor."""
    _, H, W = arr_chw.shape
    for _ in range(10):
        a = np.random.uniform(*area_frac) * H * W
        r = float(np.exp(np.random.uniform(np.log(aspect[0]), np.log(aspect[1]))))
        h = int(round(np.sqrt(a * r)))
        w = int(round(np.sqrt(a / r)))
        if 0 < h < H and 0 < w < W:
            top = np.random.randint(0, H - h + 1)
            left = np.random.randint(0, W - w + 1)
            arr_chw[:, top:top + h, left:left + w] = 0.0
            return


def make_train_transform(image_size, normalize="imagenet", pad=None,
                         hflip=True, random_erase=0.25):
    """u8 H,W,C -> float32 C,H,W with reflect-pad + random crop + random
    h-flip (+ optional random erasing), then /255 + normalize.

    Randomness uses the global NumPy RNG (seeded in train.py), consistent
    with the rest of the codebase; with a threaded DataLoader the exact
    per-image augmentation is not bit-reproducible, which is fine.
    """
    if pad is None:
        pad = max(1, image_size // 8)

    def _train(img_u8_hwc):
        x = np.pad(img_u8_hwc, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        top = np.random.randint(0, x.shape[0] - image_size + 1)
        left = np.random.randint(0, x.shape[1] - image_size + 1)
        x = x[top:top + image_size, left:left + image_size, :]
        if hflip and np.random.rand() < 0.5:
            x = x[:, ::-1, :]
        arr = _to_normalized_chw(x, normalize)
        if random_erase > 0.0 and np.random.rand() < random_erase:
            _random_erase_(arr)
        return arr

    return _train


# --------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------

class _DatasetView:
    """Shares another ImageFolderDataset's samples + decoded cache but
    applies its own transform. Lets train.py feed an augmented view and a
    deterministic view of the *same* cache to two DataLoaders."""

    def __init__(self, parent, transform):
        self._parent = parent
        self.transform = transform
        self.classes = parent.classes
        self.class_to_idx = parent.class_to_idx

    def __len__(self):
        return len(self._parent)

    def __getitem__(self, idx):
        label = self._parent.samples[idx][1]
        return self.transform(self._parent._base_u8(idx)), label

    def labels(self):
        return self._parent.labels()


class ImageFolderDataset:
    """Reads an ImageFolder tree (``<root>/<class_name>/*.png``).

    By default images are decoded lazily on ``__getitem__``. With
    ``cache=True`` every image is decoded + resized once at construction
    using a thread pool and held in RAM as ``uint8`` H,W,C.

    ``transform`` (``u8 H,W,C -> float32 C,H,W``) defaults to the
    deterministic /255 + normalize path (identical to ``load_image``); pass
    ``make_train_transform(...)`` or use ``.view(transform)`` for
    augmentation.
    """

    def __init__(self, root, image_size, normalize="imagenet", classes=None,
                 class_to_idx=None, cache=False, num_workers=None, transform=None):
        self.root = root
        self.image_size = image_size
        self.normalize = normalize
        self.transform = transform or make_eval_transform(normalize)
        self.samples, self.classes, self.class_to_idx = make_dataset(root, classes, class_to_idx)
        self._cache = None
        if cache:
            self._build_cache(num_workers)

    def _build_cache(self, num_workers=None):
        if num_workers is None:
            num_workers = min(32, (os.cpu_count() or 4))
        paths = [p for p, _ in self.samples]

        def _decode(p):
            return load_image_u8(p, self.image_size)

        cache = [None] * len(paths)
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            for i, arr in enumerate(tqdm(
                ex.map(_decode, paths),
                total=len(paths),
                desc=f"Caching {len(paths)} images @ {self.image_size}px (uint8)",
            )):
                cache[i] = arr
        self._cache = cache

    def _base_u8(self, idx):
        if self._cache is not None:
            return self._cache[idx]
        return load_image_u8(self.samples[idx][0], self.image_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        label = self.samples[idx][1]
        return self.transform(self._base_u8(idx)), label

    def view(self, transform):
        return _DatasetView(self, transform)

    def labels(self):
        return np.array([lbl for _, lbl in self.samples], dtype=np.int64)
