import random
from math import floor
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
from utils.degradation import add_noise
class DIV2KDataset(Dataset):
    def __init__(
        self,
        hr_dir,
        lr_dir,
        scale_factor=8,
        patch_size=None,
        noise_experiment=False,
        noise_std=0.01
        ):

        self.hr_dir = Path(hr_dir)
        self.lr_dir = Path(lr_dir)
        self.scale_factor = scale_factor
        self.patch_size = patch_size
        self.noise_experiment = noise_experiment
        self.noise_std = noise_std

        self.to_tensor = transforms.ToTensor()

        # Match images by their DIV2K image ID.
        hr_files = {
            path.stem: path
            for path in self.hr_dir.glob("*.png")
        }

        lr_files = {
            path.stem.replace("x8", ""): path
            for path in self.lr_dir.glob("*.png")
        }

        image_ids = sorted(hr_files.keys() & lr_files.keys())
        self.pairs = [(hr_files[image_id], lr_files[image_id]) for image_id in image_ids]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        hr_path = self.pairs[index][0]
        lr_path = self.pairs[index][1]

        hr_image = Image.open(hr_path).convert("RGB")
        lr_image = Image.open(lr_path).convert("RGB")

        if self.noise_experiment:
            noisy = add_noise(np.asarray(lr_image, dtype=np.float32) / 255.0, self.noise_std)
            lr_image = Image.fromarray(np.round(noisy * 255).astype(np.uint8))

        if self.scale_factor is not None:
            expected_lr_size = (
                hr_image.width // self.scale_factor,
                hr_image.height // self.scale_factor,
            )
            # calculate additional downsampling as LR is 8x downsampled already

            additional_downsampling = floor(self.scale_factor / 8.0)
            if additional_downsampling > 1:
                lr_image = lr_image.resize(
                    expected_lr_size,
                    Image.Resampling.BICUBIC,
                )

        if self.patch_size is not None:
            patch = self.patch_size
            lr_patch_size = patch // self.scale_factor
            max_lr_x = (hr_image.width - patch) // self.scale_factor
            max_lr_y = (hr_image.height - patch) // self.scale_factor

            # Sample up to 5 times to avoid flat, single-color patches
            for _ in range(5):
                lr_x = random.randint(0, max_lr_x)
                lr_y = random.randint(0, max_lr_y)
                x = lr_x * self.scale_factor
                y = lr_y * self.scale_factor

                hr_crop = hr_image.crop((x, y, x + patch, y + patch))
                if np.std(np.asarray(hr_crop)) > 12.0:
                    break

            hr_image = hr_crop
            lr_image = lr_image.crop(
                (lr_x, lr_y, lr_x + lr_patch_size, lr_y + lr_patch_size)
            )

        hr_tensor = self.to_tensor(hr_image)
        lr_tensor = self.to_tensor(lr_image)

        return hr_tensor, lr_tensor, hr_path.stem