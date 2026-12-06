from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from utils.dataset import DIV2KDataset
from utils.evaluation_metrics import (
    calculate_lpips,
    calculate_mean_metrics,
    calculate_psnr,
    calculate_ssim,
    write_evaluation_results,
)


upsampling_factor = 8
noise_experiment = False
noise_std = 0.05


def validate_and_evaluate(validation_loader, device):
    results = []
    noise_ending = f"_with_noise{noise_std}" if noise_experiment else ""
    evaluation_path = Path(
        f"results/{upsampling_factor}x_bicubic_evaluation_results"
        f"{noise_ending}.csv"
    )
    image_output_dir = evaluation_path.with_suffix("")
    image_output_dir = image_output_dir.with_name(
        image_output_dir.name + "_images"
    )
    image_output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for sample_hr, sample_lr, image_ids in validation_loader:
            sample_hr = sample_hr.to(device)
            sample_lr = sample_lr.to(device)
            generated_images = F.interpolate(
                sample_lr,
                size=sample_hr.shape[-2:],
                mode="bicubic",
                align_corners=False,
                antialias=True
            ).clamp(0.0, 1.0)

            for hr_image, generated_image, image_id in zip(
                sample_hr, generated_images, image_ids
            ):
                save_image(
                    generated_image.cpu(),
                    image_output_dir / f"{image_id}_sr.png",
                )
                hr_image = hr_image.cpu().numpy()
                generated_image = generated_image.cpu().numpy()
                psnr = calculate_psnr(hr_image, generated_image)
                ssim = calculate_ssim(hr_image, generated_image)
                lpips_score = calculate_lpips(hr_image, generated_image, device)
                results.append([image_id, psnr, ssim, lpips_score])
                print(
                    f"{image_id} | PSNR: {psnr:.2f} | SSIM: {ssim:.2f} "
                    f"| LPIPS: {lpips_score:.2f}"
                )

    if not results:
        raise ValueError("Validation loader is empty; cannot calculate metrics.")

    mean_psnr, mean_ssim, mean_lpips = calculate_mean_metrics(results)

    write_evaluation_results(results, evaluation_path, include_mean=True)

    print(f"Saved bicubic images to {image_output_dir}")
    print(
        f"Validation mean ({len(results)} images) | PSNR: {mean_psnr:.2f} "
        f"| SSIM: {mean_ssim:.2f} | LPIPS: {mean_lpips:.2f}"
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation_dataset = DIV2KDataset(
        hr_dir="data/DIV2K_valid_HR_subset",
        lr_dir="data/DIV2K_valid_LR_x8_subset",
        scale_factor=upsampling_factor,
        patch_size=None,
        noise_experiment=noise_experiment,
        noise_std=noise_std,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    validate_and_evaluate(validation_loader, device)


if __name__ == "__main__":
    main()
