from pathlib import Path

import torch
from torchvision.utils import save_image

from utils.evaluation_metrics import (
    calculate_lpips,
    calculate_mean_metrics,
    calculate_psnr,
    calculate_ssim,
    write_evaluation_results,
)

# calculate evaluation metrics (PSNR, SSIM, LPIPS) for the generated images.
def validate_and_evaluate(
    gan_G,
    validation_loader,
    device,
    evaluation_path,
    save_generated_images=True,
    crop_hr_to_generated=False,
):
    gan_G.eval()
    results = []

    image_output_dir = None
    if save_generated_images:
        image_output_dir = Path(evaluation_path).with_suffix("")
        image_output_dir = image_output_dir.with_name(
            image_output_dir.name + "_images"
        )
        image_output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for sample_hr, sample_lr, image_ids in validation_loader:
            sample_hr = sample_hr.to(device)
            sample_lr = sample_lr.to(device)
            generated_images = gan_G(sample_lr).clamp(0.0, 1.0)

            for hr_image, generated_image, image_id in zip(
                sample_hr, generated_images, image_ids
            ):
                if crop_hr_to_generated:
                    generated_height, generated_width = generated_image.shape[-2:]
                    hr_image = hr_image[:, :generated_height, :generated_width]

                if image_output_dir is not None:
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

    mean_psnr, mean_ssim, mean_lpips = calculate_mean_metrics(results)
    write_evaluation_results(results, evaluation_path, include_mean=True)

    print(
        f"Validation mean ({len(results)} images) | PSNR: {mean_psnr:.2f} "
        f"| SSIM: {mean_ssim:.2f} | LPIPS: {mean_lpips:.2f}"
    )
