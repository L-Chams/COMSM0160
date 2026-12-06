import csv
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
import torch

_lpips_models = {}
evaluation_csv_header = ["image_id", "psnr", "ssim", "lpips"]


def load_evaluation_results(evaluation_path, image_ids):
    evaluation_path = Path(evaluation_path)
    if not evaluation_path.exists():
        return {}

    image_id_set = set(image_ids)
    saved_results = {}
    with evaluation_path.open(newline="") as result_file:
        reader = csv.DictReader(result_file)
        if reader.fieldnames != evaluation_csv_header:
            raise ValueError(
                f"Unexpected CSV header in {evaluation_path}: {reader.fieldnames}"
            )
        for row in reader:
            image_id = row["image_id"]
            if image_id == "MEAN" or image_id not in image_id_set:
                continue
            try:
                saved_results[image_id] = [
                    image_id,
                    float(row["psnr"]),
                    float(row["ssim"]),
                    float(row["lpips"]),
                ]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid saved metrics for image {image_id}: {error}"
                ) from error

    return saved_results


def write_evaluation_results(
    results,
    evaluation_path,
    image_ids=None,
    include_mean=False,
):
    if isinstance(results, dict):
        image_ids = list(results) if image_ids is None else image_ids
        rows = [results[image_id] for image_id in image_ids if image_id in results]
        if include_mean:
            missing_image_ids = [
                image_id for image_id in image_ids if image_id not in results
            ]
            if missing_image_ids:
                raise ValueError(
                    " Can't calculate mean, missing metrics for: "
                    + ", ".join(missing_image_ids)
                )
    else:
        rows = list(results)

    if include_mean:
        rows.append(["MEAN", *calculate_mean_metrics(rows)])

    evaluation_path = Path(evaluation_path)
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    with evaluation_path.open("w", newline="") as result_file:
        writer = csv.writer(result_file)
        writer.writerow(evaluation_csv_header)
        writer.writerows(rows)


def calculate_mean_metrics(results):
    if not results:
        raise ValueError("Cannot calculate mean metrics without image results.")

    metrics = np.mean([result[1:4] for result in results], axis=0)
    return tuple(float(metric) for metric in metrics)


def calculate_psnr(hr_img, out_img):
    return peak_signal_noise_ratio(hr_img, out_img, data_range=1.0)

def calculate_ssim(hr_img, out_img):
    return structural_similarity(hr_img, out_img, channel_axis=0, data_range=1.0)

def calculate_lpips(hr_img, out_img, device):
    device = torch.device(device)
    device_key = str(device)
    if device_key not in _lpips_models:
        loss_fn_lpips = lpips.LPIPS(net="alex").to(device).eval()
        for parameter in loss_fn_lpips.parameters():
            parameter.requires_grad = False
        _lpips_models[device_key] = loss_fn_lpips

    hr_tensor = torch.from_numpy(hr_img).unsqueeze(0).to(device)
    out_tensor = torch.from_numpy(out_img).unsqueeze(0).to(device)
    hr_tensor = hr_tensor * 2.0 - 1.0
    out_tensor = out_tensor * 2.0 - 1.0
    with torch.no_grad():
        return _lpips_models[device_key](hr_tensor, out_tensor).item()
