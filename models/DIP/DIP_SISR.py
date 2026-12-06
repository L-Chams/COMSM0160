from __future__ import print_function
import argparse
import matplotlib.pyplot as plt

from pathlib import Path

import numpy as np

import torch
import torch.nn.functional as F
import yaml

from .dip_models.skip import skip

from utils.common_utils import get_noise, np_to_torch, plot_image_grid, torch_to_np

from .DIP_training import train_dip
from .DIP_evaluation import calculate_metrics

from utils.dataset import DIV2KDataset
from utils.evaluation_metrics import (
    load_evaluation_results,
    write_evaluation_results,
)

project_root = Path(__file__).resolve().parents[2]
default_config_path = project_root / "configs" / "dip_x8.yml"


def load_config(config_path):
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)
        return config


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else project_root / path


def process_image(dataset, image_index, device, config, image_results_dir):
    hr_tensor, lr_tensor, image_id = dataset[image_index]
    upsampling_factor = config["upsampling_factor"]

    # Convert to NumPy for metrics and visualisation
    lr_train_img_np = lr_tensor.numpy()
    hr_train_img_np = hr_tensor.numpy()

    # Set filenames for saving results
    lr_train_index = f"{image_id}x{upsampling_factor}.png"

    # Image dimensions
    lr_height, lr_width = lr_train_img_np.shape[1:]
    hr_height, hr_width = hr_train_img_np.shape[1:]


    print("LR dimensions:", lr_train_img_np.shape)
    print("HR dimensions:", hr_train_img_np.shape)

    net = skip(
        num_input_channels=config["input_depth"],
        num_output_channels=3,
        num_channels_down=[16, 32, 64, 128, 128],
        num_channels_up=[16, 32, 64, 128, 128],
        num_channels_skip=[4, 4, 4, 4, 4],
        filter_size_down=3,
        filter_size_up=3,
        filter_skip_size=1,
        need_sigmoid=True,
        need_bias=True,
        pad=config["pad"],
        upsample_mode="bilinear",
        downsample_mode="stride",
    )
    net = net.to(device)

    lr_height = lr_train_img_np.shape[1]
    lr_width = lr_train_img_np.shape[2]

    net_input = (
        get_noise(
            config["input_depth"],
            config["INPUT"],
            (lr_height * upsampling_factor, lr_width * upsampling_factor),
        )
        .to(device)
        .detach()
    )

    # Compute number of parameters
    num_params = sum([np.prod(list(p.size())) for p in net.parameters()])
    print("Number of params: %d" % num_params)

    # Loss
    mse = torch.nn.MSELoss().to(device)

    lr_train_img_torch = np_to_torch(lr_train_img_np).to(device)

    net, step = train_dip(
        net,
        net_input,
        lr_train_img_torch,
        config["num_iter"],
        config["learning_rate"],
        config["reg_noise_std"],
    )

    net_input_saved = net_input.detach().clone()

    net.eval()

    with torch.no_grad():
        out = net(net_input_saved)

    out_np = torch_to_np(out)

    # bicubic downsample the output to compare with LR image
    downsampled_out = F.interpolate(out, size=(lr_train_img_np.shape[1],
                                               lr_train_img_np.shape[2]),
                                               mode="bicubic",
                                               align_corners=False,
                                               antialias=True)

    final_loss = mse(downsampled_out, lr_train_img_torch)

    hr_img = np.clip(hr_train_img_np, 0, 1)
    out_img = np.clip(out_np, 0, 1)

    print("HR dimensions:", hr_img.shape)
    print("DIP dimensions:", out_img.shape)

    if hr_img.shape != out_img.shape:
        hr_height, hr_width = out_img.shape[1:]
        hr_img = hr_img[:, :hr_height, :hr_width]
        hr_train_img_np = hr_train_img_np[:, :hr_height, :hr_width]

    assert hr_img.shape == out_img.shape


    # Evaluate PSNR, SSIM, and LPIPS metrics
    psnr, ssim, lpips_score = calculate_metrics(
        hr_img,
        out_img,
        final_loss,
        step,
        device,
    )

    # Show the result
    lr_upsampled_np = F.interpolate(
        lr_train_img_torch,
        size=(out_np.shape[1], out_np.shape[2]),
        mode="bicubic",
        align_corners=False,
        antialias=True
    ).squeeze(0).cpu().numpy()

    # LR, SR, HR
    image_grid = plot_image_grid(
                        [np.clip(lr_upsampled_np, 0, 1),
                        np.clip(out_np, 0, 1),
                        np.clip(hr_train_img_np, 0, 1)])

    # Save the grid image to results folder
    image_results_dir.mkdir(parents=True, exist_ok=True)
    image_grid_path = image_results_dir / lr_train_index
    plt.imsave(image_grid_path, np.clip(image_grid.transpose(1, 2, 0), 0, 1))
    print("Saved output to " + str(image_grid_path))

    # save sr image to results folder
    sr_image_path = image_results_dir / (
        "sr_" + str(upsampling_factor) + "x_" + lr_train_index
    )
    plt.imsave(
        sr_image_path,
        np.clip(out_np.transpose(1, 2, 0), 0, 1),
    )
    print("Saved output to " + str(sr_image_path))

    return image_id, psnr, ssim, lpips_score


def main(config, image_number=None):
    #torch.backends.cudnn.enabled = True
    #torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    upsampling_factor = config["upsampling_factor"]
    dataset = DIV2KDataset(
        hr_dir=resolve_path(config["hr_datapath"]),
        lr_dir=resolve_path(config["lr_datapath"]),
        scale_factor=upsampling_factor,
        patch_size=None,
        noise_experiment=config["noise_experiment"],
        noise_std=config["noise_std"],
    )

    is_subset_run = image_number is None

    evaluation_path = resolve_path(config["evaluation_results_path"])
    image_results_dir = resolve_path(config["image_results_dir"])

    if not is_subset_run:
        image_indices = [image_number - 1]
    else:
        image_index_by_id = {
            hr_path.stem: index
            for index, (hr_path, _) in enumerate(dataset.pairs)
        }
        validation_image_ids = config["validation_image_ids"]
        image_indices = [
            image_index_by_id[image_id] for image_id in validation_image_ids
        ]
        image_ids = list(validation_image_ids)

    if not is_subset_run:
        image_ids = [dataset.pairs[image_indices[0]][0].stem]
        saved_results = {}
    else:
        saved_results = load_evaluation_results(evaluation_path, image_ids)

    write_evaluation_results(
        saved_results, evaluation_path, image_ids, include_mean=False
    )
    for image_id, image_index in zip(image_ids, image_indices):
        if image_id in saved_results:
            print(f"Skipping completed image {image_id}")
            continue
        result = process_image(
            dataset, image_index, device, config, image_results_dir
        )
        saved_results[image_id] = list(result)
        if is_subset_run:
            write_evaluation_results(
                saved_results, evaluation_path, image_ids, include_mean=False
            )

    write_evaluation_results(
        saved_results, evaluation_path, image_ids, include_mean=True
    )
    print(f"Saved validation metrics to {evaluation_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config_path,
        help="Path to the DIP YAML config.",
    )
    parser.add_argument(
        "image_number",
        nargs="?",
        type=int,
        help="Optional 1-based image number to process.",
    )
    args = parser.parse_args()
    main(load_config(args.config), args.image_number)