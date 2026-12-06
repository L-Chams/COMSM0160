import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


# Generate and visualise images at each epoch.
def visualise_generated_images(generator, sample_lr, sample_hr, epoch, image_dir):
    generator.eval()
    with torch.no_grad():
        generated_images = generator(sample_lr)
        generated_images = generated_images.clamp(0.0, 1.0)

    combined_dir = os.path.join(image_dir, "combined")
    individual_dir = os.path.join(image_dir, "individual")
    os.makedirs(combined_dir, exist_ok=True)
    os.makedirs(individual_dir, exist_ok=True)

    for index, (lr_image, sr_image, hr_image) in enumerate(
        zip(sample_lr, generated_images, sample_hr)
    ):
        sr_np = sr_image.detach().cpu().numpy()
        lr_upsampled_np = (
            F.interpolate(
                lr_image.unsqueeze(0),
                size=(sr_np.shape[1], sr_np.shape[2]),
                mode="bicubic",
                align_corners=False,
                antialias=True
            )
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
        )
        hr_np = hr_image.detach().cpu().numpy()

        lr_upsampled_np = np.clip(lr_upsampled_np, 0.0, 1.0)
        sr_np = np.clip(sr_np, 0.0, 1.0)
        hr_np = np.clip(hr_np, 0.0, 1.0)

        combined_np = np.concatenate(
            [lr_upsampled_np, sr_np, hr_np],
            axis=2,
        )

        combined_path = os.path.join(
            combined_dir, f"combined_epoch_{epoch}_{index}.png"
        )
        sr_path = os.path.join(individual_dir, f"sr_epoch_{epoch}_{index}.png")

        plt.imsave(combined_path, combined_np.transpose(1, 2, 0))
        plt.imsave(sr_path, sr_np.transpose(1, 2, 0))
        print(f"Saved output to {combined_path}")
        print(f"Saved output to {sr_path}")

    generator.train()




# Visualise the loss from the training part
def visualise_loss(losses_D, losses_G, image_dir, loss_type):
    # save the loss plot
    plt.figure(figsize=(10, 5))

    plt.plot(losses_D, label="Discriminator Loss")
    plt.plot(losses_G, label="Generator Loss")

    plt.xlabel(loss_type)
    plt.ylabel("Loss")
    plt.title(f"Generator and Discriminator Loss ({loss_type})")
    plt.legend()
    plt.grid(True)

    # Save the plot
    file_path = os.path.join(image_dir, f"loss_{loss_type.lower()}.png")
    plt.savefig(file_path, bbox_inches="tight")

    # Display the plot
    # plt.show()
