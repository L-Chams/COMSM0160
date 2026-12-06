import argparse
import os
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import yaml
from utils.save_checkpoint import save_checkpoint
from utils.dataset import DIV2KDataset


from models.GAN.networks import Generator, Discriminator
from models.GAN.loss_functions import discriminator_loss, generator_loss, generator_loss_16x
from models.GAN.GAN_evaluation import validate_and_evaluate
from models.GAN.visualise import visualise_generated_images, visualise_loss

project_root = Path(__file__).resolve().parents[2]
default_config_path = project_root / "configs" / "gan_x8.yml"


def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        return config


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else project_root / path


def resolve_config_path(config, key, default=None):
    path = config.get(key) or default
    return resolve_path(path) if path is not None else None

# Load datasets and format images
def create_dataloaders(config):
    upsampling_factor = config["upsampling_factor"]
    batch_size = config["batch_size"]
    train_dataset = DIV2KDataset(
        hr_dir=resolve_path(config["train_hr"]),
        lr_dir=resolve_path(config["train_lr"]),
        scale_factor=upsampling_factor,
        patch_size=config["patch_size"],
    )
    validation_dataset = DIV2KDataset(
        hr_dir=resolve_path(config["valid_hr"]),
        lr_dir=resolve_path(config["valid_lr"]),
        scale_factor=upsampling_factor,
        patch_size=None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    return train_loader, validation_loader


# Train generator with MSE loss before adversarial training
def pretrain_generator(lr_input, hr_target, optim_G, gan_G, device):
    real_x = hr_target.to(device)
    fake_x = gan_G(lr_input.to(device))

    loss_G = nn.MSELoss()(fake_x, real_x)

    optim_G.zero_grad()
    loss_G.backward()
    optim_G.step()

    return loss_G

def training(lr_input, hr_target, optim_G, optim_D, gan_G, gan_D, device):
    """Training step for the Discriminator"""
    real_x = hr_target.to(device)
    real_output = gan_D(real_x)
    fake_x = gan_G(lr_input.to(device)).detach()
    fake_output = gan_D(fake_x)
    loss_D = discriminator_loss(real_output, fake_output)

    # Backpropagate the discriminator loss and update its parameters
    optim_D.zero_grad()
    loss_D.backward()
    optim_D.step()

    """Training step for the Generator"""
    for parameter in gan_D.parameters():
        parameter.requires_grad = False

    fake_x = gan_G(lr_input.to(device)).to(device)
    fake_output = gan_D(fake_x)
    # Compute the generator loss using the appropriate function based on the upsampling factor
    if gan_G.upsampling_factor == 16:
        # includes reconstruction loss for 16x upsampling
        loss_G = generator_loss_16x(fake_output, fake_x, real_x)
    else:
        loss_G = generator_loss(fake_output, fake_x, real_x)

    # Backpropagate the generator loss and update its parameters
    optim_G.zero_grad()
    loss_G.backward()
    optim_G.step()

    for parameter in gan_D.parameters():
        parameter.requires_grad = True

    return loss_D, loss_G


def main(config):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    train_loader, validation_loader = create_dataloaders(config)

    # Load config params
    upsampling_factor = config["upsampling_factor"]
    batch_size = config["batch_size"]
    padding_mode = config["padding_mode"]
    leaky_slope = config["leaky_slope"]
    pretrain_epochs = config["pretrain_epochs"]
    num_epoch = config["num_epoch"]

    checkpoint_dir = resolve_config_path(
        config,
        "checkpoint_dir",
        f"training_checkpoints_x{upsampling_factor}",
    )
    trained_generator_path = resolve_config_path(
        config,
        "trained_generator_path",
        checkpoint_dir / f"gan_x{upsampling_factor}_trained_generator.pth",
    )
    pretrained_generator_path = resolve_config_path(
        config, "pretrained_generator_path"
    )
    resume_checkpoint_path = resolve_config_path(config, "resume_checkpoint_path")

    image_dir = resolve_path(config["training_results_dir"])
    evaluation_path = resolve_path(config["evaluation_results_dir"]) / "evaluation_results.csv"

    # Ensure directories exist
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(evaluation_path.parent, exist_ok=True)

    # Create generator and discriminator
    gan_G = Generator(upsampling_factor=upsampling_factor, padding_mode=padding_mode).to(device)
    gan_D = Discriminator(leaky_slope=leaky_slope).to(device)

    # Define separate Adam optimisers for generator and discriminator
    optim_G = torch.optim.Adam(gan_G.parameters(), lr=0.0001)
    # reduced learning rate for discriminator to stabilise training
    optim_D = torch.optim.Adam(gan_D.parameters(), lr=0.00001)

    # if a trained generator exists, skip training and run evaluation
    if trained_generator_path and trained_generator_path.is_file():
        trained_generator = torch.load(trained_generator_path, map_location=device)
        generator_state = (
            trained_generator.get("generator_state_dict", trained_generator)
            if isinstance(trained_generator, dict)
            else trained_generator
        )
        gan_G.load_state_dict(generator_state)
        print(f"Loaded trained generator from {trained_generator_path}.")
        validate_and_evaluate(
            gan_G,
            validation_loader,
            device,
            evaluation_path,
            save_generated_images=True,
            crop_hr_to_generated=True,
        )
        return

    # Initialise the list to store the losses for each epoch
    iteration_losses_D = []
    iteration_losses_G = []
    epoch_losses_D = []
    epoch_losses_G = []

    start_epoch = 0
    # if a resume checkpoint is provided, load the model and optimiser states to resume training
    if resume_checkpoint_path:
        checkpoint = torch.load(resume_checkpoint_path, map_location=device)
        gan_G.load_state_dict(checkpoint["generator_state_dict"])
        gan_D.load_state_dict(checkpoint["discriminator_state_dict"])
        optim_G.load_state_dict(checkpoint["generator_optimizer_state_dict"])
        optim_D.load_state_dict(checkpoint["discriminator_optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        print(
            f"Resuming training from checkpoint {resume_checkpoint_path} "
            f"at epoch {start_epoch}."
        )
    elif pretrained_generator_path:
        pretrained_generator = torch.load(
            pretrained_generator_path, map_location=device
        )
        generator_state = (
            pretrained_generator.get("generator_state_dict", pretrained_generator)
            if isinstance(pretrained_generator, dict)
            else pretrained_generator
        )
        gan_G.load_state_dict(generator_state)
        print(f"Loaded pretrained generator from {pretrained_generator_path}.")
    else:
        print("No trained, resume, or pretrained generator found. Starting pretraining.")

        for epoch in range(pretrain_epochs):
            total_loss = 0
            for hr_target, lr_input, image_id in train_loader:
                loss = pretrain_generator(lr_input, hr_target, optim_G, gan_G, device)
                total_loss += loss.detach().item()

            print(
                f"Pretrain Epoch [{epoch + 1}/{pretrain_epochs}] | "
                f"Loss {total_loss / len(train_loader):.4f}"
            )

    print(f"Starting adversarial training for {num_epoch} epochs.")
    # Sample a batch of images for visualisation during training
    sample_hr, sample_lr, _ = next(iter(train_loader))
    sample_hr = sample_hr[:batch_size].to(device)
    sample_lr = sample_lr[:batch_size].to(device)

    for epoch in range(start_epoch, num_epoch):
        print(f"Epoch [{epoch + 1}/{num_epoch}]")
        start_time = time.time()
        total_loss_D, total_loss_G = 0, 0

        for hr_target, lr_input, image_id in train_loader:
            loss_D, loss_G = training(
                lr_input, hr_target, optim_G, optim_D, gan_G, gan_D, device
            )

            iteration_losses_D.append(loss_D.detach().item())
            iteration_losses_G.append(loss_G.detach().item())
            total_loss_D += loss_D.detach().item()
            total_loss_G += loss_G.detach().item()

        epoch_losses_D.append(total_loss_D / len(train_loader))
        epoch_losses_G.append(total_loss_G / len(train_loader))

        # Save model checkpoints every 25 epochs
        if (epoch + 1) % 25 == 0:
            save_checkpoint(epoch + 1, gan_G, gan_D, optim_G, optim_D, checkpoint_dir)

        # losses once per epoch
        print(
            f"Iteration Loss - Epoch [{epoch + 1}/{num_epoch}] | Loss_D {iteration_losses_D[-1]:.4f} | Loss_G {iteration_losses_G[-1]:.4f} | Time: {time.time() - start_time:.2f} sec"
        )
        print(
            f"Epoch loss - Epoch [{epoch + 1}/{num_epoch}]  | Loss_D {epoch_losses_D[-1]:.4f} | Loss_G {epoch_losses_G[-1]:.4f} | Time: {time.time() - start_time:.2f} sec"
        )

        # Display and save generated images every 25 epochs
        if (epoch + 1) % 25 == 0:
            visualise_generated_images(gan_G, sample_lr, sample_hr, epoch + 1, image_dir)

    # Visualise the loss through a plot
    visualise_loss(iteration_losses_D, iteration_losses_G, image_dir,
                   "Iteration")
    visualise_loss(epoch_losses_D, epoch_losses_G, image_dir, "Epoch")

    # Save the final trained generator weights
    if trained_generator_path:
        trained_generator_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(gan_G.state_dict(), trained_generator_path)
    last_epoch = max(start_epoch, num_epoch)
    if last_epoch > 0 and last_epoch % 25:
        save_checkpoint(last_epoch, gan_G, gan_D, optim_G, optim_D, checkpoint_dir)

    # run evaluation on the validation set after training
    validate_and_evaluate(
        gan_G,
        validation_loader,
        device,
        evaluation_path,
        save_generated_images=True,
        crop_hr_to_generated=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config_path,
        help="Path to the GAN YAML config.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    main(config)