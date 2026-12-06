import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# Define the Binary Cross Entropy loss function
bce_loss_func = nn.BCELoss()


vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:18]

vgg.eval()

for param in vgg.parameters():
    param.requires_grad = False


class VGGPerceptualLoss(nn.Module):
    def __init__(self, feature_extractor):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def forward(self, fake_x, real_x):
        fake_x = (fake_x - self.mean) / self.std
        real_x = (real_x - self.mean) / self.std
        fake_features = self.feature_extractor(fake_x)
        with torch.no_grad():
            real_features = self.feature_extractor(real_x)
        return F.mse_loss(fake_features, real_features)


pixel_loss_func = VGGPerceptualLoss(vgg)


def discriminator_loss(real_output, fake_output):
    # Loss for real images
    real_loss = bce_loss_func(real_output, torch.ones_like(real_output))
    # Loss for fake images
    fake_loss = bce_loss_func(fake_output, torch.zeros_like(fake_output))

    loss_D = real_loss + fake_loss
    return loss_D


def generator_loss(fake_output, fake_x, real_x):
    # Compare discriminator's output on fake images with target labels of 1
    # adversial loss
    adversial_loss = bce_loss_func(fake_output, torch.ones_like(fake_output))
    # content loss
    pixel_loss_func.to(fake_x.device)
    content_loss = pixel_loss_func(fake_x, real_x)
    loss_G = (0.001 * adversial_loss) + (0.006 * content_loss)
    return loss_G

def generator_loss_16x(fake_output, fake_x, real_x):
    # adversial loss
    adversial_loss = bce_loss_func(fake_output, torch.ones_like(fake_output))
    # content loss
    pixel_loss_func.to(fake_x.device)
    content_loss = pixel_loss_func(fake_x, real_x)

    # reconstruction loss
    reconstruction_loss = nn.L1Loss()(fake_x, real_x)

    loss_G = (0.001 * adversial_loss) + (0.006 * content_loss) + (0.1 * reconstruction_loss)
    return loss_G