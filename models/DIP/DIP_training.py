import torch
import torch.nn.functional as F
from utils.common_utils import optimize

def train_dip(net, net_input, lr_image, num_iter, learning_rate,
              reg_noise_std):
    net_input_saved = net_input.detach().clone()
    noise = net_input_saved.clone()
    step = 0
    mse = torch.nn.MSELoss()

    def closure():
        nonlocal step

        current_input = net_input_saved
        if reg_noise_std > 0:
            current_input = net_input_saved + noise.normal_() * reg_noise_std

        out = net(current_input)

        downsampled = F.interpolate(
            out, size=lr_image.shape[-2:],
            mode="bicubic", align_corners=False, antialias=True
        )
        loss = mse(downsampled, lr_image)
        loss.backward()
        step += 1
        print(f"Step {step}/{num_iter}, Loss: {loss.item():.6f}")
        return loss

    optimize("adam", net.parameters(), closure, learning_rate, num_iter)
    return net, step