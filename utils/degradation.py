import numpy as np

def add_noise(image, noise_std, seed=2005):
    """
    Add Gaussian noise to an image.

    Args:
        image (numpy.ndarray): Input image.
        noise_std (float): Standard deviation of the Gaussian noise.

    Returns:
        numpy.ndarray: Noisy image.
    """
    np.random.seed(seed)
    noise = np.random.normal(0, noise_std, image.shape)
    noisy_image = image + noise
    noisy_image = np.clip(noisy_image, 0, 1)  # Ensure pixel values are in [0, 1]
    return noisy_image
