from utils.evaluation_metrics import calculate_psnr, calculate_ssim, calculate_lpips

def calculate_metrics(
    hr_img,
    out_img,
    final_loss,
    step,
    device,
):
    """
    Calculate evaluation metrics (PSNR, SSIM, LPIPS) for the generated images.
    """
    # Evaluate PSNR
    psrn_gt = calculate_psnr(hr_img, out_img)

    # Evaluate SSIM
    ssim_score = calculate_ssim(hr_img, out_img)

    lpips_score = calculate_lpips(hr_img, out_img, device)

    print(
        f"Iteration: {step} | Loss: {final_loss.item():.6f} | "
        f"PSNR_gt: {psrn_gt:.2f} | "
        f"SSIM: {ssim_score:.4f} | "
        f"LPIPS: {lpips_score:.4f}"
    )
    return psrn_gt, ssim_score, lpips_score