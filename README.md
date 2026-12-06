\## Dependencies

Install PyTorch, torchvision, NumPy, Pillow, Matplotlib, PyYAML, scikit-image,
and LPIPS.

To run each model, you can run the following commands from the project root.

```bash
python -m models.DIP.DIP_SISR                         # defaults to 8x
python -m models.DIP.DIP_SISR --config configs/dip_x16.yml
python -m models.DIP.DIP_SISR 1                       # one image
python -m models.GAN.GAN_SISR                         # defaults to 8x
python -m models.GAN.GAN_SISR --config configs/gan_x16.yml
```

DIP uses `validation_image_ids` from its config file, unless an image number (by position in the dataset) is passed in. You can change the dataset and parameters in the config file.

By default, the GAN file will load in the trained model if available (the file should be specified in the configuration file).

You should ensure the dataset is available in data/, and the HR/LR sets have paired images.
For the purpose of demonstration, I have included the subset of the DIV2K validation set
that I used for analysis. If running training for the GAN, make sure the training dataset is available.

I have also included the file i used to generate the bicubic baseline, which can be run with:

```bash
python -m models.Bicubic.validate
```