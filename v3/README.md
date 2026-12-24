# RestorationNet V3

Joint denoising and x2 super-resolution of semiconductor SEM images, with a calibrated map of the pixels to doubt.
Team Byte Forge, Bannari Amman Institute of Technology. Started from the i4C / KLA hackathon entry (V2, in the folder above).

There are two trained V3 models. Pick the one that matches your images:

| Model | Option | Trained on | Use it for |
|---|---|---|---|
| `weights/model_v3.pth`, `.onnx` | default | Simulated chip images and some photos | SEM images of chips |
| `weights/model_v3_kla.pth` | `--model v3-kla` | KLA hackathon images, which are ordinary photos | KLA hackathon images only |

## Run it

    pip install -r requirements.txt
    python run.py input_folder output_folder                 # .npy in, .npy out (2x size, values 0 to 1)
    python run.py input_folder output_folder --uncertainty   # also saves the 90% error half-width per pixel
    python deploy/serve.py 8000                              # web page and REST service on http://localhost:8000
    curl -F file=@scan.png -F out=png localhost:8000/restore -o restored.png

`--model v3-kla` runs the V3 trained on the KLA images, `--model v2` the network submitted to the hackathon, and `--model v2-retrained` that same network with the new chip training. These three need torch: `pip install torch`.
The command line reads .npy. The service also reads .png, .jpg and .tif. Images are grayscale, 16 to 2048 pixels a side.
`Dockerfile` is provided. Its image has not been built or tested; the same steps were tested in a clean Python environment.

## Test it

    pip install -r requirements-dev.txt
    python -m pytest -q tests        # 17 tests, starts the real service

## Results on the KLA images

320 held-out test images. Files are in `results_kla/`.

| Model | PSNR (dB), higher is better | SSIM, higher is better | LPIPS, lower is better |
|---|---:|---:|---:|
| Bicubic | 22.7146 | 0.5364 | 0.4461 |
| V2 submitted | 27.8352 | 0.7611 | 0.3061 |
| **V3 trained on KLA** | **27.9770** | **0.7668** | **0.2862** |

V3 gains 0.14 dB over the submitted V2 (95% range 0.12 to 0.17) and is better on 86% of the images. V3 had extra training on the KLA training images and V2 did not, so this gain cannot be credited to the V3 design alone. `KLA_train_and_compare.ipynb` gives both networks the same extra training, for a fair comparison. It trains new weights and is not the exact run that produced `model_v3_kla.pth`.

The 90% error band covers 90.0% of the test pixels.

## Results on chip images

These use the default V3, not the KLA one.

| Test | BM3D | V2 submitted | V2 retrained | V3 |
|---|---|---|---|---|
| Simulated SEM, PSNR (dB) | 34.01 | 32.14 | 35.37 | 35.50 |
| Real SEM content with added noise, PSNR (dB) | 34.48 | 32.36 | 34.79 | 34.58 |
| Simulated SEM, heavy noise, PSNR (dB) | 29.11 | 18.83 | 29.96 | 30.41 |
| Edge placement error (px) | 0.38 | 0.53 | 0.32 | 0.31 |
| Line width error (px) | 0.265 | 0.437 | 0.153 | 0.135 |
| Defects found at 5% false alarms | 44.0% | 46.5% | 57.0% | 58.0% |
| Defect contrast kept | 69% | 78% | 72% | 66% |

Use V3 for noisy scans of repeating patterns. Use `--model v2-retrained` when noise is light or single defects matter most.

**Calibrate before trusting the error map on a new tool.** Calibrated on simulation, the 90% band covers 76.6% of real-chip pixels.
`recalibrate_real.py` shows how one real reference image brings that to 90.0%.

## Files

- `semirestore/` network, losses, SEM simulator, metrology
- `train_v3.py` training for chip images, `evaluate_all.py` every number in the chip table
- `KLA_train_and_compare.ipynb` Colab notebook that trains V2 and V3 on the KLA images with the same settings
- `results_kla/` scores and the 320 restored test images
- `deploy/` ONNX engine, REST service, exporters; `web/` the browser demo (real chip images: Rothaug et al., CC BY 4.0; photo: BSDS500)
- `runs/` training logs and raw results (`eval.json`)

## Retrain it

Training data are generated, not included. Put these public sets in `sources/` (or set `SEM_SOURCES`), then run `python make_data.py`:
GAN-OPC layouts as `opc/`, BSDS500 as `bsds/`, Urban100 as `urban/`, and the Rothaug et al. metal-layer SEM images (CC BY 4.0) as `icsem/`.

    mkdir -p runs && cp weights/model_v2_best.pth runs/v2_submitted.pth
    python train_v3.py --arch v3 --edge 0.5 --name v3_full --steps 2400
    python train_v3.py --arch v3 --edge 0.5 --name v3_final --init runs/v3_full.pth --smax .4 --gmax .12 --vary --lr 2e-4 --steps 1800
    python calibrate.py && python deploy/export_onnx.py
