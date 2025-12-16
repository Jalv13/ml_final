# ProGAN Face Generator

ML final project - progressive growing GAN that generates realistic faces.

## Setup

    ```bash
    python -m venv venvW
    source venv/Scripts/activate  # or venv\bin\activate on linux
    pip install -r requirements.txt
    ```

## Dataset

Download FFHQ from Kaggle and put it in the `FFHQ/` folder:
https://www.kaggle.com/datasets/arnaud58/flickrfaceshq-dataset-ffhq/data

## Training

    ```bash
    python Train.py
    ```

Checkpoints save to `output/checkpoints/`, samples to `output/samples/`.

## Resume Training

Training automatically resumes from `output/checkpoints/latest.pt` if it exists.

- Theres a bunch of other args you can throw in to adjust how often it generates samples etc.
- give it a read if you care

## Results

Started at 4x4, worked up to 128x128. Final FID around 12.19. `amd 7950x3d, rtx4090`
