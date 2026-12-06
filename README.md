# dl4m_final

## About

Lorem ipsum or something

## Setup

1. After cloning the repository onto your machine, you must download the [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013?resource=download)

2. Extract the contents and move it into the 'data' folder.

3. To run these files on VSCode, make sure your Python environment has the following (install with pip)

    - python -m pip install torch torchvision pillow scikit-learn pandas
    - python -m pip install git+https://github.com/openai/CLIP.git
    - python -m pip install "transformers>=4.56.0"

4. DINOv3 requires that you [request permission to access their models](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) 
    1. Go to Huggingface using the link above.
    2. Login/Sign up and fill out your information.
    3. Once granted access, return to your python environment and run 'hf auth login'. Log in, and you will be able to run the model.

## How To Run

Command structure between all 4 models:

```python (name of python file).py "path\to\folder" [--validation ratio] [--batch-size] [--epochs]```


