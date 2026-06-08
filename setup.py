from setuptools import find_packages
from setuptools import setup

with open("README.md") as f:
    long_description = f.read()

setup(
    name="audio-tokenizer-train",
    version="1.0.0",
    classifiers=[
        "Intended Audience :: Developers",
        "Natural Language :: English",
        "Programming Language :: Python :: 3",
        "Topic :: Multimedia :: Sound/Audio",
        "Topic :: Software Development :: Libraries",
    ],
    description="HF-compatible training and inference code for MOSS/CAT audio tokenizers.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="",
    author_email="",
    url="https://github.com/Mi221e/Audio-Tokenizer-Train",
    license="MIT",
    packages=find_packages(),
    keywords=["audio", "tokenizer", "codec", "machine learning"],
    install_requires=[
        "argbind>=0.3.7",
        "descript-audiotools>=0.7.2",
        "einops",
        "numpy",
        "PyYAML",
        "torch",
        "torchaudio",
        "tqdm",
        "tensorboard",
        "transformers>=4.51.0",
        "accelerate",
        "safetensors",
        "jiwer",
        "rapidfuzz",
        "soundfile",
        "protobuf<3.20,>=3.19.2",
        "wandb==0.17.9",
    ],
    extras_require={
        "dev": [
            "pytest",
            "pytest-cov",
            "pynvml",
            "psutil",
            "pandas",
            "onnx",
            "onnx-simplifier",
            "seaborn",
            "jupyterlab",
            "watchdog",
            "pesq",
            "tabulate",
            "encodec",
        ],
    },
)
