from setuptools import find_packages, setup

setup(
    name="asg",
    version="1.0.0",
    description="Aggregate Semantic Grouping: compositional token embeddings with Product Quantization",
    url="https://github.com/KavinRV/Aggregate-Semantic-Grouping",
    license="MIT",
    license_files=["LICENSE", "licenses/*"],
    packages=find_packages(include=["asg", "asg.*"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.4", "transformers>=4.51,<5", "datasets>=3.5", "accelerate>=1.6", "evaluate", "seqeval",
        "scikit-learn", "numpy", "sentencepiece", "protobuf", "tqdm",
        "faiss-gpu-cu12 ; sys_platform == 'linux' and platform_machine == 'x86_64'",
        "faiss-cpu ; sys_platform != 'linux' or platform_machine != 'x86_64'",
    ],
)
