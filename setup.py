#!/usr/bin/env python
# -*- encoding: utf-8 -*-
from setuptools import setup

setup(
    name="surffwi",
    version="0.0.1",
    license="MIT License",
    description="SurfFWI: data-driven surface-wave full waveform inversion",
    author="SurfFWI developing team",
    url="https://github.com/ChaoFu-imu/surfaceFWI",
    py_modules=["forward"],
    install_requires=[
        "torch>=1.10",
        "numpy>=1.21",
        "scipy",
        "matplotlib",
        "deepwave>=0.0.18",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Operating System :: Unix",
        "Operating System :: Microsoft :: Windows",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: MIT License",
    ],
    keywords=["seismology", "surface wave", "full waveform inversion",
              "deep learning", "shear-wave velocity"],
    python_requires=">=3.9",
)
