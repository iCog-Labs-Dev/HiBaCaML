"""Verified raw arrays for the 28×28 Class-IL benchmarks, in official row order."""

import gzip
import io
import os
import struct
from urllib.error import URLError
from zipfile import ZipFile

import numpy as np

from hibacaml.reporting.integrity import fingerprint


# Fingerprints of arrays decoded from the four independently verified Fashion IDX files.
_FASHION_ARRAYS = (
    "19aa35c6f09cf13fa8409f506119a96fe75b940fb94a947f78c7d0f5fc3a4c29",
    "b324a9bd77ab3dc5cc8852ac17b07d8183c396630bb503d16f7f3b0681988c7a",
    "cd98e034e1880df44f3ca9bb5a71d4e285d7cd5f892d4745432b29afe8ca8c2f",
    "d409736730aa2d09118e06a7463f8e8df560b8858d3229f7c03585fcc4481df9",
)
_KMNIST_FILES = (
    ("kmnist-train-imgs.npz", "11d69e17c8fd294905864aef177fd10c2185e5a3655f4da03d72ea5a64c17a72"),
    ("kmnist-train-labels.npz", "a325c877035602cb9b9ba54f4194a2a1b5f718026a463db5b5e0cdc124c03720"),
    ("kmnist-test-imgs.npz", "692d824896bec8f3c357ebf7a0fe904ed67ac632ce953d0b58f7fbef7bb27d87"),
    ("kmnist-test-labels.npz", "660f13a4705431ea2a6391c41ecbe384cd0d932c595a101ec4f3b8989e785046"),
)


def _npz_array(file):
    with np.load(file, allow_pickle=False) as bundle:
        return bundle["arr_0"]


def _idx(file, dimensions):
    with gzip.GzipFile(fileobj=file) as stream:
        if stream.read(4) != bytes((0, 0, 8, dimensions)):
            raise ValueError("expected an unsigned-byte IDX image or label file")
        shape = struct.unpack(f">{dimensions}I", stream.read(4 * dimensions))
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape)


def _emnist_letters(path):
    arrays = []
    with ZipFile(path) as archive:
        for split in ("train", "test"):
            prefix = f"gzip/emnist-letters-{split}-"
            with archive.open(prefix + "images-idx3-ubyte.gz") as stream:
                arrays.append(_idx(stream, 3).transpose(0, 2, 1).copy())
            with archive.open(prefix + "labels-idx1-ubyte.gz") as stream:
                arrays.append(_idx(stream, 1) - 1)
    return tuple(arrays)


def _kannada(path):
    arrays = []
    with ZipFile(path) as archive:
        for split in ("train", "test"):
            for field in ("X", "y"):
                name = f"Kannada_MNIST_npz/Kannada_MNIST/{field}_kannada_MNIST_{split}.npz"
                arrays.append(_npz_array(io.BytesIO(archive.read(name))))
    return tuple(arrays)


def _get_with_mirror(get_file, name, origin, mirror, *, file_hash, cache_subdir="datasets"):
    options = dict(file_hash=file_hash, hash_algorithm="sha256", cache_subdir=cache_subdir)
    try:
        return get_file(name, origin, **options)
    except Exception as error:
        # Keras wraps urllib failures. Propagate integrity and local filesystem errors.
        if not isinstance(error, URLError) and not isinstance(error.__context__, URLError):
            raise
    return get_file(name, mirror, **options)


def _kmnist(get_file):
    origin = "https://codh.rois.ac.jp/kmnist/dataset/kmnist/"
    mirror = "https://raw.githubusercontent.com/Beichen-Hg/kmnist/802c829ae29f3df5f42721359d0e199f87a9c6e9/"
    return tuple(_npz_array(_get_with_mirror(get_file, name, origin + name, mirror + name,
                                             file_hash=digest, cache_subdir="datasets/kmnist"))
                 for name, digest in _KMNIST_FILES)


def load_benchmark_arrays(dataset):
    """Return (train images, train labels, test images, test labels) without splitting."""
    os.environ.setdefault("KERAS_BACKEND", "jax")
    from keras.utils import get_file

    if dataset == "mnist":
        path = get_file("mnist.npz", "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
                        file_hash="731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1")
        with np.load(path, allow_pickle=False) as bundle:
            return tuple(bundle[name] for name in ("x_train", "y_train", "x_test", "y_test"))
    if dataset == "fashion_mnist":
        from keras.datasets import fashion_mnist

        arrays = tuple(array for split in fashion_mnist.load_data() for array in split)
        if tuple(map(fingerprint, arrays)) != _FASHION_ARRAYS:
            raise ValueError("Fashion-MNIST arrays differ from the official release")
        return arrays
    if dataset == "kmnist":
        return _kmnist(get_file)
    if dataset == "kannada_mnist":
        path = _get_with_mirror(
            get_file, "Kannada_MNIST_npz.zip",
            "https://zenodo.org/records/3359691/files/Kannada_MNIST_npz.zip",
            "https://zenodo.org/api/records/3359691/files/Kannada_MNIST_npz.zip/content",
            file_hash="96267f1fb9b51949875e636b5d1a34ced02e23010f01d26b92f1144a941d9ed3",
        )
        arrays = _kannada(path)
        classes, examples_per_class = 10, (6000, 1000)
    elif dataset == "emnist_letters":
        path = _get_with_mirror(
            get_file, "emnist-gzip.zip", "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
            "https://drive.usercontent.google.com/download?id=1R0blrtCsGEVLjVL3eijHMxrwahRUDK26&export=download&confirm=t",
            file_hash="fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e",
        )
        arrays = _emnist_letters(path)
        classes, examples_per_class = 26, (4800, 800)
    else:
        raise ValueError(f"unknown benchmark dataset {dataset!r}")
    for images, labels, count in zip(arrays[::2], arrays[1::2], examples_per_class):
        n = classes * count
        if (images.shape != (n, 28, 28) or images.dtype != np.uint8 or labels.shape != (n,)
                or not np.array_equal(np.bincount(labels), np.full(classes, count))):
            raise ValueError(f"unexpected {dataset} image population or labels")
    return arrays
