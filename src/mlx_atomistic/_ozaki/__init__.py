"""Ozaki-II products with CPU defaults and an explicit real Metal backend."""

from .packing import pack_words, unpack_words
from .reference import GemmInfo, gemm

__all__ = ["GemmInfo", "gemm", "pack_words", "unpack_words"]
