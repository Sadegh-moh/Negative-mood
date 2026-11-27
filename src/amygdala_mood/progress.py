from __future__ import annotations

from typing import Any, Iterable, TypeVar

T = TypeVar("T")

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # Progress bars are optional at runtime.
    _tqdm = None


def progress(iterable: Iterable[T], **kwargs: Any) -> Iterable[T]:
    return _tqdm(iterable, **kwargs) if _tqdm is not None else iterable

