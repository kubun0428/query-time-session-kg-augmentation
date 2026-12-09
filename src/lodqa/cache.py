from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import time
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class LruCache(Generic[K, V]):
    maxsize: int = 1024
    _data: OrderedDict[K, V] = field(default_factory=OrderedDict)
    hits: int = 0
    misses: int = 0

    def has(self, key: K) -> bool:
        return key in self._data

    def get(self, key: K) -> V | None:
        if key in self._data:
            self.hits += 1
            self._data.move_to_end(key)
            return self._data[key]
        self.misses += 1
        return None

    def set(self, key: K, value: V) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)


@dataclass
class TtlLruCache(Generic[K, V]):
    """Bounded in-memory TTL cache for external responses."""

    maxsize: int = 1024
    ttl_seconds: float = 86_400
    _data: OrderedDict[K, tuple[float, V]] = field(default_factory=OrderedDict)
    hits: int = 0
    misses: int = 0

    def has(self, key: K) -> bool:
        value = self.get(key)
        if value is None:
            return False
        self.hits -= 1
        return True

    def get(self, key: K) -> V | None:
        item = self._data.get(key)
        if item is None:
            self.misses += 1
            return None
        created_at, value = item
        if time.monotonic() - created_at > self.ttl_seconds:
            del self._data[key]
            self.misses += 1
            return None
        self.hits += 1
        self._data.move_to_end(key)
        return value

    def set(self, key: K, value: V) -> None:
        self._data[key] = (time.monotonic(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)
