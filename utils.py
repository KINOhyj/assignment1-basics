import functools
import logging
import os
import heapq

from time import perf_counter_ns
from typing import BinaryIO


# 运行计时装饰器，以后就不用在函数中写计时逻辑啦！
def record_duration():
    def decorator(func):
        @functools.wraps(func)  # 必须加！保留原函数的__name__等元信息
        def wrapper(*args, **kwargs):
            t0 = perf_counter_ns()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed_ms = (perf_counter_ns() - t0) / 1e6
                print(f"[{func.__name__}] time cost: {elapsed_ms:.3f} ms")
        return wrapper
    return decorator


# 从原始仓库中借用的数据分块工具
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


# 自定义一个最大堆，用于存放pair频率，确保能够高效率取出频率最高的pair
class MaxHeapItem(object):
    __slots__ = ("freq", "pair")    # 告诉python这个类中只有两个成员，防止其浪费内存空间
    def __init__(self, freq: int, pair: tuple[bytes, bytes]):
        self.freq = freq
        self.pair = pair
        

    def __lt__(self, other: "MaxHeapItem") -> bool:
        if self.freq != other.freq:
            return self.freq > other.freq
        else:
            return self.pair > other.pair


class MaxHeap(object):
    __slots__ = ("heap", "_repr_dict")

    def __init__(self, frequency: dict[tuple[bytes, bytes], int]):
        self.heap = [MaxHeapItem(v, k) for k, v in frequency.items()]
        heapq.heapify(self.heap)


    def pop(self) -> MaxHeapItem:
        return heapq.heappop(self.heap)


    def push(self, item: MaxHeapItem):
        heapq.heappush(self.heap)


    def __len__(self) -> int:
        return len(self.heap)


    def __repr__(self):
        self._repr_dict = {self.heap[i].pair: self.heap[i].freq for i in range(len(self.heap))}
        return f"{self._repr_dict}"
