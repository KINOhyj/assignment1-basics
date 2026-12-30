import regex as re

import os

from time import perf_counter_ns
from typing import BinaryIO

# 导入全局配置信息
from config import ROOT_DIR, DATA_DIR, GPT_PAT





# 可并行的预分词实现
def pretokenize(text: str, special_tokens: list[str], record_duration: bool = False) -> dict[tuple[bytes], int]:
    """
    # 文本预分词(可并行)  
    ## 由于预分词和编码可以是一起的，所以我们就直接将预分词和编码合为一体吧，这样每一个线程返回的就都是字节串了！  
    ## Param：  
    **text**: str,要进行预分词的文本  
    **special_tokens**: list[str],需要在预分词前去除，因为特殊token在词表中是一个独立的词汇，不需要通过训练得到
    ## Return：  
    **dict[tuple[bytes], int]**: 预分词后的token频率统计字典
    """
    # 如果启用计时，start_time则不为None
    start_time = perf_counter_ns() if record_duration else None
    
    """
    首先去除文本中的特殊字符串,但是，值得注意的是，如果我们只是单纯地去除特殊token的话，那么两篇不同的文章就会被合并在一起
    所以，我们不仅需要去除特殊字符，同时也要将特殊字符连接的两段文本进行分割。  
    (当然，如果设想一种情况，这个特殊字符不一定代表文章结束，它可能代表着某种情绪如`<|happy|>`之类的标记，我们也要分割吗?答案是必须分割：  
    因为我们是在训练一个词表，而不是开始训练Transformer，这并不会影响后续模型理解语义，所以我们这里分割开来并不影响训练效果)
    """
    # 首先需要将特殊token按照从长到短进行排序，防止正则表达式的`|`优先重复匹配先出现的短token而忽略可能内部存在重复的的长token
    special_tokens.sort(key=len, reverse=True)
    
    # 随后将原始文本从特殊token处分割
    special_tokens_pattern = "|".join([re.escape(token) for token in special_tokens]) if special_tokens else None
    text_splited = re.split(special_tokens_pattern, text) if special_tokens_pattern else [text]

    # 然后就可以使用GPT-2正则进行分词啦!
    frequency = {}        # 先创建一个字典用于存储分词后的子串频率统计
    for txt in text_splited:
        if not txt:
            continue

        for seq in GPT_PAT.finditer(txt):
            seq = seq.group().encode(encoding="UTF-8")
            frequency[seq] = frequency.get(seq, 0) + 1    

    if start_time:
        print(f"[pretokenize]time cost:{((perf_counter_ns() - start_time) / 1000000)}ms")
        
    return frequency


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



if __name__ == "__main__":
    freq = pretokenize("我是中国人，我爱中国.<|EndOfText|>Tom went school", ["<|EndOfText|>"], record_duration=True)
    print(freq)
