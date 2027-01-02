import regex as re

import os

from itertools import repeat
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
from typing import BinaryIO
from concurrent.futures import ProcessPoolExecutor

# 导入全局配置信息
from config import ROOT_DIR, DATA_DIR, GPT_PAT


# 导入全局工具函数
from utils import record_duration, find_chunk_boundaries


PROCESS_NUM = 10
ROUND = 5


# 可并行的预分词实现
def pretokenize(file_path: Path, start: int, end: int ,special_tokens: list[str]) -> dict[tuple[bytes], int]:
    """
    # 文本预分词(可并行)  
    ## 由于预分词和编码可以是一起的，所以我们就直接将预分词和编码合为一体吧，这样每一个线程返回的就都是字节串了！  
    ## Param：  
    **text**: str,要进行预分词的文本  
    **special_tokens**: list[str],需要在预分词前去除，因为特殊token在词表中是一个独立的词汇，不需要通过训练得到
    ## Return：  
    **dict[tuple[bytes], int]**: 预分词后的token频率统计字典
    """
    # 读取该进程所处理的文件块
    with open(file_path, mode="rb") as f:
        f.seek(start)
        text = f.read(end - start).decode(encoding="UTF-8")

    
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
        
    return frequency


@record_duration()
# 实际调用并行进行预分词并汇总频率
def pretokenize_parallelize(
    file_path: Path,
    process_num: int = PROCESS_NUM,
    rounds: int = ROUND,
    record_duration: bool = False
) -> dict[tuple[bytes], int]:
    """
    # pretokenize_parallelize  
    并行预分词
    ## Params:  
    - file: Path,用于指定要进行预分词的文件名
    ## Return:  
    - frequency: dict[tuple[bytes], int],返回预分词后统计出来的token频率字典
    """
    """
    在实际调用并行预分词时，我们需要先对数据文件进行分块处理，这样我们才能调用多个进程来分别进行处理不同的文件块
    那么这里我们就使用原仓库附带的辅助函数`find_chunk_boundaries`
    """
    print(f"[pretokenize_parallelize]:Begin PROCESS:{process_num}, ROUNDS:{ROUND}")
    boundaries = []
    with open(file_path, mode="rb") as f:
        boundaries = find_chunk_boundaries(f, process_num * rounds, b"<|endoftext|>")
    if not boundaries or len(boundaries) != process_num * rounds + 1:
        print(f"[pretokenize_parallelize]: the result of find_chunk_boundaries of {file_path} is wrong, please check...")
        return {}


    frequency: Counter = Counter()
    for r in range(rounds):
        start_time = perf_counter_ns() if record_duration else None
        starts = [boundaries[i] for i in range(r * process_num, (r + 1) * process_num)]
        ends = [boundaries[i] for i in range(r * process_num + 1, (r + 1) * process_num + 1)]
        with ProcessPoolExecutor(max_workers=process_num) as pool:
            for res in pool.map(pretokenize, repeat(file_path), starts, ends, repeat(["<|endoftext|>"])):
                frequency.update(Counter(res))

        if start_time:
            print(f"[pretokenize_parallelize]:ROUND {r},time cost {(perf_counter_ns() - start_time) / 1e6} ms")
    return dict(frequency)



if __name__ == "__main__":
    res = pretokenize_parallelize(DATA_DIR / "TinyStoriesV2-GPT4-train.txt")
