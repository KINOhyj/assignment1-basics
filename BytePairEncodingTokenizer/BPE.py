from BytePairEncodingTokenizer.pretokenize import pretokenize_parallelize
from config import DATA_DIR
from pympler.asizeof import asizeof
from sys import getrefcount
from utils import MaxHeapItem, MaxHeap
from time import perf_counter

import psutil
import pickle
import heapq



T0 = perf_counter()
LAST_T = T0

# 统一一下提示信息打印格式
def log_stage(msg: str):
    global LAST_T
    now = perf_counter()
    mem_mb = psutil.Process().memory_info().rss / (1024 ** 2)
    print(
        f"[train] {msg} | current spent: {now - LAST_T:.2f}s | total spent: {(now - T0)/60:.2f}m | memory spent: {mem_mb:.1f} MiB",
        flush=True,
    )
    LAST_T = now

    
# 初始化词表
def init_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    """
    # 初始化词表  
    ## Param:  
    **special_tokens**: list[bytes],要填入词表的特殊token，他们被当作单独的token对待
    ## Return:  
    **vocab** : dict[int, bytes],对应着token_id:token
    由于BBPE以字节为最小合并单位，所以初始词表为0-255个初始字节加上特殊token
    """
    vocab: dict[int, bytes] = {k: bytes([k]) for k in range(256)}
    idx = len(vocab)
    for token in special_tokens:
        vocab[idx] = token.encode(encoding="UTF-8")
        idx += 1

    return vocab


# 将预分词后得到的字节频率字典分解成单字节列表和频次表
def parse_prefrequency(frequency: dict[tuple[bytes], int]) -> tuple[list[list[bytes]], list[int]]:
    """
    # 处理预分词后的频率字典，将其分解成单字节列表和频次表  
    ## Param:  
    **frequency**: dict[tuple[bytes], int],预分词后得到的频率字典  
    ## Return:  
    **words**: list[list[bytes]],每一个分词后token的单字节列表，将每一个token按照单字节分离  
    **frequency_**: list[int]],该token的出现频率  
    """
    words: list[list[bytes]] = []
    frequencies: list[int] = [] 
    
    for token, freq in frequency.items():
        words.append([bytes([b]) for b in token])    # 由于遍历每一个字节python会将其转换为整数，我们需要显式转换为字节
        frequencies.append(freq)
        
    return words, frequencies


# 首次扫描
def init_frequency(words: list[list[bytes]], frequency: list[int]) -> (
    dict[tuple[bytes, bytes], int], 
    dict[tuple[bytes, bytes], set[int]], 
    MaxHeap
    ):
    """
    # 首次扫描分离得到的token列表和频率列表，统计同一个token内字节对的频率
    ## Param:  
    **words**: list[list[bytes],token列表  
    **frequency**: list[int],token频率表  
    ## Return:  
    **pair_counts**: dict[tuple[bytes, bytes], int],统计到的字节对出现频率  
    **pair_index**: dict[tuple[bytes, bytes], set[int]],每一个字节对在`words`中出现的token索引  
    **heap**: MaxHeap,通过得到的pair_count构建的最大堆
    """
    # 创建pair_counts和pair_index
    pair_counts: dict[tuple[bytes, bytes], int] = {}
    pair_index: dict[tuple[bytes, bytes], set[int]] = {}

    # 然后遍历words开始统计pair
    for word_idx in range(len(words)):
        word = words[word_idx]
        size = len(word)
        for i in range(size - 1):
            pair = (word[i], word[i + 1])
            pair_counts[pair] = pair_counts.get(pair, 0) + frequency[word_idx]

            if pair not in pair_index:
                pair_index[pair] = set()
            pair_index[pair].add(word_idx)
            
    # 构建最大堆
    heap = MaxHeap(pair_counts)
    
    return pair_counts, pair_index, heap


# 状态更新函数
def update(
    best_pair: tuple[bytes, bytes],
    pair_counts: dict[tuple[bytes, bytes], int],
    pair_index: dict[tuple[bytes, bytes], set[int]],
    words: list[list[bytes]],
    frequency: list[int],
    heap: MaxHeap
):
    """
    # 更新当前训练状态  
    ## Param:  
    **best_pair**: tuple[bytes, bytes],从最大堆弹出的当前频率最高pair中字典序最高的pair  
    **pair_counts**: dict[tuple[bytes, bytes], int],当前统计的pair出现频率  
    **pair_index**: dict[tuple[bytes, bytes], set[int]],每一个pair在words中出现的索引集合  
    **words**: list[list[bytes]],当前阶段的语料  
    **frequency**: list[int],和words对齐的字节频率(但是我们不会修改它，只会使用其中的值用于更新计数)  
    **heap**: MaxHeap，当前维护的token pair最大堆(在这里我们不会弹出元素，我们只需要向其中压入最新频率即可)
    """
    # 记录本次状态更新中被影响的pair
    influenced_pair: set[tuple[bytes, bytes]] = set()

    new_token = best_pair[0] + best_pair[1]

    # 提前复制好一份索引集合,防止循环中修改报错
    best_pair_index = pair_index.pop(best_pair, ())
    del pair_counts[best_pair]    # 不需要用到，直接del
    

    """
    接下来就是我们的三步走，旧账清零、原地合并和记上新账啦！  
    但是这里有一个比较方便的思路，说实话，一开始我的思路是：  
    我遍历每一个best_pair出现过的词，然后去写条件判断专门修改受影响的pair，其余不变，但是写着写着我发现代码结构越来越乱而且逻辑很容易错乱  
    所以我询问了`Gemini`,它告诉我说其实远不用这么复杂，其实我们只需要全量修改就行，也就是直接遍历受影响词中的每一个pair，并且对每一个pair  
    都作修改就行，我愣了一下，好像真是这么回事：  
    如果咱们在减去合并前被影响的pair时，全量修改(也就是遍历每一个pair然后修改其计数为-=frequency),  
    然后再更新每一个受影响的word，合并其中出现的best_pair为新token  
    最后再全量遍历一次更新后的word，再把所有pair的计数加回来，我们分析一下就会发现：  
    不受影响的pair计数会在后一次全量扫描中被加回来，而受影响的pair则不会，它们的计数则会被前一次全量扫描中减去！  
    虽然我们是在做两次全量遍历，可是我们并不是在浪费计算，即使我们只更新被影响的pair，我们其实也是要全量遍历的，只不过不是全量修改而已，  
    但是我们完全可以用多出来的几次修改来简化我们的代码分支和表达，这是完全值得的！  
    """
    for idx in best_pair_index:
        word = words[idx]
        new_word = []
        size = len(word)
        

        # 旧账清零：把这个词合并前的所有相邻pair从pair_counts里减去它的词频。
        for i in range(size - 1):
            new_pair = (word[i], word[i + 1])
            
            pair_counts[new_pair] = pair_counts.get(new_pair, 0) - frequency[idx]
            if pair_counts[new_pair] <= 0:
                del pair_counts[new_pair]
                
            if new_pair in pair_index:
                pair_index[new_pair].discard(idx)
                if not pair_index[new_pair]:
                    del pair_index[new_pair]
                    
            influenced_pair.add(new_pair)
                
        # 原地合并：把这个词里的 b"l", b"o" 替换成 b"lo"。            
        i = 0
        while i < size:
            if i < size - 1 and (word[i], word[i + 1]) == best_pair:
                new_word.append(new_token)
                i += 2
            else:
                new_word.append(word[i])
                i += 1

        # 记上新账：把合并后新序列里的相邻pair加回pair_counts和pair_to_words
        size = len(new_word)
        for i in range(size - 1):
            new_pair = (new_word[i], new_word[i + 1])
            
            pair_counts[new_pair] = pair_counts.get(new_pair, 0) + frequency[idx]

            if new_pair not in pair_index:
                pair_index[new_pair] = {idx}
            else:
                pair_index[new_pair].add(idx)
            
            influenced_pair.add(new_pair)

        words[idx] = new_word
    
    # 最后把频次发生变化的pair压进最大堆heap
    for pair in influenced_pair:
        if pair_counts.get(pair, 0) != 0:
            heapq.heappush(heap.heap, MaxHeapItem(pair_counts[pair], pair))


# 训练总函数
def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    # 训练总循环  
    ## Param:  
    **input_path**: str,训练数据的文件路径  
    **vocab_size**: int,词表大小  
    **special_tokens: list[str],特殊字符  
    ## Return:  
    **vocab**: dict[int, bytes],训练出来的词表  
    **merge**: list[tuple[bytes, bytes]],训练过程中的合并记录
    """
    start_time = perf_counter()
    # 初始化词表和merge
    vocab: dict[int, bytes] = init_vocab(special_tokens)
    origin_vocab_size = len(vocab)
    merge: list[tuple[bytes, bytes]] = []

    # 进行预分词得到初始频率字典
    freq_ = pretokenize_parallelize(input_path, 10, 40, record_duration=True)
    log_stage("pretokenize finshed")

    # 随后分解并得到words和新的frequency列表
    words, frequency = parse_prefrequency(freq_)
    del freq_    # 释放delete节省内存
    log_stage("parse_prefrequency finshed")

    # 然后进行首次扫描，得到pair_counts,pair_index和最大堆
    pair_counts, pair_index, heap = init_frequency(words, frequency)
    
    # 开始训练循环
    log_stage("beginning merge loop")
    while len(vocab) < vocab_size:
        
        # 弹出最高频率的pair
        max_item = heap.pop()
        freq = max_item.freq
        best_pair = max_item.pair
        while freq != pair_counts.get(best_pair, 0):
            max_item = heap.pop()
            freq = max_item.freq
            best_pair = max_item.pair
        
        # 然后更新merges和vocab
        merge.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = new_token

        # 更新状态
        update(
            best_pair,
            pair_counts,
            pair_index,
            words,
            frequency,
            heap
        )

        # 每100次合并打印一次提示信息
        if (len(vocab) - origin_vocab_size) % 100 == 0:
            log_stage(f"{len(vocab) - origin_vocab_size} merges finished")  
                  
    log_stage("train finished")
    return vocab, merge



if __name__ == "__main__":
    vocab, merge = train_bpe(DATA_DIR / "owt_train.txt", 32000, ["<|endoftext|>"])
    with open(DATA_DIR / "owt-tokenizer.pkl", mode="wb") as f:
        pickle.dump({"vocab": vocab, "merge": merge}, f, protocol=pickle.HIGHEST_PROTOCOL)
