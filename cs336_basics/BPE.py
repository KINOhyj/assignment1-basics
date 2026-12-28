



""" 词表初始化"""
def init_vocab() -> dict[int, bytes]:
    """
    # init_vocab: 构造初始词表
    ## Return: dict[int, bytes]
    由于我们的BBPE是以字节为最小单位进行分词的，所以我们最初的词表应当是所有字节(0-255)
    """
    pass


""" 预分词"""
def pretokenize(text: str) -> list[str]:
    """
    # pretokenize: 预分词
    ## Param:  text: str
    ## Return: 
    """
    pass



"""Compute BPE merges"""


"""Special tokens"""


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str]
) -> dict[int, bytes], list[tuple[bytes, bytes]]:
    pass
