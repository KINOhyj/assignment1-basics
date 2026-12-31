

# 初始化词表
def init_vocab(special_tokens: list[bytes]) -> dict[int, bytes]:
    """
    # 初始化词表  
    ## Param:  
    **special_tokens**: list[bytes],要填入词表的特殊token，他们被当作单独的token对待
    ## Return:  
    **vocab** : dict[int, bytes],对应着token_id:token
    由于BBPE以字节为最小合并单位，所以初始词表为0-255个初始字节
    """
    vocab: dict[int, bytes] = {k: bytes([k]) for k in range(256)}
    idx = len(vocab)
    for token in special_tokens:
        vocab[idx] = token
        idx += 1

    return vocab


# 将预分词后得到的字节频率字典分解成字节列表和频次表
def parse_prefrequency(frequency: dict[tuple[bytes], int]) -> tuple[list[list[bytes]], list[int]]:
    words: list[list[bytes]] = []
    frequencies: list[int] = [] 
    
    for token, freq in frequency.items():
        words.append(list[token])
        frequencies.append(freq)
        
    return words, frequencies



if __name__ == "__main__":
    words, frequency = parse_prefrequency({b"bilibili": 10, b"hallo": 1})
    print(words)
    print(frequency)

