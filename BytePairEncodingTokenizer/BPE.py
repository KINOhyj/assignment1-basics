

# 初始化词表
def init_vocab() -> dict[int, bytes]:
    """
    # 初始化词表  
    ## Return:  
    **vocab** : dict[int, bytes],对应着token_id:token
    由于BBPE以字节为最小合并单位，所以初始词表为0-255个初始字节
    """
    return {k: bytes([k]) for k in range(256)}


# 预分词
def pretokenize()



if __name__ == "__main__":
    pass


