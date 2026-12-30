from pathlib import Path

import regex as re


# 项目根目录
ROOT_DIR: Path = Path(__file__).resolve().parent

# 数据目录
DATA_DIR: Path = ROOT_DIR / Path("data")



# GPT-2正则表达式
GPT_PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
