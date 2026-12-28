# Understand Unicode

## Intro
[`Unicode`](https://zh.wikipedia.org/wiki/%E7%BB%9F%E4%B8%80%E7%A0%81)，又称万国码、统一码，其目的是给全球绝大部分字符分配唯一编号.  
Unicode的十大设计原则：  
> Universality：提供单一、综合的字符集，编码一切现代与大部分历史文献的字符。  
> Efficiency：易于处理与分析。  
> Characters, not glyphs：字符，而不是字形。  
> Semantics：字符要有良好定义的语义。  
> Plain text：仅限于文本字符。  
> Logical order：默认内存表示是其逻辑序。  
> Unification：把不同语言的同一书写系统（script）中相同字符统一起来。  
> Dynamic composition：附加符号可以动态组合。  
> Stability：已分配的字符与语义不再改变。  
> Convertibility：Unicode与其他著名字符集可以精确转换.  

有了这套统一的编码规则，全世界各国人民就都可以将自己的语言存入计算机中，且不用担心多语言问题了！  

## Problems
1. What Unicode character does `chr(0)` return?  
**[**`chr(0)`返回的是什么Unicode码呢? **]**  
答:我们唤起python解释器来解释解释？  
```python
>>> chr(0)
'\x00'
```
python解释完毕，答案是'\x00'!  

2. How does this character's string representation(__repr__())differ from its printed representation?  
**[** 这个字符的`__repr__()`[^1]方法与其被打印出来的样子有什么不一样呢？ **]**  
答：我们请chr(0)调用它自己的 **repr** 方法来看看和打印出来的有什么区别吧！  
```python
>>> chr(0).__repr__()
"'\\x00'"
```
可以看到，它的__repr__()方法给出的是 **"'\\x00'"** ,那么为什么是这样的呢，为什么打印出来的  
要比__repr__()给出的内容少一个 **'\'** 呢？我们试着直接打印 **'\x00'** :
```python
>>> print("\x00")

```
不是嗷，我可没有故意留一个空行，python打印出来的就是空行！我们查询一下[`Unicode字符列表`](https://zh.wikipedia.org/wiki/Unicode%E5%AD%97%E7%AC%A6%E5%88%97%E8%A1%A8)，  
我们发现`0`对应的字符就是空字符！难怪print会输出空白，原来这就是空字符啊！那为什么repr要返回一个带斜杠的  
字符呢，其实是因为chr(0)它是一个不可见的控制字符，为了不让print打印空字符方便调试，repr只能强行塞一个  
斜杠告诉print:这个字符别给我按原意打印啊，不然用户什么都看不到！  

3. What happens when this character occurs in text?It may be helpful to play around with the  
following in youur Python interpreter and see if it matches your expectations:  
```python
>>> chr(0)
>>> print(chr(0))
>>> "this is a test" + chr(0) + "string"
>>> print("this is a test" + chr(0) + "string")
```  
答：其实我们真实运行一下就能够发现，由于chr(0)属于不可见的控制字符，即使我们将其插入字符串中，  
它也无法正常显示，它是一个有义无形的控制字符，我们将其塞入print函数中，得到的永远是空白.  


# Unicode Encodings
## Intro
Unicode标准定义了字符到码点的映射，但是如果我们要基于码点来训练分词器，这显然不实际，因为Unicode目前包含的字符总共有17万多个，  
这会导致词表极其庞大，就连存下这个词表都要费一番功夫，更别说要基于这十几万个字符进行相关计算了。况且，有些字符还十分罕见，
这会导致我们的词向量无比的稀疏，比撒哈拉大沙漠里面的水还稀疏😆!所以我们转而使用[Unicode编码](https://www.ibm.com/docs/zh/i/7.6.0?topic=unicode-different-encodings)(最常见的是UTF-8编码)来进行我们的词表训练。  



## Problems
1. What are some reasons to prefer training our tokenizer on UTF-8 encoding bytes, rather than UTF-16 or  
UTF-32?It may be helpful to compare the output of these encodings for various input strings.  
为什么选择使用UTF-8编码，而不是UTF-16、UTF-32编码来训练我们的分词器呢？比较一下不同字符串的不同编码结果可能会有帮助。  
答：我们选择两段文本： **["Hello!", "你好！"]**  
- **"Hello"**  
```python
>>> "Hello!".encode(encoding="UTF-8")
b'Hello!'
>>> "Hello!".encode(encoding="UTF-16")
b'\xff\xfeH\x00e\x00l\x00l\x00o\x00!\x00'
>>> "Hello!".encode(encoding="UTF-32")
b'\xff\xfe\x00\x00H\x00\x00\x00e\x00\x00\x00l\x00\x00\x00l\x00\x00\x00o\x00\x00\x00!\x00\x00\x00'
```
目前很明显的一点区别是
```python
>>> "你好！".encode(encoding="UTF-8")
b'\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x81'
>>> "你好！".encode(encoding="UTF-16")
b'\xff\xfe`O}Y\x01\xff'
>>> "你好！".encode(encoding="UTF-32")
b'\xff\xfe\x00\x00`O\x00\x00}Y\x00\x00\x01\xff\x00\x00'
```  
其中，中文字符串UTF-16、UTF-32编码的结果中都含有字符，这是因为python中会默认将可见码点转换为相应的字符，但是这不影响我们观察其结构：  
|  编码 |         长度      | 字节序（大小端 | 常见汉字占用|英文 ASCII 占用|Emoji 占用|  
| :---: |        :---:      |     :---:      |    :---:    |     :---:     | :---:    |  
|UTF-8  |变长（1–4 字节）   |无（按字节编码）|3 字节       |1 字节         |4 字节    |  
|UTF-16 |变长（2 或 4 字节）|有（BE / LE）   |2 字节       |2 字节         |4 字节    |  
|UTF-32 |定长（4 字节）     |有（BE / LE）   |4 字节       |4 字节         |4 字节    |

对比我们可以发现，对于Emoji场景，三种编码占用空间大小都一样；但是在纯英文场景下，UTF-8是最节省存储空间的；而且，在纯英文场景下，由于
UTF-8编码使用的是单字节存储，自然就不存在字节顺序的存储问题，但是UTF-16和UTF-32编码都是多字节存储方案，所以自然会涉及到字节序问题，  
进而消耗更多存储或者编码成本；另外，由于后两者都会出现编码后的字节序列稀疏的现象(就如我们上面编码的结果一样)，这会导致我们的向量变得稀疏，
这也是一种浪费，综合来看，我们还是选择UTF-8编码比较划算。  


2. Consider the following(incorrect)function, which is intended to decode a UTF-8 bytes string into a Unicode string.Why is this function  
incorrect?Provide an example of an input byte string that yields incorrect results.  
分析一下下面这个试图将UTF-8字节码解码成Unicode字符的错误函数。分析错误原因，并提供一个会生成错误结果的字节字符串。  
```python
>>> def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
...     return "".join([bytes([b]).decode("utf-8") for b in bytestring])
...
>>> decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
'hello'
```
答：看似结果是对的，但是如果我们换一种语言再试一次：
```python
>>> decode_utf8_bytes_to_str_wrong("你好".encode("utf-8"))
Traceback (most recent call last):
  File "<python-input-3>", line 1, in <module>
    decode_utf8_bytes_to_str_wrong("你好".encode("utf-8"))
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^
  File "<python-input-0>", line 2, in decode_utf8_bytes_to_str_wrong
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
                    ~~~~~~~~~~~~~~~~~^^^^^^^^^
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe4 in position 0: unexpected end of data
```  
python立即抛出错误：我不认识 **0xe4** 这单个字节啊？我该怎么解码呢？
问题出在哪呢？其实我们前面已经看过对比，UTF-8只有在纯英文场景下才会将字符存储为单字节，但是一旦遇到了其他语言的场景，UTF-8字符的长度就会开始变化了。  
所以，如果我们确定我们只编码英文字母，上面的函数是对的，但是我们还需要编码很多其他字符，例如其他语言的字符，那么这时候我们就不能够去直接解码单字节，  
而是把字节字符串当成整体进行解码：  
```python
>>> def func(b: bytes):
...     return b.decode(encoding="UTF-8")
...
>>> print(func("你好！".encode(encoding="UTF-8")))
你好！
>>>
```
其实python中的decode早就为我们准备好了解码方法，我们只需要调用即可~  

3. Give a two-byte sequence that does not decode to any Unicode character(s).  
给出一个不能解码成任何Unicode字符的两字节序列。  
答：其实我们只需要取一个中文字符的UTF-8编码的前两字节就一定无法解码成任何Unicode字符，因为当UTF-8用于存储汉字时，其第一字节永远是用来预示长度的，  
当解码器读到第一字节时，就知道了需要解码几个字节，但是我们此时强行将一个三字节表示的字符拆成两字节，解码器自然就能够判定字节序列被截断了，拒绝解码：  
```python
>>> "你".encode(encoding="UTF-8")
b'\xe4\xbd\xa0'
>>> b'\xe4\xbd'.decode(encoding="UTF-8")
Traceback (most recent call last):
  File "<python-input-3>", line 1, in <module>
    b'\xe4\xbd'.decode(encoding="UTF-8")
    ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
UnicodeDecodeError: 'utf-8' codec can't decode bytes in position 0-1: unexpected end of data
```  

[^1]: 由内置函数 repr() 调用，用于计算对象的“官方”字符串表示（"official" string representation），返回值必须是str类型。  
并且尽量可还原：如果可能，返回的字符串应当是一个合法的 Python 表达式，在合适环境下执行后能重建出等值的对象  
；至少要无歧义、有信息量；
