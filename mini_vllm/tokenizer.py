from typing import List


class SimpleTokenizer:
    """
    极简字符级分词器：
    - id=0: PAD
    - id=1: EOS
    - 32~126 的可打印 ASCII -> 2..96
    """

    def __init__(self):
        self.pad_id = 0
        self.eos_id = 1
        self.start_id = 32
        self.end_id = 126
        self.offset = 2
        self.vocab_size = (self.end_id - self.start_id + 1) + self.offset

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for ch in text:
            code = ord(ch)
            if self.start_id <= code <= self.end_id:
                ids.append(self.offset + code - self.start_id)
        return ids if ids else [self.eos_id]

    def decode(self, ids: List[int]) -> str:
        chars = []
        valid_range_end = self.offset + (self.end_id - self.start_id + 1)  # 2 + 95 = 97
        for i in ids:
            if i == self.eos_id:
                break
            if i == self.pad_id:
                continue
            # 有效 token 范围：offset (2) 到 offset + 字符数 (97)
            if self.offset <= i < valid_range_end:
                chars.append(chr(self.start_id + i - self.offset))
            # 超出范围的 token 忽略（模型随机输出导致的无效 token）
        return "".join(chars)

