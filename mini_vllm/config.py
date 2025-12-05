PAGE_SIZE = 128           # 每个 KV Page 可容纳的 token 数
NUM_LAYERS = 1            # 简化：单层自注意力
NUM_HEADS = 4
HIDDEN_SIZE = 128
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
VOCAB_SIZE = 130          # 简易字符集 + 特殊符号
MAX_BATCH_SIZE = 8
DEVICE = "cuda"           # 若无 CUDA 可改为 "cpu"

# Attention模式: "no_cache", "cache_no_paged", "cache_paged"
ATTENTION_MODE = "cache_paged"  # 默认使用paged attention

