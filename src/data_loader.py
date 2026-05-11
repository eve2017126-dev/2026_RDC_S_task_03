import torch
import os
import re
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

tokenizer = get_tokenizer("basic_english")

# =========================
# 1. 文本清洗（关键优化）
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)  # 去HTML
    text = re.sub(r"[^a-zA-Z']", " ", text)  # 去符号
    text = re.sub(r"\s+", " ", text)  # 合并空格
    return text.strip()


# =========================
# 2. 加载IMDB本地数据
# =========================
def load_local_imdb(data_dir, split='train'):
    data = []
    split_dir = os.path.join(data_dir, split)

    print(f"Loading {split} from: {split_dir}")

    for label in ["neg", "pos"]:
        label_dir = os.path.join(split_dir, label)

        if not os.path.exists(label_dir):
            print(f"WARNING missing: {label_dir}")
            continue

        count = 0

        for file in os.listdir(label_dir):
            if file.endswith(".txt"):
                path = os.path.join(label_dir, file)

                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()

                text = clean_text(text)

                data.append((label, text))
                count += 1

        print(f"  {label}: {count}")

    print(f"Total {split}: {len(data)}")
    return data


# =========================
# 3. vocab构建
# =========================
def yield_tokens(data_iter):
    for label, text in data_iter:
        yield tokenizer(text)


def build_vocab(train_iter, max_size=30000):
    vocab = build_vocab_from_iterator(
        yield_tokens(train_iter),
        specials=["<pad>", "<unk>"],
        max_tokens=max_size
    )

    vocab.set_default_index(vocab["<unk>"])
    return vocab


# =========================
# 4. 文本处理（加长度截断）
# =========================
MAX_LEN = 200

def text_pipeline(text, vocab):
    tokens = tokenizer(text)
    tokens = tokens[:MAX_LEN]  # ⭐关键优化：截断
    return vocab(tokens)


def label_pipeline(label):
    return 1 if label == "pos" else 0


# =========================
# 5. batch处理（优化padding）
# =========================
def collate_batch(batch, vocab):
    texts, labels = [], []

    for label, text in batch:
        token_ids = text_pipeline(text, vocab)

        texts.append(torch.tensor(token_ids))
        labels.append(label_pipeline(label))

    texts = torch.nn.utils.rnn.pad_sequence(
        texts,
        batch_first=True,
        padding_value=0
    )

    # ⭐ 防止过长（再次保险）
    if texts.size(1) > MAX_LEN:
        texts = texts[:, :MAX_LEN]

    return texts, torch.tensor(labels)