import torch
import os
from torch.utils.data import DataLoader

from rnn_model import RNNClassifier
from data_loader import build_vocab, collate_batch, load_local_imdb
import config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading test data...")

# 使用本地数据集
data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'aclImdb')
test_iter = load_local_imdb(data_dir, split='test')
train_iter = load_local_imdb(data_dir, split='train')

vocab = build_vocab(train_iter, config.MAX_VOCAB_SIZE)

test_loader = DataLoader(
    test_iter,
    batch_size=32,
    collate_fn=lambda x: collate_batch(x, vocab)
)

model = RNNClassifier(
    len(vocab),
    config.EMBED_DIM,
    config.HIDDEN_DIM,
    config.OUTPUT_DIM
).to(device)

model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'model.pth')
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

correct = 0
total = 0

print("Evaluating...")

with torch.no_grad():
    for text, label in test_loader:
        text, label = text.to(device), label.to(device)

        output = model(text)
        pred = torch.argmax(output, dim=1)

        correct += (pred == label).sum().item()
        total += label.size(0)

print(f"Accuracy: {correct / total:.4f}")