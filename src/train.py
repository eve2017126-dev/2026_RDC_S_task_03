import torch
import os
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from rnn_model import RNNClassifier
from data_loader import build_vocab, collate_batch, load_local_imdb
import config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading dataset...")

# ========== 1. 数据加载 ==========
base_dir = os.path.dirname(os.path.dirname(__file__))

data_dir = os.path.join(base_dir, 'data', 'aclImdb')

train_iter = load_local_imdb(data_dir, split='train')
test_iter = load_local_imdb(data_dir, split='test')

train_iter = list(train_iter)
test_iter = list(test_iter)

# ========== 2. vocab ==========
print("Building vocab...")
vocab = build_vocab(train_iter, config.MAX_VOCAB_SIZE)

# ========== 3. train/val split ==========
train_data, val_data = train_test_split(train_iter, test_size=0.1, random_state=42)

train_loader = DataLoader(
    train_data,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    collate_fn=lambda x: collate_batch(x, vocab)
)

val_loader = DataLoader(
    val_data,
    batch_size=config.BATCH_SIZE,
    shuffle=False,
    collate_fn=lambda x: collate_batch(x, vocab)
)

# ========== 4. model ==========
print("Building model...")

model = RNNClassifier(
    vocab_size=len(vocab),
    embed_dim=config.EMBED_DIM,
    hidden_dim=config.HIDDEN_DIM,
    output_dim=config.OUTPUT_DIM
).to(device)

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

# ⭐⭐⭐ 关键优化1：梯度裁剪
clip_value = 5.0

# ========== 5. training ==========
print("Training started...")

for epoch in range(config.EPOCHS):

    # ===== train =====
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for text, label in train_loader:
        text, label = text.to(device), label.to(device)

        optimizer.zero_grad()

        output = model(text)

        loss = criterion(output, label)

        loss.backward()

        # ⭐⭐⭐ 梯度裁剪（非常重要）
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)

        optimizer.step()

        total_loss += loss.item()

        # accuracy
        pred = output.argmax(dim=1)
        correct += (pred == label).sum().item()
        total += label.size(0)

    train_acc = correct / total
    avg_loss = total_loss / len(train_loader)

    # ===== validation =====
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for text, label in val_loader:
            text, label = text.to(device), label.to(device)

            output = model(text)
            loss = criterion(output, label)

            val_loss += loss.item()

            pred = output.argmax(dim=1)
            val_correct += (pred == label).sum().item()
            val_total += label.size(0)

    val_acc = val_correct / val_total
    val_avg_loss = val_loss / len(val_loader)

    print(f"""
Epoch {epoch+1}/{config.EPOCHS}
Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f}
Val Loss:   {val_avg_loss:.4f} | Val Acc:   {val_acc:.4f}
""")

# ========== 6. save ==========
os.makedirs(os.path.join(base_dir, 'models'), exist_ok=True)

model_path = os.path.join(base_dir, 'models', 'model.pth')
torch.save(model.state_dict(), model_path)

print(f"Model saved to {model_path}")