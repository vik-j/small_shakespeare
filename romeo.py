import torch
import torch.nn as nn
import time
import math
import tiktoken
from datasets import load_dataset
import os
import pickle

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
print(torch.cuda.get_device_name(0))

def load_data():
    cache_path = './tinystories_encoded.pkl'
    enc = tiktoken.get_encoding("gpt2")
    
    if os.path.exists(cache_path):
        print("Loading cached encoded data...")
        with open(cache_path, 'rb') as f:
            train_encoded, val_encoded = pickle.load(f)
        return enc, train_encoded, val_encoded
    
    print("Encoding dataset...")
    ds = load_dataset("roneneldan/TinyStories")
    train_text = ds['train']['text']
    val_text = ds['validation']['text']
    
    train_encoded = enc.encode_ordinary_batch(train_text)
    train_encoded = [token for story in train_encoded for token in story]
    val_encoded = enc.encode_ordinary_batch(val_text)
    val_encoded = [token for story in val_encoded for token in story]
    
    with open(cache_path, 'wb') as f:
        pickle.dump((train_encoded, val_encoded), f)
    print("Saved encoded data to cache.")
    return enc, train_encoded, val_encoded

enc, train_encoded, val_encoded = load_data()

print("Moving data to GPU...")
train_size = len(train_encoded) // 20
val_size = len(val_encoded) // 5
train_tensor = torch.tensor(train_encoded[:train_size], dtype=torch.long).to(device)
val_tensor = torch.tensor(val_encoded[:val_size], dtype=torch.long).to(device)
print(f"Train tokens: {len(train_tensor):,}  Val tokens: {len(val_tensor):,}")
print("Data on GPU")

def get_batch(tensor, batch_size, seq_len):
    ix = torch.randint(len(tensor) - seq_len, (batch_size,), device=device)
    x = tensor[ix.unsqueeze(1) + torch.arange(seq_len, device=device)]
    y = tensor[ix.unsqueeze(1) + torch.arange(1, seq_len + 1, device=device)]
    return x, y

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_length, dropout):
        super().__init__()
        i = torch.arange(0, d_model, 2)
        term = torch.exp(-i * math.log(10000) / d_model)
        positions = torch.arange(0, max_seq_length).unsqueeze(1)
        pe = torch.zeros(max_seq_length, d_model)
        pe[:, 0::2] = torch.sin(positions * term)
        pe[:, 1::2] = torch.cos(positions * term)
        self.register_buffer('pe', pe)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.pe[:x.size(1), :]
        return self.drop(x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dff, dropout):
        super().__init__()
        self.att = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.FFN = nn.Sequential(
            nn.Linear(d_model, dff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        out, _ = self.att(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask=mask)
        x = x + self.dropout(out)
        x = x + self.FFN(self.norm2(x))
        return x

class Romeo(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, dff, dropout, max_seq_length):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_length, dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dff, dropout) for _ in range(n_layers)])
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x, mask):
        x = self.embed(x)
        x = self.pos_encoder(x)
        for block in self.blocks:
            x = block(x, mask)
        return self.linear(x)

vocab_size  = enc.n_vocab
d_model  = 128
n_heads  = 4
n_layers = 4
d_ff     = 512
seq_len  = 128
n_train_batches = 5000
n_val_batches   = 500
epochs   = 50
batch_size  = 64
lr          = 3e-4
dropout = 0.1


model = Romeo(vocab_size, d_model, n_heads, n_layers, d_ff, dropout, seq_len).to(device)
print("Model on GPU")
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
mask = mask.float().masked_fill(mask, float('-inf')).to(device)

best_val_loss = float('inf')

for epoch in range(epochs):
    model.train()
    correct = 0
    total = 0
    train_loss = 0
    start = time.time()
    print(f"Starting epoch {epoch+1}")

    for i in range(n_train_batches):
        batch_start = time.time()
        context, target = get_batch(train_tensor, batch_size, seq_len)
        optimizer.zero_grad()
        logits = model(context, mask)
        actual_batch = logits.size(0)
        logits = logits.view(actual_batch * seq_len, vocab_size)
        target = target.view(actual_batch * seq_len)
        loss = criterion(logits, target)
        prediction = logits.argmax(dim=1)
        correct += (prediction == target).sum().item()
        total += target.numel()
        train_loss += loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        # if i < 3:
        #     print(f"Batch {i+1} took {time.time()-batch_start:.2f}s")
        # if i == 3:
        #     break

    train_loss /= n_train_batches
    train_acc = correct / total
    end = time.time()

    model.eval()
    correct = 0
    total = 0
    val_loss = 0
    with torch.no_grad():
        for i in range(n_val_batches):
            context, target = get_batch(val_tensor, batch_size, seq_len)
            logits = model(context, mask)
            actual_batch = logits.size(0)
            logits = logits.view(actual_batch * seq_len, vocab_size)
            target = target.view(actual_batch * seq_len)
            loss = criterion(logits, target)
            val_loss += loss.item()
            prediction = logits.argmax(dim=1)
            correct += (prediction == target).sum().item()
            total += target.numel()
    val_loss /= n_val_batches
    val_acc = correct / total

    print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Train Acc: {100*train_acc:.2f}%, Val Acc: {100*val_acc:.2f}%, Time: {end-start:.1f}s")

    scheduler.step()
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), './versions/romeo_best.pt')

torch.save(model.state_dict(), 'romeo.pt')
model.eval()

def generate(model, seed, length, temp=0.7):
    model.eval()
    with torch.no_grad():
        x = torch.tensor(enc.encode(seed), dtype=torch.long).unsqueeze(0).to(device)
        generated = []
        for _ in range(length):
            seq = x[:, -seq_len:]
            mask_gen = torch.triu(torch.ones(seq.size(1), seq.size(1)), diagonal=1).bool()
            mask_gen = mask_gen.float().masked_fill(mask_gen, float('-inf')).to(device)
            logits = model(seq, mask_gen)
            probs = torch.softmax(logits[:, -1, :] / temp, dim=-1)
            char = torch.multinomial(probs, num_samples=1)
            generated.append(char.item())
            x = torch.cat([x, char], dim=1)
    return enc.decode(generated)

output = generate(model, "Once upon a time, a little girl named Lucy", 500)
print(output)