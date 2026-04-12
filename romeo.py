import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import time
import math
import tiktoken

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(device)
print(torch.cuda.get_device_name(0))

def load_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    chars = sorted(set(text)) 
    char_to_idx = {char: idx for idx, char in enumerate(chars)}
    idx_to_char = {idx: char for idx, char in enumerate(chars)}
    encoded = [char_to_idx[c] for c in text]
    return text, chars, char_to_idx, idx_to_char, encoded
text, chars, char_to_idx, idx_to_char, encoded = load_data("shakespeare_complete.txt")

class CharDataset(Dataset): 
    def __init__(self, encoded, seq_length):
        super().__init__()
        self.encoded = encoded
        self.seq_length = seq_length
        self.amt = (len(encoded) - 1) // seq_length

    def __len__(self):
        return self.amt
    def __getitem__(self, index): 
        start = self.seq_length * index
        context = [self.encoded[i + start] for i in range(self.seq_length)]
        target = [self.encoded[i + start + 1] for i in range(self.seq_length)]

        return torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)

split = int(len(encoded) * 0.9)
train_encoded = encoded[:split]
val_encoded = encoded[split:]

train_dataset = CharDataset(train_encoded, seq_length=256)
val_dataset = CharDataset(val_encoded, seq_length=256)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_length, dropout):
        super().__init__()
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.dropout = dropout

        i = torch.arange(0, d_model, 2)
        term = torch.exp(-i*math.log(10000)/ d_model)
        positions = torch.arange(0, max_seq_length).unsqueeze(1)
        pe = torch.zeros(max_seq_length, d_model)
        pe[:, 0::2] = torch.sin(positions * term)
        pe[:, 1::2] = torch.cos(positions * term)
        self.register_buffer('pe', pe)
        self.drop = nn.Dropout(self.dropout)
    
    def forward(self, x):
        x = x + self.pe[:x.size(1),:]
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
        out, _ = self.att(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask = mask)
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
        x = self.linear(x)
        return x
    
vocab_size  = len(chars)        # same Shakespeare dataset
d_model     = 256       # embedding dimension
n_heads     = 8         # attention heads (d_model / n_heads = 32 per head)
n_layers    = 6         # transformer blocks stacked
d_ff        = 1024       # FFN inner dimension (4 × d_model)
dropout     = 0.3
seq_len     = 256       # context window
batch_size  = 64
lr          = 3e-4      # Adam
epochs      = 300

model = Romeo(vocab_size, d_model, n_heads, n_layers, d_ff, dropout, seq_len).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

model.train()
best_val_loss = float('inf')

for epoch in range(epochs):
    correct = 0
    total = 0
    start = time.time()
    train_loss = 0

    model.train()

    for context, target in train_loader:
        context, target = context.to(device), target.to(device)
        optimizer.zero_grad()
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        mask = mask.float().masked_fill(mask, float('-inf'))
        mask = mask.to(device)

        logits = model(context, mask)

        actual_batch = logits.size(0)
        logits = logits.view(actual_batch * seq_len, vocab_size)
        target = target.view(actual_batch * seq_len)
        loss = criterion(logits, target)

        prediction = logits.argmax(dim = 1)
        correct += (prediction == target).sum().item()
        total += target.numel()

        train_loss += loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    train_loss /= len(train_loader)


    accuracy = correct/total
    train_acc = accuracy
    end = time.time()

    model.eval()
    correct = 0
    total = 0
    val_loss = 0
    with torch.no_grad(): 
        for context, target in val_loader:
            context, target = context.to(device), target.to(device)
            mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
            mask = mask.float().masked_fill(mask, float('-inf'))
            mask = mask.to(device)

            logits = model(context, mask)

            actual_batch = logits.size(0)
            logits = logits.view(actual_batch * seq_len, vocab_size)
            target = target.view(actual_batch * seq_len)
            loss = criterion(logits, target)

            val_loss += loss.item()
            prediction = logits.argmax(dim = 1)
            correct += (prediction == target).sum().item()
            total += target.numel()
        val_acc = correct / total
        val_loss/=len(val_loader)
        
    if (epoch + 1) % 25 == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
        }, f'./versions/romeo_epoch{epoch+1}.pt')

    print(f"Epoch {epoch+1}, Training Loss: {train_loss:.6f}, Validation Loss: {val_loss:.6f}, Training Accuracy: {100 * train_acc:.2f}%, Validation Accuracy: {100 * val_acc:.2f}%, Time: {end - start:.1f}s")
    
    scheduler.step()
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), './versions/romeo_best.pt')

torch.save(model.state_dict(), 'romeo.pt')

model.eval()


def generate(model, seed, length, temp=0.7):
    model.eval()
    with torch.no_grad():
        x = torch.tensor([char_to_idx[c] for c in seed], dtype=torch.long).unsqueeze(0).to(device)
        generated = []

        for _ in range(length):
            seq = x[:, -seq_len:]  # trim to max context window
            mask = torch.triu(torch.ones(seq.size(1), seq.size(1)), diagonal=1).bool()
            mask = mask.float().masked_fill(mask, float('-inf')).to(device)

            logits = model(seq, mask)
            probs = torch.softmax(logits[:, -1, :] / temp, dim=-1)
            char = torch.multinomial(probs, num_samples=1)
            generated.append(char.item())
            x = torch.cat([x, char], dim=1)

    return ''.join([idx_to_char[c] for c in generated])
shakespeare = generate(model, "Upon seeing the body of Juliet, Romeo cried ", 4000)
print(shakespeare)