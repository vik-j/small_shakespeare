import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import time

def load_data(filepath):
    with open(filepath, 'r') as f:
        text = f.read()
    chars = sorted(set(text)) 
    char_to_idx = {char: idx for idx, char in enumerate(chars)}
    idx_to_char = {idx: char for idx, char in enumerate(chars)}
    encoded = [char_to_idx[c] for c in text]
    return text, chars, char_to_idx, idx_to_char, encoded
text, chars, char_to_idx, idx_to_char, encoded = load_data("tinyshakespeare.txt")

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

dataset = CharDataset(encoded, seq_length=100)

dataloader = DataLoader(dataset, batch_size=64, shuffle=True)



class Mercutio(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers):
        super().__init__()
        self.rnnlayer = nn.LSTM(vocab_size, hidden_size, num_layers, batch_first=True)
        self.embed = nn.Embedding(vocab_size, vocab_size)
        self.linear = nn.Linear(hidden_size, out_features=vocab_size)
    def forward(self, x, h):
        x = self.embed(x)
        output, (h_n, c_n) = self.rnnlayer(x,h)
        out = self.linear(output)
        return out, (h_n, c_n)
    
model = Mercutio(len(chars), 512, 2)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.003)
epochs = 50
hidden_size = 512
num_layers = 2

model.train()
for epoch in range(epochs):
    correct = 0
    total = 0
    start = time.time()

    for context, target in dataloader:
        h0 = torch.zeros(num_layers, context.shape[0], hidden_size)
        c0 = torch.zeros(num_layers, context.shape[0], hidden_size)
        optimizer.zero_grad()
        logits, (h_n, c_n) = model(context, (h0, c0))

        prediction = logits.argmax(dim = 2)
        correct += (prediction == target).sum().item()
        total += target.numel()

        loss = criterion(logits.transpose(1, 2), target)

        loss.backward()
        optimizer.step()

    accuracy = correct/total
    end = time.time()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}, Accuracy: {100 * correct / total:.2f}%, Time: {end - start:.1f}s")


model.eval()

def generate(model, seed, length, temp = 0.7):
    with torch.no_grad():
        x = torch.tensor([char_to_idx[c] for c in seed], dtype=torch.long).unsqueeze(0)
        h0 = torch.zeros(num_layers, 1, hidden_size)
        c0 = torch.zeros(num_layers, 1, hidden_size)
        logits, (h_n, c_n) = model(x, (h0, c0))
        generated = []
        for _ in range(length):
            probs = torch.softmax(logits / temp, dim=2)
            char = torch.multinomial(probs[:, -1, :], num_samples=1)
            generated.append(char.item())
            logits, (h_n, c_n) = model(char, (h_n, c_n))
            

        return ''.join([idx_to_char[c] for c in generated])
    

shakespeare = generate(model, "Julius Caesar jumped out of the door and cried ", 3000)
print(shakespeare)
        



