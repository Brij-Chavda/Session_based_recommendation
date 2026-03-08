
import torch
import torch.nn as nn

class GRURec(nn.Module):
    def __init__(self, num_items, emb_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(num_items, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_items)

    def forward(self, x):
        emb = self.embedding(x)
        _, h = self.gru(emb)
        logits = self.fc(h.squeeze(0))
        return logits
