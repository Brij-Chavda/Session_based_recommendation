
import torch
import torch.nn as nn

class StudentMLP(nn.Module):
    def __init__(self, emb_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(emb_dim * 2, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, session_emb, candidate_emb):
        x = torch.cat([session_emb, candidate_emb], dim=-1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)
