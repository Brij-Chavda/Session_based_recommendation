import torch
from model_teacher import GRURec
from metrics import ndcg_at_k

def train_teacher(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for seq, target in train_loader:
        # Move batch to GPU
        seq, target = seq.to(device), target.to(device)

        optimizer.zero_grad()
        logits = model(seq)
        loss = criterion(logits, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate(model, test_loader, device, k=10):
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for seq, target in test_loader:
            # Move batch to GPU
            seq = seq.to(device)

            logits = model(seq)
            all_preds.extend(logits.cpu().numpy())
            all_targets.extend(target.numpy())  # target stays on CPU

    return ndcg_at_k(all_preds, all_targets, k)