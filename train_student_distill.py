import torch
import numpy as np

def distillation_loss(student_scores, teacher_scores, temperature=2.0):
    teacher_probs = torch.softmax(teacher_scores / temperature, dim=-1)
    student_log_probs = torch.log_softmax(student_scores / temperature, dim=-1)
    return -(teacher_probs * student_log_probs).sum(dim=-1).mean()

def train_student(student, teacher, train_loader, optimizer, device):
    student.train()
    teacher.eval()
    total_loss = 0

    for seq, target in train_loader:
        # Move batch to GPU
        seq = seq.to(device)

        with torch.no_grad():
            teacher_logits = teacher(seq)

        topk_vals, topk_idx = torch.topk(teacher_logits, 200)

        session_emb = teacher.embedding(seq[:, -1])
        candidate_emb = teacher.embedding(topk_idx)

        student_scores = student(session_emb, candidate_emb)

        loss = distillation_loss(student_scores, topk_vals)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)
