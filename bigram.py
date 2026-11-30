import torch
import torch.nn as nn
from torch.nn import functional as F
from data import vocab_size, device, get_batch, decode

torch.manual_seed(1337)

batch_size = 32
block_size = 64
max_iters = 3000
eval_interval = 500
learning_rate = 1e-2
eval_iters = 100

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        # 116 x 116 lookup table: row i predicts logits for the token following i
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx shape: (B, T) -> logits shape: (B, T, C)
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # Flatten batch and time dimensions for F.cross_entropy
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss
    
    
    def generate(self, idx, max_new_tokens: int):
        # idx is (B, T) tensor of token indices in the current context
        for _ in range(max_new_tokens):
            logits, _ = self(idx)                               # (B, T, C)
            logits = logits[:, -1, :]                           # Last time step only -> (B, C)
            probs = F.softmax(logits, dim=-1)                   # Probabilities -> (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # Sample 1 token -> (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)     
            # Append -> (B, T+1)
        return idx
    
@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, batch_size, block_size)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

if __name__ == "__main__":
    model = BigramLanguageModel(vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for step in range(max_iters):
        # Periodically evaluate smooth train & val loss
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model)
            print(f"Step {step:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}")

        # Sample a batch and run one optimization step
        xb, yb = get_batch("train", batch_size, block_size)
        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Generate 250 characters after training
    start_idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated_ids = model.generate(start_idx, max_new_tokens=250)[0].tolist()
    print("\n--- Trained Bigram Output ---")
    print(decode(generated_ids))