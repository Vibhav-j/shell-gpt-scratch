import torch 

device = "cuda" if torch.cuda.is_available() else "cpu"

with open("data/corpus.txt","r",encoding="utf-8") as f:
    text = f.read()
    
chars = sorted(list(set(text)))
vocab_size = len (chars)

stoi ={ ch : i for i, ch in enumerate(chars)}
itos ={ i: ch for i, ch in enumerate(chars)}

def encode(s: str)-> list[int]:
    return [stoi[c] for c in s]

def decode(l: list[int])-> str:
    return "".join([itos[i] for i in l])

data = torch.tensor(encode(text),dtype= torch.long)

n = int(0.9*len(data))

train_data= data[:n]
val_data= data[n:]

def get_batch(spilt: str, batch_size: int =32, block_size: int=64):
    data = train_data if spilt == "train" else val_data
    ix = torch.randint(len(data)-block_size,(batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

if __name__ == "__main__":
    print(f"Using device: {device}")
    print(f"Total characters : {len(text):,} | Vocab size: {vocab_size}")
    
    xb, yb = get_batch("train",batch_size=4, block_size=32)
    print(f"Batch x: {xb.shape} | Batch y: {yb.shape}")
    print("\n--- Sample Input (x[0]) ---")
    print(repr(decode(xb[0].tolist())))
    print("\n--- Sample target (y[0],shifted by one character) ---")
    print(repr(decode(yb[0].tolist())))