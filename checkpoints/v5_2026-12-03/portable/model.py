import torch, torch.nn as nn
class Head(nn.Module):
    """3-model ensemble: normalise -> 3x MLP(23-64-64-5) -> mean softmax. Returns class probabilities (N,5)."""
    def __init__(s, state):
        super().__init__(); s.register_buffer('mu',state['mu']); s.register_buffer('sd',state['sd'])
        s.nets=nn.ModuleList()
        for st in state['states']:
            n=nn.Sequential(nn.Linear(23,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,5)); n.load_state_dict(st); s.nets.append(n)
    def forward(s,x):
        x=(x-s.mu)/s.sd; return sum(torch.softmax(n(x),-1) for n in s.nets)/len(s.nets)
def load(path):
    m=Head(torch.load(path,weights_only=True)); return m.eval()
