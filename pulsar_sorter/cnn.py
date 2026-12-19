"""A small neural network that reads the two panels directly."""
import numpy as np
import torch
from torch import nn


class PanelNet(nn.Module):
    def __init__(self):
        super().__init__()

        def branch():
            # Phase wraps around, so columns are padded circularly.
            def block(a, b):
                return [nn.CircularPad2d((1, 1, 0, 0)), nn.Conv2d(a, b, 3, padding=(1, 0)),
                        nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
            return nn.Sequential(*block(1, 12), *block(12, 24), *block(24, 32), nn.Flatten())

        self.freq, self.time = branch(), branch()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * 32 * 16, 48), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(48, 1))

    def forward(self, x):
        return self.head(torch.cat([self.freq(x[:, :1]), self.time(x[:, 1:])], 1))[:, 0]


def wrong_harmonic(x, k):
    """What the panels look like with k pulses per turn (folded at a wrong period)."""
    return x.repeat(1, 1, 1, k).unfold(3, k, k).mean(-1)


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(x, y, epochs=12, seed=0, batch=256, harmonics=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device()
    net = PanelNet().to(dev)
    xt, yt = torch.from_numpy(x).to(dev), torch.from_numpy(y.astype(np.float32)).to(dev)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    steps = max(1, len(neg) * 4 // 3 // batch)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps * epochs)
    net.train()
    for _ in range(epochs):
        for _ in range(steps):
            # A quarter of every batch is pulsars, so the rare class is not ignored.
            idx = np.concatenate([rng.choice(pos, batch // 4), rng.choice(neg, batch - batch // 4)])
            xb = torch.roll(xt[idx], int(rng.integers(32)), 3)
            if rng.random() < 0.5:
                xb = xb.flip(2)
            if harmonics and rng.random() < 0.3:  # same change for both classes: no shortcut
                xb = wrong_harmonic(xb, int(rng.integers(2, 4)))
                xb = xb / (xb.std((2, 3), keepdim=True) + 1e-6)
            loss = nn.functional.binary_cross_entropy_with_logits(net(xb), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.no_grad()
def predict(net, x):
    dev = next(net.parameters()).device
    return np.concatenate([torch.sigmoid(net(torch.from_numpy(b).to(dev))).cpu().numpy()
                           for b in np.array_split(x, max(1, len(x) // 2048))])
