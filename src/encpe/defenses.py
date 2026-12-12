import torch


def block_merge(x):
    batch = x.shape[0]
    x = x.unflatten(3, [7, 7, 3])
    x = x.permute(0, 5, 1, 3, 2, 4)
    x = x.reshape(batch, 3, 224, 224)
    return x

def block_create(x):
    batch = x.shape[0]
    x = torch.reshape(x, (batch, 3, 32, 7, 32, 7))
    x = x.permute(0, 2, 4, 3, 5, 1).flatten(3)
    return x


def make_key(seed):
    g = torch.Generator().manual_seed(seed)
    key = torch.randperm(147, generator=g)
    return key

def encrypt(x, key):
    b = block_create(x)
    b = b[..., key]
    return block_merge(b)

def decrypt(x, key):
    inv = torch.argsort(key)
    b = block_create(x)
    b = b[..., inv]
    return block_merge(b)
