"""Small, terminal-only audit. Nothing in this module changes model weights."""
import torch


@torch.no_grad()
def final_audit(logits, labels, order):
    n = logits.size(1)
    assert n==100 and len(labels)%n==0
    pred = logits.argmax(1)
    group = (labels//10)*10+pred//10
    # Preserve original CIFAR class order for class-level comparisons.
    mapping = torch.as_tensor(order,device=labels.device).flatten()
    orig = mapping[labels]
    truth = torch.bincount(orig,minlength=n)
    assert (truth==len(labels)//n).all()
    correct = orig[labels==pred]
    counts = torch.bincount(correct,minlength=n)
    confusion = torch.bincount(group,minlength=100).reshape(10,10)
    assert (confusion.sum(1)==len(labels)//10).all()
    return dict(class_size=len(labels)//n, correct=counts.tolist(), groups=confusion.tolist())
