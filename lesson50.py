"""See how each loss would change the same prediction, without updating a model."""
import torch
import torch.nn.functional as F
from data50 import KNOWN, originals
from evaluate50 import load_net
from sketch import tensor, render, normalize

if __name__ == "__main__":
    torch.set_num_threads(1)
    model = load_net("base")
    image = normalize(render(originals("bicycle")[120]["drawing"], 1.0))
    logits = model(tensor([image])).detach().requires_grad_()
    probs = logits.softmax(1)[0]
    answer = KNOWN.index("bicycle")
    # A counterfactual target isolates the two gradients on identical scores.
    known = F.cross_entropy(logits, torch.tensor([answer]))
    outside = -F.log_softmax(logits, 1).mean()
    a = torch.autograd.grad(known, logits)[0][0]
    b = torch.autograd.grad(outside, logits)[0][0]
    assert torch.allclose(b, probs.detach()-1/len(KNOWN), atol=1e-6)
    print("First training bicycle. Positive numbers push a raw score up, negative push it down.")
    print("The last column asks what would happen if this prediction came from an unknown drawing.")
    print(f"{'word':12} {'probability':>12} {'known push':>13} {'unknown push':>14}")
    for i in dict.fromkeys([answer, *probs.topk(4).indices.tolist(), probs.argmin().item()]):
        print(f"{KNOWN[i]:12} {probs[i].item():12.5f} {-a[i].item():13.5f} {-b[i].item():14.5f}")
    print("These are negative gradients with respect to logits, before loss weighting and Adam.")
