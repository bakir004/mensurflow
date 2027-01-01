"""Training a two-layer classifier with autograd: the PyTorch version of mlp_train.cpp."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "common"))
import client  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def main():
    dev = client.device()
    batch, inputs, hidden, classes, lr = 128, 32, 64, 8, 0.5

    rng = client.Rng(5)
    x = client.random_tensor(rng, [batch, inputs], dev)
    teacher = client.random_tensor(rng, [inputs, classes], dev)
    labels = torch.argmax(x @ teacher, 1)

    w1 = client.random_tensor(rng, [inputs, hidden], dev, 1 / 4).requires_grad_()
    b1 = client.random_tensor(rng, [hidden], dev, 1 / 16).requires_grad_()
    w2 = client.random_tensor(rng, [hidden, classes], dev, 1 / 8).requires_grad_()
    b2 = client.random_tensor(rng, [classes], dev, 1 / 16).requires_grad_()
    params = [w1, b1, w2, b2]
    opt = torch.optim.SGD(params, lr=lr)

    losses = []
    first_grad_total = 0.0
    for step in range(60):
        opt.zero_grad()
        h = torch.relu(x @ w1 + b1)
        loss = F.cross_entropy(h @ w2 + b2, labels)
        loss.backward()
        if step == 0:
            first_grad_total = client.total(w1.grad)
        if step % 10 == 0:
            losses.append(loss.item())
        opt.step()
    with torch.no_grad():
        logits = torch.relu(x @ w1 + b1) @ w2 + b2
        accuracy = (logits.argmax(1) == labels).float().mean().item()

    client.report(
        "mlp_train",
        dev,
        losses=losses,
        w1_grad_total_step0=first_grad_total,
        accuracy=accuracy,
        w2_total=client.total(w2),
    )


if __name__ == "__main__":
    main()
