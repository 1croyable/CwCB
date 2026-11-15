"""Classify MNIST images by passing each whole image to RayBind in one step."""

from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from raybind import RayBind, RayBindConfig


@torch.inference_mode()
def save_layer_grid(model, dataset, device, path):
    """Show the original digit and the output of each RayBind block."""
    indices = [(dataset.targets == digit).nonzero()[0].item() for digit in range(10)]
    images = torch.stack([dataset[index][0] for index in indices]).to(device)
    layers = []

    def capture_output(_module, _inputs, output):
        features, _state = output
        layers.append(features.reshape(10, 28, 28).cpu())

    hooks = [block.register_forward_hook(capture_output) for block in model[1].blocks]
    try:
        model(images)
    finally:
        for hook in hooks:
            hook.remove()

    pixels = [dataset.data[indices]]
    for features in layers:
        grayscale = (features * 0.3081 + 0.1307) * 255
        pixels.append(grayscale.clamp(0, 255).round().to(torch.uint8))

    tile, gap, margin, label_width = 84, 6, 10, 60
    width = 2 * margin + label_width + 10 * tile + 9 * gap
    height = 2 * margin + 18 + len(pixels) * tile + (len(pixels) - 1) * gap
    grid = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(grid)
    for digit in range(10):
        x = margin + label_width + digit * (tile + gap)
        draw.text((x + tile // 2, margin), str(digit), fill="black", anchor="mt")
    for row, values in enumerate(pixels):
        y = margin + 18 + row * (tile + gap)
        label = "Input" if row == 0 else f"Block {row}"
        draw.text((margin, y + tile // 2), label, fill="black", anchor="lm")
        for digit, value in enumerate(values):
            x = margin + label_width + digit * (tile + gap)
            panel = Image.fromarray(value.numpy()).resize((tile, tile), Image.Resampling.NEAREST)
            grid.paste(panel, (x, y))
    grid.save(path)


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(__file__).resolve().parents[2] / "_runs" / "data"
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train = datasets.MNIST(data, train=True, download=True, transform=transform)
    test = datasets.MNIST(data, train=False, download=True, transform=transform)
    train_batches = DataLoader(train, batch_size=256, shuffle=True)
    test_batches = DataLoader(test, batch_size=256)

    model = nn.Sequential(
        nn.Flatten(),
        RayBind(RayBindConfig(d_model=784, heads=4, layers=4, ffn_dim=128)),
        nn.Linear(784, 10),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(8):
        for images, labels in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/8, last batch loss: {loss.item():.4f}", flush=True)

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_batches:
            predictions = model(images.to(device)).argmax(dim=1)
            correct += (predictions.cpu() == labels).sum().item()
    print(f"Test accuracy: {correct / len(test):.2%}")
    path = data.parent / "mnist" / "layer_outputs.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_layer_grid(model, test, device, path)
    print(f"Saved layer outputs to {path}")


if __name__ == "__main__":
    main()
