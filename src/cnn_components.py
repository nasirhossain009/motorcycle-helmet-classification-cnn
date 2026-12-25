"""
Manual CNN Components

This file will contain our manually implemented
CNN operations using Python and NumPy.

Planned components:
1. Convolution
2. ReLU Activation
3. Max Pooling
4. Flatten
5. Fully Connected Layer
6. Softmax
7. Cross-Entropy Loss
"""
"""
Manual CNN Components (Part A)

Forward-pass building blocks written with basic NumPy operations.
No training happens here. Image batches use shape (N, H, W, C).

1. Convolution (valid padding, stride 1)
2. ReLU activation
3. Max pooling (2x2, stride 2)
4. Flatten
5. Fully connected (dense) layer
6. Softmax
7. Cross-entropy loss
"""
import numpy as np


def conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    x: (N, H, W, C_in)     input feature maps
    w: (kh, kw, C_in, C_out) filters
    b: (C_out,)            biases
    returns (N, H - kh + 1, W - kw + 1, C_out)
    """
    n, h, wd, c_in = x.shape
    kh, kw, c_in_w, c_out = w.shape
    assert c_in == c_in_w, "input channels must match filter depth"
    out_h, out_w = h - kh + 1, wd - kw + 1

    out = np.zeros((n, out_h, out_w, c_out), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            patch = x[:, i:i + kh, j:j + kw, :]                  # (N, kh, kw, C_in)
            out[:, i, j, :] = np.tensordot(patch, w, axes=([1, 2, 3], [0, 1, 2]))
    return out + b


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def max_pool2d(x: np.ndarray, size: int = 2) -> np.ndarray:
    """Non-overlapping max pooling. Odd edges are cropped."""
    n, h, w, c = x.shape
    h2, w2 = h // size, w // size
    x = x[:, :h2 * size, :w2 * size, :]
    x = x.reshape(n, h2, size, w2, size, c)
    return x.max(axis=(2, 4))


def flatten(x: np.ndarray) -> np.ndarray:
    """(N, H, W, C) -> (N, H*W*C)"""
    return x.reshape(x.shape[0], -1)


def dense(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x: (N, D_in), w: (D_in, D_out), b: (D_out,)"""
    return x @ w + b


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax, shifted by the row max for numerical stability."""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log-likelihood. probs: (N, K), labels: (N,) integer class ids."""
    eps = 1e-12
    picked = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(picked + eps)))


def he_init(shape: tuple, fan_in: int, rng: np.random.Generator) -> np.ndarray:
    """He initialization, suited to ReLU networks."""
    return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)


def forward(x: np.ndarray, params: dict) -> dict:
    """
    Run the full Part A network and return every intermediate output,
    so each stage can be inspected.
    Architecture: conv -> relu -> pool -> conv -> relu -> pool -> flatten -> dense -> softmax
    """
    out = {"input": x}
    out["conv1"] = conv2d(x, params["w1"], params["b1"])
    out["relu1"] = relu(out["conv1"])
    out["pool1"] = max_pool2d(out["relu1"])
    out["conv2"] = conv2d(out["pool1"], params["w2"], params["b2"])
    out["relu2"] = relu(out["conv2"])
    out["pool2"] = max_pool2d(out["relu2"])
    out["flat"] = flatten(out["pool2"])
    out["logits"] = dense(out["flat"], params["w3"], params["b3"])
    out["probs"] = softmax(out["logits"])
    return out


def init_params(num_classes: int = 3, seed: int = 0, image_size: int = 96) -> dict:
    """Random He-initialized parameters for the Part A network."""
    rng = np.random.default_rng(seed)
    k = 3
    c1, c2 = 8, 16
    h = ((image_size - k + 1) // 2 - k + 1) // 2
    flat_dim = h * h * c2
    return {
        "w1": he_init((k, k, 3, c1), k * k * 3, rng), "b1": np.zeros(c1, np.float32),
        "w2": he_init((k, k, c1, c2), k * k * c1, rng), "b2": np.zeros(c2, np.float32),
        "w3": he_init((flat_dim, num_classes), flat_dim, rng), "b3": np.zeros(num_classes, np.float32),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from preprocess import load_image

    size = 96
    params = init_params(num_classes=3, seed=0, image_size=size)

    if len(sys.argv) > 1:
        image = load_image(Path(sys.argv[1]), size)
        label_note = sys.argv[1]
    else:
        image = np.random.default_rng(1).random((size, size, 3), dtype=np.float32)
        label_note = "random image (pass a file path to use a real one)"

    x = image[None, ...]  # add batch dimension
    print(f"Input: {label_note}")
    acts = forward(x, params)
    for name, arr in acts.items():
        print(f"{name:>8}: shape={str(arr.shape):<22} min={arr.min():+.3f}  max={arr.max():+.3f}")

    print("\nClass probabilities:", np.round(acts["probs"][0], 4), "sum =", round(float(acts["probs"][0].sum()), 4))
    loss = cross_entropy(acts["probs"], np.array([0]))
    print(f"Cross-entropy loss if the true class is 0: {loss:.4f}")