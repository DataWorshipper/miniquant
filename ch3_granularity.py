import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quant import quantize_tensor, dequantize_tensor


def quantize_group_wise(W: torch.Tensor, n_bits: int, group_size: int, symmetric: bool = False):
    assert W.ndim==2
    assert W.shape[1]%group_size==0
    scales=torch.zeros(W.shape[0],W.shape[1])
    zero_pt=torch.zeros(W.shape[0],W.shape[1])
    qhat=torch.zeros(W.shape[0],W.shape[1])
    n_groups=W.shape[1]//group_size
    for row in  range(W.shape[0]):
        for g in range(n_groups):
            start=g*group_size
            end=start+group_size
            q,s,z=quantize_tensor(W[row][start:end],n_bits,symmetric=symmetric)
            scales[row][start:end]=s
            zero_pt[row][start:end]=z
            qhat[row][start:end]=q

    return qhat,scales,zero_pt
        
    
  


def quantize_per_channel(W, n_bits, symmetric=False):
    return quantize_group_wise(W, n_bits, group_size=W.shape[1], symmetric=symmetric)


def make_weights_with_outliers(rows=64, cols=512, seed=0, outlier_frac=0.01, outlier_mag=25.0):
    torch.manual_seed(seed)
    W = torch.randn(rows, cols) * torch.logspace(-0.5, 0.5, rows).unsqueeze(1)
    mask = torch.rand(rows, cols) < outlier_frac
    return W + mask * torch.randn(rows, cols) * outlier_mag


def mean_abs_err(W, What):
    return (W - What).abs().mean().item()


def granular_error(W, n_bits, group_size):
    if group_size is None:
        q, s, z = quantize_tensor(W, n_bits=n_bits)
    else:
        q, s, z = quantize_group_wise(W, n_bits=n_bits, group_size=group_size)
    return mean_abs_err(W, dequantize_tensor(q, s, z))


def num_scales(W, group_size):
    if group_size is None:
        return 1
    return W.shape[0] * (W.shape[1] // group_size)


def sanity_check(W):
    q, scale, zp = quantize_group_wise(W, n_bits=6, group_size=64)
    What = dequantize_tensor(q, scale, zp)
    ok_shape = (q.shape == W.shape and scale.shape == W.shape)
    ok_err = bool(((W - What).abs() <= scale / 2 + 1e-5).all())
    print(f"[{'PASS' if ok_shape else 'FAIL'}] q & scale both shaped like W {tuple(W.shape)}")
    print(f"[{'PASS' if ok_err else 'FAIL'}] every weight's error <= its own group's scale/2\n")


def main():
    W = make_weights_with_outliers()

    sanity_check(W)

    configs = [
        ("per-tensor", None),
        ("per-channel", W.shape[1]),
        ("group-128", 128),
        ("group-64", 64),
    ]

    bit_widths = [8, 6, 4, 3, 2]

    colors = {
        "per-tensor": "#E45756",
        "per-channel": "#F58518",
        "group-128": "#54A24B",
        "group-64": "#4C78A8",
    }

    print(f"{'config':>12} | {'4-bit err':>10} | {'# scales':>9}")
    print("-" * 38)

    for label, gs in configs:
        print(f"{label:>12} | {granular_error(W, 4, gs):>10.5f} | {num_scales(W, gs):>9}")

    fig, ax = plt.subplots(figsize=(6.5, 4))

    for label, gs in configs:
        errs = [granular_error(W, b, gs) for b in bit_widths]
        ax.plot(bit_widths, errs, "o-", lw=2, label=label, color=colors[label])

    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("n_bits")
    ax.set_ylabel("mean abs error (log scale)")
    ax.set_title("Granularity ladder: per-tensor -> per-channel -> group-wise (H3)")
    ax.legend()
    ax.grid(True, which="both", ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig("ch3_granularity.png", dpi=120)

    print("\nsaved plot -> ch3_granularity.png")


if __name__ == "__main__":
    main()