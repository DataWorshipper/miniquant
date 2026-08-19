import torch
import matplotlib
matplotlib.use("Agg")             
import matplotlib.pyplot as plt
from quant import quantize_tensor, dequantize_tensor


def quantization_error(x: torch.Tensor, n_bits: int, symmetric: bool = False) -> float:
    q, scale, zp = quantize_tensor(x, n_bits=n_bits, symmetric=symmetric)
    xhat = dequantize_tensor(q, scale, zp)
    return (x-xhat).abs().mean().item()
    

def run_sweep(x: torch.Tensor, bit_widths, symmetric: bool = False):
    results = []
    for n_bits in bit_widths:
        err = quantization_error(x, n_bits=n_bits, symmetric=symmetric)
        results.append((n_bits, err))
    return results

def print_table(results):
    print(f"{'bits':>4} | {'mean_abs_err':>12} | factor vs previous")
    print("-" * 46)
    for i, (b, e) in enumerate(results):
        if i == 0:
            print(f"{b:>4} | {e:>12.5f} |   —  (baseline)")
        else:
            b_prev, e_prev = results[i - 1]
            dbits = b_prev - b
            per_bit = (e / e_prev) ** (1.0 / dbits) if dbits else float("nan")
            print(f"{b:>4} | {e:>12.5f} |  {e / e_prev:4.2f}x total  ({per_bit:.2f}x per bit)")


def plot_sweep(results, out_path="ch2_error_vs_bits.png"):
    bits = [b for b, _ in results]
    errs = [e for _, e in results]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(bits, errs, "o-", lw=2, color="#4C78A8")
    ax.set_yscale("log")         
    ax.invert_xaxis()             
    ax.set_xlabel("n_bits")
    ax.set_ylabel("mean abs error (log scale)")
    ax.set_title("Quantization error vs bit-width (H2)")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"\nsaved plot -> {out_path}")


def main():
    torch.manual_seed(0)
    x = torch.randn(4000)               
    bit_widths = [8,7,6,5,4,3,2]
    results = run_sweep(x, bit_widths, symmetric=False)
    print_table(results)
    plot_sweep(results)


if __name__ == "__main__":
    main()
