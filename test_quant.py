
import torch
from quant import quantize_tensor, dequantize_tensor
def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    return bool(cond)


def main():
    torch.manual_seed(0)
    x = torch.randn(2000) 

    results = []

   
    q, scale, zp = quantize_tensor(x, n_bits=8, symmetric=False)
    xhat = dequantize_tensor(q, scale, zp)
    max_err = (x - xhat).abs().max().item()
    results.append(check("int8 round-trip error <= scale/2", max_err <= scale / 2 + 1e-5))

   
    results.append(check("int8 uses at most 256 levels", int(q.max() - q.min()) <= 255))

    _, _, zp_sym = quantize_tensor(x, n_bits=8, symmetric=True)
    results.append(check("symmetric zero_point == 0", int(zp_sym) == 0))


    q4, s4, z4 = quantize_tensor(x, n_bits=4, symmetric=False)
    err4 = (x - dequantize_tensor(q4, s4, z4)).abs().mean().item()
    err8 = (x - xhat).abs().mean().item()
    results.append(check("int4 mean error > int8 mean error", err4 > err8))

    print("\n" + ("All checks passed!" if all(results) else "Some checks failed — keep going."))


if __name__ == "__main__":
    main()
