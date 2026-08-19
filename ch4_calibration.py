

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quant import dequantize_tensor


def quantize_with_range(x: torch.Tensor, n_bits: int, lo: float, hi: float):
    width=2**(n_bits)-1
    S=(hi-lo)/width
    Z=torch.round(torch.tensor(-lo/S))
    
    xhat=torch.clamp(torch.round(x/S+Z),0,width)
    return xhat,S,Z
    


def calibrate_minmax(x):
    return x.min().item(), x.max().item()


def calibrate_percentile(x, pct):
    
    lo = torch.quantile(x, (100 - pct) / 200).item()
    hi = torch.quantile(x, 1 - (100 - pct) / 200).item()
    return lo, hi


def calibrate_mse(x, n_bits, n_candidates=60):
    eps=1e-6
    cand_alpha=torch.linspace(eps,1,n_candidates)
   
    mx1,mx2=calibrate_minmax(x)
    mae=[]
    for alpha in cand_alpha:
        low=alpha*mx1
        high=alpha*mx2
        xhat,S,Z=quantize_with_range(x,n_bits,low,high)
        deq_x=dequantize_tensor(xhat,S,Z)
        err=(x-deq_x)
        
        mae_err=err.abs().mean()
        mae.append(mae_err)
    arg=torch.argmin(torch.tensor(mae))
    tar_alpha=cand_alpha[arg]
    return tar_alpha*mx1,tar_alpha*mx2



def make_heavy_tailed(n=8000, seed=0, outlier_frac=0.005, outlier_mag=15.0):
  
    torch.manual_seed(seed)
    x = torch.randn(n)
    mask = torch.rand(n) < outlier_frac
    return x + mask * torch.randn(n) * outlier_mag


def err_for_range(x, n_bits, lo, hi):
    q, s, z = quantize_with_range(x, n_bits, lo, hi)
    return (x - dequantize_tensor(q, s, z)).abs().mean().item()


def sanity_check(x):
    lo, hi = calibrate_minmax(x)
    q, s, z = quantize_with_range(x, 8, lo, hi)
    ok1 = (x - dequantize_tensor(q, s, z)).abs().max().item() <= s / 2 + 1e-5
    q2, _, _ = quantize_with_range(x, 8, x.min().item(), x.max().item() / 2)  
    ok2 = int(q2.max().item()) == 2 ** 8 - 1
    print(f"[{'PASS' if ok1 else 'FAIL'}] full range == min-max behavior (err <= scale/2)")
    print(f"[{'PASS' if ok2 else 'FAIL'}] clipped-away values land on the top code\n")


def main():
    x = make_heavy_tailed()
    sanity_check(x)

    n_bits = 4
    pcts = [90, 95, 99, 99.5, 99.9, 99.95, 99.99, 100]     
    errs = []
    for p in pcts:
        lo, hi = calibrate_minmax(x) if p == 100 else calibrate_percentile(x, p)
        errs.append(err_for_range(x, n_bits, lo, hi))

    print(f"{'percentile':>11} | {'4-bit err':>10}")
    print("-" * 30)
    for p, e in zip(pcts, errs):
        print(f"{p:>11} | {e:>10.5f}{'   <- min-max (no clip)' if p == 100 else ''}")

    e_mm = err_for_range(x, n_bits, *calibrate_minmax(x))
    lo_mse, hi_mse = calibrate_mse(x, n_bits)
    e_mse = err_for_range(x, n_bits, lo_mse, hi_mse)
    e_bestp = min(errs)
    best_p = pcts[int(torch.tensor(errs).argmin())]
    print(f"\nmin-max         : {e_mm:.5f}")
    print(f"best-percentile : {e_bestp:.5f}   (at {best_p}th)")
    print(f"mse-optimal     : {e_mse:.5f}   (range ~+/-{max(abs(lo_mse), abs(hi_mse)):.2f})")
    print(f"clipping beat min-max by: {e_mm / e_mse:.1f}x")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([str(p) for p in pcts], errs, "o-", lw=2, color="#4C78A8", label="percentile clip")
    ax.axhline(e_mse, ls="--", color="#54A24B", label=f"mse-optimal ({e_mse:.3f})")
    ax.set_xlabel("clip percentile  (100 = min-max, no clip)")
    ax.set_ylabel("mean abs error (4-bit)")
    ax.set_title("Calibration: the clip sweet spot (H4)")
    ax.legend()
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig("ch4_calibration.png", dpi=120)
    print("\nsaved plot -> ch4_calibration.png")


if __name__ == "__main__":
    main()
