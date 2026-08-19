import torch
def quantize_tensor(x: torch.Tensor, n_bits: int = 8, symmetric: bool = False):
    mx1=torch.max(x)
    mx2=torch.min(x)
    scale=0.0
    zero_point=0.0
    low=0.0
    high=0.0
    if symmetric:
        mx = max(abs(mx1), abs(mx2))
        scale = mx / (2 ** (n_bits - 1) - 1)
        zero_point = 0 
        high=2 ** (n_bits - 1) - 1
        low=-high
    else:
        scale = (mx1 - mx2) / (2 ** n_bits - 1)
        zero_point = torch.round(-mx2 / scale).item()
        low=0
        high=2 ** n_bits - 1
    q=torch.clamp(torch.round((x/scale+zero_point)),low,high)
    return q,float(scale),zero_point
    

def dequantize_tensor(q: torch.Tensor, scale: float, zero_point: int) -> torch.Tensor:
    return scale * (q - zero_point)
    
    
    
