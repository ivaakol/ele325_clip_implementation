# checks for cuda availability
import torch

print(f"PyTorch: {torch.__version__}")
if torch.cuda.is_available():
    print(f"CUDA   : available  ({torch.cuda.get_device_name(0)})")
    print(f"CUDA v : {torch.version.cuda}")
else:
    print("CUDA   : NOT available — training will fall back to CPU.")
