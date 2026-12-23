import torch

print(torch.__version__)
if torch.cuda.is_available():
    print("GPU is available")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("GPU unavailable. Using CPU")

# just refer to the notebook in the tensor video by CampusX, dont be stuck with the fundamentals, you can always come back