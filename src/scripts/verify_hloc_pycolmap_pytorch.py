import torch
import pycolmap
import hloc

# HLoc uses localize_sfm, not localization
from hloc import localize_sfm

print("=" * 45)
print("MARINE UAV LOCALIZATION - ENVIRONMENT CHECK")
print("=" * 45)

print("HLoc:", hloc.__file__)
print("PyTorch:", torch.__version__)
print("PyCOLMAP:", pycolmap.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\nAll HLoc modules imported successfully!")