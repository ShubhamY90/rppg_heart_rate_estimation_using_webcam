"""
Print the structure of the RhythmFormer checkpoint.

    python scripts/inspect_model.py                  # models/rhythmformer/UBFC-rPPG_RhythmFormer.pth
    python scripts/inspect_model.py path/to/other.pth
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src", "rppg"))
from rppg_paths import RHYTHMFORMER_WEIGHTS, require_file

weights = sys.argv[1] if len(sys.argv) > 1 else RHYTHMFORMER_WEIGHTS
require_file(weights, "RhythmFormer checkpoint")
print("Checkpoint:", os.path.abspath(weights))

ck = torch.load(weights,
                map_location='cpu')

print("Type:", type(ck))

if isinstance(ck, dict):
    print("\nTop level keys:", list(ck.keys()))
    
    # Check if it has model weights
    for k, v in ck.items():
        if isinstance(v, dict):
            print(f"\n  '{k}' is a dict with {len(v)} keys")
            print(f"  First 5: {list(v.keys())[:5]}")
        elif hasattr(v, 'shape'):
            print(f"  '{k}' tensor shape: {v.shape}")
        else:
            print(f"  '{k}': {v}")
