import numpy as np
import torch
import torchaudio.functional as AF
import math

def test_engine():
    sr = 24000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    # Sine wave mixture simulating speech
    x = 0.3 * np.sin(2 * np.pi * 180 * t) + 0.15 * np.sin(2 * np.pi * 360 * t) + 0.05 * np.sin(2 * np.pi * 1200 * t)
    
    # 1. Pitch shift test
    tx = torch.from_numpy(x).unsqueeze(0)
    shifted = AF.pitch_shift(tx, sr, n_steps=2.0).squeeze(0).numpy()
    print("Pitch shift OK, shape:", shifted.shape)

    # 2. Glottal drive test
    driven = shifted - 0.04 * np.tanh(2.5 * shifted)
    print("Glottal drive OK, max:", np.max(np.abs(driven)))

    # 3. Soft Limiter test
    peak = np.max(np.abs(driven))
    if peak > 0.92:
        driven = driven * (0.92 / peak)
    print("Soft limiter OK, final peak:", np.max(np.abs(driven)))

if __name__ == "__main__":
    test_engine()

