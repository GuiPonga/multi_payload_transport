import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # use non-interactive backend for saving files
import matplotlib.pyplot as plt

FNAME = "success_rates_a.npy"
OUT_PNG = "success_rates_a_sampled.png"
SAMPLE_STEP = 10        # take every 10th data point
ITERATION_STEP = 1      # set to 100 if each array entry is for every 100 iterations

if not os.path.exists(FNAME):
    raise SystemExit(f"File not found: {FNAME}")

# Load array
arr = np.load(FNAME)
arr = arr.ravel()  # flatten in case of shape (N,1) etc.

if arr.size == 0:
    raise SystemExit("Loaded array is empty.")

# Sample every SAMPLE_STEP points
sampled = arr[::SAMPLE_STEP]
# x positions in terms of original iteration numbers
x = np.arange(0, arr.size, SAMPLE_STEP) * ITERATION_STEP

plt.figure(figsize=(8, 4.5))
plt.plot(x, sampled, marker="o", linestyle="-", color="tab:blue", label=f"every {SAMPLE_STEP} points")
plt.grid(alpha=0.3)
plt.xlabel("Iteration")
plt.ylabel("Success rate")
plt.title(f"Sampled success rates (every {SAMPLE_STEP} points)")
plt.legend()
plt.tight_layout()

# Save to PNG
plt.savefig(OUT_PNG, dpi=150)
plt.close()
print(f"Saved plot to {OUT_PNG}")