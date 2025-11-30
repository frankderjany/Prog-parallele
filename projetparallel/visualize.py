#bahzad tabet 211341 
#yoummna kurdi 212176
#frank germain derjany 212759
#cyril boueiz  200312
import numpy as np
import matplotlib.pyplot as plt

NX_GLOBAL = 192
NY_GLOBAL = 192

print(f"Global grid: {NX_GLOBAL} x {NY_GLOBAL}")
field = np.loadtxt("final_rank0.csv", delimiter=",")
print("Loaded final_rank0.csv with shape:", field.shape)

if field.shape != (NX_GLOBAL, NY_GLOBAL):
    raise ValueError(f"Expected shape {(NX_GLOBAL, NY_GLOBAL)}, got {field.shape}")

# Plot heatmap
plt.figure(figsize=(6, 5))
im = plt.imshow(field, origin="lower", cmap="hot",
                extent=[0, 1, 0, 1], aspect='equal')
plt.colorbar(im, label="Temperature")
plt.title("Final Temperature Field")
plt.xlabel("x")
plt.ylabel("y")
plt.tight_layout()
plt.savefig("heatmap_final.png", dpi=150)
print("Saved heatmap_final.png")
plt.show()
