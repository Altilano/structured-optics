import matplotlib.pyplot as plt
from structured_optics import *
import numpy as np


b1 = Beam(nix=5e-3, 
          Dx=1024,
          waist = 1e-3,
          lamb = 633e-9,
          pol_dim=2)
print(b1)

hermite_h = hg_basis(b1, N=3, polarization=[1,0])
hermite_v = hg_basis(b1, N=3, polarization=[0,1])

hermite = hg_basis(b1, N=3, polarization=[1,1])

hermite_full = hg_basis(b1, N=3, polarization="all")

print(hermite_h.shape)

coefs = np.ones((4, 4))

print(coefs.shape)

b1.build_from_coefs_and_basis(coefs, hermite)

plt.imshow(b1.int_profile(1))
plt.colorbar()
plt.show()
