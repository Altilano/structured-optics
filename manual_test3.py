import matplotlib.pyplot as plt
from structured_optics import *
import numpy as np


b1 = Beam(nix=5e-6, 
          Dx=1024,
          waist = 1e-6,
          lamb = 633e-9,
          pol_dim=2)
print(b1)

basis, labels = lp_basis(b1, 1.6, 1.4, polarization="all", lmax = 1, mmax =1, kind="helical")

print(basis.shape)
print(labels)

plt.imshow(np.abs(basis[0, 2, 0])**2)
plt.show()
exit()

coefs = np.ones((4, 4))

print(coefs.shape)

b1.build_from_coefs_and_basis(coefs, hermite)

plt.imshow(b1.int_profile(1))
plt.colorbar()
plt.show()
