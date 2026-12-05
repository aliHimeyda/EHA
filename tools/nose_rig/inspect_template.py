"""FLAME sablonunu inceler: eksenler, burun boyutlari, kenar uzunluklari, ayna eslemesi.

Kullanim: python inspect_template.py out/flame2023_open.npz
"""
import sys
import numpy as np

d = np.load(sys.argv[1])
V, F = d["v_template"], d["faces"]
nose = d["mask_nose"]
le, re = d["mask_left_eyeball"], d["mask_right_eyeball"]

print("Sablon sinirlari (m):", V.min(0).round(4), V.max(0).round(4))
print("Sol goz kuresi ortalama x:", V[le, 0].mean().round(4), " sag:", V[re, 0].mean().round(4))
print("  -> 'left_eyeball' +X tarafindaysa +X kisinin solu demektir.")

nv = V[nose]
print("Burun maskesi:", len(nose), "kose; sinirlar:", nv.min(0).round(4), nv.max(0).round(4))
tip = nose[np.argmax(nv[:, 2])]
print("En onde burun kosesi:", tip, V[tip].round(5))

# kenar uzunluklari
E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
E = np.unique(np.sort(E, 1), axis=0)
L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
in_nose = np.isin(E, nose).all(1)
print("Burun kenar uzunlugu mm: medyan %.2f, min %.2f, max %.2f" % tuple(np.percentile(L[in_nose] * 1000, [50, 0, 100])))

# ayna eslemesi
M = V * np.array([-1, 1, 1])
from numpy.linalg import norm
mirror = np.empty(len(V), int)
err = np.empty(len(V))
for i in range(len(V)):
    dd = norm(V - M[i], axis=1)
    mirror[i] = dd.argmin()
    err[i] = dd.min()
print("Ayna eslemesi hatasi mm (burun): medyan %.4f, max %.4f" % (np.median(err[nose]) * 1000, err[nose].max() * 1000))
print("Ayna eslemesi hatasi mm (tum): max %.4f" % (err.max() * 1000))
print("Orta cizgi kose sayisi (|x|<0.1 mm) burunda:", int((np.abs(V[nose, 0]) < 1e-4).sum()))
