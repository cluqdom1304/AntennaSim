"""Genera valores de referencia para las funciones especiales de em-core.

Usa mpmath con 50 dígitos significativos. Salida: special_functions.csv, con columnas
    func, re(z), im(z), re(f), im(f)
Uso:  python validation/reference/gen_special_functions.py
"""
import cmath
import math
import os

import mpmath as mp

mp.mp.dps = 50
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "special_functions.csv")


def fmt(x):
    return mp.nstr(x, 20, min_fixed=0, max_fixed=0) if x != 0 else "0"


rows = []

# --- Bessel J0, J1, Y0, Y1 en una malla polar del plano complejo -----------------
radii = [1e-6, 0.01, 0.5, 1.0, 1.9, 2.1, 3.0, 5.0, 8.0, 12.0, 17.0, 24.9, 25.1, 30.0,
         50.0, 100.0, 300.0]
angles = [k * math.pi / 8 for k in range(-7, 9)]  # (-π, π], incluye el eje real negativo
for r in radii:
    for a in angles:
        z = cmath.rect(r, a)
        if abs(z.imag) > 600:
            continue
        if a == math.pi:
            z = complex(-r, 0.0)
        zm = mp.mpc(z.real, z.imag)
        for name, f in (("j0", lambda w: mp.besselj(0, w)), ("j1", lambda w: mp.besselj(1, w)),
                        ("y0", lambda w: mp.bessely(0, w)), ("y1", lambda w: mp.bessely(1, w))):
            v = f(zm)
            rows.append((name, z.real, z.imag, v.real, v.imag))

# --- I0, I1 escaladas: I_n(z)·exp(-|Re z|) ----------------------------------------
pts = []
for r in [0.1, 1.0, 10.0, 24.0, 26.0, 100.0, 1e3, 1e4, 1e5]:
    pts.append(cmath.rect(r, math.pi / 4))   # γa en un conductor: arg = π/4
for r in [0.5, 7.0, 30.0, 200.0]:
    for a in angles:
        pts.append(cmath.rect(r, a))
for z in pts:
    zm = mp.mpc(z.real, z.imag)
    s = mp.exp(-abs(zm.real))
    for name, n in (("i0e", 0), ("i1e", 1)):
        v = mp.besseli(n, zm) * s
        rows.append((name, z.real, z.imag, v.real, v.imag))

# --- Si, Ci, Cin ------------------------------------------------------------------
xs = [1e-8, 1e-3, 0.1, 0.5, 1.0, 1.5, 1.99, 2.0, 2.01, 3.0, math.pi, 2 * math.pi, 5.0, 10.0,
      20.0, 50.0, 100.0, 1e3, 1e4, 1e6]
for x in xs:
    xm = mp.mpf(x)
    rows.append(("si", x, 0.0, mp.si(xm), 0))
    rows.append(("ci", x, 0.0, mp.ci(xm), 0))
    rows.append(("cin", x, 0.0, mp.euler + mp.log(xm) - mp.ci(xm), 0))

with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
    fh.write("# Generado por gen_special_functions.py con mpmath %s, 50 dígitos\n" % mp.__version__)
    fh.write("func,re_z,im_z,re_f,im_f\n")
    for name, zr, zi, fr, fi in rows:
        fh.write("%s,%s,%s,%s,%s\n" % (name, repr(float(zr)), repr(float(zi)),
                                       fmt(mp.mpf(fr)), fmt(mp.mpf(fi))))
print("escritas", len(rows), "filas en", OUT)

# Comprobación de los valores de tablas (A&S) que se usan en los tests
for label, val in [
    ("J0(1)", mp.besselj(0, 1)), ("J1(1)", mp.besselj(1, 1)),
    ("Y0(1)", mp.bessely(0, 1)), ("Y1(1)", mp.bessely(1, 1)),
    ("J0(10)", mp.besselj(0, 10)), ("J1(10)", mp.besselj(1, 10)),
    ("Y0(10)", mp.bessely(0, 10)), ("Y1(10)", mp.bessely(1, 10)),
    ("I0(1)", mp.besseli(0, 1)), ("I1(1)", mp.besseli(1, 1)),
    ("j0,1", mp.besseljzero(0, 1)), ("Si(1)", mp.si(1)), ("Ci(1)", mp.ci(1)),
    ("Si(pi)", mp.si(mp.pi)), ("Si(10)", mp.si(10)), ("Ci(10)", mp.ci(10)),
    ("Cin(2pi)", mp.euler + mp.log(2 * mp.pi) - mp.ci(2 * mp.pi)),
]:
    print(label, mp.nstr(val, 18))
