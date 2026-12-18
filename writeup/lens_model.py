import json, numpy as np, MulensModel as mm
t = np.concatenate([np.linspace(-1.1, -0.5, 60, endpoint=False), np.linspace(-0.5, 0.5, 900, endpoint=False), np.linspace(0.5, 1.1, 61)])
s, u0, rho = 1.12, 0.12, 0.002
qs = {"jupiter": 1e-3, "neptune": 5e-5, "earth": 1e-5}
def curve(q, a):
    m = mm.Model({"t_0": 0, "u_0": u0, "t_E": 1, "s": s, "q": q, "alpha": a, "rho": rho})
    m.set_magnification_methods([-0.6, "VBBL", 0.6]); return m.get_magnification(t)
single = mm.Model({"t_0": 0, "u_0": u0, "t_E": 1}).get_magnification(t)
# find the path angle that runs straight over the Neptune planetary caustic
scan = np.arange(0, 360, 1.0)
dev = [np.max(np.abs(curve(5e-5, a) / single - 1)) for a in scan]
a0 = float(scan[int(np.argmax(dev))])
alphas = [round(a0 + d, 2) for d in np.linspace(-16, 16, 17)]
out = dict(t=t.round(3).tolist(), s=s, u0=u0, a0=a0, alphas=alphas, single=single.round(3).tolist(), curves={}, caustics={}, paths=[])
for name, q in qs.items():
    out["curves"][name] = [curve(q, a).round(3).tolist() for a in alphas]
    x, y = mm.CausticsBinary(q=q, s=s).get_caustics(n_points=500)
    out["caustics"][name] = [np.round(x, 4).tolist(), np.round(y, 4).tolist()]
for a in alphas:
    m = mm.Model({"t_0": 0, "u_0": u0, "t_E": 1, "s": s, "q": 5e-5, "alpha": a, "rho": rho})
    tr = mm.Trajectory(np.array([-1.1, 1.1]), parameters=m.parameters)
    out["paths"].append([round(float(v), 4) for v in (tr.x[0], tr.y[0], tr.x[1], tr.y[1])])
json.dump(out, open("lens.json", "w"))
print("a0", a0, "size", len(json.dumps(out)))
for n in qs:
    print(n, [round(float(np.max(np.abs(np.array(c) / single - 1))), 3) for c in out["curves"][n]])
