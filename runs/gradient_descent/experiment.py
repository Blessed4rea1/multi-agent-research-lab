import json

def gd(lr, steps=2000, curvature=4.0, x0=10.0):
    x, hist = x0, []
    for _ in range(steps):
        x -= lr * curvature * x
        hist.append(abs(x))
        if abs(x) > 1e12: return {"converged": False, "steps": None, "final": float("inf")}
    conv = next((i + 1 for i, v in enumerate(hist) if v < 1e-6), None)
    return {"converged": conv is not None, "steps": conv, "final": hist[-1]}

results = {str(lr): gd(lr) for lr in (0.01, 0.05, 0.1, 0.25, 0.4, 0.49, 0.6)}
print(json.dumps({"metric": "steps_to_1e-6", "theory_lr_max": 2 / 4.0, "results": results}))
