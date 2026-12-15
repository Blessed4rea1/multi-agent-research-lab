import json, random, time

def insertion_sort(a):
    a = a[:]
    for i in range(1, len(a)):
        k, j = a[i], i - 1
        while j >= 0 and a[j] > k:
            a[j + 1] = a[j]; j -= 1
        a[j + 1] = k
    return a

def merge_sort(a):
    if len(a) <= 1: return a[:]
    m = len(a) // 2
    l, r = merge_sort(a[:m]), merge_sort(a[m:])
    out, i, j = [], 0, 0
    while i < len(l) and j < len(r):
        if l[i] <= r[j]: out.append(l[i]); i += 1
        else: out.append(r[j]); j += 1
    return out + l[i:] + r[j:]

def quick_sort(a):
    if len(a) <= 1: return a[:]
    p = a[len(a) // 2]
    return quick_sort([x for x in a if x < p]) + [x for x in a if x == p] + quick_sort([x for x in a if x > p])

def nearly_sorted(n, swaps, rng):
    a = list(range(n))
    for _ in range(swaps):
        i, j = rng.randrange(n), rng.randrange(n); a[i], a[j] = a[j], a[i]
    return a

rng = random.Random(0)
results = {}
for disorder in (0.0, 0.01, 0.05, 0.25):
    data = nearly_sorted(2000, int(2000 * disorder), rng)
    row = {}
    for name, fn in (("insertion", insertion_sort), ("merge", merge_sort), ("quick", quick_sort), ("timsort", sorted)):
        t0 = time.perf_counter()
        for _ in range(3): out = fn(data)
        assert out == sorted(data)
        row[name] = (time.perf_counter() - t0) / 3 * 1000
    results[str(disorder)] = row
print(json.dumps({"metric": "ms_per_sort", "results": results}))
