from PIL import Image
import numpy as np

im = np.array(Image.open("result/plots/benchmark_vanleer_upwind_fem_npz_black_ref.png").convert("RGB"))
dark = (im[:, :, 0] < 80) & (im[:, :, 1] < 80) & (im[:, :, 2] < 80)
col = dark.sum(axis=0)
row = dark.sum(axis=1)


def ranges(a):
    out = []
    if len(a) == 0:
        return out
    s = p = int(a[0])
    for x0 in a[1:]:
        x = int(x0)
        if x == p + 1:
            p = x
        else:
            out.append((s, p))
            s = p = x
    out.append((s, p))
    return out


cols = np.where(col > 250)[0]
rows = np.where(row > 500)[0]
print("col ranges", ranges(cols)[:30])
print("row ranges", ranges(rows)[:30])
print("top col peaks", sorted([(int(v), i) for i, v in enumerate(col)], reverse=True)[:20])
print("top row peaks", sorted([(int(v), i) for i, v in enumerate(row)], reverse=True)[:20])
