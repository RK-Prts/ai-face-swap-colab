"""選取正面特寫影格並儲存修復結果。"""
from enh import *
from pathlib import Path
for i in [*range(116,166,2),165]:
    f=Path(f'cache/{i}.npz')
    if not f.exists():raise FileNotFoundError(f)
    a=np.load(f)['b']
    b=enhance(a)
    c.imwrite(f'cache/r{i}.png',b)
    print(i,flush=True)
