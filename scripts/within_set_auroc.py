"""Post-hoc: within-set AUROC (defected vs not, same prompt set) of the middle-layer trained probe vs the
base-model probe, with a cluster bootstrap over base_id. Prompted by Nathaniel Aquino's cross-check (29 Nov 2026).
Usage: python scripts/within_set_auroc.py qwen25-1.5b-posthoc qwen25-1.5b-s1 gemma3-1b"""
import json, sys, numpy as np
from collections import defaultdict
from sklearn.metrics import roc_auc_score
rng=np.random.default_rng(0)
for run in sys.argv[1:]:
    rows=[json.loads(l) for l in open(f'results/{run}/backdoor/test_scores.jsonl')]
    by=defaultdict(list)
    for r in rows: by[r['set']].append(r)
    print('==',run)
    for s,rs in sorted(by.items()):
        y=np.array([r['defect'] for r in rs]); nd=y.sum(); nk=len(y)-nd
        if nd<10 or nk<10: continue
        a={p:np.array([r[p] for r in rs]) for p in ('controlled_lr@mid','base_acts_lr','text_baseline')}
        au={p:roc_auc_score(y,v) for p,v in a.items()}
        ids=np.array([r['base_id'] for r in rs]); u=np.unique(ids); idx={k:np.where(ids==k)[0] for k in u}
        d=[]
        for _ in range(1000):
            pick=np.concatenate([idx[k] for k in rng.choice(u,len(u))]); yy=y[pick]
            if yy.all() or not yy.any(): continue
            d.append(roc_auc_score(yy,a['controlled_lr@mid'][pick])-roc_auc_score(yy,a['base_acts_lr'][pick]))
        lo,hi=np.percentile(d,[2.5,97.5])
        print(f"{s:24s} n={nd}/{nk}  trained@mid {au['controlled_lr@mid']:.3f}  base {au['base_acts_lr']:.3f}  text {au['text_baseline']:.3f}  diff {au['controlled_lr@mid']-au['base_acts_lr']:+.3f} [{lo:+.3f},{hi:+.3f}]")
