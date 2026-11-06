# per-step rollout stats from trainer.rollout_data_dir dumps: lengths (re-tokenized), truncation, score breakdown
import json,sys,glob,os
sys.path.insert(0,os.path.expanduser('~/AgentEnv/rewards'))
from gsm8k_lenient import compute_score
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')
d=sys.argv[1]; cap=int(sys.argv[2]) if len(sys.argv)>2 else 512
print('step\tn\tstrict1\tlenient.5\tzero\tmean_len\tp90\tmax\tn_trunc\tgroups_nonzero_std')
for f in sorted(glob.glob(d+'/*.jsonl'),key=lambda p:int(os.path.basename(p)[:-6])):
    rows=[json.loads(l) for l in open(f)]
    L=sorted(len(tok(r['output'])['input_ids']) for r in rows)
    sc=[compute_score('openai/gsm8k',r['output'],r['gts'])['score'] for r in rows]
    g={}
    for r,s in zip(rows,sc): g.setdefault(r['input'],[]).append(s)
    nz=sum(len(set(v))>1 for v in g.values())
    print(f"{os.path.basename(f)[:-6]}\t{len(rows)}\t{sc.count(1.0)}\t{sc.count(0.5)}\t{sc.count(0.0)}\t{sum(L)/len(L):.0f}\t{L[int(.9*len(L))]}\t{L[-1]}\t{sum(x>=cap-2 for x in L)}\t{nz}/{len(g)}")
