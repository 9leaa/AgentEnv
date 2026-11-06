"""Summarise phase1_reward_seeds.sh runs: per-run and per-arm learning + timing stats.
Usage: python3 scripts/phase1_summary.py ARTIFACT_DIR   (dir holding p1_{base,C}_s{seed}/)"""
import glob, os, re, statistics as st, sys

root = sys.argv[1]
keys = ['critic/score/mean', 'actor/grad_norm', 'response_length/mean', 'response_length/clip_ratio',
        'timing_s/gen', 'timing_s/step']

def load(d):
    rows = {}
    for line in open(glob.glob(d + '/gpu-train-*.log')[0], errors='ignore'):
        m = re.search(r'step:(\d+) - (.*)', line)
        if m:
            kv = dict(re.findall(r'(\S+):(-?[0-9.e+-]+)', m.group(2)))
            rows[int(m.group(1))] = {k: float(kv[k]) for k in keys if k in kv}
    return [rows[s] for s in sorted(rows)]

def mean(xs): return sum(xs) / len(xs)

runs = {}
for d in sorted(glob.glob(root + '/p1_*_s*')):
    arm, seed = re.search(r'p1_(\w+)_s(\d+)$', d).groups()
    rows = load(d)
    if not rows: continue
    sc = [r['critic/score/mean'] for r in rows]
    steady = rows[1:]  # step 1 includes warmup / CUDA-graph capture
    runs[(arm, seed)] = dict(
        n=len(rows), s_first5=mean(sc[:5]), s_last5=mean(sc[-5:]), s_all=mean(sc),
        gn_min=min(r['actor/grad_norm'] for r in rows), gn_max=max(r['actor/grad_norm'] for r in rows),
        len_mean=mean([r['response_length/mean'] for r in rows]),
        clip=mean([r['response_length/clip_ratio'] for r in rows]),
        step1=rows[0]['timing_s/step'],
        step_med=st.median(r['timing_s/step'] for r in steady),
        gen_med=st.median(r['timing_s/gen'] for r in steady),
        share=st.median(r['timing_s/gen'] / r['timing_s/step'] for r in steady),
        total=sum(r['timing_s/step'] for r in rows))

hdr = ['arm', 'seed', 'steps', 'score1-5', 'score26-30', 'score_all', 'grad_norm', 'len_mean', 'clip',
       'step1_s', 'step_med_s', 'gen_med_s', 'gen_share', 'sum_step_s']
print('\t'.join(hdr))
for (arm, seed), r in sorted(runs.items()):
    print('\t'.join([arm, seed, str(r['n']), f"{r['s_first5']:.3f}", f"{r['s_last5']:.3f}", f"{r['s_all']:.3f}",
                     f"{r['gn_min']:.2f}-{r['gn_max']:.2f}", f"{r['len_mean']:.0f}", f"{r['clip']:.3f}",
                     f"{r['step1']:.1f}", f"{r['step_med']:.2f}", f"{r['gen_med']:.2f}", f"{r['share']:.1%}",
                     f"{r['total']:.0f}"]))
print()
print('arm\tseeds\tscore1-5\tscore26-30\tscore_all\tstep_med_s\tgen_med_s\tgen_share\tsum_step_s')
agg = {}
for arm in sorted({a for a, _ in runs}):
    rs = [r for (a, _), r in runs.items() if a == arm]
    agg[arm] = {k: mean([r[k] for r in rs]) for k in ['s_first5', 's_last5', 's_all', 'step_med', 'gen_med', 'share', 'total']}
    g = agg[arm]
    print(f"{arm}\t{len(rs)}\t{g['s_first5']:.3f}\t{g['s_last5']:.3f}\t{g['s_all']:.3f}\t{g['step_med']:.2f}"
          f"\t{g['gen_med']:.2f}\t{g['share']:.1%}\t{g['total']:.0f}")
if 'base' in agg and 'C' in agg:
    print(f"\nC vs base: step_med {agg['C']['step_med'] / agg['base']['step_med'] - 1:+.1%}, "
          f"sum_step {agg['C']['total'] / agg['base']['total'] - 1:+.1%}")
    for seed in sorted({s for _, s in runs}):
        if ('base', seed) in runs and ('C', seed) in runs:
            b, c = runs[('base', seed)], runs[('C', seed)]
            print(f"  seed {seed}: step_med {c['step_med'] / b['step_med'] - 1:+.1%}, "
                  f"score_all {b['s_all']:.3f} -> {c['s_all']:.3f}")
