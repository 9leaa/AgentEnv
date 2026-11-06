"""汇总 run_subproc_ref.sh 的结果：每次一行 + 每档（场景×并发）三种子均值。
Usage: python3 scripts/subproc_ref_summary.py ARTIFACT_DIR"""
import glob, json, re, sys
from collections import defaultdict

rows = []
for f in sorted(glob.glob(sys.argv[1] + '/*_c*_s*/summary.json')):
    sc, c, seed = re.search(r'/(\w+?)_c(\d+)(?:_l\d+)?_s(\d+)/summary', f).groups()
    d = json.load(open(f))
    rows.append(dict(sc=sc, c=int(c), llm=d['config']['llm_slots'], seed=seed, wall=d['batch_wall_time_s'], usable=d['n_usable'],
                     thr=d['usable_traj_per_s'], fail=d['fail_rate_traj'], to=d['call_status']['timeout'],
                     infra=d['call_status']['infra_error'], cerr=d['call_status']['code_error'],
                     mis=d['misclassified_injections'], left=d['leftover_children'],
                     tr50=d['traj_wall_s']['p50'], tr99=d['traj_wall_s']['p99'],
                     st50=d['tool_step_ok_s']['p50'], st99=d['tool_step_ok_s']['p99'],
                     q50=d['tool_queue_s']['p50'], q99=d['tool_queue_s']['p99'],
                     sp50=d['spawn_s']['p50'], sp99=d['spawn_s']['p99'],
                     share=d['tool_wait_share']['p50'], llmq=d['llm_queue_s_per_traj']['p50']))
cols = ['sc', 'c', 'llm', 'seed', 'wall', 'usable', 'thr', 'fail', 'to', 'infra', 'cerr', 'mis', 'left',
        'tr50', 'tr99', 'st50', 'st99', 'q50', 'q99', 'sp50', 'sp99', 'share', 'llmq']
fmt = lambda v: f'{v:.4g}' if isinstance(v, float) else str(v)
print('\t'.join(cols))
for r in rows:
    print('\t'.join(fmt(r[k]) for k in cols))
print('\n# 三种子均值（时间单位 s）')
g = defaultdict(list)
for r in rows:
    g[(r['sc'], r['llm'], r['c'])].append(r)
keys = ['wall', 'usable', 'thr', 'fail', 'tr50', 'tr99', 'st50', 'st99', 'q99', 'sp50', 'share']
print('sc\tllm\tc\tn\t' + '\t'.join(keys) + '\twall_min-max')
for (sc, llm, c), rs in sorted(g.items()):
    m = {k: sum(r[k] for r in rs) / len(rs) for k in keys}
    print(f'{sc}\t{llm}\t{c}\t{len(rs)}\t' + '\t'.join(fmt(m[k]) for k in keys)
          + f"\t{min(r['wall'] for r in rs):.2f}-{max(r['wall'] for r in rs):.2f}")
