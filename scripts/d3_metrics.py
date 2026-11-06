import re,sys,glob
log=glob.glob(sys.argv[1]+'/gpu-train-*.log')[0]
keys=['critic/score/mean','actor/grad_norm','actor/kl_loss','actor/pg_loss','actor/entropy','response_length/mean','response_length/max','response_length/clip_ratio','timing_s/gen','timing_s/step']
print('step\t'+'\t'.join(k.split('/',1)[1] for k in keys))
for line in open(log,errors='ignore'):
    m=re.search(r'step:(\d+) - (.*)',line)
    if not m: continue
    d=dict(re.findall(r'(\S+):(-?[0-9.e+-]+)',m.group(2)))
    print(m.group(1)+'\t'+'\t'.join(f"{float(d.get(k,'nan')):.4g}" for k in keys))
