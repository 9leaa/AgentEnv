"""Read a training log on stdin; print '<seconds since $STAMP_T0>\t<line>' for startup / step milestones."""
import os, re, sys, time

t0 = float(os.environ["STAMP_T0"])
pat = re.compile(r"step:\d+ |Loading weights took|Model loading took|KV cache|Maximum concurrency|"
                 r"Graph capturing|Capturing CUDA|torch.compile|init engine|Enforce eager|OutOfMemory|out of memory")
for line in sys.stdin:
    if pat.search(line):
        print(f"{time.time() - t0:.2f}\t{line.rstrip()[:400]}", flush=True)
