import collections, sys
d = collections.defaultdict(lambda: ([], []))
for l in open(sys.argv[1]):
    c, r, cr, stt = l.split(); d[int(c)][0].append(float(cr)); d[int(c)][1].append(float(stt))
def p50(x): x = sorted(x); return x[(len(x) + 1) // 2 - 1]
print(" c  n  create_p50  start_p50  合计_p50  吞吐(个/秒)")
for c in sorted(d):
    cr, stt = d[c]; tot = [a + b for a, b in zip(cr, stt)]
    print(f"{c:>2} {len(cr):>2} {p50(cr):>10.2f} {p50(stt):>10.2f} {p50(tot):>9.2f} {c / max(tot):>10.2f}")
