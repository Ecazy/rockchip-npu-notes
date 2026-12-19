import json
a=json.load(open('/tmp/plan-rules.json'))['trace']
b=json.load(open('results/2026-12-08-layer0-shared-output/plan.json'))['trace']
print('events', len(a), len(b))
dw=[i for i in range(min(len(a),len(b))) if a[i].get('words')!=b[i].get('words')]
print('events with differing words:', len(dw), dw[:10])
for i in dw[:5]:
    wa=a[i].get('words') or []; wb=b[i].get('words') or []
    print(i, hex(a[i].get('addr',0)), 'ours', [hex(x) for x in wa[:10]], 'plan', [hex(x) for x in wb[:10]])
