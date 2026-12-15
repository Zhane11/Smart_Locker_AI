import json,sys
fs=dict(a.split('=') for a in sys.argv[1:])
s=lambda x: f"{x['ok']}/{x['n']}" if x else '-'
for n,f in fs.items():
    d=json.load(open(f,encoding='utf-8'))
    for v in d['by_conf']:
        g=v['per_group']
        print(f"{n:7} conf {v['conf']}: tong {s(v['exact_match']):6} "+"  ".join(f"{k} {s(g.get(k)):5}" for k in 'ACHLN'), " vatla du", v['foreign']['overcount_imgs'],'/',v['foreign']['images'])
