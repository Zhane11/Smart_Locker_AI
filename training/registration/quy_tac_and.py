"""Chọn ngưỡng cho quy tắc nhận tạm: DINOv3 (rotmask, CLS+trung bình patch) >= ngưỡng VÀ số điểm
khớp XFeat >= ngưỡng. Chạy sau eval_nhan_tam.py report và xfeat_score.py:
    PYTHONUTF8=1 ../../venv/Scripts/python.exe quy_tac_and.py
Ngưỡng chọn trên chính S04 nên số hơi lạc quan; chỉ dùng để chọn cấu hình nhận TẠM."""
import sys, json, numpy as np
sys.argv = ["x", "report"]
import eval_nhan_tam as E
from classes import CLASSES
meta=json.loads(E.META.read_text(encoding="utf-8"))
gallery, queries = E.split(meta["crops"])
s4={m["identity"] for m in queries if m["identity"]}
gallery={k:v for k,v in gallery.items() if k in CLASSES}
# tái dùng phần dựng truy vấn trong cmd_report
catalog=E.EV.load_catalog(); names={}
for sname in ("S06","S04"):
    rows,_=E.EV.load_rows([E.OBJ/"dataset"/"raw"/sname],"photo",catalog)
    for r in rows: names[(sname,r["image"])]=r["foreign_names"]
queries=[q for q in queries if q["kind"] in ("sample_box","foreign")]
used={c for v in gallery.values() for c in v}
queries+= [m for m in meta["crops"] if m["session"]=="S06" and m["kind"]=="foreign" and m["id"] not in used]
for q in queries:
    if q["kind"]=="foreign":
        g={catalog.get(n,{}).get("giong") or None for n in names.get((q["session"],q["image"]),[])}
        q["giong"]=g.pop() if len(g)==1 else None
emb=dict(np.load(E.OUT/"emb_dinov3_small_rotmask.npz"))
S=E.score_table(emb,gallery,queries,"clsmean")
xf=json.loads((E.OUT/"xfeat_scores.json").read_text())
G,I,ST=[],[],[]
for q in queries:
    for k in CLASSES:
        t=(S[q["id"]][k], xf[q["id"]][k], q["clean"] if q["kind"]=="sample_box" else None, q["id"])
        if q["identity"]==k: G.append(t)
        else:
            I.append(t)
            if q["kind"]=="foreign" and q.get("giong")==k: ST.append(t)
G=np.array([g[:2] for g in G]); I=np.array([i[:2] for i in I]); STa=np.array([s[:2] for s in ST])
print("thật",len(G),"mạo danh",len(I),"cùng loại",len(ST))
print("inliers trung vị: thật",np.median(G[:,1]),"| mạo danh",np.median(I[:,1]),"| cùng loại",np.median(STa[:,1]))
print("dino trung vị: thật",np.median(G[:,0]).round(3),"| mạo danh",np.median(I[:,0]).round(3),"| cùng loại",np.median(STa[:,0]).round(3))
best=[]
for td in np.arange(0.30,0.80,0.02):
  for tm in [0,5,8,10,12,15,20,25,30]:
    tar=((G[:,0]>=td)&(G[:,1]>=tm)).mean(); far=((I[:,0]>=td)&(I[:,1]>=tm)).mean(); st=((STa[:,0]>=td)&(STa[:,1]>=tm)).mean()
    best.append((tar,far,st,td,tm))
for maxfar in (0.01,0.02,0.05):
    c=[b for b in best if b[1]<=maxfar]; b=max(c)
    print(f"FAR<={maxfar}: TAR {b[0]:.3f} FAR {b[1]:.3f} cùng loại {b[2]:.3f} | dino>={b[3]:.2f} inliers>={b[4]}")
for maxst in (0.05,0.10,0.15):
    c=[b for b in best if b[2]<=maxst and b[1]<=0.05]; b=max(c)
    print(f"cùng loại<={maxst}: TAR {b[0]:.3f} FAR {b[1]:.3f} cùng loại {b[2]:.3f} | dino>={b[3]:.2f} inliers>={b[4]}")
# các vật cùng loại lọt nhiều nhất ở mức FAR 5%
import collections
td,tm=max([b for b in best if b[1]<=0.05])[3:]
leak=[s for s in ST if s[0]>=td and s[1]>=tm]
print("lọt:",collections.Counter(tuple(names.get((m["session"],m["image"]),[])) for s in leak for m in [next(x for x in queries if x["id"]==s[3])]).most_common(8))
