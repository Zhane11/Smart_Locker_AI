import csv, sys, statistics as st
from ultralytics import YOLO
from classes import CLASSES
rows=[r for r in csv.DictReader(open('dataset/raw/S04/manifest.csv',encoding='utf-8')) if r['mode']=='photo']
for name in sys.argv[1:]:
    m=YOLO(f'runs/obb/{name}/weights/best.pt')
    weak, extra, low = {}, [], []
    for r in rows:
        p=m.predict(f"dataset/raw/S04/{r['image']}",imgsz=800,conf=0.05,verbose=False,device=0)[0]
        cls=p.obb.cls.int().tolist(); cf=p.obb.conf.tolist()
        for i,c in enumerate(CLASSES):
            n=int(r[c] or 0); s=sorted([f for k,f in zip(cls,cf) if k==i],reverse=True)
            if n: 
                w=s[n-1] if len(s)>=n else 0.0
                weak.setdefault(r['group'],[]).append(w)
                if w<0.6: low.append((r['image'],c,round(w,2)))
            if len(s)>n: extra.append(s[n])
    print(f"== {name}")
    for g,v in sorted(weak.items()):
        print(f"  nhom {g}: mon yeu nhat moi lop/anh, trung vi {st.median(v):.3f}, thap nhat {min(v):.3f}, so cap <0.6: {sum(x<0.6 for x in v)}/{len(v)}")
    print(f"  hop du manh nhat: >=0.3: {sum(x>=0.3 for x in extra)}, >=0.2: {sum(x>=0.2 for x in extra)}, max {max(extra) if extra else 0:.3f}")
    print("  cap <0.6:", low)
