import re, sys, math, csv
D=sys.argv[1]; C=sys.argv[2]
def rows(path, name_re, racol, deccol, fix=False):
    out=[]
    for line in open(path, errors='ignore'):
        s=line.strip().replace('--','-')
        if not re.match(name_re, s): continue
        cells=[c.strip() for c in s.rstrip('\\').split('&')]
        try: out.append((cells[0] if racol else cells[-1], float(cells[racol]), float(cells[deccol]), s[:160]))
        except Exception: pass
    return out
tabs={
 'Mroz+2020 (2001.09584) Tab1': rows(D+'/2001.09584/microlensing_ZTF.tex', r'ZTF\d', 1, 2, fix=True),
 'Rodriguez+2022 (2112.07684)': rows(D+'/2112.07684/main.tex', r'ZTF\S* *& *[\d.]+ *& *-?[\d.]+ *&', 1, 2),
 'Medford+2023 (2201.08335)': rows(D+'/2201.08335/main.tex', r'\d+\\_\d+ *&', 3, 4),
 'Zhai+2024 high (2311.18627)': rows(D+'/2311.18627/table_high.tex', r'ZTF', 2, 3),
 'Zhai+2024 possible (2311.18627)': rows(D+'/2311.18627/table_possible.tex', r'ZTF', 2, 3),
}
# extra csv tables: name,ra,dec
for extra in sys.argv[3:]:
    lab,path=extra.split('=',1); t=[]
    for r in csv.reader(open(path)):
        try: t.append((r[0],float(r[1]),float(r[2]),','.join(r)[:160]))
        except: pass
    tabs[lab]=t
def sep(a,b,c,d):
    a,b,c,d=map(math.radians,(a,b,c,d))
    x=math.sin((d-b)/2)**2+math.cos(b)*math.cos(d)*math.sin((c-a)/2)**2
    return math.degrees(2*math.asin(math.sqrt(x)))*3600
for k,v in tabs.items(): print(f'{k}: {len(v)} rows')
for r in csv.DictReader(open(C)):
    ra,dec=float(r['ra']),float(r['dec']); best=[]
    for k,v in tabs.items():
        for n,a,b,s in v:
            d=sep(ra,dec,a,b)
            best.append((d,k,n,s))
    best.sort()
    hits=[b for b in best if b[0]<10]
    print(r['source_id'], 'nearest %.1f arcsec (%s %s)'%best[0][:3], 'HITS:' if hits else '', hits)
