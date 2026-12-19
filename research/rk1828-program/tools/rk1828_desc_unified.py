import json, re, sys
sys.path.insert(0,'tools')
def I(x):
    if isinstance(x,int): return x
    m=re.match(r'^(0x[0-9a-fA-F]+)',x); return int(m.group(1),16) if m else 0
spec=json.load(open('/tmp/run-spec.json'))
sch=json.load(open('results/2026-12-08-layer0-shared-output/schedule-authored.json'))
authored={e['at'] for e in sch['gemms']} | {e['at'] for e in sch['loops']}
inst=[]
for r in spec['runs']:
    if r['members'][0] in authored: continue
    dp=[p for p in r['groups'] if I(p[0])==0xFFF04010]
    if not dp: continue
    inst.append((r['members'][0],[I(x) for x in dp[0][1]]))
tmpl={}
for at,w in inst: tmpl.setdefault((w[0],w[20],w[21],w[16],w[17]), (w[1], w[12:]))
CLS_L10={0x40001111:4,0x40803311:4,0x40802311:1,0x40802210:280,0x40001115:288,0x40823390:128}
CLS_L2={0x40802210:0xFBFFFBFF,0x408022d0:0xFBFFFBFF}
pad=lambda x:(x+15)//16*16
def compose_packed(Rr,chunks,lane1,tail):
    b=[0]*12; b[0]=0x40802215; b[1]=lane1
    b[4]=((Rr-1)<<16)|(chunks-1); b[5]=0xF000F; b[6]=b[4]
    b[10]=pad(Rr)*chunks; b[11]=pad(Rr)
    return b+list(tail)
def compose_2217(M,lane1,tail):
    b=[0]*12; b[0]=0x40802217; b[1]=lane1; b[2]=0xFFFFFFFF
    b[4]=M-1; b[5]=0xF0117; b[6]=(M+15)//16-1; b[7]=((M-1)<<16)|M
    b[9]=280-M; b[10]=(M+15)//16; b[11]=280-M
    return b+list(tail)
def compose_4411(Rr,Ss,lane1,tail):
    b=[0]*12; b[0]=0x40804411; b[1]=lane1
    b[4]=(pad(Rr)-1)<<16; h=(Ss-1)//2; b[5]=(h<<16)|h
    b[6]=((Rr+15)//16-1)<<16; b[7]=pad(Rr)*((Rr+15)//16); b[9]=Ss-1; b[10]=1
    b[11]=(-(pad(Rr)*Ss//16-(Ss+15)))&0xFFFFFFFF
    return b+list(tail)
def compose_copy(cls,Rr,Ss,lane1,tail):
    b=[0]*12; b[0]=cls; b[1]=lane1
    if cls in CLS_L2: b[2]=CLS_L2[cls]
    b[4]=Rr-1; b[6]=0x11 if cls==0x40823390 else Rr-1
    dup=(Ss-1)&0xFFFF; b[5]=(dup<<16)|dup
    b[10]=CLS_L10.get(cls,Rr)
    return b+list(tail)
ok=0; bad=[]
for at,w in inst:
    lane1,tail=tmpl[(w[0],w[20],w[21],w[16],w[17])]
    cls=w[0]
    if cls==0x40802215 and (w[4]&0xFFFF)==0x23:
        cand=compose_packed((w[4]>>16)+1,(w[4]&0xFFFF)+1,lane1,tail)
    elif cls==0x40802217:
        cand=compose_2217(w[4]+1,lane1,tail)
    elif cls==0x40804411:
        cand=compose_4411((w[4]>>16)+1,w[9]+1,lane1,tail)
    else:
        cand=compose_copy(cls,w[4]+1,(w[5]>>16)+1,lane1,tail)
    diff=[i for i in range(32) if cand[i]!=w[i]]
    if diff: bad.append((at,hex(cls),diff[:4]))
    else: ok+=1
print('reproduced: %d of %d => total %d/65' % (ok,len(inst),ok+17))
for b in bad: print('   ', b)
