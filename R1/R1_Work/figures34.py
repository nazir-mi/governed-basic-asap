"""Figures 3 and 4 from the full-cohort registry outputs. Run after registry.py."""
from pathlib import Path
import csv, statistics as st, collections, math
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pypdfium2 as pdf
W=Path(__file__).resolve().parent
out=W/'Figures'
out.mkdir(exist_ok=True)
for font,fn in [('A','arial'),('B','arialbd')]:
 pdfmetrics.registerFont(TTFont(font,'C:/Windows/Fonts/'+fn+'.ttf'))
def rows(name):
 folder=W/'Registry' if (W/'Registry'/'by_rule.csv').exists() else W.parent/'Aggregates'/'Registry'
 with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def start(n,h,title):
 global c,H,path
 path=out/f'Figure_{n}.pdf'
 H=h
 c=canvas.Canvas(str(path),pagesize=(466,H),invariant=1)
 c.setTitle(title)
 c.setAuthor('Ilyasu et al.')
def save():
 c.showPage();c.save()
 with pdf.PdfDocument(path) as d:
  im=d[0].render(scale=600/72).to_pil().convert('RGB')
  im.save(path.with_suffix('.png'),dpi=(600,600))
def txt(x,y,s,size=9,b=False,col='#191b1e',a='c'):
 font='B' if b else 'A'
 c.setFillColor(col);c.setFont(font,size)
 s=str(s);w=pdfmetrics.stringWidth(s,font,size)
 x=x-({'l':0,'c':.5,'r':1}[a])*w
 assert y==H or x>=0 and x+w<466.1,(s,x,x+w)
 c.drawString(x,H-y,s)
def line(x,y,x2,y2,col='#303537',w=.65,dash=()):
 c.setStrokeColor(col);c.setLineWidth(w);c.setDash(list(dash));c.line(x,H-y,x2,H-y2);c.setDash([])
def box(x,y,w,h,fc,ec='#404040',lw=.55,hatch=False):
 c.setFillColor(fc);c.setStrokeColor(ec);c.setLineWidth(lw)
 c.rect(x,H-y-h,w,h,fill=1,stroke=1)
 if hatch:
  c.saveState()
  r=c.beginPath();r.rect(x,H-y-h,w,h);c.clipPath(r,stroke=0)
  for i in range(-int(h),int(w),6):line(x+i,y+h,x+i+h,y,ec,.52)
  c.restoreState()
def dot(x,y,r,f,e='#282828',lw=.5):
 c.setFillColor(f);c.setStrokeColor(e);c.setLineWidth(lw);c.circle(x,H-y,r,fill=1,stroke=1)
grid='#d6dbde'
orange='#d35e00'
ab=rows('ablation');g=rows('grid')
assert [(int(r['labels']),int(r['distinct'])) for r in ab]==[(11,11)]*3+[(12,12),(12,11)]
assert len(g)==39 and sum(float(t['j10'])==1 for t in g)==38 and math.isclose(min(float(t['j10'])for t in g),9/11)
start(3,204,'ASAP guardrail ablation and repair-influence weight sensitivity')
txt(111,10,'(a) ASAP guardrail ablation',10.6,True)
txt(357,10,'(b) Repair-influence weight sensitivity',10.6,True)
X=lambda i:75+i*10.4
for i in range(0,13,2):
 line(X(i),20,X(i),155,grid,.43,(1,1.8))
 txt(X(i),166,i,8.3)
line(X(11),19,X(11),155,'#4a4a4a',.8,(2,2))
for i,(t,fc) in enumerate(zip(['Full ASAP','Without|plausibility','Without|persistence','Without|artifact veto','Without|redundancy'],['#424242','#acacac','#acacac',orange,orange])):
 y=32+i*27
 s=t.split('|')
 for j,q in enumerate(s):txt(69,y+3+9.2*(j-(len(s)-1)/2),q,8.9,i==0,a='r')
 count=int(ab[i]['labels']);k=int(ab[i]['distinct'])
 box(75,y-8,X(k)-75,16,fc)
 if count>k:box(X(k),y-8,X(count)-X(k),16,'#fff2df','#8b3900',.65,True)
 txt(X(count)+5,y+3,count,9.6,True,a='l')
line(75,19,75,155);line(75,155,204,155)
txt(137,179,'Eligible labels',9.2,True)
box(11,189,12,8,'#fff2df','#8b3900',.6,True)
txt(29,196,'Duplicate label (11 distinct groups)',8.7,False,'#793700','l')
Y=lambda v:155-(v-.62)*330
for i in range(65,101,5):
 y=Y(i/100)
 line(283,y,464,y,grid if i<100 else '#606060',.5 if i<100 else .7,(1,1.6) if i<100 else (3,2))
 txt(278,y+2.8,f'{i/100:.2f}',8.2,a='r')
line(283,18,283,155);line(283,155,464,155)
c.saveState();c.translate(246,H-87);c.rotate(90);txt(0,H,'Agreement with reference',9);c.restoreState()
for j,(key,t,fill,edge,colour) in enumerate(zip(['j5','j7','j10','rho'],['Top 5','Top 7','Top 10','Full ranking'],['#a7d7ef','#9bd8ca','#ffd4a4','#e7bad6'],['#185579','#00564a','#933700','#7a3263'],['#469ed0','#13977d','#eb7500','#bd619a'])):
 x=305+45*j
 vals=sorted(float(q[key]) for q in g)
 q1,med,q3=st.quantiles(vals,n=4,method='inclusive')
 line(x,Y(max(vals)),x,Y(min(vals)),edge,1)
 for z in [min(vals),max(vals)]:line(x-9,Y(z),x+9,Y(z),edge,.8)
 if q3>q1:box(x-16,Y(q3),32,Y(q1)-Y(q3),fill,edge,.7)
 line(x-17,Y(med),x+17,Y(med),edge,2.6 if q3==q1 else 1.25)
 if j<3:txt(x,23,str(vals.count(1.0))+' of 39',8,True,edge)
 # Horizontal jitter only. Every marker retains its exact measured y coordinate.
 for v,k in collections.Counter(vals).items():
  dx=min(3.3,34/max(1,k-1))
  for l in range(k):dot(x+(l-(k-1)/2)*dx,Y(v),min(1.58,.44*dx),colour,edge,.22)
 txt(x,167,t,8.25,True);txt(x,178,'Jaccard' if j<3 else 'Spearman',8.4)
txt(370,196,'Top 10 unchanged in 38 of 39 schemes',8.9,True,'#8a3700')
save()
p={r['arm']:r for r in rows('performance')}
iv={(r['arm'],r['metric']):r for r in rows('intervals')}
for k in p:
 v=[float(r['AP'])for r in rows('by_rule')if r['arm']==k]
 assert len(v)==11 and math.isclose(min(v),float(p[k]['min_AP'])) and math.isclose(st.mean(v),float(p[k]['mean_AP']))
for a,b in [('P1','P4'),('P2','P3')]:
 for key in ['mean_AP','min_AP']:assert p[a][key]==p[b][key]
start(4,220,'Full-cohort repair performance and principal-slice uncertainty')
txt(126,10,'(a) AUPRC across 11 eligible slices',10.6,True)
txt(366,10,'(b) Abdominal pain with missing HR',10.6,True)
Y=lambda v:172-181*v
for i in range(9):
 y=Y(i*.1);line(34,y,258,y,grid,.46,(1,1.6));txt(29,y+2.8,f'{i*.1:.1f}',8.4,a='r')
line(34,22,34,172);line(34,172,258,172)
c.saveState();c.translate(10,H-97);c.rotate(90);txt(0,H,'Repair-slice AUPRC',9.2);c.restoreState()
cols=['#888888','#078675','#d86a10','#1c80b5']
for i,(k,l,fc,light) in enumerate(zip(['ERM','P1','P3','Combined'],['ERM','P1 / P4','P2 / P3','Combined'],cols,['#d5d5d5','#acdfd3','#f6c697','#add5e8'])):
 x=62+56*i
 for j,metric in enumerate(['mean_AP','min_AP']):
  v=float(p[k][metric]);xx=x+23*(j-.5)
  box(xx-11.5,Y(v),23,172-Y(v),light if j else fc,'#3b4447',.5,j)
  txt(xx+2.1*j,Y(v)-4,f'{v:.4f}',8.05,True)
 txt(x,185,l,8.9,True)
box(30,200,11,9,'#7a7a7a');txt(47,208,'Mean AUPRC',8.8,a='l')
box(127,200,11,9,'#dedede',hatch=True);txt(144,208,'Minimum AUPRC',8.8,a='l')
for i,(key,lo,hi,ticks,name) in enumerate([('AP',.48,.64,[.5,.55,.6],'AUPRC (higher is better)'),('Brier',.23,.285,[.24,.25,.26,.27,.28],'Brier score (lower is better)')]):
 top=31+99*i;bot=top+66
 txt(368,top-7,name,9,True)
 Y=lambda v:bot-(v-lo)*66/(hi-lo)
 for v in ticks:
  line(301,Y(v),464,Y(v),grid,.48,(1,1.6));txt(296,Y(v)+2.8,f'{v:.2f}',8.4,a='r')
 line(301,top,301,bot);line(301,bot,464,bot)
 for j,k in enumerate(['ERM','P3']):
  x=330+j*80;co=cols[2*j]
  v=float(p[k]['principal_'+key]);row=iv[k,key]
  low,high=[float(row[u])for u in ['low','high']]
  assert lo<low<v<high<hi
  line(x,Y(low),x,Y(high),co,1.45)
  for u in [low,high]:line(x-6,Y(u),x+6,Y(u),co,1.1)
  dot(x,Y(v),3.3,co)
  txt(x+9,Y(v)+3,f'{v:.4f}',9,True,a='l')
  txt(x,bot+12,['ERM','BASiC P3'][j],8.9,True)
save()
