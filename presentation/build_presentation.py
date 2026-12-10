"""Build an editable PowerPoint with charts and notes using local notebook results."""
from __future__ import annotations
import contextlib
import io
import json
import math
import posixpath
import textwrap
import zipfile
from collections import Counter
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation'
ASSETS = OUT / 'assets'
PREVIEWS = OUT / 'previews'
ASSETS.mkdir(parents=True, exist_ok=True)
PREVIEWS.mkdir(parents=True, exist_ok=True)
notebook = json.loads((ROOT / 'data_exploration.ipynb').read_text())
NAVY='142D42'; TEAL='13857C'; BLUE='3168B3'; ORANGE='D48A28'; INK='193447'
MUTED='526878'; BG='F5F7F8'; WHITE='FFFFFF'; LINE='DAE2E7'; PALE='E8F3EF'
COLORS={'backhand': '#'+BLUE, 'forehand':'#'+TEAL, 'overhead':'#'+ORANGE}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#B8C6CF',
                     'axes.labelcolor':'#'+MUTED,'xtick.color':'#'+MUTED,'ytick.color':'#'+MUTED,
                     'figure.facecolor':'#'+WHITE,'axes.facecolor':'#'+WHITE})

# Reconstruct only existing data-processing cells; no training or test tuning is repeated.
ns={}
with contextlib.redirect_stdout(io.StringIO()):
    for c in notebook['cells']:
        if c['cell_type'] != 'code': continue
        code=''.join(c['source'])
        if code.startswith('class DataPipelineTests'): break
        exec(code, ns)
        ns['display']=lambda *args: None

class TableParser(HTMLParser):
    def __init__(self): super().__init__(); self.rows=[]; self.row=[]; self.text=''; self.in_cell=False
    def handle_starttag(self,tag,attrs):
        if tag=='tr':self.row=[]
        if tag in ('th','td'):self.in_cell=True;self.text=''
    def handle_data(self,data):
        if self.in_cell:self.text+=data
    def handle_endtag(self,tag):
        if tag in ('th','td'):self.row.append(self.text.strip());self.in_cell=False
        if tag=='tr' and self.row:self.rows.append(self.row)

def tables(id):
    c=next(c for c in notebook['cells'] if c.get('id')==id)
    found=[]
    for output in c.get('outputs',[]):
        h=''.join(output.get('data',{}).get('text/html',''))
        if '<table' in h:
            p=TableParser();p.feed(h);found.append(p.rows)
    return found

et=tables('classification-evaluate')
matrices=[np.array([[int(x) for x in row[1:]] for row in table[2:]])
          for table in et if table[0][0]=='predicted']
assert len(matrices)==2 and all(m.sum()==116 for m in matrices)
metrics=[]
for name,m in zip(['Decision tree','Random forest'],matrices):
    precision=np.diag(m)/m.sum(axis=0);recall=np.diag(m)/m.sum(axis=1)
    f1=2*precision*recall/(precision+recall)
    metrics.append({'name':name,'accuracy':np.trace(m)/m.sum(),
                    'precision':precision.mean(),'recall':recall.mean(),'f1':f1.mean()})
ft=tables('classification-features')
forest_importances=next(t for t in ft if len(t)>1 and t[1][1]=='Random forest' and t[0][2]=='feature')
importance_names=[row[2] for row in forest_importances[1:6]]
importance_values=[float(row[3]) for row in forest_importances[1:6]]
count_report=ns['count_report']
exact=int(count_report.count_matches_expected.sum());total=len(count_report)
mae=float(count_report.absolute_count_error.mean())
assert exact==35 and total==48

# Scientific figures, generated from actual signals and saved notebook results.
def savefig(fig,name):
    p=ASSETS/name;fig.savefig(p,dpi=180,bbox_inches='tight',pad_inches=.12);plt.close(fig);return p

fig,axes=plt.subplots(2,3,figsize=(12,4.25),sharex=True,sharey='row',layout='constrained')
for j,label in enumerate(ns['LABELS']):
    r=ns['development'][ns['development'].label.eq(label)].iloc[0]
    data=ns['aligned_by_id'][r.recording_id]
    t=data.seconds_elapsed-data.seconds_elapsed.iloc[0]
    for i,sensor in enumerate(['accelerometer','gyroscope']):
        axes[i,j].plot(t[t<=15],data.loc[t<=15,f'{sensor}_magnitude'],color=COLORS[label],lw=1.2)
        axes[i,j].grid(axis='y',alpha=.18)
        axes[i,j].set_xlim(0,15)
        if i==0:axes[i,j].set_title(label.title(),fontweight='bold',color=COLORS[label])
        else:axes[i,j].set_xlabel('Time (s)')
        if j==0:axes[i,j].set_ylabel(('Acceleration' if i==0 else 'Gyroscope')+'\nmagnitude (native units)')
raw_chart=savefig(fig,'raw_signals.png')

rid=count_report.loc[count_report.count_matches_expected,'recording_id'].iloc[0]
diag=ns['rep_diagnostics_by_id'][rid];events=ns['rep_events_by_id'][rid]
origin=diag.seconds_elapsed.iloc[0]
fig,ax=plt.subplots(figsize=(8.1,3.35),layout='constrained')
ax.plot(diag.time_s,diag.raw_magnitude,color='#BCC8D1',lw=.8,label='Raw magnitude')
ax.plot(diag.time_s,diag.envelope,color='#'+BLUE,lw=1.7,label='150 ms RMS envelope')
ax.axhline(diag.high_threshold.iloc[0],color='#'+ORANGE,ls='--',lw=1.2,label='Peak threshold')
ax.axhline(diag.low_threshold.iloc[0],color='#'+TEAL,ls=':',lw=1.2,label='Activity threshold')
for e in events.to_dict('records'):
    ax.axvspan(e['start_time_s']-origin,e['end_time_s']-origin,color='#'+TEAL,alpha=.08)
    ax.scatter(e['peak_time_s']-origin,e['peak_magnitude'],s=24,color='#'+ORANGE,zorder=4)
    ax.annotate(str(e['rep_index']),(e['peak_time_s']-origin,e['peak_magnitude']),xytext=(0,7),
                textcoords='offset points',ha='center',fontsize=10,color='#'+INK)
ax.set_xlabel('Time (s)');ax.set_ylabel('Gyroscope magnitude\n(native units)')
ax.set_ylim(top=diag.envelope.max()*1.25);ax.legend(loc='upper right',fontsize=8,ncol=2,frameon=False)
ax.grid(axis='y',alpha=.15)
counter_chart=savefig(fig,'rep_counter.png')

fig,ax=plt.subplots(figsize=(7.3,3.7),layout='constrained')
frequency=count_report.detected_count.value_counts().sort_index()
ax.bar(frequency.index,frequency.values,color=['#'+TEAL if x==10 else '#AAB9C5' for x in frequency.index],width=.65)
for x,y in frequency.items():ax.text(x,y+.5,str(y),ha='center',fontweight='bold',color='#'+INK)
ax.set_xticks(frequency.index);ax.set_xlabel('Detected reps per recording');ax.set_ylabel('Development recordings')
ax.set_ylim(0,40);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
count_chart=savefig(fig,'count_distribution.png')

fig,ax=plt.subplots(figsize=(7.5,3.55),layout='constrained')
labels={'gyroscope_z_mean':'Gyroscope z mean','accelerometer_z_mean':'Acceleration z mean',
        'accelerometer_x_dominant_frequency_hz':'Acceleration x dominant frequency',
        'gyroscope_x_rms':'Gyroscope x RMS','gyroscope_y_dominant_frequency_hz':'Gyroscope y dominant frequency'}
ax.barh([labels[x] for x in importance_names][::-1],importance_values[::-1],color='#'+TEAL,height=.6)
ax.set_xlabel('Fitted forest impurity importance');ax.set_xlim(0,.115)
for i,v in enumerate(importance_values[::-1]):ax.text(v+.002,i,f'{v:.3f}',va='center',fontsize=10)
ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
importance_chart=savefig(fig,'feature_importances.png')

# Native slide objects and matching PNG previews. Coordinates use a 1280 x 720 canvas.
W,H=1280,720;EMU=9525
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NS=f'xmlns:a="{A}" xmlns:r="{R}" xmlns:p="{P}"'
FONT='/System/Library/Fonts/Supplemental/Arial.ttf'
BOLD='/System/Library/Fonts/Supplemental/Arial Bold.ttf'
def font(size,bold=False):return ImageFont.truetype(BOLD if bold else FONT,round(size))
def color(hex):return '#'+hex

def group_header():
    return '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'

def transform(x,y,w,h):
    return f'<a:xfrm><a:off x="{round(x*EMU)}" y="{round(y*EMU)}"/><a:ext cx="{round(w*EMU)}" cy="{round(h*EMU)}"/></a:xfrm>'

class Slide:
    def __init__(self,section,title,seconds,dark=False):
        self.elements=[];self.images=[];self.notes='';self.dark=dark;self.seconds=seconds
        self.canvas=Image.new('RGB',(W,H),color(NAVY if dark else BG));self.draw=ImageDraw.Draw(self.canvas)
        self.title=title;self.section=section
        if not dark:
            self.rect(48,42,34,5,TEAL)
            self.text(96,32,970,25,section.upper(),16,TEAL,True)
            self.text(48,82,1180,90,title,43,INK,True)
            self.text(1100,33,132,26,f'{seconds} sec',16,MUTED,align='right')
    def rect(self,x,y,w,h,fill):
        i=len(self.elements)+2
        self.elements.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Rectangle {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>{transform(x,y,w,h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>')
        self.draw.rectangle((x,y,x+w,y+h),fill=color(fill))
    def text(self,x,y,w,h,text,size=26,fill=INK,bold=False,align='left'):
        assert 0<=x<W and 0<=y<H and x+w<=W+1 and y+h<=H+1,(text,x,y,w,h)
        f=font(size,bold);lines=[]
        for paragraph in str(text).split('\n'):
            if not paragraph:lines.append('');continue
            line=''
            for word in paragraph.split():
                test=(line+' '+word).strip()
                if self.draw.textlength(test,font=f)>w and line:lines.append(line);line=word
                else:line=test
            lines.append(line)
        spacing=size*1.2
        assert len(lines)*spacing<=h+4,(text,len(lines),size,h)
        for line in lines:assert self.draw.textlength(line,font=f)<=w+2,(line,w)
        ps=[]
        for j,line in enumerate(lines):
            width=self.draw.textlength(line,font=f)
            px=x if align=='left' else (x+(w-width)/2 if align=='center' else x+w-width)
            self.draw.text((px,y+j*spacing),line,font=f,fill=color(fill),anchor='lt')
            ps.append(f'<a:p><a:pPr algn="{dict(left="l",center="ctr",right="r")[align]}"><a:lnSpc><a:spcPts val="{round(spacing*.75*100)}"/></a:lnSpc></a:pPr><a:r><a:rPr lang="en-US" sz="{round(size*.75*100)}" b="{int(bold)}"><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill><a:latin typeface="Arial"/></a:rPr><a:t>{escape(line)}</a:t></a:r><a:endParaRPr lang="en-US" sz="{round(size*.75*100)}"/></a:p>')
        i=len(self.elements)+2
        self.elements.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Text {i}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{transform(x,y,w,h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>{"".join(ps)}</p:txBody></p:sp>')
    def image(self,path,x,y,w,h):
        im=Image.open(path).convert('RGB');ratio=min(w/im.width,h/im.height)
        nw,nh=round(im.width*ratio),round(im.height*ratio)
        xx=x+(w-nw)/2;yy=y+(h-nh)/2
        self.canvas.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(round(xx),round(yy)))
        i=len(self.elements)+2;rid=f'rId{len(self.images)+2}';self.images.append(path)
        self.elements.append(f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="{escape(path.name)}" descr="{escape(path.stem.replace("_"," "))}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>{transform(xx,yy,nw,nh)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')
    def footer(self,index,note=''):
        c='B4C4D0' if self.dark else MUTED
        self.text(48,681,1130,20,note or 'Group 2  |  Pickleball swing recognition  |  Source: project notebook',14,c)
        self.text(1182,678,50,24,f'{index:02d}',16,c,align='right')
    def xml(self):
        bg=NAVY if self.dark else BG
        return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sld {NS}><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{bg}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg><p:spTree>{group_header()}{"".join(self.elements)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'

slides=[]
def new(section,title,seconds,dark=False):
    s=Slide(section,title,seconds,dark);slides.append(s);return s

def bullet(s,y,heading,body,x=48,w=530):
    s.rect(x,y+5,6,22,TEAL)
    s.text(x+20,y,w-20,36,heading,27,INK,True)
    s.text(x+20,y+41,w-20,84,body,22,MUTED)

# 1 — 30 seconds.
s=new('Problem overview','Pickleball swing recognition',30,True)
s.text(52,46,1110,30,'CS328 FINAL PROJECT  /  GROUP 2',18,'6DD0C1',True)
s.text(52,121,1160,150,'Pickleball swing\nrecognition',60,WHITE,True)
s.text(54,301,1090,68,'Can phone motion distinguish backhand, forehand and overhead swings?',30,'DAE5EC')
for i,(label,c) in enumerate([('BACKHAND',BLUE),('FOREHAND',TEAL),('OVERHEAD',ORANGE)]):
    s.rect(54+i*250,407,230,44,c);s.text(61+i*250,417,216,28,label,19,WHITE,True,align='center')
for i,label in enumerate(['Record','Align','Detect reps','Extract features','Classify']):
    x=54+i*236;s.text(x,513,205,40,label,24,WHITE,True)
    if i<4:s.text(x+201,514,30,34,'→',25,'6DD0C1')
s.text(54,598,1150,32,'Althan Nguyen  •  Aidan Jiang  •  Minh Anh Vuong',22,'B4C4D0')
s.notes='''SECTION 1 — Problem overview and pipeline. Target: 30 seconds.
We built a prototype to count repeated pickleball swings and classify each detected swing as backhand, forehand, or overhead. The motivation is to summarize which shots a player practices using motion sensors rather than manually reviewing a recording. Our pipeline records accelerometer and gyroscope data, aligns the sensors, detects candidate reps, extracts features, and compares two classifiers. The original proposal covered forehand and backhand; overhead is our third-class extension.
Source: project proposal, dataset manifest, and notebook pipeline. This is an offline notebook prototype; do not describe a deployed or real-time application.'''

# 2 — 45 seconds.
s=new('Data collection','Two participants. Sixty recordings.',45)
for i,(value,label) in enumerate([('2','participants'),('60','recordings'),('600','expected reps')]):
    x=48+i*402;s.rect(x,189,380,137,WHITE);s.text(x+22,203,330,70,value,59,TEAL,True);s.text(x+24,280,330,33,label,24,MUTED)
s.text(48,361,700,40,'Each person: 30 recordings × 10 reps',30,INK,True)
s.text(48,416,680,76,'SensorLogger • accelerometer + gyroscope\nTwo iPhone 15 devices • approximately 100 Hz',24,MUTED)
for i,(label,c) in enumerate([('Backhand',BLUE),('Forehand',TEAL),('Overhead',ORANGE)]):
    y=352+i*90;s.rect(850,y,8,68,c);s.text(879,y,325,32,label,27,INK,True);s.text(879,y+37,325,28,'20 recordings / 200 expected reps',20,MUTED)
s.text(48,556,730,55,'600 is the collection-protocol total, not a manually verified count of detected events.',22,MUTED)
s.notes='''SECTION 2 — Data collection and processing, first of two slides. Target: 45 seconds.
Two people contributed 30 recordings each, confirmed by the group. At ten intended reps per recording, that is 300 expected reps per person and 600 overall. The manifest contains 20 recordings for each of the three strokes, equivalent to 200 expected reps per class. SensorLogger exports identify two iPhone 15 devices, and both accelerometer and gyroscope sample at approximately 100 Hz. Recording durations range from about 33.6 to 50.9 seconds. We retained separate folders for each class and recording, with original ZIP archives preserved.
Participant totals come from the user's confirmation; metadata establishes devices, not participant identities. Individual device-to-participant mappings and exact sensor placement are not recorded, so do not claim a verified mapping or placement.'''

# 3 — 45 seconds.
s=new('Data collection & processing','Different strokes produce different motion traces',45)
s.image(raw_chart,38,180,1204,385)
s.rect(48,586,1184,62,PALE)
s.text(70,600,1140,40,'Magnitude captures overall motion; x, y and z retain directional information.',25,INK)
s.notes='''SECTION 2 — Signal examples. Target: 45 seconds.
These are actual development recordings, with the first fifteen seconds displayed for each class. The upper row shows accelerometer magnitude, and the lower row shows gyroscope magnitude. Repeated bursts correspond to candidate swings separated by quieter periods. The patterns differ in amplitude and rotational structure, which motivates feature extraction. We use magnitude to describe total motion strength, while retaining individual axes so that direction is not lost. These illustrations are not a classifier or proof of generalization; sensor placement and individual technique can also change the signals.
Source: aligned development signals reconstructed from notebook cells. Both sensor rows use native export units. No unsupported physical unit label is applied.'''

# 4 — 45 seconds.
s=new('Technical implementation','Align the sensors, then detect candidate swings',45)
bullet(s,184,'100 Hz shared time grid','Use overlapping sensor coverage; reject interpolation gaps above 100 ms.',w=425)
bullet(s,309,'Magnitude-based counter','Gyroscope magnitude → 150 ms RMS envelope → adaptive thresholds.',w=425)
bullet(s,434,'Variable swing windows','Merge gaps <350 ms; peaks ≥1 s apart; pad each window by 150 ms.',w=425)
s.image(counter_chart,493,192,735,342)
s.text(513,556,690,63,'Example: numbered peaks and shaded candidate windows. The detector is never forced to return 10.',23,MUTED)
s.notes='''SECTION 3 — Technical implementation, first of three slides. Target: 45 seconds.
We align accelerometer and gyroscope signals onto a common 100 Hz grid without extrapolation. The rep counter uses gyroscope magnitude, smoothed with a centered 150 millisecond moving RMS envelope. Adaptive lower and upper thresholds identify activity intervals and require a sufficiently strong peak. Short gaps below 350 milliseconds are merged, activity shorter than 120 milliseconds is rejected, and competing peaks must be at least one second apart. Windows are padded by 150 milliseconds and separated at neighboring peak midpoints. Window duration is variable; this is not a fixed sliding-window scheme with a percentage overlap. The expected ten reps is only checked afterward.
More detail if asked: thresholds use the 20th-to-95th percentile envelope range; high fraction .35, low fraction .15, minimum peak 2 native units. Centered smoothing makes this an offline detector. All candidate windows remain unreviewed.'''

# 5 — 35 seconds.
s=new('Technical implementation','57 features describe each candidate swing',35)
s.rect(48,185,1184,83,NAVY);s.text(74,206,1128,48,'2 sensors × 4 signals × 7 summaries + duration = 57',35,WHITE,True)
s.text(48,311,535,42,'Signals',30,TEAL,True)
s.text(48,366,535,116,'For each sensor:\nx, y, z and magnitude\nm = √(x² + y² + z²)',28,INK)
s.text(652,311,580,42,'Time + frequency features',30,TEAL,True)
s.text(652,366,566,158,'Mean • standard deviation\nMinimum • maximum • RMS\nAbsolute 95th percentile\nDominant frequency',27,INK)
s.text(48,566,1130,60,'Features are computed per detected swing for classification; recording-level features are used for exploration.',23,MUTED)
s.notes='''SECTION 3 — Feature engineering. Target: 35 seconds.
For each sensor, we calculate x, y, z, and vector magnitude. From each of these eight signals, we extract mean, standard deviation, minimum, maximum, RMS, absolute 95th percentile, and dominant frequency. That gives 56 signal features, plus swing-window duration, for 57 candidates. RMS means root mean square of the signal, not root mean squared prediction error. Dominant frequency comes from a mean-centered FFT with a Hann window. Classification uses features from individual detected windows; earlier exploratory plots summarize whole recordings. Labels and recording or device IDs are excluded from feature inputs.'''

# 6 — 40 seconds.
s=new('Technical implementation','Feature selection stays inside development folds',40)
for x,value,subtitle in [(48,'48 recordings','485 candidate swings / development'),(664,'12 recordings','116 candidate swings / held-out test')]:
    s.rect(x,185,568,105,WHITE);s.text(x+24,200,520,48,value,37,TEAL,True);s.text(x+24,252,520,28,subtitle,21,MUTED)
bullet(s,326,'Four-fold grouped GridSearch','All swings from one recording stay together. Compare top 8, top 16 and all 57 features.',w=562)
bullet(s,458,'Selector fits within each training fold','Tune depth and leaf size using macro F1; test recordings remain out of selection.',w=562)
s.text(691,329,510,38,'Chosen configurations',29,INK,True)
s.text(691,386,510,171,'Decision tree: depth 6, leaf ≥8\n16 selected features\n\nRandom forest: 150 trees\nDepth 6, leaf ≥5; all 57 features',25,MUTED)
s.notes='''SECTION 3 — Models and evaluation design. Target: 40 seconds.
We reserve 12 of the 60 recordings for testing and use 48 for development. The fixed counter yields 485 development candidate swings and 116 held-out candidate swings. Four-fold stratified grouped validation keeps all windows from each recording together, including exact duplicates through sensor fingerprints. GridSearch compares top-eight, top-sixteen, and all-feature inputs and tunes model depth and minimum leaf size. A random-forest selector fits only inside each training fold. Validation favored a depth-six decision tree with minimum leaf size eight and sixteen features. The random forest uses 150 trees, depth six, minimum leaf size five, and all 57 features. Test labels do not choose these settings.
Validation macro F1: decision tree .904; random forest .992. This is a recording holdout, not an unseen-participant or verified cross-session experiment.'''

# 7 — 45 seconds.
s=new('Results & analysis','Random forest classified 115 of 116 test windows',45)
headers=['Model','Accuracy','Macro precision','Macro recall','Macro F1']
xs=[48,377,583,801,1015]; widths=[329,206,218,214,217]
for x,w,h in zip(xs,widths,headers):s.rect(x,190,w,57,NAVY);s.text(x+13,207,w-26,30,h,21,WHITE,True)
rows=[['Majority baseline','35.3%','11.8%','33.3%','17.4%']]
rows += [[m['name']]+[f'{100*m[k]:.1f}%' for k in ['accuracy','precision','recall','f1']] for m in metrics]
for i,row in enumerate(rows):
    y=251+i*82;fill=PALE if i==2 else WHITE
    for x,w,v in zip(xs,widths,row):s.rect(x,y,w,77,fill);s.text(x+13,y+23,w-26,40,v,27,TEAL if i==2 else INK,i==2)
s.text(48,527,1184,58,'Both models: 12/12 recordings correct by majority vote.',29,INK,True)
s.text(48,591,1184,48,'Preliminary scores on detected, unreviewed windows; missed reps are evaluated separately.',22,MUTED)
s.notes='''SECTION 4 — Results, first of four slides. Target: 45 seconds.
On the 116 detected test windows, the decision tree correctly classified 111, for 95.7 percent accuracy and .959 macro F1. The random forest correctly classified 115, for 99.1 percent accuracy and .991 macro F1. Random-forest macro precision is .992 and macro recall is .990. A majority-class baseline reaches only 35.3 percent accuracy. Voting across each recording gives both models the correct label for all twelve recordings. These are encouraging controlled-recording results, but the labels are inherited from the source recording and candidate windows have not been manually validated. Missed swings are not included as classification errors, so these are not end-to-end detection-and-classification accuracy figures.
Metrics are derived from the saved notebook confusion matrices; macro metrics give equal weight to each class.'''

# 8 — 45 seconds.
s=new('Results & analysis','The forest made one classification error',45)
for offset,name,m in [(48,'Decision tree',matrices[0]),(673,'Random forest',matrices[1])]:
    s.text(offset,180,550,44,name,32,TEAL,True)
    s.text(offset+153,237,370,27,'Predicted stroke',18,MUTED,align='center')
    labs=['Backhand','Forehand','Overhead']
    for j,label in enumerate(labs):s.text(offset+153+j*121,279,116,26,label,17,MUTED,True,align='center')
    for i,label in enumerate(labs):
        s.text(offset,340+i*74,137,30,label,21,INK,True)
        for j in range(3):
            fill=TEAL if i==j else ('F2DCC1' if m[i,j]>0 else 'E5EBEF')
            x=offset+153+j*121;y=320+i*74;s.rect(x,y,116,69,fill)
            s.text(x,y+17,116,44,str(m[i,j]),30,WHITE if i==j else INK,True,align='center')
    error='5 backhands → forehand' if name=='Decision tree' else '1 overhead → forehand'
    s.text(offset,577,548,40,error,26,INK,True)
s.notes='''SECTION 4 — Confusion matrices. Target: 45 seconds.
Rows are the actual source-recording labels and columns are predicted strokes. The test set contains 41 detected backhand windows, 40 forehand windows, and 35 overhead windows. The decision tree confuses five backhand windows with forehands; all other windows are correct. The forest correctly classifies all backhand and forehand windows and misclassifies one overhead window as forehand. That produces the accuracy difference seen on the previous slide. The unequal support reflects automatic detection counts rather than a planned class imbalance: the protocol expected forty reps per test class.
All matrix entries come directly from notebook output. The labels are inherited from recordings; do not describe these as independently annotated individual swings.'''

# 9 — 45 seconds.
s=new('Results & analysis','Counting is the next accuracy bottleneck',45)
s.image(count_chart,456,186,776,390)
s.text(48,202,375,78,f'{exact}/{total}',64,TEAL,True)
s.text(48,292,375,71,'recordings match the\nexpected 10-rep count',25,INK)
s.text(48,401,375,72,f'{mae:.2f}',58,TEAL,True)
s.text(48,478,375,70,'mean absolute count error\nper development recording',24,INK)
s.rect(48,595,1184,55,PALE);s.text(69,607,1140,33,'Matching the total does not prove that every detected event is a real swing.',23,INK)
s.notes='''SECTION 4 — Rep counting. Target: 45 seconds.
The counter returns exactly ten detections in 35 of 48 development recordings, which is 72.9 percent exact-count agreement. Mean absolute count error is .48 reps per recording. The distribution shows that most recordings are counted correctly, but difficult cases range from six to fifteen detections. Altogether it detects 485 candidate swings against 480 expected development reps. That total is only a protocol comparison: a missed real swing and a false extra peak can cancel out. We have not measured event precision or recall because manual event labels are still needed. Multiple motion phases can create extra peaks, and continuous motion can merge consecutive reps. Our next priority is reviewing actual event times and boundaries.
Source: notebook development count_report. No expected count is supplied to the detector.'''

# 10 — 45 seconds.
s=new('Results & analysis','Directional features rank highly in the forest',45)
s.image(importance_chart,31,185,830,390)
s.text(900,194,332,38,'Feature selection',28,TEAL,True)
s.text(900,252,332,150,'Decision tree: 16 features\nRandom forest: all 57\n\nA smaller subset did not improve forest validation.',23,INK)
s.text(900,435,332,37,'Sensor comparison',28,TEAL,True)
s.text(900,487,332,120,'Both sensors are used.\nAccel-only and gyro-only comparisons are future work.',23,MUTED)
s.text(48,600,1180,43,'Importance is model-specific; correlated features can share signal.',24,MUTED)
s.notes='''SECTION 4 — Feature and sensor findings. Target: 45 seconds.
The forest's leading fitted impurity importance is gyroscope z mean, followed by accelerometer z mean, accelerometer x dominant frequency, gyroscope x RMS, and gyroscope y dominant frequency. This suggests directional features complement magnitude-based strength measurements in this dataset. These are fitted model importances, not causal explanations or independent tests of each feature. The decision tree selects sixteen candidates, whereas validation favors all 57 for the forest. Therefore we do not force a reduced feature set when it performs worse. Both sensors are included, but we have not run accelerometer-only or gyroscope-only ablations, so we cannot claim which sensor is best or that fusion outperforms either alone.
Source: saved random-forest feature_importances table in the notebook. Importance values are development impurity reductions, not held-out permutation importance.'''

# 11 — 60 seconds.
s=new('Conclusions','A strong prototype, with clear validation work ahead',60)
bullet(s,190,'What we learned','Controlled pickleball motion contains useful classification patterns. The forest performed best on this split.',w=562)
bullet(s,335,'Main challenges','Rep boundaries, multiple motion peaks, consistent placement, and data from only two people.',w=562)
s.rect(667,188,565,382,NAVY);s.text(695,215,509,40,'Next steps',32,WHITE,True)
s.text(695,285,509,235,'01  Manually annotate reps and windows\n\n02  Validate on new sessions and players\n\n03  Compare accel-only, gyro-only and both',25,'E4EDF2')
s.text(48,600,1184,38,'Keep detection quality separate from classification accuracy.',28,TEAL,True)
s.notes='''SECTION 5 — Conclusions. Target: 60 seconds.
Our main finding is that a relatively simple motion-sensor pipeline can separate these three strokes in controlled recordings, and the random forest outperformed the decision tree on the reserved recording split. Both overall motion and directional features are useful candidates. The harder challenge is reliable event segmentation: high classification accuracy on detected windows does not guarantee that all true swings were found or correctly bounded. We also have only two participants, unknown participant mappings, and no verified unseen-session evaluation, so the present scores should not be generalized to arbitrary players. Next we will manually mark event times, correct swing windows, and measure event precision and recall. Then we can collect independent sessions or players, compare sensor ablations, and repeat final evaluation using a new untouched holdout if the pipeline changes after observing the current test results.
The trained pipeline objects exist after notebook execution; this presentation describes an offline analysis prototype, not a deployed application.'''

# 12 — 120 seconds.
s=new('Q&A','Questions',120,True)
s.text(52,58,1120,29,'Q&A  /  2 MINUTES',20,'6DD0C1',True)
s.text(52,156,1150,92,'Questions?',76,WHITE,True)
s.text(55,309,1120,164,'How do we verify every rep?\nWhat changes for a new player?\nCould this work during a real rally?',32,'DBE7EF')
s.text(55,572,1120,58,'Notebook: data_exploration.ipynb\nGroup 2  •  Althan Nguyen, Aidan Jiang, Minh Anh Vuong',22,'B4C4D0')
s.notes='''SECTION 6 — Questions and answers. Allow 2 minutes.
Possible questions and concise answers:
Why gyroscope for counting? It measures rotational movement, and its magnitude gives an orientation-independent strength signal. This is a chosen prototype signal, not proof it is the optimal sensor; compare alternatives later.
How did you avoid train/test leakage? Entire recordings and exact duplicate fingerprints stay in one split. Feature selection is fitted inside development training folds, and test labels are not used for selecting configurations.
Why retain all features for the forest? Grouped validation gave the best macro F1 with all 57 candidates; the best decision tree used sixteen.
What is RMS? Root mean square of sensor values; it is a feature, not root mean squared prediction error.
Why is counting not perfect? A single swing can have several peaks, and continuous movement can merge swings. Manual event annotations are needed to measure and improve event precision/recall.
Does 99.1 percent apply to new players? No. It applies to detected windows from twelve held-out recordings in a two-participant dataset. Windows are unreviewed; unseen-player and unseen-session evaluation remains future work.
Can this run live? Not as currently written: centered smoothing and recording-based processing are offline. Streaming buffering and real-rally idle/background examples would be needed.
Which sensor is best? Sensor-only ablations have not yet been run.'''

assert len(slides)==12 and sum(s.seconds for s in slides)==600
for i,s in enumerate(slides,1):
    s.footer(i)
    s.canvas.save(PREVIEWS/f'slide_{i:02d}.png')

# Office Open XML package: text and layout are native editable PowerPoint objects.
REL='http://schemas.openxmlformats.org/package/2006/relationships'
def rels(items):
    return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="'+REL+'">'+''.join(f'<Relationship Id="{id}" Type="{R}/{type}" Target="{escape(target)}"/>' for id,type,target in items)+'</Relationships>'
clrmap='<p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/>'
colors={'dk1':INK,'lt1':WHITE,'dk2':NAVY,'lt2':BG,'accent1':TEAL,'accent2':BLUE,'accent3':ORANGE,'accent4':'71899A','accent5':'A5C6BB','accent6':'B4C9E0','hlink':BLUE,'folHlink':'815A9C'}
fill='<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
fmt='<a:fmtScheme name="Basic"><a:fillStyleLst>'+fill*3+'</a:fillStyleLst><a:lnStyleLst>'+('<a:ln w="12700">'+fill+'<a:prstDash val="solid"/></a:ln>')*3+'</a:lnStyleLst><a:effectStyleLst>'+('<a:effectStyle><a:effectLst/></a:effectStyle>')*3+'</a:effectStyleLst><a:bgFillStyleLst>'+fill*3+'</a:bgFillStyleLst></a:fmtScheme>'
theme=f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><a:theme xmlns:a="{A}" name="Pickleball"><a:themeElements><a:clrScheme name="Pickleball">{''.join(f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>' for k,v in colors.items())}</a:clrScheme><a:fontScheme name="Arial"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme>{fmt}</a:themeElements></a:theme>'''
master=f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldMaster {NS}><p:cSld><p:spTree>{group_header()}</p:spTree></p:cSld>{clrmap}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>'
layout=f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{group_header()}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
notes_master=f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:notesMaster {NS}><p:cSld><p:spTree>{group_header()}</p:spTree></p:cSld>{clrmap}<p:notesStyle/></p:notesMaster>'

def notes_xml(text):
    paragraphs=''.join(f'<a:p><a:r><a:rPr lang="en-US" sz="1200"/><a:t>{escape(line)}</a:t></a:r></a:p>' for line in text.split('\n'))
    shape=f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes Text"/><p:cNvSpPr txBox="1"/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr>{transform(60,200,600,660)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr/><a:lstStyle/>{paragraphs}</p:txBody></p:sp>'
    return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:notes {NS}><p:cSld><p:spTree>{group_header()}{shape}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'

files={}
files['_rels/.rels']=rels([('rId1','officeDocument','ppt/presentation.xml')])
files['ppt/presentation.xml']=f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>'+''.join(f'<p:sldId id="{255+i}" r:id="rId{i+2}"/>' for i in range(1,13))+f'</p:sldIdLst><p:sldSz cx="{W*EMU}" cy="{H*EMU}" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>'
files['ppt/_rels/presentation.xml.rels']=rels([('rId1','slideMaster','slideMasters/slideMaster1.xml'),('rId2','notesMaster','notesMasters/notesMaster1.xml')]+[(f'rId{i+2}','slide',f'slides/slide{i}.xml') for i in range(1,13)])
files['ppt/theme/theme1.xml']=theme
files['ppt/slideMasters/slideMaster1.xml']=master
files['ppt/slideMasters/_rels/slideMaster1.xml.rels']=rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml'),('rId2','theme','../theme/theme1.xml')])
files['ppt/slideLayouts/slideLayout1.xml']=layout
files['ppt/slideLayouts/_rels/slideLayout1.xml.rels']=rels([('rId1','slideMaster','../slideMasters/slideMaster1.xml')])
files['ppt/notesMasters/notesMaster1.xml']=notes_master
files['ppt/notesMasters/_rels/notesMaster1.xml.rels']=rels([('rId1','theme','../theme/theme1.xml')])
for i,s in enumerate(slides,1):
    files[f'ppt/slides/slide{i}.xml']=s.xml()
    relationships=[('rId1','slideLayout','../slideLayouts/slideLayout1.xml')]
    for j,image in enumerate(s.images,2):
        files['ppt/media/'+image.name]=image.read_bytes()
        relationships.append((f'rId{j}','image','../media/'+image.name))
    relationships.append(('rIdNotes','notesSlide',f'../notesSlides/notesSlide{i}.xml'))
    files[f'ppt/slides/_rels/slide{i}.xml.rels']=rels(relationships)
    files[f'ppt/notesSlides/notesSlide{i}.xml']=notes_xml(s.notes)
    files[f'ppt/notesSlides/_rels/notesSlide{i}.xml.rels']=rels([
        ('rId1','notesMaster','../notesMasters/notesMaster1.xml'),('rId2','slide',f'../slides/slide{i}.xml')])
overrides={'ppt/presentation.xml':'presentation.main','ppt/slideMasters/slideMaster1.xml':'slideMaster',
           'ppt/slideLayouts/slideLayout1.xml':'slideLayout','ppt/notesMasters/notesMaster1.xml':'notesMaster'}
for i in range(1,13):overrides[f'ppt/slides/slide{i}.xml']='slide';overrides[f'ppt/notesSlides/notesSlide{i}.xml']='notesSlide'
files['[Content_Types].xml']='<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'+''.join(f'<Override PartName="/{part}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.{kind}+xml"/>' for part,kind in overrides.items())+'<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/></Types>'

# Check XML and every internal relationship before writing the artifact.
for name,data in files.items():
    if name.endswith(('.xml','.rels')):ET.fromstring(data)
    if name.endswith('.rels'):
        base='' if name=='_rels/.rels' else posixpath.dirname(posixpath.dirname(name))
        for rel in ET.fromstring(data):
            target=posixpath.normpath(posixpath.join(base,rel.attrib['Target']))
            assert target in files,(name,target)
path=ROOT/'Pickleball_Final_Presentation.pptx'
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    for name,data in files.items():z.writestr(name,data)
with zipfile.ZipFile(path) as z:assert z.testzip() is None

# Visual overview for review; individual slide previews are also saved.
contact=Image.new('RGB',(1280,4*264),'#DCE4E9')
d=ImageDraw.Draw(contact)
for i,s in enumerate(slides):
    x=(i%3)*426;y=(i//3)*264
    contact.paste(s.canvas.resize((412,232),Image.Resampling.LANCZOS),(x+7,y+6))
    d.text((x+12,y+241),f'{i+1:02d}  {s.section}',font=font(13),fill='#'+INK)
contact.save(OUT/'slide_overview.png')
(OUT/'source_summary.json').write_text(json.dumps({
    'participants':2,'recordings_per_participant':30,'expected_reps_per_recording':10,
    'recordings':60,'expected_reps':600,'development_recordings':48,'test_recordings':12,
    'development_candidate_swings':485,'test_candidate_swings':116,
    'metrics':metrics,'confusion_matrices':[m.tolist() for m in matrices],
    'count_exact_agreement':exact,'count_recordings':total,'count_mae':mae,
    'slide_seconds':[s.seconds for s in slides],'total_seconds':sum(s.seconds for s in slides),
},indent=2)+'\n')
print(f'Created {path.name}: {len(slides)} slides, speaker notes, 10-minute timing.')
print(f'PowerPoint size: {path.stat().st_size/1e6:.2f} MB')
