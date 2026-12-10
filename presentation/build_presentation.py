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
COLORS={'backhand':'#'+BLUE, 'forehand':'#'+TEAL, 'overhead':'#'+ORANGE, 'forehand_slice':'#8551A8', 'backhand_slice':'#B85252'}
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


def table_records(table):
    return [dict(zip(table[0][1:], row[1:])) for row in table[1:]]

et=tables('classification-evaluate')
matrices=[np.array([[int(x) for x in row[1:]] for row in table[2:]])
          for table in et if table[0][0]=='predicted']
assert len(matrices)==2 and all(m.shape==(5,5) and m.sum()==188 for m in matrices)
metrics=[]
for name,m in zip(['Decision tree','Random forest'],matrices):
    precision=np.divide(np.diag(m),m.sum(axis=0),out=np.zeros(5),where=m.sum(axis=0)>0)
    recall=np.diag(m)/m.sum(axis=1)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(5),where=precision+recall>0)
    metrics.append({'name':name,'accuracy':np.trace(m)/m.sum(),
                    'precision':precision.mean(),'recall':recall.mean(),'f1':f1.mean()})
metric_table=next(t for t in et if 'swing_accuracy' in t[0])
metric_records=table_records(metric_table)
baseline=metric_records[0]
ft=tables('classification-features')
config_table=next(t for t in ft if 'selected_feature_count' in t[0])
configs={r['model']:r for r in table_records(config_table)}
forest_importances=next(t for t in ft if len(t)>1 and t[1][1]=='Random forest' and t[0][2]=='feature')
importance_names=[row[2] for row in forest_importances[1:6]]
importance_values=[float(row[3]) for row in forest_importances[1:6]]
sequence_tables=tables('sequence-predictions')
sequence_comparison=table_records(next(t for t in sequence_tables if 'predicted_order' in t[0]))
event_tables=[table_records(t) for t in sequence_tables if 'rep_index' in t[0]]
assert len(sequence_comparison)==len(event_tables)==4
sequence_events={(r['recording_id'],r['model']):events for r,events in zip(sequence_comparison,event_tables)}
primary_sequence_model=max(configs,key=lambda name:float(configs[name]['cv_macro_f1']))
sequence_rows=[r for r in sequence_comparison if r['model']==primary_sequence_model]
assert len(sequence_rows)==2
count_report=ns['count_report']
exact=int(count_report.count_matches_expected.sum());total=len(count_report)
mae=float(count_report.absolute_count_error.mean())
assert exact==49 and total==80
labels=list(ns['LABELS'])
pretty={'backhand':'Backhand','forehand':'Forehand','overhead':'Overhead',
        'forehand_slice':'Forehand slice','backhand_slice':'Backhand slice'}
abbrev={'backhand':'BH','forehand':'FH','overhead':'OH','forehand_slice':'FS','backhand_slice':'BS'}
def short_order(value):return ' → '.join(abbrev[x] for x in value.split(' → '))

def savefig(fig,name):
    p=ASSETS/name;fig.savefig(p,dpi=180,bbox_inches='tight',pad_inches=.12);plt.close(fig);return p

fig,axes=plt.subplots(2,5,figsize=(13,4.3),sharex=True,sharey='row',layout='constrained')
for j,label in enumerate(labels):
    r=ns['development'][ns['development'].label.eq(label)].iloc[0]
    data=ns['aligned_by_id'][r.recording_id]
    t=data.seconds_elapsed-data.seconds_elapsed.iloc[0]
    for i,sensor in enumerate(['accelerometer','gyroscope']):
        axes[i,j].plot(t[t<=15],data.loc[t<=15,f'{sensor}_magnitude'],color=COLORS[label],lw=1.2)
        axes[i,j].grid(axis='y',alpha=.18);axes[i,j].set_xlim(0,15)
        if i==0:axes[i,j].set_title(pretty[label].replace(' slice','\nslice'),fontweight='bold',color=COLORS[label],fontsize=11)
        else:axes[i,j].set_xlabel('Time (s)',fontsize=10)
        if j==0:axes[i,j].set_ylabel(('Acceleration' if i==0 else 'Gyroscope')+'\nmagnitude (native units)',fontsize=10)
        axes[i,j].tick_params(labelsize=9)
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
ax.set_ylim(0,frequency.max()*1.16);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
count_chart=savefig(fig,'count_distribution.png')

fig,ax=plt.subplots(figsize=(7.5,3.55),layout='constrained')
def feature_label(x):
    return (x.replace('accelerometer','Acceleration').replace('gyroscope','Gyroscope')
             .replace('_dominant_frequency_hz',' dominant frequency').replace('_p95_abs',' abs. p95')
             .replace('_magnitude',' magnitude').replace('_rms',' RMS').replace('_',' '))
ax.barh([feature_label(x) for x in importance_names][::-1],importance_values[::-1],color='#'+TEAL,height=.6)
ax.set_xlabel('Fitted forest impurity importance');ax.set_xlim(0,max(importance_values)*1.23)
for i,v in enumerate(importance_values[::-1]):ax.text(v+.001,i,f'{v:.3f}',va='center',fontsize=10)
ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
importance_chart=savefig(fig,'feature_importances.png')

# Replay plots reuse the saved model predictions. No model is refitted or tuned here.
fig,axes=plt.subplots(2,1,figsize=(12,4.5),sharex=True,layout='constrained')
for ax,row in zip(axes,sequence_rows):
    rid=row['recording_id'];recording=ns['sequence_manifest'].set_index('recording_id').loc[rid]
    folder=ROOT/recording.recording_path
    signals={sensor:ns['load_sensor'](folder/f'{sensor}.csv')[0] for sensor in ns['SENSORS']}
    aligned=ns['align_sensors'](signals,ns['RATE_HZ'])
    detected,diag=ns['count_reps'](aligned,ns['RATE_HZ'],**ns['REP_SETTINGS'])
    saved=sequence_events[(rid,primary_sequence_model)]
    assert len(detected)==len(saved)==int(row['detected_count'])
    origin=diag.seconds_elapsed.iloc[0]
    ax.plot(diag.time_s,diag.raw_magnitude,color='#C1CDD5',lw=.8)
    ax.plot(diag.time_s,diag.envelope,color='#'+INK,lw=1.4)
    for event in saved:
        label=event['prediction'];peak=float(event['peak_time_s'])-origin
        ax.axvspan(float(event['start_time_s'])-origin,float(event['end_time_s'])-origin,color=COLORS[label],alpha=.13)
        ax.scatter(peak,float(diag.envelope.iloc[np.argmin(abs(diag.seconds_elapsed-float(event['peak_time_s'])))]),color=COLORS[label],s=25,zorder=4)
        ax.annotate(pretty[label],(peak,float(diag.envelope.max())*1.05),ha='center',fontsize=10,color=COLORS[label],fontweight='bold')
    ax.set_title('Recording ending '+rid[-8:]+f" — {len(saved)} detected swings",loc='left',fontweight='bold',fontsize=11)
    ax.set_ylim(0,diag.envelope.max()*1.25);ax.grid(axis='y',alpha=.15)
    ax.set_ylabel('Gyroscope\nmagnitude',fontsize=10);ax.set_xlim(0,21)
axes[-1].set_xlabel('Elapsed time (s)')
sequence_chart=savefig(fig,'sequence_predictions.png')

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


# 1 — Problem and pipeline, 30 seconds.
s=new('Problem overview','Pickleball swing recognition',30,True)
s.text(52,46,1110,30,'CS328 FINAL PROJECT  /  GROUP 2',18,'6DD0C1',True)
s.text(52,121,1160,150,'Pickleball swing\nrecognition',60,WHITE,True)
s.text(54,301,1120,68,'Five shot types. One pipeline to count and classify swings from phone motion.',28,'DAE5EC')
for i,label in enumerate(labels):
    x=54+i*236;s.rect(x,407,220,44,COLORS[label][1:]);s.text(x+5,419,210,25,pretty[label].upper(),17,WHITE,True,align='center')
for i,label in enumerate(['Record','Align','Detect reps','Extract features','Classify']):
    x=54+i*236;s.text(x,513,205,40,label,24,WHITE,True)
    if i<4:s.text(x+201,514,30,34,'→',25,'6DD0C1')
s.text(54,598,1150,32,'Althan Nguyen  •  Aidan Jiang  •  Minh Anh Vuong',22,'B4C4D0')
s.notes='''SECTION 1 — Problem overview and pipeline. Target: 30 seconds.
We want to count pickleball swings and identify which shot was performed using phone motion sensors. The project now recognizes five classes: backhand, forehand, overhead, forehand slice, and backhand slice. One combined pipeline aligns the sensors, detects candidate reps, extracts features, and classifies each detected swing. We also replay two mixed recordings to test whether controlled-recording performance transfers to a short sequence.
This is an offline notebook prototype, not a deployed or real-time application.'''

# 2 — Data collection, 45 seconds.
s=new('Data collection','99 labeled recordings and two mixed sequences',45)
for i,(value,label) in enumerate([('99','single-stroke recordings'),('2','sequence recordings'),('5','stroke classes')]):
    x=48+i*402;s.rect(x,185,380,132,WHITE);s.text(x+22,199,330,70,value,59,TEAL,True);s.text(x+24,272,330,30,label,23,MUTED)
s.text(48,355,710,74,'Original collection: 2 participants,\n30 recordings each',29,INK,True)
s.text(48,450,720,100,'39 slice recordings added afterward.\nSensorLogger • two iPhone 15 devices\nAccelerometer + gyroscope • about 100 Hz',23,MUTED)
for i,label in enumerate(labels):
    y=349+i*53;s.rect(872,y+2,7,39,COLORS[label][1:]);s.text(894,y,338,29,f'{pretty[label]}: {int((ns["manifest"].label==label).sum())}',24,INK,True)
s.text(48,594,1180,51,'Protocol: 10 intended reps per single-stroke recording. Updated per-person slice totals are not mapped.',21,MUTED)
s.notes='''SECTION 2 — Data collection, first of two slides. Target: 45 seconds.
The complete collection now contains 101 recordings: 99 labeled single-stroke recordings and two mixed-sequence recordings. The original collection had two participants contributing thirty recordings each, with ten intended repetitions per recording. We then added 39 slice recordings. There are twenty recordings for each class except backhand slice, which has nineteen. Updated per-person contributions for those slice additions are not mapped. SensorLogger metadata identifies two iPhone 15 devices sampling accelerometer and gyroscope at about 100 Hz. ZIP archives, extracted CSVs, and manifest entries are paired and verified.
Ten reps is the collection protocol, not a manually verified count. For 99 single-stroke recordings it implies 990 intended reps; the two mixed sequences are separate five-event trials. Do not infer participant identity or exact sensor placement from device IDs.'''

# 3 — Raw signals, 45 seconds.
s=new('Data collection & processing','Raw motion traces across all five classes',45)
s.image(raw_chart,32,175,1216,407)
s.rect(48,596,1184,52,PALE)
s.text(70,609,1140,32,'Magnitude captures strength; individual axes preserve direction.',25,INK)
s.notes='''SECTION 2 — Signal illustrations. Target: 45 seconds.
These are actual development recordings for all five stroke classes, displaying their first fifteen seconds. The top row shows accelerometer magnitude and the bottom row shows gyroscope magnitude. Repeated motion bursts suggest where swings occur, but magnitude alone discards direction. That is why we keep x, y, and z as well. We use these traces to inspect activity and rest periods before feature extraction. The values retain their native export units. Amplitude differences can also reflect technique or placement, so visual separation does not establish performance on a new person.'''

# 4 — Counter, 45 seconds.
s=new('Technical implementation','Rep counter → windows → features → classifier',45)
bullet(s,184,'Shared 100 Hz timeline','Align overlapping sensor coverage; reject interpolation gaps above 100 ms.',w=425)
bullet(s,309,'Magnitude-based counter','Gyroscope magnitude → 150 ms RMS envelope → adaptive thresholds.',w=425)
bullet(s,434,'Variable swing windows','Merge gaps <350 ms; peaks ≥1 s apart; pad each window by 150 ms.',w=425)
s.image(counter_chart,493,192,735,342)
s.text(513,556,690,63,'The model classifies only the windows supplied by the rep counter. Expected counts are checked afterward.',23,MUTED)
s.notes='''SECTION 3 — Processing and counting. Target: 45 seconds.
The same pipeline handles repeated training strokes and mixed-sequence replay. After resampling both sensors onto the shared timeline, we count reps using gyroscope magnitude with a centered 150 millisecond moving RMS envelope. Lower and upper thresholds define activity and require a strong peak. Short gaps are merged, very brief events are rejected, and peaks must be at least one second apart. Each event gets a variable-length window with 150 milliseconds of padding. Adjacent padded windows are separated at peak midpoints, rather than using a fixed sliding-window overlap. The classifier receives only those windows.
Optional details: adaptive envelope range is the 20th-to-95th percentile span, high fraction .35, low fraction .15, minimum peak 2 native units, and minimum active duration .12 seconds. Expected ten-rep and five-event counts do not control detection.'''

# 5 — Features, 35 seconds.
s=new('Technical implementation','57 candidate features for every detected swing',35)
s.rect(48,185,1184,83,NAVY);s.text(74,206,1128,48,'2 sensors × 4 signals × 7 summaries + duration = 57',35,WHITE,True)
s.text(48,311,535,42,'Signals',30,TEAL,True)
s.text(48,366,535,116,'For each sensor:\nx, y, z and magnitude\nm = √(x² + y² + z²)',28,INK)
s.text(652,311,580,42,'Time + frequency features',30,TEAL,True)
s.text(652,366,566,158,'Mean • standard deviation\nMinimum • maximum • RMS\nAbsolute 95th percentile\nDominant frequency',27,INK)
s.text(48,566,1130,60,'Classification uses per-swing features. Recording-level summaries support exploration.',23,MUTED)
s.notes='''SECTION 3 — Feature engineering. Target: 35 seconds.
For both sensors we keep x, y, z, and magnitude. From each signal we calculate mean, standard deviation, minimum, maximum, RMS, absolute 95th percentile, and dominant frequency. This gives 56 signal features, plus window duration. RMS is root mean square of the measurements, not prediction error. Dominant frequency comes from a mean-centered FFT with a Hann window. Recording-level statistics help exploration, while classifiers use these summaries from individual candidate swing windows. IDs and expected sequence labels are not feature inputs.'''

# 6 — Training design, 40 seconds.
s=new('Technical implementation','Five-class training with grouped feature selection',40)
for x,value,subtitle in [(48,'80 recordings','813 candidate swings / development'),(664,'19 recordings','188 candidate swings / evaluation')]:
    s.rect(x,185,568,105,WHITE);s.text(x+24,200,520,48,value,37,TEAL,True);s.text(x+24,252,520,28,subtitle,21,MUTED)
bullet(s,326,'Four-fold grouped GridSearch','All swings from a recording stay together. Compare top 8, top 16 and all 57 features.',w=562)
bullet(s,458,'Feature selection stays inside folds','Tune depth and leaf size using macro F1. Both models selected all 57 features.',w=562)
s.text(691,329,510,38,'Chosen configurations',29,INK,True)
s.text(691,386,510,171,'Decision tree: depth 6, leaf ≥3\nRandom forest: 150 trees\nDepth 6, leaf ≥2\n\nTwo mixed sequences stay separate.',25,MUTED)
s.notes='''SECTION 3 — Classification design. Target: 40 seconds.
The 99 labeled recordings are divided into eighty for development and nineteen for recording-level evaluation. The unchanged detector yields 813 and 188 candidate windows respectively. Four-fold grouped GridSearch keeps entire recordings and exact duplicates together. A random-forest selector fits only inside each training fold, comparing eight, sixteen, and all features while tuning depth and leaf size. Both final models retain all 57. The tree has depth six and minimum leaf size three; the forest has 150 trees, depth six, and minimum leaf size two. Both mixed sequences stay outside fitting and validation.
Validation macro F1 is .892 for the tree and .970 for the forest. The original three-class evaluation subset was seen previously, so this is not a wholly fresh final benchmark or an unseen-participant evaluation.'''

# 7 — Metrics, 35 seconds.
s=new('Results & analysis',f'Random forest classified {np.trace(matrices[1])} of {matrices[1].sum()} test windows',35)
headers=['Model','Accuracy','Macro precision','Macro recall','Macro F1']
xs=[48,377,583,801,1015];widths=[329,206,218,214,217]
for x,w,h in zip(xs,widths,headers):s.rect(x,190,w,57,NAVY);s.text(x+13,207,w-26,30,h,21,WHITE,True)
rows=[['Majority baseline']+[f'{100*float(baseline[k]):.1f}%' for k in ['swing_accuracy','macro_precision','macro_recall','macro_f1']]]
rows += [[m['name']]+[f'{100*m[k]:.1f}%' for k in ['accuracy','precision','recall','f1']] for m in metrics]
for i,row in enumerate(rows):
    y=251+i*82;fill=PALE if i==2 else WHITE
    for x,w,v in zip(xs,widths,row):s.rect(x,y,w,77,fill);s.text(x+13,y+23,w-26,40,v,27,TEAL if i==2 else INK,i==2)
s.text(48,527,1184,45,'Recording votes: tree 18/19 correct; forest 19/19 correct.',28,INK,True)
s.text(48,585,1184,65,'Preliminary detected-window accuracy; the original test subset was observed earlier.\nThese scores do not measure end-to-end sequence recognition.',22,MUTED)
s.notes=f'''SECTION 4 — Model metrics, first of six slides. Target: 35 seconds.
The random forest correctly classifies 185 of 188 detected windows: 98.4 percent accuracy and .984 macro F1. The decision tree correctly classifies 171 windows: 91.0 percent accuracy and .910 macro F1. The majority-class baseline is about 16.5 percent accurate. Recording-majority votes are correct for nineteen of nineteen forest recordings and eighteen of nineteen tree recordings. These are preliminary five-class results on inherited labels and unreviewed windows. Missed swings are not included as classification errors, and the original test subset was observed in the earlier experiment.'''

# 8 — Five-class confusion matrices, 30 seconds.
s=new('Results & analysis','Five-class confusion matrices: three forest errors',30)
for offset,name,m in [(48,'Decision tree',matrices[0]),(673,'Random forest',matrices[1])]:
    s.text(offset,180,550,42,name,31,TEAL,True)
    s.text(offset+160,234,355,27,'Predicted class',18,MUTED,align='center')
    s.text(offset+50,269,90,25,'Actual',17,MUTED)
    for j,label in enumerate(labels):s.text(offset+160+j*71,270,66,25,abbrev[label],17,MUTED,True,align='center')
    for i,label in enumerate(labels):
        s.text(offset+66,315+i*54,72,28,abbrev[label],20,INK,True)
        for j in range(5):
            fill=TEAL if i==j else ('F2DCC1' if m[i,j]>0 else 'E5EBEF')
            x=offset+160+j*71;y=300+i*54;s.rect(x,y,66,50,fill)
            s.text(x,y+12,66,34,str(m[i,j]),25,WHITE if i==j else INK,True,align='center')
    errors=int(m.sum()-np.trace(m));s.text(offset,588,550,35,f'{errors} misclassified windows',25,INK,True)
s.text(48,641,1184,25,'BH: backhand   FH: forehand   OH: overhead   FS: forehand slice   BS: backhand slice',18,MUTED)
errors_text=[]
for name,m in zip(['Decision tree','Random forest'],matrices):
    errors_text.append(name+': '+', '.join(f'{m[i,j]} {pretty[labels[i]]} → {pretty[labels[j]]}' for i in range(5) for j in range(5) if i!=j and m[i,j]))
s.notes='''SECTION 4 — Confusion matrices. Target: 30 seconds.
Rows are actual recording labels and columns are model predictions. Both slice classes now appear explicitly, alongside backhand, forehand, and overhead. The decision tree makes seventeen errors and the forest makes three. Counts refer to automatically detected windows, not manually annotated events. The diagonal shows correct classifications; off-diagonal entries identify which stroke pairs need closer inspection.
Exact errors from the notebook:\n'''+ '\n'.join(errors_text)

# 9 — Counting, 25 seconds.
s=new('Results & analysis','Rep counting remains a separate challenge',25)
s.image(count_chart,456,186,776,390)
s.text(48,202,375,78,f'{exact}/{total}',64,TEAL,True)
s.text(48,292,375,71,'development recordings match\nthe expected 10-rep count',23,INK)
s.text(48,401,375,72,f'{mae:.2f}',58,TEAL,True)
s.text(48,478,375,70,'mean absolute count error\nper development recording',24,INK)
s.rect(48,595,1184,55,PALE);s.text(69,607,1140,33,'Count agreement is not event precision or recall.',25,INK)
s.notes='''SECTION 4 — Counting results. Target: 25 seconds.
Across eighty development recordings, forty-nine match the expected ten-rep count, or 61.25 percent. Mean absolute count error is .61 reps per recording. The detector returns 813 windows against 800 expected development reps. That aggregate total is not a count of verified true swings: missed reps and extra detections can cancel. Event-level precision and recall still require manual time annotations. We keep counting performance separate from classification scores.'''

# 10 — Features and sensors, 25 seconds.
s=new('Results & analysis','Both models retained all 57 candidate features',25)
s.image(importance_chart,31,185,830,390)
s.text(900,194,332,38,'Feature selection',28,TEAL,True)
s.text(900,252,332,150,'Top 8, top 16, or all 57?\n\nGrouped validation favored all features for both models.',23,INK)
s.text(900,435,332,37,'Sensor comparison',28,TEAL,True)
s.text(900,487,332,120,'Both sensors are used.\nAccel-only and gyro-only ablations are future work.',23,MUTED)
s.text(48,600,1180,43,'Fitted importance is model-specific; correlated features can share signal.',23,MUTED)
s.notes='''SECTION 4 — Feature findings. Target: 25 seconds.
Grouped validation selected all 57 features for both five-class models, rather than eight or sixteen. The plot shows the forest's current fitted impurity importances, recalculated for this experiment. These rankings are model-specific and can be shared across correlated features. Both sensors contribute candidate features, but sensor-only ablations have not been run, so we cannot identify the best sensor from this experiment.
Leading current features: '''+', '.join(feature_label(x) for x in importance_names)+'.'

# 11 — Actual mixed sequence predictions, 35 seconds.
s=new('Results & analysis','Neither replay recovered the complete five-swing order',35)
s.rect(48,180,1184,65,NAVY);s.text(72,197,1136,40,'Expected: OH → FH → BH → FS → BS',30,WHITE,True)
xs=[48,288,500,660];widths=[240,212,160,572]
for x,w,title in zip(xs,widths,['Model','Recording ends','Detected reps','Predicted order']):
    s.rect(x,269,w,47,NAVY);s.text(x+12,281,w-24,27,title,20,WHITE,True)
for i,r in enumerate(sequence_comparison):
    y=322+i*56;fill=PALE if r['model']=='Random forest' else WHITE
    values=[r['model'],r['recording_id'][-8:],r['detected_count'],short_order(r['predicted_order'])]
    for x,w,v in zip(xs,widths,values):
        s.rect(x,y,w,51,fill);s.text(x+12,y+12,w-24,34,v,24,INK,r['model']=='Random forest')
s.text(48,566,1184,27,'OH: overhead   FH: forehand   BH: backhand   FS: forehand slice   BS: backhand slice',18,MUTED)
s.text(48,614,1184,34,'Expected: 5 events in each recording. Count or class order was never forced.',24,TEAL,True)
s.notes='''SECTION 4 — Mixed-sequence results. Target: 35 seconds.
The expected order supplied by the group is overhead, forehand, backhand, forehand slice, then backhand slice. Both models receive only the detected windows. The first replay produces three events, classified by both as forehand, backhand, and forehand slice. The second produces four: the tree predicts overhead, backhand, backhand, forehand; the forest predicts forehand, backhand, forehand, overhead. Neither trial recovers all five events in order. We leave positional accuracy undefined when the event count differs. The expected order was used only afterward for comparison; these files never enter training.'''

# 12 — Sequence signal evidence, 30 seconds.
s=new('Results & analysis','The classifier can label only detected swings',30)
s.image(sequence_chart,38,179,1204,402)
s.rect(48,601,1184,48,PALE);s.text(69,613,1140,31,'Actual replay: rep counter → detected windows → features → random forest labels',23,INK)
s.notes='''SECTION 4 — Sequence timelines. Target: 30 seconds.
These are the actual replay signals with the saved random-forest predictions. Gray is raw gyroscope magnitude and the darker line is the smoothed envelope. Shaded regions are the windows passed to the classifier. There are three in the first recording and four in the second. Unshaded motion does not, by itself, prove a missed swing: without annotated event times, we cannot yet distinguish missed motions from merged events or boundary problems. Strong single-stroke scores therefore do not imply successful full-sequence recognition.
The forest was chosen for display using development macro F1, not replay performance. Model probability outputs are uncalibrated.'''

# 13 — Conclusions, 60 seconds.
s=new('Conclusions','Sequence recovery remains the main challenge',60)
bullet(s,190,'What we learned','Five-class random forest accuracy reached 98.4% on detected evaluation windows.',w=562)
bullet(s,335,'Main limitation','Mixed sequences produced only 3 and 4 windows. The full five-swing order was not recovered.',w=562)
s.rect(667,188,565,382,NAVY);s.text(695,215,509,40,'Next steps',32,WHITE,True)
s.text(695,285,509,235,'01  Annotate event times and windows\n\n02  Improve detection on development data\n\n03  Use new sessions / players and sensor ablations',25,'E4EDF2')
s.text(48,600,1184,38,'Evaluate the entire counter + classifier pipeline.',30,TEAL,True)
s.notes='''SECTION 5 — Conclusions. Target: 60 seconds.
We extended the prototype to five stroke classes and found that the random forest outperformed the decision tree on the reserved single-stroke recordings. However, the combined pipeline did not recover the complete expected order in either mixed recording. This is the main lesson: high classification accuracy on detected windows and reliable end-to-end activity recognition are different measurements. The next priority is to annotate real event times, inspect boundaries, and evaluate misses and false detections. Detector changes should use development annotations, followed by a new untouched sequence test. We also need verified participant/session groupings, fresh data from new people, and sensor-only comparisons. Current windows are unreviewed, and the original evaluation subset was observed previously, so the numbers are preliminary rather than a generalization guarantee.'''

# 14 — Q&A, 120 seconds.
s=new('Q&A','Questions',120,True)
s.text(52,58,1120,29,'Q&A  /  2 MINUTES',20,'6DD0C1',True)
s.text(52,156,1150,92,'Questions?',76,WHITE,True)
s.text(55,309,1120,164,'Why 98.4% accuracy but incomplete sequences?\nHow do we verify every rep?\nWhat changes for a new player?',32,'DBE7EF')
s.text(55,572,1120,58,'Notebook: data_exploration.ipynb\nGroup 2  •  Althan Nguyen, Aidan Jiang, Minh Anh Vuong',22,'B4C4D0')
s.notes='''SECTION 6 — Questions and answers. Allow 2 minutes.
Why high accuracy but incomplete sequences? Accuracy was measured on already detected single-stroke windows. The sequence detector returns fewer events than the expected five, and those windows also include classification mistakes. Missed swings are not in the classifier-only denominator.
Did you force the expected order? No. The predictor receives no expected count or sequence. The expected order is compared only after both models predict.
Why magnitude and individual axes? Magnitude measures total strength; axes retain direction. RMS is root mean square, not prediction error.
Why all 57 features? Grouped validation macro F1 favored all features for both five-class models. Feature selection fits inside the training folds.
Was the test untouched? The mixed sequences were excluded from fitting and selection. The original three-class subset of the expanded recording evaluation was already observed in a prior experiment, so it is not a wholly fresh final benchmark.
What data came from each participant? The group confirmed two people with thirty recordings each for the original collection. The additional slice recordings do not have a verified per-person mapping.
Can it run live? Current centered smoothing and whole-recording thresholds are offline. Streaming inference needs a causal detector and buffering.
Which sensor is best? Both sensors are used; sensor-only ablations remain future work.'''

assert len(slides)==14 and sum(s.seconds for s in slides)==600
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
files['ppt/presentation.xml']=f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>'+''.join(f'<p:sldId id="{255+i}" r:id="rId{i+2}"/>' for i in range(1,len(slides)+1))+f'</p:sldIdLst><p:sldSz cx="{W*EMU}" cy="{H*EMU}" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>'
files['ppt/_rels/presentation.xml.rels']=rels([('rId1','slideMaster','slideMasters/slideMaster1.xml'),('rId2','notesMaster','notesMasters/notesMaster1.xml')]+[(f'rId{i+2}','slide',f'slides/slide{i}.xml') for i in range(1,len(slides)+1)])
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
for i in range(1,len(slides)+1):overrides[f'ppt/slides/slide{i}.xml']='slide';overrides[f'ppt/notesSlides/notesSlide{i}.xml']='notesSlide'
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
contact=Image.new('RGB',(1280,math.ceil(len(slides)/3)*264),'#DCE4E9')
d=ImageDraw.Draw(contact)
for i,s in enumerate(slides):
    x=(i%3)*426;y=(i//3)*264
    contact.paste(s.canvas.resize((412,232),Image.Resampling.LANCZOS),(x+7,y+6))
    d.text((x+12,y+241),f'{i+1:02d}  {s.section}',font=font(13),fill='#'+INK)
contact.save(OUT/'slide_overview.png')

(OUT/'source_summary.json').write_text(json.dumps({
    'class_names':labels,'original_participants_confirmed':2,'original_recordings_per_participant':30,
    'additional_participant_mapping_verified':False,
    'recordings':len(ns['all_manifest']),'labeled_recordings':len(ns['manifest']),
    'sequence_recordings':len(ns['sequence_manifest']),'expected_single_stroke_reps':len(ns['manifest'])*10,
    'development_recordings':len(ns['development']),'test_recordings':len(ns['test_recordings']),
    'development_candidate_swings':len(ns['rep_events']),'test_candidate_swings':int(matrices[0].sum()),
    'metrics':metrics,'confusion_matrices':[m.tolist() for m in matrices],
    'configurations':configs,'forest_top_features':dict(zip(importance_names,importance_values)),
    'count_exact_agreement':exact,'count_recordings':total,'count_mae':mae,
    'expected_sequence':['overhead','forehand','backhand','forehand_slice','backhand_slice'],
    'sequence_model_displayed':primary_sequence_model,'sequence_comparison':sequence_comparison,
    'slide_seconds':[s.seconds for s in slides],'total_seconds':sum(s.seconds for s in slides),
},indent=2)+'\n')
print(f'Created {path.name}: {len(slides)} slides, updated five-class results and sequence replay, with speaker notes.')
print(f'Timing: {sum(s.seconds for s in slides)-120} seconds presentation + 120 seconds Q&A.')
print(f'PowerPoint size: {path.stat().st_size/1e6:.2f} MB')
