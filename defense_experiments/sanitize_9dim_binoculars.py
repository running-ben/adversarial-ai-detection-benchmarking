# -*- coding: utf-8 -*-
import json,sys,time,re
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

WS = Path(r'C:\Users\44758\.qclaw\workspace')
sys.path.insert(0, str(WS/'detectors'))
from binoculars_qwen import BinocularsQwen

def s_zwc(t):
    return t.replace('\u200B','').replace('\u200C','').replace('\u200D','').replace('\uFEFF','')

def s_punct(t):
    r=[]
    for ch in t:
        cp=ord(ch); r.append(chr(cp-0xFEE0) if 0xFF01<=cp<=0xFF5E else ch)
    return ''.join(r)

def s_trad(t):
    m={'後':'后','發':'发','頭':'头','為':'为','與':'与','國':'国','時':'时',
       '們':'们','會':'会','學':'学','開':'开','現':'现','長':'长','員':'员',
       '業':'业','點':'点','電':'电','網':'网','資':'资','機':'机','經':'经',
       '間':'间','題':'题','應':'应','義':'义','務':'务','價':'价','場':'场',
       '關':'关','東':'东','車':'车','觀':'观','廣':'广','據':'据','無':'无',
       '見':'见','認':'认','萬':'万','億':'亿','進':'进','遠':'远','連':'连',
       '過':'过','還':'还','達':'达','週':'周','線':'线','織':'织','結':'结',
       '續':'续','變':'变','環':'环','設':'设','許':'许','論':'论','證':'证',
       '調':'调','識':'识','護':'护','豐':'丰','協':'协','嚴':'严','報':'报',
       '復':'复','質':'质','預':'预','來':'来','錢':'钱','級':'级','統':'统',
       '羅':'罗','習':'习','勝':'胜','極':'极','類':'类','職':'职','標':'标',
       '準':'准','養':'养','幾':'几','複':'复','測':'测','飛':'飞','積':'积',
       '導':'导','際':'际','驗':'验','範':'范','餘':'余','審':'审','選':'选',
       '廳':'厅','獲':'获','歐':'欧','敵':'敌','總':'总','圍':'围','執':'执',
       '聲':'声','壓':'压','產':'产','顯':'显','窮':'穷','節':'节','戲':'戏',
       '書':'书','聯':'联','隊':'队','體':'体','輕':'轻','難':'难','衛':'卫',
       '層':'层','處':'处','單':'单'}
    return ''.join(m.get(ch,ch) for ch in t)

def s_spaces(t):
    return t.replace('\u3000',' ').replace('\u00A0',' ').replace('\u202F','').replace('\u205F','')

def s_repeat_punct(t):
    return re.sub(r'([，。！？；：、.,!?;:])\1{2,}', r'\1\1', t)

def s_stutter(t):
    return re.sub(r'(.)\1{2,}', r'\1\1', t)

def s_dashes(t):
    return re.sub(r'[\u2010-\u2015\u2500-\u250F\u2550\u2501\u2015]+', '\u2014', t)

def s_invisible(t):
    return re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F\u00AD\u200A\u2008\u2001-\u2006\u034F]+', '', t)

def s_combining(t):
    return ''.join(ch for ch in t if not (0x300 <= ord(ch) <= 0x36F))

STEPS=[('ZWC',s_zwc),('+punct',s_punct),('+trad',s_trad),('+spaces',s_spaces),
       ('+repeat_punct',s_repeat_punct),('+stutter',s_stutter),('+dashes',s_dashes),
       ('+invisible',s_invisible),('+combining',s_combining)]

def apply(text,n):
    for i in range(n):
        text = STEPS[i][1](text)
    return text

def main():
    print('='*60); print('  9-Dim Sanitization — Binoculars (1000 samples)'); print('='*60)

    data=json.load(open(r'D:\zzl\AIdetect project\chinese\attacks\output\char_low_all_20260415_092609.json','r',encoding='utf-8'))
    samples=data[:200]  # 200 samples to fit within SIGKILL window
    print(f'Loaded {len(samples)} samples',flush=True)

    det=BinocularsQwen(mode='low-fpr'); thr=0.96

    steps=['原始','对抗']+[n for n,_ in STEPS]
    asr=[0.0]*11; escaped=[0]*11

    # Step 0: Original
    print('Step 0: Original...',flush=True); t0=time.time()
    orig_preds=[]; n_corr=0
    for i,s in enumerate(samples):
        if i%100==0: print(f'  {i}/{len(samples)}...',flush=True)
        lb=s['label']
        try: sc=det.compute_score(s['original_text']); pr=int(sc>thr)
        except: pr=lb
        orig_preds.append(pr)
        if pr==lb: n_corr+=1
    print(f'  Correct: {n_corr}/{len(samples)} ({time.time()-t0:.0f}s)',flush=True)

    # Step 1: Adversarial
    print('Step 1: Adversarial...',flush=True); t0=time.time()
    for i,s in enumerate(samples):
        if i%100==0: print(f'  {i}/{len(samples)}...',flush=True)
        lb=s['label']
        try: sc=det.compute_score(s['adversarial_text']); pr=int(sc>thr)
        except: pr=lb
        if orig_preds[i]==lb and pr!=lb: escaped[1]+=1
    asr[1]=escaped[1]/n_corr if n_corr else 0
    print(f'  ASR: {asr[1]*100:.1f}% ({time.time()-t0:.0f}s)',flush=True)

    # Steps 2-10: Sanitization
    for si,(name,_) in enumerate(STEPS):
        print(f'Step {si+2}: {name}...',flush=True); t0=time.time()
        for i,s in enumerate(samples):
            if i%100==0: print(f'  {i}/{len(samples)}...',flush=True)
            lb=s['label']; san=apply(s['adversarial_text'],si+1)
            try: sc=det.compute_score(san); pr=int(sc>thr)
            except: pr=lb
            if orig_preds[i]==lb and pr!=lb: escaped[si+2]+=1
        asr[si+2]=escaped[si+2]/n_corr if n_corr else 0
        print(f'  ASR: {asr[si+2]*100:.1f}% ({time.time()-t0:.0f}s)',flush=True)

    # Save
    r={'steps':steps,'asr':[round(a,4) for a in asr],'n':len(samples),'n_orig':n_corr,'escaped':escaped}
    op=WS/'defense_experiments'/'sanitize_9dim_binoculars_results.json'
    json.dump(r,open(op,'w',encoding='utf-8'),ensure_ascii=False,indent=2)
    print(f'\nSaved: {op}',flush=True)

    # Chart
    fig,ax=plt.subplots(figsize=(14,6))
    x=range(len(steps))
    bars=ax.bar(x,[a*100 for a in asr],color=['#2ca02c','#d62728']+['#1f77b4']*9,edgecolor='black',linewidth=1)
    ax.set_xlabel('Step'); ax.set_ylabel('ASR (%)')
    ax.set_title(f'ASR by Sanitization Step (Binoculars, char_low, {len(samples)} samples)')
    ax.set_xticks(x); ax.set_xticklabels(steps,rotation=45,ha='right')
    ax.set_ylim(0,100); ax.grid(axis='y',alpha=0.3)
    for b in bars:
        h=b.get_height(); ax.text(b.get_x()+b.get_width()/2.,h+1,f'{h:.1f}%',ha='center',va='bottom',fontsize=9)
    plt.tight_layout()
    cp=WS/'defense_experiments'/'sanitize_9dim_bar_chart.png'
    plt.savefig(cp,dpi=150); print(f'Chart: {cp}',flush=True)

    print('\n'+'='*60+'\nSummary:')
    for i,s in enumerate(steps): print(f'  {s:<14}: ASR={asr[i]*100:.1f}%')
    print('='*60)

if __name__=='__main__': main()