# -*- coding: utf-8 -*-
"""Input Sanitization — 9-Dim Evaluation (100 samples, fast)"""

import json, re
from pathlib import Path

# 使用 attacks/output 中的完整数据
ATTACK_FILE = r'D:\zzl\AIdetect project\chinese\attacks\output\char_low_all_20260415_092609.json'
MAX_SAMPLES = 100

# ═══════════════════════════════════════════════════════════
# 9 维清洗函数（零外部依赖）
# ═══════════════════════════════════════════════════════════

def s_zwc(text):
    return (text.replace('\u200B','').replace('\u200C','')
             .replace('\u200D','').replace('\uFEFF',''))

def s_punct(text):
    r = []
    for ch in text:
        cp = ord(ch)
        r.append(chr(cp - 0xFEE0) if 0xFF01 <= cp <= 0xFF5E else ch)
    return ''.join(r)

def s_trad(text):
    m = {'後':'后','發':'发','頭':'头','為':'为','與':'与','國':'国','時':'时',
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
    return ''.join(m.get(ch, ch) for ch in text)

def s_spaces(text):
    return (text.replace('\u3000',' ').replace('\u00A0',' ')
             .replace('\u202F','').replace('\u205F',''))

def s_repeat_punct(text):
    return re.sub(r'([，。！？；：、.,!?;:])\1{2,}', r'\1\1', text)

def s_stutter(text):
    return re.sub(r'(.)\1{2,}', r'\1\1', text)

def s_dashes(text):
    return re.sub(r'[\u2010-\u2015\u2500-\u250F\u2550\u2501\u2015]+', '\u2014', text)

def s_invisible(text):
    return re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F\u00AD\u200A\u2008\u2001-\u2006\u034F]+', '', text)

def s_combining(text):
    return ''.join(ch for ch in text if not (0x300 <= ord(ch) <= 0x36F))

# ═══════════════════════════════════════════════════════════
STEPS = [
    ('原始',       lambda t: t),
    ('ZWC',        s_zwc),
    ('+punct',     s_punct),
    ('+trad',      s_trad),
    ('+spaces',    s_spaces),
    ('+重复标点',  s_repeat_punct),
    ('+stutter',   s_stutter),
    ('+dashes',    s_dashes),
    ('+invisible', s_invisible),
    ('+combining', s_combining),
]

# ═══════════════════════════════════════════════════════════
def load_samples(n=MAX_SAMPLES):
    print(f'Loading {n} samples...', end=' ', flush=True)
    samples = []
    with open(ATTACK_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # 均匀采样保持多样性
    step = max(1, len(data) // n)
    for i in range(0, min(len(data), n * step), step):
        d = data[i]
        if d.get('changed') and d.get('adversarial_text'):
            samples.append({
                'orig':   d['original_text'],
                'adv':    d['adversarial_text'],
                'label':  d['label'],
                'attack': d['attack_method'],
            })
        if len(samples) >= n:
            break
    print(f'got {len(samples)} changed samples (from {len(data)} total)')
    return samples

def main():
    print('=' * 60)
    print('  Input Sanitization — 9 Dimensions × 100 Samples')
    print('=' * 60)

    samples = load_samples(MAX_SAMPLES)

    # 攻击构成
    zwc = sum(1 for s in samples if 'zwc' in s['attack'].lower())
    punct = sum(1 for s in samples if 'punct' in s['attack'].lower())
    typo = sum(1 for s in samples if 'typo' in s['attack'].lower())
    print(f'Composition: zwc={zwc}  punct={punct}  typo={typo}')
    print()

    print(f'  {"Step":<12} {"Match%":>7} {"dMatch":>8}  {"Most effective at"}')
    print('  ' + '-' * 55)

    results = []
    prev = None

    for name, func in STEPS:
        match_count = sum(1 for s in samples if func(s['orig']) == func(s['adv']))
        rate = match_count / len(samples) * 100
        delta = '--' if prev is None else f'+{rate - prev:.1f}%'
        prev = rate
        print(f'  {name:<12} {rate:>6.1f}% {delta:>8}')
        results.append({'step': name, 'match%': round(rate, 2), 'delta': delta})

    print('=' * 60)

    # 收敛分析：哪一步贡献最大
    print('\n[Convergence analysis — first N steps to recover]')
    results_detail = []
    for name, func in STEPS[1:]:  # skip 原始
        match_count = sum(1 for s in samples if func(s['orig']) == func(s['adv']))
        rate = match_count / len(samples) * 100
        results_detail.append((name, rate))

    results_detail.sort(key=lambda x: -x[1])
    print('  Top steps by match rate:')
    for name, rate in results_detail[:5]:
        print(f'    {name:<15} {rate:>5.1f}%')

    # 典型样本
    print('\n[Typical sample — step by step]')
    s = samples[0]
    print(f'  ORIG: {s["orig"][:80]}')
    print(f'  ADV:  {s["adv"][:80]}')
    print(f'  ATTACK: {s["attack"]}')
    for name, func in STEPS:
        co = func(s['orig'])
        ca = func(s['adv'])
        m = 'MATCH' if co == ca else 'DIFF'
        print(f'  [{name:<12}] {m}')

    # 写入
    out = Path(r'C:\Users\44758\.qclaw\workspace\output\sanitize_9dim_results.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'results': results, 'n_samples': len(samples)}, f, ensure_ascii=False, indent=2)
    print(f'\nSaved: {out}')

if __name__ == '__main__':
    main()