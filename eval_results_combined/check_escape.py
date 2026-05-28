import json, os
base = r'C:\Users\44758\.qclaw\workspace\eval_results'
for at in ['char','word','sentence','llm']:
    for lv in ['low','medium','high']:
        p = os.path.join(base, f'{at}_{lv}', 'report.json')
        with open(p, 'r', encoding='utf-8') as f:
            r = json.load(f)
        er = r.get('escape_rate', 'MISSING')
        top_keys = list(r.keys())[:10]
        print(f'{at}_{lv}: escape_rate={er}, top_keys={top_keys}')
