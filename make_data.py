"""Rebuild the entirely fictional benchmark from original authored examples."""
from pathlib import Path
import csv
root=Path(__file__).parent
rows=[]
for line in (root/'data/scenarios.txt').read_text(encoding='utf-8').splitlines():
    if not line.strip() or line.startswith('#'):
        continue
    category,scenario,*messages=line.split('|')
    assert len(messages)==3
    for j,message in enumerate(messages,1):
        rows.append({'ticket_id':f'TKT-{len(rows)+1:04d}','category':category,'scenario_id':category+':'+scenario,'message':message})
assert len(rows)==225
assert len({r['message'] for r in rows})==len(rows)
with (root/'data/tickets.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['ticket_id','category','scenario_id','message'])
    writer.writeheader()
    writer.writerows(rows)
print('Wrote',len(rows),'fictional tickets across',len({r['scenario_id'] for r in rows}),'issue families')
