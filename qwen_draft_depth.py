"""Compute the December Qwen draft-depth comparison from the portable CSVs."""
import csv
from collections import defaultdict
from pathlib import Path

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))
def prefill(rows):
    return 1000*sum(int(r['fresh_tokens']) for r in rows)/sum(float(r['prefill_ms']) for r in rows)
def decode(rows):
    return 1000*sum(int(r['output_tokens'])-1 for r in rows)/sum(float(r['decode_ms']) for r in rows)
def acceptance(rows):
    proposed=sum(int(r['proposed'] or 0) for r in rows)
    return sum(int(r['accepted'] or 0) for r in rows)/proposed if proposed else None
def bands(rows):
    result=defaultdict(list)
    for row in rows:
        case=row['case']
        if '-speed-' in case:result[int(case.split('-')[2])].append(row)
        elif 'boundary' in case:result[262144].append(row)
    return result
def results(directory):
    trials=read(directory/'qwen-original-depth-runs.csv')
    rows=read(directory/'qwen-original-depth-requests.csv')
    groups={t['run']:[r for r in rows if r['run']==t['run']] for t in trials}
    assert sum(map(len,groups.values()))==len(rows)
    by_case=defaultdict(list)
    for r in rows:by_case[r['case']].append(r)
    for case,matched in by_case.items():
        assert len(matched)==len(trials) and len({r['run'] for r in matched})==len(trials)
        assert len({(r['request_sha256'],r['rendered_prompt_sha256'],r['context_tokens']) for r in matched})==1, case
        assert all(int(r['context_tokens'])==int(r['cached_tokens'])+int(r['fresh_tokens']) for r in matched)
    metrics={}
    for t in trials:
        name=t['run']
        cases=groups[name]
        assert len(cases)==28
        grouped=bands(cases)
        assert [len(v) for v in grouped.values()]==[3]*8+[1]
        fixed=[r for v in grouped.values() for r in v]
        assert sorted(int(r['output_tokens']) for r in fixed)==[255]+[384]*24
        n_fresh=sum(int(r['fresh_tokens']) for r in fixed)
        core=cases[:26]
        cold,tool=cases[-2:]
        assert cold['case']=='cold-full' and int(cold['fresh_tokens'])==261872 and int(cold['cached_tokens'])==0
        assert tool['case']=='archived-tool'
        assert ((acceptance(core) is None)==(int(t['depth'])==0)) or int(t['depth'])==1
        final=fixed[-1]
        assert int(final['context_tokens'])+int(final['output_tokens'])<=262144
        metrics[name]=dict(fresh=n_fresh,pp=prefill(fixed),tg=decode(fixed),accept=acceptance(core),
            prefill_s=sum(float(r['prefill_ms']) for r in fixed)/1000,decode_s=sum(float(r['decode_ms']) for r in fixed)/1000,
            full_s=float(t['main_replay_seconds']),first_s=float(t['startup_seconds']),cold_pp=prefill([cold]),
            cold_s=float(cold['prefill_ms'])/1000,boundary=decode([final]),tool_s=float(tool['client_seconds']),tool_tg=decode([tool]),
            tool_n=int(tool['output_tokens']),tool_valid=tool['format_check'],vision=t['vision_format_pass'],headroom=min(int(t[f'cuda{i}_min_free_mib']) for i in range(3)))
    return trials,groups,metrics

if __name__=='__main__':
    import sys
    directory=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'data'
    _,_,values=results(directory)
    print('arm       fresh tokens  fresh prefill  decode  boundary  cold prefill  replay(s)  accepted   tool(s)  tool tokens  tool/vision')
    for name,m in values.items():
        acc='off' if m['accept'] is None else f"{100*m['accept']:.1f}%"
        print(f"{name:9} {m['fresh']:12} {m['pp']:12.2f} {m['tg']:7.2f} {m['boundary']:8.2f} {m['cold_pp']:13.2f} {m['full_s']:10.1f} {acc:>9} {m['tool_s']:9.2f} {m['tool_n']:11}  {m['tool_valid']}/{m['vision']}")
