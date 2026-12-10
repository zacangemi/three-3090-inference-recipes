"""Recalculate reported rates from measured token counts and engine milliseconds."""
from collections import defaultdict
import csv
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / 'data' / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def prefill(rows):
    return 1000 * sum(int(r['fresh_tokens']) for r in rows) / sum(float(r['prefill_ms']) for r in rows)


def decode(rows):
    # The first output token is sampled from the prompt pass in these two builds.
    return 1000 * sum(int(r['output_tokens']) - 1 for r in rows) / sum(float(r['decode_ms']) for r in rows)


def subset(rows, run):
    return [r for r in rows if r['run'] == run]


def qwen_bands(rows):
    groups = defaultdict(list)
    for r in rows:
        case = r['case']
        if '-speed-' in case:
            groups[case.split('-')[2]].append(r)
        elif 'boundary' in case:
            groups['boundary'].append(r)
    return [(mean(int(r['context_tokens']) for r in g), mean(decode([r]) for r in g))
            for g in groups.values()]


def session_hours(rows, session):
    groups = defaultdict(list)
    for row in rows:
        if row['session'] == session:
            hour = int(float(row['completed_s']) // 3600) + 1
            groups[hour].append(row)
    return [(hour, len(group), decode(group)) for hour, group in sorted(groups.items())]


def check_matching(rows, runs, compare_cache=False):
    arms = [{r['case']: r for r in subset(rows, name)} for name in runs]
    assert arms[0] and all(arm.keys() == arms[0].keys() for arm in arms)
    for case in arms[0]:
        pair = [arm[case] for arm in arms]
        assert len({r['request_sha256'] for r in pair}) == 1, case
        if compare_cache:
            assert len({(r['context_tokens'], r['cached_tokens'], r['fresh_tokens']) for r in pair}) == 1


def power_cap_rates(qwen):
    caps = read('qwen-power-caps.csv')
    assert [int(c['cap_w_per_gpu']) for c in caps] == [250, 275, 300, 350]
    check_matching(qwen, [c['run'] for c in caps], compare_cache=True)
    measured = {}
    for cap in caps:
        assert cap['spec_type'] == 'none'
        rows = subset(qwen, cap['run'])
        fixed = [r for r in rows if 'vision' not in r['case']]
        assert len(rows) == 26 and len(fixed) == 25
        assert sorted(int(r['output_tokens']) for r in fixed) == [255] + [384] * 24
        early = [r for r in fixed if '-speed-4096-' in r['case']]
        boundary = [r for r in fixed if 'boundary' in r['case']]
        assert len(early) == 3 and len(boundary) == 1 and int(boundary[0]['context_tokens']) == 261873
        measured[int(cap['cap_w_per_gpu'])] = {
            'early': mean(decode([r]) for r in early),
            'boundary': decode(boundary),
            'decode': decode(fixed),
            'prefill': prefill(fixed),
        }
    return measured


def throughput_loss(rate, reference):
    return 100 * (1 - rate / reference)


def report_power_caps(qwen):
    rates = power_cap_rates(qwen)
    print('\nBoard cap / early decode / boundary decode / pooled decode / decode loss / pooled prefill / prefill loss')
    for cap, row in rates.items():
        decode_loss = throughput_loss(row['decode'], rates[350]['decode'])
        prefill_loss = throughput_loss(row['prefill'], rates[350]['prefill'])
        print(f"{cap} W   {row['early']:6.2f}   {row['boundary']:6.2f}   {row['decode']:6.3f}   "
              f"{decode_loss:+.2f}%   {row['prefill']:6.1f}   {prefill_loss:+.2f}%")


def main():
    qwen = read('qwen-requests.csv')
    ds = read('deepseek-window.csv')
    turns = read('deepseek-turns.csv')
    depths = read('deepseek-draft-depth.csv')
    entries = {(r['server_log_sha256'], r['line_number']): r['entry'] for r in read('native-timings.csv')}
    timing = re.compile(r'\| task +(\d+) \| +(prompt eval|eval) time += +([\d.]+) ms / +(\d+) tokens')
    checked = 0
    for group in [qwen, ds, turns, depths, read('qwen-december.csv'), read('deepseek-microbatch.csv'), read('qwen-original-depth-requests.csv')]:
        for r in group:
            assert int(r['context_tokens']) == int(r['cached_tokens']) + int(r['fresh_tokens'])
            assert int(r['prefill_line']) < int(r['decode_line'])
            task_ids = []
            for phase, label, tokens in [('prefill', 'prompt eval', 'fresh_tokens'), ('decode', 'eval', 'output_tokens')]:
                entry = entries[r['server_log_sha256'], r[phase + '_line']]
                match = timing.search(entry)
                assert match and match[2] == label and int(match[4]) == int(r[tokens]), entry
                assert abs(float(match[3]) - float(r[phase + '_ms'])) <= 0.011, entry
                task_ids.append(match[1])
            assert task_ids[0] == task_ids[1]
            checked += 1
    print(f'Checked {checked} request timings against paired native server lines.')

    report_power_caps(qwen)

    trials = read('qwen-trials.csv')
    check_matching(qwen, [r['run'] for r in trials], compare_cache=True)
    print('Qwen matched placement: run / pooled fixed-probe decode t/s / entire trial seconds / accepted of proposed (all requests)')
    for t in trials:
        rows = subset(qwen, t['run'])
        fixed = [r for r in rows if 'vision' not in r['case']]
        assert len(fixed) == 25 and sum(int(r['output_tokens']) for r in fixed) == 9471
        accepted = sum(int(r['accepted'] or 0) for r in rows)
        proposed = sum(int(r['proposed'] or 0) for r in rows)
        acceptance = f'{accepted}/{proposed} ({100 * accepted / proposed:.1f}%)' if proposed else 'off'
        print(f"{t['run']:12} {decode(fixed):6.2f} {float(t['elapsed_s']):8.2f}   {acceptance}")

    depth_runs = ['off', 'depth-2', 'depth-3', 'depth-3-repeat', 'depth-5']
    check_matching(depths, depth_runs, compare_cache=True)
    print('\nDeepSeek November draft depth / pooled decode t/s / summed client request seconds')
    for name in depth_runs:
        rows = subset(depths, name)
        assert [int(r['output_tokens']) for r in rows] == [151, 256, 256]
        wall_s = sum(float(r['request_wall_s']) for r in rows)
        print(f'{name:15} {decode(rows):6.2f} {wall_s:8.2f}')

    print('\nDeepSeek: cold seconds / cold prefill / cold decode / pooled growing prefill / growing decode (t/s)')
    runs = ['original', 'prefill', 'performance']
    check_matching(ds, runs)
    for name in runs:
        rows = subset(ds, name)
        cold = [r for r in rows if r['case']=='cold-full']
        growing = [r for r in rows if r['case'].startswith('step-')]
        assert len(growing) == 5 and len(cold) == 1 and int(cold[0]['fresh_tokens']) == 261872
        print(f"{name:12} {float(cold[0]['prefill_ms'])/1000:8.2f} {prefill(cold):8.2f} "
              f"{decode(cold):7.2f} {prefill(growing):8.2f} {decode(growing):7.2f}")

    check_matching(turns, ['prefill','performance'])
    base = {r['case']: int(r['output_tokens'])-1 for r in subset(turns,'prefill')}
    print('\nArchived turns: actual engine seconds / estimated seconds at baseline output lengths')
    for name in ['prefill','performance']:
        rows = subset(turns,name)
        actual = sum(float(r['prefill_ms'])+float(r['decode_ms']) for r in rows)/1000
        equal = sum(float(r['prefill_ms'])/1000 + base[r['case']]/decode([r]) for r in rows)
        print(f'{name:12} {actual:8.2f} {equal:8.2f}')

    sessions = read('production-sessions.csv')
    print('\nHourly pooled decode in two separate production sessions (t/s)')
    for name in ['Qwen', 'DeepSeek']:
        bins = session_hours(sessions, name)
        print(f"{name:12} {sum(n for _, n, _ in bins)} requests   " +
              ' / '.join(f'{rate:.2f}' for _, _, rate in bins))


if __name__ == '__main__':
    main()
