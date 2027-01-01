"""Regenerates every number in README.md from raw/<version>/ (PROTOCOL.md gates).

Usage: python3 summarize.py v1|v2
"""
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

root = Path(__file__).parent
version = sys.argv[1]
raw = root / 'raw' / version
report = {}
lines = []

# --- Retrieval and structure -------------------------------------------------------------------
qual = raw / 'qualification'
assert (qual / 'COMPLETE').is_file(), 'qualification did not complete'
rows = list(csv.DictReader((qual / 'observations.tsv').open(), delimiter='\t'))
assert len(rows) == 2 * 3 * 3 * 5 * 2, len(rows)
cells = {}
for r in rows:
    cells.setdefault((r['dataset'], r['arm'], r['path'], int(r['trial'])), {})[r['builder']] = r

limit = 0.005 * 64 * 10  # 3.2 hits of 640
arms = {}
for arm in ('paired', 'deterministic', 'concurrent'):
    table = []
    for (dataset, a, path, trial), pair in sorted(cells.items()):
        if a != arm:
            continue
        b, c = pair['baseline'], pair['candidate']
        table.append({
            'dataset': dataset, 'path': path, 'trial': trial,
            'baseline_unreachable': int(b['unreachableL0']),
            'candidate_unreachable': int(c['unreachableL0']),
            'baseline_hits': int(b['hits']), 'candidate_hits': int(c['hits']),
            'candidate_healthy': c['healthy'] == 'true',
            'candidate_max_out_degree': int(c['maxOutDegree']),
            'tree_edges_added': int(c['treeEdgesAdded']),
            'edge_difference': c['edgeSymmetricDifference'],
        })
    gated = arm != 'concurrent'
    structural = all(t['candidate_unreachable'] == 0 and t['candidate_healthy']
                     and t['candidate_max_out_degree'] <= 32 for t in table)
    worst = min(t['candidate_hits'] - t['baseline_hits'] for t in table)
    base_sum = sum(t['baseline_hits'] for t in table)
    cand_sum = sum(t['candidate_hits'] for t in table)
    arms[arm] = {
        'gated': gated, 'cells': len(table),
        'structural_pass': structural,
        'worst_cell_hit_delta': worst,
        'per_cell_pass': worst > -limit,
        'baseline_hits_total': base_sum, 'candidate_hits_total': cand_sum,
        'aggregate_pass': cand_sum >= base_sum,
        'cells_candidate_lower': sum(t['candidate_hits'] < t['baseline_hits'] for t in table),
        'cells_candidate_higher': sum(t['candidate_hits'] > t['baseline_hits'] for t in table),
        'baseline_unreachable_total': sum(t['baseline_unreachable'] for t in table),
        'baseline_cells_with_unreachable': sum(t['baseline_unreachable'] > 0 for t in table),
        'rows': table,
    }
    arms[arm]['pass'] = structural and arms[arm]['per_cell_pass'] and arms[arm]['aggregate_pass']
report['retrieval'] = arms
report['retrieval_decision'] = 'pass' if all(
    arms[a]['pass'] for a in ('paired', 'deterministic')) else 'reject'

lines.append('| arm | gated | cells | baseline cells with unreachable (total) | candidate unreachable '
             '| hits baseline / candidate (of 19,200) | cells lower / higher | worst cell delta | pass |')
lines.append('|---|---|---|---|---|---|---|---|---|')
for arm, s in arms.items():
    lines.append(f"| {arm} | {'yes' if s['gated'] else 'no (unpaired)'} | {s['cells']} | "
                 f"{s['baseline_cells_with_unreachable']} ({s['baseline_unreachable_total']}) | "
                 f"{sum(t['candidate_unreachable'] for t in s['rows'])} | "
                 f"{s['baseline_hits_total']} / {s['candidate_hits_total']} | "
                 f"{s['cells_candidate_lower']} / {s['cells_candidate_higher']} | "
                 f"{s['worst_cell_hit_delta']:+d} | {s['pass'] if s['gated'] else 'n/a'} |")
lines.append('')
lines.append('| arm | dataset | path | baseline hits (5 trials) | candidate hits | baseline unreachable '
             '| tree edges added | layer-0 edge difference |')
lines.append('|---|---|---|---|---|---|---|---|')
for arm, s in arms.items():
    groups = {}
    for t in s['rows']:
        groups.setdefault((t['dataset'], t['path']), []).append(t)
    for (dataset, path), ts in groups.items():
        lines.append(f"| {arm} | {dataset} | {path} | "
                     f"{' '.join(str(t['baseline_hits']) for t in ts)} | "
                     f"{' '.join(str(t['candidate_hits']) for t in ts)} | "
                     f"{' '.join(str(t['baseline_unreachable']) for t in ts)} | "
                     f"{' '.join(str(t['tree_edges_added']) for t in ts)} | "
                     f"{' '.join(t['edge_difference'] for t in ts)} |")
lines.append('')

# --- Append cost ---------------------------------------------------------------------------------
# raw/append-laptop: shared-workstation diagnostic (can reject, cannot qualify).
# raw/append-host: the dedicated-host run of the README's host protocol, when it exists.
report['append_probe'] = {}
for probe_dir in sorted(p for p in raw.glob('append-*') if p.is_dir()):
    forks = sorted(p for p in probe_dir.glob('append-fork*') if p.is_dir())
    # Two forks; the host protocol adds a third when ranges overlap and medians differ by >5%.
    assert len(forks) == (2 if probe_dir.name == 'append-laptop' else len(forks)) and len(forks) >= 2, probe_dir
    probe = []
    for fork in forks:
        assert (fork / 'COMPLETE').is_file(), f'{fork} incomplete'
        obs = list(csv.DictReader((fork / 'observations.tsv').open(), delimiter='\t'))
        assert len(obs) == 2 * 3 * 4 * 6, len(obs)
        for o in obs:
            if o['arm'] != 'A':
                assert int(o['unreachable']) == 0
        groups = {}
        for o in obs:
            if o['phase'] == 'measurement':
                groups.setdefault((int(o['size']), int(o['append']), o['arm']), []).append(int(o['nanos']))
        assert all(len(v) == 6 for v in groups.values())
        probe.append((fork.name, groups))
    cells_out = []
    lines.append(f'{probe_dir.name}:')
    lines.append('')
    lines.append('| base size | append | fork | A median ms | B warm median ms | C cold median ms '
                 '| B/A | C/A |')
    lines.append('|---|---|---|---|---|---|---|---|')
    for size in (8192, 65536):
        for append in (1, 32, 1024):
            ratios = []
            for name, g in probe:
                a = statistics.median(g[size, append, 'A'])
                b = statistics.median(g[size, append, 'B'])
                c = statistics.median(g[size, append, 'C'])
                ratios.append({'fork': name, 'A_ms': a / 1e6, 'B_ms': b / 1e6, 'C_ms': c / 1e6,
                               'B_over_A': b / a, 'C_over_A': c / a,
                               'A_range_ms': [min(g[size, append, 'A']) / 1e6, max(g[size, append, 'A']) / 1e6],
                               'B_range_ms': [min(g[size, append, 'B']) / 1e6, max(g[size, append, 'B']) / 1e6],
                               'C_range_ms': [min(g[size, append, 'C']) / 1e6, max(g[size, append, 'C']) / 1e6]})
                lines.append(f"| {size} | {append} | {name} | {a/1e6:.3f} | {b/1e6:.3f} | {c/1e6:.3f} | "
                             f"{b/a:.2f} | {c/a:.2f} |")
            cells_out.append({'size': size, 'append': append, 'forks': ratios,
                              'reject': all(r['B_over_A'] >= 2 for r in ratios)})
    laptop = probe_dir.name == 'append-laptop'
    if laptop:
        decision = ('reject' if any(c['reject'] for c in cells_out)
                    else 'not rejected locally; dedicated-host qualification still required')
    else:
        # README host protocol: per cell, median B/A <= 1.10 in every fork, or A and B ranges overlap.
        for c in cells_out:
            c['qualifies'] = all(r['B_over_A'] <= 1.10 or
                                 max(r['A_range_ms'][0], r['B_range_ms'][0]) <= min(r['A_range_ms'][1], r['B_range_ms'][1])
                                 for r in c['forks'])
        decision = 'qualifies' if all(c['qualifies'] for c in cells_out) else 'does not qualify'
    report['append_probe'][probe_dir.name] = {
        'classification': 'shared-workstation diagnostic; can reject, cannot qualify' if laptop
                          else 'dedicated host',
        'rejection_rule': 'reject if warm B median >= 2x A median in the same cell in both forks',
        'decision': decision, 'cells': cells_out,
    }
    lines.append('')
    lines.append(f'{probe_dir.name} decision: {decision}.')
    lines.append('')

# --- Merge cost (diagnostic) -------------------------------------------------------------------
merge_dir = raw / 'merge-laptop'
if merge_dir.is_dir():
    forks = sorted(p for p in merge_dir.glob('merge-fork*') if p.is_dir())
    assert len(forks) == 2, 'expected two merge forks'
    lines.append('merge-laptop (diagnostic only):')
    lines.append('')
    lines.append('| deleted | fork | A median ms | B median ms | B/A | A unreachable | B unreachable |')
    lines.append('|---|---|---|---|---|---|---|')
    merge = []
    for fork in forks:
        assert (fork / 'COMPLETE').is_file(), f'{fork} incomplete'
        obs = list(csv.DictReader((fork / 'observations.tsv').open(), delimiter='\t'))
        assert len(obs) == 3 * 4 * 4, len(obs)
        for pct in (10, 30, 50):
            m = [o for o in obs if int(o['deletedPercent']) == pct and o['phase'] == 'measurement']
            a = [int(o['nanos']) for o in m if o['arm'] == 'A']
            b = [int(o['nanos']) for o in m if o['arm'] == 'B']
            ua = sorted({int(o['unreachable']) for o in obs if int(o['deletedPercent']) == pct and o['arm'] == 'A'})
            ub = sorted({int(o['unreachable']) for o in obs if int(o['deletedPercent']) == pct and o['arm'] == 'B'})
            assert len(a) == len(b) == 6 and ub == [0], (pct, ub)
            ma, mb = statistics.median(a), statistics.median(b)
            merge.append({'deleted_percent': pct, 'fork': fork.name, 'A_ms': ma / 1e6, 'B_ms': mb / 1e6,
                          'B_over_A': mb / ma, 'A_unreachable': ua, 'B_unreachable': ub})
            lines.append(f"| {pct}% | {fork.name} | {ma/1e6:.1f} | {mb/1e6:.1f} | {mb/ma:.3f} | "
                         f"{' '.join(map(str, ua))} | {' '.join(map(str, ub))} |")
    report['merge_probe'] = {'classification': 'shared-workstation diagnostic; no rule', 'cells': merge}
    lines.append('')

report['sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(raw.rglob('*')) if p.is_file()}
(root / f'summary-{version}.json').write_text(json.dumps(report, indent=2) + '\n')
print('\n'.join(lines))
print(f"Retrieval decision: {report['retrieval_decision']}")
