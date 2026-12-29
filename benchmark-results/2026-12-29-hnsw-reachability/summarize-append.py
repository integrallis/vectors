import csv
import hashlib
import json
import statistics
from pathlib import Path

root = Path(__file__).parent / 'append-results'
groups, hashes = {}, {}
for fork in (1, 2):
    directory = root / f'append-probe-fork{fork}'
    assert (directory / 'COMPLETE').is_file()
    path = directory / 'observations.tsv'
    rows = list(csv.DictReader(path.open(), delimiter='\t'))
    assert len(rows) == 96
    for row in rows:
        if row['arm'] == 'B':
            assert int(row['unreachable']) == 0
        if row['phase'] != 'measurement':
            continue
        key = (int(row['size']), int(row['append']), fork, row['arm'])
        groups.setdefault(key, []).append(int(row['nanos']))
    for file in sorted(directory.iterdir()):
        hashes[str(file.relative_to(root))] = hashlib.sha256(file.read_bytes()).hexdigest()

cells = []
for size in (8192, 65536):
    for appended in (1, 32, 1024):
        observations = []
        for fork in (1, 2):
            a = groups[size, appended, fork, 'A']
            b = groups[size, appended, fork, 'B']
            assert len(a) == len(b) == 6
            baseline = statistics.median(a)
            candidate = statistics.median(b)
            observations.append({'fork': fork, 'baseline_median_ns': baseline,
                                 'candidate_median_ns': candidate,
                                 'ratio': candidate / baseline,
                                 'baseline_range_ns': [min(a), max(a)],
                                 'candidate_range_ns': [min(b), max(b)]})
        cells.append({'size': size, 'append': appended, 'forks': observations,
                      'reject': all(item['ratio'] >= 2 for item in observations)})

report = {'classification': 'shared-host rejection diagnostic; not shipping qualification',
          'decision': 'reject candidate' if any(c['reject'] for c in cells) else 'isolated qualification still required',
          'rule': 'candidate median >= 2x baseline in the same cell in both fresh JVMs',
          'cells': cells, 'sha256': hashes}
(root / 'append-probe-summary.json').write_text(json.dumps(report, indent=2) + '\n')
print(report['decision'])
for cell in cells:
    print(f"N={cell['size']} append={cell['append']}: " + ', '.join(
        f"fork {f['fork']} A={f['baseline_median_ns']/1e6:.3f}ms B={f['candidate_median_ns']/1e6:.3f}ms ratio={f['ratio']:.2f}"
        for f in cell['forks']) + f"; reject={cell['reject']}")
