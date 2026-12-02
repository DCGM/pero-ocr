"""What every stage's scoring uses alike: writing the score table and the report's tables. Only general things:
anything about what a stage scores belongs to its own module."""
import csv


def write_tsv(path, rows):
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows([{k: 'NA' if v is None else v for k, v in r.items()} for r in rows])


def table(rows, row_key, value, lists):
    """A unit per row, a test list per column; NA where the unit does not hold the list's pages. Lists no unit
    scores are left out."""
    names = sorted({r[row_key] for r in rows})
    cols = [n for n in lists if any(r['list'] == n and r[value] is not None for r in rows)]
    cell = {(r[row_key], r['list']): r[value] for r in rows}
    out = ['| ' + ' | '.join([row_key] + cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for n in names:
        out.append('| ' + ' | '.join([n] + ['NA' if cell.get((n, c), '') is None else f"{cell.get((n, c), '')}"
                                            for c in cols]) + ' |')
    return out
