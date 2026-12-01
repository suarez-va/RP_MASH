"""
regrow: grow an existing shard run to a LARGER shard_size (more trajectories per shard) and resume it.

Trajectory idx lives in shard idx // shard_size, so simply raising shard_size (and n_traj) in the
config does NOT resume: shard s of the new layout owns other indices than the old one did.
check_resume() therefore refuses such a run. regrow relabels the rows already in every shard so each
keeps its position inside its shard:

    old index  s*old + j   ->   s*new + j          (j = 0 .. old-1)

and rewrites the shard header (idx_start, idx_stop, shard_size, shard_size/n_traj in config_json) to
the new layout. Afterwards the ordinary resume sees s*new .. s*new+old-1 committed and runs only
s*new+old .. s*new+new-1. Only /traj_index and root attrs are touched -- no trajectory data row.

Requirements (refused otherwise):
  - base_seed is None: indices are then pure labels. With an integer base_seed the seed is a
    function of the index, so relabelling would break reproducibility and let new trajectories
    replay the seeds of old ones.
  - new shard_size >= old, and the new n_traj gives the SAME number of shards (same filenames),
    e.g. n_traj 100000 / shard_size 100 -> n_traj 500000 / shard_size 500.
  - every committed index lies in its shard's old range, without duplicates.
  - no job is writing the shards (stop the array first).

Safety: dry run by default (prints the plan, writes nothing). --apply first saves every touched
shard's original traj_index and header to <shard_dir>/regrow_backup.json (never overwriting an entry
already there), then edits the shards. Rerunning --apply is a no-op on shards already done and
finishes any shard an interrupted run left half-way. --undo restores the originals from the backup.

CLI (run with the config ALREADY edited to the new n_traj / shard_size):
    python -m workflow.regrow --config config.py --old-shard-size 100            # dry run
    python -m workflow.regrow --config config.py --old-shard-size 100 --apply
    python -m workflow.regrow --config config.py --old-shard-size 100 --undo     # revert
"""

import os
import re
import json
import glob
import argparse

import numpy as np
import h5py

from .runner import load_config, load_system
from . import shards as S

BACKUP = 'regrow_backup.json'
_HEADER = ('shard_size', 'idx_start', 'idx_stop', 'n_shards', 'config_json')


def _point_shard_dirs(cfg, run_dir, system):
    """{point name: shard dir} exactly as run_shards lays them out."""
    out = {}
    for name, _ in S.scan_points(cfg, system):
        root = run_dir if name is None else os.path.join(run_dir, name)
        out[name] = S.shard_dir(cfg, root)
    return out


def _load_backup(d):
    p = os.path.join(d, BACKUP)
    if not os.path.isfile(p):
        return {}
    with open(p) as f:
        return json.load(f)


def _save_backup(d, backup):
    p = os.path.join(d, BACKUP)
    tmp = p + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(backup, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _attr(v):
    """h5py attr -> JSON-able python value."""
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.generic):
        return v.item()
    return v


def _shard_files(d, n_shards, width):
    """{shard id: path} of the shard files in d; refuses foreign/out-of-layout names."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, 'shard_*.hdf'))):
        m = re.fullmatch(r'shard_(\d+)\.hdf', os.path.basename(p))
        if not m or len(m.group(1)) != width or int(m.group(1)) >= n_shards:
            raise ValueError(f'{p}: not a shard of the {n_shards}-shard layout '
                             f'(shard_{0:0{width}d}..shard_{n_shards - 1:0{width}d}); refusing')
        out[int(m.group(1))] = p
    return out


def regrow(config_path, old_size, apply=False, undo=False):
    cfg = load_config(config_path)
    run_dir = os.path.dirname(os.path.abspath(config_path))
    system = load_system(os.path.join(run_dir, cfg.get('system_file', 'system.py')))
    if not cfg.get('shard_size'):
        raise ValueError('config has no shard_size: not a shard run')
    old, new = int(old_size), int(cfg['shard_size'])
    new_n = int(cfg['n_traj'])
    n_shards, width = S.shard_layout(new_n, new)

    if cfg.get('base_seed') is not None:
        raise ValueError(f'base_seed={cfg["base_seed"]!r}: trajectory seeds depend on the index, so '
                         'relabelling is not allowed (only base_seed=None runs can be regrown)')
    if not undo and new < old:
        raise ValueError(f'new shard_size {new} < old {old}: regrow only grows shards')

    dirs = _point_shard_dirs(cfg, run_dir, system)
    mode = 'UNDO' if undo else ('APPLY' if apply else 'DRY RUN')
    print(f'[regrow] {mode}: shard_size {old} -> {new}, n_traj -> {new_n}, {n_shards} shards, '
          f'{len(dirs)} shard dir(s)', flush=True)

    totals = dict(relabel=0, done=0, empty=0, rows=0)
    for name, d in dirs.items():
        tag = os.path.relpath(d, run_dir)
        if not os.path.isdir(d):
            print(f'[regrow] {tag}: missing, nothing to do', flush=True)
            continue
        files = _shard_files(d, n_shards, width)
        backup = _load_backup(d)
        if undo:
            _undo_dir(tag, files, backup, apply=True)
            continue

        # ------------------------------------------------ plan (read-only)
        plan = []                       # (s, path, kind, old_ti, new_ti)
        for s, p in files.items():
            nstart, nstop = s * new, min((s + 1) * new, new_n)
            with h5py.File(p, 'r') as f:
                if 'traj_index' not in f:
                    continue            # first write never finished: header is set on first append
                ti = f['traj_index'][:].astype(np.int64)
                cur = int(f.attrs.get('shard_size', -1))
                if int(f.attrs.get('n_shards', n_shards)) != n_shards:
                    raise ValueError(f'{p}: written for n_shards={int(f.attrs["n_shards"])}, the new '
                                     f'config gives {n_shards}; choose n_traj so the shard count '
                                     f'stays the same (n_traj_new = n_traj_old * {new}/{old})')
                if 'config_json' in f.attrs:
                    oc = json.loads(_attr(f.attrs['config_json']))
                    if oc.get('base_seed') is not None:
                        raise ValueError(f'{p}: was run with base_seed={oc["base_seed"]!r}; refusing')
            if np.unique(ti).size != ti.size:
                raise ValueError(f'{p}: duplicate traj_index entries; refusing (run check_shards.py)')

            if cur == new and str(s) not in backup and new != old:
                raise ValueError(f'{p}: already has shard_size={new} but no backup entry -- '
                                 'written by a new-layout run? refusing to guess')
            if cur == new:
                if ti.size and (ti.min() < nstart or ti.max() >= nstop):
                    raise ValueError(f'{p}: shard_size={new} but indices outside {nstart}..{nstop - 1}')
                plan.append((s, p, 'done', None, None))
                continue
            if cur != old:
                raise ValueError(f'{p}: shard_size attr is {cur}, expected the old {old} '
                                 f'(or the new {new} if already regrown)')

            ostart = s * old
            if str(s) in backup:        # an interrupted --apply: the originals are in the backup
                old_ti = np.asarray(backup[str(s)]['traj_index'], dtype=np.int64)
                new_ti = old_ti - ostart + nstart
                if not (np.array_equal(ti, old_ti) or np.array_equal(ti, new_ti)):
                    raise ValueError(f'{p}: traj_index matches neither its backup nor the relabelled '
                                     'backup (did a job append meanwhile?); refusing')
            else:
                old_ti = ti
                if ti.size and (ti.min() < ostart or ti.max() >= ostart + old):
                    raise ValueError(f'{p}: indices {ti.min()}..{ti.max()} outside the old range '
                                     f'{ostart}..{ostart + old - 1}; refusing')
                new_ti = old_ti - ostart + nstart
            if new_ti.size and new_ti.max() >= nstop:
                raise ValueError(f'{p}: {ti.size} rows do not fit the new range {nstart}..{nstop - 1}')
            plan.append((s, p, 'relabel', old_ti, new_ti))

        n_rel = sum(k == 'relabel' for _, _, k, _, _ in plan)
        n_done = sum(k == 'done' for _, _, k, _, _ in plan)
        rows = sum(o.size for _, _, k, o, _ in plan if k == 'relabel')
        totals['relabel'] += n_rel
        totals['done'] += n_done
        totals['rows'] += rows
        print(f'[regrow] {tag}: {len(files)} shard files, {n_rel} to relabel ({rows} committed rows), '
              f'{n_done} already regrown', flush=True)
        for s, p, k, o, nt in plan[:3]:
            if k == 'relabel' and o.size:
                print(f'[regrow]     {os.path.basename(p)}: {o.size} rows, '
                      f'{o.min()}..{o.max()} -> {nt.min()}..{nt.max()}', flush=True)
        if os.path.isdir(d + '_partials') or os.path.isdir(os.path.join(os.path.dirname(d),
                                                                         'shards_partials')):
            print(f'[regrow]     note: an analysis cache (*_partials) exists; it keys on file mtime '
                  'and is recomputed automatically', flush=True)
        if not apply or not n_rel:
            continue

        # ------------------------------------------------ backup first, then edit
        for s, p, k, o, _ in plan:
            if k != 'relabel' or str(s) in backup:
                continue
            with h5py.File(p, 'r') as f:
                backup[str(s)] = {'file': os.path.basename(p), 'traj_index': o.tolist(),
                                  'attrs': {a: _attr(f.attrs[a]) for a in _HEADER if a in f.attrs}}
        _save_backup(d, backup)

        for s, p, k, _, nt in plan:
            if k != 'relabel':
                continue
            nstart, nstop = s * new, min((s + 1) * new, new_n)
            with h5py.File(p, 'a') as f:
                if nt.size:
                    f['traj_index'][:] = nt
                f.attrs['idx_start'] = nstart
                f.attrs['idx_stop'] = nstop
                if 'config_json' in f.attrs:
                    c = json.loads(_attr(f.attrs['config_json']))
                    c['shard_size'], c['n_traj'] = new, new_n
                    f.attrs['config_json'] = json.dumps(c, default=str)
                f.flush()
                f.attrs['shard_size'] = new          # last: marks this shard as regrown
        print(f'[regrow] {tag}: relabelled {n_rel} shards (backup: {os.path.join(tag, BACKUP)})',
              flush=True)

    if not undo:
        print(f'[regrow] total: {totals["relabel"]} shards to relabel / relabelled, '
              f'{totals["rows"]} committed rows kept, {totals["done"]} already regrown'
              + ('' if apply else '   (dry run: nothing written; add --apply)'), flush=True)


def _undo_dir(tag, files, backup, apply):
    if not backup:
        print(f'[regrow] {tag}: no {BACKUP}, nothing to undo', flush=True)
        return
    todo = []                       # validate every shard first: refuse before touching any
    for key, b in backup.items():
        s = int(key)
        p = files.get(s)
        if p is None:
            raise ValueError(f'{tag}: backup lists shard {s} ({b["file"]}) but the file is gone')
        old_ti = np.asarray(b['traj_index'], dtype=np.int64)
        with h5py.File(p, 'r') as f:
            n_rows = f['traj_index'].shape[0]
        if n_rows != old_ti.size:
            raise ValueError(f'{p}: has {n_rows} rows, backup {old_ti.size} -- trajectories were '
                             'added after regrow; cannot undo')
        todo.append((p, old_ti, b))
    n = 0
    for p, old_ti, b in todo:
        with h5py.File(p, 'a') as f:
            if old_ti.size:
                f['traj_index'][:] = old_ti
            for a, v in b['attrs'].items():
                if a != 'shard_size':
                    f.attrs[a] = v
            f.flush()
            if 'shard_size' in b['attrs']:
                f.attrs['shard_size'] = b['attrs']['shard_size']
        n += 1
    os.replace(os.path.join(os.path.dirname(p), BACKUP),
               os.path.join(os.path.dirname(p), BACKUP + '.undone'))
    print(f'[regrow] {tag}: restored {n} shards from {BACKUP} (renamed to {BACKUP}.undone)', flush=True)


def _main():
    ap = argparse.ArgumentParser(description='Relabel a shard run for a larger shard_size, so the '
                                             'grown run resumes instead of being refused.')
    ap.add_argument('--config', required=True, help='config already set to the NEW n_traj/shard_size')
    ap.add_argument('--old-shard-size', type=int, required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--apply', action='store_true', help='write (default: dry run)')
    g.add_argument('--undo', action='store_true', help='restore the shards from regrow_backup.json')
    a = ap.parse_args()
    regrow(a.config, a.old_shard_size, apply=a.apply, undo=a.undo)


if __name__ == '__main__':
    _main()
