#!/usr/bin/env python
"""UCISD-guided AFQMC with the pt2CCSD estimator (sfX2C-1e / cc-pVDZ-DK), UHF reference only.

Nothing is recomputed: for every system the UHF determinant and the UCCSD amplitudes are
read from disk and handed to trot's mixed guide / trial driver (trot.afqmc.AfqmcMixed):

    <scfdir>/<stem>/<stem>.uhf.chk       UHF orbitals   (default scfdir: ./results_newton)
    <ccdir>/<stem>/<stem>.uhf.ccsd.h5    UCCSD t1, t2   (default ccdir:  ./ccsd, run_ccsd.py)

    guide   'ucisd'          the walkers propagate under the CISD made of the CC amplitudes
    trial   'upt2ccsd_bar'   the energy is measured with the pt2CCSD estimator
                             ('upt2ccsd' is the same estimator without the exp(T1) rotation)

The hamiltonian is the unrestricted one (alpha and beta each in their own UHF orbitals),
with the X2C core hamiltonian of the mean field and the frozen core of the CCSD.  Before
the run the loaded data are checked: the orbitals of the h5 file must be those of the
chkfile, the energy of the determinant must be the stored SCF energy, and the amplitudes
must have the shape of the active space (--check-ecorr also recomputes the CCSD
correlation energy from the amplitudes).

Output, per system, in <outdir>/<stem>/   (default outdir: ./afqmc):
    <stem>.uhf.afqmc.json   energies (AFQMC/pt2CCSD and the guide), errors, settings
    <stem>.uhf.afqmc.h5     block energies / weights of the guide (equilibration + sampling) and the
                            sampling blocks of the estimator (*.h5 is not tracked by git)
The trot output (flags, equilibration, sampling, error analysis) goes to stdout.

  python run_afqmc.py                 # all systems (finished ones are skipped)
  python run_afqmc.py a.xyz b.xyz     # only these (stems or xyz files)
  python run_afqmc.py --summary       # write <outdir>/summary.tsv and print the problems

The settings of the calculation are the block right below; each one can also be given on the
command line (python run_afqmc.py -h), which is only meant for tests.
trot must be importable (PYTHONPATH); it uses a GPU when one is visible, else the CPU.
"""
# ----------------------------------------------------------------------------------------
# settings
# ----------------------------------------------------------------------------------------
GUIDE = 'ucisd'             # propagates the walkers: 'ucisd' or 'uhf'
TRIAL = 'upt2ccsd_bar'      # energy estimator: 'upt2ccsd_bar' or 'upt2ccsd'
N_WALKERS = 300
N_BLOCKS = 1000             # sampling blocks
TAU_EQL = 30.0              # equilibration, in imaginary time ...
N_EQL_BLOCKS = None         # ... or as a number of blocks (then TAU_EQL is not used)
DT = 0.005                  # time step
N_PROP_STEPS = 50           # time steps per block
SEED = 7
CHOL_CUT = 1e-5             # cholesky threshold of the hamiltonian
MIXED_PRECISION = True      # trot's single precision contractions with double precision sums
N_CHUNKS = None             # walker chunks (None: sized by trot)
NCHOL_CHUNK = None          # cholesky vectors per step of the estimator (None: sized by trot)
CHECK_ECORR = False         # recompute the CCSD correlation energy from the stored amplitudes
MEMORY = 40000              # MB for pyscf
SCF_DIR = 'results_newton'  # <stem>/<stem>.uhf.chk       } folders next to
CC_DIR = 'ccsd'             # <stem>/<stem>.uhf.ccsd.h5   } this script
OUT_DIR = 'afqmc'           # output                      }
# ----------------------------------------------------------------------------------------
import argparse
import glob
import json
import os
import sys
import time
import traceback

import h5py
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..'))
from pyscf import cc, lib
from scf_lowest import parse_xyz, build_mol, load_json
from run_ccsd import load_scf, BASIS, E_CHECK

METHOD = 'uhf'      # unrestricted SCF only
MO_CHECK = 1e-8     # allowed difference between the orbitals of the chkfile and of the h5 file


def load_uccsd(mol, chk, h5f, check_ecorr=False):
    """UCCSD object holding the stored amplitudes, on the UHF determinant of the chkfile.
    Returns (mycc, info); raises ValueError if the two files do not belong together."""
    mf, kind, e_scf = load_scf(mol, METHOD, chk)
    if abs(mf.e_tot - e_scf) > E_CHECK:
        raise ValueError('recomputed SCF energy %.10f differs from the chkfile %.10f' % (mf.e_tot, e_scf))
    with h5py.File(h5f, 'r') as f:
        cc_type = f.attrs.get('cc_type')
        cc_type = cc_type.decode() if isinstance(cc_type, bytes) else cc_type
        if cc_type != 'UCCSD':
            raise ValueError('%s holds %s amplitudes, not UCCSD on a UHF determinant' % (h5f, cc_type))
        t1 = tuple(f[k][()] for k in ('t1a', 't1b'))
        t2 = tuple(f[k][()] for k in ('t2aa', 't2ab', 't2bb'))
        mo, frozen = f['mo_coeff'][()], f['frozen'][()]
        e_hf, e_corr, conv = float(f['e_hf'][()]), float(f['e_corr'][()]), bool(f['converged'][()])
    nfrz = len(frozen)
    if not np.array_equal(frozen, np.arange(nfrz)):
        raise ValueError('frozen orbitals %s are not the lowest ones' % frozen)
    d_mo = float(abs(np.asarray(mf.mo_coeff) - mo).max()) if mo.shape == np.shape(mf.mo_coeff) else np.inf
    if d_mo > MO_CHECK:
        raise ValueError('orbitals of the ccsd h5 file differ from the chkfile (max %.1e)' % d_mo)
    if abs(e_hf - mf.e_tot) > E_CHECK:
        raise ValueError('E_HF of the ccsd h5 file %.10f differs from the SCF energy %.10f' % (e_hf, mf.e_tot))
    nmo = mo.shape[-1]
    (na, nb), (va, vb) = [n - nfrz for n in mol.nelec], [nmo - n for n in mol.nelec]
    want = {'t1a': (na, va), 't1b': (nb, vb), 't2aa': (na, na, va, va), 't2ab': (na, nb, va, vb),
            't2bb': (nb, nb, vb, vb)}
    have = dict(zip(want, [x.shape for x in t1 + t2]))
    if have != want:
        raise ValueError('amplitude shapes %s do not match the active space %s' % (have, want))

    mycc = cc.UCCSD(mf, frozen=nfrz if nfrz else None)
    mycc.t1, mycc.t2 = t1, t2
    mycc.e_hf, mycc.e_corr, mycc.converged = mf.e_tot, e_corr, conv
    info = dict(e_hf=float(mf.e_tot), e_corr_ccsd=e_corr, e_ccsd=float(mf.e_tot) + e_corr, ccsd_converged=conv,
                n_frozen=nfrz, nao=int(mol.nao), nmo=int(nmo), nocc_active=[int(na), int(nb)],
                s2_ref=float(mf.spin_square()[0]), max_mo_diff=d_mo)
    if check_ecorr:
        e2 = float(mycc.energy(t1, t2, mycc.ao2mo()))
        info['e_corr_recomputed'] = e2
        if abs(e2 - e_corr) > 1e-6:
            raise ValueError('CCSD correlation energy of the stored amplitudes %.10f differs from the '
                             'stored one %.10f' % (e2, e_corr))
    return mycc, info


def run_one(mol, chk, h5f, out_h5, a):
    print('\n' + '=' * 78 + '\n  AFQMC/%s, %s guide   %s   charge=%d  2S=%d  basis=%s  sfX2C-1e\n'
          % (a.trial, a.guide, os.path.basename(h5f), mol.charge, mol.spin, BASIS) + '=' * 78, flush=True)
    mycc, rec = load_uccsd(mol, chk, h5f, a.check_ecorr)
    rec.update(method=METHOD, guide=a.guide, trial=a.trial, note=[], e_afqmc=None, e_afqmc_err=None)
    print('E_HF = %.10f   E_CCSD = %.10f (E_corr = %.10f, converged = %s)   frozen = %d   max|dC| = %.1e'
          % (rec['e_hf'], rec['e_ccsd'], rec['e_corr_ccsd'], rec['ccsd_converged'], rec['n_frozen'],
             rec['max_mo_diff']) + ('   E_corr from amplitudes = %.10f' % rec['e_corr_recomputed']
                                    if a.check_ecorr else ''), flush=True)
    if not rec['ccsd_converged']:
        rec['note'].append('CCSD amplitudes are NOT CONVERGED')

    from trot.afqmc import AfqmcMixed          # must come before jax: it sets up jax (GPU, memory) on import
    import jax
    eql = dict(n_eql_blocks=a.n_eql_blocks) if a.n_eql_blocks is not None else dict(tau_eql=a.tau_eql)
    af = AfqmcMixed(mycc, guide=a.guide, trial=a.trial, n_walkers=a.n_walkers, n_blocks=a.n_blocks,
                    dt=a.dt, n_prop_steps=a.n_prop_steps, seed=a.seed, chol_cut=a.chol_cut,
                    mixed_precision=a.mixed_precision == 'on', n_chunks=a.n_chunks,
                    nchol_chunk=a.nchol_chunk, **eql)
    e, err = af.kernel()
    res, p, ham = af.qmc_result, af.params, af.staged.ham
    keep = np.asarray(res.trial_block_keep_mask, dtype=bool)
    rec.update(e_afqmc=float(e), e_afqmc_err=float(err), e_guide=float(af.guide_e_tot),
               e_guide_err=float(af.guide_e_err), e_corr_afqmc=float(e) - rec['e_hf'],
               d_ccsd_mEh=(float(e) - rec['e_ccsd']) * 1e3,
               n_walkers=int(p.n_walkers), n_blocks=int(p.n_blocks), n_eql_blocks=int(p.n_eql_blocks),
               dt=float(p.dt), n_prop_steps=int(p.n_prop_steps), n_chunks=int(p.n_chunks), seed=int(p.seed),
               chol_cut=a.chol_cut, mixed_precision=a.mixed_precision == 'on', nchol=int(ham.nchol),
               norb_active=[int(n) for n in ham.norb], nelec_active=[int(n) for n in ham.nelec],
               n_blocks_rejected=int((~keep).sum()), device=str(jax.devices()[0]), block_data=out_h5)
    if not (np.isfinite(e) and np.isfinite(err)):
        rec['note'].append('ERROR: AFQMC energy is not finite')
        rec['e_afqmc'] = rec['e_afqmc_err'] = None

    tmp = out_h5 + '.tmp'
    with h5py.File(tmp, 'w') as f:
        f['guide_block_energies'] = np.asarray(res.guide_block_energies)
        f['guide_block_weights'] = np.asarray(res.guide_block_weights)
        f['trial_block_weights'] = np.asarray(res.trial_block_weights)
        f['trial_block_proxy_energies'] = np.asarray(res.trial_block_proxy_energies)
        f['trial_block_keep_mask'] = keep
        for k, v in res.trial_block_components.items():
            f['trial_block_components/' + k] = np.asarray(v)
        f.attrs.update(guide=a.guide, trial=a.trial, basis=BASIS, x2c='sfX2C-1e', h0=float(ham.h0),
                       trial_component_names=json.dumps(list(res.trial_component_names)),
                       scf_chkfile=os.path.abspath(chk), ccsd_h5=os.path.abspath(h5f))
    os.replace(tmp, out_h5)
    print('RESULT AFQMC/%s (%s guide)  E = %.8f +/- %.8f   guide E = %.8f +/- %.8f   E - E_CCSD = %+.3f mEh'
          % (a.trial, a.guide, e, err, af.guide_e_tot, af.guide_e_err, rec['d_ccsd_mEh']), flush=True)
    return rec


def summarize(outdir, expected):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(outdir, '*', '*.%s.afqmc.json' % METHOD)))]
    cols = ['name', 'charge', 'mult', 'method', 'guide', 'trial', 'nao', 'n_frozen', 'e_hf', 'e_ccsd',
            'e_afqmc', 'e_afqmc_err', 'e_guide', 'e_guide_err', 'd_ccsd_mEh', 's2_ref', 'n_walkers',
            'n_blocks', 'n_eql_blocks', 'dt', 'seed', 'nchol', 'n_blocks_rejected', 'device', 'time_s', 'note']

    def fmt(v):
        if isinstance(v, float): return '%.10f' % v
        if isinstance(v, list): return ';'.join(map(str, v))
        return '' if v is None else str(v)
    with open(os.path.join(outdir, 'summary.tsv'), 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for r in recs:
            f.write('\t'.join(fmt(r.get(c)) for c in cols) + '\n')
    have = {r['name']: r for r in recs}
    prob = ['%s  MISSING' % s for s in expected if s not in have]
    prob += ['%s  %s' % (r['name'], '; '.join(r['note'])) for r in recs if r.get('note')]
    done = [r for r in recs if r.get('e_afqmc') is not None]
    print('%d records (%d expected), %d finished -> %s' % (len(recs), len(expected), len(done),
                                                           os.path.join(outdir, 'summary.tsv')))
    if done:
        errs = np.array([r['e_afqmc_err'] for r in done]) * 1e3
        print('   statistical error (mEh): median %.3f, max %.3f (%s)' % (
            np.median(errs), errs.max(), done[int(errs.argmax())]['name'][:30]))
    for p in prob:
        print('  ', p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('systems', nargs='*', help='stems or xyz files (default: all under --xyzdir)')
    ap.add_argument('--xyzdir', default=os.path.join(here, '..', 'xyzfiles'))
    ap.add_argument('--scfdir', default=os.path.join(here, SCF_DIR),
                    help='folder with <stem>/<stem>.uhf.chk (default: %(default)s)')
    ap.add_argument('--ccdir', default=os.path.join(here, CC_DIR),
                    help='folder with <stem>/<stem>.uhf.ccsd.h5 (default: %(default)s)')
    ap.add_argument('--outdir', default=os.path.join(here, OUT_DIR))
    # the defaults are the settings at the top of this file
    ap.add_argument('--guide', default=GUIDE, choices=['ucisd', 'uhf'])
    ap.add_argument('--trial', default=TRIAL, choices=['upt2ccsd_bar', 'upt2ccsd'])
    ap.add_argument('--n-walkers', type=int, default=N_WALKERS)
    ap.add_argument('--n-blocks', type=int, default=N_BLOCKS)
    ap.add_argument('--tau-eql', type=float, default=TAU_EQL)
    ap.add_argument('--n-eql-blocks', type=int, default=N_EQL_BLOCKS)
    ap.add_argument('--dt', type=float, default=DT)
    ap.add_argument('--n-prop-steps', type=int, default=N_PROP_STEPS)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--chol-cut', type=float, default=CHOL_CUT)
    ap.add_argument('--mixed-precision', choices=['on', 'off'], default='on' if MIXED_PRECISION else 'off')
    ap.add_argument('--n-chunks', type=int, default=N_CHUNKS)
    ap.add_argument('--nchol-chunk', type=int, default=NCHOL_CHUNK)
    ap.add_argument('--check-ecorr', action='store_true', default=CHECK_ECORR)
    ap.add_argument('--memory', type=int, default=MEMORY)
    ap.add_argument('--force', action='store_true', help='rerun even if the json exists')
    ap.add_argument('--summary', action='store_true', help='only write summary.tsv and print the problems')
    a = ap.parse_args()

    only = {os.path.splitext(os.path.basename(s))[0] for s in a.systems}
    uniq = {}       # identical files appear in several subfolders
    for f in sorted(glob.glob(os.path.join(a.xyzdir, '*', '*.xyz'))):
        stem = os.path.splitext(os.path.basename(f))[0]
        if not only or stem in only:
            uniq.setdefault(stem, []).append(os.path.abspath(f))
    if a.summary:
        summarize(a.outdir, sorted(uniq))
        return
    os.makedirs(a.outdir, exist_ok=True)
    print('threads:', lib.num_threads(), ' systems:', len(uniq), ' guide:', a.guide, ' trial:', a.trial, flush=True)

    for stem, paths in uniq.items():
        sysdir = os.path.join(a.outdir, stem)
        jf = os.path.join(sysdir, '%s.%s.afqmc.json' % (stem, METHOD))
        if not a.force and (load_json(jf) or {}).get('e_afqmc') is not None:
            print('skip (done):', stem, flush=True)
            continue
        chk = os.path.join(a.scfdir, stem, '%s.%s.chk' % (stem, METHOD))
        h5f = os.path.join(a.ccdir, stem, '%s.%s.ccsd.h5' % (stem, METHOD))
        missing = [f for f in (chk, h5f) if not os.path.exists(f)]
        if missing:
            print('skip (no %s): %s' % (', '.join(missing), stem), flush=True)
            continue
        os.makedirs(sysdir, exist_ok=True)
        t0 = time.time()
        logf = os.path.join(sysdir, '%s.afqmc.pyscf.log' % stem)
        try:
            mol = build_mol(paths[0], BASIS, logf, a.memory)
            rec = run_one(mol, chk, h5f, os.path.join(sysdir, '%s.%s.afqmc.h5' % (stem, METHOD)), a)
            mol.stdout.close()
        except Exception as ex:
            traceback.print_exc()
            rec = {'method': METHOD, 'guide': a.guide, 'trial': a.trial, 'e_afqmc': None, 'e_afqmc_err': None,
                   'note': ['ERROR: %r' % ex]}
        charge, mult, _ = parse_xyz(paths[0])
        rec.update(name=stem, xyz=paths, charge=charge, mult=mult, basis=BASIS, x2c=True, scf_chkfile=chk,
                   ccsd_h5=h5f, time_s=round(time.time() - t0, 1))
        with open(jf, 'w') as f:
            json.dump(rec, f, indent=1)
        f_ = lambda v, p='%.8f': 'None' if v is None else p % v
        print('%-40s %s/%s  E=%-17s +/- %-10s guide E=%-17s E-E_CCSD=%-8s mEh %6.0fs %s' % (
            stem[:40], a.guide, a.trial, f_(rec.get('e_afqmc')), f_(rec.get('e_afqmc_err'), '%.6f'),
            f_(rec.get('e_guide')), f_(rec.get('d_ccsd_mEh'), '%+.3f'), rec['time_s'],
            '; '.join(rec['note'])), flush=True)


if __name__ == '__main__':
    main()
