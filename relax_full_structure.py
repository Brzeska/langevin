#!/usr/bin/env python3
import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import secrets
import time
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import openmm
from openmm import unit
from openmm.app import ForceField, NoCutoff, PDBFile, element
import openmm.app as app

PROTEIN_FIELDS = ('amber14/protein.ff14SB.xml', 'amber99sbildn.xml')
GB_MODELS = ('gbn2', 'gbn', 'obc2', 'obc1', 'hct')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_outputs(files):
    # Mode 'x' refuses to overwrite an existing file.
    for path, text in files.items():
        with open(path, 'x', encoding='utf-8') as handle:
            handle.write(text)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kappa_nm(ionic_strength, temperature, dielectric):
    # Debye-Huckel inverse length for monovalent electrolyte, ionic strength in M.
    # SI constants; the GB model remains an approximation to ionic screening.
    return float(np.sqrt(2 * 6.02214076e23 * (1.602176634e-19)**2 *
                         1000 * ionic_strength / (8.8541878128e-12 * dielectric *
                                                   1.380649e-23 * temperature)) * 1e-9)


def forcefield_sources(names):
    base = Path(app.__file__).parent / 'data'
    result = {}
    def visit(path):
        path = path.resolve()
        if str(path) in result:
            return
        result[str(path)] = sha(path)
        for include in ET.parse(path).getroot().findall('Include'):
            target = path.parent / include.attrib['file']
            visit(target if target.exists() else base / include.attrib['file'])
    for name in names:
        visit(base / name)
    return result


def build_system(topology, protein_field, implicit_model, solute, solvent, kappa):
    forcefield = ForceField(protein_field, f'implicit/{implicit_model}.xml')
    system = forcefield.createSystem(topology, nonbondedMethod=NoCutoff,
                                    constraints=None, rigidWater=False, removeCMMotion=False,
                                    soluteDielectric=solute, solventDielectric=solvent,
                                    implicitSolventKappa=kappa / unit.nanometer)
    require(system.getNumConstraints() == 0, 'Unexpected bond constraints')
    atoms = list(topology.atoms())
    require(system.getNumParticles() == len(atoms), 'Unexpected extra particles')
    movable = np.ones(len(atoms), dtype=bool)
    require(all(system.getParticleMass(i).value_in_unit(unit.dalton) > 0
                for i in range(len(atoms))), 'All atoms must be mobile')
    nbf = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)]
    require(len(nbf) == 1, 'Expected one nonbonded force')
    per_chain = {}
    for a in atoms:
        q = nbf[0].getParticleParameters(a.index)[0].value_in_unit(unit.elementary_charge)
        per_chain[a.residue.chain.id] = per_chain.get(a.residue.chain.id, 0) + q
    gb = [f for f in system.getForces() if isinstance(f, (openmm.CustomGBForce, openmm.GBSAOBCForce))]
    require(len(gb) == 1, 'Implicit-solvent force not found')
    return system, movable, per_chain


def create_compute_context(system, threads, make_integrator):
    """Try GPU-only backends; successful Context creation verifies availability.

    OpenCL is not auto-selected because it can expose CPU devices as well.
    Each attempt gets a fresh integrator, including after initialization failure.
    """
    available = {openmm.Platform.getPlatform(i).getName()
                 for i in range(openmm.Platform.getNumPlatforms())}
    failures = {}
    for name in ('CUDA', 'HIP', 'Metal'):
        if name not in available:
            continue
        backend = openmm.Platform.getPlatformByName(name)
        properties = {'Precision': 'mixed'} if 'Precision' in backend.getPropertyNames() else {}
        integrator = make_integrator()
        try:
            context = openmm.Context(system, integrator, backend, properties)
        except Exception as exc:
            failures[name] = str(exc)
            print(f'{name} GPU initialization failed: {exc}', flush=True)
            continue
        actual = {key: backend.getPropertyValue(context, key)
                  for key in backend.getPropertyNames()}
        print(f'Using {name} GPU acceleration.', flush=True)
        return context, integrator, name, actual, failures
    warnings.warn(
        'No usable CUDA, HIP, or Metal GPU backend found. Falling back to CPU; '
        'this will generally be significantly slower than a supported discrete GPU.',
        RuntimeWarning, stacklevel=2)
    backend = openmm.Platform.getPlatformByName('CPU')
    properties = {'Threads': str(threads), 'DeterministicForces': 'true'}
    integrator = make_integrator()
    context = openmm.Context(system, integrator, backend, properties)
    actual = {key: backend.getPropertyValue(context, key)
              for key in backend.getPropertyNames()}
    print(f'Using CPU with {threads} threads.', flush=True)
    return context, integrator, 'CPU', actual, failures


def main():
    folder = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', type=Path, default=folder/'ad_tau_5O3L_full_filament_hydrogen_relaxation.pdb')
    p.add_argument('--output', type=Path, default=folder/'ad_tau_5O3L_full_filament_full_relaxation.pdb')
    p.add_argument('--protein-forcefield', choices=PROTEIN_FIELDS, default='amber14/protein.ff14SB.xml',
                   help='Protein force field (default: Amber ff14SB)')
    p.add_argument('--implicit-model', choices=GB_MODELS, default='gbn2',
                   help='Implicit solvent model (default: GBn2)')
    p.add_argument('--salt-molar', type=float, default=0.15, help='Ionic strength in mol/L')
    p.add_argument('--temperature-k', type=float, default=310.0,
                   help='Langevin thermostat temperature; also used for Debye screening')
    p.add_argument('--solvent-dielectric', type=float, default=74.15,
                   help='Water at 310 K (Malmberg-Maryott fit)')
    p.add_argument('--solute-dielectric', type=float, default=1.0)
    p.add_argument('--steps', type=int, default=4000, help='Number of Langevin steps')
    p.add_argument('--timestep-fs', type=float, default=1.0,
                   help='Integration timestep in fs (bonds to hydrogen are not constrained)')
    p.add_argument('--friction-per-ps', type=float, default=100.0,
                   help='Langevin collision frequency gamma in 1/ps (~100/ps: Stokes estimate for water at 310 K)')
    p.add_argument('--save-every', type=int, default=5,
                   help='Steps between energy/temperature records (and saved frames with --save-frames)')
    p.add_argument('--save-frames', action='store_true',
                   help='Also write every recorded frame to <output>_frames.pdb (off by default; large files)')
    p.add_argument('--seed', type=int, default=None,
                   help='Seed for initial velocities and Langevin noise (default: random; recorded in JSON)')
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    positive = [args.temperature_k, args.solvent_dielectric, args.solute_dielectric, args.steps,
                args.timestep_fs, args.friction_per_ps, args.save_every, args.threads]
    require(all(np.isfinite(x) and x > 0 for x in positive) and
            np.isfinite(args.salt_molar) and args.salt_molar >= 0, 'Invalid numeric setting')
    seed = args.seed if args.seed is not None else secrets.randbelow(2**31 - 2) + 1
    require(0 < seed < 2**31, 'Seed must be between 1 and 2^31 - 1')
    source, output = args.input.resolve(), args.output.resolve()
    require(output.suffix.lower() == '.pdb', 'Output must have a .pdb extension')
    report_path, frames_path = output.with_suffix('.json'), output.with_name(output.stem+'_frames.pdb')
    targets = (output, report_path, frames_path) if args.save_frames else (output, report_path)
    for path in targets:
        require(path != source and not path.exists(), f'Refusing to overwrite {path}')
    input_hash = sha(source)
    pdb = PDBFile(str(source))
    topology = pdb.topology
    initial_nm = np.array(pdb.positions.value_in_unit(unit.nanometer))
    require(np.isfinite(initial_nm).all(), 'Nonfinite input coordinates')
    kappa = kappa_nm(args.salt_molar, args.temperature_k, args.solvent_dielectric)
    system, movable, partial_charges = build_system(topology, args.protein_forcefield,
                                                   args.implicit_model, args.solute_dielectric,
                                                   args.solvent_dielectric, kappa)
    temperature = args.temperature_k * unit.kelvin
    def make_integrator():
        integrator = openmm.LangevinMiddleIntegrator(temperature, args.friction_per_ps / unit.picosecond,
                                                     args.timestep_fs * unit.femtosecond)
        integrator.setRandomNumberSeed(seed)
        return integrator
    context, integrator, platform_name, properties, gpu_failures = create_compute_context(
        system, args.threads, make_integrator)
    context.setPositions(initial_nm * unit.nanometer)
    context.setVelocitiesToTemperature(temperature, seed)
    # No constraints and no center-of-mass motion removal: 3N degrees of freedom.
    dof = 3 * system.getNumParticles()
    kb = 0.008314462618  # kJ/mol/K
    kj = unit.kilojoule_per_mole
    snapshots, trace = [initial_nm.copy()], []
    def record(step, state):
        pe = state.getPotentialEnergy().value_in_unit(kj)
        ke = state.getKineticEnergy().value_in_unit(kj)
        require(np.isfinite(pe) and np.isfinite(ke), f'Nonfinite energy at step {step}')
        trace.append(dict(step=step, time_ps=step*args.timestep_fs/1000, potential_energy_kj_mol=pe,
                          kinetic_energy_kj_mol=ke, temperature_k=2*ke/(dof*kb)))
    record(0, context.getState(energy=True))
    start_energy = trace[0]['potential_energy_kj_mol']
    print(f'Langevin dynamics on all {int(movable.sum())} atoms; no positional restraints.', flush=True)
    print(f'{args.protein_forcefield} + {args.implicit_model}; screening kappa={kappa:.4f} /nm.', flush=True)
    print(f'T={args.temperature_k} K, gamma={args.friction_per_ps} /ps, dt={args.timestep_fs} fs, '
          f'{args.steps} steps, seed={seed}.', flush=True)
    start = last_print = time.monotonic()
    done = 0
    while done < args.steps:
        n = min(args.save_every, args.steps - done)
        integrator.step(n)
        done += n
        state = context.getState(positions=True, energy=True)
        xyz = np.array(state.getPositions().value_in_unit(unit.nanometer))
        require(np.isfinite(xyz).all(), f'Nonfinite positions at step {done}')
        record(done, state)
        if args.save_frames:
            snapshots.append(xyz)
        if time.monotonic() - last_print >= 15:
            row = trace[-1]
            print(f'Step {done}/{args.steps}: potential {row["potential_energy_kj_mol"]:.6g} kJ/mol, '
                  f'T {row["temperature_k"]:.1f} K', flush=True)
            last_print = time.monotonic()
    elapsed = time.monotonic() - start
    final_nm = xyz
    final_energy = trace[-1]['potential_energy_kj_mol']
    heavy = np.array([a.element != element.hydrogen for a in topology.atoms()])
    heavy_shift = float(np.linalg.norm(final_nm[heavy]-initial_nm[heavy], axis=1).max()*10)
    # Kabsch alignment removes rigid translation/rotation from heavy-atom RMSD.
    x = initial_nm[heavy] - initial_nm[heavy].mean(axis=0)
    y = final_nm[heavy] - final_nm[heavy].mean(axis=0)
    u, _, vt = np.linalg.svd(y.T @ x)
    correction = np.eye(3)
    correction[2,2] = np.linalg.det(u @ vt)
    aligned_rmsd = float(np.sqrt(np.mean(np.sum((y @ (u @ correction @ vt)-x)**2, axis=1)))*10)
    simulated_ps = args.steps*args.timestep_fs/1000
    buffer = io.StringIO()
    for line in [f'FULL-ATOM IMPLICIT SOLVENT LANGEVIN DYNAMICS: {simulated_ps:g} PS AT {args.temperature_k:g} K',
                 'ALL ATOMS MOBILE; PROTONATION AND BOND CONNECTIVITY UNCHANGED',
                 'FINAL FRAME OF ONE SHORT TRAJECTORY; NOT THERMODYNAMIC VALIDATION; SEE JSON']:
        buffer.write(f'REMARK 900 {line}\n')
    PDBFile.writeFile(topology, final_nm*unit.nanometer, buffer, keepIds=True)
    contents = buffer.getvalue()
    reread = PDBFile(io.StringIO(contents))
    def atomkeys(t):
        return [(a.residue.chain.id,a.residue.id,a.residue.name,a.name) for a in t.atoms()]
    require(atomkeys(topology) == atomkeys(reread.topology), 'PDB changed atom identities')
    written_nm = np.array(reread.positions.value_in_unit(unit.nanometer))
    require(np.allclose(written_nm, final_nm, rtol=0, atol=.0000501), 'Unexpected PDB rounding')
    frames_text = None
    if args.save_frames:
        frames = io.StringIO()
        PDBFile.writeHeader(topology, frames)
        for number, frame in enumerate(snapshots, 1):
            PDBFile.writeModel(topology, frame*unit.nanometer, frames, modelIndex=number, keepIds=True)
        PDBFile.writeFooter(topology, frames)
        frames_text = frames.getvalue()
    report = dict(input=str(source), input_sha256=input_hash,
                  output=str(output), output_sha256=hashlib.sha256(contents.encode()).hexdigest(),
                  script_sha256=sha(__file__),
                  forcefield_files=forcefield_sources([args.protein_forcefield, f'implicit/{args.implicit_model}.xml']),
                  openmm=openmm.__version__, numpy=np.__version__, python=platform.python_version(),
                  settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  integrator='LangevinMiddleIntegrator', random_seed=seed, simulated_time_ps=simulated_ps,
                  degrees_of_freedom=dof,
                  platform=platform_name, platform_properties=properties,
                  gpu_initialization_failures=gpu_failures, elapsed_seconds=elapsed,
                  implicit_solvent_kappa_per_nm=kappa, constraints=0, heavy_atoms_fixed=int((~movable).sum()),
                  mobile_atoms=int(movable.sum()), heavy_atom_max_shift_angstrom=heavy_shift,
                  aligned_heavy_atom_rmsd_angstrom=aligned_rmsd,
                  initial_potential_energy_kj_mol=float(start_energy), final_potential_energy_kj_mol=final_energy,
                  forcefield_charge_per_chain=partial_charges,
                  trace=trace, trajectory=str(frames_path) if args.save_frames else None,
                  frames=len(snapshots) if args.save_frames else 0,
                  trajectory_sha256=hashlib.sha256(frames_text.encode()).hexdigest() if args.save_frames else None,
                  note='Frames are Langevin dynamics snapshots; one short run supports no assembly stability inference.')
    require(sha(source)==input_hash, 'Input changed during run')
    outputs = {output:contents, report_path:json.dumps(report,indent=2)+'\n'}
    if args.save_frames:
        outputs[frames_path] = frames_text
    write_outputs(outputs)
    print(f'Saved final frame: {output}\nReport: {report_path}')
    if args.save_frames:
        print(f'Trajectory frames: {frames_path}')
    print(f'Simulated {simulated_ps:g} ps in {elapsed:.1f} s; final T {trace[-1]["temperature_k"]:.1f} K; '
          f'aligned heavy-atom RMSD {aligned_rmsd:.3f} A; max heavy-atom shift {heavy_shift:.3f} A.')


if __name__ == '__main__':
    main()
