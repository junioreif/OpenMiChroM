from OpenMiChroM.Optimization import CustomMiChroMTraining #optimization michrom parameters module


from pathlib import Path
import numpy as np
import h5py
import sys


iteraction = sys.argv[1]
inputFolder = sys.argv[2]
seq = sys.argv[3]
probability_path = Path(sys.argv[4])
replicas = sys.argv[5:]

# Use the target saved by the notebook, not raw Hi-C counts. Do not normalize
# again: the fitting target must match the notebook's comparison plots.
if probability_path.suffix.lower() != ".npy":
    raise ValueError("Use the notebook's iteration_0/contact_probability.npy target, not raw dense counts.")
target = np.load(probability_path, allow_pickle=False)
if (target.ndim != 2 or target.shape[0] != target.shape[1] or not target.size
        or target.dtype.kind not in "fiu" or not np.isfinite(target).all()
        or (target < 0).any() or (target > 1).any()
        or not np.allclose(target, target.T, rtol=1e-7, atol=1e-10)):
    raise ValueError("The probability target must be a finite symmetric square matrix in [0, 1].")

opt2 = CustomMiChroMTraining(ChromSeq=seq, TypesTable=str(Path(inputFolder) / f"lambda_{iteraction}"),
                            mu=3.22, rc = 1.78)
if target.shape != (opt2.size, opt2.size):
    raise ValueError("The probability target and sequence must have the same bead count; use FULL_CHROMOSOME=True for the bundled full sequence.")

for replica in replicas:
    # runSim.py names each accumulator with its replica number, not iteration.
    replica_id = Path(replica).name.rsplit("_", 1)[-1]
    with h5py.File(Path(replica) / f"Pold_type_{replica_id}.h5", 'r') as hf:
        opt2.Pold_type += hf['Pold_type'][:]

    with h5py.File(Path(replica) / f"PiPj_type_{replica_id}.h5", 'r') as hf:
        opt2.PiPj_type += hf['PiPj_type'][:]

    with h5py.File(Path(replica) / f"Nframes_{replica_id}.h5", 'r') as hf:
        opt2.Nframes +=hf['Nframes'][()]

    with h5py.File(Path(replica) / f"Pold_{replica_id}.h5", 'r') as hf:
        opt2.Pold += hf['Pold'][:]
    
lambdas = opt2.get_lambdas_types(exp_map=probability_path, damp=1e-6, require_full_rank=True)
print(lambdas)  

#prob of A/B in sim and exp
phi_sim = opt2.calc_phi_sim_types().ravel()
phi_exp = opt2.calc_phi_exp_types().ravel()
np.savetxt('phi_sim_' + str(iteraction), phi_sim)
np.savetxt('phi_exp', phi_exp)

#HiC_simulate
dense_sim = opt2.get_HiC_sim()
np.savetxt('hic_sim_' + str(iteraction)+'.dense', dense_sim)
# The API returns the updated coefficients, not another gradient to subtract.
lambdas.to_csv(inputFolder + "/lambda_" + str(int(iteraction)+1), index=False)
