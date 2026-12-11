# Copyright (c) 2020-2025 The Center for Theoretical Biological Physics (CTBP) - Rice University
# This file is from the Open-MiChroM project, released under the MIT License.

R"""  
The :class:`~.Optimization` classes perform the energy function parameters training of the chromosomes based on experimental Hi-C data.
"""

# with OpenMM 7.7.0, the import calls have changed. So, try both, if needed
try:
    try:
        # >=7.7.0
        from openmm.app import *
    except:
        # earlier
        print('Unable to load OpenMM as \'openmm\'. Will try the older way \'simtk.openmm\'')
        from simtk.openmm.app import *
except:
    print('Failed to load OpenMM. Check your configuration.')

import numpy as np
from scipy.spatial import distance
import scipy as sc
import itertools
from scipy.stats import pearsonr
from sklearn.preprocessing import normalize
import os
import pandas as pd
import warnings
import tempfile
from ._parameter_tables import read_parameter_table


def _finite_hic_matrix(matrix):
    matrix = np.nan_to_num(np.asarray(matrix, dtype=float), nan=0, posinf=0, neginf=0)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("The Hi-C matrix must be nonempty and square.")
    return matrix


def _normalize_matrix(matrix):
    """Normalize each row of the upper triangle to its maximum, then mirror."""
    matrix = _finite_hic_matrix(matrix)
    np.fill_diagonal(matrix, 0.0)
    max_values = np.amax(np.triu(matrix), axis=1)
    max_values[max_values == 0] = 1
    normalized_matrix = np.triu(matrix) / max_values[:, np.newaxis]
    matrix = normalized_matrix + np.triu(normalized_matrix, k=1).T
    np.fill_diagonal(matrix, 1.0)
    return matrix


def _contact_probabilities(matrix):
    """Scale each upper-triangle row by its first neighbor, then mirror once."""
    upper = np.triu(_finite_hic_matrix(matrix), k=1)
    scale = np.diag(upper, k=1).copy()
    upper[:-1] = np.divide(upper[:-1], scale[:, None], out=np.zeros_like(upper[:-1]), where=scale[:, None] > 0)
    np.clip(upper, 0, 1, out=upper)
    result = upper + upper.T
    np.fill_diagonal(result, 1)
    return result


def _balance_contact_matrix(matrix, tol=1e-5, max_iter=100):
    """Iteratively balance nonempty rows and columns, preserving empty bins."""
    a = np.array(matrix, dtype=float, copy=True)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Balancing requires a finite, nonnegative, square Hi-C matrix.")
    for _ in range(max_iter):
        rows = np.sqrt(a.sum(axis=1))
        rows[rows == 0] = 1
        a /= rows[:, None]
        cols = np.sqrt(a.sum(axis=0))
        cols[cols == 0] = 1
        a /= cols
        if np.all(np.abs(rows - 1) < tol) and np.all(np.abs(cols - 1) < tol):
            break
    return a


def _summation_roundoff(sample_count):
    """Gamma_(N+1) bound including products, N-term sums and normalization."""
    if (isinstance(sample_count, (bool, np.bool_))
            or not isinstance(sample_count, (int, np.integer)) or sample_count < 1):
        raise ValueError("The sample count must be a positive integer.")
    error = (sample_count + 1) * np.finfo(float).eps
    if error >= 1:
        raise ValueError("The sample count is too large for a floating-point error bound.")
    return error / (1 - error)


def _raw_covariance_roundoff(gamma):
    # One second moment and two mean factors give 3*gamma + gamma**2;
    # the product and subtraction add at most three more rounding terms.
    return 3 * gamma + gamma**2 + 3 * np.finfo(float).eps * (1 + gamma) ** 2


class _OnlineCovariance:
    """Population covariance from centered, symmetric Welford updates.

    Raw moment arrays remain available for the existing replica-file API.
    When those arrays were loaded or modified externally, use their explicit
    sample count and the conservative raw-moment error bound instead.
    """

    def __init__(self):
        self.count = 0
        self.mean = None
        self.scatter = None

    def add(self, value, previous_count):
        value = np.asarray(value, dtype=float)
        if not np.isfinite(value).all():
            raise ValueError("Training observables must be finite.")
        if previous_count == 0:
            self.count = 1
            self.mean = value.copy()
            self.scatter = np.zeros((value.size, value.size))
        elif self.count == previous_count:
            self.count += 1
            delta = value - self.mean
            self.mean += delta / self.count
            self.scatter += np.outer(delta, delta) * (previous_count / self.count)
        else:
            # Appending to imported sums cannot recover their lost precision.
            self.count = -1

    def statistics(self, count, mean, second_moment):
        gamma = _summation_roundoff(count)
        if self.count == 0:
            return mean, None  # Legacy/precomputed replica sums.
        if self.count == count:
            covariance = self.scatter / count
            expected = covariance + np.outer(self.mean, self.mean)
            # Compare at the precision available in the raw sums. This also
            # detects externally changed public arrays without ignoring them.
            rtol = _raw_covariance_roundoff(gamma)
            if (np.allclose(mean, self.mean, rtol=rtol, atol=0)
                    and np.allclose(second_moment, expected, rtol=rtol, atol=0)):
                return self.mean.copy(), covariance
        warnings.warn("Training sums or frame count were modified outside sampling; "
                      "using the conservative raw-moment covariance error bound.",
                      RuntimeWarning, stacklevel=3)
        return mean, None


def _covariance_pseudoinverse(second_moment, mean, require_full_rank=False, *,
                              sample_count=1, covariance=None):
    """Invert resolved population covariance modes, without fitting roundoff.

    Internally sampled data supplies centered covariance. Imported raw moments
    need a subtraction-error bound. Gamma_(N+1) = (N+1)*eps/(1-(N+1)*eps)
    allows for the N-term sums, products and normalization. The two mean
    factors, second moment and final subtraction give
    ``3*gamma + gamma**2 + 3*eps*(1+gamma)**2`` times the moment scale, with
    a dimension factor for the eigensolve. Information lost in saved raw sums
    cannot be recovered. Neither numerical rank nor this bound establishes
    statistical convergence.
    """
    gamma = _summation_roundoff(sample_count)
    mean = np.asarray(mean, dtype=float)
    second_moment = np.asarray(second_moment, dtype=float)
    if (mean.ndim != 1 or not mean.size or second_moment.shape != (mean.size, mean.size)
            or not np.isfinite(mean).all() or not np.isfinite(second_moment).all()):
        raise ValueError("Covariance requires finite mean and second moments with matching, nonempty dimensions.")
    mean_outer = np.outer(mean, mean)
    if not np.isfinite(mean_outer).all():
        raise ValueError("Covariance mean products must be finite.")
    scale = max(sc.linalg.norm(second_moment, 2), sc.linalg.norm(mean_outer, 2))
    tolerance = mean.size * _raw_covariance_roundoff(gamma) * scale
    if np.max(np.abs(second_moment - second_moment.T)) > tolerance:
        raise ValueError("Covariance second moments must be symmetric.")
    if covariance is None:
        covariance = (second_moment + second_moment.T) * 0.5 - mean_outer
    else:
        covariance = np.asarray(covariance, dtype=float)
        if covariance.shape != second_moment.shape or not np.isfinite(covariance).all():
            raise ValueError("Centered covariance must be finite and match the moment dimensions.")
        scale = sc.linalg.norm(covariance, 2)
        tolerance = mean.size * (gamma + np.finfo(float).eps) * scale
        if np.max(np.abs(covariance - covariance.T)) > tolerance:
            raise ValueError("Centered covariance must be symmetric.")
        covariance = (covariance + covariance.T) * 0.5
    eigenvalues, eigenvectors = sc.linalg.eigh(covariance)
    if eigenvalues[0] < -tolerance:
        raise ValueError("Covariance is not positive semidefinite beyond numerical roundoff; "
                         "check that mean and second moments use the same samples and normalization.")
    resolved = eigenvalues > tolerance
    rank = int(np.count_nonzero(resolved))
    if require_full_rank and rank < mean.size:
        raise ValueError(f"Insufficient sampling: covariance rank {rank}/{mean.size} "
                         f"at numerical tolerance {tolerance:.3g}. Collect more independent, "
                         "informative frames or reduce the fitted parameter set before updating coefficients.")
    vectors = eigenvectors[:, resolved]
    return (vectors / eigenvalues[resolved]) @ vectors.T


class AdamTraining:
    R"""
    The :class:`~.AdamTraining` class performs the parameters training for each selected loci pair interaction. 
    
    Details about the methodology are decribed in "Zhang, Bin, and Peter G. Wolynes. "Topology, structures, and energy landscapes of human chromosomes." Proceedings of the National Academy of Sciences 112.19 (2015): 6062-6067."
    
    
    The :class:`~.AdamTraining` class receive a Hi-C matrix (text file) as input. The parameters :math:`\mu` (mu) and rc are part of the probability of crosslink function :math:`f(r_{i,j}) = \frac{1}{2}\left( 1 + tanh\left[\mu(r_c - r_{i,j}\right] \right)`, where :math:`r_{i,j}` is the spatial distance between loci (beads) *i* and *j*.
    
    Args:
        mu (float, required):
            Parameter in the probability of crosslink function. (Default value = 2.0).
        rc (float, required):
            Parameter in the probability of crosslink function. (Default value = 2.0).
        eta (float, required):
            Learning rate applied in each step (Default value = 0.01).
        beta1 (float, required):
            The hyper-parameter of Adam are initial decay rates used when estimating the first and second moments of the gradient. (Default value = 0.9).
        beta2 (float, required):
            The hyper-parameter of Adam are initial decay rates used when estimating the first and second moments of the gradient. (Default value = 0.999).
        it (int, required)
            The iteration step  
        method (str, required):
            'classic':  Adam
            'qh': quassi-hyperbolic momentum Adam  
        
    """
    
    # Remove biases and hold a data storage for velocity and momentum changes phi
    def __init__(self, mu=2.0, rc = 2.0, eta=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8, it=1, updateNeeded=False, update_storagePath='', method='classic'):
        self.m_dw, self.v_dw = None, None
        self.t = it
        

        # constants
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.eta = eta
        self.mu = mu
        self.rc = rc
        self.NFrames = 0
        self.method = method

      
        #HQ ADAM
        self.v_1 = 0.7
        self.v_2 = 1.0
        
        # to store the updating parameters
        if update_storagePath != '':
            self.adamStorage = os.path.join(os.getcwd(), update_storagePath)
        else:
            self.adamStorage = os.path.join(os.getcwd(), 'Adam')
        
        os.makedirs(self.adamStorage, exist_ok=True)
        self.updateNeeded = updateNeeded
        
        #this is done after to overwrite the already set values if updateNeeded was set to True
        self._getParams() 


        
    def _acquire_checkpoint_marker(self):
        """Exclude readers/writers; retain failed-publication markers for review."""
        marker = os.path.join(self.adamStorage, '.checkpoint-in-progress')
        try:
            with open(marker, 'x') as handle:
                handle.write('Adam checkpoint operation in progress.\n')
        except FileExistsError as exc:
            raise RuntimeError(
                f"Adam checkpoint is incomplete or in use: {marker}. "
                "Do not resume from these files until a complete checkpoint is "
                "verified/restored; use a new storage directory to start over."
            ) from exc
        return marker

    def _saveParams(self, iteration, moment, velocity):
        """Stage all legacy files and fail closed after a partial publication.

        Individual replacements are atomic, not the three-file checkpoint.
        A marker remains if publication is interrupted, so subsequent readers
        reject mixed generations. This is not a durable filesystem transaction.
        """
        if self.updateNeeded == False:
            return
        marker = self._acquire_checkpoint_marker()
        publication_started = False
        try:
            with tempfile.TemporaryDirectory(prefix='.adam-stage-', dir=self.adamStorage) as staged:
                for name, value in (('iteration.txt', iteration), ('moment.txt', moment),
                                    ('velocity.txt', velocity)):
                    with open(os.path.join(staged, name), 'w') as handle:
                        if name == 'iteration.txt':
                            handle.write(str(value))
                        else:
                            np.savetxt(handle, value)
                        handle.flush()
                        os.fsync(handle.fileno())
                publication_started = True
                for name in ('moment.txt', 'velocity.txt', 'iteration.txt'):
                    os.replace(os.path.join(staged, name), os.path.join(self.adamStorage, name))
            os.unlink(marker)
        except BaseException:
            # Before replacement begins, the old checkpoint is still intact.
            # Once publication starts, never guess which files reached disk.
            if not publication_started:
                os.unlink(marker)
            raise

    def _getParams(self):
        if self.updateNeeded == False:
            print('Adam Parameter Updating was not needed updateNeeded set to False')
            return

        marker = self._acquire_checkpoint_marker()
        try:
            iteration_file = f'{self.adamStorage}/iteration.txt'
            moment_file = f'{self.adamStorage}/moment.txt'
            velocity_file = f'{self.adamStorage}/velocity.txt'
            if not os.path.exists(iteration_file):
                if os.path.lexists(moment_file) or os.path.lexists(velocity_file):
                    raise ValueError('Incomplete Adam checkpoint: iteration.txt is missing.')
                print(f'Warning: {iteration_file} does not exist. Starting from iteration 1.')
                self.t = 1
                return
            try:
                with open(iteration_file, 'r') as handle:
                    iteration = int(handle.read().strip())
                if iteration < 1:
                    raise ValueError
            except ValueError as exc:
                raise ValueError('Invalid Adam checkpoint: iteration must be a positive integer.') from exc
            if iteration == 1 and not (os.path.exists(moment_file) or os.path.exists(velocity_file)):
                self.t = 1
                return
            try:
                moment = np.loadtxt(moment_file, ndmin=2)
                velocity = np.loadtxt(velocity_file, ndmin=2)
            except (OSError, ValueError) as exc:
                raise ValueError('Incomplete or invalid Adam checkpoint moment files.') from exc
            if (not moment.size or moment.shape != velocity.shape
                    or not np.isfinite(moment).all() or not np.isfinite(velocity).all()
                    or np.any(velocity < 0)):
                raise ValueError('Adam checkpoint moments must be finite with matching shapes '
                                 'and nonnegative second moments.')
            self.t, self.m_dw, self.v_dw = iteration, moment, velocity
        finally:
            os.unlink(marker)
            
        
    def _update(self, w, dw, *, mask=None):
        """Validate an Adam step before changing or persisting optimizer state."""
        w, dw = np.asarray(w, dtype=float), np.asarray(dw, dtype=float)
        if w.shape != dw.shape or not np.isfinite(w).all() or not np.isfinite(dw).all():
            raise ValueError("Adam weights and gradients must be finite and have matching shapes.")
        if (not np.isfinite([self.eta, self.beta1, self.beta2, self.epsilon]).all()
                or not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1 or self.epsilon <= 0
                or not isinstance(self.t, (int, np.integer)) or self.t < 1):
            raise ValueError("Adam requires finite hyperparameters, 0 <= beta < 1, "
                             "positive epsilon and a positive integer iteration.")
        moment = np.zeros_like(dw) if self.m_dw is None else np.asarray(self.m_dw)
        velocity = np.zeros_like(dw) if self.v_dw is None else np.asarray(self.v_dw)
        if (moment.shape != dw.shape or velocity.shape != dw.shape
                or not np.isfinite(moment).all() or not np.isfinite(velocity).all()
                or np.any(velocity < 0)):
            raise ValueError("Adam stored moments must be finite, match the gradient, "
                             "and have nonnegative second moments.")
        if mask is not None:
            # A zero gradient alone cannot freeze a pair with saved momentum.
            dw = np.where(mask, 0.0, dw)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            moment = self.beta1 * moment + (1 - self.beta1) * dw
            velocity = self.beta2 * velocity + (1 - self.beta2) * dw**2
            if mask is not None:
                # Mask the new arrays, leaving the previous generation intact on failure.
                moment[mask] = velocity[mask] = 0.0
            m_corr = moment / (1 - self.beta1**self.t)
            v_corr = velocity / (1 - self.beta2**self.t)
            if self.method == 'qh':
                updated = w - self.eta * ((1 - self.v_1) * dw + self.v_1 * m_corr) / (
                    np.sqrt((1 - self.v_2) * dw**2 + self.v_2 * v_corr) + self.epsilon)
            else:
                updated = w - self.eta * m_corr / (np.sqrt(v_corr) + self.epsilon)
        if not all(np.isfinite(value).all() for value in (moment, velocity, m_corr, v_corr, updated)):
            raise ValueError("Adam update and moments must remain finite; optimizer state was not changed.")
        self._saveParams(self.t + 1, moment, velocity)
        self.m_dw, self.v_dw = moment, velocity
        self.t += 1
        return updated

    def getPars(self, HiC, centerRemove=False, centrange=[0,0], cutoff='deprecate', norm=True, cutoff_low=0.0, cutoff_high=1.0, KR=False, neighbors=0):
        R"""
        Receives the experimental Hi-C map (Full dense matrix) in a text format and performs the data normalization from Hi-C frequency/counts/reads to probability.
        
        Args:
            HiC (file, required):
                Experimental Hi-C map (Full dense matrix) in a text format.
            centerRemove (bool, optional):
                Whether to set the contact probability of the centromeric region to zero. (Default value: :code:`False`).
            centrange (list, required if **centerRemove** = :code:`True`)):
                Range of the centromeric region, *i.e.*, :code:`centrange=[i,j]`, where *i* and *j*  are the initial and final beads in the centromere. (Default value = :code:`[0,0]`).
            cutoff (float, optional):
                Cutoff value for reducing the noise in the original data. Values lower than the **cutoff** are considered :math:`0.0`.
        """
        
        warnings.warn("getPars is deprecated, use getHiCexp instead", DeprecationWarning)
        # get the file extension
        _, file_extension = os.path.splitext(HiC)
        if file_extension == '.npy':
            # use np.load if the file is a .npy file
            allmap = np.load(HiC)
        else:
            allmap = np.loadtxt(HiC)

        if KR==True:
            allmap = self.knight_ruiz_balance(allmap)

        if norm:
            self.expHiC = _contact_probabilities(allmap)
        else:
            self.expHiC = allmap
        
        if (centerRemove):
            centrome = range(centrange[0],centrange[1])
            self.expHiC[centrome,:] = 0.0
            self.expHiC[:,centrome] = 0.0
        
        #remove noise by cutoff    
        if cutoff!='deprecate':
            print('Depreaction warning!\nUsing `cutoff` in getPars is deprecated! Use either `cutoff_low` or `cutoff_high`. \nSetting cutoff_low=cutoff! \n')
            assert type(cutoff)==float, 'Cut off must be a float'
            cutoff_low = cutoff

        if cutoff_low>0.0:
            self.expHiC[self.expHiC<cutoff_low] = 0.0
        
        if cutoff_high<1.0:
            self.expHiC[self.expHiC>cutoff_high] = 0.0

        # Remove the number of Neighbors to optimize.
        M=self.expHiC
        neighbor_mask = np.abs(np.subtract.outer(np.arange(len(M)), np.arange(len(M)))) <= neighbors
        M[neighbor_mask] = 0.0
        self.expHiC = M

        self.mask = self.expHiC == 0.0

        self.phi_exp = self.expHiC
        self.reset_Pi()
            
    def normalize_matrix(self, matrix):
        R"""
        Normalize the matrix for simulation optimization. Here the first neighbor should have the probability of contact P=1.0.
        """
        return _normalize_matrix(matrix)


    def knight_ruiz_balance(self, matrix, tol=1e-5, max_iter=100):
        """Balance a nonnegative contact matrix while preserving empty bins."""
        return _balance_contact_matrix(matrix, tol, max_iter)

    
    
    def getHiCexp(self, HiC, centerRemove=False, centrange=[0,0], norm=True, cutoff_low=0.0, cutoff_high=1.0, KR=False, neighbors=0):
        R"""
        Receives the experimental Hi-C map (Full dense matrix) in a text format and performs the data normalization from Hi-C frequency/counts/reads to probability.
        
        Args:
            HiC (file, required):
                Experimental Hi-C map (Full dense matrix) in a text format.
            centerRemove (bool, optional):
                Whether to set the contact probability of the centromeric region to zero. (Default value: :code:`False`).
            centrange (list, required if **centerRemove** = :code:`True`)):
                Range of the centromeric region, *i.e.*, :code:`centrange=[i,j]`, where *i* and *j*  are the initial and final beads in the centromere. (Default value = :code:`[0,0]`).
            cutoff (float, optional):
                Cutoff value for reducing the noise in the original data. Values lower than the **cutoff** are considered :math:`0.0`.
        """

        # get the file extension
        _, file_extension = os.path.splitext(HiC)
        if file_extension == '.npy':
            # use np.load if the file is a .npy file
            allmap = np.load(HiC)
        else:
            allmap = np.loadtxt(HiC)

        if KR==True:
            allmap = self.knight_ruiz_balance(allmap)

        if norm:
            self.expHiC = _contact_probabilities(allmap)
        else:
            self.expHiC = allmap
        
        if (centerRemove):
            centrome = range(centrange[0],centrange[1])
            self.expHiC[centrome,:] = 0.0
            self.expHiC[:,centrome] = 0.0
        
        #remove noise by cutoff 

        if cutoff_low>0.0:
            self.expHiC[self.expHiC<cutoff_low] = 0.0
        
        if cutoff_high<1.0:
            self.expHiC[self.expHiC>cutoff_high] = 0.0

        # Remove the number of Neighbors to optimize.
        M=self.expHiC
        neighbor_mask = np.abs(np.subtract.outer(np.arange(len(M)), np.arange(len(M)))) <= neighbors
        M[neighbor_mask] = 0.0
        self.expHiC = M

        self.mask = self.expHiC == 0.0

        self.phi_exp = self.expHiC
        self.reset_Pi()
    
    def reset_Pi(self):
        R"""
        Resets Pi matrix to zeros
        """
        if not hasattr(self, "phi_exp"):
            print("Cannot reset Pi; HiC map shape unknown. Load HiC map first!")
        else:              
            self.Pi = np.zeros(self.phi_exp.shape)
            self.NFrames = 0

    def probCalc(self, state):
        R"""
        Calculates the contact probability matrix for a given state.
        """

        state = np.asarray(state, dtype=float)
        if state.shape != (self.phi_exp.shape[0], 3) or not np.isfinite(state).all():
            raise ValueError("state must contain one finite 3D position per bead in the target map.")
        Pi = 0.5*(1.0 + np.tanh(self.mu*(self.rc - distance.cdist(state,state, 'euclidean'))))
        if not np.isfinite(Pi).all():
            raise ValueError("Contact probabilities must be finite.")
    
        self.Pi += Pi
        self.NFrames += 1

    def _getGrad(self):
        R"""
        Calcultes the gradient function.
        """
        return (-self.phi_sim + self.phi_exp)

    def getLamb(self, Lambdas, fixedPoints=None):
        R"""
        Calculates the Lagrange multipliers of each pair of interaction and returns the matrix containing the energy values for the optimization step.
        
        Args:
            Lambdas (file, required):
                The matrix containing the energies values used to make the simulation in that step. 
            fixedPoints (list, optional):
                Pairs of zero-based bead indices to freeze in both directions.
                They stay fixed until the target is reloaded. Supply them again
                after a restart; the checkpoint stores moments, not selections.
        
        Returns:
            :math:`(N,N)` :class:`numpy.ndarray`:
                Returns an updated matrix of interactions between each pair of bead.
        """
        if self.NFrames < 1:
            raise ValueError("Accumulate at least one frame before updating Adam coefficients.")
        _summation_roundoff(self.NFrames)
        if (self.Pi.shape != self.phi_exp.shape or not np.isfinite(self.Pi).all()
                or not np.isfinite(self.phi_exp).all()):
            raise ValueError("Experimental and accumulated contact maps must be finite and have matching shapes.")
        # Keep measured values for fixed pairs in the diagnostic map.
        phi_sim = np.where(self.phi_exp == 0.0, 0.0, self.Pi / self.NFrames)
        lambdas = read_parameter_table(Lambdas)
        if lambdas.shape != self.phi_exp.shape or not np.isfinite(lambdas.values).all():
            raise ValueError("Adam coefficient table must be finite and match the contact map.")
        mask = self.mask.copy()
        if fixedPoints is not None:
            for pair in fixedPoints:
                if (len(pair) != 2 or any(isinstance(i, (bool, np.bool_))
                                         or not isinstance(i, (int, np.integer))
                                         or not 0 <= i < len(mask) for i in pair)):
                    raise ValueError("Fixed points must be pairs of in-range bead indices.")
                i, j = pair
                mask[i, j] = mask[j, i] = True
        updated = self._update(lambdas.values, self.phi_exp - phi_sim, mask=mask)
        self.phi_sim, self.lambdas, self.mask = phi_sim, lambdas, mask
        denominator = np.sum(np.triu(self.phi_exp, k=3))
        self.error = (np.sum(np.abs(np.triu(phi_sim - self.phi_exp, k=3))) / denominator
                      if denominator else np.nan)
        return pd.DataFrame(updated, columns=list(lambdas.columns))

class FullTraining:
    R"""
    The :class:`~.FullTraining` class performs the parameters training for each selected loci pair interaction. 
    
    Details about the methodology are decribed in "Zhang, Bin, and Peter G. Wolynes. "Topology, structures, and energy landscapes of human chromosomes." Proceedings of the National Academy of Sciences 112.19 (2015): 6062-6067."
    
    
    The :class:`~.FullTraining` class receive a Hi-C matrix (text file) as input. The parameters :math:`\mu` (mu) and rc are part of the probability of crosslink function :math:`f(r_{i,j}) = \frac{1}{2}\left( 1 + tanh\left[\mu(r_c - r_{i,j}\right] \right)`, where :math:`r_{i,j}` is the spatial distance between loci (beads) *i* and *j*.
    
    Args:
        mu (float, required):
            Parameter in the probability of crosslink function. (Default value = 2.0).
        rc (float, required):
            Parameter in the probability of crosslink function, :math:`f(rc) = 0.5`. (Default value = 2.5).
        cutoff (float, optional):
            Cutoff value for reducing the noise in the original data. Values lower than the **cutoff** are considered :math:`0.0`.
        reduce (bool, optional):
            Whether to reduce the number of interactions to be considered in the inversion. If False, it will consider every possible interaction :math:`(N*(N-1)/2)`. If True, it is necessary to give values for the lower and higher cutoffs. (Default value: :code:`True`). 
        pair_h (int, required if **reduce** = :code:`True`):
            Loci selection to apply the high-resolution cutoff. If **pair_h** = 2, the interaction in the high-resolution index grid :math:`2 : 2 : N × 2:2:N`  are subject to a cutoff value **c_h**, where `N` is the total number of monomers interactions  (Default value = 2).
        c_h (float, required if **reduce** = :code:`True`)):
            The the high-resolution cutoff. (Default value = 0.1).
        pair_l (int, required if **reduce** = :code:`True`)):
            Loci selection to apply the high-resolution cutoff. If **pair_l** = 4, the interaction in the low-resolution index grid :math:`1:4:N×1:4:N`  are subject to a cutoff value **c_l**, where `N` is the total number of monomers interactions  (Default value = 4).
        c_l (float, required if **reduce** = :code:`True`)):
            The the low-resolution cutoff. (Default value = 0.02).
    """
    def __init__(self, expHiC, mu=2.0, rc=2.5, 
                 cutoff=0.0, reduce=True,
                 pair_h=2, c_h=0.1, pair_l=4, c_l=0.02
                ):
            
        self.mi = mu
        self.rc = rc
        self.cutoff = cutoff
        self._selection = (reduce, pair_h, c_h, pair_l, c_l)
        self.getHiCexp(expHiC, centerRemove=False, centrange=[0,0])

    knight_ruiz_balance = AdamTraining.knight_ruiz_balance

    def getHiCexp(self, HiC, centerRemove=False, centrange=(0, 0), norm=True,
                  cutoff_low=None, cutoff_high=1.0, KR=False, neighbors=0):
        """Load a target map, select fitted pairs and reset frame statistics.

        Accepts dense text or NumPy files. As with AdamTraining, ``norm=True``
        converts counts to contact probabilities; already normalized maps may
        be loaded with ``norm=False``. Reloading a target starts a new sample.
        """
        matrix = np.load(HiC) if os.path.splitext(HiC)[1] == '.npy' else np.loadtxt(HiC)
        matrix = _finite_hic_matrix(matrix)
        if KR:
            matrix = self.knight_ruiz_balance(matrix)
        self.expHiC = _contact_probabilities(matrix) if norm else matrix.copy()
        if centerRemove:
            self.expHiC[centrange[0]:centrange[1], :] = 0
            self.expHiC[:, centrange[0]:centrange[1]] = 0
        low = self.cutoff if cutoff_low is None else cutoff_low
        self.expHiC[self.expHiC < low] = 0
        if cutoff_high < 1:
            self.expHiC[self.expHiC > cutoff_high] = 0
        if not isinstance(neighbors, (int, np.integer)) or neighbors < 0:
            raise ValueError("neighbors must be a nonnegative integer.")
        separation = np.abs(np.subtract.outer(np.arange(len(matrix)), np.arange(len(matrix))))
        self.expHiC[separation <= neighbors] = 0
        self.hic_sparse = sc.sparse.csr_matrix(np.triu(self.expHiC, k=2))
        reduce, pair_h, c_h, pair_l, c_l = self._selection
        if reduce:
            self.appCutoff(pair_h, c_h, pair_l, c_l)
        self.ind = self.get_indices(self.hic_sparse)
        if not self.ind:
            raise ValueError("No contacts remain for FullTraining after pair selection.")
        self.size = len(self.ind)
        self.Pi = np.zeros(self.size)
        self.Prob_dist = np.zeros(self.hic_sparse.shape)
        self.PiPj = np.zeros((self.size,self.size))
        self.NFrames = 0
        self._covariance = _OnlineCovariance()

    def createInitialLambda(self, sequenceFile, outputPath=".", initialGuess=0.0, baseLine=-0.2):
        """Save ``lambda_0`` and return the symmetric initial interaction table."""
        lambdas = np.zeros(self.hic_sparse.shape) + baseLine
        for i in self.ind:
            lambdas[i] = initialGuess
        lambdas = np.triu(lambdas) + np.triu(lambdas, k=1).T
        self.saveLambdas(sequenceFile, lambdas, outputPath, "lambda_0")
        return lambdas
        
    def saveLambdas(self, sequenceFile, data, outputPath, name):
        seq = np.loadtxt(sequenceFile, dtype=str, ndmin=2)[:,1]
        if np.shape(data) != (len(seq), len(seq)):
            raise ValueError("Lambda table dimensions must match the chromosome sequence.")
        os.makedirs(outputPath, exist_ok=True)

        lamb = pd.DataFrame(data,columns=seq)
        lamb.to_csv(os.path.join(outputPath, name), index=False)
        print("{} file save in {}".format(name, outputPath))

    def appCutoff(self, pair_h, c_h, pair_l, c_l):
        R"""
        Applies the cutoff for low- and high-resolution values.
        """
        N = self.hic_sparse.shape[0]
        if any(not isinstance(step, (int, np.integer)) or step <= 0 for step in (pair_h, pair_l)):
            raise ValueError("pair_h and pair_l must be positive integers.")
        print('Non-zero interactions before the cutoff: ', self.hic_sparse.nnz)

        hic_full = self.hic_sparse.todense()
        hic_final = np.zeros(self.hic_sparse.shape)


        values = [n for n in range(0,N,pair_h)]
        index =  [x for x in itertools.combinations_with_replacement(values, r=2)]
        for i in index:
            if (hic_full[i] > c_h):
                hic_final[i] = hic_full[i]

        high_cut_number =   sc.sparse.csr_matrix(np.triu(hic_final, k=2)).nnz
        print('Non-zero interactions after high-resolution cutoff ({}): {}'.format( c_h, high_cut_number ))

        values = [n for n in range(1,N,pair_l)]
        index =  [x for x in itertools.combinations_with_replacement(values, r=2)]
        for i in index:
            if (hic_full[i] > c_l):
                hic_final[i] = hic_full[i]
        self.hic_sparse = sc.sparse.csr_matrix(np.triu(hic_final, k=2))
        print('Non-zero interactions after low-resolution cutoff ({}): {}'.format(c_l,  (self.hic_sparse.nnz-high_cut_number) ))
        print('Total Non-zero interactions: {}'.format(self.hic_sparse.nnz))

    
    def get_indices(self, hic):
        R"""
        Receives non-zero interaction indices, *i.e.*, the loci pair *i* and *j* which interaction will be optimized.
        """
        index = sc.sparse.find(hic)
        self.rows = index[0]
        self.cols = index[1]
        self.values = index[2]
        ind = []
        for i in range(len(index[0])):
            ind.append((self.rows[i], self.cols[i]))
        return(ind)
        
    def probCalc(self, state):
        R"""
        Calculates the contact probability matrix and the cross term of the Hessian.
        """
        state = np.asarray(state, dtype=float)
        if state.shape != (self.expHiC.shape[0], 3) or not np.isfinite(state).all():
            raise ValueError("state must contain one finite 3D position per bead in the target map.")
        Prob = 0.5*(1.0 + np.tanh(self.mi*(self.rc - distance.cdist(state,state, 'euclidean'))))
    
        Pi = []
        for i in self.ind:
            Pi.append(Prob[i[0], i[1]])
        Pi = np.array(Pi)
        self._covariance.add(Pi, self.NFrames)

        PiPj = np.outer(Pi,Pi)
        self.PiPj += PiPj                                       

     
        self.Prob_dist += Prob
        self.Pi += Pi
        self.NFrames += 1
        
    def getPearson(self):
        R"""
        Calculates the Pearson's Correlation between the experimental Hi-C used as a reference for the training and the *in silico* Hi-C obtained from the optimization step.
        """
        if not self.NFrames:
            raise ValueError("Accumulate at least one frame before computing the correlation.")
        r1 = sc.sparse.csr_matrix((self.Pi/self.NFrames,(self.rows,self.cols)), shape=self.expHiC.shape).toarray()
        r2 = self.hic_sparse.toarray()

        r1[np.isinf(r1)]= 0.0
        r1[np.isnan(r1)]= 0.0
        r1[r1 <= 0.001]= 0.0
        r2[np.isinf(r2)]= 0.0
        r2[np.isnan(r2)]= 0.0
        r2[r2<=0.001] = 0.0

        np.fill_diagonal(r1,0.0)
        np.fill_diagonal(r2,0.0)


        a1 = r1[np.triu_indices(np.shape(r1)[0])]
        a2 = r2[np.triu_indices(np.shape(r1)[0])]


        return(pearsonr(a1,a2)[0])


        
    def getLambdas(self, *, require_full_rank=False):
        R"""
        Calculates the Lagrange multipliers of each selected interaction and returns the matrix containing the energy values for the optimization step.

        ``require_full_rank=True`` rejects unresolved covariance modes. The
        default retains pseudoinverse updates only in resolved directions.
        Neither mode establishes statistical convergence.
        """
        if not self.NFrames:
            raise ValueError("Accumulate at least one frame before updating coefficients.")
        self.phi_exp = self.values
        PiPj_mean = self.PiPj / self.NFrames
        self.phi_sim, covariance = self._covariance.statistics(
            self.NFrames, self.Pi / self.NFrames, PiPj_mean)
        gij = self.phi_exp - self.phi_sim
        invBij = _covariance_pseudoinverse(
            PiPj_mean, self.phi_sim, require_full_rank=require_full_rank,
            sample_count=self.NFrames, covariance=covariance)

        lambdas = np.matmul(invBij, gij)

        
        lamb_matrix = sc.sparse.csr_matrix((lambdas,(self.rows,self.cols)), shape=(self.expHiC.shape[0],self.expHiC.shape[0]))
        
        self.error = (np.sum(np.absolute(gij)))/(np.sum(self.phi_exp))
        
        return(lamb_matrix)

class CustomMiChroMTraining:
    R"""
    The :class:`~.CustomMiChroMTraining` class performs the parameters training employing MiChroM (Minimal Chromatin Model) energy function. 
    
    Details about the methodology are decribed in "Di Pierro, Michele, et al. "Transferable model for chromosome architecture." Proceedings of the National Academy of Sciences 113.43 (2016): 12168-12173."
    
    
    The :class:`~.CustomMiChroMTraining` class receive a Hi-C matrix (text file) as input. The parameters :math:`\mu` (mi) and rc are part of the probability of crosslink function :math:`f(r_{i,j}) = \frac{1}{2}\left( 1 + tanh\left[\mu(r_c - r_{i,j}\right] \right)`, where :math:`r_{i,j}` is the spatial distance between loci (beads) *i* and *j*.
    
    :class:`~.CustomMiChroMTraining` optimizes the type-to-type (Types) and the Ideal Chromosome (IC) potential parameters separately.
    Use one instance for each fit: the frame count and contact sum are shared
    within an instance, but the two fits require different second moments.
    
    Args:
        ChromSeq (file, required):
           Chromatin sequence of types file. The first column should contain the locus index. The second column should have the locus type annotation. A template of the chromatin sequence of types file can be found at the `Nucleome Data Bank (NDB) <https://ndb.rice.edu/static/text/chr10_beads.txt>`_.
        TypesTable (file, required):
                A txt/TSV/CSV file containing the upper triangular matrix of the type-to-type interactions. (Default value: :code:`None`).
        mu (float, required):
            Parameter in the probability of crosslink function (Default value = 3.22, for human chromosomes in interphase).
        rc (float, required):
            Parameter in the probability of crosslink function, :math:`f(rc) = 0.5` (Default value = 1.78, for human chromosomes in interphase).
        cutoff (float, optional):
            Cutoff value for reducing the noise in the original data. Values lower than the **cutoff** are considered :math:`0.0`.
        IClist (file, required for Ideal Chromosome training):
            One coefficient per separation, starting at dinit and including dend (or the last possible separation, if shorter).
        dinit (int, required):
            The first neighbor in sequence separation (Genomic Distance) to be considered in the Ideal Chromosome potential for training. (Default value = 3).
        dend (int, required):
            The last neighbor in sequence separation (Genomic Distance) to be considered in the Ideal Chromosome potential for training. (Default value = 200).
    """
   
    def __init__(self, ChromSeq="chr_beads.txt", TypesTable=None, mu=3.22, rc=1.78, cutoff=0.0, IClist=None, dinit=3, dend=200): 
        self.ChromSeq = self.get_chrom_seq(ChromSeq)
        self.size = len(self.ChromSeq)
        self.P=np.zeros((self.size,self.size))
        self.Pold=np.zeros((self.size,self.size))
        self.r_cut = rc 
        self.mu  = mu
        
        tab = read_parameter_table(TypesTable)
        self.header_types = list(tab.columns.values) 
        self.diff_types = set(self.ChromSeq)

        if not self.diff_types.issubset(set(self.header_types)):
            errorlist = []
            for i in self.diff_types:
                if not (i in set(self.header_types)):
                    errorlist.append(i)
            raise ValueError("Types: {} are not present in TypesTables: {}\n".format(errorlist, self.header_types))

        self.lambdas_old = np.triu(tab.values) + np.triu(tab.values, k=1).T

        # Retain the parameter-table order. An absent type has no observed
        # pairs and therefore no update, but its coefficient stays in the table.
        self.n_types = len(self.header_types)
        self.n_inter = int(self.n_types*(self.n_types-1)/2 + self.n_types)
        self.Pold_type = np.zeros((self.n_types, self.n_types))
        self.PiPj_type = np.zeros((self.n_inter,self.n_inter))
        self._type_covariance = _OnlineCovariance()
        self._ic_covariance = _OnlineCovariance()
        self._sample_mode = None
        self.Nframes = 0 
        
        if not all(isinstance(d, (int, np.integer)) for d in (dinit, dend)) or not 0 <= dinit <= dend:
            raise ValueError("Require integer IC bounds 0 <= dinit <= dend.")
        self._n_ic = max(0, min(self.size - 1, dend) - dinit + 1)
        self.PiPj_IC = np.zeros((self._n_ic, self._n_ic))
        self.dinit = dinit
        self.dend = dend
        self.cutoff = cutoff

        self.IClist = IClist

    def get_chrom_seq(self, filename):
        R"""Reads the chromatin sequence as letters of the types/compartments.
        
        Args:

            filename (file, required):
                Chromatin sequence of types file. The first column should contain the locus index. The second column should have the locus type annotation. A template of the chromatin sequence of types file can be found at the `Nucleome Data Bank (NDB) <https://ndb.rice.edu/static/text/chr10_beads.txt>`_.
                
        Returns:
            :math:`(N,1)` :class:`numpy.ndarray`:
                Returns an array of the sequence of chromatin types.

        """
        with open(filename) as handle:
            return np.array([line.split()[1] for line in handle if line.strip()])

   
    def _check_sample_mode(self, mode):
        # A new instance may contain imported raw sums with no recorded mode.
        if self.Nframes and self._sample_mode not in (None, mode):
            raise ValueError("Use separate training instances for IC and type sampling.")

    def prob_calculation_IC(self, state):
        R"""
        Calculates the contact probability matrix and the cross term of the Hessian for the Ideal Chromosome optimization.
        """

        self._check_sample_mode("IC")
        dmax = self._n_ic
        state = np.asarray(state, dtype=float)
        if state.shape != (self.size, 3) or not np.isfinite(state).all():
            raise ValueError("state must contain one finite 3D position per bead.")
        self.P = 0.5*(1.0 + np.tanh(self.mu*(self.r_cut - distance.cdist(state,state, 'euclidean'))))
        self.P[self.P<self.cutoff] = 0.0
        self.Pold += self.P
        
        Pi = np.array([])
        for i in range(dmax):
             Pi = np.append(Pi, np.mean(np.diagonal(self.P, offset=(i+self.dinit))))
        self._ic_covariance.add(Pi, self.Nframes)
        PiPj = np.outer(Pi, Pi)
        self.PiPj_IC += PiPj
        self._sample_mode = "IC"
        self.Nframes += 1 
        
    def calc_phi_sim_IC(self):
        R"""
        Calculates the contact probability as a function of the genomic distance from simulations for the Ideal Chromosome optimization.
        """
        dmax = self._n_ic
        phi = np.zeros(dmax)
        Pmean = self.Pold/self.Nframes
        for i in range(dmax):
             phi[i] =  np.mean(np.diagonal(Pmean, offset=(i+self.dinit)))
        return phi
    
    def get_PiPj_sim_IC(self):
        R"""
        Normalizes the cross term of the Hessian by the number of frames in the simulation for the Ideal Chromosome optimization.
        """
        return self.PiPj_IC/self.Nframes


    def normalize_matrix(self, matrix):
        R"""
        Normalize the matrix for simulation optimization. Here the first neighbor should have the probability of contact P=1.0.
        """
        return _normalize_matrix(matrix)

    knight_ruiz_balance = AdamTraining.knight_ruiz_balance

    def get_HiC_exp(self, HiC, centerRemove=False, centrange=[0,0], norm=False, cutoff_low=0.0, cutoff_high=1.0, KR=False, neighbors=0):
        R"""
        Receives the experimental Hi-C map (Full dense matrix) in a text format and performs the data normalization from Hi-C frequency/counts/reads to probability.
        
        Args:
            HiC (file, required):
                Experimental Hi-C map (Full dense matrix) in a text format.
            centerRemove (bool, optional):
                Whether to set the contact probability of the centromeric region to zero. (Default value: :code:`False`).
            centrange (list, required if **centerRemove** = :code:`True`)):
                Range of the centromeric region, *i.e.*, :code:`centrange=[i,j]`, where *i* and *j*  are the initial and final beads in the centromere. (Default value = :code:`[0,0]`).
            cutoff (float, optional):
                Cutoff value for reducing the noise in the original data. Values lower than the **cutoff** are considered :math:`0.0`.
        """

        # get the file extension
        _, file_extension = os.path.splitext(HiC)
        if file_extension == '.npy':
            # use np.load if the file is a .npy file
            allmap = np.load(HiC)
        else:
            allmap = np.loadtxt(HiC)

        if (allmap.ndim != 2 or allmap.shape[0] != allmap.shape[1] or not allmap.size
                or (hasattr(self, "size") and len(allmap) != self.size)):
            raise ValueError("Contact map must be square and match the chromosome sequence.")
        if not norm and not np.isfinite(allmap).all():
            raise ValueError("The input contact probabilities must be finite.")
        if KR==True:
            allmap = self.knight_ruiz_balance(allmap)

        if norm:
            self.expHiC = _contact_probabilities(allmap)
        else:
            self.expHiC = allmap
        
        if (centerRemove):
            centrome = range(centrange[0],centrange[1])
            self.expHiC[centrome,:] = 0.0
            self.expHiC[:,centrome] = 0.0
        
        #remove noise by cutoff 

        if cutoff_low>0.0:
            self.expHiC[self.expHiC<cutoff_low] = 0.0
        
        if cutoff_high<1.0:
            self.expHiC[self.expHiC>cutoff_high] = 0.0

        # Remove the number of Neighbors to optimize.
        M=self.expHiC
        neighbor_mask = np.abs(np.subtract.outer(np.arange(len(M)), np.arange(len(M)))) <= neighbors
        M[neighbor_mask] = 0.0
        self.expHiC = M

        self.mask = self.expHiC == 0.0

        self.phi_exp = self.expHiC

    def calc_phi_exp_IC(self):
        R"""
        Calculates the contact probability as a function of the genomic distance from the experimental Hi-C for the Ideal Chromosome optimization.
        """
        dmax = self._n_ic
        phi = np.zeros(dmax)
        for i in range(dmax):
             phi[i] =  np.mean(np.diagonal(self.expHiC, offset=(i+self.dinit)))
        return phi
    
    def get_lambdas_IC(self, exp_map='file.dense', damp=3*10**-7, write_error=True, *, require_full_rank=False):
        R"""
        Calculate Lagrange multipliers for an Ideal Chromosome optimization.

        Args:
            exp_map (file, required):
                The experimental Hi-C map with the .dense file. (Default value: :code:`file.dense`).
            damp (float):
                The learning parameter for the new lambda. (Default value = :math:`3*10**-7`).
            write_error (boolean):
                Flag to write the tolerance and Pearson's correlation values. (Default value: :code:`True`). 
            require_full_rank (bool, keyword-only):
                If True, reject numerically rank-deficient covariance before
                updating coefficients or writing diagnostics. Collect more
                independent frames when this check fails. The default False
                retains pseudoinverse updates in resolved directions. Numerical
                full rank alone does not establish statistical convergence.

        Returns:
            :class:`numpy.ndarray`:
                Energy values for the Ideal Chromosome optimization step.
        """    
        
        if self.Nframes < 1:
            raise ValueError("Accumulate at least one frame before updating IC coefficients.")
        self._check_sample_mode("IC")
        dmax = self._n_ic

        self.get_HiC_exp(exp_map)
        
        phi_exp = self.calc_phi_exp_IC()
        
        PiPj_mean = self.get_PiPj_sim_IC()
        phi_sim, covariance = self._ic_covariance.statistics(
            self.Nframes, self.calc_phi_sim_IC(), PiPj_mean)
        g = -phi_sim + phi_exp   # *1/beta = 1
        invB = _covariance_pseudoinverse(
            PiPj_mean, phi_sim, require_full_rank=require_full_rank,
            sample_count=self.Nframes, covariance=covariance)

        if self.IClist is None:
            raise ValueError("IClist is required to update IC coefficients.")
        initial = np.loadtxt(self.IClist, ndmin=2)
        if initial.shape[1] != 1 or len(initial) < dmax:
            raise ValueError(f"IClist must have one column with at least {dmax} IC coefficients.")
        update = np.dot(invB, g)
        lambdas_final = initial[:dmax, 0] - damp * update
        if not np.isfinite(lambdas_final).all():
            raise ValueError("IC coefficients and updates must be finite.")
        self.lambdas_old = initial[:, 0]
        self.lambdas_new = update

        if write_error:
            self.tolerance = np.sum(np.absolute(g))/np.sum(phi_exp)
            self.pearson = self.get_Pearson()
                                            
            with open('tolerance_and_pearson_IC','a') as tf:
                tf.write("Tolerance: %f  Pearson's Correlation: %f\n" % (self.tolerance, self.pearson))
        
        return(lambdas_final)
    
    def prob_calculation_types(self, state):
        R"""
        Calculates the contact probability matrix and the cross term of the Hessian for the type-to-type interactions optimization.
        Self contacts are excluded from both the observable and its pair count.
        """
        self._check_sample_mode("types")
        state = np.asarray(state, dtype=float)
        if state.shape != (self.size, 3) or not np.isfinite(state).all():
            raise ValueError("state must contain one finite 3D position per bead.")
        self.P = 0.5*(1.0 + np.tanh(self.mu*(self.r_cut - distance.cdist(state,state, 'euclidean'))))
        self.P[self.P<self.cutoff] = 0.0
        self.Pold += self.P
        p_instant = self._type_pair_means(self.P)
        vec = p_instant[np.triu_indices(self.n_types)]
        self._type_covariance.add(vec, self.Nframes)
        PiPj = np.outer(vec,vec)
        
        self.Pold_type += p_instant 
        self.PiPj_type += PiPj
        self._sample_mode = "types"
        self.Nframes += 1  
    
    def calc_phi_exp_types(self):
        R"""
        Calculates the average of the contact probability for each chromatin type (compartment annotation) from the experimental Hi-C for the Types optimization.
        """
        return self._type_pair_means(self.expHiC)

    def _type_pair_means(self, contact_map):
        """Use identical distinct-bead observables for experiment and simulation.

        Same-type blocks omit the diagonal from both numerator and denominator.
        A type with fewer than two beads has no same-type pairs and contributes
        zero to its mean and covariance, rather than an artificial self contact.
        """
        matrix = np.asarray(contact_map, dtype=float)
        if matrix.shape != (self.size, self.size) or not np.isfinite(matrix).all():
            raise ValueError("Contact map must be finite and match the chromosome sequence.")
        indices = [np.flatnonzero(self.ChromSeq == kind) for kind in self.header_types]
        means = np.zeros((self.n_types, self.n_types))
        for row, column in itertools.combinations_with_replacement(range(self.n_types), 2):
            block = matrix[np.ix_(indices[row], indices[column])]
            if row == column:
                block = block[~np.eye(len(block), dtype=bool)]
            if block.size:
                means[row, column] = block.mean()
        return means
    
    
    def calc_phi_sim_types(self):
        R"""
        Calculates the average of the contact probability for each chromatin type (compartment annotation) from simulation for the Types optimization.
        """
        return self.Pold_type/self.Nframes
    
    def get_PiPj_sim_types(self):
        R"""
        Normalizes the cross term of the Hessian by the number of frames in the simulation for the Types optimization.
        """
        return self.PiPj_type/self.Nframes
    
    def get_HiC_sim(self):
        R"""
        Calculates the *in silico* Hi-C map (Full dense matrix).
        """
        return self.Pold/self.Nframes
    
    def get_Pearson(self):
        R"""
        Calculates the Pearson's Correlation between the experimental Hi-C used as a reference for the training and the *in silico* Hi-C obtained from the optimization step.
        """
        r1 = self.get_HiC_sim()
        r2 = self.expHiC.copy()

        r1[np.isinf(r1)]= 0.0
        r1[np.isnan(r1)]= 0.0
        r1[r1 <= 0.001]= 0.0
        r2[np.isinf(r2)]= 0.0
        r2[np.isnan(r2)]= 0.0
        r2[r2<=0.001] = 0.0

        np.fill_diagonal(r1,0.0)
        np.fill_diagonal(r2,0.0)


        upper = np.triu_indices(len(r1))
        return pearsonr(r1[upper], r2[upper])[0]
        
    def get_lambdas_types(self, exp_map, damp=5*10**-7, write_error=True, *, require_full_rank=False):
        R"""
        Calculates the Lagrange multipliers of each type-to-type interaction and returns the matrix containing the energy values for the optimization step.

        ``require_full_rank=True`` rejects numerically rank-deficient covariance
        before updating coefficients or writing diagnostics. Collect more
        independent, informative frames or reduce the fitted parameter set
        (including absent types) if it fails. The default False preserves
        pseudoinverse updates in resolved directions. Numerical full rank alone
        does not establish statistical convergence. ``damp`` is unchanged.
        """
        if self.Nframes < 1:
            raise ValueError("Accumulate at least one frame before updating type coefficients.")
        self._check_sample_mode("types")
        self.get_HiC_exp(exp_map)
        
        phi_exp = self.calc_phi_exp_types()
        
        phi_sim = self.calc_phi_sim_types()
        
        g = -phi_sim + phi_exp

        PiPj_mean = self.get_PiPj_sim_types()
        
        ind = np.triu_indices(self.n_types)
        phi_sim_linear, covariance = self._type_covariance.statistics(
            self.Nframes, phi_sim[ind], PiPj_mean)
        g[ind] = phi_exp[ind] - phi_sim_linear
        invB = _covariance_pseudoinverse(
            PiPj_mean, phi_sim_linear, require_full_rank=require_full_rank,
            sample_count=self.Nframes, covariance=covariance)

        lambdas = np.matmul(invB, g[ind])
        update = np.zeros((self.n_types, self.n_types))
        update[ind] = update[(ind[1], ind[0])] = lambdas
        lambdas_final = self.lambdas_old - damp * update
        if not np.isfinite(lambdas_final).all():
            raise ValueError("Type coefficients and updates must be finite.")
        self.lambdas_new = update

        if write_error:
            tolerance = np.sum(np.absolute(g))/np.sum(phi_exp)
            pearson = self.get_Pearson()

            with open('tolerance_and_pearson_types','a') as tf:
                    tf.write("Tolerance: %f  Pearson's Correlation: %f\n" % (tolerance, pearson))   
        
        return(pd.DataFrame(lambdas_final,columns=self.header_types))
