# Copyright (c) 2020-2025 The Center for Theoretical Biological Physics (CTBP) - Rice University
# This file is from the Open-MiChroM project, released under the MIT License.

import os
import warnings
import h5py
import numpy as np
from openmm import unit
from openmm.app import StateDataReporter
from datetime import datetime

from ._cndb_stream.version import CNDB_FORMAT_NAME, CNDB_FORMAT_VERSION
from ._pdb_fields import validate_pdb_fields
from ._cndb_stream.embedded_writer import (
    CNDB_FORMAT_NAME as INDEXED_FORMAT_NAME,
    CNDB_FORMAT_VERSION as INDEXED_FORMAT_VERSION,
    finalize_cndb_header,
    initialize_cndb_header,
    write_embedded_index,
)


class SaveStructure(StateDataReporter):
    """
    Custom OpenMM reporter to save the 3D positions of beads during simulation.

    Use cndb for native CNDB 5.1 or cndb-hdf5 for older HDF5 tools.
    Close the reporter after the last frame to finish the archive.

    Args:
        filePrefix (str): Prefix for the output files.
        reportInterval (int): The interval (in time steps) at which to report the data.
        mode (str): 'cndb', 'cndb-hdf5', 'swb', 'ndb', 'pdb', 'gro' or 'xyz'.
        folder (str, optional): Directory where the files will be saved. Defaults to current directory.
        chains (list of tuples): List of chains, where each chain is a tuple (start, end, isRing).
        typeListLetter (list): List of bead types corresponding to their letters.
        diffTypes (list, optional): List indicating different types for each bead. Defaults to None.
        indexed (bool): False selects classic unindexed HDF5 for 'cndb'.
        genomic_positions (array, optional): Integer (beads, 2) intervals for native CNDB.
    """

    def __init__(self, filePrefix, reportInterval, mode='cndb', folder='.',
                 chains=None, typeListLetter=None, diffTypes=None,
                 indexed=True, metadata=True, coordinate_dtype=None, genomic_positions=None):
        #super().__init__(reportInterval)
        # super(SaveStructure, self).__init__(filePrefix, reportInterval)
        self.filePrefix = filePrefix
        self.reportInterval = reportInterval
        self.mode = mode.lower()
        self.folder = folder
        self.chains = chains or []
        self.typeListLetter = typeListLetter
        self.diffTypes = diffTypes
        self.step = 0
        self.indexed = bool(indexed)
        self.metadata = bool(metadata)
        self.coordinate_dtype = np.dtype(coordinate_dtype) if coordinate_dtype is not None else None
        self._closed = False
        self._storage_paths = []
        self._frame_counts = []
        self._n_beads = []
        self._coordinate_dtypes = []
        self._native = None

        # Keep explicit opt-outs from indexing and the earlier preview spelling.
        if self.mode == 'cndb' and not self.indexed:
            self.mode = 'cndb-hdf5'
        elif self.mode == 'cndb5':
            if not self.indexed:
                raise ValueError("CNDB 5 always contains its own directory; use indexed=True.")
            self.mode = 'cndb'
        if genomic_positions is not None and self.mode != 'cndb':
            raise ValueError("genomic_positions requires mode='cndb' with indexed=True.")

        # Ensure the output folder exists
        os.makedirs(self.folder, exist_ok=True)

        if self.mode == 'cndb':
            from ._cndb_stream.simulation import simulation_files
            native = simulation_files(
                os.path.join(self.folder, self.filePrefix), self.chains, self.typeListLetter,
                genomic_positions, self.reportInterval, self.coordinate_dtype, self.metadata,
            )
            self._append_native = native.__enter__()
            self._native = native

        if self.mode == 'swb':
            info = {
            'version' : '1.0.0',
            'format' : 'swb',
            'genome' : 'hg38',
            'pointtype' : 'single_point',
            'title': 'Trajectory from OpenMiChroM',
            'date' : str(datetime.now())
            }
            self.storage = []
            for k, chain in enumerate(self.chains):
                fname = os.path.join(self.folder, f"{self.filePrefix}_{k}.swb")
                storageFile = h5py.File(fname, "w")
                H = storageFile.create_group('Header')
                H.attrs.update(info)
                C = storageFile.create_group(self.filePrefix)
                C.create_group('spatial_position')
                l = chain[1]+1 - chain[0]
                range_list = [[int(n*50000+1), int(n*50000+50000)] for n in range(l)]
                C.create_dataset('genomic_position',data=np.array(range_list))
                self.storage.append(storageFile)

        if self.mode == 'cndb-hdf5':
            self.storage = []
            for k, chain in enumerate(self.chains):
                fname = os.path.join(self.folder, f"{self.filePrefix}_{k}.cndb")
                storageFile = h5py.File(fname, "w")
                n_beads = chain[1] + 1 - chain[0]
                if self.metadata:
                    initialize_cndb_header(
                        storageFile,
                        n_beads=n_beads,
                        coordinate_dtype=self.coordinate_dtype.name if self.coordinate_dtype else None,
                        indexed=self.indexed,
                    )
                else:
                    # Suppressing rich metadata must not suppress format validation.
                    storageFile.attrs["format"] = INDEXED_FORMAT_NAME if self.indexed else CNDB_FORMAT_NAME
                    storageFile.attrs["format_version"] = INDEXED_FORMAT_VERSION if self.indexed else CNDB_FORMAT_VERSION
                storageFile['types'] = self.typeListLetter[chain[0]:chain[1]+1]
                self.storage.append(storageFile)
                self._storage_paths.append(fname)
                self._frame_counts.append(0)
                self._n_beads.append(n_beads)
                self._coordinate_dtypes.append(self.coordinate_dtype.name if self.coordinate_dtype else None)

    def __del__(self):
        try:
            if getattr(self, '_native', None) is not None:
                self._finish_native(GeneratorExit())
                if self.step:
                    warnings.warn(
                        f"Unfinalized CNDB trajectory {self.filePrefix!r} was discarded. "
                        "Call sim.closeTrajectory() or reporter.close() after the last run.",
                        ResourceWarning,
                    )
            else:
                self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._native is not None and exc is not None:
            self._finish_native(exc)
        else:
            self.close()

    def _finish_native(self, error=None):
        native, self._native = self._native, None
        self._append_native = None
        self._closed = True
        if error is None and not self.step:
            error = GeneratorExit()  # Never publish a zero-frame file.
        if error is None:
            native.__exit__(None, None, None)
        else:
            native.__exit__(type(error), error, error.__traceback__)

    def close(self):
        """Flush and close output files, finalizing CNDB metadata and indexes."""

        if self._native is not None:
            self._finish_native()
            return
        if self._closed or not hasattr(self, 'storage'):
            return

        if self.mode == 'cndb-hdf5':
            for k, storageFile in enumerate(self.storage):
                if storageFile.id.valid:
                    if self.metadata:
                        finalize_cndb_header(
                            storageFile,
                            n_frames=self._frame_counts[k],
                            n_beads=self._n_beads[k],
                            coordinate_dtype=self._coordinate_dtypes[k],
                            indexed=self.indexed,
                        )
                    storageFile.flush()
                    storageFile.close()
                if self.indexed:
                    write_embedded_index(self._storage_paths[k])

        elif self.mode == 'swb':
            for storageFile in self.storage:
                if storageFile.id.valid:
                    storageFile.close()

        self._closed = True

    def describeNextReport(self, simulation):
        """Get information about the next report this object will generate.

        Returns:
            A tuple containing the number of steps until the next report, and whether
            the positions, velocities, forces, energies, and parameters are needed.
        """
        steps = self.reportInterval - simulation.currentStep % self.reportInterval
        
        return (steps, True, False, False, False, False)

    def report(self, simulation, state):
        """Generate a report.

        Args:
            simulation: The Simulation to generate a report for.
            state: The current State of the simulation.
        """
        if self.mode == 'cndb':
            if self._closed:
                raise ValueError("CNDB 5 reporter is closed.")
            try:
                data = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                time = state.getTime().value_in_unit(unit.picosecond) if hasattr(state, 'getTime') else None
                self._append_native(self.step, np.asarray(data), time, getattr(simulation, 'currentStep', None))
            except BaseException as exc:
                self._finish_native(exc)
                raise
            self.step += 1
            return

        # Get positions as a NumPy array in nanometers
        data = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)

        # Save the structure based on the specified mode
        if self.mode == 'swb':
            for k, chain in enumerate(self.chains):
                pos = self.storage[k][f'/{self.filePrefix}/spatial_position']
                pos.create_dataset(f't_{self.step}',data=data[chain[0]:chain[1]+1])

        # Save the structure based on the specified mode
        elif self.mode == 'cndb-hdf5':
            for k, chain in enumerate(self.chains):
                frame_data = np.asarray(data[chain[0]:chain[1]+1])
                if self.coordinate_dtype is not None:
                    frame_data = frame_data.astype(self.coordinate_dtype, copy=False)
                if self._coordinate_dtypes[k] is None:
                    self._coordinate_dtypes[k] = str(frame_data.dtype)
                self.storage[k].create_dataset(str(self.step), data=frame_data)
                self._frame_counts[k] += 1

        elif self.mode == 'xyz':
            filename = os.path.join(self.folder, f"{self.filePrefix}_state{self.step}.xyz")
            with open(filename, 'w') as myfile:
                myfile.write(f"{len(data)}\n")
                myfile.write("Atoms\n")
                for particle in data:
                    myfile.write("{0:.3f} {1:.3f} {2:.3f}\n".format(*particle))
        elif self.mode == 'pdb':
            for start, end, _ in self.chains:
                length = end - start + 1
                validate_pdb_fields([self.step + 1], [data[start:end + 1]], [length], length)
            for chainNum, chain in enumerate(self.chains):
                filename = f"{self.filePrefix}_{chainNum}_state{self.step}.pdb"
                filename = os.path.join(self.folder, filename)
                data_chain = data[chain[0]:chain[1]+1]
                types_chain = self.typeListLetter[chain[0]:chain[1]+1]

                with open(filename, 'w') as pdb_file:
                    pdb_file.write(f"TITLE     {self.filePrefix} - chain {chainNum}\n")
                    pdb_file.write(f"MODEL     {self.step + 1:4d}\n")

                    totalAtom = 1
                    Res_conversion = {'A1':'ASP', 'A2':'GLU', 'B1':'HIS', 'B2':'LYS', 'B3':'ARG', 'B4':'ARG', 'NA':'ASN'}
                    for i, line in enumerate(data_chain):
                        resName = Res_conversion.get(types_chain[i], 'GLY')
                        pdb_line = (
                            f"ATOM  {totalAtom:5d}  CA  {resName} A{totalAtom:4d}    "
                            f"{line[0]:8.3f}{line[1]:8.3f}{line[2]:8.3f}  1.00  0.00           C\n"
                        )
                        pdb_file.write(pdb_line)
                        totalAtom += 1
                    pdb_file.write(f"ENDMDL\n")
        elif self.mode == 'gro':
            for chainNum, chain in enumerate(self.chains):
                filename = f"{self.filePrefix}_{chainNum}_state{self.step}.gro"
                filename = os.path.join(self.folder, filename)
                data_chain = data[chain[0]:chain[1]+1]
                types_chain = self.typeListLetter[chain[0]:chain[1]+1]

                with open(filename, 'w') as gro_file:
                    gro_file.write(f"{self.filePrefix}_{chainNum}\n")
                    gro_file.write(f"{len(data_chain)}\n")

                    totalAtom = 1
                    Res_conversion = {'A1':'ASP', 'A2':'GLU', 'B1':'HIS', 'B2':'LYS', 'B3':'ARG', 'B4':'ARG', 'NA':'ASN'}
                    for i, line in enumerate(data_chain):
                        resName = Res_conversion.get(types_chain[i], 'GLY')
                        gro_line = (
                            f"{totalAtom:5d}{resName:<5}{'CA':>5}{totalAtom:5d}"
                            f"{line[0]:8.3f}{line[1]:8.3f}{line[2]:8.3f}\n"
                        )
                        gro_file.write(gro_line)
                        totalAtom += 1
                    gro_file.write(f"   0.00000   0.00000   0.00000\n")
        elif self.mode == 'ndb':
            for chainNum, chain in enumerate(self.chains):
                filename = f"{self.filePrefix}_{chainNum}_state{self.step}.ndb"
                filename = os.path.join(self.folder, filename)
                data_chain = data[chain[0]:chain[1]+1]
                types_chain = self.typeListLetter[chain[0]:chain[1]+1]

                with open(filename, 'w') as ndb_file:
                    ndb_file.write(f"HEADER    NDB File generated by Open-MiChroM\n")
                    ndb_file.write(f"TITLE     {self.filePrefix} - chain {chainNum}\n")
                    ndb_file.write(f"MODEL        {self.step+1}\n")
                    for i, line in enumerate(data_chain):
                        ndb_line = (
                            f"CHROM  {i+1:8d} {types_chain[i]:>2}      A{chainNum+1:4d} {i+1:8d}"
                            f"{line[0]:8.3f}{line[1]:8.3f}{line[2]:8.3f}"
                            f"{(i)*50000+1:10d}{(i+1)*50000:10d}    0.000\n"
                        )
                        ndb_file.write(ndb_line)
                    ndb_file.write("END\n")
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")
        self.step += 1

class SimulationReporter(StateDataReporter):
    """
    Custom OpenMM reporter to record simulation data such as step, RG, Etotal, Epot, Ekin, temperature.

    Optionally saves energies per force group in a separate text file.

    Args:
        file (str): Path to the output text file where the data will be saved.
        reportInterval (int): The interval (in time steps) at which to report the data.
        N (int): Number of particles in the system.
        reportPerForceGroup (bool, optional): If True, saves energies per force group. Defaults to False.
        forceGroupFile (str, optional): Path to the output text file for force group energies. Required if reportPerForceGroup is True.
    """

    def __init__(self, file, reportInterval, N, reportPerForceGroup=False, forceGroupFile=None, forceDict=None, **kwargs):
        super(SimulationReporter, self).__init__(file, reportInterval, **kwargs)

        self._reportInterval = reportInterval
        self._openedFile = isinstance(file, str)
                
        if self._openedFile:
            self._out = open(file, 'w')
            if reportPerForceGroup:
                if forceGroupFile is None:
                    forceGroupFile = 'energies.txt'
                self._forceout = open(forceGroupFile, 'w')
        else:
            self._out = file
            if reportPerForceGroup:
                self._forceout = forceGroupFile

        self.file = file
        self.reportInterval = reportInterval
        self.N = N
        self.reportPerForceGroup = reportPerForceGroup
        self.forceGroupFile = forceGroupFile
        self._initialized = False
        self._file_handle = None
        self._force_group_file_handle = None
        self.forceDict = forceDict

    def __del__(self):
        # Close any open files
        if self._file_handle is not None:
            self._file_handle.close()
        if self._force_group_file_handle is not None:
            self._force_group_file_handle.close()

    def describeNextReport(self, simulation):
        """Get information about the next report this object will generate.

        Returns:
            A tuple containing the number of steps until the next report, and whether
            the positions, velocities, forces, energies, and parameters are needed.
        """
        steps = self.reportInterval - simulation.currentStep % self.reportInterval
        # We need positions and energies to calculate RG and energies
        return (steps, True, False, False, True, True)

    def report(self, simulation, state):
        """Generate a report.

        Args:
            simulation: The Simulation to generate a report for.
            state: The current State of the simulation.
        """

        if not self._hasInitialized:
            self._initializeConstants(simulation)
            
            print('#Step,RG,Etotal,Epot,Ekin,Temperature\n', file=self._out)
            try:
                self._out.flush()
            except AttributeError:
                pass

            if self.reportPerForceGroup:
                # Get force group names and indices
                forceNames = []
                for n in (self.forceDict):
                    forceNames.append(n)
                # Write header
                header = ['Step'] + [f'{name}' for  name in forceNames]
                print(header, file=self._forceout)
                try:
                    self._forceout.flush()
                except AttributeError:
                    pass

            self._initialSteps = simulation.currentStep
            self._hasInitialized = True

        self._checkForErrors(simulation, state)

        values = self._constructReportValues(simulation, state)
        
        # Write the values.
        print(self._separator.join([str(values[0])] + [f"{v:.3f}" for v in values[1:]]), file=self._out)
        #print(self._separator.join(f"{v:.3f}" for v in values), file=self._out)
        try:
            self._out.flush()
        except AttributeError:
            pass

        if self.reportPerForceGroup:
            force_group_energies = []
            force_group_energies.append(str(values[0]))
            for n in (self.forceDict):
                group_energy = simulation.context.getState(getEnergy=True, groups={self.forceDict[n].getForceGroup()}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
                force_group_energies.append(f"{group_energy:.3f}")
            print(self._separator.join(force_group_energies), file=self._forceout)
            try:
                self._forceout.flush()
            except AttributeError:
                pass
    
        
    def _constructReportValues(self, simulation, state):
        """Query the simulation for the current state of our observables of interest.

        Parameters
        ----------
        simulation : Simulation
            The Simulation to generate a report for
        state : State
            The current state of the simulation

        Returns
        -------
        A list of values summarizing the current state of
        the simulation, to be printed or saved. Each element in the list
        corresponds to one of the columns in the resulting CSV file.
        """
        values = []
        # Get necessary data from the state

        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        kineticEnergy = state.getKineticEnergy()
        potentialEnergy = state.getPotentialEnergy()
        totalEnergy = potentialEnergy + kineticEnergy

        # Convert energies to per particle and in kJ/mol units
        eKin = kineticEnergy / self.N / unit.kilojoule_per_mole
        ePot = potentialEnergy / self.N / unit.kilojoule_per_mole
        eTotal = totalEnergy / self.N / unit.kilojoule_per_mole

        # Calculate radius of gyration (RG)
        data = positions
        data -= np.mean(data, axis=0)
        squared_distances = np.sum(data**2, axis=1)
        rg_squared = np.mean(squared_distances)
        rg = np.sqrt(rg_squared)
       

        values.append(simulation.currentStep)
        values.append(rg)
        values.append(eTotal)
        values.append(ePot)
        values.append(eKin)
        
        integrator = simulation.context.getIntegrator()
        if hasattr(integrator, 'computeSystemTemperature'):
            values.append(integrator.computeSystemTemperature().value_in_unit(unit.kelvin))
        else:
            values.append((2*(kineticEnergy / self.N) /(3.0*unit.MOLAR_GAS_CONSTANT_R)).value_in_unit(unit.kelvin)*0.008314)
        return values
