#!/bin/bash
# run run_opt_sim_step.slurm

iteration="0"
sequence="input/seq_chr10_100k.txt"
# Copy the notebook's iteration_0/contact_probability.npy here after running
# target normalization with FULL_CHROMOSOME=True for this full sequence.
probability_target="input/contact_probability.npy"

sbatch run_opt_sim_step_types.slurm "$sequence" "$iteration" "$probability_target"

