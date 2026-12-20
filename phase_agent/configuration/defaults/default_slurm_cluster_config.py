"""Site-specific Slurm profiles supplied for the layered-oxide workflow."""


def mlip_gpu_memory(partitions, gres, memory):
    """Apply the BJ single-GPU limit to legacy Relax/MC requests only."""
    if gres == "gpu:1" and memory == "32G" and {"v100m3", "v100g32"}.intersection(partitions):
        return "30G"
    return memory


def default_slurm_cluster_config() -> dict:
    """Return editable profiles without submitting any cluster work."""
    return {
        "mlip_gpu": {
            "stages": ["relax_and_feature", "deep_search"],
            "partition_pool": ["v100m3", "v100g32"],
            "slurm_options": {
                "nodes": 1,
                "ntasks": 2,
                "ntasks-per-node": 2,
                "mem": "30G",
                "gres": "gpu:1",
                "partition": "v100m3",
                "output": "%A_%a.out",
                "error": "%A_%a.err",
            },
            "shell_preamble": [
                'export cuda_path="/data/app/cuda/cuda-12.8"',
                'export PATH="${cuda_path}/bin:${PATH}"',
                'export LD_LIBRARY_PATH="${cuda_path}/lib64:${LD_LIBRARY_PATH:-}"',
                'export CUDA_HOME="${cuda_path}"',
                "set +u",
                "source /data/app/anaconda3/2024.10-1/etc/profile.d/conda.sh",
                "conda activate mace",
                "set -u",
            ],
        },
        "vasp_atomate": {
            "stages": ["dft_single_point", "dft_relax"],
            "slurm_options": {
                "nodes": 1,
                "ntasks": 1,
                "ntasks-per-node": 1,
                "partition": "v100m3",
                "gres": "gpu:1",
                "output": "%j.out",
                "error": "%j.err",
            },
            "shell_preamble": [
                "set +u",
                "if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi",
                "module load gcc/12.2.0",
                'export vasp_path="/data/app/vasp/6.5.1-nvhpc"',
                "module use /data/app/nvhpc/22.5_cuda12.9/modulefiles/",
                "module load nvhpc-hpcx fftw/3.3.10-nvhpc",
                "set -u",
                'export PATH="${vasp_path}/bin:${PATH}"',
                "ulimit -s unlimited",
                "ulimit -l unlimited",
            ],
            "vasp_command": 'mpirun -np "${SLURM_NTASKS:?}" vasp_std',
            "result_command": (
                "/data/home/lichaoyue/.conda/envs/mace/bin/python "
                "-m phase_agent.science.dft.parse_vasp_result"
            ),
        },
    }
