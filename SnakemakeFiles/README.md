# Salmon Transcript Quantification Workflow

Snakemake workflow for transcript-level quantification of paired-end
RNA-seq FASTQ files with [Salmon](https://combine-lab.github.io/salmon/).

## Features

- Selective alignment (`--validateMappings`)
- GC bias correction (`--gcBias`)
- Gibbs sampling for inferential replicates (20 samples, thinning factor 100)
- Auto-discovery of `*.1.fastq.gz` / `*.2.fastq.gz` pairs
- Configurable paths, threads, and Salmon options
- Per-sample logs
- Conda environment for reproducibility

## Requirements

- [Conda](https://docs.conda.io/) or [Mamba](https://mamba.readthedocs.io/)
- [Snakemake](https://snakemake.readthedocs.io/) ≥ 7.0
- A pre-built Salmon index

## Quick Start

```bash
# 1. Create environment
mamba env create -f environment.yaml
conda activate salmon-quant


# 3. Dry run
snakemake -n

# 4. Run
snakemake --cores 64 --use-conda