# Hyperparameter Tuning for SALT

This directory contains tools for efficient hyperparameter tuning in the SALT codebase using Bayesian optimization with Gaussian Processes.

## Quick Start

### Basic Bayesian Optimization

```bash
cd salt/hyperparam_tuning

# Run Bayesian optimization (20 trials)
python bayesian_optimization.py \
    --config ../salt/configs/GN2.yaml \
    --trials 20 \
    --max-epochs 10 \
    --num-train 1000000

# Monitor progress
squeue -u $USER
tail -f logs/bayesian_optimization_results.json

# Analyze results using utility scripts
python src/utils/extract_top_results.py --log-dir logs
```

## Directory Structure

```
hyperparam_tuning/
├── bayesian_optimization.py          # Main Bayesian optimization script
├── hyperparameter_config.yaml        # Configuration template
├── BAYESIAN_OPTIMIZATION_GUIDE.md    # Detailed usage guide
├── src/
│   ├── core/
│   │   ├── bayesian_optimizer.py     # Core Bayesian optimization engine
│   │   └── gaussian_process.py       # Gaussian Process implementation
│   └── utils/
│       ├── extract_top_results.py    # Extract best results
│       ├── extract_all_results.py    # Extract all results
│       └── extract_hierarchical_results.py  # Hierarchical optimization results
```

## Core Components

### Main Scripts

| File | Description |
|------|-------------|
| `bayesian_optimization.py` | Main entry point for Bayesian optimization |
| `hyperparameter_config.yaml` | Configuration template with parameter bounds |
| `BAYESIAN_OPTIMIZATION_GUIDE.md` | Comprehensive usage documentation |

### Core Implementation

| File | Description |
|------|-------------|
| `src/core/bayesian_optimizer.py` | Bayesian optimization engine with acquisition functions |
| `src/core/gaussian_process.py` | Gaussian Process regression implementation |

### Utility Scripts

| File | Description |
|------|-------------|
| `src/utils/extract_top_results.py` | Extract and analyze top-performing configurations |
| `src/utils/extract_all_results.py` | Extract and analyze all trial results |
| `src/utils/extract_hierarchical_results.py` | Extract hierarchical optimization results |

## Why Bayesian Optimization?

**Traditional Grid Search Problems:**
- 4 parameters × 3 values = 81 trials
- Exponential growth with more parameters
- Wastes computational resources on poor combinations

**Bayesian Optimization Benefits:**
- Typically finds good parameters in 10-20 trials
- 10-100x more efficient than grid search
- Learns from previous trials to suggest better parameters
- Adapts search strategy based on observed performance

## Usage Examples

### Quick Testing (5 trials)
```bash
python bayesian_optimization.py \
    --config ../salt/configs/GN2.yaml \
    --trials 5 \
    --max-epochs 5 \
    --num-train 100000
```

### Thorough Search (50 trials)
```bash
python bayesian_optimization.py \
    --config ../salt/configs/GN2.yaml \
    --trials 50 \
    --max-epochs 15 \
    --num-train 2000000
```

### Custom Parameter Bounds
```bash
python bayesian_optimization.py \
    --config ../salt/configs/GN2.yaml \
    --trials 30 \
    --lr-bounds 1e-6 1e-3 \
    --batch-size-bounds 128 4096 \
    --weight-decay-bounds 1e-7 1e-2 \
    --alpha-bounds 0.0 1.0 \
    --m-bounds 2 5 \
    --ordering-loss-bounds 0.01 1.0
```

### Hierarchical Optimization for High-Dimensional Problems
```bash
python bayesian_optimization.py \
    --config ../salt/configs/GN2.yaml \
    --trials 30 \
    --hierarchical \
    --max-epochs 10
```

## Configuration

The `hyperparameter_config.yaml` file defines:
- Base configuration to inherit from
- Hyperparameter search space with bounds
- Training settings for optimization trials
- Output logging configuration
- SLURM job settings

Key supported parameters:
- Learning rate bounds
- Batch size bounds  
- Weight decay bounds
- Alpha parameter bounds
- MixtureOfGaussians parameters (m, ordering loss, regularization penalties)

## Results Analysis

After running optimization, analyze results using the utility scripts:

```bash
# Extract top performing configurations
python src/utils/extract_top_results.py --log-dir logs

# Extract all results for comprehensive analysis
python src/utils/extract_all_results.py --log-dir logs

# Extract hierarchical optimization results
python src/utils/extract_hierarchical_results.py --log-dir logs
```

## Advanced Features

### Multi-task Evaluation
The system supports evaluation across multiple tasks:
- **Classification Task** (track_type): Primary task
- **MixtureOfGaussians Task** (jet_pt_regression): Secondary task

### Hierarchical Optimization
For high-dimensional parameter spaces, use the `--hierarchical` flag to enable hierarchical Bayesian optimization that can handle complex search spaces more efficiently.

### SLURM Integration
The system automatically handles SLURM job submission and monitoring, with configurable resource requirements.

## Troubleshooting

### Jobs Not Starting
```bash
# Check SLURM queue status
sinfo -p GPU
squeue -u $USER
```

### No Results Found
```bash
# Check log directory
ls -la logs/
find logs -name "*.json"
```

### Poor Performance
- Increase number of trials
- Widen parameter bounds
- Check validation loss logging
- Consider hierarchical optimization for high-dimensional problems

## Documentation

- `BAYESIAN_OPTIMIZATION_GUIDE.md` - Detailed guide for Bayesian optimization usage
- `hyperparameter_config.yaml` - Configuration template with examples
- `src/core/` - Core implementation documentation in code comments

## Key Features

- **Bayesian Optimization**: Efficient hyperparameter search using Gaussian Processes
- **SLURM Integration**: Automatic job submission and monitoring
- **Hierarchical Optimization**: Support for high-dimensional search spaces
- **Multi-task Evaluation**: Configurable task weighting
- **Comprehensive Analysis**: Utility scripts for results extraction and analysis

## Getting Started

1. **Configure parameters** in `hyperparameter_config.yaml`
2. **Run optimization** with `bayesian_optimization.py`
3. **Monitor progress** using SLURM commands
4. **Extract results** using utility scripts
5. **Validate** best parameters with full training runs

The system provides a complete workflow for efficient hyperparameter optimization, significantly reducing the time and computational resources needed compared to traditional grid search methods. 