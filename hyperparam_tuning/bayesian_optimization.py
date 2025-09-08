#!/usr/bin/env python3
"""
Bayesian optimization for SALT hyperparameter tuning using scipy.

This script implements Bayesian optimization using Gaussian Process regression
and acquisition functions to efficiently search the hyperparameter space.
"""

import argparse
from bayesian_optimizer import BayesianOptimizer

# Try to import scikit-learn for GP, fallback to custom implementation
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available, using custom GP implementation")
    from gaussian_process import GaussianProcess



def main():
    parser = argparse.ArgumentParser(description='Bayesian optimization for SALT')
    parser.add_argument('--config', required=True, help='Base configuration file')
    parser.add_argument('--log-dir', default='logs', help='Log directory')
    parser.add_argument('--trials', type=int, default=20, help='Number of trials')
    parser.add_argument('--max-epochs', type=int, default=10, help='Maximum epochs per trial')
    parser.add_argument('--num-train', type=int, default=100000, help='Number of training samples')
    parser.add_argument('--num-val', type=int, default=100000, help='Number of validation samples')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU usage')
    parser.add_argument('--resume', action='store_true', help='Resume from previous results')
    parser.add_argument('--hierarchical', action='store_true', help='Use hierarchical optimization for high-dimensional problems')
    
    # Hyperparameter bounds (optional - only add if specified)
    parser.add_argument('--lr-bounds', nargs=2, type=float, 
                       help='Learning rate bounds (min max)')
    parser.add_argument('--batch-size-bounds', nargs=2, type=int, 
                       help='Batch size bounds (min max)')
    parser.add_argument('--weight-decay-bounds', nargs=2, type=float, 
                       help='Weight decay bounds (min max)')
    parser.add_argument('--alpha-bounds', nargs=2, type=float, 
                       help='Alpha bounds (min max)')
    
    # MixtureOfGaussians parameters
    parser.add_argument('--m-bounds', nargs=2, type=int, 
                       help='Number of Gaussians bounds (min max)')
    parser.add_argument('--ordering-loss-bounds', nargs=2, type=float, 
                       help='Ordering loss penalty bounds (min max)')
    parser.add_argument('--var-reg-bounds', nargs=2, type=float, 
                       help='Variance regularization penalty bounds (min max)')
    parser.add_argument('--weight-reg-bounds', nargs=2, type=float, 
                       help='Weight regularization penalty bounds (min max)')
    parser.add_argument('--weight-entropy-bounds', nargs=2, type=float, 
                       help='Weight entropy penalty bounds (min max)')
    
    # Gamma and Dropout parameters
    parser.add_argument('--gamma-bounds', nargs=2, type=float, 
                       help='Gamma bounds (min max)')
    parser.add_argument('--dropout-bounds', nargs=2, type=float, 
                       help='Dropout bounds (min max)')
    
    args = parser.parse_args()
    
    # Initialize optimizer
    optimizer = BayesianOptimizer(args.config, args.log_dir)
    
    # Add parameters only if bounds are specified
    if args.lr_bounds is not None:
        optimizer.add_parameter('learning_rate', args.lr_bounds, 'model.lrs_config.max')
    if args.batch_size_bounds is not None:
        optimizer.add_parameter('batch_size', args.batch_size_bounds, 'data.batch_size')
    if args.weight_decay_bounds is not None:
        optimizer.add_parameter('weight_decay', args.weight_decay_bounds, 'model.lrs_config.weight_decay')
    if args.alpha_bounds is not None:
        optimizer.add_parameter('alpha', args.alpha_bounds, 'model.alpha')
    
    # Add MixtureOfGaussians parameters if specified
    if args.m_bounds:
        optimizer.add_parameter('m', args.m_bounds, 'm')
    if args.ordering_loss_bounds:
        optimizer.add_parameter('ordering_loss_penalty', args.ordering_loss_bounds, 'ordering_loss_penalty')
    if args.var_reg_bounds:
        optimizer.add_parameter('var_reg_penalty', args.var_reg_bounds, 'var_reg_penalty')
    if args.weight_reg_bounds:
        optimizer.add_parameter('weight_reg_penalty', args.weight_reg_bounds, 'weight_reg_penalty')
    if args.weight_entropy_bounds:
        optimizer.add_parameter('weight_entropy_penalty', args.weight_entropy_bounds, 'weight_entropy_penalty')
    
    # Add Gamma and Dropout parameters if specified
    if args.gamma_bounds:
        optimizer.add_parameter('gamma', args.gamma_bounds, 'gamma')
    if args.dropout_bounds:
        optimizer.add_parameter('dropout', args.dropout_bounds, 'dropout')
    
    # Run optimization
    if args.hierarchical:
        results = optimizer.optimize_hierarchical(
            n_trials=args.trials,
            max_epochs=args.max_epochs,
            num_train=args.num_train,
            num_val=args.num_val,
            gpu=not args.no_gpu,
            resume=args.resume
        )
    else:
        results = optimizer.optimize(
            n_trials=args.trials,
            max_epochs=args.max_epochs,
            num_train=args.num_train,
            num_val=args.num_val,
            gpu=not args.no_gpu,
            resume=args.resume
        )
    
    # Print final results
    print("\n" + "="*50)
    print("BAYESIAN OPTIMIZATION COMPLETED")
    print("="*50)
    if results['best_params'] is not None:
        print(f"Best validation loss: {results['best_value']:.6f}")
        print("Best parameters:")
        for name, value in zip(results['param_names'], results['best_params']):
            print(f"  {name}: {value}")
    else:
        print("No successful trials completed - no best parameters found")
    print(f"Results saved to {args.log_dir}/bayesian_optimization_results.json")

if __name__ == '__main__':
    main()