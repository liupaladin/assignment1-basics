"""
Training script for the Transformer LM (assignment "training_together" deliverable).

This file is a SCAFFOLD ONLY — every TODO below is something you need to figure out
and implement yourself. Nothing here should be pasted-in working logic; it's meant to
give you the shape of the script and point you at which of your own model_utils.py
functions/classes to wire together at each step.

Building blocks you've already implemented in cs336_basics/model_utils.py that you'll
need here: TransformerLM, AdamW, cross_entropy, gradient_clipping,
learning_rate_schedule, data_loading, save_checkpoint, load_checkpoint.
"""

import argparse

import numpy as np
import torch

from cs336_basics.model_utils import (
    AdamW,
    TransformerLM,
    cross_entropy,
    data_loading,
    gradient_clipping,
    learning_rate_schedule,
    load_checkpoint,
    save_checkpoint,
)


def parse_args():
    parser = argparse.ArgumentParser()

    # --- Model hyperparameters ---
    # TODO: add arguments for vocab_size, context_length, d_model, num_layers,
    # num_heads, d_ff, rope_theta. What are sensible defaults for a small
    # local test run vs. a real training run? Check the handout for suggested
    # configs (e.g. the TinyStories/GPT-2-small-scale setups it references).

    # --- Optimizer hyperparameters ---
    # TODO: add arguments for AdamW's lr, betas, eps, weight_decay, and for
    # gradient clipping's max_l2_norm.

    # --- LR schedule hyperparameters ---
    # TODO: add arguments matching learning_rate_schedule's signature
    # (max/min learning rate, warmup_iters, cosine_cycle_iters). How should
    # these relate to the total number of training iterations you pick?

    # --- Training loop control ---
    # TODO: add arguments for batch_size, total number of training iterations,
    # device, and random seed (for reproducibility).

    # --- Data paths ---
    # TODO: add arguments for the path to your tokenized training dataset and
    # validation dataset (as .npy / raw binary token-id arrays on disk).

    # --- Logging / checkpointing ---
    # TODO: add arguments for: how often (in iterations) to log train/val loss,
    # how often to save a checkpoint, and where to save checkpoints
    # (a directory or file path). Also decide: do you want an optional
    # --resume_from argument to continue training from an existing checkpoint?

    return parser.parse_args()


def load_dataset(path: str) -> np.ndarray:
    """
    TODO: memory-map the tokenized dataset from disk instead of loading it
    fully into RAM. Look at np.memmap's docs — what dtype should tokenized
    IDs be stored as, and what mode do you open the file in for reading?
    Why does memory-mapping matter here specifically (think about how large
    a real pretraining corpus is vs. how much RAM this machine has)?
    """
    raise NotImplementedError


def evaluate(model: torch.nn.Module, val_data: np.ndarray, args) -> float:
    """
    TODO: compute an average validation loss over some number of sampled
    batches from val_data. Think about:
      - what mode should the model be in during evaluation (train vs eval),
        and does that matter given the modules you've implemented so far?
      - should this function affect gradients / the computational graph?
      - how many batches is "enough" to get a reasonably stable estimate?
    """
    raise NotImplementedError


def main():
    args = parse_args()

    # TODO: set the random seed for reproducibility (torch, numpy, python's random
    # if you use it anywhere).

    # TODO: load train_data and val_data via load_dataset(...).
    x = load_dataset(args.train_data_path)
    # TODO: construct your TransformerLM with the parsed model hyperparameters,
    # placed on the correct device.
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)

    # TODO: construct your AdamW optimizer over model.parameters() with the
    # parsed optimizer hyperparameters.
    AdamW_optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    # TODO: decide the starting iteration. If args.resume_from is set, call
    # load_checkpoint(...) to restore model + optimizer state and get back
    # the iteration to resume from; otherwise start at iteration 0.
    if args.resume_from:
        start_iteration = load_checkpoint(args.resume_from, model, AdamW_optimizer)
    else:
        start_iteration = 0

    # --- Main training loop ---
    # TODO: for each iteration from start_iteration to the total number of
    for iteration in range(start_iteration, args.total_iterations):
        # iterations:
        #   1. sample a batch via data_loading(...)
        inputs, targets = data_loading(x, args.batch_size, args.context_length, args.device)    
        #   2. compute the learning rate for this iteration via
        #      learning_rate_schedule(...), and set it on the optimizer's
        #      param_groups (how do you update an already-constructed optimizer's
        #      learning rate for the next step?)
        lr_scheduled = learning_rate_schedule(iteration, args.max_lr, args.min_lr, args.warmup_iters, args.cosine_cycle_iters)
        for param_group in AdamW_optimizer.param_groups:
            param_group['lr'] = lr_scheduled
        #   3. zero gradients
        AdamW_optimizer.zero_grad()
        #   4. forward pass through the model, compute loss via cross_entropy(...)
        logits = model(inputs)
        loss = cross_entropy(logits, targets)
        #   5. backward pass
        loss.backward()
        #   6. clip gradients via gradient_clipping(...)
        gradient_clipping(model.parameters(), args.max_l2_norm)
        #   7. optimizer.step()
        AdamW_optimizer.step()
        #   8. periodically (per your logging_interval arg): evaluate on val_data
        #      and log train/val loss (console print, and/or wandb if you want
        #      the optional logging integration)
        eval_loss = evaluate(model, val_data, args)
        #   9. periodically (per your checkpoint_interval arg): save_checkpoint(...)
        if iteration % args.checkpoint_interval == 0:
            save_checkpoint(model, AdamW_optimizer, iteration, args.checkpoint_path)
    # TODO: after the loop, consider saving a final checkpoint.
    save_checkpoint(model, AdamW_optimizer, iteration, args.checkpoint_path)


if __name__ == "__main__":
    main()
