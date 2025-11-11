import librosa
import numpy as np
import torch

import torchcrepe


###############################################################################
# Probability sequence decoding methods
###############################################################################


def argmax(logits):
    """Sample observations by taking the argmax"""
    bins = logits.argmax(dim=1)

    # Convert to frequency in Hz
    return bins, torchcrepe.convert.bins_to_frequency(bins)


def weighted_argmax(logits):
    """Sample observations using weighted sum near the argmax"""
    # Find center of analysis window
    bins = logits.argmax(dim=1)

    # Find bounds of analysis window
    start = torch.max(torch.tensor(0, device=logits.device), bins - 4)
    end = torch.min(torch.tensor(logits.size(1), device=logits.device), bins + 5)

    # Mask out everything outside of window
    for batch in range(logits.size(0)):
        for time in range(logits.size(2)):
            logits[batch, :start[batch, time], time] = -float('inf')
            logits[batch, end[batch, time]:, time] = -float('inf')

    # Construct weights
    if not hasattr(weighted_argmax, 'weights'):
        weights = torchcrepe.convert.bins_to_cents(torch.arange(360))
        weighted_argmax.weights = weights[None, :, None]

    # Ensure devices are the same (no-op if they are)
    weighted_argmax.weights = weighted_argmax.weights.to(logits.device)

    # Convert to probabilities
    with torch.no_grad():
        probs = torch.sigmoid(logits)

    # Apply weights
    cents = (weighted_argmax.weights * probs).sum(dim=1) / probs.sum(dim=1)

    # Convert to frequency in Hz
    return bins, torchcrepe.convert.cents_to_frequency(cents)


def viterbi(logits):
    """Sample observations using viterbi decoding"""
    # Create viterbi transition matrix
    if not hasattr(viterbi, 'transition'):
        xx, yy = np.meshgrid(range(360), range(360))
        transition = np.maximum(12 - abs(xx - yy), 0)
        transition = transition / transition.sum(axis=1, keepdims=True)
        viterbi.transition = transition

    # Normalize logits
    with torch.no_grad():
        probs = torch.nn.functional.softmax(logits, dim=1)

    # Convert to numpy
    sequences = probs.cpu().numpy()

    # Perform viterbi decoding
    bins = np.array([
        librosa.sequence.viterbi(sequence, viterbi.transition).astype(np.int64)
        for sequence in sequences])

    # Convert to pytorch
    bins = torch.tensor(bins, device=probs.device)

    # Convert to frequency in Hz
    return bins, torchcrepe.convert.bins_to_frequency(bins)


def soft_argmax(logits, temperature=0.1):
    """
    Differentiable decoder using soft argmax (fully gradient-friendly).

    Computes a weighted average of pitch bins using softmax, maintaining
    gradients throughout the entire pipeline.

    Arguments:
        logits (torch.tensor [shape=(batch, 360, time)])
            The logits for each pitch bin from the network (after sigmoid in model)
        temperature (float)
            Temperature for softmax. Lower values make the distribution
            sharper (closer to hard argmax). Default: 0.1
            Note: Model outputs are after sigmoid, so they're in [0,1].
            We need a low temperature to get sharp peaks.

    Returns:
        bins (torch.tensor [shape=(batch, time)])
            Soft (fractional) bin indices (differentiable)
        frequency (torch.tensor [shape=(batch, time)])
            Predicted frequency in Hz (differentiable)
    """
    # Create bin indices: [0, 1, 2, ..., 359]
    # Reusing existing constant torchcrepe.PITCH_BINS
    bin_indices = torch.arange(
        torchcrepe.PITCH_BINS,
        dtype=logits.dtype,
        device=logits.device
    )[None, :, None]  # shape: (1, 360, 1)

    # Note: The model outputs are actually probabilities (after sigmoid)
    # not logits. So we need to work with them carefully.
    # Apply temperature scaling to sharpen the distribution
    weights = torch.nn.functional.softmax(logits / temperature, dim=1)

    # Compute weighted average (reusing pattern from weighted_argmax line 49)
    # This is differentiable: d/dx(sum(w_i * x_i)) where w_i = softmax(logits)
    soft_bins = (weights * bin_indices).sum(dim=1)  # shape: (batch, time)

    # Convert to frequency using differentiable conversion
    frequency = torchcrepe.convert.bins_to_frequency_diff(soft_bins)

    return soft_bins, frequency
