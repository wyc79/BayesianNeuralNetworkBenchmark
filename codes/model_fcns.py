import os
import copy
import math
import torch

import tqdm
import json
import time
import shutil
import tempfile
import warnings
import numpy as np
import torch.nn as nn
import torchbnn as bnn
import matplotlib.pyplot as plt

from contextlib import contextmanager
from torch import autograd
from torchhk import transform_model
# from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler, Subset
from torchvision.models import resnet50, ResNet50_Weights, inception_v3
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

# Fixed input sizes per run -> let cuDNN autotune the fastest conv kernels.
torch.backends.cudnn.benchmark = True

# __all__ = ["train", "param_summary", "validate", "build_net", "save_net", "load_net", "select_hyper"]

######
# Building and saving net
# general set up:
# Modes are ordered by increasing Bayesian coverage:
# if bayesian or bayes = 0: non-Bayesian (frequentist)
# if bayesian or bayes = 1: only the final FC (classifier head)
# if bayesian or bayes = 2: only Conv2d (features); Linear + BatchNorm deterministic
# if bayesian or bayes = 3: Conv2d + Linear; BatchNorm deterministic
# if bayesian or bayes = 4: fully Bayesian (Conv2d + Linear + BatchNorm)
#####
net_structure = resnet50  # backbone

def build_net(bayesian=0, weights='DEFAULT', num_classes=2, inplace=False, pretrained_prior=False,
              prior_sigma="empirical", bn_prior_sigma=1.0, bn_prior_mu=1.0,
              posterior_init_scale=1.0, bn_posterior_sigma=0.01, last_k_blocks=None):
    """prior_sigma sets the Gaussian prior std for Bayesian Conv2d/Linear weights.
    Pass a float for a single global value, or a string for a per-layer scale:
      * "empirical" (default): each layer's prior std = std of its weight_mu --
        matches the actual weight scale. Only meaningful when weights are
        pretrained (with weights=None the weights are a random init, so this is
        just that random init's std); see set_empirical_prior_sigma.
      * "fan_in": He-style sqrt(2/fan_in) -- a theoretical proxy that only equals
        the weight std at initialization; see set_fan_in_prior_sigma.
    bn_prior_sigma is the (separate, typically looser) std for Bayesian BatchNorm
    in the fully-Bayesian mode. Pass prior_sigma=0.1 to restore the original
    fixed-prior behavior.

    last_k_blocks selects the DEPTH-ordered ladder instead of the layer-type modes:
    the last k residual blocks plus the head become Bayesian and everything earlier
    stays deterministic (see to_bnn_last_k_blocks). It overrides `bayesian` for
    structure; `bayesian == 4` is still read, to decide whether BatchNorm's affine
    parameters go Bayesian too. last_k_blocks=0 reproduces mode 1.

    posterior_init_scale / bn_posterior_sigma control the VARIATIONAL POSTERIOR
    scale, which is a separate quantity from the prior and must be set explicitly
    -- see set_posterior_sigma. (Before this was added, torchbnn silently tied
    the posterior scale to the construction-time prior placeholder, so every
    prior setting produced the same posterior.)"""
    str_prior = isinstance(prior_sigma, str)
    # Construction-time placeholder: torchbnn needs *a* prior_sigma to build the
    # layer, and its reset_parameters seeds weight_log_sigma from it. Both are
    # overwritten below -- the prior by set_*_prior_sigma (string priors only),
    # the posterior by set_posterior_sigma (always).
    ps = 0.1 if str_prior else prior_sigma
    net = net_structure(weights=weights)
    net.fc = nn.Sequential(nn.Linear(net.fc.in_features, num_classes), nn.LogSoftmax(1))
    if last_k_blocks is not None:
        net = to_bnn_last_k_blocks(net, last_k_blocks, inplace=inplace,
                                   pretrained_prior=pretrained_prior, prior_sigma=ps,
                                   include_head=True, bayes_bn=(bayesian == 4),
                                   bn_prior_sigma=bn_prior_sigma, bn_prior_mu=bn_prior_mu)
    elif bayesian == 1:
        net = to_bnn_partial(net, inplace=inplace, pretrained_prior=pretrained_prior, prior_sigma=ps)
    elif bayesian == 2:
        net = to_bnn_conv_only(net, inplace=inplace, pretrained_prior=pretrained_prior, prior_sigma=ps)
    elif bayesian == 3:
        net = to_bnn_no_bn(net, inplace=inplace, pretrained_prior=pretrained_prior, prior_sigma=ps)
    elif bayesian == 4:
        net = to_bnn(net, inplace=inplace, pretrained_prior=pretrained_prior,
                     prior_sigma=ps, bn_prior_sigma=bn_prior_sigma, bn_prior_mu=bn_prior_mu)
    is_bayes = (last_k_blocks is not None) or bayesian in (1, 2, 3, 4)
    # Runs after the transforms (and thus after set_pretrained_prior, called
    # inside them) by design: the per-layer sigma override must win over the
    # construction-time scalar without disturbing the prior-mean buffers.
    if str_prior and is_bayes:
        if prior_sigma == "empirical":
            net = set_empirical_prior_sigma(net)
        elif prior_sigma == "fan_in":
            net = set_fan_in_prior_sigma(net)
        else:
            raise ValueError(f"prior_sigma string must be 'empirical' or 'fan_in', got {prior_sigma!r}")
    # The posterior scale is NOT the prior scale. Must run last, after every prior
    # setter, so it is never clobbered.
    if is_bayes:
        net = set_posterior_sigma(net, scale=posterior_init_scale, bn_sigma=bn_posterior_sigma)
    return net, weights

def save_net(net, path):
    torch.save(net.state_dict(), path)
    print(f"Model saved to {path}")

def load_net(path, bayesian=0, weights='DEFAULT', num_classes=2, inplace=False, pretrained_prior=False,
             prior_sigma="empirical", bn_prior_sigma=1.0,
             posterior_init_scale=1.0, bn_posterior_sigma=0.01, last_k_blocks=None):
    # weight_log_sigma IS in state_dict (it is a Parameter), so the posterior init
    # here is immediately overwritten by load_state_dict. prior_sigma is NOT
    # (plain attribute) -- that is why it must be reconstructed.
    net, _ = build_net(bayesian=bayesian, weights=weights, num_classes=num_classes,
                       inplace=inplace, pretrained_prior=pretrained_prior,
                       prior_sigma=prior_sigma, bn_prior_sigma=bn_prior_sigma,
                       posterior_init_scale=posterior_init_scale,
                       bn_posterior_sigma=bn_posterior_sigma, last_k_blocks=last_k_blocks)
    map_location = None if torch.cuda.is_available() else torch.device("cpu")
    net.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))
    return net

def to_bnn(net, inplace=False, pretrained_prior=False, prior_sigma=0.1, bn_prior_sigma=1.0,
           bn_prior_mu=1.0):
    # bn_prior_mu: BatchNorm's gamma initialises at 1.0, so 1.0 is the prior mean that
    # says "expect no rescaling". This was previously hardcoded to 1.25, which nothing
    # in the code or the manuscript explains. Pass bn_prior_mu=1.25 to reproduce the
    # submitted runs.
    net = transform_model(net, nn.Conv2d, bnn.BayesConv2d, inplace=inplace,
                args={"prior_mu":0, "prior_sigma":prior_sigma, "in_channels" : ".in_channels",
                      "out_channels" : ".out_channels", "kernel_size" : ".kernel_size",
                      "stride" : ".stride", "padding" : ".padding", "bias":".bias"
                     },
                attrs={"weight_mu" : ".weight"})
    net = transform_model(net, nn.Linear, bnn.BayesLinear, inplace=inplace,
            args={"prior_mu":0, "prior_sigma":prior_sigma, "in_features" : ".in_features",
                  "out_features" : ".out_features", "bias":".bias"
                 },
            attrs={"weight_mu" : ".weight"})
    net = transform_model(net, nn.BatchNorm2d, bnn.BayesBatchNorm2d, inplace=inplace,
            args={"prior_mu": bn_prior_mu, "prior_sigma": bn_prior_sigma, "num_features" : ".num_features",
                  "eps": ".eps", "momentum": ".momentum", "affine": ".affine",
                  "track_running_stats": ".track_running_stats"
                },
            attrs={"weight_mu" : ".weight"})
    if pretrained_prior:
        net = set_pretrained_prior(net)
    return net


def to_bnn_partial(net, inplace=False, pretrained_prior=False, prior_sigma=0.1):
    net = transform_model(net, nn.Linear, bnn.BayesLinear, inplace=inplace,
            args={"prior_mu":0, "prior_sigma":prior_sigma, "in_features" : ".in_features",
                  "out_features" : ".out_features", "bias":".bias"
                 },
            attrs={"weight_mu" : ".weight"})
    if pretrained_prior:
        net = set_pretrained_prior(net)
    return net


def to_bnn_conv_only(net, inplace=False, pretrained_prior=False, prior_sigma=0.1):
    """Make only Conv2d layers Bayesian; leave Linear and BatchNorm2d deterministic.

    The classifier head stays deterministic, but the model is still a proper
    Bayesian model: stochastic conv features propagate forward, so MC sampling
    over forward passes still yields a predictive distribution. Pairs with the
    FC-only mode (bayesian=1) to separate uncertainty in feature extraction from
    uncertainty in the classifier head.
    """
    net = transform_model(net, nn.Conv2d, bnn.BayesConv2d, inplace=inplace,
                args={"prior_mu":0, "prior_sigma":prior_sigma, "in_channels" : ".in_channels",
                      "out_channels" : ".out_channels", "kernel_size" : ".kernel_size",
                      "stride" : ".stride", "padding" : ".padding", "bias":".bias"
                     },
                attrs={"weight_mu" : ".weight"})
    if pretrained_prior:
        net = set_pretrained_prior(net)
    return net


def to_bnn_no_bn(net, inplace=False, pretrained_prior=False, prior_sigma=0.1):
    """Make Conv2d and Linear layers Bayesian while leaving BatchNorm2d
    deterministic. Same as to_bnn() but without the BatchNorm2d -> BayesBatchNorm2d
    transform, which keeps BN's running statistics deterministic and tends to
    improve training stability."""
    net = transform_model(net, nn.Conv2d, bnn.BayesConv2d, inplace=inplace,
                args={"prior_mu":0, "prior_sigma":prior_sigma, "in_channels" : ".in_channels",
                      "out_channels" : ".out_channels", "kernel_size" : ".kernel_size",
                      "stride" : ".stride", "padding" : ".padding", "bias":".bias"
                     },
                attrs={"weight_mu" : ".weight"})
    net = transform_model(net, nn.Linear, bnn.BayesLinear, inplace=inplace,
            args={"prior_mu":0, "prior_sigma":prior_sigma, "in_features" : ".in_features",
                  "out_features" : ".out_features", "bias":".bias"
                 },
            attrs={"weight_mu" : ".weight"})
    if pretrained_prior:
        net = set_pretrained_prior(net)
    return net


def _residual_blocks(net):
    """Every residual block in the backbone, in DEPTH ORDER (input side first).

    Returns [(parent_sequential, child_name, dotted_path), ...]. ResNet-50 gives 16
    blocks: layer1 x3, layer2 x4, layer3 x6, layer4 x3.
    """
    blocks = []
    for lname in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(net, lname, None)
        if layer is None:
            continue
        for cname, _child in layer.named_children():
            blocks.append((layer, cname, f"{lname}.{cname}"))
    return blocks


def to_bnn_last_k_blocks(net, k, inplace=False, pretrained_prior=False, prior_sigma=0.1,
                         include_head=True, bayes_bn=False, bn_prior_sigma=1.0,
                         bn_prior_mu=1.0):
    """Make the LAST k residual blocks Bayesian (plus the classifier head by default),
    leaving everything earlier deterministic. Coverage is ordered by DEPTH, not by
    layer type.

    Why this exists: modes 0-4 vary coverage by layer TYPE, and by parameter count
    that ladder is really two rungs -- mode 1 is ~4k probabilistic parameters while
    modes 2/3/4 are all ~23M and differ by under 1%. A 4000x gap, then three rungs
    stacked on top of each other, so the ladder cannot answer "how much Bayesian
    coverage is needed". Depth-ordered variants interpolate: k=0 (head only) IS
    mode 1, and k grows the probabilistic fraction smoothly toward mode 3.
    Reviewer 2 asked for exactly this (final block, final two blocks, head +
    penultimate).

    include_head keeps the ladder NESTED -- each k is a strict superset of k-1, and
    k=0 reproduces to_bnn_partial. Set it False only to separate block coverage from
    head coverage.

    bayes_bn=False leaves BatchNorm's affine parameters deterministic (mode-3
    semantics) so that DEPTH is the only thing varying across the ladder. This does
    NOT make BatchNorm safe: any k >= 1 puts a stochastic conv upstream of BN, so
    the running statistics are invalid and inference must use the per-sample path.
    _has_bayes_backbone detects that, and mc_predict / validate handle it.
    """
    net = net if inplace else copy.deepcopy(net)
    blocks = _residual_blocks(net)
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= len(blocks):
        raise ValueError(f"k must be an int in [0, {len(blocks)}] for this backbone, got {k!r}")

    conv_args = {"prior_mu": 0, "prior_sigma": prior_sigma, "in_channels": ".in_channels",
                 "out_channels": ".out_channels", "kernel_size": ".kernel_size",
                 "stride": ".stride", "padding": ".padding", "bias": ".bias"}
    bn_args = {"prior_mu": bn_prior_mu, "prior_sigma": bn_prior_sigma,
               "num_features": ".num_features", "eps": ".eps", "momentum": ".momentum",
               "affine": ".affine", "track_running_stats": ".track_running_stats"}
    lin_args = {"prior_mu": 0, "prior_sigma": prior_sigma, "in_features": ".in_features",
                "out_features": ".out_features", "bias": ".bias"}
    attrs = {"weight_mu": ".weight"}

    selected = blocks[len(blocks) - k:] if k else []
    for parent, cname, _path in selected:
        block = getattr(parent, cname)
        block = transform_model(block, nn.Conv2d, bnn.BayesConv2d,
                                args=conv_args, attrs=attrs, inplace=True, _warn=False)
        if bayes_bn:
            block = transform_model(block, nn.BatchNorm2d, bnn.BayesBatchNorm2d,
                                    args=bn_args, attrs=attrs, inplace=True, _warn=False)
        setattr(parent, cname, block)

    if include_head:
        net.fc = transform_model(net.fc, nn.Linear, bnn.BayesLinear,
                                 args=lin_args, attrs=attrs, inplace=True, _warn=False)
    if pretrained_prior:
        net = set_pretrained_prior(net)
    return net


def bayes_param_count(net):
    """Number of PROBABILISTIC parameters (those carrying a weight_log_sigma), so the
    depth ladder can be reported by coverage fraction rather than by mode label."""
    n = 0
    for m in net.modules():
        if hasattr(m, "weight_log_sigma"):
            n += m.weight_mu.numel()
            if getattr(m, "bias_log_sigma", None) is not None:
                n += m.bias_mu.numel()
    return n


def set_pretrained_prior(net):
    """Use each Bayesian layer's pretrained weights as the prior mean.

    After to_bnn / to_bnn_partial, weight_mu already holds the pretrained
    weights (copied via attrs={"weight_mu": ".weight"}). This captures a fixed,
    detached copy of those values and registers them as buffers so that:
      * .to(device)/.cuda() move the prior with the model (torchbnn's scalar
        prior_mu is a plain attribute and would NOT move), and
      * the prior does not drift / share storage with the trainable weight_mu.

    The classifier head (net.fc) is a freshly-initialized 2-class layer, NOT a
    pretrained one, so anchoring its prior to that random init would be
    meaningless. The head instead gets a zero prior mean (standard N(0, sigma)),
    while the genuinely-pretrained backbone is anchored to its ImageNet weights.

    The per-parameter means live in `weight_prior_mu` / `bias_prior_mu` (the
    weight and bias have different shapes, so they need separate priors -- this
    is why torchbnn's single shared scalar prior_mu cannot be reused here).
    prior_sigma stays the scalar set at construction (via m.prior_log_sigma).

    Buffers are persistent, so they are saved in state_dict. Reload with
    pretrained_prior=True (build_net/load_net) so the keys exist before
    load_state_dict overwrites them with the original saved prior.
    """
    head_ids = {id(m) for m in net.fc.modules()} if hasattr(net, "fc") else set()
    bayes_types = (bnn.BayesConv2d, bnn.BayesLinear, bnn.BayesBatchNorm2d)
    for m in net.modules():
        if isinstance(m, bayes_types):
            # backbone -> anchor to pretrained weights; head -> zero prior mean
            head = id(m) in head_ids
            w_prior = torch.zeros_like(m.weight_mu) if head else m.weight_mu.detach().clone()
            m.register_buffer("weight_prior_mu", w_prior)
            if getattr(m, "bias_mu", None) is not None:
                b_prior = torch.zeros_like(m.bias_mu) if head else m.bias_mu.detach().clone()
                m.register_buffer("bias_prior_mu", b_prior)
    return net


def set_empirical_prior_sigma(net, floor=1e-6):
    """Set each Bayesian Conv2d/Linear layer's prior std to the empirical std of
    that layer's weights (weight_mu, which holds the pretrained weights right
    after to_bnn*). This matches each layer's actual learned weight scale exactly
    -- more faithful than a theoretical fan_in proxy for a pretrained network.
    BatchNorm priors are left unchanged. `floor` guards against a degenerate
    zero-std layer producing log(0).

    Like set_fan_in_prior_sigma, the prior std is a plain attribute (not a
    buffer) and is not saved in state_dict, so pass prior_sigma="empirical" to
    load_net to reconstruct the same per-layer priors before load_state_dict.
    """
    bayes_types = (bnn.BayesConv2d, bnn.BayesLinear)
    for m in net.modules():
        if isinstance(m, bayes_types):
            sigma = max(m.weight_mu.detach().std().item(), floor)
            m.prior_sigma = sigma
            m.prior_log_sigma = math.log(sigma)
    return net


def set_fan_in_prior_sigma(net, gain=2.0):
    """Set each Bayesian Conv2d/Linear layer's prior std to sqrt(gain/fan_in)
    (He scale) instead of one global value, so the prior matches each layer's
    natural weight magnitude. fan_in is read from weight_mu (= in_channels*kh*kw
    for conv, in_features for linear). BatchNorm priors are left unchanged.

    torchbnn stores the prior std as a plain attribute (prior_sigma /
    prior_log_sigma), NOT a buffer, so it is not saved in state_dict. To reload a
    model built this way, pass prior_sigma="fan_in" to load_net so the same
    per-layer priors are reconstructed before load_state_dict.
    """
    bayes_types = (bnn.BayesConv2d, bnn.BayesLinear)
    for m in net.modules():
        if isinstance(m, bayes_types):
            fan_in = m.weight_mu[0].numel()        # in*kh*kw (conv) or in_features (linear)
            sigma = math.sqrt(gain / fan_in)
            m.prior_sigma = sigma
            m.prior_log_sigma = math.log(sigma)
    return net


def set_posterior_sigma(net, scale=1.0, bn_sigma=0.01, floor=1e-8):
    """Initialise the VARIATIONAL POSTERIOR scale (weight_log_sigma) per layer from
    that layer's own weight scale, independently of the prior.

    Why this exists: torchbnn's reset_parameters does
        weight_log_sigma.data.fill_(prior_log_sigma)
    so the posterior scale is silently inherited from whatever prior_sigma the
    layer was CONSTRUCTED with, and nothing ever reassigns it. Adjusting the prior
    afterwards (set_empirical_prior_sigma / set_fan_in_prior_sigma) writes only
    prior_sigma / prior_log_sigma and leaves the posterior at the construction-time
    placeholder. The consequence, measured: eight distinct prior settings produced
    exactly ONE distinct posterior -- i.e. the prior sweep was a no-op.

    BatchNorm gets an explicit SMALL sigma (bn_sigma) rather than its weight std:
    std(gamma) across channels (~0.5) measures channel-to-channel VARIATION, not
    uncertainty about each gamma, and gamma is centred near 1.0 -- so seeding the
    posterior from it puts O(1) noise on an O(1) parameter and flips gamma's sign
    on a few percent of draws.

    scale multiplies the per-layer sigma (posterior_init_scale); sweeping it is the
    posterior sensitivity analysis.
    """
    for m in net.modules():
        if not hasattr(m, "weight_log_sigma"):
            continue
        is_bn = m.__class__.__name__.endswith("BatchNorm2d")
        s = bn_sigma if is_bn else max(m.weight_mu.detach().std().item(), floor)
        s = max(s * scale, floor)
        with torch.no_grad():
            m.weight_log_sigma.fill_(math.log(s))
            if getattr(m, "bias_log_sigma", None) is not None:
                m.bias_log_sigma.fill_(math.log(s))
    return net


def _has_pretrained_prior(net):
    return any(hasattr(m, "weight_prior_mu") for m in net.modules())


def kl_to_pretrained(net, reduction="mean", last_layer_only=False):
    """KL(posterior || prior) using pretrained weights as the prior mean.

    Mirrors torchbnn's BKLLoss but reads the per-parameter prior means stored as
    buffers by set_pretrained_prior(). Unlike torchbnn, the weight and bias use
    their own prior tensors, so tensor-valued priors work for layers whose
    weight and bias shapes differ (e.g. the final nn.Linear).

    Note: last_layer_only here returns the last Bayesian layer's weight+bias KL
    (torchbnn returns only the last computed term, i.e. the bias alone).
    """
    def _kl(mu, log_sigma, prior_mu, prior_log_sigma):
        return (prior_log_sigma - log_sigma
                + (torch.exp(log_sigma) ** 2 + (mu - prior_mu) ** 2)
                  / (2 * math.exp(prior_log_sigma) ** 2) - 0.5).sum()

    kl_sum = 0.0
    n = 0
    last = None
    for m in net.modules():
        if hasattr(m, "weight_prior_mu"):
            k = _kl(m.weight_mu, m.weight_log_sigma, m.weight_prior_mu, m.prior_log_sigma)
            kl_sum = kl_sum + k
            n += m.weight_mu.numel()
            last = k
            if hasattr(m, "bias_prior_mu"):
                kb = _kl(m.bias_mu, m.bias_log_sigma, m.bias_prior_mu, m.prior_log_sigma)
                kl_sum = kl_sum + kb
                n += m.bias_mu.numel()
                last = last + kb

    if last is None:
        return torch.zeros(1, device=next(net.parameters()).device)
    if last_layer_only:
        return last
    if reduction == "mean":
        return kl_sum / n
    elif reduction == "sum":
        return kl_sum
    raise ValueError(f"Unknown reduction: {reduction}")


def param_summary(model, reqs = ["weight", "bn"], output = False):
    """
    produce a summary of models
    model
    reqs: requirements in array of strings
    use 'weight_mu' for bayesian
    """
    all_means = []
    all_vars = []
    for name, param in model.named_parameters():
        if param.requires_grad and all(r in name for r in reqs):
            all_means += [torch.mean(param.data).item()]
            all_vars += [torch.var(param.data).item()]
    if output:
        return np.array(all_means), np.array(all_vars)
    else:
        print(f"Summarized {reqs}")
        print(f"mean of Mean: {np.mean(all_means):.6f}; var. of Mean: {np.var(all_means):.6f}")
        print(f"mean of Variance: {np.mean(all_vars):.6f}; var. of Variance: {np.var(all_vars):.6f}")

######
# training and validating the model
#####


def loss_fcn_train(bayes, model, pred, y, num_classes, kl_portion=0.1):
    """(1 - lambda) * NLL + lambda * KL(q(w) || p(w)), a scaled ELBO.

    The KL covers the WHOLE network with a mean (per-parameter) reduction. It was
    previously computed with last_layer_only=True, which returned an unnormalised
    SUM over one layer's ~4k parameters: ~4000x oversized, covering a single layer,
    and not an ELBO -- and lambda did not mean the same thing across modes, since
    which layer is "last" depends on module iteration order.

    For a deterministic model there is no weight posterior, so the KL term is
    vacuous and the objective is plain NLL. (The old code used
    nn.KLDivLoss(log_softmax(pred), one_hot), which is algebraically IDENTICAL to
    NLLLoss for a one-hot target -- verified to 1e-12 -- so
    (1-lambda)*NLL + lambda*KLDiv == NLL and lambda had no effect on mode 0. It is
    dropped rather than left in, because a live-looking search dimension that does
    nothing wasted 1 of 4 BO dimensions on the BASELINE only.)
    """
    nll = nn.NLLLoss()
    if not bayes:
        return nll(pred, y)
    if _has_pretrained_prior(model):
        kl = kl_to_pretrained(model, reduction="mean", last_layer_only=False)
    else:
        kl = bnn.modules.loss.BKLLoss(reduction="mean", last_layer_only=False)(model)
    return (1 - kl_portion) * nll(pred, y) + kl_portion * kl


def effective_kl_weight(kl_portion, n_train, n_stochastic):
    """lambda_eff = p N / ((1 - p) n): the multiplier on the dataset-scaled KL (KL_sum / N).

    loss_fcn_train minimises (1-p) NLL + p KL_sum/n with a per-parameter mean KL. Dividing by
    (1-p) gives NLL + lambda_eff * KL_sum/N, the form used in the tempering literature
    (lambda_eff = 1 is the untempered ELBO). Reported per variant in Table 1 for R1-7.
    n_train = training images used (N); n_stochastic = bayes_param_count (n). Mode 0 (no
    stochastic parameters) returns 0."""
    p = float(kl_portion)
    if not 0.0 <= p < 1.0:
        raise ValueError(f"kl_portion must be in [0, 1): got {p}")
    if n_stochastic == 0 or p == 0.0:
        return 0.0
    return p * n_train / ((1.0 - p) * n_stochastic)


def get_loader(dataset, batch_size, class_weight=None, **kwargs):
    n = len(dataset)
    # Read labels directly instead of iterating the dataset, which would run the
    # full (expensive) transform pipeline on every image just to get the label.
    if hasattr(dataset, "indices"):              # Subset from random_split
        targets = np.asarray(dataset.dataset.targets)[dataset.indices]
    else:                                        # ImageFolder / dataset with .targets
        targets = np.asarray(dataset.targets)
    if class_weight is None:
        _, count = np.unique(targets, return_counts=True)
        class_weight = 1/count
    sample_weights = np.asarray(class_weight)[targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=n, replacement=True)
    kwargs.setdefault("pin_memory", torch.cuda.is_available())
    # Keep workers alive across epochs (train loops many epochs over this loader);
    # only valid when num_workers > 0, else DataLoader raises. prefetch_factor lets
    # each worker stage batches ahead so the GPU isn't starved by the CPU-side
    # transform pipeline (CLAHE/augmentations).
    if kwargs.get("num_workers", 0) > 0:
        kwargs.setdefault("persistent_workers", True)
        kwargs.setdefault("prefetch_factor", 4)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, **kwargs)
    return loader

def validate(model, val_loader, device, val_iter=1, progress=False, return_all=False,
             calib_loader=None, calib_batches=2):
    """Score `model` on val_loader, averaging over val_iter stochastic passes.

    calib_loader: for a model with a Bayesian BACKBONE (modes 2/3/4), BatchNorm's
    stored statistics are invalid (see the note above _is_bn) and eval() scores the
    model at the chance floor. validate() is what Bayesian optimisation scores on AND
    what checkpoint selection uses, so without this those modes were being selected
    on a degenerate metric -- BO was optimising a flat landscape. With a calib_loader
    each pass freezes one weight draw and recalibrates BN for it. calib_batches is
    kept small here (2, vs 4 in mc_predict) because validate() runs every epoch;
    the model state is always restored.
    """
    model.to(device)
    # reduction="sum" makes val_loss invariant to batch size (sum of per-sample
    # NLL), matching the old batch_size=1 magnitude.
    nll = nn.NLLLoss(reduction="sum")
    needs_bn_fix = _has_bayes_backbone(model) and calib_loader is not None

    def single_val():
        val_loss = 0.0
        val_correct = 0
        targets = []
        outputs = []
        with torch.no_grad():
            for _, data in enumerate(val_loader):
                # send the input to the device
                (x, y) = data
                (x, y) = (x.to(device), y.to(device))
                with _eval_autocast(device):
                    pred = model(x)
                pred = pred.float()
                loss = nll(pred, y)
                val_correct += (pred.argmax(1) == y).type(torch.float).sum().item()
                val_loss += loss.item()
                targets.append(y.cpu())
                outputs.append(pred.argmax(1).cpu())
        outputs = np.concatenate(outputs)
        targets = np.concatenate(targets)
        f1 = f1_score(outputs, targets, average='binary')
        return val_loss, val_correct/len(val_loader.dataset), f1

    all_loss = []; all_acc = []; all_f1 = []
    enumerator = tqdm.tqdm(range(int(val_iter))) if progress else range(int(val_iter))

    bn_state = _bn_snapshot(model) if needs_bn_fix else None
    was_training = model.training
    try:
        for _ in enumerator:
            if needs_bn_fix:
                with _frozen_draw(model):
                    _calibrate_bn_for_draw(model, calib_loader, device, calib_batches)
                    val_loss, val_acc, val_f1 = single_val()
            else:
                model.eval()
                val_loss, val_acc, val_f1 = single_val()
            all_loss += [val_loss]; all_acc += [val_acc]; all_f1 += [val_f1]
    finally:
        if bn_state is not None:
            _bn_restore(model, bn_state)
        model.train(was_training)

    val_loss=np.mean(all_loss); val_acc=np.mean(all_acc); val_f1=np.mean(all_f1)
    if return_all:
        return all_loss, all_acc, all_f1
    return val_loss, val_acc, val_f1

def train(bayes, model, device, init_lr, epochs, verbose, optimizer, train_loader, \
    num_classes, val_loader=None, best_path=None, inplace=False, output=True, \
    kl_portion=0.1, val_iter=1, prior_sigma="empirical", bn_prior_sigma=1.0,
    history_path=None, val_every=1, patience=None, min_delta=0.0, diverge_factor=3.0,
    resume_path=None, ckpt_every=1, calib_batches=2):
    # calib_batches: for a Bayesian BACKBONE (modes 2/3/4) every validate() call
    # recalibrates BatchNorm per weight draw, using batches from train_loader. Without
    # it validate() scores those modes at the chance floor -- and validate() is what
    # checkpoint selection and Bayesian optimisation both read. See _is_bn's note.
    #
    # val_every: validate only every Nth epoch (plus always the last one) to cut
    # validation cost during the search. val_every=1 -> every epoch (default).
    #
    # Early stopping (PLATEAU + DIVERGENCE): if patience is not None, training stops
    # when val_loss has essentially STOPPED CHANGING -- |relative change vs the previous
    # validated epoch| < min_delta -- for `patience` consecutive validated epochs. This
    # is convergence detection, NOT "no improvement": a still-improving OR a worsening
    # val_loss is not a plateau, so neither triggers a stop (7 -> 10 is a big change, so
    # it does NOT count). Relative (not absolute) change because val_loss magnitude
    # varies across modes. (An earlier version of this comment said the KL term makes
    # fully-Bayesian val_loss "orders larger" -- it does not: validate() computes NLL
    # only, no KL term.) Because a merely-worsening loss won't stop it, a
    # separate DIVERGENCE guard stops any run whose val_loss stays > diverge_factor x the
    # best-so-far for `patience` evals, so a blowing-up run still ends instead of running
    # to `epochs`. patience=None -> never stop early (runs the full `epochs`). Only
    # validated epochs count (matters when val_every > 1). The best checkpoint is saved
    # whenever val_loss improves, so stopping early never loses the best model.
    min_val_loss = np.inf
    best_acc = 0
    best_f1 = 0
    pretrained_prior = _has_pretrained_prior(model)
    # The training data is the calibration source for per-sample BN. None for a
    # deterministic backbone, where the stored BN statistics are valid and validate()
    # takes the ordinary eval() path.
    calib_loader = train_loader if _has_bayes_backbone(model) else None
    # resume_path (full training state: model+optimizer+epoch) takes precedence over the
    # best_path warm-start, so skip the warm-start when a resume checkpoint exists.
    _resuming = (resume_path is not None) and os.path.exists(resume_path)
    if (not _resuming) and (best_path is not None) and (os.path.exists(best_path)):
        print(f"[INFO] Loading best model stored at {best_path}")
        if inplace:
            model = load_net(best_path, bayesian=bayes, num_classes=num_classes, inplace=True, pretrained_prior=pretrained_prior,
                             prior_sigma=prior_sigma, bn_prior_sigma=bn_prior_sigma)
            model.to(device)
            min_val_loss, best_acc, best_f1 = validate(model, val_loader, device, val_iter=val_iter,
                                                       calib_loader=calib_loader, calib_batches=calib_batches)
        else:
            best_model = load_net(best_path, bayesian=bayes, num_classes=num_classes, inplace=True, pretrained_prior=pretrained_prior,
                                  prior_sigma=prior_sigma, bn_prior_sigma=bn_prior_sigma)
            best_model.to(device)
            min_val_loss, best_acc, best_f1 = validate(best_model, val_loader, device, val_iter=val_iter,
                                                       calib_loader=calib_loader, calib_batches=calib_batches)
        print(f"Stored validation loss: {min_val_loss:.6f}, accuracy: {best_acc:.4f}, f1: {best_f1:.4f}")
    else:
        print(f"[INFO] no saved model at location {best_path}, set current best validation loss to infinity")

    verbose = int(verbose)
    model.to(device)
    opt = optimizer(model.parameters(), lr=init_lr)
    amp_device = "cuda" if "cuda" in str(device) else "cpu"
    use_amp = amp_device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print("[INFO] training the network...")
    # per-epoch history for later training/validation curve plots
    history = {"epoch": [], "train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "val_f1": []}
    import json as _json   # for incremental (per-epoch) history persistence below

    startTime = time.time()

    # Early-stopping state. plateau_wait counts consecutive validated epochs whose
    # val_loss barely changed (converged); diverge_wait counts consecutive epochs whose
    # val_loss sits far above the best (blowing up). prev_val_loss is the previous
    # validated epoch's loss, for the epoch-to-epoch change.
    prev_val_loss = None
    plateau_wait = 0
    diverge_wait = 0
    stop_early = False

    # Resume: reload full training state so a restarted run continues from where it
    # stopped instead of retraining. epoch = number of COMPLETED epochs -> the loop
    # picks up at start_epoch. If already at/over `epochs`, the loop body never runs.
    start_epoch = 0
    if _resuming:
        try:
            _ck = torch.load(resume_path, map_location=device, weights_only=False)
        except TypeError:
            _ck = torch.load(resume_path, map_location=device)
        model.load_state_dict(_ck["model"]); model.to(device)
        opt.load_state_dict(_ck["optimizer"])
        try:
            scaler.load_state_dict(_ck["scaler"])
        except Exception:
            pass
        start_epoch   = _ck["epoch"]
        min_val_loss  = _ck["min_val_loss"]; best_acc = _ck["best_acc"]; best_f1 = _ck["best_f1"]
        prev_val_loss = _ck["prev_val_loss"]; plateau_wait = _ck["plateau_wait"]; diverge_wait = _ck["diverge_wait"]
        history       = _ck["history"]
        if _ck.get("stop_early"):        # crashed right after an early stop -> already finished
            start_epoch = epochs
        print(f"[RESUME] loaded epoch {start_epoch}/{epochs} from {resume_path} "
              f"(best val_loss so far {min_val_loss:.6f})")
        if start_epoch >= epochs:
            print(f"[RESUME] already trained {start_epoch} >= {epochs} epochs -> nothing to do")

    for e in range(start_epoch, epochs):
        print("")
        print(f"[PROGRESS] EPOCH {e+1}")
        model.train()
        # loss and # correct of each verbose kernel
        train_loss = 0.0
        train_correct = 0
        diverged = False

        # loop over the training set
        for i, data in enumerate(train_loader):
            kernel_loss = 0.0
            kernel_correct = 0
            # send the input to the device
            (x, y) = data
            (x, y) = (x.to(device), y.to(device))
            # perform a forward pass and calculate the training loss
            opt.zero_grad()
            with torch.autocast(device_type=amp_device, enabled=use_amp):
                pred = model(x)
                loss = loss_fcn_train(bayes=bayes, model=model, pred=pred, y=y, num_classes=num_classes, kl_portion=kl_portion)
            # Bayesian training can diverge (the KL term can blow the weights up to
            # inf/nan); detect the resulting non-finite loss and stop early instead
            # of burning the rest of the run on a dead model.
            if bayes and not torch.isfinite(loss):
                print(f"[WARN] Non-finite loss at epoch {e + 1}, batch {i + 1}; "
                      f"Bayesian weights diverged. Stopping training early.")
                diverged = True
                break
            # backpropagation + weight update (AMP-scaled when on CUDA)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            # add the loss to the total training loss so far and
            # calculate the number of correct predictions
            kernel_correct += (pred.argmax(1) == y).type(torch.float).sum().item()
            kernel_loss += loss.item()
            train_loss += kernel_loss
            train_correct += kernel_correct
            if (verbose > 10) and (i % verbose == (verbose-1)):    
                # print every #verbose mini-batches
                # wont print if verbose less than 10
                print(f'[{e + 1}, {i + 1:5d}]; loss: {kernel_loss / verbose:.4f}; acc: {kernel_correct/(verbose*len(y)):.4f}')
        if diverged:
            # weights are dead -- skip any further forward passes (validation / MC on
            # non-finite params is what can fault a CUDA kernel and abort a worker) and
            # return the sentinel result so BO down-ranks this config. min_val_loss /
            # best_* hold the best epoch before divergence (inf / 0 if it never trained).
            print("[INFO] stopping early (diverged)")
            return (min_val_loss, best_acc, best_f1) if output else None
        # Validate every `val_every` epochs (and always the final epoch, so the run
        # always ends with a fresh val score). With val_every=2 this validates on the
        # even epochs (2, 4, ..., epochs), roughly halving validation cost.
        do_val = (val_loader is not None) and (
            ((e + 1) % val_every == 0) or ((e + 1) == epochs))
        if do_val:
            val_loss, val_acc, val_f1 = validate(model, val_loader, device, val_iter=val_iter,
                                                 calib_loader=calib_loader, calib_batches=calib_batches)
            print(f'avg_train_loss: {train_loss/len(train_loader.dataset):.4f}, train_acc: {train_correct/len(train_loader.dataset):.4f}, avg_val_loss: {val_loss/len(val_loader.dataset):.4f}, val_acc: {val_acc:.4f}, val_f1: {val_f1:.4f}')
            if min_val_loss > val_loss:
                print(f'Total Validation Loss Decreased({min_val_loss:.6f}--->{val_loss:.6f}); Saving The Model')
                min_val_loss = val_loss
                best_acc = val_acc
                best_f1 = val_f1
                if best_path is not None:
                    save_net(model, best_path)
            # Early stopping on val_loss CHANGE, not "no improvement" -- so a worsening
            # loss (e.g. 7 -> 10) does NOT count as converged and won't stop training.
            if patience is not None:
                # (1) plateau: |relative change vs previous validated epoch| < min_delta
                if prev_val_loss is not None:
                    rel_change = abs(val_loss - prev_val_loss) / max(abs(prev_val_loss), 1e-12)
                    if rel_change < min_delta:
                        plateau_wait += 1
                        print(f"[EARLYSTOP] val_loss plateau |Δ|={rel_change:.2%} < "
                              f"{min_delta:.2%} ({plateau_wait}/{patience}); this={val_loss:.6f}")
                    else:
                        plateau_wait = 0
                # (2) divergence: val_loss stuck far above the best -> not recovering
                if val_loss > diverge_factor * min_val_loss:
                    diverge_wait += 1
                    print(f"[EARLYSTOP] val_loss {val_loss:.6f} > {diverge_factor:g}x best "
                          f"{min_val_loss:.6f} ({diverge_wait}/{patience})")
                else:
                    diverge_wait = 0
                prev_val_loss = val_loss
                if plateau_wait >= patience:
                    print(f"[EARLYSTOP] stopping at epoch {e + 1}: val_loss plateaued "
                          f"(<{min_delta:.2%} change) for {patience} evals")
                    stop_early = True
                elif diverge_wait >= patience:
                    print(f"[EARLYSTOP] stopping at epoch {e + 1}: val_loss diverging "
                          f"(> {diverge_factor:g}x best) for {patience} evals")
                    stop_early = True
        # record per-epoch history (enables training/validation curve plots). On
        # skipped-validation epochs, store NaN so val arrays stay aligned with epochs.
        history["epoch"].append(e + 1)
        history["train_loss"].append(train_loss / len(train_loader.dataset))
        history["train_acc"].append(train_correct / len(train_loader.dataset))
        if val_loader is not None:
            if do_val:
                history["val_loss"].append(val_loss / len(val_loader.dataset))
                history["val_acc"].append(val_acc)
                history["val_f1"].append(val_f1)
            else:
                history["val_loss"].append(float("nan"))
                history["val_acc"].append(float("nan"))
                history["val_f1"].append(float("nan"))

        # Persist history EVERY epoch (atomic write) so a killed/crashed run keeps the
        # curve up to the last completed epoch instead of losing all of it at the end.
        if history_path is not None:
            _tmp = f"{history_path}.tmp"
            with open(_tmp, "w") as _hf:
                _json.dump(history, _hf)
            os.replace(_tmp, history_path)   # atomic swap -> no half-written file on crash

        # Resume checkpoint: full training state, saved every ckpt_every epochs (and on
        # the final / early-stop epoch). Atomic swap so a crash never leaves it corrupt.
        # This is the LATEST model (for continuation); best_path still holds the best.
        if resume_path is not None and (((e + 1) % ckpt_every == 0) or ((e + 1) == epochs) or stop_early):
            _rb = {"epoch": e + 1, "model": model.state_dict(), "optimizer": opt.state_dict(),
                   "scaler": scaler.state_dict(), "min_val_loss": min_val_loss,
                   "best_acc": best_acc, "best_f1": best_f1, "prev_val_loss": prev_val_loss,
                   "plateau_wait": plateau_wait, "diverge_wait": diverge_wait,
                   "stop_early": stop_early, "history": history}
            _rtmp = f"{resume_path}.tmp"
            torch.save(_rb, _rtmp)
            os.replace(_rtmp, resume_path)

        if stop_early:                 # patience exhausted -> end after logging this epoch
            break

    print("")
    print("[INFO] Finished training")
    # print(f"total training loss: {total_loss}; overall training accuracy: {total_correct/(len(train_loader.dataset)*epochs):.4f}")
    endTime = time.time()
    print(f"[INFO] total time taken to train the model: {endTime - startTime:.2f}s")

    if history_path is not None:
        # history was already saved after every epoch (above); this is the final flush.
        with open(history_path, "w") as _f:
            _json.dump(history, _f)
        print(f"[INFO] saved training history to {history_path}")

    if output:
        return min_val_loss, best_acc, best_f1

######
# Post-hoc evaluation: UQ / calibration / clinical metrics + bootstrap CIs.
# All test-time -- load a trained model, MC-sample over the FULL test set, and
# compute metrics from the predictions. No retraining, no architecture change.
#####

def _is_bayesian(net):
    return any(hasattr(m, "weight_log_sigma") for m in net.modules())


######
# Per-sample BatchNorm inference.
#
# THE PROBLEM. BatchNorm's running statistics are a FUNCTION OF THE WEIGHTS. In a
# Bayesian conv layer the weights are resampled on every forward pass, so under a
# weight posterior there is no single correct value for them: the statistics stored
# during training describe no network that exists at inference. Training hides this
# completely -- BN in train mode normalises with each batch's OWN statistics and
# silently absorbs the weight noise -- and then eval() collapses the model into a
# confident single-class predictor. Measured (mode 3, 3 seeds): 0.500 with stored
# stats vs 0.863 with batch stats, SAME WEIGHTS.
#
# WHY RECALIBRATION IS NOT ENOUGH. Re-estimating the running stats under sampled
# weights gives E_w[stats(w)] -- the statistics MARGINALISED over the posterior. But
# each MC pass draws a specific w_t whose activations have their own mean/var;
# normalising draw t by the mixture's statistics is the wrong normaliser. BN needs
# stats(w_t), a function of the weight sample, and no single stored vector can be
# that. (Measured: pinning to pretrained stats 0.500; post-hoc recalibration 0.523.)
#
# THE FIX. Freeze one weight draw, recalibrate BN FOR THAT DRAW, evaluate, repeat,
# average. Recovers 0.800 of the 0.863 ceiling. Costs one calibration pass per MC
# sample. Deterministic and last-layer-only models keep a deterministic backbone, so
# their BN statistics stay valid and they take the ordinary path.
#####

def _is_bn(m):
    return m.__class__.__name__.endswith("BatchNorm2d")


def _has_bayes_backbone(net):
    """True iff any CONVOLUTIONAL layer is Bayesian (modes 2/3/4). Mode 1 (Bayesian
    head only) leaves the backbone deterministic and is immune by construction."""
    return any(m.__class__.__name__ == "BayesConv2d" for m in net.modules())


def _bn_snapshot(net):
    """Save every BN layer's running statistics and momentum so the per-sample
    recalibration below can be undone. Without this, inference would silently
    mutate the model and corrupt any later use of it (checkpointing, resumption,
    a second evaluation)."""
    state = {}
    for name, m in net.named_modules():
        if _is_bn(m) and m.track_running_stats:
            state[name] = (
                None if m.running_mean is None else m.running_mean.detach().clone(),
                None if m.running_var is None else m.running_var.detach().clone(),
                None if m.num_batches_tracked is None else m.num_batches_tracked.detach().clone(),
                m.momentum,
            )
    return state


def _bn_restore(net, state):
    for name, m in net.named_modules():
        if name in state:
            rm, rv, nbt, mom = state[name]
            if rm is not None:
                m.running_mean.copy_(rm)
            if rv is not None:
                m.running_var.copy_(rv)
            if nbt is not None:
                m.num_batches_tracked.copy_(nbt)
            m.momentum = mom


@torch.no_grad()
def _calibrate_bn_for_draw(net, calib_loader, device, calib_batches):
    """Re-estimate BN statistics for the CURRENTLY FROZEN weight draw.
    momentum=None -> cumulative moving average, so the estimate depends only on the
    calibration batches, not on the (now meaningless) stored history."""
    for m in net.modules():
        if _is_bn(m) and m.track_running_stats:
            m.reset_running_stats()
            m.momentum = None
    net.train()
    for i, (x, _y) in enumerate(calib_loader):
        if i >= calib_batches:
            break
        net(x.to(device))
    net.eval()


@contextmanager
def _frozen_draw(net):
    """Pin every Bayesian layer to ONE weight sample (torchbnn.freeze fixes
    weight_eps), and always unfreeze on the way out."""
    try:
        for m in net.modules():
            if hasattr(m, "freeze"):
                m.freeze()
        yield
    finally:
        for m in net.modules():
            if hasattr(m, "unfreeze"):
                m.unfreeze()


def _safe(fn):
    try:
        return float(fn())
    except Exception:
        return float("nan")


@torch.no_grad()
def _eval_autocast(device):
    """Mixed precision for EVALUATION forward passes: bfloat16 where the GPU supports it,
    otherwise full float32. Never float16.

    float16 tops out at 65504. A sampled Bayesian weight draw can push a few logits past
    that; they become inf, log_softmax turns inf - inf into NaN, and one NaN row makes the
    summed validation loss NaN (seen in the v2 search: mode 2 #10, mode 3 #5). Accuracy
    still looked normal, which is how it went unnoticed. bfloat16 has float32's range, so
    it cannot overflow there. Training keeps float16 + GradScaler, exactly as it was tuned.
    """
    if "cuda" in str(device) and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def _forward_all(model, loader, device, amp_device=None, use_amp=None):
    """One deterministic sweep of `loader` at the current weights/BN state.
    (amp_device / use_amp are accepted for old callers and ignored: see _eval_autocast.)"""
    probs, labels = [], []
    for x, y in loader:
        with _eval_autocast(device):
            logp = model(x.to(device))               # log-softmax
        probs.append(logp.float().exp().cpu())
        labels.append(y)
    return torch.cat(probs), torch.cat(labels)


@torch.no_grad()
def mc_predict(model, loader, device, mc_samples=50, calib_loader=None, calib_batches=4):
    """Run T stochastic forward passes over `loader`; return (probs [T, N, C], labels [N]).

    For a deterministic (frequentist) model T is forced to 1. Use a NON-shuffled
    loader if you will compare two models pairwise (so per-sample order is aligned).

    calib_loader: batches used to recalibrate BatchNorm for each weight draw. REQUIRED
    for a model with a Bayesian backbone (modes 2/3/4) -- without it the stored BN
    statistics are invalid and the model predicts one class for every image (see the
    note above _is_bn). Pass TRAINING data; using the evaluation set would leak its
    statistics. Models with a deterministic backbone (modes 0/1) ignore it.
    """
    model.to(device)
    T = mc_samples if _is_bayesian(model) else 1
    amp_device = "cuda" if "cuda" in str(device) else "cpu"
    use_amp = amp_device == "cuda"
    needs_bn_fix = _has_bayes_backbone(model)

    if needs_bn_fix and calib_loader is None:
        warnings.warn(
            "mc_predict: model has a Bayesian backbone but no calib_loader was given. "
            "BatchNorm's stored statistics are invalid under a weight posterior and the "
            "model will collapse to a single-class predictor. Pass calib_loader (training "
            "data) to use per-sample BN statistics.", RuntimeWarning)

    if not (needs_bn_fix and calib_loader is not None):
        model.eval()
        passes = [_forward_all(model, loader, device, amp_device, use_amp) for _ in range(T)]
        probs = torch.stack([p for p, _ in passes]).numpy()
        return probs, passes[0][1].numpy()

    bn_state = _bn_snapshot(model)
    was_training = model.training
    try:
        passes = []
        for _ in range(T):
            with _frozen_draw(model):                        # pin ONE weight sample
                _calibrate_bn_for_draw(model, calib_loader, device, calib_batches)
                passes.append(_forward_all(model, loader, device, amp_device, use_amp))
        probs = torch.stack([p for p, _ in passes]).numpy()  # [T, N, C]
        labels = passes[0][1].numpy()
    finally:
        _bn_restore(model, bn_state)                         # leave the model as we found it
        model.train(was_training)
    return probs, labels


# --- metric functions: each takes (labels [N], probs [N, C]) -> float ---
def m_accuracy(labels, p):
    return float((p.argmax(1) == labels).mean())

def m_f1(labels, p):
    avg = "binary" if p.shape[1] == 2 else "macro"
    return float(f1_score(labels, p.argmax(1), average=avg))

def m_nll(labels, p):
    pt = np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(pt).mean())

def m_brier(labels, p):
    onehot = np.eye(p.shape[1])[labels]
    return float(((p - onehot) ** 2).sum(1).mean())

def m_ece(labels, p, n_bins=15):
    conf = p.max(1); pred = p.argmax(1); correct = (pred == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1); e = 0.0; n = len(labels)
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(e)

def m_auroc(labels, p):
    return _safe(lambda: roc_auc_score(labels, p[:, 1]))

def m_auprc(labels, p):
    return _safe(lambda: average_precision_score(labels, p[:, 1]))

def _counts(labels, p, thr=0.5):
    pred = (p[:, 1] >= thr).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum()); tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum()); fn = int(((pred == 0) & (labels == 1)).sum())
    return tp, tn, fp, fn

def m_sensitivity(labels, p, thr=0.5):
    tp, tn, fp, fn = _counts(labels, p, thr); return _safe(lambda: tp / (tp + fn))

def m_specificity(labels, p, thr=0.5):
    tp, tn, fp, fn = _counts(labels, p, thr); return _safe(lambda: tn / (tn + fp))

def m_ppv(labels, p, thr=0.5):
    tp, tn, fp, fn = _counts(labels, p, thr); return _safe(lambda: tp / (tp + fp))

def m_npv(labels, p, thr=0.5):
    tp, tn, fp, fn = _counts(labels, p, thr); return _safe(lambda: tn / (tn + fn))

def m_ece_mass(labels, p, n_bins=15):
    """ECE with EQUAL-MASS bins (St3): each bin holds ~N/n_bins samples, sorted by confidence.

    Equal-width bins put almost every sample into the top one or two bins when accuracy is
    ~95% (confidence piles up near 1), so m_ece is then a one-bin estimate that moves with
    noise. With equal mass every bin carries the same weight and the same sample size."""
    conf = p.max(1); correct = (p.argmax(1) == labels).astype(float)
    order = np.argsort(conf, kind="stable")
    n = len(labels); e = 0.0
    for idx in np.array_split(order, min(n_bins, n)):
        if len(idx):
            e += len(idx) / n * abs(correct[idx].mean() - conf[idx].mean())
    return float(e)

def m_balanced_accuracy(labels, p):
    """Mean per-class recall. Unlike accuracy it does not depend on prevalence, so a model
    that labels every image positive scores 0.5 on ANY split (plain accuracy gives it the
    positive prevalence: 0.717 on the Step-0 split, 0.625 on the official test set)."""
    pred = p.argmax(1)
    recalls = [(pred[labels == c] == c).mean() for c in np.unique(labels)]
    return float(np.mean(recalls))

def m_frac_pred_positive(labels, p):
    """Share of images predicted positive. 1.000 is the stored-BN collapse, unambiguously."""
    return float((p.argmax(1) == 1).mean())


# --- post-hoc calibration, operating point, deferral (St5, C16, C14) ---
def apply_temperature(p, T):
    """Temperature-scale a predictive distribution: softmax(log p / T). T > 1 softens."""
    logp = np.log(np.clip(p, 1e-12, 1.0)) / float(T)
    logp -= logp.max(1, keepdims=True)
    q = np.exp(logp)
    return q / q.sum(1, keepdims=True)

def fit_temperature(labels, p, bounds=(0.05, 20.0)):
    """The temperature minimising NLL of apply_temperature(p, T) on held-out data (St5).

    Applied to the PREDICTIVE distribution (the MC mean for Bayesian modes, the softmax for
    mode 0), so every mode gets the same one-parameter recalibration. Fit on validation data,
    never on the test set. The baseline this exists for: if a temperature-scaled mode 0
    matches a Bayesian mode's calibration, calibration is not an argument for the Bayesian
    mode."""
    from scipy.optimize import minimize_scalar
    labels = np.asarray(labels)
    res = minimize_scalar(lambda lt: m_nll(labels, apply_temperature(p, np.exp(lt))),
                          bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded")
    return float(np.exp(res.x))

def select_threshold(labels, p, target_sensitivity=0.95):
    """Operating points chosen on VALIDATION data (C16). Returns a dict of thresholds on
    P(positive):

      youden         : maximises sensitivity + specificity - 1
      sens_<target>  : the highest threshold whose sensitivity is >= target, i.e. the most
                       specific operating point that still misses at most (1 - target) of
                       the positives -- the asymmetric clinical loss, where a missed
                       pneumonia costs more than a false alarm

    Both use only sensitivity and specificity, which do not depend on prevalence, so a
    threshold chosen on the balanced validation set transfers to the test set's 62.5%."""
    labels = np.asarray(labels); s = p[:, 1]
    cands = np.unique(np.concatenate([s, [0.0, 1.0]]))
    pos, neg = labels == 1, labels == 0
    sens = np.array([(s[pos] >= t).mean() for t in cands])
    spec = np.array([(s[neg] < t).mean() for t in cands])
    youden = cands[int(np.argmax(sens + spec - 1))]
    ok = np.where(sens >= target_sensitivity)[0]
    t_sens = cands[ok.max()] if len(ok) else 0.0
    return {"youden": float(youden), f"sens_{target_sensitivity:g}": float(t_sens)}

def deferral_curve(labels, p, score, fractions=None):
    """Accuracy and F1 on the cases KEPT after deferring the most uncertain `fraction` (C14).

    score: per-sample uncertainty, higher = defer first. For a fair comparison with mode 0
    use a score every model has -- 1 - max probability, or predictive entropy. Mutual
    information (BALD) is 0 for a deterministic model by construction, so a BALD-only curve
    compares mode 0 against a baseline that cannot defer. Returns fractions, accuracy, f1,
    n_kept and `aurc`: the mean ERROR over the fractions (area under the risk-coverage
    curve; lower is better)."""
    labels = np.asarray(labels); score = np.asarray(score)
    if fractions is None:
        fractions = np.round(np.linspace(0.0, 0.5, 11), 3)
    order = np.argsort(-score, kind="stable")          # most uncertain first
    n = len(labels); acc, f1s, kept = [], [], []
    for f in fractions:
        keep = order[int(round(f * n)):]
        acc.append(m_accuracy(labels[keep], p[keep]))
        f1s.append(_safe(lambda: m_f1(labels[keep], p[keep])))
        kept.append(int(len(keep)))
    return {"fractions": [float(f) for f in fractions], "accuracy": acc, "f1": f1s,
            "n_kept": kept, "aurc": float(np.mean(1.0 - np.asarray(acc)))}

def uncertainty_scores(probs_mc):
    """Per-sample deferral scores from [T, N, C] predictions: 1 - max prob, predictive
    entropy, and mutual information (BALD; identically 0 when T == 1)."""
    probs_mc = np.asarray(probs_mc); mp = probs_mc.mean(0); eps = 1e-12
    ent = -(mp * np.log(mp + eps)).sum(1)
    exp_ent = -(probs_mc * np.log(probs_mc + eps)).sum(2).mean(0)
    return {"one_minus_max_prob": 1.0 - mp.max(1), "predictive_entropy": ent,
            "mutual_information": ent - exp_ent}


def bootstrap_ci(metric_fn, labels, probs, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for metric_fn(labels, probs) by resampling the
    test set with replacement. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = metric_fn(labels[idx], probs[idx])
    point = metric_fn(labels, probs)
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def paired_bootstrap_diff(metric_fn, labels, probs_a, probs_b,
                          n_boot=2000, alpha=0.05, seed=0):
    """Paired bootstrap for metric(A) - metric(B) on the SAME test set. Both prob
    arrays must be aligned to `labels` (use a non-shuffled loader for each).
    Returns (diff, lo, hi, p_two_sided) -- p is the bootstrap p-value for H0:
    diff == 0."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = metric_fn(labels[idx], probs_a[idx]) - metric_fn(labels[idx], probs_b[idx])
    point = metric_fn(labels, probs_a) - metric_fn(labels, probs_b)
    lo, hi = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return float(point), float(lo), float(hi), float(min(p, 1.0))


def paired_bootstrap_contrast(metric_fn, labels, probs_list, weights,
                              n_boot=2000, alpha=0.05, seed=0):
    """Paired bootstrap for a linear contrast sum_i w_i * metric(probs_i) on the SAME test
    images (every array aligned to `labels`). paired_bootstrap_diff is weights (1, -1).

    The CLAHE x mode interaction (R1-2) is weights (1, -1, -1, 1) over
    (mode m CLAHE, mode m original, mode 0 CLAHE, mode 0 original): does CLAHE change mode
    m by a different amount than it changes mode 0? Returns (point, lo, hi, p_two_sided)."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels); n = len(labels)
    w = np.asarray(weights, dtype=float)
    def _c(idx):
        return float(sum(wi * metric_fn(labels[idx], p[idx]) for wi, p in zip(w, probs_list)))
    stats = np.array([_c(rng.integers(0, n, n)) for _ in range(n_boot)])
    point = _c(np.arange(n))
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2.0 * min(np.mean(stats <= 0), np.mean(stats >= 0))
    return float(point), float(lo), float(hi), float(min(p, 1.0))


def mcnemar_discordant(labels, pred_a, pred_b, threshold=0.5):
    """Discordant counts for two models scored on the SAME images (R1-5).

    pred_a / pred_b are hard labels, a 1-D vector of P(class 1), or (n, classes) probabilities
    (argmax, or P(class 1) >= threshold for 2 classes). Returns the 2x2 error table (both_wrong, only_a_wrong = b,
    only_b_wrong = c), McNemar's chi2 = (b-c)^2/(b+c), the exact two-sided binomial p over
    the discordant pairs, and the per-image error correlation (phi between the two 0/1 error
    indicators): the quantity the paired-difference sample-size sentence needs."""
    from math import comb
    labels = np.asarray(labels)
    def _hard(p):
        p = np.asarray(p)
        if p.ndim == 1:
            if p.dtype.kind == "f" and not set(np.unique(p)) <= {0.0, 1.0}:
                return (p >= threshold).astype(int)        # P(class 1), not hard labels
            return p.astype(int)
        return (p[:, 1] >= threshold).astype(int) if p.shape[1] == 2 else p.argmax(1)
    ea, eb = _hard(pred_a) != labels, _hard(pred_b) != labels
    b, c = int(np.sum(ea & ~eb)), int(np.sum(~ea & eb))
    m = b + c
    chi2 = (b - c) ** 2 / m if m else 0.0
    k = min(b, c)
    p_exact = min(1.0, 2.0 * sum(comb(m, i) for i in range(k + 1)) * 0.5 ** m) if m else 1.0
    if ea.std() > 0 and eb.std() > 0:
        corr = float(np.corrcoef(ea.astype(float), eb.astype(float))[0, 1])
    else:
        corr = float("nan")
    return {"n": int(len(labels)), "errors_a": int(ea.sum()), "errors_b": int(eb.sum()),
            "both_wrong": int(np.sum(ea & eb)), "only_a_wrong": b, "only_b_wrong": c,
            "discordant": m, "mcnemar_chi2": float(chi2), "p_exact": float(p_exact),
            "error_correlation": corr}


def seed_summary(labels, probs_by_mode_seed, metric_fns, ref_mode=0):
    """Across-seed variability of each model and of each paired difference (E5; R1-4/5/6, R2-4).

    probs_by_mode_seed: {mode: {seed: mean_probs}} on the SAME test images, aligned to labels.
    metric_fns: {name: fn(labels, probs)}. The bootstrap intervals elsewhere capture test-set
    sampling only; this captures initialisation and data-order variance, which is the other
    component. Returns
      per_mode[mode][metric]: values (seed order), mean, sd (ddof=1, nan with one seed), n_seeds
      paired_vs_ref[mode][metric]: per_seed {seed: metric(mode) - metric(ref_mode)} over the
        seeds both modes have, mean, sd, n_seeds, and sign_agreement (every seed gives the same
        non-zero sign). A primary endpoint whose sign flips across seeds is not a finding."""
    labels = np.asarray(labels)
    def _stats(vals):
        v = np.asarray(vals, dtype=float)
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                "n_seeds": int(len(v))}
    scores = {m: {s: {k: float(fn(labels, p)) for k, fn in metric_fns.items()}
                  for s, p in sorted(d.items())} for m, d in probs_by_mode_seed.items()}
    per_mode = {m: {k: {"values": [scores[m][s][k] for s in scores[m]], **_stats(
        [scores[m][s][k] for s in scores[m]])} for k in metric_fns} for m in scores}
    paired = {}
    for m in scores:
        if m == ref_mode or ref_mode not in scores:
            continue
        shared = [s for s in scores[m] if s in scores[ref_mode]]
        paired[m] = {}
        for k in metric_fns:
            d = {s: scores[m][s][k] - scores[ref_mode][s][k] for s in shared}
            v = np.array(list(d.values()))
            paired[m][k] = {"per_seed": d, **_stats(v),
                            "sign_agreement": bool(len(v) and (np.all(v > 0) or np.all(v < 0)))}
    return {"per_mode": per_mode, "paired_vs_ref": paired, "ref_mode": ref_mode}


def summarize_predictions(probs_mc, labels, num_classes=2,
                          n_bins=15, threshold=0.5, n_boot=0, seed=0):
    """Compute calibration + UQ + (binary) clinical metrics (and optional
    bootstrap CIs) from PRECOMPUTED MC predictions. Split out from evaluate_uq so
    predictions can be cached to disk and re-summarized without re-running
    inference.

    probs_mc: [T, N, C] per-pass probabilities (T may be 1); labels: [N].
    Returns a dict:
      metrics      -- accuracy, f1, nll, brier, ece (equal-width bins), ece_mass
                      (equal-mass bins, St3 -- report this one), balanced_accuracy,
                      frac_pred_positive, and (binary) auroc, auprc, sensitivity,
                      specificity, ppv, npv
      ci           -- {metric: (point, lo, hi)} if n_boot > 0, else {}
      uncertainty  -- per-sample predictive_entropy (total), expected_entropy
                      (aleatoric), mutual_information (epistemic / BALD), and
                      positive_variance, each over all / correct / incorrect
      reliability  -- bin_confidence, bin_accuracy, bin_count, bin_edges
      confusion    -- [[TN, FP], [FN, TP]] at `threshold` (binary)
      mean_probs [N,C], labels [N], probs_mc [T,N,C] -- raw, for plots / paired tests
    """
    probs_mc = np.asarray(probs_mc); labels = np.asarray(labels)
    mean_probs = probs_mc.mean(0)                                      # [N, C]
    eps = 1e-12
    binary = (num_classes == 2 and mean_probs.shape[1] == 2)

    metrics = {
        "accuracy": m_accuracy(labels, mean_probs),
        "f1":       m_f1(labels, mean_probs),
        "nll":      m_nll(labels, mean_probs),
        "brier":    m_brier(labels, mean_probs),
        "ece":      m_ece(labels, mean_probs, n_bins),
        "ece_mass": m_ece_mass(labels, mean_probs, n_bins),
        "balanced_accuracy":  m_balanced_accuracy(labels, mean_probs),
        "frac_pred_positive": m_frac_pred_positive(labels, mean_probs),
    }
    if binary:
        metrics.update({
            "auroc":       m_auroc(labels, mean_probs),
            "auprc":       m_auprc(labels, mean_probs),
            "sensitivity": m_sensitivity(labels, mean_probs, threshold),
            "specificity": m_specificity(labels, mean_probs, threshold),
            "ppv":         m_ppv(labels, mean_probs, threshold),
            "npv":         m_npv(labels, mean_probs, threshold),
        })

    ci = {}
    if n_boot:
        fns = {"accuracy": m_accuracy, "f1": m_f1, "nll": m_nll, "brier": m_brier,
               "ece": lambda l, p: m_ece(l, p, n_bins),
               "ece_mass": lambda l, p: m_ece_mass(l, p, n_bins),
               "balanced_accuracy": m_balanced_accuracy}
        if binary:
            fns.update({
                "auroc": m_auroc, "auprc": m_auprc,
                "sensitivity": lambda l, p: m_sensitivity(l, p, threshold),
                "specificity": lambda l, p: m_specificity(l, p, threshold),
                "ppv": lambda l, p: m_ppv(l, p, threshold),
                "npv": lambda l, p: m_npv(l, p, threshold),
            })
        for k, fn in fns.items():
            ci[k] = bootstrap_ci(fn, labels, mean_probs, n_boot=n_boot, seed=seed)

    # uncertainty decomposition
    pred_entropy = -(mean_probs * np.log(mean_probs + eps)).sum(1)        # total
    exp_entropy  = -(probs_mc * np.log(probs_mc + eps)).sum(2).mean(0)    # aleatoric
    mutual_info  = pred_entropy - exp_entropy                            # epistemic (BALD)
    pos_var      = probs_mc[:, :, 1].var(0) if binary else probs_mc.var(0).sum(1)
    pred_label   = mean_probs.argmax(1)
    correct      = (pred_label == labels)
    def _split(a):
        return {"all": float(a.mean()),
                "correct": float(a[correct].mean()) if correct.any() else float("nan"),
                "incorrect": float(a[~correct].mean()) if (~correct).any() else float("nan")}
    uncertainty = {
        "predictive_entropy": _split(pred_entropy),
        "expected_entropy":   _split(exp_entropy),
        "mutual_information": _split(mutual_info),
        "positive_variance":  _split(pos_var),
        "mc_samples":         int(probs_mc.shape[0]),
    }

    # reliability diagram data
    conf = mean_probs.max(1); edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_conf, bin_acc, bin_cnt = [], [], []
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        bin_cnt.append(int(m.sum()))
        bin_conf.append(float(conf[m].mean()) if m.any() else float("nan"))
        bin_acc.append(float((pred_label[m] == labels[m]).mean()) if m.any() else float("nan"))
    reliability = {"bin_confidence": bin_conf, "bin_accuracy": bin_acc,
                   "bin_count": bin_cnt, "bin_edges": edges.tolist()}

    out = {"metrics": metrics, "ci": ci, "uncertainty": uncertainty,
           "reliability": reliability, "mean_probs": mean_probs, "labels": labels,
           "probs_mc": probs_mc}
    if binary:
        tp, tn, fp, fn = _counts(labels, mean_probs, threshold)
        out["confusion"] = [[tn, fp], [fn, tp]]
    return out


def evaluate_uq(model, loader, device, mc_samples=50, num_classes=2,
                n_bins=15, threshold=0.5, n_boot=0, seed=0,
                calib_loader=None, calib_batches=4):
    """Run MC inference over `loader`, then summarize. Returns the dict described
    in summarize_predictions. To cache results and avoid re-running inference:
    call mc_predict yourself, save the probs_mc/labels arrays (e.g. np.savez),
    and pass them to summarize_predictions on reload.

    calib_loader (TRAINING data) is required for a Bayesian backbone -- see mc_predict."""
    probs_mc, labels = mc_predict(model, loader, device, mc_samples,
                                  calib_loader=calib_loader, calib_batches=calib_batches)
    return summarize_predictions(probs_mc, labels, num_classes=num_classes,
                                 n_bins=n_bins, threshold=threshold,
                                 n_boot=n_boot, seed=seed)


def inference_cost(model, x, device, mc_samples=1, calib_loader=None, calib_batches=2,
                   repeats=3):
    """What one prediction costs at deployment (St6): the full predictive distribution for
    the batch `x`, i.e. T weight draws and, for a Bayesian backbone, the per-draw BN
    recalibration that the corrected inference needs.

    Returns seconds for the batch (median of `repeats`, after one warm-up), ms per image,
    forward passes per prediction, calibration images per draw, peak GPU memory (MiB,
    None on CPU), GFLOPs of ONE forward pass per image (torch's FlopCounterMode; the
    Bayesian layers' weight sampling is elementwise and not counted), and parameter
    counts. For a batch of one, calibration dominates: it is paid per draw, not per image,
    which is why ms_per_image falls as the batch grows."""
    from torch.utils.flop_counter import FlopCounterMode
    from torch.utils.data import TensorDataset
    x = x.to(device)
    loader = DataLoader(TensorDataset(x.cpu(), torch.zeros(len(x), dtype=torch.long)),
                        batch_size=len(x), shuffle=False)
    T = mc_samples if _is_bayesian(model) else 1
    calib = calib_loader if _has_bayes_backbone(model) else None
    is_cuda = "cuda" in str(device) and torch.cuda.is_available()

    def _run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mc_predict(model, loader, device, mc_samples=T, calib_loader=calib,
                       calib_batches=calib_batches)
        if is_cuda:
            torch.cuda.synchronize()

    _run()                                               # warm-up (cuDNN autotune, workers)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter(); _run(); times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**20 if is_cuda else None

    was_training = model.training
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x[:1])
    model.train(was_training)

    calib_imgs = 0
    if calib is not None:
        calib_imgs = sum(len(b[0]) for _, b in zip(range(calib_batches), calib))
    total = sum(p.numel() for p in model.parameters())
    sec = float(np.median(times))
    return {"batch_size": int(len(x)), "seconds_per_batch": sec,
            "ms_per_image": 1000.0 * sec / len(x), "forward_passes": int(T),
            "calib_images_per_draw": int(calib_imgs), "peak_mem_mib": peak,
            "gflops_per_forward_per_image": fc.get_total_flops() / 1e9,
            "n_params": int(total)}


#### selecting the best hyper parameter

import joblib
from scipy.optimize import OptimizeResult
from skopt import Optimizer, dump, load
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args, cook_estimator, normalize_dimensions
import functools
# import multiprocessing 
import torch.multiprocessing as mp
import sys
from torch.optim import Adam, SGD, RMSprop, Adagrad
import io
from contextlib import redirect_stdout
from skopt.plots import plot_convergence


def seeded_split(dataset, lengths, seed):
    """random_split with an explicit generator seed.

    select_hyper's splits were previously UNSEEDED, so every Bayesian-optimisation
    candidate was scored on a different random split of the data. The GP surrogate
    was then partly fitting split noise rather than the hyperparameters. Seeding by
    (search seed, fold index) makes the split a fixed property of the fold: every
    candidate is scored on the SAME data, and the whole search is reproducible.
    """
    g = torch.Generator().manual_seed(int(seed))
    return random_split(dataset, lengths, generator=g)


class FixedParams:
    """Minimal stand-in for a skopt result, holding only `.x`.

    Module-level (not a notebook class) so that the spawned worker processes, which
    import model_fcns, can unpickle it. See save_matched_params.
    """
    def __init__(self, x):
        self.x = list(x)


def save_matched_params(param_folder, mode, optimizer, batch, lr, kl_portion=None):
    """Write MATCHED hyperparameters for `mode` as gp_{mode}.pkl.

    The matched design runs Bayesian optimisation on the two ENDPOINTS (mode 0 and
    mode 4), fixes optimizer / batch / learning rate across every mode, and lets only
    kl_portion vary per mode (a cheap 1-D sweep). This is what makes the manuscript's
    own claim -- "the degree of Bayesian parameterization was varied while all other
    model components were held constant" -- actually true; per-mode search made it
    false, and confounded search luck with the paper's independent variable.

    Writing the result in the same gp_{mode}.pkl format the search produces means the
    downstream workers (_train_final_worker, _kl_sweep_worker) consume it unchanged.

    kl_portion=None -> mode 0, whose search space has no KL dimension (the KL term is
    vacuous without a weight posterior).
    """
    os.makedirs(param_folder, exist_ok=True)
    batch_exp = int(round(math.log2(batch)))
    if 2 ** batch_exp != int(batch):
        raise ValueError(f"batch must be a power of two, got {batch}")
    x = [optimizer, batch_exp, float(lr)]
    if kl_portion is not None:
        x.append(float(kl_portion))
    path = os.path.join(param_folder, f"gp_{mode}.pkl")
    # plain joblib dump: store_objective=False inspects res.specs, which a real skopt
    # result has and this stand-in does not.
    dump(FixedParams(x), path)
    with open(os.path.join(param_folder, f"param_{mode}.txt"), "w") as f:
        f.write(f"Optimizer: {optimizer.__name__}\n")
        f.write(f"Batch size: {int(batch)}\n")
        f.write(f"Learning rate: {lr}\n")
        f.write(f"KL Loss portion: {kl_portion if kl_portion is not None else 'n/a (no weight posterior)'}\n")
        f.write("Source: MATCHED from the BO anchor (see save_matched_params)\n")
    print(f"[MATCHED] mode {mode}: opt={optimizer.__name__}, batch={int(batch)}, "
          f"lr={lr:.3e}, kl={kl_portion} -> {path}")
    return path


def unpack_gp(gp):
    """(optimizer, batch, lr, kl_portion) from a saved skopt result.

    Mode 0's search space has NO kl_portion dimension -- the KL term is vacuous
    without a weight posterior, so lambda provably does nothing (see loss_fcn_train).
    Its gp.x therefore has 3 entries, not 4, and `opt, batch_exp, lr, kl = gp.x`
    raises. kl_portion is reported as 0.0 for mode 0, which is what it effectively was.
    """
    if len(gp.x) == 4:
        opt, batch_exp, lr, kl = gp.x
    elif len(gp.x) == 3:
        (opt, batch_exp, lr), kl = gp.x, 0.0
    else:
        raise ValueError(f"unexpected search-space dimensionality: {len(gp.x)}")
    return opt, 2 ** int(batch_exp), float(lr), float(kl)


def fold_split(dataset, seed, es_frac=0.1, score_frac=0.1):
    """Split one search fold into THREE disjoint parts: train / early-stop / score.

    Why three and not two: the search score used to be the F1 at the best-validation-
    loss epoch, measured on the SAME split that early stopping and checkpoint
    selection had just optimised against. That is an optimistically biased estimate
    of the candidate's quality -- and the bias grows with how many epochs the run had
    to select from, so it is LARGER for the slow-converging Bayesian modes. The mode
    is this paper's independent variable, so a mode-dependent bias in the selection
    score is a confound, not just noise.

    The early-stop fold picks the checkpoint; the score fold, which nothing has
    optimised against, reports it.
    """
    n = len(dataset)
    n_es = max(1, int(round(n * es_frac)))
    n_score = max(1, int(round(n * score_frac)))
    n_train = n - n_es - n_score
    if n_train < 1:
        raise ValueError(f"dataset too small for a 3-way fold split: n={n}")
    return seeded_split(dataset, [n_train, n_es, n_score], seed=seed)


def _resumable_bo(objective, space, iterations, ckpt_path, seed,
                  n_initial_points=10, x0=None, before_eval=None):
    """Bayesian optimisation over `space` that can be killed at any point and resumed.

    Every finished evaluation is checkpointed atomically to `ckpt_path`. Calling this
    again with the same arguments continues the SAME search: the next point proposed
    depends only on (seed, space, the points already scored), never on when or how
    often the runtime died.

    Why this replaces a plain gp_minimize(x0=..., y0=...) resume: skopt re-seeds its
    RNG on every call and draws the random initial design one point at a time, so
    each restart redrew that design FROM THE START and re-evaluated points already
    done. A session that finished only one evaluation before dying re-evaluated
    point #1 on every restart, forever. (Reproduced exactly against the 2026-09-22
    Colab logs, where mode 0 re-ran SGD/b32/lr=2.110e-03 after resuming.)

    Initial design: drawn ONCE, in a single call, and a restart skips design points
    already in the checkpoint instead of replaying them. Space.rvs draws column by
    column, so every mode gets the SAME opt/batch/lr for all initial points -- a
    Bayesian mode's extra kl_portion column is drawn last and cannot shift the
    others. (Point-by-point draws interleaved the kl column, so modes 0 and 4 used to
    share only their first initial point.)

    Model-guided phase: one proposal per step from a fresh skopt Optimizer fitted to
    every point so far, seeded from the number of points already scored. acq_func is
    expected improvement ("EI") rather than gp_minimize's default "gp_hedge":
    gp_hedge adapts a portfolio across iterations, that state cannot survive a
    restart, and a search whose behaviour depends on when Colab disconnects cannot be
    reproduced.

    Returns an OptimizeResult with x, fun, x_iters, func_vals (unpack_gp-compatible).
    """
    dims = normalize_dimensions(space)   # the transform the GP expects; also fixes how
                                         # rvs maps seeds to values, so it must come first
    design = [list(p) for p in (x0 or [])]
    design += dims.rvs(n_samples=min(n_initial_points, iterations), random_state=seed)
    design = design[:iterations]

    xs, ys = [], []
    if os.path.exists(ckpt_path):
        prev = load(ckpt_path)
        xs = [list(p) for p in prev.x_iters]
        ys = [float(v) for v in prev.func_vals]
        foreign = [p for p in xs if len(p) != len(dims.dimensions) or p not in dims]
        if foreign:
            raise ValueError(
                f"{ckpt_path} holds {len(foreign)} point(s) outside the current search "
                f"space, e.g. {foreign[0]}. It was written under a different search "
                "configuration (search space, lr_bounds, or the pre-fix resume). Point "
                "param_folder somewhere new rather than mixing two searches.")
        print(f"[INFO] resuming from checkpoint: {len(xs)}/{iterations} done", flush=True)

    def _evaluate(p):
        if before_eval is not None:
            before_eval(len(xs) + 1)
        y = float(objective(p))
        xs.append(list(p)); ys.append(y)
        tmp = f"{ckpt_path}.tmp"
        joblib.dump(OptimizeResult(x_iters=xs, func_vals=np.array(ys)), tmp)
        os.replace(tmp, ckpt_path)       # atomic: a kill mid-write cannot corrupt it

    for p in design:                     # initial design, minus what is already done
        if len(xs) >= iterations:
            break
        if list(p) not in xs:
            _evaluate(p)

    while len(xs) < iterations:          # model-guided phase
        rng = np.random.RandomState(seed + len(xs))
        est = cook_estimator("GP", space=dims, noise="gaussian",
                             random_state=rng.randint(0, np.iinfo(np.int32).max))
        opt = Optimizer(dims, est, n_initial_points=0, acq_func="EI",
                        acq_optimizer="auto", random_state=rng,
                        acq_func_kwargs={"xi": 0.01, "kappa": 1.96},
                        acq_optimizer_kwargs={"n_points": 10000,
                                              "n_restarts_optimizer": 5, "n_jobs": 1})
        opt.tell(xs, ys)
        _evaluate(opt.ask())

    best = int(np.argmin(ys))
    return OptimizeResult(x=xs[best], fun=ys[best], x_iters=xs,
                          func_vals=np.array(ys), space=dims)


def select_hyper(dataset, bayesian=0, iterations = 20, folds = 4,
                random_state = 79, param_folder=None, num_workers=12, plot=False, x0=None,
                pretrained_prior=False, prior_sigma="empirical", bn_prior_sigma=1.0,
                lr_bounds=(10**-10, 10**-1), es_frac=0.1, score_frac=0.1,
                n_initial_points=10):
    # NOTE: `train_portion` is gone. Each fold is now split THREE ways
    # (train / early-stop / score) by es_frac + score_frac -- see fold_split and C13.
    # NOTE: x0 format changed -- the search space's 2nd dimension is now the
    # batch-size EXPONENT (batch = 2**exp, valid 3..8 -> batch 8..256), not the raw
    # batch size. Any x0 saved before this change must be converted (e.g. batch 16
    # -> 4). The lower bound is 3 (batch 8): tiny batches leave the GPU idle and
    # slow down every fold, so they are excluded from the search.
    #
    # NOTE: this is REPEATED RANDOM 90/10 SUBSAMPLING (Monte Carlo cross-validation),
    # NOT k-fold: the "folds" are independent random splits and their validation sets
    # are not disjoint. Do not describe it as k-fold or "out-of-fold" in the paper --
    # the code is public.
    _, count = np.unique(dataset.targets, return_counts=True)
    class_weight = 1/count
    print(f"Set sample weights: {class_weight}")
    startTime = time.time()
    val_iter = 4
    if not bayesian:
        val_iter = 1

    epochs = 20
    num_classes = 2
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Optimize the batch-size exponent so candidates are restricted to powers of
    # two (batch = 2**batch_exp -> 8,16,...,256) while keeping the dimension
    # ordinal, which the GP surrogate can exploit (unlike a one-hot Categorical).
    #
    # kl_portion is searched for BAYESIAN MODES ONLY. For mode 0 there is no weight
    # posterior, so the KL term is vacuous and the objective is plain NLL (see
    # loss_fcn_train) -- lambda provably does nothing. Searching it anyway spent 1 of
    # 4 dimensions on a dead axis FOR THE BASELINE ALONE, so at a fixed iteration
    # budget the baseline got a less efficient search than its Bayesian competitors:
    # a bias in favour of the paper's own headline. Mode 0 now searches 3 live
    # dimensions.
    space = [Categorical([Adam, SGD, RMSprop, Adagrad], name="opt", transform="identity"),
            Integer(3, 8, name="batch_exp"),
            Real(lr_bounds[0], lr_bounds[1], "log-uniform", name="lr")]
    if bayesian:
        # log-uniform: the KL is now a full-network MEAN (per-parameter), ~4000x
        # smaller than the old unnormalised single-layer sum, so a uniform Real[0,1]
        # range no longer spans anything meaningful.
        space.append(Real(1e-4, 0.3, "log-uniform", name="kl_portion"))
        #   capped: kl_portion > ~0.3 makes the KL term dominate and the Bayesian
        #   weights diverge (f1=0), so the search wastes iterations.

    # Fold-level resume. One mode-4 evaluation is 3 folds x ~47 min on Colab, and a
    # runtime that dies mid-evaluation used to throw away every finished fold. Each
    # fold's score is now saved as soon as it exists, keyed by the exact point and
    # fold configuration. This is only sound because _resumable_bo re-proposes
    # bit-identical points after a restart; if a proposal ever differs (different
    # hardware, different library version) the key misses and the fold is simply
    # re-run, never wrongly reused.
    fold_cache_path = os.path.join(param_folder, f"fold_cache_{bayesian}.json")

    def _read_fold_cache():
        try:
            with open(fold_cache_path) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write_fold_score(key, i, score):
        cache = _read_fold_cache()
        cache.setdefault(key, {})[str(i)] = list(score)
        tmp = f"{fold_cache_path}.tmp"
        with open(tmp, "w") as f:
            json.dump(cache, f)
        os.replace(tmp, fold_cache_path)

    @use_named_args(space)
    def objective(**params):
        startTime_kernel = time.time()
        opt, lr = params["opt"], params["lr"]
        kl_portion = params.get("kl_portion", 0.0)   # mode 0: no KL dimension
        batch = 2 ** int(params["batch_exp"])
        # %.3e, not %.4f: the old format printed every lr below 5e-5 as "0.0000"
        print(f"opt: {opt.__name__}, batch size: {batch}, lr: {lr:.3e}, kl_portion: {kl_portion:.3e}")

        all_loss = []
        all_acc = []
        all_f1 = []
        point_key = repr((opt.__name__, int(params["batch_exp"]), float(lr), float(kl_portion),
                          folds, random_state, es_frac, score_frac))
        saved_folds = _read_fold_cache().get(point_key, {})
        for i in range(folds):
            if str(i) in saved_folds:
                s_loss, s_acc, s_f1 = saved_folds[str(i)]
                print(f"[PROGRESS] Fold {i+1}, score_loss: {s_loss:.4f}, score_acc: {s_acc:.4f}, "
                      f"score_f1: {s_f1:.4f} (finished in an earlier session; reused)")
                all_loss += [s_loss]; all_acc += [s_acc]; all_f1 += [s_f1]
                continue
            fold_start = time.time()
            model, _ = build_net(bayesian=bayesian, num_classes=num_classes, inplace=True, pretrained_prior=pretrained_prior,
                                 prior_sigma=prior_sigma, bn_prior_sigma=bn_prior_sigma)
            # THREE disjoint parts (C13). Seeded per fold, NOT per candidate: every
            # candidate is scored on the same `folds` splits, so differences between
            # candidates are differences in hyperparameters, not in the data they
            # happened to draw.
            #   train_set -> fit
            #   es_set    -> early stopping + checkpoint selection
            #   score_set -> the reported score. Nothing optimises against it.
            train_set, es_set, score_set = fold_split(
                dataset, seed=(random_state or 0) + i,
                es_frac=es_frac, score_frac=score_frac)
            train_loader = get_loader(train_set, batch_size=batch, class_weight=class_weight, num_workers=num_workers)
            _eval_kwargs = dict(batch_size=256, shuffle=False, num_workers=num_workers,
                                pin_memory=torch.cuda.is_available(),
                                persistent_workers=num_workers > 0,
                                **({"prefetch_factor": 4} if num_workers > 0 else {}))
            es_loader = DataLoader(es_set, **_eval_kwargs)
            score_loader = DataLoader(score_set, **_eval_kwargs)

            # train() keeps the best-val-loss checkpoint on the ES fold. best_path is a
            # per-fold temp file so the model we score is the SELECTED one, not
            # whatever the last epoch happened to leave behind.
            ckpt_dir = tempfile.mkdtemp(prefix="bo_fold_")
            ckpt = os.path.join(ckpt_dir, "best.pt")
            try:
                with redirect_stdout(io.StringIO()):
                    train(bayes=bayesian, model=model, device=device,
                          init_lr=lr, epochs=epochs, verbose=0, optimizer=opt, train_loader=train_loader,
                          num_classes=num_classes, val_loader=es_loader, best_path=ckpt,
                          inplace=True, output=True, kl_portion=kl_portion, val_iter=val_iter,
                          prior_sigma=prior_sigma, bn_prior_sigma=bn_prior_sigma, val_every=2)
                    # Score the SELECTED checkpoint on the held-out fold. Load the
                    # weights back into the model we already built -- NOT via load_net,
                    # which would reconstruct a pretrained ResNet-50 from scratch (a
                    # 100 MB load) on every fold of every iteration just to overwrite it,
                    # and would recompute the empirical priors from the wrong weights.
                    # If training diverged, no checkpoint was ever written -> score the
                    # run as a failure rather than silently scoring diverged weights.
                    if os.path.exists(ckpt):
                        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                        calib = train_loader if _has_bayes_backbone(model) else None
                        s_loss, s_acc, s_f1 = validate(model, score_loader, device, val_iter=val_iter,
                                                       calib_loader=calib)
                    else:
                        s_loss, s_acc, s_f1 = float("inf"), 0.0, 0.0
            finally:
                shutil.rmtree(ckpt_dir, ignore_errors=True)

            print(f"[PROGRESS] Fold {i+1}, score_loss: {s_loss:.4f}, score_acc: {s_acc:.4f}, score_f1: {s_f1:.4f}, time: {time.time()-fold_start:.1f}s")
            _write_fold_score(point_key, i, (s_loss, s_acc, s_f1))
            all_loss += [s_loss]
            all_acc += [s_acc]
            all_f1 += [s_f1]
            # Tear down this fold's loaders deterministically so DataLoader workers
            # shut down NOW (freeing their shared-memory/prefetch buffers) instead of
            # at GC time -- under several concurrent searches that accumulation is what
            # pushes /dev/shm over the edge and aborts a worker. Also release GPU cache.
            del model, train_loader, es_loader, score_loader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        mean_loss = np.mean(all_loss)
        mean_acc = np.mean(all_acc)
        mean_f1 = np.mean(all_f1)
        endTime_kernel = time.time()
        print(f"mean_score_loss: {mean_loss:.4f}, mean_score_acc:{mean_acc:.4f}, mean_score_f1: {mean_f1:.4f}")
        print(f"[INFO] time taken: {endTime_kernel - startTime_kernel:.2f}s")
        print("")
        return -mean_f1

    # ONE search seed for every mode. This previously read
    #     search_seed = random_state + bayesian
    # to "decorrelate" the per-mode searches -- which means each mode searched from a
    # different set of random initial points, so search LUCK varied with the mode. The
    # mode is this paper's independent variable, so that confounds the comparison with
    # the thing being compared, and the manuscript's claim that "all other components
    # were held constant" was false. Every mode now sees the same initial design.
    search_seed = random_state
    ckpt_path = os.path.join(param_folder, f"checkpoint_{bayesian}.pkl")
    # Checkpointed after every evaluation, so a Colab disconnect loses at most the one
    # in flight: re-run the cell and it resumes. See _resumable_bo for why this is not
    # a plain gp_minimize(x0=..., y0=...) any more.
    gp = _resumable_bo(
        objective, space, iterations, ckpt_path, search_seed,
        n_initial_points=n_initial_points, x0=x0,
        before_eval=lambda k: print(f"\n[INFO] Combination: {k}/{iterations} | mode={bayesian}",
                                    flush=True))
    with open(os.path.join(param_folder, f"param_{bayesian}.txt"), 'w') as f:
        f.write(f"Optimizer: {gp.x[0].__name__}\n")
        f.write(f"Batch size: {2 ** gp.x[1]}\n")
        f.write(f"Learning rate: {gp.x[2]}\n")
        # Mode 0 has no kl_portion dimension (the KL term is vacuous without a weight
        # posterior -- see loss_fcn_train), so gp.x has 3 entries, not 4.
        if bayesian:
            f.write(f"KL Loss portion: {gp.x[3]}\n")
        else:
            f.write("KL Loss portion: n/a (no weight posterior; objective is plain NLL)\n")

    endTime = time.time()
    print(f"[INFO] total time taken to select the parameter: {endTime - startTime:.2f}s")

    if plot:
        plot_convergence(gp)

    joblib.dump(gp, os.path.join(param_folder, f"gp_{bayesian}.pkl"))
    # load with: load('gp_{mode}.pkl')  (skopt.load is joblib.load)
    return gp


# ---------------------------------------------------------------------------
# Resource-aware parallel hyperparameter search across modes.
# The BO loop inside one select_hyper is sequential, but the 5 modes are
# independent and write mode-keyed files (gp_{mode}.pkl), so they can run in
# parallel. On a single GPU this only helps when each run leaves the GPU idle
# (data-bound) -- check `nvidia-smi` util first. The scheduler launches a new
# mode ONLY when the GPU/CPU have spare capacity, so it never piles work onto a
# saturated box.
# ---------------------------------------------------------------------------
def _gpu_free_mib():
    """(free_MiB, util_percent) for GPU 0 via nvidia-smi, or (None, None). Uses a
    subprocess (not torch) so the scheduler process never initializes CUDA."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], timeout=10).decode()
        free, util = out.strip().splitlines()[0].split(",")
        return int(free), int(util)
    except Exception:
        return None, None


def _cpu_headroom():
    """(load_per_core, free_ram_fraction). load_per_core = 1-min loadavg / ncores;
    free_ram_fraction from /proc/meminfo. Both default to "plenty" if unavailable."""
    try:
        load = os.getloadavg()[0] / (os.cpu_count() or 1)
    except Exception:
        load = 0.0
    free_frac = 1.0
    try:
        mi = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":")[0], line.split()[1]
                mi[k] = int(v)
        avail = mi.get("MemAvailable", mi.get("MemFree", 0))
        free_frac = avail / mi["MemTotal"]
    except Exception:
        pass
    return load, free_frac


def _select_hyper_worker(mode, num_workers, log_path=None, *, data_cache_root, param_folder,
                         iterations=25, folds=3, random_state=79,
                         pretrained_prior=True, prior_sigma="empirical",
                         bn_prior_sigma=1.0, size=224, lr_bounds=(1e-10, 1e-1),
                         es_frac=0.1, score_frac=0.1):
    """Top-level worker for run_modes_parallel: rebuild the dataset from the CLAHE
    cache and run select_hyper for ONE mode. Must be a module-level function so
    'spawn' child processes can pickle it by reference -- a closure / notebook-cell
    function would NOT be importable by the child. The dataset is rebuilt here
    (from the cache path) rather than pickled across the process boundary.

    log_path: a spawned child's stdout is NOT shown in the notebook cell, so when
    set, stdout/stderr are redirected here (line-buffered) and the scheduler streams
    the file back -- that is how select_hyper's [INFO]/[PROGRESS] lines stay visible
    under parallel runs."""
    import sys, cv2 as _cv
    _cv.setNumThreads(1)                      # one OpenCV thread per worker process
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        _f = open(log_path, "a", buffering=1)  # line-buffered -> tail sees lines live
        sys.stdout = _f
        sys.stderr = _f
    import torch as _torch
    _torch.set_num_threads(1)                 # limit CPU intra-op threads (many procs)
    import warnings as _warnings
    # child procs don't inherit the notebook's warning filter; silence the torchhk
    # "Input Model is CHANGED because inplace=True" notice (expected -- each fold
    # builds a fresh model, so in-place conversion is harmless) plus other noise.
    _warnings.filterwarnings("ignore")
    from torchvision import datasets
    tfm = make_transforms(clahe=True, size=size, train=True, precomputed_clahe=True)
    dataset = datasets.ImageFolder(root=data_cache_root, transform=tfm)
    print(f"[WORKER] mode={mode} starting (num_workers={num_workers})", flush=True)
    select_hyper(dataset, bayesian=mode,
                 iterations=iterations, folds=folds, random_state=random_state,
                 param_folder=param_folder, num_workers=num_workers, plot=False,
                 pretrained_prior=pretrained_prior, prior_sigma=prior_sigma,
                 bn_prior_sigma=bn_prior_sigma, lr_bounds=lr_bounds,
                 es_frac=es_frac, score_frac=score_frac)
    print(f"[WORKER] mode={mode} done", flush=True)


def set_seed(seed):
    """Seed every RNG a training run draws from: weight init of the new head, the weighted
    sampler's order, augmentation, and the Bayesian layers' weight noise. DataLoader workers
    derive their seeds from torch's, so they follow. cuDNN autotuning stays on, so reruns
    are close but not bit-identical on GPU; the seed fixes everything we choose."""
    import random
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def balanced_val_split(targets, val_per_class, seed=79):
    """(train_idx, val_idx): `val_per_class` images of each class held out for validation.

    The seed is FIXED at 79 and independent of the training seed, so every model -- every
    mode, CLAHE setting and training seed -- is selected and evaluated on the same images.
    Final training and evaluation both call this, so the validation set used to fit the
    temperature and pick the threshold is exactly the one training never saw."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    val_idx = np.concatenate([
        rng.choice(np.where(targets == c)[0], size=val_per_class, replace=False)
        for c in np.unique(targets)])
    is_val = np.zeros(len(targets), dtype=bool); is_val[val_idx] = True
    return np.where(~is_val)[0].tolist(), np.where(is_val)[0].tolist()


def parse_final_job(job):
    """'<mode>_<CLAHE|original>[_s<seed>]' -> (mode, clahe, seed, tag). No suffix = seed 0.

    tag names every file the job writes. Seed 0 keeps the plain '<mode>_<CLAHE|original>'
    tag, so the E3 grid is seed 0 of the E5 multi-seed runs rather than a separate run."""
    parts = job.split("_")
    if len(parts) not in (2, 3) or parts[1] not in ("CLAHE", "original") or \
            (len(parts) == 3 and not parts[2].startswith("s")):
        raise ValueError(f"bad final-training job id {job!r}; want e.g. '3_CLAHE' or '3_CLAHE_s1'")
    mode, cla = int(parts[0]), parts[1] == "CLAHE"
    seed = int(parts[2][1:]) if len(parts) == 3 else 0
    tag = f"{mode}_{parts[1]}" + (f"_s{seed}" if seed else "")
    return mode, cla, seed, tag


def _train_final_worker(job, num_workers, log_path=None, *, param_dirs, saved_dir,
                        data_root, clahe_cache_root, val_per_class=50, num_classes=2,
                        train_prior="empirical", bn_prior_sigma=1.0, epochs=100,
                        patience=10, min_delta=1e-3, size=224, device=None,
                        force_retrain=False, ckpt_every=1, cache_short_side=None,
                        calib_batches=2, posterior_init_scale=1.0):
    """Top-level worker for run_modes_parallel: train ONE (mode, CLAHE) model to
    completion, then write its result. This is the final-training analogue of
    _select_hyper_worker -- module-level so 'spawn' children can pickle it by
    reference, rebuilding the dataset from the CLAHE cache inside the child rather
    than pickling it across the process boundary.

    job          : the job id run_modes_parallel hands to the worker as its first
                   positional arg: "<mode>_<CLAHE|original>[_s<seed>]" (e.g. "3_CLAHE",
                   "3_CLAHE_s1"); see parse_final_job. No suffix is seed 0.
    clahe_cache_root / cache_short_side : pass the LOCAL cache root and 256, after the
                   notebook has run ensure_local_cache for this CLAHE setting in the main
                   process. The worker then only validates the cache. This must match the
                   search (Step 2 onward used the 256-px cache), or the final models would
                   not be the models the hyperparameters were tuned for.
    param_dirs   : {False: noclahe_param_dir, True: clahe_param_dir}; the worker
                   loads its own gp_{mode}.pkl (selected hyperparameters) from the
                   dir matching its CLAHE setting -- nothing is hand-transcribed.
    epochs       : max epochs (final training runs to 100 unless early-stopped).
    patience/min_delta : early stopping, forwarded to train() -- stop after
                   `patience` validated epochs with no >min_delta (relative) drop
                   in val_loss.
    posterior_init_scale : multiplies the initial posterior sigma (set_posterior_sigma).
                   E6 sweeps it. Use a separate saved_dir per value: the job skip and
                   warm-start key on the tag only, not on this setting.

    Like _select_hyper_worker, stdout/stderr are redirected to log_path (when set)
    so each run's [INFO]/[PROGRESS]/[EARLYSTOP] lines stay visible while several
    jobs run in parallel. Each job saves its best checkpoint + per-epoch history
    and writes a small trainres_{tag}.json the notebook aggregates afterwards."""
    import sys, os, time, json
    import cv2 as _cv
    _cv.setNumThreads(1)                       # one OpenCV thread per worker process
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        _f = open(log_path, "a", buffering=1)  # line-buffered -> tail sees lines live
        sys.stdout = _f
        sys.stderr = _f
    import torch as _torch
    _torch.set_num_threads(1)                  # limit CPU intra-op threads (many procs)
    import warnings as _warnings
    _warnings.filterwarnings("ignore")
    import numpy as _np
    from torchvision import datasets
    from torch.utils.data import DataLoader, Subset
    from skopt import load as _skload

    dev = device or ("cuda" if _torch.cuda.is_available() else "cpu")
    mode, cla, seed, tag = parse_final_job(job)
    os.makedirs(saved_dir, exist_ok=True)
    # Job-level resume: if this model already finished (trainres_{tag}.json exists),
    # skip it entirely -- so re-running the grid only trains what's missing. Set
    # force_retrain=True to redo it (also clears any stale resume checkpoint below).
    _res_file = os.path.join(saved_dir, f"trainres_{tag}.json")
    if os.path.exists(_res_file) and not force_retrain:
        print(f"[WORKER] job={job} already done ({_res_file}) -> skipping", flush=True)
        return
    resume_path = os.path.join(saved_dir, f"resume_{tag}.pt")
    if force_retrain:
        for _p in (resume_path, os.path.join(saved_dir, f"best_{tag}")):
            if os.path.exists(_p):
                os.remove(_p)
    print(f"[WORKER] job={job} (mode={mode}, CLAHE={cla}, seed={seed}) starting on {dev} "
          f"(num_workers={num_workers})", flush=True)
    start_time = time.time()
    set_seed(seed)

    # Selected hyperparameters straight from the per-CLAHE BO result (batch was
    # optimized as an exponent -> 2**exp).
    gp = _skload(os.path.join(param_dirs[cla], f"gp_{mode}.pkl"))
    opt, b, lr, kl = unpack_gp(gp)
    print(f"[META] mode={mode}, CLAHE={cla} | opt={opt.__name__}, batch={b}, "
          f"lr={lr:.2e}, kl_portion={kl:.4f}, posterior_init_scale={posterior_init_scale:g}",
          flush=True)
    val_iter = 12 if mode else 1

    # Dataset from the CLAHE cache (built once, reused). Balanced validation set:
    # val_per_class images per class, the same images for every model (balanced_val_split).
    cache_train = ensure_clahe_cache(os.path.join(data_root, 'train'),
                                     clahe_cache_root, use_clahe=cla,
                                     short_side=cache_short_side)
    train_transform = make_transforms(clahe=cla, size=size, train=True, precomputed_clahe=True)
    eval_transform = make_transforms(clahe=cla, size=size, train=False, precomputed_clahe=True)
    train_full = datasets.ImageFolder(cache_train, transform=train_transform)
    val_full = datasets.ImageFolder(cache_train, transform=eval_transform)
    _tr_idx, _val_idx = balanced_val_split(train_full.targets, val_per_class)
    val_set = Subset(val_full, _val_idx)
    train_set = Subset(train_full, _tr_idx)

    model, _ = build_net(bayesian=mode, num_classes=num_classes, pretrained_prior=True,
                         prior_sigma=train_prior, bn_prior_sigma=bn_prior_sigma,
                         posterior_init_scale=posterior_init_scale)
    train_loader = get_loader(train_set, batch_size=b, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=num_workers,
                            pin_memory=(dev == 'cuda'),
                            **({"prefetch_factor": 4} if num_workers > 0 else {}))

    save_path = os.path.join(saved_dir, f"best_{tag}")
    best_val_loss, best_acc, best_f1 = train(
        bayes=mode, model=model, device=dev, init_lr=lr, epochs=epochs, verbose=0,
        optimizer=opt, train_loader=train_loader, num_classes=num_classes,
        val_loader=val_loader, best_path=save_path, inplace=True, output=True,
        kl_portion=kl, val_iter=val_iter, prior_sigma=train_prior, bn_prior_sigma=bn_prior_sigma,
        patience=patience, min_delta=min_delta,
        resume_path=resume_path, ckpt_every=ckpt_every, calib_batches=calib_batches,
        history_path=os.path.join(saved_dir, f"history_{tag}.json"))

    elapsed = time.time() - start_time
    res = {"mode": mode, "clahe": cla, "seed": seed, "optimizer": opt.__name__,
           "batch": b, "lr": lr, "kl_portion": kl, "posterior_init_scale": posterior_init_scale,
           "best_val_loss": float(best_val_loss),
           "best_acc": float(best_acc), "best_f1": float(best_f1), "seconds": elapsed}
    with open(_res_file, "w") as _rf:
        json.dump(res, _rf, indent=2)
    if os.path.exists(resume_path):      # job complete -> resume checkpoint no longer needed
        os.remove(resume_path)
    print(f"[WORKER] job={job} done in {elapsed:.1f}s | "
          f"val_loss={best_val_loss:.4f} acc={best_acc:.4f} f1={best_f1:.4f}", flush=True)


def _kl_sweep_worker(job, num_workers, log_path=None, *, param_dirs, results_dir,
                     data_root, clahe_cache_root, sweep_clahe=False, val_per_class=50,
                     num_classes=2, train_prior="empirical", bn_prior_sigma=1.0,
                     epochs=15, mc_samples=20, size=224, device=None,
                     force=False, ckpt_every=1, calib_batches=2, cache_short_side=None):
    """Top-level worker for the KL-portion sensitivity sweep: train ONE (mode, kl)
    job -- holding the mode's BO-selected opt/batch/lr fixed and overriding only
    kl_portion -- then measure calibration + posterior collapse and write the
    result. Module-level (like _select_hyper_worker / _train_final_worker) so
    'spawn' children can pickle it; the dataset is rebuilt from the CLAHE cache
    inside the child.

    job          : "<mode>_kl<value>" (e.g. "4_kl0.001"), the id run_modes_parallel
                   passes as the first positional arg -- one job per (mode, kl) cell
                   of the sweep grid.
    epochs       : FIXED training length (no early stopping) so every kl gets the
                   same budget and the runs are comparable.
    Records per run: acc / f1 / ece (calibration), post_sigma (mean posterior weight
    std -- low => collapsed toward a point estimate), pred_entropy, and a diverged
    flag; written to results_dir/klres_{job}.json for the notebook to aggregate."""
    import sys, os, time, json
    import cv2 as _cv
    _cv.setNumThreads(1)
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        _f = open(log_path, "a", buffering=1)
        sys.stdout = _f
        sys.stderr = _f
    import torch as _torch
    _torch.set_num_threads(1)
    import warnings as _warnings
    _warnings.filterwarnings("ignore")
    import numpy as _np
    from torchvision import datasets
    from torch.utils.data import DataLoader, Subset
    from skopt import load as _skload

    def _mean_post_sigma(m):
        sig = [l.weight_log_sigma.detach().exp().flatten()
               for l in m.modules() if hasattr(l, "weight_log_sigma")]
        return float(_torch.cat(sig).mean().cpu()) if sig else float("nan")

    dev = device or ("cuda" if _torch.cuda.is_available() else "cpu")
    mode_str, kl_str = job.split("_kl")        # "4_kl0.001" -> ("4", "0.001")
    mode = int(mode_str)
    kl = float(kl_str)
    # Job-level resume: skip if this (mode, kl) already finished (klres_{job}.json).
    _res_file = os.path.join(results_dir, f"klres_{job}.json")
    if os.path.exists(_res_file) and not force:
        print(f"[WORKER] job={job} already done ({_res_file}) -> skipping", flush=True)
        return
    resume_path = os.path.join(results_dir, f"resume_{job}.pt")   # epoch-level resume
    if force and os.path.exists(resume_path):
        os.remove(resume_path)
    print(f"[WORKER] job={job} (mode={mode}, kl={kl:g}) starting on {dev} "
          f"(num_workers={num_workers})", flush=True)
    start_time = time.time()

    # BO-selected opt/batch/lr for this (mode, CLAHE); kl is the swept override.
    gp = _skload(os.path.join(param_dirs[sweep_clahe], f"gp_{mode}.pkl"))
    opt, b, lr, kl_bo = unpack_gp(gp)
    val_iter = 12 if mode else 1
    print(f"[META] mode={mode} | FIXED opt={opt.__name__}, batch={b}, lr={lr:.2e} "
          f"(BO kl was {kl_bo:.4f}); this run kl={kl:g}", flush=True)

    # dataset + balanced val split (same seed 79 as final training)
    cache_train = ensure_clahe_cache(os.path.join(data_root, 'train'),
                                     clahe_cache_root, use_clahe=sweep_clahe,
                                     short_side=cache_short_side)
    train_transform = make_transforms(clahe=sweep_clahe, size=size, train=True, precomputed_clahe=True)
    eval_transform = make_transforms(clahe=sweep_clahe, size=size, train=False, precomputed_clahe=True)
    train_full = datasets.ImageFolder(cache_train, transform=train_transform)
    val_full = datasets.ImageFolder(cache_train, transform=eval_transform)
    _targets = _np.array(train_full.targets)
    _rng = _np.random.default_rng(79)
    _val_idx = _np.concatenate([
        _rng.choice(_np.where(_targets == c)[0], size=val_per_class, replace=False)
        for c in _np.unique(_targets)])
    _is_val = _np.zeros(len(_targets), dtype=bool); _is_val[_val_idx] = True
    val_set = Subset(val_full, _np.where(_is_val)[0].tolist())
    train_set = Subset(train_full, _np.where(~_is_val)[0].tolist())
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=num_workers,
                            pin_memory=(dev == 'cuda'),
                            **({"prefetch_factor": 4} if num_workers > 0 else {}))

    model, _ = build_net(bayesian=mode, num_classes=num_classes, pretrained_prior=True,
                         prior_sigma=train_prior, bn_prior_sigma=bn_prior_sigma)
    train_loader = get_loader(train_set, batch_size=b, num_workers=num_workers)
    # fixed-length run (patience=None) so every kl gets the same training budget
    val_loss, _, _ = train(
        bayes=mode, model=model, device=dev, init_lr=lr, epochs=epochs, verbose=0,
        optimizer=opt, train_loader=train_loader, num_classes=num_classes,
        val_loader=val_loader, best_path=None, inplace=True, output=True,
        kl_portion=kl, val_iter=val_iter, prior_sigma=train_prior,
        bn_prior_sigma=bn_prior_sigma, patience=None,
        resume_path=resume_path, ckpt_every=ckpt_every)

    psig = _mean_post_sigma(model)
    diverged = (not _np.isfinite(val_loss)) or (not _np.isfinite(psig))
    if diverged:
        acc = f1 = ece = ent = float("nan")   # non-finite weights can fault CUDA -> skip MC
    else:
        # calib_loader is REQUIRED for a Bayesian backbone (modes 2/3/4): without it
        # mc_predict falls back to BatchNorm's stored statistics, the model predicts
        # one class for every image, and the kl_portion chosen from these numbers
        # would be picked from a collapsed predictor. (Mode 1 ignores it.)
        probs_mc, labels = mc_predict(model, val_loader, dev, mc_samples=mc_samples,
                                      calib_loader=train_loader, calib_batches=calib_batches)
        mean_probs = probs_mc.mean(0)
        acc = m_accuracy(labels, mean_probs)
        f1 = m_f1(labels, mean_probs)
        ece = m_ece(labels, mean_probs)
        ent = float(-(mean_probs * _np.log(_np.clip(mean_probs, 1e-12, 1.0))).sum(1).mean())

    rec = {"mode": mode, "kl_portion": kl, "val_loss": float(val_loss), "acc": acc,
           "f1": f1, "ece": ece, "pred_entropy": ent, "post_sigma": psig,
           "diverged": bool(diverged), "seconds": time.time() - start_time}
    _rtmp = f"{_res_file}.tmp"
    with open(_rtmp, "w") as _rf:
        json.dump(rec, _rf, indent=2)
    os.replace(_rtmp, _res_file)                 # atomic -> aggregation never reads a half file
    if os.path.exists(resume_path):              # job complete -> resume checkpoint no longer needed
        os.remove(resume_path)
    print(f"[WORKER] job={job} done | acc={acc:.4f} f1={f1:.4f} ece={ece:.4f} "
          f"post_sigma={psig:.4f} entropy={ent:.4f}"
          + ("  <-- DIVERGED" if diverged else ""), flush=True)


def run_modes_parallel(worker, modes, max_parallel=2, num_workers=None,
                       min_gpu_free_mib=8000, max_cpu_load=0.85, min_ram_frac=0.15,
                       poll=10.0, stagger=25.0, stagger_after=300.0,
                       warmup_launches=2, log_dir=None):
    """Run `worker(mode, num_workers[, log_path])` for each mode in its own spawned
    process, launching a new one only when the GPU and CPU have spare capacity.

    worker        : a module-level callable (e.g. functools.partial of
                    _select_hyper_worker). Called as worker(mode, num_workers) when
                    log_dir is None, or worker(mode, num_workers, log_path) when set.
    modes         : iterable of mode ids to run.
    max_parallel  : hard cap on concurrent processes.
    num_workers   : DataLoader workers PER process; None -> auto
                    max(2, cpu_count // max_parallel) so concurrent runs don't
                    oversubscribe the CPU.
    min_gpu_free_mib / max_cpu_load / min_ram_frac : gates checked before each
                    launch. A launch waits until GPU free mem >= min_gpu_free_mib,
                    1-min load/core <= max_cpu_load, and free RAM frac >= min_ram_frac.
    poll          : seconds between scheduler checks.
    stagger       : cooldown after each of the FIRST `warmup_launches` launches.
                    The first couple of jobs land on an empty box, so a short pause
                    is enough.
    stagger_after : cooldown after every launch beyond warmup_launches (default
                    300s = 5min). Subsequent launches need the 1-min loadavg and GPU
                    memory to actually reflect the already-running jobs before the
                    resource gate is meaningful, so the scheduler waits this long
                    before even considering the next launch. The cooldown is
                    non-blocking: log streaming and reaping continue during it, and a
                    job finishing caps the remaining wait to `stagger`.
    warmup_launches: number of initial launches that use the short `stagger`.
    log_dir       : if set, each child's stdout/stderr is redirected to
                    log_dir/mode{mode}.log and the scheduler streams new lines inline
                    (prefixed "[mode N]"), restoring each run's [INFO]/[PROGRESS]
                    output -- which a spawned child otherwise hides from the notebook.

    Output is quiet by design: the "waiting for capacity" notice prints ONCE when a
    wait begins, then the scheduler polls silently (child progress still streams)
    until the state changes -- a launch or a finish -- which re-arms the notice.

    Never stalls: if nothing is running but resources look tight, it launches one
    job anyway (one at a time is the floor). Returns when all modes finish.
    """
    ctx = mp.get_context("spawn")
    if num_workers is None:
        num_workers = max(2, (os.cpu_count() or 4) // max(1, max_parallel))
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    pending = list(modes)
    active = {}                                # mode -> Process
    offsets = {}                               # mode -> bytes already streamed
    launches = 0                               # total launched so far
    next_launch_at = 0.0                       # cooldown gate (epoch seconds)

    def _logpath(m):
        return os.path.join(log_dir, f"mode{m}.log") if log_dir else None

    def _drain(m):                             # stream any new child output inline
        p = _logpath(m)
        if not p:
            return
        try:
            with open(p) as fh:
                fh.seek(offsets.get(m, 0))
                chunk = fh.read()
                offsets[m] = fh.tell()
        except FileNotFoundError:
            return
        for line in chunk.splitlines():
            if line.strip():
                print(f"[mode {m}] {line}")

    print(f"[SCHED] {len(pending)} modes, max_parallel={max_parallel}, "
          f"num_workers/process={num_workers}"
          + (f", logs -> {log_dir}" if log_dir else ""))
    waiting = False
    while pending or active:
        # stream live child progress ([INFO]/[PROGRESS] from each running mode)
        for m in list(active):
            _drain(m)
        # reap finished
        for m, p in list(active.items()):
            if not p.is_alive():
                p.join()
                _drain(m)                      # flush any remaining output
                tag = "ok" if p.exitcode == 0 else f"FAILED exit={p.exitcode}"
                print(f"[SCHED] mode {m} finished ({tag})")
                del active[m]
                waiting = False                # state changed -> re-arm wait notice
                # a freed slot is a real resource change -> don't sit out the full
                # 5-min cooldown; wait at most the short stagger for metrics to update
                next_launch_at = min(next_launch_at, time.time() + stagger)
        # try to launch one (respecting the post-launch cooldown gate)
        if pending and len(active) < max_parallel and time.time() >= next_launch_at:
            free, util = _gpu_free_mib()
            load, ram = _cpu_headroom()
            ok_gpu = (free is None) or (free >= min_gpu_free_mib)
            ok_cpu = (load <= max_cpu_load) and (ram >= min_ram_frac)
            can = ok_gpu and ok_cpu
            if not can and not active:         # never deadlock: run at least one
                print("[SCHED] resources tight but nothing running -> launching one anyway")
                can = True
            if can:
                m = pending.pop(0)
                if log_dir:
                    open(_logpath(m), "w").close()   # truncate stale log
                    offsets[m] = 0
                args = (m, num_workers) if not log_dir else (m, num_workers, _logpath(m))
                p = ctx.Process(target=worker, args=args, daemon=False)
                p.start()
                active[m] = p
                launches += 1
                waiting = False
                # short cooldown for the first warmup_launches, long one after, so
                # the gate sees real load/memory before launching another.
                cooldown = stagger if launches < warmup_launches else stagger_after
                next_launch_at = time.time() + cooldown
                print(f"[SCHED] launched mode {m} | gpu_free={free}MiB util={util}% "
                      f"load/core={load:.2f} ram_free={ram:.0%} "
                      f"active={sorted(active)} pending={pending} "
                      f"next launch in >= {cooldown:.0f}s")
                continue
            elif not waiting:                  # announce the wait exactly once
                waiting = True
                print(f"[SCHED] waiting for capacity | gpu_free={free}MiB "
                      f"load/core={load:.2f} ram_free={ram:.0%} "
                      f"active={sorted(active)} pending={pending}")
        time.sleep(poll)
    print("[SCHED] all modes done")


import cv2 as cv
from PIL import Image

class CLAHE(object):
    def __init__(self, use=True, clipLimit=3.0, tileGridSize=(8,8)):
        self.clipLimit = clipLimit
        self.tileGridSize = tileGridSize
        self.use = use
        self.clahe = cv.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)

    def __call__(self, img):
        """
        :param img: PIL): Image 
        :return: clahe image
        """
        img = np.asarray(img)
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        if self.use:
            gray = self.clahe.apply(gray)
        out = np.zeros_like(img)
        out[:,:,0] = gray
        out[:,:,1] = gray
        out[:,:,2] = gray
        return Image.fromarray(out)


class AddGaussianNoise(object):
    """Add zero-mean Gaussian noise to a tensor image (use AFTER Normalize).

    std is in normalized units; p gates how often it is applied. Mimics detector/
    quantum noise. Module-level class (not a lambda) so DataLoader workers can
    pickle it.
    """
    def __init__(self, std=0.03, p=0.3):
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            return tensor + torch.randn_like(tensor) * self.std
        return tensor


def make_transforms(clahe=True, size=224, train=True, resize=None, precomputed_clahe=False):
    """Single source of truth for the CXR transform pipelines (so the notebooks
    don't drift). clahe: apply CLAHE; size: model input (224 ResNet, 299 Inception);
    train: augmented pipeline vs deterministic eval; resize: pre-crop size for eval
    (defaults 224->232, 299->342).

    precomputed_clahe: set True when the dataset already points at an
    ensure_clahe_cache() tree (images are already CLAHE'd / grayscaled on disk), so
    the expensive per-image CLAHE step is dropped from the live pipeline. The
    `clahe` flag is then irrelevant (it was baked into the cache)."""
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    pre = [] if precomputed_clahe else [CLAHE(use=clahe, clipLimit=3.0, tileGridSize=(8, 8))]
    if train:
        return transforms.Compose(pre + [
            transforms.RandomResizedCrop([size, size], scale=(0.85, 1.0), ratio=(0.95, 1.05),
                                         interpolation=InterpolationMode.BILINEAR),
            transforms.RandomAffine(degrees=(-15, 15), translate=(0.1, 0.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            norm,
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 0.5))], p=0.25),
            AddGaussianNoise(std=0.03, p=0.3),
        ])
    if resize is None:
        resize = {224: 232, 299: 342}.get(size, round(size * 232 / 224))
    return transforms.Compose(pre + [
        transforms.Resize([resize, resize], interpolation=InterpolationMode.BILINEAR),
        transforms.CenterCrop([size, size]),
        transforms.ToTensor(),
        norm,
    ])


def _clahe_cache_tag(use_clahe, clip_limit, tile_grid_size, short_side=None):
    tag = (f"{'clahe' if use_clahe else 'gray'}"
           f"_clip{clip_limit:g}_tile{tile_grid_size[0]}x{tile_grid_size[1]}")
    return tag + (f"_s{short_side}" if short_side else "")


def _shrink_to_short_side(img, short_side):
    """Downscale so the shorter side is `short_side`, keeping the aspect ratio. Never upscales.

    BILINEAR because that is what the live pipeline uses (RandomResizedCrop / Resize), so the
    only change from the full-resolution path is two antialiased bilinear downsamples in place
    of one."""
    w, h = img.size
    if min(w, h) <= short_side:
        return img
    k = short_side / min(w, h)
    return img.resize((max(1, round(w * k)), max(1, round(h * k))),
                      getattr(Image, "Resampling", Image).BILINEAR)


def ensure_clahe_cache(src_root, cache_root, use_clahe=True, clip_limit=3.0,
                       tile_grid_size=(8, 8), force=False, verbose=True, short_side=None):
    """Precompute the CLAHE (or grayscale-only) version of an ImageFolder tree
    ONCE and cache it to disk, so the expensive per-image OpenCV CLAHE op does not
    rerun every epoch / every run.

    CLAHE is deterministic given its params, so it only ever needs to run once per
    (dataset split, params). This mirrors `src_root` (an ImageFolder-style dir:
    <root>/<class>/<img>) into a deterministic subdir of `cache_root` keyed by the
    CLAHE params, saving each transformed image losslessly as PNG.

    Idempotent / self-detecting: a completion marker (.cache_meta.json) records the
    params + image count. On a later run a marker that matches the params and the
    current source image count short-circuits with NO recompute -- so notebooks can
    call this unconditionally at the top of a run. Pass force=True to rebuild.

    Returns the cached split root to hand to datasets.ImageFolder. Because the
    cached images are already CLAHE'd/grayscaled, build the dataset transform with
    make_transforms(..., precomputed_clahe=True) so CLAHE is not applied twice.

    Note: the cache stores BOTH variants separately (use_clahe True vs False) under
    distinct subdirs, matching a benchmark that compares CLAHE vs original -- call
    once per variant.

    short_side: also shrink each image so its shorter side is this many pixels (see
    _shrink_to_short_side). The full-resolution cache made every training step decode a
    full-size PNG only to crop it to 224, which is what dominated epoch time on Colab.
    CLAHE still runs at FULL resolution first -- its output depends on image size, so
    shrinking before it would change the contrast enhancement, not just the resolution.
    Shrunk images are stored single-channel: CLAHE writes the same gray value to all
    three channels, and ImageFolder's loader converts back to RGB on read, so this is
    lossless and a third of the bytes to read and decode. Keyed separately (tag suffix
    _s<short_side>), so it never collides with the full-resolution cache.
    """
    import json
    tag = _clahe_cache_tag(use_clahe, clip_limit, tile_grid_size, short_side)
    split = os.path.basename(os.path.normpath(src_root))
    cache_dir = os.path.join(cache_root, tag, split)
    marker = os.path.join(cache_dir, ".cache_meta.json")

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    src_imgs = []
    for cls in sorted(os.listdir(src_root)):
        cdir = os.path.join(src_root, cls)
        if not os.path.isdir(cdir):
            continue
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith(exts):
                src_imgs.append((cls, fn))
    n_src = len(src_imgs)

    meta = {"use_clahe": bool(use_clahe), "clip_limit": clip_limit,
            "tile_grid_size": list(tile_grid_size), "n_images": n_src,
            "short_side": short_side}
    if (not force) and os.path.exists(marker):
        try:
            old = json.load(open(marker))
            if (old.get("n_images") == n_src
                    and old.get("use_clahe") == bool(use_clahe)
                    and old.get("clip_limit") == clip_limit
                    and list(old.get("tile_grid_size", [])) == list(tile_grid_size)
                    and old.get("short_side") == short_side):   # absent in old markers == None
                if verbose:
                    print(f"[CLAHE cache] hit ({n_src} imgs) -> {cache_dir}")
                return cache_dir
        except Exception:
            pass  # corrupt/partial marker -> rebuild below

    if verbose:
        print(f"[CLAHE cache] building {n_src} imgs (use_clahe={use_clahe}) -> {cache_dir}")
    clahe = CLAHE(use=use_clahe, clipLimit=clip_limit, tileGridSize=tile_grid_size)
    t0 = time.time()
    for k, (cls, fn) in enumerate(src_imgs):
        out_cls = os.path.join(cache_dir, cls)
        os.makedirs(out_cls, exist_ok=True)
        out_path = os.path.join(out_cls, os.path.splitext(fn)[0] + ".png")
        if (not force) and os.path.exists(out_path):
            continue  # resume a partial build
        img = Image.open(os.path.join(src_root, cls, fn)).convert("RGB")
        out = clahe(img)
        if short_side:
            out = _shrink_to_short_side(out, short_side).convert("L")
        out.save(out_path)
        if verbose and (k + 1) % 500 == 0:
            print(f"  {k + 1}/{n_src} ...")
    with open(marker, "w") as f:
        json.dump(meta, f)
    if verbose:
        print(f"[CLAHE cache] done in {time.time() - t0:.1f}s -> {cache_dir}")
    return cache_dir


def ensure_local_cache(src_root, archive_root, local_root, use_clahe=True, short_side=256,
                       clip_limit=3.0, tile_grid_size=(8, 8), verbose=True):
    """Return a copy of the (shrunk) CLAHE cache on this machine's LOCAL disk.

    For Colab: reading thousands of small files through the Drive mount is slow, and local
    disk is wiped with every runtime. So the cache is built once, stored on Drive as ONE tar
    archive (a single large file is the fast way to move data off Drive), and unpacked to
    local disk at the start of each session:

      1. already on local disk this session       -> use it
      2. an archive from an earlier session exists -> copy + unpack it (about a minute)
      3. neither                                   -> build it locally (one-time, ~10 min),
                                                      then archive it to Drive for next time

    The result is still validated by ensure_clahe_cache against the source image count and
    parameters; if the source changed it is rebuilt and re-archived.
    """
    import tarfile
    tag = _clahe_cache_tag(use_clahe, clip_limit, tile_grid_size, short_side)
    split = os.path.basename(os.path.normpath(src_root))
    local_dir = os.path.join(local_root, tag, split)
    archive = os.path.join(archive_root, tag, f"{split}.tar")

    if not os.path.exists(os.path.join(local_dir, ".cache_meta.json")) and os.path.exists(archive):
        t0 = time.time()
        tmp = f"{local_dir}.unpacking"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(local_dir, ignore_errors=True)
        os.makedirs(tmp)
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(tmp, filter="data")
            except TypeError:                     # Python without the extraction-filter API
                tf.extractall(tmp)
        os.replace(tmp, local_dir)                # only a complete unpack becomes visible
        if verbose:
            print(f"[local cache] unpacked {archive} in {time.time() - t0:.0f}s")

    out = ensure_clahe_cache(src_root, local_root, use_clahe=use_clahe, clip_limit=clip_limit,
                             tile_grid_size=tile_grid_size, short_side=short_side,
                             verbose=verbose)

    # Archive when there is none, or when the local copy was (re)built after the archive.
    marker = os.path.join(out, ".cache_meta.json")
    if not os.path.exists(archive) or os.path.getmtime(marker) > os.path.getmtime(archive):
        t0 = time.time()
        os.makedirs(os.path.dirname(archive), exist_ok=True)
        tmp = f"{archive}.tmp"
        with tarfile.open(tmp, "w") as tf:
            tf.add(out, arcname=".")
        os.replace(tmp, archive)
        if verbose:
            print(f"[local cache] archived to {archive} "
                  f"({os.path.getsize(archive) / 2**20:.0f} MB, {time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    # with redirect_stdout(io.StringIO()):
    #     print("something")
    # print("something else")

    img = cv.imread('person1952_bacteria_4883.jpeg')
    img = Image.fromarray(img)
    test = CLAHE()
    # test(img)


