# Round 9 pre-registered protocol and selection rule

Written before candidate selection (based only on acquisition geometry and the
PR #2 Round-9 comment, not on candidate truth metrics).

## Fixed benchmark and controls

- Grid 100x100, dh=10 m, dt=1 ms, 0.8 s, 30 Hz Ricker, 7 shots, 288 receivers
  (96 surface + 96 in each well), `chpr=100`, `C_MAIN=4/3`, Table-1 PCS rock
  physics, uniform initial M0=(0.30, 0.05, 0.20), unknown interfaces.
- Fixed controls for report:
  - **R0**: Round-7 `A_M0_c43`, direct full-2D plain-L2 30 Hz multi-band paper
    implementation from uniform M0.
  - **R1**: Round-7 `M_lowdim_release`, same-cost no spectral compensation
    (1x10 100 steps plain lowpass + raw full-2D release).
  - **R2**: Round-8 `rel_raw_d1_2d`, `d1_deconv_1x10_c10` + raw release.
  - **R3**: Round-7 `C_s8_c43`, truth-assisted smoothed initial model upper
    reference (clearly truth-assisted, not a uniform-M0 result).

## Geometry audit and fixed holdout split

`acquisition.acq_parameters(7, dh=10, offsetx=1000, depth=1000, dh=10, sdo=4,
acq_type=2)` gives 7 surface sources at z=20 m, x = 20, 92.5, 165, 237.5, 310,
382.5, 455 m.  All sources are at the same depth, so different source
positions are used for the split.  **Fixed initial split (0-based shot ids):
training {0,2,3,4,6}, validation {1,5}**, i.e. sources at x=92.5 m and
x=382.5 m (1-based shots 2 and 6).  Validation masks are zeroed in the
objective residual, trace weights, normalization energy and adjoint source;
preprocessing/filter is trace-wise and therefore masked consistently.

Selection rule for the Round-9 candidate family (fixed before the 100-step
validation runs were inspected):

1. Eligible runs are completed 100-iteration 1x10, 5-train/2-val runs using
   the fixed 4/3 coordinates, M0 start, bounds and objective scale.
2. Primary score = equal-weight mean over the two held-out shots of raw
   unweighted waveform normalized L2 misfit:
   `0.5 * ||pred - obs||_2^2 / ||obs_shot||_2^2` over all times/receivers.
3. Top set = runs with primary score within 10% relative of the minimum.
4. Stability D for top-set runs = mean over phi/cc/sw of
   `RMS(model_A - model_B) / (PCS_limit_high - PCS_limit_low)` between two
   independent starts: uniform M0 and a deterministic hand-perturbed M0
   (amplitude 0.02 around fixed ranges, no truth).  Both start from scratch
   on the same 5/2 split.
5. Choose the top-set run with smallest D (tie-break lower primary score).
   Validation shots are used for selection and are not an independent test.
   After locking parameters, rerun on all 7 shots from scratch; independent
   checks use new noise seeds and a separate blind geometry.

## Truth-use boundary

Truth baseline/monitor PCS models, layer values, true interface rows and
reservoir masks are used only to synthesize observations and for explicitly
labelled post-hoc metrics/figures.  They are never read by optimizers, filter
or window choices, trace weights, noise-cap estimates, early stopping,
support masks or model selection.
