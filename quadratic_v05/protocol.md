# Three-batch directional confirmation

Follow-up written after v0.4. New independent seeds 63000–63255 in each of the same eight Gaussian scenarios. Freeze all v0.4 model, sampling, projection, loss and history settings. Pair the new policy with protect, single-batch t and legacy RMS on the new streams. All four policies execute prospectively, independently of event time and oracle loss.

Combine three consecutive one-sided within-batch t probabilities with Fisher's statistic at 0.05/32; require that the current projected mean is negative. Start filling the window after 51 past gradients, use full windows only, and invalidate stored evidence for the next step when a momentum update reverses the reference (nonpositive inner product). The two retained probabilities are scalars. Combining projections from moving states targets persistent negative support. The nominal cutoff does not guarantee pointwise safety after the mean or the reference changes. No threshold search.

Primary comparison is paired three-batch minus single-batch cumulative population loss over the 32 recovery updates. Secondary measures are the fraction of streams with a first-six-step alert, any false-direction alert under variance-only conditions, same-state gain, and final old-target loss. A useful trade should improve rank-one reversal recovery without a material deterioration in rank-one variance-only or isotropic recovery. Report all cells and paired marginal 95% intervals. These are exploratory results from a new protocol.

New data directory initially absent, expected outputs below 20 MB, one CPU thread, 32 MiB file cap, independent 10-minute hard stop. Inputs are generated online with no network or checkpoints.
