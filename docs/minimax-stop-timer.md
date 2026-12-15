# MiniMax experiment cutoff

This fork-only branch arms a host timer on `tokenspeed-mi355x-01`; it allocates
no GPU tensors. At the user deadline it removes only containers whose names
start with `ts-minimax` and records GPU usage. Other containers are untouched.
The detached process is independent of the GitHub job and checks for ten minutes
after the cutoff. The local GitHub enforcer separately stops dispatch and cancels
unfinished experiment runs. Timer status and cleanup evidence live under
`$RUNNER_WORKSPACE/.minimax-deadline-dec15`. This is not a public PR change.
