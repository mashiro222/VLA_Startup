# Findings

H200 baseline+B3+A complete. C-l010 retry16424947 running. Missing C-l100 and raw150; lambda10 excluded by user.
Actor and critics are 128x3 ReLU with no hidden LayerNorm. DSRL Appendix B recommends LN. Cost max10 bootstrapping with UTD20 is a candidate cause, not isolated. Cost true bound58.26 vs B-s030 final3684.96.
Main source remains frozen; worktree isolates new behavior.

Official pi0 reference commit 7f48937d4553e95244cd81c79236a3256df80597: Linear-LN-ReLU in critic, LearnedStdTanhNormalPolicy does not pass use_layer_norm. Current main differs in min reward ensemble and entropy backup as well as missing critic LN. Do not change multiple scientific knobs in the first online LN test.
