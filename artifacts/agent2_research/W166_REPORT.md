# W166 report — frozen v11.2 selected-input transfer (partial negative)

## Design

The original W100 training inputs, training source, seed, and five subject-disjoint folds were frozen. Each fold model was trained on original W100 inputs, then scored on each held-out W164 input arm. The runner verified subject order, targets, fold IDs, and baseline OOF parity (absolute tolerance `1e-6`) before scoring selector arms. All seven streamed arms reported zero retained triangle flips.

## Streamed means

These are whole/nose/scan means in mm. The condition arm scored 8.2977/5.9674/5.6282; uniform W156 7.7452/5.4264/5.3227; uniform trajectory 8.0502/5.5215/5.7168; random1 8.3034/5.6910/5.9660; random2 8.2184/5.6068/5.8599; random3 8.1741/5.6375/5.8372; shuffled-quality null 8.4070/5.7766/5.6076. Each arm is worse than W100 (5.5176/2.1903/4.5067 mm) on all three means.

## Serialization failure and evidence limit

Colab L4 job `20261229_130210_agent2_w166_frozen_v112_input_transfer_retry2` ran for 304.13 seconds and exited 1 after all metric calculations. Final JSON serialization referenced `original_sha` from the outer launcher, but that name was not defined in the injected trainer's execution namespace. The `done.json` therefore lists no collected outputs; no per-subject candidate OOF cache or paired confidence intervals are available locally. The streamed means support a negative exploratory result only. The user asked to wrap up after this run; no retry or further GPU job was started.
