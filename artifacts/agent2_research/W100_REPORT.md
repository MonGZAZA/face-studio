# W100 report: exact CGF-v11.2 RDF-232 OOF cache

## Run

The established `research/run_cgf_v11_2_dev.py` five-fold development procedure ran on Colab Pro NVIDIA L4. The first two attempts stopped before training because this worktree lacked two transitive research modules; both were staged into this isolated worktree. The third attempt completed in 239.53 seconds (model script elapsed 228.19 seconds), with no locked or external cohort access.

## Results and artifact

The run reproduced RDF-232 five-fold means of **5.51759 mm whole-face**, **2.19032 mm nose**, and **4.50670 mm exact 5,023-triangle scan RMS**, with **zero flips**. These match the existing v11.2 development summary to the reported precision.

The 2,377,485-byte compressed OOF cache contains 232 subject IDs, original fold assignments, targets, predictions, seed, and SHA-256 hashes for the source and geometric/scan inputs. Cache SHA-256: `0ab2266affefcb5c4b9cc4667ecb1359eb9ae56c3dc24a0c52ea0e7239c533fc`. Only this compact cache and the summary JSON were collected locally; the full final training checkpoint was not collected.

## Evidence

- [`W100_PROTOCOL.md`](W100_PROTOCOL.md)
- [`v11_2_rdf232_oof_cache.npz`](../v11_2_campaign/v11_2_rdf232_oof_cache.npz)
- [`v11_2_dev_results.json`](../v11_2_campaign/v11_2_dev_results.json)
- Bridge job: `20261228_215922_agent2_w100_v11_2_rdf232_oof_cache_retry2` (exit 0, NVIDIA L4)
