**Current status — 2 November 2026**

Phase 2A and the explicitly requested exploratory Phase 2B balance pilot are
complete. No further jobs need to run. Historical STATUS.md/Phase 2B deferrals
are superseded by this continuation; original results were preserved.

- Less compressed VQ f4 reconstruction passes the recorded screen:
  validation PSNR 32.39 dB, SSIM 0.906, DINO cosine 0.955.
- Both continuous KL f8 and VQ f4 now have native and PCA-space GMM results
  for K=1,4,8,16. No satisfactory reconstruction/generation tradeoff was found
  with only 32 fitting images. PCA loses detail, while native isotropic
  mixtures produce corrupted draws and overfit small components.
- All smoke/full jobs completed with exit 0; saved-artifact audits passed.
- Clean teacher data remains 64 images. Original 1,024-image cache is likely
  on atlas under /home/juntingwu/.gmmd/outputs/exp4_interval_replacement/generation/teacher/.
  Atlas is not resolvable from this cluster. The user will supply a reachable
  path later if found. No teacher generation is authorized by this continuation.

Read [Phase 2B conclusions](phase2b_balance/INTERPRETATION.md),
[full GMM results](phase2b_balance/REPORT.md),
[f4 reconstruction report](AUTOENCODER_F4_REPORT.md), and
[cache search](cache_search_vq_f4/SEARCH_REPORT.md).
