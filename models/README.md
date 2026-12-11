# AI wall model

`best.pt`: the weights of Reconstructa's wall model (PyTorch). The main notebook downloads it by itself.

| Version | Date | Data | Validation (held-out CubiCasa plans, aged) | Notes |
|---|---|---|---|---|
| v1 | 27 Nov 2026 | CubiCasa5K, 4,151 training plans, 396 validation | IoU 0.66 · precision 0.74 · recall 0.86 | First model. 20 rounds × 400 steps × batch 8, Colab T4, about 2.4 h. |

- Small U-Net (about 7.8 million parameters): grey scan in, wall probability per pixel out.
- Every training piece is "aged" to look like an old scan. In 30 % of the pieces, walls are emptied to their outline
  (walls drawn as two thin lines).
- Not yet measured on our own old drawings: that needs hand-traced masks ([ANNOTATION_GUIDE](../docs/ANNOTATION_GUIDE.md)).

**Licence**: trained on **CubiCasa5K** (Kalervo, Ylioinas, Häikiö, Karhu, Kannala, *CubiCasa5K: A Dataset and an
Improved Multi-Task Model for Floorplan Image Analysis*, 2019; Zenodo record 2613548), licensed **CC BY-NC-SA 4.0**.
This model carries the same terms: non-commercial use only, with attribution, and shared under the same licence.
