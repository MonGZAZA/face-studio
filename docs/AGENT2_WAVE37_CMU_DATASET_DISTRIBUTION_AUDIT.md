# Agent 2 Wave 37: CMU cohort distribution audit

**Date:** 2026-12-28
**Colab job:** `20261228_025811_agent2_wave37_cmu_dataset_distribution_audit`
**Hardware:** NVIDIA L4, 22.03 GB VRAM
**Outcome:** no public dataset download path or dataset license found in the inspected author repositories; the CMU cohort remains a high-priority access lead.

## Method

Three GitHub repository searches and the author’s public repository list were inspected. The account contained 48 repositories; 11 potentially relevant trees and their README files were reviewed. There were no API or tree errors. No videos, images, scans, meshes, archives, or model payloads were fetched. Colab job exit code was 0 after 46.02 seconds; `facePayloadDownloads=0`.

## Findings

The [CMU thesis](https://publications.ri.cmu.edu/storage/publications/2019/07/MSR_Thesis_Shubham_Agrawal.pdf) and [WACV paper](https://openaccess.thecvf.com/content_WACV_2020/papers/Agrawal_High_Accuracy_Face_Geometry_Capture_using_a_Smartphone_Video_WACV_2020_paper.pdf) describe 100 subjects with two iPhone X moving-camera profile sweeps each, 50–80 keyframes per sequence, and high-accuracy Artec Eva scans for 10 subjects. This is unusually close to the five-view uncalibrated input and true-surface evaluation needs.

The inspected author repositories did not expose the cohort. `shubhamag/MSR_Thesis_Shubham_Agrawal` contains thesis source/figures, not videos or scans. `shubhamag/unconstrained_face` is a small implementation of Roth et al.’s photometric-stereo approach and is not the cohort. Other matching repositories contain reconstruction code or unrelated resources. No README or tree entry supplied an official data URL, access form, or dataset license. The official CMU thesis publication page links the thesis but not a dataset download.

## Disposition

The cohort remains a strong technical candidate, but access and rights are unverified. Do not retrieve facial data until an official public distribution and terms are identified. No third-party contact or access request was made. The audit does not establish that the data are unavailable; it establishes that the inspected official publication and author repositories did not expose a direct route.

## Reproducibility

- Script: `research/agent2_wave37_cmu_dataset_distribution_audit_l4.py`
- Result: `artifacts/agent2_colab_explorer/agent2_wave37_cmu_dataset_distribution_audit_result.json`
- No model was trained or evaluated. **No model improvement was demonstrated.**
