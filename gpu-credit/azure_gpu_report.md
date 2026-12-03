# Part A — GPU credit check (read-only), 2026-12-02 ~20:00 PST

## What could be checked
| Item | Result | Evidence |
|---|---|---|
| Azure subscriptions | **Not readable.** Azure MCP `subscription_list` returned 401 "Azure credentials not found… run az login". `az account list` on the box: "Please run az login". | this report; tool call result in run transcript |
| Remaining credit / spend to date | **Not readable** (same auth failure). Known from memory only: $200 SonifySphere envelope, alerts $50/$100/$150/$180, paid analysis stops at $150. Actual remaining unknown. | memory (Nov 15 2026 plan) |
| GPU quota per region (NC/ND/NV) | **Not readable** (quota_usage_check needs auth). | — |
| Public retail prices | **Read** via public Retail Prices API (no auth). | gpu-credit/azure_retail_prices.txt |
| Other credits visible | Not checked beyond Azure (no other cloud connector in scope). | — |

## Linux USD/hr, pay-as-you-go retail (gpu-credit/azure_retail_prices.txt)
| SKU (GPU, VRAM) | On-demand | Spot (cheapest region) | Low-priority (Azure ML/Batch) |
|---|---|---|---|
| Standard_NC4as_T4_v3 (1x T4 16 GB, 4 vCPU, 28 GB) | 0.526 (westus2/3, eastus/2) | **0.1492 westus3**; 0.1790 southcentralus; 0.1804 eastus; 0.1942 westus2 | 0.105 |
| Standard_NV6ads_A10_v5 (1/6 A10 ≈ 4 GB, partial GPU) | 0.454 | 0.0839 (westus2/3, eastus) | 0.0908 |
| Standard_NV12ads_A10_v5 (1/3 A10 ≈ 8 GB) | 0.908 | 0.1678 | 0.182 |
| Standard_NC24ads_A100_v4 (1x A100 80 GB) | 3.673 | 0.6788 eastus | 0.735 |
| Standard_NC40ads_H100_v5 (1x H100 94 GB) | 6.98 | 1.56 eastus | 1.396 |
| Container Apps serverless GPU, westus3 | T4: 0.000073/s = **$0.263/hr GPU meter**; A100: 0.000529/s = $1.90/hr; plus vCPU+memory per-second meters (not fetched) | scale-to-zero, per-second | — |

## Read
- Cheapest full GPU that fits this work: **NC4as_T4_v3 spot, westus3, $0.149/hr** (on-demand $0.526/hr). 10 GPU-hours ≈ $1.50 spot / $5.26 on-demand + disk/egress.
- NV6ads_A10_v5 spot is cheaper ($0.084/hr) but is a 1/6 GPU slice (~4 GB VRAM); fine for inference, tight for U-Net training.
- Short bursty runs: Container Apps serverless GPU bills per second and scales to zero (T4 GPU meter ≈ $0.263/hr before vCPU/memory meters); Azure ML compute clusters bill the underlying VM rate (low-priority T4 $0.105/hr) and also scale to zero. For runs of minutes, ACA/AML avoid idle VM time; for multi-hour training, a spot NC4as_T4_v3 VM is cheapest per hour. (Per-docs knowledge: AML adds no surcharge over VM price; ACA serverless GPU usually needs a quota request — not verified here.)
- New subscriptions commonly have 0 vCPU quota for GPU families and for "Total Regional Spot vCPUs" — **unverified for Hades's account**.

## Needs Hades
1. Sign the box into Azure (e.g. `az login --use-device-code`, he completes the code in his browser) or check in the portal himself:
   - Cost Management + Billing → Credits/Budgets: remaining of the $200.
   - Quotas → Compute → filter "NCASv3_T4" (and "Total Regional Spot vCPUs") for westus3/westus2/eastus.
2. Decide spot vs on-demand and whether to request quota (≥4 vCPU NCASv3_T4 family; ≥4 spot vCPUs). Nothing was created or requested.
