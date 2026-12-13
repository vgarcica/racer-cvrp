# Benchmark instances

`.vrp` files in CVRPLIB (TSPLIB) format and `.sol` files with the best known solution (BKS) used to compute gaps
(retrieved from CVRPLIB, http://galgos.inf.puc-rio.br/cvrplib/, in October 2026).

| Set | Instances | Source |
|---|---|---|
| X | 22 instances from X-n101-k25 to X-n1001-k43 | Uchoa, E., Pecin, D., Pessoa, A., Poggi, M., Vidal, T., Subramanian, A. (2017). New benchmark instances for the capacitated vehicle routing problem. *European Journal of Operational Research* 257(3), 845–858. |
| XL | 13 instances from XL-n1048-k237 to XL-n3287-k30 | Queiroga, E., Martinelli, R., Subramanian, A., Uchoa, E., Vidal, T. (2026). The XL instances for the capacitated vehicle routing problem. arXiv:2601.11467. |
| XXL | Leuven1–2, Antwerp1–2, Ghent1–2, Brussels1–2, Flanders1–2 | Arnold, F., Gendreau, M., Sörensen, K. (2019). Efficiently solving very large-scale routing problems. *Computers & Operations Research* 107, 32–42. |

The synthetic instances `S-n<n>-L<L>-s<seed>` (uniform customers in [0, 1000]², central depot, demands 1–10,
capacity round(5.5 L), so that routes hold about L customers) are not stored: the package generates them from their
name (`racer.instances.generar_sintetica`).
