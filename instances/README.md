# Benchmark instances

`.vrp` files in CVRPLIB (TSPLIB) format and `.sol` files with the best known solution (BKS) used to compute gaps
(retrieved from CVRPLIB, http://galgos.inf.puc-rio.br/cvrplib/, in December 2026). `bks.csv` lists the size of each instance and the
cost and number of routes of its BKS, and it is the file that the tables use.

| Set | Instances | Source |
|---|---|---|
| X | the 100 instances | Uchoa, E., Pecin, D., Pessoa, A., Poggi, M., Vidal, T., Subramanian, A. (2017). New benchmark instances for the capacitated vehicle routing problem. *European Journal of Operational Research* 257(3), 845–858. |
| XL | the 100 instances | Queiroga, E., Martinelli, R., Subramanian, A., Uchoa, E., Vidal, T. (2026). The XL instances for the capacitated vehicle routing problem. arXiv:2601.11467. |
| XXL | Leuven1–2, Antwerp1–2, Ghent1–2, Brussels1–2, Flanders1–2 | Arnold, F., Gendreau, M., Sörensen, K. (2019). Efficiently solving very large-scale routing problems. *Computers & Operations Research* 107, 32–42. |

The synthetic instances `S-n<n>-L<L>-s<seed>` (uniform customers in [0, 1000]², central depot, demands 1–10,
capacity round(5.5 L), so that routes hold about L customers) are not stored: the package generates them from their
name (`racer.instances.generar_sintetica`).
