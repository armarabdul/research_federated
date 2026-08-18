# References Needing Your Confirmation

**Status date:** 2026-08-18 (updated after the exhaustive pre-submission search)

No bibliographic detail below was invented, guessed, or reconstructed. Where a source could not
be confirmed against an indexed record, it is marked **UNVERIFIED** and excluded from the
revised manuscript. No paper has been silently substituted for another.

---

## 1. Where I searched for the original sources

The search was exhaustive across the project and your user profile.

| Location / method | Result |
|---|---|
| `*.bib`, `*.bibtex`, `*.ris`, `*.nbib`, `*.enl` anywhere in the project | **none found** |
| `*.pdf` in the project | 7 files — all are figures I generated; no source papers |
| `*.doc`, `*.docx`, `*.odt`, `*.rtf`, `*.xml` in the project | **none found** |
| DOI / arXiv / URL strings in every project `.md`, `.txt`, `.tex`, `.py`, `.html` | one only: arXiv:2007.14390 (Flower), in `MTech_Project_Report.md` |
| Reference managers (Zotero, Mendeley) | **not installed** |
| `C:\Users\kfazl\Downloads` | no bibliography files; unrelated coursework PDFs only |
| **Earlier manuscript versions found** — `Desktop\scs09\research paper\paper1.doc`, `paper2.doc`, `M.doc`, and `Desktop\scs09\final_3.docx` | **all four carry the identical reference list**: author, title, year only. **No DOI, no URL, no journal, no volume, no page numbers, no publisher.** |
| `Desktop\scs09\` report documents (`Shaheen_report09.docx`, the project-title `.docx`) | no reference sections |

**Conclusion:** the workspace contains **no additional bibliographic metadata** beyond what was
already in the submitted PDF. Every stored copy of the reference list is the same
author–title–year string. There is nothing further to recover locally, so verification had to
rely on indexed publication records.

---

## 2. Reference verification table

| Reference | Found? | Exact source found | Bibliographic details verified? | Used in revised manuscript? | Recommended action |
|---|---|---|---|---|---|
| **[4]** Sharma, P., Singh, R., & Gupta, A., *A Comprehensive Review on Federated Learning Based Disease Detection Models*, 2023 | **No** | No publication matches this title + authors + year. Nearest real item is *"A comprehensive review on federated learning based models for healthcare applications"*, first author **Shagun** Sharma, 2023 — **different title**, different author list | **No** | **No** | Send the actual paper, or confirm removal. I will **not** assume the Shagun Sharma paper is the intended source |
| **[5]** Abbas, M., Khan, M. A., & Alharbi, F., *Federated Learning in Smart Healthcare*, 2024 | **No** | Several papers share similar wording; none matches this author/title/year combination | **No** | **No** | Send the actual paper, or confirm removal |
| **[6]** Ali, S., Rahman, M., & Hassan, K., *Federated Learning in Healthcare: Security, Challenges and Applications*, 2024 | **No** | No matching record | **No** | **No** | Send the actual paper, or confirm removal |
| **[8]** Li, Y., Wang, P., & Zhao, X., *Implementing Federated Learning in Healthcare*, 2025 | **No** | No matching record. Also **never cited** in the submitted body text — it was an orphan entry | **No** | **No** | Safe to drop: it was uncited even in the original |
| **[9]** Pais, R., Kumar, A., & Singh, P., *Healthcare Federated Learning: Applications and Challenges*, 2025 | **No** | No matching record | **No** | **No** | Send the actual paper, or confirm removal |
| **[10]** Kim, J., Lee, S., & Park, H., *Federated Learning for Heterogeneous Electronic Health Records*, 2026 | **No** | No matching record. A 2024 *Scientific Reports* paper on heterogeneous EHR systems exists but has different authors and a different title | **No** | **No** | Send the actual paper, or confirm removal |
| **Miloudi et al.** (in-text only) | **No** | No reference entry exists in **any** version of the manuscript. Attributed in text to `[9]`, but `[9]` is "Pais et al." | **No** | **No** | Send the actual paper, or confirm removal |
| **Nasajpour et al.** (in-text only) | **No** | No reference entry exists in **any** version. Attributed to `[6]`/`[7]`, neither of which is Nasajpour | **No** | **No** | Send the actual paper, or confirm removal |

### Previously corrected and now verified (for completeness)

| Reference | Found? | Exact source found | Verified? | Used? | Action |
|---|---|---|---|---|---|
| [1] Zhang et al. | **Yes** | F. Zhang, D. Kreuter, Y. Chen, S. Dittmer, S. Tull, T. Shadbahr, *et al.*, "Recent methodological advances in federated learning for healthcare," *Patterns*, vol. 5, no. 6, **2024** | **Yes** (Cell Press / arXiv:2310.02874) | **Yes**, as `[2]` | Author list and year corrected |
| [2] Li et al. | **Yes** | S. Li, P. Liu, G. G. Nascimento, X. Wang, F. R. M. Leite, B. Chakraborty, *et al.*, "Federated and distributed learning applications for EHR and structured medical data: A scoping review," *JAMIA*, 2023, doi:10.1093/jamia/ocad170 | **Yes** (arXiv:2304.07310 / JAMIA) | **Yes**, as `[4]` | Author list corrected (cited authors belong to a different fMRI paper) |
| [3] Liu et al. | **Yes** | B. Liu, N. Lv, Y. Guo, Y. Li, "Recent advances on federated learning: A systematic survey," *Neurocomputing*, vol. 597, art. 128019, **2024** | **Yes** (Neurocomputing) | **Yes**, as `[3]` | Co-authors and year corrected |
| [7] Dhade et al. | **Yes** | P. Dhade, P. Shirke, "Federated learning for healthcare: A comprehensive review," *Engineering Proceedings*, vol. 59, no. 1, art. 230, **2023** | **Yes** (MDPI, doi:10.3390/engproc2023059230) | **Yes**, as `[5]` | Co-authors and year corrected |

### Verified references added for the revised content

| Purpose | Verified record | Verified via |
|---|---|---|
| FedAvg — the algorithm implemented | H. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas, *AISTATS*, PMLR 54, 2017, pp. 1273–1282 | DBLP |
| Gradient leakage (Reviewer 1) | L. Zhu, Z. Liu, S. Han, "Deep Leakage from Gradients," *NeurIPS 32*, 2019, pp. 14747–14756 | DBLP |
| Gradient inversion | J. Geiping, H. Bauermeister, H. Dröge, M. Moeller, *NeurIPS 33*, 2020 | DBLP |
| DP-SGD (what real DP requires) | M. Abadi *et al.*, *ACM CCS*, 2016, pp. 308–318, doi:10.1145/2976749.2978318 | DBLP |
| Secure aggregation (not implemented here) | K. Bonawitz *et al.*, *ACM CCS*, 2017, pp. 1175–1191, doi:10.1145/3133956.3133982 | DBLP |

---

## 3. Which Related Work claims are weakened by the removals

The revised manuscript already excludes [4], [5], [6], [8], [9], [10]. Section II currently
cites nine verified references, distributed as follows:

| Subsection | Citations present | Support status |
|---|---|---|
| II-A Federated learning in healthcare | [1] McMahan, [2] Zhang, [3] Liu | **Well supported** |
| II-B Healthcare and EHR applications | [4] Li, [5] Dhade | **Adequate**, but thinner than ideal — two reviews now carry the whole subsection. The removed [5]/[6]/[9] were the smart-healthcare and applications citations that would have broadened this |
| II-C Privacy and security concerns | [6] Zhu, [7] Geiping, [8] Abadi, [9] Bonawitz | **Strongest subsection** — all four are canonical primary sources |
| II-D Limitations of existing work | **none** | ⚠️ **Weakest point.** This is the critical-analysis subsection Reviewer 1 asked for, and it currently attributes its claims collectively ("Across the reviews above…") without inline citation markers. The removed references were the ones originally supporting the non-IID, communication-overhead, scalability, and security claims here |
| II-E Research gap and positioning | **none** | Acceptable — this states the paper's own position, not others' findings |

**Specific claims in II-D that would read as unsupported to a careful reviewer:**

1. "Client data in real deployments are non-IID… many studies report a single partition and a single random seed."
2. "Communication cost is frequently acknowledged but rarely measured."
3. "Comparisons are often made only against centralized training, omitting the local-only baseline."
4. "Most studies use benchmark datasets partitioned artificially, so the *hospitals* are simulated."

**Recommended remedy — choose one:**

- **(a)** Supply the real sources for [4], [5], [6], [9], [10] so the original support can be restored; **or**
- **(b)** Attach the existing verified reviews [2], [3], [5] explicitly to claims 1–4 (all three are systematic reviews that survey exactly these limitations, so they can legitimately carry these statements); **or**
- **(c)** Soften II-D to describe the limitations as observations motivating this study rather than as findings attributed to the literature.

Option (b) is the smallest change and keeps the section defensible without any new reference.
I have **not** applied any of these — it needs your decision.

---

## 4. What I need from you

1. **For [4], [5], [6], [9], [10] and Miloudi / Nasajpour** — send the actual papers (DOI, PDF,
   or full citation), or confirm removal. **[8] can be dropped without loss**: it was never
   cited even in the submitted version.
2. **Choose a remedy (a), (b), or (c)** for Section II-D above.
3. Confirm whether any of the additional canonical references already present in
   `MTech_Project_Report.md` (Rieke, Yang, Brisimi, Kairouz, Konečný, Li/FedProx, Nasr,
   Dwork & Roth, Beutel) should be added. I will verify each one individually before use.

Until you respond, the revised manuscript cites **only** the nine verified records listed in
Section 2.
