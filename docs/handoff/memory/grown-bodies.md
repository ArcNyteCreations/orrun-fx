---
name: grown-bodies
description: Read for why the grown-from-anatomy body path was dropped and what data it used
---
Status: superseded by import-base (2026-12-20)
- Plan was traits -> skeleton -> muscle/fat -> skin store (PR 453 grown hand merged). Judges rejected per-bone tissue fields ("flesh abomination") and raw anatomy surface as skin.
- Data lessons: HSRD-100 scans are CLOTHED (useless); real tissue data = medical imaging: USC Hand MRI (CC BY 4.0, 4 adults x 12 poses), TotalSegmentator CT (CC BY 4.0, adults 15-98), Pediatric-CT-SEG. Smithsonian CC0 life casts for validation only. Too few subjects for learned modes.
- Owner decision 2026-12-15: no poly scans living in the product; scans used once in build tools, ship only the fitted model.
- Gotchas: Z-Anatomy .l meshes are mirrored; Zenodo blocks cloud IPs.
- Owner later: bodies "read dwarf or lumpy clay"; see grown-tissue-p3.
