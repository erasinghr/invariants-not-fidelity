# HAI 21.03 data used in the real-data test

The real-data test of the paper (Sections 4.10 and 5.9) uses HAI 21.03 from the HIL-based Augmented ICS (HAI) security dataset of the Affiliated Institute of ETRI. The data are distributed by their authors under the CC BY-SA 4.0 licence and are **not** included in this repository.

## Obtaining the files

```bash
git clone https://github.com/icsdataset/hai.git
cd hai && git checkout 2a814ce     # commit used for the paper
ls hai-21.03                       # train1-3.csv.gz, test1-5.csv.gz (plain files, no Git LFS needed)
```

## Files used (SHA-256)

| File | Bytes | SHA-256 |
|---|---|---|
| `hai-21.03/train1.csv.gz` | 30,651,421 | `fdd0162315b32817ba665e2cc8990eb09c47c4edc29683a86b11dc9df062b3a9` |
| `hai-21.03/train2.csv.gz` | 31,430,645 | `c330af06a24f5fe3df864dddc0e9cbbbfd27db2e005bd32dc8ab3eb2ab356337` |
| `hai-21.03/train3.csv.gz` | 67,961,579 | `de09120c617bad5f4f3cab86705137fe7ced4b1123fb67ffdf67fd645f3d1b8f` |
| `hai-21.03/test1.csv.gz` | 6,149,549 | `532de41bed372206941609d05b763958f59abecfd63c8c123649f823452e445e` |
| `hai-21.03/test2.csv.gz` | 16,765,328 | `c5572e0ed19906107ceb56c4b4f40e165153fc7ba87b3506230d53d2478c29bb` |
| `hai-21.03/test3.csv.gz` | 15,477,098 | `bff835894baff0c73871bc01ece4f5cf759d455a049e808b012128767420caaf` |
| `hai-21.03/test4.csv.gz` | 5,602,841 | `51380fd28fd985b94a10cae3d8b80926becb3af9f233f2d3a38ab8be9482a482` |
| `hai-21.03/test5.csv.gz` | 13,199,829 | `f0d59308b167ed95d0e81fb3e27c906682c9b21d3dba0ab4c4d696565df35179` |

Check with `sha256sum hai-21.03/*.csv.gz`.

## Running the test

```bash
python scripts/hai/hai_p3_loloo.py --data /path/to/hai/hai-21.03 --out reports/hai_p3              # primary analysis
python scripts/hai/hai_p3_loloo.py --data /path/to/hai/hai-21.03 --out reports/hai_p3 --matched-fa # plus the post hoc analysis
```

About 13 minutes on two CPU cores with `--matched-fa`. Outputs: `hai_p3_raw.json` (per seed), `hai_p3_summary.json` (primary analysis: Table 9 and the H1 verdict), `hai_p3_matched_fa.json` (post hoc, Table 10). The post hoc analysis reuses the primary run's models, so it cannot change the primary result.

Facts found in the files and handled in the script: they hold 79 point columns (the documentation states 78); the attack table's loop assignment agrees with the per-process label columns for all 50 attacks (asserted); where the table's duration differs from the labels (A209: 159 s in the table, 199 s in the labels), the labels are used.

## Citation of the dataset

H.-K. Shin, W. Lee, J.-H. Yun, B.-G. Min, Two ICS security datasets and anomaly detection contest on the HIL-based augmented ICS testbed, in: Cyber Security Experimentation and Test Workshop (CSET '21), ACM, 2021.
