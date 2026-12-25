# How this repository was prepared

The scripts and saved results were taken from the authors' version-controlled project on 25 December 2026.

- **Saved results.** Every CSV, NPZ and JSONL file in `analysis/` is a byte-for-byte copy.
- **Scripts.** For publication, only the wording of comments, docstrings and messages was edited in the 24 scripts listed below, and one variable was renamed in `Y_ozet_ek_v1_2026-12-05.py`. The syntax trees of the original and the published scripts are identical apart from text constants and this name, so no computation changed. `01_data_audit_v2_2026-10-01.py`, `04a_excel_audit_v1_2026-10-01.py` and `Z_sinama_v1_2026-12-24.py` are unchanged copies.
- **Tables and figures.** `Z_tablolar_v2_2026-12-25.py` and `Z_sekiller_v2_2026-12-25.py` generate the final tables and figures from the saved results.
- **Implementation notes.** `Z_sapmalar_v1_2026-12-24.md` was edited in the same way as the scripts.
- **Definitions.** `analysis_definitions/README.md` is an English translation. The commit identifiers and times are those of the original version history.
- **Not included.** The dataset, console and progress logs, and intermediate reports.

The original files and the complete version history are available from the authors on request. `MANIFEST.csv` lists the size and SHA-256 of every file.

| File | SHA-256 of the original | SHA-256 of the published file |
|---|---|---|
| `analysis/02_features_v2_2026-10-01.py` | `dd86a6701e8a4391a64bb26c364e4392002f16987284dc3c445801cce209a612` | `a9b4f43bf97675beada2db71e49e15afca96b32c93032b42b06aded04c68846b` |
| `analysis/02_features_v3_roi_2026-10-01.py` | `a1b04e207dca1707f36499cabc7339588240e7beba2c4665e4acf1b295d80f31` | `452df221d2c6e9eb2ece1de30e56f55bcb80ffe5ca95f540c1b3e5cf01a8a049` |
| `analysis/04b_leakage_v1_2026-10-01.py` | `54ad91fa8418610e81882d8f4e89480af5aa256ccf04a0f871d2a56a242c56bc` | `1c760b6d962894af281ec55ecbcfaac6dacda46d9cf63a9d6233f94f2fbace29` |
| `analysis/07_amplitude_decomp_v1_2026-10-02.py` | `d05984ef6a454721cfca86938316be64fb65fc562f87b7f8fb2225d79923a823` | `ffbedf219159a168e5825531c9e7dc9e4348211fea3f54875edf3c846f41620e` |
| `analysis/07abc_source_decomp_v1_2026-10-02.py` | `c12a6a67d4dc049363ec5dc134e397f60dbf74eeae66c4c70b5a33ecd1fcc45a` | `9f5fb3718582c484ea49240570d85c673e2f1fee5e64ff0ba49ccc44ea117daf` |
| `analysis/07de_transfer_longblock_v1_2026-10-02.py` | `66b8866beacb3bbccc511889e6cd86705792115f5f42e2fe795475e55f5de0ee` | `8e5850488a083cfcfef95b188852848f5c5aad3dd3d9e3e6aba7d23d61c3e4eb` |
| `analysis/07f_longblock_transfer_v1_2026-10-02.py` | `1479143a57cf31649e48e2a36d32d2dc223d6373bb4de59af21975808f375510` | `3933d274fdf5e7689bbc675c20aeeef51018fe809a4f86b10da9329b68cbda32` |
| `analysis/11_integrity_v1_2026-10-03.py` | `7c7253469e4675ec89fcf39da737a56db44125a999061b3356029919ad31f911` | `6a60ce88e40783c014119faf622d4acd90ad501ac93aaece958f651f8cb6ba84` |
| `analysis/Y10_seviye_v1_2026-12-05.py` | `c957f2c28a5d59e1d5728e9e264bafd20c7046ba868ff60b3d291184b458e201` | `b39169ff14121f3441a0b94477e95949f845db4a9d690a8c5d15ecd7f971d050` |
| `analysis/Y5_grup_ici_v1_2026-12-04.py` | `b22df663faf3f068d742348ebf1b1f29a1710d149b1c2feae92f2940ebe748bf` | `ccafbbd7f6211fae4c226259f0ec63218b42d915b0d69a6d950ca3298ea7bf86` |
| `analysis/Y7_topografi_v1_2026-12-04.py` | `1c943f05b847bfc64e2490bdee10518aa0381de07021f89bc85edce6748b2428` | `d1b02c4df7be062ab82770b200351f4d18b909072285c04d88a7c1953212f6bb` |
| `analysis/Y9_sizinti_v1_2026-12-04.py` | `94b53c9a6ec4339f3ab32adfc443d38ca69b587019e3703a5e44dd8ef1cdc8d6` | `de8e6788c73227f81334c2ed78848a735988a894e5fd704258729d163caeb27b` |
| `analysis/YF_ozellik_v1_2026-12-04.py` | `3e7ad5a7218282b4428d6211f7726b956a2aefe7cdaff82dcb02e21ac4192b63` | `945c51942412694fa1bd8c0815723dfce02ee49481e4aec7a7ad26b0c97c6fa0` |
| `analysis/Y_calistir_v1_2026-12-04.py` | `b82b3fba063027834a80de63c381b95a8ef50c0f7f7b09ce860d7a60e46c2869` | `b090b2a908486d3e4be7770914e8cdc9d9847e56f10390b7b66d9b6e746d6d90` |
| `analysis/Y_ctv_v1_2026-12-04.py` | `f9266dd9f10205041beff8a3c0157722d0c5f5dd62a61eca5ffb7614648dd90a` | `70f67d39b019ad47f0af297b87b01c37a2f8c5192488c13a5115d824b71229fb` |
| `analysis/Y_ek_v1_2026-12-05.py` | `15a7dba2d8a8b207f3ca3390a4451fc0072fd32c84c7251905c8b4cbbc683279` | `8e8bddd6e05fbe3aa3f32c2c7bdc9f6e913e0475f3bfbfb530ee041687330127` |
| `analysis/Y_ozet_ek_v1_2026-12-05.py` | `d58d5fbd8210631be9721f110d52b4b3e42cf85666ced290cc4d53297a00fdb0` | `105a3e0fde883553cdc85548ec69bd00c763f0824c178926e7ef186ada4b4de0` |
| `analysis/Y_rapor_v1_2026-12-04.py` | `b2af65245b675fff3ed397ff954cf19636589136eef74b0e965e09dc92d6efc1` | `4058a161e4f850490e9a985dfdb6e508780d9208ea937935f52460ae99f7d3dc` |
| `analysis/Z_calistir_v1_2026-12-24.py` | `137697922b7d249eec4d85203c6fae0520127e330d0bcfc0c6b9c746c454c7a1` | `d2b6cd4dda34b5626a56a240155b53322b26dd5323008985163a97c87f0bbc4a` |
| `analysis/Z_ctv_v1_2026-12-24.py` | `ee20ec21def2e09363909b4b182655522c743816d74aee69cebb56f51cabd553` | `adaa9c0f625b4c71520c4cd4f6fece32e2a665fa4dfd034885fbc48d5f4b6213` |
| `analysis/Z_ek_v1_2026-12-25.py` | `db8e77e3f3d26ceb6c64bb0b6813f7bcad68bb6c7aa5b7413a21ff7d5602b675` | `da92be4877e2feffdf60935a6cccc1a592fa46712e00a0bd5127bf84f4c0a088` |
| `analysis/Z_rapor_v1_2026-12-24.py` | `4a1a12b188c22213cf5d94d956fee10791513f3b711b0b7c499642098b12628e` | `fe43364ed392d9a9de97f83b2594ab64f1027c6ce626677901c0c8fad0512ae5` |
| `analysis/Z_sapmalar_v1_2026-12-24.md` | `ba82b870aa1b872c3c186a9c86b70a7db39b629148773faff694e7e0f7d4b94e` | `a763a75c40887fe8a3f00a9bbea02f4f28b9718fd0d7e41bfb68d7dacfa53d51` |
| `analysis/Z_zamanlama_v1_2026-12-24.py` | `3dd2dbf320af038d79d275910702d02fa8aeb3437d4276589fa1f67a3ff01e92` | `055d46d09c73e07948bcb4de571cd81836b6c1d481f2d8452c392944260afadf` |
| `analysis/metrics_gd.py` | `6625c739f26527256354c6ecf74262b4dfdb02b7df4eedee4c3e0730d7dda55f` | `551691684484b84b3e6fab6e62c6e2ca5861e670b726acf6a603413d58f752d8` |
