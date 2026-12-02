# Étude Strata pour MAGI-2 (lecture seule, aucun build ni exécution)

Dépôt : fork Strata, branche `magi2`, commit `146df3c4`. Chemins relatifs à la racine du dépôt. Tout ce qui est marqué
(hypothèse) ou (estimation) est mon inférence, pas un fait lu dans le code. Aucune mesure n'a été faite.

## 0. Verdict

- Strata est un moteur **LLM autorégressif**. Le moteur principal `strata` est câblé en dur sur Qwen3.8-Flash-Next
  (2560 d'embedding, 512 experts, top-10) : `src/prefill/prefill.cpp:213`, `include/strata/core/geometry.hpp:23-40`.
- Mais la **forme "un binaire moteur par famille"** est déjà établie : `strata-q36` (Qwen3.6), `strata-dsv41` (DeepSeek V4.1)
  sont des exécutables séparés (`CMakeLists.txt:950-988`). Ajouter MAGI-2 = un 4e binaire `strata-magi2`, pas une
  modification de `generate.cpp`.
- Les briques vraiment réutilisables : streaming d'experts RAM->GPU par anneau pinned (prefill), parcours "layer-major"
  (experts lus une fois par couche pour tout un super-chunk), GEMM MoE groupé int8 `mma.sync s8`, Hadamard activation par
  bloc, index de poids "en place" (`tensors.txt`), parallélisme tensoriel 2 GPU du moteur DeepSeek, MMQ int8 de llama.cpp.
- À écrire : **attention bidirectionnelle longue (aucune FlashAttention non causale n'existe)**, modulation de pas de temps
  (AdaLN), RoPE 3D, LayerNorm, noyau int8 par canal de sortie, chargeur safetensors/ConvRot en C++, boucle de diffusion,
  VAE/décodeur, couche serveur non texte.

## 1. Organisation générale

**Documents d'entrée.** `AGENTS.md:1-22` (3 parties : app Tauri `apps/`, Terminal `strata_cli/` + `strata_control/`, moteur
C++ `src/` + serveur Python `serve/`), `CONTRIBUTING.md` (opt-in obligatoire, chemin par défaut inchangé octet pour octet,
builder CUDA/HIP/SYCL touchés, pas de mesure inventée), `docs/HOW_IT_WORKS.md`, `docs/MULTI_GPU.md`, `docs/SPLIT_ENGINE.md`.

**Où les architectures sont définies.**
- Enum de familles GGUF : `include/strata/artifact/model_family.hpp:15-20` (`Qwen4Exp`, `Qwen35Moe`). `model_family_runs()`
  (`:53`) ne vaut vrai que pour `Qwen4Exp` : le moteur principal refuse les autres.
- Géométrie compilée : `include/strata/core/geometry.hpp:23-40` ; `compiled_geometry_mismatch`
  (`include/strata/core/family_layout.hpp:99`) refuse tout fichier dont les formes diffèrent de ce que les noyaux ont compilé.
- Table des tenseurs par famille : `family_layout.hpp` (`layer_tensors` / `global_tensors`, `check_gguf_layout`).
- **Aiguillage de famille** : `src/program/generate.cpp:3360-3374` lit l'architecture GGUF au début de `main()` et bascule
  vers `strata::qwen35::run()`. DeepSeek n'est pas dans l'enum C++ : il a son propre exécutable (`CMakeLists.txt:977-988`) et
  l'aiguillage se fait côté Python via `cfg["arch"]` et `cfg["exe"]` (`serve/server.py:9665`, `FAMILY_MODEL_NAMES`).
- Ajouter une famille, par l'exemple : `src/qwen35/q36_main.cpp` fait 5 lignes ; tout est dans `src/qwen35/q36_engine.cu`
  (3972 lignes, en-tête `:1-22` : "pilote de couche pre-norm résiduelle plain, construit avec les noyaux de Strata") exposé via
  `include/strata/qwen35/engine.hpp` (`run(argc, argv)`). C'est le **gabarit le plus simple** à copier.

**Forward pass.**
- Moteur Qwen3.8 : `src/core/layer.cpp` (120 K), `src/core/verify.cpp` (fenêtres de vérification MTP/draft), prompt dans
  `src/prefill/prefill.cpp` (8015 lignes). Orienté "fenêtre de N tokens verify" pour le décodage spéculatif.
- Moteur Qwen3.6 (`q36_engine.cu`) : un pilote unique (`layer()` autour de `:1888-2000`), décodage par graphe CUDA, prompt par chunks.
- Moteur DeepSeek (`src/dsv41/ds4_model.cu`, 15047 lignes, hérité de Project Maya) : le plus complet (TP, layer-major, vision).

**Build.** `CMakeLists.txt` (3066 lignes). CUDA : `option(STRATA_ENABLE_CUDA)` `:80`. Archi par défaut : sm_120 (`:235`), mais
`86-real;89-real;120` si `STRATA_BUILD_DSV41` (`:230-233`), donc **sm_86 (3090) est une cible première classe**. Refus < sm_75
(`:264`). Cibles : `strata` (`:936`), `strata-q36` (`:950-971`), `strata-dsv41` (`:977-988`, `-DSTRATA_BUILD_DSV41=ON`,
séparé pour ne partager aucun symbole avec `strata_kernels`), `strata-split` (`:3063`, moteur "toutes cartes" sFNX).
ggml/llama.cpp : `STRATA_GGML_DIR` (`:2113-2114`), utilisé pour les noyaux **MMQ** uniquement (pas FlashAttention).

**Couche Python.** `serve/server.py` (10535 lignes, API OpenAI/Anthropic). Le moteur est un sous-processus lancé avec
`exe --serve ...` (`server.py:1210`), protocole **texte ligne à ligne sur stdin/stdout**, orienté ids de tokens :
`READY <ctx> stop` (`q36_engine.cu:3673`, `ds4_main.cpp:517`), `GEN <max_new> <sampling> rid=.. id1,id2,...` (`server.py:2784`),
réponses `T`, `DONE`, `STOP`, `PP`. `engine_args()` (`server.py:3782`) construit la ligne de commande depuis la config JSON
(`strata-<modèle>.json`). Routes HTTP : `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/images/generations`... Cette
dernière route **n'est pas un moteur de diffusion natif** : elle lance l'exécutable externe `sd-cli` de stable-diffusion.cpp
(`docs/IMAGES.md:1-12`). Précédent non-LLM = processus externe.

## 2. Chargement des poids

**Formats.** Entrée = **GGUF uniquement** pour les moteurs Qwen. Aucun lecteur safetensors en C++ (grep : seuls des scripts
Python dflash2 / `tools/dsv41/st.py` en lisent).
- Moteur principal : GGUF -> "pack" `index.txt` + `dense.bin` (+ `native_experts.txt` v4/v5, `hadamard.txt`). Constructeurs :
  `tools/strata_pack.py`, `tools/pack_index.py`, `tools/iq_pack.py`. Chargeur C++ : `include/strata/core/weights.hpp:1-35`
  ("index plat, copie chaque tenseur dans une arène à offset enregistré"), `src/core/weights.cpp`. Le moteur est GGUF-natif
  avec `--native` (blocs quantifiés conservés).
- Moteur DeepSeek : **pack "en place"**, pas de copie des poids. `tools/dsv41/pack_gguf.py:3-14` écrit `ds4.txt` (géométrie) et
  `tensors.txt` à côté des fichiers du modèle : `file <i> <nom>` puis `t <nom> <dtype> <fichier> <offset> <octets> <dims...>`.
  Parseur C++ : `src/dsv41/ds4_model.cu:395-451`. Les experts d'une couche/rôle forment un seul tenseur `[n_exp][out][in]`.
  Les dtypes reconnus : `src/dsv41/ds4_packinfo.cpp:36-50` (BF16/F32/F16/MXFP8/Q8_0 + types ggml quantifiés + trellis TQ).
  **C'est le meilleur point d'entrée** : un `tensors.txt` peut décrire des safetensors (offset absolu), il suffit d'ajouter
  un dtype `I8_CONVROT` et un parseur de l'en-tête safetensors côté Python.

**mmap / page cache / pinning.**
- Arène hôte des experts pinned (pages 2 Mo si possible) : `include/strata/core/pinned.hpp:1-17`, `src/core/pinned.cu`.
  Plafond de pin `STRATA_ARENA_PIN_GIB` (`pinned.hpp`, `arena_pin_cap_gib`).
- DeepSeek : fichiers mappés puis `cudaHostRegister` (`ds4_model.cu:3642`, `:6034`), lecture directe/parallèle
  (`open_direct`, `open_par`, `:455-457`), `--mmap-experts on/off/auto` (`:5836-5883`), `--ssd-cache N` GB, `madvise(WILLNEED)`
  bloquant sur plage froide (`:8087`). Les experts "CPU lane" sont lus **en place depuis les fichiers** si la RAM ne suffit pas.
  Ce mécanisme (RAM insuffisante -> lecture NVMe) est déjà éprouvé ; relevant car 114 Go int8 ne laissent presque rien sur 125 Go.

**Streaming hôte -> GPU, cache, prefetch.**
- Cache d'experts VRAM : `include/strata/core/expert_cache.hpp:1-34` (table de résidence `(couche, expert) -> slot`), rempli depuis un
  profil de routage (`tools/make_profile.py`; DeepSeek : `expert-profile.bin`, `data/dsv41/profile-*.bin`). Le décodage
  calcule les experts non résidents sur CPU (AVX-512/AVX2) : **inutile pour la diffusion** (calcul GPU borné).
- Prefill : anneau pinned + flux de copie dédié (voir §4).
- Copie DMA par lot : `docs/BATCHED_DMA.md` (`cudaMemcpyBatchAsync`, CUDA 13+, gain mesuré sur la soumission seulement, pas sur le débit).

**Répartition 2 GPU.**
- `--layer-split K|auto` (`generate.cpp:4046-4064`) : **pipeline** (couches contiguës par carte), pas du TP
  (`docs/MULTI_GPU.md:101-104`). Chaque carte garde une copie des poids denses + sa propre KV + un cache d'experts de ses couches
  (`MULTI_GPU.md:106-112`). Ordre de cartes, rôles Main/Helper/Off : `strata_control/gpu_roles.py`.
- **Tensor parallel réel : moteur DeepSeek**, `src/dsv41/ds4_model.hpp:59-66` et `ds4_model.cu:2695-2722` (`--tp`, défaut 2) :
  groupes de GPU de même type se partagent têtes d'attention, projection de sortie et la largeur FFN de chaque expert, somme via
  mémoire hôte mappée (pas de P2P). Dégradé automatiquement si la largeur d'expert ne se divise pas en blocs entiers.
- `strata-split` (sFNX, `docs/SPLIT_ENGINE.md`) : chaque carte a une part de **chaque** couche (TP), échange par mémoire hôte pinned,
  mais exige que **tous les experts tiennent en VRAM** et ne vise que Qwen3.8 : inapplicable à 114 Go sur 2x24 Go.

## 3. Noyaux

**GEMM denses (`include/strata/prefill/gemm.hpp`).** cuBLAS GEMM BF16 -> FP32 (`bf16()` `:42`), FP16 (`f16()` `:53`), et
`native()` (`:60`) : poids en blocs GGUF déquantifiés vers un scratch FP16/BF16 avant le produit. Activations arrondies en BF16
(`gemm.hpp:1-6`). Option `STRATA_DENSE_MMQ=1` : produit int8 via les noyaux MMQ de llama.cpp pour Q8_0 / K-quants.
sm_86 : tensor cores BF16 natifs, rien à faire.

**Décodage quantifié.** `src/kernels/cuda/native_mmvq.cu` (197 K), `iq_kernels.cu` (384 K) : MMVQ pour Q8_0, Q4_K..Q6_K, IQ1..IQ4,
MXFP4, NVFP4, trellis. Orientés GEMV (1-8 colonnes). Pas utiles pour un pas de diffusion.

**MoE groupé.**
- `src/prefill/moe_fused.cu` + `include/strata/prefill/moe_fused.hpp:1-14,24-26,60-95` : noyaux **int8 tensor-core propres à Strata**
  (`mma.sync.aligned.m16n8k32...s32.s8.s8.s32`, `moe_fused.cu:195`), tuiles de 64 lignes, pipeline `cp.async` 4 étages, activations
  arrondies en int8 une fois par token (échelle par 32), **groupage sur GPU** (count/scan/place, pas de sync hôte), un lancement par
  lot de <=128 experts lisant chaque expert là où il est (slot du cache ou slot de l'anneau, table de pointeurs en paramètres de
  noyau), SwiGLU + arrondi int8 de H en épilogue. Dimensions codées en dur (2560/640, blob Q2_0 de 1 382 400 octets) :
  `expert_source.hpp:14-17`. C'est **le meilleur gabarit** pour un noyau MoE int8 de MAGI-2.
- `src/prefill/moe_mmq.cu`, `moe_mmq_tab.cuh`, `moe_ws*.cu`, `moe_fused_iq.cu` (129 K) : variantes MMQ (llama.cpp) et IQ.
- Décodage : `s2_expert_grouped.cu`, `iq_kernels.cu` (`native_expert_grouped`).

**Routage MoE.**
- `src/kernels/cuda/native_router.cu:150-175` : softmax puis top-k, gabarit `route_topk<NE,K>` (une warp par token, NE multiple de 32,
  K<=32). Pas de biais de routeur ni de mise à l'échelle.
- `src/dsv41/ds4_kernels.cu:529-545` (`route_kernel`) : score `sqrt(softplus(logit))`, **biais de sélection additif**, `route_scale`,
  top-k jusqu'à 16, n<=1024, un bloc par token. Plus proche d'un routeur "sigmoid/aux-free" à la DeepSeek. À adapter si MAGI-2 en
  utilise un (hypothèse).

**Attention.** Voir §5 pour le blocage. Inventaire :
- `native_flash_attn.cu` : vecteur F16, **un seul token**, géométrie figée 24x256 / 2 KV, `capacity>=256, max_context<=256`, "not a 20K path"
  (`include/strata/kernels/native_flash_attn.hpp:8-25`). Inutilisable.
- `src/split/src/attn_prompt.cuh:1-8,12-48` (`k_pf_attn`) : attention de prompt WMMA f16 avec softmax en ligne (style Flash), mais
  `HD=256`, `ATT_QPK`, et portée causale par `kv_owned(pos0+t)` / listes de cellules. **Seule base "flash-like" du dépôt**, à adapter.
- `qsa_prompt_attn.cu` (134 K), `qsa_decode_attn.cu`, `qsa_select.cu` : attention clairsemée QSA propre au modèle Qwen3.8.
- `q36_engine.cu:1950-1999` (Qwen3.6, attention dense) : **scores matérialisés** par `cublasGemmStridedBatchedEx` (S = K^T Q, FP32), softmax causal
  `k_attn_softmax16` (`:440`, `n = min(P, pos0+t+1)`), puis P·V par un 2e GEMM, par tranches de `tq` lignes. Correct mais pas O(1) en mémoire.
- `src/dsv41/ds4_vision.cu:1-15,51,114-131,622-632` : **attention bidirectionnelle** (tour ViT), scores FP32 matérialisés par pièces,
  softmax `kSmT=512, kSmPer=20` => **10 240 clés max par ligne**. Précédent de poids de bloc b+1 copiés pendant le calcul du bloc b
  (double tampon), mais ne passe pas à 30-100 k tokens.

**Normalisations.** RMSNorm uniquement (`elementwise.cu:88`, `q36_engine.cu k_rms`, `native_gr_norm.cu`, `ds4_vision.cu:101`). **Aucun
LayerNorm, aucun AdaLN / modulation (scale-shift-gate par pas de temps)** : grep `adaln|modulat|timestep` ne ressort que des mots dans des commentaires.

**RoPE.** `src/kernels/cuda/rope.cu:97-113` : NeoX, rotation partielle (`n_rot < head_dim`), tables cos/sin précalculées, et
**`mrope_pos(mtab, pos, i)` : position par paire de fréquences** (chemin image de Qwen). `ds4_vision.cu:114-131` : RoPE **2D** (moitié des
fréquences sur la ligne, moitié sur la colonne). Pas de 3D (t,h,w) mais ces deux noyaux sont les points de départ ; avec une table cos/sin
construite côté hôte par token, la 3D tient dans `rope_neox_kernel` à condition d'avoir une table par token (`toff` indexe par position).

**Activations.** SwiGLU/SiLU (`elementwise.cu:72`, épilogues MoE), GELU erf (`ds4_vision.cu:178-181`). Rien d'autre.

**Hadamard.**
- `src/kernels/cuda/iq_kernels.cu:2166-2193` (`hadamard_rows_kernel`) + `hadamard_rows` (`include/strata/kernels/iq_kernels.hpp:107`) :
  `y = H_b (signes * x)` par bloc de `b` valeurs, `b` puissance de 2 dans [2, 1024] (`iq_kernels.cu:5432`), mémoire partagée, un bloc
  par (bloc, ligne). **b=256 est accepté.** Variante `hadamard_rows_f16` (`:5450`). Référence CPU : `src/kernels/cpu/hadamard.cpp`.
- Contexte d'origine : experts "Hadamard-folded" Gyro/APR (`include/strata/kernels/cpu/hadamard.hpp:1-14`) : poids `W' = W diag(s) H_b^T`,
  activation `H_b(s*x)` avant quantification. **Exactement la structure ConvRot** (rotation de l'entrée par groupes). Fichier `hadamard.txt`
  de pack (bloc, signes par largeur, rôles par couche). Appliqué dans `src/core/verify.cpp:1168-1170,2317-2323`.- EXL3 (trellis) dans `src/dsv41/vendor/exl3.cu` embarque aussi un `hadamard_inner.cuh` (cité `:6`), non lu en détail.

## 4. Chemin prefill (équivalent le plus proche d'un pas de diffusion)

- Doc d'en-tête : `include/strata/prefill/prefill.hpp:1-9` : chunk de T tokens à travers toutes les couches ; projections = GEMM tensor
  cores ; "experts groupés par expert : les résidents lus dans le tier VRAM, les autres **streamés depuis l'arène hôte via un anneau
  pinned sur un flux de copie**".
- **Streaming de tous les experts non résidents** dès `stream_all_min()` = 1024 tokens (`prefill.cpp:259-267`) : "presque les 512 experts sont
  routés à une telle taille", donc chaque couche streame tous ses experts dans l'ordre fixe, par un anneau de `ring_slots()` slots
  (<=1024, `RING_MAX`), pour que le moteur de copie travaille pendant les moitiés attention. **C'est le comportement voulu pour MAGI-2**
  (tous les experts touchés à chaque couche).
- Option `STRATA_PREFILL_ROUTED_STREAM` : saute les experts non routés (`routed_stream.hpp:1-12`) ; 47 % des experts streamés étaient
  inutiles à 1045 tokens, 15 % à 8192. Sans objet à 30 k+ tokens.
- **Layer-major** (`prefill.cpp:6520-6535`, `release-notes-0.2.7.md:20`) : un super-chunk de S tokens traverse **couche par couche** ; pour
  chaque couche, les moitiés attention de chaque sous-chunk, puis les experts **une seule fois** pour les S tokens (chaque expert streamé
  une fois, ses lignes de tous les sous-chunks dans un seul groupe MMQ), accumulation par token ; résiduels en VRAM ou en mémoire hôte
  pinned (`STRATA_PREFILL_LM_R=vram|host`). "Le trafic d'experts baisse d'environ S/512". Mesuré par les auteurs : 2x A4000 16 Go, premier
  token après un prompt de 32 K en 27,7 s au lieu de 141,8 s (notes 0.2.7). Activé par défaut sur 2 cartes CUDA en layer split.
  **Structurellement identique à un pas de diffusion**, mais l'attention y est causale et Qwen-spécifique.
- Débits publiés (RTX 5070 12 Go, `docs/DETAILS.md:50-62`) : 1,0-2,2 k tokens/s en prompt long avec experts streamés. Ces chiffres
  décrivent un modèle 35B-A3B-class Q2/IQ, pas du 114B int8 : ne pas extrapoler.
- Sizing (estimation, pas une mesure Strata) : si ~70 Go de poids int8 doivent transiter par pas pour 2x24 Go, à ~20-25 Go/s PCIe 4.0 x16
  par carte (x8/x8 sur la plupart des cartes mères grand public => moitié) on borne le pas à ~1,5-3 s de **transfert pur** même
  avec chevauchement parfait ; le calcul (6 B actifs x dizaines de milliers de tokens) vient s'ajouter ou se recouvrir. À mesurer avec
  la topologie réelle avant de s'engager.

## 5. Ce qui bloque un modèle non autorégressif

Rien ne bloque **si MAGI-2 a son propre binaire** (c'est la voie Q3.6 / DeepSeek). Tout blocage vient de la tentative d'étendre `strata` :

1. **Géométrie compilée** (`prefill.cpp:213`, `geometry.hpp`, `expert_source.hpp:14-17`, noyaux 512/10, MoE 2560/640) : refus du fichier si formes
   différentes (`compiled_geometry_mismatch`).
2. **KV cache** : cellules paginées par position, portée "vue par la ligne t" = `pos0+t` (causal) : `attn_prompt.cuh`, `q36_engine.cu:440`,
   `include/strata/core/session.hpp`. Rien pour une KV recalculée entièrement à chaque pas (en diffusion il n'y a pas de KV persistant entre
   pas, sauf éventuellement KV de contexte conditionnel figé).
3. **Masques causaux partout** dans l'attention de prompt (voir §3). Pas de masque bloc-causal (chunks vidéo) ni de masque arbitraire.
4. **Tokenizer** : hors moteur. Le moteur reçoit des **ids** (`GEN ... id,id,...`) ; le tokenizer vit côté Python (`serve/server.py`, `tok`).
   Pour MAGI-2, le texte est conditionné par un encodeur séparé (hypothèse) : sans objet dans le moteur.
5. **Boucle d'échantillonnage** : `src/kernels/cuda/sampler.cu`, `src/qwen35/sampling.hpp` : logits -> token. Pas de boucle de débruitage, pas
   de planificateur de bruit, pas de CFG. Spéculatif (MTP/DFlash/n-gram) = complexité inutile ici.
6. **Slots / conversations** : cache de conversation, parking, `--batch`, `--parallel` ; protocole `GEN`/`T`/`DONE` = flux de tokens. Un job de
   génération vidéo (minutes, sortie fichier/frames) ne rentre pas dans ce protocole ; il faut un protocole à lui (ex. `RUN <json>` ->
   `PROGRESS step/N` -> `DONE <chemin>`), ce que le sous-processus + `stdout` ligne à ligne permet sans toucher aux autres moteurs.
7. **HTTP** : routes texte uniquement ; `/v1/images/generations` délègue à `sd-cli`. Un MAGI-2 ne passera pas par `serve/server.py` sans route nouvelle.
8. **Licences / règles de contribution** (`CONTRIBUTING.md`) : si on veut upstreamer, nouvelle fonctionnalité en opt-in. Pour un fork privé, sans objet.

## 6. Évaluation

### Réutilisable tel quel ou presque

| Brique | Où | Remarque |
|---|---|---|
| Gabarit "nouveau moteur" | `src/qwen35/q36_main.cpp`, `q36_engine.cu:1-22`, `engine.hpp`, `CMakeLists.txt:950-971` | Copier la structure, pas le contenu |
| Bloc CMake CUDA sm_86 | `CMakeLists.txt:228-238, 977-988` | `-DCMAKE_CUDA_ARCHITECTURES=86` |
| Anneau pinned + flux de copie + événements | `prefill.cpp:217-267`, `include/strata/prefill/copy_events.hpp`, `routed_stream.hpp` | Cœur du streaming par couche |
| Arène hôte pinned / pages 2 Mo / plafond de pin | `include/strata/core/pinned.hpp`, `src/core/pinned.cu` | |
| Index de poids en place | `tensors.txt` (`ds4_model.cu:395-451`, `pack_gguf.py:3-14`) | Ajouter dtype int8 |
| Lecture NVMe directe/parallèle, `madvise`, SSD-cache | `ds4_model.cu:455-457, 5836-5883, 8087` | Utile si RAM < poids |
| GEMM MoE groupé int8 (mma s8) + groupage GPU | `moe_fused.cu`, `moe_fused.hpp` | Constantes à paramétrer |
| Hadamard activation par bloc (<=1024, 256 OK) | `iq_kernels.cu:2166-2193`, `iq_kernels.hpp:107` | Compatible ConvRot |
| TP 2 GPU via mémoire hôte (sans P2P) | `ds4_model.hpp:59-66`, `ds4_model.cu:2695-2722` | Précédent, extraction non triviale |
| Double tampon "poids du bloc b+1 pendant le bloc b" | `ds4_vision.cu:1-15` | Patron simple pour streaming par couche |
| RMSNorm, SiLU/SwiGLU, GELU, RoPE NeoX partiel + 2D | `elementwise.cu`, `rope.cu`, `ds4_vision.cu` | |
| Routeur top-k à biais + échelle | `ds4_kernels.cu:529-545` | si MAGI-2 en a un |
| cuBLAS BF16 / `Gemm::bf16` | `gemm.hpp:42` | projections denses |
| Protocole sous-processus stdin/stdout + lanceur Python | `server.py:1210, 3782`, `strata_control/` | Protocole à étendre côté nouveau moteur |

### À écrire

1. **Attention bidirectionnelle longue** (30-100 k tokens, probablement GQA, dims à confirmer) : noyau Flash non causal fp16/bf16, softmax
   en ligne, mémoire O(T). Départ : `attn_prompt.cuh` (WMMA + softmax en ligne), ou intégrer `fattn` de llama.cpp (`STRATA_GGML_DIR` existe
   mais seuls les MMQ sont compilés ; masque nul = non causal). Masques bloc-causaux si MAGI-2 génère par chunks (hypothèse à confirmer).
   Sur 2x sm_86 : pas de FA3/Hopper ; WMMA/mma.sync suffit.
2. **Noyau GEMM int8 par canal de sortie** (une échelle fp par ligne, pas de blocs de 32) : adapter `moe_fused.cu` (plus simple que Q2_0). Variante
   dense (hors MoE) idem. Alternative sans noyau neuf : repacker en Q8_0 (échelle répliquée x8, +6 % d'octets) et réutiliser MMQ/`native()`,
   au prix de bande passante PCIe perdue (qui est le goulot).
3. **Chargeur C++ pour poids ConvRot int8** (safetensors ou autre) : dtype dans `tensors.txt`, échelles, signes Hadamard par largeur (`hadamard.txt`).
4. **Modulation AdaLN / timestep embedding / LayerNorm**, patch embed, entrées de conditionnement texte, tête de sortie de bruit/vitesse.
5. **RoPE 3D** (t,h,w) : table par token, noyau `rope_neox_kernel` réutilisable.
6. **Routeur MoE** aux paramètres de MAGI-2 (nombre d'experts, top-k, biais, normalisation) : `route_kernel` DeepSeek à adapter.
7. **Boucle de diffusion** (planificateur, CFG éventuel, N pas), orchestrateur par couche pour 2 GPU (pipeline couches ou TP), **VAE/décodeur** audio+vidéo.
8. **Protocole moteur + route serveur** de génération longue (progression, annulation, sortie fichier) ; à côté de `serve/` ou directement
   dans le "cerveau" C# du projet serveur-ia, sans passer par `server.py`.
9. **Tests de parité** contre l'implémentation de référence (le dépôt a un cadre : `src/kernels/*_parity.cpp`, `tools/*/parity.py`).

### Recommandation de forme

- Créer `src/magi2/` + `strata-magi2` sur le modèle `strata-q36` (exécutable séparé, option CMake `STRATA_BUILD_MAGI2` OFF par défaut, comme
  `STRATA_BUILD_DSV41`, `CMakeLists.txt:977`), n'importer de `strata_kernels` que ce qui est neutre (RMSNorm, GELU, rope, Hadamard, cuBLAS),
  et copier-adapter `moe_fused.cu` plutôt que de le généraliser en place (le projet déconseille de toucher aux chemins par défaut).
- Streaming : pour un pas de diffusion, reprendre le **layer-major** avec S = tous les tokens (une seule fois par couche) plutôt que le
  prefill chunké. Ne pas reprendre le décodage (cache d'experts VRAM, CPU lane, MTP, fenêtres verify).
- 2 GPU : TP à la DeepSeek (têtes + largeur FFN, somme par mémoire hôte) ou pipeline par couches. Le choix dépend de la topologie PCIe réelle
  (x16/x16 vs x8/x8) et reste à mesurer.

### Non vérifié

- Je n'ai pas lu `ds4_model.cu` en entier (15 k lignes) ni `prefill.cpp` (8 k lignes) ; les numéros de ligne viennent de recherches ciblées.
- Je n'ai pas lu `exl3.cu` / `hadamard_inner.cuh` (Hadamard EXL3) ni le chemin d'attention de prompt de DeepSeek (MLA/indexeur).
- Aucune exécution, aucun build : les chiffres de débit cités sont ceux de la documentation du dépôt (autres GPU, autres modèles).
- Les hypothèses sur l'architecture de MAGI-2 (GQA, bloc-causal, routeur, texte via encodeur séparé, W8A8) ne viennent pas de ce dépôt.
