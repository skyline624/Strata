# magi2_ref : référence PyTorch du forward MAGI-2 preview (jalon J0)

Référence lisible, CPU, qui charge les poids **une couche à la fois** depuis les safetensors int8 ConvRot
(`appmana/MAGI-2-preview-int8`) et produit les tenseurs de test (goldens) contre lesquels les noyaux C++/CUDA seront
comparés. Source suivie : `inference/model/magi2_preview.py` de SandAI-org/MAGI-2-preview (références `R:<ligne>` dans
`model.py`). Contexte : `docs/magi2/etude-magi2.md`, `plan.md`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `convrot.py` | Hadamard, règle du groupe, déquantification, linéaire ConvRot en 4 modes : `exact` (a), `w8a8`, `w8a16`, `bf16` |
| `ckpt.py` | Accès paresseux aux safetensors (`safe_open`), `ExpertBank` : un expert à la fois (`get_slice`) |
| `model.py` | Forward complet : adaptateurs, mHC, attention + puits, MLP dense, MoE multi-têtes, adaptateurs de sortie |
| `inputs_demo.py` | Le cas minuscule déterministe (2x4x4 video, 9 audio, 8 texte, t=731) |
| `check_checksums.py` | CRC-32 par tenseur (zlib) depuis les safetensors seuls, pour comparer à `strata-magi2 checksum` (J1) |
| `test_convrot.py` | Tests unitaires (H H = I, mode (a) = déquantifier puis multiplier, W8A8/W8A16 proches, poids réels) |
| `sandai_check.py` | Validation contre le **vrai** module SandAI exécuté sur CPU (voir plus bas) |
| `make_goldens.py` | Génère les goldens et `report.json` |
| `make_goldens_j2.py` | Jalon J2 : `j2_<politique>.safetensors` = entrée de la branche MLP/MoE après `pre_norm` (`layerN_mlp_h`) et taps `layerN_mlp_up`, `layerN_mlp_act` (couches denses), pour `test-mlp` / `test-moe` de `strata-magi2` (couches 0, 2, 39 ; politiques `port`, `sandai`) |
| `make_goldens_j3.py` | Jalon J3 (attention) : `j3_<politique>.safetensors` (cas minuscule, couches 0, 2, 39) et `j3_long_<politique>.safetensors` (N = 3970, couches 0 et 2) : entrée du bloc attention et taps intermédiaires, pour `test-attention` de `strata-magi2` |
| `sandai_check_j3.py` | Compare ces taps au vrai `layer.attention` de SandAI (mêmes entrées `attn_in`, politique `sandai`) -> `results/sandai_check_j3_results.json` |
| `make_goldens_j4.py` | Jalon J4 (forward complet) : `j4_<politique>.safetensors` = coefficients mHC, flux intermédiaires et sortie des normes finales (couches 0, 2, 39) ; pour `port`, l'enveloppe de bruit de la chaîne de 40 couches (`chain_tol`, `vel_tol`), pour `test-forward` de `strata-magi2` |
| `sandai_check_j4.py` | Le `Transformer.forward` complet de SandAI (adaptateurs, 40 couches, tri par modalité) contre `forward_sandai` -> `results/sandai_check_j4_results.json` |
| `sampler_golden.py` | Jalon J5 : le vrai `FlowUniPCMultistepScheduler` de SandAI (la classe seule, `diffusers` remplacé par de petits stubs) + le mélange CFG sur des tenseurs aléatoires : `sampler.safetensors` (5 cas : 100 pas shift 7 CFG 5 et 7, 10 pas shift 5, 2 pas, 1 pas), pour `strata-magi2 test-sampler` (sans GPU) |
| `make_goldens_j5.py` | Jalon J5 : la branche uncond du cas minuscule (autre texte, forward `port` complet, ~6 min CPU) et un pas CFG + scheduler SandAI : `j5_port.safetensors`, pour `strata-magi2 test-step` |
| `layerwise_precision.py` | Erreur d'une couche à entrée identique, politiques bf16 contre fp32 |
| `results/` | `sandai_check_results.json`, `sandai_check_j3_results.json`, `report.json`, `report_layerwise.json` (mesures de ce README) |

## Exécution (serveur, CPU uniquement, aucun GPU)

```sh
# depuis le PC : copier le code (le dossier sandai/ = copie de inference/ du dépôt SandAI, pour sandai_check seulement)
tar --exclude=__pycache__ -C tools/magi2_ref -cf - . | ssh serveur-ia 'tar -xmf - -C /mnt/donnees/serveur-ia-dev/magi2/ref'
ssh serveur-ia
cd /mnt/donnees/serveur-ia-dev/magi2/ref          # venv : ../ref-venv (torch 2.15 CPU, safetensors, numpy, einops)
../ref-venv/bin/python test_convrot.py             # quelques secondes
../ref-venv/bin/python sandai_check.py --layers 0,1,2,3,36,37,38,39 --chain   # ~15 min
../ref-venv/bin/python make_goldens.py             # ~17 min (3 forwards complets) -> goldens/
../ref-venv/bin/python layerwise_precision.py      # ~8 min
```
Variables : `MAGI2_WEIGHTS` (dossier des safetensors, défaut = chemin du serveur). Mémoire : une couche à la fois,
un expert à la fois (les couches MoE lisent ~2 Go de pages mmap, jamais plus de quelques centaines de Mo en RAM).

## Politiques numériques (`model.Policy`)

| Nom | Flux résiduel | Linéaires denses | Experts routés | Usage |
|---|---|---|---|---|
| `exact` | fp32 | mode (a) : x_rot @ (q*s)^T fp32 | idem | référence propre, **goldens principaux** |
| `sandai` | bf16 | poids déquantifiés arrondis bf16, `F.linear` bf16 | idem | comparaison au module SandAI (poids bf16) |
| `port` | bf16 | W8A8 (activation tournée en bf16 puis int8 par ligne, comme `int8_linear`) | W8A16 (x_hi + x_lo bf16) | numérique du port ComfyUI |

Dans toutes : normes, routeur, mHC, adaptateurs en fp32 ; attention q,k,v arrondis bf16 (sauf `exact`).
Choix faits comme dans le code SandAI : `x.to(bfloat16)` à l'entrée des couches (R:3138), coefficients mHC `h_pre/h_post/h_res`
arrondis au dtype du flux (R:3057-3099), `out*sigmoid(g)` puis cast bf16 avant `linear_proj` (R:2382).

## Validation contre le code SandAI (`sandai_check.py`)

Le fichier `magi2_preview.py` est chargé **tel quel** sur CPU (stubs de `triton`, `flash_attn`, `magi_compiler`, config pydantic ;
`torch.compile` neutralisé). Une vraie `TransformerLayer` SandAI est construite par couche (banques d'experts laissées sur `meta`),
ses poids sont les poids du checkpoint déquantifiés puis arrondis bf16. Seuls sont remplacés les noyaux CUDA/Triton :
`flash_attn_with_sink` -> SDPA PyTorch avec clé « puits » (formulation différente de la mienne : masque additif, pas de lse),
`flash_mh_moe_fwd` -> boucle PyTorch sur le format CSR de SandAI (`flash_mh_moe_global_sort` réel), `_hyper_connect/_apply_hpre` -> versions
fp32 (sémantique des noyaux Triton). Le routage (`_route`, `route.py`), les normes, mHC, split/merge, experts partagés, RoPE sont ceux de SandAI.
Entrées = le cas minuscule (49 tokens), politique `sandai`, mes taps comparés aux sorties de `attention`, `mlp` et à `_route`.

**Mesures** (`results/sandai_check_results.json`, les 40 couches, une même entrée par couche) :
- sortie de couche, erreur L2 relative : médiane **1,9e-4**, max **2,2e-3** (couche 27) ; couches 15 et 30 : égalité exacte (11 : 2e-7) ;
  ce sont des écarts d'arrondi bf16 (SDPA contre mon softmax, ordre d'accumulation).
  Couche 0 (dense) : 9,2e-4 ; couche 2 (MoE) : 1,3e-4 ; couche 39 (dense) : 7,5e-5.
- sortie d'attention seule : L2 rel. 0 à 2,1e-4 sur les 40 couches ; sortie MLP/MoE : 0 à 1,2e-2 (voir routage).
- routage : sur 36 couches MoE, 32 ont exactement les mêmes 6 experts pour les 588 (token, tête) ; 4 couches (5, 8, 27, 33) ont **1 couple
  (token, tête) sur 588** avec un expert différent (écart des poids jusqu'à 0,57), ce qui donne alors 7e-3 à 1,2e-2 d'erreur L2 sur la sortie MoE.
  Cause **supposée** : quasi-égalité de score+biais départagée différemment par un arrondi bf16 amont ; non démontré.
- deux chaînes indépendantes de 40 couches (SandAI contre moi, chacune enchaînée sur sa propre sortie) : L2 rel. 9e-4 après la couche 0, 4,5e-3
  couche 2, 1,6e-2 couche 5, 4,9e-2 couche 10, 0,09 à 0,12 couches 21 à 39 (max_abs / max|ref| = 0,27 en couche 39). C'est l'amplification du bruit bf16
  (dont les basculements de routage), pas un écart de logique : à entrée identique les couches coïncident à l'arrondi près.
  **Conséquence : ne jamais comparer un moteur C++ sur un forward chaîné ; comparer couche par couche, entrée imposée.**

## Goldens (`goldens/` sur le serveur, 322 Mo ; `make_goldens.py`)

Cas : latent video `[48,2,4,4]` (32 tokens), audio `[9,64]` (9), texte `[8,5120]` (8) = **N = 49 tokens**, `t_int = 731`, graine 0,
patch 1x1x1. Tous les tenseurs flottants sont en **fp32** (les valeurs « bf16 » sont des valeurs bf16 stockées en fp32), sauf mention.
Ordre des tokens : video (T,H,W row-major) | audio | texte. Modalité 0 video, 1 audio, 2 texte.

**`inputs.safetensors`** : `video_latent [48,2,4,4]`, `audio_latent [9,64]`, `text_emb [8,5120]`, `t_int [1] int64`, `tokens [49,5120]` (zéro-paddé à 5120),
`modality [49] int32`, `coords [49,9]` (t,h,w,T,H,W,refT,refH,refW), `time_emb [49,64]` (sinus du timestep, 0 pour le texte).
**`inputs_refimage.safetensors`** : même cas + une image de référence `ref_feat [48,1,2,3]`, `ref_special [5120]` ; N = 56 ; seulement l'assemblage
(coords, modalités, temps), pas de forward.

**`forward_exact.safetensors`** (référence propre), **`forward_port.safetensors`**, **`forward_sandai.safetensors`** (mêmes clés) :
| Clé | Forme | Contenu |
|---|---|---|
| `x_in` | `[49,12288]` | flux après adaptateurs d'entrée, temps écrasé sur les 64 premiers canaux (arrondi bf16 pour `port`/`sandai`) |
| `rope` | `[49,96]` | table RoPE `[sin 48 | cos 48]` |
| `layer{0..39}_out` | `[49,12288]` | flux (4 x 3072) à la sortie de chaque couche |
| `layer{0,2,39}_attn_core_out` | `[49,3072]` | sortie de l'attention avant porte sigmoïde et `linear_proj` |
| `layer{0,2,39}_attn_out` | `[49,3072]` | sortie de la branche attention (après `linear_proj`) |
| `layer{0,2,39}_mlp_out` | `[49,3072]` | sortie de la branche MLP / MoE |
| `layer2_router_idx` | `[12,49,6]` int64 | experts choisis (tête, token, rang) |
| `layer2_router_probs` | `[12,49,6]` | poids (scores gardés, L1, x4,9), même ordre |
| `layer2_router_scores` | `[12,49,256]` | sigmoïde des logits, avant biais |
| `layer2_moe_in`, `layer2_routed_out` | `[49,3072]` | entrée du MoE (après `split_linear`) et sortie routée (avant `merge_linear`) |
| `velocity` | `[49,64]` | vitesse finale : lignes 0-31 video (colonnes 0-47), 32-40 audio (0-63), texte = 0 |

Les entrées de couche i sont `layer{i-1}_out` (`x_in` pour i=0) : c'est la façon de tester une couche isolée (dense 0, MoE 2, dense 39).
Les `convrot_*` ci-dessous donnent les opérations unitaires.

**`ops.safetensors`** (opérations unitaires, graine 1234) :
`hadamard.H{4,16,64,256}` ; `convrot_dense.*` = vrai `block.layers.2.attention.linear_proj` : `q [3072,3072] int8`, `scale [3072,1]`, `x_bf16 [5,3072]` (BF16),
`x_rot_bf16` (BF16, rotation en bf16), `x_q [5,3072] int8`, `x_scale [5,1]`, `acc_int32 [5,3072] int32`, `y_exact`, `y_w8a8`, `y_w8a16`, `y_bf16`
(`[5,3072]`), `w_dequant_row0_3 [3,3072]` ; `expert_gate.*` et `expert_down.*` = vrai expert (couche 2, tête 3, expert 17, id 785) : `q`, `scale`, `x`,
`y_exact`, `y_w8a16`, `y_w8a8` (gate : x `[6,256]` -> `[6,1280]` ; down : x `[6,1280]` -> `[6,256]`, 5 blocs de 256) ;
`rope.{bands [16], coords_video_3x5x7 [105,9], table_video_3x5x7 [105,96], q_in/q_out [105,24,128]}` ; `rmsnorm.{x,w,y}` ; `swiglu7.{x [10,64],y [10,32]}` ;
`sinkhorn.{in,out}` `[10,4,4]` ; `attn.{q,k,v [40,24,128], sinks [24], out, out_no_sink_reference}`.

## Goldens J3 (attention) : `j3_<politique>.safetensors`, `j3_long_<politique>.safetensors`

Commande : `python make_goldens_j3.py --long-policies port,sandai` puis `python sandai_check_j3.py` (serveur, CPU, `OMP_NUM_THREADS=8`).
- `j3_{port,sandai}` (9,06 Mo) : cas minuscule (N = 49), couches 0, 2, 39, rejoué depuis `forward_<politique>` ; `attn_out` rejoué = golden J0 (erreur 0).
- `j3_long_{port,sandai}` (489 899 888 octets) : video `[48,5,24,32]` (3840) + audio `[77,64]` + texte `[53,5120]` = **N = 3970**, `t_int = 731`,
  `torch.Generator().manual_seed(0)` (video, audio, texte tirés dans cet ordre), couches 0 (multimodale) et 2 ; entrée = `pre_adapter` -> bf16 -> mHC attn (la même pour les deux couches, pas de chaînage).
- Tenseurs en **bf16** (valeurs déjà bf16, vérifié ; fp32 sinon, aucun cas ici). Clés : `layer{i}_attn_in [N,3072]`, `_attn_h [N,3072]` (après pre_norm),
  `_attn_g [N,24]`, `_attn_qkv [N,9216]` (avant split), `_attn_q_post`, `_attn_k_post [N,24,128]` (après RMSNorm, RoPE et cast bf16 : l'entrée de l'attention),
  `_attn_core [N,3072]` (sortie de l'attention avant porte), `_attn_gated [N,3072]` (après `*sigmoid(g)` et cast, avant `linear_proj`), `_attn_out [N,3072]` ;
  plus `modality int32 [N]`, `coords fp32 [N,9]`, `rope fp32 [N,96]` (`[sin48|cos48]`). Ordre des tokens : video | audio | texte.
- Temps CPU (8 threads) : cas minuscule < 1 s par couche ; cas long `port` 12 s (attention) + 0,3 s (mHC) par couche, `sandai` 8 s.

**Parité contre `layer.attention` de SandAI** (même `attn_in`, `flash_attn_with_sink` -> SDPA par groupes de 4 têtes ; `results/sandai_check_j3_results.json`) :
`attn_h`, `attn_g`, `attn_qkv`, `attn_q_post`, `attn_k_post` : **égalité exacte (0)** sur toutes les couches et tous les cas. Les trois derniers taps ne diffèrent que
par l'arrondi bf16 du noyau d'attention (SDPA contre mon softmax) :
| cas / couche | attn_core L2 rel | attn_core max/max\|ref\| | attn_gated L2 rel | attn_out L2 rel | attn_out max/max\|ref\| |
|---|---|---|---|---|---|
| tiny 0 | 2,5e-5 | 1,4e-3 | 3,6e-6 | 4,3e-5 | 8,9e-4 |
| tiny 2 | 1,0e-5 | 4,7e-4 | 1,1e-5 | 7,5e-5 | 1,9e-3 |
| tiny 39 | 3,2e-5 | 1,9e-3 | 3,9e-5 | 8,4e-5 | 2,9e-4 |
| long 0 | 3,0e-5 | 2,8e-3 | 2,0e-5 | 5,2e-5 | 7,6e-4 |
| long 2 | 2,5e-5 | 2,3e-3 | 3,0e-5 | 1,2e-4 | 3,0e-3 |
Ces écarts sont des différences d'un ulp bf16 (max_abs 0,004 à 0,03 pour des valeurs ~10) sur quelques éléments ; la parité `port` n'est pas comparée à SandAI (autre politique) mais ses goldens ont le même code.

## Goldens J4 (forward complet) : `j4_<politique>.safetensors`

Commandes (serveur, CPU, `OMP_NUM_THREADS=8`) : `python make_goldens_j4.py` (~8 min : 2 rejeux + 3 chaînes bruitées de 90 à 120 s) puis `python sandai_check_j4.py` (~4 min, ~10 Go de RAM).
Les entrées / sorties de chaque couche (4 flux), la sortie des adaptateurs d'entrée (`x_in`) et la vitesse finale sont déjà dans `forward_<politique>` (J0) ; `j4_<politique>` ajoute
(rejeu de `model.py` couche par couche depuis `forward_<politique>`, écart au golden J0 = 0 sur les trois couches, l'adaptateur d'entrée et celui de sortie) :
`layer{0,2,39}_mhc_attn`, `_mhc_mlp` `[49,24]` (pre | post | res en ligne, arrondis bf16), `_attn_in`, `_mlp_in` `[49,3072]` (entrée de branche après mHC), `_s2` `[49,12288]` (flux après la
branche attention), `post_h` `[49,12288]` (normes finales, texte = 0).

**Enveloppe de bruit** (`j4_port` seulement) : un moteur C++ ne reproduit pas la chaîne bf16 à mieux que le bruit amplifié par les 40 couches (0,1 sur le flux, 0,3 sur la vitesse).
`make_goldens_j4.py` mesure cette amplification : trois chaînes `port` (graines 0, 1, 2) où la sortie de chaque branche attention / MLP-MoE reçoit un bruit relatif gaussien d'écart-type
3e-3 avant l'arrondi bf16 (3e-3 = l'écart déjà mesuré du MoE W8A8x2 contre le golden W8A16 à routage imposé, 2,7e-3 sur la couche 2, J2 ; les couches denses sont à 3e-5, l'attention J3 est annoncée
à quelques 1e-3). Écart L2 relatif de chaque chaîne au golden `port` (`chain_noise`), tolérance `chain_tol` = 1,5 x le pire des trois, `vel_tol` idem sur la vitesse :
| couche | 0 | 1 | 2 | 5 | 10 | 20 | 30 | 39 | vitesse |
|---|---|---|---|---|---|---|---|---|---|
| pire des 3 chaînes bruitées | 1,12e-2 | 1,22e-2 | 1,48e-2 | 2,9e-2 | 6,9e-2 | 8,7e-2 | 1,32e-1 | 1,24e-1 | 0,303 |
| `chain_tol` (x 1,5) | 1,7e-2 | 1,8e-2 | 2,2e-2 | 4,4e-2 | 0,103 | 0,13 | 0,20 | 0,19 | 0,454 |
Dispersion entre graines ~10 %. Le bruit injecté est ~10 fois l'écart d'une implémentation indépendante correcte à la couche 0 (SandAI contre `model.py` : 9e-4), mais l'écart
sature au même niveau en fin de chaîne (~0,11) : à ce niveau la chaîne ne détecte plus que les grosses erreurs, la sortie des adaptateurs et la parité couche par couche (entrée imposée,
~1e-2) restent les vrais tests.

**Parité contre SandAI, forward complet** (`results/sandai_check_j4_results.json`, politique `sandai`, mêmes entrées, vrai `Transformer.forward` avec les remplacements de noyaux de `sandai_check.py`) :
- sortie de `PreAdapter` : égalité exacte (0) ; table RoPE de SandAI (ses propres bandes, qui égalent `pre_adapter.rope.bands` du checkpoint à 0) : égalité exacte ;
- `PostAdapter` de SandAI contre `post_adapter` de `model.py` sur la même entrée (`layer39_out`) : égalité exacte ;
- 40 couches chaînées (deux chaînes indépendantes) : L2 relatif du flux 9,2e-4 (couche 0), 4,5e-3 (2), 1,6e-2 (5), 4,9e-2 (10), 6,6e-2 (20), 0,116 (30), 0,108 (39) : même courbe qu'en J0 ;
- vitesse finale : L2 relatif 0,299 (video 0,335, audio 0,051), max_abs / max|ref| = 0,35 ; c'est du même ordre que les chaînes bruitées ci-dessus (0,28 à 0,30) : bruit bf16 amplifié, pas une erreur de logique.
La parité couche par couche à entrée imposée (40 couches, J0 : médiane 1,9e-4, max 2,2e-3) n'a pas changé : `model.py` n'a reçu que des taps (`layer_forward`, `post_adapter`), aucun calcul modifié.

## Goldens J5 (un pas avec CFG) : `sampler.safetensors`, `j5_port.safetensors`

Commandes (serveur, CPU) : `python sampler_golden.py` (secondes) puis `python make_goldens_j5.py` (~6 min, `OMP_NUM_THREADS=8`).
- `sampler.safetensors` : cas `c<j>_{steps, shift, scale, sigmas, timesteps, x0, vc, vu, x}` ; `x[i]` = l'échantillon après le pas i de `scheduler.step(vu + scale (vc - vu), t, x)` avec des vitesses factices
  indépendantes de x. `strata-magi2 test-sampler` (CPU, aucun appel CUDA) : sigmas et timesteps **identiques bit à bit**, échantillon à 7,6e-6 (100 pas, CFG 5), 9,9e-6 (100 pas, CFG 7), 5,7e-7
  (10 pas), 0 (1 et 2 pas) en L2 relatif. Le bruit float32 de torch lui-même (float32 contre float64, mêmes entrées) est 1,1e-5 et 1,5e-5 : la tolérance est 2e-5.
- `j5_port.safetensors` : la branche uncond (`text_u [5,5120]`, graine 1 ; mêmes latents video / audio et même t = 731 que `inputs.safetensors`) comme `forward_port` : `x_in`, `rope`, `layer{i}_out`, `velocity`,
  plus `coords` et `modality` (entrées assemblées) ; et le pas complet : `step_xv_next [32,48]`, `step_xa_next [9,64]` = scheduler SandAI (shift 7, 100 pas, démarré à la position de t = 731, donc
  ordre 1 sans correcteur) appliqué à la vitesse CFG (5,0 video / 7,0 audio, `uncond + g (cond - uncond)`) des vitesses cond (`forward_port.velocity`) et uncond. Valeurs d'entrée du pas :
  les tokens video / audio de `inputs.safetensors`. Le CFG de SandAI : texte négatif (`use_negative_prompt: true` dans `magi2_preview.json`, ~1 600 caractères), image de référence gardée dans
  l'uncond (`use_ref_for_uncond: true`), pas de cfg_trick / rescale / skimmed (tous désactivés dans cette config).

## Erreurs mesurées (cas minuscule, entrée = bruit gaussien, pas des données réelles)

**Opérations ConvRot** (`test_convrot.py`, matrices aléatoires) : H H = I à 1e-6 pour g = 4, 16, 64, 256 ; mode (a) = déquantifier puis multiplier à < 1e-5 relatif ;
W8A8 < 3 % et W8A16 < 1e-4 relatif au mode (a). Le test sur le poids réel `layer2.attention.linear_proj` passe.

**Une couche à entrée identique, bf16 contre fp32** (`results/report_layerwise.json`, entrée = sortie fp32 de la couche précédente) :
| Politique | Couches denses 0,1,38,39 (L2 rel.) | 36 couches MoE : min / médiane / max |
|---|---|---|
| `sandai` (bf16) | 4,8e-3 / 3,5e-3 / 2,7e-3 / 2,2e-3 | 5,1e-3 / 7,1e-3 / 1,2e-2 |
| `port` (W8A8 + W8A16) | 1,1e-2 / 6,3e-3 / 4,4e-3 / 2,6e-3 | 7,2e-3 / 1,1e-2 / 1,9e-2 |
Plus grand max_abs / max|ref| sur une couche : 3,5 % (`sandai`), 4,9 % (`port`). Routage de la couche 2 identique à `exact` pour 97,4 % (`sandai`) et 93,0 % (`port`)
des (token, tête). **Tolérances raisonnables pour un noyau C++ : ~1e-2 L2 relatif par couche en W8A8, davantage à l'endroit des basculements de routage.**

**Forward complet, chaîné** (`results/report.json`) : écart L2 relatif de la vitesse finale à `exact` : `sandai` 0,287, `port` 0,290 (video 0,32 ; audio 0,05 et 0,08).
L'erreur de la sortie de couche contre `exact` monte de 0,5 % (couche 0) à ~5 % (couche 10) et ~11 % (couche 30). Cause : bruit bf16 + basculements de routage,
amplifiés sur 40 couches. Le forward de référence en bf16 n'est donc pas reproductible à mieux que ~10 % de la vitesse sur une entrée de bruit : la parité d'un moteur
se vérifie couche par couche.

Temps CPU (8 threads, serveur chargé) : forward complet 5 à 6 min par politique.

## Ce qui n'est pas vérifié, incertitudes

1. **Noyau d'attention FA3 avec puits** (`magi_attn_extensions`) absent : la correction `out*exp(lse)/(exp(lse)+exp(sink))` et le fait que le logit du puits s'ajoute
   tel quel (non divisé par le scale) sont déduits de `etude-magi2.md` et du port ComfyUI (`_sink_attention_inputs`, sink/scale sur la clé). Deux formulations
   indépendantes (mon softmax, SDPA avec masque additif) concordent, mais aucune n'est le vrai noyau. Pas d'arrondi bf16 de P (matrice de probabilités) modélisé.
2. **Noyau Triton des experts** (`flash_mh_moe/triton`) absent du dépôt cloné : arrondis intermédiaires (hidden bf16 ou fp32, place du facteur `prob`, accumulation)
   inconnus. Mes experts sont validés contre ma propre boucle CSR indépendante, pas contre ce noyau.
3. **Poids originaux bf16 non disponibles** : l'erreur propre à ConvRot (0,7 à 0,9 % annoncés) n'est pas mesurée ici. `sandai_check` valide la logique, pas la fidélité du checkpoint.
4. `router.bias` = `expert_bias_ema` (confirmé : `magi2_checkpointing.py` et `convert.py` du port), pas `expert_bias`.
5. Précision du flux : bf16 d'après `TransformerBlock.forward` ; la politique `exact` (fp32) n'est pas ce que le modèle exécute, c'est une référence propre.
   Le noyau mHC Triton accumule en fp32 puis arrondit une fois en bf16 ; `sandai_check` utilise cette sémantique (option `--unpatched-mhc` pour le chemin bf16 CPU de SandAI : **non lancée**).
6. Longueur de texte : 8 tokens ici (réel : 350 à 7000, N ≈ 59 k). Latent video : 32 tokens, pas de test à taille réelle ; la précision de l'attention sur 60 k tokens n'est pas couverte.
7. Entrées : bruit gaussien, `t = 731` arbitraire ; pas de vrais embeddings Qwen (qui ont des canaux aberrants) ; pas de sample batch CFG. La RoPE du texte est l'identité (échelle nulle), vérifiée ici par construction, pas par un test contre le modèle.
8. Images de référence : assemblage des coordonnées reproduit depuis `preview_data_proxy.py` mais **aucun forward** avec image n'a été lancé ni comparé.
9. Correspondance gate/up/down des experts (noms du convertisseur) et transposition `[E,out,in]` : vérifiées par les formes et la plausibilité (vitesse de sortie d'écart-type ~1,2 video / ~1,0 audio, sans NaN), pas contre les poids d'origine.
10. Le port ComfyUI n'a pas servi de référence : SandAI s'exécute sur CPU (les stubs ci-dessus suffisent), donc aucune comparaison avec le port n'a été faite.
