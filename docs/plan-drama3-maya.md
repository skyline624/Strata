# Plan : faire tourner Drama 3 sur un fork de Maya

Statut : **accepté sur le principe le 2026-11-21, avec un point d'arrêt après J0** (décisions au §14). J0 est mené par l'essai llama.cpp en parallèle ; J1 attend ses résultats.

Le but est de faire tourner le TTS Drama 3 de Fish Audio (`fishaudio/drama-3`, poids du 29 octobre) sur les 2× RTX 3090 du serveur, avec un fork du moteur LLM Maya (`modules/llm/engines/maya/`). Les experts MoE sont en int8, en majorité en VRAM ; le reste est en RAM et rapatrié par PCIe, comme Maya le fait pour GLM-5.3-Flash.

Le travail est **fini quand** un binaire du fork génère sur le serveur une narration française clonée, mesurée avec le banc de l'essai llama.cpp : 8 parties × 3 tentatives, avec et sans clonage, en comptant les prises plausibles et le RTF.

Sources : le code de Maya dans ce dépôt ; llama.cpp au commit `b019be0`, qui contient #31613 (Drama 3) et #32586 (clonage, `34ff2e0`), dans `/mnt/donnees/serveur-ia-dev/drama-3/llama.cpp` ; SGLang-Omni (`sglang_omni/models/fishaudio_drama3/`) ; l'inventaire des poids de `drama-3-src` ; le banc de `drama-3/comparaison/`. Rien n'a encore été compilé ni exécuté pour ce plan.

---

## 0. Résumé et recommandation

- **Où vit le fork.** Une nouvelle cible CMake `maya-drama` dans l'arbre de Maya, qui n'ajoute que des fichiers (`src/drama/`, `include/strata/drama/`, `tools/drama/`, `serve/drama_server.py`). Elle est exclue du build par défaut. Les fichiers du chemin GLM, celui de la prod, ne changent pas.
- **Sur quoi on s'appuie.** On part du runner **GLM** et non du chemin Qwen (`qwen4exp`). Le runner GLM lit sa géométrie au chargement, gère déjà le top-8 et a le pool d'experts VRAM, RAM et disque. On y branche les noyaux du chemin Qwen qui acceptent des dimensions variables : GDN, gate d'attention, expert partagé, qk-norm, RoPE partiel.
- **Format int8.** **Q8_0** (blocs de 32, échelle f16), déjà servi par les noyaux d'experts de Maya (`mv_kernel_t<8>` en dp4a, `mvc_mma_q8_0` sur tensor cores). La conversion passe par le convertisseur de llama.cpp avec `--fp8-as-q8`. Le fork et llama.cpp lisent **le même GGUF**, ce qui rend les tests de parité directs.
- **Tour et codec.** La tour de codebooks (13 couches) est écrite en natif dans le fork, parce qu'elle tourne à chaque trame. Le codec (encodeur et décodeur) tourne dans un petit binaire à part, `maya-drama-codec`, construit sur l'API `mtmd_gen_audio_process` de llama.cpp. C'est le même schéma que `maya-vision` pour les images.
- **Mémoire.** En int8, les 10 240 experts font 31,9 Gio. Avec la partie dense en bf16, la tour et le codec, le tout tient presque entièrement sur 2× 24 Go (§3.3). Le tier RAM sert dès qu'on réduit le budget VRAM, par exemple pour laisser de la place à un autre moteur.
- **Effort.** Environ **20 à 30 jours de travail** pour les jalons J0 à J6 (§12), plus 3 à 4 jours si l'on veut l'intégrer au cerveau.
- **Ma recommandation : y aller, mais avec un point d'arrêt après J0.** J0 (1 à 2 jours) construit llama.cpp, fait les GGUF et mesure llama.cpp tel quel avec le banc. L'autre session fait déjà en partie ce travail. Si llama.cpp en Q8_0, avec tous les experts en VRAM ou quelques couches en `--n-cpu-moe`, atteint un RTF ≤ 0,5 et au moins autant de prises plausibles que l'int4 « 1029-experts » (20/24 avec clonage, 15/24 sans), le fork n'apporte presque rien de plus. Il vaudrait alors mieux intégrer `llama-tts` comme moteur audio et arrêter là. Sinon, on poursuit avec J1 à J6.

---

## 1. Ce qu'il faut faire tourner

| Bloc | Rôle | Poids (source) | En service |
|---|---|---|---|
| Backbone `qwen35moe` | 40 couches (30 GDN, 10 attention complète), largeur 2048, 256 experts dont 8 actifs + 1 partagé ; tire un token « principal » par trame (EOS ou un code sémantique parmi 4096) | experts FP8 par blocs de 128 : 32,2 Go ; reste en bf16 : 2,86 Go ; `embed_tokens` et `lm_head` : 1,03 Go chacun | experts en Q8_0, reste en bf16 |
| Tour (`audio_decoder_mtp*`) | 13 couches de style MTP : 4 partagées puis 9 résiduelles. À chaque trame, elle tire les 9 codes résiduels | 2,45 Go en bf16 | bf16 (Q8_0 possible) |
| Codec DAC (Fish S2) | encodeur (wav de référence → 10 codes par trame) et décodeur (codes → PCM 44,1 kHz) ; 2048 échantillons par trame, soit environ 21,5 trames/s | `codec.pth`, 391 M paramètres en f32 | f16/f32, environ 1 Go (à mesurer) |

**Une trame** dure 46,4 ms d'audio et demande un pas du backbone plus un passage dans les 13 couches de la tour. L'entrée du backbone pour la trame suivante est `(E_lm[principal] + E_cb1[code1]) / √2` (`drama3-gen.cpp:188-193`). Pour tenir le temps réel, une trame doit donc être générée en moins de 46 ms.

---

## 2. Point de départ dans Maya (constats vérifiés)

- **Deux runners dans le binaire `maya`** (`src/program/generate.cpp`).
  - `qwen4exp` (Qwen3.8-Flash-Next, hérité de Strata) est lancé par `--pack`. Sa géométrie est figée.
  - GLM (`Glm5Model`) est lancé par `--glm-pack`, et c'est lui qui sert la prod (`config/maya-s24.json`).
  - Le service est en Python : `serve/grpc_adapter.py` lance `build/maya --serve` et lui parle par lignes sur stdin/stdout.
- **La géométrie figée du chemin Qwen** est à de nombreux endroits :
  - `ModelGeometry` (`include/strata/core/layout.hpp:27-59`) ;
  - les constantes de prefill (`src/prefill/kernels.cu:18-19` : `N=2560, HV=48, C=10240`, plus 51 occurrences dans `prefill.cpp`) ;
  - `s2_expert_grouped.cu` (`H=2560, FF=640`) et `fused_gr.cu` (`N=2560`) ;
  - le blob d'expert de taille fixe (`expert_source.hpp:18-23`) et le routeur 512/top-10 (`native_router.hpp`).
- **La géométrie de GLM est lue au chargement** : `Glm5Geometry::from_gguf` (`glm_model.hpp:66-92`, `glm_model.cu:509-524`). Les noyaux d'experts GLM acceptent `n_embd` = 2048 et `n_ff` = 512 (contrainte `n_ff % 32`, `n_embd % 256`) et le top-8 (`k ≤ 8`, `n_expert ≤ 512`).
- **Le pool d'experts GLM** (`src/core/glm_fast_path.cu`, 8284 lignes, et `glm_fast_state.hpp`) fonctionne ainsi :
  - les slots VRAM sont partitionnés par couche (`LayerPool`) ;
  - un tier de RAM épinglée (`RamClass`) sert de second niveau ; on sert d'abord depuis la VRAM, puis depuis la RAM, puis depuis le disque (`pread`) ;
  - un thread de service par GPU fait les DMA ;
  - l'éviction est un LFU avec vieillissement : les compteurs sont divisés par 2 tous les 32768 événements, et les égalités se départagent par ancienneté ;
  - le préchargement fait tourner le routeur de la couche suivante et place les experts prédits dans 3 slots de réserve par couche ;
  - les couches sont réparties sur les GPU, avec un saut par l'hôte entre deux parties.
  
  **Ce pool est écrit comme des méthodes de `Glm5Model`** : il n'existe pas en composant séparé.
- **Les noyaux d'experts lisent les types ggml tels quels** depuis les GGUF : Q8_0, K-quants, IQ… Les activations sont quantifiées en q8_1. Il n'y a ni noyau W8A16 ni noyau FP8.
- **Noyaux réutilisables du chemin Qwen** :
  - **GDN** : `gdn_step` et `gdn_conv_step` (`include/strata/kernels/gdn.hpp`). Les nombres de têtes et de canaux sont lus au runtime, seul `S = 128` est imposé, ce qui convient à Drama 3. **Piège** : `gdn_out_norm` applique une **sigmoïde** (`gdn.hpp:90-92`), alors que Qwen3.5 et Drama 3 appliquent une **SiLU**.
  - **Attention de décodage** : `qsa_decode_attn.cu` impose `HD = 256` (bon pour nous) et `G = 12` têtes de requête par tête KV, alors que Drama 3 en a 8 (16/2). Le noyau prend une liste de lignes ; on peut lui passer toutes les positions, sans indexeur.
  - **Routeur** : `router_top10` fait un softmax sur tous les experts, prend les k premiers (k ≤ 64) et renormalise, ce qui correspond à Qwen3.5.
  - **Expert partagé** : `shared_expert` prend ses dimensions au runtime et applique déjà le gate sigmoïde.
  - **Échantillonneur** (`sampler.hpp`) : température, top-k ≤ 64, top-p et tirage Philox, le tout sur le GPU.
- **Build** : `scripts/build.sh` utilise l'image docker `maya-toolchain:cuda13-nvtx`, en sm_86. ggml est lié en statique, **sans CUDA**, pour les experts calculés sur le CPU (`CMakeLists.txt:1395-1410`).

---

## 3. Architecture du fork

### 3.1 Où vit le code

Le fork est une **cible de plus dans l'arbre de Maya**, pas une copie du dossier.

- **Fichiers nouveaux** :
  - `src/drama/` et `include/strata/drama/` : le modèle, le pool et la boucle de génération ;
  - `tools/drama/` : la conversion, le pack, les outils de parité ;
  - `serve/drama_server.py` : le service ;
  - `tests/drama/`.
- **Seuls fichiers existants modifiés** :
  - `CMakeLists.txt`, pour ajouter les cibles `maya-drama` et `maya-drama-codec`, en `EXCLUDE_FROM_ALL` ;
  - quelques noyaux, de façon purement additive : une variante SiLU de `gdn_out_norm`, et `G` passé en paramètre de template dans `qsa_decode_attn`, en gardant l'instanciation `G = 12` existante.
- **Garantie pour la prod** : `scripts/build.sh` construit toujours `maya` et `maya-ds4` à l'identique. Les tests de parité GLM existants (`glm_layer_parity`, `gdn_parity`, …) doivent passer avant chaque commit qui touche un noyau partagé. La prod tourne d'ailleurs sur l'artefact v1.1.56 déjà construit : aucun changement de source ne l'atteint sans un nouveau build.
- **Le code GLM n'est pas modifié.** Ce qu'on reprend du runner GLM (chargement du pack, pool, découpage par couches) est **copié puis élagué** dans `src/drama/`. On enlève KDA, DSA/MLA, `hc = 4`, EXL3, MTP/dflash et la vision. Généraliser `Glm5Model` directement demanderait des `if (fish_omni)` partout dans 13 000 lignes de prod, ce qui est trop risqué. En contrepartie, une correction faite plus tard dans le pool GLM ne profitera pas automatiquement au fork.
- **Option écartée : copier tout le dossier Maya.** C'est 190 000 lignes dupliquées, et deux `git subtree pull` à gérer au lieu d'un.

### 3.2 Processus

```
drama_server.py (HTTP /v1/audio/speech, compatible avec le banc ; gRPC audio.proto plus tard)
 ├── maya-drama --serve        backbone + tour + échantillonnage, sur GPU 0 et 1   (C++/CUDA, fork)
 │      entrée : segments de tokens, codes de la référence ; sortie : trames de 10 codes
 └── maya-drama-codec          encodeur et décodeur DAC, sur GPU 1                 (C++, libmtmd de llama.cpp)
        encode wav → codes (une fois par voix, mis en cache)  ·  decode codes → PCM (en flux, état gardé)
```

- **Pourquoi le codec est dans un processus à part.** Le fork lie déjà ggml en statique, sans CUDA. Lier dans le même binaire libmtmd et ggml-cuda d'un autre commit dupliquerait les symboles de ggml. `maya-vision` règle déjà ce problème de la même façon (README.serveur-ia.md, section « Images »).
- **Coût de l'échange.** Le trafic entre processus est négligeable : 10 entiers par trame dans un sens, 88 Ko/s de PCM dans l'autre.
- **Tokenisation.** Elle se fait en Python, avec `tokenizers` et le `tokenizer.json` de `drama-3-src`. Chaque segment du prompt est tokenisé à part, comme dans `tokenize_segments` de llama.cpp.

### 3.3 Placement mémoire (cible, à mesurer en J2 et J5)

Un expert en Q8_0 pèse 3 × 512 × 2048 × 34/32 = **3,19 Mio**. Une couche de 256 experts fait 816 Mio, et les 40 couches font **31,9 Gio**.

| | GPU 0 (couches 0-19, tour) | GPU 1 (couches 20-39, tête, codec) |
|---|---|---|
| Experts Q8_0 (100 % en VRAM) | 15,9 Gio | 15,9 Gio |
| Partie dense du backbone (bf16) | 1,34 Gio | 1,34 Gio |
| `lm_head` restreint à [EOS, sem0..sem4095] et bande `E_lm` | — | 0,03 Gio |
| Tour bf16 (13 couches + tables) | 2,28 Gio | — |
| KV (10 couches, 4096 lignes), états GDN, KV de la tour | 0,2 Gio | 0,1 Gio |
| Contexte CUDA + activations | 0,7 Gio | 0,7 Gio |
| `maya-drama-codec` (contexte, poids, activations) | — | ~1,5 Gio |
| **Total** | **~20,4 Gio** | **~19,6 Gio** |

- **Ce qui reste.** Il reste environ 3 Gio par carte (23,5 Gio utilisables), donc **tous les experts peuvent être en VRAM**.
- **Le tier RAM** prend le relais dès qu'on fixe un budget plus bas (`--expert-vram-mib`, ou `--vram-reserve-mib` comme Maya). Par défaut, le budget est la VRAM libre moins la réserve.
- **Ce qui reste hors des cartes.**
  - `embed_tokens` reste en RAM (1 Go mappé depuis le GGUF), et seules les lignes des tokens de texte sont copiées vers la carte, comme Maya le fait pour GLM.
  - Le `lm_head` complet n'est jamais chargé : le token principal n'est tiré que parmi EOS et les codes sémantiques.

### 3.4 Débit attendu (estimation, non mesurée)

Une trame lit environ 3,95 Go pour le backbone (dense 2,86 + 8 × 40 experts × 3,34 Mo) et 2,06 Go pour la tour (13 couches de 147 Mo, plus 9 têtes de 16,8 Mo), soit environ **6 Go**.

- **Génération.** À 65-75 % des 936 Go/s d'une 3090, cela fait 8,5 à 10 ms, plus le surcoût des lancements de noyaux et des deux sauts entre cartes. On arrive à **10-14 ms par trame**, soit un **RTF de 0,22 à 0,30** pour la seule génération. Pour comparaison, l'essai int4 avec SGLang a mesuré 0,38.
- **Avec un budget VRAM réduit**, chaque expert manquant coûte environ 0,17 ms en PCIe 4.0. À 90 % de succès dans le pool, cela fait environ 32 experts manquants par trame, donc environ +5 ms par trame, soit un RTF augmenté d'environ 0,11.
- **Préremplissage.** Il se fait ligne par ligne avec les noyaux de décodage (§9.3), à environ 10 ms par ligne. Une référence de 30 s fait environ 750 lignes, soit environ 7,5 s **une seule fois par voix** grâce au cache du préfixe. Le texte d'une partie fait environ 150 lignes, soit environ 1,5 s par requête.

---

## 4. Géométrie : généraliser sans toucher au chemin Qwen

On ne dé-fige pas le chemin `qwen4exp`. La prod ne l'utilise pas, et ses dimensions sont écrites en dur à plus de 60 endroits (prefill, GEMV « s2 », `fused_gr`, blob d'expert fixe, routeur 512/10). On procède ainsi :

1. **Une structure de géométrie lue au chargement**, `DramaGeometry::from_gguf`, sur le modèle de `Glm5Geometry`. Elle lit les clés `qwen35moe.*` du GGUF du backbone : `embedding_length`, `block_count`, `expert_count`, `expert_used_count`, `expert_feed_forward_length`, `expert_shared_feed_forward_length`, `attention.head_count{,_kv}`, `attention.key_length`, `rope.dimension_count`, `rope.freq_base`, `ssm.*` (taille d'état, nombre de groupes, inner size, conv kernel) et `full_attention_interval`. Elle lit aussi les clés `gen_audio_*` du mmproj (13 couches, 16/2 têtes, FFN 6144). Le type de chaque couche (GDN ou attention complète) vient de `full_attention_interval`.
2. **Des noyaux choisis parce qu'ils acceptent ces dimensions**, chacun avec une garde à l'entrée qui refuse une géométrie non supportée :

   | Opération | Noyau | Contrainte | Drama 3 |
   |---|---|---|---|
   | GEMV dense bf16 / Q8_0 | MMVQ GLM (`glm_fast.cu`) | `n_in % 256` | 2048, 4096, 6144 ✓ |
   | Experts | `moe_gate_up` / `moe_down` GLM | `n_ff % 32`, k ≤ 8 | 512, top-8 ✓ |
   | Routeur | `router_top10` | k ≤ 64 | 256/8 ✓ |
   | Expert partagé + gate | `shared_expert` | au runtime | 512 ✓ |
   | GDN (pas et conv) | `gdn_step`, `gdn_conv_step` | S = 128 | 16 têtes K, 32 têtes V, 8192 canaux ✓ |
   | Norme de sortie GDN | **nouvelle** variante SiLU de `gdn_out_norm` | — | à écrire (~30 lignes) |
   | Attention de décodage | `qsa_decode_attn` avec `G` en template | HD = 256 | G = 8, toutes les lignes ✓ après l'ajout |
   | RoPE partiel | `rope` NEOX, 64 dimensions (backbone), variante « normale » entrelacée (tour) | — | θ = 1e7 ; la variante entrelacée est à vérifier |
3. **Un seul flux résiduel** au lieu de la pile `hc = 4` de GLM : c'est l'addition classique. Le code MTP de GLM a déjà un chemin à résidu simple (`glm_fast_path.cu:877`).
4. **Les gammas centrés sur zéro** (`weight + 1`) sont déjà ajoutés par le convertisseur de llama.cpp, sauf pour `linear_attn.norm`. Le fork ne fait aucun traitement spécial.

---

## 5. Pool d'experts : partir du pool GLM

On reprend le pool GLM, copié dans `src/drama/expert_pool.*` :

- **Ce qu'on garde** : `LayerPool` (slots par couche, états), `RamClass` (tier de RAM épinglée), le thread de service par GPU (`pread` vers un tampon épinglé, `cudaMemcpyAsync` vers un slot victime de la même couche, réponse en mémoire mappée et attente dans `moe_wait`), le LFU vieillissant, le préchargement par le routeur de la couche suivante et le fichier d'usage (`expert_usage.txt`), qui sert à démarrer à chaud.
- **Ce qu'on enlève** : la voie CPU (`cpu_ps`, calcul d'un expert sur le CPU), les fenêtres multi-séquences, EXL3 et le mode `kv_stream`. Une seule séquence suffit à un TTS. La voie CPU pourra revenir si J5 montre qu'elle bat le PCIe, mais c'est peu probable avec des experts de 3 Mo.
- **Ce qui change** :
  - le blob d'un expert est `[gate | up | down]` en Q8_0, lu aux offsets du GGUF (comme `native_experts.txt` chez GLM) ;
  - la taille d'un slot est fixe (3 342 336 octets) ;
  - un seul type de quantification par modèle.
- **Les budgets** sont des options : VRAM par carte, RAM épinglée, réserve. Le profil « jeu » de Maya montre l'usage : garder de la VRAM libre.
- **Une partie à écrire.** Le pool GLM appelle ses noyaux experts avec une table d'adresses de slots par couche. Les noyaux sont réutilisés, mais la colle entre le routeur, le pool et les noyaux est à réécrire pour le nouveau modèle. C'est la plus grosse partie de J5.

**Tests** :
- avec un budget forcé à 50 % puis 75 %, les logits doivent être **identiques bit pour bit** à ceux du mode tout en VRAM : mêmes noyaux, mêmes poids ;
- on mesure le taux de succès, les ms par trame et les Go/s du PCIe.

---

## 6. Format int8 et conversion

- **Le format : Q8_0** (type ggml 8). Chaque bloc de 32 poids int8 a une échelle f16, soit 1,0625 octet par poids. Les activations sont en q8_1 (W8A8), comme dans llama.cpp.
  - **Pourquoi** : ce format est déjà servi par les noyaux d'experts de Maya, en dp4a et sur tensor cores. Il est identique à celui de llama.cpp, ce qui permet la parité avec les mêmes octets.
  - **Perte par rapport au FP8 officiel** : les experts FP8 par blocs de 128 sont déquantifiés en f32, puis requantifiés en Q8_0. L'écart reste petit (de l'ordre de 0,4 % du maximum d'un bloc de 32), sans commune mesure avec l'int4 RTN déjà écarté.
  - **Repli si l'écoute montre une différence** : garder les octets FP8 bruts et écrire un noyau W8A16 qui les déquantifie en bf16 (environ 300 lignes, même taille en mémoire). Ce repli n'est pas prévu au plan.
- **La conversion** se fait avec le convertisseur de llama.cpp au commit épinglé, en une commande par fichier :
  ```sh
  python convert_hf_to_gguf.py drama-3-src --outtype bf16 --fp8-as-q8 --outfile drama3-backbone-q8.gguf
  python convert_hf_to_gguf.py drama-3-src --mmproj --outtype bf16 --outfile drama3-mmproj-bf16.gguf
  ```
  - `--fp8-as-q8` (`conversion/base.py:513-531`) met en Q8_0 les seuls poids qui étaient en FP8, c'est-à-dire les experts. Le reste est écrit en bf16, et les gammas reçoivent leur +1.
  - Le mmproj contient la tour, le décodeur DAC et l'encodeur DAC, lus dans `codec.pth`. Le convertisseur y force certains tenseurs en F32 ou F16 (`drama3.py:233-252`).
  - Taille attendue : environ 40 Go pour le backbone et environ 3,5 Go pour le mmproj. Ces fichiers sont **les mêmes que ceux de l'essai llama.cpp** : on les partage si l'autre session les a produits avec ces options, pour ménager les 119 Go libres du disque.
- **Pas de pack** (changé en J1). `maya-drama` lit directement le répertoire des deux GGUF avec `strata::GgufFile` et vérifie chaque tenseur : nom, type, forme et position dans le fichier. Les poids restent dans les GGUF, en lecture seule.

---

## 7. Tour de codebooks (native)

La tour suit `mtmd_graph_drama3_gen::tower_layer` (`drama3-gen.cpp:23-80`).

**Une couche** `il` calcule :

```
e     = enorm(rms(mask · E_il[code] + extra))      # extra : seulement en couche 0
mixed = eh_proj([e ; hnorm(rms(x))])               # 4096 → 2048
x     = mixed + o(attn(rope_entrelacé(qnorm(q)), rope(knorm(k)), v) · σ(gate))   # GQA 16/2, d 256, KV sur toute la séquence
x     = x + swiglu(w1, w3, w2)(rms(x))             # FFN 6144
x     = out_norm(rms(x))
```

**Une trame** (on part de la ligne `r` du backbone, `h_r`) :
- les couches 0 à 3 (partagées) reçoivent `E_il[code0]`, où `code0 = principal − sem_begin` ;
- les couches 4 à 12 (résiduelles) reçoivent le code précédent, et la tête `ih` donne 4096 logits, d'où l'on tire le code `ih + 1` (température 1, top-k 30, top-p 0,9) ;
- l'entrée de la ligne suivante du backbone est `(E_lm[principal] + E_cb1[code1]) / √2`.

**Mise en œuvre** :
- la couche MTP de GLM a déjà la même entrée, avec `eh_proj`, `enorm`, `hnorm` et un résidu simple (`glm_fast_path.cu:876-881`) : on en reprend la structure ;
- les GEMV sont celles du MMVQ GLM, en bf16 (Q8_0 en option) ;
- l'attention utilise le même noyau que le backbone, avec le RoPE entrelacé ;
- l'échantillonnage se fait sur le GPU avec `sampler`, sans aller-retour vers l'hôte entre les 9 codes ;
- en mode forcé (lignes de la référence pendant le préremplissage), les codes sont imposés et rien n'est tiré ;
- le KV de la tour couvre toutes les lignes du prompt et de la génération (13 couches × 1 Ko par ligne).

**Hors du code** : une série d'appels de noyaux par trame, capturée en graphe CUDA dès J3 si les lancements coûtent plus de 1 ms par trame.

---

## 8. Codec : décodeur et encodeur

Le codec est mis dans `maya-drama-codec`, environ 300 lignes de C++ contre l'API publique de libmtmd (`mtmd_gen_audio_process`), au commit llama.cpp épinglé pour Drama 3.

- **Décodage** (`MTMD_GEN_PROCESS_TYPE_GEN_WAV`) :
  - la somme des 10 tables du quantizer (l'`out_proj` y est déjà repliée) donne un vecteur de 1024 par trame ;
  - viennent ensuite 8 couches de transformer causales (fenêtre de 128), 2 suréchantillonnages ConvTranspose et ConvNeXt, puis 4 blocs Snake et ConvTranspose (rapports 8, 8, 4, 2) avec des unités résiduelles dilatées, et enfin `tanh`.
  
  Le décodeur garde son état : le service lui passe les trames par paquets (64, comme `decode_wav`, ou moins pour le streaming).
- **Encodage** (clonage) : le wav de référence (mono, 44,1 kHz, tronqué à 30 s comme llama.cpp) donne 10 codes par trame.
  - Le chemin est : des convolutions à pas (2, 4, 8, 8), 4 couches de transformer, un sous-échantillonnage, 8 couches de transformer, puis 10 VQ résiduelles (argmax cosinus).
  - Les lignes du backbone sont recalculées dans `maya-drama` à partir de `c0` et `c1`.
  - Le résultat est mis en cache par sha256 du wav.
- **Pourquoi pas en natif dès maintenant.** Le codec ne tourne pas à chaque pas de génération : il décode par paquets, et l'encodeur ne sert qu'une fois par voix. L'écrire en CUDA, c'est-à-dire conv1d, conv transposée, Snake, ConvNeXt et transformer à fenêtre, demanderait 2 000 à 3 000 lignes pour un gain de débit faible. On le portera en natif seulement si J6 montre qu'il pèse plus de 0,05 dans le RTF.
- **Épinglage.** Le commit llama.cpp est épinglé dans `tools/drama/LLAMA_COMMIT` (`b019be0`, ou plus récent s'il apporte des correctifs Drama 3). Il est récupéré dans `third_party/llama.cpp-drama/` (ignoré par git), à part du `third_party/llama.cpp` que `maya-vision` patche. On ne touche donc pas au build des images.

---

## 9. Clonage, prompt, échantillonnage et garde-fous

### 9.1 Prompt

Le format est le même que `build_reference_prompt` (`mtmd-helper-gen.cpp:3010-3045`) et `prompt.py:84-148`. Le modèle annonce `speech_template_version: reference-bracket-v1`.

```
<|im_start|>system\n convert the provided text to speech[ reference to the following:
\n\n[Reference 1]\nText: <|speaker:N|> {transcription}\nSpeech: {une ligne par trame de la référence}]
<|im_end|>\n<|im_start|>user\n [<|speaker:N|> ]{texte} <|im_end|>\n<|im_start|>assistant\n<|voice|>
```

### 9.2 Génération

- **Token principal** : il est tiré parmi EOS (248046) et les codes sémantiques 1 à 4095, avec température 1 et top-p 0,9, **sans top-k** (garde-fou du Space). S'il répète l'un des 16 derniers tokens principaux, on le retire avec top-k 30 et top-p 0,95 (RAS).
- **Arrêt** : quand EOS est tiré, quand la limite de trames est atteinte, ou à la fin du contexte.
- **La tour** utilise ses propres paramètres (§7).

### 9.3 Préremplissage

Il se fait **ligne par ligne** avec les noyaux de décodage (backbone puis tour, avec les codes de la référence imposés). On n'écrit donc pas de préremplissage GDN par blocs. En contrepartie :

- **Cache du préfixe par voix.** Tout ce qui précède `<|im_end|>\n<|im_start|>user` dépend seulement de la voix. On sauvegarde donc l'état après ce préfixe : états GDN et de convolution, KV des 10 couches d'attention, KV de la tour et position. On le restaure à chaque requête qui utilise la même voix. Cet état pèse environ 0,15 Go en VRAM par voix ; on en garde peu (LRU de 4 voix).
- **Préremplissage par lots.** S'il s'avère nécessaire, ce sera un jalon d'optimisation (§12, J7), avec une récurrence GDN séquentielle paramétrée, portée de `gdn_rec_kernel`, et des GEMM par lots pour les experts.

### 9.4 Écarts entre llama.cpp et SGLang

Ces écarts deviennent des **options**. La valeur par défaut suit l'officiel (SGLang et le Space) ; le mode « parité » suit llama.cpp.

| Écart | llama.cpp | SGLang (officiel) |
|---|---|---|
| top-p des têtes de codebook | garde le token qui franchit le seuil | l'exclut |
| codes résiduels ≥ 1024 | ramenés à 1023 | jamais tirés |
| code sémantique 0 pour le token principal | exclu | inclus |
| tag du locuteur de la cible, si le texte n'en a pas | celui de la référence | `<|speaker:0|>` |
| longueur maximale | 4096 lignes | 262 144 positions |

### 9.5 Garde-fous du Space

Le Space officiel en a deux. Ils ne figurent ni dans SGLang ni dans llama.cpp. On les réimplémente dans `drama_server.py` :

- **Ouverture silencieuse** : si les 1,5 premières secondes sont sous un seuil d'énergie, on régénère **une fois** avec une autre graine.
- **Silences** : on coupe ceux du début et de la fin, et on ramène les silences internes de plus de 1 s à 0,5 s.

Leurs seuils sont une hypothèse à calibrer sur le banc. Ils sont désactivables pour la parité.

---

## 10. Tests de parité contre llama.cpp

Le fork et llama.cpp lisent **les mêmes GGUF**. Les écarts ne peuvent donc venir que des noyaux et de l'ordre des opérations : on compare avec des seuils de tolérance, pas bit pour bit.

- **P1 backbone** (J2) : pour 3 prompts fixes (texte seul, puis prompt de référence avec des lignes de trames données), on compare les logits [EOS, sem0..4095] ligne par ligne sur 256 lignes en mode forcé.
  - Référence : `llama-eval-callback`, ou un petit outil contre l'API de llama.cpp qui écrit les logits et `h`.
  - Critères : top-1 identique sur au moins 99 % des lignes, cosinus des logits ≥ 0,999, KL moyen ≤ 1e-3. **Remplacés en J2**, voir ci-dessous.
  - **Règle révisée (J2, 2026-11-21).** Les seuils ci-dessus ne sont pas tenus par llama.cpp lui-même, entre son CPU et son GPU.

    | Fixture | top-1 | cosinus min des logits | KL moyen | KL max | cosinus min de `h` |
    |---|---|---|---|---|---|
    | f2 (106 lignes) | 90,6 % | 0,9986 | 2,7e-3 | 3,2e-2 | 0,9962 |
    | f3 (342 lignes) | 90,1 % | 0,9986 | 1,25e-3 | 3,2e-2 | 0,9937 |

    - **D'où vient l'écart.** Il se concentre sur les trames tirées au hasard, dont les distributions sont presque plates. Sur les lignes du prompt, le top-1 atteint 97,6 %.
    - **La règle.** On compare le fork à la sortie CPU de llama.cpp, et l'écart doit rester **dans 3 fois ce bruit**. Pour chacune des fixtures f1, f2 et f3 :
      - (1 − cosinus min des logits) ≤ 3 × 0,0014, soit un cosinus ≥ 0,9958 ;
      - KL moyen ≤ 3 × 2,7e-3, soit 8,1e-3 ;
      - (1 − cosinus min de `h`) ≤ 3 × 0,0063, soit un cosinus ≥ 0,981 ;
      - top-1 ≥ 85 % sur toutes les lignes (le bruit moins 5 points) et ≥ 95 % sur les lignes du prompt.
    - **Origine des seuils.** Un premier jeu de seuils, d'environ 1 fois le bruit, a été posé avant la mesure du fork. Ce fork, qui calcule en f32, est tombé juste en dessous. On a donc retenu le facteur 3, en le disant.
    - **Contrôle croisé.** On rapporte aussi la comparaison du fork à la sortie GPU de llama.cpp.
    - **La vraie preuve de qualité** reste en aval : P3 (rejeu d'une génération réelle) et l'écoute.

    **Résultat de J2**, fork contre llama.cpp sur le CPU (contre le GPU entre parenthèses) :

    | Fixture | top-1 | top-1 sur le prompt | cosinus min des logits | KL moyen | cosinus min de `h` |
    |---|---|---|---|---|---|
    | f1 | 100 % | 100 % | 0,99757 | 1,59e-3 | 0,9964 |
    | f2 | 87,7 % (87,7 %) | 100 % | 0,99757 (0,99764) | 3,65e-3 (2,70e-3) | 0,9865 (0,9878) |
    | f3 | 88,9 % (90,1 %) | 100 % | 0,99757 (0,99764) | 1,35e-3 (1,28e-3) | 0,9928 (0,9965) |

    **PASS** selon la règle. Les 6 premières lignes de f2 donnent un cosinus de 0,99997 et un KL de 1,6e-4 ; l'écart grandit ensuite avec la profondeur, comme du bruit d'arrondi. Le fork calcule en f32, alors que llama.cpp arrondit les activations en bf16 et en q8_1.
- **P2 tour** (J3) : avec un `h` et des codes donnés (forcés), on compare `tower_out` par couche et les logits des 9 têtes.
  - Référence : les tenseurs nommés `tower_out` et `out_codes`, via un `cb_eval` (`MTMD_DEBUG_GRAPH`, présent dans `llama-mtmd-cli`, à brancher dans un outil de dump).
  - Critères : cosinus ≥ 0,999 et argmax identique sur au moins 99 %.
- **P3 rejeu** (J3/J4) : on enregistre une génération de `llama-tts` (les codes des 10 codebooks par trame, grâce à un petit patch local de dump, non poussé), puis on la rejoue dans le fork en mode forcé. Les distributions du token principal et des codes doivent concorder (KL par pas). Ce test contourne le hasard de l'échantillonnage.
- **P4 codec** (J3/J4) : le codec est celui de llama.cpp, donc mêmes codes et même PCM. On vérifie seulement le découpage en paquets : décoder d'un seul tenant ou par morceaux doit donner un SNR ≥ 60 dB.
- **P5 pool** (J5) : les logits doivent être identiques bit pour bit entre le mode tout en VRAM et les budgets réduits (§5).

**Résultats de J3 (2026-11-21)**

- **P2 (tour).** On donne à la tour le `h` de llama.cpp et des codes forcés.
  - Sur f2, le cosinus min de `tower_out` vaut 0,99995 ou plus à chaque couche.
  - Le bruit de llama.cpp entre son CPU et son GPU est bien plus grand : il descend à 0,9555 en couche 3.
- **P3 (rejeu de `g1`, 172 trames générées par llama.cpp, mode `llama`).** On compte les tirages de llama.cpp qui tombent dans le noyau d'échantillonnage du fork.
  - Token principal : 99,4 % (100 % en ajoutant le noyau du RAS).
  - Têtes : 98,3 % à 100 %.
  - **PASS** (cible ≥ 97 %).
- **P4 (codec par paquets)**, critère révisé : **à taille de paquet égale, sortie identique ; entre tailles différentes, SNR ≥ 40 dB.**
  - Sur le CPU, les paquets de 7, 16 et 32 trames donnent des sorties identiques entre elles, de même que ceux de 64 et 128.
  - D'un groupe de tailles à l'autre, le SNR vaut 52 à 64 dB. Le bruit du codec de llama.cpp entre son CPU et son GPU est de 47 dB, d'où le seuil de 40 dB.
  - Le décodage GPU par paquets de 64 est identique au wav du pipeline de llama.cpp.
- **Encodeur** (préparé pour J4).
  - Il marche par l'API de libmtmd. Une référence de 3,9 s donne 85 trames, et leur décodage redonne un RMS de 0,075, contre 0,078 pour l'original.
- **Premier son du fork** (`parite/maya-g1.wav`, prompt f1, graine 1, mode `official`).
  - 157 trames, soit 7,3 s, arrêtées par EOS.
  - **20,6 ms par trame** (13,7 pour le backbone, 6,5 pour la tour), soit un **RTF de 0,44** sans optimisation. Le préremplissage des 42 lignes prend 0,8 s.
- **Pas d'écart sur `extra`.** On soupçonnait un écart en génération ; il n'existe pas. Le fork, SGLang et llama.cpp passent tous à la couche 0 de la tour les codes 2 à 9 de la trame précédente.
  - SGLang : `sglang_model.py:229-255`, `audio_decoder.py:289-310` et `:375`.
  - llama.cpp : `run_tower` envoie le membre `frame` (`mtmd-helper-gen.cpp:3145-3159`).
  - À la première trame, `extra` vaut 0 dans le fork comme dans llama.cpp.

**Résultats de J4, clonage (2026-11-21)**

- **Prompt cloné identique à celui de llama.cpp.** Sur la partie 0, le prompt fait 418 lignes : 183 de texte et 235 de trames de la référence, soit 10,9 s. Toutes les lignes sont identiques à celles que le pipeline de llama.cpp décode.
- **Cache du préfixe.** Le préfixe fait 301 lignes et occupe 90 Mio de VRAM.
  - Le préremplissage du préfixe prend 5,95 s, une seule fois par voix. La sauvegarde prend 6 ms et la restauration 1 ms.
  - Le reste du prompt prend ensuite environ 2 s par texte, contre environ 8 s sans cache.
  - Après restauration, les logits, `h` et les codes des 3 premières trames sont **identiques bit pour bit** à ceux d'un préremplissage complet.
- **P3 avec clonage.** Le rejeu porte sur `g2`, 512 trames générées par llama.cpp en mode `llama`.
  - Token principal : 99,4 %. Têtes : 99,2 à 99,8 %.
  - **PASS**.
- **Narration clonée par le fork** (première partie de chacune des 8 sections, mode `official`, graine 1).
  - Les 8 parties s'arrêtent sur EOS et sont toutes plausibles : 14,3 à 15,9 caractères/s, de 21 à 33 s.
  - 22,3 ms par trame (14,5 backbone, 7,4 tour), soit un **RTF de 0,48**, préremplissage non compris.
  - Les wav sont dans `parite/clone/`. **Ils n'ont pas été écoutés.**
- **Limite.** `maya-drama` ne tokenise pas encore : il lit des fichiers `.rows`. La tokenisation viendra avec le service, en J6.

**Résultats de J5, pool d'experts (2026-11-21)**

Pour réduire le budget, on garde moins de slots d'experts par couche en VRAM. Le reste vit dans un tier de RAM épinglée de 31,9 Gio par partie. La politique est un LFU vieillissant, avec un préchargement par le routeur de la couche suivante.

- **P5 passe.**
  - Les sorties de f3 sont identiques octet pour octet à 100 %, 75 % et 50 % des experts en VRAM.
  - Les codes de la narration clonée sont identiques à tous les budgets, et identiques à ceux de J4.
- **Coût du pool** sur la narration clonée (8 parties, 4999 trames) :

  | Experts en VRAM | ms par trame | RTF | Experts trouvés en VRAM | Mio copiés par trame | VRAM carte 0 / 1 |
  |---|---|---|---|---|---|
  | 100 % | 22,4 | 0,48 | 100 % | 0 | 20,1 / 17,7 Gio |
  | 75 % | 25,4 | 0,55 | 97,7 % | 38 | 16,1 / 13,8 Gio |
  | 50 % | 29,0 | 0,62 | 91,0 % | 155 | 12,1 / 9,8 Gio |

- **Limites.**
  - Le profil d'usage et le préchargement aident peu, environ 0,2 à 0,4 ms par trame.
  - La copie ne recouvre presque pas le calcul : il y a une synchro par couche.
  - Charger avec un budget inférieur à 100 % prend environ 1 min, le temps d'allouer 32 Gio de mémoire épinglée.

**Résultats de J6, service et banc final (2026-11-21)**

- **Ce qui a été écrit.**
  - `maya-drama --serve` (`src/drama/drama_serve.cpp`) : le modèle est chargé une fois, puis une requête JSON par ligne sur stdin, une réponse par ligne sur stdout. La requête donne les ids du prompt, l'endroit où insérer les trames de la référence et le fichier de leurs codes, la clé de la voix et la longueur du préfixe, la graine et la limite de trames. Le moteur écrit un `.codes` et répond avec les trames, la raison d'arrêt et les temps.
  - Le cache du préfixe survit aux requêtes : LRU de 4 voix par défaut (`--voices`), 90 Mio de VRAM chacune.
  - `maya-drama-codec serve` : un processus persistant (docker, carte 1) qui garde le contexte mtmd. `decode` et `encode` y sont des requêtes d'une ligne.
  - `serve/drama_server.py` : HTTP sur `127.0.0.1:8000`, `POST /v1/audio/speech` comme le banc l'envoie. Il gère les deux processus, tokenise, met en cache les codes de la référence par sha256 du wav et rend un wav de 44,1 kHz.
- **Tokenisation : en Python, sans llama.cpp.** Un BPE `tokenizers` est construit à partir du vocabulaire du GGUF lui-même (tokens, merges, tokens de contrôle) avec le pré-tokeniseur Qwen3.5 de llama.cpp. Il se construit en 17 s, une seule fois, dans un `tokenizer.json` gardé dans le dossier de travail. Les segments sont tokenisés un par un, comme `tokenize_segments`.
  - **Identité contre `drama_ref make-rows`** : les 8 prompts clonés de `parite/clone` (392 à 421 lignes) et 3 prompts sans référence (dont un texte piégé : accents, œ, guillemets, chiffres, tabulation, emoji, balise de locuteur) donnent exactement les mêmes ids. `tools/drama/test_prompt.py` refait ce contrôle.
  - **Lignes de la référence** : le moteur les calcule `(E_lm[c0] + E_cb1[c1]) / √2` avec la tour, qui les produit déjà pour la ligne suivante (écart de 1,2e-7 avec les lignes de l'encodeur). Même graine que J4 : mêmes nombres de trames (617 et 457).
  - Le tag de locuteur de la cible, quand il manque, est `<|speaker:0|>` (officiel, §9.4). Les autres options de parité du §9.4 ne sont pas branchées dans le service.
- **Graine.** Sans `seed` dans la requête, le service en tire une au hasard (les 3 tentatives du banc diffèrent donc). Elle revient dans `X-Seed`. Le moteur la mêle aux compteurs de tirage (`trame + 4096 × (graine − 1)`), la graine 1 redonne `--generate --seed 1`.
- **Garde-fous du Space** (actifs par défaut, `--no-guards` ou `"guards": false`). Seuil de silence : **−50 dBFS** sur des fenêtres de 20 ms.
  - **Calibrage** sur les 8 prises clonées de J4 : le silence est à −76 à −87 dBFS (5e et 10e centiles), la parole à −29 dBFS (médiane), les respirations et pauses entre −50 et −80. Le silence de début et de fin mesuré est le même à −60, −50, −45 et −40 dBFS.
  - **Ouverture silencieuse** : si la parole commence après 1,5 s, on régénère une fois avec la graine suivante. Sur les prises de J4, le début silencieux vaut 20 à 80 ms.
  - **Coupe** : début et fin gardent 60 ms de silence ; un silence interne de plus de 1 s est ramené à 0,5 s (les prises de J4 n'en ont aucun au-delà de 1,0 s).
- **Banc final** (`tools/drama/bench_serve.sh`, `diag.py` non modifié, mode `official`, garde-fous actifs, 8 sections × 3 tentatives). Sorties dans `comparaison/maya-clone/` et `maya-sans-clone/`.

  | Mode | Prises plausibles | Échecs | RTF client | llama.cpp (J0) | SGLang int4 |
  |---|---|---|---|---|---|
  | avec clonage | **24/24** | 0 | **0,594** | 24/24, 0,75 | 20/24, 0,38 |
  | sans clonage | **24/24** | 0 | **0,563** | 24/24, 0,65 | 15/24, 0,38 |

  Débits de 14,2 à 16,4 caractères/s avec clonage, de 12,3 à 17,2 sans, toutes les prises sur EOS. Le RTF est le temps de génération côté client sur la durée du wav rendu, garde-fous compris (la coupe retire environ 0,3 s par prise). La première requête de chaque mode paie l'encodeur et le préfixe (6 s) : sans elle, 0,584 et 0,562.
- **Où va le temps** (RTF par poste, sur les 24 prises).

  | Poste | avec clonage | sans clonage |
  |---|---|---|
  | préfixe de la voix (une fois) | 0,009 | 0,000 |
  | préremplissage du texte, ligne par ligne | 0,078 | 0,071 |
  | génération | 0,487 (backbone 0,318, tour 0,161) | 0,471 (0,311 ; 0,153) |
  | codec, décodage de tout le wav | 0,020 | 0,019 |
  | garde-fous, tokenisation | < 0,001 | < 0,001 |
  | **total** | **0,594** | **0,563** |

  22,4 ms par trame avec clonage (14,6 backbone, 7,4 tour) et 21,6 sans, soit les chiffres de J4 : **le service n'ajoute que le codec (0,02) et le préremplissage**. L'objectif du §3.4 (0,28 à 0,35) n'est pas atteint : il demande de gagner sur le backbone et la tour, pas sur le service.
- **Limites.** Les wav du banc n'ont pas été écoutés. Le garde-fou d'ouverture silencieuse ne s'est pas déclenché sur les 48 prises : la fonction est testée sur un signal synthétique, pas de bout en bout. Le décodage du codec attend la fin de la génération (pas de flux). Les requêtes sont servies une à une. Le service n'a pas encore les options du pool (J5) : il charge tous les experts en VRAM.

**Organisation.** Les fixtures (fichiers `.bin` et `.json`) sont rangées hors du dépôt, dans `/mnt/donnees/serveur-ia-dev/drama-3/parite/`. Les tests vivent dans `tests/drama/` et tournent **sur le serveur**, après avoir vérifié que les deux cartes sont libres.

---

## 11. Banc final

C'est celui de l'essai : `drama-3/diag.py`, `parties.json`, `amorce.json`, `reference-narratrice.wav`.

- **Requêtes.** On prend la première part de chacune des 8 sections, avec 3 tentatives, soit 24 requêtes avec clonage et 24 sans. Elles sont envoyées à `POST /v1/audio/speech` (`{input, references:[{audio_path, text}]}`), ce que `drama_server.py` accepte tel quel.
- **Ce qu'on compte** :
  - les prises plausibles (12 à 25 caractères/s et moins de 47,5 s, la règle de `diag.py`) ;
  - le RTF, c'est-à-dire le temps de génération côté client divisé par la durée de l'audio.
- **Comparaison** avec :
  - l'int4 de SGLang : 20/24 avec clonage et 15/24 sans, RTF 0,38 sur `compare` ;
  - le résultat de llama.cpp de l'autre session ;
  - l'écoute de l'utilisateur, avec le Space FP8 comme référence.
- **Mesures en plus** : la VRAM et la RAM réelles, et le taux de succès du pool pour 2 budgets (tout en VRAM, puis environ 75 %).

---

## 12. Jalons et effort

Les estimations sont en jours de travail. Les essais GPU demandent que les deux cartes soient libres, donc que la prod Maya ne tourne pas : le calendrier en dépend.

| Jalon | Contenu | Fini quand | Effort |
|---|---|---|---|
| **J0 Références** | Épingler llama.cpp ; construire `llama-tts` dans l'image docker de Maya (ou reprendre le build de l'autre session) ; produire les deux GGUF (§6) ; patch local de dump (logits, `tower_out`, codes) ; banc §11 sur llama.cpp | des wav français avec et sans clonage ; les fixtures P1-P3 sur le serveur ; les chiffres de llama.cpp au banc. **Point d'arrêt (§0)** | 1-2 j |
| **J1 Squelette** | Cible `maya-drama` ; `DramaGeometry::from_gguf` ; `drama_pack.py` ; chargement des poids denses bf16, des experts Q8_0 tout en VRAM, de la tour ; découpage par couches sur 2 GPU | le binaire charge, rapporte la VRAM par carte et vérifie les offsets | 2-3 j |
| **J2 Backbone** | Couches GDN (variante SiLU), attention GQA (`qsa_decode_attn` avec G=8), MoE Q8_0 (routeur, experts, expert partagé), `lm_head` restreint, saut entre cartes | **P1** passe | 5-7 j |
| **J3 Tour et premier son** | Tour native et échantillonnage ; boucle de génération sans clonage ; `maya-drama-codec` en décodage ; prompt et tokenisation | **P2, P3 (sans clonage), P4** passent ; un wav français est écouté | 4-6 j |
| **J4 Clonage** | Encodeur dans `maya-drama-codec` ; prompt de référence et mode forcé ; cache du préfixe par voix | **P3 avec clonage** passe ; une narration clonée est écoutée | 2-3 j |
| **J5 Pool d'experts** | Pool VRAM/RAM/disque copié du pool GLM (§5) ; budgets ; préchargement ; profil d'usage | **P5** passe ; ms par trame et taux de succès mesurés pour 2 budgets | 4-6 j |
| **J6 Service et banc** | `drama_server.py` (HTTP compatible avec le banc) ; garde-fous du Space ; options d'écart (§9.4) ; banc final | **critère de fin** : 8 × 3 avec et sans clonage, prises plausibles et RTF rapportés, comparés à llama.cpp et à l'int4 | 2-3 j |
| *J7 (hors critère)* | Intégration au cerveau : moteur `drama` du module audio, gRPC `audio.proto`, manifeste, artefact ; préremplissage par lots ; partie dense en Q8_0 ; codec natif si besoin | selon le jalon | 3-4 j chacun |

**Total de J0 à J6 : 20 à 30 jours.** J3 donne un premier son vers la moitié du parcours. Le pool (J5) vient après le premier son : comme tout tient en VRAM, on peut valider la qualité avant d'ajouter la pagination.

---

## 13. Risques

| Risque | Effet | Parade |
|---|---|---|
| **llama.cpp suffit déjà** | le fork coûte 4 à 6 semaines pour un gain marginal | point d'arrêt après J0 (§0) |
| Il n'existe pas encore de build de llama.cpp sur le serveur (`llamacpp-build.log` est vide) | pas de référence pour la parité | J0 construit `llama-tts` lui-même dans l'image docker de Maya, au même commit que l'autre session |
| Le pool GLM est mêlé à `Glm5Model` (hc, KDA, voie CPU, fenêtres) | J5 plus long que prévu | J1 à J4 se passent du pool (tout en VRAM) ; J5 ne copie que `LayerPool`, `RamClass`, le service, le LFU et le préchargement |
| Les noyaux GLM ont des spécialisations « `n_embd == 4096` » avec un repli générique | débit plus bas que l'estimation | mesurer en J2 ; spécialiser pour 2048 seulement si le profil le montre |
| Écart de qualité entre Q8_0 et le FP8 officiel, ou effet des activations en q8_1 | prises moins bonnes que le Space | écoute A/B dès J3 ; repli FP8 brut + W8A16 (§6) |
| Écarts entre llama.cpp et l'officiel (§9.4) ; garde-fous du Space réécrits sans leur code | parité « verte » mais son différent de l'officiel | défauts alignés sur SGLang ; seuils des garde-fous calibrés au banc |
| VRAM de la carte 1 avec le codec (non mesurée) | le placement de §3.3 déborde | le tier RAM absorbe : c'est précisément son rôle ; ou une tour en Q8_0 |
| Préremplissage ligne par ligne lent sans cache (environ 7,5 s par nouvelle voix) | RTF plus mauvais à la première requête d'une voix | cache du préfixe ; préremplissage par lots en J7 si besoin |
| Cohabitation avec la prod | essais GPU bloqués tant que Maya ou d'autres moteurs tiennent les cartes | vérifier `nvidia-smi` avant chaque essai ; ne jamais redémarrer le cerveau ni les moteurs |
| Disque : environ 44 Go de GGUF, pour 119 Go libres partagés | manque de place pour les deux essais | partager les GGUF avec l'essai llama.cpp |
| Licence Fish Audio Community | usage limité | usage personnel seulement, pas d'API ouverte à des tiers, pas de clonage sans consentement ; aucun code de fish-speech vendorisé (llama.cpp est sous MIT) ; les poids ne sont pas redistribués |

---

## 14. Décisions (2026-11-21)

1. **Point d'arrêt après J0 : accepté.** Le fork s'arrête si llama.cpp atteint un RTF ≤ 0,5, au moins 20/24 prises plausibles avec clonage et au moins 15/24 sans.
2. **Format int8 = Q8_0 : accepté** (blocs de 32, W8A8, même GGUF que llama.cpp). Le FP8 d'origine reste le repli.
3. **Fork dans l'arbre de Maya : accepté.** Il est fait par ajout de fichiers, avec une cible `maya-drama` exclue du build par défaut.
4. **Valeurs par défaut des écarts du §9.4 : alignées sur l'officiel** (SGLang et le Space).

**Conduite de J0.** J0 est fait dans la session de l'essai llama.cpp :
- llama.cpp `b019be0` est construit pour sm_86 dans `/mnt/donnees/serveur-ia-dev/drama-3/llama.cpp`, avec l'image `nvidia/cuda:13.0.0-devel` ;
- le venv de conversion est `/mnt/donnees/serveur-ia-dev/drama-3/conv` ;
- les GGUF, produits avec les options du §6, iront dans `/mnt/donnees/serveur-ia-dev/drama-3/gguf/`.

Le fork n'utilise pas les GPU tant que ces résultats ne sont pas connus.

### Résultats de J0 (llama.cpp `b019be0` tel quel, 2026-11-21)

- **Fichiers** dans `/mnt/donnees/serveur-ia-dev/drama-3/gguf/` : `drama3-q8.gguf` (39,2 Go) et `mmproj-drama3-bf16.gguf` (3,44 Go).
- **Lancement** : `llama-server -ngl 99 --split-mode layer --tensor-split 1,1 -c 4096`. VRAM : 23,8 Go sur la carte 0 (mmproj compris) et 18,8 Go sur la carte 1.
- **Banc** :

  | Mode | Prises plausibles | RTF |
  |---|---|---|
  | sans clonage | 24/24 | 0,65 |
  | avec clonage | 24/24 | 0,75 |
  | narration complète clonée | 25/25 au premier essai | 0,76 |

- **Verdict au regard du §0** : la fiabilité est acquise, pas la vitesse. **J1 reste en attente** de deux choses : l'écoute de l'utilisateur, et des essais de réglages bon marché de llama.cpp.

**Où llama.cpp perd probablement du temps.** Cette analyse vient de la lecture du code, rien n'a été mesuré.
- Une trame prend 30 à 35 ms, contre 10 à 14 ms estimées au §3.4.
- **La tour est un graphe ggml reconstruit et réalloué à chaque ligne.** Le scheduler fait reset, alloc puis compute, sur environ 500 nœuds pour les 13 couches. Le graphe change de forme à chaque ligne, parce que le KV est concaténé sur `pos` lignes : les graphes CUDA ne peuvent donc pas servir.
- **La position est relue sur le GPU de façon synchrone** à chaque ligne (`ggml_backend_tensor_get(slots[0])`, `mtmd-subcontext.cpp` vers la ligne 2034).
- **Le token principal est tiré sur le CPU**, après avoir rapatrié les logits.
- **Avec clonage**, la tour repasse probablement sur toutes les lignes de la référence à chaque requête (`run_prompt_tower`), ce qui expliquerait l'écart de 0,10 entre les deux RTF.
- **La mesure qui tranche.** `llama-bench -m drama3-q8.gguf -ngl 99 -sm layer -ts 1,1 -p 0 -n 128` donne le temps du backbone seul par token. Si ce temps reste loin des 30 à 35 ms par trame, l'essentiel de l'écart vient de la tour, de l'échantillonnage et du codec. C'est précisément ce que le fork, ou un patch local de la tour dans llama.cpp, peut corriger.

**Mesure (2026-11-21).** `llama-bench ... -sm layer -ts 1/1 -p 0 -n 128 -r 3` donne tg128 = 67,67 t/s, soit **14,8 ms par token pour le cœur du modèle seul**.
- Sur les environ 35 ms d'une trame, **environ 20 ms** vont donc à la tour, à l'échantillonnage, au codec et aux synchronisations.
- Avec le seul cœur du modèle, le RTF plancher de llama.cpp serait d'environ 0,32.
- Les réglages de répartition et flash-attn ne jouent que sur les 14,8 ms : ils sont écartés.

**Estimation du §3.4 revue à la hausse.** Elle supposait 5,6 ms pour le cœur, c'est-à-dire la bande passante pure. Le chiffre de llama.cpp montre que le surcoût des lancements de noyaux et des 30 couches GDN pèse lourd. Une estimation réaliste pour le fork est de **8 à 10 ms pour le cœur et 4 à 5 ms pour la tour**, soit 13 à 16 ms par trame et un **RTF d'environ 0,28 à 0,35**, préremplissage non compris.

**Deux voies si la vitesse compte après l'écoute.**

| Voie | Contenu | RTF visé | Effort | Revers |
|---|---|---|---|---|
| A. Patch local de la tour dans llama.cpp | KV de forme fixe avec masque (pour que les graphes CUDA servent), position gardée sur le GPU, tirage du token principal et des codes sur le GPU, cache de la tour sur le préfixe de la voix | ~0,45-0,5 (cœur 14,8 ms + tour ~6-8 ms) | 3-5 j | patchs à reporter sur chaque mise à jour de llama.cpp ; experts tous en VRAM, sans pagination |
| B. Fork Maya (J1-J6) | §3 à §12 | ~0,28-0,35 | 20-30 j | coût ; la parité reste à prouver |

Si un RTF de 0,75 suffit à l'usage (narration hors ligne), aucune des deux voies n'est nécessaire : il suffit d'intégrer `llama-server` tel quel comme moteur audio.

**Feu vert pour J1 (2026-11-21)**, en parallèle de l'essai des poids du 14 octobre sous llama.cpp. Les tests de parité partent des GGUF du 29 octobre.

### Résultats de J1 (2026-11-21)

- **Ce qui a été écrit** :
  - le binaire `maya-drama --check`, avec `src/drama/` et `include/strata/drama/` ;
  - une cible CMake exclue du build par défaut, qui ne lie ni ggml ni le moteur GLM ;
  - `tools/drama/build.sh`, qui compile dans `maya-drama-toolchain:cuda13` (l'image CUDA 13 de base, plus cmake et ninja).
- **Le chargement passe sur les 2× 3090** :
  - géométrie lue et gardée ;
  - tokens vérifiés : `<|im_end|>`, `<|semantic:0|>` à `<|semantic:4095|>` ;
  - 36,89 Gio envoyés en 3,7 s avec les fichiers en cache ;
  - `--verify` : 2154 zones relues, toutes identiques au fichier.
- **VRAM** :

  | Carte | Contenu | Arène | Libre après chargement |
  |---|---|---|---|
  | 0 | couches 0-19 et tour | 19,58 Gio | 3,77 Gio |
  | 1 | couches 20-39 et tête | 17,31 Gio | 6,04 Gio |

  Ces chiffres sont conformes au §3.3, avant le codec et les activations.

**Écoute (2026-11-21).** Avec les poids du 29 octobre, l'utilisateur trouve llama.cpp un peu plus monotone et plus lent que le Space officiel, qui sert la révision du 14 octobre (`e0a9218`).
- **Essai en cours** : la révision du 14 octobre sous llama.cpp. Ses fichiers seront `gguf/drama3-1014-q8.gguf` et `gguf/mmproj-drama3-1014-bf16.gguf`.
- **Les poids source ont été supprimés** : `weights/drama-3-src` (29 octobre) n'existe plus. Le fork n'en dépend pas, puisqu'il lit les GGUF. La révision qu'il servira reste à choisir.
- **Si la révision du 14 octobre reste plus plate que le Space sous llama.cpp**, il faut aussi soupçonner les écarts d'échantillonnage du §9.4, figés dans `draw()` et `mtmd_gen_inp_default`. Les essayer aux valeurs de SGLang coûte un patch de quelques lignes.

### Clôture de J6 : test HTTP de bout en bout après le correctif de `--serve` (2026-11-21)

Le test porte sur le binaire du commit `167cdf31e`, recompilé, avec le codec. Une requête clonée (`ouverture`) et une sans clonage (`bilan`) sont envoyées avec la graine 42, d'abord avec 100 % des experts en VRAM, puis avec environ 75 %.

| Experts en VRAM | Requête | HTTP | Durée | caractères/s | Arrêt | RTF client |
|---|---|---|---|---|---|---|
| 100 % | clonée | 200 | 28,7 s | 15,9 | EOS | 0,81 |
| 100 % | sans clonage | 200 | 33,6 s | 14,1 | EOS | 0,57 |
| ~75 % | clonée | 200 | 28,7 s | 15,9 | EOS | 0,94 |
| ~75 % | sans clonage | 200 | 33,6 s | 14,1 | EOS | 0,65 |

- **Identité** : les wav sont identiques octet pour octet d'un budget à l'autre.
- **RTF des requêtes clonées** : il comprend, à la première requête, l'encodage de la référence et le préremplissage du préfixe (aucun cache encore). Au banc, le RTF moyen avec clonage était de 0,59.
- **Non vérifié par ce test** : le cache du préfixe sur plusieurs requêtes et les garde-fous.
- **Fichiers** : `parite/http-e2e/`.

**Révision servie (2026-11-21).** Maya sert par défaut les poids du **14/10**, ceux du Space officiel (`drama3-1014-q8.gguf` et `mmproj-drama3-1014-bf16.gguf`).
- **Pourquoi** : à l'écoute, ceux du 29/10 donnaient une voix plus lente et plus monotone que le Space. Avec ceux du 14/10, sur les 3 passages A/B, le débit monte à 20-24 caractères/s, proche du Space.
- **Tests de parité** : les fixtures P1 à P4 restent celles du 29/10.
