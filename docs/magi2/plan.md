# Plan de portage de MAGI-2 preview dans Strata (`strata-magi2`)

Sources : `etude-strata.md`, `etude-magi2.md` (même dossier). Cible : 2x RTX 3090 (sm_86, 24 Go), 125 Gio de RAM, NVMe.
Poids : `appmana/MAGI-2-preview-int8` (ConvRot int8), sur le serveur dans `/mnt/donnees/serveur-ia-dev/magi2/weights/`.

## Ce que coûte un clip (estimation, pas une mesure)

- Preview : 100 pas FlowUniPC, CFG = 2 forwards par pas, ~59,6 k tokens par séquence, ~2,45 PFLOP par forward
  dont ~71 % d'attention bidirectionnelle.
- 3090 : ~71 TFLOPS fp16 (accumulation fp32), ~142 avec accumulation fp16 ; ~285 TOPS int8. Un noyau flash bien fait
  atteint 60-70 % du pic.
- Soit ~40-50 s par forward et par carte. En plaçant cond sur une carte et uncond sur l'autre : ~100 x 45 s = **~75 min**.
- Refiner : ~90 PFLOP (attention fenêtrée, 514 k tokens, 5 pas) : **~15-20 min** sur 2 cartes.
- Total : **~1 h 30 par clip de 10 s**, hors encodage texte et VAE. Moins de pas (50) divise le temps preview par 2,
  au prix d'une perte de qualité à mesurer.
- Poids : les 115,5 Go sont tous lus à chaque forward. Ils ne tiennent pas en RAM à côté du reste ; lecture O_DIRECT.
  **Mesuré (J5) : le disque (Crucial P1, QLC, PCIe 3 x4) plafonne à ~1,6 Go/s en lecture séquentielle**, quels que soient le bloc (4 à 64 Mo) et le
  nombre de lectures parallèles (1 à 4) : **~72 s par passage**, plus que le calcul (~45 s). Un pas est donc borné par le disque (~75 s), pas par le GPU ;
  les 100 pas font ~2 h, et seul un cache de couches en RAM (voir le rapport J5) ou un disque plus rapide change ça.
  Les deux cartes lisent la même couche au même moment : une seule lecture disque par couche, copiée vers les deux cartes depuis un anneau pinned.

## Choix de conception

1. **Binaire séparé** `strata-magi2`, option CMake `STRATA_BUILD_MAGI2` OFF par défaut, sur le modèle de DSV41.
   Code dans `src/magi2/`. On copie et adapte (moe_fused.cu, attn_prompt.cuh, hadamard_rows) plutôt que de généraliser
   le code LLM.
2. **Poids lus en place** depuis les safetensors : petit lecteur d'en-tête safetensors, table `tensors.txt`
   (fichier, offset, octets, dtype) comme le pack DeepSeek, aucune copie.
3. **Parallélisme** : CFG réparti (cond sur GPU0, uncond sur GPU1), pas de tensor parallel. Plus simple, aucune
   communication entre cartes pendant le forward, seul le mélange CFG final passe par l'hôte.
4. **Streaming layer-major** : pour chaque couche, lire ses poids une fois, les envoyer aux deux cartes, traiter tous
   les tokens. Double tampon : couche n+1 en transfert pendant le calcul de la couche n.
5. **GEMM** : W8A8 par ligne pour les denses (activation tournée par Hadamard 256 puis quantifiée par ligne, comme la
   référence), MoE groupé W8A8 sur 12 têtes x 256 experts top-6. La référence ComfyUI fait les experts routés en W8A16 :
   W8A8 est à valider en parité, repli W8A16 sinon.
6. **Attention** : noyau flash non causal propre (WMMA/mma.sync, D=128, softmax en ligne, sink par tête, gate sigmoïde),
   RoPE 3D partielle et RMSNorm q/k fusionnées en amont. C'est le gros morceau.
7. **Hors moteur C++, en Python** : tokenizer, encodeur texte, VAE turbo, VAE audio, mux ffmpeg. Ils tournent une fois par
   clip ; les réécrire n'apporte rien. Le binaire reçoit les embeddings texte et rend les latents.
   - Encodeur texte Qwen3.5-27B int8 ConvRot (~28 Go) : à faire tourner en PyTorch avec déchargement, ou par strata-q36
     si son architecture correspond (à vérifier : `hidden_states[-3]` à extraire).
8. **Référence de parité** : script PyTorch qui charge une couche à la fois depuis les safetensors (déquantification
   ConvRot), à partir du code SandAI, sur une petite séquence (1 latent de 4x4x2). Chaque jalon compare au tenseur près.

## Jalons

| # | Contenu | Validation |
|---|---|---|
| J0 | Référence PyTorch couche par couche + jeux de tenseurs de test (entrées/sorties d'une couche dense, d'une couche MoE, d'un forward complet sur séquence minuscule) | la référence redonne les sorties du code SandAI sur 1 couche |
| J1 | Squelette `strata-magi2` : CMake, lecteur safetensors, table des tenseurs, chargement d'une couche en VRAM | build sm_86 sur le serveur, sommes de contrôle des tenseurs |
| J2 | GEMM W8A8 dense + Hadamard + routeur sigmoïde (biais de sélection, L1, x4.9) + MoE groupé | parité couche MLP dense et couche MoE |
| J3 | Attention flash non causale (sink, gate, RoPE 3D, RMSNorm q/k) | parité attention, puis débit mesuré à N=60 k. **Fait** : 92 TFLOPS bf16 (accumulation fp32, pas à demi-débit sur la 3090 malgré la fiche NVIDIA), 484 ms par couche, 19,4 s d'attention par forward au lieu des ~31 s estimés. Variante int8 (`--attn int8`, façon SageAttention : K lissé, Q·Kᵀ en int8, P·V en bf16) : 385 ms par couche (x1,24), pas réel 44,2 s au lieu de 47,8 ; erreur de l'attention 6-7e-3 au lieu de ~1e-3, vitesse de la chaîne 0,30-0,32 au lieu de 0,285 ; même netteté sur un clip de 3 s. **bf16 reste par défaut** : le gain est ~1 % sur 3 s, ~7 % sur 10 s |
| J4 | mHC (4 flux), embedding temporel, couches 0..39, adaptateurs d'entrée/sortie par modalité | parité forward complet, séquence minuscule. **Fait** : chaque couche sur entrée imposée ≤ 1,44e-2, chaîne 0,12 et vitesse 0,285 (bruit bf16, comme SandAI contre la référence), 2 cartes bit-identiques. Lecture des poids 0,9 Go/s seulement (0,38 par carte à deux) : à traiter en J5 |
| J5 | Streaming layer-major depuis le NVMe, 2 cartes en CFG réparti, FlowUniPC + CFG | 1 pas à taille réelle : temps et mémoire mesurés. **Fait** : parité du sampler CPU (SandAI, 7,6e-6 à 9,9e-6 sur 100 pas), `test-step` sur 2 cartes dans la tolérance (couche 3e-2). Pas réel (59 594 tokens) : **67,8 s**, borné par le disque (1,71 Go/s, 115 Go) ; calcul 46,9 s (flash 19,0, mHC+normes 13,3, MoE 13,2) ; VRAM 11,3 Gio par carte, RAM 9,6 Gio ; soit ~113 min par clip. compute-sanitizer 0 erreur : `stream.cpp` (lecteur O_DIRECT + anneau pinned), `sampler.cpp` (FlowUniPC + CFG sur l'hôte), `ops_test.cu` (blocs de tokens, deux emplacements de couche en VRAM, un thread par carte). **Puis placement par niveaux, comme DSV41** : poids hors experts (4,9 Gio) fixes en VRAM sur les deux cartes, experts routés répartis également par couche (les plus utilisés d'abord, `--expert-profile`) dans la VRAM libre (~11 100 par carte, 10 %), le reste en RAM pinned (92 Gio, 90 %), le disque seulement au premier pas ; MoE tête par tête (tampons 0,5 Gio au lieu de deux couches). Pas réel : **47,8 s** (calcul seul, plus de lecture disque), ~80 min par clip ; VRAM 22 Gio par carte, RAM 101 Gio ; parité `test-step` sur les trois niveaux, `test-moe` identique à J2, compute-sanitizer 0 erreur |
| J6 | Côté Python : encodeur texte, VAE turbo, VAE audio, mux ; premier clip preview (sans refiner) | une vidéo de 10 s lisible |
| J7 | Refiner (dense, GQA, attention fenêtrée par blocs) | parité puis clip 1080p |
| J8 | Moteur vidéo `magi2` dans serveur-ia (engine.yaml, adaptateur gRPC) | génération depuis la console |

J3 et J5 décident de la suite : si une étape de preview à taille réelle dépasse ~90 s par carte, le temps par clip
devient déraisonnable et il faudra réduire les pas ou la résolution.

## Risques

- Attention : 71 % du calcul ; sans un noyau proche du pic, tout le reste ne compte pas.
- W8A8 sur les experts routés peut s'écarter de la référence (qui est en W8A16).
- RAM : il faut décharger Strata/Maya pendant une génération (ils prennent 60-70 Go).
- Disque : 68 Go libres une fois les poids téléchargés.
- Durée du portage : plusieurs semaines de travail, jalons J0 à J6 avant le premier clip.
