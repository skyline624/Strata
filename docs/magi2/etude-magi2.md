# Étude technique MAGI-2 preview (inférence + format int8 ConvRot)

Objectif : spec suffisante pour réimplémenter forward + sampler en C++/CUDA.
Date : 2026-12-02. Recherche en lecture seule.

Sources (tags utilisés ci-dessous)
- [R] = https://github.com/SandAI-org/MAGI-2-preview : `inference/model/magi2_preview.py`, `magi2_refiner.py`, `qwen35.py`, `inference/pipeline/{inference_engine,sampler,preview_data_proxy}.py`, `inference/flash_mh_moe/route.py`, `configs/magi2_preview.json`, `configs/magi2_refiner.json`, README.
- [C] = https://github.com/hiddenswitch/forks-pip-and-uv-installable-ComfyUI : `comfy/ldm/magi2/{model,refiner,convert,sampling,latents}.py`, `comfy/text_encoders/magi2.py`, `comfy_extras/nodes/nodes_magi2.py`, `scripts/convert_magi2.py`.
- [K] = https://github.com/Comfy-Org/comfy-kitchen : `comfy_kitchen/tensor/int8_utils.py`, `comfy_kitchen/backends/eager/quantization.py`.
- [B] = https://sand.ai/blog/magi-2-preview (ne donne que : 114B total / ~6B actifs, 40 couches dont 36 MoE, largeur 3072, 12 têtes x 256, 256 experts/tête top-6, FFN 256->1280->256 SwiGLU, biais sans loss auxiliaire, MagiMuon). Rien sur RoPE, masques, VAE, steps, CFG.
- [H] = en-têtes safetensors lus sur `serveur-ia:/mnt/donnees/serveur-ia-dev/magi2/weights/magi2/diffusion_models/` (aucun tenseur chargé).
- [HF] = cartes/configs Hugging Face (sand-ai/MAGI-2-preview, appmana/MAGI-2-preview-int8, Qwen/Qwen3.5-27B).

Légende : (CERTAIN) lu dans le code ; (PORT) lu seulement dans le port ComfyUI [C] (dont l'auteur annonce la parité avec [R]) ; (INCERTAIN) déduit/estimé.

---------------------------------------------------------------------------------------------------
## 1. Architecture (preview)

### 1.1 Dimensions (configs/magi2_preview.json [R] + [H])
- 40 couches, hidden 3072, head_dim 128, 24 têtes Q et 24 têtes KV (`num_query_groups`=24, donc MHA, pas de GQA) ; qkv = 9216 sorties.
- Flux résiduel = **4 flux mHC** : l'état par token est un vecteur de 4x3072 = 12288 (les adaptateurs sortent 12288).
- Couches denses : 0, 1, 38, 39 (`mm_layers`), MLP dense 3072 -> 16384 (gate/up entrelacés, 2x8192) -> 3072.
- Couches MoE : 2..37 (36 couches).
- Activation `swiglu7` (voir 1.5). Pas de biais sur les linéaires. Pas de softcap (-1).
- Entrées : video 48 canaux (latent Wan2.2), audio 64 canaux, texte 5120 canaux (Qwen3.5-27B).

### 1.2 Multi-Head MoE (CERTAIN : magi2_preview.py `CoreMultiHeadMoE`, route.py)
- Le token (3072) passe par `split_linear` 3072x3072, puis est coupé en **12 têtes de 256**. Chaque tête a son propre routeur et ses **256 experts** => 3072 experts/couche, 36x3072 = 110 592 experts.
- Routeur par tête : `gate` [3072, 256] fp32 (12 têtes x 256 experts lignes, in=256). `scores = sigmoid(x_tête(fp32) @ gate_tête^T)`.
- Sélection : `topk(scores + bias, k=6)`, où bias = `router.expert_bias_ema` (le loader [R] `magi2_checkpointing.py` l'utilise à la place de `expert_bias` ; le biais ne sert qu'à choisir, pas à pondérer).
- Poids : `probs = scores[topk] / sum(scores[topk])` (L1, eps 1e-12, `route_norm`) puis `* route_scale (4.9)`.
- Expert i de la tête h : `y = W_down( swiglu7(x W_gate, x W_up) )` avec W_gate/W_up 256x1280, W_down 1280x256 ; sortie = somme sur les 6 experts de `prob * y`, écrite dans la tranche de 256 de la tête h.
- Ensuite `merge_linear` 3072x3072.
- Experts partagés (toujours actifs, sommés avec la sortie routée) : `shared_expert_fc1` 3072->2560 (gate/up entrelacés), `fc2` 1280->3072 ; plus `modality_specific_shared_expert_fc1/fc2` identiques mais **un jeu par modalité** (video/audio/texte).
- Sortie couche MoE = `merge(moe(split(h))) + shared(h) + modal_shared(h)` avec `h = pre_norm_3mod(x)`.
- Charge actifs/token : voir §4 (~5,9 G de paramètres).

### 1.3 Attention (CERTAIN)
- Pré-norme RMSNorm multi-modalité, puis `linear_g` (3072->24, **gate par tête**, bf16), `linear_qkv`, normes **q_norm/k_norm par tête** (RMSNorm 128, fp32), RoPE partielle, attention avec **sink**, sortie `* sigmoid(g)` par tête, `linear_proj`.
- Sink : un logit appris par tête (`attention.sinks` [1,24] fp32, `sink_token_num`=1). C'est une clé fantôme de valeur nulle : `softmax([s_1..s_N, sink])` ; la sortie est `sum(p_i v_i)` (le sink absorbe de la masse). Réimpl. équivalente : `out = out_flash * exp(lse) / (exp(lse) + exp(sink))`. Le port [C] l'obtient en ajoutant une clé à 3 composantes de logit hi/mid/lo (astuce de précision).
- RoPE (3D) : `ElementWiseFourierEmbed`, voir 1.6. Échelle softmax = 128^-0.5.
- **Masque : aucun.** Attention bidirectionnelle complète sur toute la séquence du sample (video+audio+texte+images réf), pas de causal, pas de fenêtre, pas de chunks autorégressifs (`causal=False`, window -1/-1 dans `_fa3_varlen_func_with_sink_inference`). Pas de MAGI-1 par chunk ici. Les échantillons du batch (cond/uncond) sont indépendants (varlen cu_seqlens).
- RMSNorm : fp32, `y = x * rsqrt(mean(x^2)+1e-6) * (w + 1)` (le poids stocké est un delta autour de 1). Multi-modalité : `weight` de taille `num_modality*dim`, une tranche par modalité.

### 1.4 Hyper-connections mHC (CERTAIN : MHCHandler, port TransformerLayer)
n=4 flux, x ∈ R^{T x 4 x 3072}. Pour chaque branche b ∈ {attn, mlp} (paramètres `mhc_*_attn` / `mhc_*_mlp`) :
1. `n = RMSNorm_fp32(x_flat(12288)) * (mhc_norm.weight+1)` (norme multi-modalité sur 12288).
2. `h = n @ phi_b` avec `phi_b` fp32 [12288, 24] ; split en `h_pre`(4), `h_post`(4), `h_res`(16).
3. `s = 1/sqrt(4*3072)` ; `pre = sigmoid(alpha_pre*s*h_pre + bias_pre)` (4) ; `post = 2*sigmoid(alpha_post*s*h_post + bias_post)` (4) ; `res = Sinkhorn(alpha_res*s*h_res + bias_res)` (4x4, 20 itérations : exp(logit - max) puis alternance normalisation lignes/colonnes, eps 1e-12).
4. Entrée de branche : `u = sum_j pre_j * x_j` (3072).
5. Sortie : `x_i <- sum_j res_ij x_j + post_i * branche(u)` pour i=0..3 (accumulation fp32).
Séquence par couche : attn (norme mHC attn -> u -> attention -> connexion), puis mlp (norme mHC mlp calculée sur les flux mis à jour -> u -> MLP/MoE -> connexion). Les scalaires alpha sont fp32 [1] (init 0.01).
Après la dernière couche : `final_norm_{video,audio}` (RMSNorm 12288) puis `final_linear_{video,audio}` 12288 -> 48 / 64 (fp32, sans biais) appliquées directement aux 4 flux concaténés (pas de réduction des flux).

### 1.5 swiglu7 (CERTAIN)
Entrée entrelacée (colonne paire = gate g, impaire = linéaire u) : `g = min(g, 7)` ; `u = clamp(u, -7, 7)` ; `out = g * sigmoid(1.702*g) * (u + 1)`. Dans les experts routés gate et up sont des matrices séparées (même formule).

### 1.6 Disposition des tokens, modalités, RoPE, temps (CERTAIN : preview_data_proxy.py, Transformer.forward)
- Séquence par échantillon : `[video T*H*W | audio L_a | texte L_t | (token spécial image_k, patches image_k)*]`.
  Le token spécial d'une image = moyenne des embeddings texte (5120) des tokens couvrant la chaîne `<Figure 1>` ; son routage = texte ; ses patches = video.
  Modalité (0 video, 1 audio, 2 texte) -> choisit les poids dans les couches `mm_layers` (qkv, g, proj, MLP dense, normes) et dans `modality_specific_shared_expert*` / `pre_norm` des couches MoE.
- Embeddings (fp32, avec biais) : video 48->12288, audio 64->12288, texte 5120->12288 (`pre_adapter.*_embedder`). Les 12288 = 4 flux de 3072.
- **Temps** : pas de modulation adaLN. Le timestep normalisé `t/1000` (par token : bruit = t, texte/images de référence = 0) passe par `sinusoidal_embedding_1d(64)` (cos puis sin ; position = t*1000 ; fréquences exp(-ln(10000)*k/32)) et **écrase les 64 premiers canaux** de l'embedding de chaque token (`x[:, :64] = emb`). Donc seul le flux 0 porte le temps au départ. Le refiner n'a pas d'entrée temps (PORT).
- Coordonnées (t,h,w,T,H,W,refT,refH,refW) par token :
  - video : grille (T,H,W) à `t=0..T-1`, ref = taille (échelle 1, `spatial_rope_interpolation: extra`) ;
  - audio : taille (L_a,1,1), ref ((L_a-1)//8+1, 1, 1) => échelle temporelle (ref-1)/(L_a-1) (250 frames audio -> axe temps de 32 frames video) ;
  - texte : taille (L_t,1,1), ref (1,1,1), offset t=-L_t => échelle 0 donc rotation identité (INCERTAIN : déduit de la formule, cohérent avec le code) ;
  - image réf k : patches à t = T+2+k, taille=ref ; token spécial (t, -1, -1, 1,h,w,1,h,w).
- Formule RoPE : `scales=(ref-1)/(size-1)` (=1 si ref=size=1) ; `centers=(size-1)/2` sauf `centers[t]=0` ; `proj[axe,band] = (coord-center)*scales*bands[band]` ; bands = `pre_adapter.rope.bands` (buffer fp32 [16] dans le checkpoint, = head_dim/8). Table = `[sin(48) | cos(48)]` (ordre axe t,h,w x 16 bandes). Appliquée en **split-half** sur les 96 premiers canaux de q et k (`x[i], x[i+48]` pairés, `x*cos + rotate_half(x)*sin`) ; les 32 derniers canaux de la tête ne tournent pas. Ordre : RMSNorm q/k (fp32) puis RoPE.

---------------------------------------------------------------------------------------------------
## 2. Pipeline d'inférence

### 2.1 Texte
- Encodeur : Qwen3.5-27B (`Qwen3_5TextModel`, 64 couches hybrides linear-attn/full-attn 3:1, hidden 5120 [HF config]). Sortie utilisée : `hidden_states[-(skip_layer+1)]` avec **skip_layer=2** => `hidden_states[-3]` (sortie de la couche 62 sur 64, avant la norme finale) [R qwen35.py, inference_engine.py:`initialize_text_encoder`, défaut 2 ; port : `layer_idx=-3`].
- Prompt brut sans template de chat. Si JSON structuré (clé `global_layer`) -> aplati en markdown compact (`json_to_compact_markdown`, code dans qwen35.py ; port [C] `text_encoders/magi2.py`). Tokenizer Qwen avec pré-split CJK isolé. Troncature 7000 tokens, padding right (sans batch = pas de pad).
- Sortie : [1, L_t, 5120] bf16. Texte négatif : prompt négatif par défaut long (~1 600 caractères, env `NEGATIVE_PROMPT`, `DEFAULT_NEGATIVE_PROMPT` dans inference_engine.py). CFG = 2 séquences par pas (cond, uncond).
- I2V : image -> letterbox -> Wan2.2 VAE fp32 (encodeur) -> latent normalisé ; image réf ajoutée à la séquence (voir 1.6), `<Figure 1>` injecté dans le prompt (`reference_layer`). `use_ref_for_uncond: true` : l'image reste aussi dans la branche uncond.

### 2.2 Formes de latents (10 s, preview) (CERTAIN : `_resolve_lengths`, evaluate)
- `fps=12.5`, `vae_stride=[8,16,16]`, `patch_size=[1,1,1]`.
- T = ((round(10*12.5*2)-1)//8)+1 = (250-1)//8+1 = **32** frames latentes (= 125 frames video à 12.5 fps, Wan2.2 stride temporel 4).
- H x W latents = 512/16 x 896/16 = **32 x 56** (README : « preview 512x896 », defaut Comfy 896x512 LxH ; l'orientation est INCERTAINE mais le nombre de tokens est identique).
- Tokens video : 32*32*56 = **57 344**. Audio : 25 Hz x 10 s = **250** tokens (64 canaux, `audio_latent_fps=25`). Texte : L_t (cond) et L_n (uncond ~350-450 ; INCERTAIN), max 7000. I2V : + 1792 patches + 1 token.
- Total par séquence N ≈ 57 344 + 250 + L_t = **~59,6 k** pour L_t=2000 (INCERTAIN sur L_t ; 58 k à 65 k typique).
- Latents init : `randn` fp32 [1,48,32,32,56] video ; `randn` [1,250,64] audio ; `seed 42`.
- Normalisation latent Wan2.2 (mean/std par canal, 48) appliquée à l'encodage ; au décodage `z/(1/std)+mean` [C latent_formats.Magi2].

### 2.3 Sampler (CERTAIN : sampler.py, magi2_preview.json)
- **Flow matching**, prédiction de vitesse v (flow_prediction), scheduler `FlowUniPCMultistepScheduler` (UniPC bh2, solver_order 2, lower_order_final, predict_x0, corrector actif, final sigma=0). Pas de distillation (100 pas).
- `num_inference_steps = 100`, `shift = 7.0`. Le scheduler est créé avec ses défauts (shift config 1.0) : `sigma_max=0.999`, `sigma_min=0` (table non shiftée), puis `set_timesteps(n, shift=7)` : `sigmas = linspace(0.999, 0, n+1)[:-1]`, `s' = shift*s/(1+(shift-1)s)`, `timesteps = int64(s'*1000)` (troncature), sigma final ajouté = 0. Le modèle reçoit `t/1000` (entier tronqué) ; le solveur garde les sigmas flottants. Le port [C] `sampling.py` reproduit la table (annonce un calendrier identique bit à bit).
- Sigma-conversion : `x0 = x - sigma*v` ; mises à jour UniP/UniC bh2 d'ordre 2 (formules lignes 775-1047 de sampler.py ; rho=0.5 pour ordre 2 predictor ; corrector résout R rho = b).
- **CFG** : 2 passes/pas (cond, uncond) via batch de 2. `v = v_u + g*(v_c - v_u)` avec g_video=5.0, g_audio=7.0 ; vidéo et audio ont chacun leur scheduler. `use_cfg_trick/dynamic/skimmed/rescale` = désactivés par défaut.
- 100 pas x 2 passes = **200 forwards** du transformer 114B par clip.

### 2.4 Refiner (CERTAIN : config, `evaluate_magi2_refiner_with_latent`)
- Entrée : latent video final du preview (32,32,56) -> interpolation **trilinéaire align_corners** vers (2T-1 = **63**, 68, 120) (1088x1920 / 16), stride [4,16,16] ; re-bruité : `x = x*sigma + noise*sqrt(1-sigma^2)` avec `sigma = signal_scale(idx 220)` de la table DDPM zero-terminal-SNR (betas linspace(sqrt(0.00085), sqrt(0.012),1000)^2, rescalés) [C sampling.py].
- Audio : `audio_noise_scale=-1` => **0 token audio** dans le refiner.
- 5 pas, shift 5.0, CFG 2.0 (video) / 5.0 (audio, inutilisé), 2 forwards/pas = 10 forwards. Texte : mêmes embeddings cond / uncond.
- Modèle refiner : 30 couches, hidden 4096, 32 têtes (128), 8 têtes KV (GQA 4:1, qkv=6144), MLP dense swiglu7 de largeur intermédiaire **10920** (up_gate 21840), couches 0,1,28,29 à poids par modalité, pas de mHC / sink / MoE / temps. Attention gatée (`linear_g` 4096->32), q/k norm, RoPE identique. Attention **fenêtrée par blocs** pour les tokens video : blocs (8,4,4) en (t,h,w), rayon (2,2,2) blocs (jusqu'à 125 blocs voisins = 16 000 clés video) + tous les tokens texte/audio ; les requêtes texte/audio voient tout [C refiner.py `block_window_attention`, R config `attn_config.window`].
- Sortie refiner : latent (48, 63, 68, 120) = **514 080 tokens video**, 25 fps (249 frames).

### 2.5 Décodage
- VAE video : **turbo VAE** par défaut (`use_turbo_vae: true`, TurboV3-Wan22-TinyShallow, décodeur seul distillé, fenêtre temporelle glissante `first_chunk_size`=7, `step_size`=7, compression 4x temporelle, 16x spatiale, patch 2 ; `turbo_vae/checkpoint.ckpt` 2 Go ; en safetensors 428 Mo `vae/magi2_turbo_vae.safetensors`). Alternative : Wan2.2 VAE (`vae/Wan2.2_VAE.pth`, fp32 2,8 Go ; requis pour l'encodage I2V). Sortie `[-1,1]` -> `*0.5+0.5`, clamp, uint8. Preview décodé à 12.5 fps (125 frames), refiner à 25 fps (249 frames).
- VAE audio : Stable-Audio-Open-1.0 (Oobleck, `stable-audio-open-1.0/model.safetensors` 4,85 Go dont VAE ; latent 64 ch), décodage fp32 ; 25 latents/s x 2048 échantillons = 51,2 kHz logique, rééchantillonné x441/512 (sinc/scipy.resample) vers 44,1 kHz. Mux ffmpeg AAC.

---------------------------------------------------------------------------------------------------
## 3. Format int8 « ConvRot » (appmana/MAGI-2-preview-int8)

### 3.1 Fichiers ([HF], [H])
- `diffusion_models/magi2_preview_int8_convrot-0000{1,2,3}-of-00003.safetensors` (42,2 + 42,1 + 31,2 Go) + `.safetensors.index.json` (`weight_map` -> fichier ; `metadata.total_size`). Préview : 2695 tenseurs, **115 548 151 612 octets** (107,6 GiB). Métadonnée safetensors : `{"config": {"transformer": {"image_model":"magi2","text_in_channels":5120,"top_k":6,"route_scale":4.9}}}`.
- `magi2_refiner_int8_convrot.safetensors` : 625 tenseurs, **6 797 257 268 o** (6,33 GiB) ; config `{"image_model":"magi2_refiner","text_in_channels":5120,"window_block_size":[8,4,4],"window_radius":[2,2,2]}`.
- Le texte (Qwen3.5-27B int8) est dans un autre repo (appmana/Qwen3.5-27B-int8). Le VAE audio n'est pas fourni (Comfy-Org/stable-audio-open-1.0_repackaged).

### 3.2 Noms (clés remappées par `comfy/ldm/magi2/convert.py`)
Préfixes : `pre_adapter.{video,audio,text}_embedder.{weight,bias}`, `pre_adapter.rope.bands`, `post_adapter.final_{norm,linear}_{video,audio}.weight`, `block.layers.N.*`.
Par couche (couche 2, MoE ; N=0,1,38,39 ajoutent un suffixe `.0/.1/.2` = modalité sur qkv, g, proj, up_gate_proj, down_proj, voir plus bas) :
```
attention.pre_norm.weight F32 [3072]  (couches multimodales: [9216]=3x3072)
attention.q_norm.weight / k_norm.weight F32 [128]  (mm: [384])
attention.sinks F32 [1,24]
attention.linear_g.weight BF16 [24,3072]           (mm: linear_g.{0,1,2}.weight)
attention.linear_qkv.{weight I8 [9216,3072], weight_scale F32 [9216,1], comfy_quant U8 [72]}
attention.linear_proj.{weight I8 [3072,3072], weight_scale F32 [3072,1], comfy_quant U8[72]}
mhc_alpha_{pre,post,res}_{attn,mlp} F32 [1]; mhc_bias_{pre,post}_{attn,mlp} F32 [4]; mhc_bias_res_* F32 [4,4]
mhc_norm.weight F32 [12288] (mm [36864]); mhc_phi_fused_{attn,mlp} F32 [12288,24]
mlp.pre_norm.weight F32 [9216] (3 modalités même en MoE)
mlp.split_linear / merge_linear  I8 [3072,3072] (+weight_scale F32 [3072,1] + comfy_quant)
mlp.shared_expert_fc1  I8 [2560,3072]; shared_expert_fc2 I8 [3072,1280]
mlp.modality_specific_shared_expert_fc1.{0,1,2} I8 [2560,3072]; ..._fc2.{0,1,2} I8 [3072,1280]
mlp.moe_mlp.router.weight F32 [3072,256]; router.bias F32 [3072]   (= expert_bias_ema)
mlp.moe_mlp.gate_proj.weight I8 [3072,1280,256], weight_scale F32 [3072,1280,1], comfy_quant U8 [93]
mlp.moe_mlp.up_proj.weight   I8 [3072,1280,256], weight_scale F32 [3072,1280,1]
mlp.moe_mlp.down_proj.weight I8 [3072,256,1280], weight_scale F32 [3072,256,1]
```
Couches denses (0,1,38,39) : `mlp.up_gate_proj.{0,1,2}.weight I8 [16384,3072]`, `mlp.down_proj.{0,1,2}.weight I8 [3072,8192]`.
Experts : index d'expert global = `tête*256 + e` (tête 0..11). Les poids source étaient `W_gate/W_up [E,in,out]`, `W_down [E,out,in]` ; le convertisseur les transpose en `[E,out,in]` (la dimension réduite est la dernière). `gate/up` : out=1280, in=256 ; `down` : out=256, in=1280.
`comfy_quant` = JSON UTF-8 en uint8 : `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}` (72 o ; experts : + `"num_experts": 3072` = 93 o). Le refiner suffixe 4 pour le down 10920 (70 o).
Refiner (par couche) : `attention.linear_qkv` I8 [6144,4096], `linear_proj` [4096,4096], `linear_g` BF16 [32,4096], `q_norm/k_norm` F32 [128] (mm [384]), `pre_norm` F32 [4096] (mm [12288]), `mlp.up_gate_proj` I8 [21840,4096], `mlp.down_proj` I8 [4096,10920], idem `.0/.1/.2` pour couches 0,1,28,29. Pas de mhc/sinks.

### 3.3 Quantification (K `quantize_int8_convrot_weight`, C `convert_magi2.py`)
- Quantifiés : qkv, proj, MLP denses, split/merge, shared/modality shared fc1/fc2, banques routées gate/up/down. Regex : `convert_magi2.py:TRANSFORMER_QUANTIZED`.
- Groupe = le plus grand de (256, 64, 16, 4) qui divise `in_features` (tous les in du preview : 3072, 8192, 1280, 256 -> **256** ; refiner : 4096 -> 256, 10920 -> **4**).
- Hadamard « régulier » (puissance de 4) : `H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`, `H = kron(H4,...,H4)/sqrt(g)`. `H` est **symétrique et orthonormée : H^T = H, H H = I**.
- Poids : `W_rot[o, G, :] = W[o, G, :] @ H^T` pour chaque bloc G de g colonnes (avec in = n*g). Échelle par canal de sortie : `scale[o] = max(|W_rot[o,:]|)/127` (min 1e-30) ; `q = clamp(round(W_rot/scale), -128, 127)` int8. Stocké : `weight` (int8 [out,in] ou [E,out,in]), `weight_scale` fp32 `[out,1]` / `[E,out,1]`.
- Déquantification : `W ≈ ((q.float()*scale) groupé) @ H` par bloc (retour dans la base d'origine).
- Erreur annoncée : experts 0,73 % rel., denses 0,94 % (README).

### 3.4 Calcul de y = W x depuis les tenseurs stockés
Identité : `W x = (W H^T)(H x)` par bloc. Donc :
1. Rotation des activations par blocs de g : `x_rot[G] = x[G] @ H` (fp32 ou bf16, bloc 256x256 = matmul 256x256 ou transformée rapide).
2. **Dense (K int8_linear, eager)** : quantification dynamique par ligne (token) sur tout K : `s_x = max|x_rot|/127`, `x8 = clamp(round(x_rot/s_x),-128,127)` ; `acc = x8 @ q^T` (int32) ; `y = acc * s_x[token] * scale[o]` castée en bf16 (+ biais éventuel). W8A8 dynamique ; accumulation int32 (tensor cores int8).
3. **Experts routés (port [C], Triton)** : pas de quantif. d'activation. `x_rot` (fp32) est découpée en `x_hi + x_lo` (deux bf16), `acc = (x_hi @ q^T + x_lo @ q^T)` en fp32 (q int8 converti exactement en bf16), puis `gate = acc*scale_g[e,o]`, `up = acc*scale_u[e,o]`, `h = swiglu7(gate, up)` ; `h` est lui aussi tourné (1280 = 5 blocs de 256) puis `y = (h_hi@qd + h_lo@qd) * scale_d[e,o] * prob`. W8A16-like. Le choix W8A8 pour les experts est possible mais non validé par le port (INCERTAIN sur la perte de qualité).
4. Les groupes gate/up/down d'une banque doivent partager le même g (assert dans le port).

### 3.5 Tenseurs gardés hors int8 ([H]) — NB : le README dit « bf16 », en fait **F32** pour presque tout
| Catégorie | Dtype | Taille (preview) |
|---|---|---|
| Experts routés (gate/up/down I8 + scales F32) | int8 / F32 | 102,41 GiB (I8 101,25 + scales 1,16) |
| Attention (qkv/proj I8, g BF16, norms/sinks F32) | mixte | 1,70 GiB |
| Experts partagés + par modalité | I8 (+F32 scales) | 1,59 GiB |
| MLP dense (couches 0,1,38,39) | I8 | 0,85 GiB |
| split/merge | I8 | 0,63 GiB |
| text_embedder (F32 [12288,5120]) | F32 | 0,234 GiB |
| routeurs (weight + bias) | F32 | 0,106 GiB |
| mHC (phi, alpha, bias, norm) | F32 | 0,090 GiB |
| autres adaptateurs, rope.bands, final_* | F32 | ~0,01 GiB |
Refiner : dense_mlp 4,75 GiB, attention 1,50 GiB, adaptateurs F32 0,08 GiB (total 6,33 GiB). Seuls `attention.linear_g` sont BF16 (0,007 GiB).
Total preview 107,6 GiB = ~96 % experts. Les experts dominent tout.

---------------------------------------------------------------------------------------------------
## 4. Calcul et mémoire par pas (résolution preview, 10 s)
Hypothèses : N ≈ 59,6 k tokens/séquence (L_t=2000), batch CFG 2. (INCERTAIN sur L_t : formules en N.)

### 4.1 FLOPs forward (1 séquence)
- Linéaires actifs/token (params) : couche MoE = attn 37,8 M + split/merge 18,9 M + routé 72 experts x 983 040 = 70,8 M + shared 11,8 M + modal-shared 11,8 M + routeur 0,8 M = **151,9 M** ; couche dense = 37,8 + 75,5 = 113,3 M. Total = 36 x 151,9 + 4 x 113,3 = **5,92 G** (« ~6B actifs » confirmé) => 11,84 GFLOP/token.
- Linéaires/séquence : 11,84e9 x 59,6e3 = **0,71 PFLOP**.
- Attention (non masquée) : `4 * N^2 * 3072` par couche = 43,6 TFLOP ; x40 = **1,75 PFLOP**.
- Total forward = **~2,45 PFLOP** ; par pas (cond+uncond) = **~4,9 PFLOP** ; **100 pas = ~490 PFLOP**. L'attention fait ~71 % du calcul.
- Refiner (1 forward) : params 176,3 M/couche x30 = 5,29 G -> 10,6 GFLOP/token x 514 080 = **5,4 PFLOP** ; attention fenêtrée : ~12 150 clés video moyennes (clipping bords) + L_t -> 4*14,2e3*4096 par token/couche x30 x514k = **~3,6 PFLOP** ; total ~9 PFLOP/forward, x10 forwards = **~90 PFLOP**.
- Sur 2x RTX 3090 (serveur-ia, 24 Go chacune, 125 Go RAM dont ~20 Go libres au moment du relevé) : pic théorique ~71 TFLOPS bf16 (acc fp32) et ~284 TOPS int8 (INCERTAIN, chiffres constructeur) ; réaliste 40-50 %. Ordre de grandeur : attention bf16 3,5 PFLOP/pas -> ~100 s/pas/GPU ; linéaires int8 ~1,4 PFLOP -> ~10-15 s ; ~2 min/pas, **~3 h pour 100 pas sur 1 GPU, ~1,5 h en répartissant cond/uncond sur 2 GPU**, hors refiner (~1 h de plus). Leviers : attention int8 (type SageAttention, présent dans comfy-kitchen), moins de pas, CFG tronqué.

### 4.2 Poids touchés par pas
- Avec N=60 k et 6/256 de sélection par tête, ~1 400 tokens/expert : **tous les experts sont actifs** à chaque couche => **115,5 GB de poids lus par forward** (2,9 GB/couche, dont 2,84 GiB d'experts). Si cond+uncond sont batchés dans le même appel, une seule lecture par pas (~115,5 GB) ; sinon x2.
- Ne tient ni en VRAM (2x24 Go) ni en RAM libre : streaming couche par couche depuis disque/RAM requis. Intensité arithmétique forte : 4,9 PFLOP / 115,5 GB ≈ 42 000 FLOP/octet ; débit nécessaire ~1 Go/s pour un pas de ~110 s. **Le streaming n'est pas le goulot, le calcul oui.**
- Refiner : 6,8 GB, résident sans problème.

### 4.3 Mémoire d'activations (1 séquence, N=59,6 k, INCERTAIN selon dtype)
- Flux résiduel N x 12288 : 1,46 GB en bf16 (2,93 GB en fp32). x2 pour le batch CFG.
- qkv/q/k/v : N x 9216 x 2 o = 1,1 GB ; attention flash : pas de matrice N^2 (le sink se calcule dans le softmax).
- MoE : scores routeur N x 12 x 256 fp32 = 0,73 GB ; lignes routées 72N = 4,3 M lignes x 1280 x 2 o = 11 GB si matérialisées => à fusionner/chunker (le port chunke par 65 536 lignes).
- Logits mHC : N x 24 fp32 = faible ; Sinkhorn par token (4x4) négligeable.
- Ordre de grandeur de travail : ~6-10 GB par séquence avec chunking, hors poids.
- Refiner (514 080 tokens) : résiduel bf16 4,2 GB (fp32 8,4 GB), q 4,2 GB, k+v 2,1 GB, gates 0,07 GB ; + copie fp32 de l'MLP -> viser 16-20 GB (le port décharge le résiduel en RAM hôte quand ça ne tient pas).

---------------------------------------------------------------------------------------------------
## 5. Points à surveiller pour la réimplémentation C++/CUDA
1. Reproduire exactement : timesteps entiers tronqués (`int64(sigma*1000)`), table de sigmas shiftée une seule fois (à tester contre [C] `flow_unipc_training_sigmas`), UniPC bh2 ordre 2 avec corrector.
2. Écrasement des 64 premiers canaux par l'embedding temporel (flux 0 seulement).
3. mHC : phi fp32 [12288,24], Sinkhorn 20 itérations, accumulation fp32 pour la connexion.
4. Sink attention + gate sigmoid par tête ; q/k RMSNorm avant RoPE partielle (96/128 canaux, split-half).
5. Routeur : sigmoid fp32, sélection avec `router.bias` (=`expert_bias_ema`), poids sans biais, normalisation L1 puis x4.9. Tri stable des (token, expert) par expert.
6. ConvRot : rotation par blocs de 256 (g=4 pour 10920 refiner) ; H symétrique donc même matrice pour poids et activations ; quantification dynamique par ligne pour le dense.
7. Les facteurs tenseurs `time` / `mm_layers` : modalité = tranche contiguë de la séquence (video | audio | texte+spéciaux) dans le port ; images réf = video, token spécial = texte.
8. Vérification : comparer couche par couche avec le port ComfyUI (parité annoncée « dans le bruit bf16 » pour le preview, 0,8 % pour le refiner) et `tests/unit/magi2_reference.py` du fork.

## 6. Incertitudes résumées
- Longueur réelle du texte (impacte N et l'attention, ~+/-10 %).
- Orientation 512x896 vs 896x512 (sans effet sur le compte de tokens).
- dtype exact du flux résiduel et des accumulations dans le kernel de référence (le port garde bf16 stream, fp32 pour mHC/sorties).
- Débits GPU 3090 (chiffres constructeur non mesurés).
- Les fichiers sources du fork n'ont pas été vérifiés par exécution ; lecture seule.
- Le texte rope=identité (échelle 0) est déduit de la formule, pas d'un test numérique.
