# Les moteurs tournent hors du processus du cerveau et parlent gRPC

Le cerveau est écrit en C# et n'exécute aucun modèle. Chaque moteur est un processus séparé qui expose un contrat gRPC commun, qu'il soit écrit en C# (ONNX, repris de VoxMind), en Python (CUDA) ou qu'il soit un binaire C++ (Strata, Maya). C'est ce qui permet au cerveau de tuer un moteur pour libérer sa carte (ADR 0001), d'isoler des dépendances incompatibles entre elles et de survivre au crash d'un modèle.

## Options écartées

- **ML dans le processus du cerveau, comme VoxMind** : la VRAM ne se libère qu'au bon vouloir de la bibliothèque, un crash du modèle emporte le cerveau, et `libonnxruntime.so` entre en conflit entre sherpa-onnx et Microsoft.ML.OnnxRuntime.
- **HTTP pour les uns, dossier `demande.json` pour les autres** (l'existant) : plusieurs mécanismes à maintenir. gRPC donne un contrat typé et généré des deux côtés, avec la progression en flux.
