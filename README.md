# Transformer Block - Projet d'Accélération Matérielle

## 📚 Contexte Académique

Ce projet est un **exercice pédagogique** dont l'objectif principal est l'**étude et la mise en œuvre de techniques d'accélération matérielle** sur CPU (OpenMP) et GPU (CUDA/cuBLAS/cuDNN).

> **Note importante** : L'implémentation du Transformer elle-même n'est pas l'objectif de ce projet. La base de code a été générée avec l'assistance de **Claude Opus 4.5** pour obtenir rapidement une implémentation de référence propre et fonctionnelle, permettant de se concentrer sur les aspects d'optimisation et de parallélisation.

## 🎯 Objectifs du Projet

1. **Établir un baseline CPU séquentiel** mesurable et correctement profilable
2. **Identifier les bottlenecks computationnels** via profiling (gprof, Nsight)
3. **Implémenter des optimisations progressives** :
   - Parallélisation CPU avec OpenMP
   - Accélération GPU avec CUDA et cuBLAS
   - Utilisation de cuDNN pour les opérations standard
4. **Mesurer et analyser les speedups obtenus**
5. **Comprendre les enjeux pratiques** de l'optimisation HPC

## 🏗️ Architecture du Transformer

Le code implémente un **bloc Transformer encoder complet** (architecture GPT-2/BERT) :

```
Input (B, T, C)
    │
    ├─────────────────────┐
    │                     │ (residual)
    ▼                     │
LayerNorm1                │
    │                     │
    ▼                     │
Multi-Head Attention      │
(Bidirectional)           │
    │                     │
    ▼                     ▼
    + ◄───────────────────┘
    │
    ├─────────────────────┐
    │                     │ (residual)
    ▼                     │
LayerNorm2                │
    │                     │
    ▼                     │
Feed-Forward Network      │
(Linear → GELU → Linear)  │
    │                     │
    ▼                     ▼
    + ◄───────────────────┘
    │
    ▼
Output (B, T, C)
```

## 📁 Structure du Projet

```
transformer/
├── include/
│   └── transformer.h              # Structures, prototypes, macros
├── src/
│   ├── matmul.c                   # Multiplication matricielle
│   ├── layernorm.c                # Normalisation de couche
│   ├── softmax.c                  # Softmax avec stabilité numérique
│   ├── gelu.c                     # Activation GELU
│   ├── attention.c                # Attention multi-têtes bidirectionnelle
│   └── transformer_block.c        # Assemblage du bloc complet
├── cuda/                          # (À implémenter) Kernels CUDA
│   ├── matmul_kernel.cu           # Wrapper cuBLAS
│   ├── layernorm_kernel.cu        # Kernel LayerNorm
│   ├── softmax_kernel.cu          # Kernel Softmax
│   └── gelu_kernel.cu             # Kernel GELU
├── main.c                         # Driver principal avec timing
├── Makefile                       # Système de build multi-cible
└── README.md                      # Ce fichier
```

## 🚀 Compilation et Exécution

### Pré-requis

- **CPU** : GCC avec support C99
- **OpenMP** : GCC avec `-fopenmp`
- **CUDA** (optionnel) : CUDA Toolkit 11.0+, cuBLAS, cuDNN

### Compilation

```bash
# CPU séquentiel (baseline)
make cpu

# CPU avec OpenMP
make cpu_omp

# GPU avec CUDA (nécessite implémentation des kernels)
make cuda

# Build avec profiling (gprof)
make profile

# Debug avec sanitizers
make debug

# Tout nettoyer
make clean
```

### Exécution

```bash
# Syntaxe générale
./transformer_cpu [B] [T] [C] [NH] [iterations]

# Exemples

# Configuration de développement (rapide)
./transformer_cpu 4 64 256 4 5

# Configuration de benchmark (standard)
./transformer_cpu 8 128 768 12 10

# Configuration stress test
./transformer_cpu 16 256 768 12 5
```

**Paramètres** :
- `B` : Batch size (nombre de séquences en parallèle)
- `T` : Sequence length (nombre de tokens par séquence)
- `C` : Embedding dimension (dimension du modèle)
- `NH` : Number of heads (têtes d'attention, doit diviser C)
- `iterations` : Nombre d'itérations pour moyenner les temps

### Contrôle OpenMP

```bash
# Définir le nombre de threads
export OMP_NUM_THREADS=8
./transformer_cpu_omp 8 128 768 12 10

# Différentes configurations
OMP_NUM_THREADS=1 ./transformer_cpu_omp 8 128 768 12 5
OMP_NUM_THREADS=4 ./transformer_cpu_omp 8 128 768 12 5
OMP_NUM_THREADS=16 ./transformer_cpu_omp 8 128 768 12 5
```

## 📊 Profiling et Analyse

### Profiling CPU avec gprof

```bash
# 1. Compiler avec profiling
make profile

# 2. Exécuter
./transformer_cpu_profile 4 64 256 4 5

# 3. Analyser avec gprof
gprof ./transformer_cpu_profile gmon.out > profile.txt
less profile.txt
```

Cherchez dans le rapport :
- **Flat profile** : temps passé dans chaque fonction
- **Call graph** : qui appelle quoi et combien de fois
- Identifier les fonctions prenant >5% du temps total

### Profiling GPU avec Nsight

```bash
# Nsight Systems (timeline général)
nsys profile -o transformer_profile ./transformer_cuda

# Nsight Compute (détail des kernels)
ncu --set full -o transformer_kernel ./transformer_cuda

# Visualiser avec GUI
nsys-ui transformer_profile.nsys-rep
ncu-ui transformer_kernel.ncu-rep
```

### Métriques Clés

Le programme affiche automatiquement :
- **Temps total et moyen** par itération
- **GFLOPS** : débit de calcul (GigaFLOPs/seconde)
- **Tokens/second** : débit en nombre de tokens traités
- **Utilisation mémoire** : empreinte RAM/VRAM

## 🧪 Validation de la Correctness

Le code inclut une fonction `validate_tensors()` pour comparer les résultats :

```c
float max_diff;
int valid = validate_tensors(cpu_output, gpu_output, N, 1e-4, &max_diff);
printf("Validation: %s (max diff: %.6e)\n", 
       valid ? "PASSED" : "FAILED", max_diff);
```

**Tolérance recommandée** :
- `1e-4` pour `float32` (CPU vs GPU)
- `1e-2` pour mixed precision
- Vérifier les valeurs sample affichées en fin d'exécution

## 📚 Ressources

### Références Techniques

- **llm.c** (Andrej Karpathy) : Implémentation C de référence
  - [github.com/karpathy/llm.c](https://github.com/karpathy/llm.c)
- **Attention Is All You Need** : Papier original Transformer
  - [arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
- **CUDA C Programming Guide** : Documentation officielle NVIDIA
- **OpenMP Specification** : Standard de parallélisation CPU

### Outils de Profiling

- **gprof** : Profiler CPU classique (inclus avec GCC)
- **Nsight Systems** : Timeline GPU/CPU (NVIDIA)
- **Nsight Compute** : Analyse détaillée des kernels (NVIDIA)
- **perf** : Profiler Linux avec compteurs matériels
- **Valgrind/Cachegrind** : Analyse mémoire et cache

## 📝 Notes Techniques

### Choix d'Implémentation

- **Attention bidirectionnelle** : Plus simple que causale (pas de masque)
- **Pre-LayerNorm** : Architecture moderne (GPT-2+), plus stable
- **GELU approximation** : Utilise `tanh`, plus rapide que `erf`
- **Layout row-major** : Standard C, contiguïté mémoire optimale

### Limitations Connues

- Pas de backward pass (training) → focus sur l'inférence
- Un seul bloc Transformer (pas un modèle complet)
- Pas d'embeddings ou de couche de sortie
- FP32 uniquement (pas de FP16/quantization)

## 👥 Crédits

- **Base de code** : Générée avec Claude Opus 4.5 (Anthropic)
- **Inspiration** : llm.c par Andrej Karpathy
- **Architecture** : Transformer (Vaswani et al., 2017)

## 📄 Licence

Ce projet est destiné à un usage éducatif uniquement.

---

**Date de création** : Janvier 2026