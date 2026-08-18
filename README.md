# Pocket-Conditioned Diffusion for Ligand Generation

A research proof-of-concept framework for **protein pocket-conditioned molecular generation** using 3D binding-site representations, BRICS molecular fragments, semiempirical GFN2-xTB electronic descriptors, and latent diffusion.

The workflow learns relationships between the **three-dimensional chemical environment of a protein binding pocket** and the **fragment composition of experimentally observed ligands**. After training, the model can use a target binding pocket as a condition to generate new combinations of molecular fragments, assemble them into candidate ligands, construct 3D conformations, and place the generated molecules inside the binding site for visualization and subsequent computational refinement.

---

## Overview

Structure-based de novo molecular generation aims to design molecules that are compatible with a specific protein binding environment rather than generating molecules independently of the target.

This project explores a fragment-based approach in which:

1. a protein binding pocket is represented as a multichannel 3D voxel grid;
2. the experimentally reported ligand is decomposed into BRICS fragments;
3. GFN2-xTB calculations provide electronic information for the ligand and its fragments;
4. a 3D convolutional neural network encodes the binding pocket;
5. a Transformer-based latent diffusion model learns to reconstruct ligand-fragment representations while being conditioned on the protein pocket;
6. reverse diffusion generates new fragment combinations for a target pocket;
7. predicted BRICS fragments are chemically assembled into complete molecules;
8. RDKit generates 3D conformers;
9. generated ligands are geometrically positioned inside the binding site;
10. generated structures are exported for further docking, minimization, molecular dynamics, or other downstream analyses.

The central idea can be summarized as:

```text
Protein binding pocket
        ↓
3D chemical representation
        ↓
Pocket encoder
        ↓
Pocket-conditioned diffusion
        ↓
Predicted molecular fragments
        ↓
BRICS assembly
        ↓
Generated ligand
        ↓
3D conformer and pocket placement
```

---

# Scientific Motivation

Many generative molecular models learn the general statistical distribution of drug-like molecules but do not explicitly account for the structural environment of a particular protein target.

In structure-based drug design, however, ligand properties should ideally complement features of the binding site, including:

* shape and spatial confinement;
* elemental composition;
* hydrogen-bond donor and acceptor regions;
* local charge environment;
* direct protein–ligand contact regions;
* hydrophobic and polar environments;
* metal-containing environments where present.

This project therefore treats the **protein pocket as the conditioning information** for molecular generation.

Instead of generating an entire molecule atom-by-atom, the current implementation works at the **BRICS fragment level**. This reduces the complexity of the generative task and introduces a degree of chemical prior knowledge because generated fragments are subsequently connected using BRICS-compatible transformations.

---

# Methodology

## 1. Input Protein–Ligand Complexes

The training dataset consists of protein–ligand complexes in PDB format.

The current notebook assumes:

* protein atoms are represented by `ATOM` records;
* the ligand is represented by `HETATM` records;
* the ligand is located in chain `L`.

Therefore, input structures should follow this convention or the relevant parsing parameters should be modified.

The notebook can randomly select a subset of available PDB structures for model development and training.

---

# 2. Binding-Pocket Extraction

The experimentally reported ligand is used to identify the local protein environment corresponding to the binding pocket.

For each protein atom, the minimum distance to the ligand is calculated.

Protein atoms within the specified pocket cutoff are retained.

The current training configuration uses:

```text
Pocket cutoff:          5.0 Å
Direct-contact cutoff:  4.0 Å
```

The ligand is therefore used only to identify the binding region during pocket extraction.

For every complex the workflow calculates:

* pocket atoms;
* pocket center;
* native ligand centroid;
* ligand-centroid offset relative to the pocket center.

The centroid offset is later used as an auxiliary learning target.

---

# 3. 3D Pocket Representation

The extracted binding pocket is transformed into a multichannel three-dimensional voxel grid.

Current grid configuration:

```text
Grid dimensions: 60 × 60 × 60
Voxel spacing:    0.5 Å
Channels:         12
```

The resulting input tensor has the form:

```text
12 × 60 × 60 × 60
```

The 12 channels represent:

1. Carbon
2. Nitrogen
3. Oxygen
4. Sulfur
5. Phosphorus
6. Halogens
7. Metals
8. Other elements
9. Hydrogen-bond donors
10. Hydrogen-bond acceptors
11. Direct-contact atoms
12. Approximate residue charge

Atomic information is deposited into the grid and smoothed using Gaussian filtering.

Each channel is subsequently normalized.

The result can be interpreted as a **3D chemical image of the binding site**.

---

# 4. Semiempirical Electronic-Structure Calculation

Electronic information for the experimental ligand is calculated using:

**GFN2-xTB**

through the `tblite` Python interface.

The calculation provides the density and overlap matrices required for a symmetric Löwdin population analysis.

The workflow derives atom-centered:

* symmetric Löwdin populations;
* Löwdin-derived atomic charges;
* valence-electron-normalized population information.

Because GFN2-xTB describes the xTB valence-electron space, atomic populations are referenced to the corresponding number of valence electrons rather than to the complete atomic number.

An optional Gasteiger-based fallback is available when an xTB calculation fails.

For strict production datasets, this fallback can be disabled.

---

# 5. BRICS Fragmentation

Each experimental ligand is decomposed using RDKit's **BRICS fragmentation algorithm**.

Instead of training the generative model directly on the complete ligand, the molecule is represented as a collection of chemically meaningful fragments.

For every fragment the pipeline records:

* BRICS SMILES;
* cleaned fragment SMILES;
* SELFIES representation;
* BRICS dummy/attachment labels;
* atom correspondence to the parent ligand;
* electronic descriptors.

The BRICS representation is important because attachment information can later be used to reconstruct chemically connected candidate molecules.

SELFIES representations are retained as robust molecular representations and metadata for the extracted fragments.

The present diffusion model, however, predicts **fragment vocabulary identities rather than directly generating SELFIES strings**.

---

# 6. Electronic Fragment Features

Five electronic/structural descriptors are constructed for each BRICS fragment.

The current representation contains:

1. mean normalized Löwdin population;
2. standard deviation of normalized Löwdin populations;
3. sum of Löwdin-derived charges;
4. mean Löwdin-derived charge;
5. relative fragment atom count.

Electronic features are standardized using statistics calculated from the training set.

These descriptors provide the neural network with additional information beyond fragment identity alone.

---

# 7. Fragment Vocabulary

All unique BRICS fragment representations observed in the prepared training dataset are collected into a vocabulary.

Two additional tokens are included:

```text
<PAD>
<UNK>
```

Each BRICS fragment therefore receives an integer token ID.

For example:

```text
Fragment A → token 15
Fragment B → token 37
Fragment C → token 82
```

The number of fragment positions is determined from the training dataset and is limited by a configurable maximum fragment cap.

The current cap is:

```text
MAX_FRAGMENTS_CAP = 20
```

---

# Neural-Network Architecture

The model contains two principal components:

1. **3D pocket encoder**
2. **Pocket-conditioned latent diffusion network**

---

## 8. 3D Pocket Encoder

The protein binding-site grid is processed using a 3D convolutional neural network.

Conceptually:

```text
12-channel pocket grid
        ↓
Conv3D
        ↓
8 channels
        ↓
Pooling
        ↓
Conv3D
        ↓
16 channels
        ↓
Pooling
        ↓
Conv3D
        ↓
32 channels
        ↓
Pooling
        ↓
Conv3D
        ↓
48 channels
        ↓
Global pooling
        ↓
64-dimensional pocket embedding
```

The CNN progressively compresses the spatial and chemical information contained in the voxelized binding pocket.

The final output is a:

```text
64-dimensional pocket representation
```

This embedding acts as the structural condition for ligand generation.

---

# 9. Ligand Fragment Latent Representation

Each fragment position receives three forms of information.

### Fragment identity

A learned embedding converts the fragment token into a 64-dimensional vector.

### Electronic properties

The five fragment electronic descriptors are passed through a small neural network and projected into the same 64-dimensional latent space.

### Positional information

A learned positional embedding allows the Transformer to distinguish different fragment positions.

The clean latent representation is approximately:

```text
fragment identity embedding
            +
electronic-property embedding
            +
position embedding
            ↓
64-dimensional fragment latent
```

---

# 10. Latent Diffusion

The diffusion process operates on these continuous fragment latent representations.

During training, Gaussian noise is progressively added to the clean ligand-fragment latent representation.

For a clean latent representation (x_0):

```text
Clean ligand latent
        ↓
Add Gaussian noise
        ↓
Noisy latent x_t
```

A diffusion timestep `t` is randomly selected during training.

The model receives:

```text
Noisy ligand-fragment latent
              +
Diffusion timestep
              +
Protein-pocket embedding
```

and learns to predict the Gaussian noise that was introduced.

The current diffusion configuration uses:

```text
Diffusion steps: 100
Latent dimension: 64
Beta start:       1 × 10⁻⁴
Beta end:         0.02
```

---

# 11. Transformer Denoising Network

The denoising component is implemented using a Transformer encoder.

Current configuration:

```text
Transformer layers: 3
Attention heads:    4
Latent dimension:   64
Feed-forward size:  256
Dropout:            0.10
Activation:         GELU
```

The Transformer allows fragment positions to interact with one another.

This is important because ligand fragments are not independent. The identity of one molecular fragment influences which other fragments can form a meaningful ligand.

The protein-pocket embedding is projected into the latent space and added to every fragment position.

The diffusion timestep is also embedded and added to the representation.

Conceptually:

```text
Noisy fragment representations
            +
Pocket condition
            +
Time embedding
            ↓
Transformer
            ↓
Predicted Gaussian noise
```

The predicted noise is used to estimate the corresponding clean latent representation.

---

# 12. Auxiliary Prediction Heads

The reconstructed clean latent representation is decoded using additional neural-network heads.

### Fragment identity head

Predicts the BRICS fragment token at every fragment position.

### Electronic-property head

Predicts the five electronic descriptors associated with each fragment.

Two additional heads operate directly on the pocket embedding.

### Fragment-count head

Predicts how many molecular fragments should be generated for the pocket.

### Ligand-centroid head

Predicts the approximate location of the ligand center relative to the protein-pocket center.

The centroid prediction is not a docking calculation. It only provides a coarse spatial guide for subsequent ligand placement.

---

# 13. Training Objective

The model is trained using a combination of five losses:

```text
Total loss =
    Noise prediction loss
  + 0.50 × Fragment identity loss
  + 0.20 × Electronic feature loss
  + 0.10 × Ligand centroid loss
  + 0.20 × Fragment count loss
```

The individual objectives are:

### Diffusion noise loss

Mean-squared error between true Gaussian noise and predicted Gaussian noise.

### Fragment token loss

Cross-entropy between the true and predicted BRICS fragment identities.

### Electronic loss

Mean-squared error between experimental-derived and predicted fragment electronic features.

### Centroid loss

Mean-squared error between the true and predicted ligand centroid offsets.

### Fragment-count loss

Cross-entropy between the true and predicted number of ligand fragments.

The diffusion/noise objective remains the principal generative learning signal.

---

# 14. Training Procedure

The prepared complexes are randomly divided into:

```text
80% training
20% validation
```

The current notebook uses:

```text
Optimizer:      AdamW
Learning rate:  2 × 10⁻⁴
Weight decay:   1 × 10⁻⁴
Batch size:     2
Gradient clip:  1.0
```

The later training cell currently sets:

```text
EPOCHS = 300
```

and therefore overrides the earlier configuration value of 80 epochs.

The best-performing model is saved according to validation performance.

The checkpoint contains not only the neural-network weights but also information required to reproduce inference, including:

* fragment vocabulary;
* fragment metadata;
* electronic-feature normalization statistics;
* maximum number of fragments;
* grid configuration;
* pocket channels;
* diffusion configuration.

---

# 15. Noise-Prediction Diagnostics

The notebook includes diagnostic plots comparing:

```text
True Gaussian noise
vs.
Predicted Gaussian noise
```

for both training and validation samples.

Noise prediction can be inspected using:

* direct noise traces;
* true-versus-predicted scatter plots;
* mean-squared error;
* correlation between true and predicted noise.

These plots provide a basic diagnostic of whether the denoising network is learning the diffusion objective.

---

# Ligand Generation

## 16. Target Complex

After training, a new protein–ligand PDB complex is supplied.

Example configuration:

```python
TARGET_PDB_PATH = "/path/to/target.pdb"
TARGET_LIGAND_CHAIN = "L"
NUMBER_OF_LIGANDS = 5
```

The experimental ligand remains in the structure.

Its coordinates are used to identify the target binding pocket.

Its molecular graph is not used as the direct generative input to the diffusion model.

---

# 17. Reverse Diffusion

Generation begins with random Gaussian latent variables rather than an existing ligand representation.

```text
Random Gaussian noise
        ↓
Pocket-conditioned denoising
        ↓
Repeated reverse diffusion
        ↓
Structured fragment latent
        ↓
Fragment probabilities
```

The process is repeated through the diffusion schedule until a predicted clean fragment representation is obtained.

Different random seeds can therefore produce different candidate ligands for the same binding pocket.

Several sampling parameters can be adjusted to control diversity:

```text
DIFFUSION_TEMPERATURE
TOKEN_SAMPLING_TEMPERATURE
COUNT_SAMPLING_TEMPERATURE
```

---

# 18. Fragment Decoding

After reverse diffusion, each generated latent position is decoded into:

* BRICS fragment identity;
* predicted electronic properties.

The pocket-conditioned fragment-count head determines how many fragment positions should be used.

The resulting fragment set becomes the input for molecular assembly.

---

# 19. BRICS Molecular Assembly

Predicted fragments are connected using RDKit BRICS assembly.

Conceptually:

```text
Predicted fragment A
        +
Predicted fragment B
        +
Predicted fragment C
        ↓
BRICS-compatible assembly
        ↓
Complete candidate molecule
```

Multiple assembly candidates may be produced.

The notebook can retain a pool of candidate assemblies and select among them.

Generated molecules are sanitized and checked using RDKit before continuing.

Duplicate canonical SMILES can optionally be rejected to increase structural diversity.

---

# 20. 3D Conformer Generation

For each accepted molecular graph, RDKit generates multiple three-dimensional conformations.

Current generation settings include:

```text
Conformers per molecule: 12
Rotations per conformer: 30
```

The generated ligand is translated toward the centroid predicted by the neural network.

Different rigid-body orientations are then evaluated.

The workflow attempts to select a placement that reduces severe steric clashes with the surrounding protein atoms.

---

# 21. Important Interpretation of the Generated Pose

The resulting ligand placement is **not molecular docking**.

It should be considered a:

> centroid-guided geometric pose proposal.

The current placement procedure does not explicitly calculate:

* binding free energy;
* rigorous protein–ligand interaction energies;
* full electrostatics;
* solvent effects;
* protein flexibility;
* ligand binding affinity.

For physically meaningful pose interpretation, generated molecules should subsequently undergo one or more of:

```text
Molecular docking
        ↓
Local energy minimization
        ↓
Molecular dynamics
        ↓
Optional free-energy or higher-level validation
```

---

# Outputs

For each target protein, the workflow can generate several output files.

## Individual ligand structures

```text
<target>_generated_01.pdb
<target>_generated_01.sdf
<target>_generated_02.pdb
<target>_generated_02.sdf
...
```

## Original complex

```text
<target>_original_complex.pdb
```

## Native + individual generated ligand

```text
<target>_native_plus_generated_01.pdb
<target>_native_plus_generated_02.pdb
...
```

## All generated molecules

```text
<target>_generated_all.sdf
```

## Native ligand + all generated ligands

```text
<target>_native_plus_all_generated.pdb
```

## Generation report

```text
<target>_generation_report.json
```

The JSON report contains information including:

* generated canonical SMILES;
* predicted BRICS fragments;
* SELFIES representations of generated fragments;
* predicted electronic descriptors;
* predicted ligand-centroid offset;
* placement score;
* random generation seed;
* assembly information;
* output file paths;
* optional Morgan fingerprint similarity to the native ligand.

---

# Visualization

Interactive molecular visualization is performed using **py3Dmol / 3Dmol.js**.

The notebook displays:

* protein structure;
* native experimental ligand;
* generated candidate ligands.

Typical visualization:

```text
Grey        → protein
Green       → native ligand
Other colors → generated ligands
```

This enables rapid visual inspection of generated molecules relative to the experimental binding pocket.

---

# Requirements

The notebook is primarily designed for **Google Colab**.

A GPU is recommended for model training but the code automatically uses CPU when CUDA is unavailable.

## Main software dependencies

### Machine learning

* Python
* PyTorch
* NumPy
* SciPy
* scikit-learn

### Cheminformatics

* RDKit
* SELFIES

### Electronic structure

* `tblite`
* GFN2-xTB through the tblite interface

### Visualization and utilities

* Matplotlib
* py3Dmol
* tqdm

### Colab-specific

* CondaColab
* Google Drive integration

---

# Colab Installation

The notebook uses CondaColab because the official tblite Python interface is distributed through conda-forge.

The first installation stage is:

```python
!pip -q install condacolab

import condacolab
condacolab.install()
```

This restarts the Colab runtime.

After the restart, run the second setup section:

```bash
mamba install -y -c conda-forge \
    tblite-python \
    scipy \
    scikit-learn \
    tqdm
```

Additional Python packages are installed using pip:

```bash
pip install rdkit tblite==0.7.0 py3Dmol selfies
```

PyTorch, NumPy, and Matplotlib are normally already available in Google Colab.

---

# Input Dataset Requirements

Training PDB structures should contain:

```text
ATOM    → protein atoms
HETATM  → ligand atoms
Chain L → ligand chain
```

A typical folder may look like:

```text
pdb_files/
├── complex_001.pdb
├── complex_002.pdb
├── complex_003.pdb
├── complex_004.pdb
└── ...
```

The notebook currently expects the directory to be specified manually:

```python
pdb_folder = "/content/drive/MyDrive/pdb_files"
```

The output directory can similarly be configured:

```python
OUTPUT_DIR = Path(
    "/content/drive/MyDrive/pocket_selfies_diffusion_output"
)
```

---

# Usage

## Step 1 — Open the notebook in Google Colab

Upload the notebook to Colab or open it directly from GitHub.

Using a GPU runtime is recommended:

```text
Runtime
→ Change runtime type
→ GPU
```

---

## Step 2 — Install dependencies

Run the CondaColab installation cell.

The runtime will restart automatically.

After the restart, run the dependency-installation cells.

The notebook includes a small GFN2-xTB water calculation that verifies that the required tblite matrices and API are working correctly.

---

## Step 3 — Mount Google Drive

```python
from google.colab import drive
drive.mount("/content/drive")
```

---

## Step 4 — Set the training PDB directory

Modify:

```python
pdb_folder = "/content/drive/MyDrive/pdb_files"
```

and specify the desired output directory.

---

## Step 5 — Prepare the training dataset

Run the preprocessing sections.

For every usable PDB, the notebook performs:

```text
Read PDB
   ↓
Identify native ligand
   ↓
Extract pocket
   ↓
Generate 3D pocket grid
   ↓
Reconstruct ligand connectivity
   ↓
Run GFN2-xTB
   ↓
Calculate Löwdin information
   ↓
BRICS fragmentation
   ↓
Create electronic fragment descriptors
   ↓
Store prepared training sample
```

Prepared samples can be cached to avoid repeating expensive electronic calculations.

The current cache file is:

```text
prepared_complexes_GFN2xTB.pt
```

Failures are recorded in:

```text
preprocessing_failures_GFN2xTB.json
```

---

## Step 6 — Train the diffusion model

Run the vocabulary, dataset, network, and training sections.

The best model is saved as:

```text
scaffold_diffusion_model_GFN2xTB.pt
```

Monitor:

* training loss;
* validation loss;
* noise-prediction loss;
* fragment-token loss;
* true/predicted noise plots.

---

## Step 7 — Select a target protein

After training, edit:

```python
TARGET_PDB_PATH = "/path/to/target_complex.pdb"
TARGET_LIGAND_CHAIN = "L"
```

Specify the number of molecules to generate:

```python
NUMBER_OF_LIGANDS = 5
```

---

## Step 8 — Generate molecules

Run the inference sections.

The model will:

```text
Target pocket
     ↓
3D CNN
     ↓
Pocket condition
     ↓
Reverse diffusion
     ↓
Fragment identities
     ↓
BRICS assembly
     ↓
Unique candidate molecule
     ↓
3D conformer generation
     ↓
Pocket placement
     ↓
Save structures
```

---

## Step 9 — Inspect generated structures

Generated candidates can be inspected directly with the interactive py3Dmol viewer.

The native ligand remains visible so that generated molecules can be compared with the experimentally reported binder.

---

## Step 10 — Perform downstream validation

Generated ligands should not be interpreted as validated binders directly from the generative model.

Recommended downstream workflow:

```text
Generated ligands
      ↓
Physicochemical filtering
      ↓
Docking
      ↓
Pose inspection
      ↓
Energy minimization
      ↓
Molecular dynamics
      ↓
Optional binding-energy analysis
      ↓
Experimental prioritization
```

---

# Standalone Inference

The notebook also contains a standalone inference implementation for using an already trained checkpoint.

The user primarily needs to specify:

```python
MODEL_PATH
TARGET_PDB_PATH
OUTPUT_ROOT
NATIVE_LIGAND_CHAIN
NUMBER_OF_LIGANDS
```

The standalone workflow:

1. loads the PyTorch checkpoint;
2. reads the target complex;
3. extracts the native-ligand-defined pocket;
4. creates the pocket grid;
5. generates fragment representations by reverse diffusion;
6. assembles BRICS fragments;
7. generates 3D conformers;
8. places candidate molecules inside the pocket;
9. exports PDB, SDF, and JSON files;
10. produces an interactive 3Dmol.js visualization.

---

# Current Scope and Limitations

This repository should currently be considered a **research prototype / proof of concept**, not a validated drug-design platform.

## Dataset size

Small datasets may demonstrate that the implementation works or that the model can memorize training patterns, but they are not sufficient to demonstrate generalizable molecular generation.

A realistic generative model would require **thousands or potentially substantially more curated protein–ligand complexes**.

---

## Ligand-defined pockets

The current workflow uses the experimentally reported ligand to identify the binding pocket.

Therefore, the present inference mode is not truly ligand-free blind pocket discovery.

For ligand-free applications, pocket definition could instead use:

* known active-site residues;
* manually supplied pocket coordinates;
* experimentally characterized binding sites;
* independent pocket-detection algorithms.

---

## Ligand connectivity

PDB files often lack complete ligand bond-order information.

Reliable production datasets should ideally use ligand structures from sources preserving chemical connectivity and bond orders, such as:

* SDF;
* MOL2;
* mmCIF;
* PDB Chemical Component Dictionary;
* validated reference SMILES.

---

## Fragment vocabulary

The current generative model can directly predict only fragment patterns represented by its learned vocabulary.

Consequently, the chemical space accessible to the model is strongly influenced by the diversity and quality of the training dataset.

---

## Approximate pocket chemistry

Some protein-pocket channels, particularly donor/acceptor and residue-charge channels, are heuristic representations rather than rigorous quantum-mechanical descriptions of the binding environment.

---

## Static protein structures

The model currently operates on individual static protein structures.

Protein flexibility, induced fit, conformational ensembles, and binding-site dynamics are not explicitly modeled.

---

## Pose generation is not docking

The final 3D placement relies on:

* predicted ligand centroid;
* conformer generation;
* rigid-body rotations;
* geometric clash evaluation.

It does not constitute a physically rigorous protein–ligand docking algorithm.

---

## No direct affinity prediction

The current network does not directly predict:

* binding affinity;
* docking score;
* binding free energy;
* kinetic constants;
* experimental activity.

Generated molecules therefore require independent validation.

---

# Potential Future Development

The framework can be expanded in several directions.

### Larger curated datasets

Train on thousands of high-quality protein–ligand complexes with reliable ligand bond orders.

### Ligand-independent pocket detection

Integrate methods such as geometric or ML-based binding-site detection for apo structures.

### Improved pocket representation

Introduce:

* electrostatic potentials;
* solvent accessibility;
* hydrophobicity fields;
* residue embeddings;
* pharmacophoric fields;
* surface geometry;
* explicit metal coordination features.

### Equivariant architectures

Replace or complement voxel CNNs with SE(3)-equivariant neural networks capable of directly operating on atomic coordinates.

### Graph-based ligand generation

Integrate graph neural networks for direct molecular graph generation or refinement.

### Improved fragment modeling

Allow generation beyond a fixed training-set fragment vocabulary.

### Protein flexibility

Condition generation on multiple protein conformations or molecular-dynamics ensembles.

### Learned pose generation

Use equivariant coordinate-generation or diffusion models to jointly generate molecular identity and 3D pose.

### Docking integration

Automatically dock generated structures following molecular generation.

### Molecular-dynamics refinement

Refine top-ranked generated complexes using molecular dynamics.

### Molecular-property filtering

Incorporate:

* molecular weight;
* logP;
* QED;
* synthetic accessibility;
* Lipinski-like properties;
* toxicity predictions;
* ADMET models.

### Experimental validation

Ultimately, generated compounds require synthesis and biochemical or cellular validation before biological activity can be established.

---

# Conceptual Summary

The complete framework can be summarized as:

```text
              TRAINING

Protein–ligand complexes
          │
     ┌────┴────┐
     │         │
  Protein    Ligand
     │         │
     │       GFN2-xTB
     │         │
     │      Electronic
     │      descriptors
     │         │
     │       BRICS
     │     fragmentation
     │         │
3D pocket   Fragment
   grid     vocabulary
     │         │
     └────┬────┘
          │
          ▼
 Pocket-conditioned
 latent diffusion model
          │
          ▼
   Trained checkpoint
```

```text
              GENERATION

Target protein–ligand complex
             │
             ▼
      Binding-pocket grid
             │
             ▼
        3D CNN encoder
             │
             ▼
       Pocket condition
             │
             ▼
        Random noise
             │
             ▼
     Reverse diffusion
             │
             ▼
    Predicted fragments
             │
             ▼
       BRICS assembly
             │
             ▼
      Candidate ligand
             │
             ▼
     RDKit 3D conformers
             │
             ▼
 Centroid-guided placement
             │
             ▼
      Generated complex
             │
             ▼
 Docking / MD / validation
```

---

# Intended Use

This repository is intended for:

* methodological development;
* educational demonstration of conditional diffusion;
* exploratory structure-based molecular generation;
* testing fragment-based generative strategies;
* integration of electronic descriptors into molecular-generation workflows;
* development of future protein-conditioned generative models.

It is **not intended to provide clinically validated compounds or experimentally confirmed protein binders**.

---

# Repository Structure

A suggested GitHub organization is:

```text
Pocket-Conditioned-Diffusion/
│
├── Pocket_conditioned_diffusion.ipynb
│
├── README.md
│
├── requirements.txt
│
├── examples/
│   └── README.md
│
├── scripts/
│   └── generate_and_visualize_from_trained_model.py
│
├── docs/
│   └── methodology.md
│
├── .gitignore
└── LICENSE
```

Large datasets, trained checkpoints, generated structures, and Google Drive output directories should normally not be committed directly to the repository.

---

# Short Repository Description

**Pocket-conditioned latent diffusion framework for de novo ligand generation using 3D protein binding-site representations, GFN2-xTB electronic descriptors, BRICS molecular fragments, and Transformer-based denoising.**

---

# Status

**Research proof of concept — active development**

The current implementation demonstrates the complete workflow from protein–ligand structural preprocessing to pocket-conditioned fragment generation and 3D candidate visualization. Larger datasets, rigorous benchmarking, and physics-based validation are required before conclusions about generalization or prospective ligand-design performance can be made.
