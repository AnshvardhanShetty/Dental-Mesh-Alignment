# Dental Mesh Alignment Pipeline

## Overview
This repository contains a **Python-based pipeline for automated preprocessing and alignment of 3D dental meshes**.  
The project focuses on transforming raw intraoral or CT-derived meshes into consistently oriented, trimmed, and analysis-ready models for prosthetic and surgical applications.

The workflow applies **principal component analysis (PCA)** for eigenvector-based alignment and uses **plane fitting on face normals** to algorithmically remove irrelevant geometry.  
This automation replaces manual trimming and alignment steps, improving reproducibility and reducing processing time.

---

## Key Features
- **PCA-Based Orientation:** Aligns each mesh consistently using eigenvector decomposition of vertex coordinates.  
- **Plane Fitting & Trimming:** Fits a plane to local face normals to identify and remove unwanted regions.  
- **Hole Detection & Repair:** Closes small boundary gaps using mesh reconstruction algorithms.  
- **Cluster Filtering:** Retains the primary connected region (dental arch) while removing stray fragments.  
- **Transformation Matrices:** Exports translation and rotation matrices for reproducible alignment.

---

## Technologies Used
- **Languages:** Python  
- **Libraries:** Open3D, Trimesh, NumPy, SciPy, PyMeshFix  
- **Applications:** MeshLab, CloudCompare  
- **Tools:** VS Code, GitHub


## Results
The pipeline successfully automates dental mesh alignment and preprocessing, achieving consistent model orientation and eliminating manual cleaning steps.  
It provides a reproducible foundation for downstream applications such as digital prosthetics, bite alignment, and surgical planning.

---

## Acknowledgment
This repository contains work independently developed based on methods I designed during my internship at **Enhatch**, an AI-driven medtech company focused on surgical planning automation.  
All code and data here were created independently using open or synthetic sources, without proprietary content.
