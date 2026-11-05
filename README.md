<p align="center">
  <a href="https://odorspaces.github.io/">
    <img src="https://odorspaces.github.io/assets/favicon.svg" width="64" height="64" alt="OdorSpaces logo">
  </a>
</p>

<h1 align="center">OdorSpaces</h1>

<p align="center">
  <strong>Visual-Olfactory Embodied Navigation in 3D Environments</strong>
  <br>
  <strong>CoRL 2026</strong>
</p>

<p align="center">
  <a href="https://changyeon2.github.io/">Changyeon Lee</a> ·
  <a href="https://colinyu1.github.io/">Kelin Yu</a> ·
  Zheng Wei · Shuna Ni ·
  <a href="https://ruohangao.github.io/">Ruohan Gao</a>
  <br>
  University of Maryland, College Park
</p>

<p align="center">
  <a href="https://odorspaces.github.io/">
    <img src="https://img.shields.io/badge/Project-Page-17243c?style=flat-square" alt="Project page">
  </a>
  <a href="https://arxiv.org/abs/2611.05738">
    <img src="https://img.shields.io/badge/arXiv-2611.05738-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="Paper on arXiv">
  </a>
  <img src="https://img.shields.io/badge/Code_%26_Dataset-Coming_Soon-dba16f?style=flat-square" alt="Code and dataset coming soon">
</p>

<p align="center"><em>See the scene. Smell the source.</em></p>

<p align="center">
  <a href="https://odorspaces.github.io/#project-video">
    <img src="https://odorspaces.github.io/assets/videos/project-demo-poster.jpg" width="880" alt="OdorSpaces demo: a robot navigating a 3D indoor environment with a simulated gas-density field">
  </a>
  <br>
  <a href="https://odorspaces.github.io/#project-video">Watch the demo</a>
</p>

**Code and dataset coming soon!** We are preparing the release. Updates and download links will be posted here.

## Overview

Most machine olfaction research focuses on the **semantic identity of odors**, recognizing what a smell is. Yet odor is also **spatial and temporal**, providing cues that agents can use to navigate toward a source before it becomes visible. Studying this capability requires controllable and reproducible environments, but odor transport depends on airflow, temperature, geometry, and ventilation, making real-world experiments difficult to control, reproduce, and compare.

To address this challenge, we introduce **OdorSpaces**, a physics-based simulation platform and benchmark for **visual-olfactory embodied navigation**. We use **Fire Dynamics Simulator (FDS)**, a computational fluid dynamics solver developed by **NIST**, to simulate time-varying 3D gas-density fields and spatially align them with **17 Replica and 25 Matterport3D environments in Habitat-Sim**. This enables controlled, reproducible navigation experiments in realistic 3D scenes.

The benchmark covers two safety scenarios: **invisible gas leaks** and **early-stage fires**. We simulate propane gas leaks to model liquefied petroleum gas (LPG) leakage, and methanol pool fires, a canonical setting in fire modeling and FDS validation studies. These scenarios capture distinct odor transport patterns: propane settles near the floor, while combustion-generated carbon dioxide rises through heat-driven buoyancy.

Our navigation policy combines **depth observations, olfactory measurements, and pose history with recurrent memory** to locate odor sources. Explore the [project page](https://odorspaces.github.io/) for interactive simulations, agent comparisons, and results.

## Citation

If you find this work useful in your research, please cite:

```bibtex
@misc{lee2026odorspacesvisualolfactoryembodiednavigation,
  title={OdorSpaces: Visual-Olfactory Embodied Navigation in 3D Environments},
  author={Changyeon Lee and Kelin Yu and Zheng Wei and Shuna Ni and Ruohan Gao},
  year={2026},
  eprint={2611.05738},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2611.05738},
}
```
