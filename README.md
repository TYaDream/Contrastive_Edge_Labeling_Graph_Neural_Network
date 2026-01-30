# CEGNN: Contrastive Edge Labeling Graph Neural Network for Sensor Drift Adaptation in Electronic Noses
https://img.shields.io/badge/python-3.8+-blue.svg
https://img.shields.io/badge/PyTorch-1.9+-red.svg
https://img.shields.io/badge/license-MIT-green.svg

PyTorch implementation of CEGNN: Contrastive Edge Labeling Graph Neural Network for Sensor Drift Adaptation in Electronic Noses.

📖 Paper Information

Title: CEGNN: Contrastive Edge Labeling Graph Neural Network for Sensor Drift Adaptation in Electronic Noses
Authors: Yao Tian, Yu Sun, Sihan Zhang
Journal: Sensors and Actuators B: Chemical
Status: Published

Abstract: Gas sensor drift remains a critical challenge in electronic nose (E-nose) systems, severely limiting their long-term reliability in real-world applications. Traditional drift adaptation methods heavily rely on labeled drift data for supervised training, require a large number of drift samples for reference, and assume class symmetry between training samples and drifted samples—conditions rarely met in practice. To address these limitations, we propose Contrastive Edge-labeling Graph Neural Network (CEGNN). This novel framework integrates contrastive learning with graph neural networks (GNNs) for self-supervised adaptation to sensor drift.CEGNN operates without labeled drift data during training and achieves robust classification using an extremely small number of reference drift samples (at least one per category). Its three core innovations—pseudo-label generation via adaptive sample augmentation, a momentum-encoded dual-feature extractor, and an Edge-labeling GNN for similarity propagation—enable effective handling of both symmetric and asymmetric class scenarios. Experiments on sensor drift datasets demonstrate that: when there are four reference samples per category, the CEGNN model achieves average accuracy improvements of 5.09 %, 4.02 %, and 3.59 % compared to the best-performing baseline algorithm under symmetric class conditions, asymmetric class conditions, and cross-device conditions, respectively. Ablation studies validate the necessity of each module, and robustness tests demonstrate that the model remains effective under data perturbation and sensor failure scenarios.

🚀 Quick Start

Prerequisites
Python 3.8+
PyTorch 1.9+
CUDA 11.0+

To train the model with default settings: python train.py
The main parameters can be modified directly in train.py.

📞 Contact

For questions or suggestions, please contact:
Email: 17736301096@163.com; tianyaochina@outlook.com
