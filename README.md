# Framework
Welcome! This is the implementation of our paper "**Multi-Order Feature-Trajectory Contrastive Learning and Dual-Path Consistent Synthesis for Early Alzheimer’s Disease Diagnosis**"

## 1. Introduction
In this work, we propose a two-stage framework that first aligns multi-modal features and then synthesizes PET features to assist MCI diagnosis. Our framework only requires tabular and MRI data during the inference stage, yet achieves substantial improvement using synthesized PET features. 

Our proposed framework consists of two main stages:
- **Stage I**: Hierarchical Multi-modal Alignment
- **Stage II**: Synthesis-empowered MCI diagnosis

![Figure 1. Illustration of our proposed method](./img/framework.jpg)

## 2. Hierarchical Multi-modal Alignment
The goal of Stage I is to hierarchically align MRI, PET, and tabular data to mitigate heterogeneity in their feature representations. We extract trajectory features from intermediate convolutional layers up to the FC layer to enhance the consistency. By projecting disease-relevant trajectory features into a unified latent space, this stage reduces cross-modal discrepancies and enables coherent multi-modal integration, which is essential for accurate and consistent feature synthesis in Stage II.

- Train the multi-modal alignment model by simply running the following command: 
```
python StageI_multiorder_alignment.py \
    --output $output \
    --fold_path "$fold_path" \
    --batch_size "$batch_size" \
    --fold_index "$fold_index" \
    --save_file_name "$save_file_name"
```


## 3. Synthesis-empowered MCI diagnosis
In Stage II, we leverage the aligned encoder from Stage I, and introduce feature synthesis modules to generate PET features using only MRI and low-cost tabular data. These features are then fused for MCI diagnosis.

- Train the dual-path synthesis model by simply running the following command: 
```
python StageII_dual_path_synthesis.py \
    --output $output \
    --fold_path "$fold_path" \
    --batch_size "$batch_size" \
    --fold_index "$fold_index" \
    --save_file_name "$save_file_name" \
    --pretrain_path "$pretrain_path"
```



## Acknowledgements
The authors have no conflict of interest to declare.


## Citation
Please cite our paper if the code should be useful for you.

