# Project Synopsis

## Project Title
**AgriGuard-ML: An Agentic Machine Learning Framework for Apple Leaf Disease Detection with Pre-Classification Leaf Validation**

---

## 1. Introduction

Apple (*Malus domestica*) cultivation is economically vital worldwide but remains highly vulnerable to foliar fungal and viral diseases — including apple scab, cedar apple rust, alternaria leaf spot, brown spot, frogeye leaf spot, grey spot, powdery mildew, and mosaic. Left undetected, these pathogens cause rapid defoliation, stunted tree growth, and severe fruit yield losses. Traditionally, disease identification relies on manual visual inspection by growers or extension agronomists. This process is time-consuming, subjective, prone to diagnostic error, and constrained by the scarcity of trained plant pathologists in remote farming belts. Automated image-based diagnostic systems have emerged as a scalable alternative, yet existing solutions face critical technical barriers that prevent reliable real-world adoption.

Most state-of-the-art automated agricultural diagnostic tools rely exclusively on deep convolutional neural networks (CNNs) and vision transformers. While achieving high benchmark accuracy, deep learning approaches exhibit severe practical drawbacks for field deployment: they demand massive labeled training sets, require high-performance GPU hardware for training and low-latency inference, and function as opaque black boxes whose predictions cannot be traced to explicit botanical criteria. For farmers and agricultural extension officers, the inability to verify the visual evidence behind a prediction undermines trust, particularly when recommendations dictate expensive or environmentally hazardous chemical spraying.

This project implements an **ML-only, feature-engineered approach**: rather than relying on uninterpretable latent representations from deep neural networks, it extracts 848 handcrafted, biologically grounded visual descriptors — spanning color histograms, chromatic moments, Haralick texture features, Local Binary Patterns (LBP), morphological shape metrics, and Histograms of Oriented Gradients (HOG) — across multiple color spaces (RGB, HSV, CIE-Lab, Grayscale). Following variance-threshold feature pruning, these descriptors are classified using classical, computationally lightweight machine learning algorithms: LightGBM, Random Forest, Support Vector Machines (SVM), K-Nearest Neighbors (KNN), and Logistic Regression, alongside voting and stacking ensembles. This design guarantees complete algorithmic explainability, sub-50 ms CPU inference, and zero reliance on GPU acceleration.

Crucially, standard disease classification models operate under an unverified closed-world assumption: they presuppose that any submitted image is an in-focus, correctly illuminated apple leaf, forcing a disease prediction regardless of input validity. In field scenarios, users frequently submit blurry photographs, non-leaf background objects, or foliage from non-target crops (such as pear, strawberry, peach, or citrus). Monolithic classifiers silently misdiagnose these invalid inputs with high artificial confidence. To solve this problem at its root, AgriGuard-ML introduces an **8-agent orchestration framework** powered by a LangGraph state graph. The framework deploys pre-classification validation agents (Image Quality Guard, Leaf Presence Agent, Apple Species Validator, and Policy Router Gate) to inspect and filter inputs before classification, followed by post-classification advisory agents (Severity Estimator, Disease Classifier, Agricultural Knowledge Retrieval/RAG, and LLM Advisory Agent with safety guardrails). This guarantees that diagnoses are performed strictly on authentic apple leaves, providing human-readable explanations, severity grading, and verified treatment protocols.

---

## 2. Literature Review

Automated plant disease diagnosis has evolved across two primary paradigms over the past decade: classical machine learning based on handcrafted visual descriptors, and deep learning utilizing end-to-end convolutional and transformer architectures.

**Handcrafted feature-based approaches.** Foundational research in agricultural computer vision established the efficacy of handcrafted descriptors for foliar disease identification. Color-space statistics (RGB, HSV, CIE-Lab histograms and chromatic moments) effectively capture chlorosis, necrosis, and fungal spore pigmentation. Texture descriptors, notably Haralick statistics derived from Gray-Level Co-occurrence Matrices (GLCM) and Local Binary Patterns (LBP), capture micro-textural roughness, fungal mycelium accumulation, and tissue breakdown that color metrics alone miss. Morphological shape parameters (aspect ratio, circularity, solidity, Hu moments) provide geometric boundaries of lesion margins. Histogram of Oriented Gradients (HOG) descriptors quantify leaf venation structure and lesion edge orientations. While classical models trained on these descriptors are CPU-efficient and explainable, earlier literature frequently examined individual feature families or single classifiers in isolation, leaving the synergistic potential of fused multi-domain descriptors underexplored.

**Deep learning approaches.** The agricultural vision literature shifted heavily toward deep CNN architectures (e.g., ResNet, EfficientNet, MobileNet, DenseNet) applied to benchmark datasets such as PlantVillage and AppleLeaf9. Despite high nominal accuracy, deep models require extensive parameter tuning, substantial GPU memory footprints, and prolonged training cycles. Furthermore, deep networks are susceptible to shortcut learning — exploiting background artifacts, lighting conditions, or grey-card studio backgrounds rather than learning biological pathology. Their opaque decision manifolds present a major hurdle in field agronomy, where transparent justification is essential prior to applying chemical interventions.

**Ensemble methods in agricultural ML.** Ensembling multiple diverse learning algorithms — via soft probability voting or stacked meta-learning — has consistently demonstrated variance reduction, boundary regularization, and superior generalization compared to standalone classifiers. By combining tree ensembles (LightGBM, Random Forest) with margin-based classifiers (SVM) and distance-based estimators (KNN), ensembling mitigates individual algorithmic biases across complex, multi-class foliar pathology distributions.

**Input validation and agentic architectures.** A pervasive limitation across both classical and deep learning literature is the absence of input validation. Mainstream pipelines assume clean, in-distribution input data. When confronted with out-of-distribution (OOD) images — such as motion blur, under-exposed shots, non-leaf surfaces, or phylogenetically related non-apple leaves (e.g., pear leaves infected with *Venturia pirina*) — conventional models suffer from catastrophic false-positive diagnoses. Multi-agent architectures solve this challenge by decoupling concerns into specialized, autonomous reasoning nodes coordinated by a deterministic policy router. Dividing the pipeline into pre-classification validation (quality, foliage presence, species gating) and post-classification decision support (lesion severity calculation, retrieval-augmented agronomic advisory) ensures high diagnostic reliability, prevents hallucinations, and enforces safety boundaries.

**Gap identified.** Existing systems exhibit three primary shortcomings: (1) an over-reliance on GPU-heavy, uninterpretable deep networks rather than systematically optimized multi-domain handcrafted ML pipelines; (2) a complete lack of pre-classification species and quality gating, leading to arbitrary predictions on invalid inputs; and (3) an absence of integrated, evidence-grounded post-diagnosis guidance that combines objective lesion severity estimation with verified agricultural knowledge retrieval. AgriGuard-ML bridges these gaps within a unified, reproducible, and explainable multi-agent architecture.

---

## 3. Objectives

The primary objective of this project is to develop, evaluate, and deploy a trustworthy, ML-only multi-agent system for apple leaf disease detection, validation, severity assessment, and treatment recommendation. The specific objectives are:

1. **Dataset Pipeline and Stratified Partitioning:** Construct a robust data pipeline utilizing the benchmark **AppleLeaf9** dataset (encompassing nine classes: Healthy, Alternaria leaf spot, Brown spot, Frogeye leaf spot, Grey spot, Mosaic, Powdery mildew, Rust, and Scab) alongside an out-of-distribution non-apple leaf repository (pear, strawberry, peach, grape, citrus, tomato), employing stratified train/validation/test splits to preserve class distributions.
2. **Comprehensive Handcrafted Feature Engineering:** Formulate an 848-dimensional handcrafted visual descriptor pipeline extracting multi-space color histograms (HSV, CIE-Lab), color moments, Haralick GLCM texture metrics, Local Binary Patterns (LBP), contour morphometry (solidity, circularity, Hu moments), and HOG gradient features, followed by zero-variance dimension pruning to 801 active features and standard scaling.
3. **Classical Model Training and Optimization:** Train and systematically tune five classical machine learning classifiers — LightGBM, Random Forest, Support Vector Machine (SVM with RBF kernel), K-Nearest Neighbors (KNN), and Logistic Regression — through cross-validation and randomized hyperparameter search.
4. **Ensemble Architecture Construction:** Design and evaluate soft-voting and stacked-generalization ensemble architectures, benchmarking their accuracy, macro-F1, and calibration against individual base models to identify the optimal diagnostic engine.
5. **Multi-Metric Quantitative Evaluation:** Rigorously evaluate diagnostic models across multi-class accuracy, macro-F1 score, per-class precision/recall, confusion matrices, and CPU inference latency to verify suitability for resource-constrained field deployment.
6. **Multi-Agent Orchestration Design:** Design, implement, and orchestrate an **8-agent architecture** within a LangGraph state graph featuring short-circuiting validation gates:
   - *Agent 1 (Image Quality Guard):* Assesses focus blur via Laplacian variance, exposure brightness, and resolution.
   - *Agent 2 (Leaf Presence Agent):* Detects plant foliage using Excess Green (ExG) index, contour morphology, and micro-texture variance.
   - *Agent 3 (Apple Species Validator):* Differentiates *Malus domestica* leaves from non-apple foliage using a non-linear `HistGradientBoostingClassifier` trained on 801 biological features.
   - *Agent 4 (Policy Router Gate):* Evaluates validation telemetry to issue short-circuit routing decisions (`PASS`, `RETAKE`, `REJECT`, `REVIEW`).
   - *Agent 5 (Severity Estimator):* Quantifies foliar lesion damage percentage via multi-color-space segmentation, classifying severity into Trace, Mild, Moderate, or Severe tiers.
   - *Agent 6 (Disease Classifier):* Generates calibrated 9-class disease probability distributions using the optimal ML engine (LightGBM).
   - *Agent 7 (Agricultural Knowledge Retrieval / RAG):* Retrieves verified agronomic treatment protocols, chemical/biological fungicides, and cultural practices from a structured agricultural repository.
   - *Agent 8 (LLM Advisory & Safety Validation):* Synthesizes actionable, structured agronomic advisories with dosage safety guardrails, withholding chemical spray recommendations during uncertain or review states.
7. **Validation Gate Impact and Cross-Species Auditing:** Quantify the real-world impact of the agentic validation layer by measuring blur detection sensitivity, leaf-presence accuracy, species discrimination false-rejection rate on genuine apple foliage, and out-of-distribution rejection rate on phylogenetically similar non-apple leaves (pear, strawberry).
8. **Interactive Deployment:** Deploy the end-to-end multi-agent framework with both a Next.js web application and a CLI pipeline runner, providing real-time diagnostics, validation telemetry, and actionable agronomic reports.

---

## 4. Methodology

```
                                  [ User Input Image ]
                                           │
                                           ▼
                             ┌───────────────────────────┐
                             │  Agent 1: Quality Guard   │ ──(Blur / Exposure Fail)──► [ RETAKE Notice ]
                             └─────────────┬─────────────┘
                                           │ (Quality Passed)
                                           ▼
                             ┌───────────────────────────┐
                             │ Agent 2: Leaf Presence    │ ──(Non-Foliage Detected)──► [ REJECT Notice ]
                             └─────────────┬─────────────┘
                                           │ (Foliage Confirmed)
                                           ▼
                             ┌───────────────────────────┐
                             │ Agent 3: Apple Validator  │ ──(Non-Apple Species)─────► [ REJECT Notice ]
                             └─────────────┬─────────────┘
                                           │ (Apple Confirmed)
                                           ▼
                             ┌───────────────────────────┐
                             │  Agent 4: Policy Router   │ ──(Marginal Evidence)─────► [ REVIEW Notice ]
                             └─────────────┬─────────────┘
                                           │ (PASS Decision)
                                           ▼
                             ┌───────────────────────────┐
                             │ Agent 5: Severity Engine  │ ──► [ Lesion Area % & Tier ]
                             └─────────────┬─────────────┘
                                           │
                                           ▼
                             ┌───────────────────────────┐
                             │ Agent 6: Disease Engine   │ ──► [ 9-Class Diagnosis & Conf ]
                             └─────────────┬─────────────┘
                                           │
                                           ▼
                             ┌───────────────────────────┐
                             │ Agent 7: Agronomic RAG    │ ──► [ Verified Treatment Context ]
                             └─────────────┬─────────────┘
                                           │
                                           ▼
                             ┌───────────────────────────┐
                             │ Agent 8: Advisory & Safety│ ──► [ Final Agronomic Report ]
                             └───────────────────────────┘
```

### 4.1 Dataset Collection and Organization
The diagnostic core is developed on the benchmark **AppleLeaf9** dataset, comprising 10,183 annotated leaf images across nine distinct categories:
- Healthy
- Alternaria leaf spot (*Alternaria mali*)
- Brown spot (*Marssonina coronaria*)
- Frogeye leaf spot (*Botryosphaeria obtusa*)
- Grey spot (*Phyllosticta pirina*)
- Mosaic (*Apple mosaic virus*)
- Powdery mildew (*Podosphaera leucotricha*)
- Rust (*Gymnosporangium juniperi-virginianae*)
- Scab (*Venturia inaequalis*)

To train and evaluate the pre-classification species validation layer, an extensive negative dataset of non-apple foliage was compiled from PlantVillage and field collections, including pear (*Pyrus communis*), strawberry (*Fragaria × ananassa*), peach (*Prunus persica*), grape (*Vitis vinifera*), citrus, tomato, and environmental non-plant surfaces. The dataset is partitioned into training (70%), validation (15%), and held-out test (15%) splits using **stratified sampling**, ensuring balanced representation of all disease classes across every fold.

### 4.2 Data Pre-processing and Segmentation
Every input image undergoes standardized pre-processing:
- **Spatial Normalization:** Resized to a uniform resolution of $256 \times 256$ pixels to guarantee consistent feature dimensions.
- **Color-Space Transformations:** Converted from native BGR to RGB, HSV, CIE-Lab, and Grayscale representations.
- **Leaf Segmentation:** The leaf blade is segmented from background clutter using an adaptive Excess Green index ($\text{ExG} = 2G - R - B$) combined with Otsu's thresholding and morphological opening/closing operations. The largest connected component is retained as the binary leaf mask, isolating foliar tissue and eliminating background noise.
- **Training Data Augmentation:** Controlled geometric (horizontal/vertical flipping, random rotations of $\pm 15^\circ$) and photometric adjustments (contrast/brightness jitter) are applied strictly to the training split to enhance model robustness without data leakage.

### 4.3 Feature Extraction and ML Model Pipeline

**Handcrafted Feature Extraction (848 raw dimensions):**
1. *Color Descriptors (524 dimensions):* 3D joint color histograms in HSV and CIE-Lab color spaces capturing pigmentation variations, coupled with channel-wise statistical moments (mean, standard deviation, skewness, and kurtosis).
2. *Texture Descriptors (76 dimensions):* Haralick features computed from Gray-Level Co-occurrence Matrices (GLCM) at distances $d=1, 2$ across orientations $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$ (contrast, dissimilarity, homogeneity, energy, correlation, and angular second moment), combined with uniform Local Binary Patterns (LBP) capturing fine epidermal textures.
3. *Morphological & Shape Descriptors (24 dimensions):* Geometric contour properties including aspect ratio, circularity, compactness, solidity, convexity, extent, and 7 scale/rotation-invariant Hu Moments.
4. *Gradient Descriptors (224 dimensions):* Histogram of Oriented Gradients (HOG) capturing secondary venation orientation and leaf margin serrations.

**Feature Preprocessing:**
- **Zero-Variance Feature Pruning:** Scikit-learn's `VarianceThreshold(threshold=0.0)` eliminates 47 uninformative, constant histogram bins, pruning feature dimensionality from 848 down to **801 active dimensions** while reducing model disk footprint by over 60%.
- **Feature Scaling:** `StandardScaler` standardizes the 801 active features to zero mean and unit variance, fitted strictly on the training set to prevent data leakage.

**Model Training, Tuning, and Ensembling:**
Five classical machine learning models are independently trained and optimized via randomized hyperparameter search:
1. **LightGBM:** Gradient-boosted decision trees optimized with leaf-wise tree growth, balanced subsampling, and histogram binning.
2. **Random Forest:** Ensemble of decorrelated decision trees using Gini impurity and bootstrap aggregation.
3. **Support Vector Machine (SVM):** Radial Basis Function (RBF) kernel with Platt scaling for well-calibrated class probability estimates.
4. **K-Nearest Neighbors (KNN):** Distance-weighted neighborhood classification with Euclidean metric.
5. **Logistic Regression:** Regularized multinomial linear baseline.

Two ensemble architectures are constructed:
- *Soft-Voting Ensemble:* Computes the weighted average of predicted class probability vectors across base models.
- *Stacking Ensemble:* Trains a Logistic Regression meta-classifier on the out-of-fold probability predictions of the base models.

### 4.4 Agentic Validation and Advisory Architecture
The end-to-end framework is organized into eight specialized, collaborating agents orchestrated through a unified `AgriGuardState`:

- **Agent 1: Image Quality Guard.** Evaluates Laplacian focus variance against a calibrated sharpness threshold ($\text{Var}(\nabla^2 I) \ge 8.0$), verifies exposure brightness ($35 \le \mu_{\text{gray}} \le 225$), and checks minimum resolution. Substandard images trigger an immediate short-circuit `RETAKE` decision.
- **Agent 2: Leaf Presence Agent.** Computes the Excess Green index and contour area fraction ($\ge 5\%$) while verifying internal micro-texture variance to distinguish genuine biological leaves from uniform non-plant surfaces (e.g., wooden desks, soil).
- **Agent 3: Apple Species Validator.** A non-linear `HistGradientBoostingClassifier` trained on the 801 biological features of *Malus domestica* against diverse non-apple foliage. By constructing closed axis-aligned bounding boxes around the apple feature manifold, it reliably rejects foreign leaves (including phylogenetic sister taxa such as pear) with high specificity.
- **Agent 4: Policy Router Gate.** Acts as the central validation arbiter. If all validation criteria are met with confidence $\ge 50\%$, it outputs `PASS`. If focus or lighting is defective, it outputs `RETAKE`. If non-leaf or non-apple foliage is detected, it outputs `REJECT`. If confidence is marginal, it issues `REVIEW` to mandate expert human verification.
- **Agent 5: Severity Estimator Agent.** Calculates the quantitative ratio of diseased to healthy leaf surface area:
  $$\text{Severity Ratio} = \frac{\text{Lesion Pixels}}{\text{Leaf Pixels}} \times 100\%$$
  using multi-color-space lesion masking, categorizing damage into **Trace** ($<5\%$), **Mild** ($5\%-15\%$), **Moderate** ($15\%-35\%$), or **Severe** ($>35\%$).
- **Agent 6: Disease Classifier Agent.** Evaluates the 801-dimensional feature vector using the top-performing LightGBM model, generating class probabilities across all nine AppleLeaf9 categories and estimating prediction entropy to flag diagnostic uncertainty.
- **Agent 7: Agricultural Knowledge Retrieval (RAG) Agent.** Queries a curated agronomic knowledge base to retrieve verified pathogen etiology, environmental drivers, organic biocontrol measures, and chemical fungicides (FRAC-coded) tailored to the diagnosed disease.
- **Agent 8: LLM Advisory & Safety Validation Agent.** Synthesizes an agronomic advisory report integrating disease identification, severity stage, and phased action plans. It enforces strict safety guardrails: if diagnostic confidence is marginal or species validation is uncertain, chemical recommendations are suppressed in favor of extension laboratory testing notices.

### 4.5 Evaluation Strategy
The evaluation protocol operates across three distinct levels:
- **Level 1 (Disease Classifier Benchmarking):** Evaluates all five individual classifiers and both ensembles on held-out test splits using multi-class accuracy, macro-averaged F1 score, per-class precision/recall, confusion matrices, and inference latency.
- **Level 2 (Validation Gate Verification):** Measures precision, recall, and false-rejection rate of the Quality, Leaf Presence, and Species Validation agents on dedicated stress-test suites containing blurry images, non-plant items, and foreign leaves (pear, strawberry, peach, citrus).
- **Level 3 (End-to-End System Reliability):** Compares diagnostic performance on unvalidated raw inputs versus agent-validated inputs, demonstrating the elimination of false-positive diagnoses on out-of-distribution submissions.

---

## 5. Expected Outcomes

- **Reproducible, GPU-Free ML Pipeline:** A fully functional, open-source machine learning pipeline achieving high-accuracy 9-class apple leaf disease detection on AppleLeaf9 using solely handcrafted visual features and classical algorithms, eliminating all GPU dependencies.
- **Empirical Model Benchmark:** Rigorous performance ranking across all candidate models on held-out test data, establishing **LightGBM as the top-performing model** (Validation Macro-F1: 0.8511, Test Macro-F1: **0.8672**, Test Accuracy: **86.42%**), outperforming the Voting Ensemble (84.09%), Stacking Ensemble (83.85%), Random Forest (78.88%), SVM (69.97%), and KNN (63.15%).
- **Robust Pre-Classification Guardrails:** A verified agentic validation suite that successfully filters poor-quality images and reliably rejects non-apple leaves — including difficult phylogenetic relatives such as pear (*Pyrus communis*, rejected at 2.7% apple confidence) and strawberry (*Fragaria*, rejected at 1.8% apple confidence) — preventing false scab and rust diagnoses.
- **Sub-50 Millisecond CPU Inference:** Optimized end-to-end execution latency (feature extraction + scaling + classification $\approx 15-35$ ms per image on standard consumer CPUs), enabling seamless real-time field deployment.
- **Quantitative Lesion Severity Assessment:** An automated OpenCV-based severity estimator delivering precise lesion percentage calculations categorized into four standardized agronomic severity tiers (Trace, Mild, Moderate, Severe).
- **Safety-Guarded Agronomic Guidance:** An integrated retrieval-augmented generation (RAG) and LLM advisory agent that delivers actionable, phased treatment protocols while enforcing safety guardrails against unwarranted chemical spraying during uncertain diagnostic conditions.
- **Interactive Multi-Platform Deployment:** A production-ready Next.js web application and CLI pipeline runner delivering interactive visual telemetry, agent execution traces, lesion masks, and comprehensive diagnostic reports.
- **Complete Diagnostic Explainability:** Transparent feature importance rankings and confusion matrix analyses revealing the exact chromatic, textural, and structural visual cues responsible for each disease prediction.

---

## 6. Conclusion

This project demonstrates that reliable, high-precision apple leaf disease diagnosis does not require complex, resource-intensive deep neural networks. By systematically engineering a rich, 801-dimensional multi-domain handcrafted feature set — fusing color distributions, Haralick texture metrics, Local Binary Patterns, contour morphometry, and Histograms of Oriented Gradients — classical machine learning models, led by LightGBM, achieve 86.42% accuracy and 0.8672 macro-F1 across nine challenging AppleLeaf9 categories with complete CPU efficiency and transparent explainability. 

More importantly, AgriGuard-ML resolves the critical vulnerability of conventional image classifiers — the unvalidated closed-world assumption — by introducing an autonomous 8-agent orchestration pipeline. By placing rigorous image quality checks, biological foliage detection, and non-linear species validation gates ahead of the diagnostic engine, the system prevents erroneous predictions on blurred images, inanimate backgrounds, and foreign crop foliage. Following diagnosis, automated lesion severity estimation, agronomic knowledge retrieval, and safety-validated advisory agents transform raw classification outputs into actionable, responsible field guidance. In doing so, AgriGuard-ML delivers a trustworthy, explainable, and production-ready diagnostic tool tailored for real-world agricultural deployment.
