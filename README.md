# Learning Probability Density Functions Using GANs

This repository contains a Generative Adversarial Network (GAN) designed to learn the unknown probability density function (PDF) of a transformed random variable using only data samples, without assuming any parametric form.
---

## 📊 Dataset Details

* **Name:** India Air Quality Data
* **Source:** [Kaggle - India Air Quality Data](https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data)
* **Feature Used:** The model specifically extracts the **$NO_2$ (Nitrogen Dioxide) concentration** column from the dataset, which serves as the base feature (`x`).
---

## 📋 Deliverables

### 1. Transformation Parameters
The feature $x$ ($NO_2$ concentration) was transformed into $z$ using the function $z = x + a_r \sin(b_r x)$. Based on the university roll number (102303250), the parameters are calculated as:
* **$a_r$** = $0.5 \times (102303250 \bmod 7)$ = **0.0**
* **$b_r$** = $0.3 \times (102303250 \bmod 5 + 1)$ = **0.3**

### 2. GAN Architecture Description
The GAN consists of two Multi-Layer Perceptrons (MLPs) built using PyTorch:

* **Generator (G)** * **Input:** Random noise sampled from a standard normal distribution $N(0, 1)$ (Dimension: 1).
    * **Hidden Layers:** Two fully connected (Linear) layers with 16 units each, both using ReLU activation functions.
    * **Output:** 1 unit representing the generated fake sample ($z_f$).
* **Discriminator (D)**
    * **Input:** 1 unit representing either a real sample ($z$) or a fake sample ($z_f$).
    * **Hidden Layers:** Two fully connected (Linear) layers with 16 units each, both using ReLU activation functions.
    * **Output:** 1 unit using a Sigmoid activation function to output the probability (real vs. fake).

### 3. PDF Plot Obtained from GAN Samples
<img width="584" height="455" alt="learned_pdf" src="https://github.com/user-attachments/assets/470564b8-ee96-48c4-8d9c-c1fb82ebfa9a" />

*Figure 1: Histogram density estimation of the probability density generated from 10,000 generator samples.*

<img width="565" height="413" alt="comparison_plot" src="https://github.com/user-attachments/assets/ab8b06a1-b69d-4518-8c71-133099e264c4" />

*Figure 2: Overlay comparison of the Real (z) distribution and the GAN-generated (z<sub>f</sub>) distribution.*

### 4. Observations

* **Mode Coverage:** The generated distribution successfully captures the primary modes (peaks) of the real transformed data ($z$). The overlap in the comparison histogram demonstrates that the Generator has learned the regions of high probability density without suffering from severe mode collapse.
* **Training Stability:** The training process exhibited strong stability. Over 3000 epochs, the Discriminator loss stabilized around 1.39 and the Generator loss hovered around 0.73. This indicates that the model reached a healthy adversarial equilibrium where the Discriminator outputs probabilities near 0.5 for both real and fake samples.
* **Quality of Generated Distribution:** The visual comparison shows that the fake samples closely follow the shape, spread, and density of the original data. While there may be minor variations in the extreme tails, the overall quality of the implicitly modeled probability density is high, validating the use of the GAN for non-parametric density estimation.
