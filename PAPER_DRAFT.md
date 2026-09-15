# [Draft] Adaptive Self-Consistency and Consensus Scaling in Small Language Models

## Abstract

We evaluate the efficacy of inference-time self-consistency (SC) scaling and Process Reward Models (PRMs) for mathematical reasoning in Small Language Models (SLMs) under 7B parameters. Our primary finding reveals that pure plurality voting strictly outperforms step-level neural PRMs on mathematical reasoning tasks: on a shared subset of MATH-500 using Phi-4-mini (3.8B), pure consensus scaling ($k=3$) achieved a statistically significant $65.71\%$ accuracy compared to $57.59\%$ when guided by PRM re-ranking. Furthermore, we demonstrate that standard uniform self-consistency scaling ($k=1 \to k=5$) delivers significant absolute accuracy gains across tested models (e.g., $+14.2\%$ on Phi-4-mini, $+17.4\%$ on Llama-3.2 3B). Finally, we formalize the Cognitive Agreement Rate ($A(k)$) as a confidence surrogate to enable dynamic early-exit policies. We propose an adaptive early-exit algorithm designed to reduce inference compute; however, whether adaptive sampling preserves full uniform accuracy remains unproven pending higher-powered equivalence testing.

## Introduction

As small language models (SLMs) become increasingly capable of complex reasoning, inference-time scaling strategies like self-consistency majority voting ([TODO: verify citation Wang et al. 2022/2023]) have emerged as powerful tools to overcome the single-pass limitations of restricted parameter counts. However, uniform sampling allocations (e.g., computing a static $k=5$ reasoning chains for all queries) impose intractable latency and compute overheads, especially for environments where SLMs are most typically deployed.

To address this compute inefficiency, recent efforts have explored adaptive consistency policies that dynamically scale the compute budget $k$ based on the inherent difficulty of the prompt. In this work, we investigate whether the inter-sample consensus metric—termed the Cognitive Agreement Rate $A(k)$—functions as a calibrated surrogate for model correctness on three distinct sub-7B models. Through a rigorous statistical audit, we assess the bounds of compute scaling on MATH-500, the failure modes of SLM-based PRMs, and the empirical foundations required to validate dynamic compute allocation.

## Related Work

[TODO: verify citations for the following areas]
- Foundational inference-time compute scaling and self-consistency (e.g., Wang et al., 2022).
- Adaptive compute and dynamic thresholding in language models.
- Process Reward Models (PRMs) and their integration with small-scale foundation models (e.g., Lightman et al., 2023).

## Method

### Plurality Voting Formulation

Given prompt $q$, we sample $k$ independent candidate reasoning chains $\mathcal{S} = \{s_1, \dots, s_k\}$ at temperature $T=0.8$. Canonical boxed answers are extracted:
$$a_i = \text{ExtractBoxed}(s_i)$$

Symbolic equivalence between candidate answers is determined via `math_verify` and SymPy normalization:
$$\text{Equiv}(a_i, a_j) \in \{0, 1\}$$

The ensemble output $\hat{a}$ is determined by majority mode:
$$\hat{a} = \arg\max_{a} \sum_{i=1}^k \mathbb{I}(\text{Equiv}(a_i, a))$$

### Cognitive Agreement Rate ($A(k)$)

The consensus confidence metric $A(k)$ is defined as the proportion of candidates supporting the winning cluster:
$$A(k) = \frac{1}{k} \max_{a} \sum_{i=1}^k \mathbb{I}(\text{Equiv}(a_i, a))$$
*(For single-pass baseline $k=1$, $A(1) = 1.0$ trivially).*

### Dynamic Early-Exit Algorithm

To minimize compute waste on simple queries, we formulate an adaptive early-exit algorithm. *(Note: While theoretically grounded, this algorithm is proposed but not yet empirically validated as accuracy-preserving pending further statistical testing).*

Rather than computing $k_{\max}$ samples unconditionally:
1. **Initial Bundle Generation:** Sample $k_0 = 2$ solutions.
2. **Early Exit Condition:** If $\text{Equiv}(a_1, a_2) = 1$ ($A(2) = 1.0$), terminate sampling immediately and return $a_1$.
3. **Escalation Phase:** If discordant ($a_1 \ne a_2$), sample candidate 3 ($k=3$). If a majority emerges ($A(3) \ge 0.67$), return the majority candidate.
4. **Exhaustion Phase:** If $A(3) = 0.33$ (complete disagreement), scale sampling up to $k_{\max} = 5$.

## Experimental Setup

We evaluated models on the MATH-500 and GSM8K benchmarks. The primary models tested include Phi-4-mini (3.8B), Phi-3.5-mini (3.8B), and Llama-3.2 (3B). Statistical rigor is maintained using paired McNemar's exact tests and Benjamini-Hochberg False Discovery Rate (FDR) control at $\alpha = 0.05$. 

## Results

### Confirmed Findings

**Consensus Scaling Outperforms Step-PRM Re-ranking:** We evaluated the efficacy of pure consensus scaling relative to step-level Process Reward Models on a matched sample of MATH-500 ($N=382$) using Phi-4-mini (3.8B). Pure plurality consensus at $k=3$ ($65.71\%$) significantly outperformed PRM re-ranking ($57.59\%$) by $+8.12\%$ ($p_{\text{BH}} = 0.0053$). 

**Uniform Compute Scaling ($k=1 \to k=5$) Delivers Strong Gains:** Scaling uniform self-consistency to $k=5$ yielded statistically significant improvements across all three SLM architectures on MATH-500 ($N=500$). 
- Phi-4-mini (3.8B) improved from 56.4% to 70.6% ($+14.2\%$, $p_{\text{BH}} = 1.41 \times 10^{-10}$).
- Llama-3.2 (3B) improved from 30.6% to 48.0% ($+17.4\%$, $p_{\text{BH}} = 3.50 \times 10^{-11}$).
- Phi-3.5-mini (3.8B) improved from 42.4% to 48.8% ($+6.4\%$, $p_{\text{BH}} = 0.0070$).
The intermediate step from $k=3 \to k=5$ on Phi-4-mini also yielded a significant $+5.6\%$ gain ($p_{\text{BH}} = 0.0059$).

### Preliminary/Exploratory Findings

**GSM8K Saturation (Inconclusive):** For Phi-4-mini on GSM8K ($N=500$), scaling from $k=1$ (90.8%) to $k=3$ (91.8%) represented an increase of only 5 additional correct answers. This $+1.0\%$ difference is indistinguishable from random sampling variance ($p_{\text{BH}} = 0.5111$).

**Adaptive Early-Exit vs. Static Scaling (Underpowered):** Head-to-head paired testing of the proposed adaptive policy vs. static $k=5$ on an overlapping subset of questions yielded non-significant differences ($p_{\text{BH}} = 0.5111$). However, a failure to reject the null hypothesis at low sample sizes is not evidence of equivalence. The claim that adaptive sampling preserves peak static accuracy remains statistically unproven.

**Bayesian Compute Sweep (Underpowered):** An exploratory Bayesian optimization sweep attempting to model monotonic scaling across $k=3,4,6,8$ was conducted on an underpowered subset ($N=40$). None of the six pairwise comparisons survived BH correction ($p_{\text{BH}} \ge 0.3646$ for all pairs). These optimization results are heavily confounded by noise and cannot support firm compute-scaling conclusions.

## Discussion

The penalty observed when using step-level PRMs on sub-7B models appears driven by noisy step evaluation and false rejections of valid non-standard mathematical derivations. Our findings indicate that plurality clustering over canonical symbolic equivalence is currently much more robust for SLMs than off-the-shelf PRMs. Furthermore, while agreement rate $A(k)$ exhibits strong monotonic correlation with accuracy, deploying it as a dynamic exit threshold requires larger-scale equivalence testing to ensure safety guarantees against static compute baselines.

## Limitations & Future Work

1. **Underpowered Bayesian Optimization:** The $N=40$ Bayesian compute sweep lacks the statistical power required to resolve minor accuracy deltas. Future work must re-run these bounds at scale (e.g., $N=500$).
2. **Unproven Equivalence for Adaptive Policies:** The efficacy of the dynamic early-exit algorithm remains unproven pending a formal Two One-Sided Tests (TOST) procedure at a sufficiently powered $N$ to empirically validate non-inferiority against static baselines.
3. **Resampling Stability vs. External Validity:** While 5-fold cross-validation demonstrated stable bin-accuracy estimates for agreement rate calibration, this check merely confirms stability under resampling of the same dataset. It does not establish that the calibration generalizes. True external validation requires evaluating agreement-rate calibration on out-of-distribution data where the specific arithmetic thresholds (0.4, 0.6, 0.67, 0.8, 1.0) were never fit or near.
4. **Model Architecture Scope:** Results were verified across three models (Phi-4-mini, Phi-3.5-mini, Llama-3.2 3B). Claims regarding the efficacy of agreement rate $A(k)$ should be understood as consistent across these three models, rather than strictly architecture-invariant. Future work should expand the variety of evaluated SLMs.
