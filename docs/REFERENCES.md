# TITAN Academic References

**Developed by Robin Sandhu**

# Version 1.1

# Methodological Foundations

This document provides citations for the statistical and machine learning methods implemented in TITAN. Users publishing research using TITAN should cite relevant methodological papers.

---

## 1. Model Development and Validation

### Events Per Variable (EPV) Guidelines

1. **Riley RD, Snell KI, Ensor J, Burke DL, Harrell FE Jr, Moons KG, Collins GS.** Minimum sample size for developing a multivariable prediction model: PART II - binary and time-to-event outcomes. _Stat Med_. 2019;38(7):1276-1296. doi:10.1002/sim.7992

**Used in TITAN:** Adaptive EPV Guardrails (Hard Block at EPV < 10, Warning at EPV < 20)

### Sample Size for Prediction Models

2. **Riley RD, Ensor J, Snell KIE, Harrell FE Jr, Martin GP, Reitsma JB, Moons KGM, Collins GS, van Smeden M.** Calculating the sample size required for developing a clinical prediction model. _BMJ_. 2020;368:m441. doi:10.1136/bmj.m441

**Used in TITAN:** Theoretical basis for sample size warnings when EPV is insufficient.

### TRIPOD Reporting Guidelines

3. **Collins GS, Reitsma JB, Altman DG, Moons KGM.** Transparent Reporting of a multivariable prediction model for Individual Prognosis or Diagnosis (TRIPOD): The TRIPOD Statement. _Ann Intern Med_. 2015;162(1):55-63. doi:10.7326/M14-0697

**Used in TITAN:** Automated reporting structure aligns with TRIPOD reporting items.

---

## 2. Calibration Assessment

### Calibration Slope and Intercept

4. **Van Calster B, McLernon DJ, van Smeden M, Bottolo L, Steyerberg EW.** Calibration: the Achilles heel of predictive analytics. _BMC Med_. 2019;17(1):230. doi:10.1186/s12916-019-1466-7

**Used in TITAN:** Calibration slope/intercept via logistic regression

### Calibration Curves

5. **Steyerberg EW, Vickers AJ, Cook NR, Gerds T, Gonen M, Obuchowski N, Pencina MJ, Kattan MW.** Assessing the performance of prediction models: A framework for traditional and novel measures. _Epidemiology_. 2010;21(1):128-138. doi:10.1097/EDE.0b013e3181c30fb2

**Used in TITAN:** Methodology for generating LOESS-smoothed calibration plots.

### Isotonic Calibration

6. **Zadrozny B, Elkan C.** Transforming classifier scores into accurate multiclass probability estimates. _Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining_. 2002:694-699. doi:10.1145/775047.775151

**Used in TITAN:** "Tournament Mode" option for large datasets (N ≥ 100).

### Platt Scaling (Sigmoid Calibration)

7. **Platt JC.** Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. _Adv Large Margin Classif_. 1999;10(3):61-74.

**Used in TITAN:** Default calibration method for smaller datasets (N < 100).

---

## 3. Decision Curve Analysis

### Original DCA Method

8. **Vickers AJ, Elkin EB.** Decision curve analysis: a novel method for evaluating prediction models. _Med Decis Making_. 2006;26(6):565-574. doi:10.1177/0272989X06295361

**Used in TITAN:** Net benefit calculation for clinical utility

### DCA Tutorial

9. **Vickers AJ, van Calster B, Steyerberg EW.** Net benefit approaches to the evaluation of prediction models, molecular markers, and diagnostic tests. _BMJ_. 2016;352:i6. doi:10.1136/bmj.i6

**Used in TITAN:** Reference for interpreting Net Benefit outputs.

### DCA Extensions

10. **Vickers AJ, Cronin AM, Elkin EB, Gonen M.** Extensions to decision curve analysis, a novel method for evaluating diagnostic tests, prediction models and molecular markers. _BMC Med Inform Decis Mak_. 2008;8:53. doi:10.1186/1472-6947-8-53

**Used in TITAN:** Extensions for evaluating added value of new markers.

---

## 4. Model Interpretability (SHAP)

### SHAP Framework

11. **Lundberg SM, Lee SI.** A Unified Approach to Interpreting Model Predictions. _Adv Neural Inf Process Syst_. 2017;30:4765-4774.

**Used in TITAN:** Global feature importance via TreeExplainer.

### SHAP for Trees

12. **Lundberg SM, Erion G, Chen H, DeGrave A, Prutkin JM, Nair B, Katz R, Himmelfarb J, Bansal N, Lee SI.** From local explanations to global understanding with explainable AI for trees. _Nat Mach Intell_. 2020;2:56-67. doi:10.1038/s42256-019-0138-9

**Used in TITAN:** Optimized SHAP calculation for Random Forest models.

### Interpretable ML Book (SHAP Chapter)

13. **Molnar C.** Interpretable Machine Learning: A Guide for Making Black Box Models Explainable (2nd ed.). 2022. https://christophm.github.io/interpretable-ml-book/shap.html

**Used in TITAN:** Educational resource for users interpreting SHAP plots.

---

## 5. Random Forest

### Original Random Forest

14. **Breiman L.** Random Forests. _Mach Learn_. 2001;45(1):5-32. doi:10.1023/A:1010933404324

**Used in TITAN:** Primary classification algorithm

### Random Forest in Medicine

15. **Goldstein BA, Polley EC, Briggs FBS.** Random forests for genetic association studies. _Stat Appl Genet Mol Biol_. 2011;10(1):32. doi:10.2202/1544-6115.1691

**Used in TITAN:** Justification for using RF in complex, high-dimensional medical data.

---

## 6. Performance Metrics

### ROC Analysis

16. **Hanley JA, McNeil BJ.** The meaning and use of the area under a receiver operating characteristic (ROC) curve. _Radiology_. 1982;143(1):29-36. doi:10.1148/radiology.143.1.7063747

**Used in TITAN:** Core definition for AUC-ROC calculation.

### DeLong's Test for Comparing AUCs

17. **DeLong ER, DeLong DM, Clarke-Pearson DL.** Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. _Biometrics_. 1988;44(3):837-845. doi:10.2307/2531595

**Used in TITAN:** Standard reference for comparing AUCs (future implementation).

### Brier Score

18. **Brier GW.** Verification of forecasts expressed in terms of probability. _Mon Weather Rev_. 1950;78(1):1-3. doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2

**Used in TITAN:** Primary metric for assessing overall probabilistic accuracy.

### Precision-Recall Curves

19. **Saito T, Rehmsmeier M.** The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. _PLoS One_. 2015;10(3):e0118432. doi:10.1371/journal.pone.0118432

**Used in TITAN:** Evaluation metric for imbalanced datasets.

---

## 7. Bootstrap Confidence Intervals

### Bootstrap Methods

20. **Efron B, Tibshirani RJ.** _An Introduction to the Bootstrap_. Chapman & Hall/CRC; 1993. ISBN: 978-0412042317

**Used in TITAN:** Bootstrap CI calculation for AUC (1000 iterations).

### Bootstrap for Medical Prediction

21. **Steyerberg EW, Harrell FE Jr, Borsboom GJ, Eijkemans MJ, Vergouwe Y, Habbema JD.** Internal validation of predictive models: efficiency of some procedures for logistic regression analysis. _J Clin Epidemiol_. 2001;54(8):774-781. doi:10.1016/S0895-4356(01)00341-9

**Used in TITAN:** Methodology validating the use of bootstrap for internal validation.

---

## 8. Missing Data

### Multiple Imputation

22. **van Buuren S.** _Flexible Imputation of Missing Data_. 2nd ed. Chapman & Hall/CRC; 2018. doi:10.1201/9780429492259

**Used in TITAN:** Theoretical framework for the imputation module.

### MICE Algorithm

23. **van Buuren S, Groothuis-Oudshoorn K.** mice: Multivariate Imputation by Chained Equations in R. _J Stat Softw_. 2011;45(3):1-67. doi:10.18637/jss.v045.i03

**Used in TITAN:** Iterative imputation for missing values (when N < 10,000).

---

## 9. Fairness and Equity

### Fairness in ML

24. **Mehrabi N, Morstatter F, Saxena N, Lerman K, Galstyan A.** A Survey on Bias and Fairness in Machine Learning. _ACM Comput Surv_. 2021;54(6):115. doi:10.1145/3457607

**Used in TITAN:** Taxonomy for bias auditing and fairness definitions.

### Healthcare Algorithmic Fairness

25. **Obermeyer Z, Powers B, Vogeli C, Mullainathan S.** Dissecting racial bias in an algorithm used to manage the health of populations. _Science_. 2019;366(6464):447-453. doi:10.1126/science.aax2342

**Used in TITAN:** Contextual basis for automated healthcare bias checks.

---

## 10. Medical Ontology (UMLS)

### UMLS Overview

26. **Bodenreider O.** The Unified Medical Language System (UMLS): integrating biomedical terminology. _Nucleic Acids Res_. 2004;32(Database issue):D267-D270. doi:10.1093/nar/gkh061

**Used in TITAN:** Semantic type detection for medical features

### scispaCy

27. **Neumann M, King D, Beltagy I, Ammar W.** ScispaCy: Fast and Robust Models for Biomedical Natural Language Processing. _Proceedings of BioNLP 2019_. 2019:319-327. doi:10.18653/v1/W19-5034

**Used in TITAN:** Underlying NLP model for linking text to medical ontology.

---

## 11. Cross-Validation

### Repeated K-Fold CV

28. **Kohavi R.** A study of cross-validation and bootstrap for accuracy estimation and model selection. _Proceedings of IJCAI_. 1995;14(2):1137-1145.

**Used in TITAN:** Implementation of Repeated K-Fold Cross-Validation.

### Nested Cross-Validation

29. **Varma S, Simon R.** Bias in error estimation when using cross-validation for model selection. _BMC Bioinformatics_. 2006;7:91. doi:10.1186/1471-2105-7-91

**Used in TITAN:** Nested Cross-Validation for unbiased hyperparameter tuning.

---

## 12. Clinical Prediction Model Development

### Steyerberg's Textbook

30. **Steyerberg EW.** _Clinical Prediction Models: A Practical Approach to Development, Validation, and Updating_. 2nd ed. Springer; 2019. doi:10.1007/978-3-030-16399-0

**Used in TITAN:** General blueprint for the prediction modeling pipeline.

### Prediction Model Development Guidelines

31. **Moons KGM, Altman DG, Reitsma JB, Ioannidis JPA, Macaskill P, Steyerberg EW, Vickers AJ, Ransohoff DF, Collins GS.** Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis (TRIPOD): Explanation and Elaboration. _Ann Intern Med_. 2015;162(1):W1-W73. doi:10.7326/M14-0698

**Used in TITAN:** Detailed compliance guide for reporting standards.

---

## 13. Software Dependencies

### scikit-learn

32. **Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, Blondel M, Prettenhofer P, Weiss R, Dubourg V, Vanderplas J, Passos A, Cournapeau D, Brucher M, Perrot M, Duchesnay E.** Scikit-learn: Machine Learning in Python. _J Mach Learn Res_. 2011;12:2825-2830.

**Used in TITAN:** Core library for all machine learning algorithms.

### NumPy

33. **Harris CR, Millman KJ, van der Walt SJ, Gommers R, Virtanen P, Cournapa D, Wieser E, Taylor J, Berg S, Smith NJ, Kern R, Picus M, Hoyer S, van Kerkwijk MH, Brett M, Haldane A, del Río JF, Wiebe M, Peterson P, Gérard-Marchant P, Sheppard K, Reddy T, Weckesser W, Abbasi H, Gohlke C, Oliphant TE.** Array programming with NumPy. _Nature_. 2020;585:357-362. doi:10.1038/s41586-020-2649-2

**Used in TITAN:** Foundation for numerical computing and array operations.

### pandas

34. **McKinney W.** Data Structures for Statistical Computing in Python. _Proceedings of the 9th Python in Science Conference_. 2010:56-61. doi:10.25080/Majora-92bf1922-00a

**Used in TITAN:** Primary library for data manipulation and dataframe handling.

### Matplotlib

35. **Hunter JD.** Matplotlib: A 2D Graphics Environment. _Comput Sci Eng_. 2007;9(3):90-95. doi:10.1109/MCSE.2007.55

**Used in TITAN:** Backend for generating static plots and figures.

### Seaborn

36. **Waskom ML.** seaborn: statistical data visualization. _J Open Source Softw_. 2021;6(60):3021. doi:10.21105/joss.03021

**Used in TITAN:** High-level API for statistical data visualization.

---

## Citation for TITAN

If you use TITAN in your research, please cite:

```bibtex
@software{sandhu2026titan,
  author = {Sandhu, Robin},
  title = {{TITAN}: A Standardized Framework for Clinical Prediction Model Development},
  year = {2026},
  version = {1.1},
  url = {https://github.com/robin-sandhu/TITAN}
}
```

---

**Document Version:** 1.1
**Last Updated:** January 2026

© 2026 Robin Sandhu
