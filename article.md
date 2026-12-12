# 1. Problem and motivation

Square footage is a natural starting point for estimating the value of a house. Yet larger homes often differ systematically from smaller ones in construction quality, age and amenities. A regression of price on size alone can therefore describe a strong relationship without isolating the association with size conditional on these other characteristics. This distinction matters both for interpretation and for prediction.

We use the Ames Housing dataset [1, 2] to investigate a question familiar to regression analysis: **how does the relationship between above-ground living area and sale price change after adjustment for other housing characteristics, and does it differ across levels of housing quality?** We also ask whether a more informative model generalizes to held-out sales, and whether our conclusions are sensitive to regression assumption violations or influential observations.

The first phase of our project uses a Python notebook to establish a self-contained regression analysis. A second, preliminary investigation in R examines neighborhood differences and will be integrated later. These two phases have different response scales and validation designs; their model-fit statistics are not directly comparable.

# 2. Data and methodology

## 2.1 Data and experimental design

The labeled Kaggle training file contains 1,460 recorded sales in Ames, Iowa, from 2006 to 2010, with 79 explanatory attributes, an identifier and sale price. We retain four interpretable predictors for the main multiple regression. The selected fields have no missing values in this dataset. We construct age at sale rather than using construction year directly.

| Symbol | Variable | Interpretation |
|---|---|---|
| $Y$ | `SalePrice` | Observed sale price in US dollars |
| $A$ | `GrLivArea / 100` | Above-ground living area, in 100 sq ft units |
| $Q$ | `OverallQual` | Overall material and finish quality, 1–10 |
| $T$ | `YrSold - YearBuilt` | Age of the house at sale, in years |
| $G$ | `GarageCars` | Garage capacity, in cars |

We randomly split the labeled observations into 1,168 training and 292 test records (seed 42). Exploratory analysis, candidate screening, coefficient estimation and sensitivity analysis use the training data. The test set evaluates the principal models. Kaggle's separate competition test file has no observed response and is not used for this evaluation.

```python
from sklearn.model_selection import train_test_split

data = raw[['Id', 'SalePrice', 'GrLivArea', 'OverallQual',
            'YearBuilt', 'YrSold', 'GarageCars']].copy()
data['Area100'] = data.GrLivArea / 100
data['Age'] = data.YrSold - data.YearBuilt
train, test = train_test_split(data, test_size=.2, random_state=42)
```

## 2.2 Regression as an optimization problem

Our baseline model is simple linear regression:

$$Y_i=\beta_0+\beta_1 A_i+\varepsilon_i.$$

The multiple model adds quality, age and garage capacity:

$$Y_i=\beta_0+\beta_1 A_i+\beta_2 Q_i+\beta_3 T_i+\beta_4 G_i+\varepsilon_i.$$

The area slope describes the fitted dollar difference per additional 100 square feet. In the multiple model, this comparison holds the other included predictors fixed. Neither model estimates a causal effect without stronger identifying assumptions.

Let $X$ be the design matrix (including an intercept). Ordinary least squares minimizes the convex quadratic objective

$$f(\beta)=\|Y-X\beta\|_2^2,\qquad \nabla f(\beta)=2X^T(X\beta-Y).$$

At a minimizer, $X^TX\hat\beta=X^TY$. When $X$ has full column rank, the unique solution is

$$\hat\beta=(X^TX)^{-1}X^TY.$$

In practice, solving a least-squares system is preferable to explicitly inverting the matrix. This connects to Bonus Homework 2 on convex optimization: OLS is a differentiable convex problem, with Hessian $2X^TX$ positive semidefinite (positive definite under full column rank).

For simple regression with an intercept, we also verify the identities $\hat\beta_1=r_{AY}s_Y/s_A$ and $R^2=r_{AY}^2$. The notebook reports the same slope, 10,248.8959, and training $R^2=0.4839$ from the manual identities and the OLS fit.

## 2.3 Inference, model fit and prediction

To account for nonconstant conditional error variance, we use HC3 robust covariance estimates [3]. Writing $e_i$ for residuals and $h_{ii}$ for diagonal elements of the hat matrix, the HC3 covariance estimator is

$$\widehat{\operatorname{Var}}_{HC3}(\hat\beta)=(X^TX)^{-1}X^T\operatorname{diag}\left(\frac{e_i^2}{(1-h_{ii})^2}\right)X(X^TX)^{-1}.$$

This adjusts uncertainty estimates, not the fitted coefficients or functional form. We assess in-sample fit using adjusted $R^2$ and partial $R^2$, and out-of-sample performance using test $R^2$, mean absolute error and root mean squared error:

$$\mathrm{MAE}=\frac{1}{m}\sum_{i=1}^{m}|y_i-\hat y_i|,\qquad \mathrm{RMSE}=\sqrt{\frac{1}{m}\sum_{i=1}^{m}(y_i-\hat y_i)^2}.$$

These metrics answer different questions. RMSE penalizes large errors more strongly than MAE, while test $R^2$ compares squared prediction error to variation around the test-set mean. This is an application of Bonus Homework 3: minimizing empirical training risk does not guarantee a low expected prediction risk on new data.

# 3. Results and findings

## 3.1 Exploratory analysis and predictor selection

The training sample has a mean sale price of approximately $181,442 and median of $165,000. The distribution is right-skewed. The scatterplot shows a positive area-price association, but also increasing spread and several unusual large houses. A skewed response does not itself violate regression assumptions; the conditional errors require separate examination.

<figure><img src="figures/price-distribution.png" alt="Histogram of training sale prices"><figcaption>Figure 1. Training sale prices. Original notebook output.</figcaption></figure>

<figure><img src="figures/area-price.png" alt="Scatterplot of living area and sale price in training data"><figcaption>Figure 2. Larger homes generally sell for more, with considerable variation.</figcaption></figure>

Overall quality has the strongest marginal correlation among our four selected predictors ($r=0.786$), followed by living area ($0.696$) and garage capacity ($0.641$); age has a negative correlation ($-0.516$). Area and quality are also correlated ($0.582$). This motivates adjustment: the size-only slope can capture associations with characteristics that tend to accompany larger homes.

<figure><img src="figures/correlation.png" alt="Correlation heatmap for candidate housing predictors"><figcaption>Figure 3. Training correlations guide, but do not determine, model specification.</figcaption></figure>

We retain interpretable predictors rather than simply choosing those with the largest correlations. Garage area and garage capacity are strongly correlated, so we choose capacity. We also examine whether adding basement area or full-bath count improves five-fold training cross-validation.

| Candidate specification | Mean CV RMSE | Reduction vs. four predictors |
|---|---:|---:|
| Four predictors | $39,168 | — |
| + Basement area | $38,686 | 1.23% |
| + Full baths | $39,121 | 0.12% |
| + Both | $38,763 | 1.03% |

These modest gains are small compared with fold-to-fold variability; this is not a formal significance test. We retain the four-predictor model for interpretability, not because omitted variables are unimportant. Screening and cross-validation share the training sample, so these comparisons are exploratory.

## 3.2 Adjustment changes the interpretation

<figure><img src="figures/fitted-line.png" alt="Simple OLS fitted line on training data"><figcaption>Figure 4. Simple linear regression is our reference model.</figcaption></figure>

The area-only slope is $10,249 per 100 square feet (HC3 95% CI: $8,624–$11,874). After adjustment, the area slope decreases to $5,372 (95% CI: $3,624–$7,119).

<div class="key-result"><span class="eyebrow">Central finding</span><strong>47.6% lower</strong><p>The estimated area coefficient falls from $10,249 to $5,372 after adjustment for quality, age and garage capacity.</p></div>

<figure><img src="figures/area-coefficients.png" alt="Confidence intervals for simple and adjusted area coefficients"><figcaption>Figure 5. The marginal and conditional slopes answer different questions. These intervals describe individual coefficients, not a formal interval for their difference.</figcaption></figure>

| Multiple-model predictor | Estimate | HC3 95% confidence interval |
|---|---:|---:|
| Living area (100 sq ft) | $5,372 | [$3,624, $7,119] |
| Overall quality (1 point) | $22,428 | [$19,428, $25,429] |
| Age (1 year) | −$372 | [−$490, −$254] |
| Garage capacity (1 car) | $16,697 | [$10,839, $22,555] |

Each coefficient is interpreted conditional on the others. The magnitude of coefficients cannot be directly ranked as feature importance because their units differ. The large change in the area coefficient is consistent with omitted-variable associations, not proof of a particular causal mechanism.

Training adjusted $R^2$ increases from 0.4835 to 0.7434. With $SSE_R$ and $SSE_F$ the reduced and full model residual sums of squares, respectively, partial $R^2$ is

$$R^2_{\text{partial}}=\frac{SSE_R-SSE_F}{SSE_R}=0.5045.$$

Thus the added predictors account for about 50.5% of the training variation left unexplained by area alone. This is a descriptive measure of incremental fit, not a causal attribution.

## 3.3 Does the improvement generalize?

| Model | Test $R^2$ | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Training-mean baseline | −0.001 | $62,576 | $87,619 |
| Area only | 0.554 | $38,341 | $58,472 |
| Four predictors | 0.765 | $27,749 | $42,478 |

<figure><img src="figures/prediction-error.png" alt="Held-out MAE for baseline, area-only and adjusted models"><figcaption>Figure 6. Adding physical characteristics reduces held-out MAE by 27.6%.</figcaption></figure>

The additional predictors improve both interpretation and prediction on the held-out historical sample. The mean absolute error decreases by $10,592. We do not infer from this random split that the same accuracy would hold in a different city or a later housing market.

## 3.4 Does the area slope vary by quality?

We divide the training observations into standard/lower quality (scores 1–6) and higher quality (7–10). This threshold is a modeling choice. Separate regressions retain numerical quality within each group as well as age and garage capacity.

| Group | Training $n$ | Area slope | HC3 95% CI |
|---|---:|---:|---:|
| Standard/lower | 726 | $4,571 | [$4,012, $5,130] |
| Higher | 442 | $5,488 | [$1,172, $9,804] |

<figure><img src="figures/quality-slopes.png" alt="Adjusted area slope confidence intervals by quality group"><figcaption>Figure 7. The higher-quality group has a much less precise area estimate.</figcaption></figure>

Comparing two point estimates or checking whether their confidence intervals overlap is not a formal test of slope equality. Let $H_i=1$ for higher quality and 0 otherwise, and $x_i=(1,A_i,Q_i,T_i,G_i)^T$. Fit the pooled model

$$Y_i=x_i^T\beta+H_i x_i^T\gamma+\varepsilon_i.$$

This fully interacted specification reproduces the separate OLS fits. We test $H_0:\gamma_A=0$ against $H_1:\gamma_A\ne 0$ using robust inference.

```python
interaction = smf.ols(
    'SalePrice ~ (Area100 + OverallQual + Age + GarageCars)*HighQuality',
    data=train
).fit(cov_type='HC3')
term = 'Area100:HighQuality'
```

The estimated difference is $917 per 100 sq ft (95% CI: −$3,435 to $5,269; two-sided $p=0.680$). We fail to reject equal slopes at the 5% level. This does not establish equality: meaningful differences remain compatible with the data. The group analysis is exploratory. Bonus Homework 1 on spurious findings provides motivation to distinguish apparent numerical patterns from statistical evidence, especially when testing many candidate relationships.

# 4. Reliability and reproducibility

## 4.1 Diagnostics and sensitivity

<figure><img src="figures/residuals.png" alt="Residuals versus fitted prices for the multiple regression"><figcaption>Figure 8. Residual spread increases with fitted price.</figcaption></figure>

<figure><img src="figures/qq.png" alt="Normal Q-Q plot of multiple regression residuals"><figcaption>Figure 9. Tail deviations motivate caution about classical normal-error inference.</figcaption></figure>

The Breusch–Pagan LM statistic is 235.31 ($p=9.49\times10^{-50}$), providing evidence against constant variance under the test assumptions. We therefore use HC3 inference. Variance inflation factors range from 1.72 to 2.35 for the four predictors; this does not suggest severe collinearity in this specification, but does not establish causal identification.

Cook's distance combines leverage and residual magnitude to identify observations with substantial influence on the fitted model. The two most influential training observations have IDs 1299 and 524: both are unusually large homes with comparatively low recorded prices.

<figure><img src="figures/influence.png" alt="Cook's distance plot with two influential observations"><figcaption>Figure 10. Influential observations motivate a sensitivity analysis, not automatic deletion.</figcaption></figure>

| Model | All training rows | Excluding two influential rows |
|---|---:|---:|
| Simple area slope | $10,249 | $11,213 |
| Adjusted area slope | $5,372 | $6,461 |

The positive relationship and attenuation after adjustment persist, but the magnitude is sensitive to these observations. Our primary analysis retains every record.

## 4.2 Computational checks and AI integration

The notebook records ChatGPT assistance with variable selection, coding, execution and draft explanations. The analysis includes explicit checks rather than treating generated output as sufficient evidence: correlation-based OLS identities, matrix OLS, manually calculated example predictions and evaluation metrics, and comparison between Statsmodels [4] and scikit-learn [5]. Both cross-library checks report agreement. These checks address implementation errors; they cannot validate causal assumptions, independence or model specification. AI was used for validation and review of code, as well as organizing and polishing the article for a more concise and effective communication.

```python
from sklearn.linear_model import LinearRegression
cols = ['Area100', 'OverallQual', 'Age', 'GarageCars']
other = LinearRegression().fit(train[cols], train.SalePrice)
np.testing.assert_allclose(other.coef_, model2.params[cols],
                           rtol=1e-8, atol=1e-6)
np.testing.assert_allclose(other.predict(test[cols]),
                           model2.predict(test), rtol=1e-8)
```

**Reproduce Phase I:** download the [Python notebook](code/phase1.ipynb) and obtain `train.csv` from the Kaggle competition [1]. Place it beside the notebook, install the packages listed in [requirements.txt](code/requirements.txt), and run the cells in order. The notebook includes saved outputs. Raw competition data are not redistributed on this site.

# 5. Discussion and future work

The central result is not simply that a larger model has a higher $R^2$. Accounting for additional characteristics reduces the estimated area association by nearly half, while also improving held-out prediction. This is a concrete example of how model specification can change substantive interpretation. The quality-group comparison also demonstrates why larger point estimates are insufficient evidence of heterogeneity.

Several limitations remain. The data are observational and geographically and temporally restricted. The models omit neighborhood, remodeling, transaction characteristics and other potentially important variables. A numeric quality score assumes a linear effect across ordered categories. Heteroskedasticity, tail deviations, possible spatial dependence and influential observations warrant caution. A random split does not establish temporal or geographic transportability.

## 5.1 Phase II: From housing characteristics to neighborhood

A preliminary extension in R is already developed, but is not integrated into the main Python analysis. The next research question is whether neighborhood explains additional price variation beyond physical housing characteristics, and whether the associations with area, quality or age vary by location. We use a broader covariate set and investigate log sale price to address right skew and multiplicative price differences.

| Research component | Purpose |
|---|---|
| [01_EDA.Rmd](code/01_EDA.Rmd) | Neighborhood sample sizes, price distributions and housing composition |
| [02_Regression.Rmd](code/02_Regression.Rmd) | Neighborhood-only, housing-only and combined log-price models |
| [03_Interactions.Rmd](code/03_Interactions.Rmd) | Neighborhood-specific slopes and Holm-adjusted interaction tests |
| [04_Validation.Rmd](code/04_Validation.Rmd) | Robust inference, influence, sensitivity and cross-validation |

For example, our proposed extended specification is

$$\log(Y_i)=\alpha+z_i^T\beta+\sum_{j=1}^{J-1}\delta_j\mathbf 1\{N_i=j\}+\varepsilon_i,$$

where $z_i$ includes physical covariates and sale-year indicators. A coefficient $\delta_j$ corresponds to a conditional geometric-price difference of $100(e^{\delta_j}-1)\%$ relative to the reference neighborhood, under this additive log specification. These are not causal effects. Interactions may allow slopes to vary, but sparse neighborhoods can produce unstable estimates.

**Preliminary milestone:** the R workflow is prepared and a separate exploratory Python translation of its specifications was previously computed. That calculation found adjusted log-scale $R^2$ of 0.817 for housing characteristics alone and 0.845 after adding neighborhood; these are full-sample fits, not test results and not comparable to Phase I's dollar-scale $R^2$. Northridge's unadjusted geometric-price difference relative to North Ames was approximately +124% and the adjusted difference was +12%. These numerical checks are provisional pending reproduction in R and a harmonized validation design. The article does not claim that the R notebook has been independently rerun.

## 5.2 Regularization and further validation

Bonus Homework 3 suggests a natural next experiment: compare OLS, Ridge and Lasso with the same feature specifications and validation splits [6]. For centered responses and standardized penalized features, the objectives are

$$\min_w\;\frac{1}{2n}\|Xw-y\|_2^2+\frac{\lambda}{2}\|w\|_2^2,\qquad \min_w\;\frac{1}{2n}\|Xw-y\|_2^2+\lambda\|w\|_1.$$

An intercept, if included, is not penalized. Ridge may stabilize estimates with many correlated interaction predictors, while Lasso can set coefficients to zero. Penalties should be chosen inside training validation, with preprocessing fitted within each fold and final evaluation on untouched data. These models are proposed, not fitted in Phase I. Other potential extensions include categorical quality effects, chronological validation, spatial dependence checks and nonlinear feature maps (Bonus Homework 5).

# 6. Conclusion

Beyond square footage, quality, age and garage capacity materially change the estimated area-price relationship and improve held-out predictions. The evidence for a difference between quality-group slopes is inconclusive, and diagnostic checks show why robust uncertainty estimates and sensitivity analyses are needed. The preliminary neighborhood extension builds on this foundation rather than replacing it. Our broader goal is an interpretable regression analysis that balances substantive explanation, statistical uncertainty and predictive generalization.

# References

1. Kaggle. [House Prices — Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques). Dataset and variable descriptions.
2. De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3). [doi:10.1080/10691898.2011.11889627](https://doi.org/10.1080/10691898.2011.11889627).
3. MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. *Journal of Econometrics*, 29(3), 305–325. [doi:10.1016/0304-4076(85)90158-7](https://doi.org/10.1016/0304-4076%2885%2990158-7).
4. Statsmodels. [Ordinary least squares documentation](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html).
5. Scikit-learn. [Regression metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics) and [linear models](https://scikit-learn.org/stable/modules/linear_model.html).
6. Rutgers University, Graduate Regression Analysis, Fall 2026. Course lectures and Bonus Homework 1 (multiple testing), 2 (optimization), 3 (prediction and regularization), and 5 (kernel trick and project progress). Course materials; not publicly redistributed.
