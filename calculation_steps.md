# Calculation Steps — Week 02 Study-Time Statistics

## 1. Input Data ($N = 8$)
- `study_hours` ($x$): `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- `quiz_marks` ($y$): `[42, 48, 55, 62, 68, 74, 81, 88]`

## 2. Descriptive Statistics (`study_hours`)
- **Mean ($\bar{x}$)**:
  $$\bar{x} = \frac{1.0 + 1.5 + 2.0 + 2.5 + 3.0 + 3.5 + 4.0 + 5.0}{8} = \frac{22.5}{8} = 2.8125$$
- **Median**:
  Average of the 4th and 5th sorted values:
  $$\text{Median} = \frac{2.5 + 3.0}{2} = 2.7500$$
- **Sum of Squared Deviations**:
  $$\sum_{i=1}^{8} (x_i - 2.8125)^2 = 12.46875$$
- **Population Variance ($\sigma^2$, dividing by $N = 8$)**:
  $$\sigma^2 = \frac{12.46875}{8} = 1.5586 \quad (\sigma = \sqrt{1.5586} = 1.2484)$$
- **Sample Variance ($s^2$, dividing by $N - 1 = 7$)**:
  $$s^2 = \frac{12.46875}{7} = 1.7812 \quad (s = \sqrt{1.7812} = 1.3346)$$

## 3. Dot Product & Pearson Correlation
- **Small Vector Dot Product**:
  $$[2.0, 3.0, 4.0] \cdot [5.0, 1.0, 2.0] = (2.0 \times 5.0) + (3.0 \times 1.0) + (4.0 \times 2.0) = 21.0000$$
- **Paired Dot Product (`study_hours` $\cdot$ `quiz_marks`)**:
  $$\sum_{i=1}^{8} x_i y_i = 1606.0000$$
- **Pearson Correlation ($r$)**:
  $$r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2} \sqrt{\sum (y_i - \bar{y})^2}} = 0.9950$$
  *(Measures linear association only; does not imply causation.)*

## 4. Outlier Test (`5.0 -> 25.0`)
- New `study_hours`: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0]`
- **Mean**: $\frac{42.5}{8} = 5.3125$ (jumped by $+2.5000$)
- **Median**: $\frac{2.5 + 3.0}{2} = 2.7500$ (unchanged)
- **Population Variance**: $56.2461$ | **Sample Variance**: $64.2812$ (jumped $> 36\times$)

## 5. Constant Vector Test
- `constant_vec = [5, 5, 5, 5, 5, 5, 5, 5]`
- Mean = $5.0000$, Median = $5.0000$, Variance = $0.0000$, Std Dev = $0.0000$.
- Correlation denominator is $0$; handled cleanly by returning `None` with an explicit status message.

## 6. Gradient Descent ($\hat{y} = wx + b$, MSE Loss, 100 Iterations)
- **`lr = 0.01`**: Initial MSE $= 4417.7500 \rightarrow$ Final MSE $= 59.7711$ ($w = 17.5818, b = 12.4877$).
- **`lr = 0.1`**: Initial MSE $= 4417.7500 \rightarrow$ Diverges to MSE $= 854{,}371{,}551.0309$ at iteration 100 because the step size exceeds the stability threshold for unscaled $x \in [1, 5]$.
