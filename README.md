# Quantflux

Quantflux is a Python-based quantitative finance research project focused on financial data analysis, statistical modeling, and portfolio risk evaluation, with planned extensions into stochastic simulations and derivatives pricing.

The project is developed incrementally, emphasizing reusable software components, numerical accuracy, automated testing, and reproducible research.

## Current Functionality

### Historical Market Data

Historical stock market data is retrieved using `yfinance`, supporting multiple financial instruments.

The data is organized using Pandas DataFrames with financial variables on the first column level and ticker symbols on the second.

Historical financial calculations currently use adjusted closing prices (`Adj Close`).

### Financial Calculations

The following variables are currently supported:

- Daily simple returns
- Daily gross returns
- Daily logarithmic returns
- Cumulative investment growth
- Cumulative returns
- Rolling annualized volatility
- Running price peaks
- Historical drawdowns

### Data Validation

Historical market datasets are validated before financial calculations. Current checks include:

- Empty datasets
- Invalid date indices
- Duplicate trading dates
- Missing adjusted closing prices
- Non-finite or non-positive adjusted closing prices
- Unexpected column structures

### Statistical Analysis

#### Descriptive Return Statistics

Quantflux supports descriptive analysis of historical financial returns, including:

- Observation count
- Sample mean and standard deviation
- Skewness and excess kurtosis

#### Covariance and Correlation Analysis

Quantflux also supports analysis of relationships between financial assets, including:

- Sample covariance matrices
- Pearson correlation matrices
- Simple and logarithmic returns

#### Jarque–Bera Normality Test

Quantflux supports the Jarque–Bera test for evaluating whether financial return distributions are consistent with normality.

The implementation includes:

- Moment-based sample skewness and excess kurtosis
- Jarque–Bera test statistics
- Asymptotic p-values using the chi-squared distribution with two degrees of freedom
- Base-10 logarithmic p-values to preserve information when extremely small probabilities underflow

The test uses the classical asymptotic approximation under independent Gaussian observations. Financial time dependence and volatility clustering may affect its interpretation.

#### Exponentially Weighted Covariance Estimation

Quantflux supports Exponentially Weighted Moving Average (EWMA) covariance estimation as an alternative to traditional sample covariance.

The implementation includes:

- Configurable exponential decay factors
- Normalized weights over finite historical windows
- Zero-mean covariance estimation using weighted return outer products
- Covariance matrices for multiple financial assets

Unlike traditional sample covariance, EWMA assigns greater weight to recent observations, allowing estimates to respond more quickly to changing market conditions.

The implementation uses normalized finite-window weights rather than a recursively initialized covariance estimate.

#### Portfolio Risk Calculation

Quantflux supports portfolio variance calculations using asset covariance matrices and portfolio weights.

The implementation includes:

- Portfolio variance calculation using $w^T\Sigma w$
- Support for arbitrary numbers of assets
- Alignment of portfolio weights with covariance matrix labels
- Support for portfolios with non-unit total weights, including leveraged positions

Portfolio variance is calculated as
$$\text{Var}(R_p) = w^T \Sigma w$$
where w is the vector of portfolio weights and $\Sigma$ is the asset return covariance matrix.

#### Forecast Evaluation

Quantflux supports the evaluation of variance forecasts using the QLIKE loss function, independently of the forecasting model, portfolio composition, or prediction horizon.

For a predicted variance v and realized portfolio return r, the loss is defined as
$$ \operatorname{QLIKE}(v,r)= \log(v) + \frac{r^2}{v}$$

The implementation includes:

- Evaluation of variance forecasts against realized squared returns
- Validation of finite inputs and strictly positive predicted variance
- Comparison of competing forecasting methods using average loss

Lower QLIKE values indicate better forecasting performance under this loss function.

Squared returns are noisy proxies for conditional second moments. When expected daily returns are approximately zero, the comparison can be interpreted as an evaluation of conditional variance forecasts.

### Financial Visualization

Reusable Matplotlib functions support the following visualizations:

#### Market Performance

- Historical adjusted closing prices
- Cumulative returns
- Annualized rolling volatility
- Historical drawdowns

#### Return Distribution Analysis

- Return histograms with fitted Gaussian benchmarks
- Comparative box plots
- Normal Q-Q plots

#### Correlation Analysis

- Correlation heatmaps with numerical annotations
- Diverging color scale fixed between -1 and 1

### Testing and Numerical Verification

Quantflux uses Python's built-in unittest framework.

Automated tests cover:

- Financial return calculations
- Rolling volatility and drawdown calculations
- Market data validation
- Descriptive statistical calculations
- Financial visualization functions
- Independent mathematical verification of covariance calculations
- Independent mathematical verification of Pearson correlations
- Validation of correlation heatmaps, including matrix values, ticker labels, numerical annotations, and color scaling
- Independent analytical verification of Jarque–Bera statistics, p-values, and logarithmic p-values
- Independent analytical verification of normalized EWMA covariance calculations
- Independent analytical verification of portfolio variance calculations using known covariance matrices and portfolio weights
- Independent numerical verification of QLIKE loss calculations and validation of invalid forecast inputs

Statistical calculations are verified against independent implementations of their mathematical definitions using synthetic datasets.

Visualization tests verify plotted values, ticker selection, figure structure, and relevant axis formatting.

### Research Notebooks

Quantflux uses independent Jupyter notebooks to investigate quantitative finance research questions.

Reusable calculations are implemented in `src/`, while notebooks focus on experimental setup, numerical analysis, visualization, and interpretation.

#### 01 — Market Exploration

`notebooks/01_market_exploration.ipynb`

Introduces historical financial data analysis using AAPL, MSFT, and SPY.

Topics covered:

- Historical market data retrieval and feature engineering
- Numerical consistency checks
- Price performance, volatility, and drawdown visualization
- Descriptive return statistics
- Return distribution analysis
- Covariance and correlation matrices
- Correlation heatmaps

#### 02 — Return Distributions

`notebooks/02_return_distributions.ipynb`

Investigates the statistical properties of daily financial returns and evaluates the Gaussian distribution assumption.

Topics covered:

- Descriptive return statistics
- Empirical distributions and Gaussian benchmarks
- Normal Q-Q plots
- Jarque–Bera normality testing
- Distribution asymmetry and tail behavior

#### 03 — Covariance Estimation

`notebooks/03_covariance_estimation.ipynb`

Investigates sample covariance and exponentially weighted moving average (EWMA) covariance estimation.

Topics covered:

- Sample and EWMA covariance matrices
- Asset volatility and correlation estimation
- Sensitivity to EWMA decay parameters
- Rolling-window covariance estimation
- Portfolio variance calculations
- Covariance estimator responsiveness

#### 04 — Portfolio Risk Forecasting

`notebooks/04_portfolio_risk_forecasting.ipynb`

Investigates out-of-sample portfolio variance forecasting using competing covariance estimators.

Methodology:

- Equal-weight portfolio of AAPL, MSFT, and SPY
- Daily simple returns
- Rolling 252-trading-day estimation windows
- Sample covariance and EWMA covariance forecasting
- One-day-ahead portfolio variance predictions
- QLIKE forecast loss evaluation
- Paired forecast loss comparisons
- Validation-period sensitivity analysis

The notebook contains the experimental implementation, visualizations, numerical results, and interpretation.

## Project Structure

```text
quantflux/
├── src/
│   ├── data/
│   │   ├── yfinance_provider.py
│   │   └── validation.py
│   ├── analysis/
│   │   ├── return_statistics.py
│   │   ├── portfolio_risk.py
│   │   └── forecast_evaluation.py
│   └── visualization/
│       └── market_plots.py
├── tests/
│   ├── test_market_features.py
│   ├── test_validation.py
│   ├── test_market_plots.py
│   ├── test_return_statistics.py
│   ├── test_portfolio_risk.py
│   └── test_forecast_evaluation.py
├── notebooks/
│   ├── 01_market_exploration.ipynb    
│   ├── 02_return_distributions.ipynb    
│   ├── 03_covariance_estimation.ipynb
│   └── 04_portfolio_risk_forecasting.ipynb
├── requirements.txt                   
├── .gitignore                         
└── README.md                          
```                                    
                                       
## Getting Started

### 1. Create a Python Environment

From the project root, create a virtual environment using Python 3.12:
```
python3 -m venv .venv
```

Activate the environment on macOS or Linux:
```
source .venv/bin/activate
```

### 2. Install Dependencies

Install the required Python packages:
```
python -m pip install -r requirements.txt
```

### 3. Open the Project

Open the Quantflux repository in Visual Studio Code and select the Python interpreter located inside `.venv`.

Open the `notebooks` directory in JupyterLab and ensure the notebook uses the same Python environment.

### 4. Run the Financial Analysis

The `notebooks` directory contains independent research notebooks focused on different aspects of quantitative financial analysis.

Available notebooks:

- `01_market_exploration.ipynb`: Historical market data, financial feature calculations, performance visualization, and exploratory analysis.
- `02_return_distributions.ipynb`: Empirical return distributions, descriptive statistics, Gaussian benchmarks, and Jarque–Bera normality testing.
- `03_covariance_estimation.ipynb`: Sample and EWMA covariance estimation, rolling volatility, and portfolio risk analysis.
- `04_portfolio_risk_forecasting.ipynb`: Out-of-sample portfolio variance forecasting, QLIKE evaluation, and comparative forecast analysis.

### 5. Run Automated Tests

From the project root, execute:
```
python -m unittest discover -s tests -v
```

The test suite verifies the implemented calculations, data validation, and visualization functionality.

## Future Development

Planned extensions include:

- Statistical inference and hypothesis testing, including autocorrelation-robust forecast comparisons
- Statistical distribution fitting and parameter estimation
- Stochastic financial process simulations
- Monte Carlo methods for financial modeling and pricing
- Binomial option-pricing models
- Black–Scholes option pricing
- Numerical methods for derivatives pricing
- Extended portfolio risk modeling and risk measures
- Machine learning applications in quantitative finance

## Data Source

Historical market data is provided through Yahoo Finance using the `yfinance` Python library.

Data availability and historical values depend on the external data provider.
