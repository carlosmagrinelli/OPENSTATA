# openstata API

## Regressão e inferência

`ols(y, X, add_intercept=True, cov_type="HC1", cov_kwds=None)` estima mínimos quadrados ordinários. Use `wls` para pesos de observação e `gls` para uma matriz de covariância conhecida. Para séries temporais, `cov_type="HAC"` com `cov_kwds={"maxlags": 5}` produz covariância Newey-West. A covariância altera a inferência, não corrige endogeneidade ou especificação.

`iv_2sls(y, exog, endogenous, instruments)` estima dois estágios com instrumentos excluídos. A validade depende da relevância dos instrumentos e da restrição de exclusão; o pacote não consegue provar essas hipóteses automaticamente.

`t_test`, `f_test` e `wald_test` recebem um `OLSResult` e retornam estatísticas nomeadas. `specification_tests` fornece Ramsey RESET e Jarque-Bera. `heteroskedasticity_tests`, `autocorrelation_test` e `variance_inflation` são diagnósticos, não decisões automáticas sobre a qualidade do modelo.

## Painel e causalidade

`fixed_effects(y, X, entity, time=None, cov_type="HC1")` remove médias por entidade. Com `time`, remove também médias por período e estima efeitos fixos de duas dimensões. Para dependência serial dentro de entidade, use `cov_type="cluster"`; o número de clusters e choques comuns continuam sendo responsabilidades do analista.

`difference_in_differences` cobre o desenho 2x2. `event_study` cria indicadores de tempo relativo e efeitos fixos de entidade e calendário. Ambos exigem justificativa de tendências paralelas, ausência de antecipação e desenho de tratamento; adoção escalonada e efeitos heterogêneos não são resolvidos magicamente.

## Séries temporais

`fit_arima(series, order=(p, d, q), seasonal_order=(P, D, Q, s))` ajusta ARIMA/SARIMA via máxima verossimilhança. `adf_test` testa raiz unitária; `lag`, `difference`, `rolling_stat` e `rolling_summary` preservam o índice e não preenchem observações perdidas automaticamente.

## Relatórios e gráficos

`export_table` grava tabelas de coeficientes em CSV, Markdown ou HTML. `render_report` cria um Markdown determinístico para um dicionário nomeado de resultados. `plot_returns`, `plot_drawdown` e `plot_residuals` salvam gráficos PNG para incorporar em relatórios.

## CLI

```bash
openstata metrics data.csv --column close --returns
openstata regress data.csv --y y --x x1 x2 --covariance HAC --maxlags 5 --format json
openstata did panel.csv --y outcome --treated treated --post post --format csv --output did.csv
```

A forma legada `openstata data.csv --column close --returns` continua suportada.
