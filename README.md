# openstata

[![CI](https://github.com/carlosmagrinelli/OPENSTATA/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosmagrinelli/OPENSTATA/actions/workflows/ci.yml)

**openstata** é um toolkit Python open source para estatística, econometria e análise de risco em dados financeiros. Seu objetivo é oferecer uma alternativa aberta, reproduzível e auditável para o fluxo de trabalho quantitativo que normalmente combina planilhas, scripts e ferramentas proprietárias.

O projeto não afirma substituir o Stata hoje. O núcleo atual cobre métricas financeiras, análise de carteiras e OLS com inferência robusta. A meta de longo prazo é construir uma plataforma econométrica aberta e profissional, com API Python, CLI, notebooks e relatórios reproduzíveis.

> Este software é educacional e analítico. Não é recomendação de investimento, sistema de trading, serviço de dados ou garantia de resultados futuros.

## O que existe hoje

### Estatística e risco

- retornos simples e logarítmicos;
- estatística descritiva e quantis;
- retorno anualizado e índice de riqueza;
- volatilidade anualizada e rolling volatility;
- Sharpe ratio, Sortino ratio e VaR histórico;
- maximum drawdown e matriz de correlação.

### Carteiras

- retorno de carteira com pesos estáticos;
- pesos nomeados e alinhados por ativo;
- posições vendidas por pesos negativos;
- resumo de retorno, volatilidade, Sharpe e drawdown.

### Econometria

- regressão OLS;
- WLS e GLS;
- erros-padrão HAC/Newey-West;
- intercepto configurável;
- remoção explícita de observações incompletas;
- erros-padrão robustos HC1 por padrão;
- tabela com coeficientes, erro-padrão, estatística t, p-valor e intervalos de confiança;
- testes t, F e Wald;
- diagnósticos de heterocedasticidade, autocorrelação e VIF;
- R², R² ajustado, observações e graus de liberdade;
- objeto de resultado estável para scripts, notebooks e relatórios.

### Painel e séries temporais

O release atual também oferece efeitos fixos por entidade, defasagens, diferenças, estatísticas móveis e teste ADF de raiz unitária. O estimador Difference-in-Differences implementa o desenho 2x2 com a interação `treated_post` explicitamente exposta.

Resultados econométricos podem ser exportados para CSV, Markdown e HTML, e relatórios Markdown reproduzíveis podem ser gerados a partir de vários modelos.

O pacote também inclui 2SLS para variáveis instrumentais, ARIMA/SARIMA para séries temporais, event studies com efeitos fixos de unidade e calendário, Ramsey RESET, Jarque-Bera e gráficos de retorno acumulado, drawdown e resíduos. Essas ferramentas expõem as hipóteses e não transformam diagnósticos em decisões automáticas.

## Exemplo econométrico

```python
import pandas as pd
from openstata import ols

sample = pd.DataFrame({
    "asset_return": [0.012, -0.004, 0.018, 0.007, -0.002, 0.011],
    "market_return": [0.010, -0.006, 0.015, 0.005, -0.004, 0.009],
})

model = ols(
    y=sample["asset_return"],
    X=sample[["market_return"]],
    cov_type="HC1",
)

print(model.summary())
print(model.coefficients)
```

O resultado é deliberadamente explícito: o usuário consegue inspecionar os coeficientes, a convenção de covariância e os dados usados no ajuste.

## Exemplo de carteira

```python
import pandas as pd
from openstata import portfolio_statistics

asset_returns = pd.DataFrame({
    "ETF_A": [0.01, -0.02, 0.015, 0.0],
    "ETF_B": [0.005, -0.01, 0.01, 0.002],
})

summary = portfolio_statistics(
    asset_returns,
    {"ETF_A": 0.6, "ETF_B": 0.4},
    periods_per_year=252,
)
print(summary)
```

## CLI

Dado um CSV com uma coluna `close` de preços:

```bash
openstata prices.csv --column close --returns
```

A CLI imprime estatísticas descritivas, volatilidade anualizada, Sharpe, VaR histórico e maximum drawdown. Parâmetros importantes são explícitos:

```bash
openstata prices.csv \
  --column close \
  --returns \
  --risk-free-rate 0.04 \
  --confidence 0.99 \
  --periods-per-year 252
```

Os subcomandos econométricos podem ser usados diretamente:

```bash
openstata regress data.csv --y asset_return --x market_return interest_rate \
  --covariance HAC --maxlags 5 --format json

openstata did panel.csv --y outcome --treated treated --post post \
  --format csv --output did_table.csv
```

## Instalação

```bash
python -m pip install openstata
```

Para desenvolvimento:

```bash
git clone https://github.com/carlosmagrinelli/OPENSTATA.git
cd OPENSTATA
python -m pip install -e '.[dev]'
python -m pytest
```

## Convenções e responsabilidade analítica

- Retorno simples: `P_t / P_(t-1) - 1`.
- Retorno logarítmico: `log(P_t) - log(P_(t-1))`.
- Volatilidade: desvio padrão amostral anualizado por `sqrt(periods_per_year)`.
- Sharpe: excesso de retorno sobre taxa livre de risco anual constante.
- VaR histórico: quantil empírico convertido em limiar de perda positivo.
- OLS: `statsmodels` como motor numérico, com HC1 por padrão no resultado exposto.
- Dados faltantes: removidos apenas nas linhas completas do modelo OLS; a quantidade de observações é reportada.

O openstata não baixa cotações, não corrige automaticamente eventos corporativos, não valida a qualidade da fonte, não prevê preços e não executa ordens. O usuário deve controlar frequência, calendário, moeda, ajustes, custos, look-ahead bias, survivorship bias e hipótese estatística.

## Pode substituir o Stata?

Ainda não. O Stata é uma plataforma madura, ampla e integrada. Para atingir equivalência real, o openstata ainda precisa de dados em painel, séries temporais econométricas, modelos de efeitos fixos e aleatórios, variáveis instrumentais, Difference-in-Differences, testes estatísticos, tabelas de publicação, gráficos, importadores, documentação extensa e compatibilidade de scripts.

O que já existe é uma base correta para esse caminho: pacote versionado, testes, CI, API com resultados auditáveis, dependências declaradas e convenções documentadas. O projeto não usa a palavra “substituto” para esconder lacunas; cada nova capacidade deve entrar com especificação, teste e documentação.

## Roadmap profissional

1. **Dados e reprodução:** leitura robusta de CSV/Parquet, schemas, metadados e snapshots de análise.
2. **Econometria avançada:** variáveis instrumentais, modelos de painel com clusters, event studies e séries temporais ARIMA.
3. **Inferência:** bootstrap, testes de especificação e intervalos de confiança simultâneos.
4. **Pesquisa reproduzível:** gráficos, relatórios HTML completos e tabelas lado a lado.
5. **Produção:** cobertura de testes, benchmarks, segurança de dependências e política de compatibilidade.

## Contribuição

Contribuições são bem-vindas. Cada métrica ou estimador deve documentar sua convenção estatística, limitações e incluir testes para casos normais e entradas inválidas. Execute `python -m pytest` antes de abrir um pull request. Consulte [CONTRIBUTING.md](CONTRIBUTING.md).

A referência detalhada das funções, hipóteses e limitações está em [docs/API.md](docs/API.md).

## Licença

MIT. Consulte [LICENSE](LICENSE).
